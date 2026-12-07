"""Ponte universal Blender → lampião (roda DENTRO do Blender, sem renderizar nada no Blender).

Roda o script de cena original no Blender headless, mas troca `bpy.ops.render.render` por um exportador do estado AVALIADO do quadro:
transformações (F-Curves, restrições, drivers), visibilidade, câmera, luzes, materiais, poses de ossos de
qualquer rig (inclusive montado por código) e pesos de shape keys. No fim grava scene.json + frames.jsonl e
chama `lampiao render`.

uso:
  blender -b -P py/lampiao_blender.py -- <script.py> --out <pasta> [--frames-dir <pasta> | --no-lugar] [--so-exportar]
          [--bin <lampiao>] -- <argumentos do script>

Várias cenas num processo: se o script zera o Blender entre cenas (wm.read_factory_settings / read_homefile /
open_mainfile), cada trecho vira um segmento próprio (scene-NN.json + frames-NN.jsonl, índice em segmentos.json) e
todos são renderizados no fim; com um só segmento os nomes continuam scene.json / frames.jsonl. Os hashes reais dos
quadros saem em recibo.json ({caminho: sha256}), vindos do `lampiao render --hash`.

Partículas: um EMPTY com a propriedade `lampiao_particles` (JSON do objeto `particles` do lampião: count, start,
end, lifetime, emit_size, vel, wind, turbulence, size, mat = nome do material no Blender…) vira um emissor
instanciado na GPU; a posição do EMPTY é o centro da emissão.

Limites: modificadores animados que não sejam armature/shape keys (ondas, geometry nodes no tempo) saem
congelados no 1º quadro em que o objeto aparece; nós de material arbitrários viram cor média; texto 3D vira
malha (troca de texto por quadro não é seguida).
"""
import bpy, sys, os, json, struct, math, runpy, subprocess, hashlib

PONTE_VERSAO = 3   # contrato com o pipeline: 2 = correções de materiais/acessórios (#61); 3 = segmentos, recibo.json, partículas
import mathutils

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)
from lampiao_translate import translate_node_tree, translate_modifiers
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
if not argv:
    raise SystemExit(__doc__)
SCRIPT = os.path.abspath(argv[0])
rest = argv[1:]
ours = rest[:rest.index('--')] if '--' in rest else rest
theirs = rest[rest.index('--') + 1:] if '--' in rest else []
opt = lambda k, d=None: ours[ours.index(k) + 1] if k in ours else d
OUT = os.path.abspath(opt('--out', 'lampiao_out'))
FRAMES_DIR = os.path.abspath(opt('--frames-dir', os.path.join(OUT, 'frames')))
MESH_DIR = os.path.join(OUT, 'malhas')
os.makedirs(MESH_DIR, exist_ok=True)
TEX_DIR = os.path.join(OUT, 'tex')
os.makedirs(TEX_DIR, exist_ok=True)

R = 5  # casas decimais no JSON
SEG_PREFIX = ['']   # prefixo dos GLB/texturas do segmento atual (nomes se repetem entre cenas depois de um reset)
SEGS = []           # segmentos já fechados: dict(scene=..., frames=[...])
rnd = lambda v: [round(float(x), R) for x in v]


def log(*a):
    print('[lampiao]', *a, flush=True)


# ---------------------------------------------------------------- estado da exportação
class St:
    base = None            # (w, h, fps) do 1º render
    objs = []              # objetos do lampião (dicts)
    by_key = {}            # (nome do objeto Blender, parte) → índice
    src = []               # por índice: (objeto Blender, tipo) para amostrar a cada quadro
    mats = {}              # nome → material do lampião
    mat_sig = {}           # nome → assinatura (para deltas por quadro)
    mesh_cache = {}        # assinatura da malha → arquivo .bin
    prev = {}              # índice → último estado emitido
    frames = []
    n = 0
    world = None
    post = None
    in_glb = set()         # objetos Blender exportados dentro de um GLB (não viram malha bruta)


# ---------------------------------------------------------------- materiais
def _img_path(img):
    if img is None:
        return None
    try:
        p = bpy.path.abspath(img.filepath_raw or img.filepath)
    except Exception:
        p = ''
    if p and os.path.isfile(p) and not img.packed_file and not img.is_dirty:
        return p
    safe = SEG_PREFIX[0] + ''.join(c if c.isalnum() else '_' for c in img.name)
    if img.packed_file is not None:     # bytes originais (PNG/JPEG/WEBP…) com a extensão certa
        data = bytes(img.packed_file.data)
        ext = '.png' if data[:4] == b'\x89PNG' else '.jpg' if data[:2] == b'\xff\xd8' else '.webp' if data[8:12] == b'WEBP' else '.bin'
        dst = os.path.join(TEX_DIR, safe + ext)
        if ext in ('.png', '.jpg') and not os.path.isfile(dst):
            open(dst, 'wb').write(data)
        if ext in ('.png', '.jpg'):
            return dst
    dst = os.path.join(TEX_DIR, safe + '.png')
    if not os.path.isfile(dst):
        try:   # imagem gerada/convertida: grava pelos pixels
            S = bpy.context.scene
            fmt, cm = S.render.image_settings.file_format, S.render.image_settings.color_mode
            S.render.image_settings.file_format = 'PNG'
            S.render.image_settings.color_mode = 'RGBA'
            img.save_render(dst, scene=S)
            S.render.image_settings.file_format, S.render.image_settings.color_mode = fmt, cm
        except Exception as e:
            log('aviso: textura', img.name, e)
            return None
    return dst


def _color_of(sock, depth=0):
    """(cor rgb, caminho da textura ou None) de um soquete de cor, seguindo nós simples."""
    if depth > 8:
        return (0.6, 0.6, 0.6), None
    if not sock.is_linked:
        v = sock.default_value
        try:
            return (v[0], v[1], v[2]), None
        except TypeError:
            return (float(v),) * 3, None
    n = sock.links[0].from_node
    t = n.type
    if t == 'TEX_IMAGE':
        return (1.0, 1.0, 1.0), _img_path(n.image)
    if t == 'RGB':
        v = n.outputs[0].default_value
        return (v[0], v[1], v[2]), None
    if t == 'VALTORGB':
        els = n.color_ramp.elements
        c = [sum(e.color[k] for e in els) / len(els) for k in range(3)]
        if n.color_ramp.interpolation == 'CONSTANT' and len(els) >= 2:
            c = list(els[-1].color[:3])   # cel: a faixa clara é a "cor" do objeto
        return tuple(c), None
    for nm in ('Color', 'A', 'Color1', 'Base Color', 'Image'):
        s = n.inputs.get(nm)
        if s is not None and s.type in ('RGBA', 'VECTOR', 'VALUE'):
            # MIX: média de A e B quando os dois são cores fixas
            if t in ('MIX', 'MIX_RGB'):
                a = n.inputs.get('A') or n.inputs.get('Color1')
                b = n.inputs.get('B') or n.inputs.get('Color2')
                if a is not None and b is not None:
                    ca, ta = _color_of(a, depth + 1)
                    cb, tb = _color_of(b, depth + 1)
                    return tuple((x + y) * 0.5 for x, y in zip(ca, cb)), ta or tb
            return _color_of(s, depth + 1)
    return (0.6, 0.6, 0.6), None


def _val(node, name, d):
    s = node.inputs.get(name)
    if s is None:
        return d
    if s.is_linked:
        return d
    try:
        return float(s.default_value)
    except TypeError:
        return d


def convert_mat(m):
    """Material do Blender → material do lampião (o essencial: cor, textura, rugosidade, metal, emissão, alfa, cel)."""
    d = dict(base=[0.6, 0.6, 0.6], rough=0.5, metal=0.0)
    if m is None:
        return d
    c = m.diffuse_color
    d['base'] = rnd(c[:3])
    if not m.node_tree:
        return d
    nt = m.node_tree
    out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None) or \
        next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'), None)
    if out is None or not out.inputs['Surface'].is_linked:
        return d
    sh = out.inputs['Surface'].links[0].from_node
    if sh.type == 'VALTORGB':      # cel/toon: Diffuse → ShaderToRGB → ColorRamp(CONSTANT)
        els = sh.color_ramp.elements
        d['base'] = rnd(els[-1].color[:3])
        d['rough'] = 1.0
        d['toon'] = max(2, len(els))
        return d
    cut = False
    if sh.type == 'MIX_SHADER':    # pega o lado "mais material"; Transparent + Fac ligado = recorte (cartões PNG)
        sides = [sh.inputs[k].links[0].from_node if sh.inputs[k].is_linked else None for k in (1, 2)]
        if any(x is not None and x.type == 'BSDF_TRANSPARENT' for x in sides) and sh.inputs[0].is_linked:
            src = sh.inputs[0].links[0].from_node
            if src.type == 'NEW_GEOMETRY':      # casca invertida de contorno (add_ink): vira o contorno de pós
                return dict(base=[0, 0, 0], _ink=True)
            cut = True
        pick = [x for x in sides if x is not None and x.type != 'BSDF_TRANSPARENT']
        if pick:
            sh = pick[-1]
    if cut:
        d['alpha_test'] = True
    if sh.type == 'EMISSION':
        col, tex = _color_of(sh.inputs['Color'])
        d.update(base=[0, 0, 0], emit=rnd(col), emit_k=round(_val(sh, 'Strength', 1.0), 4), unlit=True)
        if tex:
            d['emit_tex'] = tex
            if cut:
                d['albedo_tex'] = tex      # o recorte lê o alfa do albedo
        return d
    if sh.type in ('BSDF_PRINCIPLED', 'BSDF_DIFFUSE', 'BSDF_GLOSSY'):
        col, tex = _color_of(sh.inputs['Base Color'] if 'Base Color' in sh.inputs else sh.inputs['Color'])
        d['base'] = rnd(col)
        if tex:
            d['albedo_tex'] = tex
        d['rough'] = round(_val(sh, 'Roughness', 0.5), 4)
        d['metal'] = round(_val(sh, 'Metallic', 0.0), 4)
        if sh.type == 'BSDF_PRINCIPLED':
            ek = _val(sh, 'Emission Strength', 0.0)
            ec, et = _color_of(sh.inputs['Emission Color'])
            if ek > 0 and max(ec) > 0:
                d.update(emit=rnd(ec), emit_k=round(ek, 4))
                if et:
                    d['emit_tex'] = et
            a = sh.inputs.get('Alpha')
            if a is not None:
                if a.is_linked:
                    d['alpha_test'] = True     # cartões 2D (PNG com transparência)
                else:
                    d['alpha'] = round(float(a.default_value), 4)
            tw = _val(sh, 'Transmission Weight', 0.0)
            if tw > 0:
                d['transm'] = round(tw, 4)
            ior = _val(sh, 'IOR', 1.45)
            if abs(ior - 1.45) > 1e-4:
                d['ior'] = round(ior, 4)
            coat = _val(sh, 'Coat Weight', 0.0)
            if coat > 0:
                d['coat'] = round(coat, 4)
                d['coat_rough'] = round(_val(sh, 'Coat Roughness', 0.03), 4)
            sheen = _val(sh, 'Sheen Weight', 0.0)
            if sheen > 0:
                d['sheen'] = round(sheen, 4)
                st = sh.inputs.get('Sheen Tint')
                if st is not None and not st.is_linked:
                    try:
                        d['sheen_tint'] = rnd(st.default_value[:3])
                    except TypeError:
                        pass
            aniso = _val(sh, 'Anisotropic', 0.0)
            if aniso > 0:
                d['aniso'] = round(aniso, 4)
            sss = _val(sh, 'Subsurface Weight', 0.0)
            if sss > 0:
                d['sss'] = round(sss, 4)
                d['sss_radius'] = round(_val(sh, 'Subsurface Scale', 0.01), 5)
        translate_node_tree(sh, d, _img_path)
        # com grafo, o lampião ignora as texturas fixas: a cor-base vinda de imagem precisa entrar no grafo
        if d.get('out') and 'base' not in d['out'] and d.get('albedo_tex'):
            d.setdefault('nodes', {})['albedo_img'] = {'type': 'image', 'tex': 'albedo'}
            d['out']['base'] = 'albedo_img.color'
        return d
    if sh.type == 'BSDF_TRANSPARENT':
        d['alpha'] = 0.0
    return d


def mat_name(m):
    return m.name if m is not None else '__padrao'


def ensure_mat(m):
    nm = mat_name(m)
    if nm not in St.mats:
        St.mats[nm] = convert_mat(m)
        St.mat_sig[nm] = _mat_sig(St.mats[nm])
    return nm


def _mat_sig(d):
    return (tuple(d.get('base', ())), d.get('emit_k', 0.0), d.get('alpha', 1.0))


# ---------------------------------------------------------------- malhas
def write_raw(me, mat_index=None):
    """Triângulos da malha avaliada (espaço do objeto) → .bin; devolve o caminho relativo ou None."""
    me.calc_loop_triangles()
    uvl = me.uv_layers.active.data if me.uv_layers.active else None
    try:
        cn = me.corner_normals
    except AttributeError:
        cn = None
    verts = []
    idx = []
    seen = {}
    co = me.vertices
    for tri in me.loop_triangles:
        if mat_index is not None and tri.material_index != mat_index:
            continue
        for li, vi in zip(tri.loops, tri.vertices):
            p = co[vi].co
            n = cn[li].vector if cn is not None else co[vi].normal
            uv = uvl[li].uv if uvl is not None else (0.0, 0.0)
            key = (round(p.x, 5), round(p.y, 5), round(p.z, 5), round(n.x, 3), round(n.y, 3), round(n.z, 3), round(uv[0], 4), round(uv[1], 4))
            k = seen.get(key)
            if k is None:
                k = len(verts)
                seen[key] = k
                verts.append((p.x, p.y, p.z, n.x, n.y, n.z, uv[0], 1.0 - uv[1]))
            idx.append(k)
    if not idx:
        return None
    blob = struct.pack('<II', len(verts), len(idx)) + b''.join(struct.pack('<8f', *v) for v in verts) + struct.pack(f'<{len(idx)}I', *idx)
    h = hashlib.sha1(blob).hexdigest()[:16]
    rel = f'malhas/{h}.bin'
    p = os.path.join(OUT, rel)
    if not os.path.isfile(p):
        open(p, 'wb').write(blob)
    return rel


def _nested_arm(arm):
    """Armature presa (direta ou indiretamente) a outra armature: acessório importado (cabelo do Sketchfab) que
    o exportador glTF não posiciona certo dentro do GLB do personagem. Sai como malha fixa que segue o osso."""
    p = arm.parent if arm is not None else None
    while p is not None:
        if p.type == 'ARMATURE':
            return True
        p = p.parent
    return False


def _mesh_arm(ob):
    return next((m.object for m in ob.modifiers if m.type == 'ARMATURE' and m.object), None)


def _rigged(ob):
    """Objeto que precisa ir como GLB: armature, ou malha com shape keys / modificador armature."""
    if ob.type == 'ARMATURE':
        return not _nested_arm(ob)
    if ob.type == 'MESH' and _nested_arm(_mesh_arm(ob)) and not (ob.data.shape_keys and len(ob.data.shape_keys.key_blocks) > 1):
        return False
    if ob.type == 'MESH':
        if ob.data.shape_keys and len(ob.data.shape_keys.key_blocks) > 1:
            return True
        if any(m.type == 'ARMATURE' and m.object for m in ob.modifiers):
            return True
    return False


def export_glb(root, members):
    """Exporta `root` (+ filhos) em repouso, na origem, como GLB; devolve o caminho relativo."""
    safe = SEG_PREFIX[0] + ''.join(c if c.isalnum() else '_' for c in root.name)
    rel = f'malhas/{safe}.glb'
    path = os.path.join(OUT, rel)
    mw = root.matrix_world.copy()
    par = root.parent
    pose_pos = None
    vl = bpy.context.view_layer
    prev_sel = [o for o in vl.objects if o.select_get()]
    prev_act = vl.objects.active
    try:
        if par is not None:
            root.parent = None
        root.matrix_world = mathutils.Matrix.Identity(4)
        if root.type == 'ARMATURE':
            pose_pos = root.data.pose_position
            root.data.pose_position = 'REST'
        # shape keys em 0 na exportação (o peso vem por quadro)
        saved_sk = {}
        for o in members:
            if o.type == 'MESH' and o.data.shape_keys:
                for kb in o.data.shape_keys.key_blocks[1:]:
                    saved_sk[(o.name, kb.name)] = kb.value
                    kb.value = 0.0
        vl.update()
        for o in vl.objects:
            o.select_set(False)
        hidden = []
        for o in members:
            if o.name in vl.objects:
                if o.hide_get():
                    hidden.append(o)
                    o.hide_set(False)
                o.select_set(True)
        bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_animations=False,
                                  export_morph=True, export_skins=True, export_apply=False, export_yup=True,
                                  export_extras=False, export_cameras=False, export_lights=False)
        for o in hidden:
            o.hide_set(True)
        for o in members:
            if o.type == 'MESH' and o.data.shape_keys:
                for kb in o.data.shape_keys.key_blocks[1:]:
                    kb.value = saved_sk.get((o.name, kb.name), kb.value)
    finally:
        if pose_pos is not None:
            root.data.pose_position = pose_pos
        if par is not None:
            root.parent = par
        root.matrix_world = mw
        for o in vl.objects:
            o.select_set(False)
        for o in prev_sel:
            o.select_set(True)
        vl.objects.active = prev_act
        vl.update()
    return rel


# ---------------------------------------------------------------- visibilidade
def _coll_hidden(ob):
    for c in ob.users_collection:
        if c.hide_render:
            return True
    return False


def _alive_visible(ob):
    try:
        return visible(ob)
    except ReferenceError:
        return False


def visible(ob):
    if ob.hide_render or _coll_hidden(ob):
        return False
    vl = bpy.context.view_layer
    if ob.name not in vl.objects:
        return False
    return True


# ---------------------------------------------------------------- registro de objetos
def add_obj(d, key, ob, kind):
    St.by_key[key] = len(St.objs)
    St.objs.append(d)
    St.src.append((ob, kind))
    return St.by_key[key]


def register(ob, dg):
    if ob.name in St.in_glb:
        return
    if (ob.name, 0) in St.by_key:
        return
    if ob.type == 'LIGHT':
        L = ob.data
        d = dict(name=ob.name, kind='light', type=L.type, energy=float(L.energy), color=rnd(L.color),
                 hide=True, shadow=bool(getattr(L, 'use_shadow', True)))
        if L.type in ('POINT', 'SPOT'):
            d['size'] = round(float(L.shadow_soft_size), 5)
        if L.type == 'AREA':
            d['size'] = round(float(L.size), 5)
        if L.type == 'SPOT':
            d['spot'] = round(float(L.spot_size), 5)
            d['blend'] = round(float(L.spot_blend), 5)
        if L.type == 'SUN':
            d['size'] = round(float(L.angle), 5)
        add_obj(d, (ob.name, 0), ob, 'light')
        return
    if _rigged(ob):
        root = ob
        if ob.type == 'MESH':
            arm = next((m.object for m in ob.modifiers if m.type == 'ARMATURE' and m.object), None)
            if arm is not None:
                root = arm
            elif ob.parent and ob.parent.type == 'ARMATURE':
                root = ob.parent
        if (root.name, 0) in St.by_key:
            return
        members = [root] + [c for c in root.children_recursive if c.type in ('MESH', 'ARMATURE', 'EMPTY')
                            and not (c.type == 'ARMATURE' and _nested_arm(c))
                            and not (c.type == 'MESH' and _nested_arm(_mesh_arm(c)))]
        rel = export_glb(root, members)
        for m in members:
            St.in_glb.add(m.name)
            for mm in (m.material_slots or []):
                pass
        d = dict(name=root.name, kind='glb', path=rel, hide=True)
        add_obj(d, (root.name, 0), root, 'glb')
        St.src[-1] = (root, ('glb', [m for m in members if m.type == 'MESH']))
        return
    if ob.type == 'EMPTY' and ob.get('lampiao_particles'):
        # emissor de partículas do lampião (neve, chuva, poeira): instâncias na GPU em vez de centenas de malhas
        # paradas. A propriedade traz o ParticleSpec em JSON; "mat" é o nome de um material do Blender.
        spec = json.loads(ob['lampiao_particles'])
        if spec.get('mat'):
            spec['mat'] = ensure_mat(bpy.data.materials.get(spec['mat']))
        d = dict(name=ob.name, kind='particles', hide=True, **spec)
        add_obj(d, (ob.name, 0), ob, 'particles')
        return
    if ob.type not in ('MESH', 'CURVE', 'FONT', 'SURFACE', 'META'):
        return
    if ob.type == 'ARMATURE':
        return
    mats = [sl.material for sl in ob.material_slots]
    if mats and all(m is not None and convert_mat(m).get('_ink') for m in mats):
        St.ink = True
        St.by_key[(ob.name, 0)] = -1
        return
    ev = ob.evaluated_get(dg)
    try:
        me = ev.to_mesh()
    except RuntimeError:
        return
    if me is None:
        return
    try:
        nslots = max(1, len(ob.material_slots))
        for k in range(nslots):
            m = ob.material_slots[k].material if k < len(ob.material_slots) else None
            rel = write_raw(me, k if len(ob.material_slots) > 1 else None)
            if rel is None:
                continue
            if m is not None and convert_mat(m).get('_ink'):
                continue
            d = dict(name=ob.name if k == 0 else f'{ob.name}#{k}', kind='mesh', mesh=dict(prim='raw', path=rel),
                     mat=ensure_mat(m), hide=True, shadow=bool(getattr(ob, 'visible_shadow', True)))
            add_obj(d, (ob.name, k), ob, 'mesh')
    finally:
        ev.to_mesh_clear()


# ---------------------------------------------------------------- amostragem de um quadro
def trs(ob):
    loc, rot, sc = ob.matrix_world.decompose()
    e = rot.to_euler('XYZ')
    return rnd(loc), rnd((e.x, e.y, e.z)), rnd(sc)


def bones_of(arm):
    out = {}
    if arm.type != 'ARMATURE' or arm.pose is None:
        return out
    for pb in arm.pose.bones:
        mb = pb.matrix_basis
        if mb == mathutils.Matrix.Identity(4):
            continue
        l, q, s = mb.decompose()
        e = q.to_euler('XYZ')
        d = dict(rot=rnd((e.x, e.y, e.z)))
        if l.length > 1e-6:
            d['loc'] = rnd(l)
        if abs(s.x - 1) + abs(s.y - 1) + abs(s.z - 1) > 1e-5:
            d['scale'] = rnd(s)
        out[pb.name] = d
    return out


def morph_of(meshes):
    out = {}
    for o in meshes:
        sk = o.data.shape_keys
        if not sk:
            continue
        for kb in sk.key_blocks[1:]:
            out[kb.name] = round(float(kb.value), 4)
    return out


def camera_state(S):
    cam = S.camera
    if cam is None:
        return None
    mw = cam.matrix_world
    pos = mw.translation
    fwd = -(mw.to_3x3() @ mathutils.Vector((0, 0, 1)))
    cd = cam.data
    dist = 10.0
    c = dict(pos=rnd(pos), lens=round(cd.lens * 36.0 / max(cd.sensor_width, 1e-3), 4),
             clip=[round(cd.clip_start, 4), round(cd.clip_end, 2)])
    if cd.dof.use_dof:
        if cd.dof.focus_object is not None:
            dist = max((cd.dof.focus_object.matrix_world.translation - pos).dot(fwd), 0.05)
        else:
            dist = max(cd.dof.focus_distance, 0.05)
        c['fstop'] = round(cd.dof.aperture_fstop, 3)
        c['focus'] = round(dist, 4)
    c['target'] = rnd(pos + fwd * dist)
    return c


def world_state(S):
    """(cor, força, hdri, cor só-câmera) do mundo."""
    w = S.world
    col, strength, hdr, camc = [0.05, 0.05, 0.05], 1.0, None, None
    if w is not None:
        col = list(w.color[:3])
        if w.node_tree:
            nt = w.node_tree
            out = next((n for n in nt.nodes if n.type == 'OUTPUT_WORLD' and n.is_active_output), None) or \
                next((n for n in nt.nodes if n.type == 'OUTPUT_WORLD'), None)
            bg = None
            if out is not None and out.inputs['Surface'].is_linked:
                top = out.inputs['Surface'].links[0].from_node
                if top.type == 'MIX_SHADER' and top.inputs[0].is_linked and top.inputs[0].links[0].from_node.type == 'LIGHT_PATH' \
                        and top.inputs[0].links[0].from_socket.name == 'Is Camera Ray':
                    a = top.inputs[1].links[0].from_node if top.inputs[1].is_linked else None
                    b = top.inputs[2].links[0].from_node if top.inputs[2].is_linked else None
                    if b is not None and b.type == 'BACKGROUND':
                        cc, _ = _color_of(b.inputs['Color'])
                        camc = [c * _val(b, 'Strength', 1.0) for c in cc]
                    bg = a if a is not None and a.type == 'BACKGROUND' else None
                elif top.type == 'BACKGROUND':
                    bg = top
            if bg is None:
                bg = next((n for n in nt.nodes if n.type == 'BACKGROUND'), None)
            if bg is not None:
                s = bg.inputs['Color']
                if s.is_linked and s.links[0].from_node.type == 'TEX_ENVIRONMENT':
                    hdr = _img_path(s.links[0].from_node.image)
                    col = [1.0, 1.0, 1.0]
                else:
                    col, _ = _color_of(s)
                strength = _val(bg, 'Strength', 1.0)
    return col, strength, hdr, camc


def sample(S, out_path, dg):
    for ob in S.objects:
        register(ob, dg)
    f = St.n
    St.n += 1
    rx = int(S.render.resolution_x * S.render.resolution_percentage / 100)
    ry = int(S.render.resolution_y * S.render.resolution_percentage / 100)
    fps = S.render.fps / max(S.render.fps_base, 1e-6)
    if St.base is None:
        St.base = (rx, ry, fps)
        col, strength, hdr, camc = world_state(S)
        St.world = dict(color=rnd([c * strength for c in col]) if not hdr else rnd(col))
        if hdr:
            St.world['hdr'] = hdr
        if camc is not None:
            St.world['cam_color'] = rnd(camc)
        look = S.view_settings.look or ''
        mb = float(S.render.motion_blur_shutter) if S.render.use_motion_blur else 0.0
        vt = S.view_settings.view_transform
        lk = {'AgX - Punchy': 'agx_punchy', 'AgX - Medium High Contrast': 'agx_medium_high_contrast',
              'AgX - High Contrast': 'agx_high_contrast', 'AgX - Medium Low Contrast': 'agx_medium_low_contrast',
              'AgX - Low Contrast': 'agx_low_contrast'}.get(look, 'agx')
        if vt == 'Standard':
            lk = 'standard'
        elif vt == 'Khronos PBR Neutral':
            lk = 'khronos_neutral'     # mantém o matiz de cores saturadas e emissões (AgX lava amarelo para bege)
        elif vt != 'AgX':
            log(f'aviso: view transform {vt} sem LUT; usando AgX')
        lk = os.environ.get('LAMPIAO_LOOK', lk)   # ex.: LAMPIAO_LOOK=khronos_neutral sem mexer na cena do Blender
        St.post = dict(bloom=0.0, look=lk,
                       motion_blur=float(os.environ.get('LAMPIAO_MB', mb)), mb_samples=int(os.environ.get('LAMPIAO_MB_N', 5)))
        St.world_strength = strength if hdr else 1.0
    if getattr(St, 'ink', False) and not St.post.get('outline'):
        St.post.update(outline=0.08, outline_px=1.5, outline_color=[0.11, 0.086, 0.078])
    fr = dict(f=f, out=out_path, t=round(S.frame_current / fps, 5))
    if (rx, ry) != St.base[:2]:
        fr['width'], fr['height'] = rx, ry
    c = camera_state(S)
    if c is not None:
        fr['cam'] = c
    env = dict(exposure=round(S.view_settings.exposure, 4))
    _, strength, _, camc = world_state(S)
    if St.world.get('hdr'):
        env['world'] = round(strength, 4)
    if camc is not None:
        env['cam_color'] = rnd(camc)
    pe = getattr(St, 'prev_env', {})
    d = {k: v for k, v in env.items() if pe.get(k) != v}
    St.prev_env = env
    if d:
        fr['env'] = d
    sets = {}
    for i, (ob, kind) in enumerate(St.src):
        try:
            ob.name
        except ReferenceError:      # objeto apagado pelo script
            st = dict(hide=True)
        else:
            if isinstance(kind, tuple) and kind[0] == 'glb':   # armature não renderiza; valem as malhas dela
                vis = any(_alive_visible(m) for m in kind[1]) if kind[1] else visible(ob)
            else:
                vis = visible(ob)
            st = dict(hide=not vis)
            if vis:
                st['loc'], st['rot'], st['scale'] = trs(ob)
                if kind == 'light':
                    st['energy'] = round(float(ob.data.energy), 4)
                elif isinstance(kind, tuple) and kind[0] == 'glb':
                    b = bones_of(ob)
                    if b:
                        st['bones'] = b
                    mph = morph_of(kind[1])
                    if mph:
                        st['morph'] = mph
        pv = St.prev.get(i, {})
        d = {k: v for k, v in st.items() if pv.get(k) != v}
        if d:
            sets[str(i)] = d
            pv.update(d)
            St.prev[i] = pv
    if sets:
        fr['set'] = sets
    # materiais que mudam (emissão animada, cor, alfa)
    md = {}
    for nm in list(St.mats):
        m = bpy.data.materials.get(nm)
        if m is None:
            continue
        d = convert_mat(m)
        sig = _mat_sig(d)
        if sig != St.mat_sig[nm]:
            St.mat_sig[nm] = sig
            md[nm] = dict(base=d.get('base'), emit_k=d.get('emit_k', 0.0), alpha=d.get('alpha', 1.0))
    if md:
        fr['mat'] = md
    St.frames.append(fr)


def fake_render(*a, **k):
    S = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    if k.get('animation'):
        for fnum in range(S.frame_start, S.frame_end + 1, S.frame_step):
            S.frame_set(fnum)
            p = bpy.path.abspath(S.render.frame_path(frame=fnum))
            sample(S, _out_name(p), dg)
        return {'FINISHED'}
    sample(S, _out_name(bpy.path.abspath(S.render.filepath)), bpy.context.evaluated_depsgraph_get())
    return {'FINISHED'}


# JPEG 1×1 válido: o script pode conferir/hashear o arquivo logo depois do "render"
_JPEG1 = bytes.fromhex('ffd8ffe000104a46494600010100000100010000ffdb004300080606070605080707070909080a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20242e2720222c231c1c2837292c30313434341f27393d38323c2e333432ffc0000b080001000101011100ffc4001f0000010501010101010100000000000000000102030405060708090a0bffc400b5100002010303020403050504040000017d01020300041105122131410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9faffda0008010100003f00fbd3ffd9')
PROVISORIOS = []


def _out_name(p):
    """Guarda o caminho pedido pelo script (e deixa ali um JPEG provisório se não houver arquivo);
    o destino final sai em _final_out()."""
    p = p or os.path.join(OUT, f'f{St.n:04d}')
    if not os.path.splitext(p)[1]:
        p += '.jpg'
    if not os.path.exists(p):
        try:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, 'wb').write(_JPEG1)
            PROVISORIOS.append(p)
        except OSError:
            pass
    return p


def _final_out(frames):
    """Mesmo nome de arquivo que o script pediu, sempre .jpg, dentro de FRAMES_DIR; se o script grava em várias
    pastas (uma por cena), mantém o nome da pasta como subpasta."""
    if '--no-lugar' in ours:       # quadros reais exatamente onde o script pediu (só .jpg)
        for fr in frames:
            fr['out'] = os.path.splitext(fr['out'])[0] + '.jpg'
        return
    dirs = {os.path.dirname(fr['out']) for fr in frames}
    for fr in frames:
        b = os.path.splitext(os.path.basename(fr['out']))[0] + '.jpg'
        sub = os.path.basename(os.path.dirname(fr['out'])) if len(dirs) > 1 else ''
        fr['out'] = os.path.join(FRAMES_DIR, sub, b) if sub else os.path.join(FRAMES_DIR, b)


def _segmento_atual():
    w, h, fps = St.base
    scene = dict(version=1, width=w, height=h, ss=int(os.environ.get('LAMPIAO_SS', '2')), fps=fps, quality=93,
                 world=St.world, materials=St.mats, objects=St.objs, post=St.post)
    return dict(scene=scene, frames=St.frames)


def _flush():
    """Fecha o segmento atual (se tem quadros) e zera o estado para a próxima cena; o cache de malhas (por
    conteúdo) continua valendo."""
    if St.frames:
        SEGS.append(_segmento_atual())
        log(f'segmento {len(SEGS)}: {len(St.frames)} quadros, {len(St.objs)} objetos')
    St.base, St.world, St.post = None, None, None
    St.objs, St.by_key, St.src, St.mats, St.mat_sig, St.prev, St.frames = [], {}, [], {}, {}, {}, []
    St.n = 0
    St.in_glb = set()
    St.prev_env = {}
    St.ink = False
    SEG_PREFIX[0] = f's{len(SEGS):02d}_' if SEGS else ''


def _antes_de_zerar(orig):
    def f(*a, **k):
        _flush()
        return orig(*a, **k)
    return f


# ---------------------------------------------------------------- troca o render e roda o script
_ops = bpy.ops
_orig_ga = _ops.__getattr__


def _ga(name):
    m = _orig_ga(name)
    if name == 'render':
        m.render = fake_render
    elif name == 'wm':
        for op in ('read_factory_settings', 'read_homefile', 'open_mainfile'):
            setattr(m, op, _antes_de_zerar(getattr(m, op)))
    return m


_ops.__getattr__ = _ga

sys.argv = [bpy.app.binary_path, '-b', '-P', SCRIPT, '--', *theirs]
sys.path.insert(0, os.path.dirname(SCRIPT))
code = 0
SO_EXPORTAR = '--so-exportar' in ours
falhou = False
try:
    runpy.run_path(SCRIPT, run_name='__main__')
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else 0
except Exception:
    import traceback
    traceback.print_exc()
    code = 1
    falhou = True
_ops.__getattr__ = _orig_ga

# falha numa cena: sem segmento completo antes dela, como antes só exporta o que coletou; com segmentos já
# fechados (cenas anteriores completas), renderiza esses e descarta o interrompido
renderizar = not SO_EXPORTAR and (not falhou or bool(SEGS))
if falhou:
    log('o script falhou; ' + ('renderizando só as cenas completas' if renderizar else 'gravando os quadros já coletados (sem renderizar)'))
if St.frames:
    if falhou and SEGS:
        log(f'segmento interrompido pela falha ({len(St.frames)} quadros) não é renderizado')
    else:
        SEGS.append(_segmento_atual())
if not SEGS:
    log('nenhum quadro pedido pelo script')
    raise SystemExit(code or 1)

nomes = []
for k, sg in enumerate(SEGS):
    _final_out(sg['frames'])
    suf = '' if len(SEGS) == 1 else f'-{k + 1:02d}'
    sp, fp = os.path.join(OUT, f'scene{suf}.json'), os.path.join(OUT, f'frames{suf}.jsonl')
    json.dump(sg['scene'], open(sp, 'w'), separators=(',', ':'))
    with open(fp, 'w') as fh:
        for fr in sg['frames']:
            fh.write(json.dumps(fr, separators=(',', ':')) + '\n')
    nomes.append((sp, fp))
    log(f"{len(sg['frames'])} quadros, {len(sg['scene']['objects'])} objetos, {len(sg['scene']['materials'])} materiais → {sp}")
if len(SEGS) > 1:
    json.dump([dict(scene=os.path.basename(a), frames=os.path.basename(b)) for a, b in nomes],
              open(os.path.join(OUT, 'segmentos.json'), 'w'), indent=1)

if renderizar:
    binp = opt('--bin') or os.environ.get('LAMPIAO_BIN') or os.path.join(AQUI, '..', 'target', 'release', 'lampiao')
    os.makedirs(FRAMES_DIR, exist_ok=True)
    recibo = {}
    for sp, fp in nomes:
        pr = subprocess.Popen([binp, 'render', sp, fp, '--out', FRAMES_DIR, '--hash'], stderr=subprocess.PIPE, text=True)
        for linha in pr.stderr:
            if linha.startswith('{"ev":"frame_out"'):
                try:
                    ev = json.loads(linha)
                    recibo[os.path.abspath(ev['path'])] = ev['sha256']
                    continue
                except (ValueError, KeyError):
                    pass
            sys.stderr.write(linha)
        code = code or pr.wait()
    if recibo:
        json.dump(recibo, open(os.path.join(OUT, 'recibo.json'), 'w'), indent=0, sort_keys=True)
sys.exit(code)
