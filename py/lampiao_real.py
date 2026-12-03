"""Substituto do `real.py` (motor Cycles do O Último Fósforo) com a MESMA API, mas que grava a cena para o lampião.
Os `cenas_real.py` rodam sem mudança: `python3 rodar.py <cenas_real.py> --out <pasta> -- --mode long [--qa] [--capa]`."""
import json, math, os, random, struct, sys
import lampiao_bpy as bpy
from lampiao_bpy import Obj, Vec, OBJS, REC, mapply, minv_rigid, mmul, mat4, euler_mat

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
arg = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
MODE = arg('--mode', 'long'); SHORT = MODE == 'short'
QA, CAPA, DRY = '--qa' in argv, '--capa' in argv, '--dry' in argv
FPS = 24 if SHORT else 20
SPP = int(arg('--spp', '32'))
MESHY = os.environ.get('MESHY_DIR', os.path.expanduser('~/Documents/Projetos/escola/meshy'))
TEX = MESHY + '/texturas'
rad = math.radians
G, SETS, RAIN = {}, {}, []
S = None
OUT_DIR = os.environ.get('LAMPIAO_OUT', 'lampiao_out')


def ease(x):
    x = max(0.0, min(1.0, x)); return x * x * (3 - 2 * x)


class _Scene:
    def frame_set(self, f): pass


def init(script_file):
    global S
    ROOT = os.path.dirname(os.path.abspath(script_file)); G['ROOT'] = ROOT
    if SHORT:
        G['meta'] = json.load(open(f'{ROOT}/short/meta.json'))
        TOTAL = int(round(G['meta']['dur'] * FPS)); RX, RY = 720, 1280
    else:
        G['TL'] = json.load(open(f'{ROOT}/longo/timeline.json'))
        TOTAL = int(round(G['TL']['total_dur'] * FPS)); RX, RY = 1280, 720
    if QA:
        RX, RY = (360, 640) if SHORT else (640, 360)
    RX = int(arg('--w', RX)); RY = int(arg('--h', RY))
    G.update(TOTAL=TOTAL, OUT=OUT_DIR, F0=int(arg('--start', '0')), F1=min(int(arg('--end', str(TOTAL))), TOTAL), RX=RX, RY=RY)
    S = _Scene(); G['S'] = S
    G['hdr'] = os.path.join(os.path.dirname(os.path.abspath(script_file)), '..', 'dikhololo_night_2k.hdr')
    G['env'] = dict(world=0.1, exposure=0.9, dawn=0.0, env_rot=0.0)
    cam = Obj('cam'); G['cam'] = cam
    return G


def link(o, parent=None):
    if parent:
        o.parent = parent
    return o


def group(name, parent=None):
    return link(Obj(name), parent)


def new_set(name, world=0.1, exposure=0.9, dawn=0.0, env_rot=0.0, fog=None):
    g = group('SET_' + name); SETS[name] = dict(g=g, world=world, exposure=exposure, dawn=dawn, env_rot=env_rot)
    return g


# ---------------------------------------------------------------- materiais
def _mat(name, **spec):
    m = bpy.data.materials.new(name); m.spec.update(spec)
    return m


def img_mat(name, base, scale=1.0, rough=0.9, wet=0.0, tint=(1, 1, 1), bump=0.6, box=False):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = _mat(name, albedo_tex=f'{TEX}/{base}_albedo.jpg', bump_tex=f'{TEX}/{base}_bump.jpg', tex_scale=scale, wet=wet,
             tint=list(tint), bump=bump, box=box)
    m.bsdf.inputs['Roughness']._v = rough
    return m


def pbr(name, col, rough=0.8, emit=None, k=0.0, ss=0.0, metal=0.0, alpha=1.0, transm=0.0):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = _mat(name); i = m.bsdf.inputs
    i['Base Color']._v = (*col, 1); i['Roughness']._v = rough; i['Metallic']._v = metal
    if emit:
        i['Emission Color']._v = (*emit, 1); i['Emission Strength']._v = k
    i['Alpha']._v = alpha; i['Transmission Weight']._v = transm
    return m


def emis(name, col, k):
    return pbr(name, (0, 0, 0), 1.0, emit=col, k=k)


def plaster(name, col):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = _mat(name, plaster=list(col)); m.bsdf.inputs['Roughness']._v = 0.92
    return m


# ---------------------------------------------------------------- geometria
def _mesh(name, prim, loc, mat, parent, rot=(0, 0, 0), scale=(1, 1, 1)):
    o = Obj(name, 'mesh', spec={'mesh': prim})
    o.location = loc; o.rotation_euler = rot; o.scale = scale
    if mat:
        o.data.materials.append(mat)
    return link(o, parent)


def box(name, size, loc, mat, parent=None, rot=(0, 0, 0), bevel=0.01):
    return _mesh(name, {'prim': 'box', 'size': list(size)}, loc, mat, parent, rot)


def plane(name, size, loc, mat, parent=None, rot=(0, 0, 0), sub=0):
    return _mesh(name, {'prim': 'plane', 'size': list(size)}, loc, mat, parent, rot)


def cyl(name, r, h, loc, mat, parent=None, rot=(0, 0, 0), v=12, r2=None):
    return _mesh(name, {'prim': 'cyl', 'r': r, 'r2': r if r2 is None else r2, 'h': h, 'v': v}, loc, mat, parent, rot)


def sphere(name, r, loc, mat, parent=None, scale=(1, 1, 1), segs=24):
    return _mesh(name, {'prim': 'sphere', 'r': r, 'segs': segs}, loc, mat, parent, scale=scale)


def light(kind, name, loc, energy, col=(1, 1, 1), parent=None, rot=(0, 0, 0), size=0.1, spot=45, blend=0.4):
    o = Obj(name, 'light'); d = bpy.LightData(o, kind, energy); o.data = d; d.color = col
    if kind in ('POINT', 'SPOT'):
        d.shadow_soft_size = size
    if kind == 'SPOT':
        d.spot_size = rad(spot); d.spot_blend = blend
    if kind == 'AREA':
        d.size = size
    if kind == 'SUN':
        d.angle = rad(size)
    o.location = loc; o.rotation_euler = rot
    return link(o, parent)


# --- GLB: caixa (para normalizar como o import_asset do Blender: base no chão, centro em XY, maior lado = altura)
_BBOX = {}


def _q2m(q):
    x, y, z, w = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def glb_bbox(path):
    if path in _BBOX:
        return _BBOX[path]
    with open(path, 'rb') as f:
        head = f.read(12); ln, kind = struct.unpack('<II', f.read(8))
        js = json.loads(f.read(ln))
    acc = js.get('accessors', []); meshes = js.get('meshes', []); nodes = js.get('nodes', [])
    C = [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]      # Y-up → Z-up
    lo = [1e9] * 3; hi = [-1e9] * 3

    def node_m(n):
        if 'matrix' in n:
            a = n['matrix']; return [[a[c * 4 + r] for c in range(4)] for r in range(4)]
        t = n.get('translation', [0, 0, 0]); s = n.get('scale', [1, 1, 1]); R = _q2m(n.get('rotation', [0, 0, 0, 1]))
        return [[R[i][0] * s[0], R[i][1] * s[1], R[i][2] * s[2], t[i]] for i in range(3)] + [[0, 0, 0, 1]]

    def walk(ni, M):
        n = nodes[ni]; M = mmul(M, node_m(n))
        if 'mesh' in n:
            for p in meshes[n['mesh']]['primitives']:
                a = acc[p['attributes']['POSITION']]; mn, mx = a['min'], a['max']
                for cx in (mn[0], mx[0]):
                    for cy in (mn[1], mx[1]):
                        for cz in (mn[2], mx[2]):
                            q = mapply(M, (cx, cy, cz))
                            for k in range(3):
                                lo[k] = min(lo[k], q[k]); hi[k] = max(hi[k], q[k])
        for c in n.get('children', []):
            walk(c, M)
    sc = js.get('scenes', [{}])[js.get('scene', 0)]
    for ni in sc.get('nodes', range(len(nodes))):
        walk(ni, C)
    _BBOX[path] = (lo, hi)
    return lo, hi


def model(name, objname, height, loc=(0, 0, 0), rz=0.0, parent=None, front=0.0, flame=None):
    """Modelo do acervo (meshy/fosforo/<name>.glb), apoiado no chão com altura `height` (m)."""
    path = os.path.join(MESHY, 'fosforo', name + '.glb')
    lo, hi = glb_bbox(path)
    sz = [hi[k] - lo[k] for k in range(3)]
    s = height / max(sz[2], sz[0], sz[1], 1e-4)
    c = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2])
    h = group(objname + '_H', parent); h.location = loc; h.rotation_euler = (0, 0, rz + front)
    inner = group('SM_' + objname, h); inner.scale = (s, s, s); inner.location = (-c[0] * s, -c[1] * s, -c[2] * s)
    g = Obj(objname + '_glb', 'glb', spec={'path': path}); link(g, inner)
    if flame:
        g.spec['flame'] = flame; g.emit_k = 0.0
    h._glb = g; h._zext = sz[2] * s
    return h


def fog_box(name, size, loc, parent, dens=(0.006, 0.04), col=(0.7, 0.76, 0.85), aniso=0.5):
    o = Obj(name, 'fog', spec={'size': list(size), 'dens': list(dens), 'col': list(col), 'aniso': aniso, 'noise': 0.08})
    o.location = loc; o.visible_shadow = False
    return link(o, parent)


def forest(p, parent, n=110, x0=4.2, spread=22, y0=-8, y1=90, seed=7):
    rng = random.Random(seed); bark = pbr('m_casca', (0.05, 0.043, 0.04), 0.95)
    for i in range(n):
        side = -1 if i % 2 else 1
        x = side * (x0 + rng.random() ** 1.6 * spread); y = y0 + rng.random() * (y1 - y0); h = 6 + rng.random() * 10
        r0 = 0.1 + rng.random() * 0.22
        cyl(f'{p}_tr{i}', r0, h, (x, y, h / 2), bark, parent, rot=(rng.uniform(-0.07, 0.07), rng.uniform(-0.07, 0.07), 0), r2=r0 * 0.25, v=10)
        for k in range(rng.randint(2, 5)):
            z = h * rng.uniform(0.35, 0.92); a = rng.uniform(0, 6.28); ln = rng.uniform(0.8, 2.4); up = rng.uniform(0.5, 1.2)
            cyl(f'{p}_tr{i}_g{k}', 0.045, ln, (x + math.cos(a) * ln * 0.45, y + math.sin(a) * ln * 0.45, z + ln * 0.25), bark, parent,
                rot=(up * math.sin(a), -up * math.cos(a), 0), r2=0.012, v=6)


def grass(p, parent, size, loc, count=60000, tint=(0.25, 0.3, 0.2)):
    g = plane(p, size, loc, img_mat('m_grama', 'grama', 30, rough=0.95, tint=tint), parent)
    cap = pbr('m_capim', (0.07, 0.08, 0.04), 0.7)
    o = Obj(p + '_capim', 'grass', spec={'size': list(size), 'count': count, 'length': 0.3, 'radius': 0.012})
    o.data = bpy.MeshData(o); o.data.materials.append(cap)
    link(o, g)
    return g


def rain(p, parent, n, area, speed=9.0, col=(0.6, 0.66, 0.78)):
    """Riscos de chuva: um objeto só com todas as gotas; a queda é calculada no lampião a partir do tempo."""
    rng = random.Random(len(RAIN) + 3)
    x0, x1, y0, y1, h = area
    drops = [[rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0, h), h, speed] for _ in range(n)]
    o = Obj(p + '_chuva', 'rain', spec={'drops': [[round(a, 4) for a in d] for d in drops]})
    o.data = bpy.MeshData(o); o.data.materials.append(pbr('m_gota', col, 0.15))
    link(o, parent); RAIN.append(o)


def step_rain(t):
    G['t'] = t


def flame_mat_on_hand(hand_root, k_emit=28.0):
    return []


def match_hand(name, height, loc, rz, parent, energy=8.0):
    h = model('mao_fosforo', name, height, loc, rz, parent, flame=[0.62, 0.85, 0.78, 0.84])
    k = h._zext
    tip_l = (-0.15 * k, 0.0, 0.93 * k)
    tip = mapply(h.matrix_world, tip_l)
    lt = light('POINT', name + '_lt', tip_l, energy, (1.0, 0.55, 0.22), parent=h, size=0.012)
    inv = minv_rigid(h.matrix_world)
    glow = light('POINT', name + '_glow', mapply(inv, tip + Vec((0.1, 0.25, 0.05))), energy * 1.6, (1.0, 0.5, 0.2), parent=h, size=0.25)
    g = h._glb

    def setf(on, t=0.0):
        n = 0.82 + 0.12 * math.sin(t * 23.0) + 0.06 * math.sin(t * 37.0)
        g.emit_k = 28.0 * on
        if REC['cur'] is not None:
            REC['dirty'].add(g)
        lt.data.energy = energy * on * n; glow.data.energy = energy * 1.6 * on * n
    return dict(h=h, set=setf, tip=tip)


def show(g, on):
    g.hide_render = not on
    for c in g.children_recursive:
        c.hide_render = not on


# ---------------------------------------------------------------- exportação
def _export_scene(path, rx, ry, ss):
    mats = {}
    objs = []
    for o in OBJS:
        if o is G['cam']:
            d = {'name': o.name, 'kind': 'empty'}
        else:
            d = {'name': o.name}
            mat = None
            if o.data is not None and hasattr(o.data, 'materials') and o.data.materials:
                mat = o.data.materials[0]
                if mat.name not in mats:
                    mats[mat.name] = mat.export()
            if o.kind == 'mesh':
                d.update(kind='mesh', mesh=o.spec['mesh'])
            elif o.kind == 'glb':
                d.update(kind='glb', path=o.spec['path'])
                if 'flame' in o.spec:
                    d.update(flame=o.spec['flame'], emit_k=o.emit_k or 0.0)
            elif o.kind == 'light':
                L = o.data
                d.update(kind='light', type=L.type, energy=L._energy, color=list(L.color),
                         size=(L.size if L.type == 'AREA' else (L.angle if L.type == 'SUN' else L.shadow_soft_size)),
                         spot=L.spot_size, blend=L.spot_blend)
            elif o.kind == 'fog':
                d.update(kind='fog', **o.spec)
            elif o.kind == 'grass':
                d.update(kind='grass', **o.spec)
            elif o.kind == 'rain':
                d.update(kind='rain', **o.spec)
            elif o.kind == 'text':
                c = o.data
                d.update(kind='text', body=c._body, size=c.size, align_x=c.align_x, align_y=c.align_y,
                         font=(c.font.filepath if c.font else None))
                if c.materials:
                    mat = c.materials[0]
                    if mat.name not in mats:
                        mats[mat.name] = mat.export()
            else:
                d['kind'] = 'empty'
            if mat is not None or (o.kind == 'text' and o.data.materials):
                d['mat'] = (mat or o.data.materials[0]).name
        if o.parent is not None:
            d['parent'] = o.parent.id
        d.update(loc=list(o._loc), rot=list(o._rot), scale=list(o._scale), hide=o._hide)
        objs.append(d)
    # materiais usados só em trocas por quadro (ex.: vidro embaçado) também entram
    for name, m in bpy.data.materials.items():
        mats.setdefault(name, m.export())
    sc = dict(version=1, width=rx, height=ry, ss=ss, fps=FPS, quality=93,
              world=dict(hdr=os.path.abspath(G['hdr']), color=[0.02, 0.03, 0.05], dawn_color=[0.55, 0.62, 0.72]),
              materials=mats, objects=objs,
              post=dict(bloom=float(os.environ.get('LAMPIAO_BLOOM', 0.0)), bounce=float(os.environ.get('LAMPIAO_BOUNCE', 0.02)), fog_border_dark=os.environ.get('LAMPIAO_FOG_BORDA', '1') == '1',
                        # real.py pede motion_blur_shutter 0.4 fora do QA (no Cycles não tinha efeito: sem keyframes);
                        # aqui o borrão sai de verdade, interpolando o estado entre quadros. LAMPIAO_MB=0 desliga.
                        motion_blur=0.0 if (QA or CAPA) else float(os.environ.get('LAMPIAO_MB', 0.4)),
                        mb_samples=int(os.environ.get('LAMPIAO_MB_N', 5))))
    json.dump(sc, open(path, 'w'), separators=(',', ':'))


def run(CH, animate, vin, mapa=None, capa_ci=0, capa_frac=0.45, overlays=None):
    """Mesma lógica de cortes/câmera/tempos do real.py; em vez de renderizar, grava scene.json + frames.jsonl."""
    cam, TOTAL = G['cam'], G['TOTAL']
    VINF = TAILF = 0
    if not SHORT:
        VINF = int(round(G['TL']['vin'] * FPS)); TAILF = int(round(G['TL']['tail'] * FPS))
    SEGS = []
    if SHORT:
        ini = [int(round(t * FPS)) for t in G['meta']['frases']]; ini[0] = 0
        for k in range(len(ini)):
            ci = mapa[min(k, len(mapa) - 1)]
            a, b = ini[k], (ini[k + 1] if k + 1 < len(ini) else TOTAL)
            if SEGS and SEGS[-1][0] == ci:
                SEGS[-1] = (ci, SEGS[-1][1], b)
            else:
                SEGS.append((ci, a, b))
    else:
        for c in G['TL']['chapters']:
            SEGS.append((c['ch'] - 1, int(round(c['start'] * FPS)), int(round(c['end'] * FPS))))
        SEGS[-1] = (SEGS[-1][0], SEGS[-1][1], TOTAL)
    G['SEGS'] = SEGS
    os.makedirs(OUT_DIR, exist_ok=True)
    if overlays is not None:
        json.dump(dict(fps=FPS, total=TOTAL, segs=SEGS, items=overlays), open(f'{OUT_DIR}/overlays_{MODE}.json', 'w'),
                  ensure_ascii=False, indent=1)
    st = {'cam': None, 'set': None}

    def seg_of(f):
        for ci, a, b in SEGS:
            if a <= f < b:
                return ci, a, b
        return SEGS[-1]

    def apply_set(name):
        if st['set'] != name:
            for k, d in SETS.items():
                show(d['g'], k == name)
            st['set'] = name
        d = SETS[name]
        G['env'] = dict(world=d['world'], exposure=d['exposure'], dawn=d['dawn'], env_rot=rad(d['env_rot']))

    def put_cam(c, t, lens, sec):
        st['cam'] = dict(pos=[round(c[0] + 0.012 * math.sin(sec * 1.7), 5), round(c[1] + 0.01 * math.sin(sec * 1.1), 5),
                              round(c[2] + 0.008 * math.sin(sec * 2.3), 5)], target=[round(a, 5) for a in t], lens=lens)

    def frame_state(f):
        if VINF and (f < VINF or f >= TOTAL - TAILF):
            fim = f >= TOTAL - TAILF
            sec = (f - (TOTAL - TAILF)) / FPS if fim else f / FPS
            apply_set(vin['set'])
            c, t, lens = vin['cam']; put_cam(c, t, lens, sec)
            vin['animate'](sec, fim)
            return -1
        ci, a, b = seg_of(f)
        sec = (f - a) / FPS
        ch = CH[ci]; apply_set(ch['set'])
        cams = ch['cams']; n = 1 if SHORT else min(3, len(cams))
        a2 = max(a, VINF); b2 = min(b, TOTAL - TAILF) if TAILF else b
        k = min(n - 1, int((f - a2) * n / max(1, b2 - a2)))
        ka, kb = a2 + (b2 - a2) * k // n, a2 + (b2 - a2) * (k + 1) // n
        u = ease((f - ka) / max(1, kb - ka - 1))
        shot = cams[(SEGS.index((ci, a, b)) + k) % len(cams)] if not SHORT else cams[SEGS.index((ci, a, b)) % len(cams)]
        c0, c1, t0, t1, lens = shot
        put_cam([c0[i] + (c1[i] - c0[i]) * u for i in range(3)], [t0[i] + (t1[i] - t0[i]) * u for i in range(3)], lens, sec)
        step_rain(f / FPS)
        animate(ci, sec, (f - a) / max(1, b - a - 1))
        return ci

    G['frame_state'] = frame_state
    # quais quadros
    rx, ry, ss = G['RX'], G['RY'], int(os.environ.get('LAMPIAO_SS', '2'))
    extra = {}
    if CAPA:
        ci, a, b = [sg for sg in SEGS if sg[0] == capa_ci][0]
        a2 = max(a, VINF); b2 = min(b, TOTAL - TAILF) if TAILF else b
        frames = [a2 + int((b2 - a2) * capa_frac)]
        extra = dict(width=1080, height=1920) if SHORT else dict(width=1280, height=720)
        extra['out'] = os.path.abspath(f'{OUT_DIR}/capa-{MODE}.jpg')
    elif QA:
        frames = []
        for _, a, b in SEGS:
            a2 = max(a, VINF); b2 = min(b, TOTAL - TAILF) if TAILF else b
            frames += [a2 + 2, (a2 + b2) // 2, b2 - 3]
        if VINF:
            frames = [int(VINF * 0.7)] + frames + [TOTAL - TAILF + int(TAILF * 0.4)]
    else:
        frames = list(range(G['F0'], G['F1']))
    # estado inicial = antes do 1º quadro
    _export_scene(f'{OUT_DIR}/scene.json', rx, ry, ss)
    last = {o: o.snapshot() for o in OBJS}
    mlast = {name: m.delta() for name, m in bpy.data.materials.items()}
    REC['cur'] = 0
    with open(f'{OUT_DIR}/frames.jsonl', 'w') as fo:
        for f in frames:
            REC['dirty'] = set(); REC['mdirty'] = set(); REC['cur'] = f
            frame_state(f)
            line = {'f': f, 't': round(f / FPS, 5), 'cam': st['cam'], 'env': {k: round(v, 5) for k, v in G['env'].items()}}
            line.update(extra)
            sets = {}
            for o in REC['dirty']:
                cur = o.snapshot(); old = last[o]
                dd = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cur.items() if old.get(k) != v}
                if dd:
                    sets[str(o.id)] = dd; last[o] = cur
            if sets:
                line['set'] = sets
            md = {}
            for m in REC['mdirty']:
                cur = m.delta()
                dd = {k: v for k, v in cur.items() if mlast.get(m.name, {}).get(k) != v}
                if dd:
                    md[m.name] = dd; mlast[m.name] = cur
            if md:
                line['mat'] = md
            fo.write(json.dumps(line, separators=(',', ':')) + '\n')
    print(f'[lampiao] {len(frames)} quadros, {len(OBJS)} objetos → {OUT_DIR}', flush=True)
