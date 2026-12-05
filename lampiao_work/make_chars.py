import bpy, os, math, traceback
from mathutils import Vector

GLB = os.path.expanduser("~/Downloads/generic humanoid 3d model.glb")
OUT = os.path.expanduser("~/Documents/Projetos/lampiao/lampiao_work/chars")
DEC_RATIO = 0.06
os.makedirs(OUT, exist_ok=True)

HEAD = {"Head"}
NECK = {"NeckTwist01", "NeckTwist02"}
ARM_UP = {"L_UpperarmTwist01", "L_UpperarmTwist02", "R_UpperarmTwist01", "R_UpperarmTwist02",
          "L_Clavicle", "R_Clavicle"}
ARM_LOW = {"L_ForearmTwist01", "L_ForearmTwist02", "R_ForearmTwist01", "R_ForearmTwist02"}
HAND = {"L_Hand", "R_Hand"}
CHEST = {"Waist", "Spine01", "Spine02"}
HIPS = {"Hip", "Pelvis", "Root"}
LEG_UP = {"L_ThighTwist01", "L_ThighTwist02", "R_ThighTwist01", "R_ThighTwist02"}
LEG_LOW = {"L_CalfTwist01", "L_CalfTwist02", "R_CalfTwist01", "R_CalfTwist02"}
FOOT = {"L_Foot", "R_Foot", "L_ToeBase", "R_ToeBase"}

SLOT = ["skin", "hair", "shirt", "bottom", "shoes", "prop_a", "prop_b"]
SLOTMAP = {n: i for i, n in enumerate(SLOT)}

BASE_IMG = None


def srgb(h):
    def f(c):
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (f(int(h[0:2], 16)), f(int(h[2:4], 16)), f(int(h[4:6], 16)), 1.0)


def mat(name, color, rough):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.inputs["Roughness"].default_value = rough
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    if BASE_IMG is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = BASE_IMG
        mix = nt.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs["Fac"].default_value = 0.7
        mix.inputs["Color2"].default_value = color
        nt.links.new(tex.outputs["Color"], mix.inputs["Color1"])
        nt.links.new(mix.outputs["Color"], b.inputs["Base Color"])
    else:
        b.inputs["Base Color"].default_value = color
    return m


def clean_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=GLB)
    global BASE_IMG
    body = None
    for o in list(bpy.data.objects):
        if o.type == "MESH":
            if len(o.data.polygons) > 5000:
                body = o
            else:
                bpy.data.objects.remove(o, do_unlink=True)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    old = body.data.materials[0] if body.data.materials else None
    BASE_IMG = None
    if old is not None and old.use_nodes:
        t = next((n for n in old.node_tree.nodes if n.type == "TEX_IMAGE"), None)
        if t and t.image:
            BASE_IMG = t.image
    return body, arm


def add_prop(body, kind, bone, loc, scale, slot, rot=(0.0, 0.0, 0.0)):
    vstart = len(body.data.vertices)
    pt0 = len(body.data.polygons)
    bpy.ops.object.select_all(action="DESELECT")
    if kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=1.0, location=loc)
    elif kind == "cube":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    elif kind == "cyl":
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=1.0, depth=1.0, location=loc)
    elif kind == "cone":
        bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=1.0, radius2=0.10, depth=1.0, location=loc)
    p = bpy.context.view_layer.objects.active
    p.scale = scale
    p.rotation_euler = rot
    p.select_set(True)
    bpy.context.view_layer.objects.active = p
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    mt = p.modifiers.new("tri", "TRIANGULATE")
    bpy.context.view_layer.objects.active = p
    bpy.ops.object.modifier_apply(modifier=mt.name)
    p.parent = body
    p.matrix_parent_inverse = body.matrix_world.inverted()
    bpy.ops.object.select_all(action="DESELECT")
    p.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    print(f"    prop {kind:6} bone={bone:11} slot={slot:7} verts {vstart}->{len(body.data.vertices)} tris +{len(body.data.polygons)-pt0}")
    return vstart, len(body.data.vertices), slot


def facing_sign(body):
    mw = body.matrix_world
    f, fn = Vector((0, 0, 0)), 0
    a, an = Vector((0, 0, 0)), 0
    for v in body.data.vertices:
        w = mw @ v.co
        if w.z < 0.045:
            f += w; fn += 1
        elif 0.11 < w.z < 0.24:
            a += w; an += 1
    if not fn or not an:
        return 1
    d = (f / fn) - (a / an)
    return 1 if d.y >= 0 else -1


CHARS = {
    "garoto": dict(skin="E8B98F", hair="4A3220", shirt="2F7FD1", bottom="6B4B2F", shoes="D93B3B",
                   pa="2F7FD1", pb="6B4A2A", legs="shorts", sleeve="short", crown=True,
                   scale=0.80, hunch=0.0, shoulder=1.0, props=[]),
    "garota": dict(skin="F0C49B", hair="5A3A22", shirt="E86AA6", bottom="E86AA6", shoes="F0F0F0",
                   pa="E86AA6", pb="5A3A22", legs="dress", sleeve="short", crown=True,
                   scale=0.83, hunch=0.0, shoulder=0.95,
                   props=[("cone", "Pelvis", (0, 0, 0.37), (0.31, 0.31, 0.44), "bottom"),
                          ("sphere", "Head", (0, -0.105, 0.945), (0.065, 0.06, 0.105), "hair")]),
    "pai": dict(skin="D9A579", hair="3A3230", shirt="2E7D5B", bottom="3A4658", shoes="2A2A2A",
                pa="2E7D5B", pb="3A4658", legs="pants", sleeve="long", crown=True,
                scale=1.06, hunch=0.03, shoulder=1.14, props=[]),
    "mae": dict(skin="E8BC94", hair="4A3020", shirt="C77B3F", bottom="C77B3F", shoes="6B4630",
                pa="C77B3F", pb="4A3020", legs="dress", sleeve="long", crown=True,
                scale=0.97, hunch=0.02, shoulder=0.96,
                props=[("cone", "Pelvis", (0, 0, 0.35), (0.35, 0.35, 0.52), "bottom"),
                       ("sphere", "Head", (0, -0.095, 0.93), (0.062, 0.05, 0.12), "hair")]),
    "avo": dict(skin="CE9B72", hair="CFCFCF", shirt="7A6A55", bottom="4A4A4A", shoes="3A2A20",
                pa="CFCFCF", pb="6B4A2A", legs="pants", sleeve="long", crown=True,
                scale=0.94, hunch=0.22, shoulder=1.05,
                props=[("cyl", "R_Hand", (0.31, 0.03, 0.21), (0.015, 0.015, 0.44), "prop_b")]),
    "ava": dict(skin="DBA980", hair="D8D8D8", shirt="8E6BA8", bottom="8E6BA8", shoes="3A3A3A",
                pa="8E6BA8", pb="D8D8D8", legs="dress", sleeve="long", crown=True,
                scale=0.90, hunch=0.24, shoulder=0.92,
                props=[("cone", "Pelvis", (0, 0, 0.34), (0.34, 0.34, 0.48), "bottom"),
                       ("sphere", "Head", (0, -0.115, 0.965), (0.068, 0.068, 0.068), "hair"),
                       ("cyl", "R_Hand", (0.29, 0.03, 0.20), (0.014, 0.014, 0.42), "prop_b")]),
    "tio": dict(skin="C08A5E", hair="2E2620", shirt="C1502E", bottom="2E3A4A", shoes="4A3A2A",
                pa="2E2620", pb="8E6B3F", legs="pants", sleeve="short", crown=True,
                scale=1.01, hunch=0.05, shoulder=1.10,
                props=[("sphere", "Head", (0, 0.085, 0.90), (0.078, 0.055, 0.065), "prop_a"),
                       ("cube", "Spine02", (0, 0.115, 0.615), (0.21, 0.05, 0.20), "prop_b")]),
    "carteiro": dict(skin="D9A579", hair="3A2A1A", shirt="1E5AA8", bottom="1E3A66", shoes="2A2A2A",
                     pa="1E5AA8", pb="6B4A2A", legs="pants", sleeve="long", crown=False,
                     scale=1.00, hunch=0.04, shoulder=1.06,
                     props=[("cyl", "Head", (0, 0.02, 0.998), (0.118, 0.118, 0.06), "prop_a"),
                            ("cube", "Head", (0, 0.15, 0.975), (0.21, 0.14, 0.024), "prop_a"),
                            ("cube", "Spine02", (-0.25, -0.11, 0.50), (0.12, 0.17, 0.21), "prop_b"),
                            ("cube", "Spine02", (0.03, 0.115, 0.66), (0.06, 0.035, 0.32), "prop_b")]),
}


def build(name, cfg):
    body, arm = clean_scene()
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    md = body.modifiers.new("dec", "DECIMATE")
    md.ratio = DEC_RATIO
    md.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=md.name)

    fs = facing_sign(body)
    mw = body.matrix_world
    zmax = max((mw @ v.co).z for v in body.data.vertices)
    crown_cut = zmax - 0.078
    print(f"[{name}] tris={len(body.data.polygons)} zmax={zmax:.3f} facing_y={fs}")

    ranges = []
    for (kind, bone, loc, scale, slot) in cfg["props"]:
        loc = (loc[0], loc[1] * fs, loc[2])
        ranges.append(add_prop(body, kind, bone, loc, scale, slot))

    cols = {"skin": srgb(cfg["skin"]), "hair": srgb(cfg["hair"]), "shirt": srgb(cfg["shirt"]),
            "bottom": srgb(cfg["bottom"]), "shoes": srgb(cfg["shoes"]),
            "prop_a": srgb(cfg["pa"]), "prop_b": srgb(cfg["pb"])}
    body.data.materials.clear()
    for s in SLOT:
        body.data.materials.append(mat(f"{name}_{s}", cols[s], 0.52 if s in ("skin", "hair") else 0.70))

    gi2name = {g.index: g.name for g in body.vertex_groups}
    legs, sleeve = cfg["legs"], cfg["sleeve"]

    def role(bn, z):
        if bn in HEAD:
            return 1 if (cfg["crown"] and z >= crown_cut) else 0
        if bn in NECK or bn in HAND:
            return 0
        if bn in ARM_LOW:
            return 2 if sleeve == "long" else 0
        if bn in ARM_UP or bn in CHEST:
            return 2
        if bn in HIPS:
            return 3
        if bn in LEG_UP:
            return 3 if legs in ("pants", "dress", "shorts") else 0
        if bn in LEG_LOW:
            return 3 if legs == "pants" else 0
        if bn in FOOT:
            return 4
        return 2

    n = len(body.data.vertices)
    vslot = [None] * n
    for (a, b, slot) in ranges:
        for i in range(a, min(b, n)):
            vslot[i] = SLOTMAP[slot]
    for i, v in enumerate(body.data.vertices):
        if vslot[i] is not None:
            continue
        best, bw = None, -1.0
        for g in v.groups:
            if g.weight > bw:
                bw = g.weight
                best = gi2name.get(g.group)
        vslot[i] = role(best, (mw @ v.co).z) if best else 2

    for p in body.data.polygons:
        p.material_index = vslot[p.vertices[0]]

    counts = [0] * len(SLOT)
    for p in body.data.polygons:
        counts[p.material_index] += 1
    print(f"[{name}] slots={dict(zip(SLOT, counts))}")

    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = body
    path = os.path.join(OUT, f"{name}.glb")
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True,
                              export_skins=True, export_yup=True, export_apply=False,
                              export_animations=False)
    print(f"[{name}] -> {path} {os.path.getsize(path)/1024:.0f} KB")


import sys
_only = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if _only:
    CHARS = {k: v for k, v in CHARS.items() if k in _only}

ok, fail = [], []
for name, cfg in CHARS.items():
    try:
        build(name, cfg)
        ok.append(name)
    except Exception as e:
        print(f"[{name}] FAILED: {e}")
        traceback.print_exc()
        fail.append(name)
print("OK:", ok)
print("FAIL:", fail)
