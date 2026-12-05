import bpy, os, json

GLB = os.path.expanduser("~/Downloads/generic humanoid 3d model.glb")
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)

for o in bpy.data.objects:
    if o.type == 'MESH':
        print(f"MESH {o.name}: {len(o.data.vertices)}v {len(o.data.polygons)}p mats={[m.name for m in o.data.materials]} sk={len(o.vertex_groups)} shape_keys={'YES' if o.data.shape_keys else 'NO'} mods={[m.type for m in o.modifiers]}")
        print("   local bounds:", [f"{v:.3f}" for v in o.bound_box[0]], [f"{v:.3f}" for v in o.bound_box[6]])
    elif o.type == 'ARMATURE':
        print(f"ARM {o.name}: bones={len(o.data.bones)}")
    else:
        print("OTHER", o.name, o.type)

print("--- materials ---")
for m in bpy.data.materials:
    if not m.use_nodes:
        print(m.name, "nodeless")
        continue
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    tex = next((n for n in m.node_tree.nodes if n.type == 'TEX_IMAGE'), None)
    print(m.name, "basecolor=", tuple(round(x, 3) for x in bsdf.inputs['Base Color'].default_value) if bsdf else None,
          "tex=", tex.image.name if tex and tex.image else None,
          "size=", tuple(tex.image.size) if tex and tex.image else None)
