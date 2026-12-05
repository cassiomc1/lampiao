import bpy, os, json
GLB = os.path.expanduser("~/Downloads/generic humanoid 3d model.glb")
bpy.ops.import_scene.gltf(filepath=GLB)
arm = next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
print("ARMATURE:", arm.name if arm else None)
if arm:
    print("bones:", len(arm.data.bones))
    for b in arm.data.bones:
        h, t = b.head_local, b.tail_local
        print(f"  {b.name:24} parent={(b.parent.name if b.parent else '-'):24} head=({h.x:.3f},{h.y:.3f},{h.z:.3f}) tail=({t.x:.3f},{t.y:.3f},{t.z:.3f})")
me = next((o for o in bpy.data.objects if o.type == 'MESH'), None)
if me:
    print("MESH:", me.name, len(me.data.vertices), "verts", len(me.data.polygons), "polys")
    print("mats:", [m.name if m else None for m in me.data.materials])
    print("shape_keys:", "YES" if me.data.shape_keys else "NO")
    print("armature mod:", [m.type for m in me.modifiers])
    zs = [ (me.matrix_world @ v.co) for v in me.data.vertices ]
    print("world Z:", min(z.z for z in zs), max(z.z for z in zs))
    print("world X:", min(z.x for z in zs), max(z.x for z in zs))
    print("world Y:", min(z.y for z in zs), max(z.y for z in zs))
