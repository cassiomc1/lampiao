import bpy, os
from collections import defaultdict

GLB = os.path.expanduser("~/Downloads/generic humanoid 3d model.glb")
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
me = bpy.data.objects["tripo_node_077a2501-285a-4aa9-aea8-c54e61f861a8"]
mw = me.matrix_world

print("VGROUPS:", [g.name for g in me.vertex_groups])

bands = defaultdict(lambda: [1e9, -1e9, 0])
for i, v in enumerate(me.data.vertices):
    if i % 37:
        continue
    w = mw @ v.co
    b = int(w.z * 20) / 20
    r = bands[b]
    r[0] = min(r[0], w.x); r[1] = max(r[1], w.x); r[2] += 1
print("z-band   xmin    xmax   n")
for k in sorted(bands):
    r = bands[k]
    print(f"  {k:.2f}  {r[0]:+.3f}  {r[1]:+.3f}  {r[2]}")
