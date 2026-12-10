import bpy, sys, os
from pxr import Sdf, Usd
d = sys.argv[sys.argv.index('--')+1]
Sdf.Layer.FindOrOpen(os.path.join(d,'skel.usda')).Export(os.path.join(d,'skel.usdc'))
# a Blender scene: subdivided sphere skinned to a 2-bone armature with an animation
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.object.armature_add(location=(0,0,0))
arm = bpy.context.object
bpy.ops.object.mode_set(mode='EDIT')
b0 = arm.data.edit_bones[0]; b0.head=(0,0,0); b0.tail=(0,0,1)
b1 = arm.data.edit_bones.new('Top'); b1.head=(0,0,1); b1.tail=(0,0,2); b1.parent=b0
bpy.ops.object.mode_set(mode='OBJECT')
bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.5, location=(0,0,1.5))
sph = bpy.context.object
sph.select_set(True); arm.select_set(True); bpy.context.view_layer.objects.active = arm
bpy.ops.object.parent_set(type='ARMATURE_AUTO')
mat = bpy.data.materials.new('Paint'); mat.use_nodes=True
mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(0.2,0.4,0.9,1)
sph.data.materials.append(mat)
bpy.context.scene.frame_start=1; bpy.context.scene.frame_end=25
pb = arm.pose.bones['Top']; pb.rotation_mode='XYZ'
pb.rotation_euler=(0,0,0); pb.keyframe_insert('rotation_euler', frame=1)
pb.rotation_euler=(1.5708,0,0); pb.keyframe_insert('rotation_euler', frame=25)
for ext in ('usdc','usda'):
    bpy.ops.wm.usd_export(filepath=os.path.join(d,'blender.'+ext), export_animation=True, export_armatures=True, selected_objects_only=False)
print('GEN OK')
