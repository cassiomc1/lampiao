"""Bridge test scene with the three real cases from the channels that once broke without anyone noticing:

A. blender_studio stylized material: Noise → Mix (factor) + AO multiplying the color (node id()s collided;
   duplicated Mix inputs picked the wrong one)
B. GLB with a PBR texture (base color + ORM + normal), exported and reimported like the Meshy ones (the image base
   color was left out of the graph and the object came out almost white; an image node without a vector went to UV [0,0,0])
C. character with hair on its own skeleton parented to the head bone, like the Sketchfab ones (the hair vanished)

usage: blender -b -P lampiao_blender.py -- cases.py --out <folder> -- <frames-folder>
Writes <frames-folder>/expected.json with the position (px) of each case in the frame so the test can check its color.
"""
import bpy, sys, os, json, tempfile
from mathutils import Matrix, Vector
from bpy_extras.object_utils import world_to_camera_view

base = sys.argv[sys.argv.index('--') + 1]
os.makedirs(base, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage = 480, 200, 100
S.frame_start = S.frame_end = 1
S.view_settings.view_transform = 'Standard'


def mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree.nodes, m.node_tree.links, m.node_tree.nodes['Principled BSDF']


# ---------------- A: Noise + Mix + AO (blender_studio style)
bpy.ops.mesh.primitive_plane_add(size=1.6, location=(-2.4, 0, 0), rotation=(1.5708, 0, 0))
a = bpy.context.object
a.name = 'A_stylized'
m, N, L, bsdf = mat('A_noise_mix_ao')
noise = N.new('ShaderNodeTexNoise'); noise.inputs['Scale'].default_value = 3.0
mix = N.new('ShaderNodeMix'); mix.data_type = 'RGBA'
mix.inputs[6].default_value = (0.9, 0.75, 0.1, 1)    # A (color)
mix.inputs[7].default_value = (0.9, 0.55, 0.05, 1)   # B (color)
ao = N.new('ShaderNodeAmbientOcclusion')
mul = N.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'
mul.inputs[0].default_value = 1.0
L.new(noise.outputs['Fac'], mix.inputs[0])
L.new(mix.outputs[2], mul.inputs[6])
L.new(ao.outputs['Color'], mul.inputs[7])
L.new(mul.outputs[2], bsdf.inputs['Base Color'])
a.data.materials.append(m)

# ---------------- B: GLB PBR (base color + ORM + normal), exported and reimported like the Meshy ones
def img(name, color):
    im = bpy.data.images.new(name, 8, 8)
    im.pixels = list(color) * 64
    im.pack()
    return im

bpy.ops.mesh.primitive_plane_add(size=1.6, location=(0, 0, 0), rotation=(1.5708, 0, 0))
b = bpy.context.object
b.name = 'B_meshy'
m, N, L, bsdf = mat('B_pbr')
t_base = N.new('ShaderNodeTexImage'); t_base.image = img('base', (0.85, 0.08, 0.06, 1))
t_orm = N.new('ShaderNodeTexImage'); t_orm.image = img('orm', (1.0, 0.6, 0.0, 1)); t_orm.image.colorspace_settings.name = 'Non-Color'
sep = N.new('ShaderNodeSeparateColor')
t_nrm = N.new('ShaderNodeTexImage'); t_nrm.image = img('normal', (0.5, 0.5, 1.0, 1)); t_nrm.image.colorspace_settings.name = 'Non-Color'
nm = N.new('ShaderNodeNormalMap')
L.new(t_base.outputs['Color'], bsdf.inputs['Base Color'])
L.new(t_orm.outputs['Color'], sep.inputs['Color'])
L.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
L.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])
L.new(t_nrm.outputs['Color'], nm.inputs['Color'])
L.new(nm.outputs['Normal'], bsdf.inputs['Normal'])
b.data.materials.append(m)
glb = os.path.join(tempfile.mkdtemp(), 'meshy.glb')
bpy.ops.object.select_all(action='DESELECT'); b.select_set(True)
bpy.ops.export_scene.gltf(filepath=glb, use_selection=True, export_format='GLB')
bpy.data.objects.remove(b)
for name in ('base', 'orm', 'normal'):
    bpy.data.images.remove(bpy.data.images[name])
bpy.data.materials.remove(bpy.data.materials['B_pbr'])
bpy.ops.import_scene.gltf(filepath=glb)
b = bpy.context.selected_objects[0]
b.name = 'B_meshy'

# ---------------- C: character + hair with its own skeleton parented to the head bone
bpy.ops.object.armature_add(location=(2.4, 0, -0.9))
body = bpy.context.object; body.name = 'C_body'
bpy.ops.object.mode_set(mode='EDIT')
eb = body.data.edit_bones
eb[0].name = 'torso'; eb[0].head = (0, 0, 0); eb[0].tail = (0, 0, 1.0)
hb = eb.new('head'); hb.head = (0, 0, 1.0); hb.tail = (0, 0, 1.5); hb.parent = eb['torso']
bpy.ops.object.mode_set(mode='OBJECT')
bpy.ops.mesh.primitive_cube_add(size=0.6, location=(2.4, 0, 0.4))
body_m = bpy.context.object; body_m.name = 'C_body_mesh'
m, N, L, bsdf = mat('C_skin'); bsdf.inputs['Base Color'].default_value = (0.8, 0.8, 0.8, 1); body_m.data.materials.append(m)
body_m.parent = body
bpy.context.view_layer.update(); body_m.matrix_world = Matrix.Translation((2.4, 0, 0.4))
md = body_m.modifiers.new('Armature', 'ARMATURE'); md.object = body
vg = body_m.vertex_groups.new(name='torso'); vg.add(range(len(body_m.data.vertices)), 1.0, 'REPLACE')
# hair: its own armature (2 bones) parented to the "head" bone
bpy.ops.object.armature_add(location=(2.4, 0, 0.6))
arm_c = bpy.context.object; arm_c.name = 'C_hair_rig'
bpy.ops.object.mode_set(mode='EDIT')
e2 = arm_c.data.edit_bones
e2[0].name = 'tail1'; e2[0].head = (0, 0, 0); e2[0].tail = (0, 0, -0.25)
r2 = e2.new('tail2'); r2.head = (0, 0, -0.25); r2.tail = (0, 0, -0.5); r2.parent = e2['tail1']
bpy.ops.object.mode_set(mode='OBJECT')
arm_c.parent = body; arm_c.parent_type = 'BONE'; arm_c.parent_bone = 'head'
bpy.context.view_layer.update(); arm_c.matrix_world = Matrix.Translation((2.4, 0, 1.2))
bpy.ops.mesh.primitive_cube_add(size=0.5, location=(2.4, 0, 0.6))
hair = bpy.context.object; hair.name = 'C_hair'
m, N, L, bsdf = mat('C_hair_green'); bsdf.inputs['Base Color'].default_value = (0.05, 0.7, 0.1, 1); hair.data.materials.append(m)
hair.parent = arm_c
bpy.context.view_layer.update(); hair.matrix_world = Matrix.Translation((2.4, 0, 1.0))
md = hair.modifiers.new('Armature', 'ARMATURE'); md.object = arm_c
vg = hair.vertex_groups.new(name='tail1'); vg.add(range(len(hair.data.vertices)), 1.0, 'REPLACE')

# ---------------- light, camera and expected positions
bpy.ops.object.light_add(type='SUN', rotation=(0.6, 0, 0)); bpy.context.object.data.energy = 3
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.02, 0.02, 0.03, 1)
bpy.ops.object.camera_add(location=(0, -9, 0.3), rotation=(1.5708, 0, 0))
S.camera = bpy.context.object
S.camera.data.lens = 50
bpy.context.view_layer.update()
exp = {}
for name, pos in (('A', (-2.4, 0, 0)), ('B', (0, 0, 0)), ('C_hair', hair.matrix_world.translation)):
    v = world_to_camera_view(S, S.camera, Vector(pos))
    exp[name] = [round(v.x * 480), round((1 - v.y) * 200)]
json.dump(exp, open(os.path.join(base, 'expected.json'), 'w'))
S.render.filepath = os.path.join(base, 'cases.jpg')
S.render.image_settings.file_format = 'JPEG'
bpy.ops.render.render(write_still=True)
