"""Cena de teste da ponte com os três casos reais dos canais que já quebraram sem ninguém perceber:

A. material estilizado do blender_studio: Noise → Mix (fator) + AO multiplicando a cor (id() de nós colidia;
   entradas duplicadas do Mix pegavam a errada)
B. GLB com textura PBR (cor-base + ORM + normal), exportado e reimportado como os do Meshy (a cor-base de imagem
   ficava de fora do grafo e o objeto saía quase branco; nó de imagem sem vetor ia para UV [0,0,0])
C. personagem com cabelo de esqueleto próprio preso ao osso da cabeça, como os do Sketchfab (o cabelo sumia)

uso: blender -b -P lampiao_blender.py -- casos.py --out <pasta> -- <pasta-quadros>
Grava <pasta-quadros>/esperado.json com a posição (px) de cada caso no quadro para o teste conferir a cor.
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


def mat(nome):
    m = bpy.data.materials.new(nome)
    m.use_nodes = True
    return m, m.node_tree.nodes, m.node_tree.links, m.node_tree.nodes['Principled BSDF']


# ---------------- A: Noise + Mix + AO (estilo blender_studio)
bpy.ops.mesh.primitive_plane_add(size=1.6, location=(-2.4, 0, 0), rotation=(1.5708, 0, 0))
a = bpy.context.object
a.name = 'A_estilizado'
m, N, L, bsdf = mat('A_noise_mix_ao')
noise = N.new('ShaderNodeTexNoise'); noise.inputs['Scale'].default_value = 3.0
mix = N.new('ShaderNodeMix'); mix.data_type = 'RGBA'
mix.inputs[6].default_value = (0.9, 0.75, 0.1, 1)    # A (cor)
mix.inputs[7].default_value = (0.9, 0.55, 0.05, 1)   # B (cor)
ao = N.new('ShaderNodeAmbientOcclusion')
mul = N.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'
mul.inputs[0].default_value = 1.0
L.new(noise.outputs['Fac'], mix.inputs[0])
L.new(mix.outputs[2], mul.inputs[6])
L.new(ao.outputs['Color'], mul.inputs[7])
L.new(mul.outputs[2], bsdf.inputs['Base Color'])
a.data.materials.append(m)

# ---------------- B: GLB PBR (cor-base + ORM + normal), exportado e reimportado como os do Meshy
def img(nome, cor):
    im = bpy.data.images.new(nome, 8, 8)
    im.pixels = list(cor) * 64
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
for nome in ('base', 'orm', 'normal'):
    bpy.data.images.remove(bpy.data.images[nome])
bpy.data.materials.remove(bpy.data.materials['B_pbr'])
bpy.ops.import_scene.gltf(filepath=glb)
b = bpy.context.selected_objects[0]
b.name = 'B_meshy'

# ---------------- C: personagem + cabelo com esqueleto próprio preso ao osso da cabeça
bpy.ops.object.armature_add(location=(2.4, 0, -0.9))
corpo = bpy.context.object; corpo.name = 'C_corpo'
bpy.ops.object.mode_set(mode='EDIT')
eb = corpo.data.edit_bones
eb[0].name = 'tronco'; eb[0].head = (0, 0, 0); eb[0].tail = (0, 0, 1.0)
cab = eb.new('cabeca'); cab.head = (0, 0, 1.0); cab.tail = (0, 0, 1.5); cab.parent = eb['tronco']
bpy.ops.object.mode_set(mode='OBJECT')
bpy.ops.mesh.primitive_cube_add(size=0.6, location=(2.4, 0, 0.4))
corpo_m = bpy.context.object; corpo_m.name = 'C_corpo_malha'
m, N, L, bsdf = mat('C_pele'); bsdf.inputs['Base Color'].default_value = (0.8, 0.8, 0.8, 1); corpo_m.data.materials.append(m)
corpo_m.parent = corpo
bpy.context.view_layer.update(); corpo_m.matrix_world = Matrix.Translation((2.4, 0, 0.4))
md = corpo_m.modifiers.new('Armature', 'ARMATURE'); md.object = corpo
vg = corpo_m.vertex_groups.new(name='tronco'); vg.add(range(len(corpo_m.data.vertices)), 1.0, 'REPLACE')
# cabelo: armature própria (2 ossos) presa ao osso "cabeca"
bpy.ops.object.armature_add(location=(2.4, 0, 0.6))
arm_c = bpy.context.object; arm_c.name = 'C_cabelo_rig'
bpy.ops.object.mode_set(mode='EDIT')
e2 = arm_c.data.edit_bones
e2[0].name = 'rabo1'; e2[0].head = (0, 0, 0); e2[0].tail = (0, 0, -0.25)
r2 = e2.new('rabo2'); r2.head = (0, 0, -0.25); r2.tail = (0, 0, -0.5); r2.parent = e2['rabo1']
bpy.ops.object.mode_set(mode='OBJECT')
arm_c.parent = corpo; arm_c.parent_type = 'BONE'; arm_c.parent_bone = 'cabeca'
bpy.context.view_layer.update(); arm_c.matrix_world = Matrix.Translation((2.4, 0, 1.2))
bpy.ops.mesh.primitive_cube_add(size=0.5, location=(2.4, 0, 0.6))
cabelo = bpy.context.object; cabelo.name = 'C_cabelo'
m, N, L, bsdf = mat('C_cabelo_verde'); bsdf.inputs['Base Color'].default_value = (0.05, 0.7, 0.1, 1); cabelo.data.materials.append(m)
cabelo.parent = arm_c
bpy.context.view_layer.update(); cabelo.matrix_world = Matrix.Translation((2.4, 0, 1.0))
md = cabelo.modifiers.new('Armature', 'ARMATURE'); md.object = arm_c
vg = cabelo.vertex_groups.new(name='rabo1'); vg.add(range(len(cabelo.data.vertices)), 1.0, 'REPLACE')

# ---------------- luz, câmera e posições esperadas
bpy.ops.object.light_add(type='SUN', rotation=(0.6, 0, 0)); bpy.context.object.data.energy = 3
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.02, 0.02, 0.03, 1)
bpy.ops.object.camera_add(location=(0, -9, 0.3), rotation=(1.5708, 0, 0))
S.camera = bpy.context.object
S.camera.data.lens = 50
bpy.context.view_layer.update()
esp = {}
for nome, pos in (('A', (-2.4, 0, 0)), ('B', (0, 0, 0)), ('C_cabelo', cabelo.matrix_world.translation)):
    v = world_to_camera_view(S, S.camera, Vector(pos))
    esp[nome] = [round(v.x * 480), round((1 - v.y) * 200)]
json.dump(esp, open(os.path.join(base, 'esperado.json'), 'w'))
S.render.filepath = os.path.join(base, 'casos.jpg')
S.render.image_settings.file_format = 'JPEG'
bpy.ops.render.render(write_still=True)
