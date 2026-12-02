"""bpy/mathutils de mentira: o suficiente para os scripts de cena rodarem em python3 puro e gravarem
scene.json + frames.jsonl para o lampião (nada de Blender). Registra o estado inicial de cada objeto/material
e, durante os quadros, só o que mudou."""
import math

OBJS = []           # todos os objetos, na ordem de criação (índice = id no scene.json)
MATS = {}           # materiais por nome
REC = {'cur': None, 'dirty': set(), 'mdirty': set()}


def _touch(o):
    if REC['cur'] is not None:
        REC['dirty'].add(o)


# ---------------------------------------------------------------- vetores
class Vec:
    __slots__ = ('v', 'owner')

    def __init__(self, v=(0.0, 0.0, 0.0), owner=None):
        self.v = [float(a) for a in v]; self.owner = owner

    def _set(self, i, val):
        val = float(val)
        if self.v[i] != val:
            self.v[i] = val
            if self.owner is not None:
                _touch(self.owner)

    x = property(lambda s: s.v[0], lambda s, a: s._set(0, a))
    y = property(lambda s: s.v[1], lambda s, a: s._set(1, a))
    z = property(lambda s: s.v[2], lambda s, a: s._set(2, a))

    def __getitem__(self, i): return self.v[i]
    def __setitem__(self, i, a): self._set(i, a)
    def __iter__(self): return iter(self.v)
    def __len__(self): return len(self.v)
    def __add__(self, o): return Vec([a + b for a, b in zip(self.v, o)])
    def __sub__(self, o): return Vec([a - b for a, b in zip(self.v, o)])
    def __mul__(self, k): return Vec([a * k for a in self.v])
    __rmul__ = __mul__
    def __neg__(self): return Vec([-a for a in self.v])
    def __repr__(self): return f'Vector({tuple(self.v)})'
    def copy(self): return Vec(self.v)
    @property
    def length(self): return math.sqrt(sum(a * a for a in self.v))


Vector = Vec


def euler_mat(r):
    """Euler XYZ do Blender → matriz 3×3 (Rz·Ry·Rx)."""
    cx, sx, cy, sy, cz, sz = math.cos(r[0]), math.sin(r[0]), math.cos(r[1]), math.sin(r[1]), math.cos(r[2]), math.sin(r[2])
    return [[cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx]]


def mat4(loc, rot, scale):
    R = euler_mat(rot)
    return [[R[i][0] * scale[0], R[i][1] * scale[1], R[i][2] * scale[2], loc[i]] for i in range(3)] + [[0, 0, 0, 1]]


def mmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def mapply(m, p):
    return Vec([m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3] for i in range(3)])


def minv_rigid(m):
    """inversa de matriz com escala uniforme (o suficiente para os grupos)."""
    R = [[m[i][j] for j in range(3)] for i in range(3)]
    s2 = sum(R[0][j] ** 2 for j in range(3)) or 1.0
    Rt = [[R[j][i] / s2 for j in range(3)] for i in range(3)]
    t = [-sum(Rt[i][j] * m[j][3] for j in range(3)) for i in range(3)]
    return [Rt[i] + [t[i]] for i in range(3)] + [[0, 0, 0, 1]]


# ---------------------------------------------------------------- nós de material (só o que os scripts usam)
class Socket:
    __slots__ = ('mat', 'name', '_v')

    def __init__(self, mat, name, v):
        self.mat, self.name, self._v = mat, name, v

    @property
    def default_value(self): return self._v

    @default_value.setter
    def default_value(self, v):
        v = tuple(v) if isinstance(v, (list, tuple)) else v
        if v != self._v:
            self._v = v
            if REC['cur'] is not None and self.mat is not None:
                REC['mdirty'].add(self.mat)


class Node:
    def __init__(self, mat, kind, inputs=()):
        self.mat = mat; self.type = kind; self.image = None
        self.inputs = {n: Socket(mat, n, v) for n, v in inputs}
        self.outputs = {'Color': ('out', self), 'Result': ('out', self), 'BSDF': ('out', self), 'Fac': ('out', self)}
        self.operation = None; self.data_type = None; self.blend_type = None


PRINCIPLED = (('Base Color', (0.8, 0.8, 0.8, 1.0)), ('Roughness', 0.5), ('Metallic', 0.0), ('Emission Color', (1, 1, 1, 1)),
              ('Emission Strength', 0.0), ('Alpha', 1.0), ('Transmission Weight', 0.0), ('IOR', 1.5), ('Normal', None),
              ('Subsurface Weight', 0.0), ('Subsurface Radius', (1, 1, 1)))


class Nodes(dict):
    def __init__(self, mat):
        super().__init__(); self.mat = mat
        self['Principled BSDF'] = Node(mat, 'BSDF_PRINCIPLED', PRINCIPLED)

    def new(self, kind):
        n = Node(self.mat, kind, (('Fac', 0.0), ('Value', 0.0)))
        self[f'{kind}.{len(self)}'] = n
        return n

    def clear(self):
        dict.clear(self)

    def __iter__(self):
        return iter(self.values())


class Links:
    def __init__(self, mat): self.mat = mat; self.l = []

    def new(self, a, b):
        self.l.append((a, b))
        # textura → cor de emissão / cor base
        if isinstance(a, tuple) and isinstance(b, Socket):
            src = a[1]
            if getattr(src, 'image', None) is not None and b.name in ('Emission Color', 'Base Color'):
                self.mat.spec['emit_tex' if b.name == 'Emission Color' else 'albedo_tex'] = src.image.filepath


class NodeTree:
    def __init__(self, mat):
        self.nodes = Nodes(mat); self.links = Links(mat)


class Material:
    def __init__(self, name):
        self.name = name; self.use_nodes = True; self.spec = {}
        self.node_tree = NodeTree(self)
        MATS[name] = self

    def copy(self):
        m = Material(self.name + '.c%d' % len(MATS)); m.spec = dict(self.spec)
        for k, s in self.bsdf.inputs.items():
            m.bsdf.inputs[k]._v = s._v
        return m

    @property
    def bsdf(self):
        return self.node_tree.nodes.get('Principled BSDF') or Node(self, 'BSDF_PRINCIPLED', PRINCIPLED)

    def export(self):
        """JSON do lampião: spec explícita (pbr/img_mat/reboco) + entradas do Principled."""
        i = self.bsdf.inputs
        d = {'base': list(i['Base Color']._v[:3]), 'rough': i['Roughness']._v, 'metal': i['Metallic']._v,
             'emit': list(i['Emission Color']._v[:3]), 'emit_k': i['Emission Strength']._v, 'alpha': i['Alpha']._v,
             'transm': i['Transmission Weight']._v}
        d.update(self.spec)
        return d

    def delta(self):
        i = self.bsdf.inputs
        return {'emit_k': i['Emission Strength']._v, 'rough': i['Roughness']._v, 'alpha': i['Alpha']._v, 'base': list(i['Base Color']._v[:3])}


class MatColl(dict):
    def new(self, name):
        if name in self:
            name = f'{name}.{len(self):03d}'
        return Material(name)


class Image:
    def __init__(self, path): self.filepath = path; self.name = path.rsplit('/', 1)[-1]; self.colorspace_settings = type('C', (), {'name': 'sRGB'})()


class ImgColl:
    def load(self, path, check_existing=False): return Image(path)


# ---------------------------------------------------------------- dados de objetos
class MatList(list):
    pass


class LightData:
    def __init__(self, owner, kind, energy=10.0):
        self.owner = owner; self.type = kind; self._energy = float(energy); self.color = (1, 1, 1)
        self.shadow_soft_size = 0.25; self.spot_size = math.radians(45); self.spot_blend = 0.15; self.size = 0.25; self.angle = 0.0

    @property
    def energy(self): return self._energy

    @energy.setter
    def energy(self, v):
        v = float(v)
        if v != self._energy:
            self._energy = v; _touch(self.owner)


class MeshData:
    def __init__(self, owner):
        self.owner = owner; self.materials = MatList()
        self.uv_layers = type('U', (), {'active': type('A', (), {'data': type('D', (), {'foreach_set': lambda *a: None})()})()})()


class Curve:
    def __init__(self, name, kind):
        self.name = name; self.type = kind; self._body = ''; self.size = 1.0; self.align_x = 'LEFT'; self.align_y = 'BOTTOM_BASELINE'
        self.font = None; self.extrude = 0.0; self.materials = MatList(); self.owner = None

    @property
    def body(self): return self._body

    @body.setter
    def body(self, v):
        if v != self._body:
            self._body = v
            if self.owner is not None:
                _touch(self.owner)


class Font:
    def __init__(self, path): self.filepath = path


class FontColl:
    def load(self, path): return Font(path)


class CurveColl:
    def new(self, name, kind): return Curve(name, kind)


# ---------------------------------------------------------------- objetos
class Obj:
    def __init__(self, name, kind='empty', data=None, spec=None):
        self.name = name; self.kind = kind; self.spec = spec or {}
        self._loc = Vec((0, 0, 0), self); self._rot = Vec((0, 0, 0), self); self._scale = Vec((1, 1, 1), self)
        self._hide = False; self._parent = None; self.children = []
        self.visible_shadow = True; self.constraints = Constraints()
        self.emit_k = None
        self.data = data if data is not None else (MeshData(self) if kind == 'mesh' else None)
        if isinstance(data, Curve):
            data.owner = self
        self.id = len(OBJS); OBJS.append(self)

    type = property(lambda s: {'mesh': 'MESH', 'glb': 'MESH', 'light': 'LIGHT', 'text': 'FONT'}.get(s.kind, 'EMPTY'))

    def _vprop(attr):
        def g(self): return getattr(self, attr)

        def s(self, v):
            vec = getattr(self, attr)
            for i in range(3):
                vec._set(i, v[i])
        return property(g, s)
    location = _vprop('_loc'); rotation_euler = _vprop('_rot'); scale = _vprop('_scale')

    @property
    def hide_render(self): return self._hide

    @hide_render.setter
    def hide_render(self, v):
        v = bool(v)
        if v != self._hide:
            self._hide = v; _touch(self)

    @property
    def parent(self): return self._parent

    @parent.setter
    def parent(self, p):
        if self._parent is not None and self in self._parent.children:
            self._parent.children.remove(self)
        self._parent = p
        if p is not None:
            p.children.append(self)

    @property
    def children_recursive(self):
        out = []
        st = list(self.children)
        while st:
            c = st.pop(); out.append(c); st.extend(c.children)
        return out

    @property
    def active_material(self):
        m = self.data.materials if self.data is not None and hasattr(self.data, 'materials') else []
        return m[0] if m else None

    @property
    def matrix_world(self):
        m = mat4(self._loc, self._rot, self._scale)
        return mmul(self._parent.matrix_world, m) if self._parent is not None else m

    @property
    def users_collection(self): return []

    @property
    def modifiers(self): return Modifiers()

    def snapshot(self):
        """valores que podem mudar por quadro"""
        d = {'loc': tuple(round(a, 5) for a in self._loc), 'rot': tuple(round(a, 5) for a in self._rot),
             'scale': tuple(round(a, 5) for a in self._scale), 'hide': self._hide}
        if isinstance(self.data, LightData):
            d['energy'] = round(self.data._energy, 4)
        if isinstance(self.data, Curve):
            d['body'] = self.data._body
        if self.emit_k is not None:
            d['emit_k'] = round(self.emit_k, 4)
        return d


class Constraints:
    def new(self, kind): return type('C', (), {})()


class Modifiers:
    def new(self, *a):
        class _M:
            particle_system = type('P', (), {'settings': type('S', (), {})()})()
        return _M()


class ObjColl:
    def new(self, name, data):
        if data is None:
            return Obj(name)
        if isinstance(data, Curve):
            return Obj(name, 'text', data)
        if isinstance(data, LightData):
            o = Obj(name, 'light', data); data.owner = o; return o
        if isinstance(data, MeshData):       # instância de malha já existente
            src = data.owner
            o = Obj(name, src.kind, MeshData(None), dict(src.spec)); o.data.owner = o
            o.data.materials.extend(data.materials)
            return o
        return Obj(name)


class Data:
    def __init__(self):
        self.objects = ObjColl(); self.materials = MatColl(); self.images = ImgColl(); self.curves = CurveColl(); self.fonts = FontColl()


data = Data()


class _Ctx:
    scene = None
    view_layer = type('VL', (), {'update': staticmethod(lambda: None)})()


context = _Ctx()

MATS = data.materials   # bpy.data.materials e o registro são o mesmo
