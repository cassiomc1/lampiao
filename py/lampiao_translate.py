"""Tradutor de árvores de nós de material, Principled BSDF e modificadores do Blender para o JSON do lampião (item 7.1).

Separado de `lampiao_blender.py` para ser testável fora do Blender (sem `bpy`).
"""
import math

_MATH_OPS = {
    'ADD': 'add', 'SUBTRACT': 'subtract', 'MULTIPLY': 'multiply', 'DIVIDE': 'divide',
    'MULTIPLY_ADD': 'multiply_add', 'POWER': 'power', 'LOGARITHM': 'logarithm',
    'SQRT': 'sqrt', 'INVERSE_SQRT': 'inverse_sqrt', 'ABSOLUTE': 'absolute', 'EXPONENT': 'exponent',
    'MINIMUM': 'minimum', 'MAXIMUM': 'maximum', 'LESS_THAN': 'less_than', 'GREATER_THAN': 'greater_than',
    'SIGN': 'sign', 'COMPARE': 'compare', 'SMOOTH_MIN': 'smooth_min', 'SMOOTH_MAX': 'smooth_max',
    'ROUND': 'round', 'FLOOR': 'floor', 'CEIL': 'ceil', 'TRUNC': 'truncate', 'FRACT': 'fraction',
    'MODULO': 'modulo', 'FLOORED_MODULO': 'floored_modulo', 'WRAP': 'wrap', 'SNAP': 'snap',
    'PINGPONG': 'pingpong', 'SINE': 'sine', 'COSINE': 'cosine', 'TANGENT': 'tangent',
    'ARCSINE': 'arcsine', 'ARCCOSINE': 'arccosine', 'ARCTANGENT': 'arctangent', 'ARCTAN2': 'arctan2',
    'SINH': 'sinh', 'COSH': 'cosh', 'TANH': 'tanh', 'RADIANS': 'radians', 'DEGREES': 'degrees',
}

_VMATH_OPS = {
    'ADD': 'add', 'SUBTRACT': 'subtract', 'MULTIPLY': 'multiply', 'DIVIDE': 'divide',
    'MULTIPLY_ADD': 'multiply_add', 'CROSS_PRODUCT': 'cross_product', 'PROJECT': 'project',
    'REFLECT': 'reflect', 'DOT_PRODUCT': 'dot_product', 'DISTANCE': 'distance',
    'LENGTH': 'length', 'SCALE': 'scale', 'NORMALIZE': 'normalize', 'ABSOLUTE': 'absolute',
    'MINIMUM': 'minimum', 'MAXIMUM': 'maximum', 'FLOOR': 'floor', 'CEIL': 'ceil',
    'FRACTION': 'fraction', 'MODULO': 'modulo', 'WRAP': 'wrap', 'SNAP': 'snap',
    'SINE': 'sine', 'COSINE': 'cosine', 'TANGENT': 'tangent',
}

_MIX_MODES = {
    'MIX': 'mix', 'ADD': 'add', 'MULTIPLY': 'multiply', 'SCREEN': 'screen', 'OVERLAY': 'overlay',
    'SUBTRACT': 'subtract', 'DIVIDE': 'divide', 'DIFFERENCE': 'difference', 'DARKEN': 'darken',
    'LIGHTEN': 'lighten', 'DODGE': 'dodge', 'BURN': 'burn', 'SOFT_LIGHT': 'soft_light',
    'LINEAR_LIGHT': 'linear_light', 'EXCLUSION': 'exclusion',
}

_OUT_SOCKET_MAP = {
    'TEX_COORD': {
        'Generated': 'generated', 'Object': 'object', 'UV': 'uv', 'Normal': 'normal',
        'Reflection': 'reflection', 'Camera': 'incoming',
    },
    'NEW_GEOMETRY': {
        'Position': 'position', 'Normal': 'normal', 'True Normal': 'true_normal',
        'Incoming': 'incoming', 'Backfacing': 'backfacing', 'Parametric': 'parametric',
    },
    'OBJECT_INFO': {
        'Location': 'location', 'Object Index': 'object_index',
        'Material Index': 'material_index', 'Random': 'random',
    },
    'LIGHT_PATH': {
        'Is Camera Ray': 'is_camera_ray', 'Is Shadow Ray': 'is_shadow_ray',
        'Is Diffuse Ray': 'is_diffuse_ray', 'Is Glossy Ray': 'is_glossy_ray',
        'Is Singular Ray': 'is_singular_ray', 'Ray Length': 'ray_length', 'Ray Depth': 'ray_depth',
    },
    'TEX_NOISE': {'Fac': 'fac', 'Color': 'color'},
    'TEX_WHITE_NOISE': {'Value': 'value', 'Color': 'color'},
    'TEX_VORONOI': {'Distance': 'distance', 'Color': 'color', 'Position': 'position'},
    'TEX_WAVE': {'Color': 'color', 'Fac': 'fac'},
    'TEX_CHECKER': {'Color': 'color', 'Fac': 'fac'},
    'TEX_GRADIENT': {'Color': 'color', 'Fac': 'fac'},
    'TEX_BRICK': {'Color': 'color', 'Fac': 'fac'},
    'TEX_MAGIC': {'Color': 'color', 'Fac': 'fac'},
    'TEX_IMAGE': {'Color': 'color', 'Alpha': 'alpha'},
    'VALTORGB': {'Color': 'color', 'Alpha': 'alpha'},
    'VECT_MATH': {'Vector': 'vector', 'Value': 'value'},
    'SEPARATE_XYZ': {'X': 'x', 'Y': 'y', 'Z': 'z'},
    'SEPARATE_COLOR': {'Red': 'r', 'Green': 'g', 'Blue': 'b'},
    'COMBINE_XYZ': {'Vector': 'vector'},
    'COMBINE_COLOR': {'Color': 'color'},
    'LAYER_WEIGHT': {'Fresnel': 'fresnel', 'Facing': 'facing'},
    'AMBIENT_OCCLUSION': {'Color': 'color', 'AO': 'ao'},
}


def _r(v):
    if isinstance(v, (int, float)):
        return round(float(v), 5)
    try:
        return [round(float(x), 5) for x in list(v)[:3]]
    except TypeError:
        return round(float(v), 5)


def _lit(sock):
    v = sock.default_value
    if sock.type == 'RGBA':
        return [round(float(v[0]), 5), round(float(v[1]), 5), round(float(v[2]), 5)]
    if sock.type == 'VECTOR':
        return [round(float(v[0]), 5), round(float(v[1]), 5), round(float(v[2]), 5)]
    return round(float(v), 5)


def _ligada(node, nome):
    """Entrada `nome` ligada a outro nó? Vetor de textura sem ligação usa a coordenada padrão (generated)."""
    return any(x.is_linked for x in node.inputs if x.name == nome)


def translate_node_tree(sh, mat_dict, img_path_fn=None):
    """Traduz os nós ligados a um BSDF Principled/Diffuse/Glossy para `mat_dict['nodes']` + `mat_dict['out']`.

    Retorna `(traduziu_algo: bool, unsupported: list[str])`.
    """
    nodes = {}
    out = {}
    id_map = {}
    unsupported = []

    def key(node):
        # id() do wrapper Python do Blender é reaproveitado entre nós diferentes; o ponteiro C é estável
        return node.as_pointer() if hasattr(node, 'as_pointer') else id(node)

    def nid(node):
        if key(node) not in id_map:
            id_map[key(node)] = f'n{len(id_map)}'
        return id_map[key(node)]

    def resolve(sock, depth=0):
        if sock is None or depth > 24:
            return None
        if not sock.is_linked:
            return _lit(sock)
        link = sock.links[0]
        src = link.from_node
        fsock = link.from_socket
        name = visit(src, depth + 1)
        if name is None:
            return _lit(sock)
        omap = _OUT_SOCKET_MAP.get(src.type, {})
        oname = omap.get(fsock.name)
        return f'{name}.{oname}' if oname else name

    def visit(node, depth=0):
        if depth > 24:
            return None
        if key(node) in id_map and id_map[key(node)] in nodes:
            return id_map[key(node)]
        t = node.type
        k = nid(node)

        def inp(nm, idx=None):
            # nós como o Mix têm várias entradas com o mesmo nome (Float/Vector/Color): use a ligada, senão a ativa
            same = [x for x in node.inputs if x.name == nm]
            s = (next((x for x in same if x.is_linked), None) or next((x for x in same if getattr(x, 'enabled', True)), None)
                 or (same[0] if same else None))
            if s is None and idx is not None and idx < len(node.inputs):
                s = node.inputs[idx]
            return resolve(s, depth + 1) if s is not None else None

        if t == 'TEX_COORD':
            nodes[k] = {'type': 'coord'}
        elif t == 'NEW_GEOMETRY':
            nodes[k] = {'type': 'geometry'}
        elif t == 'OBJECT_INFO':
            nodes[k] = {'type': 'object_info'}
        elif t == 'LIGHT_PATH':
            nodes[k] = {'type': 'light_path'}
        elif t == 'VALUE':
            nodes[k] = {'type': 'value', 'value': _r(node.outputs[0].default_value)}
        elif t == 'RGB':
            nodes[k] = {'type': 'rgb', 'color': _r(node.outputs[0].default_value)}
        elif t == 'TEX_NOISE':
            d = {'type': 'noise'}
            for bk, lk in [('Vector', 'vector'), ('Scale', 'scale'), ('Detail', 'detail'),
                           ('Roughness', 'roughness'), ('Distortion', 'distortion'), ('Lacunarity', 'lacunarity')]:
                if bk == 'Vector' and not _ligada(node, 'Vector'):
                    continue   # sem ligação = coordenada generated (padrão do lampião), não [0,0,0]
                v = inp(bk)
                if v is not None:
                    d[lk] = v
            nodes[k] = d
        elif t == 'TEX_WHITE_NOISE':
            d = {'type': 'white_noise'}
            v = inp('Vector') if _ligada(node, 'Vector') else None
            if v is not None:
                d['vector'] = v
            nodes[k] = d
        elif t == 'TEX_VORONOI':
            d = {'type': 'voronoi'}
            feat = getattr(node, 'feature', 'F1')
            d['feature'] = {'F1': 'f1', 'F2': 'f2', 'DISTANCE_TO_EDGE': 'distance_to_edge'}.get(feat, 'f1')
            met = getattr(node, 'distance', 'EUCLIDEAN')
            d['metric'] = {'EUCLIDEAN': 'euclidean', 'MANHATTAN': 'manhattan', 'CHEBYCHEV': 'chebyshev'}.get(met, 'euclidean')
            for bk, lk in [('Vector', 'vector'), ('Scale', 'scale'), ('Randomness', 'randomness')]:
                if bk == 'Vector' and not _ligada(node, 'Vector'):
                    continue   # sem ligação = coordenada generated (padrão do lampião), não [0,0,0]
                v = inp(bk)
                if v is not None:
                    d[lk] = v
            nodes[k] = d
        elif t == 'TEX_WAVE':
            d = {'type': 'wave'}
            d['wave'] = 'rings' if getattr(node, 'wave_type', 'BANDS') == 'RINGS' else 'bands'
            d['profile'] = {'SIN': 'sin', 'SAW': 'saw', 'TRI': 'tri'}.get(getattr(node, 'wave_profile', 'SIN'), 'sin')
            for bk, lk in [('Vector', 'vector'), ('Scale', 'scale'), ('Distortion', 'distortion'),
                           ('Detail', 'detail'), ('Detail Scale', 'detail_scale'),
                           ('Detail Roughness', 'detail_roughness'), ('Phase Offset', 'phase')]:
                if bk == 'Vector' and not _ligada(node, 'Vector'):
                    continue   # sem ligação = coordenada generated (padrão do lampião), não [0,0,0]
                v = inp(bk)
                if v is not None:
                    d[lk] = v
            nodes[k] = d
        elif t == 'TEX_CHECKER':
            d = {'type': 'checker'}
            for bk, lk in [('Vector', 'vector'), ('Color1', 'color1'), ('Color2', 'color2'), ('Scale', 'scale')]:
                if bk == 'Vector' and not _ligada(node, 'Vector'):
                    continue   # sem ligação = coordenada generated (padrão do lampião), não [0,0,0]
                v = inp(bk)
                if v is not None:
                    d[lk] = v
            nodes[k] = d
        elif t == 'TEX_GRADIENT':
            d = {'type': 'gradient'}
            gt = getattr(node, 'gradient_type', 'LINEAR').lower()
            d['kind'] = gt if gt in ('linear', 'quadratic', 'easing', 'diagonal', 'spherical', 'quadratic_sphere', 'radial') else 'linear'
            v = inp('Vector') if _ligada(node, 'Vector') else None
            if v is not None:
                d['vector'] = v
            nodes[k] = d
        elif t == 'TEX_BRICK':
            d = {'type': 'brick'}
            for bk, lk in [('Vector', 'vector'), ('Color1', 'color1'), ('Color2', 'color2'), ('Mortar', 'mortar'),
                           ('Scale', 'scale'), ('Mortar Size', 'mortar_size'), ('Mortar Smooth', 'mortar_smooth'),
                           ('Bias', 'bias'), ('Brick Width', 'brick_width'), ('Row Height', 'row_height')]:
                if bk == 'Vector' and not _ligada(node, 'Vector'):
                    continue   # sem ligação = coordenada generated (padrão do lampião), não [0,0,0]
                v = inp(bk)
                if v is not None:
                    d[lk] = v
            nodes[k] = d
        elif t == 'TEX_MAGIC':
            d = {'type': 'magic', 'depth': int(getattr(node, 'turbulence_depth', 2))}
            for bk, lk in [('Vector', 'vector'), ('Scale', 'scale'), ('Distortion', 'distortion')]:
                if bk == 'Vector' and not _ligada(node, 'Vector'):
                    continue   # sem ligação = coordenada generated (padrão do lampião), não [0,0,0]
                v = inp(bk)
                if v is not None:
                    d[lk] = v
            nodes[k] = d
        elif t == 'TEX_IMAGE':
            path = img_path_fn(node.image) if (img_path_fn and getattr(node, 'image', None)) else None
            if not path:
                return None
            if 'albedo_tex' not in mat_dict or mat_dict['albedo_tex'] == path:
                mat_dict['albedo_tex'] = path
                slot = 'albedo'
            elif 'emit_tex' not in mat_dict or mat_dict['emit_tex'] == path:
                mat_dict['emit_tex'] = path
                slot = 'emit'
            else:
                mat_dict['bump_tex'] = path
                slot = 'bump'
            d = {'type': 'image', 'tex': slot}
            vs = node.inputs.get('Vector')
            v = inp('Vector') if (vs is not None and vs.is_linked) else None   # sem ligação = UV do objeto
            if v is not None:
                d['vector'] = v
            nodes[k] = d
        elif t == 'VALTORGB':
            cr = node.color_ramp
            interp = {'LINEAR': 'linear', 'CONSTANT': 'constant', 'EASE': 'ease'}.get(cr.interpolation, 'linear')
            stops = [[round(float(e.position), 5), [round(float(e.color[i]), 5) for i in range(4)]] for e in cr.elements]
            d = {'type': 'ramp', 'interp': interp, 'stops': stops}
            v = inp('Fac')
            if v is not None:
                d['fac'] = v
            nodes[k] = d
        elif t == 'MATH':
            op = _MATH_OPS.get(getattr(node, 'operation', 'ADD'), 'add')
            d = {'type': 'math', 'op': op, 'clamp': bool(getattr(node, 'use_clamp', False))}
            for i, lk in enumerate(('a', 'b', 'c')):
                v = inp(lk, i)
                if v is not None:
                    d[lk] = v
            nodes[k] = d
        elif t == 'VECT_MATH':
            op = _VMATH_OPS.get(getattr(node, 'operation', 'ADD'), 'add')
            d = {'type': 'vmath', 'op': op}
            for i, lk in enumerate(('a', 'b', 'c')):
                v = inp(lk, i)
                if v is not None:
                    d[lk] = v
            sc = inp('Scale')
            if sc is not None:
                d['scale'] = sc
            nodes[k] = d
        elif t in ('MIX', 'MIX_RGB'):
            md = _MIX_MODES.get(getattr(node, 'blend_type', 'MIX'), 'mix')
            d = {'type': 'mix', 'mode': md, 'clamp': bool(getattr(node, 'clamp_result', False) or getattr(node, 'use_clamp', False))}
            fac = inp('Factor') if t == 'MIX' else inp('Fac')
            a = inp('A') if t == 'MIX' else inp('Color1')
            b = inp('B') if t == 'MIX' else inp('Color2')
            if fac is not None: d['fac'] = fac
            if a is not None: d['a'] = a
            if b is not None: d['b'] = b
            nodes[k] = d
        elif t == 'HUE_SAT':
            d = {'type': 'hsv'}
            for bk, lk in [('Hue', 'hue'), ('Saturation', 'saturation'), ('Value', 'value'), ('Fac', 'fac'), ('Color', 'color')]:
                v = inp(bk)
                if v is not None: d[lk] = v
            nodes[k] = d
        elif t == 'INVERT':
            d = {'type': 'invert'}
            for bk, lk in [('Fac', 'fac'), ('Color', 'color')]:
                v = inp(bk)
                if v is not None: d[lk] = v
            nodes[k] = d
        elif t == 'BRIGHTCONTRAST':
            d = {'type': 'bright_contrast'}
            for bk, lk in [('Color', 'color'), ('Bright', 'bright'), ('Contrast', 'contrast')]:
                v = inp(bk)
                if v is not None: d[lk] = v
            nodes[k] = d
        elif t == 'GAMMA':
            d = {'type': 'gamma'}
            for bk, lk in [('Color', 'color'), ('Gamma', 'gamma')]:
                v = inp(bk)
                if v is not None: d[lk] = v
            nodes[k] = d
        elif t == 'RGBTOBW':
            d = {'type': 'rgb_to_bw'}
            v = inp('Color')
            if v is not None: d['color'] = v
            nodes[k] = d
        elif t in ('SEPARATE_XYZ', 'SEPARATE_COLOR'):
            d = {'type': 'separate'}
            v = inp('Vector') if t == 'SEPARATE_XYZ' else inp('Color')
            if v is not None: d['vector'] = v
            nodes[k] = d
        elif t in ('COMBINE_XYZ', 'COMBINE_COLOR'):
            d = {'type': 'combine'}
            keys = [('X', 'x'), ('Y', 'y'), ('Z', 'z')] if t == 'COMBINE_XYZ' else [('Red', 'x'), ('Green', 'y'), ('Blue', 'z')]
            for bk, lk in keys:
                v = inp(bk)
                if v is not None: d[lk] = v
            nodes[k] = d
        elif t == 'MAPPING':
            d = {'type': 'mapping', 'kind': getattr(node, 'vector_type', 'POINT').lower()}
            for bk, lk in [('Vector', 'vector'), ('Location', 'location'), ('Rotation', 'rotation'), ('Scale', 'scale')]:
                v = inp(bk)
                if v is not None: d[lk] = v
            nodes[k] = d
        elif t == 'MAP_RANGE':
            d = {'type': 'map_range', 'clamp': bool(getattr(node, 'clamp', True))}
            it = getattr(node, 'interpolation_type', 'LINEAR').lower()
            d['interp'] = it if it in ('linear', 'stepped', 'smoothstep', 'smootherstep') else 'linear'
            for bk, lk in [('Value', 'value'), ('From Min', 'from_min'), ('From Max', 'from_max'),
                           ('To Min', 'to_min'), ('To Max', 'to_max'), ('Steps', 'steps')]:
                v = inp(bk)
                if v is not None: d[lk] = v
            nodes[k] = d
        elif t == 'CLAMP':
            d = {'type': 'clamp', 'kind': 'range' if getattr(node, 'clamp_type', 'MINMAX') == 'RANGE' else 'minmax'}
            for bk, lk in [('Value', 'value'), ('Min', 'min'), ('Max', 'max')]:
                v = inp(bk)
                if v is not None: d[lk] = v
            nodes[k] = d
        elif t == 'FRESNEL':
            d = {'type': 'fresnel'}
            v = inp('IOR')
            if v is not None: d['ior'] = v
            nodes[k] = d
        elif t == 'LAYER_WEIGHT':
            d = {'type': 'layer_weight'}
            v = inp('Blend')
            if v is not None: d['blend'] = v
            nodes[k] = d
        elif t == 'NORMAL_MAP':
            d = {'type': 'normal_map'}
            for bk, lk in [('Strength', 'strength'), ('Color', 'color')]:
                v = inp(bk)
                if v is not None: d[lk] = v
            nodes[k] = d
        elif t == 'AMBIENT_OCCLUSION':
            d = {'type': 'ao'}
            for bk, lk in [('Color', 'color'), ('Distance', 'distance')]:
                v = inp(bk)
                if v is not None: d[lk] = v
            nodes[k] = d
        else:
            unsupported.append(t)
            return None
        return k

    # ligações do shader para `out`
    socket_map = [
        ('Base Color', 'base'), ('Color', 'base'), ('Roughness', 'rough'), ('Metallic', 'metal'),
        ('Alpha', 'alpha'), ('Emission Color', 'emit'), ('Transmission Weight', 'transm'),
    ]
    for bname, lname in socket_map:
        s = sh.inputs.get(bname) if hasattr(sh.inputs, 'get') else None
        if s is not None and s.is_linked and lname not in out:
            # TEX_IMAGE direto em Base Color já é coberto por albedo_tex (mais rápido no raster)
            if lname == 'base' and s.links[0].from_node.type == 'TEX_IMAGE' and not s.links[0].from_node.inputs[0].is_linked:
                continue
            val = resolve(s, 0)
            if isinstance(val, str):
                out[lname] = val

    # Normal / Bump
    ns = sh.inputs.get('Normal') if hasattr(sh.inputs, 'get') else None
    if ns is not None and ns.is_linked:
        src = ns.links[0].from_node
        if src.type == 'BUMP':
            hs = src.inputs.get('Height')
            if hs is not None and hs.is_linked:
                val = resolve(hs, 0)
                if isinstance(val, str):
                    out['height'] = val
                    dist = _r(src.inputs['Distance'].default_value) if 'Distance' in src.inputs else 0.01
                    strength = _r(src.inputs['Strength'].default_value) if 'Strength' in src.inputs else 1.0
                    mat_dict['bump_dist'] = round(float(dist) * float(strength), 5)
        elif src.type == 'NORMAL_MAP':
            val = resolve(ns, 0)
            if isinstance(val, str):
                out['normal'] = val

    if nodes and out:
        mat_dict['nodes'] = nodes
        mat_dict['out'] = out
        return True, unsupported
    return False, unsupported


def translate_modifiers(mods):
    """Traduz uma lista de modificadores do Blender para a pilha JSON `modifiers` do lampião.

    Retorna `(lista_json, unsupported_types)`.
    """
    out = []
    unsupported = []
    for m in mods:
        if not getattr(m, 'show_render', True):
            continue
        t = m.type
        if t == 'MIRROR':
            out.append({
                'type': 'mirror',
                'axis': [bool(m.use_axis[0]), bool(m.use_axis[1]), bool(m.use_axis[2])],
                'merge': bool(getattr(m, 'use_mirror_merge', True)),
                'merge_dist': round(float(getattr(m, 'merge_threshold', 0.001)), 5),
            })
        elif t == 'ARRAY':
            rel = list(m.relative_offset_displace) if getattr(m, 'use_relative_offset', True) else [0.0, 0.0, 0.0]
            cst = list(m.constant_offset_displace) if getattr(m, 'use_constant_offset', False) else [0.0, 0.0, 0.0]
            out.append({
                'type': 'array',
                'count': int(getattr(m, 'count', 2)),
                'relative': [round(float(x), 5) for x in rel[:3]],
                'constant': [round(float(x), 5) for x in cst[:3]],
                'merge': bool(getattr(m, 'use_merge_vertices', False)),
                'merge_dist': round(float(getattr(m, 'merge_threshold', 0.01)), 5),
            })
        elif t == 'SOLIDIFY':
            out.append({
                'type': 'solidify',
                'thickness': round(float(getattr(m, 'thickness', 0.01)), 5),
                'offset': round(float(getattr(m, 'offset', -1.0)), 5),
                'even': bool(getattr(m, 'use_even_offset', False)),
                'rim': bool(getattr(m, 'use_rim', True)),
            })
        elif t == 'WELD':
            out.append({'type': 'weld', 'distance': round(float(getattr(m, 'merge_threshold', 0.001)), 5)})
        elif t == 'TRIANGULATE':
            out.append({'type': 'triangulate', 'min_vertices': int(getattr(m, 'min_vertices', 4))})
        elif t == 'SUBSURF':
            out.append({
                'type': 'subdivision',
                'levels': int(getattr(m, 'render_levels', getattr(m, 'levels', 1))),
                'simple': getattr(m, 'subdivision_type', 'CATMULL_CLARK') == 'SIMPLE',
                'use_creases': bool(getattr(m, 'use_creases', True)),
                'quality': int(getattr(m, 'quality', 3)),
            })
        elif t == 'BEVEL':
            out.append({
                'type': 'bevel',
                'width': round(float(getattr(m, 'width', 0.1)), 5),
                'segments': int(getattr(m, 'segments', 1)),
                'profile': round(float(getattr(m, 'profile', 0.5)), 5),
                'angle': round(float(getattr(m, 'angle_limit', math.radians(30))), 5),
                'clamp_overlap': bool(getattr(m, 'use_clamp_overlap', True)),
            })
        elif t == 'DECIMATE':
            out.append({'type': 'decimate', 'ratio': round(float(getattr(m, 'ratio', 0.5)), 5)})
        elif t == 'REMESH':
            out.append({'type': 'remesh', 'voxel_size': round(float(getattr(m, 'voxel_size', 0.1)), 5), 'smooth': bool(getattr(m, 'use_smooth_shade', True))})
        elif t == 'SCREW':
            out.append({
                'type': 'screw',
                'angle': round(float(getattr(m, 'angle', math.tau)), 5),
                'steps': int(getattr(m, 'steps', 16)),
                'screw_offset': round(float(getattr(m, 'screw_offset', 0.0)), 5),
                'axis': str(getattr(m, 'axis', 'Z')).lower(),
            })
        elif t == 'SKIN':
            out.append({'type': 'skin', 'radius': 0.05})
        elif t == 'ARMATURE':
            pass  # tratado pelo exportador de skeleton/GLB
        else:
            unsupported.append(t)
    return out, unsupported


def translate_constraints(obj, obj_index_map):
    """Traduz constraints de objeto do Blender para a lista `constraints` do lampião."""
    out = []
    unsupported = []
    ax_map = {
        'TRACK_X': '+x', 'TRACK_Y': '+y', 'TRACK_Z': '+z',
        'TRACK_NEGATIVE_X': '-x', 'TRACK_NEGATIVE_Y': '-y', 'TRACK_NEGATIVE_Z': '-z',
        'UP_X': '+x', 'UP_Y': '+y', 'UP_Z': '+z',
        'FORWARD_X': '+x', 'FORWARD_Y': '+y', 'FORWARD_Z': '+z',
        'FORWARD_NEGATIVE_X': '-x', 'FORWARD_NEGATIVE_Y': '-y', 'FORWARD_NEGATIVE_Z': '-z',
    }
    for c in getattr(obj, 'constraints', []):
        if getattr(c, 'mute', False):
            continue
        t = c.type
        inf = round(float(getattr(c, 'influence', 1.0)), 5)
        tgt_obj = getattr(c, 'target', None)
        tgt = obj_index_map.get(tgt_obj.name) if tgt_obj else None
        if t in ('COPY_LOCATION', 'COPY_ROTATION', 'COPY_SCALE') and tgt is not None:
            d = {'type': t.lower(), 'target': tgt, 'axes': [bool(c.use_x), bool(c.use_y), bool(c.use_z)], 'influence': inf}
            if t == 'COPY_LOCATION':
                d['offset'] = bool(getattr(c, 'use_offset', False))
            out.append(d)
        elif t == 'COPY_TRANSFORMS' and tgt is not None:
            out.append({'type': 'copy_transforms', 'target': tgt, 'influence': inf})
        elif t == 'TRACK_TO' and tgt is not None:
            out.append({
                'type': 'track_to', 'target': tgt,
                'track_axis': ax_map.get(getattr(c, 'track_axis', 'TRACK_NEGATIVE_Z'), '-z'),
                'up_axis': ax_map.get(getattr(c, 'up_axis', 'UP_Y'), '+y'),
                'influence': inf,
            })
        elif t == 'DAMPED_TRACK' and tgt is not None:
            out.append({'type': 'damped_track', 'target': tgt, 'track_axis': ax_map.get(getattr(c, 'track_axis', 'TRACK_NEGATIVE_Z'), '-z'), 'influence': inf})
        elif t == 'FOLLOW_PATH' and tgt is not None:
            out.append({
                'type': 'follow_path', 'target': tgt,
                'offset': round(float(getattr(c, 'offset_factor', 0.0)), 5),
                'follow_curve': bool(getattr(c, 'use_curve_follow', False)),
                'forward_axis': ax_map.get(getattr(c, 'forward_axis', 'FORWARD_X'), '+x'),
                'up_axis': ax_map.get(getattr(c, 'up_axis', 'UP_Z'), '+z'),
                'influence': inf,
            })
        elif t == 'LOCKED_TRACK' and tgt is not None:
            lock = {'LOCK_X': '+x', 'LOCK_Y': '+y', 'LOCK_Z': '+z'}.get(getattr(c, 'lock_axis', 'LOCK_Z'), '+z')
            out.append({'type': 'locked_track', 'target': tgt, 'track_axis': ax_map.get(getattr(c, 'track_axis', 'TRACK_Y'), '+y'), 'lock_axis': lock, 'influence': inf})
        elif t == 'CHILD_OF' and tgt is not None:
            d = {'type': 'child_of', 'target': tgt, 'influence': inf}
            m = getattr(c, 'inverse_matrix', None)
            if m is not None:
                cols = [round(float(m[r][k]), 6) for k in range(4) for r in range(4)]
                if cols != [1.0 if r == k else 0.0 for k in range(4) for r in range(4)]:
                    d['inverse'] = cols  # ordem de coluna, como Mat4::from_cols_array
            out.append(d)
        elif t == 'FLOOR' and tgt is not None:
            out.append({'type': 'floor', 'target': tgt, 'offset': round(float(getattr(c, 'offset', 0.0)), 5), 'influence': inf})
        elif t == 'LIMIT_DISTANCE' and tgt is not None:
            mode = {'LIMITDIST_INSIDE': 'inside', 'LIMITDIST_OUTSIDE': 'outside', 'LIMITDIST_ONSURFACE': 'on_surface'}.get(getattr(c, 'limit_mode', ''), 'inside')
            out.append({'type': 'limit_distance', 'target': tgt, 'distance': round(float(getattr(c, 'distance', 1.0)), 5), 'mode': mode, 'influence': inf})
        elif t == 'STRETCH_TO' and tgt is not None:
            out.append({'type': 'stretch_to', 'target': tgt, 'rest_length': round(float(getattr(c, 'rest_length', 1.0)), 5), 'influence': inf})
        else:
            unsupported.append(t)
    return out, unsupported
