//! Material nodes: each material's graph (`nodes` + `out`) becomes a WGSL function, compiled at load and
//! called by both engines (raster and path). The node functions live in `shaders/nodes_lib.wgsl`.

use crate::scene::Material;
use anyhow::{anyhow, bail, Context};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

/// WGSL node library (shared by both engines).
pub const LIB: &str = include_str!("shaders/nodes_lib.wgsl");

/// Material outputs a graph can link: (name, type, flag, NOut field).
const OUTS: &[(&str, T, u32, &str)] = &[
    ("base", T::C, 1, "base"),
    ("alpha", T::F, 2, "alpha"),
    ("rough", T::F, 4, "rough"),
    ("metal", T::F, 8, "metal"),
    ("emit", T::C, 16, "emit"),
    ("height", T::F, 32, "height"),
    ("transm", T::F, 64, "transm"),
    ("normal", T::V, 128, "normal"),
];
pub const F_ALPHA: u32 = 2;
pub const F_EMIT: u32 = 16;
pub const F_HEIGHT: u32 = 32;
pub const F_TRANSM: u32 = 64;

#[derive(Clone, Copy, PartialEq, Debug)]
enum T {
    F, // number
    V, // vector (becomes a number by its mean)
    C, // color (becomes a number by its luminance)
}

#[derive(Clone, Copy)]
enum Def {
    F(f32),
    V([f32; 3]),
    /// context expression (vector type), e.g. the "generated" coordinate
    Ctx(&'static str),
}

struct Spec {
    ty: &'static str,
    ins: &'static [(&'static str, T, Def)],
    params: &'static [&'static str],
    /// (name, type, expression; `$` = the node's variable). The first one is the default output.
    outs: &'static [(&'static str, T, &'static str)],
}

const GEN: Def = Def::Ctx("c.gen");
const UV: Def = Def::Ctx("vec3f(c.uv, 0.0)");
const fn f(x: f32) -> Def { Def::F(x) }
const fn v(x: f32) -> Def { Def::V([x, x, x]) }

const SPECS: &[Spec] = &[
    Spec {
        ty: "coord",
        ins: &[],
        params: &[],
        outs: &[
            ("generated", T::V, "c.gen"),
            ("object", T::V, "c.obj"),
            ("uv", T::V, "vec3f(c.uv, 0.0)"),
            ("position", T::V, "c.wpos"),
            ("normal", T::V, "c.n"),
            ("incoming", T::V, "c.v"),
            ("reflection", T::V, "reflect(-c.v, c.n)"),
        ],
    },
    Spec {
        ty: "time",
        ins: &[],
        params: &[],
        outs: &[("value", T::F, "c.t")],
    },
    Spec {
        ty: "value",
        ins: &[("value", T::F, f(0.5))],
        params: &[],
        outs: &[("value", T::F, "$")],
    },
    Spec {
        ty: "rgb",
        ins: &[("color", T::C, v(0.8))],
        params: &[],
        outs: &[("color", T::C, "$")],
    },
    Spec {
        ty: "noise",
        ins: &[
            ("vector", T::V, GEN),
            ("scale", T::F, f(5.0)),
            ("detail", T::F, f(2.0)),
            ("roughness", T::F, f(0.5)),
            ("distortion", T::F, f(0.0)),
            ("lacunarity", T::F, f(2.0)),
        ],
        params: &[],
        outs: &[("fac", T::F, "$.a.w"), ("color", T::C, "$.a.xyz")],
    },
    Spec {
        ty: "white_noise",
        ins: &[("vector", T::V, GEN)],
        params: &[],
        outs: &[("value", T::F, "$.a.w"), ("color", T::C, "$.a.xyz")],
    },
    Spec {
        ty: "voronoi",
        ins: &[
            ("vector", T::V, GEN),
            ("scale", T::F, f(5.0)),
            ("randomness", T::F, f(1.0)),
        ],
        params: &["metric", "feature"],
        outs: &[
            ("distance", T::F, "$.a.w"),
            ("color", T::C, "$.a.xyz"),
            ("position", T::V, "$.b.xyz"),
        ],
    },
    Spec {
        ty: "wave",
        ins: &[
            ("vector", T::V, GEN),
            ("scale", T::F, f(5.0)),
            ("distortion", T::F, f(0.0)),
            ("detail", T::F, f(2.0)),
            ("detail_scale", T::F, f(1.0)),
            ("detail_roughness", T::F, f(0.5)),
            ("phase", T::F, f(0.0)),
        ],
        params: &["wave", "direction", "profile"],
        outs: &[("color", T::C, "$.a.xyz"), ("fac", T::F, "$.a.w")],
    },
    Spec {
        ty: "checker",
        ins: &[
            ("vector", T::V, GEN),
            ("color1", T::C, v(0.8)),
            ("color2", T::C, v(0.2)),
            ("scale", T::F, f(5.0)),
        ],
        params: &[],
        outs: &[("color", T::C, "$.a.xyz"), ("fac", T::F, "$.a.w")],
    },
    Spec {
        ty: "gradient",
        ins: &[("vector", T::V, GEN)],
        params: &["kind"],
        outs: &[("color", T::C, "$.a.xyz"), ("fac", T::F, "$.a.w")],
    },
    Spec {
        ty: "brick",
        ins: &[
            ("vector", T::V, GEN),
            ("color1", T::C, v(0.8)),
            ("color2", T::C, v(0.2)),
            ("mortar", T::C, v(0.0)),
            ("scale", T::F, f(5.0)),
            ("mortar_size", T::F, f(0.02)),
            ("mortar_smooth", T::F, f(0.1)),
            ("bias", T::F, f(0.0)),
            ("brick_width", T::F, f(0.5)),
            ("row_height", T::F, f(0.25)),
            ("offset", T::F, f(0.5)),
            ("offset_frequency", T::F, f(2.0)),
            ("squash", T::F, f(1.0)),
            ("squash_frequency", T::F, f(2.0)),
        ],
        params: &[],
        outs: &[("color", T::C, "$.a.xyz"), ("fac", T::F, "$.a.w")],
    },
    Spec {
        ty: "image",
        ins: &[("vector", T::V, UV)],
        params: &["tex"],
        outs: &[("color", T::C, "$.a.xyz"), ("alpha", T::F, "$.a.w")],
    },
    Spec {
        ty: "ramp",
        ins: &[("fac", T::F, f(0.5))],
        params: &["stops", "interp"],
        outs: &[("color", T::C, "$.a.xyz"), ("alpha", T::F, "$.a.w")],
    },
    Spec {
        ty: "math",
        ins: &[
            ("a", T::F, f(0.5)),
            ("b", T::F, f(0.5)),
            ("c", T::F, f(0.5)),
        ],
        params: &["op", "clamp"],
        outs: &[("value", T::F, "$")],
    },
    Spec {
        ty: "vmath",
        ins: &[
            ("a", T::V, v(0.0)),
            ("b", T::V, v(0.0)),
            ("c", T::V, v(0.0)),
            ("scale", T::F, f(1.0)),
        ],
        params: &["op"],
        outs: &[("vector", T::V, "$.a.xyz"), ("value", T::F, "$.a.w")],
    },
    Spec {
        ty: "mix",
        ins: &[
            ("fac", T::F, f(0.5)),
            ("a", T::C, v(0.5)),
            ("b", T::C, v(0.5)),
        ],
        params: &["mode", "clamp"],
        outs: &[("color", T::C, "$")],
    },
    Spec {
        ty: "hsv",
        ins: &[
            ("hue", T::F, f(0.5)),
            ("saturation", T::F, f(1.0)),
            ("value", T::F, f(1.0)),
            ("fac", T::F, f(1.0)),
            ("color", T::C, v(0.8)),
        ],
        params: &[],
        outs: &[("color", T::C, "$")],
    },
    Spec {
        ty: "invert",
        ins: &[("fac", T::F, f(1.0)), ("color", T::C, v(0.0))],
        params: &[],
        outs: &[("color", T::C, "$")],
    },
    Spec {
        ty: "bright_contrast",
        ins: &[
            ("color", T::C, v(1.0)),
            ("bright", T::F, f(0.0)),
            ("contrast", T::F, f(0.0)),
        ],
        params: &[],
        outs: &[("color", T::C, "$")],
    },
    Spec {
        ty: "gamma",
        ins: &[("color", T::C, v(1.0)), ("gamma", T::F, f(1.0))],
        params: &[],
        outs: &[("color", T::C, "$")],
    },
    Spec {
        ty: "rgb_to_bw",
        ins: &[("color", T::C, v(0.5))],
        params: &[],
        outs: &[("value", T::F, "$")],
    },
    Spec {
        ty: "separate",
        ins: &[("vector", T::V, v(0.0))],
        params: &[],
        outs: &[
            ("x", T::F, "$.x"),
            ("y", T::F, "$.y"),
            ("z", T::F, "$.z"),
            ("r", T::F, "$.x"),
            ("g", T::F, "$.y"),
            ("b", T::F, "$.z"),
        ],
    },
    Spec {
        ty: "combine",
        ins: &[
            ("x", T::F, f(0.0)),
            ("y", T::F, f(0.0)),
            ("z", T::F, f(0.0)),
        ],
        params: &[],
        outs: &[("vector", T::V, "$"), ("color", T::C, "$")],
    },
    Spec {
        ty: "mapping",
        ins: &[
            ("vector", T::V, GEN),
            ("location", T::V, v(0.0)),
            ("rotation", T::V, v(0.0)),
            ("scale", T::V, v(1.0)),
        ],
        params: &["kind"],
        outs: &[("vector", T::V, "$")],
    },
    Spec {
        ty: "map_range",
        ins: &[
            ("value", T::F, f(1.0)),
            ("from_min", T::F, f(0.0)),
            ("from_max", T::F, f(1.0)),
            ("to_min", T::F, f(0.0)),
            ("to_max", T::F, f(1.0)),
            ("steps", T::F, f(4.0)),
        ],
        params: &["interp", "clamp"],
        outs: &[("result", T::F, "$")],
    },
    Spec {
        ty: "clamp",
        ins: &[
            ("value", T::F, f(1.0)),
            ("min", T::F, f(0.0)),
            ("max", T::F, f(1.0)),
        ],
        params: &["kind"],
        outs: &[("result", T::F, "$")],
    },
    Spec {
        ty: "fresnel",
        ins: &[("ior", T::F, f(1.45))],
        params: &[],
        outs: &[("fac", T::F, "$")],
    },
    Spec {
        ty: "layer_weight",
        ins: &[("blend", T::F, f(0.5))],
        params: &[],
        outs: &[("fresnel", T::F, "$.a.x"), ("facing", T::F, "$.a.y")],
    },
    Spec {
        ty: "object_info",
        ins: &[],
        params: &[],
        outs: &[
            ("location", T::V, "c.obj_loc"),
            ("object_index", T::F, "c.obj_id"),
            ("material_index", T::F, "f32(c.mi)"),
            ("random", T::F, "nl_obj_rand(c.obj_id)"),
        ],
    },
    Spec {
        ty: "geometry",
        ins: &[],
        params: &[],
        outs: &[
            ("position", T::V, "c.wpos"),
            ("normal", T::V, "c.n"),
            ("true_normal", T::V, "c.ng"),
            ("incoming", T::V, "c.v"),
            ("backfacing", T::F, "c.backfacing"),
            ("parametric", T::V, "vec3f(c.uv, 0.0)"),
        ],
    },
    Spec {
        ty: "light_path",
        ins: &[],
        params: &[],
        outs: &[
            ("is_camera_ray", T::F, "f32((c.ray_flags & 1u) != 0u)"),
            ("is_shadow_ray", T::F, "f32((c.ray_flags & 2u) != 0u)"),
            ("is_diffuse_ray", T::F, "f32((c.ray_flags & 4u) != 0u)"),
            ("is_glossy_ray", T::F, "f32((c.ray_flags & 8u) != 0u)"),
            ("is_singular_ray", T::F, "f32((c.ray_flags & 16u) != 0u)"),
            ("ray_length", T::F, "c.ray_len"),
            ("ray_depth", T::F, "c.ray_depth"),
        ],
    },
    Spec {
        ty: "magic",
        ins: &[
            ("vector", T::V, GEN),
            ("scale", T::F, f(5.0)),
            ("distortion", T::F, f(1.0)),
        ],
        params: &["depth"],
        outs: &[("color", T::C, "$.a.xyz"), ("fac", T::F, "$.a.w")],
    },
    Spec {
        ty: "normal_map",
        ins: &[
            ("strength", T::F, f(1.0)),
            ("color", T::C, Def::V([0.5, 0.5, 1.0])),
        ],
        params: &[],
        outs: &[("normal", T::V, "$")],
    },
    Spec {
        ty: "ao",
        ins: &[("color", T::C, v(1.0)), ("distance", T::F, f(1.0))],
        params: &[],
        outs: &[("color", T::C, "$.a.xyz"), ("ao", T::F, "$.a.w")],
    },
    Spec {
        ty: "quantize",
        ins: &[("color", T::C, v(0.5)), ("steps", T::F, f(4.0))],
        params: &[],
        outs: &[("color", T::C, "$")],
    },
    Spec {
        ty: "tilesheet",
        ins: &[
            ("vector", T::V, UV),
            ("columns", T::F, f(4.0)),
            ("rows", T::F, f(4.0)),
            ("fps", T::F, f(12.0)),
            ("start", T::F, f(0.0)),
            ("count", T::F, f(0.0)),
            ("frame", T::F, f(0.0)),
        ],
        params: &["mode"],
        outs: &[("vector", T::V, "$.a.xyz"), ("index", T::F, "$.a.w")],
    },
    Spec {
        ty: "float_curve",
        ins: &[("fac", T::F, f(1.0)), ("value", T::F, f(0.5))],
        params: &["points", "interp"],
        outs: &[("value", T::F, "$")],
    },
    Spec {
        ty: "rgb_curves",
        ins: &[("fac", T::F, f(1.0)), ("color", T::C, v(0.5))],
        params: &["c", "r", "g", "b", "interp"],
        outs: &[("color", T::C, "$")],
    },
    Spec {
        ty: "vector_rotate",
        ins: &[
            ("vector", T::V, GEN),
            ("center", T::V, v(0.0)),
            ("axis", T::V, Def::V([0.0, 0.0, 1.0])),
            ("angle", T::F, f(0.0)),
            ("rotation", T::V, v(0.0)),
        ],
        params: &["kind", "invert"],
        outs: &[("vector", T::V, "$")],
    },
    Spec {
        ty: "gabor",
        ins: &[
            ("vector", T::V, GEN),
            ("scale", T::F, f(5.0)),
            ("frequency", T::F, f(2.0)),
            ("anisotropy", T::F, f(1.0)),
            ("orientation", T::F, f(0.785_398_2)),
            ("direction", T::V, Def::V([0.707_106_8, 0.707_106_8, 0.0])),
        ],
        params: &["dims"],
        outs: &[
            ("value", T::F, "$.a.x"),
            ("phase", T::F, "$.a.y"),
            ("intensity", T::F, "$.a.z"),
        ],
    },
    Spec {
        ty: "curvature",
        ins: &[("radius", T::F, f(0.05))],
        params: &[],
        outs: &[
            ("fac", T::F, "$.a.x"),
            ("convex", T::F, "$.a.y"),
            ("concave", T::F, "$.a.z"),
            ("curvature", T::F, "$.a.w"),
        ],
    },
];

/// Input aliases (combine accepts r/g/b).
fn alias<'a>(ty: &str, k: &'a str) -> &'a str {
    match (ty, k) {
        ("combine", "r") => "x",
        ("combine", "g") => "y",
        ("combine", "b") => "z",
        _ => k,
    }
}

const MATH_OPS: &[&str] = &[
    "add", "subtract", "multiply", "divide", "multiply_add", "power", "logarithm", "sqrt", "inverse_sqrt", "absolute", "exponent",
    "minimum", "maximum", "less_than", "greater_than", "sign", "compare", "smooth_min", "smooth_max", "round", "floor", "ceil",
    "truncate", "fraction", "modulo", "floored_modulo", "wrap", "snap", "pingpong", "sine", "cosine", "tangent", "arcsine",
    "arccosine", "arctangent", "arctan2", "sinh", "cosh", "tanh", "radians", "degrees",
];
const MATH_ALIAS: &[(&str, &str)] = &[
    ("+", "add"), ("-", "subtract"), ("*", "multiply"), ("/", "divide"), ("sub", "subtract"), ("mul", "multiply"), ("div", "divide"),
    ("pow", "power"), ("log", "logarithm"), ("abs", "absolute"), ("exp", "exponent"), ("min", "minimum"), ("max", "maximum"),
    ("lt", "less_than"), ("gt", "greater_than"), ("mod", "modulo"), ("fract", "fraction"), ("sin", "sine"), ("cos", "cosine"),
    ("tan", "tangent"), ("asin", "arcsine"), ("acos", "arccosine"), ("atan", "arctangent"), ("atan2", "arctan2"),
];
const VMATH_OPS: &[&str] = &[
    "add", "subtract", "multiply", "divide", "multiply_add", "cross_product", "project", "reflect", "dot_product", "distance",
    "length", "scale", "normalize", "absolute", "minimum", "maximum", "floor", "ceil", "fraction", "modulo", "wrap", "snap",
    "sine", "cosine", "tangent",
];
const VMATH_ALIAS: &[(&str, &str)] = &[
    ("+", "add"), ("-", "subtract"), ("*", "multiply"), ("/", "divide"), ("cross", "cross_product"), ("dot", "dot_product"),
    ("abs", "absolute"), ("min", "minimum"), ("max", "maximum"), ("fract", "fraction"), ("mod", "modulo"), ("sin", "sine"),
    ("cos", "cosine"), ("tan", "tangent"),
];
const MIX_MODES: &[&str] = &[
    "mix", "add", "multiply", "screen", "overlay", "subtract", "divide", "difference", "darken", "lighten", "dodge", "burn",
    "soft_light", "linear_light", "exclusion",
];

/// A compiled graph: id (1..) stored in the material and the outputs it links (F_* flags).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Graph {
    pub id: u32,
    pub sets: u32,
}

pub struct Compiled {
    /// WGSL of all graphs + `node_graph`/`node_height` (always present, even without a graph)
    pub wgsl: String,
    pub graphs: HashMap<String, Graph>,
    /// animated inputs, in the order of their `ngp` slots (the graphs' parameter buffer)
    pub params: Vec<Param>,
}

/// Animated node inputs (by an `anim` curve or by `mat.<m>.nodes` in frames.jsonl): (material, node, input).
/// Only these read the `ngp` buffer; the others stay constant in the generated code.
pub type Anim = std::collections::BTreeSet<(String, String, String)>;

/// An animated input: where it is and the scene value (before any frame).
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub mat: String,
    pub node: String,
    pub input: String,
    /// 1 = number, 3 = vector/color
    pub dim: usize,
    pub init: [f32; 4],
}

/// Number of components of a node input (1 number, 3 vector/color), for curves and frames that animate it.
pub fn input_dim(m: &Material, node: &str, input: &str) -> anyhow::Result<usize> {
    let n = m.nodes.as_ref().and_then(|ns| ns.get(node)).ok_or_else(|| anyhow!("node \"{node}\" does not exist in the material"))?;
    let ty = n.get("type").and_then(|t| t.as_str()).ok_or_else(|| anyhow!("node \"{node}\" without \"type\""))?;
    let spec = SPECS.iter().find(|s| s.ty == ty).ok_or_else(|| anyhow!("node \"{node}\": unknown type \"{ty}\""))?;
    let k = alias(ty, input);
    let (_, t, _) = spec.ins.iter().find(|i| i.0 == k).ok_or_else(|| {
        anyhow!("node \"{node}\" ({ty}): \"{input}\" is not an animatable input (inputs {:?})", spec.ins.iter().map(|i| i.0).collect::<Vec<_>>())
    })?;
    Ok(if *t == T::F { 1 } else { 3 })
}

/// Empty code: no material with a graph (probe, tests).
pub fn empty() -> String {
    gen_dispatch(&[])
}

fn gen_dispatch(ids: &[(u32, bool)]) -> String {
    let mut s = String::from("fn node_graph(id: u32, c: NCtx, d: NOut) -> NOut {\n    switch id {\n");
    for (id, _) in ids {
        let _ = writeln!(s, "        case {id}u: {{ return ng_{id}(c, d); }}");
    }
    s.push_str("        default: { return d; }\n    }\n}\nfn node_height(id: u32, c: NCtx) -> f32 {\n    switch id {\n");
    for (id, h) in ids {
        if *h {
            let _ = writeln!(s, "        case {id}u: {{ return nh_{id}(c); }}");
        }
    }
    s.push_str("        default: { return 0.0; }\n    }\n}\n");
    s
}

/// Compiles the material graphs (in the given order; ids 1, 2, …). `anim`: inputs that change over time.
pub fn compile(mats: &[(&String, &Material)], anim: &Anim) -> anyhow::Result<Compiled> {
    let mut wgsl = String::new();
    let mut graphs = HashMap::new();
    let mut ids = Vec::new();
    let mut params = Vec::new();
    for (mat, node, input) in anim {
        let m = mats.iter().find(|(n, _)| *n == mat).ok_or_else(|| anyhow!("animated input {mat}.nodes.{node}.{input}: material \"{mat}\" does not exist"))?;
        input_dim(m.1, node, input).with_context(|| format!("material \"{mat}\": animated input nodes.{node}.{input}"))?;
    }
    for (name, m) in mats {
        if m.nodes.is_none() && m.out.is_none() {
            continue;
        }
        let id = ids.len() as u32 + 1;
        let (code, sets) = compile_one(id, name, m, anim, &mut params).with_context(|| format!("material \"{name}\""))?;
        wgsl.push_str(&code);
        ids.push((id, sets & F_HEIGHT != 0));
        graphs.insert((*name).clone(), Graph { id, sets });
    }
    wgsl.push_str(&gen_dispatch(&ids));
    Ok(Compiled { wgsl, graphs, params })
}

struct Node<'a> {
    name: &'a str,
    spec: &'static Spec,
    obj: &'a serde_json::Map<String, Value>,
}

struct Ctx<'a> {
    id: u32,
    nodes: Vec<Node<'a>>,
    ix: HashMap<&'a str, usize>,
    mat: &'a Material,
    /// animated (node, input) → slot in `ngp`
    slots: HashMap<(usize, &'static str), usize>,
}

fn lit(x: f64) -> anyhow::Result<String> {
    anyhow::ensure!(x.is_finite(), "invalid number");
    Ok(format!("{:?}", x as f32))
}

fn conv(e: String, from: T, to: T) -> String {
    match (from, to) {
        (T::F, T::F) | (T::V, T::V) | (T::C, T::C) | (T::V, T::C) | (T::C, T::V) => e,
        (T::F, _) => format!("vec3f({e})"),
        (T::V, T::F) => format!("nl_avg({e})"),
        (T::C, T::F) => format!("nl_lum({e})"),
    }
}

fn vec_lit(a: &[Value]) -> anyhow::Result<String> {
    anyhow::ensure!(a.len() == 3 || a.len() == 4, "vector/color needs 3 numbers (or 4, alpha is ignored)");
    let xs: Vec<String> = a[..3].iter().map(|x| x.as_f64().ok_or_else(|| anyhow!("vector with a non-numeric item")).and_then(lit)).collect::<anyhow::Result<_>>()?;
    Ok(format!("vec3f({}, {}, {})", xs[0], xs[1], xs[2]))
}

impl<'a> Ctx<'a> {
    /// Node and output of a "node" or "node.output" link.
    fn link(&self, s: &str) -> anyhow::Result<(usize, usize)> {
        let (n, o) = if self.ix.contains_key(s) {
            (s, None)
        } else if let Some((a, b)) = s.rsplit_once('.') {
            (a, Some(b))
        } else {
            (s, None)
        };
        let k = *self.ix.get(n).ok_or_else(|| anyhow!("link to a nonexistent node \"{n}\""))?;
        let sp = self.nodes[k].spec;
        let oi = match o {
            None => 0,
            Some(o) => sp.outs.iter().position(|x| x.0 == o).ok_or_else(|| {
                anyhow!("node \"{n}\" ({}) has no output \"{o}\" (it has {:?})", sp.ty, sp.outs.iter().map(|x| x.0).collect::<Vec<_>>())
            })?,
        };
        Ok((k, oi))
    }

    fn out_expr(&self, k: usize, oi: usize) -> (String, T) {
        let (_, t, e) = self.nodes[k].spec.outs[oi];
        (e.replace('$', &format!("n{k}")), t)
    }

    /// Expression (already converted to `want`) of an input value.
    fn value(&self, v: &Value, want: T) -> anyhow::Result<String> {
        match v {
            Value::Number(x) => {
                let e = lit(x.as_f64().unwrap_or(f64::NAN))?;
                Ok(conv(e, T::F, want))
            }
            Value::Array(a) => {
                anyhow::ensure!(want != T::F, "expected a number, got a list");
                vec_lit(a)
            }
            Value::String(s) => {
                let (k, oi) = self.link(s)?;
                let (e, t) = self.out_expr(k, oi);
                Ok(conv(e, t, want))
            }
            _ => bail!("invalid value {v} (use a number, [r, g, b] or \"node.output\")"),
        }
    }

    /// Nodes the expression depends on (links).
    fn deps(&self, k: usize) -> anyhow::Result<Vec<usize>> {
        let mut d = Vec::new();
        let n = &self.nodes[k];
        for (key, val) in n.obj {
            let key = alias(n.spec.ty, key);
            if n.spec.ins.iter().any(|i| i.0 == key) {
                if let Value::String(s) = val {
                    d.push(self.link(s).with_context(|| format!("node \"{}\", input \"{key}\"", n.name))?.0);
                }
            }
        }
        Ok(d)
    }

    /// Topological order (dependencies first) of the nodes reachable from `roots`.
    fn order(&self, roots: &[usize]) -> anyhow::Result<Vec<usize>> {
        let mut st = vec![0u8; self.nodes.len()]; // 0 unseen, 1 on the stack, 2 done
        let mut out = Vec::new();
        fn visit(c: &Ctx, k: usize, st: &mut Vec<u8>, out: &mut Vec<usize>) -> anyhow::Result<()> {
            match st[k] {
                2 => return Ok(()),
                1 => bail!("cycle in the graph through node \"{}\"", c.nodes[k].name),
                _ => {}
            }
            st[k] = 1;
            for d in c.deps(k)? {
                visit(c, d, st, out)?;
            }
            st[k] = 2;
            out.push(k);
            Ok(())
        }
        for &r in roots {
            visit(self, r, &mut st, &mut out)?;
        }
        Ok(out)
    }

    fn enm(&self, n: &Node, key: &str, names: &[&str], aliases: &[(&str, &str)], def: u32) -> anyhow::Result<u32> {
        let Some(v) = n.obj.get(key) else { return Ok(def) };
        let s = v.as_str().ok_or_else(|| anyhow!("node \"{}\": \"{key}\" must be a string", n.name))?;
        let s = aliases.iter().find(|a| a.0 == s).map(|a| a.1).unwrap_or(s);
        names.iter().position(|x| *x == s).map(|i| i as u32).ok_or_else(|| anyhow!("node \"{}\": \"{key}\": \"{s}\" (use {:?})", n.name, names))
    }

    fn flag(&self, n: &Node, key: &str, def: bool) -> anyhow::Result<bool> {
        match n.obj.get(key) {
            None => Ok(def),
            Some(Value::Bool(b)) => Ok(*b),
            Some(_) => bail!("node \"{}\": \"{key}\" must be true/false", n.name),
        }
    }

    /// The node's `let nK = …;` line (and helper functions, like the ramp's, in `aux`).
    fn emit(&self, k: usize, aux: &mut String) -> anyhow::Result<Option<String>> {
        let n = &self.nodes[k];
        let sp = n.spec;
        let mut a: Vec<String> = Vec::new();
        let mut linked: Vec<bool> = Vec::new();
        for (iname, t, def) in sp.ins {
            let given = n.obj.iter().find(|(key, _)| alias(sp.ty, key) == *iname).map(|x| x.1);
            linked.push(given.is_some());
            if let Some(i) = self.slots.get(&(k, *iname)) {
                a.push(if *t == T::F { format!("ngp[{i}u].x") } else { format!("ngp[{i}u].xyz") });
                continue;
            }
            a.push(match given {
                Some(v) => self.value(v, *t).with_context(|| format!("node \"{}\", input \"{iname}\"", n.name))?,
                None => match def {
                    Def::F(x) => conv(format!("{:?}", x), T::F, *t),
                    Def::V(x) => format!("vec3f({:?}, {:?}, {:?})", x[0], x[1], x[2]),
                    Def::Ctx(e) => e.to_string(),
                },
            });
        }
        let e = match sp.ty {
            "coord" | "time" | "object_info" | "geometry" | "light_path" => return Ok(None),
            "value" => a[0].clone(),
            "rgb" => a[0].clone(),
            "noise" => format!("nl_noise({}, {}, {}, {}, {}, {})", a[0], a[1], a[2], a[3], a[4], a[5]),
            "white_noise" => format!("nl_white({})", a[0]),
            "voronoi" => {
                let m = self.enm(n, "metric", &["euclidean", "manhattan", "chebyshev"], &[], 0)?;
                let f = self.enm(n, "feature", &["f1", "f2", "distance_to_edge"], &[("edge", "distance_to_edge")], 0)?;
                format!("nl_voronoi({}, {}, {}, {m}u, {f}u)", a[0], a[1], a[2])
            }
            "wave" => {
                let w = self.enm(n, "wave", &["bands", "rings"], &[], 0)?;
                let d = self.enm(n, "direction", &["x", "y", "z", "diagonal"], &[("spherical", "diagonal")], if w == 1 { 3 } else { 0 })?;
                let p = self.enm(n, "profile", &["sin", "saw", "tri"], &[("sine", "sin"), ("triangle", "tri")], 0)?;
                format!("nl_wave({}, {}, {}, {}, {}, {}, {}, {w}u, {d}u, {p}u)", a[0], a[1], a[2], a[3], a[4], a[5], a[6])
            }
            "checker" => format!("nl_checker({}, {}, {}, {})", a[0], a[1], a[2], a[3]),
            "gradient" => {
                let g = self.enm(n, "kind", &["linear", "quadratic", "easing", "diagonal", "spherical", "quadratic_sphere", "radial"], &[], 0)?;
                format!("nl_gradient({}, {g}u)", a[0])
            }
            "brick" => format!("nl_brick({})", a.join(", ")),
            "image" => {
                let slot = self.enm(n, "tex", &["albedo", "emit", "bump"], &[], 0)?;
                let m = self.mat;
                let have = [m.albedo_tex.is_some(), m.emit_tex.is_some(), m.bump_tex.is_some()][slot as usize];
                anyhow::ensure!(have, "node \"{}\": tex \"{}\" but the material has no {}_tex", n.name, ["albedo", "emit", "bump"][slot as usize], ["albedo", "emit", "bump"][slot as usize]);
                format!("NR(n_img({slot}u, ({}).xy, {}u, c), vec4f(0.0))", a[0], linked[0] as u32)
            }
            "ramp" => {
                let interp = self.enm(n, "interp", &["linear", "constant", "ease"], &[], 0)?;
                let fname = format!("nr_{}_{k}", self.id);
                aux.push_str(&ramp_fn(&fname, n.obj.get("stops"), interp).with_context(|| format!("node \"{}\"", n.name))?);
                format!("{fname}({})", a[0])
            }
            "math" => {
                let op = self.enm(n, "op", MATH_OPS, MATH_ALIAS, 0)?;
                let e = format!("nl_math({op}u, {}, {}, {})", a[0], a[1], a[2]);
                if self.flag(n, "clamp", false)? { format!("clamp({e}, 0.0, 1.0)") } else { e }
            }
            "vmath" => {
                let op = self.enm(n, "op", VMATH_OPS, VMATH_ALIAS, 0)?;
                format!("nl_vmath({op}u, {}, {}, {}, {})", a[0], a[1], a[2], a[3])
            }
            "mix" => {
                let md = self.enm(n, "mode", MIX_MODES, &[], 0)?;
                let e = format!("nl_mix({md}u, {}, {}, {})", a[0], a[1], a[2]);
                if self.flag(n, "clamp", false)? { format!("clamp({e}, vec3f(0.0), vec3f(1.0))") } else { e }
            }
            "hsv" => format!("nl_hsv({}, {}, {}, {}, {})", a[0], a[1], a[2], a[3], a[4]),
            "invert" => format!("mix({1}, 1.0 - {1}, {0})", a[0], a[1]),
            "bright_contrast" => format!("max((1.0 + {2}) * {0} + ({1} - {2} * 0.5), vec3f(0.0))", a[0], a[1], a[2]),
            "gamma" => format!("pow(max({}, vec3f(0.0)), vec3f({}))", a[0], a[1]),
            "rgb_to_bw" => format!("nl_lum({})", a[0]),
            "separate" => a[0].clone(),
            "combine" => format!("vec3f({}, {}, {})", a[0], a[1], a[2]),
            "mapping" => {
                let t = self.enm(n, "kind", &["point", "texture", "vector", "normal"], &[], 0)?;
                format!("nl_mapping({}, {}, {}, {}, {t}u)", a[0], a[1], a[2], a[3])
            }
            "map_range" => {
                let t = self.enm(n, "interp", &["linear", "stepped", "smoothstep", "smootherstep"], &[], 0)?;
                let cl = self.flag(n, "clamp", true)?;
                format!("nl_map_range({}, {}, {}, {}, {}, {}, {t}u, {cl})", a[0], a[1], a[2], a[3], a[4], a[5])
            }
            "clamp" => {
                let t = self.enm(n, "kind", &["minmax", "range"], &[], 0)?;
                if t == 0 { format!("clamp({0}, {1}, max({1}, {2}))", a[0], a[1], a[2]) } else { format!("clamp({0}, min({1}, {2}), max({1}, {2}))", a[0], a[1], a[2]) }
            }
            "fresnel" => format!("nl_fresnel({}, c)", a[0]),
            "layer_weight" => format!("nl_layer_weight({}, c)", a[0]),
            "magic" => {
                let d = match n.obj.get("depth") {
                    None => 2i32,
                    Some(v) => v.as_i64().ok_or_else(|| anyhow!("node \"{}\": \"depth\" must be an integer", n.name))?.clamp(0, 10) as i32,
                };
                format!("nl_magic({}, {}, {}, {d})", a[0], a[1], a[2])
            }
            "normal_map" => format!("nl_normal_map({}, {}, c)", a[0], a[1]),
            "ao" => format!("nl_ao({}, {}, c)", a[0], a[1]),
            "quantize" => format!("nl_quantize({}, {})", a[0], a[1]),
            "tilesheet" => {
                let m = self.enm(
                    n,
                    "mode",
                    &["loop", "once", "pingpong"],
                    &[("ping_pong", "pingpong")],
                    0,
                )?;
                format!(
                    "nl_tilesheet({}, {}, {}, {}, {}, {}, {}, {m}u, c.t)",
                    a[0], a[1], a[2], a[3], a[4], a[5], a[6]
                )
            }
            "float_curve" => {
                let smooth = self.enm(n, "interp", &["smooth", "linear"], &[], 0)? == 0;
                let fname = format!("nc_{}_{k}", self.id);
                let pts = n.obj.get("points").ok_or_else(|| {
                    anyhow!(
                        "node \"{}\": float_curve needs \"points\": [[x, y], …]",
                        n.name
                    )
                })?;
                aux.push_str(
                    &curve_fn(&fname, pts, smooth)
                        .with_context(|| format!("node \"{}\"", n.name))?,
                );
                format!("mix({1}, {fname}({1}), clamp({0}, 0.0, 1.0))", a[0], a[1])
            }
            "rgb_curves" => {
                let smooth = self.enm(n, "interp", &["smooth", "linear"], &[], 0)? == 0;
                let mut f = Vec::new();
                for ch in ["c", "r", "g", "b"] {
                    match n.obj.get(ch) {
                        Some(pts) => {
                            let fname = format!("nc_{}_{k}_{ch}", self.id);
                            aux.push_str(
                                &curve_fn(&fname, pts, smooth).with_context(|| {
                                    format!("node \"{}\", curve \"{ch}\"", n.name)
                                })?,
                            );
                            f.push(Some(fname));
                        }
                        None => f.push(None),
                    }
                }
                anyhow::ensure!(f.iter().any(|x| x.is_some()), "node \"{}\": rgb_curves needs at least one of \"c\", \"r\", \"g\", \"b\" ([[x, y], …])", n.name);
                let ap = |name: &Option<String>, e: String| match name {
                    Some(fname) => format!("{fname}({e})"),
                    None => e,
                };
                let col = format!("rc{k}");
                let comp = |i: usize, ax: &str| ap(&f[i + 1], ap(&f[0], format!("{col}.{ax}")));
                let fname = format!("nrc_{}_{k}", self.id);
                aux.push_str(&format!(
                    "fn {fname}({col}: vec3f) -> vec3f {{\n    return vec3f({}, {}, {});\n}}\n",
                    comp(0, "x"),
                    comp(1, "y"),
                    comp(2, "z")
                ));
                format!("mix({1}, {fname}({1}), clamp({0}, 0.0, 1.0))", a[0], a[1])
            }
            "vector_rotate" => {
                let t = self.enm(
                    n,
                    "kind",
                    &["axis_angle", "x", "y", "z", "euler_xyz"],
                    &[
                        ("axis", "axis_angle"),
                        ("euler", "euler_xyz"),
                        ("x_axis", "x"),
                        ("y_axis", "y"),
                        ("z_axis", "z"),
                    ],
                    0,
                )?;
                let inv = self.flag(n, "invert", false)?;
                format!(
                    "nl_vrotate({}, {}, {}, {}, {}, {t}u, {inv})",
                    a[0], a[1], a[2], a[3], a[4]
                )
            }
            "gabor" => {
                let d = self.enm(n, "dims", &["2d", "3d"], &[], 0)?;
                format!(
                    "nl_gabor({}, {}, {}, {}, {}, {}, {})",
                    a[0],
                    a[1],
                    a[2],
                    a[3],
                    a[4],
                    a[5],
                    d == 1
                )
            }
            "curvature" => format!("nl_curvature({}, c)", a[0]),
            t => bail!("node type without code: {t}"),
        };
        Ok(Some(format!("    let n{k} = {e};\n")))
    }
}

/// WGSL function of a curve through `points` [[x, y], …] (sorted by x; flat beyond the ends): monotone cubic
/// (Fritsch–Carlson, no overshoot between points) or straight segments.
fn curve_fn(name: &str, points: &Value, smooth: bool) -> anyhow::Result<String> {
    let arr = points
        .as_array()
        .ok_or_else(|| anyhow!("curve points: [[x, y], …]"))?;
    anyhow::ensure!(!arr.is_empty(), "curve without points");
    let mut p: Vec<(f64, f64)> = Vec::new();
    for q in arr {
        let xy = q
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or_else(|| anyhow!("curve point: [x, y]"))?;
        let x = xy[0]
            .as_f64()
            .ok_or_else(|| anyhow!("curve point x must be a number"))?;
        let y = xy[1]
            .as_f64()
            .ok_or_else(|| anyhow!("curve point y must be a number"))?;
        anyhow::ensure!(
            x.is_finite() && y.is_finite(),
            "curve point with an invalid number"
        );
        p.push((x, y));
    }
    p.sort_by(|a, b| a.0.total_cmp(&b.0));
    p.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-9);
    let n = p.len();
    let mut s = format!(
        "fn {name}(x: f32) -> f32 {{\n    if (x <= {:?}) {{ return {:?}; }}\n",
        p[0].0 as f32, p[0].1 as f32
    );
    if n > 1 {
        let d: Vec<f64> = p
            .windows(2)
            .map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0))
            .collect();
        let mut m = vec![0.0; n];
        m[0] = d[0];
        m[n - 1] = d[n - 2];
        for i in 1..n - 1 {
            m[i] = if d[i - 1] * d[i] <= 0.0 {
                0.0
            } else {
                (d[i - 1] + d[i]) / 2.0
            };
        }
        for i in 0..n - 1 {
            if d[i] == 0.0 {
                m[i] = 0.0;
                m[i + 1] = 0.0;
                continue;
            }
            let (al, be) = (m[i] / d[i], m[i + 1] / d[i]);
            let r = al * al + be * be;
            if r > 9.0 {
                let t = 3.0 / r.sqrt();
                m[i] = t * al * d[i];
                m[i + 1] = t * be * d[i];
            }
        }
        for i in 0..n - 1 {
            let ((x0, y0), (x1, y1)) = (p[i], p[i + 1]);
            let h = x1 - x0;
            let body = if smooth {
                format!(
                    "let t = (x - {:?}) / {:?}; let t2 = t * t; let t3 = t2 * t; return (2.0 * t3 - 3.0 * t2 + 1.0) * {:?} + (t3 - 2.0 * t2 + t) * {:?} + (-2.0 * t3 + 3.0 * t2) * {:?} + (t3 - t2) * {:?};",
                    x0 as f32, h as f32, y0 as f32, (h * m[i]) as f32, y1 as f32, (h * m[i + 1]) as f32
                )
            } else {
                format!(
                    "return mix({:?}, {:?}, (x - {:?}) / {:?});",
                    y0 as f32, y1 as f32, x0 as f32, h as f32
                )
            };
            let _ = writeln!(s, "    if (x <= {:?}) {{ {body} }}", x1 as f32);
        }
    }
    let _ = writeln!(s, "    return {:?};\n}}", p[n - 1].1 as f32);
    Ok(s)
}

/// WGSL function of the color ramp: stops [[pos, [r,g,b]], [pos, [r,g,b,a]], …], interpolation 0 linear, 1 constant, 2 smooth.
fn ramp_fn(name: &str, stops: Option<&Value>, interp: u32) -> anyhow::Result<String> {
    let st = stops.and_then(|v| v.as_array()).ok_or_else(|| anyhow!("ramp needs \"stops\": [[pos, [r, g, b]], …]"))?;
    anyhow::ensure!(!st.is_empty(), "ramp without stops");
    let mut ps: Vec<(f32, [f32; 4])> = Vec::new();
    for s in st {
        let a = s.as_array().filter(|a| a.len() == 2).ok_or_else(|| anyhow!("ramp stop: [pos, [r, g, b]] or [pos, [r, g, b, a]]"))?;
        let p = a[0].as_f64().ok_or_else(|| anyhow!("stop position must be a number"))? as f32;
        let c = a[1].as_array().filter(|c| c.len() == 3 || c.len() == 4).ok_or_else(|| anyhow!("stop color: [r, g, b] or [r, g, b, a]"))?;
        let mut col = [0.0, 0.0, 0.0, 1.0];
        for (i, x) in c.iter().enumerate() {
            col[i] = x.as_f64().ok_or_else(|| anyhow!("stop color with a non-numeric item"))? as f32;
        }
        anyhow::ensure!(p.is_finite() && col.iter().all(|x| x.is_finite()), "stop with an invalid number");
        ps.push((p, col));
    }
    ps.sort_by(|a, b| a.0.total_cmp(&b.0));
    let c4 = |c: [f32; 4]| format!("vec4f({:?}, {:?}, {:?}, {:?})", c[0], c[1], c[2], c[3]);
    let mut s = format!("fn {name}(x: f32) -> NR {{\n    let t = clamp(x, 0.0, 1.0);\n    var c = {};\n", c4(ps[0].1));
    for w in ps.windows(2) {
        let ((p0, c0), (p1, c1)) = (w[0], w[1]);
        let body = match interp {
            1 => c4(c0),
            _ => {
                let e = if interp == 2 { "smoothstep(0.0, 1.0, u)" } else { "u" };
                format!("mix({}, {}, {e})", c4(c0), c4(c1))
            }
        };
        let _ = writeln!(s, "    if (t >= {:?}) {{ let u = clamp((t - {:?}) / {:?}, 0.0, 1.0); c = {body}; }}", p0, p0, (p1 - p0).max(1e-6));
    }
    let last = ps[ps.len() - 1];
    let _ = writeln!(s, "    if (t >= {:?}) {{ c = {}; }}", last.0, c4(last.1));
    s.push_str("    return NR(c, vec4f(0.0));\n}\n");
    Ok(s)
}

fn compile_one(id: u32, mname: &str, m: &Material, anim: &Anim, params: &mut Vec<Param>) -> anyhow::Result<(String, u32)> {
    let empty = BTreeMap::new();
    let nodes_in = m.nodes.as_ref().unwrap_or(&empty);
    let outs = m.out.as_ref().ok_or_else(|| anyhow!("\"nodes\" without \"out\": say which outputs the graph links (base, rough, emit, height…)"))?;
    let mut nodes = Vec::new();
    let mut ix = HashMap::new();
    for (name, v) in nodes_in {
        let obj = v.as_object().ok_or_else(|| anyhow!("node \"{name}\" must be an object {{\"type\": …}}"))?;
        let ty = obj.get("type").and_then(|t| t.as_str()).ok_or_else(|| anyhow!("node \"{name}\" without \"type\""))?;
        let spec = SPECS.iter().find(|s| s.ty == ty).ok_or_else(|| {
            anyhow!("node \"{name}\": unknown type \"{ty}\" (use {:?})", SPECS.iter().map(|s| s.ty).collect::<Vec<_>>())
        })?;
        for key in obj.keys() {
            let k = alias(ty, key);
            anyhow::ensure!(
                k == "type" || spec.ins.iter().any(|i| i.0 == k) || spec.params.contains(&k),
                "node \"{name}\" ({ty}): unknown field \"{key}\" (inputs {:?}, options {:?})",
                spec.ins.iter().map(|i| i.0).collect::<Vec<_>>(),
                spec.params
            );
        }
        ix.insert(name.as_str(), nodes.len());
        nodes.push(Node { name, spec, obj });
    }
    // animated inputs: one slot in `ngp` each, with the scene value as the initial one
    let mut slots = HashMap::new();
    for (mat, node, input) in anim.iter().filter(|a| a.0 == mname) {
        let _ = mat;
        let k = *ix.get(node.as_str()).ok_or_else(|| anyhow!("animated input: node \"{node}\" does not exist"))?;
        let n: &Node = &nodes[k];
        let key = alias(n.spec.ty, input);
        let (iname, t, def) = n.spec.ins.iter().find(|i| i.0 == key).ok_or_else(|| anyhow!("node \"{node}\": \"{input}\" is not an animatable input"))?;
        let given = n.obj.iter().find(|(kk, _)| alias(n.spec.ty, kk) == *iname).map(|x| x.1);
        let num = |v: &Value| v.as_f64().filter(|x| x.is_finite()).map(|x| x as f32).ok_or_else(|| anyhow!("node \"{node}\", input \"{input}\": invalid number"));
        let init = match (given, def) {
            (Some(Value::Number(_)), _) => { let x = num(given.unwrap())?; [x, x, x, 0.0] }
            (Some(Value::Array(a)), _) if a.len() >= 3 && *t != T::F => [num(&a[0])?, num(&a[1])?, num(&a[2])?, 0.0],
            (Some(Value::String(_)), _) => bail!("node \"{node}\", input \"{input}\": linked to another node, cannot be animated"),
            (Some(v), _) => bail!("node \"{node}\", input \"{input}\": invalid value {v}"),
            (None, Def::F(x)) => [*x, *x, *x, 0.0],
            (None, Def::V(x)) => [x[0], x[1], x[2], 0.0],
            (None, Def::Ctx(_)) => bail!("node \"{node}\", input \"{input}\": no value in the scene (the default comes from the surface); give it a value to animate it"),
        };
        slots.insert((k, *iname), params.len());
        params.push(Param { mat: mname.to_string(), node: node.clone(), input: iname.to_string(), dim: if *t == T::F { 1 } else { 3 }, init });
    }
    let cx = Ctx { id, nodes, ix, mat: m, slots };
    // validate all nodes (including those no output uses) and the links
    for k in 0..cx.nodes.len() {
        cx.deps(k)?;
    }
    let mut sets = 0u32;
    let mut roots = Vec::new();
    let mut h_roots = Vec::new();
    for (oname, ov) in outs {
        let (_, _, flag, _) = OUTS.iter().find(|o| o.0 == oname).ok_or_else(|| anyhow!("unknown output \"{oname}\" (use {:?})", OUTS.iter().map(|o| o.0).collect::<Vec<_>>()))?;
        sets |= flag;
        if let Value::String(s) = ov {
            let k = cx.link(s).with_context(|| format!("out.{oname}"))?.0;
            roots.push(k);
            if *flag == F_HEIGHT {
                h_roots.push(k);
            }
        }
    }
    let mut aux = String::new();
    let mut body = String::new();
    for k in cx.order(&roots)? {
        if let Some(l) = cx.emit(k, &mut aux)? {
            body.push_str(&l);
        }
    }
    let mut s = String::new();
    let _ = writeln!(s, "fn ng_{id}(c: NCtx, d: NOut) -> NOut {{\n    var o = d;");
    s.push_str(&body);
    for (oname, ov) in outs {
        let (_, t, flag, field) = OUTS.iter().find(|o| o.0 == oname).unwrap();
        let e = cx.value(ov, *t).with_context(|| format!("out.{oname}"))?;
        let _ = writeln!(s, "    o.{field} = {e};\n    o.flags |= {flag}u;");
    }
    s.push_str("    return o;\n}\n");
    if let Some(hv) = outs.get("height") {
        let mut hb = String::new();
        let mut dummy = String::new();
        for k in cx.order(&h_roots)? {
            if let Some(l) = cx.emit(k, &mut dummy)? {
                hb.push_str(&l);
            }
        }
        let _ = writeln!(s, "fn nh_{id}(c: NCtx) -> f32 {{\n{hb}    return {};\n}}", cx.value(hv, T::F)?);
    }
    Ok((format!("{aux}{s}"), sets))
}

/// Surface evaluation context for CPU node-graph / shader-shorthand evaluation (e.g. UV bake).
#[derive(Clone, Copy, Debug)]
pub struct EvalCtx {
    pub pos: glam::Vec3,
    pub obj: glam::Vec3,
    pub gen: glam::Vec3,
    pub nrm: glam::Vec3,
    pub uv: glam::Vec2,
    pub curv: f32,
    pub cavity: f32,
    pub edges: f32,
    #[allow(dead_code)]
    pub up: f32,
    pub time: f32,
}

impl Default for EvalCtx {
    fn default() -> Self {
        Self {
            pos: glam::Vec3::ZERO,
            obj: glam::Vec3::ZERO,
            gen: glam::Vec3::ZERO,
            nrm: glam::Vec3::Z,
            uv: glam::Vec2::ZERO,
            curv: 0.0,
            cavity: 0.0,
            edges: 0.0,
            up: 1.0,
            time: 0.0,
        }
    }
}

/// Result of CPU material graph evaluation.
#[derive(Clone, Copy, Debug)]
pub struct CpuOut {
    pub base: [f32; 3],
    pub rough: f32,
    pub metal: f32,
    pub emit: [f32; 3],
    pub alpha: f32,
    pub height: f32,
    pub transm: f32,
}

impl CpuOut {
    pub fn from_material(m: &Material) -> Self {
        Self {
            base: m.base,
            rough: m.rough,
            metal: m.metal,
            emit: [m.emit[0] * m.emit_k, m.emit[1] * m.emit_k, m.emit[2] * m.emit_k],
            alpha: m.alpha,
            height: 0.0,
            transm: m.transm,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum CpuVal {
    F(f32),
    V(glam::Vec3),
}

impl CpuVal {
    fn as_f(self) -> f32 {
        match self {
            CpuVal::F(x) => x,
            CpuVal::V(v) => (v.x + v.y + v.z) / 3.0,
        }
    }
    fn as_v(self) -> glam::Vec3 {
        match self {
            CpuVal::F(x) => glam::Vec3::splat(x),
            CpuVal::V(v) => v,
        }
    }
}

// CPU ports of src/shaders/nodes_lib.wgsl (same hash, same constants): a baked texture matches the GPU render
type V3 = glam::Vec3;

fn cpu_pcg3(v: glam::UVec3) -> glam::UVec3 {
    let m = |a: u32| a.wrapping_mul(1664525).wrapping_add(1013904223);
    let (mut x, mut y, mut z) = (m(v.x), m(v.y), m(v.z));
    x = x.wrapping_add(y.wrapping_mul(z));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    x = x.wrapping_add(y.wrapping_mul(z));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    glam::UVec3::new(x, y, z)
}

fn cpu_cell(p: V3) -> glam::UVec3 {
    let f = p.floor();
    glam::UVec3::new(f.x as i32 as u32, f.y as i32 as u32, f.z as i32 as u32)
}

fn cpu_h01(c: glam::UVec3) -> V3 {
    let h = cpu_pcg3(c);
    V3::new((h.x >> 8) as f32, (h.y >> 8) as f32, (h.z >> 8) as f32) / 16777216.0
}

fn cpu_perlin(p: V3) -> f32 {
    let i = cpu_cell(p);
    let f = p - p.floor();
    let u = f * f * f * (f * (f * 6.0 - V3::splat(15.0)) + V3::splat(10.0));
    let g = |dx: u32, dy: u32, dz: u32| {
        let c = glam::UVec3::new(i.x.wrapping_add(dx), i.y.wrapping_add(dy), i.z.wrapping_add(dz));
        let gr = (cpu_h01(c) * 2.0 - V3::ONE + V3::splat(1e-6)).normalize();
        gr.dot(f - V3::new(dx as f32, dy as f32, dz as f32))
    };
    let mix = |a: f32, b: f32, t: f32| a * (1.0 - t) + b * t;
    let x00 = mix(g(0, 0, 0), g(1, 0, 0), u.x);
    let x10 = mix(g(0, 1, 0), g(1, 1, 0), u.x);
    let x01 = mix(g(0, 0, 1), g(1, 0, 1), u.x);
    let x11 = mix(g(0, 1, 1), g(1, 1, 1), u.x);
    1.4 * mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z)
}

fn cpu_fbm(p: V3, detail: f32, rough: f32, lac: f32) -> f32 {
    let d = detail.clamp(0.0, 15.0);
    let n = d.floor() as i32;
    let (mut s, mut a, mut tot, mut q) = (0.0f32, 1.0f32, 0.0f32, p);
    for _ in 0..=n {
        s += a * cpu_perlin(q);
        tot += a;
        a *= rough.clamp(0.0, 1.0);
        q *= lac;
    }
    let r = d - d.floor();
    let mut v = s / tot;
    if r > 0.0 {
        let s2 = s + a * cpu_perlin(q);
        v = v * (1.0 - r) + s2 / (tot + a) * r;
    }
    0.5 + 0.5 * v
}

/// `nl_noise`: (color, fac)
fn cpu_noise(p0: V3, scale: f32, detail: f32, rough: f32, distortion: f32, lac: f32) -> (V3, f32) {
    let mut p = p0 * scale;
    if distortion != 0.0 {
        p += V3::new(
            cpu_perlin(p + V3::new(13.5, 1.7, 7.3)),
            cpu_perlin(p + V3::new(3.1, 17.9, 5.3)),
            cpu_perlin(p + V3::new(11.2, 4.7, 19.1)),
        ) * distortion;
    }
    let f = cpu_fbm(p, detail, rough, lac);
    let c = V3::new(f, cpu_fbm(p + V3::new(97.3, 31.7, 53.9), detail, rough, lac), cpu_fbm(p + V3::new(41.1, 83.3, 27.7), detail, rough, lac));
    (c, f)
}

fn cpu_vdist(d: V3, metric: u32) -> f32 {
    match metric {
        1 => d.x.abs() + d.y.abs() + d.z.abs(),
        2 => d.abs().max_element(),
        _ => d.length(),
    }
}

/// `nl_voronoi`: (color, distance, position)
fn cpu_voronoi(p0: V3, scale: f32, rnd: f32, metric: u32, feature: u32) -> (V3, f32, V3) {
    let p = p0 * scale;
    let cell = p.floor();
    let f = p - cell;
    let ci = glam::IVec3::new(cell.x as i32, cell.y as i32, cell.z as i32);
    let pt_of = |o: glam::IVec3| {
        let c = ci + o;
        o.as_vec3() + cpu_h01(glam::UVec3::new(c.x as u32, c.y as u32, c.z as u32)) * rnd.clamp(0.0, 1.0)
    };
    let h_of = |o: glam::IVec3| {
        let c = ci + o;
        cpu_h01(glam::UVec3::new(c.x as u32, c.y as u32, c.z as u32))
    };
    let (mut d1, mut d2) = (1e9f32, 1e9f32);
    let (mut c1, mut c2) = (glam::IVec3::ZERO, glam::IVec3::ZERO);
    let (mut o1, mut o2) = (V3::ZERO, V3::ZERO);
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let o = glam::IVec3::new(x, y, z);
                let pt = pt_of(o);
                let d = cpu_vdist(pt - f, metric);
                if d < d1 {
                    (d2, c2, o2) = (d1, c1, o1);
                    (d1, c1, o1) = (d, o, pt);
                } else if d < d2 {
                    (d2, c2, o2) = (d, o, pt);
                }
            }
        }
    }
    if feature == 2 {
        let mut md = 1e9f32;
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=1 {
                    let o = glam::IVec3::new(x, y, z);
                    if o == c1 {
                        continue;
                    }
                    let pt = pt_of(o);
                    let pd = pt - o1;
                    let l = pd.length();
                    if l < 1e-6 {
                        continue;
                    }
                    md = md.min(((o1 + pt) * 0.5 - f).dot(pd / l));
                }
            }
        }
        return (V3::ZERO, md, V3::ZERO);
    }
    if feature == 1 {
        return (h_of(c2), d2, (cell + o2) / scale);
    }
    (h_of(c1), d1, (cell + o1) / scale)
}

#[allow(clippy::too_many_arguments)]
fn cpu_wave(p0: V3, scale: f32, distortion: f32, detail: f32, dscale: f32, drough: f32, phase: f32, kind: u32, dir: u32, profile: u32) -> f32 {
    use std::f32::consts::PI;
    let p = (p0 * scale + V3::splat(0.000001)) * 0.999999;
    let mut n = if kind == 0 {
        match dir {
            0 => p.x * 20.0,
            1 => p.y * 20.0,
            2 => p.z * 20.0,
            _ => (p.x + p.y + p.z) * 10.0,
        }
    } else {
        let mut rp = p;
        match dir {
            0 => rp.x = 0.0,
            1 => rp.y = 0.0,
            2 => rp.z = 0.0,
            _ => {}
        }
        rp.length() * 20.0
    };
    n += phase;
    if distortion != 0.0 {
        n += distortion * (cpu_fbm(p * dscale, detail, drough, 2.0) * 2.0 - 1.0);
    }
    match profile {
        1 => {
            let q = n / (2.0 * PI);
            q - q.floor()
        }
        2 => {
            let q = n / (2.0 * PI);
            (q - (q + 0.5).floor()).abs() * 2.0
        }
        _ => 0.5 + 0.5 * (n - PI * 0.5).sin(),
    }
}

/// Index of a string parameter in `names` (aliases resolved), as the GPU codegen's `enm`; unknown names give `def`.
fn cpu_enum(obj: &serde_json::Map<String, Value>, key: &str, names: &[&str], aliases: &[(&str, &str)], def: u32) -> u32 {
    let Some(s) = obj.get(key).and_then(|v| v.as_str()) else { return def };
    let s = aliases.iter().find(|a| a.0 == s).map(|a| a.1).unwrap_or(s);
    names.iter().position(|x| *x == s).map(|i| i as u32).unwrap_or(def)
}

fn eval_node_cpu(
    nodes: &BTreeMap<String, Value>,
    node_name: &str,
    out_sock: Option<&str>,
    ctx: &EvalCtx,
    cache: &mut HashMap<(String, String), CpuVal>,
    depth: u32,
) -> anyhow::Result<CpuVal> {
    anyhow::ensure!(depth < 64, "CPU node eval: cycle or excessive depth at \"{node_name}\"");
    let sock_key = out_sock.unwrap_or("").to_string();
    if let Some(&v) = cache.get(&(node_name.to_string(), sock_key.clone())) {
        return Ok(v);
    }
    let obj = nodes
        .get(node_name)
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("CPU node eval: unknown node \"{node_name}\""))?;
    let ty = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");

    let eval_in = |key: &str, def: CpuVal, cache: &mut HashMap<(String, String), CpuVal>| -> anyhow::Result<CpuVal> {
        let Some(v) = obj.get(key) else {
            return Ok(def);
        };
        eval_val_cpu(nodes, v, ctx, cache, depth + 1)
    };

    let res = match ty {
        "coord" | "geometry" => match out_sock.unwrap_or("generated") {
            "position" => CpuVal::V(ctx.pos),
            "object" => CpuVal::V(ctx.obj),
            "uv" | "parametric" => CpuVal::V(glam::Vec3::new(ctx.uv.x, ctx.uv.y, 0.0)),
            "normal" | "true_normal" => CpuVal::V(ctx.nrm),
            _ => CpuVal::V(ctx.gen),
        },
        "time" => CpuVal::F(ctx.time),
        "value" => eval_in("value", CpuVal::F(0.5), cache)?,
        "rgb" => eval_in("color", CpuVal::V(glam::Vec3::splat(0.8)), cache)?,
        "curvature" => match out_sock.unwrap_or("fac") {
            "convex" => CpuVal::F(ctx.edges),
            "concave" => CpuVal::F(ctx.cavity),
            "curvature" => CpuVal::F(ctx.curv),
            _ => CpuVal::F((0.5 + 0.5 * (ctx.edges - ctx.cavity)).clamp(0.0, 1.0)),
        },
        "separate" => {
            let v = eval_in("vector", CpuVal::V(glam::Vec3::ZERO), cache)?.as_v();
            match out_sock.unwrap_or("x") {
                "y" | "g" => CpuVal::F(v.y),
                "z" | "b" => CpuVal::F(v.z),
                _ => CpuVal::F(v.x),
            }
        }
        "combine" => {
            // `x`/`y`/`z`, or the color names `r`/`g`/`b`
            let key = |a: &'static str, b: &'static str| if obj.contains_key(a) { a } else { b };
            let x = eval_in(key("x", "r"), CpuVal::F(0.0), cache)?.as_f();
            let y = eval_in(key("y", "g"), CpuVal::F(0.0), cache)?.as_f();
            let z = eval_in(key("z", "b"), CpuVal::F(0.0), cache)?.as_f();
            CpuVal::V(glam::Vec3::new(x, y, z))
        }
        "clamp" => {
            let val = eval_in("value", CpuVal::F(1.0), cache)?.as_f();
            let lo = eval_in("min", CpuVal::F(0.0), cache)?.as_f();
            let hi = eval_in("max", CpuVal::F(1.0), cache)?.as_f();
            CpuVal::F(val.clamp(lo.min(hi), lo.max(hi)))
        }
        "map_range" => {
            let val = eval_in("value", CpuVal::F(1.0), cache)?.as_f();
            let f0 = eval_in("from_min", CpuVal::F(0.0), cache)?.as_f();
            let f1 = eval_in("from_max", CpuVal::F(1.0), cache)?.as_f();
            let t0 = eval_in("to_min", CpuVal::F(0.0), cache)?.as_f();
            let t1 = eval_in("to_max", CpuVal::F(1.0), cache)?.as_f();
            let clamp_flag = obj.get("clamp").and_then(|v| v.as_bool()).unwrap_or(true);
            let denom = if (f1 - f0).abs() > 1e-8 { f1 - f0 } else { 1.0 };
            let mut u = (val - f0) / denom;
            if clamp_flag {
                u = u.clamp(0.0, 1.0);
            }
            CpuVal::F(t0 + (t1 - t0) * u)
        }
        "math" => {
            let a = eval_in("a", CpuVal::F(0.5), cache)?.as_f();
            let b = eval_in("b", CpuVal::F(0.5), cache)?.as_f();
            let c = eval_in("c", CpuVal::F(0.5), cache)?.as_f();
            let op = obj.get("op").and_then(|v| v.as_str()).unwrap_or("add");
            let mut r = match op {
                "add" | "+" => a + b,
                "subtract" | "sub" | "-" => a - b,
                "multiply" | "mul" | "*" => a * b,
                "divide" | "div" | "/" => if b.abs() > 1e-8 { a / b } else { 0.0 },
                "multiply_add" => a * b + c,
                "power" | "pow" => a.max(0.0).powf(b),
                "sqrt" => a.max(0.0).sqrt(),
                "absolute" | "abs" => a.abs(),
                "minimum" | "min" => a.min(b),
                "maximum" | "max" => a.max(b),
                "sine" | "sin" => a.sin(),
                "cosine" | "cos" => a.cos(),
                "fraction" | "fract" => a.fract(),
                "modulo" | "mod" => if b.abs() > 1e-8 { a % b } else { 0.0 },
                "less_than" | "lt" => if a < b { 1.0 } else { 0.0 },
                "greater_than" | "gt" => if a > b { 1.0 } else { 0.0 },
                _ => a,
            };
            if obj.get("clamp").and_then(|v| v.as_bool()).unwrap_or(false) {
                r = r.clamp(0.0, 1.0);
            }
            CpuVal::F(r)
        }
        "vmath" => {
            let a = eval_in("a", CpuVal::V(glam::Vec3::ZERO), cache)?.as_v();
            let b = eval_in("b", CpuVal::V(glam::Vec3::ZERO), cache)?.as_v();
            let sc = eval_in("scale", CpuVal::F(1.0), cache)?.as_f();
            let op = obj.get("op").and_then(|v| v.as_str()).unwrap_or("add");
            match op {
                "add" | "+" => CpuVal::V(a + b),
                "subtract" | "-" => CpuVal::V(a - b),
                "multiply" | "*" => CpuVal::V(a * b),
                "divide" | "/" => CpuVal::V(glam::Vec3::new(
                    if b.x.abs() > 1e-8 { a.x / b.x } else { 0.0 },
                    if b.y.abs() > 1e-8 { a.y / b.y } else { 0.0 },
                    if b.z.abs() > 1e-8 { a.z / b.z } else { 0.0 },
                )),
                "scale" => CpuVal::V(a * sc),
                "dot_product" | "dot" => CpuVal::F(a.dot(b)),
                "length" => CpuVal::F(a.length()),
                "distance" => CpuVal::F(a.distance(b)),
                "normalize" => CpuVal::V(a.normalize_or_zero()),
                "cross_product" | "cross" => CpuVal::V(a.cross(b)),
                "absolute" | "abs" => CpuVal::V(a.abs()),
                _ => CpuVal::V(a),
            }
        }
        "mix" => {
            let fac = eval_in("fac", CpuVal::F(0.5), cache)?.as_f().clamp(0.0, 1.0);
            let a = eval_in("a", CpuVal::V(glam::Vec3::splat(0.5)), cache)?.as_v();
            let b = eval_in("b", CpuVal::V(glam::Vec3::splat(0.5)), cache)?.as_v();
            let mut r = a.lerp(b, fac);
            if obj.get("clamp").and_then(|v| v.as_bool()).unwrap_or(false) {
                r = r.clamp(glam::Vec3::ZERO, glam::Vec3::ONE);
            }
            CpuVal::V(r)
        }
        "invert" => {
            let fac = eval_in("fac", CpuVal::F(1.0), cache)?.as_f();
            let col = eval_in("color", CpuVal::V(glam::Vec3::ZERO), cache)?.as_v();
            CpuVal::V(col.lerp(glam::Vec3::ONE - col, fac))
        }
        "gamma" => {
            let col = eval_in("color", CpuVal::V(glam::Vec3::ONE), cache)?.as_v().max(glam::Vec3::ZERO);
            let g = eval_in("gamma", CpuVal::F(1.0), cache)?.as_f();
            CpuVal::V(glam::Vec3::new(col.x.powf(g), col.y.powf(g), col.z.powf(g)))
        }
        "rgb_to_bw" => {
            let col = eval_in("color", CpuVal::V(glam::Vec3::splat(0.5)), cache)?.as_v();
            CpuVal::F(col.x * 0.2126 + col.y * 0.7152 + col.z * 0.0722)
        }
        "noise" => {
            let vec = eval_in("vector", CpuVal::V(ctx.gen), cache)?.as_v();
            let scale = eval_in("scale", CpuVal::F(5.0), cache)?.as_f();
            let detail = eval_in("detail", CpuVal::F(2.0), cache)?.as_f();
            let rough = eval_in("roughness", CpuVal::F(0.5), cache)?.as_f();
            let dist = eval_in("distortion", CpuVal::F(0.0), cache)?.as_f();
            let lac = eval_in("lacunarity", CpuVal::F(2.0), cache)?.as_f();
            let (c, f) = cpu_noise(vec, scale, detail, rough, dist, lac);
            if out_sock == Some("color") { CpuVal::V(c) } else { CpuVal::F(f) }
        }
        "white_noise" => {
            let vec = eval_in("vector", CpuVal::V(ctx.gen), cache)?.as_v();
            let h = cpu_h01(glam::UVec3::new(vec.x.to_bits(), vec.y.to_bits(), vec.z.to_bits()));
            if out_sock == Some("color") { CpuVal::V(h) } else { CpuVal::F(h.x) }
        }
        "voronoi" => {
            let vec = eval_in("vector", CpuVal::V(ctx.gen), cache)?.as_v();
            let scale = eval_in("scale", CpuVal::F(5.0), cache)?.as_f();
            let rand = eval_in("randomness", CpuVal::F(1.0), cache)?.as_f();
            let metric = cpu_enum(obj, "metric", &["euclidean", "manhattan", "chebyshev"], &[], 0);
            let feature = cpu_enum(obj, "feature", &["f1", "f2", "distance_to_edge"], &[("edge", "distance_to_edge")], 0);
            let (c, d, pos) = cpu_voronoi(vec, scale, rand, metric, feature);
            match out_sock {
                Some("color") => CpuVal::V(c),
                Some("position") => CpuVal::V(pos),
                _ => CpuVal::F(d),
            }
        }
        "checker" => {
            let vec = eval_in("vector", CpuVal::V(ctx.gen), cache)?.as_v();
            let scale = eval_in("scale", CpuVal::F(5.0), cache)?.as_f();
            let q = ((vec * scale + V3::splat(0.000001)) * 0.999999).floor();
            let odd = ((q.x as i32) & 1) ^ ((q.y as i32) & 1) ^ ((q.z as i32) & 1) != 0;
            if out_sock == Some("fac") {
                CpuVal::F(if odd { 1.0 } else { 0.0 })
            } else {
                let c1 = eval_in("color1", CpuVal::V(V3::splat(0.8)), cache)?.as_v();
                let c2 = eval_in("color2", CpuVal::V(V3::splat(0.2)), cache)?.as_v();
                CpuVal::V(if odd { c1 } else { c2 })
            }
        }
        "wave" => {
            let vec = eval_in("vector", CpuVal::V(ctx.gen), cache)?.as_v();
            let scale = eval_in("scale", CpuVal::F(5.0), cache)?.as_f();
            let dist = eval_in("distortion", CpuVal::F(0.0), cache)?.as_f();
            let detail = eval_in("detail", CpuVal::F(2.0), cache)?.as_f();
            let dscale = eval_in("detail_scale", CpuVal::F(1.0), cache)?.as_f();
            let drough = eval_in("detail_roughness", CpuVal::F(0.5), cache)?.as_f();
            let phase = eval_in("phase", CpuVal::F(0.0), cache)?.as_f();
            let w = cpu_enum(obj, "wave", &["bands", "rings"], &[], 0);
            let d = cpu_enum(obj, "direction", &["x", "y", "z", "diagonal"], &[("spherical", "diagonal")], if w == 1 { 3 } else { 0 });
            let pr = cpu_enum(obj, "profile", &["sin", "saw", "tri"], &[("sine", "sin"), ("triangle", "tri")], 0);
            let v = cpu_wave(vec, scale, dist, detail, dscale, drough, phase, w, d, pr);
            if out_sock == Some("fac") { CpuVal::F(v) } else { CpuVal::V(V3::splat(v)) }
        }
        "fresnel" => CpuVal::F(0.04),
        _ => CpuVal::F(0.5),
    };
    cache.insert((node_name.to_string(), sock_key), res);
    Ok(res)
}

fn eval_val_cpu(
    nodes: &BTreeMap<String, Value>,
    v: &Value,
    ctx: &EvalCtx,
    cache: &mut HashMap<(String, String), CpuVal>,
    depth: u32,
) -> anyhow::Result<CpuVal> {
    match v {
        Value::Number(x) => Ok(CpuVal::F(x.as_f64().unwrap_or(0.0) as f32)),
        Value::Array(a) if a.len() >= 3 => Ok(CpuVal::V(glam::Vec3::new(
            a[0].as_f64().unwrap_or(0.0) as f32,
            a[1].as_f64().unwrap_or(0.0) as f32,
            a[2].as_f64().unwrap_or(0.0) as f32,
        ))),
        Value::String(s) => {
            let (node, sock) = if nodes.contains_key(s) {
                (s.as_str(), None)
            } else if let Some((a, b)) = s.rsplit_once('.') {
                (a, Some(b))
            } else {
                (s.as_str(), None)
            };
            eval_node_cpu(nodes, node, sock, ctx, cache, depth)
        }
        _ => Ok(CpuVal::F(0.0)),
    }
}

/// Evaluates a material node graph (`nodes` + `out`) on CPU at surface context `ctx`.
pub fn eval_graph_cpu(
    nodes: &BTreeMap<String, Value>,
    out_map: &BTreeMap<String, Value>,
    mat: &Material,
    ctx: &EvalCtx,
) -> anyhow::Result<CpuOut> {
    let mut out = CpuOut::from_material(mat);
    let mut cache = HashMap::new();
    for (k, v) in out_map {
        let val = eval_val_cpu(nodes, v, ctx, &mut cache, 0)?;
        match k.as_str() {
            "base" => out.base = val.as_v().to_array(),
            "rough" => out.rough = val.as_f(),
            "metal" => out.metal = val.as_f(),
            "emit" => out.emit = val.as_v().to_array(),
            "alpha" => out.alpha = val.as_f(),
            "height" => out.height = val.as_f(),
            "transm" => out.transm = val.as_f(),
            _ => {}
        }
    }
    Ok(out)
}

/// Compiles and evaluates a shader shorthand string (`curv`, `cavity`, `edges`, `up`, `pos`, `nrm`, `uv`, ...)
/// on CPU at surface context `ctx`.
#[allow(dead_code)]
pub fn eval_shader_cpu(src: &str, mat: &Material, ctx: &EvalCtx) -> anyhow::Result<CpuOut> {
    let (nodes, out_map) = crate::presets::compile_shader_shorthand(src, mat)?;
    eval_graph_cpu(&nodes, &out_map, mat, ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    fn mat(j: &str) -> Material {
        serde_json::from_str(j).unwrap()
    }
    fn validate(code: &str) {
        let src = format!("const PI: f32 = 3.14159265;\n@group(0) @binding(0) var<storage, read> ngp: array<vec4f>;\nfn n_img(slot: u32, uv: vec2f, lk: u32, c: NCtx) -> vec4f {{ return vec4f(uv, 0.0, 1.0); }}\nfn n_ao(c: NCtx, dist: f32) -> f32 {{ return 1.0; }}\n{LIB}\n{code}");
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}\n{src}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{e:?}\n{src}"));
    }

    #[test]
    fn animated_inputs_read_ngp() {
        let m = mat(r#"{"nodes": {"n": {"type": "noise", "scale": 3}, "c": {"type": "rgb", "color": [1, 0.5, 0]},
            "v": {"type": "value"}, "mx": {"type": "mix", "fac": "n", "a": "c", "b": [0, 0, 1]}},
            "out": {"base": "mx", "rough": "v"}}"#);
        let name = "m".to_string();
        let anim: Anim = [("m", "n", "scale"), ("m", "c", "color"), ("m", "v", "value")].iter().map(|(a, b, c)| (a.to_string(), b.to_string(), c.to_string())).collect();
        let c = compile(&[(&name, &m)], &anim).unwrap();
        validate(&c.wgsl);
        // order of the set: (c, color), (n, scale), (v, value)
        assert_eq!(c.params.iter().map(|p| (p.node.as_str(), p.dim, p.init)).collect::<Vec<_>>(), vec![("c", 3, [1.0, 0.5, 0.0, 0.0]), ("n", 1, [3.0, 3.0, 3.0, 0.0]), ("v", 1, [0.5, 0.5, 0.5, 0.0])]);
        assert!(c.wgsl.contains("ngp[0u].xyz") && c.wgsl.contains("ngp[1u].x") && c.wgsl.contains("ngp[2u].x"));
        // without animation, no ngp reads (the code stays the same as before)
        assert!(!compile(&[(&name, &m)], &Anim::new()).unwrap().wgsl.contains("ngp"));
        let err = |n: &str, i: &str| format!("{:#}", compile(&[(&name, &m)], &[("m".to_string(), n.to_string(), i.to_string())].into_iter().collect()).err().expect("should fail"));
        assert!(err("mx", "fac").contains("linked"));
        assert!(err("zz", "fac").contains("does not exist"));
        assert!(err("n", "vector").contains("no value"));
        assert!(err("n", "metric").contains("is not an animatable input"));
        assert_eq!(input_dim(&m, "c", "color").unwrap(), 3);
        assert_eq!(input_dim(&m, "n", "detail").unwrap(), 1);
    }

    #[test]
    fn painting_nodes_compile() {
        let m = mat(r#"{"albedo_tex": "a.png", "nodes": {
            "ts": {"type": "tilesheet", "columns": 4, "rows": 2, "fps": 8, "mode": "pingpong"},
            "im": {"type": "image", "vector": "ts"},
            "q": {"type": "quantize", "color": "im", "steps": 3},
            "fc": {"type": "float_curve", "value": "cu", "points": [[0, 0], [0.4, 0.1], [0.6, 0.9], [1, 1]]},
            "fl": {"type": "float_curve", "value": "cu.convex", "points": [[0.2, 1]], "interp": "linear"},
            "rc": {"type": "rgb_curves", "color": "q", "c": [[0, 0.1], [1, 0.9]], "r": [[0, 0], [0.5, 0.7], [1, 1]], "interp": "linear"},
            "vr": {"type": "vector_rotate", "kind": "euler", "rotation": [0.1, 0.2, 0.3], "invert": true},
            "va": {"type": "vector_rotate", "vector": "vr", "axis": [1, 1, 0], "angle": 0.5},
            "g2": {"type": "gabor", "vector": "va", "frequency": 3, "anisotropy": 0.5},
            "g3": {"type": "gabor", "dims": "3d", "direction": [0, 0, 1]},
            "cu": {"type": "curvature", "radius": 0.02}
        }, "out": {"base": "rc", "rough": "fc", "metal": "g2.phase", "height": "g3", "alpha": "fl"}}"#);
        let name = "m".to_string();
        let c = compile(&[(&name, &m)], &Anim::new()).unwrap();
        validate(&c.wgsl);
        assert!(c.wgsl.contains("nl_tilesheet(") && c.wgsl.contains("2u, c.t)"));
        let bad = mat(r#"{"nodes": {"r": {"type": "rgb_curves"}}, "out": {"base": "r"}}"#);
        assert!(format!(
            "{:#}",
            compile(&[(&name, &bad)], &Anim::new()).err().unwrap()
        )
        .contains("at least one of"));
    }

    #[test]
    fn monotone_curve_does_not_overshoot() {
        let f = curve_fn("k", &serde_json::json!([[0, 0], [0.5, 1], [1, 1]]), true).unwrap();
        // a flat segment after a rise: the cubic's tangents are zero at the plateau
        assert!(f.contains("if (x <= 0.0) { return 0.0; }"), "{f}");
        assert!(f.contains("return 1.0;\n}"), "{f}");
        assert!(curve_fn("k", &serde_json::json!([[0, "a"]]), true).is_err());
    }

    #[test]
    fn empty_graph_validates() {
        validate(&empty());
    }

    #[test]
    fn all_nodes_compile() {
        let m = mat(r#"{"albedo_tex": "a.png", "nodes": {
            "co": {"type": "coord"}, "t": {"type": "time"}, "v": {"type": "value", "value": 2},
            "c": {"type": "rgb", "color": [1, 0, 0]},
            "n": {"type": "noise", "vector": "co.object", "scale": "v", "detail": 3.5, "distortion": 0.2},
            "w": {"type": "white_noise"}, "vo": {"type": "voronoi", "feature": "distance_to_edge", "metric": "manhattan"},
            "wa": {"type": "wave", "wave": "rings", "profile": "saw", "distortion": 2},
            "ch": {"type": "checker", "color1": "c"}, "g": {"type": "gradient", "kind": "radial"},
            "b": {"type": "brick", "mortar_size": 0.05}, "im": {"type": "image", "vector": "mp"},
            "r": {"type": "ramp", "fac": "n", "stops": [[0, [0, 0, 0]], [0.4, [1, 0.5, 0, 0.5]], [1, [1, 1, 1]]], "interp": "ease"},
            "m": {"type": "math", "op": "pingpong", "a": "t", "b": 0.3, "clamp": true},
            "vm": {"type": "vmath", "op": "cross", "a": "co.normal", "b": [0, 0, 1]},
            "mx": {"type": "mix", "mode": "overlay", "fac": "m", "a": "r", "b": "ch"},
            "h": {"type": "hsv", "color": "mx", "hue": 0.6}, "i": {"type": "invert", "color": "h"},
            "bc": {"type": "bright_contrast", "color": "i", "contrast": 0.2}, "ga": {"type": "gamma", "color": "bc", "gamma": 2.2},
            "bw": {"type": "rgb_to_bw", "color": "ga"}, "s": {"type": "separate", "vector": "vm.vector"},
            "cb": {"type": "combine", "r": "s.x", "g": "bw", "b": "vo"}, "mp": {"type": "mapping", "kind": "texture", "scale": [2, 2, 2]},
            "mr": {"type": "map_range", "value": "wa.fac", "interp": "smootherstep"}, "cl": {"type": "clamp", "value": "mr", "kind": "range"},
            "f": {"type": "fresnel"}, "lw": {"type": "layer_weight"}
        }, "out": {"base": "cb", "rough": "cl", "metal": "f", "emit": "im", "alpha": "lw.facing", "height": "b.fac", "transm": "g.fac"}}"#);
        let names = [String::from("x")];
        let c = compile(&[(&names[0], &m)], &Anim::new()).unwrap();
        assert_eq!(c.graphs["x"], Graph { id: 1, sets: 127 });
        assert!(c.wgsl.contains("fn nh_1"));
        validate(&c.wgsl);
    }

    #[test]
    fn clear_errors() {
        let names = [String::from("x")];
        let err = |j: &str| format!("{:#}", compile(&[(&names[0], &mat(j))], &Anim::new()).err().expect("should fail"));
        assert!(err(r#"{"nodes": {"a": {"type": "math", "a": "b"}, "b": {"type": "math", "a": "a"}}, "out": {"rough": "a"}}"#).contains("cycle"));
        assert!(err(r#"{"nodes": {"a": {"type": "nois"}}, "out": {"rough": "a"}}"#).contains("unknown"));
        assert!(err(r#"{"nodes": {"a": {"type": "noise", "scal": 3}}, "out": {"rough": "a"}}"#).contains("\"scal\""));
        assert!(err(r#"{"nodes": {"a": {"type": "noise"}}, "out": {"rough": "a.colour"}}"#).contains("colour"));
        assert!(err(r#"{"nodes": {"a": {"type": "noise"}}, "out": {"rough": "z"}}"#).contains("\"z\""));
        assert!(err(r#"{"nodes": {"a": {"type": "image", "tex": "bump"}}, "out": {"rough": "a"}}"#).contains("bump_tex"));
        assert!(err(r#"{"nodes": {"a": {"type": "math", "op": "foo"}}, "out": {"rough": "a"}}"#).contains("foo"));
        assert!(err(r#"{"nodes": {"a": {"type": "noise"}}}"#).contains("\"out\""));
        assert!(err(r#"{"nodes": {"a": {"type": "noise"}}, "out": {"cor": "a"}}"#).contains("cor"));
    }

    #[test]
    fn conversions_and_defaults() {
        let names = [String::from("x")];
        let m = mat(r#"{"nodes": {"p": {"type": "coord"}, "n": {"type": "noise"}}, "out": {"rough": "p.position", "base": "n.fac", "metal": "n.color", "emit": 2}}"#);
        let c = compile(&[(&names[0], &m)], &Anim::new()).unwrap();
        assert!(c.wgsl.contains("o.rough = nl_avg(c.wpos)"), "{}", c.wgsl);
        assert!(c.wgsl.contains("o.base = vec3f(n0.a.w)"), "{}", c.wgsl);
        assert!(c.wgsl.contains("o.metal = nl_lum(n0.a.xyz)"), "{}", c.wgsl);
        assert!(c.wgsl.contains("o.emit = vec3f(2.0)"), "{}", c.wgsl);
        assert!(c.wgsl.contains("nl_noise(c.gen, 5.0, 2.0, 0.5, 0.0, 2.0)"), "{}", c.wgsl);
        assert!(!c.wgsl.contains("fn nh_1"));
        validate(&c.wgsl);
    }

    #[test]
    fn extra_nodes_3_7_validate() {
        let names = [String::from("x")];
        let m = mat(r#"{"nodes": {
            "oi": {"type": "object_info"},
            "ge": {"type": "geometry"},
            "lp": {"type": "light_path"},
            "mg": {"type": "magic", "scale": 4, "distortion": 1.5, "depth": 3},
            "nm": {"type": "normal_map", "strength": 0.8, "color": "mg.color"},
            "ao": {"type": "ao", "color": "mg.color", "distance": 0.5},
            "mx": {"type": "mix", "fac": "ge.backfacing", "a": "ao.color", "b": "oi.location"}
        }, "out": {"base": "mx", "rough": "oi.random", "metal": "lp.is_camera_ray", "normal": "nm"}}"#);
        let c = compile(&[(&names[0], &m)], &Anim::new()).unwrap();
        assert_eq!(c.graphs["x"].sets & 128, 128);
        validate(&c.wgsl);
    }

    #[test]
    fn cpu_hash_is_the_shaders_pcg3d() {
        // reference from an independent implementation of nl_pcg3 (src/shaders/nodes_lib.wgsl)
        let h = cpu_pcg3(glam::UVec3::new(1, 2, (-3i32) as u32));
        assert_eq!((h.x, h.y, h.z), (4082833386, 3938954722, 2756352576));
        let v = cpu_fbm(glam::Vec3::new(0.3, 1.7, -2.2), 3.5, 0.5, 2.0);
        assert!((0.0..=1.0).contains(&v));
    }

    #[test]
    fn cpu_combine_reads_rgb_names() {
        let m = mat(r#"{"base": [0.5, 0.5, 0.5]}"#);
        let nodes: BTreeMap<String, Value> = serde_json::from_str(r#"{"c": {"type": "combine", "r": 0.9, "g": 0.2, "b": 0.1}}"#).unwrap();
        let out: BTreeMap<String, Value> = serde_json::from_str(r#"{"base": "c"}"#).unwrap();
        let o = eval_graph_cpu(&nodes, &out, &m, &EvalCtx::default()).unwrap();
        assert!((o.base[0] - 0.9).abs() < 1e-6 && (o.base[1] - 0.2).abs() < 1e-6 && (o.base[2] - 0.1).abs() < 1e-6, "{:?}", o.base);
    }

    #[test]
    fn geometric_masks_shader_shorthand_compiles_for_gpu_and_evaluates_on_cpu() {
        let mut m = mat(r#"{"base": [0.5, 0.5, 0.5], "rough": 0.5}"#);
        let src = "wear = clamp(edges + max(curv, 0) * 0.1, 0, 1); grime = cavity; dust = up; base = mix(mix(base, rgb(0.9, 0.9, 0.9), wear), rgb(0.1, 0.08, 0.05), grime); rough = clamp(0.2 + grime * 0.7 + dust * 0.1, 0.05, 1.0)";
        let (nodes, out) = crate::presets::compile_shader_shorthand(src, &m).unwrap();
        m.nodes = Some(nodes);
        m.out = Some(out);
        let names = [String::from("weathered")];
        let c = compile(&[(&names[0], &m)], &Anim::new()).unwrap();
        validate(&c.wgsl);
        assert!(c.wgsl.contains("nl_curvature("));

        // CPU evaluation: convex edge vs concave crease vs upward flat
        let ctx_edge = EvalCtx { curv: 2.0, cavity: 0.0, edges: 1.0, up: 0.0, nrm: glam::Vec3::X, ..Default::default() };
        let ctx_crease = EvalCtx { curv: -2.0, cavity: 1.0, edges: 0.0, up: 0.0, nrm: glam::Vec3::X, ..Default::default() };
        let ctx_top = EvalCtx { curv: 0.0, cavity: 0.0, edges: 0.0, up: 1.0, nrm: glam::Vec3::Z, ..Default::default() };

        let o_edge = eval_shader_cpu(src, &m, &ctx_edge).unwrap();
        let o_crease = eval_shader_cpu(src, &m, &ctx_crease).unwrap();
        let o_top = eval_shader_cpu(src, &m, &ctx_top).unwrap();

        assert!(o_edge.base[0] > 0.85, "convex edge should brighten to ~0.9: {:?}", o_edge.base);
        assert!(o_crease.base[0] < 0.15, "concave crease should darken to ~0.1: {:?}", o_crease.base);
        assert!(o_crease.rough > o_edge.rough + 0.5, "crease rough {} > edge rough {}", o_crease.rough, o_edge.rough);
        assert!((o_top.rough - 0.3).abs() < 1e-4, "upward face dust adds 0.1 rough -> 0.3, got {}", o_top.rough);
    }
}
