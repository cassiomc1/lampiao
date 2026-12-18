//! Animation curves (F-Curves): `"anim"` in scene.json binds a value (object position, material, camera, world,
//! bone, shape key) to a list of keys over time. Before rendering, each curve is evaluated at each frame's time and the
//! value is written into the frame, as if it were in frames.jsonl — so everything that already works per frame (moving
//! objects, motion blur, physics) works the same. For the same field, the curve wins over frames.jsonl.
//!
//! Key: `[frame, value]`, `[frame, value, "interp"]` or `{"f", "v", "interp", "handles", "left", "right", …}`;
//! a key's interpolation holds until the next one. Handles, easings, extrapolation and the cycles modifier follow Blender
//! (checked against its samples in tests/curves/blender.json).
//! Key times are in frames (as in Blender) and the curve is read at `t × fps` (t = the frame's `t` or f/fps).

use crate::scene::{BonePose, Cam, Delta, Frame, MatDelta, Scene};
use anyhow::{anyhow, bail, ensure, Context};
use serde::Deserialize;
use serde_json::Value;
use std::f32::consts::PI;

/// A curve as it comes from the JSON.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct CurveSpec {
    /// target: "objects.<name>.loc", "materials.<name>.rough", "camera.lens", "env.exposure"…
    pub path: String,
    /// [[frame, value], [frame, value, "interp"], {"f": frame, "v": value, …}, …]
    pub keys: Vec<Value>,
    /// default interpolation of keys without their own (default "bezier")
    #[serde(default)]
    pub interp: Option<String>,
    /// before the 1st and after the last key: "constant" (default), "linear" or "cycle" (= cycles modifier)
    #[serde(default)]
    pub extrap: Option<String>,
    /// automatic handles: "cont_accel" (Blender's default), "none" (Blender without smoothing) or "legacy" (old Lampião)
    #[serde(default)]
    pub smoothing: Option<String>,
    /// handle type of keys without their own: "auto_clamped" (default), "auto", "vector", "aligned" or "free"
    #[serde(default)]
    pub handles: Option<String>,
    /// modifiers, in order: cycles and noise
    #[serde(default)]
    pub mods: Vec<ModSpec>,
    /// animate "on N's": the value is read only every N frames from the first key and held in between
    /// (2 = on twos, the stepped look of hand-drawn animation); 0 or 1 = every frame
    #[serde(default)]
    pub hold: u32,
    /// one curve per target: `path` has a `*` that each name replaces ("objects.*.loc")
    #[serde(default)]
    pub targets: Vec<String>,
    /// frames between one target's keys and the next one's (stagger)
    #[serde(default)]
    pub stagger: f32,
    /// stagger order: "first"/"start" (default), "last"/"end", "center", "edges" or "random"
    #[serde(default)]
    pub stagger_from: Option<String>,
    /// optional 2D grid dimensions `[nx, ny]` for radial spatial stagger
    #[serde(default)]
    pub stagger_grid: Option<[usize; 2]>,
    /// seed of the "random" order
    #[serde(default)]
    pub seed: u32,
    /// optional timeline placement for the whole curve: frame number, `"@marker"`, `"+=12"`, `"-=6"`, `"<"`, `">"`, `"<+6"`, `">-3"`
    #[serde(default)]
    pub at: Option<Value>,
    /// default trapezoidal ramp fraction `r` in `(0, 0.5]` for `"ramp"` keys (default 0.14)
    #[serde(default)]
    pub ramp: Option<f32>,
}

fn d_repeat() -> String {
    "repeat".into()
}
fn d_one() -> f32 {
    1.0
}
fn d_replace() -> String {
    "replace".into()
}

/// Curve modifier, as in Blender.
#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub enum ModSpec {
    /// repeats the key range: modes "none", "repeat", "repeat_offset", "mirror"; count 0 = endless
    Cycles {
        #[serde(default = "d_repeat")]
        before: String,
        #[serde(default = "d_repeat")]
        after: String,
        #[serde(default)]
        count_before: u32,
        #[serde(default)]
        count_after: u32,
    },
    /// noise added to the value (own noise function: does not reproduce Blender's values)
    Noise {
        #[serde(default = "d_one")]
        scale: f32,
        #[serde(default = "d_one")]
        strength: f32,
        #[serde(default = "d_one")]
        phase: f32,
        #[serde(default)]
        offset: f32,
        #[serde(default)]
        depth: u32,
        #[serde(default = "d_replace")]
        blend: String,
    },
}

/// Squash and stretch along one of the object's own axes, from its speed: it stretches while moving fast and
/// squashes for a few frames when it stops short (an impact), keeping its volume (the other two axes scale by
/// 1/√s). `amount` is the stretch per m/s, `impact` the squash per m/s of speed lost in one frame.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct SquashSpec {
    /// local axis that stretches: "x", "y" or "z" (default "z")
    #[serde(default)]
    pub axis: Option<String>,
    /// stretch per m/s of speed (default 0.04)
    #[serde(default)]
    pub amount: Option<f32>,
    /// squash per m/s lost in one frame (default 0.06)
    #[serde(default)]
    pub impact: Option<f32>,
    /// largest stretch factor; the smallest squash is its inverse (default 1.6)
    #[serde(default)]
    pub max: Option<f32>,
}

/// Key in object form (explicit handles, easing parameters).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KeySpec {
    f: Value,
    v: Value,
    #[serde(default)]
    interp: Option<String>,
    /// "auto_clamped", "auto", "vector", "aligned", "free" or [left, right]
    #[serde(default)]
    handles: Option<Value>,
    /// handle [frame, value] (value with 3 numbers for vectors)
    #[serde(default)]
    left: Option<Value>,
    #[serde(default)]
    right: Option<Value>,
    #[serde(default)]
    back: Option<f32>,
    #[serde(default)]
    amplitude: Option<f32>,
    #[serde(default)]
    period: Option<f32>,
    /// spring: 0 = critically damped (no overshoot) .. 0.9 = very springy; default 0.3
    #[serde(default)]
    bounce: Option<f32>,
    /// steps: number of equal jumps to the next key; default 4
    #[serde(default)]
    steps: Option<u32>,
    /// ramp: trapezoidal velocity ramp fraction `r` in `[0, 0.5]` (default 0.14)
    #[serde(default)]
    ramp: Option<f32>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Ease {
    Sine,
    Quad,
    Cubic,
    Quart,
    Quint,
    Expo,
    Circ,
    Back,
    Bounce,
    Elastic,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Dir {
    In,
    Out,
    InOut,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Interp {
    Constant,
    Linear,
    Bezier,
    Ease(Ease, Dir),
    /// damped spring from this key to the next one, landing exactly on it
    Spring,
    /// equal jumps to the next key (CSS `steps(n, end)`)
    Steps,
    /// trapezoidal velocity ramp: smooth accel -> constant cruise -> smooth decel
    Ramp,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Extrap {
    Constant,
    Linear,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum HType {
    Auto,
    Clamped,
    Vector,
    Aligned,
    Free,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Smooth {
    Accel,
    None,
    Legacy,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Cyc {
    None,
    Repeat,
    Offset,
    Mirror,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Blend {
    Replace,
    Add,
    Sub,
    Mul,
}
#[derive(Clone, Debug)]
enum Mod {
    Cycles { before: Cyc, after: Cyc, nb: u32, na: u32 },
    Noise { scale: f32, strength: f32, phase: f32, offset: f32, depth: u32, blend: Blend },
}

const EASES: &[(&str, Ease)] = &[
    ("sine", Ease::Sine), ("quad", Ease::Quad), ("cubic", Ease::Cubic), ("quart", Ease::Quart), ("quint", Ease::Quint),
    ("expo", Ease::Expo), ("circ", Ease::Circ), ("back", Ease::Back), ("bounce", Ease::Bounce), ("elastic", Ease::Elastic),
];

fn parse_interp(s: &str, legacy: bool) -> anyhow::Result<Interp> {
    match s {
        "constant" => return Ok(Interp::Constant),
        "linear" => return Ok(Interp::Linear),
        "bezier" => return Ok(Interp::Bezier),
        "spring" => return Ok(Interp::Spring),
        "steps" => return Ok(Interp::Steps),
        "ramp" => return Ok(Interp::Ramp),
        _ => {}
    }
    let (name, dir) = if let Some(n) = s.strip_suffix("_in_out") {
        (n, Some(Dir::InOut))
    } else if let Some(n) = s.strip_suffix("_in") {
        (n, Some(Dir::In))
    } else if let Some(n) = s.strip_suffix("_out") {
        (n, Some(Dir::Out))
    } else {
        (s, None)
    };
    let e = EASES.iter().find(|e| e.0 == name).map(|e| e.1).ok_or_else(|| {
        anyhow!("interpolation \"{s}\" (use constant, linear, bezier, spring, steps, ramp or <easing>[_in|_out|_in_out] with easing in {:?})", EASES.iter().map(|e| e.0).collect::<Vec<_>>())
    })?;
    // no suffix: Blender's "Automatic Easing" (out for back/bounce/elastic, in for the others);
    // old Lampião used in-out for the others
    let dynamic = matches!(e, Ease::Back | Ease::Bounce | Ease::Elastic);
    let d = dir.unwrap_or(if dynamic { Dir::Out } else if legacy { Dir::InOut } else { Dir::In });
    Ok(Interp::Ease(e, d))
}

fn parse_htype(s: &str) -> anyhow::Result<HType> {
    Ok(match s {
        "auto" => HType::Auto,
        "auto_clamped" => HType::Clamped,
        "vector" => HType::Vector,
        "aligned" => HType::Aligned,
        "free" => HType::Free,
        _ => bail!("handle \"{s}\" (use auto_clamped, auto, vector, aligned or free)"),
    })
}

fn parse_cyc(s: &str) -> anyhow::Result<Cyc> {
    Ok(match s {
        "none" => Cyc::None,
        "repeat" => Cyc::Repeat,
        "repeat_offset" => Cyc::Offset,
        "mirror" => Cyc::Mirror,
        _ => bail!("cycles mode \"{s}\" (use none, repeat, repeat_offset or mirror)"),
    })
}

// ---- easings (Robert Penner's equations, with Blender's parameters and tweaks) ----

fn bounce_out(t: f64) -> f64 {
    let (n, d) = (7.5625, 2.75);
    if t < 1.0 / d {
        n * t * t
    } else if t < 2.0 / d {
        let t = t - 1.5 / d;
        n * t * t + 0.75
    } else if t < 2.5 / d {
        let t = t - 2.25 / d;
        n * t * t + 0.9375
    } else {
        let t = t - 2.625 / d;
        n * t * t + 0.984375
    }
}

/// Normalized ease-in (0 → 0, 1 → 1) of the simple curves; `s` is the "back".
fn ease_in(e: Ease, t: f64, s: f64) -> f64 {
    let pi = std::f64::consts::PI;
    match e {
        Ease::Sine => 1.0 - (t * pi * 0.5).cos(),
        Ease::Quad => t * t,
        Ease::Cubic => t * t * t,
        Ease::Quart => t.powi(4),
        Ease::Quint => t.powi(5),
        // normalized to reach 0 and 1 without a jump, as in Blender
        Ease::Expo => {
            let l = 2f64.powi(-10);
            if t <= 0.0 { 0.0 } else { (2f64.powf(10.0 * (t - 1.0)) - l) / (1.0 - l) }
        }
        Ease::Circ => 1.0 - (1.0 - t * t).max(0.0).sqrt(),
        Ease::Back => t * t * ((s + 1.0) * t - s),
        Ease::Bounce => 1.0 - bounce_out(1.0 - t),
        Ease::Elastic => unreachable!(),
    }
}

/// Elastic factor when the amplitude is smaller than the change: the oscillation shrinks to amplitude/|change| and,
/// in the last quarter period before the end, gradually returns to full size.
fn elastic_f(x: f64, c: f64, dur: f64, a: f64, s: f64) -> f64 {
    if c == 0.0 {
        return 1.0;
    }
    let mut f = if a != 0.0 { a / c.abs() } else { 0.0 };
    let w = (x * dur).abs();
    if w < s.abs() {
        let l = w / s.abs();
        f = f * l + (1.0 - l);
    }
    f
}

/// Elastic ease-in (Penner), time `t` in frames within `dur`; `a` amplitude, `p` period in frames.
fn elastic_in(t: f64, b: f64, c: f64, dur: f64, a: f64, p: f64) -> f64 {
    let tau = 2.0 * std::f64::consts::PI;
    if t <= 0.0 {
        return b;
    }
    let x = t / dur;
    if x >= 1.0 {
        return b + c;
    }
    let x = x - 1.0;
    let p = if p != 0.0 { p } else { dur * 0.3 };
    let (s, f, amp) = if a == 0.0 || a < c.abs() {
        let s = p / 4.0;
        (s, elastic_f(x, c, dur, a, s), c)
    } else {
        (p / tau * (c / a).asin(), 1.0, a)
    };
    -f * amp * 2f64.powf(10.0 * x) * ((x * dur - s) * tau / p).sin() + b
}

fn elastic_in_out(t: f64, b: f64, c: f64, dur: f64, a: f64, p: f64) -> f64 {
    let tau = 2.0 * std::f64::consts::PI;
    if t <= 0.0 {
        return b;
    }
    let x = t / (dur / 2.0);
    if x >= 2.0 {
        return b + c;
    }
    let x = x - 1.0;
    let p = if p != 0.0 { p } else { dur * 0.45 };
    let (s, f, amp) = if a == 0.0 || a < c.abs() {
        let s = p / 4.0;
        (s, elastic_f(x, c, dur, a, s), c)
    } else {
        (p / tau * (c / a).asin(), 1.0, a)
    };
    if x < 0.0 {
        -0.5 * f * amp * 2f64.powf(10.0 * x) * ((x * dur - s) * tau / p).sin() + b
    } else {
        let y = -x;
        0.5 * f * amp * 2f64.powf(10.0 * y) * ((y * dur - s) * tau / p).sin() + c + b
    }
}

/// Blender easing between `b` and `b + c`, time `t` in frames over a segment of `dur` frames.
fn ease_bl(e: Ease, d: Dir, t: f64, b: f64, c: f64, dur: f64, k: &Bez) -> f64 {
    if e == Ease::Elastic {
        let (a, p) = (k.amp as f64, k.per as f64);
        return match d {
            Dir::In => elastic_in(t, b, c, dur, a, p),
            Dir::Out => b + c - elastic_in(dur - t, 0.0, c, dur, a, p),
            Dir::InOut => elastic_in_out(t, b, c, dur, a, p),
        };
    }
    let x = (t / dur).clamp(0.0, 1.0);
    let s = k.back as f64;
    let v = match d {
        Dir::In => ease_in(e, x, s),
        Dir::Out => 1.0 - ease_in(e, 1.0 - x, s),
        Dir::InOut => {
            let s = if e == Ease::Back { s * 1.525 } else { s };
            if x < 0.5 { ease_in(e, 2.0 * x, s) * 0.5 } else { 1.0 - ease_in(e, 2.0 - 2.0 * x, s) * 0.5 }
        }
    };
    b + c * v
}

/// Old Lampião easing (smoothing "legacy"): normalized Penner, no parameters.
fn ease_legacy(e: Ease, d: Dir, t: f32) -> f32 {
    fn inn(e: Ease, t: f32) -> f32 {
        match e {
            Ease::Expo => if t <= 0.0 { 0.0 } else { 2f32.powf(10.0 * t - 10.0) },
            Ease::Elastic => {
                if t <= 0.0 || t >= 1.0 {
                    t.clamp(0.0, 1.0)
                } else {
                    -(2f32.powf(10.0 * t - 10.0)) * ((10.0 * t - 10.75) * (2.0 * PI / 3.0)).sin()
                }
            }
            _ => ease_in(e, t as f64, 1.70158) as f32,
        }
    }
    match d {
        Dir::In => inn(e, t),
        Dir::Out => 1.0 - inn(e, 1.0 - t),
        Dir::InOut => if t < 0.5 { inn(e, 2.0 * t) * 0.5 } else { 1.0 - inn(e, 2.0 - 2.0 * t) * 0.5 },
    }
}

/// A key of one channel (one component of the value), with the handles already computed.
#[derive(Debug, Clone)]
struct Bez {
    x: f32,
    y: f32,
    l: [f32; 2],
    r: [f32; 2],
    lt: HType,
    rt: HType,
    ip: Interp,
    back: f32,
    amp: f32,
    per: f32,
    bounce: f32,
    steps: u32,
    ramp: f32,
}

/// Validated curve: one channel of keys per value component.
#[derive(Debug, Clone)]
pub struct Curve {
    target: Target,
    ch: Vec<Vec<Bez>>,
    extrap: Extrap,
    mods: Vec<Mod>,
    legacy: bool,
    /// read every N frames from the first key (0/1 = every frame)
    hold: u32,
}

#[derive(Debug, Clone, PartialEq)]
enum Target {
    Obj(usize, ObjField),
    Mat(String, MatField),
    /// graph node input: material, node, input, number of components
    Node(String, String, String, usize),
    Cam(CamField),
    Env(EnvField),
}
#[derive(Debug, Clone, PartialEq)]
enum ObjField {
    Loc,
    Rot,
    Scale,
    Energy,
    EmitK,
    AnimT,
    Hide,
    PathOffset,
    Trim,
    TrimStart,
    TrimEnd,
    Variation(Vec<String>),
    Morph(String),
    BoneRot(String),
    BoneLoc(String),
}
#[derive(Debug, Clone, Copy, PartialEq)]
enum MatField {
    Base,
    Rough,
    Alpha,
    EmitK,
}
#[derive(Debug, Clone, Copy, PartialEq)]
enum CamField {
    Pos,
    Target,
    Lens,
    Fstop,
    Focus,
}
#[derive(Debug, Clone, Copy, PartialEq)]
enum EnvField {
    World,
    Exposure,
    Dawn,
    EnvRot,
    CamColor,
}

fn dim(t: &Target) -> usize {
    match t {
        Target::Obj(_, ObjField::Loc | ObjField::Rot | ObjField::Scale | ObjField::BoneRot(_) | ObjField::BoneLoc(_)) => 3,
        Target::Obj(_, ObjField::Trim) => 2,
        Target::Mat(_, MatField::Base) => 3,
        Target::Cam(CamField::Pos | CamField::Target) => 3,
        Target::Env(EnvField::CamColor) => 3,
        Target::Node(.., d) => *d,
        _ => 1,
    }
}

const PATHS_HELP: &str = "objects.<name>.{loc,rot,scale,energy,emit_k,anim_t,hide,path_offset,trim,trim_start,trim_end,variation,morph.<key>,bones.<bone>.rot,bones.<bone>.loc}, \
materials.<name>.{base,rough,alpha,emit_k,nodes.<node>.<input>}, camera.{pos,target,lens,fstop,focus}, env.{world,exposure,dawn,env_rot,cam_color}";

fn parse_target(sc: &Scene, path: &str) -> anyhow::Result<Target> {
    let bad = || anyhow!("invalid target \"{path}\" (use {PATHS_HELP})");
    let (head, rest) = path.split_once('.').ok_or_else(bad)?;
    match head {
        "objects" => {
            // the object name may contain dots: the field is what comes after the last known name
            let (oi, field) = sc
                .objects
                .iter()
                .enumerate()
                .filter_map(|(i, o)| rest.strip_prefix(&o.name).and_then(|r| r.strip_prefix('.')).map(|f| (i, f)))
                .max_by_key(|(i, _)| sc.objects[*i].name.len())
                .or_else(|| {
                    let (n, f) = rest.split_once('.')?;
                    let i: usize = n.parse().ok()?;
                    (i < sc.objects.len()).then_some((i, f))
                })
                .ok_or_else(|| anyhow!("target \"{path}\": object not found (name or index)"))?;
            let f = match field {
                "loc" => ObjField::Loc,
                "rot" => ObjField::Rot,
                "scale" => ObjField::Scale,
                "energy" => ObjField::Energy,
                "emit_k" => ObjField::EmitK,
                "anim_t" => ObjField::AnimT,
                "hide" => ObjField::Hide,
                "path_offset" => ObjField::PathOffset,
                "trim" => ObjField::Trim,
                "trim_start" => ObjField::TrimStart,
                "trim_end" => ObjField::TrimEnd,
                "variation" => {
                    let names: Vec<String> = sc.objects[oi].variations.keys().cloned().collect();
                    ensure!(!names.is_empty(), "target \"{path}\": object \"{}\" has no `variations`", sc.objects[oi].name);
                    ObjField::Variation(names)
                }
                _ => {
                    if let Some(k) = field.strip_prefix("morph.") {
                        ObjField::Morph(k.to_string())
                    } else if let Some(b) = field.strip_prefix("bones.") {
                        if let Some(n) = b.strip_suffix(".rot") {
                            ObjField::BoneRot(n.to_string())
                        } else if let Some(n) = b.strip_suffix(".loc") {
                            ObjField::BoneLoc(n.to_string())
                        } else {
                            return Err(bad());
                        }
                    } else {
                        return Err(bad());
                    }
                }
            };
            Ok(Target::Obj(oi, f))
        }
        "materials" => {
            if let Some((name, nr)) = rest.split_once(".nodes.") {
                let m = sc.materials.get(name).ok_or_else(|| anyhow!("target \"{path}\": material \"{name}\" does not exist"))?;
                let (node, input) = nr.rsplit_once('.').ok_or_else(bad)?;
                let d = crate::nodes::input_dim(m, node, input).with_context(|| format!("target \"{path}\""))?;
                return Ok(Target::Node(name.to_string(), node.to_string(), input.to_string(), d));
            }
            let (name, field) = rest.rsplit_once('.').ok_or_else(bad)?;
            ensure!(sc.materials.contains_key(name), "target \"{path}\": material \"{name}\" does not exist");
            let f = match field {
                "base" => MatField::Base,
                "rough" => MatField::Rough,
                "alpha" => MatField::Alpha,
                "emit_k" => MatField::EmitK,
                _ => return Err(bad()),
            };
            Ok(Target::Mat(name.to_string(), f))
        }
        "camera" => Ok(Target::Cam(match rest {
            "pos" => CamField::Pos,
            "target" => CamField::Target,
            "lens" => CamField::Lens,
            "fstop" => CamField::Fstop,
            "focus" => CamField::Focus,
            _ => return Err(bad()),
        })),
        "env" => Ok(Target::Env(match rest {
            "world" => EnvField::World,
            "exposure" => EnvField::Exposure,
            "dawn" => EnvField::Dawn,
            "env_rot" => EnvField::EnvRot,
            "cam_color" => EnvField::CamColor,
            _ => return Err(bad()),
        })),
        _ => Err(bad()),
    }
}

/// A key's frame: a number, a marker `"@name"` / `"@name+6"` / `"@name-2.5"` (frames after/before it),
/// or a relative timeline expression (`"+=12"`, `"-=6"`, `"<"`, `">"`, `"<+6"`, `">-3"`).
/// A marker holds video seconds (frame 1 is second 0, as for audio and `lipsync`), so its frame is `1 + s × fps`.
fn frame_num_rel(sc: &Scene, v: &Value, prev_span: (f32, f32), prev_key: Option<f32>) -> anyhow::Result<f32> {
    let Some(txt) = v.as_str() else { return num(v) };
    if let Some(m) = txt.strip_prefix('@') {
        let (name, off) = match m.find(['+', '-']) {
            Some(p) => {
                let o: f32 = m[p..].trim().parse().map_err(|_| anyhow!("frame \"{txt}\": the offset after the marker name must be a number of frames"))?;
                (m[..p].trim(), o)
            }
            None => (m.trim(), 0.0),
        };
        let s = sc.markers.get(name).copied().ok_or_else(|| {
            let mut known: Vec<&str> = sc.markers.keys().map(|k| k.as_str()).collect();
            known.sort();
            let near = crate::agent_ux::closest(name, known.iter().copied());
            let hint = near.map(|n| format!(" Did you mean \"@{n}\"?")).unwrap_or_default();
            let list = if known.is_empty() { "the scene has no `markers`".to_string() } else { format!("known: {}", known.iter().take(12).cloned().collect::<Vec<_>>().join(", ")) };
            anyhow!("unknown marker \"@{name}\" ({list}).{hint}")
        })?;
        let x = 1.0 + s * sc.fps + off;
        ensure!(x.is_finite(), "frame \"{txt}\" is not finite");
        return Ok(x);
    }
    crate::anim::parse_rel_time(txt, prev_span.0, prev_span.1, prev_key.unwrap_or(prev_span.1))
        .map_err(|_| anyhow!("frame \"{txt}\": use a number, a marker \"@name\" (\"@name+6\") or a relative expression (\"+=12\", \"-=6\", \"<\", \">\", \"<+6\", \">-3\")"))
}

/// Damped spring response from 0 to 1 over a segment (`u` 0..1): `bounce` 0 is critically damped, higher values
/// overshoot and ring (at most 4 swings), and the last 15 % blends onto 1 so the curve lands exactly on the next key.
fn spring_ease(u: f32, bounce: f32) -> f32 {
    let u = u.clamp(0.0, 1.0) as f64;
    let z = (1.0 - bounce as f64).clamp(0.05, 1.0);
    // decay to 0.1 % by the end of the segment, but never more than 4 swings
    let mut w = 6.9 / z;
    if z < 1.0 {
        let wd_max = 4.0 * std::f64::consts::TAU;
        w = w.min(wd_max / (1.0 - z * z).sqrt());
    }
    let x = if z >= 0.999 {
        1.0 - (-w * u).exp() * (1.0 + w * u)
    } else {
        let wd = w * (1.0 - z * z).sqrt();
        1.0 - (-z * w * u).exp() * ((wd * u).cos() + z * w / wd * (wd * u).sin())
    };
    let b = ((u - 0.85) / 0.15).clamp(0.0, 1.0);
    let b = b * b * (3.0 - 2.0 * b);
    (x * (1.0 - b) + b) as f32
}

/// Order of each of `n` targets in a stagger (0 = first to move): `from` is "first"/"start" (default),
/// "last"/"end", "center", "edges" or "random" (seeded).
pub fn stagger_ranks(n: usize, from: Option<&str>, seed: u32) -> anyhow::Result<Vec<f32>> {
    stagger_ranks_grid(n, from, seed, None)
}

/// Same as `stagger_ranks`, with optional 2D grid `[nx, ny]` for radial Euclidean spatial stagger.
pub fn stagger_ranks_grid(n: usize, from: Option<&str>, seed: u32, grid: Option<[usize; 2]>) -> anyhow::Result<Vec<f32>> {
    let mode = from.unwrap_or("first");
    if let Some([nx, ny]) = grid {
        ensure!(nx >= 1 && ny >= 1, "stagger_grid [{nx}, {ny}]: dimensions must be >= 1");
        if n == 0 {
            return Ok(Vec::new());
        }
        if mode == "random" {
            let mut order: Vec<usize> = (0..n).collect();
            let mut st = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for j in (1..n).rev() {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                order.swap(j, (st % (j as u64 + 1)) as usize);
            }
            let mut r = vec![0.0; n];
            for (k, &t) in order.iter().enumerate() {
                r[t] = k as f32;
            }
            return Ok(r);
        }
        let coords: Vec<(f32, f32)> = (0..n).map(|i| ((i % nx) as f32, (i / nx) as f32)).collect();
        let (cx, cy) = ((nx - 1) as f32 * 0.5, (ny - 1) as f32 * 0.5);
        let mut r: Vec<f32> = match mode {
            "first" | "start" => coords.iter().map(|&(x, y)| x.hypot(y)).collect(),
            "last" | "end" => coords.iter().map(|&(x, y)| ((nx - 1) as f32 - x).hypot((ny - 1) as f32 - y)).collect(),
            "center" => coords.iter().map(|&(x, y)| (x - cx).hypot(y - cy)).collect(),
            "edges" => {
                let ds: Vec<f32> = coords.iter().map(|&(x, y)| (x - cx).hypot(y - cy)).collect();
                let max_d = ds.iter().copied().fold(0.0f32, f32::max);
                ds.into_iter().map(|d| max_d - d).collect()
            }
            o => bail!("stagger_from \"{o}\" (use start/first, end/last, center, edges or random)"),
        };
        let min_r = r.iter().copied().fold(f32::MAX, f32::min);
        if min_r > 0.0 && min_r.is_finite() {
            for v in &mut r {
                *v -= min_r;
            }
        }
        return Ok(r);
    }
    Ok(match mode {
        "first" | "start" => (0..n).map(|i| i as f32).collect(),
        "last" | "end" => (0..n).map(|i| (n - 1 - i) as f32).collect(),
        "center" => (0..n).map(|i| (i as f32 - (n - 1) as f32 / 2.0).abs()).collect(),
        "edges" => (0..n).map(|i| (n - 1) as f32 / 2.0 - (i as f32 - (n - 1) as f32 / 2.0).abs()).collect(),
        "random" => {
            // seeded shuffle (xorshift), the same on every machine
            let mut order: Vec<usize> = (0..n).collect();
            let mut st = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for j in (1..n).rev() {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                order.swap(j, (st % (j as u64 + 1)) as usize);
            }
            let mut r = vec![0.0; n];
            for (k, &t) in order.iter().enumerate() {
                r[t] = k as f32;
            }
            r
        }
        o => bail!("stagger_from \"{o}\" (use start/first, end/last, center, edges or random)"),
    })
}

/// The scene's curves, ready to evaluate: each `anim` entry, one per target when it has `targets` (stagger).
pub fn build(sc: &Scene) -> anyhow::Result<Vec<Curve>> {
    let mut out = Vec::new();
    let mut prev_span = (0.0f32, 0.0f32);
    for (i, s) in sc.anim.iter().enumerate() {
        let ctx = || format!("anim[{i}] (\"{}\")", s.path);
        if s.targets.is_empty() {
            ensure!(s.stagger == 0.0 && s.stagger_from.is_none() && s.stagger_grid.is_none(), "{}: stagger needs `targets`", ctx());
            ensure!(!s.path.contains('*'), "{}: a path with `*` needs `targets` (the names that replace it)", ctx());
            let c = Curve::parse_at(sc, s, prev_span).with_context(ctx)?;
            prev_span = c.span();
            out.push(c);
            continue;
        }
        ensure!(s.path.matches('*').count() == 1, "{}: with `targets`, the path needs one `*` (\"objects.*.loc\")", ctx());
        ensure!(s.stagger.is_finite(), "{}: stagger must be a number of frames", ctx());
        let n = s.targets.len();
        let rank = stagger_ranks_grid(n, s.stagger_from.as_deref(), s.seed, s.stagger_grid).with_context(ctx)?;
        let (mut g_min, mut g_max) = (f32::MAX, f32::MIN);
        for (t, name) in s.targets.iter().enumerate() {
            let mut one = s.clone();
            one.path = s.path.replace('*', name);
            one.targets.clear();
            one.stagger = 0.0;
            one.stagger_from = None;
            one.stagger_grid = None;
            let mut c = Curve::parse_at(sc, &one, prev_span).with_context(|| format!("{} target \"{name}\"", ctx()))?;
            c.shift(rank[t] * s.stagger);
            let (a, z) = c.span();
            g_min = g_min.min(a);
            g_max = g_max.max(z);
            out.push(c);
        }
        if g_min <= g_max {
            prev_span = (g_min, g_max);
        }
    }
    Ok(out)
}

fn num(v: &Value) -> anyhow::Result<f32> {
    let x = v.as_f64().ok_or_else(|| anyhow!("expected a number, got {v}"))? as f32;
    ensure!(x.is_finite(), "invalid number {v}");
    Ok(x)
}


fn htypes(v: &Value) -> anyhow::Result<(HType, HType)> {
    match v {
        Value::String(s) => {
            let t = parse_htype(s)?;
            Ok((t, t))
        }
        Value::Array(a) if a.len() == 2 => {
            let s = |i: usize| a[i].as_str().ok_or_else(|| anyhow!("handles: [\"left\", \"right\"]"));
            Ok((parse_htype(s(0)?)?, parse_htype(s(1)?)?))
        }
        _ => bail!("handles: use a type or [left, right], got {v}"),
    }
}

fn is_auto(t: HType) -> bool {
    matches!(t, HType::Auto | HType::Clamped)
}

/// Key as read, before becoming channels.
struct RawKey {
    x: f32,
    y: Vec<f32>,
    ip: Interp,
    lt: HType,
    rt: HType,
    l: Option<(f32, Vec<f32>)>,
    r: Option<(f32, Vec<f32>)>,
    back: f32,
    amp: f32,
    per: f32,
    bounce: f32,
    steps: u32,
    ramp: f32,
}

impl Curve {
    #[allow(dead_code)]
    pub fn parse(sc: &Scene, s: &CurveSpec) -> anyhow::Result<Curve> {
        Self::parse_at(sc, s, (0.0, 0.0))
    }

    pub fn parse_at(sc: &Scene, s: &CurveSpec, prev_span: (f32, f32)) -> anyhow::Result<Curve> {
        let target = parse_target(sc, &s.path)?;
        let d = dim(&target);
        let smooth = match s.smoothing.as_deref().unwrap_or("cont_accel") {
            "cont_accel" => Smooth::Accel,
            "none" => Smooth::None,
            "legacy" => Smooth::Legacy,
            e => bail!("smoothing \"{e}\" (use cont_accel, none or legacy)"),
        };
        let legacy = smooth == Smooth::Legacy;
        let default_interp_name = if matches!(target, Target::Obj(_, ObjField::Variation(_))) { "constant" } else { "bezier" };
        let def = parse_interp(s.interp.as_deref().unwrap_or(default_interp_name), legacy)?;
        let def_ramp = match s.ramp {
            Some(r) => {
                ensure!(r.is_finite() && (0.0..=0.5).contains(&r), "ramp fraction must be in 0..=0.5 ({r})");
                r
            }
            None => crate::anim::DEFAULT_RAMP_FRACTION as f32,
        };
        let defh = parse_htype(s.handles.as_deref().unwrap_or("auto_clamped"))?;
        let mut mods = Vec::new();
        let extrap = match s.extrap.as_deref().unwrap_or("constant") {
            "constant" => Extrap::Constant,
            "linear" => Extrap::Linear,
            "cycle" => {
                mods.push(Mod::Cycles { before: Cyc::Repeat, after: Cyc::Repeat, nb: 0, na: 0 });
                Extrap::Constant
            }
            e => bail!("extrap \"{e}\" (use constant, linear or cycle)"),
        };
        for (i, m) in s.mods.iter().enumerate() {
            mods.push(match m {
                ModSpec::Cycles { before, after, count_before, count_after } => Mod::Cycles {
                    before: parse_cyc(before).with_context(|| format!("mods[{i}]"))?,
                    after: parse_cyc(after).with_context(|| format!("mods[{i}]"))?,
                    nb: *count_before,
                    na: *count_after,
                },
                ModSpec::Noise { scale, strength, phase, offset, depth, blend } => {
                    ensure!(*scale > 0.0 && scale.is_finite(), "mods[{i}]: scale must be > 0");
                    ensure!(*depth <= 16, "mods[{i}]: depth goes up to 16");
                    let blend = match blend.as_str() {
                        "replace" => Blend::Replace,
                        "add" => Blend::Add,
                        "subtract" => Blend::Sub,
                        "multiply" => Blend::Mul,
                        b => bail!("mods[{i}]: blend \"{b}\" (use replace, add, subtract or multiply)"),
                    };
                    Mod::Noise { scale: *scale, strength: *strength, phase: *phase, offset: *offset, depth: *depth, blend }
                }
            });
        }
        // cycles only works as the 1st modifier (since time is mapped before everything), and only one
        for (i, m) in mods.iter().enumerate() {
            if matches!(m, Mod::Cycles { .. }) && i > 0 {
                bail!("cycles must be the 1st modifier and there can be only one (extrap \"cycle\" already is a cycles)");
            }
        }
        ensure!(!s.keys.is_empty(), "curve without keys");
        let val = |v: &Value, i: usize| -> anyhow::Result<Vec<f32>> {
            if let Target::Obj(_, ObjField::Variation(ref names)) = target {
                if let Some(vn) = v.as_str() {
                    if vn.is_empty() {
                        return Ok(vec![-1.0]);
                    }
                    let idx = names
                        .iter()
                        .position(|n| n == vn)
                        .ok_or_else(|| anyhow!("key {i}: unknown variation \"{vn}\" (known: {:?})", names))?;
                    return Ok(vec![idx as f32]);
                }
                return Ok(vec![num(v).with_context(|| format!("key {i}"))?]);
            }
            Ok(match (v, d) {
                (Value::Bool(b), 1) => vec![if *b { 1.0 } else { 0.0 }],
                (Value::Array(a), 2) if a.len() == 2 => a.iter().map(num).collect::<anyhow::Result<_>>().with_context(|| format!("key {i}"))?,
                (Value::Array(a), 3) if a.len() == 3 => a.iter().map(num).collect::<anyhow::Result<_>>().with_context(|| format!("key {i}"))?,
                (v, 1) => vec![num(v).with_context(|| format!("key {i}"))?],
                (v, 2) => bail!("key {i}: \"{}\" needs [start, end], got {v}", s.path),
                (v, _) => bail!("key {i}: \"{}\" needs [x, y, z], got {v}", s.path),
            })
        };
        let mut ks: Vec<RawKey> = Vec::new();
        let mut prev_key_x: Option<f32> = None;
        for (i, k) in s.keys.iter().enumerate() {
            let mut rk = RawKey { x: 0.0, y: vec![], ip: def, lt: defh, rt: defh, l: None, r: None, back: 1.70158, amp: 0.8, per: 4.1, bounce: 0.3, steps: 4, ramp: def_ramp };
            if k.is_object() {
                let ksp: KeySpec = serde_json::from_value(k.clone()).with_context(|| format!("key {i}"))?;
                rk.x = frame_num_rel(sc, &ksp.f, prev_span, prev_key_x).with_context(|| format!("key {i}: f"))?;
                rk.y = val(&ksp.v, i)?;
                if let Some(t) = &ksp.interp {
                    rk.ip = parse_interp(t, legacy).with_context(|| format!("key {i}"))?;
                }
                if let Some(h) = &ksp.handles {
                    (rk.lt, rk.rt) = htypes(h).with_context(|| format!("key {i}"))?;
                }
                let hand = |h: &Option<Value>, side: &str| -> anyhow::Result<Option<(f32, Vec<f32>)>> {
                    let Some(h) = h else { return Ok(None) };
                    let a = h.as_array().filter(|a| a.len() == 2).ok_or_else(|| anyhow!("key {i}: {side} is [frame, value]"))?;
                    Ok(Some((num(&a[0]).with_context(|| format!("key {i}: {side}"))?, val(&a[1], i)?)))
                };
                rk.l = hand(&ksp.left, "left")?;
                rk.r = hand(&ksp.right, "right")?;
                ensure!(rk.l.is_none() || !is_auto(rk.lt) && rk.lt != HType::Vector, "key {i}: left only works with a free or aligned handle");
                ensure!(rk.r.is_none() || !is_auto(rk.rt) && rk.rt != HType::Vector, "key {i}: right only works with a free or aligned handle");
                if let Some((hx, _)) = rk.l {
                    ensure!(hx <= rk.x, "key {i}: the left handle must be before the key's frame");
                }
                if let Some((hx, _)) = rk.r {
                    ensure!(hx >= rk.x, "key {i}: the right handle must be after the key's frame");
                }
                for (nm, v, pos) in [("back", ksp.back, false), ("amplitude", ksp.amplitude, true), ("period", ksp.period, true)] {
                    if let Some(v) = v {
                        ensure!(v.is_finite() && (!pos || v >= 0.0), "key {i}: invalid {nm} ({v})");
                    }
                }
                rk.back = ksp.back.unwrap_or(rk.back);
                rk.amp = ksp.amplitude.unwrap_or(rk.amp);
                rk.per = ksp.period.unwrap_or(rk.per);
                if let Some(b) = ksp.bounce {
                    ensure!(b.is_finite() && (0.0..=0.95).contains(&b), "key {i}: bounce goes from 0 to 0.95 ({b})");
                    rk.bounce = b;
                }
                if let Some(n) = ksp.steps {
                    ensure!(n >= 1, "key {i}: steps must be at least 1");
                    rk.steps = n;
                }
                if let Some(r) = ksp.ramp {
                    ensure!(r.is_finite() && (0.0..=0.5).contains(&r), "key {i}: ramp fraction must be in 0..=0.5 ({r})");
                    rk.ramp = r;
                }
            } else {
                let a = k
                    .as_array()
                    .filter(|a| a.len() == 2 || a.len() == 3)
                    .ok_or_else(|| anyhow!("key {i}: use [frame, value], [frame, value, \"interp\"] or {{\"f\": frame, \"v\": value, …}}"))?;
                rk.x = frame_num_rel(sc, &a[0], prev_span, prev_key_x).with_context(|| format!("key {i}: frame"))?;
                rk.y = val(&a[1], i)?;
                match a.get(2) {
                    None => {}
                    Some(Value::String(t)) => rk.ip = parse_interp(t, legacy).with_context(|| format!("key {i}"))?,
                    Some(v) => bail!("key {i}: interpolation must be a string, got {v}"),
                }
            }
            if legacy {
                ensure!(is_auto(rk.lt) && is_auto(rk.rt), "key {i}: smoothing \"legacy\" only has automatic handles");
            }
            prev_key_x = Some(rk.x);
            ks.push(rk);
        }
        ks.sort_by(|a, b| a.x.total_cmp(&b.x));
        for w in ks.windows(2) {
            ensure!(w[0].x < w[1].x, "two keys at frame {}", w[0].x);
        }
        // cyclic handles when the 1st modifier is an endless repeating cycles (as in Blender)
        let cyc = matches!(mods.first(), Some(Mod::Cycles { before, after, nb: 0, na: 0 })
            if matches!(before, Cyc::Repeat | Cyc::Offset) && matches!(after, Cyc::Repeat | Cyc::Offset))
            && ks.len() >= 2
            && !legacy;
        let ch = (0..d)
            .map(|c| {
                let mut k: Vec<Bez> = ks
                    .iter()
                    .map(|r| Bez {
                        x: r.x,
                        y: r.y[c],
                        l: r.l.as_ref().map(|h| [h.0, h.1[c]]).unwrap_or([f32::NAN; 2]),
                        r: r.r.as_ref().map(|h| [h.0, h.1[c]]).unwrap_or([f32::NAN; 2]),
                        lt: r.lt,
                        rt: r.rt,
                        ip: r.ip,
                        back: r.back,
                        amp: r.amp,
                        per: r.per,
                        bounce: r.bounce,
                        steps: r.steps,
                        ramp: r.ramp,
                    })
                    .collect();
                handles(&mut k, smooth, extrap == Extrap::Constant, cyc);
                k
            })
            .collect();
        let mut curve = Curve { target, ch, extrap, mods, legacy, hold: s.hold };
        if let Some(at_v) = &s.at {
            let anchor = frame_num_rel(sc, at_v, prev_span, None).with_context(|| "at")?;
            let cur_start = curve.span().0;
            curve.shift(anchor - cur_start);
        }
        Ok(curve)
    }

    /// Value at (fractional) frame `f`.
    pub fn eval(&self, f: f32) -> Vec<f32> {
        let f = if self.hold > 1 {
            let f0 = self.ch[0][0].x;
            let n = self.hold as f32;
            f0 + ((f - f0 + 1e-3) / n).floor() * n
        } else {
            f
        };
        self.ch.iter().map(|k| self.eval_ch(k, f)).collect()
    }

    /// First and last key frame.
    pub fn span(&self) -> (f32, f32) {
        let a = self.ch.iter().map(|k| k[0].x).fold(f32::MAX, f32::min);
        let z = self.ch.iter().map(|k| k[k.len() - 1].x).fold(f32::MIN, f32::max);
        (a, z)
    }

    /// Moves every key, handle and noise phase `df` frames later (stagger).
    fn shift(&mut self, df: f32) {
        for k in self.ch.iter_mut().flatten() {
            k.x += df;
            k.l[0] += df;
            k.r[0] += df;
        }
        for m in &mut self.mods {
            if let Mod::Noise { offset, .. } = m {
                *offset += df;
            }
        }
    }

    fn eval_ch(&self, k: &[Bez], f: f32) -> f32 {
        // time modifiers (cycles) first, value ones after, in list order
        let mut t = f;
        let mut ofs = 0.0;
        if let Some(Mod::Cycles { before, after, nb, na }) = self.mods.first() {
            (t, ofs) = cycles_time(k, t, *before, *after, *nb, *na);
        }
        let mut v = self.eval_keys(k, t) + ofs;
        for m in &self.mods {
            if let Mod::Noise { scale, strength, phase, offset, depth, blend } = m {
                let n = noise((f - offset) / scale, *phase, *depth);
                v = match blend {
                    Blend::Replace => v + (n - 0.5) * strength,
                    Blend::Add => v + n * strength,
                    Blend::Sub => v - n * strength,
                    Blend::Mul => v * n * strength,
                };
            }
        }
        v
    }

    fn eval_keys(&self, k: &[Bez], f: f32) -> f32 {
        let n = k.len();
        let (a, z) = (&k[0], &k[n - 1]);
        if n == 1 || f <= a.x {
            if n > 1 && f < a.x && self.extrap == Extrap::Linear && a.ip != Interp::Constant {
                let s = if self.legacy || a.ip == Interp::Linear {
                    (k[1].y - a.y) / (k[1].x - a.x)
                } else if a.x - a.l[0] > 0.0 {
                    (a.y - a.l[1]) / (a.x - a.l[0])
                } else {
                    0.0
                };
                return a.y + s * (f - a.x);
            }
            return a.y;
        }
        if f >= z.x {
            if f > z.x && self.extrap == Extrap::Linear && z.ip != Interp::Constant {
                let p = &k[n - 2];
                let s = if self.legacy || z.ip == Interp::Linear {
                    (z.y - p.y) / (z.x - p.x)
                } else if z.r[0] - z.x > 0.0 {
                    (z.r[1] - z.y) / (z.r[0] - z.x)
                } else {
                    0.0
                };
                return z.y + s * (f - z.x);
            }
            return z.y;
        }
        let i = k.partition_point(|b| b.x <= f) - 1;
        let (a, b) = (&k[i], &k[i + 1]);
        let h = b.x - a.x;
        match a.ip {
            Interp::Constant => a.y,
            Interp::Linear => a.y + (b.y - a.y) * (f - a.x) / h,
            Interp::Ease(e, d) => {
                if self.legacy {
                    a.y + (b.y - a.y) * ease_legacy(e, d, (f - a.x) / h)
                } else {
                    ease_bl(e, d, (f - a.x) as f64, a.y as f64, (b.y - a.y) as f64, h as f64, a) as f32
                }
            }
            Interp::Bezier => bezier(a, b, f),
            Interp::Spring => a.y + (b.y - a.y) * spring_ease((f - a.x) / h, a.bounce),
            Interp::Steps => a.y + (b.y - a.y) * ((f - a.x) / h * a.steps as f32).floor().min(a.steps as f32) / a.steps as f32,
            Interp::Ramp => a.y + (b.y - a.y) * crate::anim::trapezoidal_ramp(((f - a.x) / h) as f64, a.ramp as f64) as f32,
        }
    }
}

/// Maps time through the cycles modifier; returns the time and the value offset (repeat_offset).
fn cycles_time(k: &[Bez], f: f32, before: Cyc, after: Cyc, nb: u32, na: u32) -> (f32, f32) {
    let n = k.len();
    let (x0, x1, y0, y1) = (k[0].x as f64, k[n - 1].x as f64, k[0].y as f64, k[n - 1].y as f64);
    let t = f as f64;
    let (side, mode, count, ofs) = if t < x0 {
        (-1.0, before, nb, x0)
    } else if t > x1 {
        (1.0, after, na, x1)
    } else {
        return (f, 0.0);
    };
    let dx = x1 - x0;
    if mode == Cyc::None || dx <= 0.0 {
        return (f, 0.0);
    }
    // cycle: 1 = the first repetition past the keys
    let cycle = side * (t - ofs) / dx;
    if count > 0 && cycle > count as f64 {
        // repetitions are over: the curve without the modifier applies (its extrapolation)
        return (f, 0.0);
    }
    let ci = cycle.ceil();
    let mut yofs = 0.0;
    if mode == Cyc::Offset {
        yofs = side * ci * (y1 - y0);
    }
    let u = t - ofs - side * (ci - 1.0) * dx; // inside the repetition: 0..dx (after) or -dx..0 (before)
    let m = if mode == Cyc::Mirror && (ci as i64) % 2 == 1 {
        if side > 0.0 { x1 - u } else { x0 - u }
    } else if side > 0.0 {
        x0 + u
    } else {
        x1 + u
    };
    (m as f32, yofs as f32)
}

/// Shrinks handle `h` of key `c` (in the same direction) so its x length does not exceed `len`.
fn fit(c: [f64; 2], h: [f64; 2], len: f64) -> [f64; 2] {
    let dx = (c[0] - h[0]).abs();
    if dx > len && dx > 0.0 {
        let f = len / dx;
        [c[0] + (h[0] - c[0]) * f, c[1] + (h[1] - c[1]) * f]
    } else {
        h
    }
}

/// Bezier segment between two keys: shrinks handles longer than the interval, finds t with x(t) = f and returns y(t).
fn bezier(a: &Bez, b: &Bez, f: f32) -> f32 {
    let p0 = [a.x as f64, a.y as f64];
    let p3 = [b.x as f64, b.y as f64];
    let mut p1 = [a.r[0] as f64, a.r[1] as f64];
    let mut p2 = [b.l[0] as f64, b.l[1] as f64];
    let len = p3[0] - p0[0];
    p1 = fit(p0, p1, len);
    p2 = fit(p3, p2, len);
    let cub = |t: f64, c: usize| {
        let u = 1.0 - t;
        u * u * u * p0[c] + 3.0 * u * u * t * p1[c] + 3.0 * u * t * t * p2[c] + t * t * t * p3[c]
    };
    let fx = f as f64;
    // bisection: x(0) ≤ f ≤ x(1)
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if cub(mid, 0) < fx {
            lo = mid
        } else {
            hi = mid
        }
    }
    cub(0.5 * (lo + hi), 1) as f32
}

/// Computes the automatic handles (and aligns the aligned ones, points the vector ones) of a channel.
fn handles(k: &mut [Bez], smooth: Smooth, flat_ends: bool, cyc: bool) {
    let n = k.len();
    if n == 1 {
        let b = &mut k[0];
        for (h, t, s) in [(&mut b.l, b.lt, -1.0f32), (&mut b.r, b.rt, 1.0)] {
            if h[0].is_nan() || t != HType::Free && t != HType::Aligned {
                *h = [b.x + s, b.y];
            }
        }
        return;
    }
    let pt = |b: &Bez| [b.x as f64, b.y as f64];
    let (px, py) = ((k[n - 1].x - k[0].x) as f64, (k[n - 1].y - k[0].y) as f64);
    // neighbours (previous, next); at the ends, mirrored, or those on the other side of the cycle shifted by one period
    let nbr = |k: &[Bez], i: usize| -> ([f64; 2], [f64; 2]) {
        let c = pt(&k[i]);
        let prev = if i > 0 {
            Some(pt(&k[i - 1]))
        } else if cyc {
            let q = pt(&k[n - 2]);
            Some([q[0] - px, q[1] - py])
        } else {
            None
        };
        let next = if i + 1 < n {
            Some(pt(&k[i + 1]))
        } else if cyc {
            let q = pt(&k[1]);
            Some([q[0] + px, q[1] + py])
        } else {
            None
        };
        match (prev, next) {
            (Some(a), Some(b)) => (a, b),
            (None, Some(b)) => ([2.0 * c[0] - b[0], 2.0 * c[1] - b[1]], b),
            (Some(a), None) => (a, [2.0 * c[0] - a[0], 2.0 * c[1] - a[1]]),
            _ => unreachable!(),
        }
    };
    // 1) handles by the classic formula (smoothing "none"); vector at 1/3 towards the neighbour; explicit ones stay
    let mut first: Vec<([f64; 2], [f64; 2])> = Vec::with_capacity(n);
    for i in 0..n {
        let (a, b) = nbr(k, i);
        let c = pt(&k[i]);
        let clamped = k[i].lt == HType::Clamped || k[i].rt == HType::Clamped;
        first.push(classic(a, c, b, clamped, smooth == Smooth::Accel));
    }
    for i in 0..n {
        let (a, b) = nbr(k, i);
        let c = pt(&k[i]);
        let (l, r) = first[i];
        let bz = &mut k[i];
        let set = |h: &mut [f32; 2], t: HType, auto: [f64; 2], nb: [f64; 2]| match t {
            HType::Vector => *h = [(c[0] + (nb[0] - c[0]) / 3.0) as f32, (c[1] + (nb[1] - c[1]) / 3.0) as f32],
            HType::Free | HType::Aligned if !h[0].is_nan() => {}
            _ => *h = [auto[0] as f32, auto[1] as f32],
        };
        set(&mut bz.l, bz.lt, l, a);
        set(&mut bz.r, bz.rt, r, b);
        align(bz);
    }
    // flat ends: with constant extrapolation and, in a cycle, when the 1st (= last) key is a clamped extreme,
    // which then stops being solved as a cycle
    let mut cyc_full = cyc;
    let mut flat = flat_ends && !cyc;
    if cyc {
        let ext = |i: usize| {
            let b = &k[i];
            let (a, z) = nbr(k, i);
            (b.lt == HType::Clamped || b.rt == HType::Clamped) && (a[1] - b.y as f64) * (z[1] - b.y as f64) >= 0.0
        };
        let all_auto = |i: usize| is_auto(k[i].lt) && is_auto(k[i].rt);
        if ext(0) || ext(n - 1) {
            flat = true;
            cyc_full = false;
        } else if !all_auto(0) || !all_auto(n - 1) {
            cyc_full = false;
        }
    }
    if flat {
        for i in [0, n - 1] {
            let b = &mut k[i];
            if is_auto(b.lt) && is_auto(b.rt) {
                b.l[1] = b.y;
                b.r[1] = b.y;
            }
        }
    }
    match smooth {
        Smooth::None => {}
        Smooth::Legacy => legacy_slopes(k),
        Smooth::Accel => accel(k, flat, cyc_full, px, py),
    }
}

/// Blender's classic automatic handles (no smoothing): direction from the mean slope of both sides,
/// length by the factor 2.5614 over the x distance; "clamped" flattens at extremes and does not overshoot the neighbour.
fn classic(a: [f64; 2], c: [f64; 2], b: [f64; 2], clamped: bool, third: bool) -> ([f64; 2], [f64; 2]) {
    let la = (c[0] - a[0]).max(1e-9);
    let lb = (b[0] - c[0]).max(1e-9);
    let tv = [(c[0] - a[0]) / la + (b[0] - c[0]) / lb, (c[1] - a[1]) / la + (b[1] - c[1]) / lb];
    // with smoothing, each handle sits at 1/3 of the interval; without, factor 2.5614 and one side at most 5× the other
    let (len, ca, cb) = if third { (tv[0] * 3.0, la, lb) } else { (tv[0] * 2.5614, la.min(5.0 * lb), lb.min(5.0 * la)) };
    let mut l = [c[0] - tv[0] * ca / len, c[1] - tv[1] * ca / len];
    let mut r = [c[0] + tv[0] * cb / len, c[1] + tv[1] * cb / len];
    if clamped {
        let (d1, d2) = (a[1] - c[1], b[1] - c[1]);
        if (d1 <= 0.0 && d2 <= 0.0) || (d1 >= 0.0 && d2 >= 0.0) {
            l[1] = c[1];
            r[1] = c[1];
        } else {
            let lv = if (d1 <= 0.0 && l[1] < a[1]) || (d1 > 0.0 && l[1] > a[1]) {
                l[1] = a[1];
                true
            } else {
                false
            };
            let rv = if (d2 <= 0.0 && r[1] < b[1]) || (d2 > 0.0 && r[1] > b[1]) {
                r[1] = b[1];
                true
            } else {
                false
            };
            if lv {
                r[1] = c[1] + (c[1] - l[1]) / (c[0] - l[0]) * (r[0] - c[0]);
            } else if rv {
                l[1] = c[1] - (r[1] - c[1]) / (r[0] - c[0]) * (c[0] - l[0]);
            }
        }
    }
    (l, r)
}

/// Aligns the "aligned" handle with the other side's (same line, own length).
fn align(b: &mut Bez) {
    let (c, l, r) = ([b.x, b.y], b.l, b.r);
    let len = |h: [f32; 2]| ((h[0] - c[0]).powi(2) + (h[1] - c[1]).powi(2)).sqrt();
    if b.rt == HType::Aligned {
        let (dl, dr) = (len(l), len(r));
        if dl > 0.0 {
            b.r = [c[0] + (c[0] - l[0]) / dl * dr, c[1] + (c[1] - l[1]) / dl * dr];
        }
    } else if b.lt == HType::Aligned {
        let (dl, dr) = (len(l), len(r));
        if dr > 0.0 {
            b.l = [c[0] - (r[0] - c[0]) / dr * dl, c[1] - (r[1] - c[1]) / dr * dl];
        }
    }
}

/// Old Lampião slopes (Fritsch-Carlson "clamped" Hermite, flat ends) as handles at 1/3.
fn legacy_slopes(k: &mut [Bez]) {
    let n = k.len();
    let m: Vec<f32> = (0..n)
        .map(|i| {
            if i == 0 || i + 1 == n {
                return 0.0;
            }
            let d0 = (k[i].y - k[i - 1].y) / (k[i].x - k[i - 1].x);
            let d1 = (k[i + 1].y - k[i].y) / (k[i + 1].x - k[i].x);
            if d0 * d1 <= 0.0 {
                return 0.0;
            }
            let s = (k[i + 1].y - k[i - 1].y) / (k[i + 1].x - k[i - 1].x);
            s.signum() * s.abs().min(3.0 * d0.abs().min(d1.abs()))
        })
        .collect();
    for i in 0..n {
        let hl = if i > 0 { (k[i].x - k[i - 1].x) / 3.0 } else { (k[1].x - k[0].x) / 3.0 };
        let hr = if i + 1 < n { (k[i + 1].x - k[i].x) / 3.0 } else { hl };
        let b = &mut k[i];
        b.l = [b.x - hl, b.y - m[i] * hl];
        b.r = [b.x + hr, b.y + m[i] * hr];
    }
}

/// Blender's "Continuous Acceleration" smoothing, derived: with automatic handles at 1/3 of the interval, each
/// segment is a cubic in x; the slopes of the automatic keys come from asking for equal curvature on both sides of
/// each key (free end = zero curvature), a tridiagonal system. In "auto_clamped", extremes stay flat and a
/// slope that would push the handle past the neighbour's value is clamped at the limit and the system is solved again.
/// Vector handles next to an automatic one point at the neighbour's handle.
fn accel(k: &mut [Bez], flat_ends: bool, cyc: bool, px: f64, py: f64) {
    let n = k.len();
    // in a cycle, the last key is the first one a period later: solve over the first n-1
    let nn = if cyc { n - 1 } else { n };
    let pt = |i: usize| [k[i].x as f64, k[i].y as f64];
    // neighbour (index, x and y offset) before and after j, in the solved set
    let prev = |j: usize| -> Option<(usize, f64, f64)> {
        if j > 0 {
            Some((j - 1, 0.0, 0.0))
        } else if cyc {
            Some((nn - 1, -px, -py))
        } else {
            None
        }
    };
    let next = |j: usize| -> Option<(usize, f64, f64)> {
        if j + 1 < nn {
            Some((j + 1, 0.0, 0.0))
        } else if cyc {
            Some((0, px, py))
        } else if j + 1 < n {
            Some((j + 1, 0.0, 0.0))
        } else {
            None
        }
    };
    let auto: Vec<bool> = (0..nn).map(|j| is_auto(k[j].lt) && is_auto(k[j].rt)).collect();
    let clamped: Vec<bool> = (0..nn).map(|j| k[j].lt == HType::Clamped || k[j].rt == HType::Clamped).collect();
    // x lengths of the handles (1/3 of the interval; at free ends, that of the only neighbour)
    let dl: Vec<f64> = (0..nn)
        .map(|j| match prev(j) {
            Some((p, sx, _)) => (pt(j)[0] - pt(p)[0] - sx) / 3.0,
            None => (pt(j + 1)[0] - pt(j)[0]) / 3.0,
        })
        .collect();
    let dr: Vec<f64> = (0..nn)
        .map(|j| match next(j) {
            Some((q, sx, _)) => (pt(q)[0] + sx - pt(j)[0]) / 3.0,
            None => dl[j],
        })
        .collect();
    // slope limits (clamped): sign of the path and no overshooting the neighbour's value
    let ny = |j: usize| -> (f64, f64) {
        let c = pt(j)[1];
        let a = prev(j).map(|(p, _, sy)| pt(p)[1] + sy);
        let b = next(j).map(|(q, _, sy)| pt(q)[1] + sy);
        match (a, b) {
            (Some(a), Some(b)) => (c - a, b - c),
            (Some(a), None) => (c - a, c - a),
            (None, Some(b)) => (b - c, b - c),
            _ => (0.0, 0.0),
        }
    };
    let mut lock: Vec<Option<f64>> = vec![None; nn];
    for j in 0..nn {
        if !auto[j] {
            continue;
        }
        let end = !cyc && (j == 0 || j + 1 == n);
        let (da, db) = ny(j);
        if end && flat_ends || clamped[j] && !end && da * db <= 0.0 {
            lock[j] = Some(0.0);
        }
    }
    // handles of j given the slopes (vector ones depend on the neighbour's slope)
    let hand = |m: &[f64], j: usize, right: bool| -> [f64; 2] {
        let b = &k[j];
        let c = [b.x as f64, b.y as f64];
        if auto[j] {
            return if right { [c[0] + dr[j], c[1] + m[j] * dr[j]] } else { [c[0] - dl[j], c[1] - m[j] * dl[j]] };
        }
        let t = if right { b.rt } else { b.lt };
        if t == HType::Vector {
            let nb = if right { next(j) } else { prev(j) };
            if let Some((q, sx, sy)) = nb {
                // point it aims at: the neighbour's handle facing here (or the key itself, if it is vector too)
                let qt = if right { k[q].lt } else { k[q].rt };
                let h = if auto[q] {
                    if right { [pt(q)[0] - dl[q], pt(q)[1] - m[q] * dl[q]] } else { [pt(q)[0] + dr[q], pt(q)[1] + m[q] * dr[q]] }
                } else if qt == HType::Vector {
                    pt(q)
                } else {
                    let h = if right { k[q].l } else { k[q].r };
                    [h[0] as f64, h[1] as f64]
                };
                let h = [h[0] + sx, h[1] + sy];
                let w = if right { dr[j] } else { dl[j] };
                let dx = (h[0] - c[0]).abs();
                if dx > 1e-12 {
                    return [c[0] + (h[0] - c[0]) * w / dx, c[1] + (h[1] - c[1]) * w / dx];
                }
            }
        }
        let h = if right { b.r } else { b.l };
        [h[0] as f64, h[1] as f64]
    };
    // curvature d²y/dx² at the end of segment p→j (left side of j) and at the start of j→q (right side)
    let curv = |m: &[f64], j: usize, right: bool| -> Option<f64> {
        let c = pt(j);
        let (q, sx, sy) = if right { next(j)? } else { prev(j)? };
        let o = [pt(q)[0] + sx, pt(q)[1] + sy];
        let hj = hand(m, j, right);
        let hq0 = hand(m, q, !right);
        let hq = fit(o, [hq0[0] + sx, hq0[1] + sy], (o[0] - c[0]).abs());
        // fixed handle of a key with a clamped side: does not flip or overshoot this key's value
        let hq = if !auto[q] && clamped[q] {
            let d = c[1] - o[1];
            [hq[0], o[1] + (hq[1] - o[1]).clamp(d.min(0.0), d.max(0.0))]
        } else {
            hq
        };
        // derivatives at the j end of the segment, as if j were the start (the sign of the 1st derivative does not change the curvature)
        let d1 = [3.0 * (hj[0] - c[0]), 3.0 * (hj[1] - c[1])];
        let d2 = [6.0 * (c[0] - 2.0 * hj[0] + hq[0]), 6.0 * (c[1] - 2.0 * hj[1] + hq[1])];
        if d1[0].abs() < 1e-12 {
            return Some(0.0);
        }
        Some((d2[1] * d1[0] - d1[1] * d2[0]) / d1[0].powi(3))
    };
    let resid = |m: &[f64], j: usize| -> f64 {
        match (curv(m, j, false), curv(m, j, true)) {
            (Some(a), Some(b)) => a - b,
            (Some(a), None) => a,
            (None, Some(b)) => b,
            _ => 0.0,
        }
    };
    let slope_of = |j: usize| -> f64 {
        let b = &k[j];
        if b.r[0] > b.x { ((b.r[1] - b.y) / (b.r[0] - b.x)) as f64 } else { 0.0 }
    };
    let mut m: Vec<f64> = (0..nn).map(|j| lock[j].unwrap_or(if auto[j] { 0.0 } else { slope_of(j) })).collect();
    // slope limits of the clamped automatic ones: [lo, hi] (no flipping direction, no overshooting the neighbour)
    let bounds: Vec<Option<(f64, f64)>> = (0..nn)
        .map(|j| {
            if !auto[j] || !clamped[j] || lock[j].is_some() {
                return None;
            }
            let (da, db) = ny(j);
            let s = if da != 0.0 { da.signum() } else { db.signum() };
            let lim = (da.abs() / dl[j]).min(db.abs() / dr[j]);
            Some(if s >= 0.0 { (0.0, lim) } else { (-lim, 0.0) })
        })
        .collect();
    // clamped at the limit (they may be released again, at most 2 times each, as in Blender)
    let pinned: Vec<bool> = lock.iter().map(|l| l.is_some()).collect();
    let mut freed = vec![0u8; nn];
    for _round in 0..4 * nn + 4 {
        // build the rows: clamped or non-automatic slopes stay fixed
        let dense = cyc && nn <= 2;
        let mut a = vec![vec![0.0f64; nn]; if dense { nn } else { 0 }];
        let (mut lo, mut di, mut up, mut rhs) = (vec![0.0; nn], vec![0.0; nn], vec![0.0; nn], vec![0.0; nn]);
        for j in 0..nn {
            let fixed = !auto[j] || lock[j].is_some();
            let mut cols: Vec<usize> = vec![j];
            for nb in [prev(j), next(j)].into_iter().flatten() {
                if nb.0 != j && !cols.contains(&nb.0) {
                    cols.push(nb.0);
                }
            }
            let mut row = vec![(j, 0.0f64); 0];
            let r0;
            if fixed {
                row.push((j, 1.0));
                r0 = m[j];
            } else {
                let mut z = m.clone();
                for &c in &cols {
                    if auto[c] && lock[c].is_none() {
                        z[c] = 0.0;
                    }
                }
                let base = resid(&z, j);
                for &c in &cols {
                    if auto[c] && lock[c].is_none() {
                        let mut e = z.clone();
                        e[c] = 1.0;
                        row.push((c, resid(&e, j) - base));
                    }
                }
                r0 = -base;
            }
            rhs[j] = r0;
            for (c, v) in row {
                if dense {
                    a[j][c] += v;
                } else if c == j {
                    di[j] += v;
                } else if prev(j).map(|p| p.0) == Some(c) {
                    lo[j] += v;
                } else {
                    up[j] += v;
                }
            }
        }
        let sol = if dense {
            gauss(a, rhs)
        } else if cyc {
            thomas_cyc(&lo, &di, &up, &rhs)
        } else {
            thomas(&lo, &di, &up, &rhs)
        };
        let Some(sol) = sol else { break };
        m = sol;
        // violations: clamp at once those heading to a non-zero limit; if none, those heading to zero
        let mut viol: Vec<(usize, f64)> = Vec::new();
        for j in 0..nn {
            if let (Some((lo, hi)), None) = (bounds[j], lock[j]) {
                if m[j] > hi + 1e-12 {
                    viol.push((j, hi));
                } else if m[j] < lo - 1e-12 {
                    viol.push((j, lo));
                }
            }
        }
        let nz: Vec<(usize, f64)> = viol.iter().copied().filter(|v| v.1 != 0.0).collect();
        let pick = if nz.is_empty() { viol } else { nz };
        let mut changed = !pick.is_empty();
        for (j, v) in pick {
            lock[j] = Some(v);
            m[j] = v;
        }
        if !changed {
            // release the clamped one whose equation asks to go back inside the interval
            for j in 0..nn {
                let (Some((lo, hi)), Some(_)) = (bounds[j], lock[j]) else { continue };
                if pinned[j] || freed[j] >= 2 {
                    continue;
                }
                let state = resid(&m, j);
                let mut e = m.clone();
                e[j] += 1.0;
                let b0 = resid(&e, j) - state;
                let relax = -state * b0;
                if (relax > 0.0 && m[j] < hi) || (relax < 0.0 && m[j] > lo) {
                    lock[j] = None;
                    freed[j] += 1;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    // write the handles: automatic ones and the vector ones next to them
    let hs: Vec<([f64; 2], [f64; 2])> = (0..nn).map(|j| (hand(&m, j, false), hand(&m, j, true))).collect();
    for j in 0..nn {
        let b = &mut k[j];
        // those clamped from the start (extremes, flat ends) stay as the 1st step left them
        let w = auto[j] && !pinned[j];
        if w || b.lt == HType::Vector {
            b.l = [hs[j].0[0] as f32, hs[j].0[1] as f32];
        }
        if w || b.rt == HType::Vector {
            b.r = [hs[j].1[0] as f32, hs[j].1[1] as f32];
        }
    }
    if cyc {
        // the 1st and last keys are the same point of the cycle: same slope; the outer handles keep the
        // length of their own interval, as in Blender
        let (h0, hz) = ((k[1].x - k[0].x) / 3.0, (k[n - 1].x - k[n - 2].x) / 3.0);
        let s = m[0] as f32;
        if auto[0] {
            k[0].l = [k[0].x - h0, k[0].y - s * h0];
        }
        let z = &mut k[n - 1];
        if is_auto(z.lt) && is_auto(z.rt) {
            z.l = [z.x - hz, z.y - s * hz];
            z.r = [z.x + hz, z.y + s * hz];
        }
    }
}

/// Tridiagonal system (Thomas algorithm).
fn thomas(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let (mut cp, mut dp) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let den = b[i] - if i > 0 { a[i] * cp[i - 1] } else { 0.0 };
        if den.abs() < 1e-300 {
            return None;
        }
        cp[i] = c[i] / den;
        dp[i] = (d[i] - if i > 0 { a[i] * dp[i - 1] } else { 0.0 }) / den;
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = dp[i] - if i + 1 < n { cp[i] * x[i + 1] } else { 0.0 };
    }
    Some(x)
}

/// Cyclic tridiagonal system: `a[0]` is the top-right corner and `c[n-1]` the bottom-left one
/// (Sherman-Morrison over the tridiagonal).
fn thomas_cyc(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let (beta, alpha) = (a[0], c[n - 1]);
    let gamma = if b[0] != 0.0 { -b[0] } else { 1.0 };
    let mut bb = b.to_vec();
    bb[0] -= gamma;
    bb[n - 1] -= alpha * beta / gamma;
    let (mut aa, mut cc) = (a.to_vec(), c.to_vec());
    aa[0] = 0.0;
    cc[n - 1] = 0.0;
    let x = thomas(&aa, &bb, &cc, d)?;
    let mut u = vec![0.0; n];
    u[0] = gamma;
    u[n - 1] = alpha;
    let z = thomas(&aa, &bb, &cc, &u)?;
    let den = 1.0 + z[0] + beta * z[n - 1] / gamma;
    if den.abs() < 1e-300 {
        return None;
    }
    let f = (x[0] + beta * x[n - 1] / gamma) / den;
    Some(x.iter().zip(&z).map(|(x, z)| x - f * z).collect())
}

/// Gaussian elimination with pivoting (the cycle's system, which wraps around at the ends).
fn gauss(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-300 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            if f != 0.0 {
                for q in c..n {
                    a[r][q] -= f * a[c][q];
                }
                b[r] -= f * b[c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|q| a[i][q] * x[q]).sum();
        x[i] = (b[i] - s) / a[i][i];
    }
    Some(x)
}

/// Smooth noise in [0, 1] (Lampião's own: does not reproduce the values of Blender's modifier): value noise
/// on a lattice (x, phase), quintic interpolation, `depth` extra octaves at half amplitude.
fn noise(x: f32, phase: f32, depth: u32) -> f32 {
    fn hash(i: i64, j: i64) -> f64 {
        let mut h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h ^= h >> 33;
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 33;
        h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        h ^= h >> 33;
        (h >> 11) as f64 / (1u64 << 53) as f64
    }
    fn vnoise(x: f64, y: f64) -> f64 {
        let (xi, yi) = (x.floor(), y.floor());
        let (fx, fy) = (x - xi, y - yi);
        let s = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        let (u, v) = (s(fx), s(fy));
        let (i, j) = (xi as i64, yi as i64);
        let a = hash(i, j) + (hash(i + 1, j) - hash(i, j)) * u;
        let b = hash(i, j + 1) + (hash(i + 1, j + 1) - hash(i, j + 1)) * u;
        a + (b - a) * v
    }
    let (mut sum, mut amp, mut tot, mut fr) = (0.0, 1.0, 0.0, 1.0);
    for o in 0..=depth {
        sum += amp * vnoise(x as f64 * fr, phase as f64 + o as f64 * 17.3);
        tot += amp;
        amp *= 0.5;
        fr *= 2.0;
    }
    (sum / tot) as f32
}

fn v3(v: &[f32]) -> [f32; 3] {
    [v[0], v[1], v[2]]
}

/// Evaluates the scene curves at each frame and writes the values into the frames (the curve wins over frames.jsonl).
pub fn apply(sc: &Scene, frames: &mut [Frame]) -> anyhow::Result<()> {
    apply_curves(sc, frames)?;
    apply_squash(sc, frames)
}

/// Writes each `squash` object's scale per frame from its motion (after the curves, so they drive it).
fn apply_squash(sc: &Scene, frames: &mut [Frame]) -> anyhow::Result<()> {
    for (i, o) in sc.objects.iter().enumerate() {
        let Some(q) = &o.squash else { continue };
        let ax = match q.axis.as_deref().unwrap_or("z") {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            a => bail!("object \"{}\": squash axis \"{a}\" (use x, y or z)", o.name),
        };
        let amount = q.amount.unwrap_or(0.04);
        let impact = q.impact.unwrap_or(0.06);
        let max = q.max.unwrap_or(1.6);
        ensure!(amount >= 0.0 && impact >= 0.0 && max >= 1.0 && max.is_finite(), "object \"{}\": squash amount/impact >= 0 and max >= 1", o.name);
        let key = i.to_string();
        let (mut loc, mut base) = (o.loc, o.scale);
        let mut prev: Option<([f32; 3], f32)> = None; // previous location and time
        let (mut v_prev, mut s_prev, mut imp) = (0.0f32, 1.0f32, 0.0f32);
        for fr in frames.iter_mut() {
            let t = fr.t.unwrap_or(fr.f as f32 / sc.fps);
            let d = fr.set.get(&key).or_else(|| fr.set.get(&o.name));
            if let Some(l) = d.and_then(|d| d.loc) {
                loc = l;
            }
            if let Some(sv) = d.and_then(|d| d.scale) {
                base = sv;
            }
            let v = match prev {
                Some((p, tp)) if t > tp => {
                    let dl = [loc[0] - p[0], loc[1] - p[1], loc[2] - p[2]];
                    (dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2]).sqrt() / (t - tp)
                }
                _ => 0.0,
            };
            // an impact squashes at once and recovers over a few frames
            imp = (imp * 0.45).max(impact * (v_prev - v).max(0.0));
            let target = (1.0 + amount * v - imp).clamp(1.0 / max, max);
            // stretch eases in; a squash lands on the frame of the impact
            let s = if target < s_prev && imp > 0.0 { target } else { s_prev + (target - s_prev) * 0.6 };
            let side = 1.0 / s.sqrt();
            let mut sc3 = [base[0] * side, base[1] * side, base[2] * side];
            sc3[ax] = base[ax] * s;
            let dd = if fr.set.contains_key(&o.name) && !fr.set.contains_key(&key) { o.name.clone() } else { key.clone() };
            fr.set.entry(dd).or_default().scale = Some(sc3);
            prev = Some((loc, t));
            v_prev = v;
            s_prev = s;
        }
    }
    Ok(())
}

fn apply_curves(sc: &Scene, frames: &mut [Frame]) -> anyhow::Result<()> {
    if sc.anim.is_empty() {
        return Ok(());
    }
    let curves = build(sc)?;
    let has_cam = curves.iter().any(|c| matches!(c.target, Target::Cam(_)));
    let mut cam: Option<Cam> = None; // camera that persists between frames (as in World)
    let mut cur_trim: Vec<[f32; 2]> = sc
        .objects
        .iter()
        .map(|o| match &o.kind {
            crate::scene::Kind::Curve { trim, .. } => *trim,
            _ => [0.0, 1.0],
        })
        .collect();
    for fr in frames.iter_mut() {
        for (k, d) in &fr.set {
            if let (Ok(i), Some(tr)) = (k.parse::<usize>(), d.trim) {
                if i < cur_trim.len() {
                    cur_trim[i] = tr;
                }
            }
        }
        let t = fr.t.unwrap_or(fr.f as f32 / sc.fps);
        let x = t * sc.fps;
        if let Some(c) = &fr.cam {
            cam = Some(c.clone());
        }
        if has_cam {
            let mut c = cam.clone().unwrap_or(Cam { pos: [0.0, -5.0, 1.6], target: [0.0; 3], lens: 50.0, clip: [0.02, 400.0], fstop: None, focus: None, projection: crate::scene::Proj::Persp, fov: None });
            for cv in curves.iter() {
                if let Target::Cam(f) = cv.target {
                    let v = cv.eval(x);
                    match f {
                        CamField::Pos => c.pos = v3(&v),
                        CamField::Target => c.target = v3(&v),
                        CamField::Lens => c.lens = v[0],
                        CamField::Fstop => c.fstop = Some(v[0]),
                        CamField::Focus => c.focus = Some(v[0]),
                    }
                }
            }
            cam = Some(c.clone());
            fr.cam = Some(c);
        }
        for cv in &curves {
            let v = cv.eval(x);
            match &cv.target {
                Target::Cam(_) => {}
                Target::Obj(i, f) => {
                    let d: &mut Delta = fr.set.entry(i.to_string()).or_default();
                    match f {
                        ObjField::Loc => d.loc = Some(v3(&v)),
                        ObjField::Rot => d.rot = Some(v3(&v)),
                        ObjField::Scale => d.scale = Some(v3(&v)),
                        ObjField::Energy => d.energy = Some(v[0]),
                        ObjField::EmitK => d.emit_k = Some(v[0]),
                        ObjField::AnimT => d.anim_t = Some(v[0]),
                        ObjField::Hide => d.hide = Some(v[0] >= 0.5),
                        ObjField::PathOffset => d.path_offset = Some(v[0]),
                        ObjField::Trim => {
                            cur_trim[*i] = [v[0], v[1]];
                            d.trim = Some(cur_trim[*i]);
                        }
                        ObjField::TrimStart => {
                            cur_trim[*i][0] = v[0];
                            d.trim = Some(cur_trim[*i]);
                        }
                        ObjField::TrimEnd => {
                            cur_trim[*i][1] = v[0];
                            d.trim = Some(cur_trim[*i]);
                        }
                        ObjField::Variation(names) => {
                            let idx = v[0].round() as isize;
                            if idx < 0 {
                                d.variation = Some(String::new());
                            } else if let Some(vn) = names.get(idx as usize) {
                                d.variation = Some(vn.clone());
                            }
                        }
                        ObjField::Morph(k) => {
                            d.morph.get_or_insert_with(Default::default).insert(k.clone(), v[0]);
                        }
                        ObjField::BoneRot(b) | ObjField::BoneLoc(b) => {
                            let p = d.bones.get_or_insert_with(Default::default).entry(b.clone()).or_insert(BonePose { rot: [0.0; 3], loc: [0.0; 3], scale: None });
                            if matches!(f, ObjField::BoneRot(_)) { p.rot = v3(&v) } else { p.loc = v3(&v) }
                        }
                    }
                }
                Target::Mat(n, f) => {
                    let d: &mut MatDelta = fr.mat.entry(n.clone()).or_default();
                    match f {
                        MatField::Base => d.base = Some(v3(&v)),
                        MatField::Rough => d.rough = Some(v[0]),
                        MatField::Alpha => d.alpha = Some(v[0]),
                        MatField::EmitK => d.emit_k = Some(v[0]),
                    }
                }
                Target::Node(m, n, i, d) => {
                    let val = if *d == 1 { crate::scene::NVal::N(v[0]) } else { crate::scene::NVal::V(v3(&v)) };
                    fr.mat.entry(m.clone()).or_default().nodes.entry(n.clone()).or_default().insert(i.clone(), val);
                }
                Target::Env(f) => {
                    let e = fr.env.get_or_insert_with(Default::default);
                    match f {
                        EnvField::World => e.world = Some(v[0]),
                        EnvField::Exposure => e.exposure = Some(v[0]),
                        EnvField::Dawn => e.dawn = Some(v[0]),
                        EnvField::EnvRot => e.env_rot = Some(v[0]),
                        EnvField::CamColor => e.cam_color = Some(v3(&v)),
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(anim: &str) -> Scene {
        serde_json::from_str(&format!(
            r#"{{"width": 8, "height": 8, "fps": 24, "materials": {{"m": {{}}}},
               "objects": [{{"name": "a.b", "kind": "empty"}}, {{"name": "c", "kind": "empty"}}], "anim": {anim}}}"#
        ))
        .unwrap()
    }
    fn curve(anim: &str) -> Curve {
        let sc = scene(&format!("[{anim}]"));
        Curve::parse(&sc, &sc.anim[0]).unwrap()
    }
    fn err(anim: &str) -> String {
        let sc = scene(&format!("[{anim}]"));
        format!("{:#}", Curve::parse(&sc, &sc.anim[0]).unwrap_err())
    }


    /// Builds the curve of a case from the Blender fixtures (tools/gen_blender_curves.py).
    fn case(c: &Value) -> Curve {
        let keys: Vec<Value> = c["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| {
                let ip = k["interp"].as_str().unwrap();
                let ip = match (ip, k["easing"].as_str().unwrap()) {
                    ("bezier" | "linear" | "constant", _) => ip.to_string(),
                    (e, "ease_in") => format!("{e}_in"),
                    (e, "ease_out") => format!("{e}_out"),
                    (e, "ease_in_out") => format!("{e}_in_out"),
                    (e, _) => e.to_string(),
                };
                let mut o = serde_json::json!({"f": k["co"][0], "v": k["co"][1], "interp": ip,
                    "handles": [k["left_type"], k["right_type"]], "back": k["back"], "amplitude": k["amplitude"], "period": k["period"]});
                if matches!(k["left_type"].as_str(), Some("free" | "aligned")) {
                    o["left"] = k["left"].clone();
                }
                if matches!(k["right_type"].as_str(), Some("free" | "aligned")) {
                    o["right"] = k["right"].clone();
                }
                o
            })
            .collect();
        let mods: Vec<Value> = c["mods"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| {
                let mode = |v: &Value| match v.as_str().unwrap() {
                    "repeat_offset" => "repeat_offset",
                    "mirror" => "mirror",
                    "none" => "none",
                    _ => "repeat",
                };
                serde_json::json!({"type": "cycles", "before": mode(&m["before"]), "after": mode(&m["after"]),
                    "count_before": m["cycles_before"], "count_after": m["cycles_after"]})
            })
            .collect();
        let spec = serde_json::json!({"path": "camera.lens", "keys": keys, "smoothing": c["smoothing"],
            "extrap": c["extrap"], "mods": mods});
        let sc = scene(&format!("[{spec}]"));
        Curve::parse(&sc, &sc.anim[0]).unwrap()
    }

    #[test]
    fn same_as_blender() {
        let d: Value = serde_json::from_str(include_str!("../tests/curves/blender.json")).unwrap();
        let mut failures = Vec::new();
        let (mut eh, mut ev) = (0.0f32, 0.0f32);
        for c in d["cases"].as_array().unwrap() {
            let name = c["name"].as_str().unwrap();
            let cv = case(c);
            let mut worst = (0.0f32, String::new());
            for (i, k) in c["keys"].as_array().unwrap().iter().enumerate() {
                let b = &cv.ch[0][i];
                for (h, j) in [(b.l, &k["left"]), (b.r, &k["right"])] {
                    for q in 0..2 {
                        let e = (h[q] - j[q].as_f64().unwrap() as f32).abs();
                        if e > worst.0 {
                            worst = (e, format!("handle of key {i}: {h:?} x {j}"));
                        }
                    }
                }
            }
            eh = eh.max(worst.0);
            if worst.0 > 1e-4 {
                failures.push(format!("{name}: {}", worst.1));
                continue;
            }
            for (t, v) in c["t"].as_array().unwrap().iter().zip(c["v"].as_array().unwrap()) {
                let (t, v) = (t.as_f64().unwrap() as f32, v.as_f64().unwrap() as f32);
                let e = (cv.eval(t)[0] - v).abs() / v.abs().max(1.0);
                ev = ev.max(e);
                if e > 1e-4 {
                    failures.push(format!("{name}: at {t} got {} and Blender {v}", cv.eval(t)[0]));
                    break;
                }
            }
        }
        eprintln!("largest error: handles {eh}, values {ev}");
        assert!(failures.is_empty(), "{} differing cases:\n{}", failures.len(), failures.join("\n"));
    }


    #[test]
    fn keys_object_handles_and_modifiers() {
        // explicit free handles on a vector: each component has its own
        let c = curve(
            r#"{"path": "objects.c.loc", "keys": [{"f": 0, "v": [0, 0, 0], "handles": "free", "right": [3, [3, -3, 0]]},
                {"f": 10, "v": [10, 0, 0], "handles": ["free", "auto_clamped"], "left": [7, [7, 3, 0]]}]}"#,
        );
        assert_eq!(c.ch[0][0].r, [3.0, 3.0]);
        assert_eq!(c.ch[1][0].r, [3.0, -3.0]);
        assert_eq!(c.ch[1][1].l, [7.0, 3.0]);
        let v = c.eval(5.0);
        assert!((v[0] - 5.0).abs() < 1e-4 && v[1].abs() < 1e-4, "{v:?}");
        assert!(c.eval(2.0)[1] < 0.0 && c.eval(8.0)[1] > 0.0);
        // easing with parameters in the key
        let c = curve(r#"{"path": "camera.lens", "keys": [{"f": 0, "v": 0, "interp": "back_in", "back": 0}, [10, 1]]}"#);
        assert!((c.eval(5.0)[0] - 0.125).abs() < 1e-5);
        // extrap "cycle" is the default cycles modifier
        let a = curve(r#"{"path": "camera.lens", "keys": [[0, 0], [5, 2], [10, 1]], "extrap": "cycle"}"#);
        let b = curve(r#"{"path": "camera.lens", "keys": [[0, 0], [5, 2], [10, 1]], "mods": [{"type": "cycles"}]}"#);
        for i in -40..40 {
            assert_eq!(a.eval(i as f32 * 0.7), b.eval(i as f32 * 0.7));
        }
        assert!((a.eval(15.0)[0] - 2.0).abs() < 1e-5);
        // noise: deterministic, smooth and around the value (replace adds (r - 0.5) × strength)
        let c = curve(r#"{"path": "camera.lens", "keys": [[0, 5]], "mods": [{"type": "noise", "scale": 4, "strength": 2, "depth": 2}]}"#);
        let vs: Vec<f32> = (0..400).map(|i| c.eval(i as f32 * 0.25)[0]).collect();
        assert_eq!(vs, (0..400).map(|i| c.eval(i as f32 * 0.25)[0]).collect::<Vec<_>>());
        assert!(vs.iter().all(|v| (v - 5.0).abs() <= 1.0 + 1e-5));
        assert!(vs.windows(2).all(|w| (w[1] - w[0]).abs() < 0.3));
        let (lo, hi) = vs.iter().fold((f32::MAX, f32::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
        assert!(hi - lo > 0.5, "{lo} {hi}");
        let d = curve(r#"{"path": "camera.lens", "keys": [[0, 5]], "mods": [{"type": "noise", "scale": 4, "strength": 2, "depth": 2, "phase": 7}]}"#);
        assert_ne!(c.eval(3.3), d.eval(3.3));
        // errors
        assert!(err(r#"{"path": "camera.lens", "keys": [{"f": 0, "v": 1, "cor": 2}]}"#).contains("cor"));
        assert!(err(r#"{"path": "camera.lens", "keys": [{"f": 0, "v": 1, "left": [-1, 1]}]}"#).contains("free or aligned"));
        assert!(err(r#"{"path": "camera.lens", "keys": [{"f": 0, "v": 1, "handles": "free", "right": [-1, 1]}]}"#).contains("after"));
        assert!(err(r#"{"path": "camera.lens", "keys": [{"f": 0, "v": 1, "handles": "torta"}]}"#).contains("torta"));
        assert!(err(r#"{"path": "camera.lens", "keys": [[0, 1]], "mods": [{"type": "noise", "blend": "xor"}]}"#).contains("xor"));
        assert!(err(r#"{"path": "camera.lens", "keys": [[0, 1]], "mods": [{"type": "cycles", "after": "pingue"}]}"#).contains("pingue"));
        assert!(err(r#"{"path": "camera.lens", "keys": [[0, 1]], "smoothing": "seda"}"#).contains("seda"));
        assert!(err(r#"{"path": "camera.lens", "keys": [[0, 1]], "extrap": "cycle", "mods": [{"type": "cycles"}]}"#).contains("1st modifier"));
        assert!(err(r#"{"path": "camera.lens", "keys": [[0, 1]], "mods": [{"type": "noise"}, {"type": "cycles"}]}"#).contains("1st modifier"));
        assert!(err(r#"{"path": "camera.lens", "keys": [{"f": 0, "v": 1, "handles": "free"}], "smoothing": "legacy"}"#).contains("legacy"));
    }

    #[test]
    #[ignore]
    fn tempo_de_carga() {
        // 5000 noisy keys on a vector, open and cyclic
        let keys: Vec<String> = (0..5000).map(|i| format!("[{i}, [{}, {}, 0]]", ((i * 7919) % 97) as f32 * 0.1, (i as f32 * 0.37).sin())).collect();
        let mono: Vec<String> = (0..5000).map(|i| format!("[{i}, [{}, 0, 0]]", i as f32 + (i as f32 * 0.37).sin() * 0.3 + ((i * 7919) % 13) as f32 * 0.02)).collect();
        for extra in ["", r#", "extrap": "cycle""#, r#", "smoothing": "none""#] {
            let t0 = std::time::Instant::now();
            let c = curve(&format!(r#"{{"path": "objects.c.loc", "keys": [{}]{extra}}}"#, mono.join(",")));
            eprintln!("monotone{extra}: {:?}", t0.elapsed());
            assert!(c.eval(123.5)[0].is_finite());
        }
        for extra in ["", r#", "extrap": "cycle""#, r#", "smoothing": "none""#] {
            let t0 = std::time::Instant::now();
            let c = curve(&format!(r#"{{"path": "objects.c.loc", "keys": [{}]{extra}}}"#, keys.join(",")));
            eprintln!("{extra}: {:?}", t0.elapsed());
            assert!(c.eval(123.5)[0].is_finite());
        }
    }

    #[test]
    fn linear_constant_and_extrapolation() {
        let c = curve(r#"{"path": "objects.c.energy", "keys": [[1, 0], [11, 10]], "interp": "linear"}"#);
        assert_eq!(c.eval(6.0), vec![5.0]);
        assert_eq!(c.eval(0.0), vec![0.0]);
        assert_eq!(c.eval(20.0), vec![10.0]);
        let c = curve(r#"{"path": "objects.c.energy", "keys": [[1, 0], [11, 10]], "interp": "linear", "extrap": "linear"}"#);
        assert_eq!(c.eval(21.0), vec![20.0]);
        assert_eq!(c.eval(-1.0), vec![-2.0]);
        let c = curve(r#"{"path": "objects.c.energy", "keys": [[0, 0], [10, 10]], "interp": "linear", "extrap": "cycle"}"#);
        assert!((c.eval(13.0)[0] - 3.0).abs() < 1e-5);
        let c = curve(r#"{"path": "objects.c.energy", "keys": [[0, 1, "constant"], [10, 5]]}"#);
        assert_eq!(c.eval(9.9), vec![1.0]);
        assert_eq!(c.eval(10.0), vec![5.0]);
    }

    #[test]
    fn smooth_bezier_without_overshoot() {
        let c = curve(r#"{"path": "objects.c.loc", "keys": [[0, [0, 0, 0]], [10, [10, 5, 0]], [20, [10, 0, 0]]]}"#);
        // at the ends the slope is 0 (slow in and out) and the y peak does not exceed 5 (clamped)
        assert!(c.eval(1.0)[0] < 1.0);
        for k in 0..=200 {
            let v = c.eval(k as f32 * 0.1);
            assert!(v[0] <= 10.0 + 1e-4 && v[1] <= 5.0 + 1e-4, "{k}: {v:?}");
        }
        assert_eq!(c.eval(10.0), vec![10.0, 5.0, 0.0]);
        assert!((c.eval(5.0)[0] - 5.0).abs() < 1.5);
    }

    #[test]
    fn easings_go_from_0_to_1() {
        for (_, e) in EASES {
            for d in [Dir::In, Dir::Out, Dir::InOut] {
                assert!(ease_legacy(*e, d, 0.0).abs() < 1e-4, "{e:?} {d:?} at 0");
                assert!((ease_legacy(*e, d, 1.0) - 1.0).abs() < 1e-4, "{e:?} {d:?} at 1");
                let k = Bez { x: 0.0, y: 0.0, l: [0.0; 2], r: [0.0; 2], lt: HType::Free, rt: HType::Free, ip: Interp::Linear, back: 1.70158, amp: 0.8, per: 4.1, bounce: 0.3, steps: 4, ramp: 0.14 };
                assert!(ease_bl(*e, d, 0.0, 2.0, 3.0, 10.0, &k) - 2.0 < 1e-6 && (ease_bl(*e, d, 10.0, 2.0, 3.0, 10.0, &k) - 5.0).abs() < 1e-6, "{e:?} {d:?}");
            }
        }
        let c = curve(r#"{"path": "camera.lens", "keys": [[0, 20], [10, 60]], "interp": "quad_in"}"#);
        assert!((c.eval(5.0)[0] - 30.0).abs() < 1e-4);
        assert_eq!(parse_interp("bounce", false).unwrap(), Interp::Ease(Ease::Bounce, Dir::Out));
        assert_eq!(parse_interp("sine", false).unwrap(), Interp::Ease(Ease::Sine, Dir::In));
        assert_eq!(parse_interp("sine", true).unwrap(), Interp::Ease(Ease::Sine, Dir::InOut));
    }

    #[test]
    fn targets_and_errors() {
        assert_eq!(curve(r#"{"path": "objects.a.b.loc", "keys": [[0, [1, 2, 3]]]}"#).target, Target::Obj(0, ObjField::Loc));
        assert_eq!(curve(r#"{"path": "objects.1.rot", "keys": [[0, [1, 2, 3]]]}"#).target, Target::Obj(1, ObjField::Rot));
        assert_eq!(curve(r#"{"path": "objects.c.bones.mão.L.rot", "keys": [[0, [0, 0, 1]]]}"#).target, Target::Obj(1, ObjField::BoneRot("mão.L".into()))); // pt-ok: non-ASCII bone name
        assert!(err(r#"{"path": "objects.zz.loc", "keys": [[0, [1, 2, 3]]]}"#).contains("not found"));
        assert!(err(r#"{"path": "objects.c.cor", "keys": [[0, 1]]}"#).contains("invalid"));
        assert!(err(r#"{"path": "materials.x.rough", "keys": [[0, 1]]}"#).contains("\"x\""));
        assert!(err(r#"{"path": "objects.c.loc", "keys": [[0, 1]]}"#).contains("[x, y, z]"));
        assert!(err(r#"{"path": "objects.c.energy", "keys": [[0, 1], [0, 2]]}"#).contains("two keys"));
        assert!(err(r#"{"path": "objects.c.energy", "keys": [[0, 1, "zigzag"]]}"#).contains("zigzag"));
    }

    #[test]
    fn applies_to_frames_and_wins_over_jsonl() {
        let sc = scene(
            r#"[{"path": "objects.c.loc", "keys": [[0, [0, 0, 0]], [24, [24, 0, 0]]], "interp": "linear"},
                {"path": "camera.lens", "keys": [[0, 20], [24, 44]], "interp": "linear"},
                {"path": "materials.m.rough", "keys": [[0, 0], [24, 1]], "interp": "linear"}]"#,
        );
        let mut fr: Vec<Frame> = ["{\"f\": 12, \"cam\": {\"pos\": [1, 2, 3], \"target\": [0, 0, 0]}, \"set\": {\"1\": {\"loc\": [9, 9, 9], \"hide\": true}}}", "{\"f\": 24}"]
            .iter()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        apply(&sc, &mut fr).unwrap();
        assert_eq!(fr[0].set["1"].loc, Some([12.0, 0.0, 0.0]));
        assert_eq!(fr[0].set["1"].hide, Some(true));
        let c = fr[0].cam.as_ref().unwrap();
        assert_eq!((c.pos, c.lens), ([1.0, 2.0, 3.0], 32.0));
        // the previous frame's camera persists; the curve only changes the lens
        let c = fr[1].cam.as_ref().unwrap();
        assert_eq!((c.pos, c.lens), ([1.0, 2.0, 3.0], 44.0));
        assert_eq!(fr[1].mat["m"].rough, Some(1.0));
    }

    #[test]
    fn spring_lands_on_keys_and_bounce_overshoots() {
        let c = curve(r#"{"path": "objects.c.energy", "keys": [{"f": 0, "v": 0, "interp": "spring", "bounce": 0.5}, [24, 10]]}"#);
        assert_eq!(c.eval(0.0)[0], 0.0);
        assert!((c.eval(24.0)[0] - 10.0).abs() < 1e-5);
        let peak = (0..=240).map(|i| c.eval(i as f32 * 0.1)[0]).fold(f32::MIN, f32::max);
        assert!(peak > 10.5, "springy: overshoots ({peak})");
        let c = curve(r#"{"path": "objects.c.energy", "keys": [{"f": 0, "v": 0, "interp": "spring", "bounce": 0}, [24, 10]]}"#);
        let vals: Vec<f32> = (0..=240).map(|i| c.eval(i as f32 * 0.1)[0]).collect();
        assert!(vals.iter().all(|v| *v <= 10.0 + 1e-4), "critically damped: no overshoot");
        assert!(vals.windows(2).all(|w| w[1] >= w[0] - 1e-5), "critically damped: monotone");
        assert!(err(r#"{"path": "objects.c.energy", "keys": [{"f": 0, "v": 0, "interp": "spring", "bounce": 2}, [24, 10]]}"#).contains("bounce"));
    }

    #[test]
    fn steps_and_hold_make_stepped_motion() {
        let c = curve(r#"{"path": "objects.c.energy", "keys": [{"f": 0, "v": 0, "interp": "steps", "steps": 4}, [8, 8]]}"#);
        let v: Vec<f32> = (0..=8).map(|f| c.eval(f as f32)[0]).collect();
        assert_eq!(v, vec![0.0, 0.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 8.0]);
        // on twos: every other frame repeats the one before
        let c = curve(r#"{"path": "objects.c.energy", "keys": [[1, 0], [9, 8]], "interp": "linear", "hold": 2}"#);
        let v: Vec<f32> = (1..=9).map(|f| c.eval(f as f32)[0]).collect();
        assert_eq!(v, vec![0.0, 0.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 8.0]);
    }

    #[test]
    fn stagger_offsets_each_target() {
        let sc: Scene = serde_json::from_str(
            r#"{"width": 8, "height": 8, "fps": 24,
               "objects": [{"name": "a", "kind": "empty"}, {"name": "b", "kind": "empty"}, {"name": "c", "kind": "empty"}],
               "anim": [{"path": "objects.*.energy", "targets": ["a", "b", "c"], "stagger": 3,
                         "keys": [[1, 0], [11, 10]], "interp": "linear"}]}"#,
        )
        .unwrap();
        let cs = build(&sc).unwrap();
        assert_eq!(cs.len(), 3);
        assert_eq!([cs[0].eval(6.0)[0], cs[1].eval(6.0)[0], cs[2].eval(6.0)[0]], [5.0, 2.0, 0.0]);
        let mut sc2 = sc.clone();
        sc2.anim[0].stagger_from = Some("last".into());
        let cs = build(&sc2).unwrap();
        assert_eq!([cs[0].eval(7.0)[0], cs[2].eval(7.0)[0]], [0.0, 6.0]);
        sc2.anim[0].stagger_from = Some("center".into());
        let cs = build(&sc2).unwrap();
        assert_eq!([cs[0].eval(7.0)[0], cs[1].eval(7.0)[0], cs[2].eval(7.0)[0]], [3.0, 6.0, 3.0]);
        sc2.anim[0].stagger_from = Some("random".into());
        let a: Vec<f32> = build(&sc2).unwrap().iter().map(|c| c.eval(7.0)[0]).collect();
        let b: Vec<f32> = build(&sc2).unwrap().iter().map(|c| c.eval(7.0)[0]).collect();
        assert_eq!(a, b, "random order is seeded");
        let mut sorted = a.clone();
        sorted.sort_by(f32::total_cmp);
        assert_eq!(sorted, vec![0.0, 3.0, 6.0]);
        sc2.anim[0].targets.clear();
        assert!(format!("{:#}", build(&sc2).unwrap_err()).contains("targets"));
    }

    #[test]
    fn markers_name_key_frames() {
        let sc: Scene = serde_json::from_str(
            r#"{"width": 8, "height": 8, "fps": 24, "markers": {"hit": 1.0, "w2_hello": 0.5},
               "objects": [{"name": "c", "kind": "empty"}],
               "anim": [{"path": "objects.c.energy", "keys": [["@w2_hello", 0], ["@hit-2", 5], ["@hit+4.5", 9]], "interp": "linear"}]}"#,
        )
        .unwrap();
        let cs = build(&sc).unwrap();
        // video second s is frame 1 + s * fps
        assert_eq!(cs[0].eval(13.0)[0], 0.0);
        assert_eq!(cs[0].eval(23.0)[0], 5.0);
        assert_eq!(cs[0].eval(29.5)[0], 9.0);
        let mut bad = sc.clone();
        bad.anim[0].keys[0] = serde_json::json!(["@hti", 0]);
        let e = format!("{:#}", build(&bad).unwrap_err());
        assert!(e.contains("unknown marker") && e.contains("@hit"), "{e}");
    }

    #[test]
    fn squash_stretches_with_speed_and_squashes_on_impact() {
        let sc: Scene = serde_json::from_str(
            r#"{"width": 8, "height": 8, "fps": 24, "objects": [{"name": "ball", "kind": "empty", "squash": {"axis": "z", "amount": 0.1, "impact": 0.2}}],
               "anim": [{"path": "objects.ball.loc", "keys": [[1, [0, 0, 2]], [9, [0, 0, 0]], [20, [0, 0, 0]]], "interp": "quad_in"}]}"#,
        )
        .unwrap();
        let mut fr: Vec<Frame> = (1..=20).map(|f| serde_json::from_str(&format!(r#"{{"f": {f}}}"#)).unwrap()).collect();
        apply(&sc, &mut fr).unwrap();
        let s = |f: usize| fr[f - 1].set["0"].scale.unwrap();
        assert!(s(8)[2] > 1.1, "falling fast: stretched {:?}", s(8));
        assert!(s(10)[2] < 1.0, "just landed: squashed {:?}", s(10));
        let v = s(10);
        assert!((v[0] * v[1] * v[2] - 1.0).abs() < 1e-4, "volume kept");
        assert!((s(20)[2] - 1.0).abs() < 0.01, "settles back {:?}", s(20));
    }

    #[test]
    fn relative_timeline_spatial_grid_stagger_ramp_trim_and_variation_curves() {
        // 1. Relative timeline expressions across anim curves and within keys
        let sc = scene(
            r#"[
                {"path": "objects.c.energy", "keys": [[10, 0], ["+=12", 10]], "interp": "linear"},
                {"path": "objects.a.b.energy", "keys": [["<+4", 0], ["+=6", 6]], "interp": "linear"},
                {"path": "camera.lens", "keys": [[">-2", 24], ["+=10", 50]], "interp": "ramp"}
            ]"#,
        );
        let cs = build(&sc).unwrap();
        assert_eq!(cs[0].span(), (10.0, 22.0));
        assert_eq!(cs[1].span(), (14.0, 20.0)); // <+4 from 10 = 14, +=6 = 20
        assert_eq!(cs[2].span(), (18.0, 28.0)); // >-2 from 20 = 18, +=10 = 28
        // Ramp midpoint is exact 0.5, cruise velocity is constant in middle
        assert!((cs[2].eval(23.0)[0] - 37.0).abs() < 1e-4);

        // 2. Spatial stagger with "start"/"end" aliases and 2D stagger_grid
        let r_start = stagger_ranks_grid(4, Some("start"), 0, None).unwrap();
        let r_end = stagger_ranks_grid(4, Some("end"), 0, None).unwrap();
        assert_eq!(r_start, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(r_end, vec![3.0, 2.0, 1.0, 0.0]);
        let r_grid = stagger_ranks_grid(9, Some("center"), 0, Some([3, 3])).unwrap();
        // Center cell (index 4) starts first (0.0); axial neighbors (1,3,5,7) next (1.0); corners (0,2,6,8) last (sqrt(2))
        assert!(r_grid[4].abs() < 1e-5);
        assert!((r_grid[1] - 1.0).abs() < 1e-5 && (r_grid[3] - 1.0).abs() < 1e-5);
        assert!((r_grid[0] - 2.0f32.sqrt()).abs() < 1e-4 && (r_grid[8] - 2.0f32.sqrt()).abs() < 1e-4);

        // 3. Curve trim / trim_start / trim_end and named variation curves
        let sc_v: Scene = serde_json::from_str(
            r#"{
                "width": 8, "height": 8, "fps": 24,
                "objects": [
                    {"name": "stroke", "kind": "curve", "points": [[0,0,0], [1,0,0]], "radius": 0.02},
                    {"name": "hero", "kind": "empty", "variations": {"angry": {"scale": [1.2, 1.2, 1.2]}, "happy": {"scale": [1, 1, 1]}}}
                ],
                "anim": [
                    {"path": "objects.stroke.trim_start", "keys": [[1, 0.0], [11, 0.5]], "interp": "linear"},
                    {"path": "objects.stroke.trim_end", "keys": [[1, 0.2], [11, 1.0]], "interp": "linear"},
                    {"path": "objects.hero.variation", "keys": [[1, "happy"], [6, "angry"]]}
                ]
            }"#,
        )
        .unwrap();
        let mut fr: Vec<Frame> = [1, 6, 11].iter().map(|f| serde_json::from_str(&format!(r#"{{"f": {f}}}"#)).unwrap()).collect();
        apply(&sc_v, &mut fr).unwrap();
        assert_eq!(fr[0].set["0"].trim, Some([0.0, 0.2]));
        assert_eq!(fr[1].set["0"].trim, Some([0.25, 0.6]));
        assert_eq!(fr[2].set["0"].trim, Some([0.5, 1.0]));
        assert_eq!(fr[0].set["1"].variation.as_deref(), Some("happy"));
        assert_eq!(fr[1].set["1"].variation.as_deref(), Some("angry"));
    }
}
