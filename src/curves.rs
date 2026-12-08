//! Curvas de animação (F-Curves): `"anim"` no scene.json liga um valor (posição de objeto, material, câmera, mundo,
//! osso, shape key) a uma lista de chaves no tempo. Antes do render, cada curva é avaliada no tempo de cada quadro e o
//! valor é escrito no quadro, como se estivesse no frames.jsonl — então tudo o que já existe por quadro (objetos que
//! mexem, borrão de movimento, física) vale igual. Para o mesmo campo, a curva vence o frames.jsonl.
//!
//! Chave: `[quadro, valor]`, `[quadro, valor, "interp"]` ou `{"f", "v", "interp", "handles", "left", "right", …}`;
//! a interpolação da chave vale até a próxima. Alças, easings, extrapolação e o modificador cycles seguem o Blender
//! (conferidos contra amostras dele em tests/curves/blender.json).
//! O tempo das chaves é em quadros (como no Blender) e a curva é lida em `t × fps` (t = `t` do quadro ou f/fps).

use crate::scene::{BonePose, Cam, Delta, Frame, MatDelta, Scene};
use anyhow::{anyhow, bail, ensure, Context};
use serde::Deserialize;
use serde_json::Value;
use std::f32::consts::PI;

/// Uma curva como vem do JSON.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct CurveSpec {
    /// alvo: "objects.<nome>.loc", "materials.<nome>.rough", "camera.lens", "env.exposure"…
    pub path: String,
    /// [[quadro, valor], [quadro, valor, "interp"], {"f": quadro, "v": valor, …}, …]
    pub keys: Vec<Value>,
    /// interpolação padrão das chaves sem a sua (padrão "bezier")
    #[serde(default)]
    pub interp: Option<String>,
    /// antes da 1ª e depois da última chave: "constant" (padrão), "linear" ou "cycle" (= modificador cycles)
    #[serde(default)]
    pub extrap: Option<String>,
    /// alças automáticas: "cont_accel" (padrão do Blender), "none" (Blender sem suavização) ou "legacy" (lampião antigo)
    #[serde(default)]
    pub smoothing: Option<String>,
    /// tipo de alça das chaves sem o seu: "auto_clamped" (padrão), "auto", "vector", "aligned" ou "free"
    #[serde(default)]
    pub handles: Option<String>,
    /// modificadores, em ordem: cycles e noise
    #[serde(default)]
    pub mods: Vec<ModSpec>,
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

/// Modificador de curva, como no Blender.
#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub enum ModSpec {
    /// repete a faixa das chaves: modos "none", "repeat", "repeat_offset", "mirror"; contagem 0 = sem fim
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
    /// ruído somado ao valor (função de ruído própria: não reproduz os valores do Blender)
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

/// Chave na forma de objeto (alças explícitas, parâmetros de easing).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KeySpec {
    f: Value,
    v: Value,
    #[serde(default)]
    interp: Option<String>,
    /// "auto_clamped", "auto", "vector", "aligned", "free" ou [esquerda, direita]
    #[serde(default)]
    handles: Option<Value>,
    /// alça [quadro, valor] (valor com 3 números nos vetores)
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
        anyhow!("interpolação \"{s}\" (use constant, linear, bezier ou <easing>[_in|_out|_in_out] com easing em {:?})", EASES.iter().map(|e| e.0).collect::<Vec<_>>())
    })?;
    // sem sufixo: "Automatic Easing" do Blender (saída para back/bounce/elastic, entrada nos outros);
    // o lampião antigo usava entrada e saída nos outros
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
        _ => bail!("alça \"{s}\" (use auto_clamped, auto, vector, aligned ou free)"),
    })
}

fn parse_cyc(s: &str) -> anyhow::Result<Cyc> {
    Ok(match s {
        "none" => Cyc::None,
        "repeat" => Cyc::Repeat,
        "repeat_offset" => Cyc::Offset,
        "mirror" => Cyc::Mirror,
        _ => bail!("modo de cycles \"{s}\" (use none, repeat, repeat_offset ou mirror)"),
    })
}

// ---- easings (equações de Robert Penner, com os parâmetros e ajustes do Blender) ----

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

/// Entrada normalizada (0 → 0, 1 → 1) das curvas simples; `s` é o "back".
fn ease_in(e: Ease, t: f64, s: f64) -> f64 {
    let pi = std::f64::consts::PI;
    match e {
        Ease::Sine => 1.0 - (t * pi * 0.5).cos(),
        Ease::Quad => t * t,
        Ease::Cubic => t * t * t,
        Ease::Quart => t.powi(4),
        Ease::Quint => t.powi(5),
        // normalizada para chegar em 0 e 1 sem salto, como no Blender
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

/// Fator do elástico quando a amplitude é menor que a variação: a oscilação encolhe para amplitude/|variação| e,
/// no último quarto de período antes do fim, volta aos poucos ao tamanho cheio.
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

/// Elástico de entrada (Penner), tempo `t` em quadros dentro de `dur`; `a` amplitude, `p` período em quadros.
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

/// Easing do Blender entre `b` e `b + c`, tempo `t` em quadros num trecho de `dur` quadros.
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

/// Easing do lampião antigo (smoothing "legacy"): Penner normalizado, sem parâmetros.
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

/// Uma chave de um canal (uma componente do valor), com as alças já calculadas.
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
}

/// Curva já validada: um canal de chaves por componente do valor.
#[derive(Debug, Clone)]
pub struct Curve {
    target: Target,
    ch: Vec<Vec<Bez>>,
    extrap: Extrap,
    mods: Vec<Mod>,
    legacy: bool,
}

#[derive(Debug, Clone, PartialEq)]
enum Target {
    Obj(usize, ObjField),
    Mat(String, MatField),
    /// entrada de nó do grafo: material, nó, entrada, nº de componentes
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
        Target::Mat(_, MatField::Base) => 3,
        Target::Cam(CamField::Pos | CamField::Target) => 3,
        Target::Env(EnvField::CamColor) => 3,
        Target::Node(.., d) => *d,
        _ => 1,
    }
}

const PATHS_HELP: &str = "objects.<nome>.{loc,rot,scale,energy,emit_k,anim_t,hide,path_offset,morph.<chave>,bones.<osso>.rot,bones.<osso>.loc}, \
materials.<nome>.{base,rough,alpha,emit_k,nodes.<nó>.<entrada>}, camera.{pos,target,lens,fstop,focus}, env.{world,exposure,dawn,env_rot,cam_color}";

fn parse_target(sc: &Scene, path: &str) -> anyhow::Result<Target> {
    let bad = || anyhow!("alvo \"{path}\" inválido (use {PATHS_HELP})");
    let (head, rest) = path.split_once('.').ok_or_else(bad)?;
    match head {
        "objects" => {
            // o nome do objeto pode ter pontos: o campo é o que vem depois do último nome conhecido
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
                .ok_or_else(|| anyhow!("alvo \"{path}\": objeto não encontrado (nome ou índice)"))?;
            let f = match field {
                "loc" => ObjField::Loc,
                "rot" => ObjField::Rot,
                "scale" => ObjField::Scale,
                "energy" => ObjField::Energy,
                "emit_k" => ObjField::EmitK,
                "anim_t" => ObjField::AnimT,
                "hide" => ObjField::Hide,
                "path_offset" => ObjField::PathOffset,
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
                let m = sc.materials.get(name).ok_or_else(|| anyhow!("alvo \"{path}\": material \"{name}\" não existe"))?;
                let (node, input) = nr.rsplit_once('.').ok_or_else(bad)?;
                let d = crate::nodes::input_dim(m, node, input).with_context(|| format!("alvo \"{path}\""))?;
                return Ok(Target::Node(name.to_string(), node.to_string(), input.to_string(), d));
            }
            let (name, field) = rest.rsplit_once('.').ok_or_else(bad)?;
            ensure!(sc.materials.contains_key(name), "alvo \"{path}\": material \"{name}\" não existe");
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

fn num(v: &Value) -> anyhow::Result<f32> {
    let x = v.as_f64().ok_or_else(|| anyhow!("esperava número, veio {v}"))? as f32;
    ensure!(x.is_finite(), "número inválido {v}");
    Ok(x)
}


fn htypes(v: &Value) -> anyhow::Result<(HType, HType)> {
    match v {
        Value::String(s) => {
            let t = parse_htype(s)?;
            Ok((t, t))
        }
        Value::Array(a) if a.len() == 2 => {
            let s = |i: usize| a[i].as_str().ok_or_else(|| anyhow!("handles: [\"esquerda\", \"direita\"]"));
            Ok((parse_htype(s(0)?)?, parse_htype(s(1)?)?))
        }
        _ => bail!("handles: use um tipo ou [esquerda, direita], veio {v}"),
    }
}

fn is_auto(t: HType) -> bool {
    matches!(t, HType::Auto | HType::Clamped)
}

/// Chave como lida, antes de virar canais.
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
}

impl Curve {
    pub fn parse(sc: &Scene, s: &CurveSpec) -> anyhow::Result<Curve> {
        let target = parse_target(sc, &s.path)?;
        let d = dim(&target);
        let smooth = match s.smoothing.as_deref().unwrap_or("cont_accel") {
            "cont_accel" => Smooth::Accel,
            "none" => Smooth::None,
            "legacy" => Smooth::Legacy,
            e => bail!("smoothing \"{e}\" (use cont_accel, none ou legacy)"),
        };
        let legacy = smooth == Smooth::Legacy;
        let def = parse_interp(s.interp.as_deref().unwrap_or("bezier"), legacy)?;
        let defh = parse_htype(s.handles.as_deref().unwrap_or("auto_clamped"))?;
        let mut mods = Vec::new();
        let extrap = match s.extrap.as_deref().unwrap_or("constant") {
            "constant" => Extrap::Constant,
            "linear" => Extrap::Linear,
            "cycle" => {
                mods.push(Mod::Cycles { before: Cyc::Repeat, after: Cyc::Repeat, nb: 0, na: 0 });
                Extrap::Constant
            }
            e => bail!("extrap \"{e}\" (use constant, linear ou cycle)"),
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
                    ensure!(*scale > 0.0 && scale.is_finite(), "mods[{i}]: scale precisa ser > 0");
                    ensure!(*depth <= 16, "mods[{i}]: depth vai até 16");
                    let blend = match blend.as_str() {
                        "replace" => Blend::Replace,
                        "add" => Blend::Add,
                        "subtract" => Blend::Sub,
                        "multiply" => Blend::Mul,
                        b => bail!("mods[{i}]: blend \"{b}\" (use replace, add, subtract ou multiply)"),
                    };
                    Mod::Noise { scale: *scale, strength: *strength, phase: *phase, offset: *offset, depth: *depth, blend }
                }
            });
        }
        // o cycles só vale como 1º modificador (como o tempo é mapeado antes de tudo), e só um
        for (i, m) in mods.iter().enumerate() {
            if matches!(m, Mod::Cycles { .. }) && i > 0 {
                bail!("cycles precisa ser o 1º modificador e só pode haver um (extrap \"cycle\" já é um cycles)");
            }
        }
        ensure!(!s.keys.is_empty(), "curva sem chaves");
        let val = |v: &Value, i: usize| -> anyhow::Result<Vec<f32>> {
            Ok(match (v, d) {
                (Value::Bool(b), 1) => vec![if *b { 1.0 } else { 0.0 }],
                (Value::Array(a), 3) if a.len() == 3 => a.iter().map(num).collect::<anyhow::Result<_>>().with_context(|| format!("chave {i}"))?,
                (v, 1) => vec![num(v).with_context(|| format!("chave {i}"))?],
                (v, _) => bail!("chave {i}: \"{}\" precisa de [x, y, z], veio {v}", s.path),
            })
        };
        let mut ks: Vec<RawKey> = Vec::new();
        for (i, k) in s.keys.iter().enumerate() {
            let mut rk = RawKey { x: 0.0, y: vec![], ip: def, lt: defh, rt: defh, l: None, r: None, back: 1.70158, amp: 0.8, per: 4.1 };
            if k.is_object() {
                let ksp: KeySpec = serde_json::from_value(k.clone()).with_context(|| format!("chave {i}"))?;
                rk.x = num(&ksp.f).with_context(|| format!("chave {i}: f"))?;
                rk.y = val(&ksp.v, i)?;
                if let Some(t) = &ksp.interp {
                    rk.ip = parse_interp(t, legacy).with_context(|| format!("chave {i}"))?;
                }
                if let Some(h) = &ksp.handles {
                    (rk.lt, rk.rt) = htypes(h).with_context(|| format!("chave {i}"))?;
                }
                let hand = |h: &Option<Value>, side: &str| -> anyhow::Result<Option<(f32, Vec<f32>)>> {
                    let Some(h) = h else { return Ok(None) };
                    let a = h.as_array().filter(|a| a.len() == 2).ok_or_else(|| anyhow!("chave {i}: {side} é [quadro, valor]"))?;
                    Ok(Some((num(&a[0]).with_context(|| format!("chave {i}: {side}"))?, val(&a[1], i)?)))
                };
                rk.l = hand(&ksp.left, "left")?;
                rk.r = hand(&ksp.right, "right")?;
                ensure!(rk.l.is_none() || !is_auto(rk.lt) && rk.lt != HType::Vector, "chave {i}: left só vale com alça free ou aligned");
                ensure!(rk.r.is_none() || !is_auto(rk.rt) && rk.rt != HType::Vector, "chave {i}: right só vale com alça free ou aligned");
                if let Some((hx, _)) = rk.l {
                    ensure!(hx <= rk.x, "chave {i}: a alça left precisa estar antes do quadro da chave");
                }
                if let Some((hx, _)) = rk.r {
                    ensure!(hx >= rk.x, "chave {i}: a alça right precisa estar depois do quadro da chave");
                }
                for (nm, v, pos) in [("back", ksp.back, false), ("amplitude", ksp.amplitude, true), ("period", ksp.period, true)] {
                    if let Some(v) = v {
                        ensure!(v.is_finite() && (!pos || v >= 0.0), "chave {i}: {nm} inválido ({v})");
                    }
                }
                rk.back = ksp.back.unwrap_or(rk.back);
                rk.amp = ksp.amplitude.unwrap_or(rk.amp);
                rk.per = ksp.period.unwrap_or(rk.per);
            } else {
                let a = k
                    .as_array()
                    .filter(|a| a.len() == 2 || a.len() == 3)
                    .ok_or_else(|| anyhow!("chave {i}: use [quadro, valor], [quadro, valor, \"interp\"] ou {{\"f\": quadro, \"v\": valor, …}}"))?;
                rk.x = num(&a[0]).with_context(|| format!("chave {i}: quadro"))?;
                rk.y = val(&a[1], i)?;
                match a.get(2) {
                    None => {}
                    Some(Value::String(t)) => rk.ip = parse_interp(t, legacy).with_context(|| format!("chave {i}"))?,
                    Some(v) => bail!("chave {i}: interpolação precisa ser texto, veio {v}"),
                }
            }
            if legacy {
                ensure!(is_auto(rk.lt) && is_auto(rk.rt), "chave {i}: smoothing \"legacy\" só tem alças automáticas");
            }
            ks.push(rk);
        }
        ks.sort_by(|a, b| a.x.total_cmp(&b.x));
        for w in ks.windows(2) {
            ensure!(w[0].x < w[1].x, "duas chaves no quadro {}", w[0].x);
        }
        // alças cíclicas quando o 1º modificador é um cycles sem fim que repete (como o Blender)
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
                    })
                    .collect();
                handles(&mut k, smooth, extrap == Extrap::Constant, cyc);
                k
            })
            .collect();
        Ok(Curve { target, ch, extrap, mods, legacy })
    }

    /// Valor no quadro (fracionário) `f`.
    pub fn eval(&self, f: f32) -> Vec<f32> {
        self.ch.iter().map(|k| self.eval_ch(k, f)).collect()
    }

    fn eval_ch(&self, k: &[Bez], f: f32) -> f32 {
        // modificadores de tempo (cycles) antes, de valor depois, na ordem da lista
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
        }
    }
}

/// Mapeia o tempo pelo modificador cycles; devolve o tempo e o deslocamento de valor (repeat_offset).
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
    // ciclo: 1 = a primeira repetição além das chaves
    let cycle = side * (t - ofs) / dx;
    if count > 0 && cycle > count as f64 {
        // acabaram as repetições: vale a curva sem o modificador (extrapolação dela)
        return (f, 0.0);
    }
    let ci = cycle.ceil();
    let mut yofs = 0.0;
    if mode == Cyc::Offset {
        yofs = side * ci * (y1 - y0);
    }
    let u = t - ofs - side * (ci - 1.0) * dx; // dentro da repetição: 0..dx (depois) ou -dx..0 (antes)
    let m = if mode == Cyc::Mirror && (ci as i64) % 2 == 1 {
        if side > 0.0 { x1 - u } else { x0 - u }
    } else if side > 0.0 {
        x0 + u
    } else {
        x1 + u
    };
    (m as f32, yofs as f32)
}

/// Encolhe a alça `h` da chave `c` (na mesma direção) para que seu comprimento em x não passe de `len`.
fn fit(c: [f64; 2], h: [f64; 2], len: f64) -> [f64; 2] {
    let dx = (c[0] - h[0]).abs();
    if dx > len && dx > 0.0 {
        let f = len / dx;
        [c[0] + (h[0] - c[0]) * f, c[1] + (h[1] - c[1]) * f]
    } else {
        h
    }
}

/// Segmento bezier entre duas chaves: encolhe alças mais longas que o intervalo, acha t com x(t) = f e devolve y(t).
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
    // bisseção: x(0) ≤ f ≤ x(1)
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

/// Calcula as alças automáticas (e alinha as aligned, aponta as vector) de um canal.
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
    // vizinhos (anterior, seguinte); nas pontas, espelhados, ou os do outro lado do ciclo deslocados de um período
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
    // 1) alças pela fórmula clássica (smoothing "none"); vector a 1/3 do vizinho; explícitas ficam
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
    // pontas planas: com extrapolação constante e, no ciclo, quando a 1ª (= última) chave é um extremo clamped,
    // que então deixa de ser resolvido como ciclo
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

/// Alças automáticas clássicas do Blender (sem suavização): direção pela média das inclinações dos dois lados,
/// comprimento pelo fator 2.5614 sobre a distância em x; "clamped" achata nos extremos e não passa do vizinho.
fn classic(a: [f64; 2], c: [f64; 2], b: [f64; 2], clamped: bool, third: bool) -> ([f64; 2], [f64; 2]) {
    let la = (c[0] - a[0]).max(1e-9);
    let lb = (b[0] - c[0]).max(1e-9);
    let tv = [(c[0] - a[0]) / la + (b[0] - c[0]) / lb, (c[1] - a[1]) / la + (b[1] - c[1]) / lb];
    // com suavização, cada alça fica a 1/3 do intervalo; sem, fator 2.5614 e um lado no máximo 5× o outro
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

/// Alinha a alça "aligned" à do outro lado (mesma reta, comprimento próprio).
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

/// Inclinações do lampião antigo (Hermite "clamped" de Fritsch-Carlson, pontas planas) em alças a 1/3.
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

/// Suavização "Continuous Acceleration" do Blender, derivada: com as alças automáticas a 1/3 do intervalo, cada
/// trecho é uma cúbica em x; as inclinações das chaves automáticas saem de pedir curvatura igual dos dois lados de
/// cada chave (ponta livre = curvatura zero), um sistema tridiagonal. Em "auto_clamped", extremos ficam planos e uma
/// inclinação que faria a alça passar do valor do vizinho é presa no limite e o sistema é resolvido de novo.
/// Alças vector ao lado de uma automática apontam para a alça do vizinho.
fn accel(k: &mut [Bez], flat_ends: bool, cyc: bool, px: f64, py: f64) {
    let n = k.len();
    // no ciclo, a última chave é a primeira um período depois: resolve-se nas n-1 primeiras
    let nn = if cyc { n - 1 } else { n };
    let pt = |i: usize| [k[i].x as f64, k[i].y as f64];
    // vizinho (índice, deslocamento em x e y) antes e depois de j, no conjunto resolvido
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
    // comprimentos em x das alças (1/3 do intervalo; nas pontas soltas, o do único vizinho)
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
    // limites de inclinação (clamped): sinal do caminho e sem passar do valor do vizinho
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
    // alças de j dadas as inclinações (as vector dependem da inclinação do vizinho)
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
                // ponto para onde aponta: a alça do vizinho voltada para cá (ou a própria chave, se ela também é vector)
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
    // curvatura d²y/dx² no fim do trecho p→j (lado esquerdo de j) e no começo de j→q (lado direito)
    let curv = |m: &[f64], j: usize, right: bool| -> Option<f64> {
        let c = pt(j);
        let (q, sx, sy) = if right { next(j)? } else { prev(j)? };
        let o = [pt(q)[0] + sx, pt(q)[1] + sy];
        let hj = hand(m, j, right);
        let hq0 = hand(m, q, !right);
        let hq = fit(o, [hq0[0] + sx, hq0[1] + sy], (o[0] - c[0]).abs());
        // alça fixa de uma chave com lado clamped: não inverte nem passa do valor desta chave
        let hq = if !auto[q] && clamped[q] {
            let d = c[1] - o[1];
            [hq[0], o[1] + (hq[1] - o[1]).clamp(d.min(0.0), d.max(0.0))]
        } else {
            hq
        };
        // derivadas na ponta j do trecho, como se j fosse o começo (o sinal da 1ª derivada não muda a curvatura)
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
    // limites de inclinação das automáticas clamped: [lo, hi] (sem inverter o sentido, sem passar do vizinho)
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
    // presas pelo limite (podem soltar de novo, no máximo 2 vezes cada, como no Blender)
    let pinned: Vec<bool> = lock.iter().map(|l| l.is_some()).collect();
    let mut freed = vec![0u8; nn];
    for _round in 0..4 * nn + 4 {
        // monta as linhas: inclinações presas ou não automáticas ficam fixas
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
        // violações: prende de uma vez as que vão para um limite não nulo; se não houver, as que vão para zero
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
            // solta a presa cuja equação pede para voltar para dentro do intervalo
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
    // escreve as alças: automáticas e as vector que ficam ao lado delas
    let hs: Vec<([f64; 2], [f64; 2])> = (0..nn).map(|j| (hand(&m, j, false), hand(&m, j, true))).collect();
    for j in 0..nn {
        let b = &mut k[j];
        // as presas desde o início (extremos, pontas planas) ficam como o 1º passo as deixou
        let w = auto[j] && !pinned[j];
        if w || b.lt == HType::Vector {
            b.l = [hs[j].0[0] as f32, hs[j].0[1] as f32];
        }
        if w || b.rt == HType::Vector {
            b.r = [hs[j].1[0] as f32, hs[j].1[1] as f32];
        }
    }
    if cyc {
        // a 1ª e a última chave são o mesmo ponto do ciclo: mesma inclinação; as alças de fora ficam com o
        // comprimento do próprio intervalo, como no Blender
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

/// Sistema tridiagonal (algoritmo de Thomas).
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

/// Sistema tridiagonal cíclico: `a[0]` é o canto de cima à direita e `c[n-1]` o de baixo à esquerda
/// (Sherman-Morrison sobre o tridiagonal).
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

/// Eliminação de Gauss com pivô (sistema do ciclo, que fecha nas pontas).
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

/// Ruído suave em [0, 1] (próprio do lampião: não reproduz os valores do modificador do Blender): ruído de valor
/// num reticulado (x, fase), interpolado com quíntica, `depth` oitavas extras de metade da amplitude.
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

/// Avalia as curvas da cena em cada quadro e escreve os valores nos quadros (a curva vence o frames.jsonl).
pub fn apply(sc: &Scene, frames: &mut [Frame]) -> anyhow::Result<()> {
    if sc.anim.is_empty() {
        return Ok(());
    }
    let curves: Vec<Curve> = sc
        .anim
        .iter()
        .enumerate()
        .map(|(i, s)| Curve::parse(sc, s).with_context(|| format!("anim[{i}] (\"{}\")", s.path)))
        .collect::<anyhow::Result<_>>()?;
    let has_cam = curves.iter().any(|c| matches!(c.target, Target::Cam(_)));
    let mut cam: Option<Cam> = None; // câmera que persiste entre quadros (como no World)
    for fr in frames.iter_mut() {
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


    /// Monta a curva de um caso das fixtures do Blender (tools/gerar_curvas_blender.py).
    fn caso(c: &Value) -> Curve {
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
    fn igual_ao_blender() {
        let d: Value = serde_json::from_str(include_str!("../tests/curves/blender.json")).unwrap();
        let mut falhas = Vec::new();
        let (mut eh, mut ev) = (0.0f32, 0.0f32);
        for c in d["cases"].as_array().unwrap() {
            let name = c["name"].as_str().unwrap();
            let cv = caso(c);
            let mut pior = (0.0f32, String::new());
            for (i, k) in c["keys"].as_array().unwrap().iter().enumerate() {
                let b = &cv.ch[0][i];
                for (h, j) in [(b.l, &k["left"]), (b.r, &k["right"])] {
                    for q in 0..2 {
                        let e = (h[q] - j[q].as_f64().unwrap() as f32).abs();
                        if e > pior.0 {
                            pior = (e, format!("alça da chave {i}: {h:?} x {j}"));
                        }
                    }
                }
            }
            eh = eh.max(pior.0);
            if pior.0 > 1e-4 {
                falhas.push(format!("{name}: {}", pior.1));
                continue;
            }
            for (t, v) in c["t"].as_array().unwrap().iter().zip(c["v"].as_array().unwrap()) {
                let (t, v) = (t.as_f64().unwrap() as f32, v.as_f64().unwrap() as f32);
                let e = (cv.eval(t)[0] - v).abs() / v.abs().max(1.0);
                ev = ev.max(e);
                if e > 1e-4 {
                    falhas.push(format!("{name}: em {t} deu {} e o Blender {v}", cv.eval(t)[0]));
                    break;
                }
            }
        }
        eprintln!("maior erro: alças {eh}, valores {ev}");
        assert!(falhas.is_empty(), "{} casos diferentes:\n{}", falhas.len(), falhas.join("\n"));
    }


    #[test]
    fn chaves_objeto_alcas_e_modificadores() {
        // alças free explícitas num vetor: cada componente tem a sua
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
        // easing com parâmetros na chave
        let c = curve(r#"{"path": "camera.lens", "keys": [{"f": 0, "v": 0, "interp": "back_in", "back": 0}, [10, 1]]}"#);
        assert!((c.eval(5.0)[0] - 0.125).abs() < 1e-5);
        // extrap "cycle" é o modificador cycles padrão
        let a = curve(r#"{"path": "camera.lens", "keys": [[0, 0], [5, 2], [10, 1]], "extrap": "cycle"}"#);
        let b = curve(r#"{"path": "camera.lens", "keys": [[0, 0], [5, 2], [10, 1]], "mods": [{"type": "cycles"}]}"#);
        for i in -40..40 {
            assert_eq!(a.eval(i as f32 * 0.7), b.eval(i as f32 * 0.7));
        }
        assert!((a.eval(15.0)[0] - 2.0).abs() < 1e-5);
        // ruído: determinístico, suave e em torno do valor (replace soma (r - 0.5) × strength)
        let c = curve(r#"{"path": "camera.lens", "keys": [[0, 5]], "mods": [{"type": "noise", "scale": 4, "strength": 2, "depth": 2}]}"#);
        let vs: Vec<f32> = (0..400).map(|i| c.eval(i as f32 * 0.25)[0]).collect();
        assert_eq!(vs, (0..400).map(|i| c.eval(i as f32 * 0.25)[0]).collect::<Vec<_>>());
        assert!(vs.iter().all(|v| (v - 5.0).abs() <= 1.0 + 1e-5));
        assert!(vs.windows(2).all(|w| (w[1] - w[0]).abs() < 0.3));
        let (lo, hi) = vs.iter().fold((f32::MAX, f32::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
        assert!(hi - lo > 0.5, "{lo} {hi}");
        let d = curve(r#"{"path": "camera.lens", "keys": [[0, 5]], "mods": [{"type": "noise", "scale": 4, "strength": 2, "depth": 2, "phase": 7}]}"#);
        assert_ne!(c.eval(3.3), d.eval(3.3));
        // erros
        assert!(err(r#"{"path": "camera.lens", "keys": [{"f": 0, "v": 1, "cor": 2}]}"#).contains("cor"));
        assert!(err(r#"{"path": "camera.lens", "keys": [{"f": 0, "v": 1, "left": [-1, 1]}]}"#).contains("free ou aligned"));
        assert!(err(r#"{"path": "camera.lens", "keys": [{"f": 0, "v": 1, "handles": "free", "right": [-1, 1]}]}"#).contains("depois"));
        assert!(err(r#"{"path": "camera.lens", "keys": [{"f": 0, "v": 1, "handles": "torta"}]}"#).contains("torta"));
        assert!(err(r#"{"path": "camera.lens", "keys": [[0, 1]], "mods": [{"type": "noise", "blend": "xor"}]}"#).contains("xor"));
        assert!(err(r#"{"path": "camera.lens", "keys": [[0, 1]], "mods": [{"type": "cycles", "after": "pingue"}]}"#).contains("pingue"));
        assert!(err(r#"{"path": "camera.lens", "keys": [[0, 1]], "smoothing": "seda"}"#).contains("seda"));
        assert!(err(r#"{"path": "camera.lens", "keys": [[0, 1]], "extrap": "cycle", "mods": [{"type": "cycles"}]}"#).contains("1º modificador"));
        assert!(err(r#"{"path": "camera.lens", "keys": [[0, 1]], "mods": [{"type": "noise"}, {"type": "cycles"}]}"#).contains("1º modificador"));
        assert!(err(r#"{"path": "camera.lens", "keys": [{"f": 0, "v": 1, "handles": "free"}], "smoothing": "legacy"}"#).contains("legacy"));
    }

    #[test]
    #[ignore]
    fn tempo_de_carga() {
        // 5000 chaves ruidosas num vetor, aberto e cíclico
        let keys: Vec<String> = (0..5000).map(|i| format!("[{i}, [{}, {}, 0]]", ((i * 7919) % 97) as f32 * 0.1, (i as f32 * 0.37).sin())).collect();
        let mono: Vec<String> = (0..5000).map(|i| format!("[{i}, [{}, 0, 0]]", i as f32 + (i as f32 * 0.37).sin() * 0.3 + ((i * 7919) % 13) as f32 * 0.02)).collect();
        for extra in ["", r#", "extrap": "cycle""#, r#", "smoothing": "none""#] {
            let t0 = std::time::Instant::now();
            let c = curve(&format!(r#"{{"path": "objects.c.loc", "keys": [{}]{extra}}}"#, mono.join(",")));
            eprintln!("monótona{extra}: {:?}", t0.elapsed());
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
    fn linear_constante_e_extrapolacao() {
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
    fn bezier_suave_sem_ultrapassar() {
        let c = curve(r#"{"path": "objects.c.loc", "keys": [[0, [0, 0, 0]], [10, [10, 5, 0]], [20, [10, 0, 0]]]}"#);
        // nas pontas a inclinação é 0 (entra e sai devagar) e o pico de y não passa de 5 (clamped)
        assert!(c.eval(1.0)[0] < 1.0);
        for k in 0..=200 {
            let v = c.eval(k as f32 * 0.1);
            assert!(v[0] <= 10.0 + 1e-4 && v[1] <= 5.0 + 1e-4, "{k}: {v:?}");
        }
        assert_eq!(c.eval(10.0), vec![10.0, 5.0, 0.0]);
        assert!((c.eval(5.0)[0] - 5.0).abs() < 1.5);
    }

    #[test]
    fn easings_vao_de_0_a_1() {
        for (_, e) in EASES {
            for d in [Dir::In, Dir::Out, Dir::InOut] {
                assert!(ease_legacy(*e, d, 0.0).abs() < 1e-4, "{e:?} {d:?} em 0");
                assert!((ease_legacy(*e, d, 1.0) - 1.0).abs() < 1e-4, "{e:?} {d:?} em 1");
                let k = Bez { x: 0.0, y: 0.0, l: [0.0; 2], r: [0.0; 2], lt: HType::Free, rt: HType::Free, ip: Interp::Linear, back: 1.70158, amp: 0.8, per: 4.1 };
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
    fn alvos_e_erros() {
        assert_eq!(curve(r#"{"path": "objects.a.b.loc", "keys": [[0, [1, 2, 3]]]}"#).target, Target::Obj(0, ObjField::Loc));
        assert_eq!(curve(r#"{"path": "objects.1.rot", "keys": [[0, [1, 2, 3]]]}"#).target, Target::Obj(1, ObjField::Rot));
        assert_eq!(curve(r#"{"path": "objects.c.bones.mão.L.rot", "keys": [[0, [0, 0, 1]]]}"#).target, Target::Obj(1, ObjField::BoneRot("mão.L".into())));
        assert!(err(r#"{"path": "objects.zz.loc", "keys": [[0, [1, 2, 3]]]}"#).contains("não encontrado"));
        assert!(err(r#"{"path": "objects.c.cor", "keys": [[0, 1]]}"#).contains("inválido"));
        assert!(err(r#"{"path": "materials.x.rough", "keys": [[0, 1]]}"#).contains("\"x\""));
        assert!(err(r#"{"path": "objects.c.loc", "keys": [[0, 1]]}"#).contains("[x, y, z]"));
        assert!(err(r#"{"path": "objects.c.energy", "keys": [[0, 1], [0, 2]]}"#).contains("duas chaves"));
        assert!(err(r#"{"path": "objects.c.energy", "keys": [[0, 1, "zigzag"]]}"#).contains("zigzag"));
    }

    #[test]
    fn aplica_nos_quadros_e_vence_o_jsonl() {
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
        // a câmera do quadro anterior persiste; a curva só muda a lente
        let c = fr[1].cam.as_ref().unwrap();
        assert_eq!((c.pos, c.lens), ([1.0, 2.0, 3.0], 44.0));
        assert_eq!(fr[1].mat["m"].rough, Some(1.0));
    }
}
