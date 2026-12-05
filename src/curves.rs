//! Curvas de animação (F-Curves): `"anim"` no scene.json liga um valor (posição de objeto, material, câmera, mundo,
//! osso, shape key) a uma lista de chaves no tempo. Antes do render, cada curva é avaliada no tempo de cada quadro e o
//! valor é escrito no quadro, como se estivesse no frames.jsonl — então tudo o que já existe por quadro (objetos que
//! mexem, borrão de movimento, física) vale igual. Para o mesmo campo, a curva vence o frames.jsonl.
//!
//! Chave: `[quadro, valor]` ou `[quadro, valor, "interp"]`; a interpolação da chave vale até a próxima.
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
    /// [[quadro, valor], [quadro, valor, "interp"], …]
    pub keys: Vec<Value>,
    /// interpolação padrão das chaves sem a 3ª posição (padrão "bezier")
    #[serde(default)]
    pub interp: Option<String>,
    /// antes da 1ª e depois da última chave: "constant" (padrão), "linear" ou "cycle"
    #[serde(default)]
    pub extrap: Option<String>,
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
    Cycle,
}

const EASES: &[(&str, Ease)] = &[
    ("sine", Ease::Sine), ("quad", Ease::Quad), ("cubic", Ease::Cubic), ("quart", Ease::Quart), ("quint", Ease::Quint),
    ("expo", Ease::Expo), ("circ", Ease::Circ), ("back", Ease::Back), ("bounce", Ease::Bounce), ("elastic", Ease::Elastic),
];

fn parse_interp(s: &str) -> anyhow::Result<Interp> {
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
    // sem sufixo: como o "Automatic Easing" do Blender (saída para back/bounce/elastic, entrada e saída nos outros)
    let d = dir.unwrap_or(if matches!(e, Ease::Back | Ease::Bounce | Ease::Elastic) { Dir::Out } else { Dir::InOut });
    Ok(Interp::Ease(e, d))
}

fn bounce_out(t: f32) -> f32 {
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

/// Curvas de Penner (0 → 0, 1 → 1), versão "entrada".
fn ease_in(e: Ease, t: f32) -> f32 {
    match e {
        Ease::Sine => 1.0 - (t * PI * 0.5).cos(),
        Ease::Quad => t * t,
        Ease::Cubic => t * t * t,
        Ease::Quart => t.powi(4),
        Ease::Quint => t.powi(5),
        Ease::Expo => if t <= 0.0 { 0.0 } else { 2f32.powf(10.0 * t - 10.0) },
        Ease::Circ => 1.0 - (1.0 - t * t).max(0.0).sqrt(),
        Ease::Back => {
            let s = 1.70158;
            (s + 1.0) * t * t * t - s * t * t
        }
        Ease::Bounce => 1.0 - bounce_out(1.0 - t),
        Ease::Elastic => {
            if t <= 0.0 || t >= 1.0 {
                t.clamp(0.0, 1.0)
            } else {
                -(2f32.powf(10.0 * t - 10.0)) * ((10.0 * t - 10.75) * (2.0 * PI / 3.0)).sin()
            }
        }
    }
}

fn ease(e: Ease, d: Dir, t: f32) -> f32 {
    match d {
        Dir::In => ease_in(e, t),
        Dir::Out => 1.0 - ease_in(e, 1.0 - t),
        Dir::InOut => {
            if t < 0.5 {
                ease_in(e, 2.0 * t) * 0.5
            } else {
                1.0 - ease_in(e, 2.0 - 2.0 * t) * 0.5
            }
        }
    }
}

/// Curva já validada: chaves em ordem, valores com `dim` componentes.
#[derive(Debug, Clone)]
pub struct Curve {
    target: Target,
    x: Vec<f32>,
    y: Vec<Vec<f32>>,
    interp: Vec<Interp>,
    /// inclinação (dy/dx) de cada chave, por componente, para o bezier (automática "clamped" como no Blender)
    m: Vec<Vec<f32>>,
    extrap: Extrap,
}

#[derive(Debug, Clone, PartialEq)]
enum Target {
    Obj(usize, ObjField),
    Mat(String, MatField),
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
        _ => 1,
    }
}

const PATHS_HELP: &str = "objects.<nome>.{loc,rot,scale,energy,emit_k,anim_t,hide,morph.<chave>,bones.<osso>.rot,bones.<osso>.loc}, \
materials.<nome>.{base,rough,alpha,emit_k}, camera.{pos,target,lens,fstop,focus}, env.{world,exposure,dawn,env_rot,cam_color}";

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

impl Curve {
    pub fn parse(sc: &Scene, s: &CurveSpec) -> anyhow::Result<Curve> {
        let target = parse_target(sc, &s.path)?;
        let d = dim(&target);
        let def = parse_interp(s.interp.as_deref().unwrap_or("bezier"))?;
        let extrap = match s.extrap.as_deref().unwrap_or("constant") {
            "constant" => Extrap::Constant,
            "linear" => Extrap::Linear,
            "cycle" => Extrap::Cycle,
            e => bail!("extrap \"{e}\" (use constant, linear ou cycle)"),
        };
        ensure!(!s.keys.is_empty(), "curva sem chaves");
        let mut ks: Vec<(f32, Vec<f32>, Interp)> = Vec::new();
        for (i, k) in s.keys.iter().enumerate() {
            let a = k.as_array().filter(|a| a.len() == 2 || a.len() == 3).ok_or_else(|| anyhow!("chave {i}: use [quadro, valor] ou [quadro, valor, \"interp\"]"))?;
            let x = num(&a[0]).with_context(|| format!("chave {i}: quadro"))?;
            let y = match (&a[1], d) {
                (Value::Bool(b), 1) => vec![if *b { 1.0 } else { 0.0 }],
                (Value::Array(v), 3) if v.len() == 3 => v.iter().map(num).collect::<anyhow::Result<_>>().with_context(|| format!("chave {i}"))?,
                (v, 1) => vec![num(v).with_context(|| format!("chave {i}"))?],
                (v, _) => bail!("chave {i}: \"{}\" precisa de [x, y, z], veio {v}", s.path),
            };
            let it = match a.get(2) {
                None => def,
                Some(Value::String(t)) => parse_interp(t).with_context(|| format!("chave {i}"))?,
                Some(v) => bail!("chave {i}: interpolação precisa ser texto, veio {v}"),
            };
            ks.push((x, y, it));
        }
        ks.sort_by(|a, b| a.0.total_cmp(&b.0));
        for w in ks.windows(2) {
            ensure!(w[0].0 < w[1].0, "duas chaves no quadro {}", w[0].0);
        }
        let x: Vec<f32> = ks.iter().map(|k| k.0).collect();
        let y: Vec<Vec<f32>> = ks.iter().map(|k| k.1.clone()).collect();
        let interp: Vec<Interp> = ks.iter().map(|k| k.2).collect();
        // inclinações automáticas "clamped": 0 nas pontas e nos extremos locais, sem passar dos vizinhos (Fritsch-Carlson)
        let n = x.len();
        let m = (0..n)
            .map(|i| {
                (0..d)
                    .map(|c| {
                        if i == 0 || i + 1 == n {
                            return 0.0;
                        }
                        let d0 = (y[i][c] - y[i - 1][c]) / (x[i] - x[i - 1]);
                        let d1 = (y[i + 1][c] - y[i][c]) / (x[i + 1] - x[i]);
                        if d0 * d1 <= 0.0 {
                            return 0.0;
                        }
                        let s = (y[i + 1][c] - y[i - 1][c]) / (x[i + 1] - x[i - 1]);
                        s.signum() * s.abs().min(3.0 * d0.abs().min(d1.abs()))
                    })
                    .collect()
            })
            .collect();
        Ok(Curve { target, x, y, interp, m, extrap })
    }

    /// Valor no quadro (fracionário) `f`.
    pub fn eval(&self, f: f32) -> Vec<f32> {
        let n = self.x.len();
        let (x0, x1) = (self.x[0], self.x[n - 1]);
        let mut f = f;
        if self.extrap == Extrap::Cycle && n > 1 && x1 > x0 {
            f = x0 + (f - x0).rem_euclid(x1 - x0);
        }
        if f <= x0 || n == 1 {
            if self.extrap == Extrap::Linear && n > 1 && f < x0 {
                return self.lin(0, f);
            }
            return self.y[0].clone();
        }
        if f >= x1 {
            if self.extrap == Extrap::Linear && f > x1 {
                return self.lin(n - 2, f);
            }
            return self.y[n - 1].clone();
        }
        let i = self.x.partition_point(|&x| x <= f) - 1;
        let h = self.x[i + 1] - self.x[i];
        let s = (f - self.x[i]) / h;
        let (a, b) = (&self.y[i], &self.y[i + 1]);
        match self.interp[i] {
            Interp::Constant => a.clone(),
            Interp::Linear => a.iter().zip(b).map(|(a, b)| a + (b - a) * s).collect(),
            Interp::Ease(e, d) => {
                let k = ease(e, d, s);
                a.iter().zip(b).map(|(a, b)| a + (b - a) * k).collect()
            }
            Interp::Bezier => {
                let (s2, s3) = (s * s, s * s * s);
                let (h00, h10, h01, h11) = (2.0 * s3 - 3.0 * s2 + 1.0, s3 - 2.0 * s2 + s, -2.0 * s3 + 3.0 * s2, s3 - s2);
                (0..a.len()).map(|c| h00 * a[c] + h10 * h * self.m[i][c] + h01 * b[c] + h11 * h * self.m[i + 1][c]).collect()
            }
        }
    }

    /// Prolonga a reta do segmento k → k+1 até `f` (extrapolação linear).
    fn lin(&self, k: usize, f: f32) -> Vec<f32> {
        let (xa, xb) = (self.x[k], self.x[k + 1]);
        let (a, b) = (&self.y[k], &self.y[k + 1]);
        let base = if f < xa { (xa, a) } else { (xb, b) };
        (0..a.len()).map(|c| base.1[c] + (b[c] - a[c]) / (xb - xa) * (f - base.0)).collect()
    }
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
            let mut c = cam.clone().unwrap_or(Cam { pos: [0.0, -5.0, 1.6], target: [0.0; 3], lens: 50.0, clip: [0.02, 400.0], fstop: None, focus: None });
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
                assert!(ease(*e, d, 0.0).abs() < 1e-4, "{e:?} {d:?} em 0");
                assert!((ease(*e, d, 1.0) - 1.0).abs() < 1e-4, "{e:?} {d:?} em 1");
            }
        }
        let c = curve(r#"{"path": "camera.lens", "keys": [[0, 20], [10, 60]], "interp": "quad_in"}"#);
        assert!((c.eval(5.0)[0] - 30.0).abs() < 1e-4);
        assert_eq!(parse_interp("bounce").unwrap(), Interp::Ease(Ease::Bounce, Dir::Out));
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
