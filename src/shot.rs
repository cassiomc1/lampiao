//! `lampiao shot <shots.json> --out <frames.jsonl> [--into frames.jsonl]`: named camera moves written as a camera
//! track. An agent lists shots in order and gets one `{"f", "cam"}` line per frame, instead of computing every
//! camera position by hand.
//!
//! Kinds (Z up, lens in mm like `cam.lens`):
//! - `static`: `pos`, `target`;
//! - `dolly`: `from` → `to` while looking at `target` (`target_to` lets the aim travel too);
//! - `orbit`: around `center` at `radius` and `height` (above the center), from `start_deg` through `sweep_deg`
//!   (counter-clockwise seen from above); `radius`/`start_deg` default to where `from` sits, when given;
//! - `handheld`: `pos`/`target` (or `from`/`to` for a walking handheld) plus a default shake;
//! - `dolly_zoom`: `from` → `to` while the lens follows the distance to `target`, so the subject keeps its size and
//!   the background stretches (lens = start lens × distance / start distance).
//!
//! Every shot takes `frames` (its length), `lens` (and `lens_to` for a zoom, except `dolly_zoom`), `ease`
//! (`linear`, `in`, `out`, `in_out` — the default — or `smooth`), optional `fstop`/`focus`, and `shake`
//! (`{"amp": m, "freq": Hz, "rot": m of aim drift, "seed": n}`): smooth value noise (`drivers::noise`), so the
//! same file always gives the same frames. Shots follow each other without gaps from `start` (default 1).
//!
//! `--into frames.jsonl` merges the track into an existing file: lines with the same `f` get the `cam` (replacing
//! theirs), other frames are added, and the result is sorted by `f`.

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct ShotList {
    /// frame rate, for the shake frequency in Hz (24)
    #[serde(default = "d_fps")]
    pub fps: f64,
    /// first frame number (1)
    #[serde(default = "d_start")]
    pub start: i64,
    pub shots: Vec<Shot>,
}
fn d_fps() -> f64 { 24.0 }
fn d_start() -> i64 { 1 }

#[derive(Deserialize, Debug, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Static,
    Dolly,
    Orbit,
    Handheld,
    DollyZoom,
}

#[derive(Deserialize, Debug, Clone, Copy, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Ease {
    Linear,
    In,
    Out,
    #[default]
    InOut,
    Smooth,
    ElasticIn,
    ElasticOut,
    ElasticInOut,
    BackIn,
    BackOut,
    BackInOut,
    Ramp,
}

impl Ease {
    fn apply(self, t: f64, ramp_r: f64) -> f64 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Ease::Linear => t,
            Ease::In => t * t * t,
            Ease::Out => 1.0 - (1.0 - t).powi(3),
            Ease::InOut => {
                if t < 0.5 { 4.0 * t * t * t } else { 1.0 - (-2.0 * t + 2.0).powi(3) / 2.0 }
            }
            Ease::Smooth => t * t * (3.0 - 2.0 * t),
            Ease::ElasticIn => crate::anim::ease_elastic_in(t),
            Ease::ElasticOut => crate::anim::ease_elastic_out(t),
            Ease::ElasticInOut => crate::anim::ease_elastic_in_out(t),
            Ease::BackIn => crate::anim::ease_back_in(t),
            Ease::BackOut => crate::anim::ease_back_out(t),
            Ease::BackInOut => crate::anim::ease_back_in_out(t),
            Ease::Ramp => crate::anim::trapezoidal_ramp(t, ramp_r),
        }
    }
}

#[derive(Deserialize, Debug, Clone, Copy)]
#[serde(deny_unknown_fields)]
pub struct Shake {
    /// position amplitude in m (0.02)
    #[serde(default = "d_amp")]
    pub amp: f64,
    /// main frequency in Hz (0.8)
    #[serde(default = "d_freq")]
    pub freq: f64,
    /// aim drift amplitude in m at the target (amp × 2)
    #[serde(default)]
    pub rot: Option<f64>,
    #[serde(default)]
    pub seed: u32,
}
fn d_amp() -> f64 { 0.02 }
fn d_freq() -> f64 { 0.8 }

impl Default for Shake {
    fn default() -> Self {
        Shake { amp: d_amp(), freq: d_freq(), rot: None, seed: 0 }
    }
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Shot {
    pub kind: Kind,
    /// length in frames
    pub frames: i64,
    #[serde(default)]
    pub pos: Option<[f64; 3]>,
    #[serde(default)]
    pub from: Option<[f64; 3]>,
    #[serde(default)]
    pub to: Option<[f64; 3]>,
    #[serde(default)]
    pub target: Option<[f64; 3]>,
    #[serde(default)]
    pub target_to: Option<[f64; 3]>,
    #[serde(default)]
    pub center: Option<[f64; 3]>,
    #[serde(default)]
    pub radius: Option<f64>,
    #[serde(default)]
    pub height: Option<f64>,
    #[serde(default)]
    pub start_deg: Option<f64>,
    #[serde(default)]
    pub sweep_deg: Option<f64>,
    #[serde(default = "d_lens")]
    pub lens: f64,
    #[serde(default)]
    pub lens_to: Option<f64>,
    #[serde(default)]
    pub ease: Ease,
    /// trapezoidal ramp fraction `r` in `[0, 0.5]` when `ease == "ramp"` (default 0.14)
    #[serde(default)]
    pub ramp: Option<f64>,
    #[serde(default)]
    pub fstop: Option<f64>,
    #[serde(default)]
    pub focus: Option<f64>,
    #[serde(default)]
    pub shake: Option<Shake>,
}
fn d_lens() -> f64 { 50.0 }

/// One evaluated camera.
#[derive(Debug, Clone, PartialEq)]
pub struct CamPose {
    pub pos: [f64; 3],
    pub target: [f64; 3],
    pub lens: f64,
}

fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}
fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

impl Shot {
    fn need(&self, v: Option<[f64; 3]>, field: &str, i: usize) -> Result<[f64; 3]> {
        v.with_context(|| format!("shot {i} ({:?}): missing \"{field}\"", self.kind))
    }

    /// Checks the fields a kind needs, before anything is evaluated.
    fn validate(&self, i: usize) -> Result<()> {
        ensure!(self.frames >= 1, "shot {i}: \"frames\" must be >= 1");
        ensure!(self.lens > 0.0 && self.lens_to.is_none_or(|l| l > 0.0), "shot {i}: lens must be > 0");
        if let Some(r) = self.ramp {
            ensure!(r.is_finite() && (0.0..=0.5).contains(&r), "shot {i}: \"ramp\" must be in 0..=0.5");
        }
        match self.kind {
            Kind::Static => {
                self.need(self.pos.or(self.from), "pos", i)?;
                self.need(self.target, "target", i)?;
            }
            Kind::Dolly | Kind::DollyZoom => {
                self.need(self.from, "from", i)?;
                self.need(self.to, "to", i)?;
                let t = self.need(self.target, "target", i)?;
                if self.kind == Kind::DollyZoom {
                    ensure!(self.lens_to.is_none(), "shot {i}: dolly_zoom derives the lens, drop \"lens_to\"");
                    ensure!(dist(self.from.unwrap_or_default(), t) > 1e-6, "shot {i}: \"from\" is on the target");
                }
            }
            Kind::Orbit => {
                self.need(self.center.or(self.target), "center", i)?;
                ensure!(self.radius.is_some() || self.from.is_some(), "shot {i} (Orbit): give \"radius\" or \"from\"");
            }
            Kind::Handheld => {
                self.need(self.pos.or(self.from), "pos", i)?;
                self.need(self.target, "target", i)?;
            }
        }
        Ok(())
    }

    /// Camera at local frame `k` (0..frames-1); `fps` converts frames to seconds for the shake.
    pub fn eval(&self, k: i64, fps: f64) -> CamPose {
        let u = if self.frames <= 1 { 1.0 } else { k as f64 / (self.frames - 1) as f64 };
        let e = self.ease.apply(u, self.ramp.unwrap_or(crate::anim::DEFAULT_RAMP_FRACTION));
        let target0 = self.target.or(self.center).unwrap_or_default();
        let target = match self.target_to {
            Some(t1) => lerp3(target0, t1, e),
            None => target0,
        };
        let mut lens = self.lens + (self.lens_to.unwrap_or(self.lens) - self.lens) * e;
        let pos = match self.kind {
            Kind::Static => self.pos.or(self.from).unwrap_or_default(),
            Kind::Dolly => lerp3(self.from.unwrap_or_default(), self.to.unwrap_or_default(), e),
            Kind::Handheld => match (self.from, self.to) {
                (Some(a), Some(b)) => lerp3(a, b, e),
                _ => self.pos.or(self.from).unwrap_or_default(),
            },
            Kind::DollyZoom => {
                let p = lerp3(self.from.unwrap_or_default(), self.to.unwrap_or_default(), e);
                let d0 = dist(self.from.unwrap_or_default(), target0).max(1e-6);
                lens = self.lens * dist(p, target) / d0;
                p
            }
            Kind::Orbit => {
                let c = self.center.or(self.target).unwrap_or_default();
                let (r0, a0, h0) = match self.from {
                    Some(f) => ((f[0] - c[0]).hypot(f[1] - c[1]), (f[1] - c[1]).atan2(f[0] - c[0]), f[2] - c[2]),
                    None => (0.0, 0.0, 0.0),
                };
                let r = self.radius.unwrap_or(r0);
                let a = self.start_deg.map_or(a0, f64::to_radians) + self.sweep_deg.unwrap_or(90.0).to_radians() * e;
                let h = self.height.unwrap_or(h0);
                [c[0] + r * a.cos(), c[1] + r * a.sin(), c[2] + h]
            }
        };
        let shake = match (self.kind, self.shake) {
            (_, Some(s)) => Some(s),
            (Kind::Handheld, None) => Some(Shake::default()),
            _ => None,
        };
        let (mut pos, mut target) = (pos, target);
        if let Some(s) = shake {
            let t = k as f64 / fps.max(1e-6) * s.freq;
            let rot = s.rot.unwrap_or(s.amp * 2.0);
            let seed = s.seed as f64 * 17.0;
            for (ax, p) in pos.iter_mut().enumerate() {
                *p += s.amp * fbm(t, seed + ax as f64);
            }
            for (ax, p) in target.iter_mut().enumerate() {
                *p += rot * fbm(t, seed + 3.0 + ax as f64);
            }
        }
        CamPose { pos, target, lens }
    }
}

/// Two octaves of `drivers::noise`: a slow sway with a little faster jitter, in about [-1, 1].
fn fbm(t: f64, seed: f64) -> f64 {
    (crate::drivers::noise(t, seed) + 0.35 * crate::drivers::noise(t * 2.7, seed + 101.0)) / 1.35
}

fn round(x: f64) -> f64 {
    (x * 1e5).round() / 1e5
}

/// The camera lines of a shot list, in frame order.
pub fn track(list: &ShotList) -> Result<Vec<Value>> {
    ensure!(!list.shots.is_empty(), "shot: \"shots\" is empty");
    ensure!(list.fps > 0.0, "shot: fps must be > 0");
    for (i, s) in list.shots.iter().enumerate() {
        s.validate(i)?;
    }
    let mut out = Vec::new();
    let mut f = list.start;
    for s in &list.shots {
        for k in 0..s.frames {
            let c = s.eval(k, list.fps);
            let mut cam = Map::new();
            cam.insert("pos".into(), json!(c.pos.map(round)));
            cam.insert("target".into(), json!(c.target.map(round)));
            cam.insert("lens".into(), json!(round(c.lens)));
            if let Some(x) = s.fstop {
                cam.insert("fstop".into(), json!(x));
            }
            if let Some(x) = s.focus {
                cam.insert("focus".into(), json!(x));
            }
            out.push(json!({"f": f, "cam": Value::Object(cam)}));
            f += 1;
        }
    }
    Ok(out)
}

/// Puts each track line's `cam` into the frame with the same `f` (adding missing frames), sorted by `f`.
pub fn merge(existing: Vec<Value>, track: Vec<Value>) -> Result<Vec<Value>> {
    let mut by_f: BTreeMap<i64, Value> = BTreeMap::new();
    for (i, l) in existing.into_iter().enumerate() {
        let f = l.get("f").and_then(Value::as_i64).with_context(|| format!("--into line {}: no integer \"f\"", i + 1))?;
        if by_f.insert(f, l).is_some() {
            bail!("--into: frame {f} appears twice");
        }
    }
    for t in track {
        let f = t["f"].as_i64().unwrap_or_default();
        match by_f.get_mut(&f) {
            Some(Value::Object(o)) => {
                o.insert("cam".into(), t["cam"].clone());
            }
            _ => {
                by_f.insert(f, t);
            }
        }
    }
    Ok(by_f.into_values().collect())
}

fn read_jsonl(path: &str) -> Result<Vec<Value>> {
    let text = std::fs::read_to_string(path).with_context(|| path.to_string())?;
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| serde_json::from_str(l).with_context(|| format!("{path}:{}", i + 1)))
        .collect()
}

pub fn run_cli(a: &[String]) -> Result<()> {
    let src = a.get(2).filter(|x| !x.starts_with("--")).context("shot: missing shots.json")?;
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    let out = get("--out").context("shot: missing --out <frames.jsonl>")?;
    let text = std::fs::read_to_string(src).with_context(|| src.clone())?;
    let list: ShotList = serde_json::from_str(&text).with_context(|| format!("shot: {src}"))?;
    let cams = track(&list)?;
    let frames = cams.len();
    let lines = match get("--into") {
        Some(p) => merge(read_jsonl(&p)?, cams)?,
        None => cams,
    };
    let mut s = String::new();
    for v in &lines {
        s.push_str(&serde_json::to_string(v)?);
        s.push('\n');
    }
    if let Some(d) = std::path::Path::new(&out).parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d).with_context(|| format!("create {}", d.display()))?;
    }
    std::fs::write(&out, s).with_context(|| out.clone())?;
    eprintln!("{}", json!({"ev": "done", "shots": list.shots.len(), "cam_frames": frames, "lines": lines.len(), "out": out}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(v: Value) -> ShotList {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn dolly_hits_both_ends_and_shots_follow_on() {
        let l = list(json!({"shots": [
            {"kind": "dolly", "frames": 5, "from": [0, -5, 1], "to": [0, -2, 1], "target": [0, 0, 1]},
            {"kind": "static", "frames": 2, "pos": [3, 0, 1], "target": [0, 0, 1], "lens": 85}
        ]}));
        let t = track(&l).unwrap();
        assert_eq!(t.len(), 7);
        assert_eq!(t[0]["f"], 1);
        assert_eq!(t[0]["cam"]["pos"], json!([0.0, -5.0, 1.0]));
        assert_eq!(t[4]["cam"]["pos"], json!([0.0, -2.0, 1.0]));
        assert_eq!(t[5]["f"], 6);
        assert_eq!(t[5]["cam"]["lens"], json!(85.0));
    }

    #[test]
    fn orbit_keeps_radius_and_height() {
        let l = list(json!({"shots": [
            {"kind": "orbit", "frames": 9, "center": [1, 1, 0], "radius": 4, "height": 2, "start_deg": 0, "sweep_deg": 180, "ease": "linear"}
        ]}));
        let s = &l.shots[0];
        for k in 0..9 {
            let c = s.eval(k, 24.0);
            assert!(((c.pos[0] - 1.0).hypot(c.pos[1] - 1.0) - 4.0).abs() < 1e-9);
            assert!((c.pos[2] - 2.0).abs() < 1e-12);
            assert_eq!(c.target, [1.0, 1.0, 0.0]);
        }
        let end = s.eval(8, 24.0);
        assert!((end.pos[0] + 3.0).abs() < 1e-9 && (end.pos[1] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn dolly_zoom_keeps_subject_size() {
        let l = list(json!({"shots": [
            {"kind": "dolly_zoom", "frames": 10, "from": [0, -8, 1], "to": [0, -2, 1], "target": [0, 0, 1], "lens": 24}
        ]}));
        let s = &l.shots[0];
        for k in 0..10 {
            let c = s.eval(k, 24.0);
            // On-screen size of the subject ∝ lens / distance.
            let ratio = c.lens / dist(c.pos, c.target);
            assert!((ratio - 24.0 / 8.0).abs() < 1e-9, "k={k} ratio={ratio}");
        }
        // Dolly in, zoom out: 2 m from the subject the 24 mm lens has widened to 6 mm.
        assert!((s.eval(9, 24.0).lens - 6.0).abs() < 1e-9);
    }

    #[test]
    fn handheld_is_deterministic_small_and_moving() {
        let l = list(json!({"shots": [
            {"kind": "handheld", "frames": 48, "pos": [0, -4, 1.6], "target": [0, 0, 1.2], "shake": {"amp": 0.03, "seed": 3}}
        ]}));
        let a = track(&l).unwrap();
        let b = track(&l).unwrap();
        assert_eq!(a, b);
        let s = &l.shots[0];
        let mut moved = 0.0f64;
        for k in 0..48 {
            let c = s.eval(k, 24.0);
            let d = dist(c.pos, [0.0, -4.0, 1.6]);
            assert!(d <= 0.03 * 3f64.sqrt() + 1e-9, "k={k} d={d}");
            moved = moved.max(d);
        }
        assert!(moved > 0.005, "the camera barely moves: {moved}");
        let other = list(json!({"shots": [
            {"kind": "handheld", "frames": 48, "pos": [0, -4, 1.6], "target": [0, 0, 1.2], "shake": {"amp": 0.03, "seed": 4}}
        ]}));
        assert_ne!(track(&other).unwrap(), a);
    }

    #[test]
    fn validation_names_missing_fields() {
        let l = list(json!({"shots": [{"kind": "dolly", "frames": 4, "from": [0, 0, 0], "target": [0, 1, 0]}]}));
        assert!(track(&l).unwrap_err().to_string().contains("\"to\""));
        let z = list(json!({"shots": [{"kind": "dolly_zoom", "frames": 4, "from": [0, 0, 0], "to": [0, 1, 0], "target": [0, 2, 0], "lens_to": 80}]}));
        assert!(track(&z).unwrap_err().to_string().contains("lens_to"));
        assert!(serde_json::from_value::<ShotList>(json!({"shots": [{"kind": "crane", "frames": 1}]})).is_err());
    }

    #[test]
    fn merge_replaces_cam_and_adds_frames() {
        let existing = vec![json!({"f": 2, "set": {"ball": {"loc": [0, 0, 1]}}, "cam": {"pos": [9, 9, 9], "target": [0, 0, 0]}}), json!({"f": 10})];
        let t = track(&list(json!({"start": 1, "shots": [{"kind": "static", "frames": 3, "pos": [0, -3, 1], "target": [0, 0, 1]}]}))).unwrap();
        let m = merge(existing, t).unwrap();
        let fs: Vec<i64> = m.iter().map(|l| l["f"].as_i64().unwrap()).collect();
        assert_eq!(fs, [1, 2, 3, 10]);
        assert_eq!(m[1]["cam"]["pos"], json!([0.0, -3.0, 1.0]));
        assert_eq!(m[1]["set"]["ball"]["loc"], json!([0, 0, 1]));
        assert!(m[3].get("cam").is_none());
    }

    #[test]
    fn shot_supports_ramp_and_expressive_easings() {
        let l = list(json!({"shots": [
            {"kind": "dolly", "frames": 21, "from": [0, -10, 1], "to": [0, 0, 1], "target": [0, 5, 1], "ease": "ramp", "ramp": 0.14},
            {"kind": "dolly", "frames": 11, "from": [0, 0, 1], "to": [5, 0, 1], "target": [0, 5, 1], "ease": "back_out"}
        ]}));
        let s0 = &l.shots[0];
        assert!((s0.eval(0, 24.0).pos[1] - (-10.0)).abs() < 1e-9);
        assert!((s0.eval(10, 24.0).pos[1] - (-5.0)).abs() < 1e-9);
        assert!(s0.eval(20, 24.0).pos[1].abs() < 1e-9);
        // Constant cruise velocity on middle frames
        let v1 = s0.eval(10, 24.0).pos[1] - s0.eval(9, 24.0).pos[1];
        let v2 = s0.eval(13, 24.0).pos[1] - s0.eval(12, 24.0).pos[1];
        assert!((v1 - v2).abs() < 1e-9, "v1={v1} v2={v2}");
        // back_out overshoots past x = 5.0 before settling at frame 10
        let s1 = &l.shots[1];
        assert!(s1.eval(8, 24.0).pos[0] > 5.0);
        assert!((s1.eval(10, 24.0).pos[0] - 5.0).abs() < 1e-9);
    }
}
