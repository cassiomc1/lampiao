//! `lampiao tween <frames.jsonl> --out <dense.jsonl> [--ease monotone|catmull|linear|smooth] [--favor F] [--step N]`:
//! in-betweens for key poses. An agent writes only the key frames (any number or numeric array in a line:
//! `set.<obj>.loc`, bone rotations, `cam.fov`, material values, `t`, …) and this fills every frame between the
//! first and last key of each value, so the motion no longer jumps from one key to the next.
//!
//! - `monotone` (default): cubic through the keys with Fritsch–Carlson tangents per component — smooth, and it
//!   never overshoots a key (a hold stays a hold);
//! - `catmull`: Catmull–Rom through the keys (non-uniform times), may overshoot like a classic spline;
//! - `linear`, `smooth` (smoothstep per segment: eases in and out of every key);
//! - `--favor F` (−1..1) biases each segment's timing towards its next key (F > 0) or the previous one (F < 0), the
//!   animator's "favoring" of a breakdown.
//! - `--library a.bvh,b.glb [--fps 24] [--max-angle 30]`: example-based in-betweening of bone rotations — the
//!   nearest matching window of the library clips adds its captured motion detail on top of the spline, keys
//!   still exact (see `motion_match.rs`); the report goes in the `done` event. `--model mlp [--epochs 30]` trains a
//!   small neural network on the library instead and predicts the detail from the two keys (`neural_tween.rs`).
//! Values that are not numbers (names, strings, booleans) and the per-frame fields `width`, `height`, `skip`, `out`
//! are left in their own lines; frames.jsonl changes persist, so they still hold. Euler angles are interpolated per
//! component.

use anyhow::{bail, ensure, Context, Result};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Ease {
    Monotone,
    Catmull,
    Linear,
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
    pub fn parse(s: &str) -> Result<Ease> {
        Ok(match s {
            "monotone" => Ease::Monotone,
            "catmull" => Ease::Catmull,
            "linear" => Ease::Linear,
            "smooth" => Ease::Smooth,
            "elastic_in" => Ease::ElasticIn,
            "elastic_out" => Ease::ElasticOut,
            "elastic_in_out" => Ease::ElasticInOut,
            "back_in" => Ease::BackIn,
            "back_out" => Ease::BackOut,
            "back_in_out" => Ease::BackInOut,
            "ramp" => Ease::Ramp,
            o => bail!("tween: --ease {o} unknown (monotone|catmull|linear|smooth|elastic_in|elastic_out|elastic_in_out|back_in|back_out|back_in_out|ramp)"),
        })
    }
}

/// A numeric leaf: its JSON path (keys) and its keys (frame, components).
type Track = (Vec<String>, Vec<(i64, Vec<f64>)>);

fn numeric(v: &Value) -> Option<Vec<f64>> {
    match v {
        Value::Number(n) => n.as_f64().map(|x| vec![x]),
        Value::Array(a) if !a.is_empty() => a.iter().map(|x| x.as_f64()).collect(),
        _ => None,
    }
}

fn collect(v: &Value, path: &mut Vec<String>, f: i64, out: &mut BTreeMap<Vec<String>, Vec<(i64, Vec<f64>)>>) {
    if let Some(x) = numeric(v) {
        out.entry(path.clone()).or_default().push((f, x));
        return;
    }
    if let Value::Object(o) = v {
        for (k, c) in o {
            path.push(k.clone());
            collect(c, path, f, out);
            path.pop();
        }
    }
}

fn set_path(root: &mut Map<String, Value>, path: &[String], v: Value) {
    let mut cur = root;
    for k in &path[..path.len() - 1] {
        let e = cur.entry(k.clone()).or_insert_with(|| Value::Object(Map::new()));
        if !e.is_object() {
            return;
        }
        cur = e.as_object_mut().unwrap();
    }
    cur.entry(path[path.len() - 1].clone()).or_insert(v);
}

/// Fritsch–Carlson tangents (per component) at each key.
fn monotone_tangents(keys: &[(f64, f64)]) -> Vec<f64> {
    let n = keys.len();
    let d: Vec<f64> = (0..n - 1).map(|i| (keys[i + 1].1 - keys[i].1) / (keys[i + 1].0 - keys[i].0)).collect();
    let mut m = vec![0.0; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for i in 1..n - 1 {
        m[i] = if d[i - 1] * d[i] <= 0.0 { 0.0 } else { (d[i - 1] + d[i]) / 2.0 };
    }
    for i in 0..n - 1 {
        if d[i] == 0.0 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
            continue;
        }
        let (a, b) = (m[i] / d[i], m[i + 1] / d[i]);
        let s = a * a + b * b;
        if s > 9.0 {
            let t = 3.0 / s.sqrt();
            m[i] = t * a * d[i];
            m[i + 1] = t * b * d[i];
        }
    }
    m
}

fn catmull_tangents(keys: &[(f64, f64)]) -> Vec<f64> {
    let n = keys.len();
    (0..n)
        .map(|i| {
            let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
            if a == b {
                0.0
            } else {
                (keys[b].1 - keys[a].1) / (keys[b].0 - keys[a].0)
            }
        })
        .collect()
}

/// Value of one component at time `t` between the keys.
fn eval(keys: &[(f64, f64)], tan: &[f64], ease: Ease, favor: f64, ramp_r: f64, t: f64) -> f64 {
    let i = keys.partition_point(|k| k.0 <= t).clamp(1, keys.len() - 1) - 1;
    let ((t0, y0), (t1, y1)) = (keys[i], keys[i + 1]);
    let h = t1 - t0;
    let mut u = ((t - t0) / h).clamp(0.0, 1.0);
    // favoring: u + F·u·(1 − u) keeps both ends and leans the middle towards a key
    u = (u + favor * u * (1.0 - u)).clamp(0.0, 1.0);
    match ease {
        Ease::Linear => y0 + (y1 - y0) * u,
        Ease::Smooth => y0 + (y1 - y0) * u * u * (3.0 - 2.0 * u),
        Ease::ElasticIn => y0 + (y1 - y0) * crate::anim::ease_elastic_in(u),
        Ease::ElasticOut => y0 + (y1 - y0) * crate::anim::ease_elastic_out(u),
        Ease::ElasticInOut => y0 + (y1 - y0) * crate::anim::ease_elastic_in_out(u),
        Ease::BackIn => y0 + (y1 - y0) * crate::anim::ease_back_in(u),
        Ease::BackOut => y0 + (y1 - y0) * crate::anim::ease_back_out(u),
        Ease::BackInOut => y0 + (y1 - y0) * crate::anim::ease_back_in_out(u),
        Ease::Ramp => y0 + (y1 - y0) * crate::anim::trapezoidal_ramp(u, ramp_r),
        Ease::Monotone | Ease::Catmull => {
            let (u2, u3) = (u * u, u * u * u);
            let (h00, h10, h01, h11) = (2.0 * u3 - 3.0 * u2 + 1.0, u3 - 2.0 * u2 + u, -2.0 * u3 + 3.0 * u2, u3 - u2);
            h00 * y0 + h10 * h * tan[i] + h01 * y1 + h11 * h * tan[i + 1]
        }
    }
}

/// Dense frames from key lines. `step` writes every N-th in-between frame (keys are always kept).
#[allow(dead_code)]
pub fn tween(lines: &[Value], ease: Ease, favor: f64, step: i64) -> Result<Vec<Value>> {
    tween_with_ramp(lines, ease, favor, step, crate::anim::DEFAULT_RAMP_FRACTION)
}

/// Same as `tween`, with an explicit trapezoidal ramp fraction `ramp_r` in `[0, 0.5]` for `Ease::Ramp`.
pub fn tween_with_ramp(lines: &[Value], ease: Ease, favor: f64, step: i64, ramp_r: f64) -> Result<Vec<Value>> {
    ensure!(step >= 1, "tween: --step must be ≥ 1");
    ensure!((-1.0..=1.0).contains(&favor), "tween: --favor must be within −1..1");
    ensure!((0.0..=0.5).contains(&ramp_r) && ramp_r.is_finite(), "tween: --ramp must be within 0..0.5");
    let mut by_f: BTreeMap<i64, Map<String, Value>> = BTreeMap::new();
    let mut tracks: BTreeMap<Vec<String>, Vec<(i64, Vec<f64>)>> = BTreeMap::new();
    for (ln, v) in lines.iter().enumerate() {
        let o = v.as_object().with_context(|| format!("tween: line {} is not a JSON object", ln + 1))?;
        let f = o.get("f").and_then(|x| x.as_i64()).with_context(|| format!("tween: line {} has no integer \"f\"", ln + 1))?;
        ensure!(!by_f.contains_key(&f), "tween: frame {f} appears twice");
        let mut path = Vec::new();
        for (k, c) in o {
            // per-frame fields (covers, skipped frames) are not motion
            if matches!(k.as_str(), "f" | "out" | "width" | "height" | "skip") {
                continue;
            }
            path.push(k.clone());
            collect(c, &mut path, f, &mut tracks);
            path.pop();
        }
        by_f.insert(f, o.clone());
    }
    let (Some(&first), Some(&last)) = (by_f.keys().next(), by_f.keys().last()) else { return Ok(Vec::new()) };
    let tracks: Vec<Track> = tracks.into_iter().filter(|(_, k)| k.len() >= 2 && k.windows(2).all(|w| w[0].1.len() == w[1].1.len())).collect();
    let mut out = Vec::new();
    for f in first..=last {
        let is_key = by_f.contains_key(&f);
        if !is_key && (f - first) % step != 0 {
            continue;
        }
        let mut line = by_f.get(&f).cloned().unwrap_or_default();
        line.insert("f".into(), Value::from(f));
        for (path, keys) in &tracks {
            let (k0, k1) = (keys[0].0, keys[keys.len() - 1].0);
            if f <= k0 || f >= k1 || keys.iter().any(|k| k.0 == f) {
                continue;
            }
            // `t` keeps its time base: always linear, never favored
            let (e, fav) = if path.len() == 1 && path[0] == "t" { (Ease::Linear, 0.0) } else { (ease, favor) };
            let dim = keys[0].1.len();
            let vals: Vec<f64> = (0..dim)
                .map(|c| {
                    let kc: Vec<(f64, f64)> = keys.iter().map(|(t, v)| (*t as f64, v[c])).collect();
                    let tan = match e {
                        Ease::Monotone => monotone_tangents(&kc),
                        Ease::Catmull => catmull_tangents(&kc),
                        _ => vec![0.0; kc.len()],
                    };
                    eval(&kc, &tan, e, fav, ramp_r, f as f64)
                })
                .collect();
            let round = |x: f64| (x * 1e6).round() / 1e6;
            let was_scalar = lines.iter().find_map(|l| {
                let mut cur = l;
                for k in path {
                    cur = cur.get(k)?;
                }
                Some(cur.is_number())
            });
            let v = if was_scalar == Some(true) { Value::from(round(vals[0])) } else { Value::from(vals.into_iter().map(round).collect::<Vec<_>>()) };
            set_path(&mut line, path, v);
        }
        out.push(Value::Object(line));
    }
    Ok(out)
}

pub fn run_cli(a: &[String]) -> Result<()> {
    let src = a.get(2).filter(|x| !x.starts_with("--")).context("tween: missing frames.jsonl")?;
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    let out = get("--out").context("tween: missing --out <dense.jsonl>")?;
    let ease = Ease::parse(&get("--ease").unwrap_or_else(|| "monotone".into()))?;
    let favor: f64 = get("--favor").map(|s| s.parse().with_context(|| format!("--favor {s}"))).transpose()?.unwrap_or(0.0);
    let step: i64 = get("--step").map(|s| s.parse().with_context(|| format!("--step {s}"))).transpose()?.unwrap_or(1);
    let ramp_r: f64 = get("--ramp").map(|s| s.parse().with_context(|| format!("--ramp {s}"))).transpose()?.unwrap_or(crate::anim::DEFAULT_RAMP_FRACTION);
    let text = std::fs::read_to_string(src).with_context(|| src.clone())?;
    let lines: Vec<Value> = text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| serde_json::from_str(l).with_context(|| format!("{src}:{}", i + 1)))
        .collect::<Result<_>>()?;
    let keys = lines.len();
    let mut dense = tween_with_ramp(&lines, ease, favor, step, ramp_r)?;
    let mut matched = Value::Null;
    if let Some(l) = get("--library") {
        let fps: f32 = get("--fps").map(|s| s.parse().with_context(|| format!("--fps {s}"))).transpose()?.unwrap_or(24.0);
        let max: f32 = get("--max-angle").map(|s| s.parse().with_context(|| format!("--max-angle {s}"))).transpose()?.unwrap_or(30.0);
        let paths: Vec<String> = l.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
        let lib = crate::motion_match::load_library(&paths, fps)?;
        matched = match get("--model").as_deref() {
            None | Some("nearest") => Value::from(crate::motion_match::stylize(&lines, &mut dense, &lib, max.to_radians())),
            Some("mlp") => {
                let epochs: usize = get("--epochs").map(|s| s.parse().with_context(|| format!("--epochs {s}"))).transpose()?.unwrap_or(30);
                Value::from(crate::neural_tween::stylize(&lines, &mut dense, &lib, epochs))
            }
            Some(o) => bail!("tween: --model \"{o}\" unknown (nearest|mlp)"),
        };
    }
    let mut s = String::new();
    for v in &dense {
        s.push_str(&serde_json::to_string(v)?);
        s.push('\n');
    }
    std::fs::write(&out, s).with_context(|| out.clone())?;
    eprintln!("{}", serde_json::json!({"ev": "done", "keys": keys, "frames": dense.len(), "out": out, "library": matched}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn at(v: &[Value], f: i64, path: &[&str]) -> Value {
        let mut cur = v.iter().find(|l| l["f"] == f).unwrap();
        for k in path {
            cur = &cur[*k];
        }
        cur.clone()
    }

    #[test]
    fn fills_frames_between_keys_and_keeps_keys() {
        let keys = vec![
            json!({"f": 1, "set": {"0": {"loc": [0, 0, 0]}}, "cam": {"fov": 40}}),
            json!({"f": 5, "set": {"0": {"loc": [4, 0, 0], "hide": false}}}),
            json!({"f": 9, "set": {"0": {"loc": [4, 0, 2]}}, "cam": {"fov": 60}}),
        ];
        let d = tween(&keys, Ease::Linear, 0.0, 1).unwrap();
        assert_eq!(d.len(), 9);
        assert_eq!(at(&d, 3, &["set", "0", "loc"]), json!([2.0, 0.0, 0.0]));
        assert_eq!(at(&d, 7, &["set", "0", "loc"]), json!([4.0, 0.0, 1.0]));
        // a scalar stays a scalar; fov spans its own keys 1..9
        assert_eq!(at(&d, 5, &["cam", "fov"]), json!(50.0));
        // the key line is untouched, non-numeric values stay where they were
        assert_eq!(at(&d, 5, &["set", "0", "hide"]), json!(false));
        assert_eq!(at(&d, 4, &["set", "0", "hide"]), Value::Null);
        // cover sizes are per frame, never interpolated
        let covers = vec![json!({"f": 1, "width": 1080, "x": 0}), json!({"f": 3, "width": 1920, "x": 2})];
        let c = tween(&covers, Ease::Linear, 0.0, 1).unwrap();
        assert_eq!(at(&c, 2, &["width"]), Value::Null);
        assert_eq!(at(&c, 2, &["x"]), json!(1.0));
    }

    #[test]
    fn monotone_never_overshoots_a_hold_and_catmull_does() {
        let keys = vec![json!({"f": 0, "x": 0}), json!({"f": 10, "x": 1}), json!({"f": 20, "x": 1}), json!({"f": 30, "x": 0})];
        let m = tween(&keys, Ease::Monotone, 0.0, 1).unwrap();
        let c = tween(&keys, Ease::Catmull, 0.0, 1).unwrap();
        let max = |v: &[Value]| v.iter().map(|l| l["x"].as_f64().unwrap()).fold(f64::MIN, f64::max);
        assert!(max(&m) <= 1.0 + 1e-9, "monotone overshoot {}", max(&m));
        assert!(max(&c) > 1.01, "catmull should overshoot the hold: {}", max(&c));
        // eases out of and into the hold: slow near the keys
        let x = |f: i64| at(&m, f, &["x"]).as_f64().unwrap();
        assert!(x(9) > 0.9 && x(1) < 0.2 && x(5) > 0.4);
    }

    #[test]
    fn favor_leans_towards_the_next_key_and_step_skips_inbetweens() {
        let keys = vec![json!({"f": 0, "x": 0}), json!({"f": 10, "x": 10})];
        let even = tween(&keys, Ease::Linear, 0.0, 1).unwrap();
        let fav = tween(&keys, Ease::Linear, 0.5, 1).unwrap();
        assert_eq!(at(&even, 5, &["x"]), json!(5.0));
        assert!(at(&fav, 5, &["x"]).as_f64().unwrap() > 6.0);
        let twos = tween(&keys, Ease::Linear, 0.0, 2).unwrap();
        assert_eq!(twos.len(), 6);
        assert!(tween(&keys, Ease::Linear, 2.0, 1).is_err());
    }

    #[test]
    fn expressive_easings_and_trapezoidal_ramp_work_in_tween() {
        let keys = vec![json!({"f": 0, "x": 0}), json!({"f": 20, "x": 10})];
        for name in ["elastic_in", "elastic_out", "elastic_in_out", "back_in", "back_out", "back_in_out", "ramp"] {
            let e = Ease::parse(name).unwrap();
            let d = tween(&keys, e, 0.0, 1).unwrap();
            assert_eq!(d.len(), 21);
            assert_eq!(at(&d, 0, &["x"]), json!(0));
            assert_eq!(at(&d, 20, &["x"]), json!(10));
        }
        let back_out = tween(&keys, Ease::BackOut, 0.0, 1).unwrap();
        assert!(at(&back_out, 16, &["x"]).as_f64().unwrap() > 10.0, "back_out overshoots");
        let ramp = tween_with_ramp(&keys, Ease::Ramp, 0.0, 1, 0.14).unwrap();
        assert!((at(&ramp, 10, &["x"]).as_f64().unwrap() - 5.0).abs() < 1e-4);
        // Constant cruise velocity in middle of ramp
        let dx1 = at(&ramp, 10, &["x"]).as_f64().unwrap() - at(&ramp, 9, &["x"]).as_f64().unwrap();
        let dx2 = at(&ramp, 12, &["x"]).as_f64().unwrap() - at(&ramp, 11, &["x"]).as_f64().unwrap();
        assert!((dx1 - dx2).abs() < 1e-4, "cruise dx1={dx1} dx2={dx2}");
    }
}
