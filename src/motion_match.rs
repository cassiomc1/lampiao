//! `lampiao tween … --library walk.bvh,jump.glb`: example-based in-betweening. The spline in-betweens say where
//! each bone goes between two key poses; the library says how a real motion gets there. For every gap between
//! a character's key poses, the window of a library clip whose start pose and whose change of pose (per bone, in
//! bone space) best match the two keys is found (nearest neighbour over every clip, start frame and a time warp
//! of 0.6–1.6× the gap), and its detail — the clip's motion minus its own straight interpolation between the
//! window's ends — is layered on the spline. The detail is the identity at both ends, so every key is still hit
//! exactly; overlap, arcs and anticipation come from the capture instead of the curve.
//!
//! This is nearest-neighbour motion matching over the given clips, not a trained network: it can only reuse motion
//! that is in the library. Bones are matched by name (case, `mixamorig:`-style prefixes and punctuation
//! ignored), and poses are compared as rotations relative to each skeleton's rest — clips of the same skeleton (or
//! one with the same bone axes) transfer best. A gap whose best window still differs by more than `max_angle` (mean
//! per bone) keeps its plain spline and is reported.

use crate::anim::Rig;
use anyhow::{Context, Result};
use glam::{EulerRot, Quat};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// One library clip sampled at the scene's frame rate: per frame, per normalized bone name, the rotation relative
/// to the bone's rest.
pub struct Clip {
    pub name: String,
    pub frames: Vec<HashMap<String, Quat>>,
}

pub fn norm(name: &str) -> String {
    let n = name.rsplit(':').next().unwrap_or(name);
    n.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

/// Every animation of a rig as clips.
pub fn clips_of(rig: &Rig, file: &str, fps: f32) -> Vec<Clip> {
    let mut out = Vec::new();
    for a in &rig.anims {
        let n = ((a.dur * fps).round() as usize + 1).max(2);
        let frames = (0..n)
            .map(|k| {
                let t = k as f32 / fps;
                rig.nodes
                    .iter()
                    .enumerate()
                    .map(|(i, nd)| (norm(&nd.name), (nd.r.inverse() * rig.local_rot(a, i, t)).normalize()))
                    .collect()
            })
            .collect();
        out.push(Clip { name: format!("{file}#{}", a.name), frames });
    }
    out
}

pub fn load_library(paths: &[String], fps: f32) -> Result<Vec<Clip>> {
    let mut out = Vec::new();
    for p in paths {
        let rig = if p.to_ascii_lowercase().ends_with(".bvh") {
            crate::bvh::load(p)?
        } else {
            crate::geom::load_glb(p)?.rig.with_context(|| format!("{p}: no skeleton or animation"))?
        };
        let c = clips_of(&rig, p, fps);
        anyhow::ensure!(!c.is_empty(), "{p}: no animation");
        out.extend(c);
    }
    Ok(out)
}

fn ang(a: Quat, b: Quat) -> f32 {
    a.angle_between(b)
}

/// The clip's rotation of `bone` at a fractional frame.
fn at(c: &Clip, bone: &str, x: f32) -> Quat {
    let k = (x.floor() as usize).min(c.frames.len() - 1);
    let k2 = (k + 1).min(c.frames.len() - 1);
    let u = x - k as f32;
    let (a, b) = (c.frames[k].get(bone).copied().unwrap_or(Quat::IDENTITY), c.frames[k2].get(bone).copied().unwrap_or(Quat::IDENTITY));
    a.slerp(b, u)
}

struct Best {
    clip: usize,
    start: f32,
    len: f32,
    err: f32,
}

/// The library window that best matches key poses A → B (per bone, rest-relative) over `n` frames.
fn best_window(lib: &[Clip], a: &BTreeMap<String, Quat>, b: &BTreeMap<String, Quat>, n: f32) -> Option<Best> {
    let bones: Vec<&String> = a.keys().filter(|k| b.contains_key(*k)).collect();
    let mut best: Option<Best> = None;
    for (ci, c) in lib.iter().enumerate() {
        let known: Vec<&String> = bones.iter().copied().filter(|k| c.frames[0].contains_key(*k)).collect();
        if known.is_empty() {
            continue;
        }
        let last = (c.frames.len() - 1) as f32;
        for w in [0.6f32, 0.8, 1.0, 1.25, 1.6] {
            let len = (n * w).round().max(1.0);
            if len > last {
                continue;
            }
            let mut s = 0.0f32;
            while s + len <= last + 1e-3 {
                let mut e = 0.0;
                for k in &known {
                    let (p0, p1) = (at(c, k, s), at(c, k, s + len));
                    let (ka, kb) = (a[*k], b[*k]);
                    // same change of pose in bone space, from a similar pose
                    e += ang(p0.inverse() * p1, ka.inverse() * kb).powi(2) + 0.25 * ang(p0, ka).powi(2);
                }
                // bones the clip does not have count as a full miss
                let err = ((e + (bones.len() - known.len()) as f32 * std::f32::consts::PI.powi(2)) / bones.len() as f32).sqrt();
                if best.as_ref().map_or(true, |x| err < x.err) {
                    best = Some(Best { clip: ci, start: s, len, err });
                }
                s += 1.0;
            }
        }
    }
    best
}

fn euler(v: &Value) -> Option<Quat> {
    let a = v.as_array()?;
    let f = |i: usize| a.get(i).and_then(|x| x.as_f64()).map(|x| x as f32);
    Some(Quat::from_euler(EulerRot::XYZ, f(0)?, f(1)?, f(2)?))
}

/// Layers library detail over the spline in-betweens of every character's bone rotations
/// (`set.<obj>.bones.<bone>.rot`). `keys`: the key lines; `dense`: the tweened lines (changed in place).
pub fn stylize(keys: &[Value], dense: &mut [Value], lib: &[Clip], max_angle: f32) -> Vec<Value> {
    // the key frames of each object's bones, and which bones each key sets
    let mut objs: BTreeMap<String, BTreeMap<i64, BTreeMap<String, (String, Quat)>>> = BTreeMap::new();
    for l in keys {
        let Some(f) = l.get("f").and_then(|x| x.as_i64()) else { continue };
        let Some(set) = l.get("set").and_then(|x| x.as_object()) else { continue };
        for (o, d) in set {
            let Some(bones) = d.get("bones").and_then(|x| x.as_object()) else { continue };
            for (b, p) in bones {
                if let Some(q) = p.get("rot").and_then(euler) {
                    objs.entry(o.clone()).or_default().entry(f).or_default().insert(norm(b), (b.clone(), q));
                }
            }
        }
    }
    let row: HashMap<i64, usize> = dense.iter().enumerate().filter_map(|(i, l)| Some((l.get("f")?.as_i64()?, i))).collect();
    let mut report = Vec::new();
    for (o, kf) in &objs {
        let frames: Vec<i64> = kf.keys().copied().collect();
        for w in frames.windows(2) {
            let (fa, fb) = (w[0], w[1]);
            if fb - fa < 2 {
                continue;
            }
            let a: BTreeMap<String, Quat> = kf[&fa].iter().map(|(k, v)| (k.clone(), v.1)).collect();
            let b: BTreeMap<String, Quat> = kf[&fb].iter().map(|(k, v)| (k.clone(), v.1)).collect();
            let n = (fb - fa) as f32;
            let Some(best) = best_window(lib, &a, &b, n) else {
                report.push(json!({"object": o, "from": fa, "to": fb, "matched": false, "why": "no library clip shares these bones"}));
                continue;
            };
            let deg = best.err.to_degrees();
            if best.err > max_angle {
                report.push(json!({"object": o, "from": fa, "to": fb, "matched": false, "clip": lib[best.clip].name, "error_deg": (deg as f64 * 10.0).round() / 10.0, "why": "nearest window too far from the keys (spline kept)"}));
                continue;
            }
            let c = &lib[best.clip];
            let names: BTreeSet<(String, String)> = kf[&fa].iter().filter(|(k, _)| kf[&fb].contains_key(*k) && c.frames[0].contains_key(*k)).map(|(k, v)| (k.clone(), v.0.clone())).collect();
            for f in fa + 1..fb {
                let Some(&ri) = row.get(&f) else { continue };
                let u = (f - fa) as f32 / n;
                for (nb, bone) in &names {
                    let (p0, p1) = (at(c, nb, best.start), at(c, nb, best.start + best.len));
                    let straight = p0 * Quat::IDENTITY.slerp(p0.inverse() * p1, u);
                    let detail = (straight.inverse() * at(c, nb, best.start + best.len * u)).normalize();
                    let line = &mut dense[ri];
                    let Some(rot) = line.pointer_mut(&format!("/set/{}/bones/{}/rot", esc(o), esc(bone))) else { continue };
                    let Some(q) = euler(rot) else { continue };
                    let (x, y, z) = (q * detail).normalize().to_euler(EulerRot::XYZ);
                    let r = |v: f32| ((v as f64) * 1e6).round() / 1e6;
                    *rot = json!([r(x), r(y), r(z)]);
                }
            }
            report.push(json!({"object": o, "from": fa, "to": fb, "matched": true, "clip": c.name, "start": best.start, "frames": best.len, "error_deg": (deg as f64 * 10.0).round() / 10.0, "bones": names.len()}));
        }
    }
    report
}

fn esc(s: &str) -> String {
    s.replace('~', "~0").replace('/', "~1")
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    /// A library of one bone swinging 0 → 1 rad about X with a sideways wobble about Z that peaks mid-way.
    fn lib() -> Vec<Clip> {
        let frames = (0..=20)
            .map(|k| {
                let u = k as f32 / 20.0;
                let q = Quat::from_rotation_x(u) * Quat::from_rotation_z(0.4 * (u * std::f32::consts::PI).sin());
                [("arm".to_string(), q)].into_iter().collect()
            })
            .collect();
        vec![Clip { name: "swing".into(), frames }]
    }

    #[test]
    fn library_detail_keeps_the_keys_and_adds_the_captured_arc() {
        let keys = vec![
            json!({"f": 1, "set": {"0": {"bones": {"mixamorig:Arm": {"rot": [0.0, 0.0, 0.0]}}}}}),
            json!({"f": 21, "set": {"0": {"bones": {"mixamorig:Arm": {"rot": [1.0, 0.0, 0.0]}}}}}),
        ];
        let mut dense = crate::tween::tween(&keys, crate::tween::Ease::Linear, 0.0, 1).unwrap();
        let rep = stylize(&keys, &mut dense, &lib(), 0.5);
        assert_eq!(rep[0]["matched"], true, "{rep:?}");
        let rot = |f: i64| {
            let v = &dense.iter().find(|l| l["f"] == f).unwrap()["set"]["0"]["bones"]["mixamorig:Arm"]["rot"];
            Vec3::new(v[0].as_f64().unwrap() as f32, v[1].as_f64().unwrap() as f32, v[2].as_f64().unwrap() as f32)
        };
        // keys untouched
        assert!(rot(1).length() < 1e-6 && (rot(21) - Vec3::X).length() < 1e-6);
        // mid-way: the spline alone would be (0.5, 0, 0); the captured wobble adds ~0.4 rad about Z
        let mid = Quat::from_euler(EulerRot::XYZ, rot(11).x, rot(11).y, rot(11).z);
        let want = Quat::from_rotation_x(0.5) * Quat::from_rotation_z(0.4);
        assert!(mid.angle_between(want) < 0.05, "{:?}", rot(11));
    }

    #[test]
    fn keys_the_library_cannot_reach_keep_the_spline() {
        let keys = vec![
            json!({"f": 1, "set": {"0": {"bones": {"arm": {"rot": [0.0, 0.0, 0.0]}}}}}),
            json!({"f": 11, "set": {"0": {"bones": {"arm": {"rot": [0.0, 2.5, 0.0]}}}}}),
        ];
        let mut dense = crate::tween::tween(&keys, crate::tween::Ease::Linear, 0.0, 1).unwrap();
        let before = dense.clone();
        let rep = stylize(&keys, &mut dense, &lib(), 0.3);
        assert_eq!(rep[0]["matched"], false);
        assert_eq!(dense, before);
    }
}
