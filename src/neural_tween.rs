//! `lampiao tween … --library clips --model mlp`: learned in-betweening. A small neural network (MLP, two tanh
//! hidden layers, Adam) is trained at run time on windows cut from the library clips to predict, from a gap's
//! start pose, its change of pose and the phase u ∈ (0,1), the motion detail at u — the clip's rotation minus its
//! straight interpolation between the window's ends, per bone, as a rotation vector. At tween time the two key
//! poses go in and the predicted detail is layered on the spline in-between. The output is multiplied by sin(πu),
//! so the detail is exactly zero on the keys: every key is still hit exactly.
//!
//! Unlike the nearest-neighbour mode it interpolates between the examples (a gap need not appear in any clip),
//! but it only knows the motion in the clips it is given: there is no pretrained model. Training is seeded and
//! single-threaded, so the same keys and library give the same frames. Bones are matched by name like in
//! `motion_match.rs`.

use crate::motion_match::Clip;
use glam::{EulerRot, Quat, Vec3};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

fn log(q: Quat) -> Vec3 {
    let q = if q.w < 0.0 { -q } else { q };
    let (axis, ang) = q.to_axis_angle();
    if ang.abs() < 1e-7 { Vec3::ZERO } else { axis * ang }
}

fn exp(v: Vec3) -> Quat {
    let a = v.length();
    if a < 1e-7 { Quat::IDENTITY } else { Quat::from_axis_angle(v / a, a) }
}

/// xorshift64*: a deterministic generator for weights and batches.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let (a, b) = (self.next().max(1e-7), self.next());
        (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() * n as f32) as usize).min(n - 1)
    }
}

/// Dense layer `out = W·x + b`, row-major W [out][in], with Adam moments.
struct Layer {
    w: Vec<f32>,
    b: Vec<f32>,
    n_in: usize,
    n_out: usize,
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
    gw: Vec<f32>,
    gb: Vec<f32>,
}

impl Layer {
    fn new(n_in: usize, n_out: usize, rng: &mut Rng, gain: f32) -> Layer {
        let s = gain / (n_in as f32).sqrt();
        let w = (0..n_in * n_out).map(|_| rng.normal() * s).collect();
        let z = |n: usize| vec![0.0; n];
        Layer { w, b: z(n_out), n_in, n_out, mw: z(n_in * n_out), vw: z(n_in * n_out), mb: z(n_out), vb: z(n_out), gw: z(n_in * n_out), gb: z(n_out) }
    }
    fn fwd(&self, x: &[f32], y: &mut [f32]) {
        for o in 0..self.n_out {
            let row = &self.w[o * self.n_in..(o + 1) * self.n_in];
            y[o] = self.b[o] + row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
        }
    }
    /// Accumulates gradients for one sample and returns dL/dx.
    fn back(&mut self, x: &[f32], dy: &[f32], dx: &mut [f32]) {
        dx.iter_mut().for_each(|v| *v = 0.0);
        for o in 0..self.n_out {
            let g = dy[o];
            if g == 0.0 {
                continue;
            }
            self.gb[o] += g;
            let base = o * self.n_in;
            for i in 0..self.n_in {
                self.gw[base + i] += g * x[i];
                dx[i] += g * self.w[base + i];
            }
        }
    }
    fn step(&mut self, lr: f32, t: i32, scale: f32) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        let upd = |p: &mut [f32], g: &mut [f32], m: &mut [f32], v: &mut [f32]| {
            for i in 0..p.len() {
                let gi = g[i] * scale;
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                p[i] -= lr * (m[i] / c1) / ((v[i] / c2).sqrt() + eps);
                g[i] = 0.0;
            }
        };
        upd(&mut self.w, &mut self.gw, &mut self.mw, &mut self.vw);
        upd(&mut self.b, &mut self.gb, &mut self.mb, &mut self.vb);
    }
}

/// The trained in-betweener for one set of bones.
pub struct Net {
    bones: Vec<String>,
    l: [Layer; 3],
    mean: Vec<f32>,
    std: Vec<f32>,
    pub rms_deg: f32,
    pub samples: usize,
}

fn features(bones: &[String], start: &HashMap<&str, Quat>, end: &HashMap<&str, Quat>, u: f32) -> Vec<f32> {
    let mut x = Vec::with_capacity(bones.len() * 6 + 2);
    for b in bones {
        let (a, e) = (start[b.as_str()], end[b.as_str()]);
        x.extend(log(a).to_array());
        x.extend(log(a.inverse() * e).to_array());
    }
    x.push(u * 2.0 - 1.0);
    x.push((std::f32::consts::PI * u).sin());
    x
}

fn at(c: &Clip, bone: &str, x: f32) -> Quat {
    let k = (x.floor() as usize).min(c.frames.len() - 1);
    let k2 = (k + 1).min(c.frames.len() - 1);
    let get = |i: usize| c.frames[i].get(bone).copied().unwrap_or(Quat::IDENTITY);
    get(k).slerp(get(k2), x - k as f32)
}

impl Net {
    fn forward(&self, x: &[f32], h1: &mut Vec<f32>, h2: &mut Vec<f32>, y: &mut Vec<f32>) {
        let xn: Vec<f32> = x.iter().zip(&self.mean).zip(&self.std).map(|((v, m), s)| (v - m) / s).collect();
        h1.resize(self.l[0].n_out, 0.0);
        h2.resize(self.l[1].n_out, 0.0);
        y.resize(self.l[2].n_out, 0.0);
        self.l[0].fwd(&xn, h1);
        h1.iter_mut().for_each(|v| *v = v.tanh());
        self.l[1].fwd(h1, h2);
        h2.iter_mut().for_each(|v| *v = v.tanh());
        self.l[2].fwd(h2, y);
    }

    /// Per bone, the detail rotation at phase u for a gap from `start` to `end` (rest-relative rotations).
    pub fn predict(&self, start: &HashMap<&str, Quat>, end: &HashMap<&str, Quat>, u: f32) -> Vec<(String, Quat)> {
        let x = features(&self.bones, start, end, u);
        let (mut h1, mut h2, mut y) = (Vec::new(), Vec::new(), Vec::new());
        self.forward(&x, &mut h1, &mut h2, &mut y);
        let env = (std::f32::consts::PI * u).sin();
        self.bones.iter().enumerate().map(|(i, b)| (b.clone(), exp(Vec3::new(y[i * 3], y[i * 3 + 1], y[i * 3 + 2]) * env))).collect()
    }

    /// Trains on windows of the clips (lengths 6–48 frames, every 2nd start, 7 phases each).
    pub fn train(lib: &[Clip], bones: &[String], epochs: usize, seed: u64) -> Option<Net> {
        let mut data: Vec<(Vec<f32>, Vec<f32>, f32)> = Vec::new();
        for c in lib {
            if !bones.iter().all(|b| c.frames[0].contains_key(b)) {
                continue;
            }
            let last = c.frames.len() - 1;
            for len in [6usize, 9, 12, 16, 24, 32, 48] {
                if len > last {
                    continue;
                }
                for s in (0..=last - len).step_by(2) {
                    let sm: HashMap<&str, Quat> = bones.iter().map(|b| (b.as_str(), c.frames[s][b])).collect();
                    let em: HashMap<&str, Quat> = bones.iter().map(|b| (b.as_str(), c.frames[s + len][b])).collect();
                    for k in 1..8 {
                        let u = k as f32 / 8.0;
                        let env = (std::f32::consts::PI * u).sin();
                        let mut y = Vec::with_capacity(bones.len() * 3);
                        for b in bones {
                            let (p0, p1) = (sm[b.as_str()], em[b.as_str()]);
                            let straight = p0 * Quat::IDENTITY.slerp(p0.inverse() * p1, u);
                            let d = log((straight.inverse() * at(c, b, s as f32 + len as f32 * u)).normalize());
                            y.extend((d / env).to_array());
                        }
                        data.push((features(bones, &sm, &em, u), y, env));
                    }
                }
            }
        }
        if data.is_empty() {
            return None;
        }
        let n_in = data[0].0.len();
        let n_out = bones.len() * 3;
        let mut mean = vec![0.0f32; n_in];
        let mut std = vec![0.0f32; n_in];
        for (x, _, _) in &data {
            for i in 0..n_in {
                mean[i] += x[i];
            }
        }
        mean.iter_mut().for_each(|m| *m /= data.len() as f32);
        for (x, _, _) in &data {
            for i in 0..n_in {
                std[i] += (x[i] - mean[i]).powi(2);
            }
        }
        std.iter_mut().for_each(|s| *s = (*s / data.len() as f32).sqrt().max(1e-3));
        let mut rng = Rng(seed | 1);
        let hid = 64;
        let mut net = Net {
            bones: bones.to_vec(),
            l: [Layer::new(n_in, hid, &mut rng, 1.0), Layer::new(hid, hid, &mut rng, 1.0), Layer::new(hid, n_out, &mut rng, 0.1)],
            mean,
            std,
            rms_deg: 0.0,
            samples: data.len(),
        };
        let batch = 32usize;
        let steps = (epochs * data.len() / batch).clamp(200, 20_000);
        let (mut h1, mut h2, mut y) = (Vec::new(), Vec::new(), Vec::new());
        let (mut d2, mut d1, mut d0) = (vec![0.0; hid], vec![0.0; hid], vec![0.0; n_in]);
        let mut xn = vec![0.0; n_in];
        for t in 1..=steps {
            for _ in 0..batch {
                let (x, target, env) = &data[rng.below(data.len())];
                net.forward(x, &mut h1, &mut h2, &mut y);
                for i in 0..n_in {
                    xn[i] = (x[i] - net.mean[i]) / net.std[i];
                }
                // loss on the enveloped output: (env·(y − target))²
                let dy: Vec<f32> = y.iter().zip(target).map(|(a, b)| 2.0 * env * env * (a - b)).collect();
                let h2c = h2.clone();
                net.l[2].back(&h2c, &dy, &mut d2);
                for i in 0..hid {
                    d2[i] *= 1.0 - h2[i] * h2[i];
                }
                let h1c = h1.clone();
                net.l[1].back(&h1c, &d2, &mut d1);
                for i in 0..hid {
                    d1[i] *= 1.0 - h1[i] * h1[i];
                }
                net.l[0].back(&xn, &d1, &mut d0);
            }
            let lr = 2e-3 * (1.0 - 0.9 * t as f32 / steps as f32);
            for l in net.l.iter_mut() {
                l.step(lr, t as i32, 1.0 / batch as f32);
            }
        }
        // fit on the training windows, as the mean angle error of the detail
        let mut se = 0.0f64;
        for (x, target, env) in &data {
            net.forward(x, &mut h1, &mut h2, &mut y);
            for i in 0..n_out {
                se += ((y[i] - target[i]) * env).powi(2) as f64;
            }
        }
        net.rms_deg = ((se / (data.len() * bones.len()) as f64).sqrt() as f32).to_degrees();
        Some(net)
    }
}

fn euler(v: &Value) -> Option<Quat> {
    let a = v.as_array()?;
    let f = |i: usize| a.get(i).and_then(|x| x.as_f64()).map(|x| x as f32);
    Some(Quat::from_euler(EulerRot::XYZ, f(0)?, f(1)?, f(2)?))
}

fn esc(s: &str) -> String {
    s.replace('~', "~0").replace('/', "~1")
}

/// Like `motion_match::stylize`, with the detail predicted by a network trained on the library.
pub fn stylize(keys: &[Value], dense: &mut [Value], lib: &[Clip], epochs: usize) -> Vec<Value> {
    let mut objs: BTreeMap<String, BTreeMap<i64, BTreeMap<String, (String, Quat)>>> = BTreeMap::new();
    for l in keys {
        let Some(f) = l.get("f").and_then(|x| x.as_i64()) else { continue };
        let Some(set) = l.get("set").and_then(|x| x.as_object()) else { continue };
        for (o, d) in set {
            let Some(bones) = d.get("bones").and_then(|x| x.as_object()) else { continue };
            for (b, p) in bones {
                if let Some(q) = p.get("rot").and_then(euler) {
                    objs.entry(o.clone()).or_default().entry(f).or_default().insert(crate::motion_match::norm(b), (b.clone(), q));
                }
            }
        }
    }
    let row: HashMap<i64, usize> = dense.iter().enumerate().filter_map(|(i, l)| Some((l.get("f")?.as_i64()?, i))).collect();
    let mut nets: BTreeMap<Vec<String>, Option<Net>> = BTreeMap::new();
    let mut report = Vec::new();
    for (o, kf) in &objs {
        let frames: Vec<i64> = kf.keys().copied().collect();
        for w in frames.windows(2) {
            let (fa, fb) = (w[0], w[1]);
            if fb - fa < 2 {
                continue;
            }
            // bones keyed at both ends that every clip of the library has
            let bones: Vec<String> = kf[&fa]
                .keys()
                .filter(|k| kf[&fb].contains_key(*k) && lib.iter().any(|c| c.frames[0].contains_key(*k)))
                .cloned()
                .collect();
            if bones.is_empty() {
                report.push(json!({"object": o, "from": fa, "to": fb, "learned": false, "why": "no library clip shares these bones"}));
                continue;
            }
            let net = nets.entry(bones.clone()).or_insert_with(|| Net::train(lib, &bones, epochs, 0x1a3b_5c7d));
            let Some(net) = net.as_ref() else {
                report.push(json!({"object": o, "from": fa, "to": fb, "learned": false, "why": "no clip has all these bones"}));
                continue;
            };
            let start: HashMap<&str, Quat> = bones.iter().map(|b| (b.as_str(), kf[&fa][b].1)).collect();
            let end: HashMap<&str, Quat> = bones.iter().map(|b| (b.as_str(), kf[&fb][b].1)).collect();
            for f in fa + 1..fb {
                let Some(&ri) = row.get(&f) else { continue };
                let u = (f - fa) as f32 / (fb - fa) as f32;
                for (nb, detail) in net.predict(&start, &end, u) {
                    let name = &kf[&fa][&nb].0;
                    let Some(rot) = dense[ri].pointer_mut(&format!("/set/{}/bones/{}/rot", esc(o), esc(name))) else { continue };
                    let Some(q) = euler(rot) else { continue };
                    let (x, y, z) = (q * detail).normalize().to_euler(EulerRot::XYZ);
                    let r = |v: f32| ((v as f64) * 1e6).round() / 1e6;
                    *rot = json!([r(x), r(y), r(z)]);
                }
            }
            report.push(json!({"object": o, "from": fa, "to": fb, "learned": true, "bones": bones.len(), "train_samples": net.samples, "train_rms_deg": (net.rms_deg as f64 * 100.0).round() / 100.0}));
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One bone swinging about X by `amp` with a sideways wobble about Z of 0.4·amp at mid-swing, at several amplitudes.
    fn lib() -> Vec<Clip> {
        [0.4f32, 0.8, 1.2, 1.6]
            .iter()
            .map(|&amp| {
                let frames = (0..=24)
                    .map(|k| {
                        let u = k as f32 / 24.0;
                        let q = Quat::from_rotation_x(amp * u) * Quat::from_rotation_z(0.4 * amp * (u * std::f32::consts::PI).sin());
                        [("arm".to_string(), q)].into_iter().collect()
                    })
                    .collect();
                Clip { name: format!("swing{amp}"), frames }
            })
            .collect()
    }

    fn mid_wobble(target: f32) -> (f32, Vec<Value>) {
        let keys = vec![
            json!({"f": 1, "set": {"0": {"bones": {"arm": {"rot": [0.0, 0.0, 0.0]}}}}}),
            json!({"f": 25, "set": {"0": {"bones": {"arm": {"rot": [target, 0.0, 0.0]}}}}}),
        ];
        let mut dense = crate::tween::tween(&keys, crate::tween::Ease::Linear, 0.0, 1).unwrap();
        let rep = stylize(&keys, &mut dense, &lib(), 30);
        assert_eq!(rep[0]["learned"], true, "{rep:?}");
        let v = &dense.iter().find(|l| l["f"] == 13).unwrap()["set"]["0"]["bones"]["arm"]["rot"];
        let q = Quat::from_euler(EulerRot::XYZ, v[0].as_f64().unwrap() as f32, v[1].as_f64().unwrap() as f32, v[2].as_f64().unwrap() as f32);
        // the wobble about Z, measured in the bone frame after the spline's X swing
        let w = (Quat::from_rotation_x(target * 0.5).inverse() * q).to_euler(EulerRot::XYZ).2;
        (w, dense)
    }

    #[test]
    fn a_network_trained_on_the_clips_predicts_the_wobble_and_keeps_the_keys() {
        // 1.0 rad is between the trained amplitudes: the expected wobble is 0.4 rad
        let (w, dense) = mid_wobble(1.0);
        assert!((w - 0.4).abs() < 0.08, "wobble {w}");
        let first = &dense[0]["set"]["0"]["bones"]["arm"]["rot"];
        let last = &dense[24]["set"]["0"]["bones"]["arm"]["rot"];
        assert_eq!(first, &json!([0.0, 0.0, 0.0]));
        assert_eq!(last, &json!([1.0, 0.0, 0.0]));
        // the wobble scales with the swing, as in the clips
        let (small, _) = mid_wobble(0.6);
        assert!(small < w && (small - 0.24).abs() < 0.08, "{small}");
    }

    #[test]
    fn training_is_deterministic() {
        let (a, da) = mid_wobble(1.0);
        let (b, db) = mid_wobble(1.0);
        assert_eq!(a, b);
        assert_eq!(da, db);
    }
}
