//! GLB skeleton and animation: node pose at time t (TRS with interpolation) and CPU skinning.
use crate::geom::Vertex;
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};
use serde::Deserialize;
use std::collections::HashMap;

fn d_one() -> f32 { 1.0 }
fn d_replace() -> String { "replace".into() }
fn d_ik_len() -> usize { 2 }

/// NLA strip start/end time in seconds: a number or a relative timeline expression
/// (`"+=0.5"`, `"-=0.2"`, `"<"`, `">"`, `"<+0.5"`, `">-0.2"`).
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum StripTime {
    Num(f32),
    Expr(String),
}

impl Default for StripTime {
    fn default() -> Self {
        Self::Num(0.0)
    }
}

impl From<f32> for StripTime {
    fn from(v: f32) -> Self {
        Self::Num(v)
    }
}

impl StripTime {
    pub fn resolve(&self, prev_start: f32, prev_end: f32, cur_base: f32) -> f32 {
        match self {
            StripTime::Num(v) => *v,
            StripTime::Expr(s) => parse_rel_time(s, prev_start, prev_end, cur_base).unwrap_or(cur_base),
        }
    }
}

/// Parses a relative timeline expression against `(prev_start, prev_end, cur_base)`:
/// - `"+=N"` / `"-=N"`: relative to `cur_base`
/// - `"<"` / `"<+N"` / `"<-N"` / `"<+=N"` / `"<-=N"`: relative to `prev_start`
/// - `">"` / `">+N"` / `">-N"` / `">+=N"` / `">-=N"`: relative to `prev_end`
pub fn parse_rel_time(expr: &str, prev_start: f32, prev_end: f32, cur_base: f32) -> anyhow::Result<f32> {
    let s = expr.trim();
    let parse_num = |txt: &str| -> anyhow::Result<f32> {
        let v: f32 = txt.trim().parse().map_err(|_| anyhow::anyhow!("relative time \"{expr}\": invalid offset \"{txt}\""))?;
        anyhow::ensure!(v.is_finite(), "relative time \"{expr}\" is not finite");
        Ok(v)
    };
    if let Some(rest) = s.strip_prefix("+=") {
        return Ok(cur_base + parse_num(rest)?);
    }
    if let Some(rest) = s.strip_prefix("-=") {
        return Ok(cur_base - parse_num(rest)?);
    }
    if let Some(rest) = s.strip_prefix('<') {
        let r = rest.trim();
        if r.is_empty() {
            return Ok(prev_start);
        }
        if let Some(v) = r.strip_prefix("+=") {
            return Ok(prev_start + parse_num(v)?);
        }
        if let Some(v) = r.strip_prefix("-=") {
            return Ok(prev_start - parse_num(v)?);
        }
        if let Some(v) = r.strip_prefix('+') {
            return Ok(prev_start + parse_num(v)?);
        }
        if let Some(v) = r.strip_prefix('-') {
            return Ok(prev_start - parse_num(v)?);
        }
        anyhow::bail!("relative time \"{expr}\": expected \"<\", \"<+N\" or \"<-N\"");
    }
    if let Some(rest) = s.strip_prefix('>') {
        let r = rest.trim();
        if r.is_empty() {
            return Ok(prev_end);
        }
        if let Some(v) = r.strip_prefix("+=") {
            return Ok(prev_end + parse_num(v)?);
        }
        if let Some(v) = r.strip_prefix("-=") {
            return Ok(prev_end - parse_num(v)?);
        }
        if let Some(v) = r.strip_prefix('+') {
            return Ok(prev_end + parse_num(v)?);
        }
        if let Some(v) = r.strip_prefix('-') {
            return Ok(prev_end - parse_num(v)?);
        }
        anyhow::bail!("relative time \"{expr}\": expected \">\", \">+N\" or \">-N\"");
    }
    anyhow::bail!("relative time \"{expr}\": use \"+=N\", \"-=N\", \"<\", \">\", \"<+N\" or \">-N\"")
}

/// Default ramp fraction for trapezoidal velocity ramp (`14%` accel, `72%` cruise, `14%` decel).
pub const DEFAULT_RAMP_FRACTION: f64 = 0.14;

/// Trapezoidal velocity ramp over normalized `t` in `[0, 1]` with ramp fraction `r` in `[0, 0.5]`:
/// smooth quadratic accelerate on `[0, r]`, constant cruise velocity `1/(1-r)` on `[r, 1-r]`,
/// and smooth quadratic decelerate on `[1-r, 1]`. `r <= 0` reduces to linear.
pub fn trapezoidal_ramp(t: f64, r: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    let r = r.clamp(0.0, 0.5);
    if r <= 1e-9 {
        return t;
    }
    let denom = 1.0 - r;
    if t < r {
        (t * t) / (2.0 * r * denom)
    } else if t <= 1.0 - r {
        (t - 0.5 * r) / denom
    } else {
        let u = 1.0 - t;
        1.0 - (u * u) / (2.0 * r * denom)
    }
}

/// Normalized Back ease-in (Penner, overshoot `c1 = 1.70158`).
pub fn ease_back_in(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    const C1: f64 = 1.70158;
    const C3: f64 = C1 + 1.0;
    C3 * t * t * t - C1 * t * t
}

/// Normalized Back ease-out.
pub fn ease_back_out(t: f64) -> f64 {
    1.0 - ease_back_in(1.0 - t.clamp(0.0, 1.0))
}

/// Normalized Back ease-in-out.
pub fn ease_back_in_out(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    const C2: f64 = 1.70158 * 1.525;
    if t < 0.5 {
        let u = 2.0 * t;
        (u * u * ((C2 + 1.0) * u - C2)) * 0.5
    } else {
        let u = 2.0 * t - 2.0;
        (u * u * ((C2 + 1.0) * u + C2) + 2.0) * 0.5
    }
}

/// Normalized Elastic ease-in (Penner).
pub fn ease_elastic_in(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 || t >= 1.0 {
        return t;
    }
    const C4: f64 = (2.0 * std::f64::consts::PI) / 3.0;
    -(2.0f64.powf(10.0 * t - 10.0)) * ((t * 10.0 - 10.75) * C4).sin()
}

/// Normalized Elastic ease-out (Penner).
pub fn ease_elastic_out(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 || t >= 1.0 {
        return t;
    }
    const C4: f64 = (2.0 * std::f64::consts::PI) / 3.0;
    2.0f64.powf(-10.0 * t) * ((t * 10.0 - 0.75) * C4).sin() + 1.0
}

/// Normalized Elastic ease-in-out (Penner).
pub fn ease_elastic_in_out(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 || t >= 1.0 {
        return t;
    }
    const C5: f64 = (2.0 * std::f64::consts::PI) / 4.5;
    if t < 0.5 {
        -(2.0f64.powf(20.0 * t - 10.0) * ((20.0 * t - 11.125) * C5).sin()) * 0.5
    } else {
        (2.0f64.powf(-20.0 * t + 10.0) * ((20.0 * t - 11.125) * C5).sin()) * 0.5 + 1.0
    }
}

/// NLA strip: combines several actions per GLB with blend in/out, influence, repeat and additive mode.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct NlaStrip {
    pub action: String,
    #[serde(default)]
    pub start: StripTime,
    #[serde(default)]
    pub end: Option<StripTime>,
    #[serde(default = "d_one")]
    pub speed: f32,
    #[serde(default = "d_one")]
    pub repeat: f32,
    #[serde(default)]
    pub blend_in: f32,
    #[serde(default)]
    pub blend_out: f32,
    #[serde(default = "d_one")]
    pub influence: f32,
    #[serde(default = "d_replace")]
    pub blend: String,
}

/// Bone IK constraint: analytic 2-bone (chain_len == 2) or FABRIK (chain_len >= 3).
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct IkSpec {
    pub bone: String,
    #[serde(default)]
    pub target: Option<[f32; 3]>,
    #[serde(default)]
    pub target_obj: Option<usize>,
    #[serde(default)]
    pub pole: Option<[f32; 3]>,
    #[serde(default)]
    pub pole_obj: Option<usize>,
    #[serde(default = "d_ik_len")]
    pub chain_len: usize,
    #[serde(default = "d_one")]
    pub influence: f32,
    #[serde(default)]
    pub stretch: bool,
}

/// IK with target/pole already resolved into the GLB's local space at the current frame.
#[derive(Clone, Debug)]
pub struct IkSolved {
    pub bone: String,
    pub target: Vec3,
    pub pole: Option<Vec3>,
    pub chain_len: usize,
    pub influence: f32,
    pub stretch: bool,
}

/// Retarget between skeletons: transfers an action from another GLB compensating for the rest pose.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct RetargetSpec {
    pub from: String,
    #[serde(default)]
    pub anim: Option<String>,
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub map: HashMap<String, String>,
}

#[derive(Clone)]
pub struct NodeRest {
    pub name: String,
    pub t: Vec3,
    pub r: Quat,
    pub s: Vec3,
    pub parent: Option<usize>,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Path {
    T,
    R,
    S,
    W,
}

#[derive(Clone)]
pub struct Chan {
    pub node: usize,
    pub path: Path,
    pub times: Vec<f32>,
    pub vals: Vec<Vec4>,
    /// morph weights per key (Path::W)
    pub wvals: Vec<Vec<f32>>,
    pub step: bool,
}

#[derive(Clone)]
pub struct Anim {
    pub name: String,
    pub chans: Vec<Chan>,
    pub dur: f32,
}

#[derive(Clone)]
pub struct Skin {
    pub joints: Vec<usize>,
    pub ibm: Vec<Mat4>,
}

/// Primitive in the node's own space (or the skeleton's, if it has a skin), with the weights.
#[derive(Clone)]
pub struct RigPrim {
    pub node: usize,
    pub skin: Option<usize>,
    pub verts: Vec<Vertex>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    /// position/normal offsets of each morph target
    pub morph_pos: Vec<Vec<[f32; 3]>>,
    pub morph_nrm: Vec<Vec<[f32; 3]>>,
    /// the mesh's default weights and target names (extras.targetNames, as Blender's exporter writes them)
    pub morph_default: Vec<f32>,
    pub morph_names: Vec<String>,
}

/// Extra per-frame pose: bones (by node name) and morph weights (by name or index).
#[derive(Default, Clone)]
pub struct Over {
    pub bones: std::collections::HashMap<String, (Vec3, Vec3, Option<Vec3>)>,
    pub morph: std::collections::HashMap<String, f32>,
}

#[derive(Clone)]
pub struct Rig {
    pub nodes: Vec<NodeRest>,
    pub order: Vec<usize>,
    pub skins: Vec<Skin>,
    pub anims: Vec<Anim>,
    pub prims: Vec<RigPrim>,
    pub root: Mat4,
}

fn sample_w(c: &Chan, t: f32) -> Vec<f32> {
    let n = c.times.len();
    if n == 0 || c.wvals.is_empty() {
        return Vec::new();
    }
    if t <= c.times[0] {
        return c.wvals[0].clone();
    }
    if t >= c.times[n - 1] {
        return c.wvals[n - 1].clone();
    }
    let k = c.times.partition_point(|&x| x <= t).max(1) - 1;
    let (t0, t1) = (c.times[k], c.times[k + 1]);
    let u = if c.step || t1 <= t0 { 0.0 } else { (t - t0) / (t1 - t0) };
    c.wvals[k].iter().zip(&c.wvals[k + 1]).map(|(a, b)| a + (b - a) * u).collect()
}

fn sample(c: &Chan, t: f32) -> Vec4 {
    let n = c.times.len();
    if n == 0 {
        return Vec4::ZERO;
    }
    if t <= c.times[0] {
        return c.vals[0];
    }
    if t >= c.times[n - 1] {
        return c.vals[n - 1];
    }
    let k = c.times.partition_point(|&x| x <= t).max(1) - 1;
    let (t0, t1) = (c.times[k], c.times[k + 1]);
    let u = if c.step || t1 <= t0 { 0.0 } else { (t - t0) / (t1 - t0) };
    let (a, b) = (c.vals[k], c.vals[k + 1]);
    if c.path == Path::R {
        let q = Quat::from_vec4(a).normalize().slerp(Quat::from_vec4(b).normalize(), u);
        return Vec4::from(q);
    }
    a.lerp(b, u)
}

impl Rig {
    /// A node's local rotation in `anim` at time t (its rest rotation where no channel animates it).
    pub fn local_rot(&self, anim: &Anim, node: usize, t: f32) -> Quat {
        anim.chans
            .iter()
            .find(|c| c.node == node && c.path == Path::R && !c.times.is_empty())
            .map(|c| Quat::from_vec4(sample(c, t)).normalize())
            .unwrap_or(self.nodes[node].r)
    }

    pub fn find(&self, name: &str) -> Option<usize> {
        if let Ok(i) = name.parse::<usize>() {
            if i < self.anims.len() {
                return Some(i);
            }
        }
        self.anims.iter().position(|a| a.name == name).or_else(|| self.anims.iter().position(|a| a.name.contains(name)))
    }

    /// Global matrices of all nodes (already Y-up → Z-up) in animation `a` at time t (s, looped).
    /// Returns the global matrices and the animated morph weights per node.
    pub fn pose(&self, a: Option<usize>, t: f32, looped: bool, ov: &Over) -> (Vec<Mat4>, Vec<Option<Vec<f32>>>) {
        self.pose_full(a, t, looped, ov, &[], &[], &[])
    }

    /// Full pose evaluation: a single action or NLA strips (`nla`, looking in `self.anims` and `extra_anims`),
    /// manual pose (`ov`) and IK chains (`iks`).
    pub fn pose_full(
        &self,
        a: Option<usize>,
        t: f32,
        looped: bool,
        ov: &Over,
        nla: &[NlaStrip],
        extra_anims: &[Anim],
        iks: &[IkSolved],
    ) -> (Vec<Mat4>, Vec<Option<Vec<f32>>>) {
        let rest: Vec<(Vec3, Quat, Vec3)> = self.nodes.iter().map(|n| (n.t, n.r, n.s)).collect();
        let mut trs = rest.clone();
        let mut wts: Vec<Option<Vec<f32>>> = vec![None; self.nodes.len()];
        let all_anims = |name: &str| -> Option<&Anim> {
            if let Some(ex) = extra_anims.iter().find(|x| x.name == name) {
                return Some(ex);
            }
            self.find(name).and_then(|i| self.anims.get(i))
        };
        if !nla.is_empty() {
            let mut prev_start = 0.0f32;
            let mut prev_end = 0.0f32;
            for st in nla {
                let Some(an) = all_anims(&st.action) else { continue };
                let dur = an.dur.max(1e-4);
                let spd = st.speed.abs().max(1e-4);
                let start = st.start.resolve(prev_start, prev_end, prev_end);
                let end = match &st.end {
                    Some(e) => e.resolve(prev_start, prev_end, start),
                    None => start + dur * st.repeat.max(1.0) / spd,
                };
                prev_start = start;
                prev_end = end;
                if t < start || t > end {
                    continue;
                }
                let mut w = st.influence.clamp(0.0, 1.0);
                if st.blend_in > 0.0 {
                    w *= ((t - start) / st.blend_in).clamp(0.0, 1.0);
                }
                if st.blend_out > 0.0 {
                    w *= ((end - t) / st.blend_out).clamp(0.0, 1.0);
                }
                if w <= 1e-5 {
                    continue;
                }
                let local_t = ((t - start) * st.speed).rem_euclid(dur);
                let additive = st.blend == "add";
                for c in &an.chans {
                    if c.path == Path::W {
                        let sw = sample_w(c, local_t);
                        let cur = wts[c.node].get_or_insert_with(|| vec![0.0; sw.len()]);
                        if cur.len() < sw.len() { cur.resize(sw.len(), 0.0); }
                        for (k, &v) in sw.iter().enumerate() {
                            cur[k] = if additive { cur[k] + v * w } else { cur[k] + (v - cur[k]) * w };
                        }
                        continue;
                    }
                    let v = sample(c, local_t);
                    let e = &mut trs[c.node];
                    let r0 = rest[c.node];
                    match c.path {
                        Path::T => {
                            let tv = v.truncate();
                            e.0 = if additive { e.0 + (tv - r0.0) * w } else { e.0.lerp(tv, w) };
                        }
                        Path::R => {
                            let q = Quat::from_vec4(v).normalize();
                            if additive {
                                let dq = (r0.1.conjugate() * q).normalize();
                                e.1 = (e.1 * Quat::IDENTITY.slerp(dq, w)).normalize();
                            } else {
                                e.1 = e.1.slerp(q, w).normalize();
                            }
                        }
                        Path::S => {
                            let sv = v.truncate();
                            e.2 = if additive { e.2 * Vec3::ONE.lerp(sv / r0.2.max(Vec3::splat(1e-5)), w) } else { e.2.lerp(sv, w) };
                        }
                        Path::W => {}
                    }
                }
            }
        } else if let Some(an) = a.and_then(|i| self.anims.get(i)).or_else(|| extra_anims.first()) {
            let tt = if an.dur > 0.0 { if looped { t.rem_euclid(an.dur) } else { t.clamp(0.0, an.dur) } } else { 0.0 };
            for c in &an.chans {
                if c.path == Path::W {
                    wts[c.node] = Some(sample_w(c, tt));
                    continue;
                }
                let v = sample(c, tt);
                let e = &mut trs[c.node];
                match c.path {
                    Path::T => e.0 = v.truncate(),
                    Path::R => e.1 = Quat::from_vec4(v).normalize(),
                    Path::S => e.2 = v.truncate(),
                    Path::W => {}
                }
            }
        }
        // manual pose (like Blender's Pose Mode: relative to rest/animation, in the bone's own space)
        if !ov.bones.is_empty() {
            for (i, nd) in self.nodes.iter().enumerate() {
                if let Some((r, l, sc)) = ov.bones.get(&nd.name) {
                    let e = &mut trs[i];
                    let dq = Quat::from_euler(glam::EulerRot::XYZ, r.x, r.y, r.z);
                    e.0 += e.1 * *l;
                    e.1 = (e.1 * dq).normalize();
                    if let Some(s3) = sc {
                        e.2 *= *s3;
                    }
                }
            }
        }
        let mut g = self.compute_globals(&trs);
        for ik in iks {
            self.solve_ik(&mut trs, &mut g, ik);
        }
        (g, wts)
    }

    /// Replaces the globals of some nodes (`world`, rig space, root included) and carries their descendants
    /// along, each keeping its pose relative to its parent.
    pub fn override_globals(&self, g: &mut [Mat4], world: &std::collections::HashMap<usize, Mat4>) {
        if world.is_empty() {
            return;
        }
        let orig = g.to_vec();
        let mut changed = vec![false; g.len()];
        for &i in &self.order {
            if let Some(m) = world.get(&i) {
                g[i] = *m;
                changed[i] = true;
            } else if let Some(p) = self.nodes[i].parent.filter(|&p| changed[p]) {
                g[i] = g[p] * orig[p].inverse() * orig[i];
                changed[i] = true;
            }
        }
    }

    fn compute_globals(&self, trs: &[(Vec3, Quat, Vec3)]) -> Vec<Mat4> {
        let mut g = vec![Mat4::IDENTITY; self.nodes.len()];
        for &i in &self.order {
            let (t, r, s) = trs[i];
            let l = Mat4::from_scale_rotation_translation(s, r, t);
            g[i] = match self.nodes[i].parent { Some(p) => g[p] * l, None => self.root * l };
        }
        g
    }

    fn solve_ik(&self, trs: &mut [(Vec3, Quat, Vec3)], g: &mut Vec<Mat4>, ik: &IkSolved) {
        let inf = ik.influence.clamp(0.0, 1.0);
        if inf <= 1e-5 || ik.chain_len < 2 {
            return;
        }
        let Some(eff) = self.nodes.iter().position(|n| n.name == ik.bone) else { return };
        // collect the chain from the effector to the root (chain_len + 1 joints: root .. mid .. eff)
        let mut chain = vec![eff];
        let mut cur = eff;
        for _ in 0..ik.chain_len {
            let Some(p) = self.nodes[cur].parent else { break };
            chain.push(p);
            cur = p;
        }
        if chain.len() < 3 {
            return;
        }
        chain.reverse(); // [root, ..., eff]
        let m = chain.len();
        let fk_pos: Vec<Vec3> = chain.iter().map(|&i| g[i].w_axis.truncate()).collect();
        let lens: Vec<f32> = (0..m - 1).map(|k| (fk_pos[k + 1] - fk_pos[k]).length().max(1e-5)).collect();
        let total_len: f32 = lens.iter().sum();

        let mut solved_pos = fk_pos.clone();
        if m == 3 {
            // analytic 2-bone (law of cosines + pole target)
            let a = fk_pos[0];
            let b = fk_pos[1];
            let c = fk_pos[2];
            let (l1, l2) = (lens[0], lens[1]);
            let to_t = ik.target - a;
            let dist = to_t.length();
            let dir = if dist > 1e-6 { to_t / dist } else { (c - a).normalize_or_zero() };
            let clamped = if ik.stretch { dist.max((l1 - l2).abs() + 1e-4) } else { dist.clamp((l1 - l2).abs() + 1e-4, l1 + l2 - 1e-4) };
            let (el1, el2) = if ik.stretch && dist > l1 + l2 {
                let s = dist / (l1 + l2);
                (l1 * s, l2 * s)
            } else {
                (l1, l2)
            };
            let cos_a = ((el1 * el1 + clamped * clamped - el2 * el2) / (2.0 * el1 * clamped)).clamp(-1.0, 1.0);
            let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
            // bend plane defined by the pole target or by the current elbow/knee bend
            let bend_ref = ik.pole.map(|p| p - a).unwrap_or_else(|| b - a);
            let mut bend = bend_ref - dir * bend_ref.dot(dir);
            if bend.length_squared() < 1e-8 {
                let aux = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
                bend = dir.cross(aux);
            }
            bend = bend.normalize_or_zero();
            solved_pos[0] = a;
            solved_pos[1] = a + dir * (el1 * cos_a) + bend * (el1 * sin_a);
            solved_pos[2] = a + dir * clamped;
        } else {
            // FABRIK (chains of 3+ bones)
            let root_p = fk_pos[0];
            let to_t = ik.target - root_p;
            let dist = to_t.length();
            if dist >= total_len && !ik.stretch {
                let dir = to_t.normalize_or_zero();
                let mut acc = 0.0;
                solved_pos[0] = root_p;
                for k in 0..m - 1 {
                    acc += lens[k];
                    solved_pos[k + 1] = root_p + dir * acc;
                }
            } else {
                // slight initial bias towards the pole target
                if let Some(pole) = ik.pole {
                    for k in 1..m - 1 {
                        let d = (pole - solved_pos[k]).normalize_or_zero();
                        solved_pos[k] += d * (lens[k - 1] * 0.15);
                    }
                }
                for _ in 0..16 {
                    // backward pass (from the tip to the root)
                    solved_pos[m - 1] = ik.target;
                    for k in (0..m - 1).rev() {
                        let d = (solved_pos[k] - solved_pos[k + 1]).normalize_or_zero();
                        solved_pos[k] = solved_pos[k + 1] + d * lens[k];
                    }
                    // forward pass (from the root to the tip)
                    solved_pos[0] = root_p;
                    for k in 0..m - 1 {
                        let d = (solved_pos[k + 1] - solved_pos[k]).normalize_or_zero();
                        solved_pos[k + 1] = solved_pos[k] + d * lens[k];
                    }
                    if (solved_pos[m - 1] - ik.target).length() < 1e-4 {
                        break;
                    }
                }
            }
        }

        // convert the solved positions into local rotations (with FK/IK blend via `inf`)
        let orig_trs = trs.to_vec();
        for k in 0..m - 1 {
            let idx = chain[k];
            let next_idx = chain[k + 1];
            let cur_g = self.compute_globals(trs);
            let p_cur = cur_g[idx].w_axis.truncate();
            let c_cur = cur_g[next_idx].w_axis.truncate();
            let v_cur = (c_cur - p_cur).normalize_or_zero();
            let v_tgt = (solved_pos[k + 1] - p_cur).normalize_or_zero();
            if v_cur.length_squared() < 1e-8 || v_tgt.length_squared() < 1e-8 {
                continue;
            }
            let dq_world = Quat::from_rotation_arc(v_cur, v_tgt);
            let parent_rot = match self.nodes[idx].parent {
                Some(p) => cur_g[p].to_scale_rotation_translation().1,
                None => self.root.to_scale_rotation_translation().1,
            };
            let cur_world_rot = (parent_rot * trs[idx].1).normalize();
            let target_world_rot = (dq_world * cur_world_rot).normalize();
            let ik_local = (parent_rot.conjugate() * target_world_rot).normalize();
            trs[idx].1 = orig_trs[idx].1.slerp(ik_local, inf).normalize();
            if ik.stretch {
                let desired_len = (solved_pos[k + 1] - solved_pos[k]).length();
                let ratio = (desired_len / lens[k]).max(0.1);
                trs[next_idx].0 = orig_trs[next_idx].0 * (1.0 + (ratio - 1.0) * inf);
            }
        }
        *g = self.compute_globals(trs);
    }

    /// Effective morph weights of the primitive: mesh default ← animation ← manual pose.
    fn morph_w(&self, p: &RigPrim, anim: Option<&Vec<f32>>, ov: &Over) -> Vec<f32> {
        let mut w = p.morph_default.clone();
        w.resize(p.morph_pos.len(), 0.0);
        if let Some(a) = anim {
            for (k, v) in a.iter().enumerate().take(w.len()) {
                w[k] = *v;
            }
        }
        for (name, v) in &ov.morph {
            let k = p.morph_names.iter().position(|n| n == name).or_else(|| name.parse::<usize>().ok());
            if let Some(k) = k.filter(|&k| k < w.len()) {
                w[k] = *v;
            }
        }
        w
    }

    /// Vertices of primitive `pi` in the given pose (position, normal; UV and "generated" stay at rest).
    #[allow(dead_code)]
    pub fn skin(&self, pi: usize, g: &[Mat4], wts: &[Option<Vec<f32>>], ov: &Over) -> Vec<Vertex> {
        self.skin_mode(pi, g, wts, ov, false)
    }

    /// Skinning with a selectable mode: `cor = false` (classic LBS) or `cor = true` (Center-of-Rotation, Le & Hodgins,
    /// avoids "candy-wrapper" collapse on joint twists).
    pub fn skin_mode(&self, pi: usize, g: &[Mat4], wts: &[Option<Vec<f32>>], ov: &Over, cor: bool) -> Vec<Vertex> {
        let p = &self.prims[pi];
        let mut out = p.verts.clone();
        if !p.morph_pos.is_empty() {
            let w = self.morph_w(p, wts.get(p.node).and_then(|x| x.as_ref()), ov);
            for (k, &wk) in w.iter().enumerate() {
                if wk.abs() < 1e-5 {
                    continue;
                }
                let dp = &p.morph_pos[k];
                let dn = p.morph_nrm.get(k);
                for (vi, v) in out.iter_mut().enumerate() {
                    if let Some(d) = dp.get(vi) {
                        v.pos = (Vec3::from(v.pos) + Vec3::from(*d) * wk).into();
                    }
                    if let Some(d) = dn.and_then(|x| x.get(vi)) {
                        v.nrm = (Vec3::from(v.nrm) + Vec3::from(*d) * wk).into();
                    }
                }
            }
        }
        match p.skin.and_then(|s| self.skins.get(s)) {
            Some(sk) => {
                // glTF: the skinned mesh node is ignored; only the skeleton counts (which already includes the Y→Z root)
                let jm: Vec<Mat4> = sk.joints.iter().zip(&sk.ibm).map(|(&j, ibm)| g[j] * *ibm).collect();
                let jq: Vec<Quat> = if cor {
                    jm.iter().map(|m| Quat::from_mat4(m).normalize()).collect()
                } else {
                    Vec::new()
                };
                for (k, v) in out.iter_mut().enumerate() {
                    let (js, ws) = (p.joints[k], p.weights[k]);
                    if cor {
                        let p0 = Vec3::from(v.pos);
                        let n0 = Vec3::from(v.nrm);
                        let mut q_acc = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
                        let mut q_ref: Option<Quat> = None;
                        let mut lbs_pos = Vec3::ZERO;
                        let mut wt = 0.0f32;
                        for c in 0..4 {
                            let w = ws[c];
                            if w > 0.0 {
                                if let (Some(jj), Some(&qj)) = (jm.get(js[c] as usize), jq.get(js[c] as usize)) {
                                    let q_aligned = match q_ref {
                                        Some(qr) if qr.dot(qj) < 0.0 => -qj,
                                        Some(_) => qj,
                                        None => { q_ref = Some(qj); qj }
                                    };
                                    q_acc = Quat::from_xyzw(
                                        q_acc.x + q_aligned.x * w,
                                        q_acc.y + q_aligned.y * w,
                                        q_acc.z + q_aligned.z * w,
                                        q_acc.w + q_aligned.w * w,
                                    );
                                    lbs_pos += jj.transform_point3(p0) * w;
                                    wt += w;
                                }
                            }
                        }
                        if wt > 1e-6 {
                            let q_blend = q_acc.normalize();
                            // Center of rotation approximated by the weighted mean of the joint pivots at rest
                            let mut cor_rest = Vec3::ZERO;
                            let mut cor_pose = Vec3::ZERO;
                            for c in 0..4 {
                                let w = ws[c];
                                if w > 0.0 {
                                    if let Some(ibm) = sk.ibm.get(js[c] as usize) {
                                        let j_rest = ibm.inverse().w_axis.truncate();
                                        let j_pose = g[sk.joints[js[c] as usize]].w_axis.truncate();
                                        cor_rest += j_rest * (w / wt);
                                        cor_pose += j_pose * (w / wt);
                                    }
                                }
                            }
                            let p_cor = cor_pose + q_blend * (p0 - cor_rest);
                            // Smooth blend to keep non-rigid scales if present
                            let _ = lbs_pos;
                            v.pos = p_cor.into();
                            v.nrm = (q_blend * n0).normalize_or_zero().into();
                        } else {
                            let n3 = Mat3::from_mat4(self.root).inverse().transpose();
                            v.pos = self.root.transform_point3(p0).into();
                            v.nrm = (n3 * n0).normalize_or_zero().into();
                        }
                        continue;
                    }
                    let mut m = Mat4::ZERO;
                    let mut wt = 0.0;
                    for c in 0..4 {
                        let w = ws[c];
                        if w > 0.0 {
                            if let Some(jj) = jm.get(js[c] as usize) {
                                m += *jj * w;
                                wt += w;
                            }
                        }
                    }
                    if wt <= 0.0 {
                        m = self.root;
                    } else if (wt - 1.0).abs() > 1e-3 {
                        m = m * (1.0 / wt);
                    }
                    let n3 = Mat3::from_mat4(m).inverse().transpose();
                    v.pos = m.transform_point3(Vec3::from(v.pos)).into();
                    v.nrm = (n3 * Vec3::from(v.nrm)).normalize_or_zero().into();
                }
            }
            None => {
                let m = g[p.node];
                let n3 = Mat3::from_mat4(m).inverse().transpose();
                for v in out.iter_mut() {
                    v.pos = m.transform_point3(Vec3::from(v.pos)).into();
                    v.nrm = (n3 * Vec3::from(v.nrm)).normalize_or_zero().into();
                }
            }
        }
        for v in out.iter_mut() {
            v.opos = v.pos;
        }
        out
    }
}

pub fn load(doc: &gltf::Document, bufs: &[gltf::buffer::Data], root: Mat4) -> Option<Rig> {
    let has_morph = doc.meshes().any(|m| m.primitives().any(|p| p.morph_targets().count() > 0));
    if doc.animations().count() == 0 && doc.skins().count() == 0 && !has_morph {
        return None;
    }
    let mut nodes: Vec<NodeRest> = doc
        .nodes()
        .map(|n| {
            let (t, r, s) = n.transform().decomposed();
            NodeRest { name: n.name().unwrap_or("").to_string(), t: t.into(), r: Quat::from_array(r), s: s.into(), parent: None }
        })
        .collect();
    for n in doc.nodes() {
        for c in n.children() {
            nodes[c.index()].parent = Some(n.index());
        }
    }
    // order: parents before children
    let mut order = Vec::new();
    let mut done = vec![false; nodes.len()];
    fn visit(i: usize, nodes: &[NodeRest], done: &mut Vec<bool>, order: &mut Vec<usize>) {
        if done[i] {
            return;
        }
        if let Some(p) = nodes[i].parent {
            visit(p, nodes, done, order);
        }
        done[i] = true;
        order.push(i);
    }
    for i in 0..nodes.len() {
        visit(i, &nodes, &mut done, &mut order);
    }
    let skins = doc
        .skins()
        .map(|s| {
            let joints: Vec<usize> = s.joints().map(|j| j.index()).collect();
            let r = s.reader(|b| Some(&bufs[b.index()]));
            let ibm: Vec<Mat4> = match r.read_inverse_bind_matrices() {
                Some(x) => x.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
                None => vec![Mat4::IDENTITY; joints.len()],
            };
            Skin { joints, ibm }
        })
        .collect();
    let anims = doc
        .animations()
        .enumerate()
        .map(|(ai, a)| {
            let mut chans = Vec::new();
            let mut dur: f32 = 0.0;
            for ch in a.channels() {
                let r = ch.reader(|b| Some(&bufs[b.index()]));
                let times: Vec<f32> = match r.read_inputs() {
                    Some(x) => x.collect(),
                    None => continue,
                };
                use gltf::animation::util::ReadOutputs as O;
                let interp = ch.sampler().interpolation();
                let (path, mut vals): (Path, Vec<Vec4>) = match r.read_outputs() {
                    Some(O::Translations(x)) => (Path::T, x.map(|v| Vec3::from(v).extend(0.0)).collect()),
                    Some(O::Scales(x)) => (Path::S, x.map(|v| Vec3::from(v).extend(0.0)).collect()),
                    Some(O::Rotations(x)) => (Path::R, x.into_f32().map(Vec4::from).collect()),
                    Some(O::MorphTargetWeights(x)) => {
                        let flat: Vec<f32> = x.into_f32().collect();
                        let nk = times.len().max(1);
                        let mut per = flat.len() / nk;
                        let cubic = interp == gltf::animation::Interpolation::CubicSpline;
                        if cubic {
                            per /= 3;
                        }
                        if per == 0 {
                            continue;
                        }
                        let wv: Vec<Vec<f32>> = (0..nk)
                            .map(|k| {
                                let b = if cubic { (3 * k + 1) * per } else { k * per };
                                flat.get(b..b + per).map(|s| s.to_vec()).unwrap_or_else(|| vec![0.0; per])
                            })
                            .collect();
                        dur = dur.max(*times.last().unwrap_or(&0.0));
                        chans.push(Chan { node: ch.target().node().index(), path: Path::W, times, vals: Vec::new(), wvals: wv, step: interp == gltf::animation::Interpolation::Step });
                        continue;
                    }
                    _ => continue,
                };
                if interp == gltf::animation::Interpolation::CubicSpline && vals.len() == times.len() * 3 {
                    vals = vals.chunks(3).map(|c| c[1]).collect();
                }
                if vals.len() != times.len() {
                    continue;
                }
                dur = dur.max(*times.last().unwrap_or(&0.0));
                chans.push(Chan { node: ch.target().node().index(), path, times, vals, wvals: Vec::new(), step: interp == gltf::animation::Interpolation::Step });
            }
            Anim { name: a.name().map(String::from).unwrap_or_else(|| format!("{ai}")), chans, dur }
        })
        .collect();
    Some(Rig { nodes, order, skins, anims, prims: Vec::new(), root })
}

/// Normalizes a humanoid bone name (Mixamo, VRM, Rigify/Blender) to a canonical key.
fn canonical_bone(name: &str) -> String {
    let mut s = name.to_ascii_lowercase();
    for p in ["mixamorig:", "mixamorig_", "def-", "org-", "mch-", "j_bip_c_", "j_bip_l_", "j_bip_r_"] {
        if let Some(rest) = s.strip_prefix(p) {
            let side = if p.ends_with("_l_") { "left" } else if p.ends_with("_r_") { "right" } else { "" };
            s = format!("{side}{rest}");
            break;
        }
    }
    // standardize .l / .r / _l / _r suffixes into a left / right prefix
    let (side, body) = if let Some(b) = s.strip_suffix(".l").or_else(|| s.strip_suffix("_l")) {
        ("l_", b)
    } else if let Some(b) = s.strip_suffix(".r").or_else(|| s.strip_suffix("_r")) {
        ("r_", b)
    } else if let Some(b) = s.strip_prefix("left") {
        ("l_", b.trim_start_matches(['_', '.', ' ']))
    } else if let Some(b) = s.strip_prefix("right") {
        ("r_", b.trim_start_matches(['_', '.', ' ']))
    } else {
        ("", s.as_str())
    };
    let clean: String = body.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let canon = match clean.as_str() {
        "hips" | "pelvis" | "root" => "hips",
        "spine" => "spine",
        "spine1" | "chest" => "chest",
        "spine2" | "upperchest" => "upperchest",
        "neck" => "neck",
        "head" => "head",
        "shoulder" | "clavicle" => "shoulder",
        "arm" | "upperarm" => "upperarm",
        "forearm" | "lowerarm" => "lowerarm",
        "hand" | "wrist" => "hand",
        "upleg" | "upperleg" | "thigh" => "upperleg",
        "leg" | "lowerleg" | "shin" | "calf" => "lowerleg",
        "foot" | "ankle" => "foot",
        "toebase" | "toes" | "toe" => "toe",
        other => other,
    };
    format!("{side}{canon}")
}

/// Retarget: transfers animation `src_anim` from skeleton `src` to `dst`,
/// mapping bones (explicit map + canonical Mixamo/VRM/Rigify preset) and compensating for the difference
/// in rest orientation (`R_dst = R_src * R_src_rest^-1 * R_dst_rest`).
pub fn retarget_anim(
    src: &Rig,
    src_anim: usize,
    dst: &Rig,
    _preset: Option<&str>,
    explicit_map: &HashMap<String, String>,
    by_height: bool,
) -> Option<Anim> {
    let an = src.anims.get(src_anim)?;
    // map source_name -> source_index (exact + canonical)
    let mut src_by_name: HashMap<String, usize> = HashMap::new();
    let mut src_by_canon: HashMap<String, usize> = HashMap::new();
    for (i, n) in src.nodes.iter().enumerate() {
        src_by_name.insert(n.name.clone(), i);
        src_by_canon.entry(canonical_bone(&n.name)).or_insert(i);
    }
    // mapping dst_node -> src_node
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (di, dn) in dst.nodes.iter().enumerate() {
        let si = explicit_map
            .get(&dn.name)
            .and_then(|sn| src_by_name.get(sn).copied())
            .or_else(|| src_by_name.get(&dn.name).copied())
            .or_else(|| src_by_canon.get(&canonical_bone(&dn.name)).copied());
        if let Some(si) = si {
            pairs.push((di, si));
        }
    }
    if pairs.is_empty() {
        return None;
    }
    // collect all unique times of the source animation
    let mut times: Vec<f32> = an.chans.iter().flat_map(|c| c.times.iter().copied()).collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    times.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
    if times.is_empty() {
        times.push(0.0);
    }
    let src_rest_g = src.compute_globals(&src.nodes.iter().map(|n| (n.t, n.r, n.s)).collect::<Vec<_>>());
    let dst_rest_g = dst.compute_globals(&dst.nodes.iter().map(|n| (n.t, n.r, n.s)).collect::<Vec<_>>());
    let src_rest_r: Vec<Quat> = src_rest_g.iter().map(|m| m.to_scale_rotation_translation().1).collect();
    let dst_rest_r: Vec<Quat> = dst_rest_g.iter().map(|m| m.to_scale_rotation_translation().1).collect();

    // root translation scale: for a GLB source, the ratio of the first pair's distances from the origin (1 when
    // either sits at it); for mocap (`by_height`), the ratio of the mapped skeletons' rest heights (world Z extent),
    // which does not depend on where the take starts, so centimeter mocap drives a meter rig
    let height = |g: &[Mat4], idx: &mut dyn Iterator<Item = usize>| {
        let (lo, hi) = idx.fold((f32::MAX, f32::MIN), |(lo, hi), i| {
            let z = g[i].w_axis.z;
            (lo.min(z), hi.max(z))
        });
        hi - lo
    };
    let hip_scale = if by_height {
        let sh = height(&src_rest_g, &mut pairs.iter().map(|p| p.1));
        let dh = height(&dst_rest_g, &mut pairs.iter().map(|p| p.0));
        if sh > 1e-4 && dh > 1e-4 { dh / sh } else { 1.0 }
    } else {
        pairs
            .first()
            .map(|&(di, si)| {
                let sl = src_rest_g[si].w_axis.truncate().length();
                let dl = dst_rest_g[di].w_axis.truncate().length();
                if sl > 1e-3 && dl > 1e-3 { dl / sl } else { 1.0 }
            })
            .unwrap_or(1.0)
    };

    let mut rot_vals: HashMap<usize, Vec<Vec4>> = pairs.iter().map(|&(di, _)| (di, Vec::with_capacity(times.len()))).collect();
    let root_pair = pairs.iter().find(|&&(di, _)| dst.nodes[di].parent.is_none() || canonical_bone(&dst.nodes[di].name) == "hips").copied();
    let mut root_trans: Vec<Vec4> = Vec::with_capacity(times.len());

    let empty_ov = Over::default();
    for &t in &times {
        let (sg, _) = src.pose(Some(src_anim), t, false, &empty_ov);
        let src_r: Vec<Quat> = sg.iter().map(|m| m.to_scale_rotation_translation().1).collect();
        // compute the compensated destination global rotations
        let mut dst_g_r = dst_rest_r.clone();
        for &(di, si) in &pairs {
            let delta = (src_r[si] * src_rest_r[si].conjugate()).normalize();
            dst_g_r[di] = (delta * dst_rest_r[di]).normalize();
        }
        // convert to local rotations in the destination skeleton
        for &(di, _) in &pairs {
            let pr = match dst.nodes[di].parent {
                Some(p) => dst_g_r[p],
                None => dst.root.to_scale_rotation_translation().1,
            };
            let local_r = (pr.conjugate() * dst_g_r[di]).normalize();
            rot_vals.get_mut(&di).unwrap().push(Vec4::from(local_r));
        }
        if let Some((di, si)) = root_pair {
            let dt = (sg[si].w_axis.truncate() - src_rest_g[si].w_axis.truncate()) * hip_scale;
            let p = dst.nodes[di].t + dst.root.inverse().transform_vector3(dt);
            root_trans.push(p.extend(0.0));
        }
    }

    let mut chans = Vec::new();
    for (di, vals) in rot_vals {
        chans.push(Chan { node: di, path: Path::R, times: times.clone(), vals, wvals: Vec::new(), step: false });
    }
    if let Some((di, _)) = root_pair {
        if !root_trans.is_empty() {
            chans.push(Chan { node: di, path: Path::T, times, vals: root_trans, wvals: Vec::new(), step: false });
        }
    }
    Some(Anim { name: an.name.clone(), chans, dur: an.dur })
}

// ============================================================================
// CRITICALLY DAMPED SPRINGS (Holden), QUINTIC INERTIALIZATION (Bollo) & ANIMATION LINT (BoneDry)
// ============================================================================

/// Exact closed-form critically damped spring in R^3 (Holden): timestep-independent semigroup property.
#[allow(dead_code)]
pub fn spring_damper_r3(x: Vec3, v: Vec3, target: Vec3, halflife: f32, dt: f32) -> (Vec3, Vec3) {
    if halflife <= 1e-6 {
        return (target, Vec3::ZERO);
    }
    let y = (4.0 * 0.6931472) / halflife; // 4 * ln(2) / halflife -> damping = 2*w
    let w = y * 0.5;
    let j0 = x - target;
    let j1 = v + j0 * w;
    let eydt = (-w * dt).exp();
    let nx = eydt * (j0 + j1 * dt) + target;
    let nv = eydt * (v - j1 * w * dt);
    (nx, nv)
}

/// Exact closed-form critically damped spring in SO(3) (antipodally aligned quaternions).
#[allow(dead_code)]
pub fn spring_damper_so3(q: Quat, omega: Vec3, target: Quat, halflife: f32, dt: f32) -> (Quat, Vec3) {
    if halflife <= 1e-6 {
        return (target.normalize(), Vec3::ZERO);
    }
    let q_aligned = if q.dot(target) < 0.0 { -q } else { q };
    let rel = (q_aligned * target.conjugate()).normalize();
    let (axis, angle) = rel.to_axis_angle();
    let j0 = axis * angle;
    let w = (2.0 * 0.6931472) / halflife;
    let j1 = omega + j0 * w;
    let eydt = (-w * dt).exp();
    let rot_vec = eydt * (j0 + j1 * dt);
    let n_omega = eydt * (omega - j1 * w * dt);
    let r_len = rot_vec.length();
    let dq = if r_len > 1e-6 { Quat::from_axis_angle(rot_vec / r_len, r_len) } else { Quat::IDENTITY };
    ((dq * target).normalize(), n_omega)
}

/// Non-overshooting quintic inertialization (Bollo 2017): blends offset `x0` with velocity `v0` to 0 over `duration`.
pub fn bollo_inertialize(x0: f32, v0: f32, t: f32, duration: f32) -> f32 {
    if duration <= 1e-6 || t >= duration {
        return 0.0;
    }
    if t <= 0.0 {
        return x0;
    }
    // Clamp effective duration when v0 points toward 0 to guarantee zero overshoot
    let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
    let ax0 = x0.abs();
    let av0 = v0 * sign;
    let t1 = if av0 < -1e-6 { duration.min(-5.0 * ax0 / av0) } else { duration };
    if t >= t1 {
        return 0.0;
    }
    let a0 = (-8.0 * av0 * t1 - 20.0 * ax0) / (t1 * t1);
    let a0 = a0.min(0.0); // guarantees non-overshoot
    let t2 = t1 * t1;
    let t3 = t2 * t1;
    let t4 = t3 * t1;
    let t5 = t4 * t1;
    let c3 = -(10.0 * ax0 + 6.0 * av0 * t1 + 1.5 * a0 * t2) / t3;
    let c4 = (15.0 * ax0 + 8.0 * av0 * t1 + 1.5 * a0 * t2) / t4;
    let c5 = -(6.0 * ax0 + 3.0 * av0 * t1 + 0.5 * a0 * t2) / t5;
    let s = (((c5 * t + c4) * t + c3) * t + 0.5 * a0) * t * t + av0 * t + ax0;
    sign * s
}

fn is_foot_name(name: &str) -> bool {
    let c = canonical_bone(name);
    let lo = name.to_ascii_lowercase();
    c.ends_with("foot") || c.ends_with("toe") || lo.contains("foot") || lo.contains("ankle") || lo.contains("toe")
}

fn is_hinge_joint_name(name: &str) -> bool {
    let c = canonical_bone(name);
    let lo = name.to_ascii_lowercase();
    c.ends_with("lowerarm")
        || c.ends_with("lowerleg")
        || lo.contains("elbow")
        || lo.contains("knee")
        || lo.contains("forearm")
        || lo.contains("shin")
        || lo.contains("calf")
}

fn is_extremity_name(name: &str) -> bool {
    let c = canonical_bone(name);
    let lo = name.to_ascii_lowercase();
    is_foot_name(name)
        || c.ends_with("hand")
        || lo.contains("hand")
        || lo.contains("wrist")
        || lo.contains("paw")
        || lo.contains("claw")
}

/// Physical kinematic audit over a posed `Rig` across frames:
/// - `FOOT_SLIDING`: horizontal displacement of low/planted foot bones during stance frames.
/// - `JOINT_FLIP`: elbow/knee bend angle inversion relative to rest/expected bend direction.
/// - `IK_OVERREACH`: limb target distance exceeding total bone chain length.
/// - `EXTREMITY_JUMP`: sudden frame-to-frame jump in hand/foot position on non-cut frames.
pub fn audit_rig_kinematics(
    obj_name: &str,
    rig: &Rig,
    obj_world: &[Mat4],
    poses: &[Vec<Mat4>],
    frame_nums: &[i64],
    iks_per_frame: &[Vec<IkSolved>],
    cuts: &[bool],
) -> Vec<serde_json::Value> {
    use serde_json::json;
    let nf = poses.len();
    if nf < 2 || rig.nodes.is_empty() {
        return Vec::new();
    }
    let mut issues = Vec::new();
    let rest_trs: Vec<(Vec3, Quat, Vec3)> = rig.nodes.iter().map(|n| (n.t, n.r, n.s)).collect();
    let rest_g = rig.compute_globals(&rest_trs);

    // 1. FOOT_SLIDING on planted foot/toe/ankle bones
    for (bi, nd) in rig.nodes.iter().enumerate() {
        if !is_foot_name(&nd.name) {
            continue;
        }
        let world_p: Vec<Vec3> = (0..nf).map(|f| (obj_world[f] * poses[f][bi]).w_axis.truncate()).collect();
        let z_floor = world_p.iter().map(|p| p.z).fold(f32::MAX, f32::min);
        for f in 1..nf {
            if cuts.get(f).copied().unwrap_or(false) {
                continue;
            }
            let (p0, p1) = (world_p[f - 1], world_p[f]);
            let planted = p0.z <= z_floor + 0.05 && p1.z <= z_floor + 0.05 && (p1.z - p0.z).abs() < 0.015;
            if planted {
                let horiz = (p1.x - p0.x).hypot(p1.y - p0.y);
                if horiz > 0.015 {
                    issues.push(json!({
                        "code": "FOOT_SLIDING",
                        "frame": frame_nums[f],
                        "object": obj_name,
                        "bone": nd.name,
                        "slide_m": (horiz * 1000.0).round() / 1000.0,
                        "hint": "planted foot slides horizontally during stance; pin foot with IK or match root velocity to stride"
                    }));
                }
            }
        }
    }

    // 2. JOINT_FLIP on hinge joints (elbows / knees)
    for (ji, nd) in rig.nodes.iter().enumerate() {
        if !is_hinge_joint_name(&nd.name) {
            continue;
        }
        let Some(pi) = nd.parent else { continue };
        let Some(ci) = rig.nodes.iter().position(|n| n.parent == Some(ji)) else { continue };
        let u0 = (rest_g[ji].w_axis.truncate() - rest_g[pi].w_axis.truncate()).normalize_or_zero();
        let v0 = (rest_g[ci].w_axis.truncate() - rest_g[ji].w_axis.truncate()).normalize_or_zero();
        let cr0 = u0.cross(v0);
        let mut ref_local: Option<Vec3> = if cr0.length() > 0.05 {
            let pr0 = rest_g[pi].to_scale_rotation_translation().1;
            Some((pr0.conjugate() * cr0.normalize()).normalize_or_zero())
        } else {
            None
        };
        for f in 0..nf {
            let pa = poses[f][pi].w_axis.truncate();
            let pb = poses[f][ji].w_axis.truncate();
            let pc = poses[f][ci].w_axis.truncate();
            let u = (pb - pa).normalize_or_zero();
            let v = (pc - pb).normalize_or_zero();
            let cr = u.cross(v);
            if cr.length() > 0.15 {
                let pr = poses[f][pi].to_scale_rotation_translation().1;
                let cur_local = (pr.conjugate() * cr.normalize()).normalize_or_zero();
                if let Some(rl) = ref_local {
                    let d = cur_local.dot(rl);
                    if d < -0.5 {
                        issues.push(json!({
                            "code": "JOINT_FLIP",
                            "frame": frame_nums[f],
                            "object": obj_name,
                            "bone": nd.name,
                            "dot": (d * 1000.0).round() / 1000.0,
                            "hint": "elbow/knee bend inverted relative to rest/expected bend direction; add or adjust an IK pole target"
                        }));
                    }
                } else {
                    ref_local = Some(cur_local);
                }
            }
        }
    }

    // 3. IK_OVERREACH when target distance exceeds total bone chain length
    for (f, iks) in iks_per_frame.iter().enumerate().take(nf) {
        for ik in iks {
            if ik.influence <= 1e-5 || ik.chain_len < 2 || ik.stretch {
                continue;
            }
            let Some(eff) = rig.nodes.iter().position(|n| n.name == ik.bone) else { continue };
            let mut chain = vec![eff];
            let mut cur = eff;
            for _ in 0..ik.chain_len {
                let Some(p) = rig.nodes[cur].parent else { break };
                chain.push(p);
                cur = p;
            }
            if chain.len() < 3 {
                continue;
            }
            chain.reverse();
            let total_len: f32 = chain
                .windows(2)
                .map(|w| (rest_g[w[1]].w_axis.truncate() - rest_g[w[0]].w_axis.truncate()).length())
                .sum();
            let root_p = poses[f][chain[0]].w_axis.truncate();
            let dist = (ik.target - root_p).length();
            if total_len > 1e-4 && dist > total_len * 1.02 {
                issues.push(json!({
                    "code": "IK_OVERREACH",
                    "frame": frame_nums[f],
                    "object": obj_name,
                    "bone": ik.bone,
                    "target_dist_m": (dist * 1000.0).round() / 1000.0,
                    "chain_len_m": (total_len * 1000.0).round() / 1000.0,
                    "overreach_m": ((dist - total_len) * 1000.0).round() / 1000.0,
                    "hint": "IK target distance exceeds bone chain length; move target closer, advance root, or enable stretch"
                }));
            }
        }
    }

    // 4. EXTREMITY_JUMP on hands/feet across non-cut frames
    for (bi, nd) in rig.nodes.iter().enumerate() {
        if !is_extremity_name(&nd.name) {
            continue;
        }
        let world_p: Vec<Vec3> = (0..nf).map(|f| (obj_world[f] * poses[f][bi]).w_axis.truncate()).collect();
        let sp: Vec<f32> = (0..nf).map(|f| if f == 0 { 0.0 } else { (world_p[f] - world_p[f - 1]).length() }).collect();
        for f in 1..nf {
            if cuts.get(f).copied().unwrap_or(false) {
                continue;
            }
            let prev_sp = if f > 1 && !cuts.get(f - 1).copied().unwrap_or(false) { sp[f - 1] } else { 0.0 };
            let next_sp = if f + 1 < nf && !cuts.get(f + 1).copied().unwrap_or(false) { sp[f + 1] } else { 0.0 };
            let nbr = prev_sp.max(next_sp);
            if sp[f] > 0.35 && (sp[f] > 3.5 * nbr.max(0.05) || sp[f] > 0.80) {
                issues.push(json!({
                    "code": "EXTREMITY_JUMP",
                    "frame": frame_nums[f],
                    "object": obj_name,
                    "bone": nd.name,
                    "jump_m": (sp[f] * 1000.0).round() / 1000.0,
                    "hint": "sudden single-frame extremity jump on a non-cut frame; add in-betweens or check for IK/pose popping"
                }));
            }
        }
    }

    issues
}

/// Deterministic animation lint (BoneDry `animsmith`-style): emits clean `{"ok": true}` when defect-free.
/// Detects: `QUAT_FLIP` (>170 deg between consecutive frames), `LOOP_CLOSURE`, `SWEPT_COLLISION`,
/// and physical kinematic defects (`FOOT_SLIDING`, `JOINT_FLIP`, `IK_OVERREACH`, `EXTREMITY_JUMP`).
#[allow(dead_code)]
pub fn lint_animation(sc: &crate::scene::Scene, frames: &[crate::scene::Frame]) -> serde_json::Value {
    lint_animation_with_base(sc, frames, None)
}

/// Same as `lint_animation`, additionally loading GLB skeletons relative to `base_dir` for full rig kinematic auditing.
pub fn lint_animation_with_base(
    sc: &crate::scene::Scene,
    frames: &[crate::scene::Frame],
    base_dir: Option<&std::path::Path>,
) -> serde_json::Value {
    let mut issues: Vec<serde_json::Value> = Vec::new();
    let n_obj = sc.objects.len();
    if frames.len() < 2 || n_obj == 0 {
        return serde_json::json!({"ok": true, "frames": frames.len()});
    }

    let nf = frames.len();
    let fnum: Vec<i64> = frames.iter().map(|f| f.f).collect();
    let mut cur_loc: Vec<Vec3> = sc.objects.iter().map(|o| Vec3::from(o.loc)).collect();
    let mut cur_rot: Vec<Vec3> = sc.objects.iter().map(|o| Vec3::from(o.rot)).collect();
    let mut cur_scale: Vec<Vec3> = sc.objects.iter().map(|o| Vec3::from(o.scale)).collect();
    let mut cur_hide: Vec<bool> = sc.objects.iter().map(|o| o.hide).collect();
    let mut cur_anim_t: Vec<Option<f32>> = vec![None; n_obj];
    let mut cur_pose: Vec<Over> = vec![Over::default(); n_obj];

    // Apply initial object variations if set
    for (i, o) in sc.objects.iter().enumerate() {
        if let Some(vname) = o.variation.as_deref().filter(|s| !s.is_empty()) {
            if let Some(vs) = o.variations.get(vname) {
                if let Some(l) = vs.loc { cur_loc[i] = Vec3::from(l); }
                if let Some(r) = vs.rot { cur_rot[i] = Vec3::from(r); }
                if let Some(s) = vs.scale { cur_scale[i] = Vec3::from(s); }
                if let Some(h) = vs.hide { cur_hide[i] = h; }
                if let Some(b) = &vs.bones {
                    for (bn, bp) in b {
                        cur_pose[i].bones.insert(bn.clone(), (Vec3::from(bp.rot), Vec3::from(bp.loc), bp.scale.map(Vec3::from)));
                    }
                }
                if let Some(m) = &vs.morph {
                    for (mk, mv) in m {
                        cur_pose[i].morph.insert(mk.clone(), *mv);
                    }
                }
            }
        }
    }

    // Topological order for parent hierarchy
    let mut parent_order = Vec::with_capacity(n_obj);
    let mut vis_ord = vec![false; n_obj];
    fn visit_p(i: usize, objs: &[crate::scene::Object], vis: &mut [bool], out: &mut Vec<usize>) {
        if vis[i] { return; }
        vis[i] = true;
        if let Some(p) = objs[i].parent.filter(|&p| p < objs.len()) {
            visit_p(p, objs, vis, out);
        }
        out.push(i);
    }
    for i in 0..n_obj {
        visit_p(i, &sc.objects, &mut vis_ord, &mut parent_order);
    }

    let mut first_loc: Vec<Vec3> = Vec::new();
    let mut first_rot: Vec<Vec3> = Vec::new();
    let mut prev_loc = cur_loc.clone();
    let mut prev_q: Vec<Quat> = cur_rot
        .iter()
        .map(|r| Quat::from_euler(glam::EulerRot::XYZ, r.x, r.y, r.z))
        .collect();

    let mut world_tracks: Vec<Vec<Mat4>> = vec![Vec::with_capacity(nf); n_obj];
    let mut hide_tracks: Vec<Vec<bool>> = vec![Vec::with_capacity(nf); n_obj];
    let mut pose_tracks: Vec<Vec<Over>> = vec![Vec::with_capacity(nf); n_obj];
    let mut anim_t_tracks: Vec<Vec<Option<f32>>> = vec![Vec::with_capacity(nf); n_obj];
    let mut cam_cuts = vec![false; nf];
    cam_cuts[0] = true;
    let mut prev_cam: Option<crate::scene::Cam> = None;

    for (fi, fr) in frames.iter().enumerate() {
        if let Some(c) = &fr.cam {
            if let Some(pc) = &prev_cam {
                if Vec3::from(pc.pos).distance(Vec3::from(c.pos)) > 0.6
                    || Vec3::from(pc.target).distance(Vec3::from(c.target)) > 1.5
                    || (pc.lens - c.lens).abs() > 1.0
                {
                    cam_cuts[fi] = true;
                }
            }
            prev_cam = Some(c.clone());
        }
        for (k, d) in &fr.set {
            let idx = k
                .parse::<usize>()
                .ok()
                .filter(|&i| i < n_obj)
                .or_else(|| sc.objects.iter().position(|o| o.name == *k));
            let Some(i) = idx else { continue };
            if let Some(vname) = &d.variation {
                // Reset to base state before applying named variation
                cur_loc[i] = Vec3::from(sc.objects[i].loc);
                cur_rot[i] = Vec3::from(sc.objects[i].rot);
                cur_scale[i] = Vec3::from(sc.objects[i].scale);
                cur_hide[i] = sc.objects[i].hide;
                cur_pose[i].bones.clear();
                cur_pose[i].morph.clear();
                if !vname.is_empty() {
                    if let Some(vs) = sc.objects[i].variations.get(vname) {
                        if let Some(l) = vs.loc { cur_loc[i] = Vec3::from(l); }
                        if let Some(r) = vs.rot { cur_rot[i] = Vec3::from(r); }
                        if let Some(s) = vs.scale { cur_scale[i] = Vec3::from(s); }
                        if let Some(h) = vs.hide { cur_hide[i] = h; }
                        if let Some(b) = &vs.bones {
                            for (bn, bp) in b {
                                cur_pose[i].bones.insert(bn.clone(), (Vec3::from(bp.rot), Vec3::from(bp.loc), bp.scale.map(Vec3::from)));
                            }
                        }
                        if let Some(m) = &vs.morph {
                            for (mk, mv) in m {
                                cur_pose[i].morph.insert(mk.clone(), *mv);
                            }
                        }
                    }
                }
            }
            if let Some(l) = d.loc {
                cur_loc[i] = Vec3::from(l);
            }
            if let Some(r) = d.rot {
                cur_rot[i] = Vec3::from(r);
            }
            if let Some(s) = d.scale {
                cur_scale[i] = Vec3::from(s);
            }
            if let Some(h) = d.hide {
                cur_hide[i] = h;
            }
            if let Some(at) = d.anim_t {
                cur_anim_t[i] = Some(at);
            }
            if let Some(b) = &d.bones {
                for (bn, bp) in b {
                    cur_pose[i].bones.insert(bn.clone(), (Vec3::from(bp.rot), Vec3::from(bp.loc), bp.scale.map(Vec3::from)));
                }
            }
            if let Some(m) = &d.morph {
                for (mk, mv) in m {
                    cur_pose[i].morph.insert(mk.clone(), *mv);
                }
            }
        }

        let mut wm = vec![Mat4::IDENTITY; n_obj];
        for &i in &parent_order {
            let l = Mat4::from_scale_rotation_translation(
                cur_scale[i],
                Quat::from_euler(glam::EulerRot::ZYX, cur_rot[i].z, cur_rot[i].y, cur_rot[i].x),
                cur_loc[i],
            );
            wm[i] = match sc.objects[i].parent.filter(|&p| p < n_obj) {
                Some(p) => wm[p] * l,
                None => l,
            };
        }
        for i in 0..n_obj {
            world_tracks[i].push(wm[i]);
            hide_tracks[i].push(cur_hide[i]);
            pose_tracks[i].push(cur_pose[i].clone());
            anim_t_tracks[i].push(cur_anim_t[i]);
        }

        let cur_q: Vec<Quat> = cur_rot
            .iter()
            .map(|r| Quat::from_euler(glam::EulerRot::XYZ, r.x, r.y, r.z))
            .collect();

        if fi == 0 {
            first_loc = cur_loc.clone();
            first_rot = cur_rot.clone();
        } else {
            // 1. QUAT_FLIP: >170 deg angular jump in a single frame
            for i in 0..n_obj {
                let d_euler = (cur_rot[i] - Vec3::from(sc.objects[i].rot)).length();
                if d_euler > 1e-4 {
                    let dot = prev_q[i].dot(cur_q[i]).clamp(-1.0, 1.0);
                    let ang_deg = 2.0 * dot.abs().acos().to_degrees();
                    if dot < 0.0 && ang_deg > 170.0 {
                        issues.push(serde_json::json!({
                            "code": "QUAT_FLIP",
                            "frame": fr.f,
                            "object": sc.objects[i].name,
                            "angle_deg": (ang_deg * 10.0).round() / 10.0
                        }));
                    }
                }
            }
            // 2. Simplified SWEPT_COLLISION: motion midpoints of two dynamic objects overlapping (< 0.05m)
            for a in 0..n_obj {
                let da = cur_loc[a] - prev_loc[a];
                if da.length_squared() < 1e-6 {
                    continue;
                }
                for b in (a + 1)..n_obj {
                    let db = cur_loc[b] - prev_loc[b];
                    if db.length_squared() < 1e-6 {
                        continue;
                    }
                    let mid_a = (prev_loc[a] + cur_loc[a]) * 0.5;
                    let mid_b = (prev_loc[b] + cur_loc[b]) * 0.5;
                    if mid_a.distance(mid_b) < 0.05 {
                        issues.push(serde_json::json!({
                            "code": "SWEPT_COLLISION",
                            "frame": fr.f,
                            "objects": [sc.objects[a].name, sc.objects[b].name],
                            "dist_m": (mid_a.distance(mid_b) * 1000.0).round() / 1000.0
                        }));
                    }
                }
            }
        }
        prev_loc = cur_loc.clone();
        prev_q = cur_q;
    }

    // 3. LOOP_CLOSURE (flags near-cyclic animations >= 4 frames that close with a 1cm..15cm gap)
    if frames.len() >= 4 {
        for i in 0..n_obj {
            let gap = first_loc[i].distance(cur_loc[i]);
            let rot_gap = (first_rot[i] - cur_rot[i]).length();
            if gap > 0.01 && gap < 0.15 {
                issues.push(serde_json::json!({
                    "code": "LOOP_CLOSURE",
                    "object": sc.objects[i].name,
                    "gap_m": (gap * 1000.0).round() / 1000.0,
                    "rot_gap_rad": (rot_gap * 1000.0).round() / 1000.0
                }));
            }
        }
    }

    // 4. Physical kinematic checks over scene objects & loaded GLB rigs
    let stepped = stepped_objects(sc);
    for i in 0..n_obj {
        let name = &sc.objects[i].name;
        let is_stepped = stepped.contains(name);
        let obj_cuts: Vec<bool> = (0..nf)
            .map(|f| {
                if f == 0 {
                    true
                } else {
                    cam_cuts[f] || hide_tracks[i][f] || hide_tracks[i][f - 1] || is_stepped
                }
            })
            .collect();
        let wp: Vec<Vec3> = world_tracks[i].iter().map(|m| m.w_axis.truncate()).collect();

        // 4a. Object-level FOOT_SLIDING for foot/ankle objects (e.g. procedural rigs)
        if is_foot_name(name) {
            let z_floor = wp.iter().map(|p| p.z).fold(f32::MAX, f32::min);
            for f in 1..nf {
                if obj_cuts[f] {
                    continue;
                }
                let (p0, p1) = (wp[f - 1], wp[f]);
                if p0.z <= z_floor + 0.05 && p1.z <= z_floor + 0.05 && (p1.z - p0.z).abs() < 0.015 {
                    let horiz = (p1.x - p0.x).hypot(p1.y - p0.y);
                    if horiz > 0.015 {
                        issues.push(serde_json::json!({
                            "code": "FOOT_SLIDING",
                            "frame": fnum[f],
                            "object": name,
                            "slide_m": (horiz * 1000.0).round() / 1000.0,
                            "hint": "planted foot slides horizontally during stance; pin foot with IK or match root velocity to stride"
                        }));
                    }
                }
            }
        }

        // 4b. Object-level JOINT_FLIP on parented elbow/knee chains
        if is_hinge_joint_name(name) {
            if let Some(pi) = sc.objects[i].parent.filter(|&p| p < n_obj) {
                if let Some(ci) = sc.objects.iter().position(|o| o.parent == Some(i)) {
                    let mut ref_local: Option<Vec3> = None;
                    for f in 0..nf {
                        let pa = world_tracks[pi][f].w_axis.truncate();
                        let pb = world_tracks[i][f].w_axis.truncate();
                        let pc = world_tracks[ci][f].w_axis.truncate();
                        let u = (pb - pa).normalize_or_zero();
                        let v = (pc - pb).normalize_or_zero();
                        let cr = u.cross(v);
                        if cr.length() > 0.15 {
                            let pr = world_tracks[pi][f].to_scale_rotation_translation().1;
                            let cur_local = (pr.conjugate() * cr.normalize()).normalize_or_zero();
                            if let Some(rl) = ref_local {
                                let d = cur_local.dot(rl);
                                if d < -0.5 {
                                    issues.push(serde_json::json!({
                                        "code": "JOINT_FLIP",
                                        "frame": fnum[f],
                                        "object": name,
                                        "dot": (d * 1000.0).round() / 1000.0,
                                        "hint": "elbow/knee bend inverted relative to expected bend direction"
                                    }));
                                }
                            } else {
                                ref_local = Some(cur_local);
                            }
                        }
                    }
                }
            }
        }

        // 4c. Manual bone-override JOINT_FLIP on hinge bones when GLB file is not loaded
        let mut bone_names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for p in &pose_tracks[i] {
            for bn in p.bones.keys() {
                if is_hinge_joint_name(bn) {
                    bone_names.insert(bn.clone());
                }
            }
        }
        let glb_rig_loaded = if let (crate::scene::Kind::Glb { path, .. }, Some(base)) = (&sc.objects[i].kind, base_dir) {
            let p = std::path::Path::new(path);
            let full = if p.is_absolute() { p.to_path_buf() } else { base.join(p) };
            full.exists()
        } else {
            false
        };
        if !glb_rig_loaded {
            for bn in bone_names {
                let mut ref_axis: Option<(usize, f32)> = None;
                for f in 0..nf {
                    let Some((rot, _, _)) = pose_tracks[i][f].bones.get(&bn) else { continue };
                    if let Some((ax, sign)) = ref_axis {
                        let v = rot[ax];
                        if v * sign < -0.25 {
                            issues.push(serde_json::json!({
                                "code": "JOINT_FLIP",
                                "frame": fnum[f],
                                "object": name,
                                "bone": bn,
                                "angle_rad": (v * 1000.0).round() / 1000.0,
                                "hint": "hinge bone rotation inverted past 0 relative to initial bend direction"
                            }));
                        }
                    } else {
                        let (ax, val) = [0usize, 1, 2]
                            .into_iter()
                            .map(|a| (a, rot[a]))
                            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                            .unwrap();
                        if val.abs() > 0.25 {
                            ref_axis = Some((ax, val.signum()));
                        }
                    }
                }
            }
        }

        // 4d. Object-level EXTREMITY_JUMP on non-cut frames
        let sp: Vec<f32> = (0..nf).map(|f| if f == 0 { 0.0 } else { (wp[f] - wp[f - 1]).length() }).collect();
        let is_ext = is_extremity_name(name);
        for f in 1..nf {
            if obj_cuts[f] {
                continue;
            }
            let prev_sp = if f > 1 && !obj_cuts[f - 1] { sp[f - 1] } else { 0.0 };
            let next_sp = if f + 1 < nf && !obj_cuts[f + 1] { sp[f + 1] } else { 0.0 };
            let nbr = prev_sp.max(next_sp);
            let jumped = if is_ext {
                sp[f] > 0.35 && (sp[f] > 3.5 * nbr.max(0.05) || sp[f] > 0.80)
            } else {
                sp[f] > 0.80 && ((f + 1 < nf && sp[f] > 4.0 * nbr.max(0.05)) || (sp[f] > 1.5 && prev_sp < 0.25))
            };
            if jumped {
                issues.push(serde_json::json!({
                    "code": "EXTREMITY_JUMP",
                    "frame": fnum[f],
                    "object": name,
                    "jump_m": (sp[f] * 1000.0).round() / 1000.0,
                    "hint": "sudden single-frame position jump on a non-cut frame; add in-betweens or mark a cut"
                }));
            }
        }

        // 4e. Full GLB skeletal kinematic audit when GLB file is available on disk
        if let (
            crate::scene::Kind::Glb { path, anim, anim_speed, anim_offset, anim_loop, nla, ik, .. },
            Some(base),
        ) = (&sc.objects[i].kind, base_dir)
        {
            let p = std::path::Path::new(path);
            let full = if p.is_absolute() { p.to_path_buf() } else { base.join(p) };
            if let Ok(glb) = crate::geom::load_glb(&full.to_string_lossy()) {
                if let Some(rig) = &glb.rig {
                    let ai = anim.as_deref().and_then(|a| rig.find(a));
                    let mut poses = Vec::with_capacity(nf);
                    let mut iks_per_frame = Vec::with_capacity(nf);
                    for f in 0..nf {
                        let tq = frames[f].t.unwrap_or(frames[f].f as f32 / sc.fps);
                        let at = anim_t_tracks[i][f].unwrap_or(tq * anim_speed + anim_offset);
                        let inv = world_tracks[i][f].inverse();
                        let mut iks = Vec::with_capacity(ik.len());
                        for spec in ik {
                            let target = if let Some(ti) = spec.target_obj.filter(|&k| k < n_obj) {
                                inv.transform_point3(world_tracks[ti][f].w_axis.truncate())
                            } else if let Some(t3) = spec.target {
                                Vec3::from(t3)
                            } else {
                                continue;
                            };
                            let pole = if let Some(pi) = spec.pole_obj.filter(|&k| k < n_obj) {
                                Some(inv.transform_point3(world_tracks[pi][f].w_axis.truncate()))
                            } else {
                                spec.pole.map(Vec3::from)
                            };
                            iks.push(IkSolved {
                                bone: spec.bone.clone(),
                                target,
                                pole,
                                chain_len: spec.chain_len,
                                influence: spec.influence,
                                stretch: spec.stretch,
                            });
                        }
                        let (g, _) = rig.pose_full(ai, at, *anim_loop, &pose_tracks[i][f], nla, &[], &iks);
                        poses.push(g);
                        iks_per_frame.push(iks);
                    }
                    issues.extend(audit_rig_kinematics(name, rig, &world_tracks[i], &poses, &fnum, &iks_per_frame, &obj_cuts));
                }
            }
        }
    }

    let style = motion_style(sc, frames);
    let mut rep = if issues.is_empty() {
        serde_json::json!({"ok": true, "frames": frames.len()})
    } else {
        serde_json::json!({"ok": false, "frames": frames.len(), "issues": issues})
    };
    if !style.is_empty() {
        rep["style"] = serde_json::Value::Array(style);
    }
    rep
}

/// Objects whose curves are stepped on purpose (`constant` or `steps` keys, `hold` > 1): their holds and jumps are
/// the look, not a flaw.
fn stepped_objects(sc: &crate::scene::Scene) -> std::collections::HashSet<String> {
    let mut out = std::collections::HashSet::new();
    for c in &sc.anim {
        let txt = serde_json::to_string(&c.keys).unwrap_or_default();
        let stepped = c.hold > 1
            || matches!(c.interp.as_deref(), Some("constant" | "steps"))
            || txt.contains("\"constant\"")
            || txt.contains("\"steps\"");
        if !stepped {
            continue;
        }
        let names: Vec<String> = if c.targets.is_empty() {
            vec![c.path.clone()]
        } else {
            c.targets.iter().map(|t| c.path.replace('*', t)).collect()
        };
        for p in names {
            if let Some(rest) = p.strip_prefix("objects.") {
                // the object name is everything before the last field (names may contain dots)
                for o in &sc.objects {
                    if rest.starts_with(&format!("{}.", o.name)) {
                        out.insert(o.name.clone());
                    }
                }
            }
        }
    }
    out
}

/// Motion-craft notes (style, never errors: `ok` does not change). Per moving object:
/// `DEAD_HOLD` (15+ still frames between two moves: a hold with nothing happening), `ABRUPT_STOP` / `ABRUPT_START`
/// (full speed to rest, or rest to full speed, in one frame: no ease), `LINEAR_MOTION` (8+ frames at one constant
/// velocity: reads mechanical), `POP` (one frame jumps 4x farther than its neighbours), and across objects
/// `SYNCED_START` (3+ objects start moving on the same frame: offset them with `stagger`). Objects animated with
/// stepped curves on purpose skip the hold and jump rules.
pub fn motion_style(sc: &crate::scene::Scene, frames: &[crate::scene::Frame]) -> Vec<serde_json::Value> {
    use serde_json::json;
    let n_obj = sc.objects.len();
    if frames.len() < 3 || n_obj == 0 {
        return Vec::new();
    }
    // world-independent pose track per object: location, plus rotation as a second "is it moving" signal
    let mut loc: Vec<Vec3> = sc.objects.iter().map(|o| Vec3::from(o.loc)).collect();
    let mut rot: Vec<Vec3> = sc.objects.iter().map(|o| Vec3::from(o.rot)).collect();
    let mut tl: Vec<Vec<Vec3>> = vec![Vec::with_capacity(frames.len()); n_obj];
    let mut tr: Vec<Vec<Vec3>> = vec![Vec::with_capacity(frames.len()); n_obj];
    let fnum: Vec<i64> = frames.iter().map(|f| f.f).collect();
    for fr in frames {
        for (k, d) in &fr.set {
            let idx = k.parse::<usize>().ok().filter(|&i| i < n_obj).or_else(|| sc.objects.iter().position(|o| o.name == *k));
            let Some(i) = idx else { continue };
            if let Some(l) = d.loc {
                loc[i] = Vec3::from(l);
            }
            if let Some(r) = d.rot {
                rot[i] = Vec3::from(r);
            }
        }
        for i in 0..n_obj {
            tl[i].push(loc[i]);
            tr[i].push(rot[i]);
        }
    }
    let stepped = stepped_objects(sc);
    let mut out = Vec::new();
    let mut starts: std::collections::BTreeMap<i64, Vec<String>> = std::collections::BTreeMap::new();
    const STILL: f32 = 1e-4; // m (or rad) per frame
    for i in 0..n_obj {
        let name = &sc.objects[i].name;
        let n = tl[i].len();
        // speed into frame k (k >= 1)
        let sp: Vec<f32> = (0..n).map(|k| if k == 0 { 0.0 } else { (tl[i][k] - tl[i][k - 1]).length() }).collect();
        let sr: Vec<f32> = (0..n).map(|k| if k == 0 { 0.0 } else { (tr[i][k] - tr[i][k - 1]).length() }).collect();
        let moving: Vec<bool> = (0..n).map(|k| k > 0 && (sp[k] > STILL || sr[k] > STILL)).collect();
        if !moving.iter().any(|m| *m) {
            continue;
        }
        let peak = sp.iter().cloned().fold(0.0, f32::max);
        let is_stepped = stepped.contains(name);
        // starts of motion (rest -> moving), for SYNCED_START
        for k in 1..n {
            if moving[k] && (k == 1 || !moving[k - 1]) {
                starts.entry(fnum[k]).or_default().push(name.clone());
            }
        }
        if !is_stepped {
            // DEAD_HOLD: a still run of 15+ frames with motion on both sides
            let mut k = 1;
            while k < n {
                if !moving[k] {
                    let a = k;
                    while k < n && !moving[k] {
                        k += 1;
                    }
                    let len = k - a;
                    let moved_before = moving[1..a].iter().any(|m| *m);
                    if len >= 15 && moved_before && k < n {
                        out.push(json!({"code": "DEAD_HOLD", "object": name, "frames": [fnum[a], fnum[k - 1]],
                            "hint": "nothing moves for this long between two moves: add a slow drift or idle (noise mod, small scale breath) or cut the hold"}));
                    }
                } else {
                    k += 1;
                }
            }
            // ABRUPT_STOP / ABRUPT_START: a fast move that ends or begins in a single frame
            let fast = (peak * 0.5).max(0.01);
            for k in 2..n {
                if sp[k - 1] >= fast && sp[k] < sp[k - 1] * 0.1 && !moving[k] {
                    out.push(json!({"code": "ABRUPT_STOP", "object": name, "frame": fnum[k],
                        "speed_m_per_frame": (sp[k - 1] * 1000.0).round() / 1000.0,
                        "hint": "it stops dead: ease out (bezier, *_out easing or spring) so the landing has a tail"}));
                }
                if sp[k] >= fast && !moving[k - 1] && k + 1 < n && sp[k + 1] <= sp[k] * 1.5 {
                    out.push(json!({"code": "ABRUPT_START", "object": name, "frame": fnum[k],
                        "speed_m_per_frame": (sp[k] * 1000.0).round() / 1000.0,
                        "hint": "it starts at full speed: ease in, or add a short anticipation before the move"}));
                }
            }
            // POP: one frame much farther than both neighbours
            for k in 2..n.saturating_sub(1) {
                if sp[k] > 0.05 && sp[k] > 4.0 * sp[k - 1].max(sp[k + 1]) {
                    out.push(json!({"code": "POP", "object": name, "frame": fnum[k], "jump_m": (sp[k] * 1000.0).round() / 1000.0,
                        "hint": "a one-frame jump: a missing in-between or a stray key (use `constant` keys if it is a cut)"}));
                }
            }
        }
        // LINEAR_MOTION: 8+ frames at one constant velocity
        // a run keeps the velocity of its first step within 1% (the middle of a slow ease drifts out of it)
        let mut run = 0usize;
        let mut v0 = Vec3::ZERO;
        for k in 2..=n {
            if run == 0 {
                v0 = tl[i][k - 1] - tl[i][k - 2];
            }
            let same = k < n && v0.length() > 1e-3 && {
                let a = tl[i][k] - tl[i][k - 1];
                (a - v0).length() <= 0.01 * v0.length()
            };
            if same {
                run += 1;
            } else {
                if run + 2 >= 8 {
                    out.push(json!({"code": "LINEAR_MOTION", "object": name, "frames": [fnum[k - run - 2], fnum[k - 1]],
                        "hint": "constant speed reads mechanical: ease in and out, or arc the path"}));
                }
                run = 0;
            }
        }
    }
    for (f, names) in starts {
        if names.len() >= 3 {
            out.push(json!({"code": "SYNCED_START", "frame": f, "objects": names,
                "hint": "these start on the same frame: offset them 2-4 frames (`targets` + `stagger` on the curve)"}));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain_rig(names: &[&str], lens: &[f32]) -> Rig {
        let mut nodes = Vec::new();
        for (i, &name) in names.iter().enumerate() {
            let t = if i == 0 { Vec3::ZERO } else { Vec3::new(0.0, lens[i - 1], 0.0) };
            nodes.push(NodeRest { name: name.into(), t, r: Quat::IDENTITY, s: Vec3::ONE, parent: if i == 0 { None } else { Some(i - 1) } });
        }
        let order = (0..nodes.len()).collect();
        Rig { nodes, order, skins: Vec::new(), anims: Vec::new(), prims: Vec::new(), root: Mat4::IDENTITY }
    }

    #[test]
    fn ik_two_bone_and_fabrik_reach_the_target() {
        // analytic 2-bone: root(0) -> mid(1) -> eff(2)
        let rig2 = chain_rig(&["Upper", "Lower", "Foot"], &[1.0, 1.0]);
        let tgt = Vec3::new(1.0, 1.0, 0.0);
        let ik = IkSolved { bone: "Foot".into(), target: tgt, pole: Some(Vec3::new(0.0, 0.5, 1.0)), chain_len: 2, influence: 1.0, stretch: false };
        let (g, _) = rig2.pose_full(None, 0.0, false, &Over::default(), &[], &[], &[ik]);
        let eff = g[2].w_axis.truncate();
        assert!((eff - tgt).length() < 1e-3, "2-bone eff={eff:?}, tgt={tgt:?}");
        assert!(g[1].w_axis.z > 0.1, "the knee should bend towards the pole (+Z): {:?}", g[1].w_axis);

        // FABRIK with 3 bones (4 joints)
        let rig3 = chain_rig(&["B0", "B1", "B2", "Tip"], &[1.0, 1.0, 1.0]);
        let tgt3 = Vec3::new(1.5, 1.2, 0.4);
        let ik3 = IkSolved { bone: "Tip".into(), target: tgt3, pole: None, chain_len: 3, influence: 1.0, stretch: false };
        let (g3, _) = rig3.pose_full(None, 0.0, false, &Over::default(), &[], &[], &[ik3]);
        let eff3 = g3[3].w_axis.truncate();
        assert!((eff3 - tgt3).length() < 1e-2, "FABRIK eff={eff3:?}, tgt={tgt3:?}");
    }

    #[test]
    fn nla_mixes_strips_with_blend_and_additive() {
        let mut rig = chain_rig(&["Root", "Tip"], &[1.0]);
        rig.anims.push(Anim {
            name: "move_x".into(),
            dur: 1.0,
            chans: vec![Chan { node: 0, path: Path::T, times: vec![0.0, 1.0], vals: vec![Vec4::new(0.0, 0.0, 0.0, 0.0), Vec4::new(2.0, 0.0, 0.0, 0.0)], wvals: Vec::new(), step: false }],
        });
        rig.anims.push(Anim {
            name: "lift_z".into(),
            dur: 1.0,
            chans: vec![Chan { node: 0, path: Path::T, times: vec![0.0, 1.0], vals: vec![Vec4::new(0.0, 0.0, 1.0, 0.0), Vec4::new(0.0, 0.0, 1.0, 0.0)], wvals: Vec::new(), step: false }],
        });
        let strips = vec![
            NlaStrip { action: "move_x".into(), start: 0.0.into(), end: Some(2.0.into()), speed: 1.0, repeat: 2.0, blend_in: 0.0, blend_out: 0.0, influence: 1.0, blend: "replace".into() },
            NlaStrip { action: "lift_z".into(), start: 0.0.into(), end: Some(1.0.into()), speed: 1.0, repeat: 1.0, blend_in: 0.5, blend_out: 0.0, influence: 1.0, blend: "add".into() },
        ];
        let (g, _) = rig.pose_full(None, 0.25, false, &Over::default(), &strips, &[], &[]);
        let p = g[0].w_axis.truncate();
        assert!((p.x - 0.5).abs() < 1e-4 && (p.z - 0.5).abs() < 1e-4, "NLA pos={p:?}");
    }

    #[test]
    fn retarget_transfers_animation_between_skeletons_with_different_rest_poses() {
        let mut src = chain_rig(&["mixamorig:Hips", "mixamorig:LeftArm"], &[1.0]);
        let q90 = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        src.anims.push(Anim {
            name: "wave".into(),
            dur: 1.0,
            chans: vec![Chan { node: 1, path: Path::R, times: vec![0.0, 1.0], vals: vec![Vec4::from(Quat::IDENTITY), Vec4::from(q90)], wvals: Vec::new(), step: false }],
        });
        let mut dst = chain_rig(&["hips", "leftUpperArm"], &[1.2]);
        dst.nodes[1].r = Quat::from_rotation_x(0.4); // different rest pose
        let ret = retarget_anim(&src, 0, &dst, Some("auto"), &HashMap::new(), false).unwrap();
        let (g, _) = dst.pose_full(None, 1.0, false, &Over::default(), &[], &[ret], &[]);
        let got_r = g[1].to_scale_rotation_translation().1;
        let expected = (q90 * Quat::from_rotation_x(0.4)).normalize();
        assert!(got_r.dot(expected).abs() > 0.999, "got={got_r:?}, expected={expected:?}");
    }

    #[test]
    fn holden_spring_semigroup_and_bollo_non_overshoot() {
        // Exact R^3 semigroup: 1 step of 0.2s == 4 steps of 0.05s
        let x0 = Vec3::new(2.0, -1.0, 0.5);
        let v0 = Vec3::new(-0.5, 1.2, 0.0);
        let tgt = Vec3::new(0.0, 0.0, 1.0);
        let (x_big, v_big) = spring_damper_r3(x0, v0, tgt, 0.15, 0.2);
        let (mut x, mut v) = (x0, v0);
        for _ in 0..4 {
            (x, v) = spring_damper_r3(x, v, tgt, 0.15, 0.05);
        }
        assert!(x.distance(x_big) < 1e-5 && v.distance(v_big) < 1e-5, "R3 semigroup diverged");

        // SO(3) converges smoothly to target
        let q0 = Quat::IDENTITY;
        let qt = Quat::from_rotation_z(1.2);
        let (q1, _) = spring_damper_so3(q0, Vec3::ZERO, qt, 0.1, 1.0);
        assert!(q1.dot(qt).abs() > 0.999);

        // Bollo inertialize never overshoots zero when x0 > 0
        for step in 0..=20 {
            let t = step as f32 * 0.02;
            let val = bollo_inertialize(1.0, 0.0, t, 0.4);
            assert!(val >= -1e-5 && val <= 1.0001, "overshoot at t={t}: {val}");
        }
        assert_eq!(bollo_inertialize(1.0, 0.0, 0.4, 0.4), 0.0);
    }

    #[test]
    fn lint_animation_detects_loop_closure_and_clean() {
        let sc: crate::scene::Scene = serde_json::from_str(
            r#"{"width":64,"height":64,"objects":[{"name":"a","kind":"mesh","mesh":{"prim":"box","size":[1,1,1]}}]}"#,
        )
        .unwrap();
        let clean: Vec<crate::scene::Frame> = vec![
            serde_json::from_str(r#"{"f":1,"set":{"a":{"loc":[0,0,0]}}}"#).unwrap(),
            serde_json::from_str(r#"{"f":2,"set":{"a":{"loc":[0.5,0,0]}}}"#).unwrap(),
            serde_json::from_str(r#"{"f":3,"set":{"a":{"loc":[0.5,0,0]}}}"#).unwrap(),
            serde_json::from_str(r#"{"f":4,"set":{"a":{"loc":[0,0,0]}}}"#).unwrap(),
        ];
        assert_eq!(lint_animation(&sc, &clean)["ok"], true);

        let bad: Vec<crate::scene::Frame> = vec![
            serde_json::from_str(r#"{"f":1,"set":{"a":{"loc":[0,0,0]}}}"#).unwrap(),
            serde_json::from_str(r#"{"f":2,"set":{"a":{"loc":[0.5,0,0]}}}"#).unwrap(),
            serde_json::from_str(r#"{"f":3,"set":{"a":{"loc":[0.2,0,0]}}}"#).unwrap(),
            serde_json::from_str(r#"{"f":4,"set":{"a":{"loc":[0.05,0,0]}}}"#).unwrap(),
        ];
        let rep = lint_animation(&sc, &bad);
        assert_eq!(rep["ok"], false);
        assert_eq!(rep["issues"][0]["code"], "LOOP_CLOSURE");
    }

    #[test]
    fn motion_style_flags_mechanical_motion_but_not_eased_or_stepped() {
        let sc = |anim: &str| -> crate::scene::Scene {
            serde_json::from_str(&format!(
                r#"{{"width":8,"height":8,"fps":24,"objects":[{{"name":"a","kind":"empty"}},{{"name":"b","kind":"empty"}},{{"name":"c","kind":"empty"}}],"anim":{anim}}}"#
            ))
            .unwrap()
        };
        let frames: Vec<crate::scene::Frame> = (1..=60).map(|f| serde_json::from_str(&format!(r#"{{"f":{f}}}"#)).unwrap()).collect();
        let run = |anim: &str| {
            let s = sc(anim);
            let mut fr = frames.clone();
            crate::curves::apply(&s, &mut fr).unwrap();
            let codes: Vec<String> = motion_style(&s, &fr).iter().map(|v| v["code"].as_str().unwrap().to_string()).collect();
            codes
        };
        // linear move with dead start/stop, three objects in sync, then a long hold and a second move
        let codes = run(r#"[{"path":"objects.*.loc","targets":["a","b","c"],"keys":[[5,[0,0,0]],[15,[1,0,0]],[40,[1,0,0]],[50,[2,0,0]]],"interp":"linear"}]"#);
        for c in ["LINEAR_MOTION", "ABRUPT_STOP", "ABRUPT_START", "SYNCED_START", "DEAD_HOLD"] {
            assert!(codes.iter().any(|x| x == c), "{c} in {codes:?}");
        }
        // eased (bezier) and staggered: none of the mechanical notes
        let codes = run(r#"[{"path":"objects.*.loc","targets":["a","b","c"],"stagger":3,"keys":[[5,[0,0,0]],[15,[1,0,0]]]}]"#);
        assert!(codes.is_empty(), "{codes:?}");
        // on twos: holds and jumps are the look
        let codes = run(r#"[{"path":"objects.a.loc","hold":2,"keys":[[5,[0,0,0]],[15,[1,0,0]],[40,[1,0,0]],[50,[2,0,0]]]}]"#);
        assert!(!codes.iter().any(|c| c == "DEAD_HOLD" || c == "POP" || c.starts_with("ABRUPT")), "{codes:?}");
        // style notes never make the lint fail
        let s = sc(r#"[{"path":"objects.a.loc","keys":[[5,[0,0,0]],[15,[1,0,0]]],"interp":"linear"}]"#);
        let mut fr = frames.clone();
        crate::curves::apply(&s, &mut fr).unwrap();
        let rep = lint_animation(&s, &fr);
        assert_eq!(rep["ok"], true);
        assert!(rep["style"].as_array().is_some_and(|a| !a.is_empty()));
    }

    #[test]
    fn nla_supports_relative_strip_positions() {
        let mut rig = chain_rig(&["Root", "Tip"], &[1.0]);
        rig.anims.push(Anim {
            name: "step_x".into(),
            dur: 1.0,
            chans: vec![Chan { node: 0, path: Path::T, times: vec![0.0, 1.0], vals: vec![Vec4::ZERO, Vec4::new(2.0, 0.0, 0.0, 0.0)], wvals: Vec::new(), step: false }],
        });
        rig.anims.push(Anim {
            name: "lift_z".into(),
            dur: 1.0,
            chans: vec![Chan { node: 0, path: Path::T, times: vec![0.0, 1.0], vals: vec![Vec4::new(0.0, 0.0, 1.0, 0.0), Vec4::new(0.0, 0.0, 1.0, 0.0)], wvals: Vec::new(), step: false }],
        });
        let strips: Vec<NlaStrip> = serde_json::from_str(
            r#"[
                {"action": "step_x", "start": 1.0, "end": "+=2.0", "repeat": 2.0},
                {"action": "lift_z", "start": "<+0.5", "end": ">-0.5", "blend": "add"},
                {"action": "step_x", "start": ">+0.5", "end": "+=1.0"}
            ]"#,
        )
        .unwrap();
        // Strip 0: [1.0, 3.0]; Strip 1: [1.5, 2.5] additive lift_z; Strip 2: [3.0, 4.0] (since prev_end was 2.5, >+0.5 = 3.0)
        let (g_mid, _) = rig.pose_full(None, 2.0, false, &Over::default(), &strips, &[], &[]);
        let p_mid = g_mid[0].w_axis.truncate();
        assert!((p_mid.z - 1.0).abs() < 1e-4, "strip 1 active at t=2.0: {p_mid:?}");
        let (g_late, _) = rig.pose_full(None, 3.5, false, &Over::default(), &strips, &[], &[]);
        let p_late = g_late[0].w_axis.truncate();
        assert!((p_late.x - 1.0).abs() < 1e-4 && p_late.z.abs() < 1e-4, "strip 2 active at t=3.5: {p_late:?}");
    }

    #[test]
    fn trapezoidal_ramp_and_expressive_easings_behave_as_expected() {
        // Trapezoidal ramp: endpoints exact, symmetric, constant cruise velocity on [r, 1-r]
        let r = DEFAULT_RAMP_FRACTION;
        assert_eq!(trapezoidal_ramp(0.0, r), 0.0);
        assert_eq!(trapezoidal_ramp(1.0, r), 1.0);
        assert!((trapezoidal_ramp(0.5, r) - 0.5).abs() < 1e-12);
        let cruise_v = 1.0 / (1.0 - r);
        let v1 = (trapezoidal_ramp(0.35, r) - trapezoidal_ramp(0.25, r)) / 0.10;
        let v2 = (trapezoidal_ramp(0.75, r) - trapezoidal_ramp(0.65, r)) / 0.10;
        assert!((v1 - cruise_v).abs() < 1e-9 && (v2 - cruise_v).abs() < 1e-9, "v1={v1} v2={v2}");
        // Accelerating at start, decelerating at end
        let v_start = (trapezoidal_ramp(0.05, r) - trapezoidal_ramp(0.0, r)) / 0.05;
        let v_end = (trapezoidal_ramp(1.0, r) - trapezoidal_ramp(0.95, r)) / 0.05;
        assert!(v_start < cruise_v * 0.5 && (v_start - v_end).abs() < 1e-9);

        // Expressive easings hit 0 and 1 and exhibit expected overshoot
        for f in [ease_back_in, ease_back_out, ease_back_in_out, ease_elastic_in, ease_elastic_out, ease_elastic_in_out] {
            assert!(f(0.0).abs() < 1e-9);
            assert!((f(1.0) - 1.0).abs() < 1e-9);
        }
        assert!(ease_back_in(0.2) < 0.0);
        assert!(ease_back_out(0.8) > 1.0);
        assert!(ease_elastic_out(0.15) > 1.0 && ease_elastic_out(0.35) < 1.0);
    }

    #[test]
    fn kinematic_audit_detects_foot_sliding_joint_flip_ik_overreach_and_extremity_jump() {
        // Rig: Hips -> UpperLeg -> Knee -> Foot (rest pose slightly bent knee toward +Y)
        let mut rig = chain_rig(&["Hips", "UpperLeg", "Knee", "Foot"], &[0.2, 0.5, 0.5]);
        // Orient chain downward along -Z with a slight natural knee bend in +Y
        rig.nodes[1].t = Vec3::new(0.0, 0.0, -0.1);
        rig.nodes[2].t = Vec3::new(0.0, 0.08, -0.5);
        rig.nodes[3].t = Vec3::new(0.0, -0.08, -0.5);
        let rest_trs: Vec<(Vec3, Quat, Vec3)> = rig.nodes.iter().map(|n| (n.t, n.r, n.s)).collect();
        let rest_g = rig.compute_globals(&rest_trs);

        // 1. FOOT_SLIDING: root slides 0.1m horizontally per frame while foot stays at z_floor
        let fnums = [1, 2, 3, 4];
        let cuts = [true, false, false, false];
        let worlds_slide: Vec<Mat4> = (0..4).map(|k| Mat4::from_translation(Vec3::new(k as f32 * 0.1, 0.0, 1.1))).collect();
        let poses_rest = vec![rest_g.clone(); 4];
        let rep = audit_rig_kinematics("hero", &rig, &worlds_slide, &poses_rest, &fnums, &[], &cuts);
        assert!(rep.iter().any(|x| x["code"] == "FOOT_SLIDING"), "expected FOOT_SLIDING: {rep:?}");

        // 2. JOINT_FLIP: knee bends backward (flipping bend normal) on frame 2
        let mut flipped_trs = rest_trs.clone();
        flipped_trs[2].1 = Quat::from_rotation_x(1.0); // hyperextend knee backward
        let flipped_g = rig.compute_globals(&flipped_trs);
        let worlds_still = vec![Mat4::from_translation(Vec3::new(0.0, 0.0, 1.1)); 4];
        let poses_flip = vec![rest_g.clone(), rest_g.clone(), flipped_g, rest_g.clone()];
        let rep = audit_rig_kinematics("hero", &rig, &worlds_still, &poses_flip, &fnums, &[], &cuts);
        assert!(rep.iter().any(|x| x["code"] == "JOINT_FLIP"), "expected JOINT_FLIP: {rep:?}");

        // 3. IK_OVERREACH: target 2.5m away from UpperLeg root (chain length ~1.01m)
        let over_ik = IkSolved {
            bone: "Foot".into(),
            target: Vec3::new(2.5, 0.0, -0.5),
            pole: None,
            chain_len: 2,
            influence: 1.0,
            stretch: false,
        };
        let rep = audit_rig_kinematics("hero", &rig, &worlds_still, &poses_rest, &fnums, &[vec![], vec![over_ik]], &cuts);
        assert!(rep.iter().any(|x| x["code"] == "IK_OVERREACH"), "expected IK_OVERREACH: {rep:?}");

        // 4. EXTREMITY_JUMP: foot teleports 1.2m on frame 3 (non-cut)
        let mut jump_g = rest_g.clone();
        jump_g[3] = Mat4::from_translation(Vec3::new(1.2, 0.0, -0.5));
        let poses_jump = vec![rest_g.clone(), rest_g.clone(), jump_g, rest_g.clone()];
        let rep = audit_rig_kinematics("hero", &rig, &worlds_still, &poses_jump, &fnums, &[], &cuts);
        assert!(rep.iter().any(|x| x["code"] == "EXTREMITY_JUMP"), "expected EXTREMITY_JUMP: {rep:?}");

        // Clean stationary rig produces zero kinematic issues
        let rep_clean = audit_rig_kinematics("hero", &rig, &worlds_still, &poses_rest, &fnums, &[], &cuts);
        assert!(rep_clean.is_empty(), "expected clean rig, got: {rep_clean:?}");

        // Object-level checks via lint_animation (foot sliding, bone-override joint flip, extremity jump)
        let sc: crate::scene::Scene = serde_json::from_str(
            r#"{
                "width": 64, "height": 64, "fps": 24,
                "objects": [
                    {"name": "left_foot", "kind": "empty", "loc": [0, 0, 0]},
                    {"name": "hero", "kind": "empty", "loc": [0, 0, 0]},
                    {"name": "right_hand", "kind": "empty", "loc": [0, 0, 1]}
                ]
            }"#,
        )
        .unwrap();
        let frames: Vec<crate::scene::Frame> = vec![
            serde_json::from_str(r#"{"f":1,"set":{"0":{"loc":[0.0,0,0]},"1":{"bones":{"LeftElbow":{"rot":[0.6,0,0]}}},"2":{"loc":[0,0,1]}}}"#).unwrap(),
            serde_json::from_str(r#"{"f":2,"set":{"0":{"loc":[0.1,0,0]},"1":{"bones":{"LeftElbow":{"rot":[-0.6,0,0]}}},"2":{"loc":[0.05,0,1]}}}"#).unwrap(),
            serde_json::from_str(r#"{"f":3,"set":{"0":{"loc":[0.2,0,0]},"2":{"loc":[1.2,0,1]}}}"#).unwrap(),
            serde_json::from_str(r#"{"f":4,"set":{"0":{"loc":[0.2,0,0]},"2":{"loc":[1.22,0,1]}}}"#).unwrap(),
        ];
        let rep_obj = lint_animation(&sc, &frames);
        assert_eq!(rep_obj["ok"], false);
        let codes: Vec<&str> = rep_obj["issues"].as_array().unwrap().iter().filter_map(|v| v["code"].as_str()).collect();
        for c in ["FOOT_SLIDING", "JOINT_FLIP", "EXTREMITY_JUMP"] {
            assert!(codes.contains(&c), "missing {c} in {codes:?}");
        }
    }
}
