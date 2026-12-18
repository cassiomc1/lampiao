//! Stateful position-based garment dynamics. All mesh coordinates are local metres.
mod contact;
use crate::geom::MeshData;
use anyhow::{ensure, Result};
use glam::{Mat4, Vec3};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Capsule {
    pub object: usize,
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub radius: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fabric {
    #[serde(default)]
    pub capsules: Vec<Capsule>,
    #[serde(default)]
    pub separation: f32,
    #[serde(default)]
    pub friction: f32,

    pub pin_z: f32,
    #[serde(default)]
    pub pins: Vec<usize>,
    pub travel: f32,
    pub bending: f32,
    #[serde(default)]
    pub wind: [f32; 3],
    #[serde(default)]
    pub ellipsoids: Vec<[f32; 6]>,
    #[serde(default)]
    pub rounded_box: Option<[f32; 7]>,
    #[serde(default)]
    pub trace: bool,
}

pub struct State {
    pub mesh: MeshData,
    spec: Fabric,
    rest: Vec<Vec3>,
    free: Vec<bool>,
    p: Vec<Vec3>,
    prev: Vec<Vec3>,
    edges: Vec<(usize, usize, f32, f32)>,
    weld: Vec<usize>,
    last: Option<(f32, Mat4)>,
    velocity: Vec<Vec3>,
    last_step: f32,
    surface: contact::Surface,
    sweep: Vec<usize>,
    contacts: Vec<(Vec3, Vec3, f32)>,
}

impl Fabric {
    // Project away from the body. Resolve the nearest face even at the centre.
    fn contact(&self, mut p: Vec3) -> Vec3 {
        if let Some([x, y, z, a, b, c, r]) = self.rounded_box {
            let q = p - Vec3::new(x, y, z);
            let d = q.abs() - Vec3::new(a, b, c) + Vec3::splat(r);
            let o = d.max(Vec3::ZERO);
            let dist = o.length() + d.max_element().min(0.) - r;
            if dist < 0. {
                let n = if o.length_squared() > 1e-12 {
                    o.normalize()
                } else if d.x >= d.y && d.x >= d.z {
                    Vec3::X
                } else if d.y >= d.z {
                    Vec3::Y
                } else {
                    Vec3::Z
                };
                p -= q.signum() * n * dist;
            }
        }
        for &[x, y, z, a, b, c] in &self.ellipsoids {
            let center = Vec3::new(x, y, z);
            let radii = Vec3::new(a, b, c);
            let v = (p - center) / radii;
            if v.length_squared() < 1. {
                p = center + radii * v.try_normalize().unwrap_or(Vec3::Z);
            }
        }
        p
    }
}
impl State {
    pub fn new(mesh: MeshData, spec: Fabric) -> Result<Self> {
        let n = mesh.v.len();
        ensure!(
            (0.0..=0.08).contains(&spec.separation)
                && (0.0..=1.).contains(&spec.friction)
                && spec.capsules.len() <= 12
                && spec
                    .capsules
                    .iter()
                    .all(|c| (0.0001..=2.).contains(&c.radius)
                        && Vec3::from(c.a).is_finite()
                        && Vec3::from(c.b).is_finite()),
            "invalid fabric contact settings"
        );
        ensure!(
            (3..=4096).contains(&n) && (3..=49152).contains(&mesh.i.len()) && mesh.i.len() % 3 == 0,
            "fabric requires a bounded triangle mesh"
        );
        ensure!(
            (0.001..=2.).contains(&spec.travel)
                && (0.0..=1.).contains(&spec.bending)
                && Vec3::from(spec.wind).length() <= 50.
                && spec.pin_z.is_finite(),
            "invalid fabric settings"
        );
        ensure!(
            spec.ellipsoids.len() <= 8
                && spec
                    .ellipsoids
                    .iter()
                    .all(|s| s[3..].iter().all(|v| *v > 0.0001)),
            "invalid fabric ellipsoids"
        );
        if let Some(b) = spec.rounded_box {
            ensure!(
                b[6] > 0. && b[3..6].iter().all(|v| *v >= b[6]),
                "invalid fabric box"
            );
        }
        let rest: Vec<_> = mesh.v.iter().map(|v| Vec3::from(v.pos)).collect();
        ensure!(
            rest.iter().all(|p| p.is_finite()),
            "invalid fabric positions"
        );
        // Share particles at the UV seam while preserving both sets of UVs.
        let mut by_position = BTreeMap::new();
        let weld: Vec<_> = rest
            .iter()
            .enumerate()
            .map(|(i, p)| {
                *by_position
                    .entry(p.to_array().map(|x| if x == 0. { 0 } else { x.to_bits() }))
                    .or_insert(i)
            })
            .collect();
        let mut free: Vec<_> = rest.iter().map(|p| p.z < spec.pin_z).collect();
        for &i in &spec.pins {
            ensure!(i < n, "fabric pin out of range");
            free[weld[i]] = false;
        }
        ensure!(free.iter().any(|x| !*x), "fabric requires a pinned vertex");
        let mut links = BTreeMap::new();
        let mut opposite = BTreeMap::new();
        for tri in mesh.i.chunks_exact(3) {
            ensure!(
                tri.iter().all(|&i| (i as usize) < n),
                "fabric index out of range"
            );
            for i in 0..3 {
                let a = weld[tri[i] as usize];
                let b = weld[tri[(i + 1) % 3] as usize];
                let c = weld[tri[(i + 2) % 3] as usize];
                let key = (a.min(b), a.max(b));
                links.insert(key, 0.98);
                if let Some(d) = opposite.insert(key, c) {
                    links.entry((c.min(d), c.max(d))).or_insert(spec.bending);
                }
            }
        }
        let edges = links
            .into_iter()
            .filter(|((a, b), _)| a != b && (free[*a] || free[*b]))
            .map(|((a, b), k)| (a, b, rest[a].distance(rest[b]), k))
            .collect();
        Ok(Self {
            surface: contact::Surface::new(&mesh.i, &weld),
            mesh,
            spec,
            p: rest.clone(),
            prev: rest.clone(),
            rest,
            edges,
            weld,
            free,
            last: None,
            velocity: vec![Vec3::ZERO; n],
            last_step: 0.,
            sweep: (0..n).collect(),
            contacts: Vec::new(),
        })
    }
    pub fn colliders(&mut self, world: Mat4, transforms: &[Mat4]) {
        self.contacts.clear();
        if self.spec.capsules.is_empty() {
            return;
        }
        let inv = world.inverse();
        for c in &self.spec.capsules {
            let relative = inv * transforms[c.object];
            if relative.is_finite() {
                let r = c.radius * relative.transform_vector3(Vec3::X).length();
                self.contacts.push((
                    relative.transform_point3(c.a.into()),
                    relative.transform_point3(c.b.into()),
                    r,
                ));
            }
        }
    }

    // Sweep along the local X axis. Skip UV duplicates and pairs already
    // within the gap in the pattern so dense pleats don't inflate at rest.
    fn separate(&mut self) {
        let gap = self.spec.separation;
        if gap <= 0. {
            return;
        }
        let pos = &mut self.p;
        self.sweep
            .sort_unstable_by(|&i, &j| pos[i].x.total_cmp(&pos[j].x).then(i.cmp(&j)));
        for (k, &i) in self.sweep.iter().enumerate() {
            if self.weld[i] != i {
                continue;
            }
            for &j in &self.sweep[k + 1..] {
                let d = pos[j] - pos[i];
                if d.x > gap * 1.5 {
                    break;
                }
                if self.weld[j] != j
                    || (!self.free[i] && !self.free[j])
                    || d.length_squared() >= gap * gap
                {
                    continue;
                }
                let rest = self.rest[j] - self.rest[i];
                if rest.length_squared() <= gap * gap * 2.25 {
                    continue;
                }
                let push =
                    d.try_normalize().unwrap_or_else(|| rest.normalize()) * (gap - d.length());
                let share = if self.free[i] && self.free[j] {
                    0.5
                } else {
                    1.
                };
                if self.free[i] {
                    pos[i] -= share * push;
                }
                if self.free[j] {
                    pos[j] += share * push;
                }
            }
        }
    }
    pub fn advance(&mut self, t: f32, world: Mat4) {
        self.surface.hits = [0; 2];
        let inv = world.inverse();
        if !inv.is_finite() {
            self.last = None;
            return;
        }
        let (before, old) = self.last.unwrap_or((t, world));
        let dt = t - before;
        if self.last.is_some() && dt == 0. {
            return;
        }
        let reset = self.last.is_none() || dt < 0. || dt > 1.01;
        self.last = Some((t, world));
        if reset {
            self.p.clone_from(&self.rest);
            self.prev.clone_from(&self.rest);
            self.velocity.fill(Vec3::ZERO);
        }
        let duration = if reset { 0.0 } else { dt };
        let steps = (duration * 100.).ceil().clamp(1., 100.) as usize;
        let h = duration / steps as f32;
        let wind = Vec3::from(self.spec.wind) * (0.65 + 0.35 * (t * 5.).sin());
        let gravity = Vec3::new(0., 0., -9.81);
        let mut force = vec![Vec3::ZERO; self.p.len()];
        for (i, &r) in self.rest.iter().enumerate() {
            let vel = if reset {
                Vec3::ZERO
            } else {
                (world.transform_point3(r) - old.transform_point3(r)) / dt
            };
            let a = ((vel - self.velocity[i]) / dt.max(0.001)).clamp_length_max(42.);
            self.velocity[i] = vel;
            force[i] = inv
                .transform_vector3(gravity + wind - a)
                .clamp_length_max(80.);
        }
        let mut rescale = if self.last_step > 0. && !reset {
            (h / self.last_step).clamp(0.25, 4.)
        } else {
            1.
        };
        self.last_step = h;
        for _ in 0..steps {
            for (i, &a) in force.iter().enumerate() {
                if !self.free[i] || self.weld[i] != i {
                    continue;
                }
                let v = (self.p[i] - self.prev[i]) * ((-5.2 * h).exp() * rescale);
                self.prev[i] = self.p[i];
                self.p[i] += v + a * (h * h);
            }
            rescale = 1.;
            for iter in 0..10 {
                if iter == 7 {
                    self.separate();
                }
                for &(a, b, len, k) in &self.edges {
                    let d = self.p[b] - self.p[a];
                    let s = d.length();
                    if s < 1e-7 {
                        continue;
                    }
                    let corr = d * (k * (s - len) / s);
                    match (self.free[a], self.free[b]) {
                        (true, true) => {
                            self.p[a] += corr * 0.5;
                            self.p[b] -= corr * 0.5;
                        }
                        (false, true) => self.p[b] -= corr,
                        (true, false) => self.p[a] += corr,
                        _ => {}
                    }
                }
                if iter == 9 && self.spec.separation > 0. && h > 0. {
                    self.surface.solve(
                        &mut self.p,
                        &self.prev,
                        &self.rest,
                        &self.free,
                        self.spec.separation,
                    );
                }
                if iter == 2 || iter == 6 || iter == 9 {
                    for i in 0..self.p.len() {
                        if !self.free[i] || self.weld[i] != i {
                            continue;
                        }
                        let r = self.rest[i];
                        let target = r + (self.p[i] - r).clamp_length_max(self.spec.travel);
                        let mut projected = target;
                        for &(a, b, radius) in &self.contacts {
                            let segment = b - a;
                            let u = ((projected - a).dot(segment)
                                / segment.length_squared().max(1e-9))
                            .clamp(0., 1.);
                            let nearest = a + segment * u;
                            let delta = projected - nearest;
                            if delta.length_squared() < radius * radius {
                                projected =
                                    nearest + delta.try_normalize().unwrap_or(Vec3::NEG_Y) * radius;
                            }
                        }
                        // Limit competing constraints when a sleeve touches the torso.
                        projected = r + (projected - r).clamp_length_max(self.spec.travel);
                        projected = self.spec.contact(projected);
                        let correction = projected - target;
                        if iter == 9 && self.spec.friction > 0. {
                            if let Some(normal) = correction.try_normalize() {
                                let v = projected - self.prev[i];
                                let slide = v - normal * v.dot(normal);
                                self.prev[i] += slide
                                    .clamp_length_max(correction.length() * self.spec.friction);
                            }
                        }
                        self.p[i] = projected;
                    }
                }
            }
        }
        let mut normals = vec![Vec3::ZERO; self.p.len()];
        for tri in self.mesh.i.chunks_exact(3) {
            let (a, b, c) = (
                self.weld[tri[0] as usize],
                self.weld[tri[1] as usize],
                self.weld[tri[2] as usize],
            );
            let n = (self.p[b] - self.p[a]).cross(self.p[c] - self.p[a]);
            for j in [a, b, c] {
                normals[j] += n;
            }
        }
        for (i, v) in self.mesh.v.iter_mut().enumerate() {
            let j = self.weld[i];
            v.pos = self.p[j].to_array();
            v.opos = v.pos;
            if let Some(n) = normals[j].try_normalize() {
                v.nrm = n.to_array();
            }
        }
        if self.spec.trace {
            let mut displacement = 0f32;
            let mut gap = 0f32;
            let mut pinned = 0f32;
            for (i, v) in self.mesh.v.iter().enumerate() {
                let p = Vec3::from(v.pos);
                displacement = displacement.max(p.distance(self.rest[i]));
                gap = gap.max(p.distance(self.spec.contact(p)));
                if !self.free[self.weld[i]] {
                    pinned = pinned.max(p.distance(self.rest[i]));
                }
            }
            let strain = self
                .edges
                .iter()
                .filter(|e| e.3 > 0.95)
                .map(|&(a, b, l, _)| (self.p[a].distance(self.p[b]) / l - 1.).max(0.))
                .fold(0f32, f32::max);
            eprintln!(
                "{}",
                serde_json::json!({"ev":"fabric","t":t,"travel":displacement,"penetration":gap,"pin_drift":pinned,"stretch":strain,"face_contacts":self.surface.hits[0],"edge_contacts":self.surface.hits[1]})
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn patch() -> State {
        let mut md = MeshData::default();
        for p in [
            [-0.1, 0., 0.],
            [0.1, 0., 0.],
            [-0.1, 0., 0.2],
            [0.1, 0., 0.2],
            [0.1, 0., 0.],
        ] {
            md.push_vertex(Vec3::from(p), Vec3::NEG_Y, glam::Vec2::ZERO);
        }
        md.i = vec![0, 1, 2, 2, 4, 3];
        State::new(
            md,
            serde_json::from_str(r#"{"pin_z":0.19,"travel":0.09,"bending":0.35,"wind":[0,6,0]}"#)
                .unwrap(),
        )
        .unwrap()
    }
    #[test]
    fn motion_weld_and_reset() {
        let mut fabric = patch();
        let mut repeat = patch();
        for i in 0..90 {
            let world = Mat4::from_translation(Vec3::new(0.02 * (i as f32 * 0.25).sin(), 0., 0.));
            for sim in [&mut fabric, &mut repeat] {
                sim.advance(i as f32 / 30., world);
                assert_eq!(sim.mesh.v[1].pos, sim.mesh.v[4].pos);
                assert_eq!(sim.p[2], sim.rest[2]);
                assert!(sim.p[0].distance(sim.rest[0]) <= 0.09001);
                assert!(sim.mesh.v.iter().all(|v| Vec3::from(v.nrm).is_finite()));
            }
            assert_eq!(fabric.p, repeat.p);
        }
        assert!(fabric.p[0].y > 0.005);
        fabric.advance(0., Mat4::IDENTITY);
        assert_eq!(fabric.p, fabric.rest);
    }
    #[test]
    fn folded_layers_and_moving_support() {
        let mut a = patch();
        a.spec.separation = 0.015;
        a.p[0] = a.p[2];
        a.separate();
        assert!(a.p[0].distance(a.p[2]) >= 0.0149);
        assert_eq!(a.p[2], a.rest[2]);
        a.spec.capsules.push(Capsule {
            object: 0,
            a: [0.; 3],
            b: [0., 0., 0.4],
            radius: 0.05,
        });
        a.colliders(
            Mat4::IDENTITY,
            &[Mat4::from_translation(Vec3::new(-0.11, 0., 0.))],
        );
        a.advance(0., Mat4::IDENTITY);
        assert!(a.p[0].x >= -0.061);
        a.colliders(Mat4::IDENTITY, &[Mat4::from_translation(Vec3::Y)]);
        a.advance(0.025, Mat4::IDENTITY);
        assert!(a.p[0].x < -0.061);
    }
    #[test]
    fn collision_and_invalid_anchors() {
        let mut a = patch();
        a.spec.ellipsoids = vec![[0., 0.1, 0., 0.3, 0.12, 0.3]];
        for i in 0..120 {
            a.advance(i as f32 / 60., Mat4::IDENTITY);
            assert!(a.p[0].distance(a.spec.contact(a.p[0])) < 1e-5);
        }
        a.spec.pins.push(42);
        assert!(State::new(a.mesh, a.spec).is_err());
    }
}
