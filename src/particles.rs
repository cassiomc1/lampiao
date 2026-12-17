//! Deterministic particle system:
//! volume/surface emission, velocity + randomness, forces (gravity, wind, turbulence,
//! vortex, drag), floor collision, lifetime, binary cache (`lampiao bake-sim`) and instanced
//! rendering in both engines (`raster` and `path`).

use glam::{Mat4, Quat, Vec3};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

fn d_count() -> u32 { 200 }
fn d_end() -> f32 { 2.0 }
fn d_life() -> f32 { 3.0 }
fn d_emit() -> [f32; 3] { [0.2, 0.2, 0.05] }
fn d_one() -> f32 { 1.0 }
fn d_size() -> f32 { 0.05 }
fn d_bounce() -> f32 { 0.4 }

#[derive(Deserialize, Clone, Debug)]
pub struct ParticleSpec {
    #[serde(default = "d_count")]
    pub count: u32,
    #[serde(default)]
    pub start: f32,
    #[serde(default = "d_end")]
    pub end: f32,
    #[serde(default = "d_life")]
    pub lifetime: f32,
    #[serde(default = "d_emit")]
    pub emit_size: [f32; 3],
    #[serde(default)]
    pub vel: [f32; 3],
    #[serde(default)]
    pub vel_rand: f32,
    #[serde(default = "d_one")]
    pub gravity: f32,
    #[serde(default)]
    pub wind: [f32; 3],
    #[serde(default)]
    pub turbulence: f32,
    #[serde(default)]
    pub vortex: f32,
    #[serde(default)]
    pub drag: f32,
    #[serde(default)]
    pub floor_z: Option<f32>,
    #[serde(default = "d_bounce")]
    pub bounce: f32,
    #[serde(default = "d_size")]
    pub size: f32,
    /// optional prototype (index of an earlier object); without it, a sphere of radius `size`
    #[serde(default)]
    pub of: Option<usize>,
    #[serde(default)]
    pub mat: Option<String>,
    #[serde(default)]
    pub seed: u32,
    /// binary cache file written by `lampiao bake-sim` (optional)
    #[serde(default)]
    pub cache: Option<String>,
    /// trigger debris bursts on rigid-body Impact physics events
    #[serde(default)]
    pub on_impact: bool,
    /// trigger debris bursts on breakable-joint Break physics events
    #[serde(default)]
    pub on_break: bool,
    /// optional object name filter (matches exact name or `<source_object>_shard_*` prefix)
    #[serde(default)]
    pub source_object: Option<String>,
    /// minimum impulse threshold for event-triggered emission
    #[serde(default)]
    pub min_impulse: f32,
    /// particles spawned per matching physics event (defaults to distributing `count`)
    #[serde(default)]
    pub burst_count: Option<u32>,
}

/// State of every live particle at each frame `f` (position, scale, rotation).
#[derive(Clone, Debug, Default)]
pub struct ParticleCache {
    pub frames: HashMap<i64, Vec<[f32; 4]>>, // [x, y, z, scale]
}

fn rng(seed: u32, idx: u32) -> f32 {
    let mut x = seed.wrapping_add(idx.wrapping_mul(0x9E37_79B9));
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    (x & 0x00FF_FFFF) as f32 / 16_777_216.0
}

fn turb(p: Vec3, t: f32) -> Vec3 {
    let f = |a: f32, b: f32, c: f32| (a.sin() * b.cos() + (c * 1.3 + t * 2.0).sin()) * 0.5;
    Vec3::new(
        f(p.y * 2.1, p.z * 1.7, p.x),
        f(p.z * 2.3, p.x * 1.9, p.y),
        f(p.x * 1.8, p.y * 2.2, p.z),
    )
}

/// Deterministically simulates the object's particles for every requested frame.
pub fn simulate(spec: &ParticleSpec, fps: f32, world_gravity: f32, frame_times: &[(i64, f32)]) -> ParticleCache {
    simulate_with_events(spec, fps, world_gravity, frame_times, &[], Mat4::IDENTITY)
}

/// Checks whether a `PhysicsEvent` matches an emitter's event-trigger filter.
pub fn event_matches_filter(
    ev: &crate::physics::PhysicsEvent,
    on_impact: bool,
    on_break: bool,
    source_object: Option<&str>,
    min_impulse: f32,
) -> bool {
    let kind_ok = match ev.kind {
        crate::physics::PhysicsEventKind::Impact => on_impact,
        crate::physics::PhysicsEventKind::Break => on_break,
    };
    if !kind_ok || ev.impulse < min_impulse {
        return false;
    }
    if let Some(src) = source_object {
        let matches_name = |n: &str| {
            n == src || n.strip_prefix(src).is_some_and(|rest| rest.starts_with('_'))
        };
        if !matches_name(&ev.name_a) && !matches_name(&ev.name_b) {
            return false;
        }
    }
    true
}

/// Deterministically simulates the object's particles, spawning bursts at matching `PhysicsEvent`
/// positions and times when `on_impact` or `on_break` is enabled.
pub fn simulate_with_events(
    spec: &ParticleSpec,
    fps: f32,
    world_gravity: f32,
    frame_times: &[(i64, f32)],
    events: &[crate::physics::PhysicsEvent],
    obj_world_inv: Mat4,
) -> ParticleCache {
    let mut sorted = frame_times.to_vec();
    sorted.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let n = spec.count.min(65536) as usize;
    let dt = 1.0 / (fps.max(1.0) * 4.0);
    let g = Vec3::new(0.0, 0.0, -9.81 * world_gravity * spec.gravity);
    let wind = Vec3::from(spec.wind);
    let emit_s = Vec3::from(spec.emit_size);
    let vel0 = Vec3::from(spec.vel);

    struct P {
        born: f32,
        die: f32,
        pos: Vec3,
        vel: Vec3,
        alive: bool,
        spawned: bool,
    }
    let mut ps: Vec<P> = Vec::new();
    let event_mode = spec.on_impact || spec.on_break;
    if event_mode {
        let matched: Vec<&crate::physics::PhysicsEvent> = events
            .iter()
            .filter(|ev| event_matches_filter(ev, spec.on_impact, spec.on_break, spec.source_object.as_deref(), spec.min_impulse))
            .collect();
        if !matched.is_empty() {
            let per_ev = spec
                .burst_count
                .map(|c| c as usize)
                .unwrap_or_else(|| (n / matched.len()).max(1))
                .min(4096);
            let mut idx = 0u32;
            for ev in matched {
                let local_p = obj_world_inv.transform_point3(Vec3::from(ev.pos));
                let nrm = Vec3::from(ev.normal).normalize_or_zero();
                let burst_speed = (spec.vel_rand.max(0.8) + (ev.impulse * 0.15).min(4.0)).min(12.0);
                for _ in 0..per_ev {
                    if ps.len() >= 65536 {
                        break;
                    }
                    let rx = rng(spec.seed, idx * 6 + 1) - 0.5;
                    let ry = rng(spec.seed, idx * 6 + 2) - 0.5;
                    let rz = rng(spec.seed, idx * 6 + 3) - 0.5;
                    let vx = (rng(spec.seed, idx * 6 + 4) - 0.5) * 2.0 * burst_speed;
                    let vy = (rng(spec.seed, idx * 6 + 5) - 0.5) * 2.0 * burst_speed;
                    let vz = (rng(spec.seed, idx * 6 + 6) - 0.5) * 2.0 * burst_speed;
                    idx = idx.wrapping_add(1);
                    let jitter = Vec3::new(rx * emit_s.x, ry * emit_s.y, rz * emit_s.z);
                    let born = ev.time;
                    ps.push(P {
                        born,
                        die: born + spec.lifetime.max(1e-3),
                        pos: local_p + jitter,
                        vel: vel0 + nrm * (burst_speed * 0.5) + Vec3::new(vx, vy, vz),
                        alive: false,
                        spawned: false,
                    });
                }
            }
        }
    } else {
        ps.reserve(n);
        let span = (spec.end - spec.start).max(0.0);
        for i in 0..n {
            let u = if n > 1 { i as f32 / (n - 1) as f32 } else { 0.0 };
            let born = spec.start + u * span;
            let rx = rng(spec.seed, i as u32 * 6 + 1) - 0.5;
            let ry = rng(spec.seed, i as u32 * 6 + 2) - 0.5;
            let rz = rng(spec.seed, i as u32 * 6 + 3) - 0.5;
            let vx = (rng(spec.seed, i as u32 * 6 + 4) - 0.5) * 2.0 * spec.vel_rand;
            let vy = (rng(spec.seed, i as u32 * 6 + 5) - 0.5) * 2.0 * spec.vel_rand;
            let vz = (rng(spec.seed, i as u32 * 6 + 6) - 0.5) * 2.0 * spec.vel_rand;
            ps.push(P {
                born,
                die: born + spec.lifetime.max(1e-3),
                pos: Vec3::new(rx * emit_s.x, ry * emit_s.y, rz * emit_s.z),
                vel: vel0 + Vec3::new(vx, vy, vz),
                alive: false,
                spawned: false,
            });
        }
    }

    let min_born = ps.iter().map(|p| p.born).fold(spec.start, f32::min);
    let mut now = sorted.first().map(|x| x.1.min(min_born)).unwrap_or(0.0);
    let mut out = ParticleCache::default();
    for (f, target_t) in sorted {
        while now + dt * 0.5 < target_t {
            let next_t = now + dt;
            for p in &mut ps {
                if !p.spawned && next_t >= p.born {
                    p.spawned = true;
                    p.alive = true;
                }
                if !p.alive { continue; }
                if next_t > p.die {
                    p.alive = false;
                    continue;
                }
                let mut acc = g + wind;
                if spec.turbulence > 0.0 {
                    acc += turb(p.pos, next_t) * spec.turbulence;
                }
                if spec.vortex.abs() > 1e-6 {
                    let r = Vec3::new(p.pos.x, p.pos.y, 0.0);
                    let len = r.length().max(0.05);
                    let tang = Vec3::new(-r.y / len, r.x / len, 0.0);
                    acc += tang * spec.vortex;
                }
                if spec.drag > 0.0 {
                    acc -= p.vel * spec.drag;
                }
                p.vel += acc * dt;
                p.pos += p.vel * dt;
                if let Some(fz) = spec.floor_z {
                    if p.pos.z < fz {
                        p.pos.z = fz;
                        if p.vel.z < 0.0 {
                            p.vel.z = -p.vel.z * spec.bounce.clamp(0.0, 1.0);
                            p.vel.x *= 0.85;
                            p.vel.y *= 0.85;
                        }
                    }
                }
            }
            now = next_t;
        }
        let mut live = Vec::new();
        for p in &ps {
            if !p.spawned && target_t >= p.born && target_t <= p.die {
                live.push([p.pos.x, p.pos.y, p.pos.z, 1.0]);
            } else if p.alive {
                let age = ((target_t - p.born) / spec.lifetime.max(1e-3)).clamp(0.0, 1.0);
                let sc = if age > 0.85 { ((1.0 - age) / 0.15).max(0.05) } else { 1.0 };
                live.push([p.pos.x, p.pos.y, p.pos.z, sc]);
            }
        }
        out.frames.insert(f, live);
    }
    out
}

pub fn save_cache(path: &Path, c: &ParticleCache) -> anyhow::Result<()> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() { std::fs::create_dir_all(p)?; }
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(b"LPTC");
    let mut keys: Vec<i64> = c.frames.keys().copied().collect();
    keys.sort();
    buf.extend_from_slice(&(keys.len() as u32).to_le_bytes());
    for f in keys {
        let ps = &c.frames[&f];
        buf.extend_from_slice(&f.to_le_bytes());
        buf.extend_from_slice(&(ps.len() as u32).to_le_bytes());
        for p in ps {
            for v in p { buf.extend_from_slice(&v.to_le_bytes()); }
        }
    }
    std::fs::write(path, buf)?;
    Ok(())
}

pub fn load_cache(path: &Path) -> anyhow::Result<ParticleCache> {
    let b = std::fs::read(path)?;
    anyhow::ensure!(b.len() >= 8 && &b[0..4] == b"LPTC", "invalid particle cache: {}", path.display());
    let nf = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
    let mut off = 8usize;
    let mut frames = HashMap::with_capacity(nf);
    for _ in 0..nf {
        anyhow::ensure!(off + 12 <= b.len(), "cache truncado");
        let f = i64::from_le_bytes(b[off..off + 8].try_into().unwrap());
        let np = u32::from_le_bytes(b[off + 8..off + 12].try_into().unwrap()) as usize;
        off += 12;
        anyhow::ensure!(off + np * 16 <= b.len(), "cache truncado");
        let mut ps = Vec::with_capacity(np);
        for _ in 0..np {
            let x = f32::from_le_bytes(b[off..off + 4].try_into().unwrap());
            let y = f32::from_le_bytes(b[off + 4..off + 8].try_into().unwrap());
            let z = f32::from_le_bytes(b[off + 8..off + 12].try_into().unwrap());
            let s = f32::from_le_bytes(b[off + 12..off + 16].try_into().unwrap());
            ps.push([x, y, z, s]);
            off += 16;
        }
        frames.insert(f, ps);
    }
    Ok(ParticleCache { frames })
}

/// CLI `lampiao bake-sim <scene.json> <frames.jsonl> --out <cache_dir>`
pub fn run_bake_sim(scene_path: &str, frames_path: &str, out_dir: &str) -> anyhow::Result<()> {
    let sc = crate::scene::read(scene_path)?;
    let frames = crate::scene::load_frames(frames_path)?;
    let fts: Vec<(i64, f32)> = frames.iter().map(|f| (f.f, f.t.unwrap_or(f.f as f32 / sc.fps))).collect();
    let mut count = 0usize;
    for (i, o) in sc.objects.iter().enumerate() {
        if let crate::scene::Kind::Particles(spec) = &o.kind {
            let c = simulate(spec, sc.fps, sc.post.gravity, &fts);
            let p = Path::new(out_dir).join(format!("particles_{i}.lptc"));
            save_cache(&p, &c)?;
            count += 1;
        }
    }
    eprintln!("{}", serde_json::json!({"ev": "baked_sim", "particle_systems": count, "out": out_dir}));
    Ok(())
}

/// Builds the instance matrix for a particle `[x, y, z, scale]` relative to the object.
pub fn instance_mat(world_obj: Mat4, p: [f32; 4]) -> Mat4 {
    world_obj * Mat4::from_scale_rotation_translation(Vec3::splat(p[3]), Quat::IDENTITY, Vec3::new(p[0], p[1], p[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particles_rise_fall_and_bounce_deterministically() {
        let spec: ParticleSpec = serde_json::from_str(r#"{
            "count": 40, "start": 0.0, "end": 0.5, "lifetime": 2.0,
            "vel": [0.0, 0.0, 4.0], "vel_rand": 0.5, "wind": [1.0, 0.0, 0.0],
            "floor_z": 0.0, "bounce": 0.5, "seed": 7
        }"#).unwrap();
        let fts: Vec<(i64, f32)> = (0..=24).map(|f| (f, f as f32 / 24.0)).collect();
        let a = simulate(&spec, 24.0, 1.0, &fts);
        let b = simulate(&spec, 24.0, 1.0, &fts);
        assert_eq!(a.frames[&12], b.frames[&12], "the simulation must be deterministic");
        assert!(a.frames[&12].len() >= 30);
        // wind along +X pushes the cloud towards +X and the floor keeps z >= 0
        let avg_x: f32 = a.frames[&24].iter().map(|p| p[0]).sum::<f32>() / a.frames[&24].len() as f32;
        assert!(avg_x > 0.1, "avg_x={avg_x}");
        assert!(a.frames[&24].iter().all(|p| p[2] >= -1e-4));
    }

    #[test]
    fn event_triggered_debris_spawns_at_break_frame_and_location() {
        let spec: ParticleSpec = serde_json::from_str(r#"{
            "count": 24, "lifetime": 2.0, "emit_size": [0.05, 0.05, 0.05],
            "vel_rand": 1.2, "on_break": true, "source_object": "wall", "seed": 11
        }"#).unwrap();
        let events = vec![crate::physics::PhysicsEvent {
            kind: crate::physics::PhysicsEventKind::Break,
            frame: 10,
            time: 10.0 / 24.0,
            pos: [1.5, -0.5, 2.0],
            normal: [0.0, 1.0, 0.0],
            impulse: 8.5,
            object_a: 1,
            object_b: 2,
            name_a: "wall_shard_0".into(),
            name_b: "wall_shard_1".into(),
        }];
        let fts: Vec<(i64, f32)> = (0..=20).map(|f| (f, f as f32 / 24.0)).collect();
        let cache = simulate_with_events(&spec, 24.0, 1.0, &fts, &events, Mat4::IDENTITY);
        assert!(cache.frames[&5].is_empty(), "no debris should exist before break frame 10");
        assert_eq!(cache.frames[&10].len(), 24, "burst of 24 debris particles should spawn at break frame");
        let mean_p = cache.frames[&10]
            .iter()
            .fold(Vec3::ZERO, |acc, p| acc + Vec3::new(p[0], p[1], p[2]))
            / cache.frames[&10].len() as f32;
        assert!(
            mean_p.distance(Vec3::new(1.5, -0.5, 2.0)) < 0.25,
            "debris should spawn near event pos [1.5,-0.5,2.0], got {mean_p:?}"
        );
    }
}
