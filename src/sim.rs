//! Deterministic heavy simulations:
//! - `cloth`: XPBD (distance constraints on edges, pinning, gravity, wind, floor/sphere collision)
//! - `soft_body`: XPBD shape matching + structural springs, gravity and floor collision
//! - `smoke_grid`: 3D Eulerian grid (semi-Lagrangian advection, thermal buoyancy, dissipation) -> voxels/mesh
//! - `liquid`: SPH particles (pressure + viscosity + gravity + tank) -> Surface Nets mesh

use crate::mesh::{Face, Mesh};
use glam::{Mat3, Quat, Vec2, Vec3};
use std::collections::{HashMap, HashSet};

fn push_corner(m: &mut Mesh, v: u32, uv: Vec2) {
    m.corner_vert.push(v);
    m.corner_uv.push(uv);
    m.corner_nrm.push(Vec3::ZERO);
}

// ============================================================================
// C² contact helpers, smooth C¹ friction (IPC / NeDO) and polar decomposition
// ============================================================================

/// Smooth C¹ tangential friction (Li et al. IPC / NeDO `friction_work`): avoids jitter at low speeds.
#[inline]
fn apply_c1_friction(pos: &mut Vec3, prev: Vec3, normal: Vec3, penetration: f32, mu: f32, eps: f32) {
    if mu <= 0.0 || penetration <= 0.0 {
        return;
    }
    let disp = *pos - prev;
    let tang = disp - normal * disp.dot(normal);
    let dist = tang.length();
    if dist <= 1e-8 {
        return;
    }
    let ratio = (dist / eps.max(1e-5)).min(1.0);
    // Smooth C¹ derivative: f1(r) = r * (2 - r) on [0, 1], 1 above eps
    let smooth_scale = if dist < eps { ratio * (2.0 - ratio) } else { 1.0 };
    let max_corr = (mu * penetration * 4.0).min(dist);
    let corr = max_corr * smooth_scale;
    *pos -= tang * (corr / dist);
}

/// Closest point on a triangle (a, b, c) and barycentric coordinates (u, v, w).
#[inline]
fn closest_point_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a + ab * v + ac * w, [u, v, w])
}

/// Iterative extraction of the optimal rotation (Müller et al. 2016 — fast polar decomposition via quaternion).
fn extract_rotation(a: Mat3, mut q: Quat, iters: usize) -> Quat {
    for _ in 0..iters {
        let r = Mat3::from_quat(q);
        let omega_num = r.x_axis.cross(a.x_axis) + r.y_axis.cross(a.y_axis) + r.z_axis.cross(a.z_axis);
        let omega_den = (r.x_axis.dot(a.x_axis) + r.y_axis.dot(a.y_axis) + r.z_axis.dot(a.z_axis)).abs() + 1e-9;
        let omega = omega_num / omega_den;
        let w = omega.length();
        if w < 1e-6 {
            break;
        }
        q = (Quat::from_axis_angle(omega / w, w) * q).normalize();
    }
    q
}

// ============================================================================
// CLOTH (XPBD + Bending + Self-Collision Spatial Hash + C¹ Friction + Stitches)
// ============================================================================

#[derive(Clone, Debug)]
pub struct ClothOpts {
    pub steps: u32,
    pub dt: f32,
    pub gravity: f32,
    pub wind: Vec3,
    pub stiffness: f32,
    /// bending stiffness between adjacent triangles (0..1)
    pub bending: f32,
    /// enables vertex-triangle self-collision via a deterministic 3D spatial hash
    pub self_collision: bool,
    /// minimum cloth contact thickness in meters (default 0.015)
    pub thickness: f32,
    /// smooth C¹ tangential friction coefficient (0..1)
    pub friction: f32,
    /// stitches (vertex pairs `[v0, v1]` pulled together like garment panels)
    pub stitches: Vec<[u32; 2]>,
    /// stitch stiffness (0..1)
    pub stitch_stiffness: f32,
    pub pin_y_above: Option<f32>,
    pub pin_z_above: Option<f32>,
    pub floor_z: Option<f32>,
    pub collider_sphere: Option<[f32; 4]>,
}

impl Default for ClothOpts {
    fn default() -> Self {
        Self {
            steps: 30,
            dt: 1.0 / 24.0,
            gravity: 1.0,
            wind: Vec3::ZERO,
            stiffness: 0.85,
            bending: 0.0,
            self_collision: false,
            thickness: 0.015,
            friction: 0.0,
            stitches: Vec::new(),
            stitch_stiffness: 0.8,
            pin_y_above: None,
            pin_z_above: None,
            floor_z: None,
            collider_sphere: None,
        }
    }
}

#[allow(dead_code, clippy::too_many_arguments)]
pub fn simulate_cloth(
    m: &Mesh,
    steps: u32,
    dt: f32,
    gravity: f32,
    wind: Vec3,
    stiffness: f32,
    pin_y_above: Option<f32>,
    pin_z_above: Option<f32>,
    floor_z: Option<f32>,
    collider_sphere: Option<[f32; 4]>,
) -> Mesh {
    simulate_cloth_opts(
        m,
        &ClothOpts {
            steps,
            dt,
            gravity,
            wind,
            stiffness,
            pin_y_above,
            pin_z_above,
            floor_z,
            collider_sphere,
            ..Default::default()
        },
    )
}

pub fn simulate_cloth_opts(m: &Mesh, opts: &ClothOpts) -> Mesh {
    let nv = m.pos.len();
    if nv == 0 || opts.steps == 0 {
        return m.clone();
    }
    let mut pos = m.pos.clone();
    let mut prev = pos.clone();
    let mut inv_m = vec![1.0f32; nv];
    for i in 0..nv {
        if opts.pin_y_above.is_some_and(|y| pos[i].y >= y) || opts.pin_z_above.is_some_and(|z| pos[i].z >= z) {
            inv_m[i] = 0.0;
        }
    }

    // Extract triangles, structural + diagonal edges and bending pairs between adjacent triangles
    let mut tris: Vec<[usize; 3]> = Vec::new();
    let mut edge_set: HashSet<(usize, usize)> = HashSet::new();
    let mut edge_opp: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for f in &m.faces {
        let s = f.start as usize;
        let n = f.len as usize;
        if n < 3 {
            continue;
        }
        for k in 0..n {
            let a = m.corner_vert[s + k] as usize;
            let b = m.corner_vert[s + (k + 1) % n] as usize;
            edge_set.insert(if a < b { (a, b) } else { (b, a) });
        }
        if n == 4 {
            let v0 = m.corner_vert[s] as usize;
            let v1 = m.corner_vert[s + 1] as usize;
            let v2 = m.corner_vert[s + 2] as usize;
            let v3 = m.corner_vert[s + 3] as usize;
            edge_set.insert(if v0 < v2 { (v0, v2) } else { (v2, v0) });
            edge_set.insert(if v1 < v3 { (v1, v3) } else { (v3, v1) });
        }
        let v0 = m.corner_vert[s] as usize;
        for k in 1..n - 1 {
            let v1 = m.corner_vert[s + k] as usize;
            let v2 = m.corner_vert[s + k + 1] as usize;
            tris.push([v0, v1, v2]);
            for (ea, eb, opp) in [(v0, v1, v2), (v1, v2, v0), (v2, v0, v1)] {
                let key = if ea < eb { (ea, eb) } else { (eb, ea) };
                edge_opp.entry(key).or_default().push(opp);
            }
        }
    }

    let mut edges: Vec<(usize, usize, f32)> = edge_set
        .into_iter()
        .map(|(a, b)| (a, b, (pos[b] - pos[a]).length().max(1e-5)))
        .collect();
    edges.sort_by_key(|&(a, b, _)| (a, b));

    let mut bend_pairs: Vec<(usize, usize, f32)> = Vec::new();
    if opts.bending > 1e-4 {
        for opps in edge_opp.values() {
            if opps.len() == 2 && opps[0] != opps[1] {
                let (a, b) = if opps[0] < opps[1] { (opps[0], opps[1]) } else { (opps[1], opps[0]) };
                let rest = (pos[b] - pos[a]).length().max(1e-5);
                bend_pairs.push((a, b, rest));
            }
        }
        bend_pairs.sort_by_key(|&(a, b, _)| (a, b));
        bend_pairs.dedup_by_key(|x| (x.0, x.1));
    }

    // 1-ring neighbourhood to avoid false positives in self-collision
    let mut nbrs: Vec<HashSet<usize>> = if opts.self_collision {
        let mut nb = vec![HashSet::new(); nv];
        for &(a, b, _) in &edges {
            nb[a].insert(b);
            nb[b].insert(a);
        }
        nb
    } else {
        Vec::new()
    };
    let _ = &mut nbrs;

    let g = Vec3::new(0.0, 0.0, -9.81 * opts.gravity);
    let sub = 4u32;
    let h = opts.dt.max(1e-4) / sub as f32;
    let alpha = (1.0 - opts.stiffness.clamp(0.01, 1.0)) * 0.01 / (h * h);
    let bend_alpha = (1.0 - opts.bending.clamp(0.0, 0.99)) * 0.08 / (h * h);
    let stitch_k = opts.stitch_stiffness.clamp(0.05, 1.0) * 0.5;
    let thickness = opts.thickness.clamp(0.002, 0.25);
    let cell = (thickness * 2.5).max(0.02);
    let fric_eps = (thickness * 0.25).max(1e-3);

    for _ in 0..opts.steps.min(600) {
        for _ in 0..sub {
            for i in 0..nv {
                if inv_m[i] == 0.0 { continue; }
                let vel = (pos[i] - prev[i]) * 0.992;
                prev[i] = pos[i];
                pos[i] += vel + (g + opts.wind) * (h * h);
            }
            for _iter in 0..4 {
                // 1. Structural constraints (stretch / shear)
                for &(a, b, rest) in &edges {
                    let (wa, wb) = (inv_m[a], inv_m[b]);
                    let wsum = wa + wb;
                    if wsum <= 0.0 { continue; }
                    let d = pos[b] - pos[a];
                    let len = d.length();
                    if len < 1e-7 { continue; }
                    let c = len - rest;
                    let corr = d * (c / (len * (wsum + alpha)));
                    pos[a] += corr * wa;
                    pos[b] -= corr * wb;
                }
                // 2. Bending constraints between adjacent triangles
                if opts.bending > 1e-4 {
                    for &(a, b, rest) in &bend_pairs {
                        let (wa, wb) = (inv_m[a], inv_m[b]);
                        let wsum = wa + wb;
                        if wsum <= 0.0 { continue; }
                        let d = pos[b] - pos[a];
                        let len = d.length();
                        if len < 1e-7 { continue; }
                        let c = len - rest;
                        let corr = d * (c / (len * (wsum + bend_alpha)));
                        pos[a] += corr * wa;
                        pos[b] -= corr * wb;
                    }
                }
                // 3. Stitches between panels (inspired by NeDO StitchEnergy)
                for &[ia, ib] in &opts.stitches {
                    let (a, b) = (ia as usize, ib as usize);
                    if a >= nv || b >= nv || a == b { continue; }
                    let (wa, wb) = (inv_m[a], inv_m[b]);
                    let wsum = wa + wb;
                    if wsum <= 0.0 { continue; }
                    let d = pos[b] - pos[a];
                    let corr = d * (stitch_k / wsum);
                    pos[a] += corr * wa;
                    pos[b] -= corr * wb;
                }
            }

            // 4. Vertex-triangle self-collision via a deterministic 3D spatial hash + C² contact + C¹ friction
            if opts.self_collision && !tris.is_empty() {
                let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
                for (ti, &[a, b, c]) in tris.iter().enumerate() {
                    let mn = pos[a].min(pos[b]).min(pos[c]) - Vec3::splat(thickness);
                    let mx = pos[a].max(pos[b]).max(pos[c]) + Vec3::splat(thickness);
                    let (x0, y0, z0) = ((mn.x / cell).floor() as i32, (mn.y / cell).floor() as i32, (mn.z / cell).floor() as i32);
                    let (x1, y1, z1) = ((mx.x / cell).floor() as i32, (mx.y / cell).floor() as i32, (mx.z / cell).floor() as i32);
                    for gz in z0..=z1 {
                        for gy in y0..=y1 {
                            for gx in x0..=x1 {
                                grid.entry((gx, gy, gz)).or_default().push(ti);
                            }
                        }
                    }
                }
                for vi in 0..nv {
                    if inv_m[vi] == 0.0 { continue; }
                    let p = pos[vi];
                    let key = ((p.x / cell).floor() as i32, (p.y / cell).floor() as i32, (p.z / cell).floor() as i32);
                    let Some(cands) = grid.get(&key) else { continue; };
                    for &ti in cands {
                        let [a, b, c] = tris[ti];
                        if vi == a || vi == b || vi == c { continue; }
                        if nbrs[vi].contains(&a) || nbrs[vi].contains(&b) || nbrs[vi].contains(&c) { continue; }
                        let (q, bary) = closest_point_tri(pos[vi], pos[a], pos[b], pos[c]);
                        let sep = pos[vi] - q;
                        let dist = sep.length();
                        if dist < thickness && dist > 1e-7 {
                            let pen = thickness - dist;
                            let nrm = sep / dist;
                            // Smooth C² weight (pen / thickness)² for stable contact without explosions
                            let push = pen * (0.5 + 0.5 * (pen / thickness));
                            let wv = inv_m[vi];
                            let wt = inv_m[a] * bary[0] * bary[0] + inv_m[b] * bary[1] * bary[1] + inv_m[c] * bary[2] * bary[2];
                            let denom = (wv + wt).max(1e-6);
                            pos[vi] += nrm * (push * wv / denom);
                            pos[a] -= nrm * (push * inv_m[a] * bary[0] / denom);
                            pos[b] -= nrm * (push * inv_m[b] * bary[1] / denom);
                            pos[c] -= nrm * (push * inv_m[c] * bary[2] / denom);
                            apply_c1_friction(&mut pos[vi], prev[vi], nrm, pen, opts.friction, fric_eps);
                        }
                    }
                }
            }

            // 5. External colliders (floor and sphere) with smooth C¹ friction
            for i in 0..nv {
                if inv_m[i] == 0.0 { continue; }
                if let Some(fz) = opts.floor_z {
                    if pos[i].z < fz {
                        let pen = fz - pos[i].z;
                        pos[i].z = fz;
                        apply_c1_friction(&mut pos[i], prev[i], Vec3::Z, pen, opts.friction, fric_eps);
                    }
                }
                if let Some([cx, cy, cz, r]) = opts.collider_sphere {
                    let c = Vec3::new(cx, cy, cz);
                    let d = pos[i] - c;
                    let len = d.length();
                    let min_r = r + if opts.self_collision || opts.friction > 0.0 { thickness * 0.6 } else { 0.01 };
                    if len < min_r && len > 1e-6 {
                        let nrm = d / len;
                        let pen = min_r - len;
                        pos[i] = c + nrm * min_r;
                        apply_c1_friction(&mut pos[i], prev[i], nrm, pen, opts.friction, fric_eps);
                    }
                }
            }
        }
    }

    let mut out = m.clone();
    out.pos = pos;
    out.recompute_normals(None);
    out
}

// ============================================================================
// SOFT BODY (Polar Rotational Shape Matching + Volume Preservation + C¹ Friction)
// ============================================================================

#[allow(dead_code)]
pub fn simulate_soft_body(
    m: &Mesh,
    steps: u32,
    dt: f32,
    gravity: f32,
    stiffness: f32,
    floor_z: f32,
) -> Mesh {
    simulate_soft_body_opts(m, steps, dt, gravity, stiffness, floor_z, false, 0.0, 0.0)
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_soft_body_opts(
    m: &Mesh,
    steps: u32,
    dt: f32,
    gravity: f32,
    stiffness: f32,
    floor_z: f32,
    polar: bool,
    volume_preserve: f32,
    friction: f32,
) -> Mesh {
    let nv = m.pos.len();
    if nv == 0 || steps == 0 {
        return m.clone();
    }
    let rest_pos = m.pos.clone();
    let rest_cm: Vec3 = rest_pos.iter().copied().sum::<Vec3>() / nv as f32;
    let rest_rel: Vec<Vec3> = rest_pos.iter().map(|&p| p - rest_cm).collect();

    // Triangles for signed volume preservation
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for f in &m.faces {
        let s = f.start as usize;
        let n = f.len as usize;
        if n < 3 { continue; }
        let v0 = m.corner_vert[s] as usize;
        for k in 1..n - 1 {
            tris.push([v0, m.corner_vert[s + k] as usize, m.corner_vert[s + k + 1] as usize]);
        }
    }
    let signed_vol = |p: &[Vec3]| -> f32 {
        let mut v6 = 0.0f32;
        for &[a, b, c] in &tris {
            v6 += p[a].dot(p[b].cross(p[c]));
        }
        v6 / 6.0
    };
    let rest_vol = signed_vol(&rest_pos).abs();

    let mut pos = rest_pos.clone();
    let mut prev = pos.clone();
    let mut rot_q = Quat::IDENTITY;
    let g = Vec3::new(0.0, 0.0, -9.81 * gravity);
    let sub = 4u32;
    let h = dt.max(1e-4) / sub as f32;
    let stiff = stiffness.clamp(0.02, 0.95);
    let vp = volume_preserve.clamp(0.0, 1.0);

    for _ in 0..steps.min(600) {
        for _ in 0..sub {
            for i in 0..nv {
                let vel = (pos[i] - prev[i]) * 0.99;
                prev[i] = pos[i];
                pos[i] += vel + g * (h * h);
                if pos[i].z < floor_z {
                    let pen = floor_z - pos[i].z;
                    pos[i].z = floor_z;
                    if friction > 0.0 {
                        apply_c1_friction(&mut pos[i], prev[i], Vec3::Z, pen, friction, 0.005);
                    } else {
                        prev[i].x = pos[i].x * 0.2 + prev[i].x * 0.8;
                        prev[i].y = pos[i].y * 0.2 + prev[i].y * 0.8;
                    }
                }
            }
            // Shape matching: with polar rotation extraction (Müller et al.) when `polar: true`
            let cm: Vec3 = pos.iter().copied().sum::<Vec3>() / nv as f32;
            let rot_m = if polar {
                let mut apq = Mat3::ZERO;
                for i in 0..nv {
                    let pi = pos[i] - cm;
                    let qi = rest_rel[i];
                    apq.x_axis += pi * qi.x;
                    apq.y_axis += pi * qi.y;
                    apq.z_axis += pi * qi.z;
                }
                rot_q = extract_rotation(apq, rot_q, 8);
                Mat3::from_quat(rot_q)
            } else {
                Mat3::IDENTITY
            };

            for i in 0..nv {
                let goal = cm + rot_m * rest_rel[i];
                pos[i] = pos[i].lerp(goal, stiff * 0.25);
            }

            // Volume preservation (internal pressure along the vertex normals)
            if vp > 1e-4 && rest_vol > 1e-6 && !tris.is_empty() {
                let cur_vol = signed_vol(&pos).abs();
                let diff = rest_vol - cur_vol;
                if diff.abs() > 1e-6 {
                    let mut nrms = vec![Vec3::ZERO; nv];
                    let mut area_sum = 0.0f32;
                    for &[a, b, c] in &tris {
                        let fnrm = (pos[b] - pos[a]).cross(pos[c] - pos[a]);
                        area_sum += fnrm.length() * 0.5;
                        nrms[a] += fnrm;
                        nrms[b] += fnrm;
                        nrms[c] += fnrm;
                    }
                    if area_sum > 1e-6 {
                        let scale = (diff / area_sum).clamp(-0.08, 0.08) * vp * 0.35;
                        for i in 0..nv {
                            let n = nrms[i].normalize_or_zero();
                            pos[i] += n * scale;
                        }
                    }
                }
            }

            for i in 0..nv {
                if pos[i].z < floor_z {
                    pos[i].z = floor_z;
                }
            }
        }
    }

    let mut out = m.clone();
    out.pos = pos;
    out.recompute_normals(None);
    out
}

// ============================================================================
// SMOKE & FIRE (3D Eulerian grid -> isodensity surface)
// ============================================================================

/// Discrete smoke/dust density injection triggered by a physics event (Break / Impact).
#[derive(Clone, Copy, Debug)]
pub struct SmokeInjection {
    /// Local position inside the smoke domain `[-size/2, +size/2]`.
    pub pos_local: Vec3,
    /// Simulation step index when the burst begins.
    pub step: u32,
    /// Radius of the injected cloud in grid cells (default ~1.5).
    pub radius: f32,
    /// Peak density/temperature strength injected per burst step.
    pub strength: f32,
}

/// Output of `simulate_smoke_with_events`: extracted isosurface mesh plus raw voxel density grid.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct SmokeFieldResult {
    pub mesh: Mesh,
    pub density: Vec<f32>,
    pub res: usize,
    pub total_density: f32,
}

/// Simulates a 3D Eulerian smoke grid driven by discrete `SmokeInjection` events (e.g. physics breaks/impacts).
pub fn simulate_smoke_with_events(
    size: [f32; 3],
    res: u32,
    steps: u32,
    buoyancy: f32,
    threshold: f32,
    injections: &[SmokeInjection],
) -> SmokeFieldResult {
    let n = res.clamp(8, 32) as usize;
    let mut dens = vec![0.0f32; n * n * n];
    let mut temp = vec![0.0f32; n * n * n];
    let mut vz = vec![0.0f32; n * n * n];
    let idx = |x: usize, y: usize, z: usize| x + n * (y + n * z);
    let span = Vec3::from(size).max(Vec3::splat(1e-3));
    let origin = -span * 0.5;

    let dt = 0.08f32;
    // A burst is a puff, not a steady source: left to run all `steps` it fades below the threshold and the mesh is
    // empty. The mesh is the cloud a little after the last burst (a quarter of `steps`, at least 4).
    let last_burst = injections.iter().map(|inj| inj.step.saturating_add(3)).max().unwrap_or(0);
    let n_steps = steps.clamp(1, 80).min(last_burst.saturating_add((steps / 4).max(4)));
    for s in 0..n_steps {
        for inj in injections {
            // Inject over a short 3-step puff window starting at `inj.step`
            if s >= inj.step && s < inj.step.saturating_add(3) {
                let u = ((inj.pos_local - origin) / span).clamp(Vec3::ZERO, Vec3::ONE);
                let rad = inj.radius.clamp(1.0, 5.0).ceil() as isize;
                // keep the whole puff inside the domain: an impact on the floor sits on its bottom face, where the
                // boundary cells hold no density and would swallow a puff centred on them
                let inner = |t: f32| ((t * (n - 1) as f32).round() as isize).clamp((rad + 1).min(n as isize / 2), (n as isize - 2 - rad).max(n as isize / 2));
                let (cx, cy, cz) = (inner(u.x), inner(u.y), inner(u.z));
                let r2 = (inj.radius.max(1.0)).powi(2);
                let str_k = inj.strength.max(0.1);
                for dz in -rad..=rad {
                    for dy in -rad..=rad {
                        for dx in -rad..=rad {
                            let d2 = (dx * dx + dy * dy + dz * dz) as f32;
                            if d2 > r2 {
                                continue;
                            }
                            let x = (cx + dx).clamp(1, n as isize - 2) as usize;
                            let y = (cy + dy).clamp(1, n as isize - 2) as usize;
                            let z = (cz + dz).clamp(1, n as isize - 2) as usize;
                            let w = (1.0 - d2 / (r2 + 1e-4)).max(0.15);
                            let i = idx(x, y, z);
                            dens[i] = (dens[i] + 0.9 * str_k * w).min(2.5);
                            temp[i] = (temp[i] + 1.2 * str_k * w).min(3.0);
                        }
                    }
                }
            }
        }
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                for x in 1..n - 1 {
                    let i = idx(x, y, z);
                    vz[i] = (vz[i] + buoyancy * temp[i] * dt).clamp(0.0, 3.0);
                }
            }
        }
        let mut nd = vec![0.0f32; n * n * n];
        let mut nt = vec![0.0f32; n * n * n];
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                for x in 1..n - 1 {
                    let i = idx(x, y, z);
                    let src_z = (z as f32 - vz[i] * dt * n as f32 * 0.25).clamp(0.0, (n - 1) as f32);
                    let z0 = src_z.floor() as usize;
                    let z1 = (z0 + 1).min(n - 1);
                    let f = src_z - z0 as f32;
                    let adv_d = dens[idx(x, y, z0)] * (1.0 - f) + dens[idx(x, y, z1)] * f;
                    let adv_t = temp[idx(x, y, z0)] * (1.0 - f) + temp[idx(x, y, z1)] * f;
                    let nbr_d = (dens[idx(x - 1, y, z)] + dens[idx(x + 1, y, z)] + dens[idx(x, y - 1, z)] + dens[idx(x, y + 1, z)]) * 0.25;
                    nd[i] = (adv_d * 0.84 + nbr_d * 0.16) * 0.96;
                    nt[i] = adv_t * 0.93;
                }
            }
        }
        dens = nd;
        temp = nt;
    }

    let total_density: f32 = dens.iter().sum();
    let mesh = scalar_field_to_mesh(&dens, n, span, threshold.max(0.05), true);
    SmokeFieldResult {
        mesh,
        density: dens,
        res: n,
        total_density,
    }
}

pub fn simulate_smoke_mesh(size: [f32; 3], res: u32, steps: u32, buoyancy: f32, threshold: f32) -> Mesh {
    let n = res.clamp(8, 32) as usize;
    let mut dens = vec![0.0f32; n * n * n];
    let mut temp = vec![0.0f32; n * n * n];
    let mut vz = vec![0.0f32; n * n * n];
    let idx = |x: usize, y: usize, z: usize| x + n * (y + n * z);

    let dt = 0.08f32;
    for _ in 0..steps.clamp(1, 80) {
        // source at the center of the base
        let c = n / 2;
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                let x = (c as isize + dx).clamp(1, n as isize - 2) as usize;
                let y = (c as isize + dy).clamp(1, n as isize - 2) as usize;
                let i = idx(x, y, 1);
                dens[i] = (dens[i] + 0.9).min(2.0);
                temp[i] = (temp[i] + 1.2).min(2.5);
            }
        }
        // thermal buoyancy + light turbulence
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                for x in 1..n - 1 {
                    let i = idx(x, y, z);
                    vz[i] = (vz[i] + buoyancy * temp[i] * dt).clamp(0.0, 3.0);
                }
            }
        }
        // vertical semi-Lagrangian advection + lateral diffusion
        let mut nd = vec![0.0f32; n * n * n];
        let mut nt = vec![0.0f32; n * n * n];
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                for x in 1..n - 1 {
                    let i = idx(x, y, z);
                    let src_z = (z as f32 - vz[i] * dt * n as f32 * 0.25).clamp(0.0, (n - 1) as f32);
                    let z0 = src_z.floor() as usize;
                    let z1 = (z0 + 1).min(n - 1);
                    let f = src_z - z0 as f32;
                    let adv_d = dens[idx(x, y, z0)] * (1.0 - f) + dens[idx(x, y, z1)] * f;
                    let adv_t = temp[idx(x, y, z0)] * (1.0 - f) + temp[idx(x, y, z1)] * f;
                    let nbr_d = (dens[idx(x - 1, y, z)] + dens[idx(x + 1, y, z)] + dens[idx(x, y - 1, z)] + dens[idx(x, y + 1, z)]) * 0.25;
                    nd[i] = (adv_d * 0.84 + nbr_d * 0.16) * 0.96;
                    nt[i] = adv_t * 0.93;
                }
            }
        }
        dens = nd;
        temp = nt;
    }

    // convert the scalar field into a Surface Nets isosurface
    scalar_field_to_mesh(&dens, n, Vec3::from(size), threshold.max(0.05), true)
}

// ============================================================================
// LIQUIDS (SPH particles + Surface Nets surface)
// ============================================================================

pub fn simulate_liquid_mesh(size: [f32; 3], count: u32, steps: u32, res: u32) -> Mesh {
    let np = count.clamp(16, 400) as usize;
    let half = Vec3::from(size) * 0.5;
    let mut pos = Vec::with_capacity(np);
    let mut vel = vec![Vec3::ZERO; np];
    // initial fluid block at the top left of the tank
    let side = ((np as f32).cbrt().ceil() as usize).max(2);
    for i in 0..np {
        let ix = i % side;
        let iy = (i / side) % side;
        let iz = i / (side * side);
        let u = Vec3::new(ix as f32 / side as f32, iy as f32 / side as f32, iz as f32 / side as f32);
        pos.push(Vec3::new(
            -half.x * 0.8 + u.x * half.x * 0.9,
            -half.y * 0.6 + u.y * half.y * 1.2,
            0.05 + u.z * half.z * 0.85,
        ));
    }
    let h = 0.22f32;
    let h2 = h * h;
    let dt = 0.025f32;
    let g = Vec3::new(0.0, 0.0, -9.81);
    for _ in 0..steps.clamp(1, 120) {
        let mut dens = vec![1.0f32; np];
        for i in 0..np {
            for j in (i + 1)..np {
                let d2 = pos[i].distance_squared(pos[j]);
                if d2 < h2 {
                    let w = (1.0 - d2 / h2).powi(2);
                    dens[i] += w;
                    dens[j] += w;
                }
            }
        }
        for i in 0..np {
            let mut f = g;
            for j in 0..np {
                if i == j { continue; }
                let diff = pos[i] - pos[j];
                let d2 = diff.length_squared();
                if d2 < h2 && d2 > 1e-8 {
                    let dist = d2.sqrt();
                    let w = 1.0 - dist / h;
                    let press = ((dens[i] + dens[j] - 2.5).max(0.0)) * 6.0 * w;
                    f += (diff / dist) * press;
                    f += (vel[j] - vel[i]) * (0.25 * w);
                }
            }
            vel[i] = (vel[i] + f * dt) * 0.985;
        }
        for i in 0..np {
            pos[i] += vel[i] * dt;
            if pos[i].x < -half.x { pos[i].x = -half.x; vel[i].x *= -0.3; }
            if pos[i].x > half.x { pos[i].x = half.x; vel[i].x *= -0.3; }
            if pos[i].y < -half.y { pos[i].y = -half.y; vel[i].y *= -0.3; }
            if pos[i].y > half.y { pos[i].y = half.y; vel[i].y *= -0.3; }
            if pos[i].z < -half.z { pos[i].z = -half.z; vel[i].z *= -0.2; }
            if pos[i].z > half.z { pos[i].z = half.z; vel[i].z *= -0.3; }
        }
    }

    // evaluate the metaball field on the 3D grid and extract a smooth surface
    let n = res.clamp(8, 32) as usize;
    let mut field = vec![0.0f32; n * n * n];
    let r = h * 0.85;
    let r2 = r * r;
    let origin = -half - Vec3::splat(r);
    let span = Vec3::from(size) + Vec3::splat(r * 2.0);
    let step = span / (n - 1) as f32;
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let p = origin + Vec3::new(x as f32 * step.x, y as f32 * step.y, z as f32 * step.z);
                let mut sum = 0.0f32;
                for &q in &pos {
                    let d2 = p.distance_squared(q);
                    if d2 < r2 {
                        let t = 1.0 - d2 / r2;
                        sum += t * t;
                    }
                }
                field[x + n * (y + n * z)] = sum;
            }
        }
    }
    scalar_field_to_mesh(&field, n, span, 0.35, true)
}

/// Extracts an isosurface (`field >= iso` is inside) via Surface Nets centered at the origin.
fn scalar_field_to_mesh(field: &[f32], n: usize, span: Vec3, iso: f32, smooth: bool) -> Mesh {
    let origin = -span * 0.5;
    let step = span / (n - 1) as f32;
    let idx = |x: usize, y: usize, z: usize| x + n * (y + n * z);
    let sdf = |x: usize, y: usize, z: usize| iso - field[idx(x, y, z)]; // < 0 inside

    let mut out = Mesh::default();
    let mut cell_v: HashMap<(usize, usize, usize), u32> = HashMap::new();
    const EDGES: [(usize, usize); 12] = [
        (0,1),(2,3),(4,5),(6,7),
        (0,2),(1,3),(4,6),(5,7),
        (0,4),(1,5),(2,6),(3,7),
    ];
    for z in 0..n - 1 {
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let mut vals = [0.0f32; 8];
                let mut pts = [Vec3::ZERO; 8];
                let mut neg = 0u32;
                for c in 0..8 {
                    let (dx, dy, dz) = (c & 1, (c >> 1) & 1, (c >> 2) & 1);
                    vals[c] = sdf(x + dx, y + dy, z + dz);
                    if vals[c] < 0.0 { neg += 1; }
                    pts[c] = origin + Vec3::new((x + dx) as f32 * step.x, (y + dy) as f32 * step.y, (z + dz) as f32 * step.z);
                }
                if neg == 0 || neg == 8 { continue; }
                let mut sum = Vec3::ZERO;
                let mut cnt = 0.0f32;
                for &(a, b) in &EDGES {
                    if (vals[a] < 0.0) != (vals[b] < 0.0) {
                        let t = (vals[a] / (vals[a] - vals[b])).clamp(0.0, 1.0);
                        sum += pts[a].lerp(pts[b], t);
                        cnt += 1.0;
                    }
                }
                let vp = if cnt > 0.0 { sum / cnt } else { (pts[0] + pts[7]) * 0.5 };
                let vid = out.pos.len() as u32;
                out.pos.push(vp);
                out.gen.push(vp);
                cell_v.insert((x, y, z), vid);
            }
        }
    }
    let mut emit_quad = |vs: [u32; 4], flip: bool| {
        let start = out.corner_vert.len() as u32;
        let ord = if flip { [vs[0], vs[3], vs[2], vs[1]] } else { vs };
        for v in ord { push_corner(&mut out, v, Vec2::ZERO); }
        out.faces.push(Face { start, len: 4, mat: 0, smooth });
    };
    for z in 1..n - 1 {
        for y in 1..n - 1 {
            for x in 1..n - 1 {
                let v0 = sdf(x, y, z);
                let vx = sdf(x + 1, y, z);
                if (v0 < 0.0) != (vx < 0.0) {
                    if let (Some(&a), Some(&b), Some(&c), Some(&d)) = (
                        cell_v.get(&(x, y - 1, z - 1)), cell_v.get(&(x, y, z - 1)),
                        cell_v.get(&(x, y, z)), cell_v.get(&(x, y - 1, z)),
                    ) { emit_quad([a, b, c, d], v0 >= 0.0); }
                }
                let vy = sdf(x, y + 1, z);
                if (v0 < 0.0) != (vy < 0.0) {
                    if let (Some(&a), Some(&b), Some(&c), Some(&d)) = (
                        cell_v.get(&(x - 1, y, z - 1)), cell_v.get(&(x - 1, y, z)),
                        cell_v.get(&(x, y, z)), cell_v.get(&(x, y, z - 1)),
                    ) { emit_quad([a, b, c, d], v0 >= 0.0); }
                }
                let vz = sdf(x, y, z + 1);
                if (v0 < 0.0) != (vz < 0.0) {
                    if let (Some(&a), Some(&b), Some(&c), Some(&d)) = (
                        cell_v.get(&(x - 1, y - 1, z)), cell_v.get(&(x, y - 1, z)),
                        cell_v.get(&(x, y, z)), cell_v.get(&(x - 1, y, z)),
                    ) { emit_quad([a, b, c, d], v0 >= 0.0); }
                }
            }
        }
    }
    out.recompute_normals(None);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloth_soft_body_smoke_and_liquid_are_deterministic() {
        // Cloth: a cloth pinned at the top falls under gravity and drapes over a sphere
        let mut m = Mesh::from_meshdata(&crate::geom::make_plane([1.6, 1.6]));
        crate::subdiv::subdivide(&mut m, crate::subdiv::Opts { levels: 3, simple: true, limit: false, creases: false, keep_corners: false, uv_smooth: false, quality: 1 }).unwrap();
        for p in &mut m.pos { p.z += 1.0; }
        let c = simulate_cloth(&m, 25, 1.0 / 24.0, 1.0, Vec3::new(1.5, 0.0, 0.0), 0.9, Some(0.75), None, Some(0.0), Some([0.0, 0.0, 0.4, 0.35]));
        assert!(c.pos.iter().any(|p| p.z < 0.8), "the cloth should fall under gravity");
        assert!(c.pos.iter().all(|p| p.z >= -1e-4), "the cloth does not go through the floor");

        // Soft body: a sphere falls and flattens on the floor
        let mut s = Mesh::from_meshdata(&crate::geom::make_sphere(0.4, 12));
        for p in &mut s.pos { p.z += 0.9; }
        let sb = simulate_soft_body(&s, 20, 1.0 / 24.0, 1.0, 0.5, 0.0);
        let min_z = sb.pos.iter().map(|p| p.z).fold(f32::MAX, f32::min);
        assert!(min_z < 0.25 && min_z >= -1e-4, "soft body min_z={min_z}");

        // Smoke & Liquid: produce non-empty, valid isosurface meshes
        let sm = simulate_smoke_mesh([1.5, 1.5, 2.0], 14, 15, 2.5, 0.2);
        assert!(sm.faces.len() > 20, "smoke faces={}", sm.faces.len());
        sm.validate().unwrap();

        let liq = simulate_liquid_mesh([1.6, 1.2, 1.2], 64, 25, 14);
        assert!(liq.faces.len() > 20, "liquid faces={}", liq.faces.len());
        liq.validate().unwrap();
    }

    #[test]
    fn cloth_bending_stitches_self_collision_and_polar_soft_body() {
        // 1. Stitches: two separate vertices are pulled together
        let mut p1 = Mesh::from_meshdata(&crate::geom::make_plane([1.0, 1.0]));
        let n1 = p1.pos.len() as u32;
        let mut p2 = Mesh::from_meshdata(&crate::geom::make_plane([1.0, 1.0]));
        for p in &mut p2.pos { p.x += 1.3; }
        // Merge the two panels manually into one mesh
        p1.pos.extend_from_slice(&p2.pos);
        p1.gen.extend_from_slice(&p2.gen);
        for f in &p2.faces {
            let start = p1.corner_vert.len() as u32;
            for k in 0..f.len as usize {
                let ci = f.start as usize + k;
                p1.corner_vert.push(p2.corner_vert[ci] + n1);
                p1.corner_uv.push(p2.corner_uv[ci]);
                p1.corner_nrm.push(p2.corner_nrm[ci]);
            }
            p1.faces.push(Face { start, len: f.len, mat: f.mat, smooth: f.smooth });
        }
        let d_before = (p1.pos[1] - p1.pos[n1 as usize]).length();
        let stitched = simulate_cloth_opts(&p1, &ClothOpts {
            steps: 15,
            gravity: 0.0,
            stitches: vec![[1, n1]],
            stitch_stiffness: 0.9,
            self_collision: true,
            thickness: 0.02,
            ..Default::default()
        });
        let d_after = (stitched.pos[1] - stitched.pos[n1 as usize]).length();
        assert!(d_after < d_before * 0.5, "stitches should pull the panels together: {d_before} -> {d_after}");

        // 2. Polar rotation extraction: extracts the exact rotation from a matrix rotated by 45°
        let q_true = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
        let q_est = extract_rotation(Mat3::from_quat(q_true) * 2.5, Quat::IDENTITY, 12);
        assert!(q_true.dot(q_est).abs() > 0.9999, "polar rotation err: dot={}", q_true.dot(q_est));
    }

    #[test]
    fn event_triggered_smoke_injects_density_at_break_step_and_location() {
        let inj = [SmokeInjection {
            pos_local: Vec3::new(0.25, -0.1, -0.2),
            step: 6,
            radius: 2.0,
            strength: 1.5,
        }];
        // Before break step 6: zero smoke density
        let before = simulate_smoke_with_events([2.0, 2.0, 2.0], 14, 5, 2.0, 0.15, &inj);
        assert_eq!(before.total_density, 0.0, "no smoke should exist before break step 6");
        assert!(before.mesh.faces.is_empty());

        // After break step 6: substantial smoke density & valid isosurface mesh around the break point
        let after = simulate_smoke_with_events([2.0, 2.0, 2.0], 14, 12, 2.0, 0.15, &inj);
        assert!(after.total_density > 5.0, "smoke density should be injected after break: {}", after.total_density);
        assert!(after.mesh.faces.len() > 12, "smoke mesh should have faces: {}", after.mesh.faces.len());
        after.mesh.validate().unwrap();
        let avg_x = after.mesh.pos.iter().map(|p| p.x).sum::<f32>() / after.mesh.pos.len() as f32;
        assert!(avg_x > 0.05, "smoke cloud should be centered near +X injection (+0.25), got avg_x={avg_x}");
    }
}
#[cfg(test)]
mod event_smoke_tests {
    #[test]
    fn a_burst_on_the_floor_still_makes_a_cloud_after_many_steps() {
        // the impact sits on the domain's bottom face and the modifier asks for 24 steps
        let inj = [super::SmokeInjection { pos_local: glam::Vec3::new(0.0, 0.0, -0.6), step: 0, radius: 2.0, strength: 1.5 }];
        let r = super::simulate_smoke_with_events([1.6, 1.6, 1.2], 20, 24, 1.5, 0.2, &inj);
        assert!(!r.mesh.faces.is_empty(), "the puff must not fade or vanish into the boundary: total {}", r.total_density);
    }
}
