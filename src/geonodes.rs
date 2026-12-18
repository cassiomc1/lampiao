//! Geometry Nodes:
//! a JSON graph evaluated on the CPU over `Mesh`, point clouds, 3D curves and instances.
//! Enabled through the modifier `{"type": "nodes", "nodes": {...}, "out": "node_name"}`.

use crate::mesh::{Face, Mesh};
use crate::pathcurve::{CurvePtIn, PathCurve};
use anyhow::{anyhow, bail, ensure};
use glam::{EulerRot, Mat4, Quat, Vec2, Vec3};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Clone, Debug)]
struct PointCloud {
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    rot: Vec<Quat>,
    scale: Vec<Vec3>,
}

#[derive(Clone, Debug)]
enum Geo {
    Mesh(Mesh),
    Points(PointCloud),
    Curve(PathCurve),
}

impl Geo {
    fn into_mesh(self) -> anyhow::Result<Mesh> {
        match self {
            Geo::Mesh(m) => Ok(m),
            _ => bail!("geonodes: the output must be a mesh (use curve_to_mesh or instance_on_points)"),
        }
    }
}

fn push_corner(m: &mut Mesh, v: u32, uv: Vec2) {
    m.corner_vert.push(v);
    m.corner_uv.push(uv);
    m.corner_nrm.push(Vec3::ZERO);
}

fn f_opt(v: &Value, k: &str, def: f32) -> f32 {
    v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(def)
}
fn u_opt(v: &Value, k: &str, def: u32) -> u32 {
    v.get(k).and_then(|x| x.as_u64()).map(|x| x as u32).unwrap_or(def)
}
fn b_opt(v: &Value, k: &str, def: bool) -> bool {
    v.get(k).and_then(|x| x.as_bool()).unwrap_or(def)
}
fn s_opt<'a>(v: &'a Value, k: &str, def: &'a str) -> &'a str {
    v.get(k).and_then(|x| x.as_str()).unwrap_or(def)
}
fn v3_opt(v: &Value, k: &str, def: [f32; 3]) -> Vec3 {
    v.get(k)
        .and_then(|x| x.as_array())
        .filter(|a| a.len() >= 3)
        .map(|a| Vec3::new(
            a[0].as_f64().unwrap_or(def[0] as f64) as f32,
            a[1].as_f64().unwrap_or(def[1] as f64) as f32,
            a[2].as_f64().unwrap_or(def[2] as f64) as f32,
        ))
        .unwrap_or_else(|| Vec3::from(def))
}

fn rng(seed: u32, i: u32) -> f32 {
    let mut x = seed.wrapping_add(i.wrapping_mul(0x9E37_79B9));
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    (x & 0x00FF_FFFF) as f32 / 16_777_216.0
}

fn vnoise3(p: Vec3) -> f32 {
    let fl = p.floor();
    let f = p - fl;
    let u = f * f * (Vec3::splat(3.0) - f * 2.0);
    let h = |x: i32, y: i32, z: i32| -> f32 {
        let mut n = (x as u32).wrapping_mul(374761393)
            ^ (y as u32).wrapping_mul(668265263)
            ^ (z as u32).wrapping_mul(2147483647);
        n = (n ^ (n >> 13)).wrapping_mul(1274126177);
        ((n ^ (n >> 16)) & 0x00FF_FFFF) as f32 / 16_777_216.0
    };
    let (ix, iy, iz) = (fl.x as i32, fl.y as i32, fl.z as i32);
    let c000 = h(ix, iy, iz);
    let c100 = h(ix + 1, iy, iz);
    let c010 = h(ix, iy + 1, iz);
    let c110 = h(ix + 1, iy + 1, iz);
    let c001 = h(ix, iy, iz + 1);
    let c101 = h(ix + 1, iy, iz + 1);
    let c011 = h(ix, iy + 1, iz + 1);
    let c111 = h(ix + 1, iy + 1, iz + 1);
    let x00 = c000 + (c100 - c000) * u.x;
    let x10 = c010 + (c110 - c010) * u.x;
    let x01 = c001 + (c101 - c001) * u.x;
    let x11 = c011 + (c111 - c011) * u.x;
    let y0 = x00 + (x10 - x00) * u.y;
    let y1 = x01 + (x11 - x01) * u.y;
    y0 + (y1 - y0) * u.z
}

fn fbm3(mut p: Vec3, detail: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for _ in 0..detail.clamp(1, 8) {
        sum += amp * vnoise3(p);
        norm += amp;
        p *= 2.03;
        amp *= 0.5;
    }
    sum / norm.max(1e-5)
}

fn make_grid(sx: f32, sy: f32, nx: u32, ny: u32) -> Mesh {
    let (nx, ny) = (nx.clamp(2, 256), ny.clamp(2, 256));
    let mut m = Mesh::default();
    for j in 0..ny {
        let v = j as f32 / (ny - 1) as f32;
        for i in 0..nx {
            let u = i as f32 / (nx - 1) as f32;
            let p = Vec3::new((u - 0.5) * sx, (v - 0.5) * sy, 0.0);
            m.pos.push(p);
            m.gen.push(Vec3::new(u, v, 0.0));
        }
    }
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let a = j * nx + i;
            let b = a + 1;
            let c = a + nx + 1;
            let d = a + nx;
            let start = m.corner_vert.len() as u32;
            let u0 = i as f32 / (nx - 1) as f32;
            let u1 = (i + 1) as f32 / (nx - 1) as f32;
            let v0 = j as f32 / (ny - 1) as f32;
            let v1 = (j + 1) as f32 / (ny - 1) as f32;
            push_corner(&mut m, a, Vec2::new(u0, v0));
            push_corner(&mut m, b, Vec2::new(u1, v0));
            push_corner(&mut m, c, Vec2::new(u1, v1));
            push_corner(&mut m, d, Vec2::new(u0, v1));
            m.faces.push(Face { start, len: 4, mat: 0, smooth: true });
        }
    }
    m.recompute_normals(None);
    m
}

fn join_meshes(list: &[Mesh]) -> Mesh {
    let mut out = Mesh::default();
    for src in list {
        let voff = out.pos.len() as u32;
        out.pos.extend_from_slice(&src.pos);
        if src.gen.len() == src.pos.len() {
            out.gen.extend_from_slice(&src.gen);
        } else {
            out.gen.extend_from_slice(&src.pos);
        }
        for f in &src.faces {
            let start = out.corner_vert.len() as u32;
            let s = f.start as usize;
            for k in 0..f.len as usize {
                out.corner_vert.push(src.corner_vert[s + k] + voff);
                out.corner_uv.push(src.corner_uv[s + k]);
                out.corner_nrm.push(src.corner_nrm[s + k]);
            }
            out.faces.push(Face { start, len: f.len, mat: f.mat, smooth: f.smooth });
        }
    }
    out
}

fn transform_mesh(m: &Mesh, xf: Mat4) -> Mesh {
    let mut out = m.clone();
    for p in &mut out.pos { *p = xf.transform_point3(*p); }
    out.recompute_normals(None);
    out
}

/// Extrudes every face (or those with normal.z >= min_nz) along its normal.
fn extrude_faces(m: &Mesh, offset: f32, scale: f32) -> Mesh {
    let mut out = Mesh::default();
    for f in &m.faces {
        let s = f.start as usize;
        let n = f.len as usize;
        if n < 3 { continue; }
        let mut pts: Vec<Vec3> = (0..n).map(|k| m.pos[m.corner_vert[s + k] as usize]).collect();
        let mut center = Vec3::ZERO;
        for &p in &pts { center += p; }
        center /= n as f32;
        let nrm = (pts[1] - pts[0]).cross(pts[2] - pts[0]).normalize_or_zero();
        let top: Vec<Vec3> = pts.iter().map(|&p| center + (p - center) * scale + nrm * offset).collect();
        let b0 = out.pos.len() as u32;
        for &p in &pts { out.pos.push(p); out.gen.push(p); }
        let t0 = out.pos.len() as u32;
        for &p in &top { out.pos.push(p); out.gen.push(p); }
        // face superior
        let st = out.corner_vert.len() as u32;
        for k in 0..n as u32 { push_corner(&mut out, t0 + k, m.corner_uv[s + k as usize]); }
        out.faces.push(Face { start: st, len: n as u32, mat: f.mat, smooth: f.smooth });
        // side walls
        for k in 0..n as u32 {
            let kn = (k + 1) % n as u32;
            let sw = out.corner_vert.len() as u32;
            push_corner(&mut out, b0 + k, Vec2::ZERO);
            push_corner(&mut out, b0 + kn, Vec2::X);
            push_corner(&mut out, t0 + kn, Vec2::ONE);
            push_corner(&mut out, t0 + k, Vec2::Y);
            out.faces.push(Face { start: sw, len: 4, mat: f.mat, smooth: false });
        }
        pts.clear();
    }
    out.recompute_normals(None);
    out
}

/// Face inset.
fn inset_faces(m: &Mesh, thickness: f32, depth: f32) -> Mesh {
    let sc = (1.0 - thickness.clamp(0.01, 0.95)).max(0.05);
    extrude_faces(m, depth, sc)
}

/// Scatters deterministic random points on the mesh surface (`distribute_points_on_faces`).
fn distribute_points(m: &Mesh, count: u32, seed: u32, min_dist: f32) -> PointCloud {
    let mut tris: Vec<(Vec3, Vec3, Vec3, Vec3, f32)> = Vec::new();
    let mut total_area = 0.0f32;
    for f in &m.faces {
        let s = f.start as usize;
        let n = f.len as usize;
        if n < 3 { continue; }
        let p0 = m.pos[m.corner_vert[s] as usize];
        for k in 1..n - 1 {
            let p1 = m.pos[m.corner_vert[s + k] as usize];
            let p2 = m.pos[m.corner_vert[s + k + 1] as usize];
            let cr = (p1 - p0).cross(p2 - p0);
            let area = cr.length() * 0.5;
            if area > 1e-8 {
                total_area += area;
                tris.push((p0, p1, p2, cr.normalize(), total_area));
            }
        }
    }
    let mut pc = PointCloud { pos: Vec::new(), nrm: Vec::new(), rot: Vec::new(), scale: Vec::new() };
    if tris.is_empty() || total_area <= 0.0 { return pc; }
    let min_d2 = min_dist * min_dist;
    let attempts = (count * 4).min(100_000);
    for a in 0..attempts {
        if pc.pos.len() >= count as usize { break; }
        let pick = rng(seed, a * 3) * total_area;
        let ti = tris.partition_point(|t| t.4 < pick).min(tris.len() - 1);
        let (p0, p1, p2, nrm, _) = tris[ti];
        let mut r1 = rng(seed, a * 3 + 1);
        let mut r2 = rng(seed, a * 3 + 2);
        if r1 + r2 > 1.0 { r1 = 1.0 - r1; r2 = 1.0 - r2; }
        let p = p0 + (p1 - p0) * r1 + (p2 - p0) * r2;
        if min_d2 > 0.0 && pc.pos.iter().any(|&q| q.distance_squared(p) < min_d2) {
            continue;
        }
        let rot = Quat::from_rotation_arc(Vec3::Z, nrm);
        pc.pos.push(p);
        pc.nrm.push(nrm);
        pc.rot.push(rot);
        pc.scale.push(Vec3::ONE);
    }
    pc
}

/// Sweeps a circular profile along a `PathCurve` (`curve_to_mesh`). `miter_limit` (optional) turns on
/// Blender 5.3's miter scale: at bends the section is stretched along the bisector by the factor
/// `min(sqrt(2/(1+cos_turn)), limit)` (`curve_to_mesh_convert.cc`), which keeps the tube thickness visually
/// constant; without it, the behavior is the previous one (pure circular section).
#[allow(dead_code)]
fn curve_to_mesh(curve: &PathCurve, radius: f32, sides: u32, steps: u32, caps: bool, miter_limit: Option<f32>) -> Mesh {
    curve_to_mesh_opts(curve, radius, sides, steps, caps, miter_limit, [0.0, 1.0], &[])
}

/// Sweeps a circular profile along `curve` with optional arc-length `trim: [start, end]` (default `[0.0, 1.0]`)
/// and smooth variable width points `widths: [[t_0_to_1, radius_scale], ...]`.
/// When `trim == [0.0, 1.0]` and `widths.is_empty()`, produces identical geometry to `curve_to_mesh`.
pub fn curve_to_mesh_opts(
    curve: &PathCurve,
    radius: f32,
    sides: u32,
    steps: u32,
    caps: bool,
    miter_limit: Option<f32>,
    trim: [f32; 2],
    widths: &[[f32; 2]],
) -> Mesh {
    curve_to_mesh_impl(curve, radius, sides, steps, caps, miter_limit, trim, widths, false)
}

/// Fixed-topology `MeshData` builder for per-frame GPU vertex buffer updates on animated trimmed curves:
/// always emits the exact same vertex count and index buffer regardless of `trim` or `curve.cyclic`.
pub fn curve_to_meshdata_fixed(
    curve: &PathCurve,
    radius: f32,
    sides: u32,
    steps: u32,
    caps: bool,
    miter_limit: Option<f32>,
    trim: [f32; 2],
    widths: &[[f32; 2]],
) -> crate::geom::MeshData {
    use crate::geom::{MeshData, Vertex};
    let sides = sides.clamp(3, 64) as usize;
    let steps = steps.clamp(2, 256) as usize;
    let t0 = trim[0].clamp(0.0, 1.0);
    let t1 = trim[1].clamp(0.0, 1.0);
    let empty_trim = t1 <= t0 + 1e-6;
    let span = (t1 - t0).max(0.0);
    let du = span / steps as f32;
    let cols = sides + 1;
    let nv = (steps + 1) * cols + if caps { 2 * sides } else { 0 };
    let ni = steps * sides * 6 + if caps { 2 * (sides - 2) * 3 } else { 0 };
    let mut v = Vec::with_capacity(nv);
    let mut idx = Vec::with_capacity(ni);

    let p_collapse = if empty_trim { curve.sample_factor(t0).pos } else { Vec3::ZERO };
    let mut start_ring: Vec<Vec3> = Vec::with_capacity(sides);
    let mut end_ring: Vec<Vec3> = Vec::with_capacity(sides);
    let mut start_tan = Vec3::X;
    let mut end_tan = Vec3::X;

    for r in 0..=steps {
        let frac = r as f32 / steps as f32;
        let u = t0 + span * frac;
        if empty_trim {
            for k in 0..cols {
                let uu = k as f32 / sides as f32;
                let p = p_collapse.into();
                v.push(Vertex { pos: p, nrm: [0.0, 0.0, 1.0], uv: [uu, t0], gen: p, opos: p });
                if r == 0 && k < sides { start_ring.push(p_collapse); }
                if r == steps && k < sides { end_ring.push(p_collapse); }
            }
            continue;
        }
        let s = curve.sample_factor(u);
        let t = s.tangent.normalize_or_zero();
        let n = s.normal.normalize_or_zero();
        let b = t.cross(n).normalize_or_zero();
        if r == 0 { start_tan = t; }
        if r == steps { end_tan = t; }
        let w_scale = if widths.is_empty() { 1.0 } else { crate::tube::eval_widths(widths, u) };
        let rad = radius * s.radius * w_scale;
        let mut miter = (1.0f32, Vec3::ZERO);
        if let Some(limit) = miter_limit {
            let up_ = (u - du).max(t0);
            let un_ = (u + du).min(t1);
            let din = s.pos - curve.sample_factor(up_).pos;
            let dout = curve.sample_factor(un_).pos - s.pos;
            let (lin, lout) = (din.length(), dout.length());
            if lin > 1e-10 && lout > 1e-10 {
                let (din, dout) = (din / lin, dout / lout);
                let ct = din.dot(dout);
                if ct < 1.0 && ct > -1.0 {
                    let scale = (2.0 / (1.0 + ct)).sqrt().min(limit.max(1.0));
                    if scale > 1.0 {
                        miter = (scale, (dout - din).normalize_or_zero());
                    }
                }
            }
        }
        let (mscale, mbis) = miter;
        for k in 0..cols {
            let kk = k % sides;
            let a = std::f32::consts::TAU * (kk as f32 / sides as f32);
            let mut dir = n * a.cos() + b * a.sin();
            let nrm = dir.normalize_or_zero();
            if mscale > 1.0 {
                dir += (mscale - 1.0) * dir.dot(mbis) * mbis;
            }
            let pos = s.pos + dir * rad;
            if r == 0 && k < sides { start_ring.push(pos); }
            if r == steps && k < sides { end_ring.push(pos); }
            let p = pos.into();
            v.push(Vertex { pos: p, nrm: nrm.into(), uv: [k as f32 / sides as f32, u], gen: p, opos: p });
        }
    }

    for r in 0..steps {
        for k in 0..sides {
            let a = (r * cols + k) as u32;
            let b = (r * cols + k + 1) as u32;
            let c = ((r + 1) * cols + k + 1) as u32;
            let d = ((r + 1) * cols + k) as u32;
            idx.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    if caps {
        let s0 = v.len() as u32;
        let n0: [f32; 3] = (-start_tan).normalize_or_zero().into();
        for &pos in &start_ring {
            let p = pos.into();
            v.push(Vertex { pos: p, nrm: n0, uv: [0.0, t0], gen: p, opos: p });
        }
        for k in 1..sides - 1 {
            idx.extend_from_slice(&[s0, s0 + (k + 1) as u32, s0 + k as u32]);
        }
        let s1 = v.len() as u32;
        let n1: [f32; 3] = end_tan.normalize_or_zero().into();
        for &pos in &end_ring {
            let p = pos.into();
            v.push(Vertex { pos: p, nrm: n1, uv: [0.0, t1], gen: p, opos: p });
        }
        for k in 1..sides - 1 {
            idx.extend_from_slice(&[s1, s1 + k as u32, s1 + (k + 1) as u32]);
        }
    }

    MeshData { v, i: idx }
}

fn curve_to_mesh_impl(
    curve: &PathCurve,
    radius: f32,
    sides: u32,
    steps: u32,
    caps: bool,
    miter_limit: Option<f32>,
    trim: [f32; 2],
    widths: &[[f32; 2]],
    fixed_topo: bool,
) -> Mesh {
    let sides = sides.clamp(3, 64) as usize;
    let steps = steps.clamp(2, 256) as usize;
    let t0 = trim[0].clamp(0.0, 1.0);
    let t1 = trim[1].clamp(0.0, 1.0);
    let full_range = t0 == 0.0 && t1 == 1.0;
    let empty_trim = t1 <= t0 + 1e-6;
    if empty_trim && !fixed_topo {
        return Mesh::default();
    }
    let closed_loop = !fixed_topo && curve.cyclic && full_range;
    let mut out = Mesh::default();
    let rings = if closed_loop { steps } else { steps + 1 };
    let span = if full_range { 1.0 } else { (t1 - t0).max(0.0) };
    let du = span / steps as f32;
    let p_collapse = if empty_trim { curve.sample_factor(t0).pos } else { Vec3::ZERO };
    for r in 0..rings {
        let frac = r as f32 / steps as f32;
        let u = if full_range { frac } else { t0 + span * frac };
        if empty_trim {
            for _ in 0..sides {
                out.pos.push(p_collapse);
                out.gen.push(p_collapse);
            }
            continue;
        }
        let s = curve.sample_factor(u);
        let t = s.tangent.normalize_or_zero();
        let n = s.normal.normalize_or_zero();
        let b = t.cross(n).normalize_or_zero();
        let w_scale = if widths.is_empty() { 1.0 } else { crate::tube::eval_widths(widths, u) };
        let rad = radius * s.radius * w_scale;
        // miter scale: factor and bisector of this section, from the incoming and outgoing directions
        let mut miter = (1.0f32, Vec3::ZERO);
        if let Some(limit) = miter_limit {
            let (up_, un_) = if closed_loop {
                ((u - du + 1.0) % 1.0, (u + du) % 1.0)
            } else {
                ((u - du).max(t0), (u + du).min(t1))
            };
            let din = s.pos - curve.sample_factor(up_).pos;
            let dout = curve.sample_factor(un_).pos - s.pos;
            let (lin, lout) = (din.length(), dout.length());
            if lin > 1e-10 && lout > 1e-10 {
                let (din, dout) = (din / lin, dout / lout);
                let ct = din.dot(dout);
                if ct < 1.0 && ct > -1.0 {
                    let scale = (2.0 / (1.0 + ct)).sqrt().min(limit.max(1.0));
                    if scale > 1.0 {
                        miter = (scale, (dout - din).normalize_or_zero());
                    }
                }
            }
        }
        let (mscale, mbis) = miter;
        for k in 0..sides {
            let a = std::f32::consts::TAU * (k as f32 / sides as f32);
            let mut dir = n * a.cos() + b * a.sin();
            if mscale > 1.0 {
                dir += (mscale - 1.0) * dir.dot(mbis) * mbis;
            }
            let p = s.pos + dir * rad;
            out.pos.push(p);
            out.gen.push(p);
        }
    }
    for r in 0..steps {
        let r0 = r;
        let r1 = if closed_loop { (r + 1) % steps } else { r + 1 };
        let v0 = if full_range { r as f32 / steps as f32 } else { t0 + span * (r as f32 / steps as f32) };
        let v1 = if full_range { (r + 1) as f32 / steps as f32 } else { t0 + span * ((r + 1) as f32 / steps as f32) };
        for k in 0..sides {
            let kn = (k + 1) % sides;
            let u0 = k as f32 / sides as f32;
            let u1 = (k + 1) as f32 / sides as f32;
            let start = out.corner_vert.len() as u32;
            push_corner(&mut out, (r0 * sides + k) as u32, Vec2::new(u0, v0));
            push_corner(&mut out, (r0 * sides + kn) as u32, Vec2::new(u1, v0));
            push_corner(&mut out, (r1 * sides + kn) as u32, Vec2::new(u1, v1));
            push_corner(&mut out, (r1 * sides + k) as u32, Vec2::new(u0, v1));
            out.faces.push(Face { start, len: 4, mat: 0, smooth: true });
        }
    }
    if caps && !closed_loop {
        let s0 = out.corner_vert.len() as u32;
        for k in (0..sides).rev() { push_corner(&mut out, k as u32, Vec2::new(0.0, t0)); }
        out.faces.push(Face { start: s0, len: sides as u32, mat: 0, smooth: false });
        let s1 = out.corner_vert.len() as u32;
        let base = steps * sides;
        // the end cap sits at the far end of the length coordinate (UV v = 1), so a write-on mask
        // (`uv.y < reveal`) uncovers it last
        for k in 0..sides { push_corner(&mut out, (base + k) as u32, Vec2::new(0.0, t1)); }
        out.faces.push(Face { start: s1, len: sides as u32, mat: 0, smooth: false });
    }
    out.recompute_normals(None);
    out
}

/// Evaluates a Geometry Nodes graph over the input mesh `input`.
pub fn eval_graph(input: &Mesh, nodes: &BTreeMap<String, Value>, out_name: &str) -> anyhow::Result<Mesh> {
    let mut cache: HashMap<String, Geo> = HashMap::new();
    let mut attrs: HashMap<String, Vec<f32>> = HashMap::new();
    let mut visiting: HashSet<String> = HashSet::new();

    fn eval_node(
        name: &str,
        input: &Mesh,
        nodes: &BTreeMap<String, Value>,
        cache: &mut HashMap<String, Geo>,
        attrs: &mut HashMap<String, Vec<f32>>,
        visiting: &mut HashSet<String>,
    ) -> anyhow::Result<Geo> {
        if let Some(g) = cache.get(name) {
            return Ok(g.clone());
        }
        ensure!(visiting.insert(name.to_string()), "geonodes: cycle involving node \"{name}\"");
        let spec = nodes.get(name).ok_or_else(|| anyhow!("geonodes: node \"{name}\" not found"))?;
        let ty = spec.get("type").and_then(|x| x.as_str()).ok_or_else(|| anyhow!("geonodes: node \"{name}\" has no \"type\" field"))?;

        let get_mesh = |key: &str, cache: &mut HashMap<String, Geo>, attrs: &mut HashMap<String, Vec<f32>>, visiting: &mut HashSet<String>| -> anyhow::Result<Mesh> {
            let link = spec.get(key).and_then(|x| x.as_str()).ok_or_else(|| anyhow!("geonodes.{name}: missing input \"{key}\""))?;
            eval_node(link, input, nodes, cache, attrs, visiting)?.into_mesh()
        };

        let res = match ty {
            "input" => Geo::Mesh(input.clone()),
            "cube" => {
                let sz = v3_opt(spec, "size", [1.0, 1.0, 1.0]);
                Geo::Mesh(Mesh::from_meshdata(&crate::geom::make_box(sz.into())))
            }
            "grid" => Geo::Mesh(make_grid(f_opt(spec, "size_x", 4.0), f_opt(spec, "size_y", 4.0), u_opt(spec, "vertices_x", 16), u_opt(spec, "vertices_y", 16))),
            "cylinder" => Geo::Mesh(Mesh::from_meshdata(&crate::geom::make_cyl(
                f_opt(spec, "radius", 0.5),
                f_opt(spec, "radius_top", f_opt(spec, "radius", 0.5)),
                f_opt(spec, "depth", 1.0),
                u_opt(spec, "vertices", 16),
            ))),
            "uv_sphere" | "icosphere" => Geo::Mesh(Mesh::from_meshdata(&crate::geom::make_sphere(
                f_opt(spec, "radius", 0.5),
                u_opt(spec, "segments", 16),
            ))),
            "rock" => Geo::Mesh(Mesh::from_meshdata(&crate::geom::make_rock(
                f_opt(spec, "radius", 0.6),
                u_opt(spec, "seed", 0),
                u_opt(spec, "detail", 2),
                u_opt(spec, "fractures", 3),
            ))),
            "transform" => {
                let m = get_mesh("geometry", cache, attrs, visiting)?;
                let tr = v3_opt(spec, "translation", [0.0; 3]);
                let rt = v3_opt(spec, "rotation", [0.0; 3]);
                let sc = v3_opt(spec, "scale", [1.0; 3]);
                let xf = Mat4::from_scale_rotation_translation(sc, Quat::from_euler(EulerRot::ZYX, rt.z, rt.y, rt.x), tr);
                Geo::Mesh(transform_mesh(&m, xf))
            }
            "set_position" => {
                let mut m = get_mesh("geometry", cache, attrs, visiting)?;
                let off = v3_opt(spec, "offset", [0.0; 3]);
                let noise_amp = f_opt(spec, "noise_strength", 0.0);
                let noise_scale = f_opt(spec, "noise_scale", 1.0);
                let noise_detail = u_opt(spec, "noise_detail", 3);
                let noise_dir = v3_opt(spec, "noise_axis", [0.0, 0.0, 1.0]);
                for p in &mut m.pos {
                    *p += off;
                    if noise_amp.abs() > 1e-6 {
                        let n = (fbm3(*p * noise_scale, noise_detail) - 0.5) * 2.0 * noise_amp;
                        *p += noise_dir * n;
                    }
                }
                m.recompute_normals(None);
                Geo::Mesh(m)
            }
            "join" => {
                let arr = spec.get("geometries").and_then(|x| x.as_array()).ok_or_else(|| anyhow!("geonodes.{name}: missing \"geometries\" list"))?;
                let mut ms = Vec::new();
                for item in arr {
                    let link = item.as_str().ok_or_else(|| anyhow!("geonodes.{name}: a geometries item must be a node name"))?;
                    ms.push(eval_node(link, input, nodes, cache, attrs, visiting)?.into_mesh()?);
                }
                Geo::Mesh(join_meshes(&ms))
            }
            "subdivide" => {
                let mut m = get_mesh("geometry", cache, attrs, visiting)?;
                crate::subdiv::subdivide(&mut m, crate::subdiv::Opts {
                    levels: u_opt(spec, "levels", 1),
                    simple: b_opt(spec, "simple", false),
                    limit: true,
                    creases: true,
                    keep_corners: false,
                    uv_smooth: true,
                    quality: 3,
                })?;
                Geo::Mesh(m)
            }
            "extrude" => {
                let m = get_mesh("geometry", cache, attrs, visiting)?;
                Geo::Mesh(extrude_faces(&m, f_opt(spec, "offset", 0.2), f_opt(spec, "scale", 1.0)))
            }
            "inset" => {
                let m = get_mesh("geometry", cache, attrs, visiting)?;
                Geo::Mesh(inset_faces(&m, f_opt(spec, "thickness", 0.2), f_opt(spec, "depth", 0.0)))
            }
            "delete" => {
                let m = get_mesh("geometry", cache, attrs, visiting)?;
                let max_z = f_opt(spec, "above_z", f32::MAX);
                let min_z = f_opt(spec, "below_z", f32::MIN);
                let mut out = Mesh::default();
                let mut vmap: HashMap<u32, u32> = HashMap::new();
                for f in &m.faces {
                    let s = f.start as usize;
                    let n = f.len as usize;
                    let mut cz = 0.0;
                    for k in 0..n { cz += m.pos[m.corner_vert[s + k] as usize].z; }
                    cz /= n.max(1) as f32;
                    if cz > max_z || cz < min_z { continue; }
                    let start = out.corner_vert.len() as u32;
                    for k in 0..n {
                        let ov = m.corner_vert[s + k];
                        let nv = *vmap.entry(ov).or_insert_with(|| {
                            let id = out.pos.len() as u32;
                            out.pos.push(m.pos[ov as usize]);
                            out.gen.push(m.gen.get(ov as usize).copied().unwrap_or(m.pos[ov as usize]));
                            id
                        });
                        push_corner(&mut out, nv, m.corner_uv[s + k]);
                    }
                    out.faces.push(Face { start, len: f.len, mat: f.mat, smooth: f.smooth });
                }
                out.recompute_normals(None);
                Geo::Mesh(out)
            }
            "set_shade_smooth" => {
                let mut m = get_mesh("geometry", cache, attrs, visiting)?;
                let sm = b_opt(spec, "smooth", true);
                for f in &mut m.faces { f.smooth = sm; }
                m.recompute_normals(None);
                Geo::Mesh(m)
            }
            "boolean" => {
                let a = get_mesh("a", cache, attrs, visiting)?;
                let b = get_mesh("b", cache, attrs, visiting)?;
                Geo::Mesh(crate::mesh_ops::boolean(&a, &b, s_opt(spec, "op", "difference")))
            }
            "volume_remesh" => {
                let m = get_mesh("geometry", cache, attrs, visiting)?;
                Geo::Mesh(crate::mesh_ops::remesh_voxel(&m, f_opt(spec, "voxel_size", 0.12), b_opt(spec, "smooth", true)))
            }
            "store_named_attribute" => {
                let m = get_mesh("geometry", cache, attrs, visiting)?;
                let attr_name = s_opt(spec, "name", "attr").to_string();
                let scale = f_opt(spec, "noise_scale", 1.0);
                let vals: Vec<f32> = m.pos.iter().map(|&p| fbm3(p * scale, 2)).collect();
                attrs.insert(attr_name, vals);
                Geo::Mesh(m)
            }
            "distribute_points_on_faces" => {
                let m = get_mesh("mesh", cache, attrs, visiting)?;
                let count = u_opt(spec, "count", 32);
                let seed = u_opt(spec, "seed", 0);
                let min_dist = f_opt(spec, "min_dist", 0.0);
                Geo::Points(distribute_points(&m, count, seed, min_dist))
            }
            "instance_on_points" => {
                let pts_link = spec.get("points").and_then(|x| x.as_str()).ok_or_else(|| anyhow!("geonodes.{name}: missing \"points\""))?;
                let Geo::Points(pc) = eval_node(pts_link, input, nodes, cache, attrs, visiting)? else {
                    bail!("geonodes.{name}: input \"points\" must be a point cloud");
                };
                let inst = get_mesh("instance", cache, attrs, visiting)?;
                let base_sc = v3_opt(spec, "scale", [1.0; 3]);
                let sc_rand = f_opt(spec, "scale_rand", 0.0);
                let align = b_opt(spec, "align_normal", true);
                let seed = u_opt(spec, "seed", 1);
                let mut parts = Vec::with_capacity(pc.pos.len());
                for (i, &p) in pc.pos.iter().enumerate() {
                    let s_jit = 1.0 + (rng(seed, i as u32 * 2) - 0.5) * 2.0 * sc_rand;
                    let spin = Quat::from_rotation_z(rng(seed, i as u32 * 2 + 1) * std::f32::consts::TAU);
                    let rot = if align { pc.rot[i] * spin } else { spin };
                    let xf = Mat4::from_scale_rotation_translation(base_sc * pc.scale[i] * s_jit.max(0.1), rot, p);
                    parts.push(transform_mesh(&inst, xf));
                }
                Geo::Mesh(join_meshes(&parts))
            }
            "curve_line" => {
                let a = v3_opt(spec, "start", [0.0, 0.0, 0.0]);
                let b = v3_opt(spec, "end", [0.0, 0.0, 1.0]);
                Geo::Curve(PathCurve::from_input(&[CurvePtIn::Simple(a.into()), CurvePtIn::Simple(b.into())], false, 16)?)
            }
            "curve_circle" => {
                let r = f_opt(spec, "radius", 1.0);
                let n = u_opt(spec, "resolution", 16).clamp(4, 128);
                let pts: Vec<CurvePtIn> = (0..n).map(|i| {
                    let a = std::f32::consts::TAU * (i as f32 / n as f32);
                    CurvePtIn::Simple([r * a.cos(), r * a.sin(), 0.0])
                }).collect();
                Geo::Curve(PathCurve::from_input(&pts, true, 8)?)
            }
            "curve_spiral" => {
                let turns = f_opt(spec, "turns", 2.0);
                let r0 = f_opt(spec, "start_radius", 0.5);
                let r1 = f_opt(spec, "end_radius", 0.2);
                let h = f_opt(spec, "height", 1.5);
                let n = u_opt(spec, "resolution", 32).clamp(6, 256);
                let pts: Vec<CurvePtIn> = (0..=n).map(|i| {
                    let u = i as f32 / n as f32;
                    let a = std::f32::consts::TAU * turns * u;
                    let r = r0 + (r1 - r0) * u;
                    CurvePtIn::Simple([r * a.cos(), r * a.sin(), h * u])
                }).collect();
                Geo::Curve(PathCurve::from_input(&pts, false, 8)?)
            }
            "curve_to_mesh" => {
                let c_link = spec.get("curve").and_then(|x| x.as_str()).ok_or_else(|| anyhow!("geonodes.{name}: missing \"curve\""))?;
                let Geo::Curve(c) = eval_node(c_link, input, nodes, cache, attrs, visiting)? else {
                    bail!("geonodes.{name}: input \"curve\" must be a curve");
                };
                let trim = spec
                    .get("trim")
                    .and_then(|v| v.as_array())
                    .filter(|a| a.len() == 2)
                    .map(|a| [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(1.0) as f32])
                    .unwrap_or([0.0, 1.0]);
                let widths: Vec<[f32; 2]> = spec
                    .get("widths")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|p| {
                                p.as_array()
                                    .filter(|a| a.len() == 2)
                                    .map(|a| [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(1.0) as f32])
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                Geo::Mesh(curve_to_mesh_opts(
                    &c,
                    f_opt(spec, "radius", 0.08),
                    u_opt(spec, "sides", 12),
                    u_opt(spec, "steps", 32),
                    b_opt(spec, "caps", true),
                    spec.get("miter_scale").and_then(|x| x.as_f64()).map(|x| x as f32),
                    trim,
                    &widths,
                ))
            }
            "repeat" => {
                let base = get_mesh("geometry", cache, attrs, visiting)?;
                let iters = u_opt(spec, "iterations", 3).clamp(1, 64);
                let off = v3_opt(spec, "offset", [0.0, 0.0, 0.5]);
                let rot = v3_opt(spec, "rotation", [0.0; 3]);
                let sc = v3_opt(spec, "scale", [1.0; 3]);
                let step = Mat4::from_scale_rotation_translation(sc, Quat::from_euler(EulerRot::ZYX, rot.z, rot.y, rot.x), off);
                let mut acc = Vec::with_capacity(iters as usize);
                let mut cur_xf = Mat4::IDENTITY;
                for _ in 0..iters {
                    acc.push(transform_mesh(&base, cur_xf));
                    cur_xf = cur_xf * step;
                }
                Geo::Mesh(join_meshes(&acc))
            }
            "limb" => {
                let pts: Vec<[f32; 4]> = spec
                    .get("points")
                    .ok_or_else(|| anyhow!("geonodes.{name}: missing \"points\" (array of [x, y, z, r])"))
                    .and_then(|v| serde_json::from_value(v.clone()).map_err(|e| anyhow!("geonodes.{name}.points: {e}")))?;
                let k = f_opt(spec, "k", 0.08);
                let res = u_opt(spec, "res", 48);
                let smooth = spec.get("smooth").and_then(|v| v.as_bool()).unwrap_or(true);
                Geo::Mesh(crate::mesh_ops::make_limb_mesh(&pts, k, res, smooth))
            }
            "sdf_blend" => {
                let items: Vec<crate::scene::SdfItem> = spec
                    .get("items")
                    .ok_or_else(|| anyhow!("geonodes.{name}: missing \"items\""))
                    .and_then(|v| serde_json::from_value(v.clone()).map_err(|e| anyhow!("geonodes.{name}.items: {e}")))?;
                let k = f_opt(spec, "k", 0.08);
                let res = u_opt(spec, "res", 48);
                let max_tris = spec.get("max_tris").and_then(|v| v.as_u64()).map(|n| n as usize);
                let smooth = spec.get("smooth").and_then(|v| v.as_bool()).unwrap_or(true);
                Geo::Mesh(crate::mesh_ops::make_sdf_blend_mesh(&items, k, res, max_tris, smooth))
            }
            "voronoi_fracture" => {
                let m = get_mesh("geometry", cache, attrs, visiting)?;
                let pieces = crate::geonodes_extra::voronoi_fracture(
                    &m,
                    u_opt(spec, "cells", 8),
                    u_opt(spec, "seed", 0),
                    f_opt(spec, "gap", 0.0),
                    f_opt(spec, "explode", 0.0),
                    u_opt(spec, "inner_mat", 0),
                    rng,
                )?;
                Geo::Mesh(join_meshes(&pieces))
            }
            "relax_points" => {
                let pts_link = spec
                    .get("points")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| anyhow!("geonodes.{name}: missing \"points\""))?;
                let Geo::Points(mut pc) =
                    eval_node(pts_link, input, nodes, cache, attrs, visiting)?
                else {
                    bail!("geonodes.{name}: input \"points\" must be a point cloud");
                };
                let m = get_mesh("mesh", cache, attrs, visiting)?;
                let dense = distribute_points(
                    &m,
                    (pc.pos.len() as u32 * 40).clamp(400, 60_000),
                    u_opt(spec, "seed", 7),
                    0.0,
                );
                let samples: Vec<(Vec3, Vec3)> = dense
                    .pos
                    .iter()
                    .copied()
                    .zip(dense.nrm.iter().copied())
                    .collect();
                let (pos, nrm) = crate::geonodes_extra::lloyd_relax(
                    &pc.pos,
                    &samples,
                    u_opt(spec, "iterations", 4),
                );
                pc.rot = nrm
                    .iter()
                    .map(|n| Quat::from_rotation_arc(Vec3::Z, *n))
                    .collect();
                pc.pos = pos;
                pc.nrm = nrm;
                Geo::Points(pc)
            }
            "points_to_mesh" => {
                // small spheres at the points, to see (or print) a point cloud
                let pts_link = spec
                    .get("points")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| anyhow!("geonodes.{name}: missing \"points\""))?;
                let Geo::Points(pc) = eval_node(pts_link, input, nodes, cache, attrs, visiting)?
                else {
                    bail!("geonodes.{name}: input \"points\" must be a point cloud");
                };
                let ball = Mesh::from_meshdata(&crate::geom::make_sphere(
                    f_opt(spec, "radius", 0.03),
                    u_opt(spec, "segments", 8),
                ));
                Geo::Mesh(join_meshes(
                    &pc.pos
                        .iter()
                        .map(|p| transform_mesh(&ball, Mat4::from_translation(*p)))
                        .collect::<Vec<_>>(),
                ))
            }
            "curve_catenary" => {
                let a = v3_opt(spec, "start", [0.0, 0.0, 1.0]);
                let b = v3_opt(spec, "end", [2.0, 0.0, 1.0]);
                let len = match spec.get("length").and_then(|x| x.as_f64()) {
                    Some(l) => l as f32,
                    None => a.distance(b) * f_opt(spec, "slack", 1.1),
                };
                let pts = crate::geonodes_extra::catenary(a, b, len, u_opt(spec, "resolution", 32));
                let raw: Vec<CurvePtIn> =
                    pts.iter().map(|p| CurvePtIn::Simple((*p).into())).collect();
                Geo::Curve(PathCurve::from_input(&raw, false, 4)?)
            }
            "curve_fillet" | "curve_hobby" => {
                let arr = spec
                    .get("points")
                    .and_then(|x| x.as_array())
                    .ok_or_else(|| {
                        anyhow!("geonodes.{name}: missing \"points\": [[x, y, z], …]")
                    })?;
                let mut pts = Vec::with_capacity(arr.len());
                for p in arr {
                    let a = p
                        .as_array()
                        .filter(|a| a.len() == 3)
                        .ok_or_else(|| anyhow!("geonodes.{name}: a point is [x, y, z]"))?;
                    let c = |i: usize| {
                        a[i].as_f64().map(|x| x as f32).ok_or_else(|| {
                            anyhow!("geonodes.{name}: point coordinates must be numbers")
                        })
                    };
                    pts.push(Vec3::new(c(0)?, c(1)?, c(2)?));
                }
                let cyclic = b_opt(spec, "cyclic", false);
                let raw = if ty == "curve_fillet" {
                    crate::geonodes_extra::fillet(&pts, f_opt(spec, "radius", 0.2), cyclic)?
                } else {
                    crate::geonodes_extra::hobby(&pts, cyclic)?
                };
                Geo::Curve(PathCurve::from_input(
                    &raw,
                    cyclic,
                    u_opt(spec, "resolution", 16).clamp(2, 256),
                )?)
            }
            "dual_mesh" => {
                let mut m = get_mesh("geometry", cache, attrs, visiting)?;
                crate::modifiers::merge_by_distance(&mut m, 1e-5, None);
                Geo::Mesh(crate::geonodes_extra::dual_mesh(&m))
            }
            "wireframe" => {
                let mut m = get_mesh("geometry", cache, attrs, visiting)?;
                crate::modifiers::merge_by_distance(&mut m, 1e-5, None);
                Geo::Mesh(crate::geonodes_extra::wireframe(
                    &m,
                    f_opt(spec, "radius", 0.02),
                    u_opt(spec, "sides", 6),
                    b_opt(spec, "joints", true),
                ))
            }
            other => bail!("geonodes: unknown node type \"{other}\" in \"{name}\""),
        };
        visiting.remove(name);
        cache.insert(name.to_string(), res.clone());
        Ok(res)
    }

    eval_node(out_name, input, nodes, &mut cache, &mut attrs, &mut visiting)?.into_mesh()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geonodes_terrain_scatter_instances_and_spiral() {
        let nodes: BTreeMap<String, Value> = serde_json::from_str(r#"{
            "terrain_base": {"type": "grid", "size_x": 4.0, "size_y": 4.0, "vertices_x": 12, "vertices_y": 12},
            "terrain": {"type": "set_position", "geometry": "terrain_base", "noise_strength": 0.4, "noise_scale": 1.2},
            "pts": {"type": "distribute_points_on_faces", "mesh": "terrain", "count": 15, "seed": 3, "min_dist": 0.3},
            "rock": {"type": "uv_sphere", "radius": 0.12, "segments": 8},
            "rocks": {"type": "instance_on_points", "points": "pts", "instance": "rock", "scale_rand": 0.3},
            "spiral_c": {"type": "curve_spiral", "turns": 2.0, "height": 1.2, "resolution": 24},
            "spiral_m": {"type": "curve_to_mesh", "curve": "spiral_c", "radius": 0.06, "sides": 8, "steps": 24},
            "all": {"type": "join", "geometries": ["terrain", "rocks", "spiral_m"]}
        }"#).unwrap();
        let out = eval_graph(&Mesh::default(), &nodes, "all").unwrap();
        assert!(out.faces.len() > 300, "faces={}", out.faces.len());
        out.validate().unwrap();
    }

    #[test]
    fn geonodes_extrude_repeat_and_cycle_error() {
        let nodes: BTreeMap<String, Value> = serde_json::from_str(r#"{
            "c": {"type": "cube", "size": [0.4, 0.4, 0.2]},
            "e": {"type": "extrude", "geometry": "c", "offset": 0.15, "scale": 0.7},
            "r": {"type": "repeat", "geometry": "e", "iterations": 4, "offset": [0, 0, 0.35], "rotation": [0, 0, 0.4]}
        }"#).unwrap();
        let out = eval_graph(&Mesh::default(), &nodes, "r").unwrap();
        assert!(out.faces.len() >= 100);
        out.validate().unwrap();

        let cyc: BTreeMap<String, Value> = serde_json::from_str(r#"{
            "a": {"type": "transform", "geometry": "b"},
            "b": {"type": "transform", "geometry": "a"}
        }"#).unwrap();
        assert!(eval_graph(&Mesh::default(), &cyc, "a").is_err());
    }
}

#[test]
fn curve_to_mesh_miter_stretches_the_section_at_the_bend() {
    let c = PathCurve::from_input(
        &[
            CurvePtIn::Simple([0.0, 0.0, 0.0]),
            CurvePtIn::Simple([1.0, 0.0, 0.0]),
            CurvePtIn::Simple([1.0, 1.0, 0.0]),
        ],
        false,
        32,
    )
    .unwrap();
    let plain = curve_to_mesh(&c, 0.05, 8, 16, false, None);
    let miter = curve_to_mesh(&c, 0.05, 8, 16, false, Some(4.0));
    assert_eq!(plain.pos.len(), miter.pos.len());
    // measure the effective radius of the vertices at the bend (tight window: only the ring at the vertex)
    let bend = Vec3::new(1.0, 0.0, 0.0);
    let near = |mesh: &Mesh| -> f32 {
        mesh.pos.iter()
            .filter(|p| (Vec3::from(**p) - bend).length() < 0.08)
            .map(|p| (Vec3::from(*p) - bend).length())
            .fold(0.0f32, f32::max)
    };
    // at the bend, the section stretches along the bisector (factor √(2/(1+cos_turn)) > 1)
    let (mp, mm) = (near(&plain), near(&miter));
    assert!(mm > mp + 1e-3, "miter {mm} vs plain {mp}");
    assert!(mm > 0.05 * 1.02);
    // and at the straight tip (first ring) nothing changes
    assert_eq!(&plain.pos[..8], &miter.pos[..8]);
}

#[test]
fn curve_to_mesh_uv_v_runs_along_the_length_for_write_on() {
    let c = PathCurve::from_input(&[CurvePtIn::Simple([0.0, 0.0, 0.0]), CurvePtIn::Simple([2.0, 0.0, 0.0])], false, 8).unwrap();
    let m = curve_to_mesh(&c, 0.05, 6, 10, true, None);
    // every side corner's v grows with x (0 at the start, 1 at the end), and the end cap is at v = 1
    for (i, &v) in m.corner_vert.iter().enumerate() {
        let x = m.pos[v as usize].x;
        assert!((m.corner_uv[i].y - x / 2.0).abs() < 1e-4, "corner {i}: v {} at x {x}", m.corner_uv[i].y);
    }
}

#[test]
fn curve_to_mesh_trim_and_variable_widths_work_and_default_is_invariant() {
    let c = PathCurve::from_input(
        &[CurvePtIn::Simple([0.0, 0.0, 0.0]), CurvePtIn::Simple([4.0, 0.0, 0.0])],
        false,
        16,
    )
    .unwrap();
    let base = curve_to_mesh(&c, 0.1, 8, 16, true, None);
    let same = curve_to_mesh_opts(&c, 0.1, 8, 16, true, None, [0.0, 1.0], &[]);
    assert_eq!(base.pos, same.pos);
    assert_eq!(base.corner_vert, same.corner_vert);
    assert_eq!(base.corner_uv, same.corner_uv);

    // Trimmed middle half [0.25, 0.75] spans x in [1.0, 3.0]
    let mid = curve_to_mesh_opts(&c, 0.1, 8, 16, true, None, [0.25, 0.75], &[]);
    let xmin = mid.pos.iter().map(|p| p.x).fold(f32::MAX, f32::min);
    let xmax = mid.pos.iter().map(|p| p.x).fold(f32::MIN, f32::max);
    assert!((xmin - 1.0).abs() < 1e-3 && (xmax - 3.0).abs() < 1e-3, "x=[{xmin}, {xmax}]");
    assert!(curve_to_mesh_opts(&c, 0.1, 8, 16, true, None, [0.5, 0.5], &[]).faces.is_empty());

    // Variable widths: thin ends (0.2x), thick center (2.0x)
    let w = [[0.0, 0.2], [0.5, 2.0], [1.0, 0.2]];
    let var = curve_to_mesh_opts(&c, 0.1, 8, 16, false, None, [0.0, 1.0], &w);
    let rad_at = |x_target: f32| -> f32 {
        var.pos
            .iter()
            .filter(|p| (p.x - x_target).abs() < 0.05)
            .map(|p| p.y.hypot(p.z))
            .fold(0.0f32, f32::max)
    };
    assert!((rad_at(0.0) - 0.02).abs() < 1e-3, "start rad {}", rad_at(0.0));
    assert!((rad_at(2.0) - 0.20).abs() < 1e-3, "mid rad {}", rad_at(2.0));
    assert!((rad_at(4.0) - 0.02).abs() < 1e-3, "end rad {}", rad_at(4.0));

    // Fixed topology keeps identical vertex/index counts across trims (even on cyclic curves)
    let cyc = PathCurve::from_input(
        &[
            CurvePtIn::Simple([1.0, 0.0, 0.0]),
            CurvePtIn::Simple([0.0, 1.0, 0.0]),
            CurvePtIn::Simple([-1.0, 0.0, 0.0]),
            CurvePtIn::Simple([0.0, -1.0, 0.0]),
        ],
        true,
        12,
    )
    .unwrap();
    let f0 = curve_to_meshdata_fixed(&cyc, 0.05, 8, 20, true, None, [0.0, 0.0], &[]);
    let f1 = curve_to_meshdata_fixed(&cyc, 0.05, 8, 20, true, None, [0.0, 0.4], &[]);
    let f2 = curve_to_meshdata_fixed(&cyc, 0.05, 8, 20, true, None, [0.0, 1.0], &[]);
    assert_eq!(f0.v.len(), f1.v.len());
    assert_eq!(f1.v.len(), f2.v.len());
    assert_eq!(f0.i, f1.i);
    assert_eq!(f1.i, f2.i);
}
