//! UV unwrap and UV-space bake:
//! - `uv_unwrap`: island segmentation by dihedral angle + seams (`seam`), orthographic projection
//!   onto the island's main plane (keeping 3D scale) and shelf packing into `[0, 1]²`.
//! - `bake_cmd`: `lampiao bake <scene.json> --object <name|idx> --pass <albedo|normal|ao|rough|emit> --size <N> --out <img.png>`
//!   rasterizes the object's evaluated mesh in UV space with margin dilation to avoid seams.

use crate::mesh::Mesh;
use anyhow::{anyhow, ensure};
use glam::{Vec2, Vec3};
use std::collections::{HashMap, VecDeque};

/// Unwraps the mesh UVs (`Smart UV Project` by dihedral angle + seams) packed into `[0, 1]²`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn uv_unwrap(m: &mut Mesh, angle_rad: f32, margin: f32) {
    uv_unwrap_opts(m, angle_rad, margin, false)
}

/// Least Squares Conformal Map of one chart (Lévy et al. 2002; author name, pt-ok): per-triangle conformality equations solved by
/// conjugate gradients on the normal equations, two farthest vertices pinned, then scaled so the chart keeps
/// its 3D area. Returns the UV of each listed corner, or `None` when the chart is degenerate.
fn lscm_chart(m: &Mesh, faces: &[usize]) -> Option<Vec<(usize, Vec2)>> {
    // chart vertices (shared by corners) and triangles (fan of each polygon)
    let mut local: HashMap<u32, usize> = HashMap::new();
    let mut verts: Vec<Vec3> = Vec::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    let mut corners: Vec<(usize, usize)> = Vec::new();
    for &fi in faces {
        let f = m.faces[fi];
        let ids: Vec<usize> = (0..f.len as usize)
            .map(|k| {
                let ci = f.start as usize + k;
                let v = m.corner_vert[ci];
                let id = *local.entry(v).or_insert_with(|| {
                    verts.push(m.pos[v as usize]);
                    verts.len() - 1
                });
                corners.push((ci, id));
                id
            })
            .collect();
        for k in 1..ids.len().saturating_sub(1) {
            tris.push([ids[0], ids[k], ids[k + 1]]);
        }
    }
    let n = verts.len();
    if n < 3 || tris.is_empty() {
        return None;
    }
    // pins: the two vertices farthest apart (approximate diameter from vertex 0)
    let far = |from: usize| (0..n).max_by(|&a, &b| verts[a].distance_squared(verts[from]).total_cmp(&verts[b].distance_squared(verts[from]))).unwrap();
    let p0 = far(0);
    let p1 = far(p0);
    if p0 == p1 {
        return None;
    }
    let pin = |i: usize| -> Option<(f64, f64)> {
        if i == p0 {
            Some((0.0, 0.0))
        } else if i == p1 {
            Some((verts[p0].distance(verts[p1]) as f64, 0.0))
        } else {
            None
        }
    };
    // unknown index of each free vertex: u at 2k, v at 2k+1
    let mut free = vec![usize::MAX; n];
    let mut nf = 0;
    for i in 0..n {
        if pin(i).is_none() {
            free[i] = nf;
            nf += 1;
        }
    }
    let dim = 2 * nf;
    // rows of A (sparse) and right-hand side b (pinned terms moved over)
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(tris.len() * 2);
    let mut rhs: Vec<f64> = Vec::with_capacity(tris.len() * 2);
    let mut area3 = 0.0f64;
    for t in &tris {
        let (a, b, c) = (verts[t[0]].as_dvec3(), verts[t[1]].as_dvec3(), verts[t[2]].as_dvec3());
        let e1 = b - a;
        let nrm = e1.cross(c - a);
        let ar = nrm.length() * 0.5;
        if ar < 1e-14 {
            continue;
        }
        area3 += ar;
        let x = e1.normalize();
        let y = nrm.normalize().cross(x);
        let q = [glam::DVec2::ZERO, glam::DVec2::new(e1.length(), 0.0), glam::DVec2::new((c - a).dot(x), (c - a).dot(y))];
        let s = 1.0 / (2.0 * ar).sqrt();
        // W_j = q_l − q_k for (j, k, l) cyclic
        let w: Vec<glam::DVec2> = (0..3).map(|j| (q[(j + 2) % 3] - q[(j + 1) % 3]) * s).collect();
        for part in 0..2 {
            let mut row = Vec::with_capacity(6);
            let mut r = 0.0;
            for j in 0..3 {
                let (wr, wi) = (w[j].x, w[j].y);
                // real: wr·u − wi·v ; imaginary: wi·u + wr·v
                let (cu, cv) = if part == 0 { (wr, -wi) } else { (wi, wr) };
                match pin(t[j]) {
                    Some((pu, pv)) => r -= cu * pu + cv * pv,
                    None => {
                        row.push((2 * free[t[j]], cu));
                        row.push((2 * free[t[j]] + 1, cv));
                    }
                }
            }
            rows.push(row);
            rhs.push(r);
        }
    }
    // conjugate gradients on AᵀA x = Aᵀb
    let atb = {
        let mut v = vec![0.0f64; dim];
        for (row, &r) in rows.iter().zip(&rhs) {
            for &(c, a) in row {
                v[c] += a * r;
            }
        }
        v
    };
    let mul = |x: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0f64; dim];
        for row in &rows {
            let d: f64 = row.iter().map(|&(c, a)| a * x[c]).sum();
            for &(c, a) in row {
                out[c] += a * d;
            }
        }
        out
    };
    let mut x = vec![0.0f64; dim];
    let mut r = atb.clone();
    let mut p = r.clone();
    let mut rr: f64 = r.iter().map(|v| v * v).sum();
    let tol = rr * 1e-20;
    for _ in 0..(dim * 4).clamp(200, 20_000) {
        if rr <= tol {
            break;
        }
        let ap = mul(&p);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap.abs() < 1e-300 {
            break;
        }
        let alpha = rr / pap;
        for i in 0..dim {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rr2: f64 = r.iter().map(|v| v * v).sum();
        let beta = rr2 / rr;
        rr = rr2;
        for i in 0..dim {
            p[i] = r[i] + beta * p[i];
        }
    }
    let mut uv: Vec<glam::DVec2> = (0..n)
        .map(|i| match pin(i) {
            Some((u, v)) => glam::DVec2::new(u, v),
            None => glam::DVec2::new(x[2 * free[i]], x[2 * free[i] + 1]),
        })
        .collect();
    // orientation: keep the chart un-mirrored (positive UV area), then match the 3D area
    let mut area2 = 0.0f64;
    for t in &tris {
        let (a, b, c) = (uv[t[0]], uv[t[1]], uv[t[2]]);
        area2 += 0.5 * ((b - a).perp_dot(c - a));
    }
    if area2 < 0.0 {
        uv.iter_mut().for_each(|p| p.x = -p.x);
    }
    let k = if area2.abs() > 1e-18 { (area3 / area2.abs()).sqrt() } else { 1.0 };
    if !uv.iter().all(|p| p.is_finite()) {
        return None;
    }
    Some(corners.into_iter().map(|(ci, id)| (ci, (uv[id] * k).as_vec2())).collect())
}

/// `uv_unwrap` with the chart flattening chosen: planar projection (default) or LSCM (`lscm`: angle-preserving,
/// for curved charts that a projection would squeeze).
pub fn uv_unwrap_opts(m: &mut Mesh, angle_rad: f32, margin: f32, lscm: bool) {
    let nf = m.faces.len();
    if nf == 0 { return; }
    let margin = margin.clamp(0.0, 0.1);
    let cos_thr = angle_rad.cos();

    // face normals and areas
    let mut f_nrm = vec![Vec3::Z; nf];
    let mut f_area = vec![0.0f32; nf];
    for (fi, f) in m.faces.iter().enumerate() {
        let s = f.start as usize;
        let n = f.len as usize;
        if n < 3 { continue; }
        let p0 = m.pos[m.corner_vert[s] as usize];
        let mut acc = Vec3::ZERO;
        for k in 1..n - 1 {
            let p1 = m.pos[m.corner_vert[s + k] as usize];
            let p2 = m.pos[m.corner_vert[s + k + 1] as usize];
            acc += (p1 - p0).cross(p2 - p0);
        }
        let len = acc.length();
        f_area[fi] = len * 0.5;
        if len > 1e-8 { f_nrm[fi] = acc / len; }
    }

    // face adjacency through edges (respecting `seam` seams)
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (fi, f) in m.faces.iter().enumerate() {
        let s = f.start as usize;
        let n = f.len as usize;
        for k in 0..n {
            let a = m.corner_vert[s + k];
            let b = m.corner_vert[s + (k + 1) % n];
            let ek = crate::mesh::ekey(a, b);
            edge_faces.entry(ek).or_default().push(fi);
        }
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nf];
    for (ek, fs) in &edge_faces {
        if m.edges.get(ek).is_some_and(|e| e.seam) { continue; }
        if fs.len() == 2 {
            let (a, b) = (fs[0], fs[1]);
            if f_nrm[a].dot(f_nrm[b]) >= cos_thr {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
    }

    // island segmentation (BFS)
    let mut visited = vec![false; nf];
    struct Chart {
        #[allow(dead_code)]
        faces: Vec<usize>,
        uvs: Vec<(usize, Vec2)>, // (corner_idx, uv local)
        w: f32,
        h: f32,
    }
    let mut charts: Vec<Chart> = Vec::new();
    for start in 0..nf {
        if visited[start] { continue; }
        let mut q = VecDeque::new();
        let mut faces = Vec::new();
        visited[start] = true;
        q.push_back(start);
        let mut avg_n = Vec3::ZERO;
        while let Some(u) = q.pop_front() {
            faces.push(u);
            avg_n += f_nrm[u] * f_area[u].max(1e-5);
            for &v in &adj[u] {
                if !visited[v] && f_nrm[v].dot(avg_n.normalize_or_zero()) >= cos_thr {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        let n = avg_n.normalize_or_zero();
        let n = if n.length_squared() < 1e-6 { Vec3::Z } else { n };
        let aux = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
        let u_ax = aux.cross(n).normalize();
        let v_ax = n.cross(u_ax).normalize();
        let mut uvs = Vec::new();
        let mut lo = Vec2::splat(f32::MAX);
        let mut hi = Vec2::splat(f32::MIN);
        for &fi in &faces {
            let f = m.faces[fi];
            for k in 0..f.len as usize {
                let ci = f.start as usize + k;
                let p = m.pos[m.corner_vert[ci] as usize];
                let uv = Vec2::new(p.dot(u_ax), p.dot(v_ax));
                lo = lo.min(uv);
                hi = hi.max(uv);
                uvs.push((ci, uv));
            }
        }
        if lscm {
            if let Some(l) = lscm_chart(m, &faces) {
                uvs = l;
                lo = uvs.iter().fold(Vec2::splat(f32::MAX), |a, (_, u)| a.min(*u));
                hi = uvs.iter().fold(Vec2::splat(f32::MIN), |a, (_, u)| a.max(*u));
            }
        }
        for (_, uv) in &mut uvs { *uv -= lo; }
        let sz = (hi - lo).max(Vec2::splat(1e-5));
        charts.push(Chart { faces, uvs, w: sz.x, h: sz.y });
    }

    // sort islands by decreasing height and pack them into shelves (shelf packing)
    charts.sort_by(|a, b| b.h.total_cmp(&a.h));
    let total_area: f32 = charts.iter().map(|c| c.w * c.h).sum::<f32>().max(1e-6);
    let target_w = (total_area.sqrt() * 1.15).max(charts.iter().map(|c| c.w).fold(0.0f32, f32::max));
    let pad = target_w * margin;
    let mut cx = pad;
    let mut cy = pad;
    let mut shelf_h = 0.0f32;
    let mut max_x = target_w;
    let mut placed: Vec<(Vec2, usize)> = Vec::with_capacity(charts.len());
    for (ci, ch) in charts.iter().enumerate() {
        if cx + ch.w + pad > target_w && cx > pad {
            cx = pad;
            cy += shelf_h + pad;
            shelf_h = 0.0;
        }
        placed.push((Vec2::new(cx, cy), ci));
        cx += ch.w + pad;
        max_x = max_x.max(cx);
        shelf_h = shelf_h.max(ch.h);
    }
    let max_y = (cy + shelf_h + pad).max(1e-5);
    let scale = 1.0 / max_x.max(max_y);
    for (ofs, ci) in placed {
        for &(corner_i, uv) in &charts[ci].uvs {
            m.corner_uv[corner_i] = (ofs + uv) * scale;
        }
    }
}

// ============================================================================
// UV-SPACE BAKE (`lampiao bake`)
// ============================================================================

fn ray_tri(ro: Vec3, rd: Vec3, a: Vec3, b: Vec3, c: Vec3, t_max: f32) -> bool {
    let e1 = b - a;
    let e2 = c - a;
    let h = rd.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-7 { return false; }
    let inv = 1.0 / det;
    let s = ro - a;
    let u = inv * s.dot(h);
    if !(0.0..=1.0).contains(&u) { return false; }
    let q = s.cross(e1);
    let v = inv * rd.dot(q);
    if v < 0.0 || u + v > 1.0 { return false; }
    let t = inv * e2.dot(q);
    t > 1e-4 && t < t_max
}

fn hash_f(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    (x & 0x00FF_FFFF) as f32 / 16_777_216.0
}

fn srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Bakes a pass (`albedo`, `normal`, `ao`, `rough`, `emit`, `orm`, `curv`, `cavity`, `edges`)
/// of an object's mesh into a UV PNG texture. Evaluates `mat.shader` / `mat.nodes` on CPU with
/// interpolated per-vertex geometric masks (`curv`, `cavity`, `edges`, `up`).
pub fn bake_mesh(
    md: &crate::geom::MeshData,
    occluders: &[(Vec3, Vec3, Vec3)],
    mat: &crate::scene::Material,
    pass: &str,
    size: u32,
) -> anyhow::Result<Vec<u8>> {
    ensure!(
        matches!(pass, "albedo" | "normal" | "ao" | "rough" | "emit" | "orm" | "curv" | "cavity" | "edges"),
        "bake: invalid pass \"{pass}\" (use albedo, normal, ao, rough, emit, orm, curv, cavity or edges)"
    );
    let n = size.clamp(16, 4096) as usize;
    let mut img = vec![0u8; n * n * 4];
    let mut mask = vec![false; n * n];

    // Precompute per-vertex geometric curvature / cavity / edges from welded polygon topology
    let poly = Mesh::from_meshdata(md);
    let (m_curv, m_cav, m_edge) = crate::mesh::compute_vertex_geometric_masks(&poly);
    let mut pos_to_mask: HashMap<[u32; 3], (f32, f32, f32)> = HashMap::with_capacity(poly.pos.len());
    for (vi, p) in poly.pos.iter().enumerate() {
        pos_to_mask.insert(
            [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()],
            (m_curv[vi], m_cav[vi], m_edge[vi]),
        );
    }
    let v_masks: Vec<(f32, f32, f32)> = md
        .v
        .iter()
        .map(|v| {
            let k = [v.pos[0].to_bits(), v.pos[1].to_bits(), v.pos[2].to_bits()];
            pos_to_mask.get(&k).copied().unwrap_or((0.0, 0.0, 0.0))
        })
        .collect();

    // Compile shader shorthand or reuse precompiled node graph for CPU per-pixel shading
    let compiled_graph = if let (Some(nodes), Some(out)) = (&mat.nodes, &mat.out) {
        Some((nodes.clone(), out.clone()))
    } else if let Some(src) = &mat.shader {
        Some(crate::presets::compile_shader_shorthand(src, mat)?)
    } else {
        None
    };

    let ntris = md.i.len() / 3;
    for ti in 0..ntris {
        let i0 = md.i[ti * 3] as usize;
        let i1 = md.i[ti * 3 + 1] as usize;
        let i2 = md.i[ti * 3 + 2] as usize;
        let v0 = &md.v[i0];
        let v1 = &md.v[i1];
        let v2 = &md.v[i2];
        let m0 = v_masks[i0];
        let m1 = v_masks[i1];
        let m2 = v_masks[i2];
        let u0 = Vec2::from(v0.uv) * n as f32;
        let u1 = Vec2::from(v1.uv) * n as f32;
        let u2 = Vec2::from(v2.uv) * n as f32;
        let min_x = u0.x.min(u1.x).min(u2.x).floor().max(0.0) as usize;
        let max_x = (u0.x.max(u1.x).max(u2.x).ceil() as usize).min(n - 1);
        let min_y = u0.y.min(u1.y).min(u2.y).floor().max(0.0) as usize;
        let max_y = (u0.y.max(u1.y).max(u2.y).ceil() as usize).min(n - 1);
        let area = (u1.x - u0.x) * (u2.y - u0.y) - (u2.x - u0.x) * (u1.y - u0.y);
        if area.abs() < 1e-6 { continue; }
        let inv_area = 1.0 / area;

        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let p = Vec2::new(px as f32 + 0.5, py as f32 + 0.5);
                let w0 = ((u1.x - p.x) * (u2.y - p.y) - (u2.x - p.x) * (u1.y - p.y)) * inv_area;
                let w1 = ((u2.x - p.x) * (u0.y - p.y) - (u0.x - p.x) * (u2.y - p.y)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 { continue; }
                let pos = Vec3::from(v0.pos) * w0 + Vec3::from(v1.pos) * w1 + Vec3::from(v2.pos) * w2;
                let opos = Vec3::from(v0.opos) * w0 + Vec3::from(v1.opos) * w1 + Vec3::from(v2.opos) * w2;
                let gen = Vec3::from(v0.gen) * w0 + Vec3::from(v1.gen) * w1 + Vec3::from(v2.gen) * w2;
                let uv = Vec2::from(v0.uv) * w0 + Vec2::from(v1.uv) * w1 + Vec2::from(v2.uv) * w2;
                let nrm = (Vec3::from(v0.nrm) * w0 + Vec3::from(v1.nrm) * w1 + Vec3::from(v2.nrm) * w2).normalize_or_zero();
                let curv = m0.0 * w0 + m1.0 * w1 + m2.0 * w2;
                let cavity = (m0.1 * w0 + m1.1 * w1 + m2.1 * w2).clamp(0.0, 1.0);
                let edges = (m0.2 * w0 + m1.2 * w1 + m2.2 * w2).clamp(0.0, 1.0);
                let up = nrm.z.clamp(0.0, 1.0);

                let eval_mat = || -> crate::nodes::CpuOut {
                    if let Some((ref nodes, ref out_map)) = compiled_graph {
                        let ctx = crate::nodes::EvalCtx {
                            pos,
                            obj: opos,
                            gen,
                            nrm,
                            uv,
                            curv,
                            cavity,
                            edges,
                            up,
                            time: 0.0,
                        };
                        crate::nodes::eval_graph_cpu(nodes, out_map, mat, &ctx)
                            .unwrap_or_else(|_| crate::nodes::CpuOut::from_material(mat))
                    } else {
                        crate::nodes::CpuOut::from_material(mat)
                    }
                };

                let rgb: [u8; 3] = match pass {
                    "albedo" => {
                        let c = eval_mat();
                        [srgb_u8(c.base[0]), srgb_u8(c.base[1]), srgb_u8(c.base[2])]
                    }
                    "normal" => [
                        ((nrm.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
                        ((nrm.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
                        ((nrm.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
                    ],
                    "curv" => {
                        // Signed curvature encoded around 0.5 (128 = flat, >128 = convex, <128 = concave)
                        let s = (0.5 + 0.5 * (curv * 0.25).clamp(-1.0, 1.0)).clamp(0.0, 1.0);
                        let v = (s * 255.0).round() as u8;
                        [v, v, v]
                    }
                    "cavity" => {
                        let v = (cavity * 255.0).round() as u8;
                        [v, v, v]
                    }
                    "edges" => {
                        let v = (edges * 255.0).round() as u8;
                        [v, v, v]
                    }
                    "rough" => {
                        let c = eval_mat();
                        let r = (c.rough.clamp(0.0, 1.0) * 255.0).round() as u8;
                        [r, r, r]
                    }
                    "emit" => {
                        let c = eval_mat();
                        [srgb_u8(c.emit[0]), srgb_u8(c.emit[1]), srgb_u8(c.emit[2])]
                    }
                    "ao" | "orm" => {
                        let aux = if nrm.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
                        let t = aux.cross(nrm).normalize();
                        let b = nrm.cross(t);
                        let seed = ((py * n + px) as u32).wrapping_mul(1664525).wrapping_add(1013904223);
                        let mut hits = 0u32;
                        let ns = 16u32;
                        let ro = pos + nrm * 1e-3;
                        for s in 0..ns {
                            let r1 = hash_f(seed ^ (s * 2 + 1));
                            let r2 = hash_f(seed ^ (s * 2 + 2));
                            let phi = std::f32::consts::TAU * r1;
                            let r = r2.sqrt();
                            let local = Vec3::new(r * phi.cos(), r * phi.sin(), (1.0 - r2).max(0.0).sqrt());
                            let rd = (t * local.x + b * local.y + nrm * local.z).normalize();
                            if occluders.iter().any(|&(a, b, c)| ray_tri(ro, rd, a, b, c, 1.5)) {
                                hits += 1;
                            }
                        }
                        let ao = 1.0 - hits as f32 / ns as f32;
                        let v = (ao.clamp(0.0, 1.0) * 255.0).round() as u8;
                        if pass == "orm" {
                            let c = eval_mat();
                            let r = (c.rough.clamp(0.0, 1.0) * 255.0).round() as u8;
                            let m = (c.metal.clamp(0.0, 1.0) * 255.0).round() as u8;
                            [v, r, m]
                        } else {
                            [v, v, v]
                        }
                    }
                    _ => [0, 0, 0],
                };
                let o = (py * n + px) * 4;
                img[o] = rgb[0];
                img[o + 1] = rgb[1];
                img[o + 2] = rgb[2];
                img[o + 3] = 255;
                mask[py * n + px] = true;
            }
        }
    }

    // 4px dilation at UV island borders to avoid seams under bilinear filtering
    for _ in 0..4 {
        let prev_img = img.clone();
        let prev_mask = mask.clone();
        for y in 0..n {
            for x in 0..n {
                if prev_mask[y * n + x] { continue; }
                let mut sum = [0u32; 3];
                let mut cnt = 0u32;
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < n && (ny as usize) < n {
                        let ni = ny as usize * n + nx as usize;
                        if prev_mask[ni] {
                            sum[0] += prev_img[ni * 4] as u32;
                            sum[1] += prev_img[ni * 4 + 1] as u32;
                            sum[2] += prev_img[ni * 4 + 2] as u32;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let o = (y * n + x) * 4;
                    img[o] = (sum[0] / cnt) as u8;
                    img[o + 1] = (sum[1] / cnt) as u8;
                    img[o + 2] = (sum[2] / cnt) as u8;
                    img[o + 3] = 255;
                    mask[y * n + x] = true;
                }
            }
        }
    }
    Ok(img)
}

/// CLI `lampiao bake <scene.json> --object <name|idx> --pass <albedo|normal|ao|rough|emit> --size <N> --out <img.png>`
pub fn run_bake(scene_path: &str, obj_ref: &str, pass: &str, size: u32, out_path: &str) -> anyhow::Result<()> {
    let sc = crate::scene::read(scene_path)?;
    let oi = sc
        .objects
        .iter()
        .position(|o| o.name == obj_ref)
        .or_else(|| obj_ref.parse::<usize>().ok().filter(|&i| i < sc.objects.len()))
        .ok_or_else(|| anyhow!("bake: object \"{obj_ref}\" not found"))?;
    let base_dir = std::path::Path::new(scene_path).parent().unwrap_or(std::path::Path::new("."));
    let mut w = crate::world::World::load_opts(sc.clone(), &[crate::scene::Frame { f: 1, ..Default::default() }], base_dir, true)?;
    w.frame(&crate::scene::Frame { f: 1, ..Default::default() }, false);
    let (exp, _) = w.export(0.0)?;
    let target_name = &sc.objects[oi].name;
    let mut target_md = crate::geom::MeshData::default();
    let mut occluders: Vec<(Vec3, Vec3, Vec3)> = Vec::new();
    for eo in &exp.objs {
        for xf in &eo.xf {
            for (md, _) in &eo.parts {
                let tw = md.transformed(xf);
                for t in tw.i.chunks_exact(3) {
                    occluders.push((
                        Vec3::from(tw.v[t[0] as usize].pos),
                        Vec3::from(tw.v[t[1] as usize].pos),
                        Vec3::from(tw.v[t[2] as usize].pos),
                    ));
                }
                if &eo.name == target_name {
                    target_md.append(&tw);
                }
            }
        }
    }
    ensure!(!target_md.i.is_empty(), "bake: object \"{target_name}\" has no visible mesh");
    let mat_name = match &sc.objects[oi].kind {
        crate::scene::Kind::Mesh { mat, .. } => mat.as_deref(),
        _ => None,
    };
    let default_mat: crate::scene::Material = serde_json::from_str("{}")?;
    let mat = mat_name.and_then(|n| sc.materials.get(n)).unwrap_or(&default_mat);
    let rgba = bake_mesh(&target_md, &occluders, mat, pass, size)?;
    let im = image::RgbaImage::from_raw(size, size, rgba).ok_or_else(|| anyhow!("bake: invalid buffer"))?;
    if let Some(p) = std::path::Path::new(out_path).parent() {
        if !p.as_os_str().is_empty() { std::fs::create_dir_all(p)?; }
    }
    im.save(out_path)?;
    eprintln!("{}", serde_json::json!({"ev": "baked", "object": target_name, "pass": pass, "size": size, "out": out_path}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uv_unwrap_packs_a_box_into_0_1() {
        let mut m = Mesh::from_meshdata(&crate::geom::make_box([1.0, 2.0, 3.0]));
        for uv in &mut m.corner_uv { *uv = Vec2::ZERO; }
        uv_unwrap(&mut m, 66f32.to_radians(), 0.02);
        let mut lo = Vec2::splat(f32::MAX);
        let mut hi = Vec2::splat(f32::MIN);
        for &uv in &m.corner_uv {
            assert!(uv.x >= -1e-4 && uv.x <= 1.0001 && uv.y >= -1e-4 && uv.y <= 1.0001, "uv outside: {uv:?}");
            lo = lo.min(uv);
            hi = hi.max(uv);
        }
        assert!((hi.x - lo.x) > 0.3 && (hi.y - lo.y) > 0.3, "islands too small: {lo:?}..{hi:?}");
    }

    /// Mean angle distortion σ_max/σ_min of the 3D→UV map over the triangles of the given faces.
    fn distortion(m: &Mesh, faces: &[usize]) -> f32 {
        let mut sum = 0.0;
        let mut n = 0.0;
        for &fi in faces {
            let f = m.faces[fi];
            let c: Vec<usize> = (0..f.len as usize).map(|k| f.start as usize + k).collect();
            for k in 1..c.len() - 1 {
                let (a, b, cc) = (c[0], c[k], c[k + 1]);
                let (p0, p1, p2) = (m.pos[m.corner_vert[a] as usize], m.pos[m.corner_vert[b] as usize], m.pos[m.corner_vert[cc] as usize]);
                let x = (p1 - p0).normalize();
                let y = (p1 - p0).cross(p2 - p0).normalize().cross(x);
                let (q1, q2) = (Vec2::new((p1 - p0).length(), 0.0), Vec2::new((p2 - p0).dot(x), (p2 - p0).dot(y)));
                let (u1, u2) = (m.corner_uv[b] - m.corner_uv[a], m.corner_uv[cc] - m.corner_uv[a]);
                let det = q1.x * q2.y - q2.x * q1.y;
                if det.abs() < 1e-12 {
                    continue;
                }
                // J = [u1 u2]·[q1 q2]⁻¹
                let inv = glam::Mat2::from_cols(q1, q2).inverse();
                let j = glam::Mat2::from_cols(u1, u2) * inv;
                let (a1, b1, c1, d1) = (j.x_axis.x, j.y_axis.x, j.x_axis.y, j.y_axis.y);
                let e = (a1 * a1 + b1 * b1 + c1 * c1 + d1 * d1) * 0.5;
                let g = ((e * e - (a1 * d1 - b1 * c1).powi(2)).max(0.0)).sqrt();
                let (s1, s2) = ((e + g).sqrt(), (e - g).max(1e-12).sqrt());
                sum += s1 / s2;
                n += 1.0;
            }
        }
        sum / n
    }

    #[test]
    fn lscm_flattens_a_dome_with_less_angle_distortion_than_projection() {
        // a dome: the sphere's faces above z = 0.1 (one chart at an 85° threshold)
        let full = Mesh::from_meshdata(&crate::geom::make_quad_sphere(1.0, 8));
        let mut dome = Mesh::default();
        dome.pos = full.pos.clone();
        dome.gen = full.gen.clone();
        for f in &full.faces {
            let c: Vec<usize> = (0..f.len as usize).map(|k| f.start as usize + k).collect();
            if c.iter().all(|&ci| full.pos[full.corner_vert[ci] as usize].z > 0.1) {
                let start = dome.corner_vert.len() as u32;
                for &ci in &c {
                    dome.corner_vert.push(full.corner_vert[ci]);
                    dome.corner_uv.push(Vec2::ZERO);
                    dome.corner_nrm.push(Vec3::Z);
                }
                dome.faces.push(crate::mesh::Face { start, len: f.len, mat: 0, smooth: true });
            }
        }
        let all: Vec<usize> = (0..dome.faces.len()).collect();
        let mut planar = dome.clone();
        uv_unwrap_opts(&mut planar, 85f32.to_radians(), 0.0, false);
        let mut conf = dome.clone();
        uv_unwrap_opts(&mut conf, 85f32.to_radians(), 0.0, true);
        let (dp, dl) = (distortion(&planar, &all), distortion(&conf, &all));
        eprintln!("distortion planar {dp} lscm {dl}");
        // piecewise-linear on a coarse dome cannot be exactly conformal; it must still beat the projection clearly
        assert!(dl < 1.1, "LSCM is nearly conformal: {dl}");
        assert!(dl < dp - 0.1, "LSCM {dl} vs planar {dp}");
        assert!(conf.corner_uv.iter().all(|u| u.x >= -1e-4 && u.x <= 1.0001 && u.y >= -1e-4 && u.y <= 1.0001));
    }

    #[test]
    fn bake_normal_and_ao_fill_the_uv_texture() {
        let mut m = Mesh::from_meshdata(&crate::geom::make_box([1.0, 1.0, 1.0]));
        uv_unwrap(&mut m, 66f32.to_radians(), 0.02);
        let md = m.to_meshdata();
        let occ: Vec<_> = md.i.chunks_exact(3).map(|t| (
            Vec3::from(md.v[t[0] as usize].pos),
            Vec3::from(md.v[t[1] as usize].pos),
            Vec3::from(md.v[t[2] as usize].pos),
        )).collect();
        let mat: crate::scene::Material = serde_json::from_str(r#"{"base": [0.8, 0.2, 0.1]}"#).unwrap();
        let nrm = bake_mesh(&md, &occ, &mat, "normal", 64).unwrap();
        let ao = bake_mesh(&md, &occ, &mat, "ao", 64).unwrap();
        let filled = nrm.chunks_exact(4).filter(|p| p[3] == 255).count();
        assert!(filled > 500, "too few texels filled: {filled}");
        let bright_ao = ao.chunks_exact(4).filter(|p| p[3] == 255 && p[0] > 180).count();
        assert!(bright_ao > 400, "an isolated box should have high AO: {bright_ao}");
    }

    #[test]
    fn bake_curv_cavity_and_shader_masks_produce_expected_output() {
        // Convex cube: curv pass > 128, cavity pass == 0
        let mut cube = Mesh::from_meshdata(&crate::geom::make_box([1.0, 1.0, 1.0]));
        uv_unwrap(&mut cube, 66f32.to_radians(), 0.02);
        let cube_md = cube.to_meshdata();
        let mat_plain: crate::scene::Material = serde_json::from_str(r#"{"base": [0.5, 0.5, 0.5]}"#).unwrap();
        let curv_img = bake_mesh(&cube_md, &[], &mat_plain, "curv", 32).unwrap();
        let cav_img = bake_mesh(&cube_md, &[], &mat_plain, "cavity", 32).unwrap();
        let filled_curv: Vec<u8> = curv_img.chunks_exact(4).filter(|p| p[3] == 255).map(|p| p[0]).collect();
        assert!(!filled_curv.is_empty());
        assert!(filled_curv.iter().all(|&v| v > 140), "convex cube curv pixels should be > 140");
        let filled_cav: Vec<u8> = cav_img.chunks_exact(4).filter(|p| p[3] == 255).map(|p| p[0]).collect();
        assert!(filled_cav.iter().all(|&v| v == 0), "convex cube cavity pixels should be 0");

        // Concave L-bracket (2 segments per arm so outer region is flat and inner corner is a crease)
        let mut lmesh = Mesh {
            pos: vec![
                Vec3::new(0.0, 0.0, 0.0), // 0: crease
                Vec3::new(1.0, 0.0, 0.0), // 1
                Vec3::new(2.0, 0.0, 0.0), // 2: flat outer
                Vec3::new(2.0, 1.0, 0.0), // 3: flat outer
                Vec3::new(1.0, 1.0, 0.0), // 4
                Vec3::new(0.0, 1.0, 0.0), // 5: crease
                Vec3::new(0.0, 1.0, 1.0), // 6
                Vec3::new(0.0, 0.0, 1.0), // 7
                Vec3::new(0.0, 1.0, 2.0), // 8: flat outer
                Vec3::new(0.0, 0.0, 2.0), // 9: flat outer
            ],
            gen: vec![Vec3::ZERO; 10],
            ..Default::default()
        };
        lmesh.add_face(&[0, 1, 4, 5], &[Vec2::ZERO; 4], &[Vec3::Z; 4], 0, false);
        lmesh.add_face(&[1, 2, 3, 4], &[Vec2::ZERO; 4], &[Vec3::Z; 4], 0, false);
        lmesh.add_face(&[0, 5, 6, 7], &[Vec2::ZERO; 4], &[Vec3::X; 4], 0, false);
        lmesh.add_face(&[7, 6, 8, 9], &[Vec2::ZERO; 4], &[Vec3::X; 4], 0, false);
        uv_unwrap(&mut lmesh, 45f32.to_radians(), 0.04);
        let l_md = lmesh.to_meshdata();
        let l_cav = bake_mesh(&l_md, &[], &mat_plain, "cavity", 32).unwrap();
        let max_cav = l_cav.chunks_exact(4).filter(|p| p[3] == 255).map(|p| p[0]).max().unwrap_or(0);
        assert!(max_cav > 100, "L-bracket cavity pass should have bright crease texels, max={max_cav}");

        // Shader expression using cavity and up baked into albedo & rough
        let mat_shader: crate::scene::Material = serde_json::from_str(
            r#"{"base": [0.2, 0.2, 0.2], "rough": 0.5, "shader": "base = mix(rgb(0.1, 0.1, 0.1), rgb(0.9, 0.9, 0.9), up); rough = clamp(0.1 + cavity * 0.8, 0.0, 1.0)"}"#,
        )
        .unwrap();
        let alb = bake_mesh(&l_md, &[], &mat_shader, "albedo", 32).unwrap();
        let rgh = bake_mesh(&l_md, &[], &mat_shader, "rough", 32).unwrap();
        let alb_vals: Vec<u8> = alb.chunks_exact(4).filter(|p| p[3] == 255).map(|p| p[0]).collect();
        let min_a = *alb_vals.iter().min().unwrap();
        let max_a = *alb_vals.iter().max().unwrap();
        assert!(max_a - min_a > 100, "up-masked albedo should contrast horizontal vs vertical faces: {min_a}..{max_a}");
        let rgh_vals: Vec<u8> = rgh.chunks_exact(4).filter(|p| p[3] == 255).map(|p| p[0]).collect();
        let min_r = *rgh_vals.iter().min().unwrap();
        let max_r = *rgh_vals.iter().max().unwrap();
        assert!(max_r - min_r > 80, "cavity-masked rough should vary from crease to flat: {min_r}..{max_r}");
    }
}
