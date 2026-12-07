//! Condicionamento de malhas de scan/GenAI (`lampiao condition`, inspirado em `hullyeah` e `bonedry`):
//! - Inércia poliédrica exata (Blow & Binstock / Mirtich signed tetrahedra)
//! - Decomposição em cascos convexos (estilo CoACD) para colisores compostos `rapier3d` / game engines
//! - Checagem de estabilidade ("Make-It-Stand": projeção do centro de massa no polígono de apoio)
//! - Geração automática de LODs via QEM decimate + exportação condicionada

use crate::geom::{self, MeshData};
use crate::mesh::Mesh;
use crate::mesh_ops;
use anyhow::Result;
use glam::{DVec3, Vec2, Vec3};
use serde_json::{json, Value};

/// Resultado da integração poliédrica exata (Blow & Binstock 2004).
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct PolyInertia {
    pub volume: f64,
    pub mass: f64,
    pub center_of_mass: [f64; 3],
    /// Tensor de inércia 3x3 simétrico em torno do centro de massa: [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]
    pub inertia: [f64; 6],
}

/// Calcula volume exato, centro de massa e tensor de inércia poliédrico 3×3 (Blow & Binstock).
pub fn polyhedral_inertia(pos: &[Vec3], tris: &[[u32; 3]], mass: f64) -> PolyInertia {
    let mut vol6 = 0.0f64;
    let mut cm_acc = DVec3::ZERO;
    let mut diag = DVec3::ZERO; // ∫ x², ∫ y², ∫ z²
    let mut off = DVec3::ZERO; // ∫ xy, ∫ xz, ∫ yz

    for &[i0, i1, i2] in tris {
        let a = pos[i0 as usize].as_dvec3();
        let b = pos[i1 as usize].as_dvec3();
        let c = pos[i2 as usize].as_dvec3();
        let det = a.dot(b.cross(c));
        vol6 += det;
        cm_acc += (a + b + c) * det;

        let f2 = |p: f64, q: f64, r: f64| p * p + q * q + r * r + p * q + p * r + q * r;
        let fxy = |p: DVec3, q: DVec3, r: DVec3, i: usize, j: usize| {
            let (pi, qi, ri) = (p[i], q[i], r[i]);
            let (pj, qj, rj) = (p[j], q[j], r[j]);
            2.0 * (pi * pj + qi * qj + ri * rj) + pi * qj + pi * rj + qi * pj + qi * rj + ri * pj + ri * qj
        };
        diag.x += det * f2(a.x, b.x, c.x);
        diag.y += det * f2(a.y, b.y, c.y);
        diag.z += det * f2(a.z, b.z, c.z);
        off.x += det * fxy(a, b, c, 0, 1);
        off.y += det * fxy(a, b, c, 0, 2);
        off.z += det * fxy(a, b, c, 1, 2);
    }

    let volume = vol6 / 6.0;
    if volume.abs() < 1e-12 {
        return PolyInertia {
            volume: 0.0,
            mass,
            center_of_mass: [0.0; 3],
            inertia: [0.0; 6],
        };
    }
    let cm = cm_acc / (4.0 * vol6);
    let rho = mass / volume;
    // Integrais de segundo momento em torno da origem: diag/60, off/120
    let cov_diag = diag * (rho / 60.0);
    let cov_off = off * (rho / 120.0);
    // Teorema dos eixos paralelos para o centro de massa
    let cxx = cov_diag.x - mass * cm.x * cm.x;
    let cyy = cov_diag.y - mass * cm.y * cm.y;
    let czz = cov_diag.z - mass * cm.z * cm.z;
    let cxy = cov_off.x - mass * cm.x * cm.y;
    let cxz = cov_off.y - mass * cm.x * cm.z;
    let cyz = cov_off.z - mass * cm.y * cm.z;

    PolyInertia {
        volume: volume.abs(),
        mass,
        center_of_mass: [cm.x, cm.y, cm.z],
        inertia: [
            (cyy + czz).abs(),
            (cxx + czz).abs(),
            (cxx + cyy).abs(),
            -cxy,
            -cxz,
            -cyz,
        ],
    }
}

// ------------------------------------------------------------------ Estabilidade (Make-It-Stand)

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct StabilityReport {
    pub stable: bool,
    pub support_z: f32,
    pub com: [f32; 3],
    pub margin_m: f32,
    pub support_hull_verts: usize,
}

fn cross2(o: Vec2, a: Vec2, b: Vec2) -> f32 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

fn convex_hull_2d(mut pts: Vec<Vec2>) -> Vec<Vec2> {
    if pts.len() <= 2 {
        return pts;
    }
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    pts.dedup_by(|a, b| (*a - *b).length_squared() < 1e-10);
    if pts.len() <= 2 {
        return pts;
    }
    let mut lower = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Verifica se a projeção XY do centro de massa cai dentro do polígono convexo de apoio da base.
pub fn check_stability(pos: &[Vec3], tris: &[[u32; 3]]) -> StabilityReport {
    if pos.is_empty() || tris.is_empty() {
        return StabilityReport { stable: false, support_z: 0.0, com: [0.0; 3], margin_m: -1.0, support_hull_verts: 0 };
    }
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for p in pos {
        min_z = min_z.min(p.z);
        max_z = max_z.max(p.z);
    }
    let tol = ((max_z - min_z) * 0.015).max(1e-3);
    let base_pts: Vec<Vec2> = pos
        .iter()
        .filter(|p| p.z <= min_z + tol)
        .map(|p| Vec2::new(p.x, p.y))
        .collect();
    let hull = convex_hull_2d(base_pts);

    let inertia = polyhedral_inertia(pos, tris, 1.0);
    let com = if inertia.volume > 1e-10 {
        Vec3::new(inertia.center_of_mass[0] as f32, inertia.center_of_mass[1] as f32, inertia.center_of_mass[2] as f32)
    } else {
        let sum: Vec3 = pos.iter().copied().sum();
        sum / pos.len() as f32
    };
    let com2 = Vec2::new(com.x, com.y);

    if hull.len() < 3 {
        return StabilityReport {
            stable: false,
            support_z: min_z,
            com: com.to_array(),
            margin_m: -1.0,
            support_hull_verts: hull.len(),
        };
    }

    // Distância assinada do COM ao polígono convexo CCW (positivo = dentro)
    let mut min_edge_dist = f32::INFINITY;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        let e = b - a;
        let len = e.length().max(1e-9);
        let signed = cross2(a, b, com2) / len;
        min_edge_dist = min_edge_dist.min(signed);
    }

    StabilityReport {
        stable: min_edge_dist >= -1e-4,
        support_z: min_z,
        com: com.to_array(),
        margin_m: min_edge_dist,
        support_hull_verts: hull.len(),
    }
}

// ------------------------------------------------------------------ Decomposição Convexa (estilo CoACD)

/// Um casco convexo simples (nuvem de pontos + triângulos) pronto para colisor ou exportação.
#[derive(Clone, Debug)]
pub struct ConvexHull {
    pub verts: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
}

/// Constrói um casco convexo 3D aproximado (18-DOP / extremas direcionais + fechamento incremental) em Rust puro.
pub fn convex_hull_3d(pts: &[Vec3]) -> ConvexHull {
    if pts.len() < 4 {
        return ConvexHull { verts: pts.to_vec(), tris: Vec::new() };
    }
    // Filtra pontos extremos em 42 direções uniformes + 6 eixos para garantir simplicidade e robustez
    let mut dirs = vec![
        Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z,
    ];
    for &sx in &[-1.0f32, 1.0] {
        for &sy in &[-1.0f32, 1.0] {
            for &sz in &[-1.0f32, 1.0] {
                dirs.push(Vec3::new(sx, sy, sz).normalize());
            }
        }
    }
    for &s1 in &[-1.0f32, 1.0] {
        for &s2 in &[-1.0f32, 1.0] {
            dirs.push(Vec3::new(s1, s2, 0.0).normalize());
            dirs.push(Vec3::new(s1, 0.0, s2).normalize());
            dirs.push(Vec3::new(0.0, s1, s2).normalize());
        }
    }
    let mut extreme: Vec<Vec3> = Vec::new();
    for d in &dirs {
        if let Some(&best) = pts.iter().max_by(|a, b| a.dot(*d).total_cmp(&b.dot(*d))) {
            if !extreme.iter().any(|e| (*e - best).length_squared() < 1e-8) {
                extreme.push(best);
            }
        }
    }
    if extreme.len() < 4 {
        // Fallback: caixa envolvente
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for p in pts {
            mn = mn.min(*p);
            mx = mx.max(*p);
        }
        let c = (mn + mx) * 0.5;
        let s = (mx - mn).max(Vec3::splat(1e-3));
        let md = geom::make_box(s.to_array());
        let verts = md.v.iter().map(|v| Vec3::from(v.pos) + c).collect();
        let tris = md.i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        return ConvexHull { verts, tris };
    }

    // Fechamento convexo incremental 3D sobre os vértices extremos
    let mut verts = vec![extreme[0]];
    let pick = |pred: &dyn Fn(Vec3) -> f32| -> Option<Vec3> {
        extreme.iter().copied().max_by(|a, b| pred(*a).total_cmp(&pred(*b)))
    };
    let v0 = verts[0];
    let v1 = pick(&|p| (p - v0).length_squared()).unwrap();
    verts.push(v1);
    let e01 = v1 - v0;
    let v2 = pick(&|p| e01.cross(p - v0).length_squared()).unwrap();
    verts.push(v2);
    let n0 = e01.cross(v2 - v0);
    let v3 = pick(&|p| (p - v0).dot(n0).abs()).unwrap();
    verts.push(v3);

    let mut faces: Vec<[u32; 3]> = if (v3 - v0).dot(n0) > 0.0 {
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
    } else {
        vec![[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]]
    };

    for &p in &extreme {
        if verts.iter().any(|v| (*v - p).length_squared() < 1e-8) {
            continue;
        }
        let mut visible = Vec::new();
        for (fi, &[a, b, c]) in faces.iter().enumerate() {
            let n = (verts[b as usize] - verts[a as usize]).cross(verts[c as usize] - verts[a as usize]);
            if (p - verts[a as usize]).dot(n) > 1e-6 {
                visible.push(fi);
            }
        }
        if visible.is_empty() {
            continue;
        }
        let mut edge_count: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::new();
        for &fi in &visible {
            let [a, b, c] = faces[fi];
            for (u, v) in [(a, b), (b, c), (c, a)] {
                *edge_count.entry((u, v)).or_insert(0) += 1;
            }
        }
        let mut horizon = Vec::new();
        for &(u, v) in edge_count.keys() {
            if !edge_count.contains_key(&(v, u)) {
                horizon.push((u, v));
            }
        }
        for &fi in visible.iter().rev() {
            faces.swap_remove(fi);
        }
        let pi = verts.len() as u32;
        verts.push(p);
        for (u, v) in horizon {
            faces.push([u, v, pi]);
        }
    }

    ConvexHull { verts, tris: faces }
}

/// Decomposição convexa recursiva estilo CoACD: divide a malha ao longo do eixo principal quando a concavidade
/// (razão volume do casco / volume real ou dispersão) excede o limiar, até `max_hulls` partes.
pub fn decompose_convex_hulls(pos: &[Vec3], tris: &[[u32; 3]], max_hulls: usize) -> Vec<ConvexHull> {
    if pos.is_empty() || tris.is_empty() {
        return Vec::new();
    }
    let max_hulls = max_hulls.clamp(1, 32);

    fn rec(pos: &[Vec3], tri_ids: &[usize], tris: &[[u32; 3]], budget: usize, out: &mut Vec<ConvexHull>) {
        if tri_ids.is_empty() {
            return;
        }
        let mut pts = Vec::with_capacity(tri_ids.len() * 3);
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for &ti in tri_ids {
            for &vi in &tris[ti] {
                let p = pos[vi as usize];
                pts.push(p);
                mn = mn.min(p);
                mx = mx.max(p);
            }
        }
        let hull = convex_hull_3d(&pts);
        if budget <= 1 || tri_ids.len() < 12 {
            if !hull.verts.is_empty() {
                out.push(hull);
            }
            return;
        }
        // Estima concavidade comparando distância máxima dos vértices internos ao casco
        let hull_vol = polyhedral_inertia(&hull.verts, &hull.tris, 1.0).volume;
        let sub_tris: Vec<[u32; 3]> = tri_ids.iter().map(|&ti| tris[ti]).collect();
        let mesh_vol = polyhedral_inertia(pos, &sub_tris, 1.0).volume;
        let ratio = if mesh_vol > 1e-9 { hull_vol / mesh_vol } else { 1.5 };
        if ratio < 1.12 {
            out.push(hull);
            return;
        }

        // Divide pelo maior eixo da AABB (plano mediano)
        let ext = mx - mn;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let split = 0.5 * (mn[axis] + mx[axis]);
        let mut left = Vec::new();
        let mut right = Vec::new();
        for &ti in tri_ids {
            let [a, b, c] = tris[ti];
            let cen = (pos[a as usize] + pos[b as usize] + pos[c as usize]) / 3.0;
            if cen[axis] <= split {
                left.push(ti);
            } else {
                right.push(ti);
            }
        }
        if left.is_empty() || right.is_empty() {
            out.push(hull);
            return;
        }
        let lb = budget / 2;
        let rb = budget - lb;
        rec(pos, &left, tris, lb.max(1), out);
        rec(pos, &right, tris, rb.max(1), out);
    }

    let all: Vec<usize> = (0..tris.len()).collect();
    let mut hulls = Vec::new();
    rec(pos, &all, tris, max_hulls, &mut hulls);
    hulls
}

/// Condiciona um `Mesh` (weld + auto-LODs via QEM + hulls + relatório de inércia/estabilidade).
pub fn condition_mesh(m: &Mesh, weld_dist: f32, lod_ratios: &[f32], max_hulls: usize) -> (Mesh, Vec<(f32, Mesh)>, Vec<ConvexHull>, Value) {
    let mut cleaned = m.clone();
    if weld_dist > 0.0 {
        let _ = crate::modifiers::apply(&mut cleaned, &[crate::modifiers::Modifier::Weld { distance: weld_dist }]);
    }
    let mut tris = Vec::new();
    for fi in 0..cleaned.faces.len() {
        let r = cleaned.face_corners(fi);
        for i in 1..r.len().saturating_sub(1) {
            tris.push([
                cleaned.corner_vert[r.start],
                cleaned.corner_vert[r.start + i],
                cleaned.corner_vert[r.start + i + 1],
            ]);
        }
    }
    let inertia = polyhedral_inertia(&cleaned.pos, &tris, 1.0);
    let stab = check_stability(&cleaned.pos, &tris);
    let self_int = count_self_intersections(&cleaned.pos, &tris);
    let wall = wall_thickness_stats(&cleaned.pos, &tris);
    let hulls = if max_hulls > 0 {
        decompose_convex_hulls(&cleaned.pos, &tris, max_hulls)
    } else {
        Vec::new()
    };
    let mut lods = Vec::new();
    for &r in lod_ratios {
        if r > 0.0 && r < 1.0 {
            lods.push((r, mesh_ops::decimate(&cleaned, r)));
        }
    }
    let report = json!({
        "verts": cleaned.pos.len(),
        "faces": cleaned.faces.len(),
        "tris": tris.len(),
        "volume_m3": inertia.volume,
        "center_of_mass": inertia.center_of_mass,
        "inertia_tensor": inertia.inertia,
        "stable": stab.stable,
        "stability_margin_m": stab.margin_m,
        "self_intersections": self_int,
        "wall_thickness": wall,
        "hulls": hulls.len(),
        "lods": lods.iter().map(|(r, lm)| json!({"ratio": r, "verts": lm.pos.len(), "faces": lm.faces.len()})).collect::<Vec<_>>(),
    });
    (cleaned, lods, hulls, report)
}

// ============================================================================
// ADVANCED OPERATORS (Hullyeah + Sculta + DSH):
// stabilize (Make-It-Stand), fair (volume-preserving Taubin), self_intersections,
// section_z (2D cross-section), wall_thickness_stats, parametric loft/sweep, and multi-core batch.
// ============================================================================

/// Active "Make-It-Stand" operator: applies base-anchored shear (`z = min_z`) to bring
/// the XY projection of the center of mass over the support polygon centroid.
pub fn stabilize_mesh(pos: &mut [Vec3], tris: &[[u32; 3]], strength: f32) -> StabilityReport {
    let rep0 = check_stability(pos, tris);
    if rep0.stable || pos.is_empty() || strength <= 0.0 {
        return rep0;
    }
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for p in pos.iter() {
        min_z = min_z.min(p.z);
        max_z = max_z.max(p.z);
    }
    let tol = ((max_z - min_z) * 0.015).max(1e-3);
    let base_pts: Vec<Vec2> = pos
        .iter()
        .filter(|p| p.z <= min_z + tol)
        .map(|p| Vec2::new(p.x, p.y))
        .collect();
    let hull = convex_hull_2d(base_pts);
    if hull.is_empty() {
        return rep0;
    }
    let centroid = hull.iter().copied().fold(Vec2::ZERO, |a, b| a + b) / hull.len() as f32;
    let com_h = (rep0.com[2] - min_z).max(1e-4);
    let shift = (centroid - Vec2::new(rep0.com[0], rep0.com[1])) * strength.clamp(0.0, 1.0);
    for p in pos.iter_mut() {
        let f = ((p.z - min_z) / com_h).max(0.0);
        p.x += shift.x * f;
        p.y += shift.y * f;
    }
    check_stability(pos, tris)
}

/// Volume-preserving Taubin fairing with optional base pinning (`z ≈ min_z`).
pub fn fair_mesh(pos: &mut [Vec3], tris: &[[u32; 3]], iters: usize, lambda: f32, pin_base: bool) {
    let n = pos.len();
    if n == 0 || iters == 0 {
        return;
    }
    let mut min_z = f32::INFINITY;
    for p in pos.iter() {
        min_z = min_z.min(p.z);
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &[a, b, c] in tris {
        let (a, b, c) = (a as usize, b as usize, c as usize);
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            if u < n && v < n {
                if !adj[u].contains(&v) { adj[u].push(v); }
                if !adj[v].contains(&u) { adj[v].push(u); }
            }
        }
    }
    let mu = -lambda * 1.04;
    let mut next = vec![Vec3::ZERO; n];
    for _ in 0..iters {
        for &w in &[lambda, mu] {
            for i in 0..n {
                if (pin_base && (pos[i].z - min_z).abs() < 1e-3) || adj[i].is_empty() {
                    next[i] = pos[i];
                    continue;
                }
                let avg = adj[i].iter().map(|&j| pos[j]).fold(Vec3::ZERO, |a, b| a + b) / adj[i].len() as f32;
                next[i] = pos[i] + (avg - pos[i]) * w;
            }
            pos.copy_from_slice(&next);
        }
    }
}

fn seg_tri_intersect(p0: Vec3, p1: Vec3, a: Vec3, b: Vec3, c: Vec3) -> bool {
    let d = p1 - p0;
    let e1 = b - a;
    let e2 = c - a;
    let h = d.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-8 {
        return false;
    }
    let inv = 1.0 / det;
    let s = p0 - a;
    let u = inv * s.dot(h);
    if !(1e-4..=1.0 - 1e-4).contains(&u) {
        return false;
    }
    let q = s.cross(e1);
    let v = inv * d.dot(q);
    if v < 1e-4 || u + v > 1.0 - 1e-4 {
        return false;
    }
    let t = inv * e2.dot(q);
    t > 1e-4 && t < 1.0 - 1e-4
}

/// Counts non-adjacent self-intersecting triangle pairs (with fast AABB pruning).
pub fn count_self_intersections(pos: &[Vec3], tris: &[[u32; 3]]) -> usize {
    let nt = tris.len().min(4096);
    let mut bmin = Vec::with_capacity(nt);
    let mut bmax = Vec::with_capacity(nt);
    for &[i0, i1, i2] in &tris[..nt] {
        let (a, b, c) = (pos[i0 as usize], pos[i1 as usize], pos[i2 as usize]);
        bmin.push(a.min(b).min(c));
        bmax.push(a.max(b).max(c));
    }
    let mut count = 0usize;
    for i in 0..nt {
        let ti = tris[i];
        let (a0, a1, a2) = (pos[ti[0] as usize], pos[ti[1] as usize], pos[ti[2] as usize]);
        for j in (i + 1)..nt {
            if bmax[i].x < bmin[j].x || bmin[i].x > bmax[j].x
                || bmax[i].y < bmin[j].y || bmin[i].y > bmax[j].y
                || bmax[i].z < bmin[j].z || bmin[i].z > bmax[j].z
            {
                continue;
            }
            let tj = tris[j];
            if ti.iter().any(|v| tj.contains(v)) {
                continue;
            }
            let (b0, b1, b2) = (pos[tj[0] as usize], pos[tj[1] as usize], pos[tj[2] as usize]);
            if seg_tri_intersect(a0, a1, b0, b1, b2)
                || seg_tri_intersect(a1, a2, b0, b1, b2)
                || seg_tri_intersect(a2, a0, b0, b1, b2)
                || seg_tri_intersect(b0, b1, a0, a1, a2)
                || seg_tri_intersect(b1, b2, a0, a1, a2)
                || seg_tri_intersect(b2, b0, a0, a1, a2)
            {
                count += 1;
            }
        }
    }
    count
}

/// 2D cross-section at height `z` (Sculta `section(part, z)` style): segment count and estimated area.
pub fn section_z(pos: &[Vec3], tris: &[[u32; 3]], z: f32) -> Value {
    let mut segs: Vec<(Vec2, Vec2)> = Vec::new();
    for &[i0, i1, i2] in tris {
        let pts = [pos[i0 as usize], pos[i1 as usize], pos[i2 as usize]];
        let mut hits = Vec::with_capacity(2);
        for e in 0..3 {
            let a = pts[e];
            let b = pts[(e + 1) % 3];
            let da = a.z - z;
            let db = b.z - z;
            if (da <= 0.0 && db > 0.0) || (da > 0.0 && db <= 0.0) {
                let t = da / (da - db);
                let p = a.lerp(b, t);
                hits.push(Vec2::new(p.x, p.y));
            }
        }
        if hits.len() == 2 && hits[0].distance(hits[1]) > 1e-6 {
            segs.push((hits[0], hits[1]));
        }
    }
    let mut area2 = 0.0f64;
    for &(a, b) in &segs {
        area2 += (a.x as f64) * (b.y as f64) - (b.x as f64) * (a.y as f64);
    }
    json!({
        "z": z,
        "segments": segs.len(),
        "area_m2": (area2.abs() * 0.5 * 1e6).round() / 1e6,
    })
}

/// Estimates wall thickness (`min`, `p01`, `med` in meters) by casting inward `-normal` rays from sampled faces.
pub fn wall_thickness_stats(pos: &[Vec3], tris: &[[u32; 3]]) -> Value {
    if tris.is_empty() {
        return json!({"samples": 0});
    }
    let step = (tris.len() / 64).max(1);
    let mut dists: Vec<f32> = Vec::new();
    for fi in (0..tris.len()).step_by(step) {
        let [i0, i1, i2] = tris[fi];
        let (a, b, c) = (pos[i0 as usize], pos[i1 as usize], pos[i2 as usize]);
        let n = (b - a).cross(c - a).normalize_or_zero();
        if n.length_squared() < 0.5 {
            continue;
        }
        let orig = (a + b + c) / 3.0 - n * 1e-4;
        let dir = -n;
        let mut best = f32::INFINITY;
        for (fj, &[j0, j1, j2]) in tris.iter().enumerate() {
            if fj == fi { continue; }
            let (p0, p1, p2) = (pos[j0 as usize], pos[j1 as usize], pos[j2 as usize]);
            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let h = dir.cross(e2);
            let det = e1.dot(h);
            if det.abs() < 1e-8 { continue; }
            let inv = 1.0 / det;
            let s = orig - p0;
            let u = inv * s.dot(h);
            if !(0.0..=1.0).contains(&u) { continue; }
            let q = s.cross(e1);
            let v = inv * dir.dot(q);
            if v < 0.0 || u + v > 1.0 { continue; }
            let t = inv * e2.dot(q);
            if t > 1e-4 && t < best { best = t; }
        }
        if best.is_finite() {
            dists.push(best);
        }
    }
    if dists.is_empty() {
        return json!({"samples": 0});
    }
    dists.sort_by(|a, b| a.total_cmp(b));
    let n = dists.len();
    let r = |x: f32| (x * 10000.0).round() / 10000.0;
    json!({
        "samples": n,
        "min_m": r(dists[0]),
        "p01_m": r(dists[(n / 100).min(n - 1)]),
        "med_m": r(dists[n / 2]),
    })
}

/// Parametric `loft` surface builder across 3D sections (DSH / Sculta style).
#[allow(dead_code)]
pub fn make_loft(sections: &[Vec<Vec3>], closed: bool) -> MeshData {
    let mut md = MeshData::default();
    if sections.len() < 2 { return md; }
    let m = sections[0].len();
    if m < 3 || sections.iter().any(|s| s.len() != m) { return md; }
    let ns = sections.len();
    for (si, sec) in sections.iter().enumerate() {
        let v_uv = si as f32 / (ns - 1) as f32;
        for (pi, &p) in sec.iter().enumerate() {
            let u_uv = pi as f32 / m as f32;
            md.v.push(geom::Vertex { pos: p.to_array(), nrm: [0.0, 0.0, 1.0], uv: [u_uv, v_uv], opos: p.to_array(), gen: [u_uv, v_uv, 0.0] });
        }
    }
    let pairs = if closed { ns } else { ns - 1 };
    for si in 0..pairs {
        let s0 = si * m;
        let s1 = ((si + 1) % ns) * m;
        for pi in 0..m {
            let p1 = (pi + 1) % m;
            let (a, b, c, d) = ((s0 + pi) as u32, (s0 + p1) as u32, (s1 + p1) as u32, (s1 + pi) as u32);
            md.i.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    let mut nrms = vec![Vec3::ZERO; md.v.len()];
    for tri in md.i.chunks_exact(3) {
        let (a, b, c) = (Vec3::from(md.v[tri[0] as usize].pos), Vec3::from(md.v[tri[1] as usize].pos), Vec3::from(md.v[tri[2] as usize].pos));
        let n = (b - a).cross(c - a);
        for &k in tri { nrms[k as usize] += n; }
    }
    for (v, n) in md.v.iter_mut().zip(nrms) {
        v.nrm = n.normalize_or_zero().to_array();
    }
    md
}

/// Parametric `sweep` surface builder (2D profile swept along a 3D rail).
#[allow(dead_code)]
pub fn make_sweep(profile: &[Vec2], rail: &[Vec3], closed: bool) -> MeshData {
    if profile.len() < 3 || rail.len() < 2 { return MeshData::default(); }
    let mut sections = Vec::with_capacity(rail.len());
    for i in 0..rail.len() {
        let tangent = if i == 0 {
            (rail[1] - rail[0]).normalize_or_zero()
        } else if i + 1 == rail.len() {
            (rail[i] - rail[i - 1]).normalize_or_zero()
        } else {
            (rail[i + 1] - rail[i - 1]).normalize_or_zero()
        };
        let up_ref = if tangent.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
        let right = tangent.cross(up_ref).normalize_or_zero();
        let up = right.cross(tangent).normalize_or_zero();
        sections.push(profile.iter().map(|p| rail[i] + right * p.x + up * p.y).collect());
    }
    make_loft(&sections, closed)
}

/// Multi-core batch execution (`lampiao batch --out-dir <dir> [--out-fmt glb] [--jobs N] [--quantize] <scenes...>`).
pub fn run_batch_cli(args: &[String]) -> Result<()> {
    let get = |k: &str| args.iter().position(|x| x == k).and_then(|i| args.get(i + 1).cloned());
    let out_dir = get("--out-dir").unwrap_or_else(|| "batch_out".into());
    let out_fmt = get("--out-fmt").unwrap_or_else(|| "glb".into());
    let jobs: usize = get("--jobs").and_then(|s| s.parse().ok()).unwrap_or(4).max(1);
    let quantize = args.iter().any(|x| x == "--quantize");
    let mut inputs: Vec<String> = Vec::new();
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" | "--out-fmt" | "--jobs" => i += 2,
            "--quantize" => i += 1,
            s if s.starts_with("--") => i += 1,
            s => { inputs.push(s.to_string()); i += 1; }
        }
    }
    anyhow::ensure!(!inputs.is_empty(), "batch: provide one or more scene.json files");
    std::fs::create_dir_all(&out_dir)?;

    let t0 = std::time::Instant::now();
    let chunk_size = inputs.len().div_ceil(jobs).max(1);
    let mut handles = Vec::new();
    for chunk in inputs.chunks(chunk_size) {
        let items = chunk.to_vec();
        let od = out_dir.clone();
        let fmt = out_fmt.clone();
        handles.push(std::thread::spawn(move || -> Vec<Value> {
            let mut res = Vec::new();
            for sp in items {
                let stem = std::path::Path::new(&sp).file_stem().and_then(|s| s.to_str()).unwrap_or("scene");
                let out_p = std::path::Path::new(&od).join(format!("{stem}.{fmt}"));
                let r = crate::inspect::eval_scene(&sp, None, None).and_then(|ctx| {
                    let (files, st) = crate::export::write_opts(&out_p.to_string_lossy(), &ctx.exp, quantize)?;
                    for (p, b) in files { std::fs::write(&p, &b)?; }
                    Ok(st)
                });
                match r {
                    Ok(st) => res.push(json!({"scene": sp, "out": out_p.display().to_string(), "ok": true, "tris": st.triangles})),
                    Err(e) => res.push(json!({"scene": sp, "ok": false, "error": format!("{e:#}")})),
                }
            }
            res
        }));
    }
    let mut all = Vec::new();
    for h in handles {
        if let Ok(v) = h.join() { all.extend(v); }
    }
    let ok_cnt = all.iter().filter(|v| v["ok"] == true).count();
    eprintln!("{}", json!({"ev": "batch_done", "total": all.len(), "ok": ok_cnt, "ms": t0.elapsed().as_millis() as u64, "results": all}));
    Ok(())
}

/// Executa `lampiao condition <scene.json> --out <out.glb|out.3mf|out.usdz|out.obj> [--weld 0.001] [--lods 0.5,0.25] [--hulls 8] [--quantize]`.
pub fn run_condition_cli(args: &[String]) -> Result<()> {
    anyhow::ensure!(
        args.len() >= 3,
        "uso: lampiao condition <scene.json> [--out <x.glb|x.3mf|x.usdz|x.obj>] [--weld 0.001] [--lods 0.5,0.25] [--hulls 8] [--quantize]"
    );
    let scene_path = &args[2];
    let get = |k: &str| args.iter().position(|x| x == k).and_then(|i| args.get(i + 1).cloned());
    let out_path = get("--out");
    let weld: f32 = get("--weld").and_then(|s| s.parse().ok()).unwrap_or(0.001);
    let max_hulls: usize = get("--hulls").and_then(|s| s.parse().ok()).unwrap_or(8);
    let lods: Vec<f32> = get("--lods")
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_default();
    let do_stabilize = args.iter().any(|x| x == "--stabilize");
    let fair_iters: usize = get("--fair").and_then(|s| s.parse().ok()).unwrap_or(0);
    let section_z_val: Option<f32> = get("--section").and_then(|s| s.parse().ok());

    let ctx = crate::inspect::eval_scene(scene_path, None, None)?;
    let mut reports = Vec::new();
    let mut cond_objs = Vec::new();
    let mut lod_sets: Vec<Vec<crate::export::ExpObj>> = (0..lods.len()).map(|_| Vec::new()).collect();
    for o in &ctx.exp.objs {
        let mut verts = Vec::new();
        let mut idx = Vec::new();
        let mat_ix = o.parts.first().map(|(_, m)| *m).unwrap_or(0);
        for xf in &o.xf {
            for (md, _) in &o.parts {
                let tw = md.transformed(xf);
                let base = verts.len() as u32;
                verts.extend_from_slice(&tw.v);
                idx.extend(tw.i.iter().map(|&k| base + k));
            }
        }
        if verts.is_empty() {
            continue;
        }
        let m = Mesh::from_meshdata(&MeshData { v: verts, i: idx });
        let (mut clean, lod_meshes, _hulls, mut rep) = condition_mesh(&m, weld, &lods, max_hulls);
        if fair_iters > 0 || do_stabilize || section_z_val.is_some() {
            let mut tris = Vec::new();
            for f in 0..clean.faces.len() {
                let r = clean.face_corners(f);
                for i in 1..r.len().saturating_sub(1) {
                    tris.push([clean.corner_vert[r.start], clean.corner_vert[r.start + i], clean.corner_vert[r.start + i + 1]]);
                }
            }
            if fair_iters > 0 {
                fair_mesh(&mut clean.pos, &tris, fair_iters, 0.33, true);
                rep["fair_iters"] = json!(fair_iters);
            }
            if do_stabilize {
                let st2 = stabilize_mesh(&mut clean.pos, &tris, 1.0);
                rep["stabilized"] = json!(st2.stable);
                rep["stability_margin_m"] = json!(st2.margin_m);
            }
            if let Some(zv) = section_z_val {
                rep["section"] = section_z(&clean.pos, &tris, zv);
            }
        }
        cond_objs.push(crate::export::ExpObj {
            name: o.name.clone(),
            parts: vec![(std::rc::Rc::new(clean.to_meshdata()), mat_ix)],
            xf: vec![glam::Mat4::IDENTITY],
        });
        for (li, (_r, lm)) in lod_meshes.into_iter().enumerate() {
            if li < lod_sets.len() {
                lod_sets[li].push(crate::export::ExpObj {
                    name: o.name.clone(),
                    parts: vec![(std::rc::Rc::new(lm.to_meshdata()), mat_ix)],
                    xf: vec![glam::Mat4::IDENTITY],
                });
            }
        }
        reports.push(json!({"name": o.name, "report": rep}));
    }
    if let Some(op) = out_path {
        let quantize = args.iter().any(|x| x == "--quantize");
        let cond_scene = crate::export::ExpScene {
            objs: cond_objs,
            mats: ctx.exp.mats.clone(),
            imgs: ctx.exp.imgs.clone(),
        };
        let (files, stats) = crate::export::write_opts(&op, &cond_scene, quantize)?;
        for (p, bytes) in files {
            if let Some(par) = std::path::Path::new(&p).parent() {
                if !par.as_os_str().is_empty() {
                    std::fs::create_dir_all(par)?;
                }
            }
            std::fs::write(&p, &bytes)?;
        }
        // Grava arquivos de LOD se --lods foi especificado
        let out_p = std::path::Path::new(&op);
        let stem = out_p.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
        let ext = out_p.extension().and_then(|s| s.to_str()).unwrap_or("glb");
        let dir = out_p.parent().unwrap_or(std::path::Path::new("."));
        for (li, objs) in lod_sets.into_iter().enumerate() {
            if objs.is_empty() { continue; }
            let lod_path = dir.join(format!("{stem}_lod{li}.{ext}"));
            let lod_sc = crate::export::ExpScene {
                objs,
                mats: ctx.exp.mats.clone(),
                imgs: ctx.exp.imgs.clone(),
            };
            if let Ok((lfiles, _)) = crate::export::write_opts(&lod_path.to_string_lossy(), &lod_sc, quantize) {
                for (p, bytes) in lfiles {
                    let _ = std::fs::write(&p, &bytes);
                }
            }
        }
        eprintln!("{}", json!({"ev": "conditioned", "out": op, "verts": stats.vertices, "tris": stats.triangles, "objects": reports}));
    } else {
        println!("{}", serde_json::to_string_pretty(&json!({"objects": reports}))?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polyhedral_inertia_matches_unit_cube() {
        let md = geom::make_box([1.0, 1.0, 1.0]);
        let pos: Vec<Vec3> = md.v.iter().map(|v| Vec3::from(v.pos)).collect();
        let tris: Vec<[u32; 3]> = md.i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        let pi = polyhedral_inertia(&pos, &tris, 6.0);
        assert!((pi.volume - 1.0).abs() < 1e-5, "vol={}", pi.volume);
        // Para cubo unitário de massa M=6: Ixx = Iyy = Izz = M*(1²+1²)/12 = 1.0
        for i in 0..3 {
            assert!((pi.inertia[i] - 1.0).abs() < 1e-4, "I[{i}]={}", pi.inertia[i]);
        }
        let st = check_stability(&pos, &tris);
        assert!(st.stable);
        assert!((st.margin_m - 0.5).abs() < 1e-3);
    }

    #[test]
    fn convex_hull_and_decomposition_produce_valid_hulls() {
        let md = geom::make_box([2.0, 1.0, 1.0]);
        let pos: Vec<Vec3> = md.v.iter().map(|v| Vec3::from(v.pos)).collect();
        let tris: Vec<[u32; 3]> = md.i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        let hulls = decompose_convex_hulls(&pos, &tris, 4);
        assert!(!hulls.is_empty());
        assert!(hulls[0].verts.len() >= 4);
        assert!(!hulls[0].tris.is_empty());
    }

    #[test]
    fn stabilize_fair_section_wall_self_int_and_loft_sweep() {
        let md = geom::make_box([0.4, 0.4, 2.0]);
        let mut pos: Vec<Vec3> = md.v.iter().map(|v| {
            let mut p = Vec3::from(v.pos);
            p.z += 1.0;
            p.x += p.z * 0.5;
            p
        }).collect();
        let tris: Vec<[u32; 3]> = md.i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        assert!(!check_stability(&pos, &tris).stable);
        let st2 = stabilize_mesh(&mut pos, &tris, 1.0);
        assert!(st2.stable, "stabilize_mesh should stabilize mesh: margin={}", st2.margin_m);

        let c = geom::make_box([1.0, 1.0, 1.0]);
        let cp: Vec<Vec3> = c.v.iter().map(|v| Vec3::from(v.pos)).collect();
        let ct: Vec<[u32; 3]> = c.i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        assert_eq!(count_self_intersections(&cp, &ct), 0);
        let sec = section_z(&cp, &ct, 0.0);
        assert!(sec["segments"].as_u64().unwrap() >= 4);
        assert!((sec["area_m2"].as_f64().unwrap() - 1.0).abs() < 0.05);
        let wt = wall_thickness_stats(&cp, &ct);
        assert!((wt["med_m"].as_f64().unwrap() - 1.0).abs() < 0.05);

        let mut fp = cp.clone();
        fair_mesh(&mut fp, &ct, 2, 0.25, true);
        assert_eq!(fp.len(), cp.len());

        let s0 = vec![Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, -1.0, 0.0), Vec3::new(1.0, 1.0, 0.0), Vec3::new(-1.0, 1.0, 0.0)];
        let s1 = vec![Vec3::new(-0.5, -0.5, 2.0), Vec3::new(0.5, -0.5, 2.0), Vec3::new(0.5, 0.5, 2.0), Vec3::new(-0.5, 0.5, 2.0)];
        let lofted = make_loft(&[s0, s1], false);
        assert_eq!(lofted.i.len(), 4 * 6);
        let prof = vec![Vec2::new(-0.2, -0.2), Vec2::new(0.2, -0.2), Vec2::new(0.2, 0.2), Vec2::new(-0.2, 0.2)];
        let rail = vec![Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.5, 0.0, 2.0)];
        let swept = make_sweep(&prof, &rail, false);
        assert_eq!(swept.i.len(), 2 * 4 * 6);
    }
}
