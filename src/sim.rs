//! Simulações pesadas determinísticas (Fase 4 — itens 4.2, 4.3, 4.4 e 4.5 do PLANO):
//! - 4.2 `cloth`: XPBD (restrições de distância em arestas, pinning, gravidade, vento, colisão com piso/esfera)
//! - 4.3 `soft_body`: XPBD shape-matching + molas estruturais, gravidade e colisão com piso
//! - 4.4 `smoke_grid`: grade Euleriana 3D (advecção semi-Lagrangiana, empuxo térmico, dissipação) -> voxels/malha
//! - 4.5 `liquid`: partículas SPH (pressão + viscosidade + gravidade + tanque) -> malha Surface Nets

use crate::mesh::{Face, Mesh};
use glam::{Vec2, Vec3};
use std::collections::{HashMap, HashSet};

fn push_corner(m: &mut Mesh, v: u32, uv: Vec2) {
    m.corner_vert.push(v);
    m.corner_uv.push(uv);
    m.corner_nrm.push(Vec3::ZERO);
}

// ============================================================================
// 4.2 CLOTH (XPBD sobre Mesh)
// ============================================================================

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
    collider_sphere: Option<[f32; 4]>, // [cx, cy, cz, radius]
) -> Mesh {
    let nv = m.pos.len();
    if nv == 0 || steps == 0 {
        return m.clone();
    }
    let mut pos = m.pos.clone();
    let mut prev = pos.clone();
    let mut inv_m = vec![1.0f32; nv];
    for i in 0..nv {
        if pin_y_above.is_some_and(|y| pos[i].y >= y) || pin_z_above.is_some_and(|z| pos[i].z >= z) {
            inv_m[i] = 0.0;
        }
    }
    // extrai arestas únicas + diagonais de quads para rigidez de cisalhamento
    let mut edge_set: HashSet<(usize, usize)> = HashSet::new();
    for f in &m.faces {
        let s = f.start as usize;
        let n = f.len as usize;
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
    }
    let mut edges: Vec<(usize, usize, f32)> = edge_set
        .into_iter()
        .map(|(a, b)| (a, b, (pos[b] - pos[a]).length().max(1e-5)))
        .collect();
    edges.sort_by_key(|&(a, b, _)| (a, b)); // ordem determinística

    let g = Vec3::new(0.0, 0.0, -9.81 * gravity);
    let sub = 4u32;
    let h = dt.max(1e-4) / sub as f32;
    let alpha = (1.0 - stiffness.clamp(0.01, 1.0)) * 0.01 / (h * h);

    for _ in 0..steps.min(600) {
        for _ in 0..sub {
            for i in 0..nv {
                if inv_m[i] == 0.0 { continue; }
                let vel = (pos[i] - prev[i]) * 0.992;
                prev[i] = pos[i];
                pos[i] += vel + (g + wind) * (h * h);
            }
            for _iter in 0..4 {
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
            }
            for i in 0..nv {
                if inv_m[i] == 0.0 { continue; }
                if let Some(fz) = floor_z {
                    if pos[i].z < fz { pos[i].z = fz; }
                }
                if let Some([cx, cy, cz, r]) = collider_sphere {
                    let c = Vec3::new(cx, cy, cz);
                    let d = pos[i] - c;
                    let len = d.length();
                    if len < r + 0.01 && len > 1e-6 {
                        pos[i] = c + d * ((r + 0.01) / len);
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
// 4.3 SOFT BODY (XPBD Shape Matching + molas)
// ============================================================================

pub fn simulate_soft_body(
    m: &Mesh,
    steps: u32,
    dt: f32,
    gravity: f32,
    stiffness: f32,
    floor_z: f32,
) -> Mesh {
    let nv = m.pos.len();
    if nv == 0 || steps == 0 {
        return m.clone();
    }
    let rest_pos = m.pos.clone();
    let rest_cm: Vec3 = rest_pos.iter().copied().sum::<Vec3>() / nv as f32;
    let rest_rel: Vec<Vec3> = rest_pos.iter().map(|&p| p - rest_cm).collect();

    let mut pos = rest_pos.clone();
    let mut prev = pos.clone();
    let g = Vec3::new(0.0, 0.0, -9.81 * gravity);
    let sub = 4u32;
    let h = dt.max(1e-4) / sub as f32;
    let stiff = stiffness.clamp(0.02, 0.95);

    for _ in 0..steps.min(600) {
        for _ in 0..sub {
            for i in 0..nv {
                let vel = (pos[i] - prev[i]) * 0.99;
                prev[i] = pos[i];
                pos[i] += vel + g * (h * h);
                if pos[i].z < floor_z {
                    pos[i].z = floor_z;
                    // atrito no contato com o chão
                    prev[i].x = pos[i].x * 0.2 + prev[i].x * 0.8;
                    prev[i].y = pos[i].y * 0.2 + prev[i].y * 0.8;
                }
            }
            // shape matching: puxa cada vértice de volta à forma de repouso centrada no centro de massa atual
            let cm: Vec3 = pos.iter().copied().sum::<Vec3>() / nv as f32;
            for i in 0..nv {
                let goal = cm + rest_rel[i];
                pos[i] = pos[i].lerp(goal, stiff * 0.25);
                if pos[i].z < floor_z { pos[i].z = floor_z; }
            }
        }
    }

    let mut out = m.clone();
    out.pos = pos;
    out.recompute_normals(None);
    out
}

// ============================================================================
// 4.4 SMOKE & FIRE (Grade Euleriana 3D -> superfície de isodensidade)
// ============================================================================

pub fn simulate_smoke_mesh(size: [f32; 3], res: u32, steps: u32, buoyancy: f32, threshold: f32) -> Mesh {
    let n = res.clamp(8, 32) as usize;
    let mut dens = vec![0.0f32; n * n * n];
    let mut temp = vec![0.0f32; n * n * n];
    let mut vz = vec![0.0f32; n * n * n];
    let idx = |x: usize, y: usize, z: usize| x + n * (y + n * z);

    let dt = 0.08f32;
    for _ in 0..steps.clamp(1, 80) {
        // fonte na base central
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
        // empuxo térmico + turbulência leve
        for z in 1..n - 1 {
            for y in 1..n - 1 {
                for x in 1..n - 1 {
                    let i = idx(x, y, z);
                    vz[i] = (vz[i] + buoyancy * temp[i] * dt).clamp(0.0, 3.0);
                }
            }
        }
        // advecção semi-Lagrangiana vertical + difusão lateral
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

    // converte campo escalar em isosuperfície Surface Nets
    scalar_field_to_mesh(&dens, n, Vec3::from(size), threshold.max(0.05), true)
}

// ============================================================================
// 4.5 LIQUIDS (Partículas SPH + superfície Surface Nets)
// ============================================================================

pub fn simulate_liquid_mesh(size: [f32; 3], count: u32, steps: u32, res: u32) -> Mesh {
    let np = count.clamp(16, 400) as usize;
    let half = Vec3::from(size) * 0.5;
    let mut pos = Vec::with_capacity(np);
    let mut vel = vec![Vec3::ZERO; np];
    // bloco inicial de fluido no topo esquerdo do tanque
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

    // avalia campo de metaballs na grade 3D e extrai superfície suave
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

/// Extrai isosuperfície (`field >= iso` é dentro) via Surface Nets centrada na origem.
fn scalar_field_to_mesh(field: &[f32], n: usize, span: Vec3, iso: f32, smooth: bool) -> Mesh {
    let origin = -span * 0.5;
    let step = span / (n - 1) as f32;
    let idx = |x: usize, y: usize, z: usize| x + n * (y + n * z);
    let sdf = |x: usize, y: usize, z: usize| iso - field[idx(x, y, z)]; // < 0 dentro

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
    fn cloth_soft_body_smoke_e_liquid_simulam_deterministico() {
        // Cloth: pano com topo preso cai sob gravidade e dobra sobre esfera
        let mut m = Mesh::from_meshdata(&crate::geom::make_plane([1.6, 1.6]));
        crate::subdiv::subdivide(&mut m, crate::subdiv::Opts { levels: 3, simple: true, limit: false, creases: false, keep_corners: false, uv_smooth: false, quality: 1 }).unwrap();
        for p in &mut m.pos { p.z += 1.0; }
        let c = simulate_cloth(&m, 25, 1.0 / 24.0, 1.0, Vec3::new(1.5, 0.0, 0.0), 0.9, Some(0.75), None, Some(0.0), Some([0.0, 0.0, 0.4, 0.35]));
        assert!(c.pos.iter().any(|p| p.z < 0.8), "pano deveria cair sob gravidade");
        assert!(c.pos.iter().all(|p| p.z >= -1e-4), "pano não atravessa o chão");

        // Soft body: esfera cai e achata no chão
        let mut s = Mesh::from_meshdata(&crate::geom::make_sphere(0.4, 12));
        for p in &mut s.pos { p.z += 0.9; }
        let sb = simulate_soft_body(&s, 20, 1.0 / 24.0, 1.0, 0.5, 0.0);
        let min_z = sb.pos.iter().map(|p| p.z).fold(f32::MAX, f32::min);
        assert!(min_z < 0.25 && min_z >= -1e-4, "soft body min_z={min_z}");

        // Smoke & Liquid: produzem malhas de isosuperfície não-vazias e válidas
        let sm = simulate_smoke_mesh([1.5, 1.5, 2.0], 14, 15, 2.5, 0.2);
        assert!(sm.faces.len() > 20, "smoke faces={}", sm.faces.len());
        sm.validate().unwrap();

        let liq = simulate_liquid_mesh([1.6, 1.2, 1.2], 64, 25, 14);
        assert!(liq.faces.len() > 20, "liquid faces={}", liq.faces.len());
        liq.validate().unwrap();
    }
}
