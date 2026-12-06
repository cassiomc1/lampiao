//! UV Unwrap (item 1.12) e Bake em espaço UV (item 1.13):
//! - `uv_unwrap`: segmentação de ilhas por ângulo diedro + costuras (`seam`), projeção ortogonal
//!   no plano principal da ilha (preservando escala 3D) e empacotamento em prateleiras em `[0, 1]²`.
//! - `bake_cmd`: `lampiao bake <scene.json> --object <nome|idx> --pass <albedo|normal|ao|rough|emit> --size <N> --out <img.png>`
//!   rasteriza a malha avaliada do objeto no espaço UV com dilatação de margem para evitar costuras.

use crate::mesh::Mesh;
use anyhow::{anyhow, ensure};
use glam::{Vec2, Vec3};
use std::collections::{HashMap, VecDeque};

/// Desdobra UVs da malha (`Smart UV Project` por ângulo diedro + costuras) com empacotamento em `[0, 1]²`.
pub fn uv_unwrap(m: &mut Mesh, angle_rad: f32, margin: f32) {
    let nf = m.faces.len();
    if nf == 0 { return; }
    let margin = margin.clamp(0.0, 0.1);
    let cos_thr = angle_rad.cos();

    // normais e áreas das faces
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

    // adjacência de faces por aresta (respeitando costuras `seam`)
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

    // segmentação em ilhas (BFS)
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
        for (_, uv) in &mut uvs { *uv -= lo; }
        let sz = (hi - lo).max(Vec2::splat(1e-5));
        charts.push(Chart { faces, uvs, w: sz.x, h: sz.y });
    }

    // ordena ilhas por altura decrescente e empacota em prateleiras (shelf packing)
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
// 1.13 BAKE EM ESPAÇO UV (`lampiao bake`)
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

/// Assa um passe (`albedo`, `normal`, `ao`, `rough`, `emit`, `orm`) da malha de um objeto para uma textura UV PNG.
pub fn bake_mesh(
    md: &crate::geom::MeshData,
    occluders: &[(Vec3, Vec3, Vec3)],
    mat: &crate::scene::Material,
    pass: &str,
    size: u32,
) -> anyhow::Result<Vec<u8>> {
    ensure!(matches!(pass, "albedo" | "normal" | "ao" | "rough" | "emit" | "orm"), "bake: passe \"{pass}\" inválido (use albedo, normal, ao, rough, emit ou orm)");
    let n = size.clamp(16, 4096) as usize;
    let mut img = vec![0u8; n * n * 4];
    let mut mask = vec![false; n * n];

    let ntris = md.i.len() / 3;
    for ti in 0..ntris {
        let v0 = &md.v[md.i[ti * 3] as usize];
        let v1 = &md.v[md.i[ti * 3 + 1] as usize];
        let v2 = &md.v[md.i[ti * 3 + 2] as usize];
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
                let nrm = (Vec3::from(v0.nrm) * w0 + Vec3::from(v1.nrm) * w1 + Vec3::from(v2.nrm) * w2).normalize_or_zero();
                let rgb: [u8; 3] = match pass {
                    "albedo" => [srgb_u8(mat.base[0]), srgb_u8(mat.base[1]), srgb_u8(mat.base[2])],
                    "normal" => [
                        ((nrm.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
                        ((nrm.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
                        ((nrm.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
                    ],
                    "rough" => {
                        let r = (mat.rough.clamp(0.0, 1.0) * 255.0).round() as u8;
                        [r, r, r]
                    }
                    "emit" => [
                        srgb_u8(mat.emit[0] * mat.emit_k),
                        srgb_u8(mat.emit[1] * mat.emit_k),
                        srgb_u8(mat.emit[2] * mat.emit_k),
                    ],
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
                            let r = (mat.rough.clamp(0.0, 1.0) * 255.0).round() as u8;
                            let m = (mat.metal.clamp(0.0, 1.0) * 255.0).round() as u8;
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

    // dilatação de 4px nas bordas das ilhas UV para evitar costuras na filtragem bilinear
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

/// CLI `lampiao bake <scene.json> --object <nome|idx> --pass <albedo|normal|ao|rough|emit> --size <N> --out <img.png>`
pub fn run_bake(scene_path: &str, obj_ref: &str, pass: &str, size: u32, out_path: &str) -> anyhow::Result<()> {
    let txt = std::fs::read_to_string(scene_path)?;
    let sc: crate::scene::Scene = serde_json::from_str(&txt)?;
    let oi = sc
        .objects
        .iter()
        .position(|o| o.name == obj_ref)
        .or_else(|| obj_ref.parse::<usize>().ok().filter(|&i| i < sc.objects.len()))
        .ok_or_else(|| anyhow!("bake: objeto \"{obj_ref}\" não encontrado"))?;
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
    ensure!(!target_md.i.is_empty(), "bake: objeto \"{target_name}\" não tem malha visível");
    let mat_name = match &sc.objects[oi].kind {
        crate::scene::Kind::Mesh { mat, .. } => mat.as_deref(),
        _ => None,
    };
    let default_mat: crate::scene::Material = serde_json::from_str("{}")?;
    let mat = mat_name.and_then(|n| sc.materials.get(n)).unwrap_or(&default_mat);
    let rgba = bake_mesh(&target_md, &occluders, mat, pass, size)?;
    let im = image::RgbaImage::from_raw(size, size, rgba).ok_or_else(|| anyhow!("bake: buffer inválido"))?;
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
    fn uv_unwrap_empacota_caixa_em_0_1() {
        let mut m = Mesh::from_meshdata(&crate::geom::make_box([1.0, 2.0, 3.0]));
        for uv in &mut m.corner_uv { *uv = Vec2::ZERO; }
        uv_unwrap(&mut m, 66f32.to_radians(), 0.02);
        let mut lo = Vec2::splat(f32::MAX);
        let mut hi = Vec2::splat(f32::MIN);
        for &uv in &m.corner_uv {
            assert!(uv.x >= -1e-4 && uv.x <= 1.0001 && uv.y >= -1e-4 && uv.y <= 1.0001, "uv fora: {uv:?}");
            lo = lo.min(uv);
            hi = hi.max(uv);
        }
        assert!((hi.x - lo.x) > 0.3 && (hi.y - lo.y) > 0.3, "ilhas muito pequenas: {lo:?}..{hi:?}");
    }

    #[test]
    fn bake_normal_e_ao_preenchem_textura_uv() {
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
        assert!(filled > 500, "poucos texels preenchidos: {filled}");
        let bright_ao = ao.chunks_exact(4).filter(|p| p[3] == 255 && p[0] > 180).count();
        assert!(bright_ao > 400, "caixa isolada deveria ter AO alto: {bright_ao}");
    }
}
