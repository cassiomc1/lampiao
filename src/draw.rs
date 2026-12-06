//! Desenho técnico SVG cotado em 4 vistas (`lampiao draw`, inspirado em `forma draw`) e traçador 2D puro-Rust
//! PNG -> curvas Bézier (`lampiao trace`, inspirado em `clipen trace`).

use crate::inspect::{eval_scene, obj_world_aabb, select_exp_objects, Aabb};
use anyhow::{bail, Context, Result};
use glam::Vec3;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fmt::Write as _;

/// Extrai arestas de silhueta/quina de uma malha em world-space para projeção ortográfica limpa.
fn extract_feature_edges(pos: &[Vec3], tris: &[[u32; 3]], angle_deg: f32) -> Vec<(Vec3, Vec3)> {
    let cos_thr = angle_deg.to_radians().cos();
    let mut fnorms = Vec::with_capacity(tris.len());
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        let n = (pos[b as usize] - pos[a as usize])
            .cross(pos[c as usize] - pos[a as usize])
            .normalize_or_zero();
        fnorms.push(n);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let k = if u < v { (u, v) } else { (v, u) };
            edge_faces.entry(k).or_default().push(ti);
        }
    }
    let mut edges = Vec::new();
    for ((u, v), fis) in edge_faces {
        let keep = if fis.len() != 2 {
            true
        } else {
            fnorms[fis[0]].dot(fnorms[fis[1]]) < cos_thr
        };
        if keep {
            edges.push((pos[u as usize], pos[v as usize]));
        }
    }
    edges
}

/// Gera um blueprint técnico SVG 1200×900 com 4 vistas ortográficas cotadas (`TOP`, `FRONT`, `RIGHT`, `ISO`).
pub fn run_draw(scene_path: &str, frames_path: Option<&str>, frame: Option<i64>, out_svg: &str, objects: &[String]) -> Result<Value> {
    let ctx = eval_scene(scene_path, frames_path, frame)?;
    let targets = select_exp_objects(&ctx.exp, objects, true)?;
    let mut bounds = Aabb::empty();
    let mut all_edges: Vec<(Vec3, Vec3)> = Vec::new();

    for o in &targets {
        bounds.merge(obj_world_aabb(o));
        for xf in &o.xf {
            for (md, _) in &o.parts {
                let wpos: Vec<Vec3> = md.v.iter().map(|v| xf.transform_point3(Vec3::from(v.pos))).collect();
                let tris: Vec<[u32; 3]> = md.i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
                all_edges.extend(extract_feature_edges(&wpos, &tris, 22.0));
            }
        }
    }
    if !bounds.is_valid() {
        bounds = Aabb { min: Vec3::splat(-0.5), max: Vec3::splat(0.5) };
    }

    let center = bounds.center();
    let size = bounds.size();
    let max_dim = size.x.max(size.y).max(size.z).max(1e-3);

    // Projeções ortográficas (u, v) para cada quadrante (600x450 cada)
    let panels: [(&str, f32, f32, fn(Vec3) -> (f32, f32), String, String); 4] = [
        ("TOP (XY)", 0.0, 0.0, |p| (p.x, -p.y), format!("X: {:.3} m", size.x), format!("Y: {:.3} m", size.y)),
        ("FRONT (XZ)", 600.0, 0.0, |p| (p.x, -p.z), format!("X: {:.3} m", size.x), format!("Z: {:.3} m", size.z)),
        ("RIGHT (YZ)", 0.0, 450.0, |p| (p.y, -p.z), format!("Y: {:.3} m", size.y), format!("Z: {:.3} m", size.z)),
        (
            "ISO",
            600.0,
            450.0,
            |p| {
                let u = (p.x - p.y) * 0.7071;
                let v = -p.z * 0.8165 + (p.x + p.y) * 0.4082;
                (u, v)
            },
            format!("{:.3} × {:.3} × {:.3} m", size.x, size.y, size.z),
            format!("{} edges", all_edges.len()),
        ),
    ];

    let mut svg = String::with_capacity(16384);
    writeln!(svg, r#"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="900" viewBox="0 0 1200 900">"#)?;
    writeln!(svg, r##"  <rect width="1200" height="900" fill="#0f1218"/>"##)?;
    writeln!(svg, r##"  <line x1="600" y1="0" x2="600" y2="900" stroke="#242b38" stroke-width="1"/>"##)?;
    writeln!(svg, r##"  <line x1="0" y1="450" x2="1200" y2="450" stroke="#242b38" stroke-width="1"/>"##)?;

    let scale = 300.0 / (max_dim * 1.45);
    for (title, ox, oy, proj, dim_h, dim_v) in panels {
        let cx = ox + 300.0;
        let cy = oy + 235.0;
        writeln!(svg, r#"  <g>"#)?;
        writeln!(
            svg,
            r##"    <text x="{}" y="{}" fill="#f59e0b" font-family="monospace" font-size="14" font-weight="bold">{}</text>"##,
            ox + 18.0,
            oy + 26.0,
            title
        )?;
        writeln!(
            svg,
            r##"    <text x="{}" y="{}" fill="#94a3b8" font-family="monospace" font-size="12">{} | {}</text>"##,
            ox + 18.0,
            oy + 432.0,
            dim_h,
            dim_v
        )?;
        // Eixos centrais pontilhados
        writeln!(
            svg,
            r##"    <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#1e293b" stroke-dasharray="4 4"/>"##,
            ox + 40.0,
            cy,
            ox + 560.0,
            cy
        )?;
        writeln!(
            svg,
            r##"    <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#1e293b" stroke-dasharray="4 4"/>"##,
            cx,
            oy + 45.0,
            cx,
            oy + 410.0
        )?;

        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;

        write!(svg, r##"    <path fill="none" stroke="#e2e8f0" stroke-width="1.15" stroke-linecap="round" d=""##)?;
        for &(a, b) in &all_edges {
            let (u0, v0) = proj(a - center);
            let (u1, v1) = proj(b - center);
            let (x0, y0) = (cx + u0 * scale, cy + v0 * scale);
            let (x1, y1) = (cx + u1 * scale, cy + v1 * scale);
            min_u = min_u.min(x0).min(x1);
            max_u = max_u.max(x0).max(x1);
            min_v = min_v.min(y0).min(y1);
            max_v = max_v.max(y0).max(y1);
            write!(svg, "M{x0:.1},{y0:.1}L{x1:.1},{y1:.1}")?;
        }
        writeln!(svg, r#""/>"#)?;

        // Linhas de cota horizontais/verticais
        if min_u.is_finite() && max_u > min_u + 4.0 {
            let dy = (max_v + 16.0).min(oy + 412.0);
            writeln!(
                svg,
                r##"    <line x1="{min_u:.1}" y1="{dy:.1}" x2="{max_u:.1}" y2="{dy:.1}" stroke="#38bdf8" stroke-width="1"/>"##
            )?;
            writeln!(
                svg,
                r##"    <line x1="{min_u:.1}" y1="{:.1}" x2="{min_u:.1}" y2="{:.1}" stroke="#38bdf8" stroke-width="1"/>"##,
                dy - 4.0,
                dy + 4.0
            )?;
            writeln!(
                svg,
                r##"    <line x1="{max_u:.1}" y1="{:.1}" x2="{max_u:.1}" y2="{:.1}" stroke="#38bdf8" stroke-width="1"/>"##,
                dy - 4.0,
                dy + 4.0
            )?;
        }
        writeln!(svg, "  </g>")?;
    }
    writeln!(svg, "</svg>")?;

    if let Some(par) = std::path::Path::new(out_svg).parent() {
        if !par.as_os_str().is_empty() {
            std::fs::create_dir_all(par)?;
        }
    }
    std::fs::write(out_svg, svg.as_bytes())?;
    Ok(json!({
        "ev": "draw",
        "out": out_svg,
        "edges": all_edges.len(),
        "size_m": [size.x, size.y, size.z],
    }))
}

// ------------------------------------------------------------------ Tracer 2D PNG -> Curvas Bézier (`lampiao trace`)

fn rdp(pts: &[[f32; 2]], eps: f32) -> Vec<[f32; 2]> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let denom = (dx * dx + dy * dy).sqrt().max(1e-9);
    let mut max_d = -1.0f32;
    let mut idx = 0usize;
    for (i, &p) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
        let d = ((dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]).abs()) / denom;
        if d > max_d {
            max_d = d;
            idx = i;
        }
    }
    if max_d > eps {
        let mut left = rdp(&pts[..=idx], eps);
        let right = rdp(&pts[idx..], eps);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![a, b]
    }
}

/// Traça contornos de uma imagem PNG/JPG binária (ou por luminância/alfa) via Marching Squares + RDP
/// e exporta um objeto `kind: "curve"` compatível com o `scene.json` do Lampião.
pub fn trace_image_to_curves(img_path: &str, threshold: f32, simplify_eps: f32, scale_m: f32) -> Result<Vec<Vec<[f32; 2]>>> {
    let img = image::open(img_path).with_context(|| format!("trace: lendo {img_path}"))?.to_rgba8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    anyhow::ensure!(w >= 2 && h >= 2, "trace: imagem muito pequena");

    let mask = |x: usize, y: usize| -> bool {
        let p = img.get_pixel(x as u32, y as u32);
        let a = p[3] as f32 / 255.0;
        let luma = (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0;
        if a < 0.98 {
            a >= threshold
        } else {
            luma < threshold
        }
    };

    // Marching squares: gera segmentos de contorno em coordenadas de pixel
    let mut segs: Vec<([f32; 2], [f32; 2])> = Vec::new();
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let b0 = mask(x, y) as u8;
            let b1 = mask(x + 1, y) as u8;
            let b2 = mask(x + 1, y + 1) as u8;
            let b3 = mask(x, y + 1) as u8;
            let code = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
            let xf = x as f32;
            let yf = y as f32;
            let top = [xf + 0.5, yf];
            let right = [xf + 1.0, yf + 0.5];
            let bottom = [xf + 0.5, yf + 1.0];
            let left = [xf, yf + 0.5];
            match code {
                1 | 14 => segs.push((left, top)),
                2 | 13 => segs.push((top, right)),
                3 | 12 => segs.push((left, right)),
                4 | 11 => segs.push((right, bottom)),
                5 => { segs.push((left, bottom)); segs.push((top, right)); }
                6 | 9 => segs.push((top, bottom)),
                7 | 8 => segs.push((left, bottom)),
                10 => { segs.push((left, top)); segs.push((right, bottom)); }
                _ => {}
            }
        }
    }

    // Encadeia segmentos em polilinhas fechadas/abertas
    let key = |p: [f32; 2]| -> (i32, i32) { ((p[0] * 2.0).round() as i32, (p[1] * 2.0).round() as i32) };
    let mut adj: HashMap<(i32, i32), Vec<(usize, [f32; 2])>> = HashMap::new();
    for (i, &(a, b)) in segs.iter().enumerate() {
        adj.entry(key(a)).or_default().push((i, b));
        adj.entry(key(b)).or_default().push((i, a));
    }
    let mut used = vec![false; segs.len()];
    let mut loops: Vec<Vec<[f32; 2]>> = Vec::new();
    let max_wh = w.max(h) as f32;

    for i in 0..segs.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut chain = vec![segs[i].0, segs[i].1];
        loop {
            let cur = *chain.last().unwrap();
            let next = adj
                .get(&key(cur))
                .and_then(|v| v.iter().find(|&&(si, _)| !used[si]).copied());
            if let Some((si, np)) = next {
                used[si] = true;
                chain.push(np);
            } else {
                break;
            }
        }
        if chain.len() >= 4 {
            // Se o contorno é fechado (início == fim), divide no ponto mais distante para o RDP não colapsar o loop
            let simp = if (chain[0][0] - chain[chain.len() - 1][0]).hypot(chain[0][1] - chain[chain.len() - 1][1]) < 1e-3 {
                let mut far_i = chain.len() / 2;
                let mut far_d = -1.0f32;
                for (k, &p) in chain.iter().enumerate() {
                    let d = (p[0] - chain[0][0]).hypot(p[1] - chain[0][1]);
                    if d > far_d {
                        far_d = d;
                        far_i = k;
                    }
                }
                let mut a = rdp(&chain[..=far_i], simplify_eps.max(0.25));
                let b = rdp(&chain[far_i..], simplify_eps.max(0.25));
                a.pop();
                a.extend(b);
                a
            } else {
                rdp(&chain, simplify_eps.max(0.25))
            };
            let norm: Vec<[f32; 2]> = simp
                .into_iter()
                .map(|p| [((p[0] - w as f32 * 0.5) / max_wh) * scale_m, ((h as f32 * 0.5 - p[1]) / max_wh) * scale_m])
                .collect();
            if norm.len() >= 3 {
                loops.push(norm);
            }
        }
    }
    Ok(loops)
}

pub fn run_trace_cli(args: &[String]) -> Result<()> {
    anyhow::ensure!(
        args.len() >= 3,
        "uso: lampiao trace <img.png> --out <curve.json> [--threshold 0.5] [--simplify 1.2] [--scale 1.0]"
    );
    let img_path = &args[2];
    let get = |k: &str| args.iter().position(|x| x == k).and_then(|i| args.get(i + 1).cloned());
    let out_path = get("--out").ok_or_else(|| anyhow::anyhow!("trace: falta --out <curve.json>"))?;
    let threshold: f32 = get("--threshold").and_then(|s| s.parse().ok()).unwrap_or(0.5);
    let simplify: f32 = get("--simplify").and_then(|s| s.parse().ok()).unwrap_or(1.2);
    let scale: f32 = get("--scale").and_then(|s| s.parse().ok()).unwrap_or(1.0);

    let loops = trace_image_to_curves(img_path, threshold, simplify, scale)?;
    if loops.is_empty() {
        bail!("trace: nenhum contorno encontrado em {img_path} com threshold={threshold}");
    }
    let objs: Vec<Value> = loops
        .iter()
        .enumerate()
        .map(|(i, pts)| {
            let cpts: Vec<Value> = pts.iter().map(|p| json!({"co": [p[0], p[1], 0.0]})).collect();
            json!({
                "name": format!("traced_curve_{i}"),
                "kind": "curve",
                "cyclic": true,
                "resolution": 12,
                "points": cpts,
            })
        })
        .collect();
    let doc = json!({
        "curves": objs.len(),
        "objects": objs,
    });
    if let Some(par) = std::path::Path::new(&out_path).parent() {
        if !par.as_os_str().is_empty() {
            std::fs::create_dir_all(par)?;
        }
    }
    std::fs::write(&out_path, serde_json::to_string_pretty(&doc)?)?;
    eprintln!("{}", json!({"ev": "traced", "out": out_path, "curves": loops.len()}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_square_png_extracts_contour() {
        let mut img = image::RgbaImage::from_pixel(32, 32, image::Rgba([255, 255, 255, 255]));
        for y in 8..24 {
            for x in 8..24 {
                img.put_pixel(x, y, image::Rgba([0, 0, 0, 255]));
            }
        }
        let tmp = std::env::temp_dir().join("lampiao_trace_test.png");
        img.save(&tmp).unwrap();
        let loops = trace_image_to_curves(tmp.to_str().unwrap(), 0.5, 1.0, 1.0).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(!loops.is_empty());
        assert!(loops[0].len() >= 4);
    }
}
