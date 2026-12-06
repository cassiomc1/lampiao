//! Suporte a 3D Gaussian Splatting (`kind: "splat"`, inspirado em `sillage3D`):
//! Carrega arquivos `.ply` 3DGS (ASCII ou binário little-endian) ou lista inline de splats e gera
//! geometria de discos/pinceladas orientadas (estilo `gaussian` ou `brush` pictórico) com cor por vértice/material
//! para renderização direta nos motores raster/path e na GUI do Lampião.

use crate::geom::Vertex;
use anyhow::{bail, Context, Result};
use glam::{Quat, Vec3};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize, Clone, Debug)]
#[allow(dead_code)]
pub struct SplatItem {
    pub pos: [f32; 3],
    #[serde(default = "d_scale")]
    pub scale: [f32; 3],
    #[serde(default = "d_rot")]
    pub rot: [f32; 4], // [w, x, y, z]
    #[serde(default = "d_col")]
    pub color: [f32; 3],
    #[serde(default = "d_one")]
    pub opacity: f32,
}
fn d_scale() -> [f32; 3] { [0.05, 0.05, 0.05] }
fn d_rot() -> [f32; 4] { [1.0, 0.0, 0.0, 0.0] }
fn d_col() -> [f32; 3] { [0.85, 0.85, 0.85] }
fn d_one() -> f32 { 1.0 }

const SH_C0: f32 = 0.28209479;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Carrega splats 3DGS de um `.ply` (ASCII ou `binary_little_endian` com propriedades float padrão:
/// `x, y, z`, `f_dc_0..2` ou `red/green/blue`, `opacity`, `scale_0..2`, `rot_0..3`).
pub fn load_ply_splats(path: &Path, max_splats: usize) -> Result<Vec<SplatItem>> {
    let bytes = std::fs::read(path).with_context(|| format!("splat: lendo {}", path.display()))?;
    let header_end = bytes
        .windows(10)
        .position(|w| w == b"end_header")
        .ok_or_else(|| anyhow::anyhow!("splat: cabeçalho PLY sem end_header"))?;
    let mut body_start = header_end + 10;
    while body_start < bytes.len() && (bytes[body_start] == b'\r' || bytes[body_start] == b'\n') {
        body_start += 1;
    }
    let header = std::str::from_utf8(&bytes[..header_end]).context("splat: header UTF-8")?;

    let mut is_binary = false;
    let mut count = 0usize;
    let mut props: Vec<(String, String)> = Vec::new();
    let mut in_vertex = false;

    for line in header.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.is_empty() {
            continue;
        }
        match t[0] {
            "format" if t.len() >= 2 => {
                is_binary = t[1] == "binary_little_endian";
            }
            "element" if t.len() >= 3 => {
                in_vertex = t[1] == "vertex";
                if in_vertex {
                    count = t[2].parse().unwrap_or(0);
                }
            }
            "property" if in_vertex && t.len() >= 3 && t[1] != "list" => {
                props.push((t[1].to_string(), t[2].to_string()));
            }
            _ => {}
        }
    }
    if count == 0 {
        bail!("splat: nenhum vértice em {}", path.display());
    }
    let limit = count.min(max_splats.max(1));
    let mut out = Vec::with_capacity(limit);

    let prop_size = |ty: &str| -> usize {
        match ty {
            "char" | "uchar" | "int8" | "uint8" => 1,
            "short" | "ushort" | "int16" | "uint16" => 2,
            "int" | "uint" | "float" | "int32" | "uint32" | "float32" => 4,
            "double" | "float64" => 8,
            _ => 4,
        }
    };

    if is_binary {
        let mut off = body_start;
        let stride: usize = props.iter().map(|(ty, _)| prop_size(ty)).sum();
        let step = (count / limit).max(1);
        for i in (0..count).step_by(step).take(limit) {
            let row = off + i * stride;
            if row + stride > bytes.len() {
                break;
            }
            let mut cur = row;
            let mut pos = [0.0f32; 3];
            let mut fdc = [0.0f32; 3];
            let mut has_fdc = false;
            let mut rgb = [0.85f32; 3];
            let mut scale = [0.04f32; 3];
            let mut rot = [1.0f32, 0.0, 0.0, 0.0];
            let mut opacity = 1.0f32;

            for (ty, name) in &props {
                let sz = prop_size(ty);
                let val = match ty.as_str() {
                    "float" | "float32" => f32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap()),
                    "double" | "float64" => f64::from_le_bytes(bytes[cur..cur + 8].try_into().unwrap()) as f32,
                    "uchar" | "uint8" => bytes[cur] as f32 / 255.0,
                    _ => 0.0,
                };
                cur += sz;
                match name.as_str() {
                    "x" => pos[0] = val,
                    "y" => pos[1] = val,
                    "z" => pos[2] = val,
                    "f_dc_0" => { fdc[0] = val; has_fdc = true; }
                    "f_dc_1" => { fdc[1] = val; has_fdc = true; }
                    "f_dc_2" => { fdc[2] = val; has_fdc = true; }
                    "red" | "r" => rgb[0] = val,
                    "green" | "g" => rgb[1] = val,
                    "blue" | "b" => rgb[2] = val,
                    "opacity" => opacity = sigmoid(val),
                    "scale_0" => scale[0] = val.exp().clamp(0.002, 2.0),
                    "scale_1" => scale[1] = val.exp().clamp(0.002, 2.0),
                    "scale_2" => scale[2] = val.exp().clamp(0.002, 2.0),
                    "rot_0" => rot[0] = val,
                    "rot_1" => rot[1] = val,
                    "rot_2" => rot[2] = val,
                    "rot_3" => rot[3] = val,
                    _ => {}
                }
            }
            let color = if has_fdc {
                [(0.5 + SH_C0 * fdc[0]).clamp(0.0, 1.0), (0.5 + SH_C0 * fdc[1]).clamp(0.0, 1.0), (0.5 + SH_C0 * fdc[2]).clamp(0.0, 1.0)]
            } else {
                rgb
            };
            out.push(SplatItem { pos, scale, rot, color, opacity });
        }
        let _ = &mut off;
    } else {
        let body = std::str::from_utf8(&bytes[body_start..]).context("splat: corpo ASCII")?;
        let step = (count / limit).max(1);
        for line in body.lines().step_by(step).take(limit) {
            let vals: Vec<f32> = line.split_whitespace().filter_map(|s| s.parse().ok()).collect();
            if vals.len() < 3 {
                continue;
            }
            let mut pos = [0.0f32; 3];
            let mut fdc = [0.0f32; 3];
            let mut has_fdc = false;
            let mut rgb = [0.85f32; 3];
            let mut scale = [0.04f32; 3];
            let mut rot = [1.0f32, 0.0, 0.0, 0.0];
            let mut opacity = 1.0f32;
            for (idx, (_, name)) in props.iter().enumerate() {
                let Some(&val) = vals.get(idx) else { break; };
                match name.as_str() {
                    "x" => pos[0] = val,
                    "y" => pos[1] = val,
                    "z" => pos[2] = val,
                    "f_dc_0" => { fdc[0] = val; has_fdc = true; }
                    "f_dc_1" => { fdc[1] = val; has_fdc = true; }
                    "f_dc_2" => { fdc[2] = val; has_fdc = true; }
                    "red" | "r" => rgb[0] = if val > 1.0 { val / 255.0 } else { val },
                    "green" | "g" => rgb[1] = if val > 1.0 { val / 255.0 } else { val },
                    "blue" | "b" => rgb[2] = if val > 1.0 { val / 255.0 } else { val },
                    "opacity" => opacity = if val < 0.0 || val > 1.0 { sigmoid(val) } else { val },
                    "scale_0" => scale[0] = val.exp().clamp(0.002, 2.0),
                    "scale_1" => scale[1] = val.exp().clamp(0.002, 2.0),
                    "scale_2" => scale[2] = val.exp().clamp(0.002, 2.0),
                    "rot_0" => rot[0] = val,
                    "rot_1" => rot[1] = val,
                    "rot_2" => rot[2] = val,
                    "rot_3" => rot[3] = val,
                    _ => {}
                }
            }
            let color = if has_fdc {
                [(0.5 + SH_C0 * fdc[0]).clamp(0.0, 1.0), (0.5 + SH_C0 * fdc[1]).clamp(0.0, 1.0), (0.5 + SH_C0 * fdc[2]).clamp(0.0, 1.0)]
            } else {
                rgb
            };
            out.push(SplatItem { pos, scale, rot, color, opacity });
        }
    }
    Ok(out)
}

/// Converte splats em malha de discos orientados (`gaussian`) ou pinceladas alongadas (`brush`, estilo Sillage3D).
pub fn build_splat_mesh(splats: &[SplatItem], style: &str, scale_mult: f32) -> (Vec<Vertex>, Vec<[u32; 3]>) {
    let brush = style.eq_ignore_ascii_case("brush");
    let segs: usize = if brush { 6 } else { 8 };
    let mut verts = Vec::with_capacity(splats.len() * (segs + 1));
    let mut tris = Vec::with_capacity(splats.len() * segs);

    for s in splats {
        if s.opacity < 0.05 {
            continue;
        }
        let q = Quat::from_xyzw(s.rot[1], s.rot[2], s.rot[3], s.rot[0]).normalize();
        let center = Vec3::from(s.pos);
        // Plano principal dos dois maiores eixos do elipsoide do splat
        let sx = (s.scale[0] * scale_mult).max(0.003);
        let sy = (s.scale[1] * scale_mult).max(0.003);
        let (rx, ry) = if brush { (sx * 1.8, sy * 0.65) } else { (sx, sy) };
        let ax = q * Vec3::X * rx;
        let ay = q * Vec3::Y * ry;
        let nrm = (q * Vec3::Z).normalize_or_zero();

        let base_idx = verts.len() as u32;
        verts.push(Vertex {
            pos: center.to_array(),
            nrm: nrm.to_array(),
            uv: [0.5, 0.5],
            gen: [0.5, 0.5, 0.5],
            opos: center.to_array(),
        });
        for k in 0..segs {
            let ang = (k as f32 / segs as f32) * std::f32::consts::TAU;
            let p = center + ax * ang.cos() + ay * ang.sin();
            verts.push(Vertex {
                pos: p.to_array(),
                nrm: nrm.to_array(),
                uv: [0.5 + 0.5 * ang.cos(), 0.5 + 0.5 * ang.sin()],
                gen: [0.5, 0.5, 0.5],
                opos: p.to_array(),
            });
        }
        for k in 0..segs {
            let a = base_idx + 1 + k as u32;
            let b = base_idx + 1 + ((k + 1) % segs) as u32;
            tris.push([base_idx, a, b]);
        }
    }
    (verts, tris)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splat_mesh_builds_gaussian_and_brush_modes() {
        let items = vec![
            SplatItem { pos: [0.0, 0.0, 0.0], scale: [0.1, 0.1, 0.02], rot: [1.0, 0.0, 0.0, 0.0], color: [1.0, 0.5, 0.2], opacity: 0.9 },
            SplatItem { pos: [0.3, 0.1, 0.2], scale: [0.12, 0.08, 0.02], rot: [1.0, 0.0, 0.0, 0.0], color: [0.2, 0.5, 1.0], opacity: 0.8 },
        ];
        let (vg, tg) = build_splat_mesh(&items, "gaussian", 1.0);
        let (vb, tb) = build_splat_mesh(&items, "brush", 1.0);
        assert_eq!(tg.len(), 16);
        assert_eq!(tb.len(), 12);
        assert!(!vg.is_empty() && !vb.is_empty());
    }
}
