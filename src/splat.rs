//! Suporte a 3D Gaussian Splatting (`kind: "splat"`, inspirado em `sillage3D`):
//! Carrega arquivos `.ply` 3DGS (ASCII ou binário little-endian), `.spz` (v1–4, formato da Niantic; a Blender 5.3
//! importou SPZ nesta versão) ou lista inline de splats e gera geometria de discos/pinceladas orientadas
//! (estilo `gaussian` ou `brush` pictórico) com cor por vértice/material para renderização direta nos motores
//! raster/path e na GUI do Lampião.

use crate::geom::Vertex;
use anyhow::{bail, Context, Result};
use glam::{Quat, Vec3};
use serde::Deserialize;
use std::io::Read;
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
    /// banda 1 das harmônicas esféricas, ordem natural do SPZ ([Mn1, M0, Mp1], cada uma [r,g,b]); None = só banda 0
    #[serde(default)]
    pub sh1: Option<[[f32; 3]; 3]>,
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
            out.push(SplatItem { pos, scale, rot, color, opacity, sh1: None });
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
            out.push(SplatItem { pos, scale, rot, color, opacity, sh1: None });
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- SPZ (v1–4, formato da Niantic; importado pela Blender 5.3)

const NGSP_MAGIC: u32 = 0x5053_474e; // "NGSP" little-endian
const SH_C1: f32 = 0.488602512;     // √(3/4π), banda 1 (com a fase de Condon–Shortley da Blender: Mn1 e Mp1 negativos)

fn dim_for_degree(degree: u8) -> usize {
    match degree {
        0 => 0, 1 => 3, 2 => 8, 3 => 15, 4 => 24, _ => 0,
    }
}

/// Converte coordenadas SPZ (RUB: Y para cima, Z para trás) para a convenção dos PLY 3DGS (RDF: Y para baixo,
/// Z para a frente): posições (x,−y,−z) e quaternion (w,x,−y,−z).
fn rub_to_rdf(p: [f32; 3]) -> [f32; 3] {
    [p[0], -p[1], -p[2]]
}
fn rub_to_rdf_quat(q: [f32; 4]) -> [f32; 4] {
    [q[0], q[1], -q[2], -q[3]]
}

fn unpack_quat_first_three(raw: &[u8]) -> [f32; 4] {
    let xyz = Vec3::new(raw[0] as f32 / 127.5 - 1.0, raw[1] as f32 / 127.5 - 1.0, raw[2] as f32 / 127.5 - 1.0);
    let w = (1.0 - xyz.length_squared()).max(0.0).sqrt();
    [w, xyz.x, xyz.y, xyz.z]
}

/// "smallest three" (v3+): 2 bits dizem o maior componente; os outros três são inteiros de 10 bits × 1/√2.
fn unpack_quat_smallest_three(raw: &[u8]) -> [f32; 4] {
    let comp = raw[0] as u32 | (raw[1] as u32) << 8 | (raw[2] as u32) << 16 | (raw[3] as u32) << 24;
    let i_largest = (comp >> 30) as usize;
    let mask = (1u32 << 9) - 1;
    let mut q = [0.0f32; 4];
    let mut sum = 0.0f32;
    let mut rest = comp;
    for i in (0..4).rev() {
        if i != i_largest {
            let mag = rest & mask;
            let neg = (rest >> 9) & 1;
            rest >>= 10;
            let mut v = 0.7071067812f32 * mag as f32 / mask as f32;
            if neg == 1 {
                v = -v;
            }
            q[i] = v;
            sum += v * v;
        }
    }
    q[i_largest] = (1.0 - sum).max(0.0).sqrt();
    q
}

fn f16_pair(bytes: &[u8]) -> [f32; 3] {
    [
        half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32(),
        half::f16::from_le_bytes([bytes[2], bytes[3]]).to_f32(),
        half::f16::from_le_bytes([bytes[4], bytes[5]]).to_f32(),
    ]
}

fn fixed24_triple(bytes: &[u8], frac_bits: u32) -> [f32; 3] {
    let scale = 1.0 / (1u32 << frac_bits) as f32;
    (0..3).map(|i| {
        let mut v = bytes[i * 3] as i32 | (bytes[i * 3 + 1] as i32) << 8 | (bytes[i * 3 + 2] as i32) << 16;
        if v & 0x80_0000 != 0 {
            v |= !0 << 24; // sinal em 24 bits
        }
        v as f32 * scale
    }).collect::<Vec<_>>().try_into().unwrap()
}

/// Um splat decodificado das streams cruas, no espaço SPZ (RUB) antes da conversão.
struct RawPoint<'a> {
    pos: &'a [u8],
    alpha: u8,
    color: [u8; 3],
    scale: [u8; 3],
    rot: &'a [u8],
    sh: &'a [u8],
}

fn decode_point(p: &RawPoint, version: u32, frac_bits: u32, sh_dim: usize) -> SplatItem {
    let pos_spz = if version == 1 { f16_pair(p.pos) } else { fixed24_triple(p.pos, frac_bits) };
    let fdc = p.color.map(|c| ((c as f32 / 255.0) - 0.5) / 0.15); // colorScale do SPZ
    let color = [(0.5 + SH_C0 * fdc[0]).clamp(0.0, 1.0), (0.5 + SH_C0 * fdc[1]).clamp(0.0, 1.0), (0.5 + SH_C0 * fdc[2]).clamp(0.0, 1.0)];
    let rot_spz = if version >= 3 { unpack_quat_smallest_three(p.rot) } else { unpack_quat_first_three(p.rot) };
    let sh1 = if sh_dim >= 3 {
        let dec = |b: &[u8]| -> [f32; 3] { [(b[0] as f32 - 128.0) / 128.0, (b[1] as f32 - 128.0) / 128.0, (b[2] as f32 - 128.0) / 128.0] };
        Some([dec(&p.sh[0..3]), dec(&p.sh[3..6]), dec(&p.sh[6..9])]) // [Mn1, M0, Mp1]
    } else {
        None
    };
    SplatItem {
        pos: rub_to_rdf(pos_spz),
        scale: p.scale.map(|s| (s as f32 / 16.0 - 10.0).exp().clamp(0.002, 2.0)),
        rot: rub_to_rdf_quat(rot_spz),
        color,
        // o alpha do SPZ já é sigmoide decodificada (o logit está no formato)
        opacity: (p.alpha as f32 / 255.0).clamp(0.0, 1.0),
        sh1,
    }
}

/// Carrega splats 3DGS de um `.spz` (v1–4 da Niantic; a Blender 5.3 importou SPZ nesta versão): v1–3 são um stream
/// gzip único, v4 é um stream zstd por atributo com TOC. Posições são ponto fixo de 24 bits (`fractionalBits`),
/// escala em log natural (`raw/16−10`), cor DC em `(raw/255−0.5)/0.15`, banda 1 das harmônicas em int8
/// `(raw−128)/128` (ordem natural do SPZ, guardada em `SplatItem::sh1`; a geometria gerada ainda não a renderiza —
/// a avaliação por pixel da Blender precisa de canal de cor por vértice, que o Lampião não tem no `Vertex`).
pub fn load_spz_splats(path: &Path, max_splats: usize) -> Result<Vec<SplatItem>> {
    let bytes = std::fs::read(path).with_context(|| format!("splat: lendo {}", path.display()))?;
    if bytes.len() < 4 {
        bail!("splat: .spz muito curto ({})", path.display());
    }
    if bytes[0] == 0x1f && bytes[1] == 0x8b {
        // legado v1–3: gzip de um stream só (cabeçalho 24 B: magic, versão, N, shDegree, fractionalBits, flags)
        let mut gz = flate2::read::GzDecoder::new(&bytes[..]);
        let mut raw = Vec::new();
        gz.read_to_end(&mut raw).with_context(|| format!("splat: gzip de {}", path.display()))?;
        load_spz_legacy(&raw, max_splats)
    } else if bytes[0] == b'N' && bytes[1] == b'G' && bytes[2] == b'S' && bytes[3] == b'P' {
        load_spz_v4(&bytes, max_splats).with_context(|| format!("splat: NGSP v4 de {}", path.display()))
    } else {
        bail!("splat: {} não parece .spz (magic nem gzip nem NGSP)", path.display())
    }
}

fn load_spz_legacy(raw: &[u8], max_splats: usize) -> Result<Vec<SplatItem>> {
    // cabeçalho legado: 16 B (magic, versão, N como u32; shDegree, fractionalBits, flags, reservado como u8)
    if raw.len() < 16 || u32::from_le_bytes(raw[0..4].try_into().unwrap()) != NGSP_MAGIC {
        bail!("splat: cabeçalho SPZ legado inválido");
    }
    let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    let num = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let sh_degree = raw[12];
    let frac_bits = raw[13] as u32;
    if !(1..=4).contains(&version) || sh_degree > 4 {
        bail!("splat: SPZ legado versão {version} ou grau SH {sh_degree} sem suporte");
    }
    let rot_b = if version >= 3 { 4 } else { 3 };
    let pos_b = if version == 1 { 6 } else { 9 };
    let sh_dim = dim_for_degree(sh_degree);
    let sizes = [num * pos_b, num, num * 3, num * 3, num * rot_b, num * sh_dim * 3];
    let mut off = 16usize;
    let mut slices: Vec<&[u8]> = Vec::with_capacity(6);
    for sz in sizes {
        let end = off + sz;
        if end > raw.len() {
            bail!("splat: stream SPZ legado cortado ({end} > {})", raw.len());
        }
        slices.push(&raw[off..end]);
        off = end;
    }
    let (pos, alphas, colors, scales, rots, sh) = (&slices[0], &slices[1], &slices[2], &slices[3], &slices[4], &slices[5]);
    decode_stream(num, max_splats, version, frac_bits, sh_dim, pos, alphas, colors, scales, rots, sh, rot_b)
}

fn load_spz_v4(bytes: &[u8], max_splats: usize) -> Result<Vec<SplatItem>> {
    let num = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let sh_degree = bytes[12];
    let frac_bits = bytes[13] as u32;
    if sh_degree > 4 {
        bail!("splat: grau SH {sh_degree} sem suporte (máx. 4)");
    }
    let num_streams = bytes[15] as usize;
    let tbo = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let sh_dim = dim_for_degree(sh_degree);
    let mut dests: Vec<usize> = vec![num * 9, num, num * 3, num * 3, num * 4];
    if sh_dim > 0 {
        dests.push(num * sh_dim * 3);
    }
    if dests.len() != num_streams {
        bail!("splat: numStreams {num_streams} não bate com os {} streams esperados", dests.len());
    }
    // TOC: numStreams × (tamanho comprimido u64, descomprimido u64)
    let mut toc_off = tbo;
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(num_streams);
    for (si, want) in dests.iter().enumerate() {
        if toc_off + 16 > bytes.len() {
            bail!("splat: TOC cortado");
        }
        let csize = u64::from_le_bytes(bytes[toc_off..toc_off + 8].try_into().unwrap()) as usize;
        let usize_ = u64::from_le_bytes(bytes[toc_off + 8..toc_off + 16].try_into().unwrap()) as usize;
        toc_off += 16;
        if usize_ != *want {
            bail!("splat: stream {si} tem {} B, esperava {want}", usize_);
        }
        if toc_off + csize > bytes.len() {
            bail!("splat: stream {si} cortado");
        }
        let mut dec = ruzstd::decoding::StreamingDecoder::new(std::io::Cursor::new(&bytes[toc_off..toc_off + csize]))
            .map_err(|e| anyhow::anyhow!("zstd do stream {si}: {e}"))?;
        let mut buf = Vec::with_capacity(usize_);
        dec.read_to_end(&mut buf).map_err(|e| anyhow::anyhow!("zstd do stream {si}: {e}"))?;
        if buf.len() != *want {
            bail!("splat: stream {si} descomprimiu {} B, esperava {want}", buf.len());
        }
        toc_off += csize;
        out.push(buf);
    }
    let rot_b = 4;
    let sh = if sh_dim > 0 { out.pop().unwrap() } else { Vec::new() };
    let rots = out.pop().unwrap();
    let scales = out.pop().unwrap();
    let colors = out.pop().unwrap();
    let alphas = out.pop().unwrap();
    let pos = out.pop().unwrap();
    decode_stream(num, max_splats, 4, frac_bits, sh_dim, &pos, &alphas, &colors, &scales, &rots, &sh, rot_b)
}

#[allow(clippy::too_many_arguments)]
fn decode_stream(num: usize, max_splats: usize, version: u32, frac_bits: u32, sh_dim: usize, pos: &[u8], alphas: &[u8], colors: &[u8], scales: &[u8], rots: &[u8], sh: &[u8], rot_b: usize) -> Result<Vec<SplatItem>> {
    let limit = num.min(max_splats.max(1));
    let step = (num / limit).max(1);
    let mut out = Vec::with_capacity(limit);
    for i in (0..num).step_by(step).take(limit) {
        let p = RawPoint {
            pos: &pos[i * pos.len() / num..i * pos.len() / num + if version == 1 { 6 } else { 9 }],
            alpha: alphas[i],
            color: [colors[i * 3], colors[i * 3 + 1], colors[i * 3 + 2]],
            scale: [scales[i * 3], scales[i * 3 + 1], scales[i * 3 + 2]],
            rot: &rots[i * rot_b..i * rot_b + rot_b],
            sh: &sh[i * sh.len() / num..(i + 1) * sh.len() / num],
        };
        out.push(decode_point(&p, version, frac_bits, sh_dim));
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
            SplatItem { pos: [0.0, 0.0, 0.0], scale: [0.1, 0.1, 0.02], rot: [1.0, 0.0, 0.0, 0.0], color: [1.0, 0.5, 0.2], opacity: 0.9, sh1: None },
            SplatItem { pos: [0.3, 0.1, 0.2], scale: [0.12, 0.08, 0.02], rot: [1.0, 0.0, 0.0, 0.0], color: [0.2, 0.5, 1.0], opacity: 0.8, sh1: None },
        ];
        let (vg, tg) = build_splat_mesh(&items, "gaussian", 1.0);
        let (vb, tb) = build_splat_mesh(&items, "brush", 1.0);
        assert_eq!(tg.len(), 16);
        assert_eq!(tb.len(), 12);
        assert!(!vg.is_empty() && !vb.is_empty());
    }

    // ---------------------------------------------------------------- SPZ

    /// Monta um `.spz` legado v3 (gzip) de `n` pontos, grau 1, `fractionalBits` 4.
    pub(super) fn spz_v3_bytes(n: usize) -> Vec<u8> {
        let mut raw = Vec::new();
        raw.extend_from_slice(&NGSP_MAGIC.to_le_bytes());
        raw.extend_from_slice(&3u32.to_le_bytes()); // versão
        raw.extend_from_slice(&(n as u32).to_le_bytes());
        raw.push(1); // shDegree
        raw.push(4); // fractionalBits
        raw.push(0); // flags
        raw.push(0); // reservado
        let pts: [[f32; 3]; 2] = [[1.0, 2.0, 3.0], [-0.5, 0.25, 0.125]];
        let rots: [[f32; 4]; 2] = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.7071, 0.0, 0.7071]]; // [w,x,y,z]
        // streams separados, como o formato legado: posições, alphas, cores, escalas, rotações, SH
        let mut st_pos = Vec::new();
        let mut st_alphas = Vec::new();
        let mut st_colors = Vec::new();
        let mut st_scales = Vec::new();
        let mut st_rots = Vec::new();
        let mut st_sh = Vec::new();
        for i in 0..n {
            let p = pts[i % 2];
            for c in p {
                // RUB → ponto fixo 24 bits (fração 4)
                let v = (c * 16.0).round() as i32;
                st_pos.extend_from_slice(&(v as u32 & 0xFF_FFFF).to_le_bytes()[..3]);
            }
            st_alphas.push(200); // alpha: 200/255 ≈ 0.784
            // cor: f_dc' → 8 bits; canal r com f_dc' = 0.0 (raw 128), g alto, b baixo
            st_colors.extend_from_slice(&[128, 200, 60]);
            // escala: log natural = ln(0.5) ≈ −0.693 → raw = (−0.693+10)*16 ≈ 149
            let s = ((0.5f32.ln() + 10.0) * 16.0).round() as u8;
            st_scales.extend_from_slice(&[s, s, s]);
            // rotação smallest-three: o maior é o primeiro ≠0; para identidade o maior é w (índice 0)
            let q = rots[i % 2];
            let (il, _mag) = q.iter().enumerate().fold((0usize, 0.0f32), |acc, (k, &x)| if x.abs() > acc.1 { (k, x.abs()) } else { acc });
            let mut comp: u32 = (il as u32) << 30;
            let mut shift = 0u32;
            for k in (0..4).rev() {
                if k != il {
                    let v = (q[k] * std::f32::consts::SQRT_2 * 511.0).round().clamp(-511.0, 511.0) as i32;
                    let neg = if v < 0 { 1u32 } else { 0u32 };
                    comp |= ((v.unsigned_abs() as u32) & 0x1FF) << shift | neg << (shift + 9);
                    shift += 10;
                }
            }
            st_rots.extend_from_slice(&comp.to_le_bytes());
            // banda 1: Mn1 (r,g,b), M0, Mp1 — int8 com base 128
            st_sh.extend_from_slice(&[128, 140, 116, 128, 128, 128, 128, 128, 128]);
        }
        raw.extend_from_slice(&st_pos);
        raw.extend_from_slice(&st_alphas);
        raw.extend_from_slice(&st_colors);
        raw.extend_from_slice(&st_scales);
        raw.extend_from_slice(&st_rots);
        raw.extend_from_slice(&st_sh);
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        gz.write_all(&raw).unwrap();
        gz.finish().unwrap()
    }

    use std::io::Write;

    #[test]
    fn spz_legacy_v3_decodes_positions_scales_colors_sh() {
        let path = std::env::temp_dir().join(format!("lampiao-spz-{}.spz", std::process::id()));
        std::fs::write(&path, spz_v3_bytes(2)).unwrap();
        let items = load_spz_splats(&path, 64).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(items.len(), 2);
        // posição: RUB (1,2,3) → RDF (1,−2,−3)
        let p = &items[0];
        assert!((p.pos[0] - 1.0).abs() < 1e-4 && (p.pos[1] + 2.0).abs() < 1e-4 && (p.pos[2] + 3.0).abs() < 1e-4);
        // escala: exp(ln(0.5)) = 0.5
        assert!((p.scale[0] - 0.5).abs() < 0.01);
        // cor: DC raw 128 → f_dc' = (128/255−0.5)/0.15 ≈ 0.0131 → 0.5+C0·f_dc' ≈ 0.50369
        assert!((p.color[0] - 0.50369).abs() < 1e-3);
        // raw 200 → f_dc' ≈ 1.8954 → 1.0347, clampado a 1.0
        assert_eq!(p.color[1], 1.0);
        // raw 60 → f_dc' ≈ −1.7647 → 0.00219
        assert!((p.color[2] - 0.002186).abs() < 1e-4);
        // opacidade: 200/255
        assert!((p.opacity - 200.0 / 255.0).abs() < 1e-4);
        // rotação identidade: (w,x,y,z) = (1,0,0,0)
        assert!((p.rot[0] - 1.0).abs() < 1e-5 && p.rot[1].abs() < 1e-5 && p.rot[2].abs() < 1e-5 && p.rot[3].abs() < 1e-5);
        // banda 1: Mn1 = [0, 12/128, −12/128], M0/Mp1 = 0
        let sh1 = p.sh1.unwrap();
        assert_eq!(sh1[0][0], 0.0);
        assert!((sh1[0][1] - 12.0 / 128.0).abs() < 1e-6);
        assert!((sh1[0][2] + 12.0 / 128.0).abs() < 1e-6);
        assert_eq!(sh1[1][0], 0.0);
        // segundo ponto: (w,x,y,z) = (0, 0.7071, 0, 0.7071) → após conversão (w, x, −y, −z) = (0, 0.7071, 0, −0.7071)
        let p2 = &items[1];
        assert!(p2.rot[0].abs() < 0.01 && (p2.rot[1] - 0.7071).abs() < 0.01 && (p2.rot[3] + 0.7071).abs() < 0.01);
        // stride de amostragem: pedir 1 splat de 2 pontos devolve 1, o primeiro
        let one = load_spz_splats(&path, 1);
        drop(one);
        let path2 = std::env::temp_dir().join(format!("lampiao-spz2-{}.spz", std::process::id()));
        std::fs::write(&path2, spz_v3_bytes(2)).unwrap();
        let one = load_spz_splats(&path2, 1).unwrap();
        std::fs::remove_file(&path2).ok();
        assert_eq!(one.len(), 1);
        assert!((one[0].pos[0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn spz_v4_cabecalho_cortado_da_erro_clara() {
        let mut b = Vec::new();
        b.extend_from_slice(&NGSP_MAGIC.to_le_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&10u32.to_le_bytes());
        b.extend_from_slice(&[1, 4, 0, 6]); // shDegree, fractionalBits, flags, numStreams
        b.extend_from_slice(&1024u32.to_le_bytes()); // tocByteOffset além do fim
        b.extend_from_slice(&[0u8; 12]);
        let path = std::env::temp_dir().join(format!("lampiao-spz4-{}.spz", std::process::id()));
        std::fs::write(&path, b).unwrap();
        let err = load_spz_splats(&path, 16).unwrap_err().to_string();
        std::fs::remove_file(&path).ok();
        assert!(err.contains("TOC") || err.contains("NGSP"), "erro: {err}");
    }

    #[test]
    fn spz_magic_desconhecido_da_erro() {
        let path = std::env::temp_dir().join(format!("lampiao-spzx-{}.spz", std::process::id()));
        std::fs::write(&path, [0u8; 8]).unwrap();
        let err = load_spz_splats(&path, 16).unwrap_err().to_string();
        std::fs::remove_file(&path).ok();
        assert!(err.contains("não parece .spz"), "erro: {err}");
    }

    #[test]
    fn quaternion_smallest_three_vai_e_volta() {
        // (w,x,y,z) = (0.9, 0.3, 0.2, 0.25) normalizado; o maior é w (índice 0)
        let q = [0.9f32, 0.3, 0.2, 0.25];
        let n = q.map(|x| x / q.iter().map(|v| v * v).sum::<f32>().sqrt());
        let mut comp: u32 = 0; // i_largest = 0
        let mut shift = 0u32;
        for k in (0..4).rev() {
            if k != 0 {
                let v = n[k] * std::f32::consts::SQRT_2;
                let neg = if v < 0.0 { 1u32 } else { 0u32 };
                comp |= ((v.abs() * 511.0).round() as u32) << shift | neg << (shift + 9);
                shift += 10;
            }
        }
        let raw = comp.to_le_bytes();
        let back = unpack_quat_smallest_three(&raw);
        for k in 0..4 {
            assert!((back[k] - n[k]).abs() < 0.002, "q[{k}] {} vs {}", back[k], n[k]);
        }
    }
}
