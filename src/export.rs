//! Exportadores glTF binário (GLB), OBJ+MTL, PLY e STL (item 1.11 do PLANO). Recebem a cena já avaliada num quadro
//! (`ExpScene`: malhas locais com modificadores aplicados, matriz de mundo de cada cópia, materiais) e devolvem os
//! arquivos em memória; quem chama grava. Sem GPU: os testes rodam em qualquer máquina.
//! - GLB: um nó por objeto (por cópia, nas instâncias) com a matriz de mundo, sob uma raiz que leva Z-up → Y-up;
//!   malhas compartilhadas viram uma malha glTF só; materiais PBR (fator + textura de cor, normal, metal/rugosidade,
//!   emissão); emissão acima de 1 e transmissão em extensões opcionais (`extensionsUsed`, nunca `Required`).
//! - OBJ (Y-up, como o exportador do Blender), PLY e STL (Z-up): geometria assada no mundo, normais pela inversa
//!   transposta, triângulos invertidos quando a matriz espelha.

use crate::geom::{MeshData, Vertex};
use anyhow::{bail, Result};
use glam::{Mat3, Mat4, Vec3};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::rc::Rc;

/// Origem de uma imagem: arquivo (embutido como está) ou RGBA (codificado em PNG).
#[derive(Clone)]
pub enum ImgSrc {
    File(String),
    Rgba { w: u32, h: u32, rgba: Rc<Vec<u8>> },
}

#[derive(Clone)]
pub struct ExpMat {
    pub name: String,
    pub base: [f32; 4],
    pub rough: f32,
    pub metal: f32,
    /// emissão já multiplicada pela força
    pub emit: [f32; 3],
    pub transm: f32,
    pub blend: bool,
    pub mask: bool,
    /// amostragem pixel-art (`GL_NEAREST` = 9728) no glTF
    pub nearest: bool,
    /// imagens (índices em `ExpScene::imgs`): cor (sRGB), normal, metal/rugosidade (G/B), emissão (sRGB)
    pub img: [Option<usize>; 4],
}

pub struct ExpObj {
    pub name: String,
    /// partes (malha local, material)
    pub parts: Vec<(Rc<MeshData>, usize)>,
    /// matriz de mundo de cada cópia (uma, fora das instâncias)
    pub xf: Vec<Mat4>,
}

pub struct ExpScene {
    pub objs: Vec<ExpObj>,
    pub mats: Vec<ExpMat>,
    pub imgs: Vec<ImgSrc>,
}

#[derive(Default, Debug)]
pub struct Stats {
    pub objects: usize,
    pub triangles: usize,
    pub vertices: usize,
}

/// Formato pela extensão do destino.
pub fn write(path: &str, sc: &ExpScene) -> Result<(Vec<(String, Vec<u8>)>, Stats)> {
    anyhow::ensure!(sc.objs.iter().any(|o| o.parts.iter().any(|(m, _)| !m.i.is_empty())), "export: nenhuma malha para gravar");
    let ext = std::path::Path::new(path).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    match ext.as_str() {
        "glb" => glb(sc).map(|(b, s)| (vec![(path.to_string(), b)], s)),
        "obj" => obj(path, sc),
        "ply" => ply(sc).map(|(b, s)| (vec![(path.to_string(), b)], s)),
        "stl" => stl(sc).map(|(b, s)| (vec![(path.to_string(), b)], s)),
        _ => bail!("export: extensão \"{ext}\" (use .glb, .obj, .ply ou .stl)"),
    }
}

fn img_bytes(s: &ImgSrc) -> Result<(Vec<u8>, &'static str)> {
    match s {
        ImgSrc::File(p) => {
            let b = std::fs::read(p).map_err(|e| anyhow::anyhow!("{p}: {e}"))?;
            let jpg = b.starts_with(&[0xFF, 0xD8]);
            let png = b.starts_with(b"\x89PNG");
            if jpg || png {
                return Ok((b, if jpg { "image/jpeg" } else { "image/png" }));
            }
            // outro formato (hdr, …): reabre e grava PNG
            let im = image::load_from_memory(&b).map_err(|e| anyhow::anyhow!("{p}: {e}"))?.to_rgba8();
            let (w, h) = im.dimensions();
            Ok((png_rgba(w, h, im.as_raw())?, "image/png"))
        }
        ImgSrc::Rgba { w, h, rgba } => Ok((png_rgba(*w, *h, rgba)?, "image/png")),
    }
}

fn png_rgba(w: u32, h: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    image::write_buffer_with_format(&mut std::io::Cursor::new(&mut out), rgba, w, h, image::ExtendedColorType::Rgba8, image::ImageFormat::Png)?;
    Ok(out)
}

/// Triângulos no mundo (posição, normal, uv por canto), com a ordem corrigida para matrizes que espelham.
fn baked(sc: &ExpScene, mut each: impl FnMut(&str, usize, &[Vertex], &[[u32; 3]])) -> Stats {
    let mut st = Stats::default();
    for o in &sc.objs {
        st.objects += 1;
        for x in &o.xf {
            let nm = Mat3::from_mat4(*x).inverse().transpose();
            let flip = x.determinant() < 0.0;
            for (md, mi) in &o.parts {
                let v: Vec<Vertex> = md
                    .v
                    .iter()
                    .map(|v| Vertex { pos: x.transform_point3(v.pos.into()).into(), nrm: (nm * Vec3::from(v.nrm)).normalize_or_zero().into(), ..*v })
                    .collect();
                let t: Vec<[u32; 3]> = md.i.chunks_exact(3).map(|t| if flip { [t[0], t[2], t[1]] } else { [t[0], t[1], t[2]] }).collect();
                st.triangles += t.len();
                st.vertices += v.len();
                each(&o.name, *mi, &v, &t);
            }
        }
    }
    st
}

// ------------------------------------------------------------------ GLB

fn glb(sc: &ExpScene) -> Result<(Vec<u8>, Stats)> {
    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<Value> = Vec::new();
    let mut acc: Vec<Value> = Vec::new();
    let mut view = |bin: &mut Vec<u8>, data: &[u8], target: Option<u32>| -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let mut v = json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": data.len()});
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        bin.extend_from_slice(data);
        views.push(v);
        views.len() - 1
    };
    let mut st = Stats::default();
    // malhas glTF por (partes, materiais): objetos com a mesma malha local compartilham
    let mut mesh_ix: HashMap<Vec<(usize, usize)>, usize> = HashMap::new();
    let mut meshes: Vec<Value> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();
    let mut children = Vec::new();
    let mut used_mats = vec![false; sc.mats.len()];
    for o in &sc.objs {
        st.objects += 1;
        let key: Vec<(usize, usize)> = o.parts.iter().map(|(m, k)| (Rc::as_ptr(m) as usize, *k)).collect();
        let mi = match mesh_ix.get(&key) {
            Some(&k) => k,
            None => {
                let mut prims = Vec::new();
                for (md, mat) in &o.parts {
                    if md.i.is_empty() {
                        continue;
                    }
                    used_mats[*mat] = true;
                    let (lo, hi) = md.bounds();
                    let pos: Vec<u8> = md.v.iter().flat_map(|v| bytemuck::cast_slice::<f32, u8>(&v.pos).to_vec()).collect();
                    let nrm: Vec<u8> = md.v.iter().flat_map(|v| bytemuck::cast_slice::<f32, u8>(&v.nrm).to_vec()).collect();
                    let uv: Vec<u8> = md.v.iter().flat_map(|v| bytemuck::cast_slice::<f32, u8>(&v.uv).to_vec()).collect();
                    let a_pos = view(&mut bin, &pos, Some(34962));
                    let a_nrm = view(&mut bin, &nrm, Some(34962));
                    let a_uv = view(&mut bin, &uv, Some(34962));
                    let a_ix = view(&mut bin, bytemuck::cast_slice(&md.i), Some(34963));
                    let n = md.v.len();
                    acc.push(json!({"bufferView": a_pos, "componentType": 5126, "count": n, "type": "VEC3", "min": lo.to_array(), "max": hi.to_array()}));
                    acc.push(json!({"bufferView": a_nrm, "componentType": 5126, "count": n, "type": "VEC3"}));
                    acc.push(json!({"bufferView": a_uv, "componentType": 5126, "count": n, "type": "VEC2"}));
                    acc.push(json!({"bufferView": a_ix, "componentType": 5125, "count": md.i.len(), "type": "SCALAR"}));
                    let b = acc.len() - 4;
                    prims.push(json!({"attributes": {"POSITION": b, "NORMAL": b + 1, "TEXCOORD_0": b + 2}, "indices": b + 3, "material": mat}));
                }
                meshes.push(json!({"name": o.name, "primitives": prims}));
                mesh_ix.insert(key, meshes.len() - 1);
                meshes.len() - 1
            }
        };
        let tri: usize = o.parts.iter().map(|(m, _)| m.i.len() / 3).sum();
        let nv: usize = o.parts.iter().map(|(m, _)| m.v.len()).sum();
        for (k, x) in o.xf.iter().enumerate() {
            st.triangles += tri;
            st.vertices += nv;
            let name = if o.xf.len() > 1 { format!("{}.{k:03}", o.name) } else { o.name.clone() };
            nodes.push(json!({"name": name, "mesh": mi, "matrix": x.to_cols_array()}));
            children.push(nodes.len() - 1);
        }
    }
    // Z-up (lampião, Blender) → Y-up (glTF): (x, y, z) → (x, z, −y), o inverso de `geom::y_to_z`
    let root = crate::geom::y_to_z().inverse();
    nodes.push(json!({"name": "lampiao", "matrix": root.to_cols_array(), "children": children}));
    let root_ix = nodes.len() - 1;
    // imagens e texturas (só as usadas)
    let mut images = Vec::new();
    let mut textures = Vec::new();
    let mut tex_of: HashMap<(usize, usize), usize> = HashMap::new();
    let mut img_of: HashMap<usize, usize> = HashMap::new();
    let mut any_nearest = false;
    let mut ext_used: Vec<&str> = Vec::new();
    let mut materials = Vec::new();
    for (k, m) in sc.mats.iter().enumerate() {
        let samp_ix = if m.nearest { 1usize } else { 0usize };
        let mut tex = |i: Option<usize>, bin: &mut Vec<u8>, images: &mut Vec<Value>, textures: &mut Vec<Value>| -> Result<Option<usize>> {
            let Some(i) = i.filter(|_| used_mats[k]) else { return Ok(None) };
            if samp_ix == 1 {
                any_nearest = true;
            }
            if let Some(&t) = tex_of.get(&(i, samp_ix)) {
                return Ok(Some(t));
            }
            let src_ix = if let Some(&ix) = img_of.get(&i) {
                ix
            } else {
                let (b, mime) = img_bytes(&sc.imgs[i])?;
                let v = view(bin, &b, None);
                images.push(json!({"bufferView": v, "mimeType": mime}));
                let ix = images.len() - 1;
                img_of.insert(i, ix);
                ix
            };
            textures.push(json!({"source": src_ix, "sampler": samp_ix}));
            tex_of.insert((i, samp_ix), textures.len() - 1);
            Ok(Some(textures.len() - 1))
        };
        let mut pbr = json!({"baseColorFactor": m.base, "roughnessFactor": m.rough, "metallicFactor": m.metal});
        if let Some(t) = tex(m.img[0], &mut bin, &mut images, &mut textures)? {
            pbr["baseColorTexture"] = json!({"index": t});
        }
        if let Some(t) = tex(m.img[2], &mut bin, &mut images, &mut textures)? {
            pbr["metallicRoughnessTexture"] = json!({"index": t});
        }
        let mut mj = json!({"name": m.name, "pbrMetallicRoughness": pbr, "doubleSided": true});
        if let Some(t) = tex(m.img[1], &mut bin, &mut images, &mut textures)? {
            mj["normalTexture"] = json!({"index": t});
        }
        let e = m.emit.iter().copied().fold(0.0f32, f32::max);
        if e > 0.0 {
            if e > 1.0 {
                mj["emissiveFactor"] = json!(m.emit.map(|c| c / e));
                mj["extensions"] = json!({"KHR_materials_emissive_strength": {"emissiveStrength": e}});
                if !ext_used.contains(&"KHR_materials_emissive_strength") {
                    ext_used.push("KHR_materials_emissive_strength");
                }
            } else {
                mj["emissiveFactor"] = json!(m.emit);
            }
        }
        if let Some(t) = tex(m.img[3], &mut bin, &mut images, &mut textures)? {
            mj["emissiveTexture"] = json!({"index": t});
            if e == 0.0 {
                mj["emissiveFactor"] = json!([1.0, 1.0, 1.0]);
            }
        }
        if m.transm > 0.0 {
            let ex = mj.get("extensions").cloned().unwrap_or(json!({}));
            let mut ex = ex;
            ex["KHR_materials_transmission"] = json!({"transmissionFactor": m.transm});
            mj["extensions"] = ex;
            if !ext_used.contains(&"KHR_materials_transmission") {
                ext_used.push("KHR_materials_transmission");
            }
        }
        if m.mask {
            mj["alphaMode"] = json!("MASK");
        } else if m.blend {
            mj["alphaMode"] = json!("BLEND");
        }
        materials.push(mj);
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let mut doc = json!({
        "asset": {"version": "2.0", "generator": "lampião"},
        "scene": 0,
        "scenes": [{"nodes": [root_ix]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": acc,
        "bufferViews": views,
        "buffers": [{"byteLength": bin.len()}],
    });
    if !images.is_empty() {
        doc["images"] = json!(images);
        doc["textures"] = json!(textures);
        let mut samplers = vec![json!({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})];
        if any_nearest {
            samplers.push(json!({"magFilter": 9728, "minFilter": 9728, "wrapS": 10497, "wrapT": 10497}));
        }
        doc["samplers"] = json!(samplers);
    }
    if !ext_used.is_empty() {
        doc["extensionsUsed"] = json!(ext_used);
    }
    let mut js = serde_json::to_vec(&doc)?;
    while js.len() % 4 != 0 {
        js.push(b' ');
    }
    let total = 12 + 8 + js.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(js.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&js);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    Ok((out, st))
}

// ------------------------------------------------------------------ OBJ + MTL

fn obj(path: &str, sc: &ExpScene) -> Result<(Vec<(String, Vec<u8>)>, Stats)> {
    use std::fmt::Write;
    let p = std::path::Path::new(path);
    let stem = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "cena".into());
    let dir = p.parent().unwrap_or(std::path::Path::new(""));
    let mtl_name = format!("{stem}.mtl");
    let mut s = String::new();
    let _ = writeln!(s, "# lampião\nmtllib {mtl_name}");
    let (mut nv, mut nt, mut nn) = (0usize, 0usize, 0usize);
    let mut used = vec![false; sc.mats.len()];
    let mut last = String::new();
    // Z-up → Y-up (o padrão do exportador do Blender): (x, y, z) → (x, z, −y)
    let yup = |p: [f32; 3]| [p[0], p[2], -p[1]];
    let st = baked(sc, |name, mi, v, t| {
        if name != last {
            let _ = writeln!(s, "o {}", name.replace(char::is_whitespace, "_"));
            last = name.to_string();
        }
        // posições soldadas pelo valor exato dentro da parte; uv e normal por canto
        let mut pix: HashMap<[u32; 3], usize> = HashMap::new();
        let mut vmap = Vec::with_capacity(v.len());
        for x in v {
            let q = yup(x.pos);
            let k = q.map(|c| (c + 0.0).to_bits());
            let id = *pix.entry(k).or_insert_with(|| {
                let _ = writeln!(s, "v {} {} {}", q[0], q[1], q[2]);
                nv += 1;
                nv
            });
            vmap.push(id);
        }
        let t0 = nt;
        let n0 = nn;
        for x in v {
            let _ = writeln!(s, "vt {} {}", x.uv[0], 1.0 - x.uv[1]);
            let n = yup(x.nrm);
            let _ = writeln!(s, "vn {} {} {}", n[0], n[1], n[2]);
        }
        nt += v.len();
        nn += v.len();
        used[mi] = true;
        let _ = writeln!(s, "usemtl {}", mtl_id(&sc.mats[mi].name, mi));
        for tr in t {
            let _ = write!(s, "f");
            for &c in tr {
                let c = c as usize;
                let _ = write!(s, " {}/{}/{}", vmap[c], t0 + c + 1, n0 + c + 1);
            }
            let _ = writeln!(s);
        }
    });
    // MTL: o inverso do importador (`import.rs`), com Pr/Pm para valores intermediários
    let mut m = String::from("# lampião\n");
    let mut files = Vec::new();
    for (k, x) in sc.mats.iter().enumerate().filter(|(k, _)| used[*k]) {
        let r = x.rough.clamp(0.0, 1.0);
        let _ = writeln!(m, "\nnewmtl {}", mtl_id(&x.name, k));
        let _ = writeln!(m, "Kd {} {} {}", x.base[0], x.base[1], x.base[2]);
        let _ = writeln!(m, "Ns {}", (1.0 - r) * (1.0 - r) * 1000.0);
        let _ = writeln!(m, "Pr {r}\nPm {}", x.metal);
        let _ = writeln!(m, "Ke {} {} {}", x.emit[0], x.emit[1], x.emit[2]);
        let _ = writeln!(m, "d {}", x.base[3]);
        let _ = writeln!(m, "illum {}", if x.metal > 0.0 { 3 } else { 2 });
        if x.img[2].is_some() {
            let _ = writeln!(m, "# metal/rugosidade por textura não tem equivalente no MTL (Pr/Pm são os fatores)");
        }
        for (slot, key) in [(0, "map_Kd"), (1, "map_Bump"), (3, "map_Ke")] {
            if let Some(i) = x.img[slot] {
                let (b, mime) = img_bytes(&sc.imgs[i])?;
                let f = format!("{stem}_{i}.{}", if mime == "image/jpeg" { "jpg" } else { "png" });
                if !files.iter().any(|(p, _): &(String, Vec<u8>)| p.ends_with(&f)) {
                    files.push((dir.join(&f).to_string_lossy().to_string(), b));
                }
                let _ = writeln!(m, "{key} {f}");
            }
        }
    }
    let mut out = vec![(path.to_string(), s.into_bytes()), (dir.join(&mtl_name).to_string_lossy().to_string(), m.into_bytes())];
    out.extend(files);
    Ok((out, st))
}

/// Nome de material sem espaço (OBJ/MTL separam por espaço) e único.
fn mtl_id(name: &str, k: usize) -> String {
    let n: String = name.chars().map(|c| if c.is_whitespace() || c == '#' { '_' } else { c }).collect();
    format!("{n}.{k}")
}

// ------------------------------------------------------------------ PLY

fn ply(sc: &ExpScene) -> Result<(Vec<u8>, Stats)> {
    let mut vb: Vec<u8> = Vec::new();
    let mut fb: Vec<u8> = Vec::new();
    let mut nv = 0u32;
    let mut nf = 0usize;
    let st = baked(sc, |_, _, v, t| {
        for x in v {
            for f in x.pos.iter().chain(x.nrm.iter()) {
                vb.extend_from_slice(&f.to_le_bytes());
            }
            vb.extend_from_slice(&x.uv[0].to_le_bytes());
            vb.extend_from_slice(&(1.0 - x.uv[1]).to_le_bytes());
        }
        for tr in t {
            fb.push(3);
            for &c in tr {
                fb.extend_from_slice(&(c + nv).to_le_bytes());
            }
        }
        nv += v.len() as u32;
        nf += t.len();
    });
    let head = format!(
        "ply\nformat binary_little_endian 1.0\ncomment lampião\nelement vertex {nv}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty float s\nproperty float t\nelement face {nf}\nproperty list uchar uint vertex_indices\nend_header\n"
    );
    let mut out = head.into_bytes();
    out.extend(vb);
    out.extend(fb);
    Ok((out, st))
}

// ------------------------------------------------------------------ STL

fn stl(sc: &ExpScene) -> Result<(Vec<u8>, Stats)> {
    let mut body: Vec<u8> = Vec::new();
    let mut n = 0u32;
    let st = baked(sc, |_, _, v, t| {
        for tr in t {
            let p: Vec<Vec3> = tr.iter().map(|&c| Vec3::from(v[c as usize].pos)).collect();
            let nr = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            for f in nr.to_array().iter().chain(p.iter().flat_map(|q| q.to_array().to_vec()).collect::<Vec<_>>().iter()) {
                body.extend_from_slice(&f.to_le_bytes());
            }
            body.extend_from_slice(&[0, 0]);
            n += 1;
        }
    });
    let mut out = vec![0u8; 80];
    out[..14].copy_from_slice(b"lampiao export");
    out.extend_from_slice(&n.to_le_bytes());
    out.extend(body);
    Ok((out, st))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::{load, Fmt, Up};

    fn cena() -> ExpScene {
        let caixa = Rc::new(crate::geom::make_box([1.0, 2.0, 3.0]));
        let mats = vec![
            ExpMat { name: "verde vivo".into(), base: [0.2, 0.7, 0.3, 1.0], rough: 0.25, metal: 0.0, emit: [0.0; 3], transm: 0.0, blend: false, mask: false, nearest: false, img: [None; 4] },
            ExpMat { name: "lâmpada".into(), base: [1.0, 1.0, 1.0, 0.5], rough: 0.6, metal: 0.4, emit: [4.0, 2.0, 0.0], transm: 0.0, blend: true, mask: false, nearest: false, img: [Some(0), None, None, None] },
        ];
        let img = ImgSrc::Rgba { w: 2, h: 2, rgba: Rc::new(vec![255; 16]) };
        ExpScene {
            objs: vec![
                ExpObj { name: "a".into(), parts: vec![(caixa.clone(), 0)], xf: vec![Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0))] },
                // espelhado em X: a ordem dos triângulos precisa inverter nos formatos assados
                ExpObj { name: "b c".into(), parts: vec![(caixa, 1)], xf: vec![Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)), Mat4::from_translation(Vec3::Z * 10.0)] },
            ],
            mats,
            imgs: vec![img],
        }
    }

    fn tmpdir(n: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("lampiao_export_{n}_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn save(files: &[(String, Vec<u8>)]) {
        for (p, b) in files {
            std::fs::write(p, b).unwrap();
        }
    }

    /// Triângulos assados esperados: (posições, normal pela ordem dos cantos).
    fn esperado(sc: &ExpScene) -> Vec<[Vec3; 3]> {
        let mut v = Vec::new();
        baked(sc, |_, _, vs, t| {
            for tr in t {
                v.push(tr.map(|c| Vec3::from(vs[c as usize].pos)));
            }
        });
        v
    }

    #[test]
    fn glb_valido_e_relido() {
        let sc = cena();
        let d = tmpdir("glb");
        let p = d.join("x.glb").to_string_lossy().to_string();
        let (files, st) = write(&p, &sc).unwrap();
        save(&files);
        assert_eq!((st.objects, st.triangles), (2, 36));
        // o gltf valida a estrutura (alinhamento, accessors, índices)
        let (doc, _, imgs) = gltf::import(&p).unwrap();
        assert_eq!(doc.nodes().count(), 4, "3 cópias + raiz");
        assert_eq!(doc.meshes().count(), 2);
        assert_eq!(imgs.len(), 1);
        assert_eq!(doc.extensions_used().collect::<Vec<_>>(), vec!["KHR_materials_emissive_strength"]);
        assert_eq!(doc.extensions_required().count(), 0);
        let m = doc.materials().nth(1).unwrap();
        assert_eq!(m.alpha_mode(), gltf::material::AlphaMode::Blend);
        assert_eq!(m.emissive_factor(), [1.0, 0.5, 0.0]);
        assert!((m.pbr_metallic_roughness().metallic_factor() - 0.4).abs() < 1e-6);
        // relido pelo nosso carregador (Y-up → Z-up): volta às posições de mundo
        let g = crate::geom::load_glb(&p).unwrap();
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for (md, _) in &g.prims {
            let (a, b) = md.bounds();
            lo = lo.min(a);
            hi = hi.max(b);
        }
        assert!(lo.distance(Vec3::new(-0.5, -1.0, -1.5)) < 1e-5 && hi.distance(Vec3::new(5.5, 1.0, 11.5)) < 1e-5, "{lo} {hi}");
    }

    #[test]
    fn obj_ply_stl_voltam_pelo_importador() {
        let sc = cena();
        let exp = esperado(&sc);
        let d = tmpdir("obj");
        for (ext, fmt) in [("obj", Fmt::Obj), ("ply", Fmt::Ply), ("stl", Fmt::Stl)] {
            let p = d.join(format!("x.{ext}")).to_string_lossy().to_string();
            let (files, st) = write(&p, &sc).unwrap();
            assert_eq!(st.triangles, 36);
            save(&files);
            let up = if fmt == Fmt::Obj { Up::Y } else { Up::Z };
            let im = load(&p, fmt, up).unwrap();
            let m = &im.mesh;
            assert_eq!(m.faces.len(), 36, "{ext}");
            for (f, e) in exp.iter().enumerate() {
                let c: Vec<Vec3> = m.face_corners(f).map(|c| m.pos[m.corner_vert[c] as usize]).collect();
                for k in 0..3 {
                    assert!(c[k].distance(e[k]) < 1e-5, "{ext}: face {f} canto {k}: {} ≠ {}", c[k], e[k]);
                }
                // a normal da face aponta para fora da caixa (ordem certa mesmo espelhada)
                let centro = (e[0] + e[1] + e[2]) / 3.0;
                let caixa = if f < 12 { Vec3::new(5.0, 0.0, 0.0) } else if f < 24 { Vec3::ZERO } else { Vec3::Z * 10.0 };
                assert!(m.face_normal(f).dot(centro - caixa) > 0.0, "{ext}: face {f} virada para dentro");
            }
            if fmt == Fmt::Obj {
                // MTL: o importador lê de volta os mesmos valores
                assert_eq!(im.mat_names, vec!["verde_vivo.0", "lâmpada.1"]);
                let (a, b) = (&im.mats[0], &im.mats[1]);
                assert_eq!(a.base, [0.2, 0.7, 0.3, 1.0]);
                assert!((a.rough - 0.25).abs() < 1e-5 && a.metal == 0.0);
                assert!((b.rough - 0.6).abs() < 1e-5 && (b.metal - 0.4).abs() < 1e-6 && b.base[3] == 0.5 && b.alpha_blend);
                assert_eq!(b.emit, [4.0, 2.0, 0.0]);
                assert_eq!(b.base_tex, Some(0), "map_Kd gravado ao lado e relido");
                // UV volta igual (origem em cima)
                assert_eq!(m.corner_uv.len(), 108);
            }
        }
    }

    /// Precisa de GPU: `cargo test --release -- --ignored`.
    #[test]
    #[ignore]
    fn mundo_exporta_o_estado_do_quadro() {
        let sc: crate::scene::Scene = serde_json::from_str(
            r#"{"width": 32, "height": 32, "materials": {"m": {"base": [0.2, 0.4, 0.6], "rough": 0.3}, "luz": {"emit": [1, 1, 1], "emit_k": 5}},
                "objects": [
                  {"name": "pai", "kind": "empty", "loc": [10, 0, 0], "rot": [0, 0, 1.5707964]},
                  {"name": "filho", "kind": "mesh", "parent": 0, "mesh": {"prim": "box", "size": [1, 1, 1]}, "loc": [1, 0, 0], "mat": "m",
                   "modifiers": [{"type": "subdivision", "levels": 1}]},
                  {"name": "some", "kind": "mesh", "mesh": {"prim": "box", "size": [1, 1, 1]}},
                  {"name": "proto", "kind": "mesh", "mesh": {"prim": "plane", "size": [1, 1]}, "mat": "luz", "hide": true},
                  {"name": "copias", "kind": "instance", "of": 3, "grid": [2, 1, 1], "spacing": [3, 1, 1], "loc": [0, 0, 5]},
                  {"name": "chuva", "kind": "rain", "drops": [[0, 0, 1, 1, 1]]}
                ]}"#,
        )
        .unwrap();
        let fr = |j: &str| serde_json::from_str::<crate::scene::Frame>(j).unwrap();
        let frames = vec![fr(r#"{"f": 1}"#), fr(r#"{"f": 2, "set": {"2": {"hide": true}, "0": {"loc": [0, 0, 0]}}}"#)];
        let mut w = crate::world::World::load_opts(sc, &frames, std::path::Path::new("."), true).unwrap();
        for f in &frames {
            w.frame(f, false);
        }
        let (es, warns) = w.export(2.0 / 24.0).unwrap();
        let names: Vec<&str> = es.objs.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names, vec!["filho", "copias"], "escondidos (some, proto) e chuva ficam de fora");
        assert!(warns.iter().any(|w| w.contains("chuva")));
        // filho: pai movido no quadro 2 para a origem, girado 90°: (1, 0, 0) local → (0, 1, 0)
        let f = &es.objs[0];
        assert!(f.xf[0].transform_point3(Vec3::ZERO).distance(Vec3::new(0.0, 1.0, 0.0)) < 1e-5);
        assert_eq!(f.parts[0].0.i.len() / 3, 6 * 4 * 2, "subdivisão aplicada");
        assert_eq!(es.mats[f.parts[0].1].base, [0.2, 0.4, 0.6, 1.0]);
        // cópias: matriz do objeto instância (z = 5) × posição de cada cópia (x = ±1.5)
        let c = &es.objs[1];
        let p: Vec<Vec3> = c.xf.iter().map(|m| m.transform_point3(Vec3::ZERO)).collect();
        assert_eq!(p.len(), 2);
        assert!(p[0].distance(Vec3::new(-1.5, 0.0, 5.0)) < 1e-5 && p[1].distance(Vec3::new(1.5, 0.0, 5.0)) < 1e-5, "{p:?}");
        assert_eq!(es.mats[c.parts[0].1].emit, [5.0, 5.0, 5.0]);
    }

    #[test]
    fn extensao_desconhecida_e_vazio_sao_erro() {
        assert!(write("x.fbx", &cena()).is_err());
        let vazio = ExpScene { objs: vec![ExpObj { name: "v".into(), parts: vec![(Rc::new(MeshData::default()), 0)], xf: vec![Mat4::IDENTITY] }], mats: cena().mats, imgs: vec![] };
        for e in ["glb", "obj", "ply", "stl"] {
            assert!(write(&format!("x.{e}"), &vazio).is_err(), "{e}");
        }
    }
}
