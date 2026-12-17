//! Binary glTF (GLB), OBJ+MTL, PLY and STL exporters. They take the scene already evaluated at a frame
//! (`ExpScene`: local meshes with modifiers applied, world matrix of each copy, materials) and return the
//! files in memory; the caller writes them. No GPU: the tests run on any machine.
//! - GLB: one node per object (per copy, for instances) with the world matrix, under a root that maps Z-up → Y-up;
//!   shared meshes become a single glTF mesh; PBR materials (factor + color, normal, metal/roughness,
//!   emission texture); emission above 1 and transmission in optional extensions (`extensionsUsed`, never `Required`).
//! - OBJ (Y-up, like Blender's exporter), PLY and STL (Z-up): geometry baked in world space, normals by the inverse
//!   transpose, triangles flipped when the matrix mirrors.

use crate::geom::{MeshData, Vertex};
use anyhow::{bail, Result};
use glam::{Mat3, Mat4, Vec3};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::rc::Rc;

/// Source of an image: a file (embedded as is) or RGBA (encoded as PNG).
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
    /// emission already multiplied by the strength
    pub emit: [f32; 3],
    pub transm: f32,
    pub blend: bool,
    pub mask: bool,
    /// pixel-art sampling (`GL_NEAREST` = 9728) in glTF
    pub nearest: bool,
    /// images (indices in `ExpScene::imgs`): color (sRGB), normal, metal/roughness (G/B), emission (sRGB)
    pub img: [Option<usize>; 4],
    /// Principled layers beyond metal/roughness, written as glTF `KHR_materials_*` extensions
    pub pbr: PbrExt,
}

/// The Principled parameters the renderer uses beyond metal/roughness. `Default` is the neutral material
/// (IOR 1.45, no coat, sheen, tint, anisotropy, thin film or dispersion), which writes no extension.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PbrExt {
    pub ior: f32,
    pub coat: f32,
    pub coat_rough: f32,
    pub sheen: f32,
    pub sheen_tint: [f32; 3],
    pub spec_tint: [f32; 3],
    pub aniso: f32,
    /// thin-film thickness in nm (0 = off)
    pub thin_film: f32,
    pub dispersion: f32,
}

impl Default for PbrExt {
    fn default() -> Self {
        PbrExt { ior: 1.45, coat: 0.0, coat_rough: 0.03, sheen: 0.0, sheen_tint: [1.0; 3], spec_tint: [1.0; 3], aniso: 0.0, thin_film: 0.0, dispersion: 0.0 }
    }
}

impl PbrExt {
    /// The features in use, by the names `lossy` reports. `transm` is the material's transmission: the renderer uses the
    /// real IOR for glass and tinted specular (otherwise IOR 1.45 means the fixed F0 0.04, glTF's own default), and
    /// dispersion only for glass.
    fn features(&self, transm: f32) -> Vec<&'static str> {
        let mut f = Vec::new();
        if (self.ior - 1.45).abs() > 1e-4 || ((transm > 0.0 || self.spec_tint != [1.0; 3]) && self.ior != 1.5) { f.push("ior"); }
        if self.coat > 0.0 { f.push("clearcoat"); }
        if self.sheen > 0.0 { f.push("sheen"); }
        if self.spec_tint != [1.0; 3] { f.push("specular_tint"); }
        if self.aniso > 0.0 { f.push("anisotropy"); }
        if self.thin_film > 0.0 { f.push("thin_film"); }
        if self.dispersion > 1e-4 && transm > 0.0 { f.push("dispersion"); }
        f
    }

    /// `(extension, object)` pairs for glTF, in a fixed order. Dispersion is not written: glTF applies it only to a
    /// `KHR_materials_volume` with a thickness, which the renderer's glass does not have, so `lossy` reports it.
    pub fn gltf_extensions(&self, transm: f32) -> Vec<(&'static str, Value)> {
        let mut out = Vec::new();
        let used = self.features(transm);
        let has = |f: &str| used.contains(&f);
        if has("ior") { out.push(("KHR_materials_ior", json!({"ior": self.ior}))); }
        if has("clearcoat") {
            out.push(("KHR_materials_clearcoat", json!({"clearcoatFactor": self.coat, "clearcoatRoughnessFactor": self.coat_rough})));
        }
        if has("sheen") {
            // the renderer's sheen is a rim of `sheen × sheen_tint`; glTF has the color and a roughness (Blender's default)
            let c = self.sheen_tint.map(|t| (t * self.sheen).clamp(0.0, 1.0));
            out.push(("KHR_materials_sheen", json!({"sheenColorFactor": c, "sheenRoughnessFactor": 0.5})));
        }
        if has("specular_tint") { out.push(("KHR_materials_specular", json!({"specularColorFactor": self.spec_tint}))); }
        if has("anisotropy") { out.push(("KHR_materials_anisotropy", json!({"anisotropyStrength": self.aniso}))); }
        if has("thin_film") {
            // one thickness (the renderer has no thickness map) on a film of IOR 1.38, as the path tracer models it
            out.push((
                "KHR_materials_iridescence",
                json!({"iridescenceFactor": 1.0, "iridescenceIor": 1.38, "iridescenceThicknessMinimum": self.thin_film, "iridescenceThicknessMaximum": self.thin_film}),
            ));
        }
        out
    }
}

pub struct ExpObj {
    pub name: String,
    /// parts (local mesh, material)
    pub parts: Vec<(Rc<MeshData>, usize)>,
    /// world matrix of each copy (one, outside instances)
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

/// What a format drops from each material: `[{"material", "lost": [..]}]`, only for materials that lose something.
/// It lists color and roughness always, the other features only when the material uses them. glTF keeps everything but
/// dispersion; MTL keeps factors, color/normal/emission maps and alpha; the other formats write geometry only.
pub fn lossy(ext: &str, sc: &ExpScene) -> Vec<Value> {
    let used = |m: &ExpMat| -> Vec<&'static str> {
        // every material has a color and a roughness; the rest only when set
        let mut f = vec!["base_color", "roughness"];
        if m.base[3] < 1.0 { f.push("alpha"); }
        if m.metal > 0.0 { f.push("metallic"); }
        if m.emit.iter().any(|&c| c > 0.0) { f.push("emission"); }
        if m.transm > 0.0 { f.push("transmission"); }
        if m.blend { f.push("alpha_blend"); }
        if m.mask { f.push("alpha_mask"); }
        if m.nearest { f.push("nearest_sampling"); }
        for (slot, name) in [(0, "color_map"), (1, "normal_map"), (2, "metal_rough_map"), (3, "emission_map")] {
            if m.img[slot].is_some() { f.push(name); }
        }
        f.extend(m.pbr.features(m.transm));
        f
    };
    let kept: &[&str] = match ext {
        "glb" => &["base_color", "alpha", "roughness", "metallic", "emission", "transmission", "alpha_blend", "alpha_mask", "nearest_sampling", "color_map", "normal_map", "metal_rough_map", "emission_map", "ior", "clearcoat", "sheen", "specular_tint", "anisotropy", "thin_film"],
        "obj" => &["base_color", "alpha", "roughness", "metallic", "emission", "alpha_blend", "color_map", "normal_map", "emission_map"],
        "ifc" => &["base_color", "alpha", "transmission"],
        _ => &[],
    };
    let mut in_use = vec![false; sc.mats.len()];
    for o in &sc.objs {
        for (_, mi) in &o.parts {
            if let Some(u) = in_use.get_mut(*mi) { *u = true; }
        }
    }
    sc.mats
        .iter()
        .zip(in_use)
        .filter(|(_, u)| *u)
        .filter_map(|(m, _)| {
            let lost: Vec<&str> = used(m).into_iter().filter(|f| !kept.contains(f)).collect();
            (!lost.is_empty()).then(|| json!({"material": m.name, "lost": lost}))
        })
        .collect()
}

/// Format by the destination extension.
pub fn write(path: &str, sc: &ExpScene) -> Result<(Vec<(String, Vec<u8>)>, Stats)> {
    write_opts(path, sc, false)
}

/// Format by the destination extension, with the `quantize` option (`KHR_mesh_quantization` in `.glb`).
pub fn write_opts(path: &str, sc: &ExpScene, quantize: bool) -> Result<(Vec<(String, Vec<u8>)>, Stats)> {
    anyhow::ensure!(sc.objs.iter().any(|o| o.parts.iter().any(|(m, _)| !m.i.is_empty())), "export: no mesh to write");
    let ext = std::path::Path::new(path).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    match ext.as_str() {
        "glb" => glb_opts(sc, quantize).map(|(b, s)| (vec![(path.to_string(), b)], s)),
        "obj" => obj(path, sc),
        "ply" => ply(sc).map(|(b, s)| (vec![(path.to_string(), b)], s)),
        "stl" => stl(sc).map(|(b, s)| (vec![(path.to_string(), b)], s)),
        "3mf" => threemf(sc).map(|(b, s)| (vec![(path.to_string(), b)], s)),
        "usdz" => usdz(sc).map(|(b, s)| (vec![(path.to_string(), b)], s)),
        "usda" => usda(sc).map(|(b, s)| (vec![(path.to_string(), b)], s)),
        "xml" | "mjcf" => mjcf(sc).map(|(b, s)| (vec![(path.to_string(), b)], s)),
        "urdf" => urdf(sc).map(|(b, s)| (vec![(path.to_string(), b)], s)),
        "tscn" => godot_tscn(sc).map(|(b, s)| (vec![(path.to_string(), b)], s)),
        _ => bail!("export: unsupported extension \"{ext}\" (use .glb, .obj, .ply, .stl, .3mf, .usda, .usdz, .xml/.mjcf, .urdf, or .tscn)"),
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
            // other format (hdr, …): reopen and write PNG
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

/// Triangles in world space (position, normal, uv per corner), with the order fixed for mirroring matrices.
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

fn glb_opts(sc: &ExpScene, quantize: bool) -> Result<(Vec<u8>, Stats)> {
    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<Value> = Vec::new();
    let mut acc: Vec<Value> = Vec::new();
    let mut view_stride = |bin: &mut Vec<u8>, data: &[u8], target: Option<u32>, stride: Option<u32>| -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let mut v = json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": data.len()});
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        if let Some(s) = stride {
            v["byteStride"] = json!(s);
        }
        bin.extend_from_slice(data);
        views.push(v);
        views.len() - 1
    };
    let mut st = Stats::default();
    // glTF meshes by (parts, materials): objects with the same local mesh share them
    let mut mesh_ix: HashMap<Vec<(usize, usize)>, (usize, Mat4)> = HashMap::new();
    let mut meshes: Vec<Value> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();
    let mut children = Vec::new();
    let mut used_mats = vec![false; sc.mats.len()];
    for o in &sc.objs {
        st.objects += 1;
        let key: Vec<(usize, usize)> = o.parts.iter().map(|(m, k)| (Rc::as_ptr(m) as usize, *k)).collect();
        let (mi, dequant_xf) = match mesh_ix.get(&key) {
            Some(&k) => k,
            None => {
                // Compute combined mesh bounds for i16 quantization + TRS dequantization in node matrix
                let mut m_lo = Vec3::splat(f32::INFINITY);
                let mut m_hi = Vec3::splat(f32::NEG_INFINITY);
                for (md, _) in &o.parts {
                    if !md.i.is_empty() {
                        let (lo, hi) = md.bounds();
                        m_lo = m_lo.min(lo);
                        m_hi = m_hi.max(hi);
                    }
                }
                let center = if m_lo.is_finite() { (m_lo + m_hi) * 0.5 } else { Vec3::ZERO };
                let half = if m_lo.is_finite() { ((m_hi - m_lo) * 0.5).max(Vec3::splat(1e-5)) } else { Vec3::ONE };
                let dxf = if quantize {
                    Mat4::from_translation(center) * Mat4::from_scale(half)
                } else {
                    Mat4::IDENTITY
                };
                let mut prims = Vec::new();
                for (md, mat) in &o.parts {
                    if md.i.is_empty() {
                        continue;
                    }
                    used_mats[*mat] = true;
                    let (lo, hi) = md.bounds();
                    let n = md.v.len();
                    let (a_pos, pos_ct, pos_norm, pos_min, pos_max) = if quantize {
                        let mut pbytes = Vec::with_capacity(n * 8);
                        let mut qlo = [i16::MAX; 3];
                        let mut qhi = [i16::MIN; 3];
                        for v in &md.v {
                            let p = (Vec3::from(v.pos) - center) / half;
                            let qx = (p.x.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                            let qy = (p.y.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                            let qz = (p.z.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                            qlo[0] = qlo[0].min(qx); qlo[1] = qlo[1].min(qy); qlo[2] = qlo[2].min(qz);
                            qhi[0] = qhi[0].max(qx); qhi[1] = qhi[1].max(qy); qhi[2] = qhi[2].max(qz);
                            pbytes.extend_from_slice(&qx.to_le_bytes());
                            pbytes.extend_from_slice(&qy.to_le_bytes());
                            pbytes.extend_from_slice(&qz.to_le_bytes());
                            pbytes.extend_from_slice(&0i16.to_le_bytes()); // pad to byteStride=8 (4B aligned)
                        }
                        let vi = view_stride(&mut bin, &pbytes, Some(34962), Some(8));
                        (
                            vi,
                            5122u32,
                            true,
                            json!([qlo[0] as f64 / 32767.0, qlo[1] as f64 / 32767.0, qlo[2] as f64 / 32767.0]),
                            json!([qhi[0] as f64 / 32767.0, qhi[1] as f64 / 32767.0, qhi[2] as f64 / 32767.0]),
                        )
                    } else {
                        let pos: Vec<u8> = md.v.iter().flat_map(|v| bytemuck::cast_slice::<f32, u8>(&v.pos).to_vec()).collect();
                        let vi = view_stride(&mut bin, &pos, Some(34962), None);
                        (vi, 5126u32, false, json!(lo.to_array()), json!(hi.to_array()))
                    };
                    let (a_nrm, nrm_ct, nrm_norm) = if quantize {
                        let mut nbytes = Vec::with_capacity(n * 4);
                        for v in &md.v {
                            let q = |x: f32| (x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
                            nbytes.extend_from_slice(&[q(v.nrm[0]), q(v.nrm[1]), q(v.nrm[2]), 0]);
                        }
                        let vi = view_stride(&mut bin, &nbytes, Some(34962), Some(4));
                        (vi, 5120u32, true)
                    } else {
                        let nrm: Vec<u8> = md.v.iter().flat_map(|v| bytemuck::cast_slice::<f32, u8>(&v.nrm).to_vec()).collect();
                        (view_stride(&mut bin, &nrm, Some(34962), None), 5126u32, false)
                    };
                    let (a_uv, uv_ct, uv_norm) = if quantize {
                        let mut ubytes = Vec::with_capacity(n * 4);
                        for v in &md.v {
                            let q = |x: f32| (x.clamp(0.0, 1.0) * 65535.0).round() as u16;
                            ubytes.extend_from_slice(&q(v.uv[0]).to_le_bytes());
                            ubytes.extend_from_slice(&q(v.uv[1]).to_le_bytes());
                        }
                        (view_stride(&mut bin, &ubytes, Some(34962), None), 5123u32, true)
                    } else {
                        let uv: Vec<u8> = md.v.iter().flat_map(|v| bytemuck::cast_slice::<f32, u8>(&v.uv).to_vec()).collect();
                        (view_stride(&mut bin, &uv, Some(34962), None), 5126u32, false)
                    };
                    let a_ix = view_stride(&mut bin, bytemuck::cast_slice(&md.i), Some(34963), None);
                    let mut pos_acc = json!({"bufferView": a_pos, "componentType": pos_ct, "count": n, "type": "VEC3", "min": pos_min, "max": pos_max});
                    if pos_norm { pos_acc["normalized"] = json!(true); }
                    acc.push(pos_acc);
                    let mut nrm_acc = json!({"bufferView": a_nrm, "componentType": nrm_ct, "count": n, "type": "VEC3"});
                    if nrm_norm { nrm_acc["normalized"] = json!(true); }
                    acc.push(nrm_acc);
                    let mut uv_acc = json!({"bufferView": a_uv, "componentType": uv_ct, "count": n, "type": "VEC2"});
                    if uv_norm { uv_acc["normalized"] = json!(true); }
                    acc.push(uv_acc);
                    acc.push(json!({"bufferView": a_ix, "componentType": 5125, "count": md.i.len(), "type": "SCALAR"}));
                    let b = acc.len() - 4;
                    prims.push(json!({"attributes": {"POSITION": b, "NORMAL": b + 1, "TEXCOORD_0": b + 2}, "indices": b + 3, "material": mat}));
                }
                meshes.push(json!({"name": o.name, "primitives": prims}));
                let res = (meshes.len() - 1, dxf);
                mesh_ix.insert(key, res);
                res
            }
        };
        let tri: usize = o.parts.iter().map(|(m, _)| m.i.len() / 3).sum();
        let nv: usize = o.parts.iter().map(|(m, _)| m.v.len()).sum();
        for (k, x) in o.xf.iter().enumerate() {
            st.triangles += tri;
            st.vertices += nv;
            let name = if o.xf.len() > 1 { format!("{}.{k:03}", o.name) } else { o.name.clone() };
            let final_xf = *x * dequant_xf;
            nodes.push(json!({"name": name, "mesh": mi, "matrix": final_xf.to_cols_array()}));
            children.push(nodes.len() - 1);
        }
    }
    // Z-up (Lampião, Blender) → Y-up (glTF): (x, y, z) → (x, z, −y), the inverse of `geom::y_to_z`
    let root = crate::geom::y_to_z().inverse();
    nodes.push(json!({"name": "lampiao", "matrix": root.to_cols_array(), "children": children}));
    let root_ix = nodes.len() - 1;
    // images and textures (only the used ones)
    let mut images = Vec::new();
    let mut textures = Vec::new();
    let mut tex_of: HashMap<(usize, usize), usize> = HashMap::new();
    let mut img_of: HashMap<usize, usize> = HashMap::new();
    let mut any_nearest = false;
    let mut ext_used: Vec<&str> = Vec::new();
    if quantize {
        ext_used.push("KHR_mesh_quantization");
    }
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
                let v = view_stride(bin, &b, None, None);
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
        for (name, ext) in m.pbr.gltf_extensions(m.transm) {
            let mut ex = mj.get("extensions").cloned().unwrap_or(json!({}));
            ex[name] = ext;
            mj["extensions"] = ex;
            if !ext_used.contains(&name) {
                ext_used.push(name);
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
    if quantize {
        doc["extensionsRequired"] = json!(["KHR_mesh_quantization"]);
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
    let stem = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "scene".into());
    let dir = p.parent().unwrap_or(std::path::Path::new(""));
    let mtl_name = format!("{stem}.mtl");
    let mut s = String::new();
    let _ = writeln!(s, "# lampião\nmtllib {mtl_name}");
    let (mut nv, mut nt, mut nn) = (0usize, 0usize, 0usize);
    let mut used = vec![false; sc.mats.len()];
    let mut last = String::new();
    // Z-up → Y-up (the default of Blender's exporter): (x, y, z) → (x, z, −y)
    let yup = |p: [f32; 3]| [p[0], p[2], -p[1]];
    let st = baked(sc, |name, mi, v, t| {
        if name != last {
            let _ = writeln!(s, "o {}", name.replace(char::is_whitespace, "_"));
            last = name.to_string();
        }
        // positions welded by exact value within the part; uv and normal per corner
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
    // MTL: the inverse of the importer (`import.rs`), with Pr/Pm for intermediate values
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
            let _ = writeln!(m, "# per-texture metal/roughness has no MTL equivalent (Pr/Pm are the factors)");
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

/// Material name without spaces (OBJ/MTL split on spaces) and unique.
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

// ------------------------------------------------------------------ ZIP (Store, no dependencies, 64B alignment for USDZ)

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Stored zip, for other modules' tests (`.usdz` reading).
#[cfg(test)]
pub fn zip_for_tests(entries: &[(&str, &[u8])]) -> Vec<u8> {
    zip_store(entries, true)
}

pub(crate) fn zip_store(entries: &[(&str, &[u8])], align64: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for &(name, data) in entries {
        let name_b = name.as_bytes();
        let crc = crc32(data);
        let len = data.len() as u32;
        let local_off = out.len() as u32;

        // For USDZ, the start of the file bytes must be a multiple of 64 bytes (using the extra field)
        let extra_len = if align64 {
            let data_start = out.len() + 30 + name_b.len();
            let rem = data_start % 64;
            if rem == 0 { 0 } else { 64 - rem }
        } else {
            0
        };
        let extra = vec![0u8; extra_len];

        // Local file header
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version
        out.extend_from_slice(&0u16.to_le_bytes());  // flags
        out.extend_from_slice(&0u16.to_le_bytes());  // method = STORE
        out.extend_from_slice(&0u16.to_le_bytes());  // mod time
        out.extend_from_slice(&0u16.to_le_bytes());  // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&(extra.len() as u16).to_le_bytes());
        out.extend_from_slice(name_b);
        out.extend_from_slice(&extra);
        out.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&local_off.to_le_bytes());
        central.extend_from_slice(name_b);
    }
    let cd_off = out.len() as u32;
    let cd_sz = central.len() as u32;
    out.extend_from_slice(&central);
    // End of central directory
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_sz.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

// ------------------------------------------------------------------ 3MF (3D printing with units in millimeters)

fn threemf(sc: &ExpScene) -> Result<(Vec<u8>, Stats)> {
    use std::fmt::Write;
    let mut xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="1" type="model">
      <mesh>
        <vertices>
"#,
    );
    let mut tris_xml = String::new();
    let mut base_v = 0u32;
    let st = baked(sc, |_, _, v, t| {
        for x in v {
            // Lampião uses meters -> 3MF in millimeters (× 1000)
            let _ = writeln!(
                xml,
                "          <vertex x=\"{:.4}\" y=\"{:.4}\" z=\"{:.4}\"/>",
                x.pos[0] * 1000.0,
                x.pos[1] * 1000.0,
                x.pos[2] * 1000.0
            );
        }
        for &[a, b, c] in t {
            let _ = writeln!(
                tris_xml,
                "          <triangle v1=\"{}\" v2=\"{}\" v3=\"{}\"/>",
                base_v + a,
                base_v + b,
                base_v + c
            );
        }
        base_v += v.len() as u32;
    });
    xml.push_str("        </vertices>\n        <triangles>\n");
    xml.push_str(&tris_xml);
    xml.push_str("        </triangles>\n      </mesh>\n    </object>\n  </resources>\n  <build>\n    <item objectid=\"1\"/>\n  </build>\n</model>\n");

    let content_types = r#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"#;
    let rels = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"#;
    let zip = zip_store(
        &[
            ("[Content_Types].xml", content_types.as_bytes()),
            ("_rels/.rels", rels.as_bytes()),
            ("3D/3dmodel.model", xml.as_bytes()),
        ],
        false,
    );
    Ok((zip, st))
}

// ------------------------------------------------------------------ USDA / USDZ (OpenUSD + 64-byte aligned ZIP)

fn usda(sc: &ExpScene) -> Result<(Vec<u8>, Stats)> {
    use std::fmt::Write;
    let mut s = String::from("#usda 1.0\n(\n    defaultPrim = \"Scene\"\n    metersPerUnit = 1\n    upAxis = \"Z\"\n)\n\ndef Xform \"Scene\"\n{\n");
    let mut idx = 0usize;
    let st = baked(sc, |name, _mi, v, t| {
        idx += 1;
        let safe: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        let pos_v: Vec<Vec3> = v.iter().map(|x| Vec3::from(x.pos)).collect();
        let inrt = crate::condition::polyhedral_inertia(&pos_v, t, 1.0);
        let _ = writeln!(s, "    def Mesh \"{safe}_{idx}\" (\n        prepend apiSchemas = [\"PhysicsMassAPI\", \"PhysicsCollisionAPI\"]\n    )\n    {{");
        let _ = writeln!(s, "        float physics:mass = {:.6}", inrt.mass.max(1e-4));
        let _ = writeln!(
            s,
            "        point3f physics:centerOfMass = ({:.5}, {:.5}, {:.5})",
            inrt.center_of_mass[0], inrt.center_of_mass[1], inrt.center_of_mass[2]
        );
        let _ = write!(s, "        int[] faceVertexCounts = [");
        for (i, _) in t.iter().enumerate() {
            if i > 0 { s.push_str(", "); }
            s.push('3');
        }
        s.push_str("]\n        int[] faceVertexIndices = [");
        for (i, &[a, b, c]) in t.iter().enumerate() {
            if i > 0 { s.push_str(", "); }
            let _ = write!(s, "{a}, {b}, {c}");
        }
        s.push_str("]\n        point3f[] points = [");
        for (i, x) in v.iter().enumerate() {
            if i > 0 { s.push_str(", "); }
            let _ = write!(s, "({:.5}, {:.5}, {:.5})", x.pos[0], x.pos[1], x.pos[2]);
        }
        s.push_str("]\n    }\n");
    });
    s.push_str("}\n");
    Ok((s.into_bytes(), st))
}

fn usdz(sc: &ExpScene) -> Result<(Vec<u8>, Stats)> {
    let (usda_bytes, st) = usda(sc)?;
    let zip = zip_store(&[("scene.usda", &usda_bytes)], true);
    Ok((zip, st))
}

// ------------------------------------------------------------------ Pure-Rust glTF 2.0 Validator (inspired by KhronosGroup/glTF-Validator)

/// Validates a GLB buffer against core glTF 2.0 specification rules (header, chunks, buffers, accessors, NaN, KHR_mesh_quantization).
pub fn validate_glb(bytes: &[u8]) -> Result<Value> {
    let mut errors: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    if bytes.len() < 20 {
        errors.push("GLB smaller than 20 bytes".into());
        return Ok(json!({"ok": false, "errors": errors, "warnings": warnings}));
    }
    if &bytes[0..4] != b"glTF" {
        errors.push("invalid magic header (expected 'glTF')".into());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        errors.push(format!("invalid glTF version: {version} (expected 2)"));
    }
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if total_len != bytes.len() {
        errors.push(format!("header length ({total_len}) differs from file size ({})", bytes.len()));
    }
    let json_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let json_type = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    if json_type != 0x4E4F534A {
        errors.push("first chunk is not JSON (0x4E4F534A)".into());
    }
    if json_len % 4 != 0 || 20 + json_len > bytes.len() {
        errors.push("JSON chunk length invalid or not 4-byte aligned".into());
        return Ok(json!({"ok": false, "errors": errors, "warnings": warnings}));
    }
    let doc: Value = match serde_json::from_slice(&bytes[20..20 + json_len]) {
        Ok(v) => v,
        Err(e) => {
            errors.push(format!("invalid glTF JSON: {e}"));
            return Ok(json!({"ok": false, "errors": errors, "warnings": warnings}));
        }
    };
    let bin_start = 20 + json_len;
    let bin_slice: &[u8] = if bin_start + 8 <= bytes.len() {
        let blen = u32::from_le_bytes([bytes[bin_start], bytes[bin_start + 1], bytes[bin_start + 2], bytes[bin_start + 3]]) as usize;
        let btype = u32::from_le_bytes([bytes[bin_start + 4], bytes[bin_start + 5], bytes[bin_start + 6], bytes[bin_start + 7]]);
        if btype != 0x004E4942 {
            errors.push("second chunk is not BIN (0x004E4942)".into());
        }
        if bin_start + 8 + blen > bytes.len() {
            errors.push("BIN chunk exceeds file size".into());
            &[]
        } else {
            &bytes[bin_start + 8..bin_start + 8 + blen]
        }
    } else {
        &[]
    };

    if doc["asset"]["version"].as_str() != Some("2.0") {
        errors.push("asset.version must be \"2.0\"".into());
    }

    let bvs = doc["bufferViews"].as_array().cloned().unwrap_or_default();
    let accs = doc["accessors"].as_array().cloned().unwrap_or_default();
    let mut uses_quant = false;

    for (i, bv) in bvs.iter().enumerate() {
        let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = bv["byteLength"].as_u64().unwrap_or(0) as usize;
        if off + len > bin_slice.len() {
            errors.push(format!("bufferView[{i}] out of BIN buffer bounds ({off}+{len} > {})", bin_slice.len()));
        }
        if let Some(stride) = bv["byteStride"].as_u64() {
            if stride % 4 != 0 {
                errors.push(format!("bufferView[{i}] byteStride={stride} is not a multiple of 4"));
            }
        }
    }

    for (i, a) in accs.iter().enumerate() {
        let ct = a["componentType"].as_u64().unwrap_or(0);
        let cnt = a["count"].as_u64().unwrap_or(0);
        if cnt == 0 {
            errors.push(format!("accessor[{i}] has count=0"));
        }
        if matches!(ct, 5120 | 5121 | 5122) {
            uses_quant = true;
        }
        if let Some(bvi) = a["bufferView"].as_u64() {
            if bvi as usize >= bvs.len() {
                errors.push(format!("accessor[{i}] references missing bufferView {bvi}"));
            }
        }
        // Check NaN/Inf in f32 POSITION
        if ct == 5126 && a["type"].as_str() == Some("VEC3") && a.get("min").is_some() {
            if let Some(bvi) = a["bufferView"].as_u64().and_then(|k| bvs.get(k as usize)) {
                let off = bvi["byteOffset"].as_u64().unwrap_or(0) as usize + a["byteOffset"].as_u64().unwrap_or(0) as usize;
                let len = (cnt as usize) * 12;
                if off + len <= bin_slice.len() {
                    for chunk in bin_slice[off..off + len].chunks_exact(4) {
                        let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if !f.is_finite() {
                            errors.push(format!("accessor[{i}] contains NaN/Inf"));
                            break;
                        }
                    }
                }
            }
        }
    }

    if uses_quant {
        let used = doc["extensionsUsed"].as_array().map(|a| a.iter().any(|v| v == "KHR_mesh_quantization")).unwrap_or(false);
        let req = doc["extensionsRequired"].as_array().map(|a| a.iter().any(|v| v == "KHR_mesh_quantization")).unwrap_or(false);
        if !used {
            errors.push("KHR_mesh_quantization used but missing from extensionsUsed".into());
        }
        if !req {
            warnings.push("KHR_mesh_quantization used but missing from extensionsRequired".into());
        }
    }

    if let Some(nodes) = doc["nodes"].as_array() {
        for (i, n) in nodes.iter().enumerate() {
            if let Some(m) = n["matrix"].as_array() {
                if m.len() != 16 || m.iter().any(|v| v.as_f64().map(|f| !f.is_finite()).unwrap_or(true)) {
                    errors.push(format!("node[{i}] has invalid matrix or NaN/Inf"));
                }
            }
        }
    }

    Ok(json!({
        "ok": errors.is_empty(),
        "errors": errors,
        "warnings": warnings,
        "stats": {
            "bytes": bytes.len(),
            "meshes": doc["meshes"].as_array().map(|a| a.len()).unwrap_or(0),
            "nodes": doc["nodes"].as_array().map(|a| a.len()).unwrap_or(0),
            "materials": doc["materials"].as_array().map(|a| a.len()).unwrap_or(0),
            "accessors": accs.len(),
            "quantized": uses_quant,
        }
    }))
}

// ------------------------------------------------------------------ Robotics & Game Engines: MJCF (.xml), URDF (.urdf), Godot 4 (.tscn)

/// Exports MuJoCo 3.x MJCF (`.xml`) with exact polyhedral inertia (Blow & Binstock) per body.
fn mjcf(sc: &ExpScene) -> Result<(Vec<u8>, Stats)> {
    use std::fmt::Write;
    let mut xml = String::from("<mujoco model=\"lampiao_scene\">\n  <compiler angle=\"radian\" autolimits=\"true\"/>\n  <worldbody>\n");
    let mut idx = 0usize;
    let st = baked(sc, |name, _mi, v, t| {
        idx += 1;
        let safe: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        let pos_v: Vec<Vec3> = v.iter().map(|x| Vec3::from(x.pos)).collect();
        let inrt = crate::condition::polyhedral_inertia(&pos_v, t, 1.0);
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &p in &pos_v {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let c = (lo + hi) * 0.5;
        let h = ((hi - lo) * 0.5).max(Vec3::splat(1e-4));
        let _ = writeln!(xml, "    <body name=\"{safe}_{idx}\" pos=\"{:.5} {:.5} {:.5}\">", c.x, c.y, c.z);
        let _ = writeln!(
            xml,
            "      <inertial pos=\"{:.5} {:.5} {:.5}\" mass=\"{:.6}\" fullinertia=\"{:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\"/>",
            inrt.center_of_mass[0] - c.x as f64,
            inrt.center_of_mass[1] - c.y as f64,
            inrt.center_of_mass[2] - c.z as f64,
            inrt.mass.max(1e-4),
            inrt.inertia[0].max(1e-6),
            inrt.inertia[1].max(1e-6),
            inrt.inertia[2].max(1e-6),
            inrt.inertia[3],
            inrt.inertia[4],
            inrt.inertia[5]
        );
        let _ = writeln!(xml, "      <geom name=\"UCX_{safe}_{idx}\" type=\"box\" size=\"{:.5} {:.5} {:.5}\"/>", h.x, h.y, h.z);
        xml.push_str("    </body>\n");
    });
    xml.push_str("  </worldbody>\n</mujoco>\n");
    Ok((xml.into_bytes(), st))
}

/// Exports ROS/Gazebo/Isaac URDF (`.urdf`) with links and exact inertia tensors.
fn urdf(sc: &ExpScene) -> Result<(Vec<u8>, Stats)> {
    use std::fmt::Write;
    let mut xml = String::from("<?xml version=\"1.0\"?>\n<robot name=\"lampiao_scene\">\n");
    let mut idx = 0usize;
    let st = baked(sc, |name, _mi, v, t| {
        idx += 1;
        let safe: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        let pos_v: Vec<Vec3> = v.iter().map(|x| Vec3::from(x.pos)).collect();
        let inrt = crate::condition::polyhedral_inertia(&pos_v, t, 1.0);
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &p in &pos_v {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let sz = (hi - lo).max(Vec3::splat(1e-4));
        let c = (lo + hi) * 0.5;
        let _ = writeln!(xml, "  <link name=\"{safe}_{idx}\">");
        let _ = writeln!(xml, "    <inertial>");
        let _ = writeln!(xml, "      <origin xyz=\"{:.5} {:.5} {:.5}\" rpy=\"0 0 0\"/>", inrt.center_of_mass[0], inrt.center_of_mass[1], inrt.center_of_mass[2]);
        let _ = writeln!(xml, "      <mass value=\"{:.6}\"/>", inrt.mass.max(1e-4));
        let _ = writeln!(
            xml,
            "      <inertia ixx=\"{:.6}\" ixy=\"{:.6}\" ixz=\"{:.6}\" iyy=\"{:.6}\" iyz=\"{:.6}\" izz=\"{:.6}\"/>",
            inrt.inertia[0].max(1e-6), inrt.inertia[3], inrt.inertia[4], inrt.inertia[1].max(1e-6), inrt.inertia[5], inrt.inertia[2].max(1e-6)
        );
        let _ = writeln!(xml, "    </inertial>");
        let _ = writeln!(xml, "    <collision name=\"UCX_{safe}_{idx}\">\n      <origin xyz=\"{:.5} {:.5} {:.5}\" rpy=\"0 0 0\"/>\n      <geometry><box size=\"{:.5} {:.5} {:.5}\"/></geometry>\n    </collision>", c.x, c.y, c.z, sz.x, sz.y, sz.z);
        let _ = writeln!(xml, "  </link>");
    });
    xml.push_str("</robot>\n");
    Ok((xml.into_bytes(), st))
}

/// Exports Godot 4 `.tscn` with `StaticBody3D` and `ConvexPolygonShape3D` per body.
fn godot_tscn(sc: &ExpScene) -> Result<(Vec<u8>, Stats)> {
    use std::fmt::Write;
    let mut sub_res = String::new();
    let mut nodes_s = String::from("[node name=\"LampiaoScene\" type=\"Node3D\"]\n\n");
    let mut idx = 0usize;
    let st = baked(sc, |name, _mi, v, _t| {
        idx += 1;
        let safe: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        let pos_v: Vec<Vec3> = v.iter().map(|x| Vec3::from(x.pos)).collect();
        let hull = crate::condition::convex_hull_3d(&pos_v);
        let _ = write!(sub_res, "[sub_resource type=\"ConvexPolygonShape3D\" id=\"Hull_{idx}\"]\npoints = PackedVector3Array(");
        for (i, p) in hull.verts.iter().enumerate() {
            if i > 0 { sub_res.push_str(", "); }
            // Z-up -> Y-up Godot: (x, z, -y)
            let _ = write!(sub_res, "{:.5}, {:.5}, {:.5}", p.x, p.z, -p.y);
        }
        sub_res.push_str(")\n\n");
        let _ = writeln!(nodes_s, "[node name=\"{safe}_{idx}\" type=\"StaticBody3D\" parent=\".\"]");
        let _ = writeln!(nodes_s, "[node name=\"UCX_{safe}_{idx}\" type=\"CollisionShape3D\" parent=\"{safe}_{idx}\"]\nshape = SubResource(\"Hull_{idx}\")\n");
    });
    let full = format!("[gd_scene format=3]\n\n{sub_res}{nodes_s}");
    Ok((full.into_bytes(), st))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::{load, Fmt, Up};

    fn scene() -> ExpScene {
        let bbox = Rc::new(crate::geom::make_box([1.0, 2.0, 3.0]));
        let mats = vec![
            ExpMat { name: "bright green".into(), base: [0.2, 0.7, 0.3, 1.0], rough: 0.25, metal: 0.0, emit: [0.0; 3], transm: 0.0, blend: false, mask: false, nearest: false, img: [None; 4], pbr: PbrExt::default() },
            ExpMat { name: "lâmpada".into(), base: [1.0, 1.0, 1.0, 0.5], rough: 0.6, metal: 0.4, emit: [4.0, 2.0, 0.0], transm: 0.0, blend: true, mask: false, nearest: false, img: [Some(0), None, None, None], pbr: PbrExt::default() }, // pt-ok: non-ASCII name
        ];
        let img = ImgSrc::Rgba { w: 2, h: 2, rgba: Rc::new(vec![255; 16]) };
        ExpScene {
            objs: vec![
                ExpObj { name: "a".into(), parts: vec![(bbox.clone(), 0)], xf: vec![Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0))] },
                // mirrored in X: the triangle order must flip in the baked formats
                ExpObj { name: "b c".into(), parts: vec![(bbox, 1)], xf: vec![Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)), Mat4::from_translation(Vec3::Z * 10.0)] },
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

    /// Expected baked triangles: (positions, normal from the corner order).
    fn expected_tris(sc: &ExpScene) -> Vec<[Vec3; 3]> {
        let mut v = Vec::new();
        baked(sc, |_, _, vs, t| {
            for tr in t {
                v.push(tr.map(|c| Vec3::from(vs[c as usize].pos)));
            }
        });
        v
    }

    #[test]
    fn principled_layers_become_gltf_extensions() {
        let mut sc = scene();
        sc.mats[0].transm = 0.5;
        sc.mats[0].pbr = PbrExt {
            ior: 1.6,
            coat: 0.8,
            coat_rough: 0.1,
            sheen: 0.5,
            sheen_tint: [1.0, 0.6, 0.4],
            spec_tint: [0.9, 0.9, 1.0],
            aniso: 0.4,
            thin_film: 380.0,
            dispersion: 0.2,
        };
        let d = tmpdir("glb_pbr");
        let p = d.join("x.glb").to_string_lossy().to_string();
        let (files, _) = write(&p, &sc).unwrap();
        let bytes = &files.iter().find(|f| f.0 == p).unwrap().1;
        let rep = validate_glb(bytes).unwrap();
        assert_eq!(rep["ok"], json!(true), "{rep}");
        // the JSON chunk follows the 12-byte header and the 8-byte chunk header
        let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&bytes[20..20 + n]).unwrap();
        let ex = &doc["materials"][0]["extensions"];
        assert_eq!(ex["KHR_materials_ior"]["ior"], json!(1.6f32));
        assert_eq!(ex["KHR_materials_clearcoat"]["clearcoatFactor"], json!(0.8f32));
        assert_eq!(ex["KHR_materials_sheen"]["sheenColorFactor"], json!([0.5f32, 0.3f32, 0.2f32]));
        assert_eq!(ex["KHR_materials_specular"]["specularColorFactor"], json!([0.9f32, 0.9f32, 1.0f32]));
        assert_eq!(ex["KHR_materials_anisotropy"]["anisotropyStrength"], json!(0.4f32));
        assert_eq!(ex["KHR_materials_iridescence"]["iridescenceThicknessMaximum"], json!(380.0f32));
        assert!(ex.get("KHR_materials_dispersion").is_none(), "dispersion needs a volume thickness glTF can't get");
        // the neutral material writes none of them, and they are optional for readers
        assert!(doc["materials"][1]["extensions"].get("KHR_materials_ior").is_none());
        let used: Vec<&str> = doc["extensionsUsed"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
        assert!(used.contains(&"KHR_materials_clearcoat") && used.contains(&"KHR_materials_iridescence"), "{used:?}");
        assert!(doc.get("extensionsRequired").is_none());
        // a format without these layers says so
        let lost = lossy("obj", &sc);
        let l0 = lost.iter().find(|m| m["material"] == "bright green").unwrap();
        for f in ["ior", "clearcoat", "sheen", "specular_tint", "anisotropy", "thin_film", "dispersion"] {
            assert!(l0["lost"].as_array().unwrap().iter().any(|v| v == f), "obj must report {f} as lost: {l0}");
        }
        assert_eq!(lossy("glb", &sc), vec![json!({"material": "bright green", "lost": ["dispersion"]})]);
        // dispersion and the real IOR 1.45 count only for glass
        let opaque = PbrExt { dispersion: 0.3, ..PbrExt::default() };
        assert!(opaque.features(0.0).is_empty());
        assert_eq!(opaque.features(1.0), vec!["ior", "dispersion"]);
        assert_eq!(opaque.gltf_extensions(1.0), vec![("KHR_materials_ior", json!({"ior": 1.45f32}))]);
    }

    #[test]
    fn glb_is_valid_and_read_back() {
        let sc = scene();
        let d = tmpdir("glb");
        let p = d.join("x.glb").to_string_lossy().to_string();
        let (files, st) = write(&p, &sc).unwrap();
        save(&files);
        assert_eq!((st.objects, st.triangles), (2, 36));
        // gltf validates the structure (alignment, accessors, indices)
        let (doc, _, imgs) = gltf::import(&p).unwrap();
        assert_eq!(doc.nodes().count(), 4, "3 copies + root");
        assert_eq!(doc.meshes().count(), 2);
        assert_eq!(imgs.len(), 1);
        assert_eq!(doc.extensions_used().collect::<Vec<_>>(), vec!["KHR_materials_emissive_strength"]);
        assert_eq!(doc.extensions_required().count(), 0);
        let m = doc.materials().nth(1).unwrap();
        assert_eq!(m.alpha_mode(), gltf::material::AlphaMode::Blend);
        assert_eq!(m.emissive_factor(), [1.0, 0.5, 0.0]);
        assert!((m.pbr_metallic_roughness().metallic_factor() - 0.4).abs() < 1e-6);
        // read back by our loader (Y-up → Z-up): back to the world positions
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
    fn lossy_reports_only_used_features_the_format_drops() {
        let sc = scene();
        assert!(lossy("glb", &sc).is_empty());
        let obj = lossy("obj", &sc);
        // "lâmpada" uses blend + color map + emission, all kept by MTL; nothing to report  // pt-ok: material name
        assert!(obj.is_empty(), "{obj:?}");
        let stl = lossy("stl", &sc);
        assert_eq!(stl.len(), 2);
        let lamp = stl.iter().find(|v| v["material"] != "bright green").unwrap();
        let lost: Vec<&str> = lamp["lost"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
        for f in ["alpha", "metallic", "emission", "alpha_blend", "color_map"] {
            assert!(lost.contains(&f), "{f} missing in {lost:?}");
        }
    }

    #[test]
    fn obj_ply_stl_round_trip_through_the_importer() {
        let sc = scene();
        let exp = expected_tris(&sc);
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
                    assert!(c[k].distance(e[k]) < 1e-5, "{ext}: face {f} corner {k}: {} ≠ {}", c[k], e[k]);
                }
                // the face normal points out of the box (right order even when mirrored)
                let center = (e[0] + e[1] + e[2]) / 3.0;
                let bbox = if f < 12 { Vec3::new(5.0, 0.0, 0.0) } else if f < 24 { Vec3::ZERO } else { Vec3::Z * 10.0 };
                assert!(m.face_normal(f).dot(center - bbox) > 0.0, "{ext}: face {f} facing inwards");
            }
            if fmt == Fmt::Obj {
                // MTL: the importer reads the same values back
                assert_eq!(im.mat_names, vec!["bright_green.0", "lâmpada.1"]); // pt-ok: non-ASCII name
                let (a, b) = (&im.mats[0], &im.mats[1]);
                assert_eq!(a.base, [0.2, 0.7, 0.3, 1.0]);
                assert!((a.rough - 0.25).abs() < 1e-5 && a.metal == 0.0);
                assert!((b.rough - 0.6).abs() < 1e-5 && (b.metal - 0.4).abs() < 1e-6 && b.base[3] == 0.5 && b.alpha_blend);
                assert_eq!(b.emit, [4.0, 2.0, 0.0]);
                assert_eq!(b.base_tex, Some(0), "map_Kd written alongside and read back");
                // UV comes back the same (origin at the top)
                assert_eq!(m.corner_uv.len(), 108);
            }
        }
    }

    /// Needs a GPU: `cargo test --release -- --ignored`.
    #[test]
    #[ignore]
    fn world_exports_the_frame_state() {
        let sc: crate::scene::Scene = serde_json::from_str(
            r#"{"width": 32, "height": 32, "materials": {"m": {"base": [0.2, 0.4, 0.6], "rough": 0.3}, "lamp": {"emit": [1, 1, 1], "emit_k": 5}},
                "objects": [
                  {"name": "parent", "kind": "empty", "loc": [10, 0, 0], "rot": [0, 0, 1.5707964]},
                  {"name": "child", "kind": "mesh", "parent": 0, "mesh": {"prim": "box", "size": [1, 1, 1]}, "loc": [1, 0, 0], "mat": "m",
                   "modifiers": [{"type": "subdivision", "levels": 1}]},
                  {"name": "hidden", "kind": "mesh", "mesh": {"prim": "box", "size": [1, 1, 1]}},
                  {"name": "proto", "kind": "mesh", "mesh": {"prim": "plane", "size": [1, 1]}, "mat": "lamp", "hide": true},
                  {"name": "copies", "kind": "instance", "of": 3, "grid": [2, 1, 1], "spacing": [3, 1, 1], "loc": [0, 0, 5]},
                  {"name": "rain", "kind": "rain", "drops": [[0, 0, 1, 1, 1]]}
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
        assert_eq!(names, vec!["child", "copies"], "hidden ones (hidden, proto) and rain are left out");
        assert!(warns.iter().any(|w| w.contains("rain")));
        // child: parent moved to the origin at frame 2, rotated 90°: local (1, 0, 0) → (0, 1, 0)
        let f = &es.objs[0];
        assert!(f.xf[0].transform_point3(Vec3::ZERO).distance(Vec3::new(0.0, 1.0, 0.0)) < 1e-5);
        assert_eq!(f.parts[0].0.i.len() / 3, 6 * 4 * 2, "subdivision applied");
        assert_eq!(es.mats[f.parts[0].1].base, [0.2, 0.4, 0.6, 1.0]);
        // copies: instance object matrix (z = 5) × position of each copy (x = ±1.5)
        let c = &es.objs[1];
        let p: Vec<Vec3> = c.xf.iter().map(|m| m.transform_point3(Vec3::ZERO)).collect();
        assert_eq!(p.len(), 2);
        assert!(p[0].distance(Vec3::new(-1.5, 0.0, 5.0)) < 1e-5 && p[1].distance(Vec3::new(1.5, 0.0, 5.0)) < 1e-5, "{p:?}");
        assert_eq!(es.mats[c.parts[0].1].emit, [5.0, 5.0, 5.0]);
    }

    #[test]
    fn unknown_extension_and_empty_are_errors() {
        assert!(write("x.fbx", &scene()).is_err());
        let empty = ExpScene { objs: vec![ExpObj { name: "v".into(), parts: vec![(Rc::new(MeshData::default()), 0)], xf: vec![Mat4::IDENTITY] }], mats: scene().mats, imgs: vec![] };
        for e in ["glb", "obj", "ply", "stl"] {
            assert!(write(&format!("x.{e}"), &empty).is_err(), "{e}");
        }
    }

    #[test]
    fn exports_3mf_64b_aligned_usdz_and_quantized_glb() {
        let sc = scene();
        // 1. 3MF contains a ZIP header and a model XML in millimeters
        let (f3, st3) = write("out.3mf", &sc).unwrap();
        assert!(st3.triangles > 0);
        assert!(f3[0].1.starts_with(b"PK\x03\x04"));
        let as_str = String::from_utf8_lossy(&f3[0].1);
        assert!(as_str.contains("unit=\"millimeter\""));

        // 2. USDZ is a ZIP STORE with the `scene.usda` data start aligned to 64 bytes
        let (fu, stu) = write("out.usdz", &sc).unwrap();
        assert!(stu.triangles > 0);
        let z = &fu[0].1;
        assert!(z.starts_with(b"PK\x03\x04"));
        let name_len = u16::from_le_bytes([z[26], z[27]]) as usize;
        let extra_len = u16::from_le_bytes([z[28], z[29]]) as usize;
        let data_start = 30 + name_len + extra_len;
        assert_eq!(data_start % 64, 0, "USDZ data_start={data_start} is not a multiple of 64");
        assert!(z[data_start..].starts_with(b"#usda 1.0"));

        // 3. Quantized GLB (KHR_mesh_quantization i16 pos + i8 nrm + u16 uv) is smaller than default and passes validate_glb
        let (fq, _) = write_opts("out_q.glb", &sc, true).unwrap();
        let (fnorm, _) = write_opts("out_n.glb", &sc, false).unwrap();
        assert!(fq[0].1.len() < fnorm[0].1.len(), "quantized GLB should be smaller");
        let glb_txt = String::from_utf8_lossy(&fq[0].1);
        assert!(glb_txt.contains("KHR_mesh_quantization"));
        let vq = validate_glb(&fq[0].1).unwrap();
        assert_eq!(vq["ok"], true, "validate_glb quantized failed: {vq}");
        let vn = validate_glb(&fnorm[0].1).unwrap();
        assert_eq!(vn["ok"], true, "validate_glb standard failed: {vn}");

        // 4. Robotics & Game Engines: MJCF, URDF, Godot .tscn and UsdPhysics in .usda
        let (fmj, _) = write("robot.xml", &sc).unwrap();
        assert!(String::from_utf8_lossy(&fmj[0].1).contains("<mujoco"));
        assert!(String::from_utf8_lossy(&fmj[0].1).contains("fullinertia="));

        let (fur, _) = write("robot.urdf", &sc).unwrap();
        assert!(String::from_utf8_lossy(&fur[0].1).contains("<robot"));
        assert!(String::from_utf8_lossy(&fur[0].1).contains("ixx="));

        let (fgd, _) = write("level.tscn", &sc).unwrap();
        assert!(String::from_utf8_lossy(&fgd[0].1).contains("ConvexPolygonShape3D"));

        let (fusd, _) = write("scene.usda", &sc).unwrap();
        assert!(String::from_utf8_lossy(&fusd[0].1).contains("PhysicsMassAPI"));
    }
}
