//! Geometry: primitives identical to Blender's, GLB import (Y-up → Z-up like Blender's importer), grass and text.
use glam::{Mat4, Vec2, Vec3};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub nrm: [f32; 3],
    pub uv: [f32; 2],
    /// Blender's "Generated" coordinate (0..1 in the object's box)
    pub gen: [f32; 3],
    /// "Object" coordinate (object local space, before any static merge)
    pub opos: [f32; 3],
}

#[derive(Clone, Default)]
pub struct MeshData {
    pub v: Vec<Vertex>,
    pub i: Vec<u32>,
}

impl MeshData {
    /// Appends a vertex (position, normal, UV) and returns its index.
    pub fn push_vertex(&mut self, p: Vec3, n: Vec3, uv: Vec2) -> u32 {
        self.push(p, n, uv)
    }

    fn push(&mut self, p: Vec3, n: Vec3, uv: Vec2) -> u32 {
        self.v.push(Vertex { pos: p.into(), nrm: n.into(), uv: uv.into(), gen: [0.0; 3], opos: p.into() });
        (self.v.len() - 1) as u32
    }
    pub fn finish_gen(mut self) -> Self {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for v in &self.v {
            lo = lo.min(v.pos.into());
            hi = hi.max(v.pos.into());
        }
        let d = (hi - lo).max(Vec3::splat(1e-6));
        for v in &mut self.v {
            v.gen = ((Vec3::from(v.pos) - lo) / d).into();
            v.uv[1] = 1.0 - v.uv[1]; // Blender UV (origin at the bottom) → texture (origin at the top)
        }
        self
    }
    pub fn transformed(&self, m: &Mat4) -> MeshData {
        let nm = glam::Mat3::from_mat4(*m).inverse().transpose();
        let v = self
            .v
            .iter()
            .map(|v| Vertex {
                pos: m.transform_point3(v.pos.into()).into(),
                nrm: (nm * Vec3::from(v.nrm)).normalize_or_zero().into(),
                ..*v
            })
            .collect();
        MeshData { v, i: self.i.clone() }
    }
    pub fn append(&mut self, o: &MeshData) {
        let b = self.v.len() as u32;
        self.v.extend_from_slice(&o.v);
        self.i.extend(o.i.iter().map(|x| x + b));
    }
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for v in &self.v {
            lo = lo.min(v.pos.into());
            hi = hi.max(v.pos.into());
        }
        (lo, hi)
    }
}

pub fn quad(md: &mut MeshData, p: [Vec3; 4], n: Vec3, uv: [Vec2; 4]) {
    let a = md.push(p[0], n, uv[0]);
    let b = md.push(p[1], n, uv[1]);
    let c = md.push(p[2], n, uv[2]);
    let d = md.push(p[3], n, uv[3]);
    md.i.extend_from_slice(&[a, b, c, a, c, d]);
}

const UV4: [Vec2; 4] = [Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0)];

pub fn make_box(s: [f32; 3]) -> MeshData {
    let h = Vec3::from(s) * 0.5;
    let mut md = MeshData::default();
    let faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (-Vec3::X, -Vec3::Y, Vec3::Z),
        (Vec3::Y, -Vec3::X, Vec3::Z),
        (-Vec3::Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (-Vec3::Z, Vec3::X, -Vec3::Y),
    ];
    for (n, u, v) in faces {
        let c = n * h;
        let uu = u * h;
        let vv = v * h;
        quad(&mut md, [c - uu - vv, c + uu - vv, c + uu + vv, c - uu + vv], n, UV4);
    }
    md.finish_gen()
}

pub fn make_plane(s: [f32; 2]) -> MeshData {
    let (x, y) = (s[0] * 0.5, s[1] * 0.5);
    let mut md = MeshData::default();
    quad(&mut md, [Vec3::new(-x, -y, 0.0), Vec3::new(x, -y, 0.0), Vec3::new(x, y, 0.0), Vec3::new(-x, y, 0.0)], Vec3::Z, UV4);
    md.finish_gen()
}

/// Blender's primitive_cone_add: radius r at the bottom (z=-h/2), r2 at the top, with caps.
pub fn make_cyl(r: f32, r2: f32, h: f32, v: u32) -> MeshData {
    let v = v.max(3);
    let mut md = MeshData::default();
    let hz = h * 0.5;
    let slope = (r - r2) / h.max(1e-6);
    for k in 0..v {
        let a0 = k as f32 / v as f32 * std::f32::consts::TAU;
        let a1 = (k + 1) as f32 / v as f32 * std::f32::consts::TAU;
        let (c0, s0, c1, s1) = (a0.cos(), a0.sin(), a1.cos(), a1.sin());
        let n0 = Vec3::new(c0, s0, slope).normalize();
        let n1 = Vec3::new(c1, s1, slope).normalize();
        let u0 = k as f32 / v as f32;
        let u1 = (k + 1) as f32 / v as f32;
        let a = md.push(Vec3::new(c0 * r, s0 * r, -hz), n0, Vec2::new(u0, 0.0));
        let b = md.push(Vec3::new(c1 * r, s1 * r, -hz), n1, Vec2::new(u1, 0.0));
        let c = md.push(Vec3::new(c1 * r2, s1 * r2, hz), n1, Vec2::new(u1, 1.0));
        let d = md.push(Vec3::new(c0 * r2, s0 * r2, hz), n0, Vec2::new(u0, 1.0));
        md.i.extend_from_slice(&[a, b, c, a, c, d]);
        for (rr, z, n) in [(r, -hz, -Vec3::Z), (r2, hz, Vec3::Z)] {
            if rr <= 1e-6 {
                continue;
            }
            let o = md.push(Vec3::new(0.0, 0.0, z), n, Vec2::splat(0.5));
            let p = md.push(Vec3::new(c0 * rr, s0 * rr, z), n, Vec2::new(0.5 + c0 * 0.5, 0.5 + s0 * 0.5));
            let q = md.push(Vec3::new(c1 * rr, s1 * rr, z), n, Vec2::new(0.5 + c1 * 0.5, 0.5 + s1 * 0.5));
            if n.z > 0.0 {
                md.i.extend_from_slice(&[o, p, q]);
            } else {
                md.i.extend_from_slice(&[o, q, p]);
            }
        }
    }
    md.finish_gen()
}

pub fn make_sphere(r: f32, segs: u32) -> MeshData {
    let segs = segs.max(4);
    let rings = (segs / 2).max(2);
    let mut md = MeshData::default();
    for y in 0..=rings {
        for x in 0..=segs {
            let u = x as f32 / segs as f32;
            let v = y as f32 / rings as f32;
            let th = u * std::f32::consts::TAU;
            let ph = v * std::f32::consts::PI;
            let n = Vec3::new(ph.sin() * th.cos(), ph.sin() * th.sin(), -ph.cos());
            md.push(n * r, n, Vec2::new(u, v));
        }
    }
    let w = segs + 1;
    for y in 0..rings {
        for x in 0..segs {
            let a = y * w + x;
            md.i.extend_from_slice(&[a, a + 1, a + w + 1, a, a + w + 1, a + w]);
        }
    }
    md.finish_gen()
}

/// Quad sphere (Blender 5.3 primitive): the six faces of the cube (−1..1) subdivided into `segs×segs` and projected
/// onto the sphere of radius `r`. The topology is all quads (two triangles per quad) and the poles have no triangle
/// fans — the preferred mesh for subdivision modeling.
pub fn make_quad_sphere(r: f32, segs: u32) -> MeshData {
    let segs = segs.max(1) as usize;
    let mut md = MeshData::default();
    let faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (-Vec3::X, -Vec3::Y, Vec3::Z),
        (Vec3::Y, -Vec3::X, Vec3::Z),
        (-Vec3::Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (-Vec3::Z, Vec3::X, -Vec3::Y),
    ];
    for (c, u_axis, v_axis) in faces {
        let base = md.v.len() as u32;
        for j in 0..=segs {
            for i in 0..=segs {
                let s = 2.0 * i as f32 / segs as f32 - 1.0;
                let t = 2.0 * j as f32 / segs as f32 - 1.0;
                let cube = c + u_axis * s + v_axis * t;
                let n = cube.normalize();
                md.push(n * r, n, Vec2::new(i as f32 / segs as f32, j as f32 / segs as f32));
            }
        }
        let w = segs as u32 + 1;
        for j in 0..segs as u32 {
            for i in 0..segs as u32 {
                let a = base + j * w + i;
                md.i.extend_from_slice(&[a, a + 1, a + w + 1, a, a + w + 1, a + w]);
            }
        }
    }
    md.finish_gen()
}

/// Procedural SDF rock with a network of planar fractures (joint-set fractures + fbm erosion, inspired by `loverocks`).
pub fn make_rock(radius: f32, seed: u32, detail: u32, fractures: u32) -> MeshData {
    let segs = (16 + detail.clamp(1, 5) * 8).min(64);
    let mut md = make_sphere(radius.max(0.02), segs);
    let mut st = seed.wrapping_mul(747796405).wrapping_add(2891336453);
    let mut next_f = || -> f32 {
        st = st.wrapping_mul(1664525).wrapping_add(1013904223);
        ((st >> 8) as f32) / ((1u32 << 24) as f32)
    };
    let n_planes = (fractures.clamp(1, 12) * 2) as usize;
    let mut planes: Vec<(Vec3, f32)> = Vec::with_capacity(n_planes);
    for _ in 0..n_planes {
        let z = next_f() * 2.0 - 1.0;
        let phi = next_f() * std::f32::consts::TAU;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let n = Vec3::new(r * phi.cos(), r * phi.sin(), z).normalize();
        let dist = radius * (0.58 + next_f() * 0.36);
        planes.push((n, dist));
    }
    let sx = 0.85 + next_f() * 0.45;
    let sy = 0.85 + next_f() * 0.45;
    let sz = 0.65 + next_f() * 0.45;

    for v in &mut md.v {
        let dir = Vec3::from(v.pos).normalize_or_zero();
        let mut r_hit = radius;
        for &(pn, pd) in &planes {
            let d = dir.dot(pn);
            if d > 0.15 {
                let plane_r = pd / d;
                let k = radius * 0.14;
                let h = ((k - (r_hit - plane_r).abs()).max(0.0)) / k;
                r_hit = r_hit.min(plane_r) - h * h * k * 0.25;
            }
        }
        let p = dir * 2.5 + Vec3::splat(seed as f32 * 0.17);
        let n1 = (p.x * 1.7 + p.y * 2.3).sin() * (p.z * 1.9 - p.x * 1.3).cos();
        let n2 = (p.x * 4.1 - p.z * 3.7).sin() * (p.y * 4.5 + p.x * 2.9).cos();
        let n3 = (p.y * 8.3 + p.z * 7.9).sin() * (p.x * 8.7 - p.y * 6.1).cos();
        let disp = 1.0 + 0.08 * n1 + 0.035 * n2 + 0.015 * n3;
        let mut pos = dir * (r_hit * disp);
        pos = Vec3::new(pos.x * sx, pos.y * sy, pos.z * sz);
        v.pos = pos.to_array();
        v.opos = pos.to_array();
    }
    let mut acc = vec![Vec3::ZERO; md.v.len()];
    for tri in md.i.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let pa = Vec3::from(md.v[a].pos);
        let pb = Vec3::from(md.v[b].pos);
        let pc = Vec3::from(md.v[c].pos);
        let fnrm = (pb - pa).cross(pc - pa);
        acc[a] += fnrm;
        acc[b] += fnrm;
        acc[c] += fnrm;
    }
    for (v, n) in md.v.iter_mut().zip(acc) {
        let nn = n.normalize_or_zero();
        v.nrm = if nn.length_squared() > 1e-6 { nn.to_array() } else { [0.0, 0.0, 1.0] };
    }
    md.finish_gen()
}

/// Raindrop (thin 4-sided cylinder) — instanced.
pub fn make_drop(r: f32, len: f32) -> MeshData {
    make_cyl(r, r, len, 4)
}

/// Grass: thin blades scattered on the plane (equivalent to Blender's particle "hair").
pub fn make_grass(size: [f32; 2], count: u32, length: f32, radius: f32, seed: u32) -> MeshData {
    let mut rng = Rng(0x9E3779B9 ^ seed.wrapping_mul(2654435761) ^ 0xABCD);
    let mut md = MeshData::default();
    for _ in 0..count {
        let x = (rng.f() - 0.5) * size[0];
        let y = (rng.f() - 0.5) * size[1];
        let len = length * (1.0 - 0.35 * rng.f());
        let a = rng.f() * std::f32::consts::TAU;
        let lean = Vec3::new((rng.f() - 0.5) * 0.5, (rng.f() - 0.5) * 0.5, 1.0).normalize();
        let side = Vec3::new(a.cos(), a.sin(), 0.0) * radius * 0.25; // Blender's hair radius is much thinner
        let root = Vec3::new(x, y, 0.0);
        let mid = root + lean * len * 0.55 + Vec3::new((rng.f() - 0.5) * 0.04, (rng.f() - 0.5) * 0.04, 0.0);
        let tip = mid + (lean + Vec3::new((rng.f() - 0.5) * 0.6, (rng.f() - 0.5) * 0.6, 0.0)).normalize() * len * 0.45;
        let n = side.cross(lean).normalize_or_zero();
        let n = if n.z < 0.0 { -n } else { n };
        let n = (n + Vec3::Z * 0.6).normalize();
        let i0 = md.push(root - side, n, Vec2::new(0.0, 0.0));
        let i1 = md.push(root + side, n, Vec2::new(1.0, 0.0));
        let i2 = md.push(mid + side * 0.6, n, Vec2::new(1.0, 0.55));
        let i3 = md.push(mid - side * 0.6, n, Vec2::new(0.0, 0.55));
        let i4 = md.push(tip, n, Vec2::new(0.5, 1.0));
        md.i.extend_from_slice(&[i0, i1, i2, i0, i2, i3, i3, i2, i4]);
    }
    md.finish_gen()
}

/// Multi-segment hair/fur strands: a ribbon tapering from root to tip with `curl` and `droop`.
pub fn make_hair(size: [f32; 2], count: u32, length: f32, radius: f32, segments: u32, curl: f32, droop: f32, seed: u32) -> MeshData {
    let mut rng = Rng(0x517CC1B7 ^ seed.wrapping_mul(2654435761) ^ 0xBEEF);
    let segs = segments.clamp(2, 16);
    let mut md = MeshData::default();
    for _ in 0..count.min(20000) {
        let rx = (rng.f() - 0.5) * size[0];
        let ry = (rng.f() - 0.5) * size[1];
        let len = length * (0.75 + 0.5 * rng.f());
        let phase = rng.f() * std::f32::consts::TAU;
        let lean = Vec3::new((rng.f() - 0.5) * 0.4, (rng.f() - 0.5) * 0.4, 1.0).normalize();
        let a = rng.f() * std::f32::consts::TAU;
        let side_dir = Vec3::new(a.cos(), a.sin(), 0.0);
        let mut p = Vec3::new(rx, ry, 0.0);
        let mut prev_l = 0u32;
        let mut prev_r = 0u32;
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            if s > 0 {
                let step = len / segs as f32;
                let ang = phase + u * std::f32::consts::TAU * 2.0;
                let c_off = Vec3::new(ang.cos(), ang.sin(), 0.0) * (curl * step * u);
                let dir = (lean + Vec3::new(0.0, 0.0, -droop * u * 1.5)).normalize_or_zero();
                p += dir * step + c_off;
            }
            let w = radius * (1.0 - 0.85 * u).max(0.0005);
            let n = (side_dir.cross(lean).normalize_or_zero() + Vec3::Z * 0.5).normalize_or_zero();
            let il = md.push(p - side_dir * w, n, Vec2::new(0.0, u));
            let ir = md.push(p + side_dir * w, n, Vec2::new(1.0, u));
            if s > 0 {
                md.i.extend_from_slice(&[prev_l, prev_r, ir, prev_l, ir, il]);
            }
            prev_l = il;
            prev_r = ir;
        }
    }
    md.finish_gen()
}

pub struct Rng(pub u32);
impl Rng {
    pub fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }
}

// ------------------------------------------------------------------ GLB
pub struct GlbImage {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
}
#[derive(Clone)]
pub struct GlbMat {
    pub base: [f32; 4],
    pub rough: f32,
    pub metal: f32,
    pub emit: [f32; 3],
    pub base_tex: Option<usize>,
    pub normal_tex: Option<usize>,
    pub mr_tex: Option<usize>,
    /// glTF occlusionTexture (R channel) and its strength; it darkens only the indirect light (raster engine)
    pub occ_tex: Option<usize>,
    pub occ_strength: f32,
    pub alpha_blend: bool,
    /// alphaMode MASK: cutout (Lampião alpha_test, cutoff 0.5)
    pub alpha_mask: bool,
    /// pixel-art texture with GL_NEAREST filtering (e.g. Blockbench / lampiao voxel)
    pub nearest: bool,
}
pub struct Glb {
    /// (mesh already Z-up, material index)
    pub prims: Vec<(MeshData, Option<usize>)>,
    pub mats: Vec<GlbMat>,
    pub images: Vec<GlbImage>,
    /// skeleton/animations (only if the file has them)
    pub rig: Option<crate::anim::Rig>,
}

/// Packs a glTF occlusion map into the red channel of the metal/roughness map (the ORM layout), so the
/// shader reads both from one texture: G and B come from `mr` (white without one), R from `occ` (nearest
/// sample when the two sizes differ).
pub fn orm_image(mr: Option<&GlbImage>, occ: &GlbImage) -> GlbImage {
    let (w, h) = mr.map(|m| (m.w, m.h)).unwrap_or((occ.w, occ.h));
    let mut rgba = mr.map(|m| m.rgba.clone()).unwrap_or_else(|| vec![255u8; (w * h) as usize * 4]);
    for y in 0..h {
        let sy = ((y as u64 * occ.h as u64) / h.max(1) as u64) as u32;
        for x in 0..w {
            let sx = ((x as u64 * occ.w as u64) / w.max(1) as u64) as u32;
            rgba[((y * w + x) * 4) as usize] = occ.rgba[((sy * occ.w + sx) * 4) as usize];
        }
    }
    GlbImage { w, h, rgba }
}

/// glTF Y-up → Blender Z-up: (x, y, z) → (x, -z, y)
pub fn y_to_z() -> Mat4 {
    Mat4::from_cols_array(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
}

pub fn load_glb(path: &str) -> anyhow::Result<Glb> {
    // a USD stage loads through the same model path, skeletons and SkelAnimations included
    let lower = path.to_ascii_lowercase();
    if [".usda", ".usdz", ".usd", ".usdc"].iter().any(|e| lower.ends_with(e)) {
        return crate::usd::load_glb(path);
    }
    let (doc, bufs, imgs) = gltf::import(path).map_err(|e| anyhow::anyhow!("{path}: {e}"))?;
    let images = imgs
        .into_iter()
        .map(|d| {
            use gltf::image::Format as F;
            let n = (d.width * d.height) as usize;
            let mut rgba = vec![255u8; n * 4];
            match d.format {
                F::R8G8B8A8 => rgba.copy_from_slice(&d.pixels),
                F::R8G8B8 => {
                    for k in 0..n {
                        rgba[k * 4..k * 4 + 3].copy_from_slice(&d.pixels[k * 3..k * 3 + 3]);
                    }
                }
                F::R8 => {
                    for k in 0..n {
                        let g = d.pixels[k];
                        rgba[k * 4] = g;
                        rgba[k * 4 + 1] = g;
                        rgba[k * 4 + 2] = g;
                    }
                }
                F::R8G8 => {
                    for k in 0..n {
                        rgba[k * 4] = d.pixels[k * 2];
                        rgba[k * 4 + 1] = d.pixels[k * 2 + 1];
                        rgba[k * 4 + 2] = 0;
                    }
                }
                _ => {}
            }
            GlbImage { w: d.width, h: d.height, rgba }
        })
        .collect();
    let mats = doc
        .materials()
        .map(|m| {
            let p = m.pbr_metallic_roughness();
            GlbMat {
                base: p.base_color_factor(),
                rough: p.roughness_factor(),
                metal: p.metallic_factor(),
                // KHR_materials_emissive_strength multiplies (emission above 1)
                emit: m.emissive_factor().map(|c| c * m.emissive_strength().unwrap_or(1.0)),
                base_tex: p.base_color_texture().map(|t| t.texture().source().index()),
                normal_tex: m.normal_texture().map(|t| t.texture().source().index()),
                mr_tex: p.metallic_roughness_texture().map(|t| t.texture().source().index()),
                // only on the first UV set, the one the loader reads
                occ_tex: m.occlusion_texture().filter(|t| t.tex_coord() == 0).map(|t| t.texture().source().index()),
                occ_strength: m.occlusion_texture().filter(|t| t.tex_coord() == 0).map(|t| t.strength().clamp(0.0, 1.0)).unwrap_or(0.0),
                alpha_blend: m.alpha_mode() == gltf::material::AlphaMode::Blend,
                alpha_mask: m.alpha_mode() == gltf::material::AlphaMode::Mask,
                nearest: p.base_color_texture().is_some_and(|t| t.texture().sampler().mag_filter() == Some(gltf::texture::MagFilter::Nearest)),
            }
        })
        .collect();
    let mut prims = Vec::new();
    let root = y_to_z();
    let scene = doc.default_scene().or_else(|| doc.scenes().next());
    fn walk(n: gltf::Node, parent: Mat4, bufs: &[gltf::buffer::Data], out: &mut Vec<(MeshData, Option<usize>)>, rp: &mut Vec<crate::anim::RigPrim>) {
        let m = parent * Mat4::from_cols_array_2d(&n.transform().matrix());
        if let Some(mesh) = n.mesh() {
            for p in mesh.primitives() {
                let r = p.reader(|b| Some(&bufs[b.index()]));
                let pos: Vec<[f32; 3]> = match r.read_positions() {
                    Some(x) => x.collect(),
                    None => continue,
                };
                let nrm: Vec<[f32; 3]> = r.read_normals().map(|x| x.collect()).unwrap_or_default();
                let uv: Vec<[f32; 2]> = r.read_tex_coords(0).map(|x| x.into_f32().collect()).unwrap_or_default();
                let idx: Vec<u32> = r.read_indices().map(|x| x.into_u32().collect()).unwrap_or_else(|| (0..pos.len() as u32).collect());
                let mut md = MeshData::default();
                for k in 0..pos.len() {
                    let p = Vec3::from(pos[k]);
                    let n = nrm.get(k).map(|x| Vec3::from(*x)).unwrap_or(Vec3::Z);
                    let t = uv.get(k).map(|x| Vec2::from(*x)).unwrap_or(Vec2::ZERO);
                    md.push(p, n, t);
                }
                md.i = idx;
                if nrm.is_empty() {
                    flat_normals(&mut md);
                }
                let joints: Vec<[u16; 4]> = r.read_joints(0).map(|x| x.into_u16().collect()).unwrap_or_default();
                let weights: Vec<[f32; 4]> = r.read_weights(0).map(|x| x.into_f32().collect()).unwrap_or_default();
                let skin = if joints.len() == md.v.len() && weights.len() == md.v.len() { n.skin().map(|s| s.index()) } else { None };
                let mut morph_pos = Vec::new();
                let mut morph_nrm = Vec::new();
                for (tp, tn, _) in r.read_morph_targets() {
                    morph_pos.push(tp.map(|x| x.collect()).unwrap_or_default());
                    morph_nrm.push(tn.map(|x| x.collect()).unwrap_or_default());
                }
                let morph_default: Vec<f32> = mesh.weights().map(|w| w.to_vec()).unwrap_or_default();
                let morph_names: Vec<String> = mesh
                    .extras()
                    .as_ref()
                    .and_then(|e| serde_json::from_str::<serde_json::Value>(e.get()).ok())
                    .and_then(|v| v.get("targetNames").cloned())
                    .and_then(|v| serde_json::from_value(v).ok())
                    .unwrap_or_default();
                rp.push(crate::anim::RigPrim { node: n.index(), skin, verts: md.v.clone(), joints, weights, morph_pos, morph_nrm, morph_default, morph_names });
                out.push((md.transformed(&m), p.material().index()));
            }
        }
        for c in n.children() {
            walk(c, m, bufs, out, rp);
        }
    }
    let mut rprims = Vec::new();
    if let Some(s) = scene {
        for n in s.nodes() {
            walk(n, root, &bufs, &mut prims, &mut rprims);
        }
    }
    let mut rig = crate::anim::load(&doc, &bufs, root);
    // Generated: box of the whole model (the flame mask uses the model height)
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for (md, _) in &prims {
        let (a, b) = md.bounds();
        lo = lo.min(a);
        hi = hi.max(b);
    }
    let d = (hi - lo).max(Vec3::splat(1e-6));
    for (md, _) in &mut prims {
        for v in &mut md.v {
            v.gen = ((Vec3::from(v.pos) - lo) / d).into();
            v.opos = v.pos;
        }
    }
    if let Some(r) = rig.as_mut() {
        for (k, rpm) in rprims.iter_mut().enumerate() {
            for (a, b) in rpm.verts.iter_mut().zip(&prims[k].0.v) {
                a.gen = b.gen;
                a.uv = b.uv;
            }
        }
        r.prims = rprims;
    }
    Ok(Glb { prims, mats, images, rig })
}

fn flat_normals(md: &mut MeshData) {
    let mut acc = vec![Vec3::ZERO; md.v.len()];
    for t in md.i.chunks(3) {
        if t.len() < 3 {
            break;
        }
        let (a, b, c) = (Vec3::from(md.v[t[0] as usize].pos), Vec3::from(md.v[t[1] as usize].pos), Vec3::from(md.v[t[2] as usize].pos));
        let n = (b - a).cross(c - a);
        for &k in t {
            acc[k as usize] += n;
        }
    }
    for (v, n) in md.v.iter_mut().zip(acc) {
        v.nrm = n.normalize_or_zero().into();
    }
}

// ------------------------------------------------------------------ text (letters rasterized into a texture on a plane)
pub struct TextImage {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
    /// plane size in meters and center offset
    pub size: [f32; 2],
    pub offset: [f32; 2],
}

pub fn default_fonts() -> Vec<String> {
    vec![
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf".into(),
        "/System/Library/Fonts/Supplemental/Arial.ttf".into(),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf".into(),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf".into(),
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf".into(),
    ]
}

pub fn render_text(body: &str, size_m: f32, font: Option<&str>, align_x: &str, align_y: &str) -> anyhow::Result<TextImage> {
    use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
    let mut cands: Vec<String> = font.map(|f| vec![f.to_string()]).unwrap_or_default();
    cands.extend(default_fonts());
    let data = cands
        .iter()
        .find_map(|p| std::fs::read(p).ok())
        .ok_or_else(|| anyhow::anyhow!("no font found (pass \"font\")"))?;
    let f = FontVec::try_from_vec(data)?;
    let px = 160.0f32;
    let sf = f.as_scaled(PxScale::from(px));
    let pad = 8.0;
    let mut x = 0.0f32;
    let mut glyphs = Vec::new();
    let mut prev = None;
    for ch in body.chars() {
        let id = sf.glyph_id(ch);
        if let Some(p) = prev {
            x += sf.kern(p, id);
        }
        glyphs.push(id.with_scale_and_position(PxScale::from(px), ab_glyph::point(pad + x, pad + sf.ascent())));
        x += sf.h_advance(id);
        prev = Some(id);
    }
    let w = (x + pad * 2.0).ceil().max(4.0) as u32;
    let h = (sf.ascent() - sf.descent() + pad * 2.0).ceil() as u32;
    let mut a = vec![0f32; (w * h) as usize];
    for g in glyphs {
        if let Some(o) = f.outline_glyph(g) {
            let bb = o.px_bounds();
            o.draw(|gx, gy, c| {
                let xx = gx as i32 + bb.min.x as i32;
                let yy = gy as i32 + bb.min.y as i32;
                if xx >= 0 && yy >= 0 && (xx as u32) < w && (yy as u32) < h {
                    let k = (yy as u32 * w + xx as u32) as usize;
                    a[k] = (a[k] + c).min(1.0);
                }
            });
        }
    }
    let mut rgba = vec![255u8; (w * h * 4) as usize];
    for (k, v) in a.iter().enumerate() {
        rgba[k * 4 + 3] = (v * 255.0) as u8;
    }
    // Blender: `size` = font height (in m) ~ ascent-descent distance at the px size
    let m_per_px = size_m / (sf.ascent() - sf.descent());
    let (wm, hm) = (w as f32 * m_per_px, h as f32 * m_per_px);
    let ox = match align_x {
        "LEFT" => wm * 0.5 - pad * m_per_px,
        "RIGHT" => -wm * 0.5 + pad * m_per_px,
        _ => 0.0,
    };
    let base_from_center = (pad + sf.ascent()) * m_per_px - hm * 0.5; // baseline below the center
    let oy = match align_y {
        "CENTER" => 0.0,
        "TOP" => -hm * 0.5 + pad * m_per_px,
        _ => base_from_center,
    };
    Ok(TextImage { w, h, rgba, size: [wm, hm], offset: [ox, oy] })
}

/// Where each character of `body` starts along the text's x axis (m, from the object's origin), laid out exactly as
/// `render_text` does (same font, kerning, padding and `align_x`), and where a one-character `CENTER`-aligned text of
/// it must sit to land on the same pixels (pen + half its own plane − padding): `(char, pen, centre)` in metres, so
/// one-character texts rebuild the whole line (`split` text) and turn about their own middle.
pub fn text_pen_positions(body: &str, size_m: f32, font: Option<&str>, align_x: &str) -> anyhow::Result<Vec<(char, f32, f32)>> {
    use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
    let mut cands: Vec<String> = font.map(|f| vec![f.to_string()]).unwrap_or_default();
    cands.extend(default_fonts());
    let data = cands.iter().find_map(|p| std::fs::read(p).ok()).ok_or_else(|| anyhow::anyhow!("no font found (pass \"font\")"))?;
    let f = FontVec::try_from_vec(data)?;
    let px = 160.0f32;
    let sf = f.as_scaled(PxScale::from(px));
    let pad = 8.0;
    let mut x = 0.0f32;
    let mut pens = Vec::new();
    let mut prev = None;
    for ch in body.chars() {
        let id = sf.glyph_id(ch);
        if let Some(p) = prev {
            x += sf.kern(p, id);
        }
        let adv = sf.h_advance(id);
        let wk = (adv + pad * 2.0).ceil().max(4.0);
        pens.push((ch, x, wk * 0.5 - pad));
        x += adv;
        prev = Some(id);
    }
    let w = (x + pad * 2.0).ceil().max(4.0);
    let m_per_px = size_m / (sf.ascent() - sf.descent());
    // pen start of the line relative to the origin, per alignment (see render_text's plane offset)
    let start = match align_x {
        "LEFT" => 0.0,
        "RIGHT" => 2.0 * pad - w,
        _ => pad - w * 0.5,
    };
    Ok(pens.into_iter().map(|(c, x, half)| (c, (start + x) * m_per_px, (start + x + half) * m_per_px)).collect())
}

/// Raw mesh exported by the Blender bridge (see Prim::Raw).
pub fn load_raw(path: &str) -> anyhow::Result<MeshData> {
    let b = std::fs::read(path)?;
    anyhow::ensure!(b.len() >= 8, "file too short");
    let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let f = |o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let (nv, ni) = (u(0) as usize, u(4) as usize);
    anyhow::ensure!(b.len() >= 8 + nv * 32 + ni * 4, "size does not match");
    let mut md = MeshData::default();
    for k in 0..nv {
        let o = 8 + k * 32;
        md.push(Vec3::new(f(o), f(o + 4), f(o + 8)), Vec3::new(f(o + 12), f(o + 16), f(o + 20)), Vec2::new(f(o + 24), f(o + 28)));
    }
    let o = 8 + nv * 32;
    md.i = (0..ni).map(|k| u(o + k * 4)).collect();
    // "generated" (0..1 box), like the primitives
    let (lo, hi) = md.bounds();
    let d = (hi - lo).max(Vec3::splat(1e-6));
    for v in &mut md.v {
        v.gen = ((Vec3::from(v.pos) - lo) / d).into();
        v.opos = v.pos;
    }
    Ok(md)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quad_sphere_has_quad_topology_and_constant_radius() {
        let md = make_quad_sphere(2.0, 3);
        // 6 faces × 3×3 quads × 2 triangles; vertices shared within a face
        assert_eq!(md.i.len(), 6 * 9 * 2 * 3);
        assert_eq!(md.v.len(), 6 * 4 * 4);
        for v in &md.v {
            assert!((Vec3::from(v.pos).length() - 2.0).abs() < 1e-4, "radius {}", Vec3::from(v.pos).length());
            assert!((Vec3::from(v.nrm).length() - 1.0).abs() < 1e-4);
        }
        // the 8 corners of the projected cube sit at |each axis| = r/√3; since vertices are not shared
        // between faces, each corner appears in the 3 faces that touch it (24 instances)
        let d = 2.0 / 3f32.sqrt();
        let corners = md.v.iter().filter(|v| {
            Vec3::from(v.pos).abs().distance(Vec3::splat(d)) < 1e-3
        }).count();
        assert_eq!(corners, 24);
        assert!(md.i.iter().all(|&i| (i as usize) < md.v.len()));
        // no pole fans: no vertex is shared by more than 4 quads (degree ≤ 4+1 per face)
        let mut deg = vec![0u32; md.v.len()];
        for tri in md.i.chunks_exact(3) {
            for &k in tri {
                deg[k as usize] += 1;
            }
        }
        assert!(deg.iter().all(|&d| d <= 6), "max degree {}", deg.iter().max().unwrap());
    }

    #[test]
    fn orm_image_packs_occlusion_into_red() {
        let mr = GlbImage { w: 2, h: 1, rgba: vec![9, 100, 50, 255, 9, 200, 60, 255] };
        let occ = GlbImage { w: 1, h: 1, rgba: vec![40, 0, 0, 255] };
        let orm = orm_image(Some(&mr), &occ);
        assert_eq!((orm.w, orm.h), (2, 1));
        assert_eq!(orm.rgba, vec![40, 100, 50, 255, 40, 200, 60, 255]);
        // without a metal/roughness map, G and B stay white so the material factors are untouched
        let alone = orm_image(None, &occ);
        assert_eq!(alone.rgba, vec![40, 255, 255, 255]);
    }
}
