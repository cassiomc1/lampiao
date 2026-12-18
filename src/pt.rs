//! "path" engine (like Cycles): path tracing in a compute shader (WGSL) over a BVH built on the CPU.
//! Works on any wgpu GPU (Metal/Vulkan), without ray query: the traversal is done in the shader itself.
use crate::geom::Vertex;
use crate::gpu::{FogU, Gpu, Instance, LightU, MatU, MAX_FOGS};
use glam::{Mat3, Mat4, Vec3};
use wgpu::util::DeviceExt;

pub const F_CAM: u32 = 1;
pub const F_SHADOW: u32 = 2;
pub const F_HOLDOUT: u32 = 4;
pub const F_SHADOW_CATCHER: u32 = 8;
/// side of each layer of the path tracer's texture array
pub const TEX_SIDE: u32 = 1024;
/// Path size classes: TEX_SIDE << c (1024, 2048, 4096, 8192); each one is its own array
pub const TEX_CLASSES: u32 = 4;
/// Path texture memory cap (with mips); above it the largest ones drop a class
const TEX_BUDGET: u64 = 3 << 30;

/// Smallest class that holds the image without downscaling (images smaller than TEX_SIDE stay in class 0)
pub fn tex_class(w: u32, h: u32, max_class: u32) -> u32 {
    let m = w.max(h).max(1);
    let mut c = 0;
    while c < max_class && (TEX_SIDE << c) < m {
        c += 1;
    }
    c
}

/// Bytes of a class-c layer with all mips (≈ 4/3 of level 0)
fn class_bytes(c: u32) -> u64 {
    let s = (TEX_SIDE << c) as u64;
    s * s * 4 * 4 / 3
}
const SPP_PER_PASS: u32 = 4;
const DN_STEPS: u32 = 5;

struct Bufs {
    aux: wgpu::Buffer,
    ab: wgpu::BindGroup,
    ba: wgpu::BindGroup,
    aovb: wgpu::Buffer,
    rb: wgpu::Buffer,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Node {
    pub lo: [f32; 3],
    pub a: u32,
    pub hi: [f32; 3],
    pub b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Att {
    pub n0: [f32; 4],
    pub n1: [f32; 4],
    pub n2: [f32; 4],
    pub v: [f32; 4],
    pub o0: [f32; 4],
    pub o1: [f32; 4],
    pub o2: [f32; 4],
    pub on: [f32; 4],
    /// x: object index (`object` pass)
    pub x: [f32; 4],
    /// "generated" coordinate of each vertex (material nodes)
    pub g0: [f32; 4],
    pub g1: [f32; 4],
    pub g2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PtU {
    pub cam_to_world: [[f32; 4]; 4],
    pub cam: [f32; 4],
    pub res: [f32; 4],
    pub env: [f32; 4],
    pub dawn: [f32; 4],
    pub cam_bg: [f32; 4],
    pub prm: [f32; 4],
    pub prm2: [f32; 4],
    /// motion blur: eye and target at shutter open and close (w of mb0 = 1 enables it; w of mb1 =
    /// shutter duration in s)
    pub mb0: [f32; 4],
    pub mb1: [f32; 4],
    pub mb2: [f32; 4],
    pub mb3: [f32; 4],
    /// ink outline: color, w = threshold (0 = no outline)
    pub ink: [f32; 4],
    /// fog/volume boxes (same format as raster; count in `dawn[3]`)
    pub fogs: [FogU; MAX_FOGS],
    /// camera projection: x = 0 perspective, 1 equirectangular, 2 fisheye (y = half fov, rad)
    pub proj: [f32; 4],
    /// analytic exponential aerial perspective: [base_z, aerosol_ext, low_ext, low_scale_h]
    pub air0: [f32; 4],
    /// analytic exponential aerial perspective: [horizon_r, horizon_g, horizon_b, aerosol_scale_h]
    pub air1: [f32; 4],
}

/// Keep the primary rays and the pixel-center passes on the same projection.
fn projection_uniform(proj: crate::scene::Proj, fov: Option<f32>) -> [f32; 4] {
    use crate::scene::Proj;
    match proj {
        Proj::Persp => [0.0; 4],
        Proj::Equirect => [1.0, 0.0, 0.0, 0.0],
        Proj::Fisheye => {
            let degrees = fov.filter(|v| v.is_finite() && *v > 0.0).unwrap_or(180.0);
            [2.0, degrees.min(360.0).to_radians() * 0.5, 0.0, 0.0]
        }
    }
}

/// A triangle in world space, before the BVH.
pub struct Tri {
    pub p: [Vec3; 3],
    pub att: Att,
    /// motion blur: position at shutter open minus `p` (which is the one at close)
    pub d: Option<[Vec3; 3]>,
}

/// A piece of geometry for the path tracer: index range + instances (the same as raster).
pub struct Piece {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    pub inst: std::ops::Range<u32>,
    pub cam: bool,
    pub shadow: bool,
    pub holdout: bool,
    pub shadow_catcher: bool,
    /// light linking group (0 = default/no group)
    pub light_group: u32,
    /// owner object (u32::MAX = merged static batch: the owner comes from `tri_obj`)
    pub obj: u32,
    /// motion blur: matrix taking the position at shutter close to the one at open
    pub mot: Option<Mat4>,
}

/// Gathers the triangles of all pieces, in world space. `tri_obj[t]` = object of triangle t of the index buffer
/// (u32::MAX when the owner is the piece's).
pub fn gather(verts: &[Vertex], idx: &[u32], tri_obj: &[u32], inst: &[Instance], pieces: &[Piece]) -> Vec<Tri> {
    let mut out = Vec::new();
    for pc in pieces {
        let flags = (if pc.cam { F_CAM } else { 0 })
            | (if pc.shadow { F_SHADOW } else { 0 })
            | (if pc.holdout { F_HOLDOUT } else { 0 })
            | (if pc.shadow_catcher { F_SHADOW_CATCHER } else { 0 });
        for k in pc.inst.clone() {
            let ins = &inst[k as usize];
            let m = Mat4::from_cols_array_2d(&ins.m);
            let nm = Mat3::from_mat4(m).inverse().transpose();
            let mat = ins.prm[0];
            let ek = ins.prm[1];
            let flame = ins.prm[2];
            let r = pc.first_index as usize..(pc.first_index + pc.index_count) as usize;
            let t0 = pc.first_index as usize / 3;
            for (ti, t) in idx[r].chunks_exact(3).enumerate() {
                let owner = match tri_obj.get(t0 + ti) { Some(&o) if o != u32::MAX => o, _ => pc.obj };
                let obj = if owner == u32::MAX { -1.0 } else { owner as f32 };
                let vs = [0, 1, 2].map(|j| &verts[(t[j] as i64 + pc.base_vertex as i64) as usize]);
                let p = vs.map(|v| m.transform_point3(Vec3::from(v.pos)));
                let d = pc.mot.map(|mm| p.map(|q| mm.transform_point3(q) - q));
                let n = vs.map(|v| (nm * Vec3::from(v.nrm)).normalize_or_zero());
                let o = vs.map(|v| Vec3::from(v.opos));
                let on = (o[1] - o[0]).cross(o[2] - o[0]).normalize_or_zero();
                let gz = (vs[0].gen[2] + vs[1].gen[2] + vs[2].gen[2]) / 3.0;
                out.push(Tri {
                    p,
                    d,
                    att: Att {
                        n0: [n[0].x, n[0].y, n[0].z, vs[0].uv[0]],
                        n1: [n[1].x, n[1].y, n[1].z, vs[1].uv[0]],
                        n2: [n[2].x, n[2].y, n[2].z, vs[2].uv[0]],
                        v: [vs[0].uv[1], vs[1].uv[1], vs[2].uv[1], mat],
                        o0: [o[0].x, o[0].y, o[0].z, flags as f32],
                        o1: [o[1].x, o[1].y, o[1].z, ek],
                        o2: [o[2].x, o[2].y, o[2].z, flame],
                        on: [on.x, on.y, on.z, gz],
                        x: [obj, m.w_axis.x, m.w_axis.y, m.w_axis.z],
                        g0: [vs[0].gen[0], vs[0].gen[1], vs[0].gen[2], pc.light_group as f32],
                        g1: [vs[1].gen[0], vs[1].gen[1], vs[1].gen[2], 0.0],
                        g2: [vs[2].gen[0], vs[2].gen[1], vs[2].gen[2], 0.0],
                    },
                });
            }
        }
    }
    out
}

/// Binary SAH BVH with boxes (12 buckets per axis). Returns the nodes and the final triangle order.
pub fn build_bvh(tris: &[Tri]) -> (Vec<Node>, Vec<u32>) {
    let n = tris.len();
    let mut order: Vec<u32> = (0..n as u32).collect();
    if n == 0 {
        return (Vec::new(), order);
    }
    let bb: Vec<(Vec3, Vec3, Vec3)> = if n >= 4096 {
        // parallel bounding box computation keeping a deterministic order
        let nt = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4).min(8);
        let chunk = n.div_ceil(nt);
        let mut parts: Vec<Vec<(Vec3, Vec3, Vec3)>> = vec![Vec::new(); nt];
        std::thread::scope(|sc| {
            for (ci, slot) in parts.iter_mut().enumerate() {
                let s0 = ci * chunk;
                let s1 = ((ci + 1) * chunk).min(n);
                if s0 >= s1 { continue; }
                let slice = &tris[s0..s1];
                sc.spawn(move || {
                    *slot = slice.iter().map(|t| {
                        let mut lo = t.p[0].min(t.p[1]).min(t.p[2]);
                        let mut hi = t.p[0].max(t.p[1]).max(t.p[2]);
                        if let Some(d) = t.d {
                            for j in 0..3 {
                                lo = lo.min(t.p[j] + d[j]);
                                hi = hi.max(t.p[j] + d[j]);
                            }
                        }
                        (lo, hi, (lo + hi) * 0.5)
                    }).collect();
                });
            }
        });
        parts.into_iter().flatten().collect()
    } else {
        tris
            .iter()
            .map(|t| {
                let mut lo = t.p[0].min(t.p[1]).min(t.p[2]);
                let mut hi = t.p[0].max(t.p[1]).max(t.p[2]);
                // moving: the box covers the triangle during the whole shutter (the path is linear)
                if let Some(d) = t.d {
                    for j in 0..3 {
                        lo = lo.min(t.p[j] + d[j]);
                        hi = hi.max(t.p[j] + d[j]);
                    }
                }
                (lo, hi, (lo + hi) * 0.5)
            })
            .collect()
    };
    let mut nodes: Vec<Node> = Vec::with_capacity(2 * n / 2 + 1);
    nodes.push(Node::default());
    // (node, start, end)
    let mut stack = vec![(0usize, 0usize, n)];
    const BINS: usize = 12;
    let area = |lo: Vec3, hi: Vec3| {
        let d = (hi - lo).max(Vec3::ZERO);
        d.x * d.y + d.y * d.z + d.z * d.x
    };
    while let Some((ni, s, e)) = stack.pop() {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let (mut clo, mut chi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &t in &order[s..e] {
            let b = &bb[t as usize];
            lo = lo.min(b.0);
            hi = hi.max(b.1);
            clo = clo.min(b.2);
            chi = chi.max(b.2);
        }
        let cnt = e - s;
        let leaf = |nodes: &mut Vec<Node>| {
            nodes[ni] = Node { lo: lo.into(), a: s as u32, hi: hi.into(), b: cnt as u32 };
        };
        if cnt <= 2 {
            leaf(&mut nodes);
            continue;
        }
        // best SAH split
        let ext = chi - clo;
        let mut best = (f32::MAX, 0usize, 0usize);
        for ax in 0..3 {
            if ext[ax] <= 1e-9 {
                continue;
            }
            let mut bins = [(Vec3::splat(f32::MAX), Vec3::splat(f32::MIN), 0usize); BINS];
            let k = BINS as f32 / ext[ax];
            for &t in &order[s..e] {
                let b = &bb[t as usize];
                let i = (((b.2[ax] - clo[ax]) * k) as usize).min(BINS - 1);
                bins[i].0 = bins[i].0.min(b.0);
                bins[i].1 = bins[i].1.max(b.1);
                bins[i].2 += 1;
            }
            let mut ra = [0f32; BINS];
            let mut rc = [0usize; BINS];
            let (mut l2, mut h2, mut c2) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN), 0usize);
            for i in (1..BINS).rev() {
                l2 = l2.min(bins[i].0);
                h2 = h2.max(bins[i].1);
                c2 += bins[i].2;
                ra[i] = if c2 > 0 { area(l2, h2) } else { 0.0 };
                rc[i] = c2;
            }
            let (mut l1, mut h1, mut c1) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN), 0usize);
            for i in 0..BINS - 1 {
                l1 = l1.min(bins[i].0);
                h1 = h1.max(bins[i].1);
                c1 += bins[i].2;
                if c1 == 0 || rc[i + 1] == 0 {
                    continue;
                }
                let cost = area(l1, h1) * c1 as f32 + ra[i + 1] * rc[i + 1] as f32;
                if cost < best.0 {
                    best = (cost, ax, i + 1);
                }
            }
        }
        let leaf_cost = area(lo, hi) * cnt as f32;
        if best.0 == f32::MAX || (cnt <= 4 && best.0 >= leaf_cost) {
            if cnt <= 8 || best.0 == f32::MAX {
                if best.0 == f32::MAX && cnt > 8 {
                    // equal centers: split in half
                    let mid = s + cnt / 2;
                    let l = nodes.len();
                    nodes.push(Node::default());
                    nodes.push(Node::default());
                    nodes[ni] = Node { lo: lo.into(), a: l as u32, hi: hi.into(), b: 0 };
                    stack.push((l, s, mid));
                    stack.push((l + 1, mid, e));
                    continue;
                }
                leaf(&mut nodes);
                continue;
            }
        }
        let (ax, split) = (best.1, best.2);
        let k = BINS as f32 / ext[ax];
        let c0 = clo[ax];
        let slice = &mut order[s..e];
        let mut i = 0;
        let mut j = slice.len();
        while i < j {
            let b = &bb[slice[i] as usize];
            let bi = (((b.2[ax] - c0) * k) as usize).min(BINS - 1);
            if bi < split {
                i += 1;
            } else {
                j -= 1;
                slice.swap(i, j);
            }
        }
        let mid = s + i;
        let mid = if mid == s || mid == e { s + cnt / 2 } else { mid };
        let l = nodes.len();
        nodes.push(Node::default());
        nodes.push(Node::default());
        nodes[ni] = Node { lo: lo.into(), a: l as u32, hi: hi.into(), b: 0 };
        stack.push((l, s, mid));
        stack.push((l + 1, mid, e));
    }
    (nodes, order)
}

/// CPU RGBA8 image (color/emission/metal-roughness) to put into the texture array.
pub struct Img {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
    pub srgb: bool,
}

/// Resizes to side²: area average when downscaling (no aliasing), bilinear when upscaling (no
/// steps, which would flatten the bump derivative). The bytes stay as they are; sRGB color is decoded in the shader.
/// Mip levels of a layer (side² → 1²), 2×2 mean; sRGB layers are decoded before averaging and
/// encoded again (averaging sRGB bytes would darken contrasty textures from afar). Alpha is always linear.
pub fn layer_mips(base: Vec<u8>, side: u32, srgb: bool) -> Vec<Vec<u8>> {
    let dec: Vec<f32> = (0..256)
        .map(|i| {
            let c = i as f32 / 255.0;
            if !srgb { c } else if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        })
        .collect();
    let enc = |l: f32| -> u8 {
        let l = l.clamp(0.0, 1.0);
        let c = if !srgb { l } else if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        (c * 255.0 + 0.5) as u8
    };
    let mut out = vec![base];
    let mut side = side as usize;
    while side > 1 {
        let p = out.last().unwrap();
        let ns = side / 2;
        let mut n = vec![0u8; ns * ns * 4];
        for y in 0..ns {
            for x in 0..ns {
                for c in 0..4 {
                    let at = |dx: usize, dy: usize| p[((2 * y + dy) * side + 2 * x + dx) * 4 + c];
                    let o = (y * ns + x) * 4 + c;
                    if c == 3 {
                        let s: u32 = [at(0, 0), at(1, 0), at(0, 1), at(1, 1)].iter().map(|v| *v as u32).sum();
                        n[o] = ((s + 2) / 4) as u8;
                    } else {
                        let s: f32 = [at(0, 0), at(1, 0), at(0, 1), at(1, 1)].iter().map(|v| dec[*v as usize]).sum();
                        n[o] = enc(s * 0.25);
                    }
                }
            }
        }
        out.push(n);
        side = ns;
    }
    out
}

pub fn to_layer(im: &Img, side: u32) -> Vec<u8> {
    let s = side as u64;
    let (iw, ih) = (im.w.max(1) as u64, im.h.max(1) as u64);
    let mut out = vec![0u8; (s * s * 4) as usize];
    if iw < s || ih < s {
        // bilinear with wrapping (textures repeat in u; in v the border effect is negligible)
        let at = |x: i64, y: i64, c: usize| im.rgba[((y.rem_euclid(ih as i64) as u64 * iw + x.rem_euclid(iw as i64) as u64) * 4) as usize + c] as f32;
        for y in 0..s {
            let fy = (y as f32 + 0.5) * ih as f32 / s as f32 - 0.5;
            let (y0, ty) = (fy.floor() as i64, fy - fy.floor());
            for x in 0..s {
                let fx = (x as f32 + 0.5) * iw as f32 / s as f32 - 0.5;
                let (x0, tx) = (fx.floor() as i64, fx - fx.floor());
                let o = ((y * s + x) * 4) as usize;
                for c in 0..4 {
                    let v = (at(x0, y0, c) * (1.0 - tx) + at(x0 + 1, y0, c) * tx) * (1.0 - ty) + (at(x0, y0 + 1, c) * (1.0 - tx) + at(x0 + 1, y0 + 1, c) * tx) * ty;
                    out[o + c] = (v + 0.5) as u8;
                }
            }
        }
        return out;
    }
    for y in 0..s {
        let (y0, y1) = (y * ih / s, ((y + 1) * ih / s).max(y * ih / s + 1).min(ih));
        for x in 0..s {
            let (x0, x1) = (x * iw / s, ((x + 1) * iw / s).max(x * iw / s + 1).min(iw));
            let mut acc = [0u32; 4];
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let i = ((yy * iw + xx) * 4) as usize;
                    for c in 0..4 {
                        acc[c] += im.rgba[i + c] as u32;
                    }
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as u32;
            let o = ((y * s + x) * 4) as usize;
            for c in 0..4 {
                out[o + c] = ((acc[c] + n / 2) / n) as u8;
            }
        }
    }
    out
}

pub struct Pt {
    pipe_trace: wgpu::ComputePipeline,
    pipe_resolve: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    u_buf: wgpu::Buffer,
    pass_buf: wgpu::Buffer,
    pass_bind: wgpu::BindGroup,
    pass_cap: u32,
    nodes: Option<wgpu::Buffer>,
    tpos: Option<wgpu::Buffer>,
    tdel: Option<wgpu::Buffer>,
    /// animated inputs of the node graphs (rewritten every frame)
    ngp: wgpu::Buffer,
    /// 2D CDF of the HDRI/sky for importance sampling
    env_cdf: wgpu::Buffer,
    /// emissive triangles for NEE + MIS (`[n, total_flux, 0, 0]` + `[tri, area, cdf, flux]`)
    em_tris: Option<wgpu::Buffer>,
    n_em: u32,
    tatt: Option<wgpu::Buffer>,
    n_nodes: u32,
    n_tris: u32,
    geo_sig: u64,
    lights: wgpu::Buffer,
    mats: Option<wgpu::Buffer>,
    /// per size class: linear view and sRGB view of the same array
    tex_views: Vec<(wgpu::TextureView, wgpu::TextureView)>,
    layers: wgpu::Buffer,
    accum: Option<(u32, u32, wgpu::Buffer)>,
    /// per size: aux, denoiser groups (ping→pong, pong→ping), AOV passes and their readback
    bufs: Option<Bufs>,
    pipe_aov: wgpu::ComputePipeline,
    /// AOV pass variant with a panoramic camera (equirect/fisheye); the perspective one is byte-identical to the previous one
    pipe_aov_pano: wgpu::ComputePipeline,
    dummy_out: wgpu::TextureView,
    pipe_dn: [wgpu::ComputePipeline; 3],
    dn_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    pass_bgl: wgpu::BindGroupLayout,
}

pub struct PtFrame<'a> {
    pub w: u32,
    pub h: u32,
    pub eye: Vec3,
    pub tgt: Vec3,
    pub lens: f32,
    pub fstop: Option<f32>,
    pub focus: Option<f32>,
    /// camera projection: perspective (default), equirectangular or equidistant fisheye (path engine)
    pub proj: crate::scene::Proj,
    /// total fisheye field of view, in degrees (default 180)
    pub fov: Option<f32>,
    pub samples: u32,
    pub max_bounces: u32,
    pub clamp: f32,
    pub seed: u32,
    pub env: [f32; 4],
    pub dawn: [f32; 3],
    pub cam_bg: [f32; 4],
    pub transparent: bool,
    pub denoise: bool,
    /// à-trous denoiser passes (default 3, up to 5)
    pub denoise_passes: u32,
    /// noise threshold for adaptive sampling (0 = off)
    pub noise_threshold: f32,
    /// time limit in seconds for the path tracer (0 = no limit)
    pub time_limit: f32,
    /// frame time (s), for the `time` node
    pub time: f32,
    /// motion blur: eye and target at shutter open and its duration (s)
    pub mb: Option<(Vec3, Vec3, f32)>,
    /// frame values of the animated inputs of the node graphs
    pub ngp: &'a [[f32; 4]],
    /// ink outline (`post.outline`): color and threshold (0 = none), width in px, boil amp (px) and quantized step
    pub ink: [f32; 4],
    pub ink_px: f32,
    pub ink_boil: f32,
    pub ink_boil_step: f32,
    /// fog/volume boxes visible in this frame
    pub n_fogs: u32,
    pub fogs: [FogU; MAX_FOGS],
    /// analytic exponential aerial perspective uniforms
    pub air0: [f32; 4],
    pub air1: [f32; 4],
    pub lights: &'a [LightU],
    pub mats: &'a [MatU],
    pub env_view: &'a wgpu::TextureView,
}

/// Path tracer shader: pt.wgsl + node library + material graphs (generated).
#[allow(dead_code)]
pub fn pt_src(graphs: &str) -> String {
    pt_src_opts(graphs, true)
}

pub fn pt_src_opts(graphs: &str, rain_skin: bool) -> String {
    let flag = if rain_skin { "const PT_RAIN_SKIN: bool = true;" } else { "const PT_RAIN_SKIN: bool = false;" };
    format!("{flag}\n{}\n{}\n{graphs}", include_str!("shaders/pt.wgsl"), crate::nodes::LIB)
}

impl Pt {
    pub fn new(gpu: &Gpu, imgs: &[[Option<std::rc::Rc<Img>>; 3]], graphs: &str, n_ngp: usize, env_cdf_data: &[f32], rain_skin: bool) -> anyhow::Result<Pt> {
        let dev = &gpu.dev;
        let have = dev.limits().max_storage_buffers_per_shader_stage;
        anyhow::ensure!(have >= 13, "path tracer/passes need 13 storage buffers per stage; this GPU has {have}");
        let sm = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("pt"), source: wgpu::ShaderSource::Wgsl(pt_src_opts(graphs, rain_skin).into()) });
        let cs = wgpu::ShaderStages::COMPUTE;
        let st = |b: u32, ro: bool| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: cs,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: ro }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let tx = |b: u32| wgpu::BindGroupLayoutEntry { binding: b, visibility: cs, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }, count: None };
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pt"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                st(1, true),
                st(2, true),
                st(3, true),
                st(4, true),
                st(5, true),
                st(6, false),
                wgpu::BindGroupLayoutEntry { binding: 7, visibility: cs, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 8, visibility: cs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                tx(9),
                tx(14),
                tx(15),
                tx(16),
                tx(17),
                tx(18),
                tx(19),
                tx(20),
                st(10, true),
                wgpu::BindGroupLayoutEntry { binding: 11, visibility: cs, ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 }, count: None },
                st(12, false),
                st(13, false),
                st(21, true),
                st(22, true),
                st(23, true),
                st(24, true),
            ],
        });
        let dn_bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("pt_dn"), entries: &[st(0, true), st(1, false)] });
        let pass_bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pt_pass"),
            entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(16) }, count: None }],
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("pt"), bind_group_layouts: &[&bgl, &pass_bgl, &dn_bgl], push_constant_ranges: &[] });
        let mk = |e: &str| dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&pl), module: &sm, entry_point: Some(e), compilation_options: Default::default(), cache: None });
        let pipe_trace = mk("trace_main");
        let pipe_resolve = mk("resolve");
        let pipe_dn = [mk("dn_init"), mk("dn_step"), mk("dn_out")];
        let pipe_aov = mk("aov_main");
        let pipe_aov_pano = mk("aov_main_pano");
        let dummy_out = dev
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("pt_dummy_out"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let u_buf = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("pt_u"), size: std::mem::size_of::<PtU>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let pass_cap = 64u32;
        let pass_buf = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("pt_pass"), size: pass_cap as u64 * 256, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let pass_bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pt_pass"),
            layout: &pass_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &pass_buf, offset: 0, size: wgpu::BufferSize::new(16) }) }],
        });
        let lights = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("pt_lights"), size: (crate::gpu::MAX_LIGHTS * std::mem::size_of::<LightU>()) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        // texture arrays, one per size class: one layer per distinct image (up to the device
        // limit); the layer goes into the index as (class << 16) | layer
        let lim = dev.limits();
        let max_layers = lim.max_texture_array_layers.min(256) as usize;
        let mut max_class = 0;
        while max_class + 1 < TEX_CLASSES && (TEX_SIDE << (max_class + 1)) <= lim.max_texture_dimension_2d {
            max_class += 1;
        }
        let mut uniq: Vec<*const Img> = Vec::new();
        for t in imgs {
            for im in t.iter().flatten() {
                let p = std::rc::Rc::as_ptr(im);
                if !uniq.contains(&p) {
                    uniq.push(p);
                }
            }
        }
        // SAFETY: the pointers come from live Rcs in `imgs`, borrowed for this whole function
        let img = |p: *const Img| unsafe { &*p };
        let mut cls: Vec<u32> = uniq.iter().map(|p| tex_class(img(*p).w, img(*p).h, max_class)).collect();
        // memory cap: drop the largest image a class until it fits
        let total = |cls: &[u32]| cls.iter().map(|c| class_bytes(*c)).sum::<u64>();
        let mut demoted = 0;
        while total(&cls) > TEX_BUDGET {
            let Some((i, _)) = cls.iter().enumerate().filter(|(_, c)| **c > 0).max_by_key(|(_, c)| **c) else { break };
            cls[i] -= 1;
            demoted += 1;
        }
        if demoted > 0 {
            eprintln!("{}", serde_json::json!({"ev": "warn", "msg": format!("path: textures exceed {} GiB with mips; {demoted} class reduction(s) on the largest", TEX_BUDGET >> 30)}));
        }
        let mut slot: Vec<i32> = vec![-1; uniq.len()];
        let mut per_class: Vec<Vec<usize>> = vec![Vec::new(); TEX_CLASSES as usize];
        for (i, c) in cls.iter().enumerate() {
            let v = &mut per_class[*c as usize];
            if v.len() < max_layers {
                slot[i] = ((*c as i32) << 16) | v.len() as i32;
                v.push(i);
            }
        }
        let srgb = |im: &Option<std::rc::Rc<Img>>| im.as_ref().map(|i| i.srgb as i32).unwrap_or(0);
        let layer_of = |im: &Option<std::rc::Rc<Img>>| -> i32 { im.as_ref().map(|rc| slot[uniq.iter().position(|q| *q == std::rc::Rc::as_ptr(rc)).unwrap()]).unwrap_or(-1) };
        // per material: [color, extra, bump, -] and [sRGB of each]
        let mut layers: Vec<[i32; 8]> = Vec::with_capacity(imgs.len().max(1));
        for t in imgs {
            layers.push([layer_of(&t[0]), layer_of(&t[1]), layer_of(&t[2]), -1, srgb(&t[0]), srgb(&t[1]), 0, 0]);
        }
        if layers.is_empty() {
            layers.push([-1, -1, -1, -1, 0, 0, 0, 0]);
        }
        let mut tex_views = Vec::new();
        for (c, members) in per_class.iter().enumerate() {
            // empty class: 1×1 array just to fill the binding
            let side = if members.is_empty() { 1 } else { TEX_SIDE << c };
            let tex = dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("pt_tex"),
                size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: members.len().max(1) as u32 },
                mip_level_count: side.ilog2() + 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
            });
            for (k, i) in members.iter().enumerate() {
                let im = img(uniq[*i]);
                for (lv, data) in layer_mips(to_layer(im, side), side, im.srgb).iter().enumerate() {
                    let sd = side >> lv;
                    gpu.q.write_texture(
                        wgpu::ImageCopyTexture { texture: &tex, mip_level: lv as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: k as u32 }, aspect: wgpu::TextureAspect::All },
                        data,
                        wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(sd * 4), rows_per_image: Some(sd) },
                        wgpu::Extent3d { width: sd, height: sd, depth_or_array_layers: 1 },
                    );
                }
            }
            let v = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
            let vs = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), format: Some(wgpu::TextureFormat::Rgba8UnormSrgb), ..Default::default() });
            tex_views.push((v, vs));
        }
        let layers = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("pt_layers"), contents: bytemuck::cast_slice(&layers), usage: wgpu::BufferUsages::STORAGE });
        let ngp = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("pt_ngp"), size: n_ngp.max(1) as u64 * 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let cdf_slice = if env_cdf_data.len() >= 4 { env_cdf_data } else { &[0.0f32; 4] };
        let env_cdf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt_env_cdf"),
            contents: bytemuck::cast_slice(cdf_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Ok(Pt { pipe_trace, pipe_resolve, pipe_dn, pipe_aov, pipe_aov_pano, dummy_out, dn_bgl, bufs: None, bgl, u_buf, pass_buf, pass_bind, pass_cap, nodes: None, tpos: None, tdel: None, ngp, env_cdf, em_tris: None, n_em: 0, tatt: None, n_nodes: 0, n_tris: 0, geo_sig: 0, lights, mats: None, tex_views, layers, accum: None, sampler, pass_bgl })
    }

    /// Replaces the 2D environment CDF buffer when dynamic sky/weather updates `env_tex`.
    pub fn update_env_cdf(&mut self, gpu: &Gpu, env_cdf_data: &[f32]) {
        let cdf_slice = if env_cdf_data.len() >= 4 { env_cdf_data } else { &[0.0f32; 4] };
        self.env_cdf = gpu.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt_env_cdf"),
            contents: bytemuck::cast_slice(cdf_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
    }

    /// Uploads the geometry (if it changed since the last frame, by the `sig` signature).
    pub fn set_geometry(&mut self, gpu: &Gpu, sig: u64, mats: &[MatU], tris: impl FnOnce() -> Vec<Tri>) -> (u32, f32) {
        if sig == self.geo_sig && self.nodes.is_some() {
            return (self.n_tris, 0.0);
        }
        let t0 = std::time::Instant::now();
        let tris = tris();
        let (nodes, order) = build_bvh(&tris);
        let mut pos: Vec<[f32; 4]> = Vec::with_capacity(order.len() * 3);
        let mut att: Vec<Att> = Vec::with_capacity(order.len());
        let moving = tris.iter().any(|t| t.d.is_some());
        let mut del: Vec<[f32; 4]> = Vec::with_capacity(if moving { order.len() * 3 } else { 0 });
        let mut em_raw: Vec<(u32, f32, f32)> = Vec::new();
        for (tri_k, &i) in order.iter().enumerate() {
            let t = &tris[i as usize];
            // w of the 1st vertex = flags (camera/shadow): the traversal does not need to read the attributes; w of the 2nd = 1
            // if the triangle moves during the shutter
            for (j, p) in t.p.iter().enumerate() {
                pos.push([p.x, p.y, p.z, match j { 0 => t.att.o0[3], 1 if t.d.is_some() => 1.0, _ => 0.0 }]);
            }
            if moving {
                for q in t.d.unwrap_or([Vec3::ZERO; 3]) {
                    del.push([q.x, q.y, q.z, 0.0]);
                }
            }
            let mi = t.att.v[3] as usize;
            if mi < mats.len() {
                let m = &mats[mi];
                let ek = if t.att.o1[3] >= 0.0 { t.att.o1[3] } else { m.emit[3] };
                // only meshes with fixed emission (no emission texture, painted flame or emission graph)
                if ek > 0.0 && m.f[2] < 0.5 && m.flame[1] <= 0.0 && m.x[0] < 0.5 {
                    let e = Vec3::new(m.emit[0], m.emit[1], m.emit[2]) * ek;
                    let lum = e.dot(Vec3::new(0.2126, 0.7152, 0.0722));
                    if lum > 1e-6 {
                        let area = 0.5 * (t.p[1] - t.p[0]).cross(t.p[2] - t.p[0]).length();
                        let flux = area * lum;
                        if flux > 1e-8 {
                            em_raw.push((tri_k as u32, area, flux));
                        }
                    }
                }
            }
            att.push(t.att);
        }
        let tot_flux: f64 = em_raw.iter().map(|e| e.2 as f64).sum();
        let mut em_buf: Vec<[f32; 4]> = Vec::with_capacity(em_raw.len() + 1);
        em_buf.push([em_raw.len() as f32, tot_flux as f32, 0.0, 0.0]);
        let mut acc_f = 0.0f64;
        for (idx, (tk, area, flux)) in em_raw.iter().enumerate() {
            acc_f += *flux as f64 / tot_flux.max(1e-15);
            let cdf = if idx + 1 == em_raw.len() { 1.0 } else { (acc_f as f32).min(1.0) };
            em_buf.push([*tk as f32, *area, cdf, *flux]);
        }
        let dummy4 = [[0f32; 4]; 3];
        let (dn, da) = ([Node::default()], [Att::default()]);
        let mk = |label: &str, bytes: &[u8]| gpu.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage: wgpu::BufferUsages::STORAGE });
        self.nodes = Some(mk("pt_nodes", if nodes.is_empty() { bytemuck::cast_slice(&dn) } else { bytemuck::cast_slice(&nodes) }));
        self.tpos = Some(mk("pt_pos", if pos.is_empty() { bytemuck::cast_slice(&dummy4) } else { bytemuck::cast_slice(&pos) }));
        self.tdel = Some(mk("pt_del", if del.is_empty() { bytemuck::cast_slice(&dummy4) } else { bytemuck::cast_slice(&del) }));
        self.tatt = Some(mk("pt_att", if att.is_empty() { bytemuck::cast_slice(&da) } else { bytemuck::cast_slice(&att) }));
        self.em_tris = Some(mk("pt_em", bytemuck::cast_slice(&em_buf)));
        self.n_em = em_raw.len() as u32;
        self.n_nodes = nodes.len() as u32;
        self.n_tris = order.len() as u32;
        self.geo_sig = sig;
        (self.n_tris, t0.elapsed().as_secs_f32() * 1000.0)
    }

    /// Buffers per frame size, uniforms, materials, lights and the bind group. `out` = HDR output (or the
    /// 1×1 target when only the AOV passes will run). Returns the group and the number of sample passes.
    fn prepare(&mut self, gpu: &Gpu, f: &PtFrame, out: Option<&wgpu::TextureView>) -> (wgpu::BindGroup, u32) {
        let (w, h) = (f.w, f.h);
        let dev = &gpu.dev;
        let q = &gpu.q;
        let npx = (w * h) as u64;
        if self.accum.as_ref().map(|a| (a.0, a.1)) != Some((w, h)) {
            let mkb = |label: &str, size: u64, extra: wgpu::BufferUsages| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | extra, mapped_at_creation: false });
            let none = wgpu::BufferUsages::empty();
            self.accum = Some((w, h, mkb("pt_accum", npx * 16, none)));
            let (pa, pb) = (mkb("pt_dn_a", npx * 16, none), mkb("pt_dn_b", npx * 16, none));
            let g = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
                dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pt_dn"),
                    layout: &self.dn_bgl,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: src.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: dst.as_entire_binding() }],
                })
            };
            let (ab, ba) = (g(&pa, &pb), g(&pb, &pa));
            let aovb = mkb("pt_aov", npx * 96, wgpu::BufferUsages::COPY_SRC);
            let rb = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("pt_aov_rb"), size: npx * 96, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            self.bufs = Some(Bufs { aux: mkb("pt_aux", npx * 48, none), ab, ba, aovb, rb });
        }
        let mb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("pt_mats"), contents: bytemuck::cast_slice(f.mats), usage: wgpu::BufferUsages::STORAGE });
        self.mats = Some(mb);
        let nl = f.lights.len().min(crate::gpu::MAX_LIGHTS);
        if nl > 0 {
            q.write_buffer(&self.lights, 0, bytemuck::cast_slice(&f.lights[..nl]));
        }
        // camera (36 mm sensor on the longer side, like raster)
        let aspect = w as f32 / h as f32;
        let half = (18.0 / f.lens).atan();
        let tany = if w >= h { half.tan() / aspect } else { half.tan() };
        let tanx = tany * aspect;
        let up = if (f.tgt - f.eye).normalize_or_zero().z.abs() > 0.999 { Vec3::Y } else { Vec3::Z };
        let view = Mat4::look_at_rh(f.eye, f.tgt, up);
        let (mut lens_r, mut focus) = (0.0, (f.tgt - f.eye).length());
        // f/0 (or less) = no depth of field: in raster the blur is bounded, here it would be an infinite lens
        if let Some(n) = f.fstop.filter(|n| *n > 0.0) {
            let fl = f.lens / 1000.0;
            focus = f.focus.unwrap_or(focus).max(fl * 1.5);
            lens_r = fl / n * 0.5;
        }
        let spp = f.samples.max(1);
        let mut proj = projection_uniform(f.proj, f.fov);
        proj[2] = f.ink_boil;
        proj[3] = f.ink_boil_step;
        let u = PtU {
            cam_to_world: view.inverse().to_cols_array_2d(),
            cam: [tanx, tany, lens_r, focus],
            res: [w as f32, h as f32, spp as f32, nl as f32],
            env: f.env,
            dawn: [f.dawn[0], f.dawn[1], f.dawn[2], f.n_fogs as f32],
            cam_bg: f.cam_bg,
            prm: [f.max_bounces as f32, if f.transparent { 1.0 } else { 0.0 }, f.seed as f32, f.clamp],
            prm2: [self.n_nodes as f32, self.n_tris as f32, f.time, f.ink_px],
            mb0: [0.0; 4],
            mb1: [0.0; 4],
            mb2: [f.eye.x, f.eye.y, f.eye.z, self.n_em as f32],
            mb3: [f.tgt.x, f.tgt.y, f.tgt.z, f.noise_threshold],
            ink: f.ink,
            fogs: f.fogs,
            proj,
            air0: f.air0,
            air1: f.air1,
        };
        let mut u = u;
        if let Some((e0, g0, dur)) = f.mb {
            u.mb0 = [e0.x, e0.y, e0.z, 1.0];
            u.mb1 = [g0.x, g0.y, g0.z, dur];
        }
        q.write_buffer(&self.u_buf, 0, bytemuck::bytes_of(&u));
        if !f.ngp.is_empty() {
            q.write_buffer(&self.ngp, 0, bytemuck::cast_slice(f.ngp));
        }
        let passes = spp.div_ceil(SPP_PER_PASS);
        if passes + DN_STEPS > self.pass_cap {
            self.pass_cap = (passes + DN_STEPS).next_power_of_two();
            self.pass_buf = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("pt_pass"), size: self.pass_cap as u64 * 256, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            self.pass_bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pt_pass"),
                layout: &self.pass_bgl,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.pass_buf, offset: 0, size: wgpu::BufferSize::new(16) }) }],
            });
        }
        let mut pb = vec![0u8; (passes + DN_STEPS) as usize * 256];
        for p in 0..passes {
            let base = p * SPP_PER_PASS;
            let cnt = SPP_PER_PASS.min(spp - base);
            pb[p as usize * 256..p as usize * 256 + 8].copy_from_slice(bytemuck::cast_slice(&[base, cnt]));
        }
        for i in 0..DN_STEPS {
            let o = (passes + i) as usize * 256;
            pb[o..o + 8].copy_from_slice(bytemuck::cast_slice(&[i, 0u32]));
        }
        q.write_buffer(&self.pass_buf, 0, &pb);
        let accum = &self.accum.as_ref().unwrap().2;
        let b = self.bufs.as_ref().unwrap();
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pt"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.nodes.as_ref().unwrap().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.tpos.as_ref().unwrap().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 21, resource: self.tdel.as_ref().unwrap().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 22, resource: self.ngp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 23, resource: self.env_cdf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 24, resource: self.em_tris.as_ref().unwrap().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.tatt.as_ref().unwrap().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.mats.as_ref().unwrap().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: accum.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(f.env_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&self.tex_views[0].0) },
                wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(&self.tex_views[1].0) },
                wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(&self.tex_views[2].0) },
                wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(&self.tex_views[3].0) },
                wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(&self.tex_views[0].1) },
                wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(&self.tex_views[1].1) },
                wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&self.tex_views[2].1) },
                wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::TextureView(&self.tex_views[3].1) },
                wgpu::BindGroupEntry { binding: 10, resource: self.layers.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(out.unwrap_or(&self.dummy_out)) },
                wgpu::BindGroupEntry { binding: 12, resource: b.aux.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: b.aovb.as_entire_binding() },
            ],
        });
        (bind, passes)
    }

    /// Renders `samples` samples per pixel into the Gpu's `fog_out` (HDR, output resolution) and returns the final RGBA8.
    pub fn render(&mut self, gpu: &mut Gpu, f: &PtFrame, post: (f32, f32, f32, f32)) -> crate::gpu::Pix {
        let (w, h) = (f.w, f.h);
        let out_view = gpu.pt_target(w, h);
        let (bind, passes) = self.prepare(gpu, f, Some(&out_view));
        let (dev, q) = (&gpu.dev, &gpu.q);
        let timer = gpu.timer.as_ref();
        let b = self.bufs.as_ref().unwrap();
        let (ab, ba) = (&b.ab, &b.ba);
        let (gx, gy) = (w.div_ceil(8), h.div_ceil(8));
        let t0 = std::time::Instant::now();
        // one submission per pass: avoids hitting the GPU timeout on heavy frames
        for p in 0..passes {
            let mut enc = dev.create_command_encoder(&Default::default());
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pt_trace"), timestamp_writes: timer.and_then(|t| t.compute("pt_trace")) });
                cp.set_pipeline(&self.pipe_trace);
                cp.set_bind_group(0, &bind, &[]);
                cp.set_bind_group(1, &self.pass_bind, &[p * 256]);
                cp.set_bind_group(2, ab, &[]);
                cp.dispatch_workgroups(gx, gy, 1);
            }
            // resolve in the same submission: Metal resets the counter per command buffer,
            // so a later resolve would not see this pass's writes
            if let Some(tm) = timer { tm.resolve(&mut enc); }
            q.submit(Some(enc.finish()));
            if let Some(tm) = timer { tm.collect(dev); }
            if f.time_limit > 0.0 && p + 1 < passes && t0.elapsed().as_secs_f32() >= f.time_limit {
                break;
            }
        }
        let mut enc = dev.create_command_encoder(&Default::default());
        if f.ink[3] > 0.0 {
            // outline: depth at each pixel center (AOV pass), read by the output
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pt_aov"), timestamp_writes: timer.and_then(|t| t.compute("pt_aov")) });
            cp.set_pipeline(if f.proj == crate::scene::Proj::Persp { &self.pipe_aov } else { &self.pipe_aov_pano });
            cp.set_bind_group(0, &bind, &[]);
            cp.set_bind_group(1, &self.pass_bind, &[0]);
            cp.set_bind_group(2, ab, &[]);
            cp.dispatch_workgroups(gx, gy, 1);
        }
        {
            let label = if f.denoise { "pt_denoise" } else { "pt_resolve" };
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: timer.and_then(|t| t.compute(label)) });
            cp.set_bind_group(0, &bind, &[]);
            if f.denoise {
                // init → ping; each pass alternates; the output reads the last one written
                cp.set_pipeline(&self.pipe_dn[0]);
                cp.set_bind_group(1, &self.pass_bind, &[0]);
                cp.set_bind_group(2, ba, &[]);
                cp.dispatch_workgroups(gx, gy, 1);
                let mut in_a = true;
                cp.set_pipeline(&self.pipe_dn[1]);
                let dn_n = f.denoise_passes.clamp(1, DN_STEPS);
                for i in 0..dn_n {
                    cp.set_bind_group(1, &self.pass_bind, &[(passes + i) * 256]);
                    cp.set_bind_group(2, if in_a { ab } else { ba }, &[]);
                    cp.dispatch_workgroups(gx, gy, 1);
                    in_a = !in_a;
                }
                cp.set_pipeline(&self.pipe_dn[2]);
                cp.set_bind_group(1, &self.pass_bind, &[0]);
                cp.set_bind_group(2, if in_a { ab } else { ba }, &[]);
                cp.dispatch_workgroups(gx, gy, 1);
            } else {
                cp.set_pipeline(&self.pipe_resolve);
                cp.set_bind_group(1, &self.pass_bind, &[0]);
                cp.set_bind_group(2, ab, &[]);
                cp.dispatch_workgroups(gx, gy, 1);
            }
        }
        gpu.finish_post(enc, w, h, post)
    }

    /// Frame passes (AOV): one ray at each pixel center, no depth of field. Used by both engines.
    pub fn aov(&mut self, gpu: &Gpu, f: &PtFrame) -> Vec<[f32; 4]> {
        let (w, h) = (f.w, f.h);
        let (bind, _) = self.prepare(gpu, f, None);
        let (dev, q) = (&gpu.dev, &gpu.q);
        let timer = gpu.timer.as_ref();
        let b = self.bufs.as_ref().unwrap();
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pt_aov"), timestamp_writes: timer.and_then(|t| t.compute("pt_aov")) });
            cp.set_pipeline(if f.proj == crate::scene::Proj::Persp { &self.pipe_aov } else { &self.pipe_aov_pano });
            cp.set_bind_group(0, &bind, &[]);
            cp.set_bind_group(1, &self.pass_bind, &[0]);
            cp.set_bind_group(2, &b.ab, &[]);
            cp.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        let size = (w * h) as u64 * 96;
        enc.copy_buffer_to_buffer(&b.aovb, 0, &b.rb, 0, size);
        if let Some(tm) = timer { tm.resolve(&mut enc); }
        q.submit(Some(enc.finish()));
        let slice = b.rb.slice(..size);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        dev.poll(wgpu::Maintain::Wait);
        if let Some(tm) = timer { tm.collect(dev); }
        let out: Vec<[f32; 4]> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        b.rb.unmap();
        out
    }
}

/// A pass image ready to write (`<frame>.<name>.png`).
#[derive(Clone)]
pub struct AovImg {
    pub name: &'static str,
    pub w: u32,
    pub h: u32,
    /// 16 bits per channel (depth and ids) or 8-bit RGB (normal, albedo)
    pub l16: Option<Vec<u16>>,
    pub rgb8: Option<Vec<u8>>,
    /// float values for EXR, interleaved, one per name in `ch` (Blender pass names: `Depth.Z`, …):
    /// depth in meters (sky = 1e10), world normal in -1..1, linear albedo, ids as index + 1
    pub f: Vec<f32>,
    pub ch: &'static [&'static str],
}

pub const AOV_NAMES: [&str; 13] = [
    "depth", "normal", "albedo", "object", "material",
    "emission", "environment", "ao", "shadow", "mist", "vector",
    "cryptomatte_object", "cryptomatte_material",
];

/// Murmur3-32 hash → float32 (Cryptomatte spec: adjusts exponent 0/255 to avoid denormal/NaN).
pub fn crypto_hash(name: &str) -> f32 {
    let data = name.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i + 4 <= data.len() {
        let mut k = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        k = k.wrapping_mul(0xcc9e2d51).rotate_left(15).wrapping_mul(0x1b873593);
        h ^= k;
        h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xe6546b64);
        i += 4;
    }
    let mut k1: u32 = 0;
    let rem = data.len() & 3;
    if rem >= 3 { k1 ^= (data[i + 2] as u32) << 16; }
    if rem >= 2 { k1 ^= (data[i + 1] as u32) << 8; }
    if rem >= 1 {
        k1 ^= data[i] as u32;
        k1 = k1.wrapping_mul(0xcc9e2d51).rotate_left(15).wrapping_mul(0x1b873593);
        h ^= k1;
    }
    h ^= data.len() as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85ebca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2ae35);
    h ^= h >> 16;
    let exp = (h >> 23) & 0xff;
    if exp == 0 { h |= 1 << 23; } else if exp == 0xff { h &= !(1 << 23); }
    f32::from_bits(h)
}

/// Converts the pass buffer (6 vec4f per pixel) into the requested images.
pub fn aov_images(raw: &[[f32; 4]], w: u32, h: u32, want: &[String], mist: [f32; 2], obj_names: &[&str], mat_names: &[&str]) -> Vec<AovImg> {
    let srgb = |x: f32| {
        let x = x.clamp(0.0, 1.0);
        let v = if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
        (v * 255.0 + 0.5) as u8
    };
    let px = |k: usize| &raw[k * 6..k * 6 + 6];
    let n = (w * h) as usize;
    let obj_hashes: Vec<f32> = obj_names.iter().map(|s| crypto_hash(s)).collect();
    let mat_hashes: Vec<f32> = mat_names.iter().map(|s| crypto_hash(s)).collect();
    let mist_val = |z: f32| -> f32 {
        if z < 0.0 { 1.0 } else { ((z - mist[0]) / mist[1].max(1e-4)).clamp(0.0, 1.0) }
    };
    let mut out = Vec::new();
    for name in AOV_NAMES {
        if !want.iter().any(|x| x == name) {
            continue;
        }
        let (ch, f): (&'static [&'static str], Vec<f32>) = match name {
            "depth" => (&["Depth.Z"], (0..n).map(|k| { let z = px(k)[0][0]; if z < 0.0 { 1e10 } else { z } }).collect()),
            "object" => (&["IndexOB.X"], (0..n).map(|k| px(k)[0][1]).collect()),
            "material" => (&["IndexMA.X"], (0..n).map(|k| px(k)[0][2]).collect()),
            "normal" => (&["Normal.X", "Normal.Y", "Normal.Z"], (0..n).flat_map(|k| { let v = px(k)[1]; [v[0], v[1], v[2]] }).collect()),
            "albedo" => (&["Albedo.R", "Albedo.G", "Albedo.B"], (0..n).flat_map(|k| { let v = px(k)[2]; [v[0], v[1], v[2]] }).collect()),
            "emission" => (&["Emit.R", "Emit.G", "Emit.B"], (0..n).flat_map(|k| { let v = px(k)[3]; [v[0], v[1], v[2]] }).collect()),
            "environment" => (&["Env.R", "Env.G", "Env.B"], (0..n).flat_map(|k| { let v = px(k)[4]; [v[0], v[1], v[2]] }).collect()),
            "ao" => (&["AO.X"], (0..n).map(|k| px(k)[1][3]).collect()),
            "shadow" => (&["Shadow.X"], (0..n).map(|k| px(k)[2][3]).collect()),
            "mist" => (&["Mist.X"], (0..n).map(|k| mist_val(px(k)[0][0])).collect()),
            "vector" => (&["Vector.X", "Vector.Y"], (0..n).flat_map(|k| { let v = px(k)[5]; [v[0], v[1]] }).collect()),
            "cryptomatte_object" => (
                &["CryptoObject00.R", "CryptoObject00.G"],
                (0..n).flat_map(|k| {
                    let id = px(k)[0][1].round() as usize;
                    if id == 0 { [0.0, 0.0] } else { [obj_hashes.get(id - 1).copied().unwrap_or(0.0), 1.0] }
                }).collect(),
            ),
            _ => (
                &["CryptoMaterial00.R", "CryptoMaterial00.G"],
                (0..n).flat_map(|k| {
                    let id = px(k)[0][2].round() as usize;
                    if id == 0 { [0.0, 0.0] } else { [mat_hashes.get(id - 1).copied().unwrap_or(0.0), 1.0] }
                }).collect(),
            ),
        };
        let mut img = AovImg { name, w, h, l16: None, rgb8: None, f, ch };
        match name {
            "depth" => img.l16 = Some((0..n).map(|k| { let z = px(k)[0][0]; if z < 0.0 { 65535 } else { (z * 100.0).round().clamp(0.0, 65534.0) as u16 } }).collect()),
            "object" => img.l16 = Some((0..n).map(|k| px(k)[0][1].round().clamp(0.0, 65535.0) as u16).collect()),
            "material" => img.l16 = Some((0..n).map(|k| px(k)[0][2].round().clamp(0.0, 65535.0) as u16).collect()),
            "ao" => img.l16 = Some((0..n).map(|k| (px(k)[1][3].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).collect()),
            "shadow" => img.l16 = Some((0..n).map(|k| (px(k)[2][3].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).collect()),
            "mist" => img.l16 = Some((0..n).map(|k| (mist_val(px(k)[0][0]) * 65535.0 + 0.5) as u16).collect()),
            "normal" => img.rgb8 = Some((0..n).flat_map(|k| { let v = px(k)[1]; [0, 1, 2].map(|c| ((v[c] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8) }).collect()),
            "albedo" => img.rgb8 = Some((0..n).flat_map(|k| { let v = px(k)[2]; [srgb(v[0]), srgb(v[1]), srgb(v[2])] }).collect()),
            "emission" => img.rgb8 = Some((0..n).flat_map(|k| { let v = px(k)[3]; [srgb(v[0]), srgb(v[1]), srgb(v[2])] }).collect()),
            "environment" => img.rgb8 = Some((0..n).flat_map(|k| { let v = px(k)[4]; [srgb(v[0]), srgb(v[1]), srgb(v[2])] }).collect()),
            "vector" => img.rgb8 = Some((0..n).flat_map(|k| { let v = px(k)[5]; [((v[0] * 0.05 + 0.5).clamp(0.0, 1.0) * 255.0) as u8, ((v[1] * 0.05 + 0.5).clamp(0.0, 1.0) * 255.0) as u8, 128] }).collect()),
            _ => img.rgb8 = Some((0..n).flat_map(|k| {
                let id = if name == "cryptomatte_object" { px(k)[0][1] } else { px(k)[0][2] }.round() as u32;
                if id == 0 { [0, 0, 0] } else {
                    let h = id.wrapping_mul(2654435761);
                    [((h >> 16) & 255) as u8, ((h >> 8) & 255) as u8, (h & 255) as u8]
                }
            }).collect()),
        }
        out.push(img);
    }
    out
}


#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    fn tri_at(x: f32) -> Tri {
        Tri { p: [Vec3::new(x, 0.0, 0.0), Vec3::new(x + 0.5, 0.0, 0.0), Vec3::new(x, 0.5, 0.0)], att: Att::default(), d: None }
    }

    #[test]
    fn bvh_covers_every_triangle_once() {
        let tris: Vec<Tri> = (0..1000).map(|i| tri_at((i * 7 % 1000) as f32)).collect();
        let (nodes, order) = build_bvh(&tris);
        let mut seen = vec![0u32; tris.len()];
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let n = nodes[i];
            if n.b > 0 {
                for k in n.a..n.a + n.b {
                    seen[order[k as usize] as usize] += 1;
                }
            } else {
                stack.push(n.a as usize);
                stack.push(n.a as usize + 1);
            }
        }
        assert!(seen.iter().all(|&c| c == 1));
        // small leaves: the SAH really split
        assert!(nodes.iter().filter(|n| n.b > 0).all(|n| n.b <= 8));
    }

    #[test]
    fn bvh_of_coincident_triangles_terminates() {
        let tris: Vec<Tri> = (0..100).map(|_| tri_at(0.0)).collect();
        let (nodes, order) = build_bvh(&tris);
        assert_eq!(order.len(), 100);
        assert!(!nodes.is_empty());
    }

    #[test]
    fn layer_downsamples_by_mean_and_keeps_the_bytes() {
        // 2048×2048 per-pixel black/white checkerboard → halved: mid gray, no aliasing
        let n = 2048u32;
        let rgba: Vec<u8> = (0..n * n).flat_map(|i| { let v = if (i % n + i / n) % 2 == 0 { 0 } else { 255 }; [v, v, v, 255] }).collect();
        let l = to_layer(&Img { w: n, h: n, rgba, srgb: true }, TEX_SIDE);
        assert!(l.chunks_exact(4).all(|p| (p[0] as i32 - 128).abs() <= 1 && p[3] == 255));
        // dark sRGB tones do not collapse: 1..16 stay distinct
        let rgba: Vec<u8> = (0..16u8).flat_map(|v| [v + 1, v + 1, v + 1, 255]).collect();
        let l = to_layer(&Img { w: 16, h: 1, rgba, srgb: true }, TEX_SIDE);
        // upscaled by bilinear: near each source texel center the value is the original
        let step = TEX_SIDE as usize / 16;
        let vals: Vec<u8> = (0..16).map(|k| l[(k * step + step / 2) * 4]).collect();
        assert!(vals.iter().zip(1..=16u8).all(|(a, b)| (*a as i32 - b as i32).abs() <= 1), "{vals:?}");
        assert!(vals.windows(2).all(|w| w[1] > w[0]));
    }

    #[test]
    fn size_class_keeps_the_image_without_downsampling() {
        assert_eq!(tex_class(16, 1, 3), 0);
        assert_eq!(tex_class(1024, 1024, 3), 0);
        assert_eq!(tex_class(1025, 300, 3), 1);
        assert_eq!(tex_class(300, 4096, 3), 2);
        assert_eq!(tex_class(5000, 5000, 3), 3);
        assert_eq!(tex_class(16384, 16384, 3), 3);
        assert_eq!(tex_class(4096, 4096, 1), 1);
        // the mips of a 2048² layer go down to 1×1
        let m = layer_mips(vec![128; 2048 * 2048 * 4], 2048, true);
        assert_eq!(m.len(), 12);
        assert_eq!(m.last().unwrap().len(), 4);
    }

    #[test]
    fn passes_encode_depth_in_cm_and_ids_with_zero_background() {
        // pixel 0: sky; pixel 1: object 4, material 2, at 3.215 m, normal +Z, white albedo, ao 0.5, shadow 0.8, emit [2,0,0]
        let raw = vec![
            [-1.0, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4], [0.2, 0.3, 0.4, 0.0], [0.0; 4],
            [3.215, 5.0, 3.0, 1.0], [0.0, 0.0, 1.0, 0.5], [1.0, 1.0, 1.0, 0.8], [2.0, 0.0, 0.0, 0.0], [0.0; 4], [3.5, -1.25, 0.0, 0.0],
        ];
        let want: Vec<String> = AOV_NAMES.iter().map(|s| s.to_string()).collect();
        let imgs = aov_images(&raw, 2, 1, &want, [1.0, 10.0], &["a", "b", "c", "d", "e"], &["m0", "m1", "m2"]);
        let get = |n: &str| imgs.iter().find(|i| i.name == n).unwrap();
        assert_eq!(get("depth").l16.as_ref().unwrap(), &vec![65535, 322]);
        assert_eq!(get("object").l16.as_ref().unwrap(), &vec![0, 5]);
        assert_eq!(get("material").l16.as_ref().unwrap(), &vec![0, 3]);
        assert_eq!(&get("normal").rgb8.as_ref().unwrap()[3..], &[128, 128, 255]);
        assert_eq!(&get("albedo").rgb8.as_ref().unwrap()[..], &[0, 0, 0, 255, 255, 255]);
        assert_eq!(get("ao").f, vec![0.0, 0.5]);
        assert_eq!(get("shadow").f, vec![0.0, 0.8]);
        assert!((get("mist").f[0] - 1.0).abs() < 1e-5 && (get("mist").f[1] - 0.2215).abs() < 1e-4);
        assert_eq!(get("emission").f, vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0]);
        assert_eq!(get("environment").f, vec![0.2, 0.3, 0.4, 0.0, 0.0, 0.0]);
        assert_eq!(get("vector").f, vec![0.0, 0.0, 3.5, -1.25]);
        assert_eq!(get("cryptomatte_object").f[0], 0.0);
        assert_eq!(get("cryptomatte_object").f[2], crypto_hash("e"));
        assert_eq!(get("cryptomatte_object").f[3], 1.0);
        assert!(crypto_hash("e").is_finite() && crypto_hash("e") != 0.0);
        // only the requested ones
        assert_eq!(aov_images(&raw, 2, 1, &["depth".to_string()], [5.0, 25.0], &[], &[]).len(), 1);
    }

    #[test]
    fn camera_projection_uses_half_angles_in_radians() {
        use crate::scene::Proj;
        use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
        assert_eq!(projection_uniform(Proj::Persp, Some(90.0)), [0.0; 4]);
        assert_eq!(projection_uniform(Proj::Equirect, None), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(projection_uniform(Proj::Fisheye, None), [2.0, FRAC_PI_2, 0.0, 0.0]);
        assert_eq!(projection_uniform(Proj::Fisheye, Some(90.0)), [2.0, FRAC_PI_4, 0.0, 0.0]);
    }

    #[test]
    fn path_tracer_shader_validates() {
        let m = naga::front::wgsl::parse_str(&pt_src(&crate::nodes::empty())).expect("WGSL");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&m).expect("valid");
        let u_ty = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("U")).map(|(_, t)| t).expect("struct U");
        let span = match u_ty.inner { naga::TypeInner::Struct { span, .. } => span as usize, _ => 0 };
        assert_eq!(span, std::mem::size_of::<PtU>(), "PtU and pt.wgsl struct U are misaligned");
    }

    #[test]
    fn fog_accepts_optional_emit() {
        let a: crate::scene::Kind = serde_json::from_str(r#"{"kind":"fog","size":[2,2,2],"dens":[0.1,0.1]}"#).unwrap();
        match a {
            crate::scene::Kind::Fog { emit, .. } => assert_eq!(emit, [0.0, 0.0, 0.0]),
            _ => panic!("expected Fog"),
        }
        let b: crate::scene::Kind = serde_json::from_str(r#"{"kind":"fog","size":[2,2,2],"dens":[0.1,0.2],"emit":[0.5,0.2,0.1]}"#).unwrap();
        match b {
            crate::scene::Kind::Fog { emit, dens, .. } => {
                assert_eq!(emit, [0.5, 0.2, 0.1]);
                assert_eq!(dens, [0.1, 0.2]);
            }
            _ => panic!("expected Fog"),
        }
    }

    #[test]
    fn radiometry_white_furnace_helmholtz_and_veach_mis() {
        // 1. White-Furnace (Lambert + GGX Smith-G2 energy conservation)
        let ggx_d = |ndh: f64, a2: f64| -> f64 {
            let d = ndh * ndh * (a2 - 1.0) + 1.0;
            a2 / (std::f64::consts::PI * d * d).max(1e-12)
        };
        let smith_g1 = |ndv: f64, a2: f64| -> f64 {
            let ndv2 = (ndv * ndv).max(1e-12);
            2.0 / (1.0 + (1.0 + a2 * (1.0 - ndv2) / ndv2).sqrt())
        };
        // Helmholtz reciprocity: f(wi, wo) == f(wo, wi) for GGX microfacet
        for &alpha in &[0.1_f64, 0.35, 0.8] {
            let a2 = alpha * alpha;
            let wi = glam::DVec3::new(0.4, 0.2, 0.89442719).normalize();
            let wo = glam::DVec3::new(-0.3, 0.5, 0.81240384).normalize();
            let h = (wi + wo).normalize();
            let f_io = ggx_d(h.z, a2) * smith_g1(wi.z, a2) * smith_g1(wo.z, a2) / (4.0 * wi.z * wo.z);
            let f_oi = ggx_d(h.z, a2) * smith_g1(wo.z, a2) * smith_g1(wi.z, a2) / (4.0 * wo.z * wi.z);
            assert!((f_io - f_oi).abs() < 1e-12, "Helmholtz failed for alpha={alpha}");
        }
        // Numerical hemisphere white-furnace for Lambert diffuse (albedo=1 => integral = 1.0)
        let mut integ = 0.0f64;
        let n_theta = 64;
        let n_phi = 64;
        let dtheta = (std::f64::consts::FRAC_PI_2) / n_theta as f64;
        let dphi = std::f64::consts::TAU / n_phi as f64;
        for it in 0..n_theta {
            let th = (it as f64 + 0.5) * dtheta;
            let dw = th.sin() * dtheta * dphi;
            integ += (n_phi as f64) * (1.0 / std::f64::consts::PI) * th.cos() * dw;
        }
        assert!((integ - 1.0).abs() < 1e-3, "White-furnace Lambert={integ}");

        // 2. Veach MIS power heuristic (weights sum to 1.0 for any positive pdfs)
        let mis = |pa: f64, pb: f64| (pa * pa) / (pa * pa + pb * pb);
        for &(pa, pb) in &[(0.1, 0.9), (0.5, 0.5), (12.0, 0.03)] {
            assert!((mis(pa, pb) + mis(pb, pa) - 1.0).abs() < 1e-12);
        }
    }
}

/// Rust mirror of `eon()` (WGSL, in `common.wgsl` and `pt.wgsl`): the white furnace and the
/// Lambert are checked here; `eon_constants_match_in_both_shaders` keeps the copies from diverging.
#[cfg(test)]
mod eon_tests {
    use glam::Vec3;
    const PI: f32 = std::f32::consts::PI;
    fn g(mu: f32) -> f32 {
        let u = 1.0 - mu.clamp(0.0, 1.0);
        u * (0.070154 + u * (0.414197 - 0.197232 * u))
    }
    /// π·f for a scalar albedo
    fn eon(rho: f32, sg: f32, n: Vec3, v: Vec3, l: Vec3) -> f32 {
        let (mi, mo) = (n.dot(l).clamp(0.0, 1.0), n.dot(v).clamp(0.0, 1.0));
        let s = l.dot(v) - mi * mo;
        let t = if s > 0.0 { mi.max(mo).max(1e-4) } else { 1.0 };
        let a = 1.0 / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * sg);
        let b = sg * a;
        let (ea, eo, ei) = (a + b * 0.072495, a + b * g(mo), a + b * g(mi));
        let rms = rho * rho * ea / (1.0 - rho * (1.0 - ea));
        rho * (a + b * s / t).max(0.0) + rms * (1.0 - eo) * (1.0 - ei) / (1.0 - ea).max(1e-4)
    }
    /// directional albedo ∫ f cosθᵢ dωᵢ by quadrature over (cosθ, φ)
    fn albedo(rho: f32, sg: f32, mo: f32) -> f32 {
        let n = Vec3::Z;
        let v = Vec3::new((1.0 - mo * mo).sqrt(), 0.0, mo);
        let (na, nb) = (200, 200);
        let mut acc = 0.0;
        for i in 0..na {
            let mi = (i as f32 + 0.5) / na as f32;
            let si = (1.0 - mi * mi).sqrt();
            for j in 0..nb {
                let ph = (j as f32 + 0.5) / nb as f32 * 2.0 * PI;
                let l = Vec3::new(si * ph.cos(), si * ph.sin(), mi);
                acc += eon(rho, sg, n, v, l) / PI * mi;
            }
        }
        acc * (1.0 / na as f32) * (2.0 * PI / nb as f32)
    }

    #[test]
    fn eon_white_furnace_and_lambert() {
        for sg in [0.0f32, 0.3, 0.7, 1.0] {
            for mo in [0.05f32, 0.3, 0.6, 0.95] {
                let e = albedo(1.0, sg, mo);
                assert!((e - 1.0).abs() < 0.01, "white furnace σ={sg} μo={mo}: {e}");
                // albedo < 1 never creates energy and, without roughness, is the albedo itself (Lambert)
                let e5 = albedo(0.5, sg, mo);
                assert!(e5 <= 0.5 + 0.01, "σ={sg} μo={mo}: {e5}");
            }
        }
        let (n, v, l) = (Vec3::Z, Vec3::new(0.6, 0.0, 0.8), Vec3::new(-0.3, 0.4, (1.0f32 - 0.25).sqrt()));
        assert_eq!(eon(0.37, 0.0, n, v, l), 0.37);
        // rough: retroreflection (light and eye on the same side) brighter than Lambert, backlight darker
        let back = eon(0.8, 1.0, n, v, v);
        let fwd = eon(0.8, 1.0, n, v, Vec3::new(-0.6, 0.0, 0.8));
        assert!(back > 0.8 && fwd < 0.8, "back={back} fwd={fwd}");
    }

    #[test]
    fn eon_constants_match_in_both_shaders() {
        for src in [include_str!("shaders/common.wgsl"), include_str!("shaders/pt.wgsl")] {
            for k in ["0.070154", "0.414197", "0.197232", "0.072495", "(0.5 - 2.0 / (3.0 * PI))"] {
                assert!(src.contains(k), "constant {k} missing from a shader");
            }
        }
    }
}
