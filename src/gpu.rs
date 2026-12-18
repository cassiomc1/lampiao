//! wgpu renderer (Metal on Mac, Vulkan on Linux/Colab), windowless: shadows → main → sky+fog → bloom → AgX → JPEG.
use crate::geom::Vertex;
use glam::Mat4;
use std::cell::Cell;
use wgpu::util::DeviceExt;

pub const MAX_LIGHTS: usize = 64;
pub const MAX_FOGS: usize = 4;
pub const SHADOW_LAYERS: u32 = 40;
const BLOOM_LEVELS: u32 = 6;
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Bit depth of the final image.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Depth {
    /// display RGBA8 (JPEG, PNG)
    #[default]
    U8,
    /// display 16-bit RGBA (PNG16)
    U16,
    /// scene-linear float RGBA, before the display transform (EXR)
    F32,
}

/// Final image pixels, RGBA, w×h, no padding.
pub enum Pix {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

/// Extra target (PNG16/EXR), created only when requested.
struct HiTarget {
    key: (u32, u32, Depth),
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    buf: wgpu::Buffer,
    padded: u32,
}
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Instance {
    pub m: [[f32; 4]; 4],
    pub prm: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable, Debug)]
pub struct MatU {
    pub base: [f32; 4],
    pub emit: [f32; 4],
    pub p0: [f32; 4],
    pub p1: [f32; 4],
    pub tint: [f32; 4],
    pub plaster: [f32; 4],
    pub f: [f32; 4],
    pub flame: [f32; 4],
    pub g: [f32; 4],
    /// x: node graph id + 1 (0 = no graph), y: graph bump (m per unit of height)
    pub x: [f32; 4],
    /// Principled BSDF: [ior, coat, coat_rough, sheen]
    pub p2: [f32; 4],
    /// Principled BSDF: [sheen_tint.rgb, aniso]
    pub p3: [f32; 4],
    /// Principled BSDF: [spec_tint.rgb, thin_film_nm]
    pub p4: [f32; 4],
    /// Weather / surface film: [rain_skin (0..1), rain_skin_scale (m/uv), 0, 0]
    pub p5: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LightU {
    pub pos: [f32; 4],
    pub dir: [f32; 4],
    pub col: [f32; 4],
    pub spot: [f32; 4],
    /// world X and Y axes of the AREA light + dimensions (w = 0 uses the classic square mode)
    pub u_axis: [f32; 4],
    pub v_axis: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FogU {
    pub lo: [f32; 4],
    pub hi: [f32; 4],
    pub col: [f32; 4],
    pub p: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameU {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
    pub env: [f32; 4],
    pub dawn_col: [f32; 4],
    pub res: [f32; 4],
    pub misc: [f32; 4],
    pub bounce: [f32; 4],
    pub cam_bg: [f32; 4],
    /// Analytic exponential aerial perspective: [base_z, aerosol_ext, low_ext, low_scale_h]
    pub air0: [f32; 4],
    /// Analytic exponential aerial perspective: [horizon_r, horizon_g, horizon_b, aerosol_scale_h]
    pub air1: [f32; 4],
    /// x: transparent film (Cycles: Film > Transparent)
    pub flags: [f32; 4],
    pub fogs: [FogU; MAX_FOGS],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PostU {
    texel: [f32; 4],
    prm: [f32; 4],
    _pad: [[f32; 4]; 14],
}

/// A draw: mesh index range + material + instance range.
#[derive(Clone)]
pub struct Draw {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    pub mat: usize,
    pub inst: std::ops::Range<u32>,
    pub shadow: bool,
    /// visible to the camera (Cycles: Object > Visibility > Camera); outside it, it still casts shadows
    pub cam: bool,
    /// draw box in world space: each shadow layer discards what its projection cannot see
    pub lo: glam::Vec3,
    pub hi: glam::Vec3,
    /// owner object (u32::MAX = merged static batch): `object` pass
    pub obj: u32,
}

/// Exact snapshots: no hashes, no dependence on frame/camera. Global changes
/// invalidate all layers; matrix and commands are compared per layer.
#[derive(Default)]
struct ShadowCache {
    generation: u64,
    instances: Vec<u8>,
    materials: Vec<u8>,
    layers: Vec<Option<Vec<u8>>>,
}

impl ShadowCache {
    fn prepare(&mut self, generation: u64, inst: &[Instance], mats: &[MatU], layers: usize) {
        let instances: &[u8] = bytemuck::cast_slice(inst);
        let materials: &[u8] = bytemuck::cast_slice(mats);
        if self.generation != generation || self.instances != instances || self.materials != materials {
            self.layers.clear();
            self.generation = generation;
            self.instances.clear();
            self.instances.extend_from_slice(instances);
            self.materials.clear();
            self.materials.extend_from_slice(materials);
        }
        // A removed layer can never resurrect an old snapshot.
        self.layers.resize_with(layers, || None);
    }

    fn reuse(&mut self, layer: usize, matrix: Option<&Mat4>, draws: &[Draw], enabled: bool) -> bool {
        let Some(matrix) = matrix else {
            self.layers[layer] = None;
            return false;
        };
        if !enabled {
            self.layers[layer] = None;
            return false;
        }
        let mut key = bytemuck::bytes_of(&matrix.to_cols_array_2d()).to_vec();
        for d in draws {
            // Only the commands actually submitted to the shadow pass.
            key.extend_from_slice(&d.first_index.to_ne_bytes());
            key.extend_from_slice(&d.index_count.to_ne_bytes());
            key.extend_from_slice(&d.base_vertex.to_ne_bytes());
            key.extend_from_slice(&d.mat.to_ne_bytes());
            key.extend_from_slice(&d.inst.start.to_ne_bytes());
            key.extend_from_slice(&d.inst.end.to_ne_bytes());
        }
        if self.layers[layer].as_ref() == Some(&key) {
            true
        } else {
            self.layers[layer] = Some(key);
            false
        }
    }
}

#[cfg(test)]
mod shadow_cache_tests {
    use super::*;

    fn draw() -> Draw {
        Draw {
            first_index: 0, index_count: 3, base_vertex: 0, mat: 0, inst: 0..1,
            shadow: true, cam: true, lo: glam::Vec3::ZERO, hi: glam::Vec3::ONE, obj: 0,
        }
    }

    #[test]
    fn matrix_is_exact_and_local_to_layer() {
        let mut cache = ShadowCache::default();
        cache.prepare(0, &[], &[], 2);
        for layer in 0..2 {
            assert!(!cache.reuse(layer, Some(&Mat4::IDENTITY), &[], true));
            assert!(cache.reuse(layer, Some(&Mat4::IDENTITY), &[], true));
        }
        let mut matrix = Mat4::IDENTITY;
        matrix.x_axis.y = -0.0; // numerically equal, different in bytes
        assert!(!cache.reuse(0, Some(&matrix), &[], true));
        assert!(cache.reuse(1, Some(&Mat4::IDENTITY), &[], true));
        matrix.x_axis.y = f32::from_bits(0x7fc00001);
        assert!(!cache.reuse(0, Some(&matrix), &[], true));
        assert!(cache.reuse(0, Some(&matrix), &[], true));
    }

    #[test]
    fn global_inputs_and_generation_invalidate() {
        let mut cache = ShadowCache::default();
        let mut inst = [Instance::default()];
        let mut mats = [MatU::default()];
        cache.prepare(0, &inst, &mats, 1);
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
        cache.prepare(0, &inst, &mats, 1);
        assert!(cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
        inst[0].m[0][0] = 1.0;
        cache.prepare(0, &inst, &mats, 1);
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
        inst[0].prm[0] = 1.0;
        cache.prepare(0, &inst, &mats, 1);
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
        for field in 0..3 {
            match field {
                0 => mats[0].base[3] = 0.5,
                1 => mats[0].p0[3] = 0.5,
                _ => mats[0].g[0] = 1.0,
            }
            cache.prepare(0, &inst, &mats, 1);
            assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
        }
        cache.prepare(1, &inst, &mats, 1);
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
        assert!(cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
        cache.prepare(1, &[], &mats, 1);
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
        cache.prepare(1, &[], &[], 1);
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
    }

    #[test]
    fn draw_commands_invalidate_but_camera_metadata_does_not() {
        let mut cache = ShadowCache::default();
        cache.prepare(0, &[], &[], 1);
        let mut d = draw();
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[d.clone()], true));
        d.cam = false;
        d.obj = 42;
        d.lo = glam::Vec3::ONE;
        assert!(cache.reuse(0, Some(&Mat4::IDENTITY), &[d.clone()], true));
        for field in 0..6 {
            match field {
                0 => d.first_index += 1,
                1 => d.index_count += 1,
                2 => d.base_vertex -= 1,
                3 => d.mat += 1,
                4 => d.inst.start += 1,
                _ => d.inst.end += 1,
            }
            assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[d.clone()], true));
            assert!(cache.reuse(0, Some(&Mat4::IDENTITY), &[d.clone()], true));
        }
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[d.clone(), draw()], true));
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[draw(), d], true));
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
    }

    #[test]
    fn removed_layers_disabled_cache_and_missing_matrices_are_not_reused() {
        let mut cache = ShadowCache::default();
        cache.prepare(0, &[], &[], 2);
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
        assert!(!cache.reuse(1, Some(&Mat4::IDENTITY), &[], true));
        cache.prepare(0, &[], &[], 1);
        cache.prepare(0, &[], &[], 2);
        assert!(cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
        assert!(!cache.reuse(1, Some(&Mat4::IDENTITY), &[], true));
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], false));
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], false));
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
        assert!(!cache.reuse(0, None, &[], true));
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
        cache.prepare(0, &[], &[], 0);
        cache.prepare(0, &[], &[], 1);
        assert!(!cache.reuse(0, Some(&Mat4::IDENTITY), &[], true));
    }
}

pub struct GpuMat {
    #[allow(dead_code)]
    pub u: MatU,
    pub bind: wgpu::BindGroup,
    pub blend: bool,
    pub nearest: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FxU {
    pub prm: [f32; 4],
    pub dof: [f32; 4],
    pub ink: [f32; 4],
    pub res: [f32; 4],
    pub boil: [f32; 4],
}

struct Targets {
    w: u32,
    h: u32,
    ss: u32,
    depth: wgpu::TextureView,
    hdr: wgpu::TextureView,
    gi_view: wgpu::TextureView,
    gi_bind: wgpu::BindGroup,
    gi_add_bind: wgpu::BindGroup,
    fog_out: wgpu::TextureView,
    bloom_views: Vec<wgpu::TextureView>,
    bloom_sizes: Vec<(u32, u32)>,
    out: wgpu::Texture,
    out_view: wgpu::TextureView,
    readback: wgpu::Buffer,
    padded: u32,
    fog_bind: wgpu::BindGroup,
    scatter_bind: wgpu::BindGroup,
    scatter: wgpu::TextureView,
    accum: wgpu::Texture,
    accum_view: wgpu::TextureView,
    fx_tex: wgpu::Texture,
    fx_view: wgpu::TextureView,
    fog_tex: wgpu::Texture,
    fx_bind: wgpu::BindGroup,
    post_binds: Vec<wgpu::BindGroup>, // 0: prefilter (fog_out), 1..: downsamples, then upsamples, last: tonemap
    tone_no_bloom_bind: wgpu::BindGroup,
}

pub struct Gpu {
    pub dev: wgpu::Device,
    pub q: wgpu::Queue,
    pub info: String,
    pub timer: Option<crate::profiling::GpuTimer>,
    pub bgl_mat: wgpu::BindGroupLayout,
    bgl_frame: wgpu::BindGroupLayout,
    bgl_fog: wgpu::BindGroupLayout,
    bgl_post: wgpu::BindGroupLayout,
    bgl_shadow: wgpu::BindGroupLayout,
    bgl_fx: wgpu::BindGroupLayout,
    bgl_gi: wgpu::BindGroupLayout,
    bgl_gi_out: wgpu::BindGroupLayout,
    p_acc: wgpu::RenderPipeline,
    p_fx: wgpu::RenderPipeline,
    p_gi: wgpu::RenderPipeline,
    p_gi_add: wgpu::RenderPipeline,
    fx_buf: wgpu::Buffer,
    gi_buf: wgpu::Buffer,
    p_opaque: wgpu::RenderPipeline,
    p_blend: wgpu::RenderPipeline,
    p_shadow: wgpu::RenderPipeline,
    p_fog: wgpu::RenderPipeline,
    p_scatter: wgpu::RenderPipeline,
    p_down: wgpu::RenderPipeline,
    p_up: wgpu::RenderPipeline,
    p_tone: wgpu::RenderPipeline,
    p_tone16: wgpu::RenderPipeline,
    p_lin: wgpu::RenderPipeline,
    hi: Option<HiTarget>,
    /// bit depth of the image `finish_post` returns
    pub depth: Depth,
    pub s_rep: wgpu::Sampler,
    pub s_nearest: wgpu::Sampler,
    s_env: wgpu::Sampler,
    s_screen: wgpu::Sampler,
    s_cmp: wgpu::Sampler,
    frame_buf: wgpu::Buffer,
    lights_buf: wgpu::Buffer,
    smats_buf: wgpu::Buffer,
    pub mats_buf: Option<wgpu::Buffer>,
    ngp_buf: Option<wgpu::Buffer>,
    lvp_buf: wgpu::Buffer,
    post_buf: wgpu::Buffer,
    shadow_tex: wgpu::Texture,
    shadow_views: Vec<wgpu::TextureView>,
    shadow_array_view: wgpu::TextureView,
    pub shadow_res: u32,
    shadow_generation: Cell<u64>,
    shadow_cache: ShadowCache,
    shadow_cache_enabled: bool,
    /// Layers reused/rendered in the last call to `render` (sub-frame).
    pub last_shadow_reused: usize,
    pub last_shadow_rendered: usize,
    frame_bind: Option<wgpu::BindGroup>,
    shadow_bind: Option<wgpu::BindGroup>,
    vb: Option<wgpu::Buffer>,
    ib: Option<wgpu::Buffer>,
    inst_buf: Option<wgpu::Buffer>,
    inst_cap: usize,
    targets: Option<Targets>,
    dummy: wgpu::TextureView,
    agx_lut: wgpu::TextureView,
}

fn vlayout() -> [wgpu::VertexBufferLayout<'static>; 2] {
    const VA: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x3, 4 => Float32x3];
    const IA: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4];
    [
        wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &VA },
        wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Instance>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &IA },
    ]
}

fn tex_entry(b: u32, vis: wgpu::ShaderStages, filt: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: b,
        visibility: vis,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: filt },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}
fn buf_entry(b: u32, vis: wgpu::ShaderStages, ty: wgpu::BufferBindingType, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding: b, visibility: vis, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: None }, count: None }
}
fn samp_entry(b: u32, ty: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding: b, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(ty), count: None }
}

fn screen_sampler_desc() -> wgpu::SamplerDescriptor<'static> {
    wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    }
}

fn env_sampler_desc() -> wgpu::SamplerDescriptor<'static> {
    wgpu::SamplerDescriptor { address_mode_u: wgpu::AddressMode::Repeat, ..screen_sampler_desc() }
}

fn post_uniforms(iw: u32, ih: u32, bloom_sizes: &[(u32, u32)], post: (f32, f32, f32, f32)) -> Vec<PostU> {
    let levels = bloom_sizes.len();
    let mut posts = Vec::with_capacity(if post.0 == 0.0 { 1 } else { levels * 2 });
    if post.0 != 0.0 {
        posts.push(PostU { texel: [1.0 / iw as f32, 1.0 / ih as f32, 0.0, 0.0], prm: [0.0, post.1, post.0, post.2], ..Default::default() });
        for l in 1..levels {
            let (sw, sh) = bloom_sizes[l - 1];
            posts.push(PostU { texel: [1.0 / sw as f32, 1.0 / sh as f32, 0.0, 0.0], prm: [1.0, 0.0, 0.0, 0.0], ..Default::default() });
        }
        for l in (1..levels).rev() {
            let (sw, sh) = bloom_sizes[l];
            posts.push(PostU { texel: [1.0 / sw as f32, 1.0 / sh as f32, 0.0, 0.0], prm: [2.0, 0.0, 0.0, 0.0], ..Default::default() });
        }
    }
    posts.push(PostU { texel: [0.0; 4], prm: [3.0, post.3, post.0, post.2], ..Default::default() });
    posts
}

/// Main pass shader: common + node library + material graphs (generated) + main.wgsl.
pub fn main_src(graphs: &str) -> String {
    format!("{}\n{}\n{graphs}\n{}", include_str!("shaders/common.wgsl"), crate::nodes::LIB, include_str!("shaders/main.wgsl"))
}

/// Lists all graphics/CPU adapters available on the system.
pub fn list_adapters() -> Vec<String> {
    let inst = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::all(), ..Default::default() });
    inst.enumerate_adapters(wgpu::Backends::all())
        .into_iter()
        .enumerate()
        .map(|(i, a)| {
            let ai = a.get_info();
            format!("[{i}] {} ({:?}, {:?})", ai.name, ai.backend, ai.device_type)
        })
        .collect()
}

impl Gpu {
    pub fn new(shadow_res: u32, graphs: &str) -> anyhow::Result<Gpu> {
        let pick = std::env::var("LAMPIAO_ADAPTER").ok();
        let backends = if pick.is_some() { wgpu::Backends::all() } else { wgpu::Backends::PRIMARY };
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor { backends, ..Default::default() });
        let adapter = match pick.as_deref() {
            Some("cpu") | Some("software") => pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            })),
            Some(sel) => {
                let all = inst.enumerate_adapters(wgpu::Backends::all());
                if let Ok(ix) = sel.parse::<usize>() {
                    all.into_iter().nth(ix)
                } else {
                    let lo = sel.to_ascii_lowercase();
                    all.into_iter().find(|a| a.get_info().name.to_ascii_lowercase().contains(&lo))
                }
            }
            None => pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })),
        }
        .ok_or_else(|| anyhow::anyhow!("no GPU found (on Linux/Colab install the Vulkan driver: libnvidia-gl + vulkan ICD; use LAMPIAO_ADAPTER=cpu as a fallback)"))?;
        let ai = adapter.get_info();
        let info = format!("{} ({:?}, {:?})", ai.name, ai.backend, ai.device_type);
        let mut limits = wgpu::Limits::default();
        limits.max_texture_array_layers = limits.max_texture_array_layers.max(SHADOW_LAYERS);
        limits.max_storage_buffer_binding_size = adapter.limits().max_storage_buffer_binding_size;
        limits.max_buffer_size = adapter.limits().max_buffer_size;
        // path tracer: 11 storage buffers in compute (wgpu's default is 8; Metal/Vulkan give 31+)
        limits.max_storage_buffers_per_shader_stage = adapter.limits().max_storage_buffers_per_shader_stage.max(limits.max_storage_buffers_per_shader_stage);
        let timed = crate::profiling::enabled() && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (dev, q) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor { label: None, required_features: if timed { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() }, required_limits: limits, memory_hints: wgpu::MemoryHints::Performance },
            None,
        ))?;
        let common = include_str!("shaders/common.wgsl");
        let sm_main = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("main"),
            source: wgpu::ShaderSource::Wgsl(main_src(graphs).into()),
        });
        let sm_fog = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fog"),
            source: wgpu::ShaderSource::Wgsl(format!("{common}\n{}", include_str!("shaders/fog.wgsl")).into()),
        });
        let sm_shadow = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("shadow"), source: wgpu::ShaderSource::Wgsl(include_str!("shaders/shadow.wgsl").into()) });
        let sm_post = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("post"), source: wgpu::ShaderSource::Wgsl(include_str!("shaders/post.wgsl").into()) });

        let fv = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::VERTEX;
        use wgpu::BufferBindingType as B;
        let bgl_frame = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame"),
            entries: &[
                buf_entry(0, fv, B::Uniform, false),
                buf_entry(1, fv, B::Storage { read_only: true }, false),
                buf_entry(2, fv, B::Storage { read_only: true }, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
                    count: None,
                },
                samp_entry(4, wgpu::SamplerBindingType::Comparison),
                tex_entry(5, wgpu::ShaderStages::FRAGMENT, true),
                tex_entry(6, wgpu::ShaderStages::FRAGMENT, true),
                samp_entry(7, wgpu::SamplerBindingType::Filtering),
                buf_entry(8, fv, B::Storage { read_only: true }, false),
                buf_entry(9, fv, B::Storage { read_only: true }, false),
            ],
        });
        let bgl_mat = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mat"),
            entries: &[
                tex_entry(0, wgpu::ShaderStages::FRAGMENT, true),
                tex_entry(1, wgpu::ShaderStages::FRAGMENT, true),
                tex_entry(2, wgpu::ShaderStages::FRAGMENT, true),
                samp_entry(3, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let bgl_fog = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fog"),
            entries: &[
                tex_entry(0, wgpu::ShaderStages::FRAGMENT, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                tex_entry(2, wgpu::ShaderStages::FRAGMENT, true),
                samp_entry(3, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let bgl_post = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post"),
            entries: &[
                tex_entry(0, wgpu::ShaderStages::FRAGMENT, true),
                samp_entry(1, wgpu::SamplerBindingType::Filtering),
                buf_entry(2, wgpu::ShaderStages::FRAGMENT, B::Uniform, true),
                tex_entry(3, wgpu::ShaderStages::FRAGMENT, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false },
                    count: None,
                },
            ],
        });
        let bgl_fx = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fx"),
            entries: &[
                tex_entry(0, wgpu::ShaderStages::FRAGMENT, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                samp_entry(2, wgpu::SamplerBindingType::Filtering),
                buf_entry(3, wgpu::ShaderStages::FRAGMENT, B::Uniform, false),
            ],
        });
        let bgl_shadow = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow"),
            entries: &[
                buf_entry(0, wgpu::ShaderStages::VERTEX, B::Uniform, true),
                buf_entry(1, wgpu::ShaderStages::FRAGMENT, B::Storage { read_only: true }, false),
            ],
        });
        // screen-space global illumination: internal color + depth → indirect irradiance (half resolution)
        let bgl_gi = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gi"),
            entries: &[
                tex_entry(0, wgpu::ShaderStages::FRAGMENT, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                samp_entry(2, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let bgl_gi_out = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gi_out"),
            entries: &[
                tex_entry(0, wgpu::ShaderStages::FRAGMENT, true),
                samp_entry(1, wgpu::SamplerBindingType::Filtering),
                buf_entry(2, wgpu::ShaderStages::FRAGMENT, B::Uniform, false),
            ],
        });

        let pl_main = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl_frame, &bgl_mat], push_constant_ranges: &[] });
        let pl_fog = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl_frame, &bgl_fog], push_constant_ranges: &[] });
        let pl_post = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl_post], push_constant_ranges: &[] });
        let pl_shadow = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl_shadow, &bgl_mat], push_constant_ranges: &[] });
        let pl_gi = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl_frame, &bgl_gi], push_constant_ranges: &[] });
        let pl_gi_out = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl_gi_out], push_constant_ranges: &[] });

        let prim = wgpu::PrimitiveState { cull_mode: None, ..Default::default() };
        let mk_main = |blend: bool| {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if blend { "blend" } else { "opaque" }),
                layout: Some(&pl_main),
                vertex: wgpu::VertexState { module: &sm_main, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &vlayout() },
                primitive: prim,
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: !blend,
                    depth_compare: wgpu::CompareFunction::GreaterEqual,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &sm_main,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR,
                        blend: if blend { Some(wgpu::BlendState::ALPHA_BLENDING) } else { None },
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
                cache: None,
            })
        };
        let p_opaque = mk_main(false);
        let p_blend = mk_main(true);
        let p_shadow = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow"),
            layout: Some(&pl_shadow),
            vertex: wgpu::VertexState { module: &sm_shadow, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &vlayout() },
            primitive: prim,
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
            }),
            multisample: Default::default(),
            // cutout by the texture alpha (leaves, grids, cards): shadows with holes as in Cycles
            fragment: Some(wgpu::FragmentState {
                module: &sm_shadow,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[],
            }),
            multiview: None,
            cache: None,
        });
        let full = |module: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, fs: &str, fmt: wgpu::TextureFormat, blend: Option<wgpu::BlendState>| {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(layout),
                vertex: wgpu::VertexState { module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: fmt, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview: None,
                cache: None,
            })
        };
        let add = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let p_fog = full(&sm_fog, &pl_fog, "fs", HDR, None);
        let p_scatter = full(&sm_fog, &pl_fog, "fs_scatter", HDR, None);
        let p_down = full(&sm_post, &pl_post, "fs_bloom", HDR, None);
        let p_up = full(&sm_post, &pl_post, "fs_bloom", HDR, Some(add));
        let p_tone = full(&sm_post, &pl_post, "fs_tone", wgpu::TextureFormat::Rgba8Unorm, None);
        let p_tone16 = full(&sm_post, &pl_post, "fs_tone", wgpu::TextureFormat::Rgba32Float, None);
        let p_lin = full(&sm_post, &pl_post, "fs_lin", wgpu::TextureFormat::Rgba32Float, None);
        let sm_fx = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("fx"), source: wgpu::ShaderSource::Wgsl(include_str!("shaders/fx.wgsl").into()) });
        let pl_fx = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl_fx], push_constant_ranges: &[] });
        let p_acc = full(&sm_fx, &pl_fx, "fs_acc", HDR, Some(add));
        let p_fx = full(&sm_fx, &pl_fx, "fs_fx", HDR, None);
        // one-bounce screen-space global illumination (SSGI): does not touch the destination alpha
        let add_a = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        };
        let sm_gi = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gi"),
            source: wgpu::ShaderSource::Wgsl(format!("{common}\n{}", include_str!("shaders/gi.wgsl")).into()),
        });
        let p_gi = full(&sm_gi, &pl_gi, "fs", HDR, None);
        let sm_gi_add = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gi_add"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gi_add.wgsl").into()),
        });
        let p_gi_add = full(&sm_gi_add, &pl_gi_out, "fs_add", HDR, Some(add_a));

        let s_rep = dev.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let s_nearest = dev.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let s_env = dev.create_sampler(&env_sampler_desc());
        let s_screen = dev.create_sampler(&screen_sampler_desc());
        let s_cmp = dev.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let ub = |size: u64, usage: wgpu::BufferUsages| dev.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let frame_buf = ub(std::mem::size_of::<FrameU>() as u64, wgpu::BufferUsages::UNIFORM);
        let lights_buf = ub((std::mem::size_of::<LightU>() * MAX_LIGHTS) as u64, wgpu::BufferUsages::STORAGE);
        let smats_buf = ub(64 * SHADOW_LAYERS as u64, wgpu::BufferUsages::STORAGE);
        let lvp_buf = ub(256 * SHADOW_LAYERS as u64, wgpu::BufferUsages::UNIFORM);
        let post_buf = ub(256 * 32, wgpu::BufferUsages::UNIFORM);
        let fx_buf = ub(std::mem::size_of::<FxU>() as u64, wgpu::BufferUsages::UNIFORM);
        let gi_buf = ub(16, wgpu::BufferUsages::UNIFORM);
        let shadow_tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadows"),
            size: wgpu::Extent3d { width: shadow_res, height: shadow_res, depth_or_array_layers: SHADOW_LAYERS },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_views = (0..SHADOW_LAYERS)
            .map(|l| {
                shadow_tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: l,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let shadow_array_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let dummy = dev
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("dummy"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        // 3D AgX LUT taken from Blender's OCIO (tools/gen_agx_lut.py): z 0..N-1 base, N..2N-1 Punchy
        let agx_lut = {
            const N: u32 = 33;
            const K: u32 = 7; // looks (order in world.rs::look_index)
            let raw: &[u8] = include_bytes!("../assets/agx_lut.bin");
            let t = dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("agx_lut"),
                size: wgpu::Extent3d { width: N, height: N, depth_or_array_layers: K * N },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            q.write_texture(
                wgpu::ImageCopyTexture { texture: &t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                raw,
                wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(N * 8), rows_per_image: Some(N) },
                wgpu::Extent3d { width: N, height: N, depth_or_array_layers: K * N },
            );
            t.create_view(&Default::default())
        };
        let timer = timed.then(|| crate::profiling::GpuTimer::new(&dev, &q));
        Ok(Gpu {
            agx_lut,
            dummy,
            dev,
            q,
            info,
            timer,
            bgl_mat,
            bgl_frame,
            bgl_fog,
            bgl_post,
            bgl_shadow,
            bgl_fx,
            bgl_gi,
            bgl_gi_out,
            p_acc,
            p_fx,
            p_gi,
            p_gi_add,
            fx_buf,
            gi_buf,
            p_opaque,
            p_blend,
            p_shadow,
            p_fog,
            p_scatter,
            p_down,
            p_up,
            p_tone,
            p_tone16,
            p_lin,
            hi: None,
            depth: Depth::U8,
            s_rep,
            s_nearest,
            s_env,
            s_screen,
            s_cmp,
            frame_buf,
            lights_buf,
            smats_buf,
            mats_buf: None,
            ngp_buf: None,
            lvp_buf,
            post_buf,
            shadow_tex,
            shadow_views,
            shadow_array_view,
            shadow_res,
            shadow_generation: Cell::new(0),
            shadow_cache: ShadowCache::default(),
            shadow_cache_enabled: std::env::var_os("LAMPIAO_SHADOW_CACHE").as_deref() != Some(std::ffi::OsStr::new("0")),
            last_shadow_reused: 0,
            last_shadow_rendered: 0,
            frame_bind: None,
            shadow_bind: None,
            vb: None,
            ib: None,
            inst_buf: None,
            inst_cap: 0,
            targets: None,
        })
    }

    fn invalidate_shadows(&self) {
        // Do not allow wraparound, which could make an old snapshot valid.
        self.shadow_generation.set(self.shadow_generation.get().checked_add(1).expect("shadow generation overflow"));
    }

    pub fn mat_bind(&self, a: &wgpu::TextureView, b: &wgpu::TextureView, c: &wgpu::TextureView, nearest: bool) -> wgpu::BindGroup {
        self.invalidate_shadows();
        let samp = if nearest { &self.s_nearest } else { &self.s_rep };
        self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl_mat,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(a) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(b) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(c) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(samp) },
            ],
        })
    }

    /// Replaces vertices (skeleton pose) starting at vertex `first`.
    pub fn write_verts(&self, first: u32, v: &[Vertex]) {
        self.invalidate_shadows();
        if let Some(vb) = &self.vb {
            self.q.write_buffer(vb, first as u64 * std::mem::size_of::<Vertex>() as u64, bytemuck::cast_slice(v));
        }
    }

    /// Frame values of the animated inputs of the node graphs.
    pub fn write_ngp(&self, ngp: &[[f32; 4]]) {
        if let (Some(b), false) = (&self.ngp_buf, ngp.is_empty()) {
            self.q.write_buffer(b, 0, bytemuck::cast_slice(ngp));
        }
    }

    /// Uploads the geometry (all meshes in one buffer) and creates the frame's bind group.
    /// `ngp`: animated inputs of the node graphs (rewritten every frame by `write_ngp`).
    pub fn upload(&mut self, verts: &[Vertex], idx: &[u32], mats: &[MatU], ngp: &[[f32; 4]], env: &crate::tex::Env) {
        self.invalidate_shadows();
        let ngp_buf = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ngp"),
            contents: bytemuck::cast_slice(if ngp.is_empty() { &[[0f32; 4]][..] } else { ngp }),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.vb = Some(self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("vb"), contents: bytemuck::cast_slice(verts), usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST }));
        self.ib = Some(self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("ib"), contents: bytemuck::cast_slice(idx), usage: wgpu::BufferUsages::INDEX }));
        let mb = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mats"),
            contents: bytemuck::cast_slice(mats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.frame_bind = Some(self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame"),
            layout: &self.bgl_frame,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.frame_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.lights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.smats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.shadow_array_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.s_cmp) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&env.radiance.view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&env.irradiance.view) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&self.s_env) },
                wgpu::BindGroupEntry { binding: 8, resource: mb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: ngp_buf.as_entire_binding() },
            ],
        }));
        self.ngp_buf = Some(ngp_buf);
        self.shadow_bind = Some(self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow"),
            layout: &self.bgl_shadow,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.lvp_buf, offset: 0, size: wgpu::BufferSize::new(64) }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: mb.as_entire_binding() },
            ],
        }));
        self.mats_buf = Some(mb);
    }

    /// Rebind the sky/environment radiance and irradiance textures (e.g. when `world.weather` updates the sky).
    pub fn update_env(&mut self, env: &crate::tex::Env) {
        let (Some(mb), Some(ngp_buf)) = (&self.mats_buf, &self.ngp_buf) else { return };
        self.frame_bind = Some(self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame"),
            layout: &self.bgl_frame,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.frame_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.lights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.smats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.shadow_array_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.s_cmp) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&env.radiance.view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&env.irradiance.view) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&self.s_env) },
                wgpu::BindGroupEntry { binding: 8, resource: mb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: ngp_buf.as_entire_binding() },
            ],
        }));
    }

    fn ensure_targets(&mut self, w: u32, h: u32, ss: u32) {
        if let Some(t) = &self.targets {
            if t.w == w && t.h == h && t.ss == ss {
                return;
            }
        }
        let (iw, ih) = (w * ss, h * ss);
        let mk = |label: &str, fw: u32, fh: u32, fmt: wgpu::TextureFormat, mips: u32, extra: wgpu::TextureUsages| {
            self.dev.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: fw, height: fh, depth_or_array_layers: 1 },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | extra,
                view_formats: &[],
            })
        };
        let depth = mk("depth", iw, ih, DEPTH, 1, wgpu::TextureUsages::empty()).create_view(&Default::default());
        let hdr = mk("hdr", iw, ih, HDR, 1, wgpu::TextureUsages::empty()).create_view(&Default::default());
        let gi_tex = mk("gi", (iw / 2).max(1), (ih / 2).max(1), HDR, 1, wgpu::TextureUsages::empty());
        let gi_view = gi_tex.create_view(&Default::default());
        let fog_tex = mk("fog_out", iw, ih, HDR, 1, wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::STORAGE_BINDING);
        let fog_out = fog_tex.create_view(&Default::default());
        let accum = mk("accum", iw, ih, HDR, 1, wgpu::TextureUsages::COPY_SRC);
        let accum_view = accum.create_view(&Default::default());
        let fx_tex = mk("fx", iw, ih, HDR, 1, wgpu::TextureUsages::COPY_SRC);
        let fx_view = fx_tex.create_view(&Default::default());
        let (bw, bh) = ((w / 2).max(1), (h / 2).max(1));
        let levels = BLOOM_LEVELS.min(32 - bw.min(bh).leading_zeros()).max(1);
        let bloom = mk("bloom", bw, bh, HDR, levels, wgpu::TextureUsages::empty());
        let bloom_views: Vec<_> = (0..levels)
            .map(|l| bloom.create_view(&wgpu::TextureViewDescriptor { base_mip_level: l, mip_level_count: Some(1), ..Default::default() }))
            .collect();
        let bloom_sizes = (0..levels).map(|l| ((bw >> l).max(1), (bh >> l).max(1))).collect();
        let out = mk("out", w, h, wgpu::TextureFormat::Rgba8Unorm, 1, wgpu::TextureUsages::COPY_SRC);
        let out_view = out.create_view(&Default::default());
        let padded = (w * 4 + 255) / 256 * 256;
        let readback = self.dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scatter = mk("scatter", w, h, HDR, 1, wgpu::TextureUsages::empty()).create_view(&Default::default());
        let fb = |fogv: &wgpu::TextureView| {
            self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.bgl_fog,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(fogv) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.s_screen) },
                ],
            })
        };
        let fog_bind = fb(&scatter);
        let fx_bind = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fx"),
            layout: &self.bgl_fx,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&fog_out) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.s_screen) },
                wgpu::BindGroupEntry { binding: 3, resource: self.fx_buf.as_entire_binding() },
            ],
        });
        let scatter_bind = fb(&self.dummy);
        let pb = |src: &wgpu::TextureView, bl: &wgpu::TextureView| {
            self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.bgl_post,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.s_screen) },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.post_buf, offset: 0, size: wgpu::BufferSize::new(256) }),
                    },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(bl) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.agx_lut) },
                ],
            })
        };
        // 0: fog_out → bloom0 ; 1..L-1: bloom[l-1] → bloom[l] ; then upsamples bloom[l] → bloom[l-1] ; last: tonemap
        let mut post_binds = vec![pb(&fog_out, &self.dummy)];
        for l in 1..levels as usize {
            post_binds.push(pb(&bloom_views[l - 1], &self.dummy));
        }
        for l in (1..levels as usize).rev() {
            post_binds.push(pb(&bloom_views[l], &self.dummy));
        }
        post_binds.push(pb(&fog_out, &bloom_views[0]));
        // Without bloom, do not bind old/unwritten mips (nor force wgpu to initialize them).
        // The shader does not read this binding; fog_out was already written in this frame.
        let tone_no_bloom_bind = pb(&fog_out, &fog_out);
        let gi_bind = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gi"),
            layout: &self.bgl_gi,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.s_screen) },
            ],
        });
        let gi_add_bind = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gi_add"),
            layout: &self.bgl_gi_out,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&gi_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.s_screen) },
                wgpu::BindGroupEntry { binding: 2, resource: self.gi_buf.as_entire_binding() },
            ],
        });
        self.targets = Some(Targets {
            w,
            h,
            ss,
            depth,
            hdr,
            gi_view,
            gi_bind,
            gi_add_bind,
            fog_out,
            bloom_views,
            bloom_sizes,
            out,
            out_view,
            readback,
            padded,
            fog_bind,
            scatter_bind,
            scatter,
            accum,
            accum_view,
            fx_tex,
            fx_view,
            fog_tex,
            fx_bind,
            post_binds,
            tone_no_bloom_bind,
        });
    }

    /// Renders a frame and returns RGBA8 (w×h, no padding).
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        w: u32,
        h: u32,
        ss: u32,
        frame: &FrameU,
        lights: &[LightU],
        shadow_mats: &[Mat4],
        mats: &[MatU],
        gmats: &[GpuMat],
        inst: &[Instance],
        draws: &[Draw],
        shadow_draws: &[Vec<Draw>], // one list per shadow layer, already culled by the light volume
        post: (f32, f32, f32, f32), // bloom, threshold, exposure (factor), look index in the LUT
        gi: f32,                    // screen-space global illumination (0 = off)
        fxu: &FxU,
        sub: (u32, u32), // motion blur sub-frame (index, total)
    ) -> Pix {
        self.ensure_targets(w, h, ss);
        let q = &self.q;
        q.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(frame));
        if !lights.is_empty() {
            q.write_buffer(&self.lights_buf, 0, bytemuck::cast_slice(lights));
        }
        if !shadow_mats.is_empty() {
            let flat: Vec<[[f32; 4]; 4]> = shadow_mats.iter().map(|m| m.to_cols_array_2d()).collect();
            q.write_buffer(&self.smats_buf, 0, bytemuck::cast_slice(&flat));
            let mut lvp = vec![0u8; 256 * shadow_mats.len()];
            for (k, m) in flat.iter().enumerate() {
                lvp[k * 256..k * 256 + 64].copy_from_slice(bytemuck::bytes_of(m));
            }
            q.write_buffer(&self.lvp_buf, 0, &lvp);
        }
        if let Some(mb) = &self.mats_buf {
            q.write_buffer(mb, 0, bytemuck::cast_slice(mats));
        }
        // frame with no visible object (e.g. an isolated frames.jsonl, without the history that shows the objects):
        // the buffer still has to exist; draw only the background instead of panicking
        if inst.len() > self.inst_cap || self.inst_buf.is_none() {
            self.inst_cap = (inst.len() * 3 / 2).max(1024);
            self.inst_buf = Some(self.dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inst"),
                size: (self.inst_cap * std::mem::size_of::<Instance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let ib = self.inst_buf.as_ref().unwrap();
        if !inst.is_empty() {
            q.write_buffer(ib, 0, bytemuck::cast_slice(inst));
        }
        let t = self.targets.as_ref().unwrap();
        let (iw, ih) = (w * ss, h * ss);
        let mut fxw = *fxu;
        fxw.prm[0] = 1.0 / sub.1.max(1) as f32;
        fxw.res = [iw as f32, ih as f32, 1.0 / iw as f32, 1.0 / ih as f32];
        q.write_buffer(&self.fx_buf, 0, bytemuck::bytes_of(&fxw));

        let mut enc = self.dev.create_command_encoder(&Default::default());
        let vb = self.vb.as_ref().unwrap();
        let ixb = self.ib.as_ref().unwrap();
        // 1) shadows (each layer's list already comes culled by its volume)
        self.last_shadow_reused = 0;
        self.last_shadow_rendered = 0;
        self.shadow_cache.prepare(self.shadow_generation.get(), inst, mats, shadow_draws.len());
        for (layer, list) in shadow_draws.iter().enumerate() {
            if self.shadow_cache.reuse(layer, shadow_mats.get(layer), list, self.shadow_cache_enabled) {
                self.last_shadow_reused += 1;
                continue;
            }
            self.last_shadow_rendered += 1;
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_views[layer],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.timer.as_ref().and_then(|t| t.render("shadow")),
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.p_shadow);
            rp.set_bind_group(0, self.shadow_bind.as_ref().unwrap(), &[(layer * 256) as u32]);
            rp.set_vertex_buffer(0, vb.slice(..));
            rp.set_vertex_buffer(1, ib.slice(..));
            rp.set_index_buffer(ixb.slice(..), wgpu::IndexFormat::Uint32);
            for d in list {
                rp.set_bind_group(1, &gmats[d.mat].bind, &[]);
                rp.draw_indexed(d.first_index..d.first_index + d.index_count, d.base_vertex, d.inst.clone());
            }
        }
        // 2) main (reversed Z: clear to 0, larger = closer)
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.hdr,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.timer.as_ref().and_then(|t| t.render("main")),
                occlusion_query_set: None,
            });
            rp.set_bind_group(0, self.frame_bind.as_ref().unwrap(), &[]);
            rp.set_vertex_buffer(0, vb.slice(..));
            rp.set_vertex_buffer(1, ib.slice(..));
            rp.set_index_buffer(ixb.slice(..), wgpu::IndexFormat::Uint32);
            for pass_blend in [false, true] {
                rp.set_pipeline(if pass_blend { &self.p_blend } else { &self.p_opaque });
                for d in draws.iter().filter(|d| d.cam && gmats[d.mat].blend == pass_blend) {
                    rp.set_bind_group(1, &gmats[d.mat].bind, &[]);
                    rp.draw_indexed(d.first_index..d.first_index + d.index_count, d.base_vertex, d.inst.clone());
                }
            }
        }
        // 2b) one-bounce global illumination (SSGI, like Cycles' "bounce"): samples the already lit color
        // of what the geometry reflects around, at half resolution, and adds it to HDR before the fog
        if gi > 0.0 {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gi"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.gi_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.timer.as_ref().and_then(|t| t.render("gi")),
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.p_gi);
            rp.set_bind_group(0, self.frame_bind.as_ref().unwrap(), &[]);
            rp.set_bind_group(1, &t.gi_bind, &[]);
            rp.draw(0..3, 0..1);
            drop(rp);
            q.write_buffer(&self.gi_buf, 0, bytemuck::bytes_of(&[gi, 0.0, 0.0, 0.0]));
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gi_add"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.hdr,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.timer.as_ref().and_then(|t| t.render("gi_add")),
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.p_gi_add);
            rp.set_bind_group(0, &t.gi_add_bind, &[]);
            rp.draw(0..3, 0..1);
        }
        // 3a) fog at output resolution
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scatter"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.scatter,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.timer.as_ref().and_then(|t| t.render("scatter")),
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.p_scatter);
            rp.set_bind_group(0, self.frame_bind.as_ref().unwrap(), &[]);
            rp.set_bind_group(1, &t.scatter_bind, &[]);
            rp.draw(0..3, 0..1);
        }
        // 3b) sky + fog compositing
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fog"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.fog_out,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.timer.as_ref().and_then(|t| t.render("fog")),
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.p_fog);
            rp.set_bind_group(0, self.frame_bind.as_ref().unwrap(), &[]);
            rp.set_bind_group(1, &t.fog_bind, &[]);
            rp.draw(0..3, 0..1);
        }
        let timer = self.timer.as_ref();
        let full_pass = |enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, pipe: &wgpu::RenderPipeline, bind: &wgpu::BindGroup, clear: bool, label: &'static str| {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: if clear { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.and_then(|t| t.render(label)),
                occlusion_query_set: None,
            });
            rp.set_pipeline(pipe);
            rp.set_bind_group(0, bind, &[]);
            rp.draw(0..3, 0..1);
        };
        let ext = wgpu::Extent3d { width: iw, height: ih, depth_or_array_layers: 1 };
        // 3c) motion blur: accumulate the sub-frames; only the last one goes on to post
        if sub.1 > 1 {
            full_pass(&mut enc, &t.accum_view, &self.p_acc, &t.fx_bind, sub.0 == 0, "motion_blur");
            if sub.0 + 1 < sub.1 {
                if let Some(tm) = timer { tm.resolve(&mut enc); }
                q.submit(Some(enc.finish()));
                if let Some(tm) = timer { tm.collect(&self.dev); }
                return Pix::U8(Vec::new());
            }
            enc.copy_texture_to_texture(t.accum.as_image_copy(), t.fog_tex.as_image_copy(), ext);
        }
        // 3d) depth of field + outline
        if fxu.dof[3] > 0.5 || fxu.prm[3] > 0.0 {
            full_pass(&mut enc, &t.fx_view, &self.p_fx, &t.fx_bind, true, "fx");
            enc.copy_texture_to_texture(t.fx_tex.as_image_copy(), t.fog_tex.as_image_copy(), ext);
        }
        let _ = &self.shadow_tex;
        self.finish_post(enc, w, h, post)
    }

    /// Path tracer HDR output: the same `fog_out` the post reads (output resolution, no supersampling).
    pub fn pt_target(&mut self, w: u32, h: u32) -> wgpu::TextureView {
        self.ensure_targets(w, h, 1);
        self.targets.as_ref().unwrap().fog_tex.create_view(&Default::default())
    }

    /// Bloom + exposure + AgX from `fog_out` and readback of the final image at depth `self.depth`.
    pub fn finish_post(&mut self, mut enc: wgpu::CommandEncoder, w: u32, h: u32, post: (f32, f32, f32, f32)) -> Pix {
        if self.depth != Depth::U8 && self.hi.as_ref().is_none_or(|t| t.key != (w, h, self.depth)) {
            // 32-bit float in both: PNG16 comes out of the LUT without going through half precision (which only has ~1024 levels between 0.5 and 1)
            let (fmt, bpp) = (wgpu::TextureFormat::Rgba32Float, 16);
            let tex = self.dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("out_hi"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let padded = (w * bpp + 255) / 256 * 256;
            let buf = self.dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback_hi"),
                size: (padded * h) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let view = tex.create_view(&Default::default());
            self.hi = Some(HiTarget { key: (w, h, self.depth), tex, view, buf, padded });
        }
        let q = &self.q;
        let t = self.targets.as_ref().unwrap();
        let (iw, ih) = (w * t.ss, h * t.ss);
        // 4) bloom: only prepare/upload the post parameters at the last sub-frame.
        let posts = post_uniforms(iw, ih, &t.bloom_sizes, post);
        let bloom_passes = posts.len() - 1;
        q.write_buffer(&self.post_buf, 0, bytemuck::cast_slice(&posts));
        let timer = self.timer.as_ref();
        let pass = |enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, pipe: &wgpu::RenderPipeline, bind: &wgpu::BindGroup, off: u32, clear: bool, label: &'static str| {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: if clear { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.and_then(|t| t.render(label)),
                occlusion_query_set: None,
            });
            rp.set_pipeline(pipe);
            rp.set_bind_group(0, bind, &[off]);
            rp.draw(0..3, 0..1);
        };
        if bloom_passes != 0 {
            let levels = t.bloom_views.len();
            let mut k = 0usize;
            pass(&mut enc, &t.bloom_views[0], &self.p_down, &t.post_binds[0], 0, true, "bloom_down");
            k += 1;
            for l in 1..levels {
                pass(&mut enc, &t.bloom_views[l], &self.p_down, &t.post_binds[k], (k * 256) as u32, true, "bloom_down");
                k += 1;
            }
            for l in (1..levels).rev() {
                pass(&mut enc, &t.bloom_views[l - 1], &self.p_up, &t.post_binds[k], (k * 256) as u32, false, "bloom_up");
                k += 1;
            }
        }
        // 5) tonemap: zero offset and no bloom binding when disabled.
        let tone_bind = if bloom_passes == 0 { &t.tone_no_bloom_bind } else { t.post_binds.last().unwrap() };
        if let (Some(hi), true) = (&self.hi, self.depth != Depth::U8) {
            let pipe = if self.depth == Depth::F32 { &self.p_lin } else { &self.p_tone16 };
            pass(&mut enc, &hi.view, pipe, tone_bind, (bloom_passes * 256) as u32, true, "tone");
            enc.copy_texture_to_buffer(
                wgpu::ImageCopyTexture { texture: &hi.tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::ImageCopyBuffer { buffer: &hi.buf, layout: wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(hi.padded), rows_per_image: Some(h) } },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            if let Some(tm) = timer { tm.resolve(&mut enc); }
            q.submit(Some(enc.finish()));
            let slice = hi.buf.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            self.dev.poll(wgpu::Maintain::Wait);
            if let Some(tm) = timer { tm.collect(&self.dev); }
            let data = slice.get_mapped_range();
            let row = |y: usize, bpp: usize| &data[y * hi.padded as usize..y * hi.padded as usize + w as usize * bpp];
            let out = if self.depth == Depth::F32 {
                let mut v = Vec::with_capacity((w * h * 4) as usize);
                for y in 0..h as usize {
                    v.extend_from_slice(bytemuck::cast_slice::<u8, f32>(row(y, 16)));
                }
                Pix::F32(v)
            } else {
                let mut v = Vec::with_capacity((w * h * 4) as usize);
                for y in 0..h as usize {
                    v.extend(bytemuck::cast_slice::<u8, f32>(row(y, 16)).iter().map(|x| (x.clamp(0.0, 1.0) * 65535.0).round() as u16));
                }
                Pix::U16(v)
            };
            drop(data);
            hi.buf.unmap();
            return out;
        }
        pass(&mut enc, &t.out_view, &self.p_tone, tone_bind, (bloom_passes * 256) as u32, true, "tone");
        enc.copy_texture_to_buffer(
            wgpu::ImageCopyTexture { texture: &t.out, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::ImageCopyBuffer { buffer: &t.readback, layout: wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(t.padded), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        if let Some(tm) = timer { tm.resolve(&mut enc); }
        q.submit(Some(enc.finish()));
        let slice = t.readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.dev.poll(wgpu::Maintain::Wait);
        if let Some(tm) = timer { tm.collect(&self.dev); }
        let data = slice.get_mapped_range();
        let mut out = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            let s = y * t.padded as usize;
            out[y * w as usize * 4..(y + 1) * w as usize * 4].copy_from_slice(&data[s..s + w as usize * 4]);
        }
        drop(data);
        t.readback.unmap();
        Pix::U8(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    const SIZES: [(u32, u32); 6] = [(960, 540), (480, 270), (240, 135), (120, 67), (60, 33), (30, 16)];

    #[test]
    fn zero_bloom_only_uploads_tonemap_even_after_enabled_frame() {
        assert_eq!(std::mem::size_of::<PostU>(), 256);
        for strength in [0.0, 0.06, 0.0, -0.0, 0.06, 0.0] {
            let posts = post_uniforms(3840, 2160, &SIZES, (strength, 1.0, 2.0, 5.0));
            let bloom_passes = posts.len() - 1;
            assert_eq!(bloom_passes, if strength == 0.0 { 0 } else { 11 });
            assert_eq!(posts[bloom_passes].prm, [3.0, 5.0, strength, 2.0]);
            assert_eq!(posts[bloom_passes].texel, [0.0; 4]);
        }
    }

    #[test]
    fn enabled_bloom_preserves_pass_order_texels_and_exposure() {
        for levels in 1..=SIZES.len() {
            let posts = post_uniforms(3840, 2160, &SIZES[..levels], (0.06, 1.25, 2.0, 5.0));
            assert_eq!(posts.len(), 2 * levels);
            assert_eq!(posts[0].texel, [1.0 / 3840.0, 1.0 / 2160.0, 0.0, 0.0]);
            assert_eq!(posts[0].prm, [0.0, 1.25, 0.06, 2.0]);
            for l in 1..levels {
                let (w, h) = SIZES[l - 1];
                assert_eq!(posts[l].texel, [1.0 / w as f32, 1.0 / h as f32, 0.0, 0.0]);
                assert_eq!(posts[l].prm, [1.0, 0.0, 0.0, 0.0]);
                let (w, h) = SIZES[l];
                let up = &posts[2 * levels - 1 - l];
                assert_eq!(up.texel, [1.0 / w as f32, 1.0 / h as f32, 0.0, 0.0]);
                assert_eq!(up.prm, [2.0, 0.0, 0.0, 0.0]);
            }
            assert_eq!(posts.last().unwrap().prm, [3.0, 5.0, 0.06, 2.0]);
        }
    }

    #[test]
    fn screen_clamps_while_equirectangular_environment_wraps_only_u() {
        let screen = screen_sampler_desc();
        let env = env_sampler_desc();
        assert_eq!(screen.address_mode_u, wgpu::AddressMode::ClampToEdge);
        assert_eq!(env.address_mode_u, wgpu::AddressMode::Repeat);
        for sampler in [screen, env] {
            assert_eq!(sampler.address_mode_v, wgpu::AddressMode::ClampToEdge);
            assert_eq!(sampler.address_mode_w, wgpu::AddressMode::ClampToEdge);
            assert_eq!(sampler.mag_filter, wgpu::FilterMode::Linear);
            assert_eq!(sampler.min_filter, wgpu::FilterMode::Linear);
        }
    }

    fn validate_shader(source: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(source).expect("WGSL parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module).expect("WGSL validation");
        module
    }

    /// Every copy of the `Mat` struct in the shaders must have the size of `MatU` (there is one buffer): an outdated
    /// copy reads the materials with the wrong stride (that is what erased shadows in the shadow pass).
    #[test]
    fn all_mat_copies_have_the_matu_size() {
        let sources = [
            ("main", main_src(&crate::nodes::empty())),
            ("shadow", include_str!("shaders/shadow.wgsl").to_string()),
            ("pt", crate::pt::pt_src(&crate::nodes::empty())),
            ("gi", format!("{}\n{}", include_str!("shaders/common.wgsl"), include_str!("shaders/gi.wgsl"))),
            ("fog", format!("{}\n{}", include_str!("shaders/common.wgsl"), include_str!("shaders/fog.wgsl"))),
        ];
        for (name, src) in sources {
            let m = validate_shader(&src);
            let h = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("Mat")).unwrap_or_else(|| panic!("{name}: no Mat")).0;
            let mut layouter = naga::proc::Layouter::default();
            layouter.update(m.to_ctx()).unwrap();
            assert_eq!(layouter[h].size as usize, std::mem::size_of::<MatU>(), "{name}.wgsl: struct Mat with a size different from MatU");
        }
    }

    #[test]
    fn frame_uniform_has_512_bytes_with_the_flags() {
        assert_eq!(std::mem::size_of::<FrameU>(), 544);
        assert_eq!(std::mem::size_of::<MatU>(), 224);
    }

    #[test]
    fn new_shaders_validate_and_the_frame_carries_flags_before_the_clouds() {
        for src in [
            main_src(&crate::nodes::empty()),
            format!("{}\n{}", include_str!("shaders/common.wgsl"), include_str!("shaders/gi.wgsl")),
            include_str!("shaders/gi_add.wgsl").to_string(),
            include_str!("shaders/shadow.wgsl").to_string(),
            include_str!("shaders/fx.wgsl").to_string(),
        ] {
            validate_shader(&src);
        }
        let fx_mod = validate_shader(include_str!("shaders/fx.wgsl"));
        let fx_h = fx_mod.types.iter().find(|(_, t)| t.name.as_deref() == Some("Fx")).expect("Fx").0;
        let mut fx_layouter = naga::proc::Layouter::default();
        fx_layouter.update(fx_mod.to_ctx()).unwrap();
        assert_eq!(fx_layouter[fx_h].size as usize, std::mem::size_of::<FxU>(), "fx.wgsl: struct Fx size mismatch with FxU");
        let module = validate_shader(&main_src(&crate::nodes::empty()));
        let frame = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("Frame")).expect("Frame").1;
        let naga::TypeInner::Struct { members, .. } = &frame.inner else { panic!("Frame is a struct") };
        let names: Vec<&str> = members.iter().map(|m| m.name.as_deref().unwrap_or("")).collect();
        assert_eq!(names.len() - 2, names.iter().position(|n| *n == "flags").expect("flags"));
        assert_eq!(*names.last().unwrap(), "fogs");
    }

    /// A screen derivative (dpdx/dpdy/fwidth/textureSample) after a `return` in a fragment shader runs in
    /// non-uniform control flow: neighbours that already exited give undefined values and the image changes between runs
    /// (that is what made `gi` flicker between runs).
    #[test]
    fn fragments_compute_derivatives_before_returning() {
        let shaders = [
            ("main", include_str!("shaders/main.wgsl")),
            ("gi", include_str!("shaders/gi.wgsl")),
            ("gi_add", include_str!("shaders/gi_add.wgsl")),
            ("fog", include_str!("shaders/fog.wgsl")),
            ("fx", include_str!("shaders/fx.wgsl")),
            ("post", include_str!("shaders/post.wgsl")),
            ("shadow", include_str!("shaders/shadow.wgsl")),
        ];
        for (name, src) in shaders {
            for (k, _) in src.match_indices("@fragment") {
                let body_start = k + src[k..].find('{').unwrap();
                // end of the function: balanced braces
                let mut depth = 0i32;
                let mut body_end = body_start;
                for (j, c) in src[body_start..].char_indices() {
                    if c == '{' { depth += 1; }
                    if c == '}' { depth -= 1; if depth == 0 { body_end = body_start + j; break; } }
                }
                let body = &src[body_start..body_end];
                let Some(ret) = body.find("return") else { continue };
                for d in ["dpdx(", "dpdy(", "fwidth(", "textureSample("] {
                    assert!(!body[ret..].contains(d), "{name}.wgsl: `{d}` after a return in a @fragment");
                }
            }
        }
    }

    #[test]
    fn tonemap_samples_bloom_only_inside_nonzero_strength_branch() {
        use naga::{BinaryOperator, Expression as E, Literal, Statement as S};
        let module = validate_shader(include_str!("shaders/post.wgsl"));
        let tone = &module.entry_points.iter().find(|e| e.name == "fs_tone").unwrap().function;
        let global = |name: &str| module.global_variables.iter().find(|(_, v)| v.name.as_deref() == Some(name)).unwrap().0;
        let samples: Vec<_> = tone.expressions.iter().filter_map(|(handle, expr)| match expr {
            E::ImageSample { image, .. } if matches!(tone.expressions[*image], E::GlobalVariable(g) if g == global("bloom")) => Some(handle),
            _ => None,
        }).collect();
        assert_eq!(samples.len(), 1);
        let emits_sample = |block: &naga::Block| block.iter().any(|s| matches!(s, S::Emit(r) if r.clone().any(|h| h == samples[0])));
        assert!(!emits_sample(&tone.body), "bloom must not be sampled unconditionally");
        let (condition, reject) = tone.body.iter().find_map(|s| match s {
            S::If { condition, accept, reject } if emits_sample(accept) => Some((*condition, reject)),
            _ => None,
        }).expect("bloom sample guarded by if");
        assert!(reject.is_empty());
        let E::Binary { op: BinaryOperator::NotEqual, left, right } = tone.expressions[condition] else { panic!("nonzero guard") };
        assert!(matches!(tone.expressions[right], E::Literal(Literal::F32(0.0))));
        let E::Load { pointer } = tone.expressions[left] else { panic!("uniform strength") };
        let E::AccessIndex { base, index: 2 } = tone.expressions[pointer] else { panic!("prm.z") };
        let E::AccessIndex { base, index: 1 } = tone.expressions[base] else { panic!("pp.prm") };
        assert!(matches!(tone.expressions[base], E::GlobalVariable(g) if g == global("pp")));
    }

    #[test]
    fn fog_and_environment_use_separate_sampler_bindings() {
        let module = validate_shader(&format!("{}\n{}", include_str!("shaders/common.wgsl"), include_str!("shaders/fog.wgsl")));
        let mut checked = 0;
        for function in module.functions.iter().map(|(_, f)| f).chain(module.entry_points.iter().map(|e| &e.function)) {
            for (_, expr) in function.expressions.iter() {
                if let naga::Expression::ImageSample { image, sampler, .. } = expr {
                    let naga::Expression::GlobalVariable(image) = function.expressions[*image] else { continue };
                    let expected = match module.global_variables[image].name.as_deref() {
                        Some("t_fog") => naga::ResourceBinding { group: 1, binding: 3 },
                        Some("env_tex" | "irr_tex") => naga::ResourceBinding { group: 0, binding: 7 },
                        _ => continue,
                    };
                    let naga::Expression::GlobalVariable(sampler) = function.expressions[*sampler] else { panic!("sampler binding") };
                    assert_eq!(module.global_variables[sampler].binding, Some(expected));
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 3);
    }
}
