//! Avaliação da saída `height` de um grafo de material por vértice, na GPU (para o modificador `displace`, item 1.4).
//! O mesmo WGSL gerado que os dois motores usam roda num compute shader, então a altura do `displace` e a do relevo
//! do material vêm da mesma função. Só é montado quando a cena tem `displace`.

use crate::gpu::Gpu;
use wgpu::util::DeviceExt;

/// Entrada de um vértice: coordenadas no espaço do objeto.
#[derive(Clone, Copy, Debug)]
pub struct HIn {
    pub gen: glam::Vec3,
    pub pos: glam::Vec3,
    pub uv: glam::Vec2,
    pub n: glam::Vec3,
}

pub fn src(graphs: &str) -> String {
    format!(
        r#"const PI: f32 = 3.14159265;
@group(0) @binding(0) var<storage, read> hin: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> hout: array<f32>;
@group(0) @binding(2) var<uniform> hp: vec4u;
@group(0) @binding(3) var h_albedo: texture_2d<f32>;
@group(0) @binding(4) var h_extra: texture_2d<f32>;
@group(0) @binding(5) var h_bump: texture_2d<f32>;
@group(0) @binding(6) var h_samp: sampler;
@group(0) @binding(7) var<storage, read> ngp: array<vec4f>;   // entradas animadas dos grafos (valores da cena)
fn n_img(slot: u32, uv: vec2f, lk: u32, c: NCtx) -> vec4f {{
    if (slot == 1u) {{ return textureSampleLevel(h_extra, h_samp, uv, 0.0); }}
    if (slot == 2u) {{ return textureSampleLevel(h_bump, h_samp, uv, 0.0); }}
    return textureSampleLevel(h_albedo, h_samp, uv, 0.0);
}}
fn n_ao(c: NCtx, dist: f32) -> f32 {{ return 1.0; }}
{}
{graphs}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {{
    let i = g.y * {STRIDE}u + g.x;
    if (i >= hp.y) {{ return; }}
    let a = hin[i * 3u];
    let b = hin[i * 3u + 1u];
    let n = hin[i * 3u + 2u];
    var c: NCtx;
    c.gen = a.xyz;
    c.obj = b.xyz;
    c.uv = vec2f(a.w, b.w);
    c.wpos = b.xyz;
    c.n = n.xyz;
    c.ng = n.xyz;
    c.v = n.xyz;
    c.t_dir = vec3f(1.0, 0.0, 0.0);
    c.b_dir = vec3f(0.0, 1.0, 0.0);
    c.t = 0.0;
    c.mi = 0u;
    c.duvx = vec2f(0.0);
    c.duvy = vec2f(0.0);
    hout[i] = node_height(hp.x, c);
}}
"#,
        crate::nodes::LIB
    )
}

/// Grupos de 64 por linha do despacho (limite de 65535 grupos por dimensão).
const ROW: u32 = 65535;
const STRIDE: u32 = ROW * 64;
/// Vértices por despacho (buffer de entrada de 48 MB).
const CHUNK: usize = 1 << 20;

pub struct HeightEval {
    pipe: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    samp: wgpu::Sampler,
    ngp: wgpu::Buffer,
}

impl HeightEval {
    /// `ngp`: valores das entradas animadas dos grafos (o deslocamento usa os da cena, avaliados no carregamento)
    pub fn new(gpu: &Gpu, graphs: &str, ngp: &[[f32; 4]]) -> HeightEval {
        let dev = &gpu.dev;
        let sm = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("height"), source: wgpu::ShaderSource::Wgsl(src(graphs).into()) });
        let buf = |b, ro| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: ro }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let tex = |b| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("height"),
            entries: &[
                buf(0, true),
                buf(1, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                tex(3),
                tex(4),
                tex(5),
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                buf(7, true),
            ],
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("height"), bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
        let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("height"), layout: Some(&pl), module: &sm, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let samp = dev.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let ngp = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("h_ngp"), contents: bytemuck::cast_slice(if ngp.is_empty() { &[[0f32; 4]][..] } else { ngp }), usage: wgpu::BufferUsages::STORAGE });
        HeightEval { pipe, bgl, samp, ngp }
    }

    /// Altura do grafo `id` em cada vértice. `tex`: texturas do material (albedo, emissão, relevo), como no raster.
    pub fn eval(&self, gpu: &Gpu, id: u32, tex: [&wgpu::TextureView; 3], inp: &[HIn]) -> Vec<f32> {
        let mut out = Vec::with_capacity(inp.len());
        for ch in inp.chunks(CHUNK) {
            out.extend(self.eval_chunk(gpu, id, tex, ch));
        }
        out
    }

    fn eval_chunk(&self, gpu: &Gpu, id: u32, tex: [&wgpu::TextureView; 3], inp: &[HIn]) -> Vec<f32> {
        let dev = &gpu.dev;
        let n = inp.len();
        let mut data: Vec<[f32; 4]> = Vec::with_capacity(n * 3);
        for v in inp {
            data.push([v.gen.x, v.gen.y, v.gen.z, v.uv.x]);
            data.push([v.pos.x, v.pos.y, v.pos.z, v.uv.y]);
            data.push([v.n.x, v.n.y, v.n.z, 0.0]);
        }
        let b_in = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("h_in"), contents: bytemuck::cast_slice(&data), usage: wgpu::BufferUsages::STORAGE });
        let size = (n.max(1) * 4) as u64;
        let b_out = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("h_out"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let b_rd = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("h_rd"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let b_p = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("h_p"), contents: bytemuck::cast_slice(&[id, n as u32, 0, 0]), usage: wgpu::BufferUsages::UNIFORM });
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("height"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: b_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_p.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(tex[0]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(tex[1]) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(tex[2]) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.samp) },
                wgpu::BindGroupEntry { binding: 7, resource: self.ngp.as_entire_binding() },
            ],
        });
        let groups = (n as u32).div_ceil(64);
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(&self.pipe);
            p.set_bind_group(0, &bind, &[]);
            p.dispatch_workgroups(groups.min(ROW), groups.div_ceil(ROW), 1);
        }
        enc.copy_buffer_to_buffer(&b_out, 0, &b_rd, 0, size);
        gpu.q.submit(Some(enc.finish()));
        let slice = b_rd.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        dev.poll(wgpu::Maintain::Wait);
        let r = bytemuck::cast_slice::<u8, f32>(&slice.get_mapped_range())[..n].to_vec();
        b_rd.unmap();
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    #[test]
    fn shader_valida_com_grafo() {
        let m: crate::scene::Material = serde_json::from_str(
            r#"{"nodes": {"t": {"type": "coord"}, "s": {"type": "separate", "vector": "t.generated"}, "n": {"type": "noise", "vector": "t.object"},
                "i": {"type": "image"}}, "out": {"height": "s.x", "base": "i"}, "albedo_tex": "x.png"}"#,
        )
        .unwrap();
        let name = "m".to_string();
        let c = crate::nodes::compile(&[(&name, &m)], &Default::default()).unwrap();
        let s = src(&c.wgsl);
        let module = naga::front::wgsl::parse_str(&s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&module).unwrap();
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use glam::{Vec2, Vec3};

    /// Precisa de GPU: `cargo test --release -- --ignored altura_na_gpu`.
    #[test]
    #[ignore]
    fn altura_na_gpu() {
        let mats: Vec<(String, crate::scene::Material)> = vec![
            ("a".into(), serde_json::from_str(r#"{"nodes": {"t": {"type": "coord"}, "s": {"type": "separate", "vector": "t.generated"},
                "u": {"type": "separate", "vector": "t.uv"}, "m": {"type": "math", "op": "add", "a": "s.x", "b": "u.y"}}, "out": {"height": "m"}}"#).unwrap()),
            ("b".into(), serde_json::from_str(r#"{"nodes": {"t": {"type": "coord"}, "s": {"type": "separate", "vector": "t.normal"},
                "o": {"type": "separate", "vector": "t.object"}, "m": {"type": "math", "op": "multiply", "a": "s.z", "b": "o.y"}}, "out": {"height": "m"}}"#).unwrap()),
        ];
        let list: Vec<(&String, &crate::scene::Material)> = mats.iter().map(|(n, m)| (n, m)).collect();
        let c = crate::nodes::compile(&list, &Default::default()).unwrap();
        let gpu = Gpu::new(256, &c.wgsl).unwrap();
        let he = HeightEval::new(&gpu, &c.wgsl, &[]);
        let w = crate::tex::solid(&gpu.dev, &gpu.q, [255; 4], true);
        let inp: Vec<HIn> = (0..1000)
            .map(|i| {
                let f = i as f32 / 1000.0;
                HIn { gen: Vec3::new(f, 0.5, 0.0), pos: Vec3::new(0.0, 2.0 * f, 1.0), uv: Vec2::new(0.0, 1.0 - f), n: Vec3::new(0.0, 0.0, f) }
            })
            .collect();
        let ha = he.eval(&gpu, c.graphs["a"].id, [&w.view, &w.view, &w.view], &inp);
        let hb = he.eval(&gpu, c.graphs["b"].id, [&w.view, &w.view, &w.view], &inp);
        for (i, v) in inp.iter().enumerate() {
            assert!((ha[i] - (v.gen.x + v.uv.y)).abs() < 1e-6, "{i}: {}", ha[i]);
            assert!((hb[i] - v.n.z * v.pos.y).abs() < 1e-6, "{i}: {}", hb[i]);
        }
    }
}
