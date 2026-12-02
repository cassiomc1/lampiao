//! Texturas: carrega imagens com mipmaps (CPU) e o HDRI do céu + mapa de irradiância (luz ambiente difusa).
use std::collections::HashMap;
use wgpu::util::DeviceExt;

pub struct Tex {
    pub tex: wgpu::Texture,
    pub view: wgpu::TextureView,
}

pub fn mips_rgba(w: u32, h: u32, rgba: Vec<u8>) -> Vec<(u32, u32, Vec<u8>)> {
    let mut out = vec![(w, h, rgba)];
    loop {
        let (pw, ph, ref p) = *out.last().unwrap();
        if pw == 1 && ph == 1 {
            break;
        }
        let (nw, nh) = ((pw / 2).max(1), (ph / 2).max(1));
        let mut n = vec![0u8; (nw * nh * 4) as usize];
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let mut s = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let sx = (x * 2 + dx).min(pw - 1);
                        let sy = (y * 2 + dy).min(ph - 1);
                        s += p[((sy * pw + sx) * 4 + c) as usize] as u32;
                    }
                    n[((y * nw + x) * 4 + c) as usize] = (s / 4) as u8;
                }
            }
        }
        out.push((nw, nh, n));
    }
    out
}

pub fn upload_rgba(dev: &wgpu::Device, q: &wgpu::Queue, w: u32, h: u32, rgba: Vec<u8>, srgb: bool, label: &str) -> Tex {
    let levels = mips_rgba(w, h, rgba);
    let tex = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm },
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (lv, (lw, lh, data)) in levels.iter().enumerate() {
        q.write_texture(
            wgpu::ImageCopyTexture { texture: &tex, mip_level: lv as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            data,
            wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(lw * 4), rows_per_image: Some(*lh) },
            wgpu::Extent3d { width: *lw, height: *lh, depth_or_array_layers: 1 },
        );
    }
    let view = tex.create_view(&Default::default());
    Tex { tex, view }
}

pub fn solid(dev: &wgpu::Device, q: &wgpu::Queue, c: [u8; 4], srgb: bool) -> Tex {
    upload_rgba(dev, q, 1, 1, c.to_vec(), srgb, "solid")
}

/// Cache de imagens por caminho (+ espaço de cor).
#[derive(Default)]
pub struct Cache {
    pub map: HashMap<(String, bool), std::rc::Rc<Tex>>,
}
impl Cache {
    pub fn get(&mut self, dev: &wgpu::Device, q: &wgpu::Queue, path: &str, srgb: bool) -> anyhow::Result<std::rc::Rc<Tex>> {
        if let Some(t) = self.map.get(&(path.to_string(), srgb)) {
            return Ok(t.clone());
        }
        let img = image::open(path).map_err(|e| anyhow::anyhow!("{path}: {e}"))?.to_rgba8();
        let (w, h) = img.dimensions();
        let t = std::rc::Rc::new(upload_rgba(dev, q, w, h, img.into_raw(), srgb, path));
        self.map.insert((path.to_string(), srgb), t.clone());
        Ok(t)
    }
}

pub struct Env {
    pub radiance: Tex,
    pub irradiance: Tex,
}

fn up_f16(dev: &wgpu::Device, q: &wgpu::Queue, w: u32, h: u32, px: &[[f32; 3]], label: &str) -> Tex {
    let data: Vec<half::f16> = px.iter().flat_map(|c| [c[0], c[1], c[2], 1.0]).map(half::f16::from_f32).collect();
    let tex = dev.create_texture_with_data(
        q,
        &wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&data),
    );
    let view = tex.create_view(&Default::default());
    Tex { tex, view }
}

/// HDRI (ou cor única) → textura de radiância + irradiância difusa (convolução cosseno numa grade 64×32).
pub fn load_env(dev: &wgpu::Device, q: &wgpu::Queue, hdr: Option<&str>, color: [f32; 3]) -> anyhow::Result<Env> {
    let (w, h, px): (u32, u32, Vec<[f32; 3]>) = match hdr {
        Some(p) if std::path::Path::new(p).exists() => {
            let img = image::open(p)?.to_rgb32f();
            let (w, h) = img.dimensions();
            (w, h, img.pixels().map(|p| p.0).collect())
        }
        _ => (2, 1, vec![color, color]),
    };
    // reduz para 128×64 (média por bloco) para a convolução
    let (sw, sh) = (128u32, 64u32);
    let mut small = vec![[0f32; 3]; (sw * sh) as usize];
    for y in 0..sh {
        for x in 0..sw {
            let (x0, x1) = (x * w / sw, ((x + 1) * w / sw).max(x * w / sw + 1));
            let (y0, y1) = (y * h / sh, ((y + 1) * h / sh).max(y * h / sh + 1));
            let mut s = [0f32; 3];
            let mut n = 0.0;
            for yy in y0..y1.min(h) {
                for xx in x0..x1.min(w) {
                    let c = px[(yy * w + xx) as usize];
                    s[0] += c[0];
                    s[1] += c[1];
                    s[2] += c[2];
                    n += 1.0;
                }
            }
            small[(y * sw + x) as usize] = [s[0] / n, s[1] / n, s[2] / n];
        }
    }
    // direção de cada texel (convenção equiretangular do Blender) e ângulo sólido
    let dir = |x: f32, y: f32, ww: u32, hh: u32| -> ([f32; 3], f32) {
        let u = (x + 0.5) / ww as f32;
        let v = 1.0 - (y + 0.5) / hh as f32;
        let phi = -(u - 0.5) * std::f32::consts::TAU;
        let th = (v - 0.5) * std::f32::consts::PI;
        ([th.cos() * phi.cos(), th.cos() * phi.sin(), th.sin()], th.cos())
    };
    let (iw, ih) = (64u32, 32u32);
    let mut irr = vec![[0f32; 3]; (iw * ih) as usize];
    let dirs: Vec<([f32; 3], f32)> = (0..sh).flat_map(|y| (0..sw).map(move |x| (x, y))).map(|(x, y)| dir(x as f32, y as f32, sw, sh)).collect();
    let dw = (std::f32::consts::TAU / sw as f32) * (std::f32::consts::PI / sh as f32);
    for y in 0..ih {
        for x in 0..iw {
            let (n, _) = dir(x as f32, y as f32, iw, ih);
            let mut s = [0f32; 3];
            for (k, (d, cw)) in dirs.iter().enumerate() {
                let c = n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
                if c > 0.0 {
                    let f = c * cw * dw;
                    let l = small[k];
                    s[0] += l[0] * f;
                    s[1] += l[1] * f;
                    s[2] += l[2] * f;
                }
            }
            irr[(y * iw + x) as usize] = s; // irradiância E(n); o shader usa albedo/π · E
        }
    }
    Ok(Env { radiance: up_f16(dev, q, w, h, &px, "env"), irradiance: up_f16(dev, q, iw, ih, &irr, "irr") })
}
