//! Textures: loads images with mipmaps (CPU) and the sky HDRI + irradiance map (diffuse ambient light).
use std::collections::HashMap;
use wgpu::util::DeviceExt;

pub struct Tex {
    #[allow(dead_code)]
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

/// Image cache by path (+ color space).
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
    /// 2D CDF for importance sampling the HDRI/sky in the path tracer (`[cw, ch, 0, 0]` + marginal + cond + pdf)
    pub cdf: Vec<f32>,
    pub has_cdf: bool,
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

/// Physical sky (single-scattering atmosphere model: Rayleigh + Mie + ozone + sun disc, Nishita style)
/// in a 512×256 HDR equirectangular texture in Lampião's convention (+Z up).
pub fn nishita_sky(sky: &crate::scene::Sky) -> (u32, u32, Vec<[f32; 3]>) {
    const RE: f32 = 6_360_000.0;
    const RA: f32 = 6_420_000.0;
    const HR: f32 = 8_000.0;
    const HM: f32 = 1_200.0;
    const VIEW_STEPS: usize = 16;
    const SUN_STEPS: usize = 8;

    let air = sky.air.max(0.0);
    let dust = sky.dust.max(0.0);
    let ozone = sky.ozone.max(0.0);
    let beta_r = [5.802e-6 * air, 13.558e-6 * air, 33.1e-6 * air];
    let beta_ms = 3.996e-6 * dust;
    let beta_mt = 4.440e-6 * dust;
    let beta_o = [0.650e-6 * ozone, 1.881e-6 * ozone, 0.085e-6 * ozone];
    let g_mie = 0.76f32;

    let (elev, sun_dir) = if let Some(hour) = sky.hour {
        let d = crate::weather::sun_direction(hour, sky.day, sky.latitude, sky.north);
        (d.z.clamp(-1.0, 1.0).asin(), [d.x, d.y, d.z])
    } else {
        let elev = sky.sun_elevation.clamp(-0.15, std::f32::consts::FRAC_PI_2);
        let az = sky.sun_rotation;
        (elev, [elev.cos() * az.cos(), elev.cos() * az.sin(), elev.sin()])
    };
    let obs_r = RE + sky.altitude.clamp(0.0, 59_000.0);
    let obs = [0.0f32, 0.0, obs_r];

    let ray_sphere = |ro: [f32; 3], rd: [f32; 3], r: f32| -> Option<(f32, f32)> {
        let b = ro[0] * rd[0] + ro[1] * rd[1] + ro[2] * rd[2];
        let c = ro[0] * ro[0] + ro[1] * ro[1] + ro[2] * ro[2] - r * r;
        let disc = b * b - c;
        if disc < 0.0 { return None; }
        let s = disc.sqrt();
        Some((-b - s, -b + s))
    };
    let densities = |h: f32| -> (f32, f32, f32) {
        let hh = h.max(0.0);
        let dr = (-hh / HR).exp();
        let dm = (-hh / HM).exp();
        let do3 = (1.0 - (hh - 25_000.0).abs() / 15_000.0).max(0.0);
        (dr, dm, do3)
    };
    let optical_depth = |ro: [f32; 3], rd: [f32; 3], dist: f32, steps: usize| -> [f32; 3] {
        let ds = dist / steps as f32;
        let (mut sr, mut sm, mut so) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..steps {
            let t = (i as f32 + 0.5) * ds;
            let p = [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
            let h = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - RE;
            let (dr, dm, do3) = densities(h);
            sr += dr * ds;
            sm += dm * ds;
            so += do3 * ds;
        }
        [
            beta_r[0] * sr + beta_mt * sm + beta_o[0] * so,
            beta_r[1] * sr + beta_mt * sm + beta_o[1] * so,
            beta_r[2] * sr + beta_mt * sm + beta_o[2] * so,
        ]
    };

    // solar irradiance at the top of the atmosphere (calibrated for natural exposure at 1.0)
    let sun_e = [22.0f32, 21.5, 20.5];
    let sun_r = sky.sun_size.max(1e-4) * 0.5;
    let cos_sun_rad = sun_r.cos();
    let solid_sun = std::f32::consts::TAU * (1.0 - cos_sun_rad).max(1e-8);
    let sun_disc_scale = sky.sun_intensity.max(0.0) / solid_sun.max(1e-5);
    let aa_ang = std::f32::consts::TAU / 512.0 * 0.75;

    let eval_sky = |d: [f32; 3]| -> [f32; 3] {
        let Some((_, t_atmo)) = ray_sphere(obs, d, RA) else { return [0.0; 3]; };
        let tmax = t_atmo.max(0.0);
        let ds = tmax / VIEW_STEPS as f32;
        let cos_th = d[0] * sun_dir[0] + d[1] * sun_dir[1] + d[2] * sun_dir[2];
        let phase_r = 3.0 / (16.0 * std::f32::consts::PI) * (1.0 + cos_th * cos_th);
        let g2 = g_mie * g_mie;
        let phase_m = (3.0 / (8.0 * std::f32::consts::PI))
            * ((1.0 - g2) * (1.0 + cos_th * cos_th))
            / ((2.0 + g2) * (1.0 + g2 - 2.0 * g_mie * cos_th).max(1e-4).powf(1.5));

        let mut od_v = [0.0f32; 3];
        let mut lum = [0.0f32; 3];
        for i in 0..VIEW_STEPS {
            let t = (i as f32 + 0.5) * ds;
            let p = [obs[0] + d[0] * t, obs[1] + d[1] * t, obs[2] + d[2] * t];
            let h = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - RE;
            let (dr, dm, do3) = densities(h);
            let step_od = [
                (beta_r[0] * dr + beta_mt * dm + beta_o[0] * do3) * ds,
                (beta_r[1] * dr + beta_mt * dm + beta_o[1] * do3) * ds,
                (beta_r[2] * dr + beta_mt * dm + beta_o[2] * do3) * ds,
            ];
            let mid_od = [od_v[0] + step_od[0] * 0.5, od_v[1] + step_od[1] * 0.5, od_v[2] + step_od[2] * 0.5];
            od_v[0] += step_od[0];
            od_v[1] += step_od[1];
            od_v[2] += step_od[2];

            // Earth's shadow in the sun's direction
            if let Some((e0, e1)) = ray_sphere(p, sun_dir, RE) {
                if e0 > 0.0 && e1 > 0.0 { continue; }
            }
            let Some((_, ts)) = ray_sphere(p, sun_dir, RA) else { continue; };
            if ts <= 0.0 { continue; }
            let od_s = optical_depth(p, sun_dir, ts, SUN_STEPS);
            for c in 0..3 {
                let tr = (-(mid_od[c] + od_s[c])).exp();
                let sc = beta_r[c] * dr * phase_r + beta_ms * dm * phase_m;
                lum[c] += sun_e[c] * tr * sc * ds;
            }
        }
        if sky.sun_disc {
            let ang = cos_th.clamp(-1.0, 1.0).acos();
            if ang < sun_r + aa_ang {
                let blocked = ray_sphere(obs, sun_dir, RE).is_some_and(|(e0, e1)| e0 > 0.0 && e1 > 0.0);
                if !blocked {
                    let t_aa = ((sun_r + aa_ang - ang) / (2.0 * aa_ang)).clamp(0.0, 1.0);
                    let w_disc = t_aa * t_aa * (3.0 - 2.0 * t_aa);
                    for c in 0..3 {
                        let tr = (-od_v[c]).exp();
                        // clamp to avoid overflowing f16 (max ~65504)
                        lum[c] = (lum[c] + sun_e[c] * tr * sun_disc_scale * 0.05 * w_disc).min(4000.0);
                    }
                }
            }
        }
        lum
    };

    // radiance at the zenith and at the horizon in the sun's direction to color the lower hemisphere (diffuse ground)
    let zenith = eval_sky([0.0, 0.0, 1.0]);
    let sun_lit = elev.sin().max(0.0);
    let ground_base = [
        0.04 + 0.14 * zenith[0] + 0.18 * sun_lit,
        0.038 + 0.14 * zenith[1] + 0.16 * sun_lit,
        0.035 + 0.14 * zenith[2] + 0.12 * sun_lit,
    ];

    let (w, h) = (512u32, 256u32);
    let mut px = vec![[0f32; 3]; (w * h) as usize];
    for y in 0..h {
        let v = 1.0 - (y as f32 + 0.5) / h as f32;
        let th = (v - 0.5) * std::f32::consts::PI;
        let (ct, st) = (th.cos(), th.sin());
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let phi = -(u - 0.5) * std::f32::consts::TAU;
            let d = [ct * phi.cos(), ct * phi.sin(), st];
            px[(y * w + x) as usize] = if st >= 0.0 {
                let clear = eval_sky(d);
                if let Some(ref cl) = sky.clouds {
                    crate::weather::shade_sky_clouds(
                        clear,
                        glam::Vec3::from(d),
                        glam::Vec3::from(sun_dir),
                        cl,
                        sky.altitude,
                    )
                } else {
                    clear
                }
            } else {
                let k = (1.0 + st * 0.6).max(0.25);
                [ground_base[0] * k, ground_base[1] * k, ground_base[2] * k]
            };
        }
    }
    (w, h, px)
}

/// Builds the 2D CDF (per-row marginal + per-column conditional + PDF map) for importance sampling
/// the environment in the path tracer. Flat layout: `[cw, ch, 0, 0]` + `marginal[ch]` + `cond[ch*cw]` + `pdf[ch*cw]`.
pub fn build_env_cdf(w: u32, h: u32, px: &[[f32; 3]]) -> (Vec<f32>, bool) {
    if w <= 2 && h <= 1 {
        return (vec![0.0; 4], false);
    }
    let cw = w.min(256);
    let ch = h.min(128);
    let n = (cw * ch) as usize;
    let mut wgt = vec![0f32; n];
    let mut tot = 0.0f64;
    for y in 0..ch {
        let v = 1.0 - (y as f32 + 0.5) / ch as f32;
        let th = (v - 0.5) * std::f32::consts::PI;
        let sin_polar = th.cos().max(1e-4);
        let y0 = y * h / ch;
        let y1 = ((y + 1) * h / ch).max(y0 + 1).min(h);
        for x in 0..cw {
            let x0 = x * w / cw;
            let x1 = ((x + 1) * w / cw).max(x0 + 1).min(w);
            let mut s = 0.0f32;
            let mut cnt = 0.0f32;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let c = px[(yy * w + xx) as usize];
                    let l = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(0.0);
                    s += l;
                    cnt += 1.0;
                }
            }
            let cell = (s / cnt.max(1.0)) * sin_polar;
            wgt[(y * cw + x) as usize] = cell;
            tot += cell as f64;
        }
    }
    if tot <= 1e-12 {
        return (vec![0.0; 4], false);
    }
    let mut out = Vec::with_capacity(4 + ch as usize + 2 * n);
    out.extend_from_slice(&[cw as f32, ch as f32, 0.0, 0.0]);
    let mut row_sums = vec![0.0f64; ch as usize];
    for y in 0..ch as usize {
        let mut rs = 0.0f64;
        for x in 0..cw as usize {
            rs += wgt[y * cw as usize + x] as f64;
        }
        row_sums[y] = rs;
    }
    let mut acc_r = 0.0f64;
    for y in 0..ch as usize {
        acc_r += row_sums[y] / tot;
        out.push(if y + 1 == ch as usize { 1.0 } else { (acc_r as f32).min(1.0) });
    }
    for y in 0..ch as usize {
        let rs = row_sums[y];
        let mut acc_c = 0.0f64;
        for x in 0..cw as usize {
            if rs > 1e-15 {
                acc_c += wgt[y * cw as usize + x] as f64 / rs;
            } else {
                acc_c = (x + 1) as f64 / cw as f64;
            }
            out.push(if x + 1 == cw as usize { 1.0 } else { (acc_c as f32).min(1.0) });
        }
    }
    for k in 0..n {
        out.push((wgt[k] as f64 / tot) as f32);
    }
    (out, true)
}

/// HDRI, Nishita physical sky (or a single color) → radiance texture + diffuse irradiance + 2D CDF.
pub fn load_env(dev: &wgpu::Device, q: &wgpu::Queue, hdr: Option<&str>, sky: Option<&crate::scene::Sky>, color: [f32; 3]) -> anyhow::Result<Env> {
    let (w, h, px): (u32, u32, Vec<[f32; 3]>) = match hdr {
        Some(p) if std::path::Path::new(p).exists() => {
            let img = image::open(p)?.to_rgb32f();
            let (w, h) = img.dimensions();
            (w, h, img.pixels().map(|p| p.0).collect())
        }
        _ => match sky {
            Some(sk) => nishita_sky(sk),
            None => (2, 1, vec![color, color]),
        },
    };
    let (cdf, has_cdf) = build_env_cdf(w, h, &px);
    // downsample to 128×64 (block mean) for the convolution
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
    // direction of each texel (Blender's equirectangular convention) and solid angle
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
            irr[(y * iw + x) as usize] = s; // irradiance E(n); the shader uses albedo/π · E
        }
    }
    Ok(Env { radiance: up_f16(dev, q, w, h, &px, "env"), irradiance: up_f16(dev, q, iw, ih, &irr, "irr"), cdf, has_cdf })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nishita_makes_a_blue_sky_and_a_warm_sunset() {
        let dia: crate::scene::Sky = serde_json::from_str(r#"{"sun_elevation":0.7,"sun_rotation":0.0}"#).unwrap();
        let (w, h, px) = nishita_sky(&dia);
        assert_eq!((w, h), (512, 256));
        assert!(px.iter().all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)));
        // zenith (row 0) at noon is blue
        let zen = px[0];
        assert!(zen[2] > zen[0] * 1.4, "the zenith should be blue: {zen:?}");
        // sunset: sun near the horizon (2° elevation); towards the sun (u=0.5, v≈0.5) it is redder than blue
        let por: crate::scene::Sky = serde_json::from_str(r#"{"sun_elevation":0.035,"sun_rotation":0.0,"sun_disc":false}"#).unwrap();
        let (_, _, px_p) = nishita_sky(&por);
        let horiz_sun = px_p[(124 * w + w / 2) as usize];
        assert!(horiz_sun[0] > horiz_sun[2], "the horizon at sunset should be warm: {horiz_sun:?}");
    }

    #[test]
    fn environment_cdf_sums_to_one_and_peaks_at_the_sun() {
        // a 2×1 solid color turns the CDF off
        let (_, on) = build_env_cdf(2, 1, &[[0.5; 3], [0.5; 3]]);
        assert!(!on);
        // 16×8 grid with a bright sun in cell (8, 2)
        let (w, h) = (16u32, 8u32);
        let mut px = vec![[0.01f32; 3]; (w * h) as usize];
        px[(2 * w + 8) as usize] = [100.0, 100.0, 100.0];
        let (cdf, on) = build_env_cdf(w, h, &px);
        assert!(on);
        assert_eq!(cdf[0] as u32, w);
        assert_eq!(cdf[1] as u32, h);
        let marg = &cdf[4..4 + h as usize];
        assert!((marg[h as usize - 1] - 1.0).abs() < 1e-5);
        assert!(marg.windows(2).all(|a| a[1] >= a[0]));
        let pdf_off = 4 + h as usize + (w * h) as usize;
        let pdf = &cdf[pdf_off..pdf_off + (w * h) as usize];
        let sum: f32 = pdf.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "PDF sum = {sum}");
        assert!(pdf[(2 * w + 8) as usize] > 0.9, "the sun should concentrate the PDF");
    }
}
