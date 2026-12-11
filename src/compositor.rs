//! Post-render compositor: a chain of nodes in float RGBA applied after the render
//! (in both engines, `raster` and `path`). With no nodes configured, it does not change a single bit of the image.

use crate::gpu::Pix;
use serde::Deserialize;

fn d_one() -> f32 { 1.0 }
fn d_ones3() -> [f32; 3] { [1.0, 1.0, 1.0] }
fn d_half() -> f32 { 0.5 }
fn d_blur() -> f32 { 3.0 }
fn d_glare_th() -> f32 { 0.8 }
fn d_glare_str() -> f32 { 0.4 }
fn d_vig() -> f32 { 0.45 }
fn d_vig_soft() -> f32 { 0.5 }
fn d_mix_mode() -> String { "mix".into() }
fn d_grain() -> f32 { 0.04 }
fn d_halation_th() -> f32 { 0.7 }
fn d_halation_str() -> f32 { 0.25 }
fn d_halation_r() -> f32 { 12.0 }
fn d_halation_tint() -> [f32; 3] { [1.0, 0.28, 0.08] }

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum CompNode {
    /// exposure adjustment in stops (2^stops)
    Exposure { stops: f32 },
    /// ASC-CDL / Lift-Gamma-Gain correction
    ColorBalance {
        #[serde(default)]
        lift: [f32; 3],
        #[serde(default = "d_ones3")]
        gamma: [f32; 3],
        #[serde(default = "d_ones3")]
        gain: [f32; 3],
    },
    /// hue (-0.5..0.5), saturation (0..2), value (0..2)
    HueSat {
        #[serde(default)]
        hue: f32,
        #[serde(default = "d_one")]
        sat: f32,
        #[serde(default = "d_one")]
        val: f32,
    },
    /// Gaussian blur of radius `radius` pixels (σ = radius/2): exact and separable up to 32 px;
    /// above, progressive with downsampling (like Blender 5.4's Fast Gaussian), no radius cap
    Blur {
        #[serde(default = "d_blur")]
        radius: f32,
    },
    /// bloom/glare over pixels above `threshold`
    Glare {
        #[serde(default = "d_glare_th")]
        threshold: f32,
        #[serde(default = "d_glare_str")]
        strength: f32,
        #[serde(default = "d_blur")]
        radius: f32,
    },
    /// radial vignette (darkens the edges)
    Vignette {
        #[serde(default = "d_vig")]
        strength: f32,
        #[serde(default = "d_vig_soft")]
        softness: f32,
    },
    /// radial lens distortion (k1 > 0 = barrel, k1 < 0 = pincushion) + optional chromatic dispersion
    LensDistortion {
        #[serde(default)]
        distort: f32,
        #[serde(default)]
        dispersion: f32,
    },
    /// nitidez (unsharp mask)
    Sharpen {
        #[serde(default = "d_half")]
        amount: f32,
    },
    /// mix with a solid color (`mix` | `multiply` | `screen` | `add`)
    MixColor {
        color: [f32; 3],
        #[serde(default = "d_half")]
        fac: f32,
        #[serde(default = "d_mix_mode")]
        mode: String,
    },
    /// film grain: monochrome noise added in display space, strongest in the mid-tones, new every frame
    /// (`amount` ≈ standard deviation in display values, `size` in px, `seed` picks another pattern)
    FilmGrain {
        #[serde(default = "d_grain")]
        amount: f32,
        #[serde(default = "d_one")]
        size: f32,
        #[serde(default)]
        seed: u32,
    },
    /// halation: the red-orange glow film shows around highlights (light scattered back through the
    /// emulsion); like `glare`, but tinted and wide
    Halation {
        #[serde(default = "d_halation_th")]
        threshold: f32,
        #[serde(default = "d_halation_str")]
        strength: f32,
        #[serde(default = "d_halation_r")]
        radius: f32,
        #[serde(default = "d_halation_tint")]
        tint: [f32; 3],
    },
    /// anime impact frame: for `hold` frames from each of `frames`, the picture turns into `invert` (negative),
    /// `ink` (hard black-and-white by luminance, `color` as the paper) or `flash` (blown toward `color`)
    Impact {
        frames: Vec<i64>,
        #[serde(default = "d_two")]
        hold: i64,
        #[serde(default = "d_impact_mode")]
        mode: String,
        #[serde(default = "d_ones3")]
        color: [f32; 3],
    },
    /// radial speed lines (manga focus lines) around `center` (0..1 of the frame, y down), between frames
    /// `from`..`to` (every frame when absent); a new seeded pattern every `every` frames (2 = on twos)
    SpeedLines {
        #[serde(default)]
        from: Option<i64>,
        #[serde(default)]
        to: Option<i64>,
        #[serde(default = "d_center")]
        center: [f32; 2],
        #[serde(default = "d_lines")]
        count: u32,
        /// clear radius around the center, as a fraction of the half diagonal
        #[serde(default = "d_inner")]
        inner: f32,
        /// line width at the frame edge, px
        #[serde(default = "d_line_w")]
        width: f32,
        #[serde(default = "d_ones3")]
        color: [f32; 3],
        #[serde(default = "d_line_op")]
        opacity: f32,
        #[serde(default = "d_two")]
        every: i64,
        #[serde(default)]
        seed: u32,
    },
}

fn d_two() -> i64 { 2 }
fn d_impact_mode() -> String { "invert".into() }
fn d_center() -> [f32; 2] { [0.5, 0.5] }
fn d_lines() -> u32 { 72 }
fn d_inner() -> f32 { 0.45 }
fn d_line_w() -> f32 { 5.0 }
fn d_line_op() -> f32 { 0.85 }

/// Seeded value in [0, 1) for line `i` of pattern `k`.
fn rnd(seed: u32, k: i64, i: u32, salt: u64) -> f32 {
    (hash_unit(k, i as i64, salt ^ ((seed as u64) << 20)) + 1.0) * 0.5
}

/// Hash of a lattice point to [-1, 1] (SplitMix64).
fn hash_unit(x: i64, y: i64, salt: u64) -> f32 {
    let mut z = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ salt;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

/// Grain value at pixel (x, y): the sum of two hashes (a triangular distribution, closer to film than uniform),
/// on a lattice of `size` px read bilinearly so larger grain stays soft. Unit standard deviation.
fn grain_at(x: usize, y: usize, size: f32, salt: u64) -> f32 {
    let g = |ix: i64, iy: i64| hash_unit(ix, iy, salt) + hash_unit(ix, iy, salt ^ 0x5851_F42D_4C95_7F2D);
    let tri_sd = (2.0f32 / 3.0).sqrt();
    if size <= 1.0 {
        return g(x as i64, y as i64) / tri_sd;
    }
    let (fx, fy) = ((x as f32 + 0.5) / size, (y as f32 + 0.5) / size);
    let (x0, y0) = (fx.floor(), fy.floor());
    let (tx, ty) = (fx - x0, fy - y0);
    let (x0, y0) = (x0 as i64, y0 as i64);
    let a = g(x0, y0) + (g(x0 + 1, y0) - g(x0, y0)) * tx;
    let b = g(x0, y0 + 1) + (g(x0 + 1, y0 + 1) - g(x0, y0 + 1)) * tx;
    // Bilinear mixing lowers the spread; this keeps `amount` meaning about the same at every size.
    let w2 = |t: f32| (1.0 - t).powi(2) + t * t;
    (a + (b - a) * ty) / (tri_sd * (w2(tx) * w2(ty)).sqrt())
}

fn srgb_to_lin(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}
fn lin_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let h = if d < 1e-6 {
        0.0
    } else if mx == r {
        ((g - b) / d).rem_euclid(6.0) / 6.0
    } else if mx == g {
        ((b - r) / d + 2.0) / 6.0
    } else {
        ((r - g) / d + 4.0) / 6.0
    };
    let s = if mx < 1e-6 { 0.0 } else { d / mx };
    (h, s, mx)
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h = h.rem_euclid(1.0) * 6.0;
    let i = h.floor() as i32;
    let f = h - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match i % 6 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// Radius up to which the Gaussian is exact and separable; above it, the blur is progressive.
const EXACT_BLUR_RADIUS: f32 = 32.0;

/// Gaussian blur with σ = radius/2. Up to `EXACT_BLUR_RADIUS` it is the exact kernel (bit for bit the
/// previous one); above, instead of capping the radius at 32 px, the image is halved (2×2 mean) until the radius
/// fits, blurred there with the residual σ and upsampled back by bilinear interpolation. The variance that the
/// 2×2 means and the bilinear add is subtracted from the residual σ, so the result follows the Gaussian.
fn gaussian_blur(buf: &[[f32; 4]], w: usize, h: usize, radius: f32) -> Vec<[f32; 4]> {
    if radius <= EXACT_BLUR_RADIUS || w < 2 || h < 2 {
        return gaussian_exact(buf, w, h, (radius.ceil() as usize).clamp(1, 32), (radius * 0.5).max(0.5));
    }
    let sigma = radius * 0.5;
    let mut levels = vec![(buf.to_vec(), w, h)];
    let mut k = 0i32;
    while radius / (1u32 << k) as f32 > EXACT_BLUR_RADIUS {
        let (b, lw, lh) = levels.last().unwrap();
        if *lw < 2 || *lh < 2 { break; }
        levels.push(downsample2(b, *lw, *lh));
        k += 1;
    }
    // variance (px² of the original image) already applied by each level's 2×2 mean and by each
    // upsample's bilinear: 2 px box at level i → 4^i/4·(1/3); tent of half-width 2^j → 4^j/6
    let scale = (1u64 << (2 * k)) as f32;
    let spent: f32 = (0..k).map(|i| (1u64 << (2 * i)) as f32 / 12.0).sum::<f32>() + (1..=k).map(|j| (1u64 << (2 * j)) as f32 / 6.0).sum::<f32>();
    let sk = ((sigma * sigma - spent).max(0.25) / scale).sqrt();
    let (b, lw, lh) = levels.pop().unwrap();
    let mut cur = gaussian_exact(&b, lw, lh, ((3.0 * sk).ceil() as usize).max(1), sk);
    let (mut cw, mut ch) = (lw, lh);
    while let Some((_, tw, th)) = levels.pop() {
        cur = upsample_to(&cur, cw, ch, tw, th);
        cw = tw;
        ch = th;
    }
    cur
}

/// 2×2 mean (an odd border repeats the last column/row)
fn downsample2(b: &[[f32; 4]], w: usize, h: usize) -> (Vec<[f32; 4]>, usize, usize) {
    let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = vec![[0.0f32; 4]; nw * nh];
    for y in 0..nh {
        for x in 0..nw {
            let (x0, y0) = (2 * x, 2 * y);
            let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
            let o = &mut out[y * nw + x];
            for c in 0..4 {
                o[c] = 0.25 * (b[y0 * w + x0][c] + b[y0 * w + x1][c] + b[y1 * w + x0][c] + b[y1 * w + x1][c]);
            }
        }
    }
    (out, nw, nh)
}

/// bilinear upsample: pixel i of the coarse level covers pixels 2i and 2i+1 of the fine one (center at 2i+0.5)
fn upsample_to(b: &[[f32; 4]], w: usize, h: usize, tw: usize, th: usize) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0f32; 4]; tw * th];
    for y in 0..th {
        let fy = ((y as f32 - 0.5) * 0.5).clamp(0.0, (h - 1) as f32);
        let (y0, ty) = (fy.floor() as usize, fy.fract());
        let y1 = (y0 + 1).min(h - 1);
        for x in 0..tw {
            let fx = ((x as f32 - 0.5) * 0.5).clamp(0.0, (w - 1) as f32);
            let (x0, tx) = (fx.floor() as usize, fx.fract());
            let x1 = (x0 + 1).min(w - 1);
            let o = &mut out[y * tw + x];
            for c in 0..4 {
                let a = b[y0 * w + x0][c] * (1.0 - tx) + b[y0 * w + x1][c] * tx;
                let d = b[y1 * w + x0][c] * (1.0 - tx) + b[y1 * w + x1][c] * tx;
                o[c] = a * (1.0 - ty) + d * ty;
            }
        }
    }
    out
}

fn gaussian_exact(buf: &[[f32; 4]], w: usize, h: usize, r: usize, sigma: f32) -> Vec<[f32; 4]> {
    let mut kern = vec![0.0f32; r * 2 + 1];
    let mut sum = 0.0f32;
    for i in 0..kern.len() {
        let x = i as f32 - r as f32;
        let v = (-0.5 * (x / sigma).powi(2)).exp();
        kern[i] = v;
        sum += v;
    }
    for v in &mut kern { *v /= sum; }

    let mut tmp = vec![[0.0f32; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for k in 0..kern.len() {
                let sx = (x as isize + k as isize - r as isize).clamp(0, w as isize - 1) as usize;
                let p = buf[y * w + sx];
                let kw = kern[k];
                for c in 0..4 { acc[c] += p[c] * kw; }
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![[0.0f32; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for k in 0..kern.len() {
                let sy = (y as isize + k as isize - r as isize).clamp(0, h as isize - 1) as usize;
                let p = tmp[sy * w + x];
                let kw = kern[k];
                for c in 0..4 { acc[c] += p[c] * kw; }
            }
            out[y * w + x] = acc;
        }
    }
    out
}

fn sample_bilinear(buf: &[[f32; 4]], w: usize, h: usize, u: f32, v: f32) -> [f32; 4] {
    let x = (u * (w - 1) as f32).clamp(0.0, (w - 1) as f32);
    let y = (v * (h - 1) as f32).clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let p00 = buf[y0 * w + x0];
    let p10 = buf[y0 * w + x1];
    let p01 = buf[y1 * w + x0];
    let p11 = buf[y1 * w + x1];
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let a = p00[c] + (p10[c] - p00[c]) * fx;
        let b = p01[c] + (p11[c] - p01[c]) * fx;
        out[c] = a + (b - a) * fy;
    }
    out
}

/// `apply_at` for frame 0.
#[cfg(test)]
pub fn apply(pix: Pix, w: u32, h: u32, nodes: &[CompNode], px_scale: f32) -> Pix {
    apply_at(pix, w, h, nodes, px_scale, 0)
}

/// Applies the compositor node list in linear float RGBA over `pix` for frame `frame` (nodes that change over
/// time, `film_grain`, take a new pattern each frame). `px_scale` multiplies the pixel values (`blur`, `glare`,
/// `halation` radii, grain `size`): rendered width / width they were written for (1 in a normal render — and then
/// nothing changes bit for bit).
pub fn apply_at(pix: Pix, w: u32, h: u32, nodes: &[CompNode], px_scale: f32, frame: i64) -> Pix {
    if nodes.is_empty() || w == 0 || h == 0 {
        return pix;
    }
    let (wu, hu) = (w as usize, h as usize);
    let mut buf: Vec<[f32; 4]> = match &pix {
        Pix::U8(b) => b
            .chunks_exact(4)
            .map(|p| [srgb_to_lin(p[0] as f32 / 255.0), srgb_to_lin(p[1] as f32 / 255.0), srgb_to_lin(p[2] as f32 / 255.0), p[3] as f32 / 255.0])
            .collect(),
        Pix::U16(b) => b
            .chunks_exact(4)
            .map(|p| [srgb_to_lin(p[0] as f32 / 65535.0), srgb_to_lin(p[1] as f32 / 65535.0), srgb_to_lin(p[2] as f32 / 65535.0), p[3] as f32 / 65535.0])
            .collect(),
        Pix::F32(b) => b.chunks_exact(4).map(|p| [p[0], p[1], p[2], p[3]]).collect(),
    };

    for node in nodes {
        match node {
            CompNode::Exposure { stops } => {
                let k = 2.0f32.powf(*stops);
                for p in &mut buf { p[0] *= k; p[1] *= k; p[2] *= k; }
            }
            CompNode::ColorBalance { lift, gamma, gain } => {
                for p in &mut buf {
                    for c in 0..3 {
                        let v = (p[c] * gain[c] + lift[c]).max(0.0);
                        let g = gamma[c].max(0.05);
                        p[c] = v.powf(1.0 / g);
                    }
                }
            }
            CompNode::HueSat { hue, sat, val } => {
                for p in &mut buf {
                    let (h0, s0, v0) = rgb_to_hsv(p[0].max(0.0), p[1].max(0.0), p[2].max(0.0));
                    let rgb = hsv_to_rgb(h0 + *hue, (s0 * *sat).clamp(0.0, 2.0), (v0 * *val).max(0.0));
                    p[0] = rgb[0]; p[1] = rgb[1]; p[2] = rgb[2];
                }
            }
            CompNode::Blur { radius } => {
                let radius = *radius * px_scale;
                if radius > 0.1 {
                    buf = gaussian_blur(&buf, wu, hu, radius);
                }
            }
            CompNode::Glare { threshold, strength, radius } => {
                let hi: Vec<[f32; 4]> = buf.iter().map(|p| {
                    let lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                    if lum > *threshold {
                        let k = (lum - *threshold) / lum.max(1e-5);
                        [p[0] * k, p[1] * k, p[2] * k, 0.0]
                    } else {
                        [0.0; 4]
                    }
                }).collect();
                let bl = gaussian_blur(&hi, wu, hu, (*radius * px_scale).max(1.0));
                for (p, g) in buf.iter_mut().zip(&bl) {
                    p[0] += g[0] * *strength;
                    p[1] += g[1] * *strength;
                    p[2] += g[2] * *strength;
                }
            }
            CompNode::Vignette { strength, softness } => {
                let soft = softness.max(0.05);
                for y in 0..hu {
                    let ny = (y as f32 + 0.5) / hu as f32 * 2.0 - 1.0;
                    for x in 0..wu {
                        let nx = (x as f32 + 0.5) / wu as f32 * 2.0 - 1.0;
                        let r = (nx * nx + ny * ny).sqrt();
                        let t = ((r - (1.0 - soft)) / soft).clamp(0.0, 1.0);
                        let smooth = t * t * (3.0 - 2.0 * t);
                        let f = 1.0 - smooth * strength.clamp(0.0, 1.0);
                        let p = &mut buf[y * wu + x];
                        p[0] *= f; p[1] *= f; p[2] *= f;
                    }
                }
            }
            CompNode::LensDistortion { distort, dispersion } => {
                let src = buf.clone();
                for y in 0..hu {
                    let ny = (y as f32 + 0.5) / hu as f32 * 2.0 - 1.0;
                    for x in 0..wu {
                        let nx = (x as f32 + 0.5) / wu as f32 * 2.0 - 1.0;
                        let r2 = nx * nx + ny * ny;
                        let sample_ch = |k: f32, ch: usize| {
                            let s = 1.0 + k * r2;
                            let u = (nx * s) * 0.5 + 0.5;
                            let v = (ny * s) * 0.5 + 0.5;
                            sample_bilinear(&src, wu, hu, u, v)[ch]
                        };
                        let p = &mut buf[y * wu + x];
                        p[0] = sample_ch(*distort + *dispersion, 0);
                        p[1] = sample_ch(*distort, 1);
                        p[2] = sample_ch(*distort - *dispersion, 2);
                    }
                }
            }
            CompNode::Sharpen { amount } => {
                let bl = gaussian_blur(&buf, wu, hu, 1.2);
                for (p, b) in buf.iter_mut().zip(&bl) {
                    for c in 0..3 {
                        p[c] = (p[c] + (p[c] - b[c]) * *amount).max(0.0);
                    }
                }
            }
            CompNode::MixColor { color, fac, mode } => {
                let f = fac.clamp(0.0, 1.0);
                for p in &mut buf {
                    for c in 0..3 {
                        let b = color[c];
                        let blended = match mode.as_str() {
                            "multiply" => p[c] * b,
                            "screen" => 1.0 - (1.0 - p[c].clamp(0.0, 1.0)) * (1.0 - b.clamp(0.0, 1.0)),
                            "add" => p[c] + b,
                            _ => b,
                        };
                        p[c] = p[c] + (blended - p[c]) * f;
                    }
                }
            }
            CompNode::FilmGrain { amount, size, seed } => {
                if *amount > 0.0 {
                    let size = (*size * px_scale).max(1.0);
                    let salt = (*seed as u64) << 32 ^ (frame as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
                    for y in 0..hu {
                        for x in 0..wu {
                            let n = grain_at(x, y, size, salt) * *amount;
                            let p = &mut buf[y * wu + x];
                            let d = [lin_to_srgb(p[0]), lin_to_srgb(p[1]), lin_to_srgb(p[2])];
                            let l = 0.2126 * d[0] + 0.7152 * d[1] + 0.0722 * d[2];
                            // half strength in the deepest shadows and brightest highlights, full in the mid-tones
                            let k = n * (0.5 + 2.0 * l * (1.0 - l));
                            for c in 0..3 {
                                // above display white the value keeps its headroom (an F32 render is not clipped)
                                p[c] = if p[c] > 1.0 { p[c] } else { srgb_to_lin((d[c] + k).clamp(0.0, 1.0)) };
                            }
                        }
                    }
                }
            }
            CompNode::Impact { frames, hold, mode, color } => {
                if frames.iter().any(|&f| frame >= f && frame < f + (*hold).max(1)) {
                    match mode.as_str() {
                        "ink" => {
                            for p in &mut buf {
                                let l = 0.2126 * lin_to_srgb(p[0]) + 0.7152 * lin_to_srgb(p[1]) + 0.0722 * lin_to_srgb(p[2]);
                                let v = if l > 0.5 { *color } else { [0.0; 3] };
                                p[0] = v[0];
                                p[1] = v[1];
                                p[2] = v[2];
                            }
                        }
                        "flash" => {
                            for p in &mut buf {
                                for c in 0..3 {
                                    p[c] = p[c] * 0.25 + color[c] * 0.9;
                                }
                            }
                        }
                        _ => {
                            for p in &mut buf {
                                for c in 0..3 {
                                    p[c] = srgb_to_lin(1.0 - lin_to_srgb(p[c].clamp(0.0, 1.0)));
                                }
                            }
                        }
                    }
                }
            }
            CompNode::SpeedLines { from, to, center, count, inner, width, color, opacity, every, seed } => {
                if from.is_none_or(|a| frame >= a) && to.is_none_or(|z| frame <= z) && *count > 0 {
                    let k = frame.div_euclid((*every).max(1));
                    let (cx, cy) = (center[0] * wu as f32, center[1] * hu as f32);
                    let half = 0.5 * ((wu * wu + hu * hu) as f32).sqrt();
                    let wpx = (*width * px_scale).max(0.5);
                    // line i: angle, start radius (fraction of half diagonal), width scale
                    let lines: Vec<(f32, f32, f32)> = (0..*count)
                        .map(|i| {
                            let a = (i as f32 + rnd(*seed, k, i, 1)) / *count as f32 * std::f32::consts::TAU;
                            (a, *inner + rnd(*seed, k, i, 2) * (1.0 - *inner) * 0.45, 0.35 + rnd(*seed, k, i, 3) * 0.9)
                        })
                        .collect();
                    for y in 0..hu {
                        for x in 0..wu {
                            let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                            let r = (dx * dx + dy * dy).sqrt();
                            let rn = r / half;
                            if rn <= *inner {
                                continue;
                            }
                            let th = dy.atan2(dx).rem_euclid(std::f32::consts::TAU);
                            let mut cov = 0.0f32;
                            for &(a, r0, ws) in &lines {
                                if rn <= r0 {
                                    continue;
                                }
                                let mut da = (th - a).abs();
                                if da > std::f32::consts::PI {
                                    da = std::f32::consts::TAU - da;
                                }
                                if da > 0.2 {
                                    continue;
                                }
                                // tapered: zero at its start, full width at the frame edge
                                let w = wpx * ws * ((rn - r0) / (1.0 - r0)).min(1.0);
                                let d = r * da.sin();
                                cov = cov.max((w * 0.5 + 0.5 - d).clamp(0.0, 1.0));
                            }
                            if cov > 0.0 {
                                let p = &mut buf[y * wu + x];
                                let f = cov * *opacity;
                                for c in 0..3 {
                                    p[c] += (color[c] - p[c]) * f;
                                }
                            }
                        }
                    }
                }
            }
            CompNode::Halation { threshold, strength, radius, tint } => {
                let hi: Vec<[f32; 4]> = buf.iter().map(|p| {
                    let lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                    let e = (lum - *threshold).max(0.0);
                    [e * tint[0], e * tint[1], e * tint[2], 0.0]
                }).collect();
                let bl = gaussian_blur(&hi, wu, hu, (*radius * px_scale).max(1.0));
                for (p, g) in buf.iter_mut().zip(&bl) {
                    for c in 0..3 {
                        p[c] += g[c] * *strength;
                    }
                }
            }
        }
    }

    match pix {
        Pix::U8(_) => {
            let mut out = Vec::with_capacity(buf.len() * 4);
            for p in buf {
                out.push((lin_to_srgb(p[0]) * 255.0).round() as u8);
                out.push((lin_to_srgb(p[1]) * 255.0).round() as u8);
                out.push((lin_to_srgb(p[2]) * 255.0).round() as u8);
                out.push((p[3].clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            Pix::U8(out)
        }
        Pix::U16(_) => {
            let mut out = Vec::with_capacity(buf.len() * 4);
            for p in buf {
                out.push((lin_to_srgb(p[0]) * 65535.0).round() as u16);
                out.push((lin_to_srgb(p[1]) * 65535.0).round() as u16);
                out.push((lin_to_srgb(p[2]) * 65535.0).round() as u16);
                out.push((p[3].clamp(0.0, 1.0) * 65535.0).round() as u16);
            }
            Pix::U16(out)
        }
        Pix::F32(_) => {
            let mut out = Vec::with_capacity(buf.len() * 4);
            for p in buf { out.extend_from_slice(&p); }
            Pix::F32(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impact_frames_and_speed_lines_only_on_their_frames() {
        let (w, h) = (64u32, 48u32);
        let grey = || Pix::U8([100u8, 100, 100, 255].repeat((w * h) as usize));
        let nodes: Vec<CompNode> = serde_json::from_str(r#"[{"type": "impact", "frames": [10], "hold": 2}]"#).unwrap();
        let px = |p: &Pix| match p { Pix::U8(b) => b[0], _ => 0 };
        assert_eq!(px(&apply_at(grey(), w, h, &nodes, 1.0, 9)), 100);
        assert_eq!(px(&apply_at(grey(), w, h, &nodes, 1.0, 10)), 155);
        assert_eq!(px(&apply_at(grey(), w, h, &nodes, 1.0, 11)), 155);
        assert_eq!(px(&apply_at(grey(), w, h, &nodes, 1.0, 12)), 100);
        let ink: Vec<CompNode> = serde_json::from_str(r#"[{"type": "impact", "frames": [1], "mode": "ink"}]"#).unwrap();
        assert_eq!(px(&apply_at(grey(), w, h, &ink, 1.0, 1)), 0);
        let sl: Vec<CompNode> = serde_json::from_str(r#"[{"type": "speed_lines", "from": 5, "to": 8, "count": 40}]"#).unwrap();
        let lit = |p: &Pix| match p { Pix::U8(b) => b.chunks_exact(4).filter(|q| q[0] > 150).count(), _ => 0 };
        let centre = |p: &Pix| match p { Pix::U8(b) => b[((h / 2 * w + w / 2) * 4) as usize], _ => 0 };
        assert_eq!(lit(&apply_at(grey(), w, h, &sl, 1.0, 4)), 0);
        let on = apply_at(grey(), w, h, &sl, 1.0, 6);
        assert!(lit(&on) > 50, "lines drawn: {}", lit(&on));
        assert_eq!(centre(&on), 100, "the centre stays clear");
        // on twos: frames 6 and 7 share a pattern, 8 has a new one
        let b = |f| match apply_at(grey(), w, h, &sl, 1.0, f) { Pix::U8(b) => b, _ => vec![] };
        assert_eq!(b(6), b(7));
        assert_ne!(b(7), b(8));
    }


    #[test]
    fn compositor_exposure_vignette_and_glare() {
        let mut raw = vec![0u8; 32 * 32 * 4];
        for p in raw.chunks_exact_mut(4) { p.copy_from_slice(&[128, 128, 128, 255]); }
        let nodes = vec![
            CompNode::Exposure { stops: 1.0 },
            CompNode::Vignette { strength: 0.8, softness: 0.6 },
        ];
        let Pix::U8(out) = apply(Pix::U8(raw), 32, 32, &nodes, 1.0) else { panic!() };
        let center = out[(16 * 32 + 16) * 4];
        let corner = out[0];
        assert!(center > 150, "the center should brighten: {center}");
        assert!(corner < center, "the corner should be darkened by the vignette: corner={corner} center={center}");
    }

    /// A point light blurred with radius 120: the progressive path must follow the exact Gaussian of σ = 60
    /// (the radius used to be silently capped at 32) and conserve energy.
    #[test]
    fn large_blur_follows_the_exact_gaussian() {
        let (w, h) = (257usize, 129usize);
        let mut img = vec![[0.0f32; 4]; w * h];
        img[64 * w + 128] = [1000.0, 500.0, 250.0, 1.0];
        img[20 * w + 30] = [300.0, 300.0, 300.0, 1.0];
        let radius = 120.0;
        let fast = gaussian_blur(&img, w, h, radius);
        let exact = gaussian_exact(&img, w, h, 180, radius * 0.5);
        let peak = exact.iter().map(|p| p[0]).fold(0.0f32, f32::max);
        let max_err = fast.iter().zip(&exact).map(|(a, b)| (a[0] - b[0]).abs()).fold(0.0f32, f32::max);
        assert!(max_err < peak * 0.05, "max error {max_err} vs peak {peak}");
        let (sf, se): (f32, f32) = (fast.iter().map(|p| p[1]).sum(), exact.iter().map(|p| p[1]).sum());
        assert!((sf - se).abs() < se * 0.02, "energy {sf} vs {se}");
        // and the width is that of σ = 60, not the σ = 16 of the radius capped at 32
        let capped = gaussian_exact(&img, w, h, 32, 16.0);
        let at = |b: &[[f32; 4]]| b[64 * w + 188][0];
        assert!((at(&fast) - at(&exact)).abs() < at(&exact) * 0.1 && at(&capped) < at(&exact) * 0.1);
    }

    fn gray(w: usize, h: usize, v: u8) -> Vec<u8> {
        let mut raw = vec![0u8; w * h * 4];
        for p in raw.chunks_exact_mut(4) { p.copy_from_slice(&[v, v, v, 255]); }
        raw
    }

    #[test]
    fn film_grain_is_seeded_per_frame_and_keeps_the_mean() {
        let nodes = vec![CompNode::FilmGrain { amount: 0.05, size: 1.0, seed: 3 }];
        let run = |f| { let Pix::U8(o) = apply_at(Pix::U8(gray(64, 64, 118)), 64, 64, &nodes, 1.0, f) else { panic!() }; o };
        let (a, b, c) = (run(5), run(5), run(6));
        assert_eq!(a, b, "same frame, same grain");
        assert_ne!(a, c, "the grain must change from frame to frame");
        let vals: Vec<f32> = a.chunks_exact(4).map(|p| p[0] as f32).collect();
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let sd = (vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32).sqrt();
        assert!((mean - 118.0).abs() < 1.5, "mean drifted: {mean}");
        // amount 0.05 in display values at mid-gray ≈ 0.05 × 255 × ~0.97
        assert!((8.0..16.0).contains(&sd), "grain spread {sd}");
        assert!(a.chunks_exact(4).all(|p| p[0] == p[1] && p[1] == p[2] && p[3] == 255), "grain is monochrome, alpha intact");
        // larger grain is softer: neighbouring pixels are closer
        let big = vec![CompNode::FilmGrain { amount: 0.05, size: 4.0, seed: 3 }];
        let Pix::U8(g4) = apply_at(Pix::U8(gray(64, 64, 118)), 64, 64, &big, 1.0, 5) else { panic!() };
        let step = |o: &[u8]| o.chunks_exact(4).collect::<Vec<_>>().windows(2).map(|w| (w[0][0] as f32 - w[1][0] as f32).abs()).sum::<f32>();
        assert!(step(&g4) < step(&a) * 0.6, "size 4 should be smoother: {} vs {}", step(&g4), step(&a));
        let off = vec![CompNode::FilmGrain { amount: 0.0, size: 1.0, seed: 0 }];
        let Pix::U8(same) = apply(Pix::U8(gray(8, 8, 118)), 8, 8, &off, 1.0) else { panic!() };
        assert_eq!(same, gray(8, 8, 118));
    }

    #[test]
    fn halation_glows_red_around_highlights_only() {
        let (w, h) = (48usize, 48usize);
        let mut img = vec![[0.02f32, 0.02, 0.02, 1.0]; w * h];
        for y in 22..26 { for x in 22..26 { img[y * w + x] = [6.0, 6.0, 6.0, 1.0]; } }
        let flat: Vec<f32> = img.iter().flatten().copied().collect();
        let nodes = vec![CompNode::Halation { threshold: 0.7, strength: 0.3, radius: 8.0, tint: d_halation_tint() }];
        let Pix::F32(out) = apply(Pix::F32(flat), w as u32, h as u32, &nodes, 1.0) else { panic!() };
        let px = |x: usize, y: usize| &out[(y * w + x) * 4..(y * w + x) * 4 + 3];
        let near: Vec<f32> = px(30, 24).iter().map(|v| v - 0.02).collect();
        assert!(near[0] > 0.05 && near[0] > near[1] * 2.5 && near[1] > near[2], "red-orange glow expected: {near:?}");
        let far = px(2, 2);
        assert!((far[0] - 0.02).abs() < 1e-3, "far corner untouched: {far:?}");
        // nothing above the threshold, nothing added
        let dim: Vec<f32> = vec![0.3f32; w * h * 4];
        let Pix::F32(d) = apply(Pix::F32(dim.clone()), w as u32, h as u32, &nodes, 1.0) else { panic!() };
        assert_eq!(d, dim);
    }

    #[test]
    fn blur_up_to_32_px_is_the_previous_exact_kernel() {
        let (w, h) = (40usize, 30usize);
        let img: Vec<[f32; 4]> = (0..w * h).map(|i| [(i % 7) as f32, (i % 5) as f32, (i % 3) as f32, 1.0]).collect();
        for r in [0.5f32, 3.0, 17.5, 32.0] {
            assert_eq!(gaussian_blur(&img, w, h, r), gaussian_exact(&img, w, h, (r.ceil() as usize).clamp(1, 32), (r * 0.5).max(0.5)));
        }
    }
}
