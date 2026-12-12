//! `lampiao compare <a.png|jpg> <b.png|jpg> [--diff out.png]`: compares two images pixel by pixel and answers in JSON.
//! Two meshes (anything else: `.glb`, `.obj`, a scene...) go to `mesh_compare.rs` (Chamfer, F-score, IoU).
//! Checks a render against a reference without having to look at the image: PSNR, maximum difference and the
//! count of differing pixels. `--diff` writes an image where each differing pixel shows in red,
//! scaled by the difference. Neither input is modified.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

/// Result of comparing two images of the same size (RGBA channels, 8 bits).
#[derive(Debug, PartialEq)]
pub struct Stats {
    pub width: u32,
    pub height: u32,
    pub pixels: usize,
    pub differing_pixels: usize,
    pub max_channel_diff: u8,
    /// PSNR in dB over the RGB channels; `None` when the images are identical (zero error).
    pub psnr_db: Option<f64>,
}

impl Stats {
    pub fn identical(&self) -> bool {
        self.differing_pixels == 0
    }

    pub fn json(&self) -> Value {
        json!({
            "width": self.width,
            "height": self.height,
            "pixels": self.pixels,
            "differing_pixels": self.differing_pixels,
            "max_channel_diff": self.max_channel_diff,
            "psnr_db": self.psnr_db,
            "identical": self.identical(),
        })
    }
}

/// Compares two RGBA8 buffers of the same size. `a` and `b` have 4 bytes per pixel.
pub fn compare_rgba(width: u32, height: u32, a: &[u8], b: &[u8]) -> Stats {
    let pixels = (width as usize) * (height as usize);
    let mut differing_pixels = 0usize;
    let mut max_channel_diff = 0u8;
    let mut squared = 0f64;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let mut differs = false;
        for c in 0..4 {
            let d = pa[c].abs_diff(pb[c]);
            if d > 0 {
                differs = true;
                max_channel_diff = max_channel_diff.max(d);
            }
            if c < 3 {
                squared += (d as f64) * (d as f64);
            }
        }
        if differs {
            differing_pixels += 1;
        }
    }
    let mse = squared / (pixels.max(1) as f64 * 3.0);
    let psnr_db = if mse == 0.0 { None } else { Some(10.0 * (255.0f64 * 255.0 / mse).log10()) };
    Stats { width, height, pixels, differing_pixels, max_channel_diff, psnr_db }
}

/// Difference image: background = dimmed `a`, differing pixels in red scaled by the maximum deviation.
pub fn diff_image(width: u32, height: u32, a: &[u8], b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(a.len());
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let d = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        if d == 0 {
            // keeps the reference image visible, in gray, to give the red some context
            let g = ((pa[0] as u16 + pa[1] as u16 + pa[2] as u16) / 3) as u8 / 2 + 64;
            out.extend_from_slice(&[g, g, g, 255]);
        } else {
            out.extend_from_slice(&[255, 255 - d.min(255), 255 - d.min(255), 255]);
        }
    }
    debug_assert_eq!(out.len(), (width as usize) * (height as usize) * 4);
    out
}

fn load(path: &str) -> Result<image::RgbaImage> {
    Ok(image::open(path).with_context(|| format!("compare: reading {path}"))?.to_rgba8())
}

/// Subcommand entry: `args` is the full command line (`lampiao compare a b [--diff out]`).
pub fn run_cli(args: &[String]) -> Result<()> {
    let a = args.get(2).filter(|x| !x.starts_with("--"));
    let b = args.get(3).filter(|x| !x.starts_with("--"));
    let (Some(a), Some(b)) = (a, b) else {
        bail!("usage: lampiao compare <a.png|jpg> <b.png|jpg> [--diff out.png]  |  lampiao compare <a> <b> (meshes: .glb/.obj/.ply/.stl/.usd/.py/scene) [--samples 8192] [--tau 0.02] [--res 64] [--absolute] [--align] [--seed 0]  |  lampiao compare <ref.png> <render.png|scene> --silhouette [...]");
    };
    let (ia, ib) = (
        crate::mesh_compare::is_image(a),
        crate::mesh_compare::is_image(b),
    );
    if args.iter().any(|x| x == "--silhouette") {
        anyhow::ensure!(
            ia,
            "compare --silhouette: the first input is the reference picture ({a})"
        );
        return crate::silhouette::run_cli(args, a, b);
    }
    if !ia && !ib {
        return crate::mesh_compare::run_cli(args, a, b);
    }
    if ia != ib {
        bail!("compare: {a} and {b} are not both images (.png/.jpg/.hdr) or both meshes");
    }
    let diff_out = super::arg(args, "--diff");
    let ia = load(a)?;
    let ib = load(b)?;
    if ia.dimensions() != ib.dimensions() {
        let (wa, ha) = ia.dimensions();
        let (wb, hb) = ib.dimensions();
        bail!("compare: different sizes ({wa}x{ha} and {wb}x{hb}); resize first");
    }
    let (w, h) = ia.dimensions();
    let stats = compare_rgba(w, h, ia.as_raw(), ib.as_raw());
    if let Some(out) = &diff_out {
        let img = diff_image(w, h, ia.as_raw(), ib.as_raw());
        let buf = image::RgbaImage::from_raw(w, h, img).context("compare: difference buffer")?;
        buf.save(out).with_context(|| format!("compare: writing {out}"))?;
    }
    let mut report = stats.json();
    report["a"] = json!(a);
    report["b"] = json!(b);
    if let Some(out) = diff_out {
        report["diff"] = json!(out);
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_images_have_no_diff_and_no_psnr() {
        let a = vec![10u8, 20, 30, 255, 1, 2, 3, 255];
        let s = compare_rgba(2, 1, &a, &a);
        assert_eq!(s.differing_pixels, 0);
        assert_eq!(s.max_channel_diff, 0);
        assert_eq!(s.psnr_db, None);
        assert!(s.identical());
    }

    #[test]
    fn one_channel_off_by_five_is_counted_and_measured() {
        let a = vec![100u8, 100, 100, 255, 100, 100, 100, 255];
        let mut b = a.clone();
        b[5] = 105; // second pixel, channel G
        let s = compare_rgba(2, 1, &a, &b);
        assert_eq!(s.differing_pixels, 1);
        assert_eq!(s.max_channel_diff, 5);
        // MSE = 25 / (2 px * 3 canais) = 25/6 ; PSNR = 10 log10(65025 / (25/6))
        let expected = 10.0 * (65025.0f64 / (25.0 / 6.0)).log10();
        assert!((s.psnr_db.unwrap() - expected).abs() < 1e-9);
        assert!(!s.identical());
    }

    #[test]
    fn alpha_only_difference_is_reported_but_not_in_psnr() {
        let a = vec![7u8, 7, 7, 255];
        let b = vec![7u8, 7, 7, 0];
        let s = compare_rgba(1, 1, &a, &b);
        assert_eq!(s.differing_pixels, 1);
        assert_eq!(s.max_channel_diff, 255);
        assert_eq!(s.psnr_db, None);
    }

    #[test]
    fn diff_image_marks_only_differing_pixels_red() {
        let a = vec![200u8, 200, 200, 255, 200, 200, 200, 255];
        let mut b = a.clone();
        b[4] = 150; // first pixel of the second pair, R channel: deviation 50
        let img = diff_image(2, 1, &a, &b);
        assert_eq!(img.len(), 8);
        assert_eq!(&img[4..8], &[255, 205, 205, 255]);
        assert_ne!(img[0], 255); // an equal pixel does not turn red
        assert_eq!(img[0], img[1]);
    }
}

