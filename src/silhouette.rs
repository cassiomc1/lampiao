//! `lampiao compare ref.png render.png --silhouette`: how well a model's outline matches a reference picture, as
//! numbers an agent can act on ("band 3 is 8 % of the height too wide") instead of a look at two images.
//!
//! - **Masks.** A picture with transparency uses its alpha; a 16-bit grey picture (the `object` AOV, `fNNNN.object.png`)
//!   counts every non-zero pixel, or with `--objects a,b` only those objects (named in `aov_ids.json` beside it); any other picture counts the pixels that differ from its corner colour (a plain
//!   background; crop or matte photos first). `--mask-a` / `--mask-b` give a separate mask picture for either side.
//! - **Aligned** (default): the model's bounding box is mapped onto the reference's, so a render from a similar camera
//!   compares even when framed differently. Reports the overlap (`iou`), both aspect ratios and the width of the
//!   outline in `bands` (10) horizontal bands, top to bottom, each as a fraction of the subject's height.
//!   Alignment hides a model that is too short or off its axis: use the registered mode for that.
//! - **Registered** (`--registered`, both pictures the same size): pixel for pixel, nothing moved or scaled. Adds how
//!   far the top, bottom, left and right edges are off (px, and metres with `--m-per-px`).
//! - **A scene against an orthographic reference** (`compare ref.png scene.json --silhouette --view front --m-per-px
//!   0.0029 --axis-col 109 --ground-row 610`): the scene's triangles are projected orthographically onto the
//!   reference's own pixel grid (world x = 0 at `axis-col`, z = 0 at `ground-row`), so the comparison is in real
//!   units: a model 3 cm too short loses overlap instead of being rescaled away. `--view` is `front` (looking +Y),
//!   `back`, `right` (camera at +X), `left`, or an azimuth in degrees (0 front, 90 camera at +X); image right is
//!   world (cos az, sin az, 0). `--objects` keeps only those scene objects.
//! - `--diff out.png`: grey where both have the subject, red where only the reference has it, blue where only the
//!   model has it.

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

/// A boolean picture: `true` where the subject is.
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    pub w: usize,
    pub h: usize,
    pub px: Vec<bool>,
}

impl Mask {
    pub fn new(w: usize, h: usize) -> Mask {
        Mask {
            w,
            h,
            px: vec![false; w * h],
        }
    }

    fn at(&self, x: usize, y: usize) -> bool {
        self.px[y * self.w + x]
    }

    /// Inclusive bounding box `(x0, y0, x1, y1)` of the subject.
    pub fn bbox(&self) -> Option<(usize, usize, usize, usize)> {
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        for y in 0..self.h {
            for x in 0..self.w {
                if self.at(x, y) {
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x);
                    y1 = y1.max(y);
                }
            }
        }
        (x0 != usize::MAX).then_some((x0, y0, x1, y1))
    }

    #[cfg(test)]
    fn count(&self) -> usize {
        self.px.iter().filter(|p| **p).count()
    }
}

/// The subject of a picture (see the module docs for the rules). `ids`: for a 16-bit object AOV, only these
/// values (object index + 1) count.
pub fn mask_from_image(img: &image::DynamicImage, ids: Option<&[u16]>) -> Mask {
    use image::GenericImageView;
    let (w, h) = img.dimensions();
    let (w, h) = (w as usize, h as usize);
    if let image::DynamicImage::ImageLuma16(g) = img {
        return Mask {
            w,
            h,
            px: g
                .as_raw()
                .iter()
                .map(|v| *v > 0 && ids.is_none_or(|k| k.contains(v)))
                .collect(),
        };
    }
    let rgba = img.to_rgba8();
    let raw = rgba.as_raw();
    if raw.chunks_exact(4).any(|p| p[3] < 250) {
        return Mask {
            w,
            h,
            px: raw.chunks_exact(4).map(|p| p[3] > 16).collect(),
        };
    }
    let bg = [raw[0], raw[1], raw[2]];
    Mask {
        w,
        h,
        px: raw
            .chunks_exact(4)
            .map(|p| {
                (0..3)
                    .map(|c| (p[c] as i32 - bg[c] as i32).abs())
                    .sum::<i32>()
                    > 40
            })
            .collect(),
    }
}

/// A mask from a picture; for a 16-bit object AOV with `objects`, only those objects (by `aov_ids.json` beside it).
fn load_mask(path: &str, objects: &[String]) -> Result<Mask> {
    let img = image::open(path).with_context(|| format!("compare --silhouette: reading {path}"))?;
    let ids = if matches!(img, image::DynamicImage::ImageLuma16(_)) && !objects.is_empty() {
        let table = std::path::Path::new(path).with_file_name("aov_ids.json");
        let v: Value = serde_json::from_str(
            &std::fs::read_to_string(&table)
                .with_context(|| format!("--objects needs {} beside the AOV", table.display()))?,
        )?;
        let names: Vec<&str> = v
            .get("objects")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let mut ids = Vec::new();
        for o in objects {
            let k = names.iter().position(|n| n == o).with_context(|| {
                format!(
                    "--objects: \"{o}\" is not in {} ({names:?})",
                    table.display()
                )
            })?;
            ids.push(u16::try_from(k + 1).with_context(|| {
                format!("--objects: the ID of \"{o}\" exceeds the 16-bit object pass")
            })?);
        }
        Some(ids)
    } else {
        None
    };
    Ok(mask_from_image(&img, ids.as_deref()))
}

/// Whether a mask reaches three or more picture edges (a floor or a wall in it, most likely).
fn touches_edges(m: &Mask) -> bool {
    let Some((x0, y0, x1, y1)) = m.bbox() else {
        return false;
    };
    [x0 == 0, y0 == 0, x1 + 1 == m.w, y1 + 1 == m.h]
        .iter()
        .filter(|b| **b)
        .count()
        >= 3
}

/// Mean outline width in each of `bands` horizontal bands of the box `(x0, y0, x1, y1)`, as a fraction of its height.
fn band_widths(m: &Mask, b: (usize, usize, usize, usize), bands: usize) -> Vec<Option<f64>> {
    let (_, y0, _, y1) = b;
    let hh = (y1 - y0 + 1) as f64;
    (0..bands)
        .map(|k| {
            let ya = y0 + (k as f64 * hh / bands as f64).floor() as usize;
            let yb = (y0 + ((k + 1) as f64 * hh / bands as f64).floor() as usize)
                .min(y1 + 1)
                .max(ya + 1);
            let mut sum = 0.0;
            let mut rows = 0usize;
            for y in ya..yb {
                let mut lo = None;
                let mut hi = 0;
                for x in 0..m.w {
                    if m.at(x, y) {
                        lo.get_or_insert(x);
                        hi = x;
                    }
                }
                if let Some(l) = lo {
                    sum += (hi - l + 1) as f64;
                    rows += 1;
                }
            }
            (rows > 0).then(|| sum / rows as f64 / hh)
        })
        .collect()
}

fn r4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

/// `b` resampled (nearest) so that its bounding box lands on `a`'s, on `a`'s grid.
fn align_onto(
    a: &Mask,
    ba: (usize, usize, usize, usize),
    b: &Mask,
    bb: (usize, usize, usize, usize),
) -> Mask {
    let mut out = Mask::new(a.w, a.h);
    let (aw, ah) = ((ba.2 - ba.0 + 1) as f64, (ba.3 - ba.1 + 1) as f64);
    let (bw, bh) = ((bb.2 - bb.0 + 1) as f64, (bb.3 - bb.1 + 1) as f64);
    for y in ba.1..=ba.3 {
        for x in ba.0..=ba.2 {
            let sx = bb.0 as f64 + ((x - ba.0) as f64 + 0.5) / aw * bw;
            let sy = bb.1 as f64 + ((y - ba.1) as f64 + 0.5) / ah * bh;
            let (sx, sy) = ((sx as usize).min(bb.2), (sy as usize).min(bb.3));
            out.px[y * a.w + x] = b.at(sx, sy);
        }
    }
    out
}

/// The comparison of a reference mask and a model mask (see the module docs).
pub fn measure(
    reference: &Mask,
    model: &Mask,
    registered: bool,
    bands: usize,
    m_per_px: Option<f64>,
) -> Result<(Value, Mask)> {
    ensure!(bands >= 1, "--bands must be at least 1");
    if let Some(scale) = m_per_px {
        check_scale(scale)?;
    }
    let ba = reference
        .bbox()
        .context("the reference has no subject (empty mask)")?;
    let bb = model
        .bbox()
        .context("the model has no subject (empty mask)")?;
    let on_ref = if registered {
        ensure!(
            reference.w == model.w && reference.h == model.h,
            "--registered needs two pictures of the same size ({}x{} and {}x{})",
            reference.w,
            reference.h,
            model.w,
            model.h
        );
        model.clone()
    } else {
        align_onto(reference, ba, model, bb)
    };
    let (mut both, mut ref_only, mut model_only) = (0usize, 0usize, 0usize);
    for (r, m) in reference.px.iter().zip(&on_ref.px) {
        match (*r, *m) {
            (true, true) => both += 1,
            (true, false) => ref_only += 1,
            (false, true) => model_only += 1,
            _ => {}
        }
    }
    let union = (both + ref_only + model_only).max(1) as f64;
    let aspect = |b: (usize, usize, usize, usize)| (b.2 - b.0 + 1) as f64 / (b.3 - b.1 + 1) as f64;
    let wr = band_widths(reference, ba, bands);
    let wm = band_widths(model, bb, bands);
    let mut band_rows = Vec::new();
    let mut hints = Vec::new();
    for k in 0..bands {
        let d = match (wr[k], wm[k]) {
            (Some(a), Some(b)) => Some(b - a),
            _ => None,
        };
        if let Some(d) = d {
            if d.abs() >= 0.03 {
                hints.push(format!(
                    "band {} of {bands} (from the top): the model is {:.0}% of the height too {}",
                    k + 1,
                    d.abs() * 100.0,
                    if d > 0.0 { "wide" } else { "narrow" }
                ));
            }
        }
        band_rows.push(json!({"band": k + 1, "reference": wr[k].map(r4), "model": wm[k].map(r4), "diff": d.map(r4)}));
    }
    let (ar, am) = (aspect(ba), aspect(bb));
    if (am / ar - 1.0).abs() >= 0.05 {
        hints.push(format!(
            "aspect: the model is {:.0}% {} for its height",
            (am / ar - 1.0).abs() * 100.0,
            if am > ar { "wider" } else { "narrower" }
        ));
    }
    let iou = both as f64 / union;
    let mut rep = json!({
        "mode": if registered { "registered" } else { "aligned" },
        "iou": r4(iou),
        "ref_only_pct": r4(100.0 * ref_only as f64 / union),
        "model_only_pct": r4(100.0 * model_only as f64 / union),
        "aspect": {"reference": r4(ar), "model": r4(am)},
        "bands": band_rows,
    });
    if registered {
        let off = |a: usize, b: usize| b as i64 - a as i64;
        // positive = the model's edge is further out (higher, lower, more left, more right)
        let px = json!({"top": -off(ba.1, bb.1), "bottom": off(ba.3, bb.3), "left": -off(ba.0, bb.0), "right": off(ba.2, bb.2),
                        "height": (bb.3 - bb.1) as i64 - (ba.3 - ba.1) as i64});
        let h_px = (bb.3 - bb.1) as i64 - (ba.3 - ba.1) as i64;
        let h_rel = h_px as f64 / (ba.3 - ba.1 + 1) as f64;
        if h_rel.abs() >= 0.01 {
            hints.push(format!(
                "height: the model is {:.1}% {} than the reference",
                h_rel.abs() * 100.0,
                if h_rel > 0.0 { "taller" } else { "shorter" }
            ));
        }
        // whole-subject shift (centre of the box), positive = lower / further right
        let dy = ((bb.1 + bb.3) as f64 - (ba.1 + ba.3) as f64) / 2.0;
        let dx = ((bb.0 + bb.2) as f64 - (ba.0 + ba.2) as f64) / 2.0;
        let unit = |v: f64| match m_per_px {
            Some(s) => format!("{:.3} m", v.abs() * s),
            None => format!("{:.0} px", v.abs()),
        };
        let tol = (ba.3 - ba.1 + 1) as f64 * 0.01;
        if dy.abs() >= tol.max(1.0) {
            hints.push(format!(
                "the model sits {} {} than the reference",
                unit(dy),
                if dy > 0.0 { "lower" } else { "higher" }
            ));
        }
        if dx.abs() >= tol.max(1.0) {
            hints.push(format!(
                "the model sits {} to the {} of the reference",
                unit(dx),
                if dx > 0.0 { "right" } else { "left" }
            ));
        }
        rep["shift_px"] = json!({"down": dy, "right": dx});
        rep["edges_px"] = px.clone();
        if let Some(s) = m_per_px {
            let to_m = |k: &str| r4(px[k].as_i64().unwrap_or(0) as f64 * s);
            rep["edges_m"] = json!({"top": to_m("top"), "bottom": to_m("bottom"), "left": to_m("left"), "right": to_m("right"), "height": to_m("height")});
        }
    }
    rep["hints"] = json!(hints);
    Ok((rep, on_ref))
}

/// Grey where both have the subject, red where only the reference does, blue where only the model does.
pub fn diff_picture(reference: &Mask, model: &Mask) -> image::RgbaImage {
    let mut img = image::RgbaImage::new(reference.w as u32, reference.h as u32);
    for (i, p) in img.pixels_mut().enumerate() {
        *p = image::Rgba(match (reference.px[i], model.px[i]) {
            (true, true) => [128, 128, 128, 255],
            (true, false) => [220, 40, 40, 255],
            (false, true) => [40, 80, 230, 255],
            _ => [255, 255, 255, 255],
        });
    }
    img
}

/// Image-right axis of an orthographic view.
fn view_axis(view: &str) -> Result<(f64, f64)> {
    let az: f64 = match view {
        "front" => 0.0,
        "right" => 90.0,
        "back" => 180.0,
        "left" => 270.0,
        v => v.parse().map_err(|_| {
            anyhow::anyhow!("--view \"{v}\": front, back, right, left or an azimuth in degrees")
        })?,
    };
    ensure!(az.is_finite(), "--view needs a finite azimuth");
    let a = az.to_radians();
    Ok((a.cos(), a.sin()))
}

fn check_scale(scale: f64) -> Result<()> {
    ensure!(
        scale.is_finite() && scale > 0.0,
        "--m-per-px must be finite and positive"
    );
    Ok(())
}

/// Orthographic silhouette of triangles on a `w`×`h` grid: world x along the view's right axis is `axis_col` + d /
/// `m_per_px`, world z is `ground_row` − z / `m_per_px` (pixel centres are sampled).
pub fn ortho_mask(
    t: &crate::mesh_compare::Tris,
    view: &str,
    m_per_px: f64,
    axis_col: f64,
    ground_row: f64,
    w: usize,
    h: usize,
) -> Result<Mask> {
    check_scale(m_per_px)?;
    ensure!(
        axis_col.is_finite() && ground_row.is_finite(),
        "--axis-col and --ground-row must be finite"
    );
    let (rx, ry) = view_axis(view)?;
    let proj: Vec<(f64, f64)> = t
        .pos
        .iter()
        .map(|p| {
            (
                axis_col + (p.x * rx + p.y * ry) / m_per_px,
                ground_row - p.z / m_per_px,
            )
        })
        .collect();
    let mut m = Mask::new(w, h);
    for tri in &t.tri {
        let [a, b, c] = tri.map(|k| proj[k as usize]);
        let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
        if area.abs() < 1e-12 {
            continue;
        }
        let x0 = a.0.min(b.0).min(c.0).floor().max(0.0) as usize;
        let x1 = (a.0.max(b.0).max(c.0).ceil() as i64).clamp(0, w as i64) as usize;
        let y0 = a.1.min(b.1).min(c.1).floor().max(0.0) as usize;
        let y1 = (a.1.max(b.1).max(c.1).ceil() as i64).clamp(0, h as i64) as usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let e = |p: (f64, f64), q: (f64, f64)| {
                    (q.0 - p.0) * (py - p.1) - (q.1 - p.1) * (px - p.0)
                };
                let (e0, e1, e2) = (e(a, b), e(b, c), e(c, a));
                if (e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0) || (e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0) {
                    m.px[y * w + x] = true;
                }
            }
        }
    }
    Ok(m)
}

/// Triangles of a scene at a frame, optionally only the named objects.
fn scene_tris(
    path: &str,
    frames: Option<&str>,
    frame: Option<i64>,
    objects: &[String],
) -> Result<crate::mesh_compare::Tris> {
    let ctx = crate::inspect::eval_scene(path, frames, frame)
        .with_context(|| format!("compare --silhouette: opening {path}"))?;
    let mut out = crate::mesh_compare::Tris::default();
    for o in &ctx.exp.objs {
        if !objects.is_empty() && !objects.iter().any(|n| *n == o.name) {
            continue;
        }
        for xf in &o.xf {
            for (md, _) in &o.parts {
                out.push_meshdata(&md.transformed(xf));
            }
        }
    }
    ensure!(
        !out.tri.is_empty(),
        "compare --silhouette: no triangles in {path}{}",
        if objects.is_empty() {
            String::new()
        } else {
            format!(" for {objects:?}")
        }
    );
    Ok(out)
}

/// `lampiao compare <ref> <model> --silhouette [...]`.
pub fn run_cli(args: &[String], a: &str, b: &str) -> Result<()> {
    let get = |k: &str| crate::arg(args, k);
    let num = |k: &str| -> Result<Option<f64>> {
        get(k)
            .map(|s| s.parse::<f64>().with_context(|| format!("{k} {s}")))
            .transpose()
    };
    let bands = get("--bands")
        .map(|s| s.parse::<usize>().with_context(|| format!("--bands {s}")))
        .transpose()?
        .unwrap_or(10);
    let m_per_px = num("--m-per-px")?;
    let objects: Vec<String> = get("--objects")
        .map(|s| {
            s.split(',')
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let reference = match get("--mask-a") {
        Some(p) => load_mask(&p, &objects)?,
        None => load_mask(a, &objects)?,
    };
    let b_is_image = crate::mesh_compare::is_image(b);
    let (model, registered) = if let Some(p) = get("--mask-b") {
        (
            load_mask(&p, &objects)?,
            args.iter().any(|x| x == "--registered"),
        )
    } else if b_is_image {
        (
            load_mask(b, &objects)?,
            args.iter().any(|x| x == "--registered"),
        )
    } else {
        let s = m_per_px
            .context("a scene against a reference needs --m-per-px (metres per reference pixel)")?;
        let axis = num("--axis-col")?.unwrap_or(reference.w as f64 / 2.0);
        let ground = num("--ground-row")?.context(
            "a scene against a reference needs --ground-row (the reference row of z = 0)",
        )?;
        let view = get("--view").unwrap_or_else(|| "front".into());
        let frame = get("--frame")
            .map(|s| s.parse::<i64>().with_context(|| format!("--frame {s}")))
            .transpose()?;
        let tris = scene_tris(b, get("--frames").as_deref(), frame, &objects)?;
        (
            ortho_mask(&tris, &view, s, axis, ground, reference.w, reference.h)?,
            true,
        )
    };
    let (mut rep, on_ref) = measure(&reference, &model, registered, bands, m_per_px)?;
    for (m, which) in [(&reference, "reference"), (&model, "model")] {
        if touches_edges(m) {
            let h = format!("the {which} mask reaches the picture's edges (a floor or background in it?): for an object AOV pass --objects, else matte the picture");
            rep["hints"]
                .as_array_mut()
                .expect("hints")
                .insert(0, json!(h));
        }
    }
    if let Some(out) = get("--diff") {
        diff_picture(&reference, &on_ref)
            .save(&out)
            .with_context(|| format!("compare: writing {out}"))?;
        rep["diff"] = json!(out);
    }
    rep["reference"] = json!(a);
    rep["model"] = json!(b);
    println!("{}", serde_json::to_string_pretty(&rep)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    fn rect(w: usize, h: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> Mask {
        let mut m = Mask::new(w, h);
        for y in y0..=y1 {
            for x in x0..=x1 {
                m.px[y * w + x] = true;
            }
        }
        m
    }

    #[test]
    fn aligned_ignores_framing_and_bands_catch_a_wide_part() {
        let r = rect(100, 100, 40, 10, 59, 89);
        // the same box elsewhere and twice as big: aligned, a perfect match
        let m = rect(200, 200, 10, 20, 49, 179);
        let (rep, _) = measure(&r, &m, false, 10, None).unwrap();
        assert_eq!(rep["iou"], 1.0);
        assert!(rep["hints"].as_array().unwrap().is_empty());
        // a model with a wider top band (a head too big)
        let mut m2 = rect(100, 100, 40, 10, 59, 89);
        for y in 10..18 {
            for x in 30..70 {
                m2.px[y * 100 + x] = true;
            }
        }
        let (rep, _) = measure(&r, &m2, false, 10, None).unwrap();
        let d1 = rep["bands"][0]["diff"].as_f64().unwrap();
        assert!(d1 > 0.1, "band 1 wider: {d1}");
        assert!(
            rep["hints"][0].as_str().unwrap().contains("band 1 of 10"),
            "{}",
            rep["hints"]
        );
    }

    #[test]
    fn registered_sees_a_model_that_is_too_short() {
        let r = rect(100, 100, 40, 10, 59, 89);
        let m = rect(100, 100, 40, 13, 59, 89); // 3 px shorter at the top
        let (rep, _) = measure(&r, &m, true, 10, Some(0.01)).unwrap();
        assert!(rep["iou"].as_f64().unwrap() < 1.0);
        assert_eq!(rep["edges_px"]["top"], -3);
        assert_eq!(rep["edges_m"]["height"], -0.03);
        assert!(rep["hints"]
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h.as_str().unwrap().contains("shorter")));
        // moved down 3 px, same size: a shift, not a height error
        let m = rect(100, 100, 40, 13, 59, 92);
        let (rep, _) = measure(&r, &m, true, 10, Some(0.01)).unwrap();
        assert!(
            rep["hints"][0].as_str().unwrap().contains("0.030 m lower"),
            "{}",
            rep["hints"]
        );
        // aligned, the same pair would look perfect
        let (rep, _) = measure(&r, &m, false, 10, None).unwrap();
        assert_eq!(rep["iou"], 1.0);
    }

    #[test]
    fn rejects_invalid_calibration_in_both_modes() {
        let m = rect(10, 10, 2, 2, 6, 6);
        for scale in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert!(measure(&m, &m, true, 1, Some(scale)).is_err());
            assert!(ortho_mask(&Default::default(), "front", scale, 5., 5., 10, 10).is_err());
        }
        assert!(view_axis("NaN").is_err());
    }

    #[test]
    fn orthographic_scene_mask_lands_in_world_units() {
        // a 1 m wide, 2 m tall quad on the XZ plane, centred on x = 0, standing on z = 0
        let t = crate::mesh_compare::Tris {
            pos: vec![
                DVec3::new(-0.5, 0.0, 0.0),
                DVec3::new(0.5, 0.0, 0.0),
                DVec3::new(0.5, 0.0, 2.0),
                DVec3::new(-0.5, 0.0, 2.0),
            ],
            tri: vec![[0, 1, 2], [0, 2, 3]],
        };
        let m = ortho_mask(&t, "front", 0.01, 50.0, 250.0, 100, 300).unwrap();
        assert_eq!(m.bbox(), Some((0, 50, 99, 249)));
        assert_eq!(m.count(), 100 * 200);
        // seen from the side it is a sliver
        let s = ortho_mask(&t, "right", 0.01, 50.0, 250.0, 100, 300).unwrap();
        assert!(s.count() <= 200);
    }
}
