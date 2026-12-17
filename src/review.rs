//! Notes and visual markup pinned to a moment: `review.json` (next to the scene) holds 3D pins
//! `{pos, text, source, status, frame, object, image, bbox, strokes}` that `lampiao ui` draws.
//! `clash --pins` writes clash pins, `lampiao ui` Markup Mode draws viewport highlight strokes into
//! `<scene_dir>/feedback/markup_<id>.png` and appends a `"source": "markup"` pin, and from a shell:
//! `lampiao note scene.json --text "slower here" [--frame 42] [--object ball] [--at x,y,z] [--image path.png] [--bbox x0,y0,x1,y1] [--strokes '[[[0.1,0.2],[0.4,0.5]]]']`.

use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Optional visual markup metadata attached to a review pin.
#[derive(Clone, Debug, Default)]
pub struct NoteExtras<'a> {
    pub source: Option<&'a str>,
    pub image: Option<&'a str>,
    pub bbox: Option<[f32; 4]>,
    pub strokes: Option<&'a [Vec<[f32; 2]>]>,
}

/// Computes the normalized `[x0, y0, x1, y1]` bounding box in `[0, 1]` covering all stroke points.
pub fn compute_strokes_bbox(strokes: &[Vec<[f32; 2]>]) -> Option<[f32; 4]> {
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    let mut any = false;
    for s in strokes {
        for &[x, y] in s {
            if x.is_finite() && y.is_finite() {
                let cx = x.clamp(0.0, 1.0);
                let cy = y.clamp(0.0, 1.0);
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                any = true;
            }
        }
    }
    if any {
        Some([x0, y0, x1, y1])
    } else {
        None
    }
}

/// Picks the next unused `feedback/markup_<id>.png` path under `scene_dir`.
/// Returns `(relative_path_for_json, absolute_output_path)`.
#[allow(dead_code)]
pub fn next_markup_image_path(scene_dir: &Path) -> (String, PathBuf) {
    let dir = scene_dir.join("feedback");
    let mut id = 1u32;
    loop {
        let rel = format!("feedback/markup_{id:03}.png");
        let full = dir.join(format!("markup_{id:03}.png"));
        if !full.exists() {
            return (rel, full);
        }
        id = id.saturating_add(1);
        if id == u32::MAX {
            return (rel, full);
        }
    }
}

fn blend_pixel(buf: &mut [u8], w: u32, h: u32, x: i32, y: i32, col: [u8; 4]) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return;
    }
    let idx = ((y as u32 * w + x as u32) * 4) as usize;
    let a = col[3] as f32 / 255.0;
    let inv = 1.0 - a;
    buf[idx] = (col[0] as f32 * a + buf[idx] as f32 * inv).round().clamp(0.0, 255.0) as u8;
    buf[idx + 1] = (col[1] as f32 * a + buf[idx + 1] as f32 * inv).round().clamp(0.0, 255.0) as u8;
    buf[idx + 2] = (col[2] as f32 * a + buf[idx + 2] as f32 * inv).round().clamp(0.0, 255.0) as u8;
    buf[idx + 3] = 255;
}

fn draw_disc(buf: &mut [u8], w: u32, h: u32, cx: f32, cy: f32, r: f32, col: [u8; 4]) {
    let r_ceil = r.ceil() as i32;
    let ix0 = (cx.floor() as i32) - r_ceil;
    let ix1 = (cx.ceil() as i32) + r_ceil;
    let iy0 = (cy.floor() as i32) - r_ceil;
    let iy1 = (cy.ceil() as i32) + r_ceil;
    let r_outer = r + 0.75;
    let r_inner = (r - 0.5).max(0.0);
    for y in iy0..=iy1 {
        for x in ix0..=ix1 {
            let dx = (x as f32 + 0.5) - cx;
            let dy = (y as f32 + 0.5) - cy;
            let d = (dx * dx + dy * dy).sqrt();
            if d <= r_outer {
                let cov = if d <= r_inner {
                    1.0
                } else {
                    (1.0 - (d - r_inner) / (r_outer - r_inner).max(1e-4)).clamp(0.0, 1.0)
                };
                let mut c = col;
                c[3] = ((col[3] as f32) * cov).round().clamp(0.0, 255.0) as u8;
                blend_pixel(buf, w, h, x, y, c);
            }
        }
    }
}

fn draw_segment(buf: &mut [u8], w: u32, h: u32, p0: [f32; 2], p1: [f32; 2], radius: f32, col: [u8; 4]) {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let dist = (dx * dx + dy * dy).sqrt();
    let steps = (dist / (radius * 0.45).max(0.75)).ceil().max(1.0) as u32;
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        draw_disc(buf, w, h, p0[0] + dx * t, p0[1] + dy * t, radius, col);
    }
}

fn draw_rect_outline(buf: &mut [u8], w: u32, h: u32, x0: f32, y0: f32, x1: f32, y1: f32, thickness: f32, col: [u8; 4]) {
    let r = (thickness * 0.5).max(0.8);
    draw_segment(buf, w, h, [x0, y0], [x1, y0], r, col);
    draw_segment(buf, w, h, [x1, y0], [x1, y1], r, col);
    draw_segment(buf, w, h, [x1, y1], [x0, y1], r, col);
    draw_segment(buf, w, h, [x0, y1], [x0, y0], r, col);
}

/// Renders visual markup strokes and optional bounding box onto an RGBA image buffer (or a clean dark
/// canvas when `base_rgba` is `None`) and saves the annotated PNG to `out_path`.
#[allow(dead_code)]
pub fn render_markup_overlay(
    base_rgba: Option<(&[u8], u32, u32)>,
    fallback_size: (u32, u32),
    strokes: &[Vec<[f32; 2]>],
    bbox: Option<[f32; 4]>,
    stroke_rgb: [u8; 3],
    out_path: &Path,
) -> Result<(u32, u32)> {
    let (w, h, mut buf) = match base_rgba {
        Some((data, bw, bh)) if bw > 0 && bh > 0 && data.len() == (bw as usize) * (bh as usize) * 4 => {
            (bw, bh, data.to_vec())
        }
        Some((data, bw, bh)) if bw > 0 && bh > 0 && data.len() == (bw as usize) * (bh as usize) * 3 => {
            let mut rgba = Vec::with_capacity((bw as usize) * (bh as usize) * 4);
            for c in data.chunks_exact(3) {
                rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            (bw, bh, rgba)
        }
        _ => {
            let bw = fallback_size.0.clamp(64, 4096);
            let bh = fallback_size.1.clamp(64, 4096);
            let mut rgba = Vec::with_capacity((bw as usize) * (bh as usize) * 4);
            for _ in 0..(bw as usize * bh as usize) {
                rgba.extend_from_slice(&[20, 22, 26, 255]);
            }
            (bw, bh, rgba)
        }
    };

    let wf = (w.saturating_sub(1)).max(1) as f32;
    let hf = (h.saturating_sub(1)).max(1) as f32;
    let base_r = (w.min(h) as f32 * 0.0045).clamp(1.6, 5.0);
    let halo_col = [0, 0, 0, 140];
    let core_col = [stroke_rgb[0], stroke_rgb[1], stroke_rgb[2], 245];

    // Optional bounding box highlight
    if let Some([bx0, by0, bx1, by1]) = bbox {
        let px0 = bx0.clamp(0.0, 1.0) * wf;
        let py0 = by0.clamp(0.0, 1.0) * hf;
        let px1 = bx1.clamp(0.0, 1.0) * wf;
        let py1 = by1.clamp(0.0, 1.0) * hf;
        let box_col = [255, 200, 64, 210];
        draw_rect_outline(&mut buf, w, h, px0, py0, px1, py1, base_r * 1.1, box_col);
    }

    // Draw dark halo first, then crisp colored stroke on top
    for stroke in strokes {
        if stroke.is_empty() {
            continue;
        }
        if stroke.len() == 1 {
            let p = [stroke[0][0].clamp(0.0, 1.0) * wf, stroke[0][1].clamp(0.0, 1.0) * hf];
            draw_disc(&mut buf, w, h, p[0], p[1], base_r + 1.2, halo_col);
            draw_disc(&mut buf, w, h, p[0], p[1], base_r, core_col);
            continue;
        }
        for pair in stroke.windows(2) {
            let a = [pair[0][0].clamp(0.0, 1.0) * wf, pair[0][1].clamp(0.0, 1.0) * hf];
            let b = [pair[1][0].clamp(0.0, 1.0) * wf, pair[1][1].clamp(0.0, 1.0) * hf];
            draw_segment(&mut buf, w, h, a, b, base_r + 1.2, halo_col);
        }
        for pair in stroke.windows(2) {
            let a = [pair[0][0].clamp(0.0, 1.0) * wf, pair[0][1].clamp(0.0, 1.0) * hf];
            let b = [pair[1][0].clamp(0.0, 1.0) * wf, pair[1][1].clamp(0.0, 1.0) * hf];
            draw_segment(&mut buf, w, h, a, b, base_r, core_col);
        }
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating markup output dir {}", parent.display()))?;
        }
    }
    let img = image::RgbaImage::from_raw(w, h, buf).context("invalid RGBA markup buffer")?;
    img.save(out_path)
        .with_context(|| format!("saving markup PNG {}", out_path.display()))?;
    Ok((w, h))
}

/// Appends a note pin to `review.json`; returns how many pins the file now has.
#[allow(dead_code)]
pub fn add_note(path: &Path, pos: [f32; 3], frame: Option<i64>, object: Option<&str>, text: &str) -> Result<usize> {
    add_note_ext(path, pos, frame, object, text, &NoteExtras::default())
}

/// Appends a note or visual markup pin (with optional `image`, `bbox`, `strokes`, `source`) to `review.json`.
pub fn add_note_ext(
    path: &Path,
    pos: [f32; 3],
    frame: Option<i64>,
    object: Option<&str>,
    text: &str,
    extras: &NoteExtras<'_>,
) -> Result<usize> {
    let mut pins: Vec<Value> = match std::fs::read_to_string(path) {
        Ok(t) => serde_json::from_str(&t).with_context(|| format!("{}: expected a JSON array of pins", path.display()))?,
        Err(_) => Vec::new(),
    };
    let has_markup = extras.image.is_some() || extras.bbox.is_some() || extras.strokes.is_some_and(|s| !s.is_empty());
    let source = extras.source.unwrap_or(if has_markup { "markup" } else { "note" });
    let mut p = json!({"pos": pos, "text": text, "source": source, "status": "open"});
    if let Some(f) = frame {
        p["frame"] = json!(f);
    }
    if let Some(o) = object {
        p["object"] = json!(o);
    }
    if let Some(img) = extras.image {
        p["image"] = json!(img);
    }
    let bbox = extras.bbox.or_else(|| extras.strokes.and_then(compute_strokes_bbox));
    if let Some(bb) = bbox {
        p["bbox"] = json!(bb);
    }
    if let Some(st) = extras.strokes {
        if !st.is_empty() {
            p["strokes"] = json!(st);
        }
    }
    pins.push(p);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, serde_json::to_string_pretty(&pins)?)?;
    Ok(pins.len())
}

fn parse_bbox(s: &str) -> Result<[f32; 4]> {
    let v: Vec<f32> = s
        .split(',')
        .map(|x| x.trim().parse::<f32>())
        .collect::<std::result::Result<_, _>>()
        .context("--bbox x0,y0,x1,y1")?;
    anyhow::ensure!(v.len() == 4, "--bbox x0,y0,x1,y1");
    Ok([
        v[0].clamp(0.0, 1.0),
        v[1].clamp(0.0, 1.0),
        v[2].clamp(0.0, 1.0),
        v[3].clamp(0.0, 1.0),
    ])
}

pub fn run_note_cli(a: &[String]) -> Result<()> {
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    let sp = a.get(2).filter(|x| !x.starts_with("--")).context("note: missing scene.json")?;
    let text = get("--text").context("note: missing --text")?;
    let frame = get("--frame").map(|s| s.parse::<i64>().with_context(|| format!("--frame {s}"))).transpose()?;
    let object = get("--object");
    let image_arg = get("--image");
    let source_arg = get("--source");
    let bbox_arg = get("--bbox").map(|s| parse_bbox(&s)).transpose()?;
    let strokes_arg: Option<Vec<Vec<[f32; 2]>>> = match get("--strokes") {
        Some(s) => {
            let txt = if s.trim_start().starts_with('[') {
                s
            } else {
                std::fs::read_to_string(&s).with_context(|| format!("reading --strokes file {s}"))?
            };
            let parsed: Vec<Vec<[f32; 2]>> = serde_json::from_str(&txt).context("--strokes must be JSON [[[x,y], ...], ...]")?;
            Some(parsed)
        }
        None => None,
    };
    let pos = match get("--at") {
        Some(s) => {
            let v: Vec<f32> = s.split(',').map(|x| x.trim().parse::<f32>()).collect::<Result<_, _>>().context("--at x,y,z")?;
            anyhow::ensure!(v.len() == 3, "--at x,y,z");
            [v[0], v[1], v[2]]
        }
        None => {
            // the object's own location, else the origin
            let sc = crate::scene::read(sp)?;
            object.as_deref().and_then(|n| sc.objects.iter().find(|o| o.name == n)).map(|o| o.loc).unwrap_or([0.0; 3])
        }
    };
    let scene_dir = Path::new(sp).parent().unwrap_or(Path::new("."));
    let path = scene_dir.join("review.json");
    let extras = NoteExtras {
        source: source_arg.as_deref(),
        image: image_arg.as_deref(),
        bbox: bbox_arg,
        strokes: strokes_arg.as_deref(),
    };
    let n = add_note_ext(&path, pos, frame, object.as_deref(), &text, &extras)?;
    eprintln!("{}", json!({"ev": "done", "review": path, "pins": n}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notes_append_with_frame_and_object() {
        let dir = std::env::temp_dir().join(format!("lampiao_note_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("review.json");
        std::fs::write(&p, r#"[{"pos": [0, 0, 0], "text": "clash", "source": "clash"}]"#).unwrap();
        assert_eq!(add_note(&p, [1.0, 2.0, 3.0], Some(42), Some("ball"), "slower here").unwrap(), 2);
        let v: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        assert_eq!(v[1]["frame"], 42);
        assert_eq!(v[1]["object"], "ball");
        assert_eq!(v[0]["source"], "clash");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn markup_overlay_png_bbox_and_review_roundtrip() {
        let dir = std::env::temp_dir().join(format!("lampiao_markup_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let strokes = vec![
            vec![[0.2, 0.25], [0.5, 0.25], [0.5, 0.75]],
            vec![[0.3, 0.6], [0.7, 0.6]],
        ];
        let bbox = compute_strokes_bbox(&strokes).expect("bbox");
        assert!((bbox[0] - 0.2).abs() < 1e-5);
        assert!((bbox[1] - 0.25).abs() < 1e-5);
        assert!((bbox[2] - 0.7).abs() < 1e-5);
        assert!((bbox[3] - 0.75).abs() < 1e-5);

        let (rel, full) = next_markup_image_path(&dir);
        assert_eq!(rel, "feedback/markup_001.png");

        let w = 128u32;
        let h = 128u32;
        let base = vec![30u8; (w * h * 4) as usize];
        let (ow, oh) = render_markup_overlay(Some((&base, w, h)), (w, h), &strokes, Some(bbox), [255, 64, 48], &full).unwrap();
        assert_eq!((ow, oh), (w, h));
        assert!(full.is_file());

        // Verify the rendered PNG actually contains red highlight pixels along the stroke
        let loaded = image::open(&full).unwrap().to_rgba8();
        assert_eq!(loaded.dimensions(), (w, h));
        let p_on_stroke = loaded.get_pixel((0.5 * 127.0) as u32, (0.5 * 127.0) as u32);
        assert!(p_on_stroke[0] > 200 && p_on_stroke[1] < 120, "stroke pixel should be red-highlighted, got {p_on_stroke:?}");

        // Next markup path increments automatically
        let (rel2, _) = next_markup_image_path(&dir);
        assert_eq!(rel2, "feedback/markup_002.png");

        // Round-trip review.json pin with markup metadata
        let rev = dir.join("review.json");
        let n = add_note_ext(
            &rev,
            [0.5, 0.0, 1.0],
            Some(12),
            Some("hero"),
            "soften rim edge",
            &NoteExtras {
                source: Some("markup"),
                image: Some(&rel),
                bbox: Some(bbox),
                strokes: Some(&strokes),
            },
        )
        .unwrap();
        assert_eq!(n, 1);

        let pins: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&rev).unwrap()).unwrap();
        assert_eq!(pins.len(), 1);
        assert_eq!(pins[0]["source"], "markup");
        assert_eq!(pins[0]["image"], "feedback/markup_001.png");
        assert_eq!(pins[0]["frame"], 12);
        assert_eq!(pins[0]["object"], "hero");
        assert_eq!(pins[0]["text"], "soften rim edge");
        assert_eq!(pins[0]["bbox"].as_array().unwrap().len(), 4);
        assert_eq!(pins[0]["strokes"].as_array().unwrap().len(), 2);

        std::fs::remove_dir_all(&dir).ok();
    }
}
