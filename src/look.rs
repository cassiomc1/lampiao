//! Multi-angle visual inspection (`lampiao look`): renders the scene (or filtered objects)
//! from named angles (`iso`, `front`, `right`, `top`, `back`, `left`, `bottom`,
//! `iso_back`, `camera`) and composes a JPEG contact sheet with embedded labels — no ffmpeg.

use crate::inspect::{angle_dir, eval_scene, frame_camera, obj_world_aabb, select_exp_objects, Aabb};
use crate::{curves, gpu, scene, world};
use anyhow::{bail, Context, Result};
use glam::Vec3;
use image::{imageops::FilterType, DynamicImage, Rgb, RgbImage};
use serde_json::{json, Value};
use std::path::Path;

/// 5x7 bitmap font (1 byte per row, the 5 most significant bits from left to right).
const GLYPHS: &[(char, [u8; 7])] = &[
    ('A', [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11]),
    ('B', [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E]),
    ('C', [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E]),
    ('D', [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E]),
    ('E', [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F]),
    ('F', [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10]),
    ('G', [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F]),
    ('H', [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11]),
    ('I', [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E]),
    ('J', [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C]),
    ('K', [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11]),
    ('L', [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F]),
    ('M', [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11]),
    ('N', [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11]),
    ('O', [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]),
    ('P', [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10]),
    ('Q', [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D]),
    ('R', [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11]),
    ('S', [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E]),
    ('T', [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]),
    ('U', [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]),
    ('V', [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04]),
    ('W', [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11]),
    ('X', [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11]),
    ('Y', [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04]),
    ('Z', [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F]),
    ('0', [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E]),
    ('1', [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E]),
    ('2', [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F]),
    ('3', [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E]),
    ('4', [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02]),
    ('5', [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E]),
    ('6', [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E]),
    ('7', [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08]),
    ('8', [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E]),
    ('9', [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C]),
    ('-', [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00]),
    ('_', [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F]),
    ('.', [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C]),
    (':', [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00]),
    ('/', [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10]),
    ('+', [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00]),
];

const FONT_SCALE: u32 = 2;
const BAR_H: u32 = 7 * FONT_SCALE + 8;

fn draw_label(img: &mut RgbImage, x0: u32, y0: u32, text: &str, color: Rgb<u8>) {
    let mut x = x0;
    for ch in text.to_ascii_uppercase().chars() {
        if let Some((_, rows)) = GLYPHS.iter().find(|(c, _)| *c == ch) {
            for (ry, row) in rows.iter().enumerate() {
                for cx in 0..5u32 {
                    if row & (0x10 >> cx) != 0 {
                        for dy in 0..FONT_SCALE {
                            for dx in 0..FONT_SCALE {
                                let (px, py) = (x + cx * FONT_SCALE + dx, y0 + ry as u32 * FONT_SCALE + dy);
                                if px < img.width() && py < img.height() {
                                    img.put_pixel(px, py, color);
                                }
                            }
                        }
                    }
                }
            }
        }
        x += 6 * FONT_SCALE;
    }
}

/// Composes a near-square grid of labeled tiles and returns the final RGB image.
pub fn compose_contact_sheet(tiles: &[(String, RgbImage)], max_side: u32) -> Result<RgbImage> {
    anyhow::ensure!(!tiles.is_empty(), "look: no view to compose");
    let n = tiles.len() as u32;
    let cols = (n as f64).sqrt().ceil() as u32;
    let rows = n.div_ceil(cols);
    let tw = tiles.iter().map(|(_, im)| im.width()).max().unwrap_or(1);
    let th = tiles.iter().map(|(_, im)| im.height()).max().unwrap_or(1);
    let pad = 2u32;
    let cell_w = tw + pad;
    let cell_h = th + BAR_H + pad;
    let mut sheet = RgbImage::from_pixel(cols * cell_w + pad, rows * cell_h + pad, Rgb([20, 22, 26]));

    for (idx, (label, img)) in tiles.iter().enumerate() {
        let c = (idx as u32) % cols;
        let r = (idx as u32) / cols;
        let ox = pad + c * cell_w;
        let oy = pad + r * cell_h;

        // Dark top label bar
        for y in oy..(oy + BAR_H).min(sheet.height()) {
            for x in ox..(ox + tw).min(sheet.width()) {
                sheet.put_pixel(x, y, Rgb([30, 34, 42]));
            }
        }
        draw_label(&mut sheet, ox + 6, oy + 4, label, Rgb([235, 240, 248]));

        // Copy the tile below the bar
        let iy0 = oy + BAR_H;
        for y in 0..img.height() {
            for x in 0..img.width() {
                let (dx, dy) = (ox + x, iy0 + y);
                if dx < sheet.width() && dy < sheet.height() {
                    sheet.put_pixel(dx, dy, *img.get_pixel(x, y));
                }
            }
        }
    }

    let longest = sheet.width().max(sheet.height());
    if max_side > 0 && longest > max_side {
        let k = max_side as f32 / longest as f32;
        let nw = ((sheet.width() as f32 * k).round() as u32).max(1);
        let nh = ((sheet.height() as f32 * k).round() as u32).max(1);
        sheet = DynamicImage::ImageRgb8(sheet).resize_exact(nw, nh, FilterType::Triangle).to_rgb8();
    }
    Ok(sheet)
}

fn rgba_to_rgb(w: u32, h: u32, rgba: &[u8]) -> RgbImage {
    RgbImage::from_fn(w, h, |x, y| {
        let i = ((y * w + x) * 4) as usize;
        Rgb([rgba[i], rgba[i + 1], rgba[i + 2]])
    })
}

pub struct LookOpts<'a> {
    pub scene_path: &'a str,
    pub frames_path: Option<&'a str>,
    pub frame: Option<i64>,
    /// If set, renders several animation frames into a temporal contact sheet (BoneDry style).
    pub frames: Vec<i64>,
    pub out_path: &'a str,
    pub views: Vec<String>,
    pub objects: Vec<String>,
    pub tile_size: u32,
    pub max_side: u32,
    pub quality: u8,
    /// `--strict` mathematical oracle: checks exposure/contrast/edge invariants.
    pub strict: bool,
    /// Optional diagnostic lens: `pbr` (default), `clay` (warm alabaster clay), `zebra` (continuity stripes), or `curvature`.
    pub lens: Option<String>,
}

/// Applies a diagnostic lens (`clay`, `zebra`, `curvature`) by overriding materials on the scene copy.
pub fn apply_diagnostic_lens(sc: &mut scene::Scene, lens: &str) -> Result<()> {
    match lens.to_ascii_lowercase().as_str() {
        "" | "pbr" | "default" => Ok(()),
        "clay" => {
            let clay_mat: scene::Material = serde_json::from_value(json!({
                "base": [0.86, 0.83, 0.78],
                "rough": 0.58,
                "metal": 0.0
            }))?;
            for m in sc.materials.values_mut() {
                *m = clay_mat.clone();
            }
            sc.materials.entry("__lens_clay".into()).or_insert(clay_mat);
            for o in &mut sc.objects {
                if let scene::Kind::Mesh { mat, .. } = &mut o.kind {
                    if mat.is_none() {
                        *mat = Some("__lens_clay".into());
                    }
                }
            }
            Ok(())
        }
        "zebra" => {
            let zebra_mat: scene::Material = serde_json::from_value(json!({
                "base": [0.92, 0.94, 0.98],
                "rough": 0.08,
                "metal": 0.0,
                "unlit": true,
                "shader": "s=wave(normal*14.0); base=mix(rgb(0.08,0.09,0.12), rgb(0.95,0.97,1.0), s)"
            }))?;
            for m in sc.materials.values_mut() {
                *m = zebra_mat.clone();
            }
            sc.materials.entry("__lens_zebra".into()).or_insert(zebra_mat);
            for o in &mut sc.objects {
                if let scene::Kind::Mesh { mat, .. } = &mut o.kind {
                    if mat.is_none() {
                        *mat = Some("__lens_zebra".into());
                    }
                }
            }
            Ok(())
        }
        "curvature" => {
            let curv_mat: scene::Material = serde_json::from_value(json!({
                "base": [0.5, 0.5, 0.5],
                "rough": 0.35,
                "unlit": true,
                "shader": "h=wave(normal*2.0); base=mix(rgb(0.12,0.32,0.85), rgb(0.95,0.35,0.12), h)"
            }))?;
            for m in sc.materials.values_mut() {
                *m = curv_mat.clone();
            }
            sc.materials.entry("__lens_curv".into()).or_insert(curv_mat);
            for o in &mut sc.objects {
                if let scene::Kind::Mesh { mat, .. } = &mut o.kind {
                    if mat.is_none() {
                        *mat = Some("__lens_curv".into());
                    }
                }
            }
            Ok(())
        }
        other => bail!("invalid diagnostic lens \"{other}\". Fix: use --lens pbr|clay|zebra|curvature"),
    }
}

/// Writes agent camera presence frusta to `<scene_dir>/.lampiao_presence.json` for `lampiao ui`.
fn write_agent_presence(base_dir: &Path, view_frames: &[(String, scene::Frame)]) {
    let agent_id = std::env::var("LAMPIAO_AGENT_ID").unwrap_or_else(|_| "A1".into());
    let mut cams = Vec::new();
    for (label, vf) in view_frames {
        if let Some(c) = &vf.cam {
            cams.push(json!({
                "label": label,
                "pos": c.pos,
                "target": c.target,
                "lens": c.lens,
            }));
        }
    }
    if cams.is_empty() {
        return;
    }
    let payload = json!({
        "agent_id": agent_id,
        "timestamp_s": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        "cameras": cams,
    });
    let path = base_dir.join(".lampiao_presence.json");
    let _ = std::fs::write(path, payload.to_string());
}

pub fn run_look(opts: LookOpts<'_>) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let views = if opts.views.is_empty() {
        vec!["iso".into(), "front".into(), "right".into(), "top".into()]
    } else {
        opts.views
    };
    for v in &views {
        if v != "camera" && angle_dir(v).is_none() {
            bail!("invalid view \"{v}\". Use: iso, iso_back, front, back, right, left, top, bottom or camera");
        }
    }

    // 1. Evaluate bounds without the GPU for perfect framing
    let ctx = eval_scene(opts.scene_path, opts.frames_path, opts.frame)?;
    let targets = select_exp_objects(&ctx.exp, &opts.objects, true)?;
    let mut bounds = Aabb::empty();
    for o in &targets {
        bounds.merge(obj_world_aabb(o));
    }
    if !bounds.is_valid() {
        bounds = Aabb { min: Vec3::splat(-1.0), max: Vec3::splat(1.0) };
    }

    // 2. Load the scene for fast tile rasterization
    let mut sc = ctx.scene.clone();
    if let Some(ref lens) = opts.lens {
        apply_diagnostic_lens(&mut sc, lens)?;
    }
    // compositor radii (px) follow the tile resolution, like Blender 5.4's Adapt To Render Scale
    sc.comp_ref_width.get_or_insert(sc.width);
    sc.width = opts.tile_size.clamp(64, 1024);
    sc.height = opts.tile_size.clamp(64, 1024);
    sc.ss = 1;
    sc.post.engine = "raster".into();
    sc.post.fog_steps = sc.post.fog_steps.min(20);
    sc.post.shadow_layers = sc.post.shadow_layers.min(8);
    // If the scene has neither world nor lights, make the background bright enough to see the silhouette
    let has_light = sc.objects.iter().any(|o| matches!(o.kind, scene::Kind::Light { .. }));
    if !has_light && sc.world.hdr.is_none() && sc.world.sky.is_none() && sc.world.color.is_none() {
        sc.world.color = Some([0.35, 0.38, 0.44]);
    }

    let mut base_frames = match opts.frames_path {
        Some(fp) => scene::load_frames(fp)?,
        // no frames.jsonl: frame 1, or 1..the last frame a temporal sheet asks for (the curves fill them in)
        None => {
            let last = opts.frames.iter().copied().max().unwrap_or(1).max(1);
            (1..=last).map(|f| scene::Frame { f, ..Default::default() }).collect()
        }
    };
    if opts.frames_path.is_some() {
        let have: std::collections::HashSet<i64> = base_frames.iter().map(|f| f.f).collect();
        let missing: Vec<i64> = opts.frames.iter().copied().filter(|f| !have.contains(f)).collect();
        anyhow::ensure!(missing.is_empty(), "--frames {missing:?}: not in frames.jsonl");
    }
    curves::apply(&sc, &mut base_frames)?;
    let n = match opts.frame {
        Some(w) => base_frames
            .iter()
            .position(|f| f.f == w)
            .ok_or_else(|| anyhow::anyhow!("--frame {w}: frame does not exist in frames.jsonl"))?,
        None => 0,
    };

    // Find the last camera defined up to frame n (for the "camera" view)
    let existing_cam = base_frames[..=n].iter().rev().find_map(|f| f.cam.clone());
    let base_dir = Path::new(opts.scene_path).parent().unwrap_or(Path::new(".")).to_path_buf();

    // Build the frame sequence: pre-advance to frame n and then render each view
    let mut render_frames = base_frames[..=n].to_vec();
    let last_frame = render_frames.last().cloned().unwrap_or_default();
    let mut view_frames = Vec::with_capacity(views.len());
    for (idx, v) in views.iter().enumerate() {
        let mut vf = scene::Frame {
            f: last_frame.f + 1 + idx as i64,
            t: last_frame.t,
            width: Some(sc.width),
            height: Some(sc.height),
            ..Default::default()
        };
        if v == "camera" {
            if let Some(c) = &existing_cam {
                vf.cam = Some(c.clone());
            } else {
                let (pos, target) = frame_camera(bounds, angle_dir("iso").unwrap(), 50.0, 1.3);
                vf.cam = Some(scene::Cam { pos, target, lens: 50.0, clip: [0.02, 500.0], fstop: None, focus: None, projection: scene::Proj::Persp, fov: None });
            }
        } else {
            let dir = angle_dir(v).unwrap();
            let (pos, target) = frame_camera(bounds, dir, 50.0, 1.3);
            let max_dim = bounds.size().length().max(1.0);
            vf.cam = Some(scene::Cam {
                pos,
                target,
                lens: 50.0,
                clip: [(max_dim * 0.001).clamp(0.005, 0.2), (max_dim * 50.0).max(400.0)],
                fstop: None,
                focus: None,
                projection: scene::Proj::Persp,
                fov: None,
            });
        }
        view_frames.push((v.clone(), vf.clone()));
        render_frames.push(vf);
    }

    let mut tiles = Vec::new();
    if !opts.frames.is_empty() {
        // Temporal contact sheet mode: renders each requested frame in the chosen view (default: first view)
        let view_name = views.first().cloned().unwrap_or_else(|| "iso".into());
        let mut temp_frames = base_frames.clone();
        for tf in &mut temp_frames {
            tf.width = Some(sc.width);
            tf.height = Some(sc.height);
            if view_name != "camera" {
                let dir = angle_dir(&view_name).unwrap();
                let (pos, target) = frame_camera(bounds, dir, 50.0, 1.3);
                let max_dim = bounds.size().length().max(1.0);
                tf.cam = Some(scene::Cam {
                    pos,
                    target,
                    lens: 50.0,
                    clip: [(max_dim * 0.001).clamp(0.005, 0.2), (max_dim * 50.0).max(400.0)],
                    fstop: None,
                    focus: None,
                projection: scene::Proj::Persp,
                fov: None,
                });
            }
        }
        let mut wt = world::World::load(sc, &temp_frames, &base_dir)?;
        let want_set: std::collections::HashSet<i64> = opts.frames.iter().copied().collect();
        for tf in &temp_frames {
            let draw = want_set.contains(&tf.f);
            if let Some((fw, fh, pix)) = wt.frame(tf, draw) {
                let rgb = match pix {
                    gpu::Pix::U8(raw) => rgba_to_rgb(fw, fh, &raw),
                    gpu::Pix::U16(raw) => {
                        let u8s: Vec<u8> = raw.iter().map(|&v| (v >> 8) as u8).collect();
                        rgba_to_rgb(fw, fh, &u8s)
                    }
                    gpu::Pix::F32(raw) => {
                        let u8s: Vec<u8> = raw.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
                        rgba_to_rgb(fw, fh, &u8s)
                    }
                };
                tiles.push((format!("F{:04}", tf.f), rgb));
            }
        }
    } else {
        let mut w = world::World::load(sc, &render_frames, &base_dir)?;
        for f in &base_frames[..=n] {
            w.frame(f, false);
        }

        for (label, vf) in &view_frames {
            let Some((fw, fh, pix)) = w.frame(vf, true) else {
                bail!("look: failed to render view \"{label}\"");
            };
            let rgb = match pix {
                gpu::Pix::U8(raw) => rgba_to_rgb(fw, fh, &raw),
                gpu::Pix::U16(raw) => {
                    let u8s: Vec<u8> = raw.iter().map(|&v| (v >> 8) as u8).collect();
                    rgba_to_rgb(fw, fh, &u8s)
                }
                gpu::Pix::F32(raw) => {
                    let u8s: Vec<u8> = raw.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
                    rgba_to_rgb(fw, fh, &u8s)
                }
            };
            tiles.push((label.clone(), rgb));
        }
    }

    let sheet = compose_contact_sheet(&tiles, opts.max_side)?;
    write_agent_presence(&base_dir, &view_frames);
    let (sw, sh) = sheet.dimensions();
    let oracle_rep = crate::oracle::eval_u8(sw, sh, sheet.as_raw(), 3);
    if opts.strict && !oracle_rep.ok() {
        bail!("look --strict failed the mathematical oracle: {:?}", oracle_rep.violations);
    }
    let mut jpg_bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg_bytes, opts.quality.clamp(40, 100))
        .encode_image(&sheet)
        .context("encoding the contact sheet JPEG")?;

    if let Some(parent) = Path::new(opts.out_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(opts.out_path, &jpg_bytes).with_context(|| format!("writing {}", opts.out_path))?;

    Ok(json!({
        "ev": "look",
        "out": opts.out_path,
        "views": views,
        "frames": opts.frames,
        "width": sw,
        "height": sh,
        "bytes": jpg_bytes.len(),
        "frame": ctx.frame_num,
        "oracle": oracle_rep.to_json(),
        "ms": t0.elapsed().as_millis() as u64,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_sheet_grid_and_scaling() {
        let a = RgbImage::from_pixel(120, 120, Rgb([200, 40, 40]));
        let b = RgbImage::from_pixel(120, 120, Rgb([40, 200, 40]));
        let c = RgbImage::from_pixel(120, 120, Rgb([40, 40, 200]));
        let d = RgbImage::from_pixel(120, 120, Rgb([200, 200, 40]));
        let sheet = compose_contact_sheet(
            &[("iso".into(), a), ("front".into(), b), ("right".into(), c), ("top".into(), d)],
            200,
        )
        .unwrap();
        assert!(sheet.width() <= 200 && sheet.height() <= 200);
        assert!(sheet.width() > 0 && sheet.height() > 0);
    }
}
