//! Sequencer / non-linear video editor: `lampiao edit <edit.json> --out <folder>`
//! Supports clip tracks (solid color, image, image sequence, TTF text), cuts,
//! transitions (fade_in, fade_out, wipe), burned-in SRT subtitles, WAV audio mixing and AVI/Y4M video output.

use crate::video::{AudioTrack, VideoWriter};
use anyhow::Context;
use serde::Deserialize;
use std::path::Path;

fn d_fps() -> f32 { 24.0 }
fn d_one() -> f32 { 1.0 }
fn d_white() -> [f32; 3] { [1.0, 1.0, 1.0] }

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct EditSpec {
    pub width: u32,
    pub height: u32,
    #[serde(default = "d_fps")]
    pub fps: f32,
    pub frames: u32,
    pub clips: Vec<Clip>,
    #[serde(default)]
    pub subtitles: Option<String>,
    #[serde(default)]
    pub audio: Vec<AudioTrack>,
    #[serde(default)]
    pub video: Option<String>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Clip {
    Color {
        start: u32,
        end: u32,
        color: [f32; 3],
        #[serde(default = "d_one")]
        opacity: f32,
        #[serde(default)]
        fade_in: u32,
        #[serde(default)]
        fade_out: u32,
        #[serde(default)]
        wipe: Option<u32>,
    },
    Image {
        start: u32,
        end: u32,
        path: String,
        #[serde(default = "d_one")]
        opacity: f32,
        #[serde(default)]
        fade_in: u32,
        #[serde(default)]
        fade_out: u32,
        #[serde(default)]
        wipe: Option<u32>,
    },
    Sequence {
        start: u32,
        end: u32,
        /// pattern with `{f}` or `%04d`, e.g. "renders/f{f:04}.png" or "renders/f%04d.png"
        pattern: String,
        #[serde(default)]
        first_frame: i64,
        #[serde(default = "d_one")]
        opacity: f32,
        #[serde(default)]
        fade_in: u32,
        #[serde(default)]
        fade_out: u32,
    },
    Text {
        start: u32,
        end: u32,
        body: String,
        #[serde(default = "d_white")]
        color: [f32; 3],
        /// normalized position [x, y] in 0..1 (default [0.5, 0.85])
        #[serde(default)]
        pos: Option<[f32; 2]>,
        #[serde(default = "d_one")]
        opacity: f32,
        #[serde(default)]
        fade_in: u32,
        #[serde(default)]
        fade_out: u32,
    },
}

pub struct SrtCue {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

fn parse_srt_time(s: &str) -> Option<f32> {
    let s = s.trim().replace(',', ".");
    let p: Vec<&str> = s.split(':').collect();
    if p.len() != 3 { return None; }
    let h: f32 = p[0].parse().ok()?;
    let m: f32 = p[1].parse().ok()?;
    let sec: f32 = p[2].parse().ok()?;
    Some(h * 3600.0 + m * 60.0 + sec)
}

pub fn load_srt(path: &Path) -> anyhow::Result<Vec<SrtCue>> {
    let txt = std::fs::read_to_string(path)?;
    let mut cues = Vec::new();
    for block in txt.split("\n\n") {
        let lines: Vec<&str> = block.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        if lines.len() < 3 { continue; }
        let arrow = lines.iter().position(|l| l.contains("-->"));
        let Some(ai) = arrow else { continue };
        let Some((a, b)) = lines[ai].split_once("-->") else { continue };
        if let (Some(st), Some(en)) = (parse_srt_time(a), parse_srt_time(b)) {
            cues.push(SrtCue { start: st, end: en, text: lines[ai + 1..].join("\n") });
        }
    }
    Ok(cues)
}

fn alpha_over(dst: &mut [u8], src: &[u8], w: usize, h: usize, opacity: f32, wipe_x: Option<usize>) {
    for y in 0..h {
        let xmax = wipe_x.map(|wx| wx.min(w)).unwrap_or(w);
        for x in 0..xmax {
            let o = (y * w + x) * 4;
            let sa = (src[o + 3] as f32 / 255.0) * opacity;
            if sa <= 1e-4 { continue; }
            let inv = 1.0 - sa;
            for c in 0..3 {
                dst[o + c] = (src[o + c] as f32 * sa + dst[o + c] as f32 * inv).round().clamp(0.0, 255.0) as u8;
            }
            dst[o + 3] = 255;
        }
    }
}

fn stamp_text(dst: &mut [u8], w: usize, h: usize, body: &str, color: [f32; 3], pos: [f32; 2], opacity: f32) {
    if let Ok(ti) = crate::geom::render_text(body, 0.2, None, "CENTER", "BOTTOM_BASELINE") {
        let (tw, th) = (ti.w as usize, ti.h as usize);
        let cx = (pos[0] * w as f32) as isize;
        let cy = (pos[1] * h as f32) as isize;
        let x0 = cx - tw as isize / 2;
        let y0 = cy - th as isize / 2;
        for ty in 0..th {
            let dy = y0 + ty as isize;
            if dy < 0 || dy >= h as isize { continue; }
            for tx in 0..tw {
                let dx = x0 + tx as isize;
                if dx < 0 || dx >= w as isize { continue; }
                let so = (ty * tw + tx) * 4;
                let sa = (ti.rgba[so + 3] as f32 / 255.0) * opacity;
                if sa <= 1e-4 { continue; }
                let do_ = (dy as usize * w + dx as usize) * 4;
                let inv = 1.0 - sa;
                for c in 0..3 {
                    let sc = (color[c].clamp(0.0, 1.0) * 255.0) * sa;
                    dst[do_ + c] = (sc + dst[do_ + c] as f32 * inv).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

fn fade_weight(f: u32, start: u32, end: u32, fade_in: u32, fade_out: u32) -> f32 {
    let mut w = 1.0f32;
    if fade_in > 0 && f < start + fade_in {
        w *= (f - start + 1) as f32 / fade_in as f32;
    }
    if fade_out > 0 && f + fade_out > end {
        w *= (end - f + 1) as f32 / fade_out as f32;
    }
    w.clamp(0.0, 1.0)
}

pub fn run_edit(spec_path: &str, out_dir: &str) -> anyhow::Result<()> {
    let txt = std::fs::read_to_string(spec_path)?;
    let spec: EditSpec = serde_json::from_str(&txt)?;
    let base_dir = Path::new(spec_path).parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(out_dir)?;
    let (w, h) = (spec.width as usize, spec.height as usize);

    let cues = match &spec.subtitles {
        Some(p) => load_srt(&base_dir.join(p))?,
        None => Vec::new(),
    };
    let mut vw = match &spec.video {
        Some(v) => Some(VideoWriter::create(&Path::new(out_dir).join(v).to_string_lossy(), spec.width, spec.height, spec.fps, 90)?),
        None => None,
    };

    for f in 0..spec.frames {
        let mut canvas = vec![0u8; w * h * 4];
        for p in canvas.chunks_exact_mut(4) { p[3] = 255; }
        let t = f as f32 / spec.fps;

        for clip in &spec.clips {
            match clip {
                Clip::Color { start, end, color, opacity, fade_in, fade_out, wipe } if f >= *start && f <= *end => {
                    let op = opacity * fade_weight(f, *start, *end, *fade_in, *fade_out);
                    let wx = wipe.filter(|&d| d > 0).map(|d| (((f - *start) as f32 / d as f32).clamp(0.0, 1.0) * w as f32) as usize);
                    let r = (color[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                    let g = (color[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                    let b = (color[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                    let mut src = vec![0u8; w * h * 4];
                    for p in src.chunks_exact_mut(4) { p.copy_from_slice(&[r, g, b, 255]); }
                    alpha_over(&mut canvas, &src, w, h, op, wx);
                }
                Clip::Image { start, end, path, opacity, fade_in, fade_out, wipe } if f >= *start && f <= *end => {
                    let op = opacity * fade_weight(f, *start, *end, *fade_in, *fade_out);
                    let wx = wipe.filter(|&d| d > 0).map(|d| (((f - *start) as f32 / d as f32).clamp(0.0, 1.0) * w as f32) as usize);
                    let full = base_dir.join(path);
                    let im = image::open(&full).with_context(|| format!("edit: image {}", full.display()))?.resize_exact(spec.width, spec.height, image::imageops::FilterType::Triangle).to_rgba8();
                    alpha_over(&mut canvas, im.as_raw(), w, h, op, wx);
                }
                Clip::Sequence { start, end, pattern, first_frame, opacity, fade_in, fade_out } if f >= *start && f <= *end => {
                    let op = opacity * fade_weight(f, *start, *end, *fade_in, *fade_out);
                    let fi = first_frame + (f - *start) as i64;
                    let name = pattern.replace("%04d", &format!("{fi:04}")).replace("{f}", &fi.to_string());
                    let full = base_dir.join(name);
                    if let Ok(im) = image::open(&full) {
                        let rg = im.resize_exact(spec.width, spec.height, image::imageops::FilterType::Triangle).to_rgba8();
                        alpha_over(&mut canvas, rg.as_raw(), w, h, op, None);
                    }
                }
                Clip::Text { start, end, body, color, pos, opacity, fade_in, fade_out } if f >= *start && f <= *end => {
                    let op = opacity * fade_weight(f, *start, *end, *fade_in, *fade_out);
                    stamp_text(&mut canvas, w, h, body, *color, pos.unwrap_or([0.5, 0.5]), op);
                }
                _ => {}
            }
        }
        for cue in &cues {
            if t >= cue.start && t <= cue.end {
                stamp_text(&mut canvas, w, h, &cue.text, [1.0, 1.0, 1.0], [0.5, 0.88], 1.0);
            }
        }
        if let Some(vw) = &mut vw {
            vw.push_rgba(&canvas)?;
        }
        let img = image::RgbaImage::from_raw(spec.width, spec.height, canvas).unwrap();
        img.save(Path::new(out_dir).join(format!("e{f:04}.png")))?;
    }
    if let Some(vw) = vw { vw.finish()?; }
    if !spec.audio.is_empty() {
        let wav = Path::new(out_dir).join("audio.wav");
        crate::video::mix_audio(&spec.audio, spec.frames as f32 / spec.fps, base_dir, &wav)?;
        if let Some(v) = &spec.video {
            crate::video::mux_audio_mp4(&Path::new(out_dir).join(v).to_string_lossy(), &wav)?;
        }
    }
    eprintln!("{}", serde_json::json!({"ev": "edited", "frames": spec.frames, "out": out_dir}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequencer_assembles_clips_wipe_and_audio() {
        let dir = std::env::temp_dir().join(format!("lampiao_seq_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let spec_p = dir.join("edit.json");
        std::fs::write(&spec_p, r#"{
            "width": 64, "height": 48, "fps": 24, "frames": 4,
            "clips": [
                {"type": "color", "start": 0, "end": 3, "color": [0.1, 0.2, 0.8]},
                {"type": "color", "start": 1, "end": 3, "color": [0.9, 0.3, 0.1], "wipe": 2}
            ],
            "audio": [{"tone_hz": 440.0, "start": 0.0, "duration": 0.15, "volume": 0.4}],
            "video": "out.avi"
        }"#).unwrap();
        let out = dir.join("out");
        run_edit(spec_p.to_str().unwrap(), out.to_str().unwrap()).unwrap();
        assert!(out.join("e0000.png").exists());
        assert!(out.join("e0003.png").exists());
        assert!(out.join("out.avi").exists());
        assert!(out.join("audio.wav").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
