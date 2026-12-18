//! Video output without ffmpeg and WAV audio mixing in pure Rust:
//! - Video: AVI MJPEG 1.0 container (RIFF/AVI + idx1 index, opens directly in QuickTime/VLC/ffmpeg)
//!   and YUV4MPEG2 (.y4m) 4:2:0.
//! - Audio: reads 16-bit PCM mono/stereo WAV, multi-track mixing with volume, pan,
//!   fade_in/fade_out and start offset, and writes 48 kHz stereo WAV.

use anyhow::{bail, ensure};
use serde::Deserialize;
use std::io::Write;
use std::path::Path;

// ============================================================================
// PURE RUST VIDEO (MJPEG .avi and YUV4MPEG2 .y4m)
// ============================================================================

pub struct VideoWriter {
    path: String,
    w: u32,
    h: u32,
    fps: f32,
    quality: u8,
    is_y4m: bool,
    is_mp4: bool,
    frames_jpeg: Vec<Vec<u8>>,
    y4m_file: Option<std::io::BufWriter<std::fs::File>>,
    mp4_child: Option<std::process::Child>,
}

impl VideoWriter {
    pub fn create(path: &str, w: u32, h: u32, fps: f32, quality: u8) -> anyhow::Result<Self> {
        if let Some(p) = Path::new(path).parent() {
            if !p.as_os_str().is_empty() { std::fs::create_dir_all(p)?; }
        }
        let lower = path.to_ascii_lowercase();
        let is_y4m = lower.ends_with(".y4m");
        let is_mp4 = lower.ends_with(".mp4");
        let y4m_file = if is_y4m {
            let mut bw = std::io::BufWriter::new(std::fs::File::create(path)?);
            let f_num = (fps * 1000.0).round() as u32;
            writeln!(bw, "YUV4MPEG2 W{w} H{h} F{f_num}:1000 Ip A1:1 C420jpeg")?;
            Some(bw)
        } else {
            None
        };
        let mp4_child = if is_mp4 {
            let child = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-f", "rawvideo",
                    "-pix_fmt", "rgba",
                    "-s", &format!("{w}x{h}"),
                    "-r", &format!("{:.3}", fps.max(1.0)),
                    "-i", "-",
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    path,
                ])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .map_err(|e| anyhow::anyhow!(".mp4 video requires ffmpeg on PATH ({e}). Fix: install ffmpeg or use --video out.avi / out.y4m"))?;
            Some(child)
        } else {
            None
        };
        Ok(VideoWriter { path: path.to_string(), w, h, fps: fps.max(1.0), quality, is_y4m, is_mp4, frames_jpeg: Vec::new(), y4m_file, mp4_child })
    }

    pub fn push_rgba(&mut self, rgba: &[u8]) -> anyhow::Result<()> {
        if self.is_mp4 {
            if let Some(child) = self.mp4_child.as_mut() {
                if let Some(stdin) = child.stdin.as_mut() {
                    stdin.write_all(rgba)?;
                }
            }
            return Ok(());
        }
        if self.is_y4m {
            let bw = self.y4m_file.as_mut().unwrap();
            bw.write_all(b"FRAME\n")?;
            let (w, h) = (self.w as usize, self.h as usize);
            let mut y_plane = Vec::with_capacity(w * h);
            for p in rgba.chunks_exact(4) {
                let (r, g, b) = (p[0] as f32, p[1] as f32, p[2] as f32);
                y_plane.push((0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 255.0) as u8);
            }
            bw.write_all(&y_plane)?;
            let (cw, ch) = ((w + 1) / 2, (h + 1) / 2);
            let mut u_plane = Vec::with_capacity(cw * ch);
            let mut v_plane = Vec::with_capacity(cw * ch);
            for cy in 0..ch {
                for cx in 0..cw {
                    let (mut r, mut g, mut b, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let sx = (cx * 2 + dx).min(w - 1);
                            let sy = (cy * 2 + dy).min(h - 1);
                            let o = (sy * w + sx) * 4;
                            r += rgba[o] as f32; g += rgba[o + 1] as f32; b += rgba[o + 2] as f32; cnt += 1.0;
                        }
                    }
                    r /= cnt; g /= cnt; b /= cnt;
                    u_plane.push((-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0).clamp(0.0, 255.0) as u8);
                    v_plane.push((0.5 * r - 0.418688 * g - 0.081312 * b + 128.0).clamp(0.0, 255.0) as u8);
                }
            }
            bw.write_all(&u_plane)?;
            bw.write_all(&v_plane)?;
        } else {
            let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
            let mut jpg = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, self.quality)
                .encode(&rgb, self.w, self.h, image::ExtendedColorType::Rgb8)?;
            self.frames_jpeg.push(jpg);
        }
        Ok(())
    }

    pub fn finish(mut self) -> anyhow::Result<()> {
        if self.is_mp4 {
            if let Some(mut child) = self.mp4_child.take() {
                drop(child.stdin.take());
                let st = child.wait()?;
                ensure!(st.success(), "ffmpeg failed finalizing {}", self.path);
            }
            return Ok(());
        }
        if self.is_y4m {
            if let Some(mut bw) = self.y4m_file { bw.flush()?; }
            return Ok(());
        }
        // Write the RIFF AVI 1.0 MJPEG container
        let n = self.frames_jpeg.len() as u32;
        let usec = (1_000_000.0 / self.fps).round() as u32;
        let max_buf = self.frames_jpeg.iter().map(|f| f.len() as u32).max().unwrap_or(0);

        let mut avih = Vec::new();
        for v in [usec, max_buf * self.fps as u32, 0, 0x10 /* HASINDEX */, n, 0, 1, max_buf, self.w, self.h, 0, 0, 0, 0] {
            avih.extend_from_slice(&v.to_le_bytes());
        }
        let mut strh = Vec::new();
        strh.extend_from_slice(b"vidsMJPG");
        for v in [0u32, 0, 0, 1000, (self.fps * 1000.0).round() as u32, 0, n, max_buf, 0, 0] {
            strh.extend_from_slice(&v.to_le_bytes());
        }
        strh.extend_from_slice(&[0u8; 8]); // rcFrame

        let mut strf = Vec::new();
        strf.extend_from_slice(&40u32.to_le_bytes());
        strf.extend_from_slice(&(self.w as i32).to_le_bytes());
        strf.extend_from_slice(&(self.h as i32).to_le_bytes());
        strf.extend_from_slice(&1u16.to_le_bytes());
        strf.extend_from_slice(&24u16.to_le_bytes());
        strf.extend_from_slice(b"MJPG");
        strf.extend_from_slice(&(self.w * self.h * 3).to_le_bytes());
        strf.extend_from_slice(&[0u8; 16]);

        let chunk = |id: &[u8; 4], data: &[u8]| -> Vec<u8> {
            let mut c = Vec::with_capacity(8 + data.len() + 1);
            c.extend_from_slice(id);
            c.extend_from_slice(&(data.len() as u32).to_le_bytes());
            c.extend_from_slice(data);
            if data.len() % 2 == 1 { c.push(0); }
            c
        };
        let list = |kind: &[u8; 4], body: &[u8]| -> Vec<u8> {
            let mut c = Vec::with_capacity(12 + body.len());
            c.extend_from_slice(b"LIST");
            c.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
            c.extend_from_slice(kind);
            c.extend_from_slice(body);
            c
        };

        let mut strl_body = chunk(b"strh", &strh);
        strl_body.extend_from_slice(&chunk(b"strf", &strf));
        let mut hdrl_body = chunk(b"avih", &avih);
        hdrl_body.extend_from_slice(&list(b"strl", &strl_body));
        let hdrl = list(b"hdrl", &hdrl_body);

        let mut movi_body = Vec::new();
        let mut idx1_body = Vec::new();
        for jpg in &self.frames_jpeg {
            let offset = (movi_body.len() + 4) as u32;
            movi_body.extend_from_slice(&chunk(b"00dc", jpg));
            idx1_body.extend_from_slice(b"00dc");
            idx1_body.extend_from_slice(&0x10u32.to_le_bytes()); // AVIIF_KEYFRAME
            idx1_body.extend_from_slice(&offset.to_le_bytes());
            idx1_body.extend_from_slice(&(jpg.len() as u32).to_le_bytes());
        }
        let movi = list(b"movi", &movi_body);
        let idx1 = chunk(b"idx1", &idx1_body);

        let total_size = (4 + hdrl.len() + movi.len() + idx1.len()) as u32;
        let mut bw = std::io::BufWriter::new(std::fs::File::create(&self.path)?);
        bw.write_all(b"RIFF")?;
        bw.write_all(&total_size.to_le_bytes())?;
        bw.write_all(b"AVI ")?;
        bw.write_all(&hdrl)?;
        bw.write_all(&movi)?;
        bw.write_all(&idx1)?;
        bw.flush()?;
        Ok(())
    }
}

// ============================================================================
// AUDIO MIXDOWN (16-bit PCM WAV, stereo, 48 kHz)
// ============================================================================

fn d_one() -> f32 { 1.0 }

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct AudioTrack {
    /// 16-bit PCM WAV file (or `tone_hz` for a procedural sine tone, or `sfx` for a synthesized effect)
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub tone_hz: Option<f32>,
    /// synthesized sound effect preset (`lampiao sfx list`), with `seed` and `pitch`
    #[serde(default)]
    pub sfx: Option<String>,
    /// procedural stereo weather bed and/or thunder discharges (48 kHz, zero samples)
    #[serde(default)]
    pub weather: Option<crate::weather_audio::WeatherAudioTrack>,
    #[serde(default)]
    pub seed: u32,
    #[serde(default = "d_one")]
    pub pitch: f32,
    #[serde(default)]
    pub start: f32,
    #[serde(default)]
    pub duration: Option<f32>,
    #[serde(default = "d_one")]
    pub volume: f32,
    /// -1 = left, 0 = center, +1 = right
    #[serde(default)]
    pub pan: f32,
    #[serde(default)]
    pub fade_in: f32,
    #[serde(default)]
    pub fade_out: f32,
}

fn read_wav_pcm16(path: &Path) -> anyhow::Result<(u32, u16, Vec<f32>)> {
    let b = std::fs::read(path)?;
    ensure!(b.len() >= 44 && &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE", "invalid WAV: {}", path.display());
    let mut off = 12usize;
    let mut sr = 48000u32;
    let mut ch = 1u16;
    let mut samples = Vec::new();
    while off + 8 <= b.len() {
        let id = &b[off..off + 4];
        let sz = u32::from_le_bytes(b[off + 4..off + 8].try_into().unwrap()) as usize;
        off += 8;
        if off + sz > b.len() { break; }
        if id == b"fmt " && sz >= 16 {
            let fmt = u16::from_le_bytes([b[off], b[off + 1]]);
            ensure!(fmt == 1, "WAV: only 16-bit PCM is supported (fmt={fmt})");
            ch = u16::from_le_bytes([b[off + 2], b[off + 3]]).max(1);
            sr = u32::from_le_bytes(b[off + 4..off + 8].try_into().unwrap()).max(8000);
        } else if id == b"data" {
            for s in b[off..off + sz].chunks_exact(2) {
                samples.push(i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0);
            }
        }
        off += sz + (sz % 2);
    }
    Ok((sr, ch, samples))
}

pub fn write_wav_stereo(path: &Path, sr: u32, stereo: &[[f32; 2]]) -> anyhow::Result<()> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() { std::fs::create_dir_all(p)?; }
    }
    let data_bytes = (stereo.len() * 4) as u32;
    let mut bw = std::io::BufWriter::new(std::fs::File::create(path)?);
    bw.write_all(b"RIFF")?;
    bw.write_all(&(36 + data_bytes).to_le_bytes())?;
    bw.write_all(b"WAVEfmt ")?;
    bw.write_all(&16u32.to_le_bytes())?;
    bw.write_all(&1u16.to_le_bytes())?; // PCM
    bw.write_all(&2u16.to_le_bytes())?; // stereo
    bw.write_all(&sr.to_le_bytes())?;
    bw.write_all(&(sr * 4).to_le_bytes())?;
    bw.write_all(&4u16.to_le_bytes())?;
    bw.write_all(&16u16.to_le_bytes())?;
    bw.write_all(b"data")?;
    bw.write_all(&data_bytes.to_le_bytes())?;
    for &[l, r] in stereo {
        let li = (l.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let ri = (r.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        bw.write_all(&li.to_le_bytes())?;
        bw.write_all(&ri.to_le_bytes())?;
    }
    bw.flush()?;
    Ok(())
}

/// Puts the mixed `wav` into an `.mp4` written by [`VideoWriter`] (video copied, AAC audio), in place.
/// Other containers are left alone (the AVI/Y4M writers are video-only; `audio.wav` sits next to the frames).
/// Returns whether the video now carries the sound.
pub fn mux_audio_mp4(video: &str, wav: &Path) -> anyhow::Result<bool> {
    if !video.to_ascii_lowercase().ends_with(".mp4") || !wav.exists() || !Path::new(video).exists() {
        return Ok(false);
    }
    let tmp = format!("{video}.mux.mp4");
    let st = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-i", video])
        .arg("-i")
        .arg(wav)
        .args(["-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", &tmp])
        .stdout(std::process::Stdio::null())
        .status()
        .map_err(|e| anyhow::anyhow!("adding the sound to {video} needs ffmpeg on PATH ({e})"))?;
    if !st.success() {
        let _ = std::fs::remove_file(&tmp);
        anyhow::bail!("ffmpeg failed adding the sound to {video}");
    }
    std::fs::rename(&tmp, video)?;
    Ok(true)
}

/// Mixes all audio tracks at 48 kHz stereo and writes `out_wav`.
pub fn mix_audio(tracks: &[AudioTrack], total_sec: f32, base_dir: &Path, out_wav: &Path) -> anyhow::Result<()> {
    let sr = 48000u32;
    let n_out = ((total_sec.max(0.1) * sr as f32).ceil() as usize).min(sr as usize * 3600);
    let mut mix = vec![[0.0f32; 2]; n_out];
    for tr in tracks {
        let pan = tr.pan.clamp(-1.0, 1.0);
        let gl = tr.volume * ((1.0 - pan) * 0.5).sqrt();
        let gr = tr.volume * ((1.0 + pan) * 0.5).sqrt();
        let start_s = (tr.start.max(0.0) * sr as f32).round() as usize;
        if let Some(hz) = tr.tone_hz {
            let dur = tr.duration.unwrap_or(total_sec - tr.start).max(0.0);
            let len = (dur * sr as f32).round() as usize;
            for k in 0..len {
                let dst = start_s + k;
                if dst >= n_out { break; }
                let t = k as f32 / sr as f32;
                let mut env = 1.0;
                if tr.fade_in > 0.0 { env *= (t / tr.fade_in).clamp(0.0, 1.0); }
                if tr.fade_out > 0.0 { env *= ((dur - t) / tr.fade_out).clamp(0.0, 1.0); }
                let s = (std::f32::consts::TAU * hz * t).sin() * env;
                mix[dst][0] += s * gl;
                mix[dst][1] += s * gr;
            }
        } else if let Some(ref wspec) = tr.weather {
            let dur = tr.duration.unwrap_or(total_sec - tr.start).max(0.0);
            let stereo = crate::weather_audio::render_track(wspec, dur, tr.seed);
            let len = stereo.len();
            for (k, &[sl, sr_v]) in stereo.iter().enumerate() {
                let dst = start_s + k;
                if dst >= n_out { break; }
                let t = k as f32 / sr as f32;
                let mut env = 1.0;
                if tr.fade_in > 0.0 { env *= (t / tr.fade_in).clamp(0.0, 1.0); }
                if tr.fade_out > 0.0 { env *= ((dur - t) / tr.fade_out).clamp(0.0, 1.0); }
                let gain_l = if pan.abs() < 1e-4 { tr.volume } else { gl };
                let gain_r = if pan.abs() < 1e-4 { tr.volume } else { gr };
                mix[dst][0] += sl * env * gain_l;
                mix[dst][1] += sr_v * env * gain_r;
            }
            let _ = len;
        } else if tr.path.is_some() || tr.sfx.is_some() {
            let (in_sr, ch, raw) = match (&tr.sfx, &tr.path) {
                (Some(name), _) => {
                    if crate::weather_audio::sfx_preset(name).is_some() {
                        let st = crate::sfx::render_stereo(name, tr.seed, tr.pitch, tr.duration)?;
                        let flat: Vec<f32> = st.into_iter().flat_map(|s| s).collect();
                        (crate::sfx::SAMPLE_RATE, 2u16, flat)
                    } else {
                        (crate::sfx::SAMPLE_RATE, 1u16, crate::sfx::render(name, tr.seed, tr.pitch)?)
                    }
                }
                (None, Some(p)) => {
                    let full = if Path::new(p).is_absolute() { Path::new(p).to_path_buf() } else { base_dir.join(p) };
                    read_wav_pcm16(&full)?
                }
                (None, None) => unreachable!(),
            };
            let in_frames = raw.len() / ch as usize;
            let dur = tr.duration.unwrap_or(in_frames as f32 / in_sr as f32);
            let len = (dur * sr as f32).round() as usize;
            let ratio = in_sr as f32 / sr as f32;
            let is_stereo_weather = tr.sfx.as_deref().is_some_and(|n| crate::weather_audio::sfx_preset(n).is_some());
            for k in 0..len {
                let dst = start_s + k;
                if dst >= n_out { break; }
                let src_f = (k as f32 * ratio) as usize;
                if src_f >= in_frames { break; }
                let t = k as f32 / sr as f32;
                let mut env = 1.0;
                if tr.fade_in > 0.0 { env *= (t / tr.fade_in).clamp(0.0, 1.0); }
                if tr.fade_out > 0.0 { env *= ((dur - t) / tr.fade_out).clamp(0.0, 1.0); }
                let l = raw[src_f * ch as usize] * env;
                let r = if ch >= 2 { raw[src_f * ch as usize + 1] * env } else { l };
                let (kl, kr) = if is_stereo_weather && pan.abs() < 1e-4 { (tr.volume, tr.volume) } else { (gl, gr) };
                mix[dst][0] += l * kl;
                mix[dst][1] += r * kr;
            }
        } else {
            bail!("audio: a track needs \"path\", \"tone_hz\", \"sfx\" or \"weather\"");
        }
    }
    write_wav_stereo(out_wav, sr, &mix)
}

/// Hann-windowed Goertzel spectral analyzer: returns `[low, mid, high, energy]` in `0..1` at `t_sec` (inspired by `orb`).
#[allow(dead_code)]
pub fn audio_bands_at(samples_interleaved: &[f32], channels: u16, sample_rate: u32, t_sec: f32) -> [f32; 4] {
    let ch = (channels as usize).max(1);
    let total_frames = samples_interleaved.len() / ch;
    if total_frames == 0 || sample_rate == 0 {
        return [0.0; 4];
    }
    let win = 1024usize.min(total_frames);
    let start = ((t_sec.max(0.0) * sample_rate as f32) as usize).min(total_frames.saturating_sub(win));
    let mut mono = Vec::with_capacity(win);
    let mut rms_acc = 0.0f64;
    for i in 0..win {
        let mut s = 0.0f32;
        for c in 0..ch {
            s += samples_interleaved[(start + i) * ch + c];
        }
        s /= ch as f32;
        let hann = 0.5 * (1.0 - (std::f32::consts::TAU * i as f32 / (win.max(2) - 1) as f32).cos());
        let w = s * hann;
        mono.push(w);
        rms_acc += (s as f64) * (s as f64);
    }
    let goertzel = |freq_hz: f32| -> f32 {
        let k = (win as f32 * freq_hz / sample_rate as f32).round();
        let omega = std::f32::consts::TAU * k / win as f32;
        let coeff = 2.0 * omega.cos();
        let (mut q1, mut q2) = (0.0f32, 0.0f32);
        for &x in &mono {
            let q0 = coeff * q1 - q2 + x;
            q2 = q1;
            q1 = q0;
        }
        let pwr = (q1 * q1 + q2 * q2 - q1 * q2 * coeff).max(0.0);
        (pwr.sqrt() / (win as f32 * 0.25)).clamp(0.0, 1.0)
    };
    let low = (goertzel(80.0) + goertzel(160.0)) * 0.5;
    let mid = (goertzel(440.0) + goertzel(1200.0)) * 0.5;
    let high = (goertzel(4000.0) + goertzel(8000.0)) * 0.5;
    let energy = ((rms_acc / win as f64).sqrt() as f32 * 2.5).clamp(0.0, 1.0);
    [low.clamp(0.0, 1.0), mid.clamp(0.0, 1.0), high.clamp(0.0, 1.0), energy]
}

/// Deterministic fallback audio bands for drivers when no WAV file is loaded in the scene.
pub fn audio_bands_procedural(t_sec: f32) -> [f32; 4] {
    let low = (0.5 + 0.5 * (t_sec * std::f32::consts::TAU * 2.0).sin()).powf(2.0);
    let mid = (0.5 + 0.5 * (t_sec * std::f32::consts::TAU * 3.5 + 0.7).sin()).powf(1.5);
    let high = (0.5 + 0.5 * (t_sec * std::f32::consts::TAU * 7.0 + 1.4).sin()).powf(2.0);
    let energy = ((low * 0.45 + mid * 0.35 + high * 0.2)).clamp(0.0, 1.0);
    [low, mid, high, energy]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixes_synthesized_sfx_tracks() {
        let dir = std::env::temp_dir().join(format!("lampiao_sfx_mix_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("mix.wav");
        let tr: AudioTrack = serde_json::from_str(r#"{"sfx": "impact", "start": 0.1, "volume": 0.5, "pan": -1}"#).unwrap();
        mix_audio(&[tr], 0.8, &dir, &wav).unwrap();
        let (sr, ch, raw) = read_wav_pcm16(&wav).unwrap();
        assert_eq!((sr, ch), (48000, 2));
        let left: Vec<f32> = raw.chunks_exact(2).map(|c| c[0]).collect();
        let right_peak = raw.chunks_exact(2).map(|c| c[1].abs()).fold(0.0f32, f32::max);
        assert!(left[..4800].iter().all(|v| *v == 0.0), "silence before start");
        let peak = left.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((peak - 0.45).abs() < 0.01, "impact peak 0.9 × volume 0.5: {peak}");
        assert!(right_peak < 1e-3, "panned hard left: {right_peak}");
        let bad: AudioTrack = serde_json::from_str(r#"{"sfx": "laser"}"#).unwrap();
        assert!(mix_audio(&[bad], 0.5, &dir, &wav).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn writes_avi_mjpeg_and_mixes_wav_audio() {
        let dir = std::env::temp_dir().join(format!("lampiao_vid_{}", std::process::id()));
        let avi = dir.join("out.avi");
        let mut vw = VideoWriter::create(avi.to_str().unwrap(), 32, 24, 24.0, 85).unwrap();
        let frame = vec![180u8; 32 * 24 * 4];
        vw.push_rgba(&frame).unwrap();
        vw.push_rgba(&frame).unwrap();
        vw.finish().unwrap();
        let b = std::fs::read(&avi).unwrap();
        assert!(&b[0..4] == b"RIFF" && &b[8..12] == b"AVI ");

        let wav = dir.join("mix.wav");
        let tr = AudioTrack { path: None, tone_hz: Some(440.0), sfx: None, weather: None, seed: 0, pitch: 1.0, start: 0.0, duration: Some(0.2), volume: 0.5, pan: 0.0, fade_in: 0.02, fade_out: 0.02 };
        mix_audio(&[tr], 0.25, &dir, &wav).unwrap();
        let (sr, ch, s) = read_wav_pcm16(&wav).unwrap();
        assert_eq!((sr, ch), (48000, 2));
        assert!(s.len() > 20000);

        // Goertzel spectral analyzer detects 440 Hz tone in mid band > low/high
        let bands = audio_bands_at(&s, ch, sr, 0.08);
        assert!(bands[1] > bands[0] && bands[1] > bands[2], "440Hz should dominate mid band: {bands:?}");
        assert!(bands[3] > 0.1, "energy should be > 0.1: {bands:?}");
        // AVI stays video-only (the sound is the wav next to it)
        assert!(!mux_audio_mp4(avi.to_str().unwrap(), &wav).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mp4_gets_the_mixed_sound() {
        if std::process::Command::new("ffmpeg").arg("-version").output().is_err() {
            eprintln!("skipped: no ffmpeg on PATH");
            return;
        }
        let dir = std::env::temp_dir().join(format!("lampiao_mux_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mp4 = dir.join("out.mp4");
        let mut vw = VideoWriter::create(mp4.to_str().unwrap(), 32, 24, 24.0, 85).unwrap();
        for _ in 0..6 {
            vw.push_rgba(&vec![120u8; 32 * 24 * 4]).unwrap();
        }
        vw.finish().unwrap();
        let wav = dir.join("audio.wav");
        let tr = AudioTrack { path: None, tone_hz: Some(440.0), sfx: None, weather: None, seed: 0, pitch: 1.0, start: 0.0, duration: Some(0.25), volume: 0.5, pan: 0.0, fade_in: 0.02, fade_out: 0.02 };
        mix_audio(&[tr], 0.25, &dir, &wav).unwrap();
        assert!(mux_audio_mp4(mp4.to_str().unwrap(), &wav).unwrap());
        let b = std::fs::read(&mp4).unwrap();
        assert!(b.windows(4).any(|w| w == b"mp4a"), "the mp4 has an AAC track");
        assert!(b.windows(4).any(|w| w == b"avc1"), "and still its video");
        assert!(!dir.join("out.mp4.mux.mp4").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
