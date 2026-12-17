//! Synthesized sound effects: video staples (whoosh, impact, riser, …) made from an oscillator sweep, filtered
//! noise and an envelope, with no sample files. The same preset, seed and pitch always give the same samples.
//!
//! Used two ways:
//! - in `scene.json`/`edit.json` audio tracks: `{"sfx": "whoosh", "start": 1.2, "volume": 0.8, "seed": 2, "pitch": 1.1}`;
//! - standalone: `lampiao sfx <preset> --out x.wav [--seed N] [--pitch P] [--volume V]` (`lampiao sfx list` names them).

use anyhow::{bail, Context, Result};
use serde_json::json;

pub const SAMPLE_RATE: u32 = 48_000;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Wave {
    Sine,
    Triangle,
    Saw,
    Square,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    /// fast attack, falling tail
    Hit,
    /// rises and falls (sin² over the whole length)
    Swell,
    /// grows to the end, then a short release
    Rise,
}

#[derive(Clone, Copy, Debug)]
struct Patch {
    wave: Wave,
    /// oscillator start/end frequency in Hz (exponential sweep)
    f0: f32,
    f1: f32,
    /// seconds
    dur: f32,
    /// 0 = only the oscillator, 1 = only noise
    noise: f32,
    /// one-pole low-pass cutoff in Hz, start/end (exponential sweep)
    cut0: f32,
    cut1: f32,
    /// the cutoff follows the envelope (open when loud) instead of sweeping over time
    cut_env: bool,
    shape: Shape,
    /// tail steepness for `Hit` (higher = shorter)
    decay: f32,
    /// peak level after normalization
    gain: f32,
}

const fn p(wave: Wave, f0: f32, f1: f32, dur: f32, noise: f32, cut0: f32, cut1: f32, cut_env: bool, shape: Shape, decay: f32, gain: f32) -> Patch {
    Patch { wave, f0, f1, dur, noise, cut0, cut1, cut_env, shape, decay, gain }
}

/// Name, what it is for, and its patch.
const PRESETS: &[(&str, &str, Patch)] = &[
    ("whoosh", "air moving past: a transition or a fast object", p(Wave::Sine, 200.0, 200.0, 0.6, 1.0, 250.0, 4000.0, true, Shape::Swell, 0.0, 0.8)),
    ("swish", "a short, bright whoosh: a swipe or a quick cut", p(Wave::Sine, 300.0, 300.0, 0.25, 1.0, 600.0, 7000.0, true, Shape::Swell, 0.0, 0.7)),
    ("impact", "a hit with body: text slam, landing", p(Wave::Sine, 150.0, 45.0, 0.5, 0.5, 1500.0, 200.0, false, Shape::Hit, 4.0, 0.9)),
    ("thud", "a soft, low hit: something dropped on a table", p(Wave::Sine, 90.0, 40.0, 0.35, 0.2, 500.0, 150.0, false, Shape::Hit, 5.0, 0.85)),
    ("boom", "a big, long low hit: reveal, explosion far away", p(Wave::Saw, 70.0, 25.0, 1.6, 0.8, 700.0, 80.0, false, Shape::Hit, 3.0, 0.95)),
    ("pop", "a bubbly pop: an icon or a label appearing", p(Wave::Sine, 650.0, 240.0, 0.09, 0.05, 6000.0, 3000.0, false, Shape::Hit, 6.0, 0.6)),
    ("click", "a tiny click: UI, a switch, a counter tick", p(Wave::Sine, 2200.0, 1200.0, 0.03, 0.3, 9000.0, 4000.0, false, Shape::Hit, 8.0, 0.5)),
    ("ding", "a bell-like ding: correct answer, notification", p(Wave::Sine, 1320.0, 1320.0, 1.2, 0.0, 12000.0, 12000.0, false, Shape::Hit, 5.0, 0.55)),
    ("riser", "tension building up to a cut", p(Wave::Saw, 120.0, 900.0, 2.0, 0.4, 300.0, 6000.0, false, Shape::Rise, 0.0, 0.7)),
    ("rumble", "a low, steady rumble under a scene", p(Wave::Sine, 45.0, 38.0, 2.5, 0.85, 180.0, 160.0, false, Shape::Swell, 0.0, 0.8)),
    ("footstep", "one step on a hard floor", p(Wave::Triangle, 130.0, 55.0, 0.08, 0.35, 900.0, 400.0, false, Shape::Hit, 6.0, 0.6)),
    ("blip", "a rising game-like blip: pickup, success", p(Wave::Square, 520.0, 1040.0, 0.16, 0.0, 5000.0, 5000.0, false, Shape::Hit, 3.0, 0.4)),
];

/// The preset names and descriptions, for `lampiao sfx list`.
pub fn list() -> serde_json::Value {
    let mut items: Vec<serde_json::Value> = PRESETS
        .iter()
        .map(|(n, d, p)| json!({"name": n, "use": d, "seconds": p.dur}))
        .collect();
    for &n in crate::weather_audio::WEATHER_SFX_NAMES {
        if let Some((desc, dur, _)) = crate::weather_audio::sfx_preset(n) {
            items.push(json!({"name": n, "use": desc, "seconds": dur, "stereo": true}));
        }
    }
    json!(items)
}

pub fn names() -> String {
    let mut all: Vec<&str> = PRESETS.iter().map(|(n, ..)| *n).collect();
    all.extend_from_slice(crate::weather_audio::WEATHER_SFX_NAMES);
    all.join("|")
}

struct Rng(u64);
impl Rng {
    /// White noise in [-1, 1] (SplitMix64).
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

fn envelope(shape: Shape, u: f32, dur: f32, decay: f32) -> f32 {
    let attack = (0.004 / dur).min(0.2);
    match shape {
        Shape::Hit => {
            if u < attack { u / attack } else { (1.0 - (u - attack) / (1.0 - attack)).max(0.0).powf(decay) }
        }
        Shape::Swell => (std::f32::consts::PI * u).sin().powi(2),
        Shape::Rise => {
            let release = (0.03 / dur).min(0.3);
            if u < 1.0 - release { (u / (1.0 - release)).powi(2) } else { (1.0 - u) / release }
        }
    }
}

/// Stereo samples at `SAMPLE_RATE`. Supports both standard mono SFX patches and procedural stereo weather presets.
pub fn render_stereo(name: &str, seed: u32, pitch: f32, duration: Option<f32>) -> Result<Vec<[f32; 2]>> {
    if let Some((_, default_dur, spec)) = crate::weather_audio::sfx_preset(name) {
        if !(pitch.is_finite() && (0.25..=4.0).contains(&pitch)) {
            bail!("sfx: pitch must be within 0.25..4 (got {pitch})");
        }
        let dur = duration.unwrap_or(default_dur).clamp(0.05, 600.0);
        return Ok(crate::weather_audio::render_track(&spec, dur, seed));
    }
    let mono = render(name, seed, pitch)?;
    Ok(mono.into_iter().map(|s| [s, s]).collect())
}

/// Mono samples at `SAMPLE_RATE`. `pitch` scales every frequency (and shortens/lengthens the sound by the same
/// factor, like a sampler); `seed` picks another noise.
pub fn render(name: &str, seed: u32, pitch: f32) -> Result<Vec<f32>> {
    if let Some((_, default_dur, spec)) = crate::weather_audio::sfx_preset(name) {
        if !(pitch.is_finite() && (0.25..=4.0).contains(&pitch)) {
            bail!("sfx: pitch must be within 0.25..4 (got {pitch})");
        }
        let st = crate::weather_audio::render_track(&spec, default_dur, seed);
        return Ok(st.into_iter().map(|s| 0.5 * (s[0] + s[1])).collect());
    }
    let Some((_, _, patch)) = PRESETS.iter().find(|(n, ..)| *n == name) else {
        bail!("sfx: unknown preset \"{name}\" ({})", names());
    };
    if !(pitch.is_finite() && (0.25..=4.0).contains(&pitch)) {
        bail!("sfx: pitch must be within 0.25..4 (got {pitch})");
    }
    let sr = SAMPLE_RATE as f32;
    let dur = patch.dur / pitch;
    let n = (dur * sr).round().max(1.0) as usize;
    let mut rng = Rng(0x5EED_0000_0000_0000 ^ (seed as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ name.len() as u64);
    let (mut phase, mut lp) = (0.0f32, 0.0f32);
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let u = k as f32 / n as f32;
        let env = envelope(patch.shape, u, dur, patch.decay);
        let f = patch.f0 * pitch * (patch.f1 / patch.f0).powf(u);
        phase = (phase + f / sr).fract();
        let osc = match patch.wave {
            Wave::Sine => (std::f32::consts::TAU * phase).sin(),
            Wave::Triangle => 4.0 * (phase - 0.5).abs() - 1.0,
            Wave::Saw => 2.0 * phase - 1.0,
            Wave::Square => if phase < 0.5 { 1.0 } else { -1.0 },
        };
        let x = osc * (1.0 - patch.noise) + rng.next() * patch.noise;
        let cut = if patch.cut_env {
            patch.cut0 + (patch.cut1 - patch.cut0) * env
        } else {
            patch.cut0 * (patch.cut1 / patch.cut0).powf(u)
        } * pitch;
        let a = 1.0 - (-std::f32::consts::TAU * cut.min(sr * 0.45) / sr).exp();
        lp += a * (x - lp);
        out.push(lp * env);
    }
    let peak = out.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    if peak > 1e-6 {
        let k = patch.gain / peak;
        out.iter_mut().for_each(|s| *s *= k);
    }
    Ok(out)
}

pub fn run_cli(a: &[String]) -> Result<()> {
    let name = a.get(2).filter(|x| !x.starts_with("--")).with_context(|| format!("sfx: missing preset ({}|list)", names()))?;
    if name == "list" {
        println!("{}", serde_json::to_string_pretty(&list())?);
        return Ok(());
    }
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    let out = get("--out").context("sfx: missing --out <x.wav>")?;
    let seed: u32 = get("--seed").map(|s| s.parse().with_context(|| format!("--seed {s}"))).transpose()?.unwrap_or(0);
    let pitch: f32 = get("--pitch").map(|s| s.parse().with_context(|| format!("--pitch {s}"))).transpose()?.unwrap_or(1.0);
    let volume: f32 = get("--volume").map(|s| s.parse().with_context(|| format!("--volume {s}"))).transpose()?.unwrap_or(1.0);
    let duration: Option<f32> = get("--duration").map(|s| s.parse().with_context(|| format!("--duration {s}"))).transpose()?;
    let mut stereo = render_stereo(name, seed, pitch, duration)?;
    for s in &mut stereo {
        s[0] *= volume;
        s[1] *= volume;
    }
    crate::video::write_wav_stereo(std::path::Path::new(&out), SAMPLE_RATE, &stereo)?;
    eprintln!("{}", json!({"ev": "done", "preset": name, "seconds": stereo.len() as f32 / SAMPLE_RATE as f32, "out": out}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_preset_renders_bounded_and_silent_at_the_ends() {
        for (name, _, patch) in PRESETS {
            let s = render(name, 0, 1.0).unwrap();
            assert_eq!(s.len(), (patch.dur * SAMPLE_RATE as f32).round() as usize, "{name}");
            let peak = s.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!((peak - patch.gain).abs() < 1e-4, "{name}: peak {peak}");
            assert!(s.iter().all(|v| v.is_finite()));
            // no click at the end: the last sample is near silence
            assert!(s.last().unwrap().abs() < 0.05 * patch.gain, "{name} ends at {}", s.last().unwrap());
        }
    }

    #[test]
    fn deterministic_seeded_and_pitched() {
        assert_eq!(render("whoosh", 1, 1.0).unwrap(), render("whoosh", 1, 1.0).unwrap());
        assert_ne!(render("whoosh", 1, 1.0).unwrap(), render("whoosh", 2, 1.0).unwrap());
        let hi = render("impact", 0, 2.0).unwrap();
        assert_eq!(hi.len(), render("impact", 0, 1.0).unwrap().len() / 2);
        assert!(render("whoosh", 0, 9.0).is_err());
        assert!(render("laser", 0, 1.0).unwrap_err().to_string().contains("whoosh"));
    }

    #[test]
    fn low_presets_are_darker_than_bright_ones() {
        // mean absolute slope ~ high-frequency content
        let slope = |v: &[f32]| v.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f32>() / v.len() as f32;
        assert!(slope(&render("rumble", 0, 1.0).unwrap()) * 4.0 < slope(&render("swish", 0, 1.0).unwrap()));
    }
}
