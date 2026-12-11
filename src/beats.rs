//! `lampiao beats audio.wav --out beats.json`: the moments a soundtrack hits, as markers a scene can key on.
//!
//! - **Onsets** (where a sound starts: a drum hit, a note, a word) come from spectral flux: a 1024-sample window (centred) every
//!   ~11.6 ms, log-magnitude spectrum, summed positive change from the window before; peaks above a moving-average
//!   threshold, at least `min_gap` apart.
//! - **Tempo** is the autocorrelation peak of that onset curve between 60 and 200 BPM (a slight preference for
//!   ~120 BPM settles octave ties), and **beats** are the grid at that period whose phase lines up best with the
//!   onsets, over the whole file.
//! - Output: `{"bpm", "beats": [s..], "onsets": [{"t", "strength"}..], "markers": {"b1": s, .., "o1": s, ..}}` in
//!   video seconds (frame 1 = 0 s, like audio tracks and `lipsync`); with `--fps`, `beat_frames` too. A scene reads
//!   the markers with `"markers_from": ["beats.json"]` and keys on them (`"@b4"`, `"@o12-2"`).

use anyhow::{ensure, Context, Result};
use serde_json::{json, Map, Value};
use std::path::Path;

/// In-place iterative radix-2 FFT (`re`/`im` length a power of two).
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -std::f32::consts::TAU / len as f32;
        let (wr, wi) = (ang.cos(), ang.sin());
        for start in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0f32, 0.0f32);
            for k in 0..len / 2 {
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
                let t = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = t;
            }
        }
        len <<= 1;
    }
}

/// Analysis result.
pub struct Beats {
    pub bpm: f32,
    pub beats: Vec<f32>,
    pub onsets: Vec<(f32, f32)>,
}

/// Onset strength per hop (normalized to a peak of 1) and the hop in seconds.
fn flux(sr: u32, x: &[f32]) -> (Vec<f32>, f32) {
    const N: usize = 1024;
    let hop = ((sr as f32 / 86.13).round() as usize).max(1);
    let win: Vec<f32> = (0..N).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N as f32).cos()).collect();
    let mut prev = vec![0f32; N / 2];
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < x.len() {
        // centred on the hop's time
        let mut re: Vec<f32> = (0..N).map(|i| (at + i).checked_sub(N / 2).and_then(|j| x.get(j)).copied().unwrap_or(0.0) * win[i]).collect();
        let mut im = vec![0f32; N];
        fft(&mut re, &mut im);
        let mut s = 0.0;
        for k in 1..N / 2 {
            let m = (1.0 + 100.0 * (re[k] * re[k] + im[k] * im[k]).sqrt()).ln();
            s += (m - prev[k]).max(0.0);
            prev[k] = m;
        }
        out.push(s);
        at += hop;
    }
    if let Some(o) = out.first_mut() {
        *o = 0.0; // the first window rises from silence by definition
    }
    let peak = out.iter().cloned().fold(0.0, f32::max);
    if peak > 0.0 {
        out.iter_mut().for_each(|v| *v /= peak);
    }
    (out, hop as f32 / sr as f32)
}

/// Onsets, tempo and beat grid of a mono signal. `sensitivity` > 1 finds more (softer) onsets.
pub fn analyze(sr: u32, x: &[f32], min_gap: f32, sensitivity: f32) -> Beats {
    let (env, dt) = flux(sr, x);
    let n = env.len();
    // onsets: local maxima above a moving average + a floor
    let w = (0.1 / dt).round() as usize; // ±0.1 s
    let near = (0.035 / dt).round().max(1.0) as usize;
    let delta = 0.07 / sensitivity.max(0.05);
    let mut onsets: Vec<(f32, f32)> = Vec::new();
    for i in 1..n {
        let (a, b) = (i.saturating_sub(w), (i + w + 1).min(n));
        let mean = env[a..b].iter().sum::<f32>() / (b - a) as f32;
        let (la, lb) = (i.saturating_sub(near), (i + near + 1).min(n));
        let is_max = env[la..lb].iter().all(|v| *v <= env[i]);
        if is_max && env[i] > mean + delta {
            let t = i as f32 * dt;
            match onsets.last_mut() {
                Some(l) if t - l.0 < min_gap => {
                    if env[i] > l.1 {
                        *l = (t, env[i]);
                    }
                }
                _ => onsets.push((t, env[i])),
            }
        }
    }
    // tempo: autocorrelation of the onset curve over 60..200 BPM, weighted toward 120 BPM
    let mut best = (0.0f32, 0usize);
    let lag_min = (60.0 / 200.0 / dt).floor() as usize;
    let lag_max = ((60.0 / 60.0 / dt).ceil() as usize).min(n.saturating_sub(1));
    for lag in lag_min.max(1)..=lag_max {
        let mut s = 0.0;
        for i in lag..n {
            s += env[i] * env[i - lag];
        }
        s /= (n - lag) as f32;
        let bpm = 60.0 / (lag as f32 * dt);
        let wgt = (-0.5 * ((bpm / 120.0).log2() / 1.0).powi(2)).exp();
        if s * wgt > best.0 {
            best = (s * wgt, lag);
        }
    }
    let dur = x.len() as f32 / sr as f32;
    if best.1 == 0 || onsets.len() < 2 {
        return Beats { bpm: 0.0, beats: Vec::new(), onsets };
    }
    // refine the period (parabolic peak) and pick the phase whose grid lands on the most onset strength
    let period = best.1 as f32 * dt;
    let mut phase = (0.0f32, f32::MIN);
    let steps = 64;
    for k in 0..steps {
        let ph = period * k as f32 / steps as f32;
        let mut score = 0.0;
        let mut t = ph;
        while t < dur {
            let i = (t / dt).round() as usize;
            let (a, b) = (i.saturating_sub(2), (i + 3).min(n));
            if a < b {
                score += env[a..b].iter().cloned().fold(0.0, f32::max);
            }
            t += period;
        }
        if score > phase.1 {
            phase = (ph, score);
        }
    }
    // let the grid follow the onsets it sits on (least squares over onsets within a quarter period of a beat)
    let mut pairs: Vec<(f32, f32)> = Vec::new();
    for &(t, _) in &onsets {
        let k = ((t - phase.0) / period).round();
        if k >= 0.0 && (t - (phase.0 + k * period)).abs() < period * 0.25 {
            pairs.push((k, t));
        }
    }
    let (mut ph, mut per) = (phase.0, period);
    if pairs.len() >= 4 {
        let m = pairs.len() as f32;
        let (sk, st) = pairs.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
        let (mk, mt) = (sk / m, st / m);
        let (mut num, mut den) = (0.0, 0.0);
        for (k, t) in &pairs {
            num += (k - mk) * (t - mt);
            den += (k - mk) * (k - mk);
        }
        if den > 0.0 {
            per = num / den;
            ph = mt - per * mk;
        }
    }
    while ph - per >= -0.02 {
        ph -= per;
    }
    let mut beats = Vec::new();
    let mut t = ph;
    while t < dur {
        if t >= 0.0 {
            beats.push(t);
        }
        t += per;
    }
    Beats { bpm: 60.0 / per, beats, onsets }
}

fn r3(x: f32) -> f64 {
    ((x as f64) * 1000.0).round() / 1000.0
}

/// The JSON file `beats` writes (and the MCP tool returns).
pub fn report(b: &Beats, fps: Option<f32>, start: f32) -> Value {
    let mut m = Map::new();
    for (i, t) in b.beats.iter().enumerate() {
        m.insert(format!("b{}", i + 1), json!(r3(t + start)));
    }
    for (i, (t, _)) in b.onsets.iter().enumerate() {
        m.insert(format!("o{}", i + 1), json!(r3(t + start)));
    }
    let mut v = json!({
        "bpm": (b.bpm * 10.0).round() / 10.0,
        "beats": b.beats.iter().map(|t| r3(t + start)).collect::<Vec<_>>(),
        "onsets": b.onsets.iter().map(|(t, s)| json!({"t": r3(t + start), "strength": r3(*s)})).collect::<Vec<_>>(),
        "markers": m,
    });
    if let Some(fps) = fps {
        v["beat_frames"] = json!(b.beats.iter().map(|t| 1 + ((t + start) * fps).round() as i64).collect::<Vec<_>>());
    }
    v
}

pub fn run_cli(a: &[String]) -> Result<()> {
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    let audio = a.get(2).filter(|x| !x.starts_with("--")).context("beats: missing audio.wav")?;
    let out = get("--out").context("beats: missing --out <beats.json>")?;
    let num = |k: &str, d: f32| -> Result<f32> { get(k).map(|s| s.parse::<f32>().with_context(|| format!("{k} {s}"))).transpose().map(|v| v.unwrap_or(d)) };
    let min_gap = num("--min-gap", 0.1)?;
    let sens = num("--sensitivity", 1.0)?;
    let start = num("--start", 0.0)?;
    let fps = get("--fps").map(|s| s.parse::<f32>().with_context(|| format!("--fps {s}"))).transpose()?;
    ensure!(min_gap >= 0.0 && sens > 0.0, "beats: --min-gap >= 0 and --sensitivity > 0");
    let (sr, x) = crate::lipsync::read_wav_mono(Path::new(audio))?;
    let b = analyze(sr, &x, min_gap, sens);
    let rep = report(&b, fps, start);
    std::fs::write(&out, serde_json::to_string_pretty(&rep)?).with_context(|| out.clone())?;
    eprintln!("{}", json!({"ev": "done", "out": out, "bpm": rep["bpm"], "beats": b.beats.len(), "onsets": b.onsets.len(), "seconds": r3(x.len() as f32 / sr as f32)}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A click track: a short decaying noise burst every 60/bpm seconds.
    fn clicks(sr: u32, bpm: f32, secs: f32, offset: f32) -> Vec<f32> {
        let mut x = vec![0f32; (sr as f32 * secs) as usize];
        let mut seed = 1u32;
        let mut t = offset;
        while t < secs {
            let s0 = (t * sr as f32) as usize;
            for i in 0..(sr as usize / 50) {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let nz = (seed >> 9) as f32 / (1u32 << 23) as f32 * 2.0 - 1.0;
                if let Some(v) = x.get_mut(s0 + i) {
                    *v += nz * (-(i as f32) / (sr as f32 * 0.004)).exp() * 0.8;
                }
            }
            t += 60.0 / bpm;
        }
        x
    }

    #[test]
    fn finds_the_tempo_and_the_hits_of_a_click_track() {
        let sr = 44_100;
        let x = clicks(sr, 120.0, 8.0, 0.25);
        let b = analyze(sr, &x, 0.1, 1.0);
        assert!((b.bpm - 120.0).abs() < 1.5, "bpm {}", b.bpm);
        assert!(b.onsets.len() >= 15 && b.onsets.len() <= 17, "{} onsets", b.onsets.len());
        for (k, (t, _)) in b.onsets.iter().enumerate() {
            assert!((t - (0.25 + 0.5 * k as f32)).abs() < 0.03, "onset {k} at {t}");
        }
        assert!((b.beats[0] - 0.25).abs() < 0.03, "first beat {}", b.beats[0]);
        let rep = report(&b, Some(24.0), 0.0);
        assert_eq!(rep["markers"]["b1"], rep["beats"][0]);
        assert_eq!(rep["beat_frames"][0], 7); // 1 + 0.25 s × 24
    }

    #[test]
    fn silence_has_no_beats() {
        let b = analyze(22_050, &vec![0.0; 22_050 * 2], 0.1, 1.0);
        assert!(b.onsets.is_empty() && b.beats.is_empty() && b.bpm == 0.0);
    }
}
