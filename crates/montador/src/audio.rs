//! Audio of the `montar` step: decoding (symphonia), resampling, voice/SFX stems, voice chain
//! (high-pass + compressor), fixed-seed room tone, music with fades and sidechain,
//! EBU R128 loudness (ebur128) with a true-peak limiter, and AAC via AudioToolbox.

use crate::apple::*;
use anyhow::{bail, Context, Result};
use std::ffi::c_void;

pub const TAXA: u32 = 48000;

/// Planar signal: one Vec per channel.
pub type Planar = Vec<Vec<f32>>;

pub fn load(path: &str) -> Result<(u32, Planar)> {
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::DecoderOptions;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;
    let f = std::fs::File::open(path).with_context(|| format!("abrindo {path}"))?;
    let mss = MediaSourceStream::new(Box::new(f), Default::default());
    let mut hint = Hint::new();
    if let Some(e) = std::path::Path::new(path).extension().and_then(|e| e.to_str()) { hint.with_extension(e); }
    let pr = symphonia::default::get_probe().format(&hint, mss, &FormatOptions { enable_gapless: true, ..Default::default() }, &MetadataOptions::default()).with_context(|| format!("format of {path}"))?;
    let mut fmt = pr.format;
    let track = fmt.default_track().context("no audio track")?;
    let id = track.id;
    let mut dec = symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;
    let mut rate = track.codec_params.sample_rate.unwrap_or(0);
    let mut channels: Planar = Vec::new();
    loop {
        let pkt = match fmt.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        if pkt.track_id() != id { continue; }
        let buf = match dec.decode(&pkt) {
            Ok(b) => b,
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        };
        let spec = *buf.spec();
        rate = spec.rate;
        let nc = spec.channels.count();
        if channels.is_empty() { channels = vec![Vec::new(); nc]; }
        let mut sb = SampleBuffer::<f32>::new(buf.capacity() as u64, spec);
        sb.copy_planar_ref(buf);
        let s = sb.samples();
        let n = s.len() / nc;
        for c in 0..nc { channels[c].extend_from_slice(&s[c * n..(c + 1) * n]); }
    }
    if channels.is_empty() { bail!("{path}: no samples"); }
    Ok((rate, channels))
}

fn bessel_i0(x: f64) -> f64 {
    let (mut s, mut t) = (1.0, 1.0);
    for k in 1..50 {
        t *= (x / 2.0) * (x / 2.0) / (k as f64 * k as f64);
        s += t;
        if t < 1e-12 * s { break; }
    }
    s
}

fn gcd(a: u32, b: u32) -> u32 { if b == 0 { a } else { gcd(b, a % b) } }

/// Polyphase sinc resampling with a Kaiser window (β=9, 32 lobes per side, cutoff 0.97),
/// parameters close to ffmpeg's default `aresample`.
pub fn resample(x: &[f32], from_hz: u32, to_hz: u32) -> Vec<f32> {
    if from_hz == to_hz { return x.to_vec(); }
    let g = gcd(from_hz, to_hz);
    let (l, m) = ((to_hz / g) as usize, (from_hz / g) as usize); // output = input * l / m
    let cutoff = 0.97 * (to_hz.min(from_hz) as f64 / from_hz as f64);
    let half = 16usize; // taps on each side (in input samples), scaled when downsampling
    let half = ((half as f64) / (cutoff / 0.97)).ceil() as usize;
    let taps = 2 * half;
    let beta = 9.0;
    let i0b = bessel_i0(beta);
    // phase p: fractional position p/l
    let mut table = vec![0f32; l * taps];
    for p in 0..l {
        let frac = p as f64 / l as f64;
        let mut soma = 0.0;
        for t in 0..taps {
            let x = (t as f64 - (half as f64 - 1.0)) - frac;
            let sinc = if x == 0.0 { 1.0 } else { (std::f64::consts::PI * cutoff * x).sin() / (std::f64::consts::PI * cutoff * x) } * cutoff;
            let r = x / half as f64;
            let w = if r.abs() >= 1.0 { 0.0 } else { bessel_i0(beta * (1.0 - r * r).sqrt()) / i0b };
            table[p * taps + t] = (sinc * w) as f32;
            soma += sinc * w;
        }
        for t in 0..taps { table[p * taps + t] /= soma as f32; }
    }
    let n_out = (x.len() as u64 * l as u64 / m as u64) as usize;
    let mut y = Vec::with_capacity(n_out);
    for o in 0..n_out {
        let pos = o * m; // in units of 1/l
        let i = pos / l;
        let p = pos % l;
        let k = &table[p * taps..(p + 1) * taps];
        let base = i as isize - (half as isize - 1);
        let mut acc = 0f32;
        for t in 0..taps {
            let j = base + t as isize;
            if j >= 0 && (j as usize) < x.len() { acc += x[j as usize] * k[t]; }
        }
        y.push(acc);
    }
    y
}

/// Loads already at 48 kHz.
pub fn load_48k(path: &str) -> Result<Planar> {
    let (rate, c) = load(path)?;
    Ok(c.into_iter().map(|ch| resample(&ch, rate, TAXA)).collect())
}

/// Mono → stereo like swresample (center at -3 dB on both sides).
pub fn stereo(c: Planar) -> Planar {
    if c.len() == 1 {
        let m: Vec<f32> = c[0].iter().map(|s| s * std::f32::consts::FRAC_1_SQRT_2).collect();
        vec![m.clone(), m]
    } else {
        c.into_iter().take(2).collect()
    }
}

/// Adds `src` into `dst` starting at `ini` samples, with gain.
pub fn add_into(dst: &mut [f32], src: &[f32], start: usize, gain: f32) {
    if start >= dst.len() { return; }
    for (d, s) in dst[start..].iter_mut().zip(src) { *d += s * gain; }
}

/// RBJ biquad (like ffmpeg's `highpass`/`lowpass` with 2 poles and Q=0.707).
pub fn biquad(x: &mut [f32], f: f64, high_pass: bool) {
    let w0 = 2.0 * std::f64::consts::PI * f / TAXA as f64;
    let alpha = w0.sin() / (2.0 * 0.707);
    let c = w0.cos();
    let (b0, b1, b2) = if high_pass { ((1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0) } else { ((1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0) };
    let (a0, a1, a2) = (1.0 + alpha, -2.0 * c, 1.0 - alpha);
    let (b0, b1, b2, a1, a2) = (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
    let (mut x1, mut x2, mut y1, mut y2) = (0f64, 0f64, 0f64, 0f64);
    for s in x.iter_mut() {
        let xi = *s as f64;
        let y = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = xi;
        y2 = y1;
        y1 = y;
        *s = y as f32;
    }
}

#[derive(Clone, Copy)]
pub struct Comp {
    pub threshold: f64,
    pub ratio: f64,
    pub attack: f64,
    pub release: f64,
    pub makeup: f64,
}

/// Port of `compressor()` from af_sidechaincompress.c (RMS detection, mean link, knee 2.82843,
/// downward mode, mix 1). `chave` = detection signal (the signal itself in acompressor).
pub fn compress(sinal: &mut [Vec<f32>], key: &[Vec<f32>], p: Comp) {
    let knee: f64 = 2.82843;
    let thres = p.threshold.ln();
    let lin_knee_start = p.threshold / knee.sqrt();
    let lin_knee_stop = p.threshold * knee.sqrt();
    let adj_knee_start = lin_knee_start * lin_knee_start;
    let knee_start = lin_knee_start.ln();
    let knee_stop = lin_knee_stop.ln();
    let compressed_knee_stop = (knee_stop - thres) / p.ratio + thres;
    let ac = (1.0f64).min(1.0 / (p.attack * TAXA as f64 / 4000.0));
    let rc = (1.0f64).min(1.0 / (p.release * TAXA as f64 / 4000.0));
    let herm = |x: f64, x0: f64, x1: f64, p0: f64, p1: f64, m0: f64, m1: f64| {
        let wd = x1 - x0;
        let t = (x - x0) / wd;
        let (m0, m1) = (m0 * wd, m1 * wd);
        let (t2, t3) = (t * t, t * t * t);
        let ct2 = -3.0 * p0 - 2.0 * m0 + 3.0 * p1 - m1;
        let ct3 = 2.0 * p0 + m0 - 2.0 * p1 + m1;
        ct3 * t3 + ct2 * t2 + m0 * t + p0
    };
    let n = sinal[0].len();
    let nk = key.len() as f64;
    let mut lin_slope = 0f64;
    for i in 0..n {
        let mut abs: f64 = key.iter().map(|c| (c[i] as f64).abs()).sum::<f64>() / nk;
        abs *= abs;
        lin_slope += (abs - lin_slope) * if abs > lin_slope { ac } else { rc };
        let mut gain = 1.0;
        if lin_slope > 0.0 && lin_slope > adj_knee_start {
            let slope = lin_slope.ln() * 0.5;
            let mut g = (slope - thres) / p.ratio + thres;
            let delta = 1.0 / p.ratio;
            if knee > 1.0 && slope < knee_stop { g = herm(slope, knee_start, knee_stop, knee_start, compressed_knee_stop, 1.0, delta); }
            gain = (g - slope).exp();
        }
        let gm = (gain * p.makeup) as f32;
        for c in sinal.iter_mut() { c[i] *= gm; }
    }
}

/// Brown noise like `anoisesrc=color=brown` (own fixed-seed generator → deterministic).
pub fn brown_noise(n: usize, amp: f64, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let mut buf = 0f64;
    (0..n)
        .map(|_| {
            // xorshift64*
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let r = (s.wrapping_mul(0x2545F4914F6CDD1D) >> 32) as u32;
            let white = amp * (2.0 * (r as f64 / u32::MAX as f64) - 1.0);
            buf = (0.02 * white + buf) / 1.02;
            (buf * 3.5) as f32
        })
        .collect()
}

pub fn measure(l: &[f32], r: &[f32]) -> Result<(f64, f64)> {
    use ebur128::{EbuR128, Mode};
    let mut e = EbuR128::new(2, TAXA, Mode::I | Mode::TRUE_PEAK).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    e.add_frames_planar_f32(&[l, r]).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let i = e.loudness_global().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let tp = e.true_peak(0).unwrap_or(0.0).max(e.true_peak(1).unwrap_or(0.0));
    Ok((i, 20.0 * tp.log10()))
}

/// Peak limiter with lookahead (5 ms), 4× oversampled detection and an 80 ms release.
pub fn limit(c: &mut [Vec<f32>], ceiling_db: f64) {
    let ceiling = 10f64.powf(ceiling_db / 20.0) as f32;
    let n = c[0].len();
    // interpolated peak: max of the samples and 3 intermediate points (Catmull-Rom)
    let mut pico = vec![0f32; n];
    for ch in c.iter() {
        for i in 0..n {
            let p0 = ch[i.saturating_sub(1)];
            let p1 = ch[i];
            let p2 = ch[(i + 1).min(n - 1)];
            let p3 = ch[(i + 2).min(n - 1)];
            let mut m = p1.abs();
            for k in 1..4 {
                let t = k as f32 / 4.0;
                let v = 0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t);
                m = m.max(v.abs());
            }
            pico[i] = pico[i].max(m);
        }
    }
    let target: Vec<f32> = pico.iter().map(|&p| if p > ceiling { ceiling / p } else { 1.0 }).collect();
    let la = (TAXA as usize * 5) / 1000;
    // forward sliding minimum (window la) → the gain is already low when the peak arrives
    let mut g = vec![1f32; n];
    let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    for j in 0..n + la {
        if j < n {
            while let Some(&b) = queue.back() { if target[b] >= target[j] { queue.pop_back(); } else { break; } }
            queue.push_back(j);
        }
        if j >= la {
            let i = j - la;
            while let Some(&f) = queue.front() { if f < i { queue.pop_front(); } else { break; } }
            g[i] = queue.front().map(|&f| target[f]).unwrap_or(1.0);
        }
    }
    // moving average (attack ramp inside the lookahead; never above what is needed, since every
    // window of g covering i contains alvo[i]) + exponential release
    let rel = (-1.0 / (0.080 * TAXA as f64)).exp() as f32;
    let mut suave = vec![1f32; n];
    let mut soma = 0f64;
    let mut current = 1f32;
    for i in 0..n {
        soma += g[i] as f64;
        if i >= la { soma -= g[i - la] as f64; }
        let m = if i + 1 >= la { (soma / la as f64) as f32 } else { ((soma + (la - i - 1) as f64) / la as f64) as f32 };
        current = if m < current { m } else { m + (current - m) * rel };
        suave[i] = current;
    }
    for ch in c.iter_mut() { for (s, k) in ch.iter_mut().zip(&suave) { *s *= k; } }
}

pub struct Aac {
    pub packets: Vec<Vec<u8>>,
    pub priming: u32,
}

struct Source {
    data: Vec<f32>, // interleaved stereo
    pos: usize,      // in frames
    lote: Vec<f32>,
}

extern "C" fn aac_input(_c: AudioConverterRef, n: *mut u32, io: *mut AudioBufferList, _d: *mut *mut AudioStreamPacketDescription, user: *mut c_void) -> OSStatus {
    unsafe {
        let f = &mut *(user as *mut Source);
        let total = f.data.len() / 2;
        let k = ((*n) as usize).min(total - f.pos).min(4096);
        f.lote.clear();
        f.lote.extend_from_slice(&f.data[f.pos * 2..(f.pos + k) * 2]);
        f.pos += k;
        *n = k as u32;
        let b = &mut (*io).mBuffers[0];
        b.mNumberChannels = 2;
        b.mDataByteSize = (k * 8) as u32;
        b.mData = if k == 0 { std::ptr::null_mut() } else { f.lote.as_mut_ptr() as *mut c_void };
    }
    0
}

/// Stereo AAC-LC via AudioToolbox.
pub fn aac(l: &[f32], r: &[f32], bitrate: u32) -> Result<Aac> {
    let ent = AudioStreamBasicDescription {
        mSampleRate: TAXA as f64,
        mFormatID: kAudioFormatLinearPCM,
        mFormatFlags: 1 | 8, // float | packed
        mBytesPerPacket: 8,
        mFramesPerPacket: 1,
        mBytesPerFrame: 8,
        mChannelsPerFrame: 2,
        mBitsPerChannel: 32,
        mReserved: 0,
    };
    let sai = AudioStreamBasicDescription { mSampleRate: TAXA as f64, mFormatID: kAudioFormatMPEG4AAC, mFramesPerPacket: 1024, mChannelsPerFrame: 2, ..Default::default() };
    let mut data = Vec::with_capacity(l.len() * 2);
    for (a, b) in l.iter().zip(r) { data.push(*a); data.push(*b); }
    let mut source = Box::new(Source { data, pos: 0, lote: Vec::new() });
    let mut packets = Vec::new();
    unsafe {
        let mut conv: AudioConverterRef = std::ptr::null_mut();
        ok(AudioConverterNew(&ent, &sai, &mut conv), "AudioConverterNew")?;
        let br = bitrate;
        ok(AudioConverterSetProperty(conv, kAudioConverterEncodeBitRate, 4, &br as *const u32 as *const c_void), "bitrate AAC")?;
        let q: u32 = 0x7F;
        let _ = AudioConverterSetProperty(conv, kAudioConverterCodecQuality, 4, &q as *const u32 as *const c_void);
        let mut prime = AudioConverterPrimeInfo::default();
        let mut sz = std::mem::size_of::<AudioConverterPrimeInfo>() as u32;
        let _ = AudioConverterGetProperty(conv, kAudioConverterPrimeInfo, &mut sz, &mut prime as *mut _ as *mut c_void);
        let mut buf = vec![0u8; 8192];
        loop {
            let mut abl = AudioBufferList { mNumberBuffers: 1, mBuffers: [AudioBuffer { mNumberChannels: 2, mDataByteSize: buf.len() as u32, mData: buf.as_mut_ptr() as *mut c_void }] };
            let mut npk: u32 = 1;
            let mut desc = AudioStreamPacketDescription::default();
            let st = AudioConverterFillComplexBuffer(conv, aac_input, &mut *source as *mut Source as *mut c_void, &mut npk, &mut abl, &mut desc);
            if st != 0 { AudioConverterDispose(conv); bail!("AudioConverterFillComplexBuffer: {st}"); }
            if npk == 0 { break; }
            let off = desc.mStartOffset as usize;
            let len = if desc.mDataByteSize > 0 { desc.mDataByteSize as usize } else { abl.mBuffers[0].mDataByteSize as usize };
            packets.push(buf[off..off + len].to_vec());
        }
        AudioConverterDispose(conv);
        Ok(Aac { packets, priming: if prime.leadingFrames > 0 { prime.leadingFrames } else { 2112 } })
    }
}

/// 16-bit PCM mono 48 kHz WAV (saturates at ±1, like ffmpeg's `-c:a pcm_s16le`).
pub fn write_wav16_mono(path: &str, x: &[f32]) -> Result<()> {
    let n = x.len() as u32;
    let mut b = Vec::with_capacity(44 + x.len() * 2);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + n * 2).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&TAXA.to_le_bytes());
    b.extend_from_slice(&(TAXA * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(n * 2).to_le_bytes());
    for s in x { b.extend_from_slice(&((s * 32768.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes()); }
    std::fs::write(path, b).with_context(|| format!("writing {path}"))
}
