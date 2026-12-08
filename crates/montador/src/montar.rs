use crate::audio::{self, Comp, TAXA};
use crate::frame::{Layer, Processor, Frame};
use crate::{mux, vt, Plan, Report};
use anyhow::{Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

fn comp(c: &crate::CompJson) -> Comp {
    Comp { threshold: c.threshold, ratio: c.ratio, attack: c.attack, release: c.release, makeup: c.makeup }
}

struct AudioPronto {
    l: Vec<f32>,
    r: Vec<f32>,
    lufs: f64,
    tp: f64,
}

fn assemble_audio(p: &Plan) -> Result<AudioPronto> {
    let a = &p.audio;
    let n = (p.dur * TAXA as f64).round() as usize;
    let sample = |t: f64| (t * TAXA as f64).round() as usize;

    // voz (stem mono)
    let mut voice = vec![0f32; n];
    for f in &a.voice {
        let c = audio::load_48k(&f.src)?;
        let mono: Vec<f32> = if c.len() == 1 { c[0].clone() } else { c[0].iter().zip(&c[1]).map(|(l, r)| 0.5 * (l + r)).collect() };
        audio::add_into(&mut voice, &mono, sample(f.start), 1.0);
    }
    let dbg = std::env::var("MONTAR_STEMS_DEBUG").ok();
    let dump = |name: &str, cs: &[&[f32]]| -> Result<()> {
        if let Some(d) = &dbg {
            let mut b = Vec::new();
            for i in 0..cs[0].len() { for c in cs { b.extend_from_slice(&c[i].to_le_bytes()); } }
            std::fs::write(format!("{d}/{name}.f32"), b)?;
        }
        Ok(())
    };
    dump("voz", &[&voice])?;
    if let Some(vs) = &a.voice_stem { audio::write_wav16_mono(vs, &voice)?; }
    if let Some(vp) = &a.voice_proc {
        if let Some(hp) = vp.highpass { audio::biquad(&mut voice, hp, true); }
        if let Some(c) = &vp.comp {
            let mut v = vec![voice];
            let key = v.clone();
            audio::compress(&mut v, &key, comp(c));
            voice = v.pop().unwrap();
        }
    }
    dump("vozp", &[&voice])?;
    let voice_st = audio::stereo(vec![voice]);

    // SFX (stereo stem)
    let mut sfx = vec![vec![0f32; n], vec![0f32; n]];
    let mut cache: HashMap<&str, audio::Planar> = HashMap::new();
    for e in &a.sfx {
        if !cache.contains_key(e.src.as_str()) { cache.insert(&e.src, audio::stereo(audio::load_48k(&e.src)?)); }
        let c = &cache[e.src.as_str()];
        for k in 0..2 { audio::add_into(&mut sfx[k], &c[k], sample(e.start), e.vol); }
    }

    dump("sfx", &[&sfx[0], &sfx[1]])?;
    // mix = voice + room tone + sfx + music (sidechained by the voice)
    let mut mix = vec![voice_st[0].clone(), voice_st[1].clone()];
    for k in 0..2 { for (m, s) in mix[k].iter_mut().zip(&sfx[k]) { *m += s; } }
    if let Some(rt) = &a.room_tone {
        let mut ru = audio::brown_noise(n, rt.amp, rt.seed);
        if let Some(lp) = rt.lowpass { audio::biquad(&mut ru, lp, false); }
        let st = audio::stereo(vec![ru]);
        for k in 0..2 { audio::add_into(&mut mix[k], &st[k], 0, rt.vol); }
    }
    if let Some(m) = &a.music {
        let c = audio::stereo(audio::load_48k(&m.src)?);
        // like `atrim=0:(dur-ini),afade...,adelay=ini`: the music (and its fades) spans [ini, dur)
        let start = sample(m.start).min(n);
        let nm = n - start;
        let mut mu = vec![vec![0f32; n], vec![0f32; n]];
        for k in 0..2 {
            let src = &c[k];
            if src.is_empty() { continue; }
            for j in 0..nm {
                mu[k][start + j] = if j < src.len() { src[j] } else if m.r#loop { src[j % src.len()] } else { 0.0 };
            }
        }
        let fi = (m.fade_in * TAXA as f64) as usize;
        let fo = (m.fade_out * TAXA as f64) as usize;
        for j in 0..nm {
            let mut g = m.vol;
            if fi > 0 && j < fi { g *= j as f32 / fi as f32; }
            if fo > 0 && j + fo >= nm { g *= ((nm - j) as f32 / fo as f32).clamp(0.0, 1.0); }
            mu[0][start + j] *= g;
            mu[1][start + j] *= g;
        }
        dump("mus_pre", &[&mu[0], &mu[1]])?;
        if let Some(sc) = &m.sidechain { audio::compress(&mut mu, &voice_st, comp(sc)); }
        dump("mus", &[&mu[0], &mu[1]])?;
        for k in 0..2 { for (x, s) in mix[k].iter_mut().zip(&mu[k]) { *x += s; } }
    }

    // extra tracks (sting etc.), added as more inputs of the final amix
    for e in &a.extras {
        let c = audio::stereo(audio::load_48k(&e.src)?);
        for k in 0..2 { audio::add_into(&mut mix[k], &c[k], sample(e.start), e.vol); }
    }
    if a.mix_mono {
        // like ffmpeg's amix with the mono voice as the 1st input: everything is summed in mono (stereo → mono
        // at -3 dB per channel) and duplicated on both sides
        let r = std::f32::consts::FRAC_1_SQRT_2;
        let m: Vec<f32> = mix[0].iter().zip(&mix[1]).map(|(l, rr)| (l + rr) * r * r).collect();
        mix = vec![m.clone(), m];
    }
    dump("mix", &[&mix[0], &mix[1]])?;
    // loudness: static gain up to the target + true-peak limiter with headroom for AAC
    let ceiling = a.tp - 0.7;
    let (i0, _) = audio::measure(&mix[0], &mix[1])?;
    let mut g = 10f64.powf((a.lufs - i0) / 20.0);
    let mut out = mix.clone();
    for _ in 0..4 {
        out = mix.iter().map(|c| c.iter().map(|s| (*s as f64 * g) as f32).collect()).collect();
        audio::limit(&mut out, ceiling);
        let (i, _) = audio::measure(&out[0], &out[1])?;
        if (i - a.lufs).abs() < 0.03 { break; }
        g *= 10f64.powf((a.lufs - i) / 20.0);
    }
    let (lufs, tp) = audio::measure(&out[0], &out[1])?;
    let r = out.pop().unwrap();
    let l = out.pop().unwrap();
    Ok(AudioPronto { l, r, lufs, tp })
}

pub fn montar(p: &Plan, output: &str, threads: usize) -> Result<Report> {
    let t0 = Instant::now();
    let mut rel = Report::default();
    let fps = p.fps as f64;
    let total_seg: usize = p.video.segments.iter().map(|s| s.frames).sum();
    let total = total_seg.min((p.dur * fps - 1e-6).ceil() as usize);

    // audio in parallel with the video
    let pa = p.clone();
    let h_audio = std::thread::spawn(move || {
        let t = Instant::now();
        let r = assemble_audio(&pa);
        (r, t.elapsed().as_millis())
    });

    // subtitle layer: unique PNGs → cropped YUVA; frame n → last item with start ≤ n
    let mut unique: Vec<String> = Vec::new();
    for c in &p.video.layer { if !unique.contains(&c.png) { unique.push(c.png.clone()); } }
    let lim = p.video.layer_limited_range;
    let (w, h) = (p.w, p.h);
    let mut layers: HashMap<String, Option<Arc<Layer>>> = HashMap::new();
    std::thread::scope(|s| -> Result<()> {
        let parts: Vec<_> = unique
            .chunks(unique.len().div_ceil(threads.max(1)).max(1))
            .map(|ch| {
                s.spawn(move || -> Result<Vec<(String, Option<Arc<Layer>>)>> {
                    ch.iter()
                        .map(|pth| {
                            let img = image::open(pth).with_context(|| format!("abrindo {pth}"))?.to_rgba8();
                            anyhow::ensure!(img.width() as usize == w && img.height() as usize == h, "{pth}: layer {}x{} ≠ {w}x{h}", img.width(), img.height());
                            Ok((pth.clone(), Layer::from_rgba(img.as_raw(), w, h, lim).map(Arc::new)))
                        })
                        .collect()
                })
            })
            .collect();
        for pt in parts { for (k, v) in pt.join().unwrap()? { layers.insert(k, v); } }
        Ok(())
    })?;
    let mut per_frame: Vec<Option<Arc<Layer>>> = vec![None; total];
    let mut t = 0f64;
    for c in &p.video.layer {
        // ffmpeg's concat puts the PNGs on image2's time base (1/25 s) and fps=N rounds
        // to the nearest frame; `camada_grade` reproduces that (0 = no grid)
        let tq = if p.video.layer_grid > 0.0 { (t * p.video.layer_grid).round() / p.video.layer_grid } else { t };
        let start = (tq * fps).round() as usize;
        for q in per_frame.iter_mut().skip(start) { *q = layers[&c.png].clone(); }
        t += c.dur;
    }
    let ms_layer = t0.elapsed().as_millis();

    // decode (VideoToolbox) → filters (threads) → encode (VideoToolbox)
    let (tx_dec, rx_dec) = mpsc::sync_channel::<(usize, Frame)>(4);
    let segs = p.video.segments.clone();
    let h_dec = std::thread::spawn(move || -> Result<(u128, u128)> {
        let t = Instant::now();
        let mut blocked = 0u128;
        let mut n = 0usize;
        for s in &segs {
            vt::decode(&s.src, s.frames, |q| {
                if n < total {
                    let tb = Instant::now();
                    tx_dec.send((n, q)).map_err(|_| anyhow::anyhow!("the filters stopped"))?;
                    blocked += tb.elapsed().as_micros();
                }
                n += 1;
                Ok(())
            })?;
        }
        Ok((t.elapsed().as_micros() - blocked, blocked))
    });
    let rx_dec = Arc::new(Mutex::new(rx_dec));
    let (tx_res, rx_res) = mpsc::sync_channel::<(usize, Frame)>(4);
    let per_frame = Arc::new(per_frame);
    let mut h_filters = Vec::new();
    for _ in 0..threads.max(1) {
        let rx = rx_dec.clone();
        let tx = tx_res.clone();
        let pq = per_frame.clone();
        let (nit, w, h) = (p.video.sharpness, p.w, p.h);
        h_filters.push(std::thread::spawn(move || -> u128 {
            let mut procs: HashMap<(usize, usize), Processor> = HashMap::new();
            let mut us = 0u128;
            loop {
                let item = rx.lock().unwrap().recv();
                let Ok((n, q)) = item else { break };
                let t = Instant::now();
                let pr = procs.entry((q.w, q.h)).or_insert_with(|| Processor::new(q.w, q.h, w, h, nit));
                let mut o = pr.process(&q);
                if let Some(c) = &pq[n] { c.overlay(&mut o); }
                us += t.elapsed().as_micros();
                if tx.send((n, o)).is_err() { break; }
            }
            us
        }));
    }
    drop(tx_res);
    let mut enc = vt::Encoder::new(p.w, p.h, p.fps as i32, p.video.bitrate, p.video.quality)?;
    let mut pending: BTreeMap<usize, Frame> = BTreeMap::new();
    let mut next = 0usize;
    let mut ms_send = 0u128;
    for (n, q) in rx_res.iter() {
        pending.insert(n, q);
        while let Some(q) = pending.remove(&next) {
            let t = Instant::now();
            enc.send(&q)?;
            ms_send += t.elapsed().as_micros();
            next += 1;
        }
    }
    let us_filters: u128 = h_filters.into_iter().map(|h| h.join().unwrap()).sum();
    let (us_dec, _bloq) = h_dec.join().unwrap()?;
    anyhow::ensure!(next == total, "video: {next} of {total} frames");
    let te = Instant::now();
    let h264 = enc.finish()?;
    rel.ms_encode_wait = te.elapsed().as_millis() + ms_send / 1000;
    rel.ms_video = t0.elapsed().as_millis();
    rel.ms_decode = us_dec / 1000;
    rel.ms_filters = us_filters / 1000 + ms_layer;
    rel.frames = total;

    let (ra, ms_audio) = h_audio.join().unwrap();
    let ap = ra?;
    rel.ms_audio = ms_audio;
    rel.lufs_pre_aac = ap.lufs;
    rel.tp_pre_aac = ap.tp;
    rel.dur_audio = ap.l.len() as f64 / TAXA as f64;
    if let Ok(dbg) = std::env::var("MONTAR_PCM_DEBUG") {
        // debugging: interleaved f32 PCM before AAC
        let mut b = Vec::with_capacity(ap.l.len() * 8);
        for (l, r) in ap.l.iter().zip(&ap.r) { b.extend_from_slice(&l.to_le_bytes()); b.extend_from_slice(&r.to_le_bytes()); }
        std::fs::write(dbg, b)?;
    }
    let ta = Instant::now();
    let aac = audio::aac(&ap.l, &ap.r, p.audio.bitrate)?;
    rel.ms_aac = ta.elapsed().as_millis();

    let tm = Instant::now();
    let tv = mux::VideoTrack {
        w: p.w as u32,
        h: p.h as u32,
        fps: p.fps,
        sps: &h264.sps,
        pps: &h264.pps,
        samples: h264.samples.iter().map(|a| (a.data.as_slice(), a.key)).collect(),
        full_range: true,
    };
    let ta = mux::AudioTrack {
        rate: TAXA,
        channels: 2,
        asc: mux::asc_aac_lc(TAXA, 2),
        packets: aac.packets.iter().map(|p| p.as_slice()).collect(),
        priming: aac.priming,
        valid_samples: ap.l.len() as u64,
        bitrate: p.audio.bitrate,
    };
    if let Some(d) = std::path::Path::new(output).parent() { if !d.as_os_str().is_empty() { std::fs::create_dir_all(d)?; } }
    mux::write(output, &tv, &ta)?;
    rel.ms_mux = tm.elapsed().as_millis();
    rel.ms_total = t0.elapsed().as_millis();
    Ok(rel)
}
