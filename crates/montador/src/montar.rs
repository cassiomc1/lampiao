use crate::audio::{self, Comp, TAXA};
use crate::quadro::{Camada, Processador, Quadro};
use crate::{mux, vt, Plano, Relatorio};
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

fn montar_audio(p: &Plano) -> Result<AudioPronto> {
    let a = &p.audio;
    let n = (p.dur * TAXA as f64).round() as usize;
    let amostra = |t: f64| (t * TAXA as f64).round() as usize;

    // voz (stem mono)
    let mut voz = vec![0f32; n];
    for f in &a.voz {
        let c = audio::carregar_48k(&f.src)?;
        let mono: Vec<f32> = if c.len() == 1 { c[0].clone() } else { c[0].iter().zip(&c[1]).map(|(l, r)| 0.5 * (l + r)).collect() };
        audio::somar(&mut voz, &mono, amostra(f.ini), 1.0);
    }
    let dbg = std::env::var("MONTAR_STEMS_DEBUG").ok();
    let grava = |nome: &str, cs: &[&[f32]]| -> Result<()> {
        if let Some(d) = &dbg {
            let mut b = Vec::new();
            for i in 0..cs[0].len() { for c in cs { b.extend_from_slice(&c[i].to_le_bytes()); } }
            std::fs::write(format!("{d}/{nome}.f32"), b)?;
        }
        Ok(())
    };
    grava("voz", &[&voz])?;
    if let Some(vs) = &a.voz_stem { audio::gravar_wav16_mono(vs, &voz)?; }
    if let Some(vp) = &a.voz_proc {
        if let Some(hp) = vp.highpass { audio::biquad(&mut voz, hp, true); }
        if let Some(c) = &vp.comp {
            let mut v = vec![voz];
            let chave = v.clone();
            audio::comprimir(&mut v, &chave, comp(c));
            voz = v.pop().unwrap();
        }
    }
    grava("vozp", &[&voz])?;
    let voz_st = audio::estereo(vec![voz]);

    // SFX (stem estéreo)
    let mut sfx = vec![vec![0f32; n], vec![0f32; n]];
    let mut cache: HashMap<&str, audio::Planar> = HashMap::new();
    for e in &a.sfx {
        if !cache.contains_key(e.src.as_str()) { cache.insert(&e.src, audio::estereo(audio::carregar_48k(&e.src)?)); }
        let c = &cache[e.src.as_str()];
        for k in 0..2 { audio::somar(&mut sfx[k], &c[k], amostra(e.ini), e.vol); }
    }

    grava("sfx", &[&sfx[0], &sfx[1]])?;
    // mix = voz + room-tone + sfx + música (com sidechain pela voz)
    let mut mix = vec![voz_st[0].clone(), voz_st[1].clone()];
    for k in 0..2 { for (m, s) in mix[k].iter_mut().zip(&sfx[k]) { *m += s; } }
    if let Some(rt) = &a.room_tone {
        let mut ru = audio::ruido_marrom(n, rt.amp, rt.semente);
        if let Some(lp) = rt.lowpass { audio::biquad(&mut ru, lp, false); }
        let st = audio::estereo(vec![ru]);
        for k in 0..2 { audio::somar(&mut mix[k], &st[k], 0, rt.vol); }
    }
    if let Some(m) = &a.musica {
        let c = audio::estereo(audio::carregar_48k(&m.src)?);
        // como `atrim=0:(dur-ini),afade...,adelay=ini`: a música (e seus fades) ocupa [ini, dur)
        let ini = amostra(m.ini).min(n);
        let nm = n - ini;
        let mut mu = vec![vec![0f32; n], vec![0f32; n]];
        for k in 0..2 {
            let src = &c[k];
            if src.is_empty() { continue; }
            for j in 0..nm {
                mu[k][ini + j] = if j < src.len() { src[j] } else if m.r#loop { src[j % src.len()] } else { 0.0 };
            }
        }
        let fi = (m.fade_in * TAXA as f64) as usize;
        let fo = (m.fade_out * TAXA as f64) as usize;
        for j in 0..nm {
            let mut g = m.vol;
            if fi > 0 && j < fi { g *= j as f32 / fi as f32; }
            if fo > 0 && j + fo >= nm { g *= ((nm - j) as f32 / fo as f32).clamp(0.0, 1.0); }
            mu[0][ini + j] *= g;
            mu[1][ini + j] *= g;
        }
        grava("mus_pre", &[&mu[0], &mu[1]])?;
        if let Some(sc) = &m.sidechain { audio::comprimir(&mut mu, &voz_st, comp(sc)); }
        grava("mus", &[&mu[0], &mu[1]])?;
        for k in 0..2 { for (x, s) in mix[k].iter_mut().zip(&mu[k]) { *x += s; } }
    }

    // faixas extras (vinheta etc.), somadas como entradas a mais do amix final
    for e in &a.extras {
        let c = audio::estereo(audio::carregar_48k(&e.src)?);
        for k in 0..2 { audio::somar(&mut mix[k], &c[k], amostra(e.ini), e.vol); }
    }
    if a.mix_mono {
        // como o amix do ffmpeg com a voz mono na 1ª entrada: tudo é somado em mono (estéreo → mono
        // a -3 dB por canal) e duplicado nos dois lados
        let r = std::f32::consts::FRAC_1_SQRT_2;
        let m: Vec<f32> = mix[0].iter().zip(&mix[1]).map(|(l, rr)| (l + rr) * r * r).collect();
        mix = vec![m.clone(), m];
    }
    grava("mix", &[&mix[0], &mix[1]])?;
    // loudness: ganho estático até o alvo + limitador de true peak com folga para o AAC
    let teto = a.tp - 0.7;
    let (i0, _) = audio::medir(&mix[0], &mix[1])?;
    let mut g = 10f64.powf((a.lufs - i0) / 20.0);
    let mut out = mix.clone();
    for _ in 0..4 {
        out = mix.iter().map(|c| c.iter().map(|s| (*s as f64 * g) as f32).collect()).collect();
        audio::limitar(&mut out, teto);
        let (i, _) = audio::medir(&out[0], &out[1])?;
        if (i - a.lufs).abs() < 0.03 { break; }
        g *= 10f64.powf((a.lufs - i) / 20.0);
    }
    let (lufs, tp) = audio::medir(&out[0], &out[1])?;
    let r = out.pop().unwrap();
    let l = out.pop().unwrap();
    Ok(AudioPronto { l, r, lufs, tp })
}

pub fn montar(p: &Plano, saida: &str, threads: usize) -> Result<Relatorio> {
    let t0 = Instant::now();
    let mut rel = Relatorio::default();
    let fps = p.fps as f64;
    let total_seg: usize = p.video.segmentos.iter().map(|s| s.quadros).sum();
    let total = total_seg.min((p.dur * fps - 1e-6).ceil() as usize);

    // áudio em paralelo ao vídeo
    let pa = p.clone();
    let h_audio = std::thread::spawn(move || {
        let t = Instant::now();
        let r = montar_audio(&pa);
        (r, t.elapsed().as_millis())
    });

    // camada de legendas: PNGs únicos → YUVA recortado; quadro n → último item com início ≤ n
    let mut unicos: Vec<String> = Vec::new();
    for c in &p.video.camada { if !unicos.contains(&c.png) { unicos.push(c.png.clone()); } }
    let lim = p.video.camada_faixa_limitada;
    let (w, h) = (p.w, p.h);
    let mut camadas: HashMap<String, Option<Arc<Camada>>> = HashMap::new();
    std::thread::scope(|s| -> Result<()> {
        let partes: Vec<_> = unicos
            .chunks(unicos.len().div_ceil(threads.max(1)).max(1))
            .map(|ch| {
                s.spawn(move || -> Result<Vec<(String, Option<Arc<Camada>>)>> {
                    ch.iter()
                        .map(|pth| {
                            let img = image::open(pth).with_context(|| format!("abrindo {pth}"))?.to_rgba8();
                            anyhow::ensure!(img.width() as usize == w && img.height() as usize == h, "{pth}: camada {}x{} ≠ {w}x{h}", img.width(), img.height());
                            Ok((pth.clone(), Camada::de_rgba(img.as_raw(), w, h, lim).map(Arc::new)))
                        })
                        .collect()
                })
            })
            .collect();
        for pt in partes { for (k, v) in pt.join().unwrap()? { camadas.insert(k, v); } }
        Ok(())
    })?;
    let mut por_quadro: Vec<Option<Arc<Camada>>> = vec![None; total];
    let mut t = 0f64;
    for c in &p.video.camada {
        // o concat do ffmpeg põe as PNGs na base de tempo do image2 (1/25 s) e o fps=N arredonda
        // para o quadro mais próximo; `camada_grade` reproduz isso (0 = sem grade)
        let tq = if p.video.camada_grade > 0.0 { (t * p.video.camada_grade).round() / p.video.camada_grade } else { t };
        let ini = (tq * fps).round() as usize;
        for q in por_quadro.iter_mut().skip(ini) { *q = camadas[&c.png].clone(); }
        t += c.dur;
    }
    let ms_camada = t0.elapsed().as_millis();

    // decodificação (VideoToolbox) → filtros (threads) → codificação (VideoToolbox)
    let (tx_dec, rx_dec) = mpsc::sync_channel::<(usize, Quadro)>(4);
    let segs = p.video.segmentos.clone();
    let h_dec = std::thread::spawn(move || -> Result<(u128, u128)> {
        let t = Instant::now();
        let mut bloqueado = 0u128;
        let mut n = 0usize;
        for s in &segs {
            vt::decodificar(&s.src, s.quadros, |q| {
                if n < total {
                    let tb = Instant::now();
                    tx_dec.send((n, q)).map_err(|_| anyhow::anyhow!("filtros encerraram"))?;
                    bloqueado += tb.elapsed().as_micros();
                }
                n += 1;
                Ok(())
            })?;
        }
        Ok((t.elapsed().as_micros() - bloqueado, bloqueado))
    });
    let rx_dec = Arc::new(Mutex::new(rx_dec));
    let (tx_res, rx_res) = mpsc::sync_channel::<(usize, Quadro)>(4);
    let por_quadro = Arc::new(por_quadro);
    let mut h_filtros = Vec::new();
    for _ in 0..threads.max(1) {
        let rx = rx_dec.clone();
        let tx = tx_res.clone();
        let pq = por_quadro.clone();
        let (nit, w, h) = (p.video.nitidez, p.w, p.h);
        h_filtros.push(std::thread::spawn(move || -> u128 {
            let mut procs: HashMap<(usize, usize), Processador> = HashMap::new();
            let mut us = 0u128;
            loop {
                let item = rx.lock().unwrap().recv();
                let Ok((n, q)) = item else { break };
                let t = Instant::now();
                let pr = procs.entry((q.w, q.h)).or_insert_with(|| Processador::novo(q.w, q.h, w, h, nit));
                let mut o = pr.processar(&q);
                if let Some(c) = &pq[n] { c.sobrepor(&mut o); }
                us += t.elapsed().as_micros();
                if tx.send((n, o)).is_err() { break; }
            }
            us
        }));
    }
    drop(tx_res);
    let mut enc = vt::Codificador::novo(p.w, p.h, p.fps as i32, p.video.bitrate, p.video.qualidade)?;
    let mut pendentes: BTreeMap<usize, Quadro> = BTreeMap::new();
    let mut prox = 0usize;
    let mut ms_envio = 0u128;
    for (n, q) in rx_res.iter() {
        pendentes.insert(n, q);
        while let Some(q) = pendentes.remove(&prox) {
            let t = Instant::now();
            enc.enviar(&q)?;
            ms_envio += t.elapsed().as_micros();
            prox += 1;
        }
    }
    let us_filtros: u128 = h_filtros.into_iter().map(|h| h.join().unwrap()).sum();
    let (us_dec, _bloq) = h_dec.join().unwrap()?;
    anyhow::ensure!(prox == total, "vídeo: {prox} de {total} quadros");
    let te = Instant::now();
    let h264 = enc.terminar()?;
    rel.ms_codif_espera = te.elapsed().as_millis() + ms_envio / 1000;
    rel.ms_video = t0.elapsed().as_millis();
    rel.ms_decod = us_dec / 1000;
    rel.ms_filtros = us_filtros / 1000 + ms_camada;
    rel.quadros = total;

    let (ra, ms_audio) = h_audio.join().unwrap();
    let ap = ra?;
    rel.ms_audio = ms_audio;
    rel.lufs_pre_aac = ap.lufs;
    rel.tp_pre_aac = ap.tp;
    rel.dur_audio = ap.l.len() as f64 / TAXA as f64;
    if let Ok(dbg) = std::env::var("MONTAR_PCM_DEBUG") {
        // depuração: PCM f32 intercalado antes do AAC
        let mut b = Vec::with_capacity(ap.l.len() * 8);
        for (l, r) in ap.l.iter().zip(&ap.r) { b.extend_from_slice(&l.to_le_bytes()); b.extend_from_slice(&r.to_le_bytes()); }
        std::fs::write(dbg, b)?;
    }
    let ta = Instant::now();
    let aac = audio::aac(&ap.l, &ap.r, p.audio.bitrate)?;
    rel.ms_aac = ta.elapsed().as_millis();

    let tm = Instant::now();
    let tv = mux::TrilhaVideo {
        w: p.w as u32,
        h: p.h as u32,
        fps: p.fps,
        sps: &h264.sps,
        pps: &h264.pps,
        amostras: h264.amostras.iter().map(|a| (a.dados.as_slice(), a.chave)).collect(),
        faixa_cheia: true,
    };
    let ta = mux::TrilhaAudio {
        taxa: TAXA,
        canais: 2,
        asc: mux::asc_aac_lc(TAXA, 2),
        pacotes: aac.pacotes.iter().map(|p| p.as_slice()).collect(),
        priming: aac.priming,
        amostras_validas: ap.l.len() as u64,
        bitrate: p.audio.bitrate,
    };
    if let Some(d) = std::path::Path::new(saida).parent() { if !d.as_os_str().is_empty() { std::fs::create_dir_all(d)?; } }
    mux::escrever(saida, &tv, &ta)?;
    rel.ms_mux = tm.elapsed().as_millis();
    rel.ms_total = t0.elapsed().as_millis();
    Ok(rel)
}
