//! Leitor MP4 mínimo: primeira trilha de vídeo H.264 (avcC + tabela de amostras).

use anyhow::{bail, Context, Result};

pub struct Amostra {
    pub off: usize,
    pub len: usize,
    pub dts: i64,
    pub pts: i64,
    pub chave: bool,
}

pub struct VideoMp4 {
    pub dados: Vec<u8>,
    pub timescale: u32,
    pub largura: u32,
    pub altura: u32,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
    pub nal_len: usize,
    pub amostras: Vec<Amostra>,
}

fn be32(b: &[u8], o: usize) -> u32 { u32::from_be_bytes(b[o..o + 4].try_into().unwrap()) }
fn be16(b: &[u8], o: usize) -> u16 { u16::from_be_bytes(b[o..o + 2].try_into().unwrap()) }
fn be64(b: &[u8], o: usize) -> u64 { u64::from_be_bytes(b[o..o + 8].try_into().unwrap()) }

/// Itera caixas filhas em `b[ini..fim]`: (tipo, início do conteúdo, fim).
fn caixas(b: &[u8], ini: usize, fim: usize) -> Vec<([u8; 4], usize, usize)> {
    let mut v = Vec::new();
    let mut o = ini;
    while o + 8 <= fim {
        let mut tam = be32(b, o) as usize;
        let tipo: [u8; 4] = b[o + 4..o + 8].try_into().unwrap();
        let mut cab = 8;
        if tam == 1 { tam = be64(b, o + 8) as usize; cab = 16; }
        if tam == 0 { tam = fim - o; }
        if tam < cab || o + tam > fim { break; }
        v.push((tipo, o + cab, o + tam));
        o += tam;
    }
    v
}

fn filho(b: &[u8], ini: usize, fim: usize, t: &[u8; 4]) -> Option<(usize, usize)> {
    caixas(b, ini, fim).into_iter().find(|c| &c.0 == t).map(|c| (c.1, c.2))
}

fn caminho(b: &[u8], mut ini: usize, mut fim: usize, ts: &[&[u8; 4]]) -> Option<(usize, usize)> {
    for t in ts {
        let (a, z) = filho(b, ini, fim, t)?;
        ini = a;
        fim = z;
    }
    Some((ini, fim))
}

impl VideoMp4 {
    pub fn abrir(path: &str) -> Result<Self> {
        let dados = std::fs::read(path).with_context(|| format!("lendo {path}"))?;
        let b = &dados[..];
        let (mi, mf) = filho(b, 0, b.len(), b"moov").context("sem moov")?;
        for (t, ti, tf) in caixas(b, mi, mf) {
            if &t != b"trak" { continue; }
            let (hi, _) = caminho(b, ti, tf, &[b"mdia", b"hdlr"]).context("sem hdlr")?;
            if &b[hi + 8..hi + 12] != b"vide" { continue; }
            let (di, _) = caminho(b, ti, tf, &[b"mdia", b"mdhd"]).context("sem mdhd")?;
            let timescale = if b[di] == 1 { be32(b, di + 20) } else { be32(b, di + 12) };
            let (si, sf) = caminho(b, ti, tf, &[b"mdia", b"minf", b"stbl"]).context("sem stbl")?;
            let (sdi, sdf) = filho(b, si, sf, b"stsd").context("sem stsd")?;
            // stsd: versão/flags(4) + contagem(4) + primeira entrada
            let e = sdi + 8;
            let etipo = &b[e + 4..e + 8];
            if etipo != b"avc1" && etipo != b"avc3" { bail!("{path}: codec {:?} não suportado (só H.264)", String::from_utf8_lossy(etipo)); }
            let etam = be32(b, e) as usize;
            let largura = be16(b, e + 8 + 24) as u32;
            let altura = be16(b, e + 8 + 26) as u32;
            let (ai, _) = filho(b, e + 8 + 78, (e + etam).min(sdf), b"avcC").context("sem avcC")?;
            let nal_len = (b[ai + 4] & 3) as usize + 1;
            let nsps = (b[ai + 5] & 0x1f) as usize;
            let mut o = ai + 6;
            let mut sps = Vec::new();
            for _ in 0..nsps { let l = be16(b, o) as usize; sps.push(b[o + 2..o + 2 + l].to_vec()); o += 2 + l; }
            let npps = b[o] as usize;
            o += 1;
            let mut pps = Vec::new();
            for _ in 0..npps { let l = be16(b, o) as usize; pps.push(b[o + 2..o + 2 + l].to_vec()); o += 2 + l; }

            // tamanhos
            let (zi, _) = filho(b, si, sf, b"stsz").context("sem stsz")?;
            let tam_fixo = be32(b, zi + 4) as usize;
            let n = be32(b, zi + 8) as usize;
            let tams: Vec<usize> = (0..n).map(|k| if tam_fixo != 0 { tam_fixo } else { be32(b, zi + 12 + 4 * k) as usize }).collect();
            // offsets de chunk
            let chunks: Vec<usize> = if let Some((ci, _)) = filho(b, si, sf, b"stco") {
                (0..be32(b, ci + 4) as usize).map(|k| be32(b, ci + 8 + 4 * k) as usize).collect()
            } else {
                let (ci, _) = filho(b, si, sf, b"co64").context("sem stco/co64")?;
                (0..be32(b, ci + 4) as usize).map(|k| be64(b, ci + 8 + 8 * k) as usize).collect()
            };
            // stsc → offset de cada amostra
            let (ci, _) = filho(b, si, sf, b"stsc").context("sem stsc")?;
            let nst = be32(b, ci + 4) as usize;
            let stsc: Vec<(usize, usize)> = (0..nst).map(|k| (be32(b, ci + 8 + 12 * k) as usize, be32(b, ci + 12 + 12 * k) as usize)).collect();
            let mut offs = Vec::with_capacity(n);
            let mut s = 0;
            for (c, &co) in chunks.iter().enumerate() {
                let cn = c + 1;
                let por = stsc.iter().rev().find(|e| e.0 <= cn).map(|e| e.1).unwrap_or(0);
                let mut o = co;
                for _ in 0..por {
                    if s >= n { break; }
                    offs.push(o);
                    o += tams[s];
                    s += 1;
                }
            }
            if offs.len() != n { bail!("{path}: stsc inconsistente ({} de {n})", offs.len()); }
            // stts
            let (ti2, _) = filho(b, si, sf, b"stts").context("sem stts")?;
            let mut dts = Vec::with_capacity(n);
            let mut t = 0i64;
            for k in 0..be32(b, ti2 + 4) as usize {
                let (c, d) = (be32(b, ti2 + 8 + 8 * k), be32(b, ti2 + 12 + 8 * k) as i64);
                for _ in 0..c { dts.push(t); t += d; }
            }
            // ctts (opcional; versão 1 permite negativo)
            let mut cts = vec![0i64; n];
            if let Some((cti, _)) = filho(b, si, sf, b"ctts") {
                let v1 = b[cti] == 1;
                let mut s = 0;
                for k in 0..be32(b, cti + 4) as usize {
                    let c = be32(b, cti + 8 + 8 * k);
                    let raw = be32(b, cti + 12 + 8 * k);
                    let d = if v1 { raw as i32 as i64 } else { raw as i64 };
                    for _ in 0..c { if s < n { cts[s] = d; s += 1; } }
                }
            }
            let chaves: Option<Vec<usize>> = filho(b, si, sf, b"stss").map(|(ki, _)| (0..be32(b, ki + 4) as usize).map(|k| be32(b, ki + 8 + 4 * k) as usize - 1).collect());
            let amostras = (0..n)
                .map(|k| Amostra {
                    off: offs[k],
                    len: tams[k],
                    dts: dts.get(k).copied().unwrap_or(0),
                    pts: dts.get(k).copied().unwrap_or(0) + cts[k],
                    chave: chaves.as_ref().map(|c| c.contains(&k)).unwrap_or(true),
                })
                .collect();
            return Ok(VideoMp4 { dados, timescale, largura, altura, sps, pps, nal_len, amostras });
        }
        bail!("{path}: sem trilha de vídeo")
    }
}
