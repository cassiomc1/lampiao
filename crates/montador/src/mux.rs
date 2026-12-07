//! Escritor MP4 (ISO BMFF): trilha H.264 (avc1/avcC + colr nclx) e trilha AAC (mp4a/esds) com
//! lista de edição para o priming do encoder. `moov` antes do `mdat` (faststart), chunks intercalados.

use anyhow::Result;
use std::io::Write;

pub struct TrilhaVideo<'a> {
    pub w: u32,
    pub h: u32,
    pub fps: u32,
    pub sps: &'a [u8],
    pub pps: &'a [u8],
    /// AVCC (prefixo de 4 bytes), em ordem de apresentação = decodificação
    pub amostras: Vec<(&'a [u8], bool)>,
    pub faixa_cheia: bool,
}

pub struct TrilhaAudio<'a> {
    pub taxa: u32,
    pub canais: u16,
    pub asc: Vec<u8>,
    pub pacotes: Vec<&'a [u8]>,
    pub priming: u32,
    /// amostras úteis (após o priming)
    pub amostras_validas: u64,
    pub bitrate: u32,
}

struct Cx(Vec<u8>);
impl Cx {
    fn new() -> Self { Cx(Vec::new()) }
    fn u8(&mut self, v: u8) -> &mut Self { self.0.push(v); self }
    fn u16(&mut self, v: u16) -> &mut Self { self.0.extend_from_slice(&v.to_be_bytes()); self }
    fn u32(&mut self, v: u32) -> &mut Self { self.0.extend_from_slice(&v.to_be_bytes()); self }
    fn u64(&mut self, v: u64) -> &mut Self { self.0.extend_from_slice(&v.to_be_bytes()); self }
    fn b(&mut self, v: &[u8]) -> &mut Self { self.0.extend_from_slice(v); self }
    fn z(&mut self, n: usize) -> &mut Self { self.0.extend(std::iter::repeat(0).take(n)); self }
}

fn caixa(t: &[u8; 4], filhos: &[Vec<u8>]) -> Vec<u8> {
    let tam: usize = 8 + filhos.iter().map(|f| f.len()).sum::<usize>();
    let mut v = Vec::with_capacity(tam);
    v.extend_from_slice(&(tam as u32).to_be_bytes());
    v.extend_from_slice(t);
    for f in filhos { v.extend_from_slice(f); }
    v
}
fn full(t: &[u8; 4], ver: u8, flags: u32, corpo: &[u8]) -> Vec<u8> {
    let mut c = Cx::new();
    c.u32(((ver as u32) << 24) | flags).b(corpo);
    caixa(t, &[c.0])
}

const MATRIZ: [u32; 9] = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000];

fn tkhd(id: u32, dur: u64, w: u32, h: u32, volume: u16) -> Vec<u8> {
    let mut c = Cx::new();
    c.u32(0).u32(0).u32(id).u32(0).u32(dur as u32).z(8).u16(0).u16(0).u16(volume).u16(0);
    for m in MATRIZ { c.u32(m); }
    c.u32(w << 16).u32(h << 16);
    full(b"tkhd", 0, 3, &c.0)
}
fn mdhd(ts: u32, dur: u64) -> Vec<u8> {
    let mut c = Cx::new();
    c.u32(0).u32(0).u32(ts).u32(dur as u32).u16(0x55c4).u16(0); // "und"
    full(b"mdhd", 0, 0, &c.0)
}
fn hdlr(t: &[u8; 4], nome: &str) -> Vec<u8> {
    let mut c = Cx::new();
    c.u32(0).b(t).z(12).b(nome.as_bytes()).u8(0);
    full(b"hdlr", 0, 0, &c.0)
}
fn dinf() -> Vec<u8> {
    let mut c = Cx::new();
    c.u32(1).b(&full(b"url ", 0, 1, &[]));
    caixa(b"dinf", &[full(b"dref", 0, 0, &c.0)])
}
fn stts(entradas: &[(u32, u32)]) -> Vec<u8> {
    let mut c = Cx::new();
    c.u32(entradas.len() as u32);
    for (n, d) in entradas { c.u32(*n).u32(*d); }
    full(b"stts", 0, 0, &c.0)
}
fn stsz(tams: &[u32]) -> Vec<u8> {
    let mut c = Cx::new();
    c.u32(0).u32(tams.len() as u32);
    for t in tams { c.u32(*t); }
    full(b"stsz", 0, 0, &c.0)
}
fn stsc(por_chunk: &[u32]) -> Vec<u8> {
    let mut ent: Vec<(u32, u32)> = Vec::new();
    for (i, &n) in por_chunk.iter().enumerate() {
        if ent.last().map(|e| e.1) != Some(n) { ent.push((i as u32 + 1, n)); }
    }
    let mut c = Cx::new();
    c.u32(ent.len() as u32);
    for (p, n) in ent { c.u32(p).u32(n).u32(1); }
    full(b"stsc", 0, 0, &c.0)
}
fn stco(offs: &[u64]) -> Vec<u8> {
    let mut c = Cx::new();
    c.u32(offs.len() as u32);
    for o in offs { c.u32(*o as u32); }
    full(b"stco", 0, 0, &c.0)
}

fn desc(tag: u8, corpo: &[u8]) -> Vec<u8> {
    let mut v = vec![tag];
    let n = corpo.len() as u32;
    v.extend_from_slice(&[0x80 | ((n >> 21) & 0x7f) as u8, 0x80 | ((n >> 14) & 0x7f) as u8, 0x80 | ((n >> 7) & 0x7f) as u8, (n & 0x7f) as u8]);
    v.extend_from_slice(corpo);
    v
}

/// AudioSpecificConfig AAC-LC.
pub fn asc_aac_lc(taxa: u32, canais: u16) -> Vec<u8> {
    let tab = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
    let idx = tab.iter().position(|&t| t == taxa).unwrap_or(3) as u16;
    let v: u16 = (2 << 11) | (idx << 7) | ((canais & 0xf) << 3);
    v.to_be_bytes().to_vec()
}

pub fn escrever(path: &str, v: &TrilhaVideo, a: &TrilhaAudio) -> Result<()> {
    // ---- intercalação: chunks de ~0,5 s
    let ts_v = v.fps * 512;
    let dur_q = 512u32;
    let qpc = (v.fps / 2).max(1) as usize; // quadros por chunk
    let ppc = ((a.taxa / 1024) / 2).max(1) as usize; // pacotes por chunk
    let nv = v.amostras.len();
    let na = a.pacotes.len();
    // ordem dos chunks por tempo
    let mut ordem: Vec<(f64, bool, usize, usize)> = Vec::new(); // (t, é_vídeo, ini, n)
    let mut i = 0;
    while i < nv { let n = qpc.min(nv - i); ordem.push((i as f64 / v.fps as f64, true, i, n)); i += n; }
    let mut i = 0;
    while i < na { let n = ppc.min(na - i); ordem.push((i as f64 * 1024.0 / a.taxa as f64, false, i, n)); i += n; }
    ordem.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap().then(y.1.cmp(&x.1)));

    let dur_v_media = nv as u64 * dur_q as u64;
    let dur_v_ms = nv as u64 * 1000 / v.fps as u64;
    let dur_a_ms = (a.amostras_validas * 1000 + a.taxa as u64 / 2) / a.taxa as u64;
    let dur_ms = dur_v_ms.max(dur_a_ms);

    let monta_moov = |offs_v: &[u64], offs_a: &[u64]| -> Vec<u8> {
        // ---- vídeo
        let mut avcc = Cx::new();
        avcc.u8(1).u8(v.sps[1]).u8(v.sps[2]).u8(v.sps[3]).u8(0xff).u8(0xe1).u16(v.sps.len() as u16).b(v.sps).u8(1).u16(v.pps.len() as u16).b(v.pps);
        if v.sps[1] >= 100 {
            // High: chroma_format 4:2:0, 8 bits, sem SPS ext
            avcc.u8(0xfc | 1).u8(0xf8).u8(0xf8).u8(0);
        }
        let mut colr = Cx::new();
        colr.b(b"nclx").u16(2).u16(2).u16(6).u8(if v.faixa_cheia { 0x80 } else { 0 });
        let mut ent = Cx::new();
        ent.z(6).u16(1).z(16).u16(v.w as u16).u16(v.h as u16).u32(0x480000).u32(0x480000).u32(0).u16(1).z(32).u16(0x18).u16(0xffff);
        ent.b(&caixa(b"avcC", &[avcc.0])).b(&caixa(b"colr", &[colr.0])).b(&caixa(b"pasp", &[{ let mut p = Cx::new(); p.u32(1).u32(1); p.0 }]));
        let avc1 = caixa(b"avc1", &[ent.0]);
        let mut stsd_v = Cx::new();
        stsd_v.u32(1).b(&avc1);
        let chaves: Vec<u32> = v.amostras.iter().enumerate().filter(|(_, s)| s.1).map(|(i, _)| i as u32 + 1).collect();
        let mut stss = Cx::new();
        stss.u32(chaves.len() as u32);
        for k in &chaves { stss.u32(*k); }
        let pc_v: Vec<u32> = ordem.iter().filter(|o| o.1).map(|o| o.3 as u32).collect();
        let stbl_v = caixa(b"stbl", &[
            full(b"stsd", 0, 0, &stsd_v.0),
            stts(&[(nv as u32, dur_q)]),
            full(b"stss", 0, 0, &stss.0),
            stsc(&pc_v),
            stsz(&v.amostras.iter().map(|s| s.0.len() as u32).collect::<Vec<_>>()),
            stco(offs_v),
        ]);
        let mut vmhd = Cx::new();
        vmhd.z(8);
        let minf_v = caixa(b"minf", &[full(b"vmhd", 0, 1, &vmhd.0), dinf(), stbl_v]);
        let trak_v = caixa(b"trak", &[tkhd(1, dur_v_ms, v.w, v.h, 0), caixa(b"mdia", &[mdhd(ts_v, dur_v_media), hdlr(b"vide", "VideoHandler"), minf_v])]);

        // ---- áudio
        let dsi = desc(0x05, &a.asc);
        let mut dcd = Cx::new();
        dcd.u8(0x40).u8(0x15).u8(0).u16(0).u32(a.bitrate).u32(a.bitrate).b(&dsi);
        let mut esd = Cx::new();
        esd.u16(0).u8(0).b(&desc(0x04, &dcd.0)).b(&desc(0x06, &[2]));
        let esds = full(b"esds", 0, 0, &desc(0x03, &esd.0));
        let mut mp4a = Cx::new();
        mp4a.z(6).u16(1).z(8).u16(a.canais).u16(16).u16(0).u16(0).u32(a.taxa << 16).b(&esds);
        let mut stsd_a = Cx::new();
        stsd_a.u32(1).b(&caixa(b"mp4a", &[mp4a.0]));
        let pc_a: Vec<u32> = ordem.iter().filter(|o| !o.1).map(|o| o.3 as u32).collect();
        let stbl_a = caixa(b"stbl", &[
            full(b"stsd", 0, 0, &stsd_a.0),
            stts(&[(na as u32, 1024)]),
            stsc(&pc_a),
            stsz(&a.pacotes.iter().map(|p| p.len() as u32).collect::<Vec<_>>()),
            stco(offs_a),
            // grupo 'roll' (distância -1), como o ffmpeg: sem ele o AVFoundation assume o priming
            // padrão da Apple além do elst e adianta o áudio em 2112 amostras
            full(b"sgpd", 1, 0, &[b'r', b'o', b'l', b'l', 0, 0, 0, 2, 0, 0, 0, 1, 0xff, 0xff]),
            { let mut g = Cx::new(); g.b(b"roll").u32(1).u32(na as u32).u32(1); full(b"sbgp", 0, 0, &g.0) },
        ]);
        let minf_a = caixa(b"minf", &[full(b"smhd", 0, 0, &[0, 0, 0, 0]), dinf(), stbl_a]);
        let mut elst = Cx::new();
        elst.u32(1).u32(dur_a_ms as u32).u32(a.priming).u32(0x10000);
        let edts = caixa(b"edts", &[full(b"elst", 0, 0, &elst.0)]);
        let dur_a_media = na as u64 * 1024;
        let trak_a = caixa(b"trak", &[tkhd(2, dur_a_ms, 0, 0, 0x0100), edts, caixa(b"mdia", &[mdhd(a.taxa, dur_a_media), hdlr(b"soun", "SoundHandler"), minf_a])]);

        let mut mvhd = Cx::new();
        mvhd.u32(0).u32(0).u32(1000).u32(dur_ms as u32).u32(0x10000).u16(0x100).z(10);
        for m in MATRIZ { mvhd.u32(m); }
        mvhd.z(24).u32(3);
        caixa(b"moov", &[full(b"mvhd", 0, 0, &mvhd.0), trak_v, trak_a])
    };

    let mut ftyp = Cx::new();
    ftyp.b(b"isom").u32(0x200).b(b"isom").b(b"iso2").b(b"avc1").b(b"mp41");
    let ftyp = caixa(b"ftyp", &[ftyp.0]);
    let nvc = ordem.iter().filter(|o| o.1).count();
    let nac = ordem.len() - nvc;
    let tam_moov = monta_moov(&vec![0; nvc], &vec![0; nac]).len();
    let tam_mdat: u64 = v.amostras.iter().map(|s| s.0.len() as u64).sum::<u64>() + a.pacotes.iter().map(|p| p.len() as u64).sum::<u64>();
    let grande = tam_mdat + 8 > u32::MAX as u64;
    let cab_mdat = if grande { 16 } else { 8 };
    let mut pos = (ftyp.len() + tam_moov + cab_mdat) as u64;
    let (mut offs_v, mut offs_a) = (Vec::new(), Vec::new());
    for o in &ordem {
        if o.1 {
            offs_v.push(pos);
            pos += v.amostras[o.2..o.2 + o.3].iter().map(|s| s.0.len() as u64).sum::<u64>();
        } else {
            offs_a.push(pos);
            pos += a.pacotes[o.2..o.2 + o.3].iter().map(|p| p.len() as u64).sum::<u64>();
        }
    }
    anyhow::ensure!(pos <= u32::MAX as u64, "arquivo > 4 GB: co64 ainda não implementado");
    let moov = monta_moov(&offs_v, &offs_a);
    debug_assert_eq!(moov.len(), tam_moov);
    let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(path)?);
    f.write_all(&ftyp)?;
    f.write_all(&moov)?;
    if grande {
        f.write_all(&1u32.to_be_bytes())?;
        f.write_all(b"mdat")?;
        f.write_all(&(tam_mdat + 16).to_be_bytes())?;
    } else {
        f.write_all(&((tam_mdat + 8) as u32).to_be_bytes())?;
        f.write_all(b"mdat")?;
    }
    for o in &ordem {
        if o.1 { for s in &v.amostras[o.2..o.2 + o.3] { f.write_all(s.0)?; } } else { for p in &a.pacotes[o.2..o.2 + o.3] { f.write_all(p)?; } }
    }
    f.flush()?;
    let _ = Cx::u64; // (co64 futuro)
    Ok(())
}

#[cfg(test)]
mod testes {
    #[test]
    fn asc_aac_lc_48k_estereo() {
        assert_eq!(super::asc_aac_lc(48000, 2), vec![0x11, 0x90]);
    }
}
