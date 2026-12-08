//! Minimal MP4 reader: first H.264 video track (avcC + sample table).

use anyhow::{bail, Context, Result};

pub struct Sample {
    pub off: usize,
    pub len: usize,
    pub dts: i64,
    pub pts: i64,
    pub key: bool,
}

pub struct VideoMp4 {
    pub data: Vec<u8>,
    pub timescale: u32,
    pub width: u32,
    pub height: u32,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
    pub nal_len: usize,
    pub samples: Vec<Sample>,
}

fn be32(b: &[u8], o: usize) -> u32 { u32::from_be_bytes(b[o..o + 4].try_into().unwrap()) }
fn be16(b: &[u8], o: usize) -> u16 { u16::from_be_bytes(b[o..o + 2].try_into().unwrap()) }
fn be64(b: &[u8], o: usize) -> u64 { u64::from_be_bytes(b[o..o + 8].try_into().unwrap()) }

/// Iterates child boxes in `b[start..end]`: (type, content start, end).
fn boxes(b: &[u8], start: usize, end: usize) -> Vec<([u8; 4], usize, usize)> {
    let mut v = Vec::new();
    let mut o = start;
    while o + 8 <= end {
        let mut size = be32(b, o) as usize;
        let kind: [u8; 4] = b[o + 4..o + 8].try_into().unwrap();
        let mut hdr_len = 8;
        if size == 1 { size = be64(b, o + 8) as usize; hdr_len = 16; }
        if size == 0 { size = end - o; }
        if size < hdr_len || o + size > end { break; }
        v.push((kind, o + hdr_len, o + size));
        o += size;
    }
    v
}

fn child(b: &[u8], start: usize, end: usize, t: &[u8; 4]) -> Option<(usize, usize)> {
    boxes(b, start, end).into_iter().find(|c| &c.0 == t).map(|c| (c.1, c.2))
}

fn path_to(b: &[u8], mut start: usize, mut end: usize, ts: &[&[u8; 4]]) -> Option<(usize, usize)> {
    for t in ts {
        let (a, z) = child(b, start, end, t)?;
        start = a;
        end = z;
    }
    Some((start, end))
}

impl VideoMp4 {
    pub fn open(path: &str) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("reading {path}"))?;
        let b = &data[..];
        let (mi, mf) = child(b, 0, b.len(), b"moov").context("no moov")?;
        for (t, ti, tf) in boxes(b, mi, mf) {
            if &t != b"trak" { continue; }
            let (hi, _) = path_to(b, ti, tf, &[b"mdia", b"hdlr"]).context("no hdlr")?;
            if &b[hi + 8..hi + 12] != b"vide" { continue; }
            let (di, _) = path_to(b, ti, tf, &[b"mdia", b"mdhd"]).context("no mdhd")?;
            let timescale = if b[di] == 1 { be32(b, di + 20) } else { be32(b, di + 12) };
            let (si, sf) = path_to(b, ti, tf, &[b"mdia", b"minf", b"stbl"]).context("no stbl")?;
            let (sdi, sdf) = child(b, si, sf, b"stsd").context("no stsd")?;
            // stsd: version/flags(4) + count(4) + first entry
            let e = sdi + 8;
            let etype = &b[e + 4..e + 8];
            if etype != b"avc1" && etype != b"avc3" { bail!("{path}: codec {:?} not supported (H.264 only)", String::from_utf8_lossy(etype)); }
            let esize = be32(b, e) as usize;
            let width = be16(b, e + 8 + 24) as u32;
            let height = be16(b, e + 8 + 26) as u32;
            let (ai, _) = child(b, e + 8 + 78, (e + esize).min(sdf), b"avcC").context("no avcC")?;
            let nal_len = (b[ai + 4] & 3) as usize + 1;
            let nsps = (b[ai + 5] & 0x1f) as usize;
            let mut o = ai + 6;
            let mut sps = Vec::new();
            for _ in 0..nsps { let l = be16(b, o) as usize; sps.push(b[o + 2..o + 2 + l].to_vec()); o += 2 + l; }
            let npps = b[o] as usize;
            o += 1;
            let mut pps = Vec::new();
            for _ in 0..npps { let l = be16(b, o) as usize; pps.push(b[o + 2..o + 2 + l].to_vec()); o += 2 + l; }

            // sizes
            let (zi, _) = child(b, si, sf, b"stsz").context("no stsz")?;
            let fixed_size = be32(b, zi + 4) as usize;
            let n = be32(b, zi + 8) as usize;
            let tams: Vec<usize> = (0..n).map(|k| if fixed_size != 0 { fixed_size } else { be32(b, zi + 12 + 4 * k) as usize }).collect();
            // chunk offsets
            let chunks: Vec<usize> = if let Some((ci, _)) = child(b, si, sf, b"stco") {
                (0..be32(b, ci + 4) as usize).map(|k| be32(b, ci + 8 + 4 * k) as usize).collect()
            } else {
                let (ci, _) = child(b, si, sf, b"co64").context("no stco/co64")?;
                (0..be32(b, ci + 4) as usize).map(|k| be64(b, ci + 8 + 8 * k) as usize).collect()
            };
            // stsc → offset of each sample
            let (ci, _) = child(b, si, sf, b"stsc").context("no stsc")?;
            let nst = be32(b, ci + 4) as usize;
            let stsc: Vec<(usize, usize)> = (0..nst).map(|k| (be32(b, ci + 8 + 12 * k) as usize, be32(b, ci + 12 + 12 * k) as usize)).collect();
            let mut offs = Vec::with_capacity(n);
            let mut s = 0;
            for (c, &co) in chunks.iter().enumerate() {
                let cn = c + 1;
                let per_chunk_n = stsc.iter().rev().find(|e| e.0 <= cn).map(|e| e.1).unwrap_or(0);
                let mut o = co;
                for _ in 0..per_chunk_n {
                    if s >= n { break; }
                    offs.push(o);
                    o += tams[s];
                    s += 1;
                }
            }
            if offs.len() != n { bail!("{path}: inconsistent stsc ({} of {n})", offs.len()); }
            // stts
            let (ti2, _) = child(b, si, sf, b"stts").context("no stts")?;
            let mut dts = Vec::with_capacity(n);
            let mut t = 0i64;
            for k in 0..be32(b, ti2 + 4) as usize {
                let (c, d) = (be32(b, ti2 + 8 + 8 * k), be32(b, ti2 + 12 + 8 * k) as i64);
                for _ in 0..c { dts.push(t); t += d; }
            }
            // ctts (optional; version 1 allows negative)
            let mut cts = vec![0i64; n];
            if let Some((cti, _)) = child(b, si, sf, b"ctts") {
                let v1 = b[cti] == 1;
                let mut s = 0;
                for k in 0..be32(b, cti + 4) as usize {
                    let c = be32(b, cti + 8 + 8 * k);
                    let raw = be32(b, cti + 12 + 8 * k);
                    let d = if v1 { raw as i32 as i64 } else { raw as i64 };
                    for _ in 0..c { if s < n { cts[s] = d; s += 1; } }
                }
            }
            let keys: Option<Vec<usize>> = child(b, si, sf, b"stss").map(|(ki, _)| (0..be32(b, ki + 4) as usize).map(|k| be32(b, ki + 8 + 4 * k) as usize - 1).collect());
            let samples = (0..n)
                .map(|k| Sample {
                    off: offs[k],
                    len: tams[k],
                    dts: dts.get(k).copied().unwrap_or(0),
                    pts: dts.get(k).copied().unwrap_or(0) + cts[k],
                    key: keys.as_ref().map(|c| c.contains(&k)).unwrap_or(true),
                })
                .collect();
            return Ok(VideoMp4 { data, timescale, width, height, sps, pps, nal_len, samples });
        }
        bail!("{path}: no video track")
    }
}
