//! Binary USD crate files (`.usdc`, `PXR-USDC`): read into the same layer model as `.usda`, so composition,
//! materials and UsdSkel work the same. No dependency: LZ4 block decoding, USD's integer compression and the
//! crate sections (TOKENS, STRINGS, FIELDS, FIELDSETS, PATHS, SPECS) are decoded here.
//!
//! Values: scalars, vectors, matrices, quaternions, half floats, strings/tokens/asset paths and their arrays
//! (compressed integer and float arrays included), token/path vectors, list ops (tokens, strings, paths,
//! references, payloads), variant selections, dictionaries and time samples. Fields with other value types are
//! skipped.

use super::{Layer, PrimSpec, Spec, Val};
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::rc::Rc;

// ------------------------------------------------------------------ compression

/// One LZ4 block.
fn lz4_block(src: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(max_out);
    let mut i = 0usize;
    while i < src.len() {
        let token = src[i];
        i += 1;
        let mut lit = (token >> 4) as usize;
        if lit == 15 {
            loop {
                let b = *src.get(i).context("lz4: truncated literal length")?;
                i += 1;
                lit += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        ensure!(i + lit <= src.len(), "lz4: literals past the end");
        out.extend_from_slice(&src[i..i + lit]);
        i += lit;
        if i >= src.len() {
            break;
        }
        ensure!(i + 2 <= src.len(), "lz4: truncated offset");
        let off = u16::from_le_bytes([src[i], src[i + 1]]) as usize;
        i += 2;
        ensure!(off > 0 && off <= out.len(), "lz4: bad match offset");
        let mut ml = (token & 15) as usize;
        if ml == 15 {
            loop {
                let b = *src.get(i).context("lz4: truncated match length")?;
                i += 1;
                ml += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        ml += 4;
        let start = out.len() - off;
        for k in 0..ml {
            let b = out[start + k];
            out.push(b);
        }
        ensure!(out.len() <= max_out.max(1) + 64, "lz4: output larger than expected");
    }
    Ok(out)
}

/// `TfFastCompression`: a chunk count byte, then one LZ4 block (0) or `n` chunks with their sizes.
fn fast_decompress(src: &[u8], max_out: usize) -> Result<Vec<u8>> {
    ensure!(!src.is_empty(), "empty compressed buffer");
    let n = src[0] as usize;
    if n == 0 {
        return lz4_block(&src[1..], max_out);
    }
    let mut out = Vec::with_capacity(max_out);
    let mut i = 1usize;
    for _ in 0..n {
        ensure!(i + 4 <= src.len(), "truncated chunk header");
        let sz = i32::from_le_bytes(src[i..i + 4].try_into().unwrap()) as usize;
        i += 4;
        ensure!(i + sz <= src.len(), "truncated chunk");
        out.extend(lz4_block(&src[i..i + sz], max_out)?);
        i += sz;
    }
    Ok(out)
}

/// USD integer compression (32-bit): common value, 2-bit codes, then 8/16/32-bit deltas.
fn decode_ints32(buf: &[u8], n: usize) -> Result<Vec<i64>> {
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return Ok(out);
    }
    ensure!(buf.len() >= 4, "int32 block too short");
    let common = i32::from_le_bytes(buf[0..4].try_into().unwrap()) as i64;
    let codes = &buf[4..];
    let ncb = (n * 2 + 7) / 8;
    ensure!(codes.len() >= ncb, "int32 codes truncated");
    let mut v = &codes[ncb..];
    let mut prev = 0i64;
    for k in 0..n {
        let code = (codes[k / 4] >> (2 * (k % 4))) & 3;
        let d: i64 = match code {
            0 => common,
            1 => {
                let x = *v.first().context("int8 delta truncated")? as i8 as i64;
                v = &v[1..];
                x
            }
            2 => {
                ensure!(v.len() >= 2, "int16 delta truncated");
                let x = i16::from_le_bytes([v[0], v[1]]) as i64;
                v = &v[2..];
                x
            }
            _ => {
                ensure!(v.len() >= 4, "int32 delta truncated");
                let x = i32::from_le_bytes(v[0..4].try_into().unwrap()) as i64;
                v = &v[4..];
                x
            }
        };
        prev = (prev as i32).wrapping_add(d as i32) as i64;
        out.push(prev);
    }
    Ok(out)
}

/// The same with 64-bit values: 16/32/64-bit deltas.
fn decode_ints64(buf: &[u8], n: usize) -> Result<Vec<i64>> {
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return Ok(out);
    }
    ensure!(buf.len() >= 8, "int64 block too short");
    let common = i64::from_le_bytes(buf[0..8].try_into().unwrap());
    let codes = &buf[8..];
    let ncb = (n * 2 + 7) / 8;
    ensure!(codes.len() >= ncb, "int64 codes truncated");
    let mut v = &codes[ncb..];
    let mut prev = 0i64;
    for k in 0..n {
        let code = (codes[k / 4] >> (2 * (k % 4))) & 3;
        let d: i64 = match code {
            0 => common,
            1 => {
                ensure!(v.len() >= 2, "int16 delta truncated");
                let x = i16::from_le_bytes([v[0], v[1]]) as i64;
                v = &v[2..];
                x
            }
            2 => {
                ensure!(v.len() >= 4, "int32 delta truncated");
                let x = i32::from_le_bytes(v[0..4].try_into().unwrap()) as i64;
                v = &v[4..];
                x
            }
            _ => {
                ensure!(v.len() >= 8, "int64 delta truncated");
                let x = i64::from_le_bytes(v[0..8].try_into().unwrap());
                v = &v[8..];
                x
            }
        };
        prev = prev.wrapping_add(d);
        out.push(prev);
    }
    Ok(out)
}

fn half(h: u16) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f64;
    s * match e {
        0 => m * 2f64.powi(-24),
        31 => if m == 0.0 { f64::INFINITY } else { f64::NAN },
        _ => (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    }
}

// ------------------------------------------------------------------ reader

struct R<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> R<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.p + n <= self.b.len(), "crate: read past the end of the file at {}", self.p);
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    /// `u64 compressedSize` + integer-compressed block of `n` 32-bit values.
    fn cints32(&mut self, n: usize) -> Result<Vec<i64>> {
        let sz = self.u64()? as usize;
        let raw = self.bytes(sz)?;
        let work = fast_decompress(raw, n * 4 + (n * 2 + 7) / 8 + 4)?;
        decode_ints32(&work, n)
    }
    fn cints64(&mut self, n: usize) -> Result<Vec<i64>> {
        let sz = self.u64()? as usize;
        let raw = self.bytes(sz)?;
        let work = fast_decompress(raw, n * 8 + (n * 2 + 7) / 8 + 8)?;
        decode_ints64(&work, n)
    }
}

#[derive(Clone, Copy)]
struct Rep(u64);

impl Rep {
    fn is_array(self) -> bool {
        self.0 & (1 << 63) != 0
    }
    fn inlined(self) -> bool {
        self.0 & (1 << 62) != 0
    }
    fn compressed(self) -> bool {
        self.0 & (1 << 61) != 0
    }
    fn ty(self) -> u8 {
        ((self.0 >> 48) & 0xff) as u8
    }
    fn payload(self) -> u64 {
        self.0 & ((1 << 48) - 1)
    }
}

// value type ids (crateDataTypes.h)
const T_BOOL: u8 = 1;
const T_UCHAR: u8 = 2;
const T_INT: u8 = 3;
const T_UINT: u8 = 4;
const T_INT64: u8 = 5;
const T_UINT64: u8 = 6;
const T_HALF: u8 = 7;
const T_FLOAT: u8 = 8;
const T_DOUBLE: u8 = 9;
const T_STRING: u8 = 10;
const T_TOKEN: u8 = 11;
const T_ASSET: u8 = 12;
const T_M2D: u8 = 13;
const T_M3D: u8 = 14;
const T_M4D: u8 = 15;
const T_QD: u8 = 16;
const T_QF: u8 = 17;
const T_QH: u8 = 18;
const T_V2D: u8 = 19;
const T_V2F: u8 = 20;
const T_V2H: u8 = 21;
const T_V2I: u8 = 22;
const T_V3D: u8 = 23;
const T_V3F: u8 = 24;
const T_V3H: u8 = 25;
const T_V3I: u8 = 26;
const T_V4D: u8 = 27;
const T_V4F: u8 = 28;
const T_V4H: u8 = 29;
const T_V4I: u8 = 30;
const T_DICT: u8 = 31;
const T_TOKEN_LISTOP: u8 = 32;
const T_STRING_LISTOP: u8 = 33;
const T_PATH_LISTOP: u8 = 34;
const T_REF_LISTOP: u8 = 35;
const T_INT_LISTOP: u8 = 36;
const T_INT64_LISTOP: u8 = 37;
const T_UINT_LISTOP: u8 = 38;
const T_UINT64_LISTOP: u8 = 39;
const T_PATH_VECTOR: u8 = 40;
const T_TOKEN_VECTOR: u8 = 41;
const T_SPECIFIER: u8 = 42;
const T_PERMISSION: u8 = 43;
const T_VARIABILITY: u8 = 44;
const T_VARIANT_SEL: u8 = 45;
const T_TIME_SAMPLES: u8 = 46;
const T_PAYLOAD: u8 = 47;
const T_DOUBLE_VECTOR: u8 = 48;
const T_STRING_VECTOR: u8 = 50;
const T_VALUE_BLOCK: u8 = 51;
const T_PAYLOAD_LISTOP: u8 = 55;
const T_TIMECODE: u8 = 56;

/// Number of components and component kind of a fixed-size type: (count, 'f' float, 'd' double, 'h' half, 'i' int).
fn shape(t: u8) -> Option<(usize, char)> {
    Some(match t {
        T_HALF => (1, 'h'),
        T_FLOAT => (1, 'f'),
        T_DOUBLE | T_TIMECODE => (1, 'd'),
        T_INT => (1, 'i'),
        T_UINT => (1, 'u'),
        T_INT64 | T_UINT64 => (1, 'l'),
        T_UCHAR | T_BOOL => (1, 'b'),
        T_V2D => (2, 'd'),
        T_V2F => (2, 'f'),
        T_V2H => (2, 'h'),
        T_V2I => (2, 'i'),
        T_V3D => (3, 'd'),
        T_V3F => (3, 'f'),
        T_V3H => (3, 'h'),
        T_V3I => (3, 'i'),
        T_V4D => (4, 'd'),
        T_V4F => (4, 'f'),
        T_V4H => (4, 'h'),
        T_V4I => (4, 'i'),
        T_QD => (4, 'd'),
        T_QF => (4, 'f'),
        T_QH => (4, 'h'),
        T_M2D => (4, 'd'),
        T_M3D => (9, 'd'),
        T_M4D => (16, 'd'),
        _ => return None,
    })
}

struct Crate<'a> {
    f: &'a [u8],
    ver: (u8, u8, u8),
    tokens: Vec<String>,
    strings: Vec<usize>,
    paths: Vec<String>,
    layer: Rc<str>,
}

impl Crate<'_> {
    fn tok(&self, i: u64) -> String {
        self.tokens.get(i as usize).cloned().unwrap_or_default()
    }
    fn string(&self, i: u64) -> String {
        self.strings.get(i as usize).map(|&t| self.tok(t as u64)).unwrap_or_default()
    }
    fn path(&self, i: u64) -> String {
        self.paths.get(i as usize).cloned().unwrap_or_default()
    }
    fn at(&self, off: u64) -> R<'_> {
        R { b: self.f, p: off as usize }
    }

    fn scalar(&self, r: &mut R, kind: char) -> Result<f64> {
        Ok(match kind {
            'h' => half(u16::from_le_bytes(r.bytes(2)?.try_into().unwrap())),
            'f' => r.f32()? as f64,
            'd' => r.f64()?,
            'i' => r.i32()? as f64,
            'u' => r.u32()? as f64,
            'l' => r.i64()? as f64,
            _ => r.u8()? as f64,
        })
    }

    /// A fixed-size value from its components, in USDA's text order.
    fn tuple(t: u8, c: Vec<f64>) -> Val {
        match t {
            // GfQuat stores (i, j, k, real); text writes (real, i, j, k)
            T_QD | T_QF | T_QH => Val::Tuple(vec![Val::Num(c[3]), Val::Num(c[0]), Val::Num(c[1]), Val::Num(c[2])]),
            T_M2D | T_M3D | T_M4D => {
                let n = if t == T_M2D { 2 } else if t == T_M3D { 3 } else { 4 };
                Val::Tuple(c.chunks(n).map(|r| Val::Tuple(r.iter().map(|x| Val::Num(*x)).collect())).collect())
            }
            _ if c.len() == 1 => Val::Num(c[0]),
            _ => Val::Tuple(c.into_iter().map(Val::Num).collect()),
        }
    }

    fn array_len(&self, r: &mut R) -> Result<usize> {
        if self.ver < (0, 5, 0) {
            r.u32()?; // shape rank
        }
        Ok(if self.ver < (0, 7, 0) { r.u32()? as usize } else { r.u64()? as usize })
    }

    fn value(&self, rep: Rep) -> Result<Option<Val>> {
        let t = rep.ty();
        let pl = rep.payload();
        if rep.inlined() {
            let b = (pl as u32).to_le_bytes();
            return Ok(Some(match t {
                T_BOOL => Val::Ident(if pl != 0 { "true" } else { "false" }.into()),
                T_UCHAR | T_UINT => Val::Num(pl as u32 as f64),
                T_INT => Val::Num(pl as u32 as i32 as f64),
                T_FLOAT => Val::Num(f32::from_bits(pl as u32) as f64),
                // doubles that fit a float are inlined as one
                T_DOUBLE | T_TIMECODE => Val::Num(f32::from_bits(pl as u32) as f64),
                T_HALF => Val::Num(half(pl as u16)),
                T_TOKEN => Val::Str(self.tok(pl)),
                T_STRING => Val::Str(self.string(pl)),
                T_ASSET => Val::Ref(self.tok(pl), None),
                T_SPECIFIER => Val::Num(pl as f64),
                T_VARIABILITY | T_PERMISSION => Val::Num(pl as f64),
                T_VALUE_BLOCK => return Ok(None),
                // small vectors: one int8 per component; matrices: their diagonal
                T_V2D | T_V2F | T_V2H | T_V2I | T_V3D | T_V3F | T_V3H | T_V3I | T_V4D | T_V4F | T_V4H | T_V4I => {
                    let (n, _) = shape(t).unwrap();
                    Self::tuple(t, (0..n).map(|k| b[k] as i8 as f64).collect())
                }
                T_M2D | T_M3D | T_M4D => {
                    let (n, _) = shape(t).unwrap();
                    let d = (n as f64).sqrt() as usize;
                    let mut c = vec![0.0; n];
                    for k in 0..d {
                        c[k * d + k] = b[k] as i8 as f64;
                    }
                    Self::tuple(t, c)
                }
                // empty dictionaries, list ops and vectors are inlined with no payload
                T_DICT => Val::Dict(Vec::new()),
                T_TOKEN_VECTOR | T_PATH_VECTOR | T_STRING_VECTOR | T_DOUBLE_VECTOR => Val::List(Vec::new()),
                _ => return Ok(None),
            }));
        }
        let mut r = self.at(pl);
        if rep.is_array() {
            if pl == 0 {
                return Ok(Some(Val::List(Vec::new())));
            }
            let n = self.array_len(&mut r)?;
            return self.array(t, n, rep.compressed(), &mut r).map(Some);
        }
        Ok(Some(match t {
            _ if shape(t).is_some() => {
                let (n, k) = shape(t).unwrap();
                let c = (0..n).map(|_| self.scalar(&mut r, k)).collect::<Result<Vec<_>>>()?;
                Self::tuple(t, c)
            }
            T_TOKEN => Val::Str(self.tok(r.u32()? as u64)),
            T_STRING => Val::Str(self.string(r.u32()? as u64)),
            T_ASSET => Val::Ref(self.tok(r.u32()? as u64), None),
            T_TOKEN_VECTOR => {
                let n = r.u64()? as usize;
                Val::List((0..n).map(|_| r.u32().map(|i| Val::Str(self.tok(i as u64)))).collect::<Result<_>>()?)
            }
            T_STRING_VECTOR => {
                let n = r.u64()? as usize;
                Val::List((0..n).map(|_| r.u32().map(|i| Val::Str(self.string(i as u64)))).collect::<Result<_>>()?)
            }
            T_PATH_VECTOR => {
                let n = r.u64()? as usize;
                Val::List((0..n).map(|_| r.u32().map(|i| Val::Path(self.path(i as u64)))).collect::<Result<_>>()?)
            }
            T_DOUBLE_VECTOR => {
                let n = r.u64()? as usize;
                Val::List((0..n).map(|_| r.f64().map(Val::Num)).collect::<Result<_>>()?)
            }
            T_TOKEN_LISTOP => self.list_op(&mut r, |c, r| Ok(Val::Str(c.tok(r.u32()? as u64))))?,
            T_STRING_LISTOP => self.list_op(&mut r, |c, r| Ok(Val::Str(c.string(r.u32()? as u64))))?,
            T_PATH_LISTOP => self.list_op(&mut r, |c, r| Ok(Val::Path(c.path(r.u32()? as u64))))?,
            T_REF_LISTOP => self.list_op(&mut r, |c, r| c.reference(r, true))?,
            T_PAYLOAD_LISTOP => self.list_op(&mut r, |c, r| c.reference(r, false))?,
            T_PAYLOAD => self.reference(&mut r, false)?,
            T_INT_LISTOP | T_UINT_LISTOP => self.list_op(&mut r, |_, r| Ok(Val::Num(r.i32()? as f64)))?,
            T_INT64_LISTOP | T_UINT64_LISTOP => self.list_op(&mut r, |_, r| Ok(Val::Num(r.i64()? as f64)))?,
            T_VARIANT_SEL => {
                let n = r.u64()? as usize;
                let mut d = Vec::new();
                for _ in 0..n {
                    let k = self.string(r.u32()? as u64);
                    let v = self.string(r.u32()? as u64);
                    d.push((k, Val::Str(v)));
                }
                Val::Dict(d)
            }
            T_DICT => self.dict(&mut r)?,
            T_TIME_SAMPLES => self.time_samples(&mut r)?,
            T_SPECIFIER | T_VARIABILITY | T_PERMISSION => Val::Num(r.i32()? as f64),
            _ => return Ok(None),
        }))
    }

    fn array(&self, t: u8, n: usize, compressed: bool, r: &mut R) -> Result<Val> {
        let nums = |v: Vec<f64>| Val::List(v.into_iter().map(Val::Num).collect());
        match t {
            T_TOKEN => return Ok(Val::List((0..n).map(|_| r.u32().map(|i| Val::Str(self.tok(i as u64)))).collect::<Result<_>>()?)),
            T_STRING => return Ok(Val::List((0..n).map(|_| r.u32().map(|i| Val::Str(self.string(i as u64)))).collect::<Result<_>>()?)),
            T_ASSET => return Ok(Val::List((0..n).map(|_| r.u32().map(|i| Val::Ref(self.tok(i as u64), None))).collect::<Result<_>>()?)),
            _ => {}
        }
        if compressed {
            match t {
                T_INT | T_UINT => return Ok(nums(r.cints32(n)?.into_iter().map(|x| if t == T_UINT { x as u32 as f64 } else { x as i32 as f64 }).collect())),
                T_INT64 | T_UINT64 => return Ok(nums(r.cints64(n)?.into_iter().map(|x| x as f64).collect())),
                T_HALF | T_FLOAT | T_DOUBLE => {
                    let code = r.u8()?;
                    let v: Vec<f64> = match code {
                        // integral floats stored as compressed ints
                        b'i' => r.cints32(n)?.into_iter().map(|x| x as i32 as f64).collect(),
                        // a lookup table and compressed indices into it
                        b't' => {
                            let lut_n = r.u32()? as usize;
                            let (k, _) = shape(t).map(|s| (s.1, 0)).unwrap();
                            let lut = (0..lut_n).map(|_| self.scalar(r, k)).collect::<Result<Vec<_>>>()?;
                            r.cints32(n)?.into_iter().map(|i| lut.get(i as usize).copied().unwrap_or(0.0)).collect()
                        }
                        c => bail!("crate: unknown float array code {c}"),
                    };
                    return Ok(nums(v));
                }
                _ => bail!("crate: compressed array of type {t}"),
            }
        }
        let Some((dim, kind)) = shape(t) else { bail!("crate: array of type {t} not supported") };
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let c = (0..dim).map(|_| self.scalar(r, kind)).collect::<Result<Vec<_>>>()?;
            out.push(Self::tuple(t, c));
        }
        if dim == 1 && !matches!(t, T_QD | T_QF | T_QH) {
            return Ok(Val::List(out));
        }
        Ok(Val::List(out))
    }

    /// `SdfListOp`: header bits, then each present list. The composed result keeps explicit, prepended, added and
    /// appended items, in that order.
    fn list_op(&self, r: &mut R, item: impl Fn(&Self, &mut R) -> Result<Val>) -> Result<Val> {
        let h = r.u8()?;
        let mut out = Vec::new();
        for bit in [2u8, 4, 8, 16, 32, 64] {
            if h & bit == 0 {
                continue;
            }
            let n = r.u64()? as usize;
            let items = (0..n).map(|_| item(self, r)).collect::<Result<Vec<_>>>()?;
            // deleted (8) and ordered (16) items are not opinions to add
            if bit != 8 && bit != 16 {
                out.extend(items);
            }
        }
        Ok(Val::List(out))
    }

    /// `SdfReference` (asset, prim path, layer offset, custom data) or `SdfPayload` (asset, prim path, offset).
    fn reference(&self, r: &mut R, is_ref: bool) -> Result<Val> {
        let asset = self.string(r.u32()? as u64);
        let prim = self.path(r.u32()? as u64);
        if is_ref || self.ver >= (0, 8, 0) {
            r.f64()?;
            r.f64()?;
        }
        if is_ref {
            self.dict(r)?;
        }
        let target = (!prim.is_empty()).then_some(prim);
        Ok(if asset.is_empty() { Val::Path(target.unwrap_or_default()) } else { Val::Ref(asset, target) })
    }

    /// A value stored behind a relative offset (dictionary entries, time samples).
    fn offset_rep(&self, r: &mut R) -> Result<Rep> {
        let at = r.p;
        let off = r.i64()?;
        r.p = (at as i64 + off) as usize;
        Ok(Rep(r.u64()?))
    }

    fn dict(&self, r: &mut R) -> Result<Val> {
        let n = r.u64()? as usize;
        let mut d = Vec::new();
        for _ in 0..n {
            let k = self.string(r.u32()? as u64);
            let rep = self.offset_rep(r)?;
            if let Some(v) = self.value(rep)? {
                d.push((k, v));
            }
        }
        Ok(Val::Dict(d))
    }

    fn time_samples(&self, r: &mut R) -> Result<Val> {
        let times_rep = self.offset_rep(r)?;
        let times = self.value(times_rep)?.map(|v| v.flat()).unwrap_or_default();
        let at = r.p;
        let off = r.i64()?;
        r.p = (at as i64 + off) as usize;
        let n = r.u64()? as usize;
        let reps = (0..n).map(|_| r.u64().map(Rep)).collect::<Result<Vec<_>>>()?;
        let mut d = Vec::new();
        for (t, rep) in times.iter().zip(reps) {
            if let Some(v) = self.value(rep)? {
                d.push((format!("{t}"), v));
            }
        }
        Ok(Val::Dict(d))
    }
}

fn section<'a>(toc: &[(String, u64, u64)], f: &'a [u8], name: &str) -> Result<R<'a>> {
    let (_, start, size) = toc.iter().find(|s| s.0 == name).with_context(|| format!("crate: no {name} section"))?;
    ensure!((*start + *size) as usize <= f.len(), "crate: {name} section past the end of the file");
    Ok(R { b: f, p: *start as usize })
}

/// Rebuilds the path table from its compressed tree (parent/sibling jumps).
fn build_paths(tokens: &[String], pidx: &[i64], tidx: &[i64], jumps: &[i64], out: &mut [String]) -> Result<()> {
    let mut stack: Vec<(usize, String)> = vec![(0, String::new())];
    while let Some((mut cur, mut parent)) = stack.pop() {
        loop {
            ensure!(cur < pidx.len() && cur < jumps.len(), "crate: path tree index out of range");
            let this = cur;
            cur += 1;
            let path = if parent.is_empty() {
                "/".to_string()
            } else {
                let ti = tidx.get(this).copied().unwrap_or(0);
                let tok = tokens.get(ti.unsigned_abs() as usize).cloned().unwrap_or_default();
                if ti < 0 {
                    format!("{parent}.{tok}")
                } else if tok.starts_with('{') {
                    format!("{parent}{tok}")
                } else if parent == "/" {
                    format!("/{tok}")
                } else {
                    format!("{parent}/{tok}")
                }
            };
            if parent.is_empty() {
                parent = "/".into();
            }
            let slot = pidx[this] as usize;
            ensure!(slot < out.len(), "crate: path index out of range");
            out[slot] = path.clone();
            let j = jumps[this];
            let has_child = j > 0 || j == -1;
            let has_sibling = j >= 0;
            if has_child {
                if has_sibling {
                    stack.push(((this as i64 + j) as usize, parent.clone()));
                }
                parent = path;
            }
            if !(has_child || has_sibling) {
                break;
            }
        }
    }
    Ok(())
}

/// Parses a crate file into a layer.
pub(super) fn parse(f: &[u8], key: &Rc<str>) -> Result<Layer> {
    ensure!(f.len() >= 88 && f.starts_with(b"PXR-USDC"), "not a USD crate file");
    let ver = (f[8], f[9], f[10]);
    ensure!(ver >= (0, 4, 0), "crate version {}.{}.{} is older than 0.4.0 (re-save it with a recent USD)", ver.0, ver.1, ver.2);
    let toc_off = u64::from_le_bytes(f[16..24].try_into().unwrap()) as usize;
    let mut r = R { b: f, p: toc_off };
    let ns = r.u64()? as usize;
    ensure!(ns < 64, "crate: bad table of contents");
    let mut toc = Vec::new();
    for _ in 0..ns {
        let name = String::from_utf8_lossy(r.bytes(16)?).trim_end_matches('\0').to_string();
        toc.push((name, r.u64()?, r.u64()?));
    }
    // TOKENS
    let mut s = section(&toc, f, "TOKENS")?;
    let ntok = s.u64()? as usize;
    let unc = s.u64()? as usize;
    let comp = s.u64()? as usize;
    let raw = fast_decompress(s.bytes(comp)?, unc)?;
    let mut tokens: Vec<String> = raw.split(|b| *b == 0).map(|x| String::from_utf8_lossy(x).into_owned()).collect();
    tokens.truncate(ntok);
    // STRINGS
    let mut s = section(&toc, f, "STRINGS")?;
    let n = s.u64()? as usize;
    let strings = (0..n).map(|_| s.u32().map(|x| x as usize)).collect::<Result<Vec<_>>>()?;
    // FIELDS
    let mut s = section(&toc, f, "FIELDS")?;
    let nf = s.u64()? as usize;
    let ftok = s.cints32(nf)?;
    let rsz = s.u64()? as usize;
    let rraw = fast_decompress(s.bytes(rsz)?, nf * 8)?;
    ensure!(rraw.len() >= nf * 8, "crate: field values truncated");
    let fields: Vec<(String, Rep)> = (0..nf)
        .map(|i| (tokens.get(ftok[i] as usize).cloned().unwrap_or_default(), Rep(u64::from_le_bytes(rraw[i * 8..i * 8 + 8].try_into().unwrap()))))
        .collect();
    // FIELDSETS
    let mut s = section(&toc, f, "FIELDSETS")?;
    let nfs = s.u64()? as usize;
    let fsets = s.cints32(nfs)?;
    // PATHS
    let mut s = section(&toc, f, "PATHS")?;
    let np = s.u64()? as usize;
    let nenc = s.u64()? as usize;
    let pidx = s.cints32(nenc)?;
    let tidx = s.cints32(nenc)?;
    let jumps = s.cints32(nenc)?;
    let mut paths = vec![String::new(); np];
    if nenc > 0 {
        build_paths(&tokens, &pidx, &tidx, &jumps, &mut paths)?;
    }
    // SPECS
    let mut s = section(&toc, f, "SPECS")?;
    let nsp = s.u64()? as usize;
    let sp_path = s.cints32(nsp)?;
    let sp_fs = s.cints32(nsp)?;
    let sp_ty = s.cints32(nsp)?;
    let c = Crate { f, ver, tokens, strings, paths, layer: key.clone() };
    // field set start → its fields
    let fields_of = |start: usize| -> Vec<usize> {
        fsets[start.min(fsets.len())..].iter().take_while(|&&x| x as u32 != u32::MAX).map(|&x| x as usize).collect()
    };
    // every spec's fields as values
    let mut by_path: HashMap<String, (i64, Vec<(String, Val)>)> = HashMap::new();
    for k in 0..nsp {
        let path = c.path(sp_path[k] as u64);
        let mut vals = Vec::new();
        for fi in fields_of(sp_fs[k] as usize) {
            let Some((name, rep)) = fields.get(fi) else { continue };
            match c.value(*rep) {
                Ok(Some(v)) => vals.push((name.clone(), v)),
                Ok(None) => {}
                Err(e) => bail!("crate: {path} field {name}: {e:#}"),
            }
        }
        by_path.insert(path, (sp_ty[k], vals));
    }
    let get = |vals: &[(String, Val)], k: &str| vals.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
    let names = |v: Option<Val>| -> Vec<String> { v.map(|v| v.items().iter().filter_map(|x| x.text().map(String::from)).collect()).unwrap_or_default() };
    // spec types (SdfSpecType): 1 attribute, 6 prim, 7 pseudo-root, 8 relationship, 10 variant, 11 variant set
    fn build(c: &Crate, by_path: &HashMap<String, (i64, Vec<(String, Val)>)>, path: &str, name: &str, get: &dyn Fn(&[(String, Val)], &str) -> Option<Val>, names: &dyn Fn(Option<Val>) -> Vec<String>, depth: usize) -> Result<PrimSpec> {
        ensure!(depth < 256, "crate: prim nesting too deep at {path}");
        let empty = (0, Vec::new());
        let (_, vals) = by_path.get(path).unwrap_or(&empty);
        let spec = match get(vals, "specifier").and_then(|v| v.flat().first().copied()) {
            Some(x) if x == 1.0 => Spec::Over,
            Some(x) if x == 2.0 => Spec::Class,
            Some(_) => Spec::Def,
            None => Spec::Over,
        };
        let ty = get(vals, "typeName").and_then(|v| v.text().map(String::from)).filter(|s| !s.is_empty());
        let mut ps = PrimSpec { spec, ty, name: name.to_string(), meta: Vec::new(), props: Vec::new(), children: Vec::new(), variants: Vec::new(), layer: c.layer.clone() };
        for (k, v) in vals {
            match k.as_str() {
                "specifier" | "typeName" | "primChildren" | "properties" | "variantSetNames" | "variantChildren" => {}
                "variantSelection" => ps.meta.push(("variants".into(), v.clone())),
                "inheritPaths" => ps.meta.push(("inherits".into(), v.clone())),
                _ => ps.meta.push((k.clone(), v.clone())),
            }
        }
        // properties
        for pn in names(get(vals, "properties")) {
            let pp = format!("{path}.{pn}");
            let Some((ty, pv)) = by_path.get(&pp) else { continue };
            if *ty == 8 {
                if let Some(t) = get(pv, "targetPaths") {
                    ps.props.push((pn.clone(), t));
                }
                continue;
            }
            if let Some(v) = get(pv, "default") {
                ps.props.push((pn.clone(), v));
            }
            if let Some(v) = get(pv, "timeSamples") {
                ps.props.push((format!("{pn}.timeSamples"), v));
            }
            if let Some(v) = get(pv, "connectionPaths") {
                let first = v.items().first().map(|x| (*x).clone());
                if let Some(p) = first {
                    ps.props.push((format!("{pn}.connect"), p));
                }
            }
            for m in ["elementSize", "interpolation"] {
                if let Some(v) = get(pv, m) {
                    ps.props.push((format!("{pn}.{m}"), v));
                }
            }
        }
        // children
        for cn in names(get(vals, "primChildren")) {
            let cp = if path == "/" { format!("/{cn}") } else { format!("{path}/{cn}") };
            ps.children.push(build(c, by_path, &cp, &cn, get, names, depth + 1)?);
        }
        // variant sets: /P{set=} lists its variants, each body at /P{set=name}
        for set in names(get(vals, "variantSetNames")) {
            let sp = format!("{path}{{{set}=}}");
            let mut list = Vec::new();
            let variants = by_path.get(&sp).map(|(_, v)| names(get(v, "variantChildren"))).unwrap_or_default();
            for vn in variants {
                let vp = format!("{path}{{{set}={vn}}}");
                let mut body = build(c, by_path, &vp, name, get, names, depth + 1)?;
                body.spec = Spec::Over;
                list.push((vn, body));
            }
            ps.variants.push((set, list));
        }
        Ok(ps)
    }
    let root_vals = by_path.get("/").map(|x| x.1.clone()).unwrap_or_default();
    let mut meta = Vec::new();
    for (k, v) in &root_vals {
        match k.as_str() {
            "primChildren" => {}
            "subLayers" => meta.push((k.clone(), Val::List(v.items().iter().filter_map(|x| x.text().map(|s| Val::Ref(s.to_string(), None))).collect()))),
            _ => meta.push((k.clone(), v.clone())),
        }
    }
    let mut roots = Vec::new();
    for cn in names(get(&root_vals, "primChildren")) {
        roots.push(build(&c, &by_path, &format!("/{cn}"), &cn, &get, &names, 0)?);
    }
    Ok(Layer { meta, roots })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(n: &str) -> String {
        format!("{}/tests/usd/{n}", env!("CARGO_MANIFEST_DIR"))
    }

    /// Positions of every primitive at rest and at `t`.
    fn posed(path: &str, t: f32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, usize) {
        let g = crate::geom::load_glb(path).unwrap();
        let rest: Vec<[f32; 3]> = g.prims.iter().flat_map(|p| p.0.v.iter().map(|v| v.pos)).collect();
        let rig = g.rig.as_ref().unwrap();
        let ov = crate::anim::Over::default();
        let (gm, w) = rig.pose_full(Some(0), t, false, &ov, &[], &[], &[]);
        let anim: Vec<[f32; 3]> = (0..rig.prims.len()).flat_map(|pi| rig.skin(pi, &gm, &w, &ov).into_iter().map(|v| v.pos)).collect();
        (rest, anim, g.mats.len())
    }

    #[test]
    fn blender_crate_file_matches_its_text_export() {
        // tools/make_usd_fixtures.py: a 24×12 sphere skinned to a 2-bone armature, top bone keyed 0 → 90° about X
        let (ra, aa, ma) = posed(&fixture("blender.usda"), 1.0);
        let (rc, ac, mc) = posed(&fixture("blender.usdc"), 1.0);
        assert!(ra.len() > 1000);
        assert_eq!((ra.len(), ma), (rc.len(), mc));
        let close = |a: &[[f32; 3]], b: &[[f32; 3]]| a.iter().zip(b).all(|(x, y)| (glam::Vec3::from(*x) - glam::Vec3::from(*y)).length() < 1e-5);
        assert!(close(&ra, &rc) && close(&aa, &ac));
        // the sphere (center 0.5 above the top joint) swung from z 1.5 to y −0.5, z 1
        let center = |v: &[[f32; 3]]| v.iter().fold(glam::Vec3::ZERO, |a, p| a + glam::Vec3::from(*p)) / v.len() as f32;
        assert!((center(&rc) - glam::Vec3::new(0.0, 0.0, 1.5)).length() < 0.02, "{}", center(&rc));
        assert!((center(&ac) - glam::Vec3::new(0.0, -0.5, 1.0)).length() < 0.02, "{}", center(&ac));
    }

    #[test]
    fn converted_skeleton_layer_reads_like_the_text() {
        let text = super::super::tests::SKEL;
        let d = std::env::temp_dir().join(format!("lampiao_usdc_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("skel.usda");
        std::fs::write(&p, text).unwrap();
        let (ra, aa, _) = posed(p.to_str().unwrap(), 1.0);
        let (rc, ac, _) = posed(&fixture("skel.usdc"), 1.0);
        assert_eq!(ra, rc);
        assert_eq!(aa, ac);
    }

    #[test]
    fn lz4_and_integer_decoding() {
        // "abcabcabcabc": 3 literals then a match of 9 at offset 3
        let blk = [0x35u8, b'a', b'b', b'c', 3, 0, 0x00];
        // the trailing token carries zero literals and ends the block
        let out = lz4_block(&blk[..blk.len() - 1], 64).unwrap();
        assert_eq!(out, b"abcabcabcabc");
        // common value 1 (code 0), then int8 +5 (code 1), int16 −300 (code 2)
        let mut b = 1i32.to_le_bytes().to_vec();
        b.push(0b10_01_00);
        b.push(5);
        b.extend((-300i16).to_le_bytes());
        assert_eq!(decode_ints32(&b, 3).unwrap(), vec![1, 6, -294]);
        assert!((half(0x3c00) - 1.0).abs() < 1e-12 && (half(0xc000) + 2.0).abs() < 1e-12);
    }
}
