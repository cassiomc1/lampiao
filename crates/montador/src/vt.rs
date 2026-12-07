//! Decodificação e codificação H.264 via VideoToolbox, em planos YUV 4:2:0 full range (420f).

use crate::apple::*;
use crate::demux::VideoMp4;
use crate::quadro::Quadro;
use anyhow::{bail, Result};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;

struct EstadoDec {
    saida: Vec<(i64, Quadro)>,
    erro: Option<i32>,
}

extern "C" fn cb_dec(refcon: *mut c_void, _src: *mut c_void, st: OSStatus, _flags: u32, img: CVPixelBufferRef, pts: CMTime, _d: CMTime) {
    let est = unsafe { &*(refcon as *const Mutex<EstadoDec>) };
    let mut e = est.lock().unwrap();
    if st != 0 || img.is_null() {
        e.erro = Some(st);
        return;
    }
    unsafe {
        CVPixelBufferLockBaseAddress(img, 1);
        let w = CVPixelBufferGetWidthOfPlane(img, 0);
        let h = CVPixelBufferGetHeightOfPlane(img, 0);
        let mut q = Quadro::novo(w, h);
        let py = CVPixelBufferGetBaseAddressOfPlane(img, 0);
        let sy = CVPixelBufferGetBytesPerRowOfPlane(img, 0);
        for r in 0..h {
            std::ptr::copy_nonoverlapping(py.add(r * sy), q.y[r * w..].as_mut_ptr(), w);
        }
        let puv = CVPixelBufferGetBaseAddressOfPlane(img, 1);
        let suv = CVPixelBufferGetBytesPerRowOfPlane(img, 1);
        let (cw, ch) = (w / 2, h / 2);
        for r in 0..ch {
            let lin = std::slice::from_raw_parts(puv.add(r * suv), cw * 2);
            for c in 0..cw {
                q.u[r * cw + c] = lin[2 * c];
                q.v[r * cw + c] = lin[2 * c + 1];
            }
        }
        CVPixelBufferUnlockBaseAddress(img, 1);
        e.saida.push((pts.value, q));
    }
}

/// Decodifica o clipe inteiro e entrega os quadros em ordem de apresentação, um a um, a `f`.
/// Para após `max` quadros; se o clipe tiver menos, repete o último (como `tpad=stop_mode=clone`).
pub fn decodificar(path: &str, max: usize, mut f: impl FnMut(Quadro) -> Result<()>) -> Result<usize> {
    let mp4 = VideoMp4::abrir(path)?;
    let mut ptrs: Vec<*const u8> = Vec::new();
    let mut tams: Vec<usize> = Vec::new();
    for p in mp4.sps.iter().chain(mp4.pps.iter()) {
        ptrs.push(p.as_ptr());
        tams.push(p.len());
    }
    let estado = Box::new(Mutex::new(EstadoDec { saida: Vec::new(), erro: None }));
    let mut emitidos = 0usize;
    let mut ultimo: Option<Quadro> = None;
    unsafe {
        let mut fmt: CMFormatDescriptionRef = std::ptr::null();
        ok(CMVideoFormatDescriptionCreateFromH264ParameterSets(std::ptr::null(), ptrs.len(), ptrs.as_ptr(), tams.as_ptr(), mp4.nal_len as i32, &mut fmt), "formato H.264")?;
        let attrs = CfDict::new();
        attrs.set_i32(kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange as i32);
        let rec = VTDecompressionOutputCallbackRecord { callback: cb_dec, refcon: &*estado as *const _ as *mut c_void };
        let mut sess: VTSessionRef = std::ptr::null();
        ok(VTDecompressionSessionCreate(std::ptr::null(), fmt, std::ptr::null(), attrs.as_ref(), &rec, &mut sess), "VTDecompressionSessionCreate")?;
        let mut fila: BTreeMap<i64, Quadro> = BTreeMap::new();
        let mut resultado: Result<()> = Ok(());
        let mut emite = |q: Quadro, emitidos: &mut usize, ultimo: &mut Option<Quadro>| -> Result<()> {
            if *emitidos < max {
                *ultimo = Some(q.clone());
                f(q)?;
                *emitidos += 1;
            }
            Ok(())
        };
        for a in &mp4.amostras {
            let mut bb: CMBlockBufferRef = std::ptr::null();
            let dado = &mp4.dados[a.off..a.off + a.len];
            let st = CMBlockBufferCreateWithMemoryBlock(std::ptr::null(), std::ptr::null_mut(), a.len, std::ptr::null(), std::ptr::null(), 0, a.len, 0, &mut bb);
            if st != 0 { resultado = Err(anyhow::anyhow!("CMBlockBuffer {st}")); break; }
            CMBlockBufferReplaceDataBytes(dado.as_ptr() as *const c_void, bb, 0, a.len);
            let tim = CMSampleTimingInfo { duration: CMTime::invalid(), pts: CMTime::new(a.pts, mp4.timescale as i32), dts: CMTime::new(a.dts, mp4.timescale as i32) };
            let mut sb: CMSampleBufferRef = std::ptr::null();
            let st = CMSampleBufferCreateReady(std::ptr::null(), bb, fmt, 1, 1, &tim, 1, &a.len, &mut sb);
            CFRelease(bb);
            if st != 0 { resultado = Err(anyhow::anyhow!("CMSampleBuffer {st}")); break; }
            let mut info = 0u32;
            let st = VTDecompressionSessionDecodeFrame(sess, sb, 0, std::ptr::null_mut(), &mut info);
            CFRelease(sb);
            if st != 0 { resultado = Err(anyhow::anyhow!("decodificando: OSStatus {st}")); break; }
            let novos: Vec<(i64, Quadro)> = {
                let mut e = estado.lock().unwrap();
                if let Some(er) = e.erro { resultado = Err(anyhow::anyhow!("decodificador: OSStatus {er}")); }
                std::mem::take(&mut e.saida)
            };
            if resultado.is_err() { break; }
            for (p, q) in novos { fila.insert(p, q); }
            // profundidade de reordenação: B-frames do x264 cabem em 4
            while fila.len() > 4 {
                let (_, q) = fila.pop_first().unwrap();
                emite(q, &mut emitidos, &mut ultimo)?;
            }
        }
        VTDecompressionSessionWaitForAsynchronousFrames(sess);
        VTDecompressionSessionInvalidate(sess);
        CFRelease(sess);
        CFRelease(fmt);
        resultado?;
        for (p, q) in std::mem::take(&mut estado.lock().unwrap().saida) { fila.insert(p, q); }
        while let Some((_, q)) = fila.pop_first() { emite(q, &mut emitidos, &mut ultimo)?; }
        let Some(u) = ultimo else { bail!("{path}: nenhum quadro decodificado") };
        while emitidos < max {
            f(u.clone())?;
            emitidos += 1;
        }
    }
    Ok(emitidos)
}

pub struct AmostraH264 {
    pub dados: Vec<u8>,
    pub chave: bool,
}

struct EstadoEnc {
    saida: Vec<AmostraH264>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    erro: Option<i32>,
}

extern "C" fn cb_enc(refcon: *mut c_void, _src: *mut c_void, st: OSStatus, _flags: u32, sb: CMSampleBufferRef) {
    let est = unsafe { &*(refcon as *const Mutex<EstadoEnc>) };
    let mut e = est.lock().unwrap();
    if st != 0 || sb.is_null() {
        e.erro = Some(st);
        return;
    }
    unsafe {
        let mut chave = true;
        let arr = CMSampleBufferGetSampleAttachmentsArray(sb, 0);
        if !arr.is_null() && CFArrayGetCount(arr) > 0 {
            let d = CFArrayGetValueAtIndex(arr, 0);
            let v = CFDictionaryGetValue(d, kCMSampleAttachmentKey_NotSync);
            if !v.is_null() && CFBooleanGetValue(v) != 0 { chave = false; }
        }
        if e.sps.is_empty() {
            let fmt = CMSampleBufferGetFormatDescription(sb);
            for (i, alvo) in [0usize, 1].iter().enumerate() {
                let (mut p, mut l, mut c, mut nl) = (std::ptr::null(), 0usize, 0usize, 0i32);
                if CMVideoFormatDescriptionGetH264ParameterSetAtIndex(fmt, *alvo, &mut p, &mut l, &mut c, &mut nl) == 0 {
                    let v = std::slice::from_raw_parts(p, l).to_vec();
                    if i == 0 { e.sps = v } else { e.pps = v }
                }
            }
        }
        let bb = CMSampleBufferGetDataBuffer(sb);
        let n = CMBlockBufferGetDataLength(bb);
        let mut dados = vec![0u8; n];
        CMBlockBufferCopyDataBytes(bb, 0, n, dados.as_mut_ptr() as *mut c_void);
        e.saida.push(AmostraH264 { dados, chave });
    }
}

pub struct Codificador {
    sess: VTSessionRef,
    estado: Box<Mutex<EstadoEnc>>,
    w: usize,
    h: usize,
    fps: i32,
    n: i64,
}

unsafe impl Send for Codificador {}

pub struct SaidaH264 {
    pub amostras: Vec<AmostraH264>,
    pub sps: Vec<u8>,
    pub pps: Vec<u8>,
}

impl Codificador {
    pub fn novo(w: usize, h: usize, fps: i32, bitrate: i32, qualidade: Option<f64>) -> Result<Self> {
        let estado = Box::new(Mutex::new(EstadoEnc { saida: Vec::new(), sps: Vec::new(), pps: Vec::new(), erro: None }));
        unsafe {
            let attrs = CfDict::new();
            attrs.set_i32(kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange as i32);
            attrs.set_i32(kCVPixelBufferWidthKey, w as i32);
            attrs.set_i32(kCVPixelBufferHeightKey, h as i32);
            let mut sess: VTSessionRef = std::ptr::null();
            ok(
                VTCompressionSessionCreate(std::ptr::null(), w as i32, h as i32, kCMVideoCodecType_H264, std::ptr::null(), attrs.as_ref(), std::ptr::null(), cb_enc, &*estado as *const _ as *mut c_void, &mut sess),
                "VTCompressionSessionCreate",
            )?;
            VTSessionSetProperty(sess, kVTCompressionPropertyKey_RealTime, kCFBooleanFalse as CFTypeRef);
            VTSessionSetProperty(sess, kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_H264_High_AutoLevel);
            VTSessionSetProperty(sess, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse as CFTypeRef);
            VTSessionSetProperty(sess, kVTCompressionPropertyKey_H264EntropyMode, kVTH264EntropyMode_CABAC);
            VTSessionSetProperty(sess, kVTCompressionPropertyKey_YCbCrMatrix, kCVImageBufferYCbCrMatrix_ITU_R_601_4);
            set_prop_i32(sess, kVTCompressionPropertyKey_ExpectedFrameRate, fps);
            set_prop_i32(sess, kVTCompressionPropertyKey_MaxKeyFrameInterval, fps * 10);
            if let Some(q) = qualidade {
                ok(set_prop_f64(sess, kVTCompressionPropertyKey_Quality, q), "Quality")?;
            } else {
                ok(set_prop_i32(sess, kVTCompressionPropertyKey_AverageBitRate, bitrate), "AverageBitRate")?;
            }
            ok(VTCompressionSessionPrepareToEncodeFrames(sess), "PrepareToEncodeFrames")?;
            Ok(Codificador { sess, estado, w, h, fps, n: 0 })
        }
    }

    pub fn enviar(&mut self, q: &Quadro) -> Result<()> {
        if q.w != self.w || q.h != self.h { bail!("quadro {}x{} ≠ {}x{}", q.w, q.h, self.w, self.h); }
        unsafe {
            let pool = VTCompressionSessionGetPixelBufferPool(self.sess);
            if pool.is_null() { bail!("sem pool de pixel buffer do VideoToolbox"); }
            let mut pb: CVPixelBufferRef = std::ptr::null();
            if CVPixelBufferPoolCreatePixelBuffer(std::ptr::null(), pool, &mut pb) != 0 { bail!("CVPixelBufferPoolCreatePixelBuffer"); }
            CVPixelBufferLockBaseAddress(pb, 0);
            let py = CVPixelBufferGetBaseAddressOfPlane(pb, 0);
            let sy = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
            for r in 0..self.h {
                std::ptr::copy_nonoverlapping(q.y[r * self.w..].as_ptr(), py.add(r * sy), self.w);
            }
            let puv = CVPixelBufferGetBaseAddressOfPlane(pb, 1);
            let suv = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
            let (cw, ch) = (self.w / 2, self.h / 2);
            for r in 0..ch {
                let lin = std::slice::from_raw_parts_mut(puv.add(r * suv), cw * 2);
                let (u, v) = (&q.u[r * cw..(r + 1) * cw], &q.v[r * cw..(r + 1) * cw]);
                for c in 0..cw {
                    lin[2 * c] = u[c];
                    lin[2 * c + 1] = v[c];
                }
            }
            CVPixelBufferUnlockBaseAddress(pb, 0);
            CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_601_4, 1);
            let st = VTCompressionSessionEncodeFrame(self.sess, pb, CMTime::new(self.n, self.fps), CMTime::new(1, self.fps), std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut());
            CFRelease(pb);
            ok(st, "VTCompressionSessionEncodeFrame")?;
        }
        self.n += 1;
        if let Some(er) = self.estado.lock().unwrap().erro { bail!("codificador: OSStatus {er}"); }
        Ok(())
    }

    pub fn terminar(self) -> Result<SaidaH264> {
        unsafe {
            ok(VTCompressionSessionCompleteFrames(self.sess, CMTime::invalid()), "CompleteFrames")?;
            VTCompressionSessionInvalidate(self.sess);
            CFRelease(self.sess);
        }
        let mut e = self.estado.lock().unwrap();
        if let Some(er) = e.erro { bail!("codificador: OSStatus {er}"); }
        if e.saida.len() as i64 != self.n { bail!("codificador devolveu {} de {} quadros", e.saida.len(), self.n); }
        Ok(SaidaH264 { amostras: std::mem::take(&mut e.saida), sps: std::mem::take(&mut e.sps), pps: std::mem::take(&mut e.pps) })
    }
}
