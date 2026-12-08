//! H.264 decoding and encoding via VideoToolbox, in full-range YUV 4:2:0 planes (420f).

use crate::apple::*;
use crate::demux::VideoMp4;
use crate::frame::Frame;
use anyhow::{bail, Result};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;

struct DecState {
    output: Vec<(i64, Frame)>,
    error: Option<i32>,
}

extern "C" fn cb_dec(refcon: *mut c_void, _src: *mut c_void, st: OSStatus, _flags: u32, img: CVPixelBufferRef, pts: CMTime, _d: CMTime) {
    let est = unsafe { &*(refcon as *const Mutex<DecState>) };
    let mut e = est.lock().unwrap();
    if st != 0 || img.is_null() {
        e.error = Some(st);
        return;
    }
    unsafe {
        CVPixelBufferLockBaseAddress(img, 1);
        let w = CVPixelBufferGetWidthOfPlane(img, 0);
        let h = CVPixelBufferGetHeightOfPlane(img, 0);
        let mut q = Frame::new(w, h);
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
        e.output.push((pts.value, q));
    }
}

/// Decodes the whole clip and hands the frames to `f` one by one, in presentation order.
/// Stops after `max` frames; if the clip has fewer, repeats the last one (like `tpad=stop_mode=clone`).
pub fn decode(path: &str, max: usize, mut f: impl FnMut(Frame) -> Result<()>) -> Result<usize> {
    let mp4 = VideoMp4::open(path)?;
    let mut ptrs: Vec<*const u8> = Vec::new();
    let mut tams: Vec<usize> = Vec::new();
    for p in mp4.sps.iter().chain(mp4.pps.iter()) {
        ptrs.push(p.as_ptr());
        tams.push(p.len());
    }
    let state = Box::new(Mutex::new(DecState { output: Vec::new(), error: None }));
    let mut emitted = 0usize;
    let mut last: Option<Frame> = None;
    unsafe {
        let mut fmt: CMFormatDescriptionRef = std::ptr::null();
        ok(CMVideoFormatDescriptionCreateFromH264ParameterSets(std::ptr::null(), ptrs.len(), ptrs.as_ptr(), tams.as_ptr(), mp4.nal_len as i32, &mut fmt), "H.264 format")?;
        let attrs = CfDict::new();
        attrs.set_i32(kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange as i32);
        let rec = VTDecompressionOutputCallbackRecord { callback: cb_dec, refcon: &*state as *const _ as *mut c_void };
        let mut sess: VTSessionRef = std::ptr::null();
        ok(VTDecompressionSessionCreate(std::ptr::null(), fmt, std::ptr::null(), attrs.as_ref(), &rec, &mut sess), "VTDecompressionSessionCreate")?;
        let mut queue: BTreeMap<i64, Frame> = BTreeMap::new();
        let mut outcome: Result<()> = Ok(());
        let mut emit = |q: Frame, emitted: &mut usize, last: &mut Option<Frame>| -> Result<()> {
            if *emitted < max {
                *last = Some(q.clone());
                f(q)?;
                *emitted += 1;
            }
            Ok(())
        };
        for a in &mp4.samples {
            let mut bb: CMBlockBufferRef = std::ptr::null();
            let dado = &mp4.data[a.off..a.off + a.len];
            let st = CMBlockBufferCreateWithMemoryBlock(std::ptr::null(), std::ptr::null_mut(), a.len, std::ptr::null(), std::ptr::null(), 0, a.len, 0, &mut bb);
            if st != 0 { outcome = Err(anyhow::anyhow!("CMBlockBuffer {st}")); break; }
            CMBlockBufferReplaceDataBytes(dado.as_ptr() as *const c_void, bb, 0, a.len);
            let tim = CMSampleTimingInfo { duration: CMTime::invalid(), pts: CMTime::new(a.pts, mp4.timescale as i32), dts: CMTime::new(a.dts, mp4.timescale as i32) };
            let mut sb: CMSampleBufferRef = std::ptr::null();
            let st = CMSampleBufferCreateReady(std::ptr::null(), bb, fmt, 1, 1, &tim, 1, &a.len, &mut sb);
            CFRelease(bb);
            if st != 0 { outcome = Err(anyhow::anyhow!("CMSampleBuffer {st}")); break; }
            let mut info = 0u32;
            let st = VTDecompressionSessionDecodeFrame(sess, sb, 0, std::ptr::null_mut(), &mut info);
            CFRelease(sb);
            if st != 0 { outcome = Err(anyhow::anyhow!("decodificando: OSStatus {st}")); break; }
            let fresh: Vec<(i64, Frame)> = {
                let mut e = state.lock().unwrap();
                if let Some(er) = e.error { outcome = Err(anyhow::anyhow!("decoder: OSStatus {er}")); }
                std::mem::take(&mut e.output)
            };
            if outcome.is_err() { break; }
            for (p, q) in fresh { queue.insert(p, q); }
            // reorder depth: x264 B-frames fit in 4
            while queue.len() > 4 {
                let (_, q) = queue.pop_first().unwrap();
                emit(q, &mut emitted, &mut last)?;
            }
        }
        VTDecompressionSessionWaitForAsynchronousFrames(sess);
        VTDecompressionSessionInvalidate(sess);
        CFRelease(sess);
        CFRelease(fmt);
        outcome?;
        for (p, q) in std::mem::take(&mut state.lock().unwrap().output) { queue.insert(p, q); }
        while let Some((_, q)) = queue.pop_first() { emit(q, &mut emitted, &mut last)?; }
        let Some(u) = last else { bail!("{path}: no frame decoded") };
        while emitted < max {
            f(u.clone())?;
            emitted += 1;
        }
    }
    Ok(emitted)
}

pub struct SampleH264 {
    pub data: Vec<u8>,
    pub key: bool,
}

struct EncState {
    output: Vec<SampleH264>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    error: Option<i32>,
}

extern "C" fn cb_enc(refcon: *mut c_void, _src: *mut c_void, st: OSStatus, _flags: u32, sb: CMSampleBufferRef) {
    let est = unsafe { &*(refcon as *const Mutex<EncState>) };
    let mut e = est.lock().unwrap();
    if st != 0 || sb.is_null() {
        e.error = Some(st);
        return;
    }
    unsafe {
        let mut key = true;
        let arr = CMSampleBufferGetSampleAttachmentsArray(sb, 0);
        if !arr.is_null() && CFArrayGetCount(arr) > 0 {
            let d = CFArrayGetValueAtIndex(arr, 0);
            let v = CFDictionaryGetValue(d, kCMSampleAttachmentKey_NotSync);
            if !v.is_null() && CFBooleanGetValue(v) != 0 { key = false; }
        }
        if e.sps.is_empty() {
            let fmt = CMSampleBufferGetFormatDescription(sb);
            for (i, target) in [0usize, 1].iter().enumerate() {
                let (mut p, mut l, mut c, mut nl) = (std::ptr::null(), 0usize, 0usize, 0i32);
                if CMVideoFormatDescriptionGetH264ParameterSetAtIndex(fmt, *target, &mut p, &mut l, &mut c, &mut nl) == 0 {
                    let v = std::slice::from_raw_parts(p, l).to_vec();
                    if i == 0 { e.sps = v } else { e.pps = v }
                }
            }
        }
        let bb = CMSampleBufferGetDataBuffer(sb);
        let n = CMBlockBufferGetDataLength(bb);
        let mut data = vec![0u8; n];
        CMBlockBufferCopyDataBytes(bb, 0, n, data.as_mut_ptr() as *mut c_void);
        e.output.push(SampleH264 { data, key });
    }
}

pub struct Encoder {
    sess: VTSessionRef,
    state: Box<Mutex<EncState>>,
    w: usize,
    h: usize,
    fps: i32,
    n: i64,
}

unsafe impl Send for Encoder {}

pub struct OutputH264 {
    pub samples: Vec<SampleH264>,
    pub sps: Vec<u8>,
    pub pps: Vec<u8>,
}

impl Encoder {
    pub fn new(w: usize, h: usize, fps: i32, bitrate: i32, quality: Option<f64>) -> Result<Self> {
        let state = Box::new(Mutex::new(EncState { output: Vec::new(), sps: Vec::new(), pps: Vec::new(), error: None }));
        unsafe {
            let attrs = CfDict::new();
            attrs.set_i32(kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange as i32);
            attrs.set_i32(kCVPixelBufferWidthKey, w as i32);
            attrs.set_i32(kCVPixelBufferHeightKey, h as i32);
            let mut sess: VTSessionRef = std::ptr::null();
            ok(
                VTCompressionSessionCreate(std::ptr::null(), w as i32, h as i32, kCMVideoCodecType_H264, std::ptr::null(), attrs.as_ref(), std::ptr::null(), cb_enc, &*state as *const _ as *mut c_void, &mut sess),
                "VTCompressionSessionCreate",
            )?;
            VTSessionSetProperty(sess, kVTCompressionPropertyKey_RealTime, kCFBooleanFalse as CFTypeRef);
            VTSessionSetProperty(sess, kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_H264_High_AutoLevel);
            VTSessionSetProperty(sess, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse as CFTypeRef);
            VTSessionSetProperty(sess, kVTCompressionPropertyKey_H264EntropyMode, kVTH264EntropyMode_CABAC);
            VTSessionSetProperty(sess, kVTCompressionPropertyKey_YCbCrMatrix, kCVImageBufferYCbCrMatrix_ITU_R_601_4);
            set_prop_i32(sess, kVTCompressionPropertyKey_ExpectedFrameRate, fps);
            set_prop_i32(sess, kVTCompressionPropertyKey_MaxKeyFrameInterval, fps * 10);
            if let Some(q) = quality {
                ok(set_prop_f64(sess, kVTCompressionPropertyKey_Quality, q), "Quality")?;
            } else {
                ok(set_prop_i32(sess, kVTCompressionPropertyKey_AverageBitRate, bitrate), "AverageBitRate")?;
            }
            ok(VTCompressionSessionPrepareToEncodeFrames(sess), "PrepareToEncodeFrames")?;
            Ok(Encoder { sess, state, w, h, fps, n: 0 })
        }
    }

    pub fn send(&mut self, q: &Frame) -> Result<()> {
        if q.w != self.w || q.h != self.h { bail!("frame {}x{} ≠ {}x{}", q.w, q.h, self.w, self.h); }
        unsafe {
            let pool = VTCompressionSessionGetPixelBufferPool(self.sess);
            if pool.is_null() { bail!("no VideoToolbox pixel buffer pool"); }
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
        if let Some(er) = self.state.lock().unwrap().error { bail!("encoder: OSStatus {er}"); }
        Ok(())
    }

    pub fn finish(self) -> Result<OutputH264> {
        unsafe {
            ok(VTCompressionSessionCompleteFrames(self.sess, CMTime::invalid()), "CompleteFrames")?;
            VTCompressionSessionInvalidate(self.sess);
            CFRelease(self.sess);
        }
        let mut e = self.state.lock().unwrap();
        if let Some(er) = e.error { bail!("encoder: OSStatus {er}"); }
        if e.output.len() as i64 != self.n { bail!("encoder returned {} of {} frames", e.output.len(), self.n); }
        Ok(OutputH264 { samples: std::mem::take(&mut e.output), sps: std::mem::take(&mut e.sps), pps: std::mem::take(&mut e.pps) })
    }
}
