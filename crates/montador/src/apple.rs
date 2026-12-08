//! Minimal FFI for CoreFoundation, CoreMedia, CoreVideo, VideoToolbox and AudioToolbox.
//! Only what the assembler uses; opaque types become `*const c_void`.
#![allow(non_upper_case_globals, non_snake_case, dead_code)]

use std::ffi::c_void;

pub type OSStatus = i32;
pub type CFTypeRef = *const c_void;
pub type CFStringRef = *const c_void;
pub type CFDictionaryRef = *const c_void;
pub type CFMutableDictionaryRef = *mut c_void;
pub type CFArrayRef = *const c_void;
pub type CFNumberRef = *const c_void;
pub type CFBooleanRef = *const c_void;
pub type CFAllocatorRef = *const c_void;
pub type CMFormatDescriptionRef = *const c_void;
pub type CMSampleBufferRef = *const c_void;
pub type CMBlockBufferRef = *const c_void;
pub type CVPixelBufferRef = *const c_void;
pub type CVPixelBufferPoolRef = *const c_void;
pub type VTSessionRef = *const c_void;
pub type AudioConverterRef = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CMTime {
    pub value: i64,
    pub timescale: i32,
    pub flags: u32,
    pub epoch: i64,
}
impl CMTime {
    pub fn new(value: i64, timescale: i32) -> Self { CMTime { value, timescale, flags: 1, epoch: 0 } }
    pub fn invalid() -> Self { CMTime { value: 0, timescale: 0, flags: 0, epoch: 0 } }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMSampleTimingInfo {
    pub duration: CMTime,
    pub pts: CMTime,
    pub dts: CMTime,
}

#[repr(C)]
pub struct VTDecompressionOutputCallbackRecord {
    pub callback: extern "C" fn(*mut c_void, *mut c_void, OSStatus, u32, CVPixelBufferRef, CMTime, CMTime),
    pub refcon: *mut c_void,
}

pub type VTCompressionOutputCallback = extern "C" fn(*mut c_void, *mut c_void, OSStatus, u32, CMSampleBufferRef);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AudioStreamBasicDescription {
    pub mSampleRate: f64,
    pub mFormatID: u32,
    pub mFormatFlags: u32,
    pub mBytesPerPacket: u32,
    pub mFramesPerPacket: u32,
    pub mBytesPerFrame: u32,
    pub mChannelsPerFrame: u32,
    pub mBitsPerChannel: u32,
    pub mReserved: u32,
}

#[repr(C)]
pub struct AudioBuffer {
    pub mNumberChannels: u32,
    pub mDataByteSize: u32,
    pub mData: *mut c_void,
}

#[repr(C)]
pub struct AudioBufferList {
    pub mNumberBuffers: u32,
    pub mBuffers: [AudioBuffer; 1],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AudioStreamPacketDescription {
    pub mStartOffset: i64,
    pub mVariableFramesInPacket: u32,
    pub mDataByteSize: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AudioConverterPrimeInfo {
    pub leadingFrames: u32,
    pub trailingFrames: u32,
}

pub type AudioConverterComplexInputDataProc = extern "C" fn(
    AudioConverterRef,
    *mut u32,
    *mut AudioBufferList,
    *mut *mut AudioStreamPacketDescription,
    *mut c_void,
) -> OSStatus;

pub const fn fourcc(s: &[u8; 4]) -> u32 {
    ((s[0] as u32) << 24) | ((s[1] as u32) << 16) | ((s[2] as u32) << 8) | (s[3] as u32)
}

pub const kCFNumberSInt32Type: isize = 3;
pub const kCFNumberFloat64Type: isize = 6;
pub const kCVPixelFormatType_420YpCbCr8BiPlanarFullRange: u32 = fourcc(b"420f");
pub const kCMVideoCodecType_H264: u32 = fourcc(b"avc1");
pub const kAudioFormatLinearPCM: u32 = fourcc(b"lpcm");
pub const kAudioFormatMPEG4AAC: u32 = fourcc(b"aac ");
pub const kAudioConverterEncodeBitRate: u32 = fourcc(b"brat");
pub const kAudioConverterPrimeInfo: u32 = fourcc(b"prim");
pub const kAudioConverterCodecQuality: u32 = fourcc(b"cdqu");
pub const kAudioConverterCompressionMagicCookie: u32 = fourcc(b"kmgc");

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    pub static kCFTypeDictionaryKeyCallBacks: c_void;
    pub static kCFTypeDictionaryValueCallBacks: c_void;
    pub static kCFBooleanTrue: CFBooleanRef;
    pub static kCFBooleanFalse: CFBooleanRef;
    pub fn CFRelease(cf: CFTypeRef);
    pub fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
    pub fn CFDictionaryCreateMutable(a: CFAllocatorRef, cap: isize, kcb: *const c_void, vcb: *const c_void) -> CFMutableDictionaryRef;
    pub fn CFDictionarySetValue(d: CFMutableDictionaryRef, k: *const c_void, v: *const c_void);
    pub fn CFDictionaryGetValue(d: CFDictionaryRef, k: *const c_void) -> *const c_void;
    pub fn CFNumberCreate(a: CFAllocatorRef, t: isize, v: *const c_void) -> CFNumberRef;
    pub fn CFArrayGetCount(a: CFArrayRef) -> isize;
    pub fn CFArrayGetValueAtIndex(a: CFArrayRef, i: isize) -> *const c_void;
    pub fn CFBooleanGetValue(b: CFBooleanRef) -> u8;
}

#[link(name = "CoreMedia", kind = "framework")]
extern "C" {
    pub static kCMSampleAttachmentKey_NotSync: CFStringRef;
    pub fn CMVideoFormatDescriptionCreateFromH264ParameterSets(
        a: CFAllocatorRef, count: usize, ptrs: *const *const u8, sizes: *const usize, nal_len: i32, out: *mut CMFormatDescriptionRef,
    ) -> OSStatus;
    pub fn CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
        d: CMFormatDescriptionRef, idx: usize, ptr: *mut *const u8, size: *mut usize, count: *mut usize, nal_len: *mut i32,
    ) -> OSStatus;
    pub fn CMBlockBufferCreateWithMemoryBlock(
        a: CFAllocatorRef, mem: *mut c_void, len: usize, block_alloc: CFAllocatorRef, custom: *const c_void,
        off: usize, data_len: usize, flags: u32, out: *mut CMBlockBufferRef,
    ) -> OSStatus;
    pub fn CMBlockBufferReplaceDataBytes(src: *const c_void, dst: CMBlockBufferRef, off: usize, len: usize) -> OSStatus;
    pub fn CMBlockBufferGetDataLength(b: CMBlockBufferRef) -> usize;
    pub fn CMBlockBufferCopyDataBytes(b: CMBlockBufferRef, off: usize, len: usize, dst: *mut c_void) -> OSStatus;
    pub fn CMSampleBufferCreateReady(
        a: CFAllocatorRef, data: CMBlockBufferRef, fmt: CMFormatDescriptionRef, n: isize, nt: isize,
        timing: *const CMSampleTimingInfo, ns: isize, sizes: *const usize, out: *mut CMSampleBufferRef,
    ) -> OSStatus;
    pub fn CMSampleBufferGetDataBuffer(s: CMSampleBufferRef) -> CMBlockBufferRef;
    pub fn CMSampleBufferGetFormatDescription(s: CMSampleBufferRef) -> CMFormatDescriptionRef;
    pub fn CMSampleBufferGetSampleAttachmentsArray(s: CMSampleBufferRef, create: u8) -> CFArrayRef;
}

#[link(name = "CoreVideo", kind = "framework")]
extern "C" {
    pub static kCVPixelBufferPixelFormatTypeKey: CFStringRef;
    pub static kCVPixelBufferWidthKey: CFStringRef;
    pub static kCVPixelBufferHeightKey: CFStringRef;
    pub static kCVImageBufferYCbCrMatrixKey: CFStringRef;
    pub static kCVImageBufferYCbCrMatrix_ITU_R_601_4: CFStringRef;
    pub fn CVPixelBufferLockBaseAddress(pb: CVPixelBufferRef, flags: u64) -> i32;
    pub fn CVPixelBufferUnlockBaseAddress(pb: CVPixelBufferRef, flags: u64) -> i32;
    pub fn CVPixelBufferGetBaseAddressOfPlane(pb: CVPixelBufferRef, plane: usize) -> *mut u8;
    pub fn CVPixelBufferGetBytesPerRowOfPlane(pb: CVPixelBufferRef, plane: usize) -> usize;
    pub fn CVPixelBufferGetWidthOfPlane(pb: CVPixelBufferRef, plane: usize) -> usize;
    pub fn CVPixelBufferGetHeightOfPlane(pb: CVPixelBufferRef, plane: usize) -> usize;
    pub fn CVPixelBufferGetPixelFormatType(pb: CVPixelBufferRef) -> u32;
    pub fn CVPixelBufferPoolCreatePixelBuffer(a: CFAllocatorRef, pool: CVPixelBufferPoolRef, out: *mut CVPixelBufferRef) -> i32;
    pub fn CVBufferSetAttachment(b: CVPixelBufferRef, k: CFStringRef, v: CFTypeRef, mode: u32);
}

#[link(name = "VideoToolbox", kind = "framework")]
extern "C" {
    pub static kVTCompressionPropertyKey_RealTime: CFStringRef;
    pub static kVTCompressionPropertyKey_ProfileLevel: CFStringRef;
    pub static kVTProfileLevel_H264_High_AutoLevel: CFStringRef;
    pub static kVTCompressionPropertyKey_AllowFrameReordering: CFStringRef;
    pub static kVTCompressionPropertyKey_AverageBitRate: CFStringRef;
    pub static kVTCompressionPropertyKey_ExpectedFrameRate: CFStringRef;
    pub static kVTCompressionPropertyKey_MaxKeyFrameInterval: CFStringRef;
    pub static kVTCompressionPropertyKey_Quality: CFStringRef;
    pub static kVTCompressionPropertyKey_YCbCrMatrix: CFStringRef;
    pub static kVTCompressionPropertyKey_H264EntropyMode: CFStringRef;
    pub static kVTH264EntropyMode_CABAC: CFStringRef;
    pub fn VTDecompressionSessionCreate(
        a: CFAllocatorRef, fmt: CMFormatDescriptionRef, spec: CFDictionaryRef, attrs: CFDictionaryRef,
        cb: *const VTDecompressionOutputCallbackRecord, out: *mut VTSessionRef,
    ) -> OSStatus;
    pub fn VTDecompressionSessionDecodeFrame(s: VTSessionRef, sb: CMSampleBufferRef, flags: u32, refcon: *mut c_void, info: *mut u32) -> OSStatus;
    pub fn VTDecompressionSessionWaitForAsynchronousFrames(s: VTSessionRef) -> OSStatus;
    pub fn VTDecompressionSessionInvalidate(s: VTSessionRef);
    pub fn VTCompressionSessionCreate(
        a: CFAllocatorRef, w: i32, h: i32, codec: u32, spec: CFDictionaryRef, src_attrs: CFDictionaryRef,
        data_alloc: CFAllocatorRef, cb: VTCompressionOutputCallback, refcon: *mut c_void, out: *mut VTSessionRef,
    ) -> OSStatus;
    pub fn VTSessionSetProperty(s: VTSessionRef, k: CFStringRef, v: CFTypeRef) -> OSStatus;
    pub fn VTCompressionSessionPrepareToEncodeFrames(s: VTSessionRef) -> OSStatus;
    pub fn VTCompressionSessionGetPixelBufferPool(s: VTSessionRef) -> CVPixelBufferPoolRef;
    pub fn VTCompressionSessionEncodeFrame(
        s: VTSessionRef, pb: CVPixelBufferRef, pts: CMTime, dur: CMTime, props: CFDictionaryRef, refcon: *mut c_void, info: *mut u32,
    ) -> OSStatus;
    pub fn VTCompressionSessionCompleteFrames(s: VTSessionRef, until: CMTime) -> OSStatus;
    pub fn VTCompressionSessionInvalidate(s: VTSessionRef);
}

#[link(name = "AudioToolbox", kind = "framework")]
extern "C" {
    pub fn AudioConverterNew(i: *const AudioStreamBasicDescription, o: *const AudioStreamBasicDescription, out: *mut AudioConverterRef) -> OSStatus;
    pub fn AudioConverterDispose(c: AudioConverterRef) -> OSStatus;
    pub fn AudioConverterSetProperty(c: AudioConverterRef, id: u32, size: u32, data: *const c_void) -> OSStatus;
    pub fn AudioConverterGetProperty(c: AudioConverterRef, id: u32, size: *mut u32, data: *mut c_void) -> OSStatus;
    pub fn AudioConverterFillComplexBuffer(
        c: AudioConverterRef, proc_: AudioConverterComplexInputDataProc, user: *mut c_void, packets: *mut u32,
        out: *mut AudioBufferList, desc: *mut AudioStreamPacketDescription,
    ) -> OSStatus;
}

pub fn ok(st: OSStatus, what: &str) -> anyhow::Result<()> {
    if st != 0 { anyhow::bail!("{what}: OSStatus {st}") }
    Ok(())
}

/// Mutable CF dictionary with CFType keys/values, released on Drop.
pub struct CfDict(pub CFMutableDictionaryRef);
impl CfDict {
    pub fn new() -> Self {
        unsafe { CfDict(CFDictionaryCreateMutable(std::ptr::null(), 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)) }
    }
    pub fn set(&self, k: CFStringRef, v: CFTypeRef) { unsafe { CFDictionarySetValue(self.0, k, v) } }
    pub fn set_i32(&self, k: CFStringRef, v: i32) {
        unsafe {
            let n = CFNumberCreate(std::ptr::null(), kCFNumberSInt32Type, &v as *const i32 as *const c_void);
            self.set(k, n);
            CFRelease(n);
        }
    }
    pub fn as_ref(&self) -> CFDictionaryRef { self.0 as CFDictionaryRef }
}
impl Drop for CfDict {
    fn drop(&mut self) { unsafe { CFRelease(self.0 as CFTypeRef) } }
}

pub fn set_prop_i32(s: VTSessionRef, k: CFStringRef, v: i32) -> OSStatus {
    unsafe {
        let n = CFNumberCreate(std::ptr::null(), kCFNumberSInt32Type, &v as *const i32 as *const c_void);
        let st = VTSessionSetProperty(s, k, n);
        CFRelease(n);
        st
    }
}
pub fn set_prop_f64(s: VTSessionRef, k: CFStringRef, v: f64) -> OSStatus {
    unsafe {
        let n = CFNumberCreate(std::ptr::null(), kCFNumberFloat64Type, &v as *const f64 as *const c_void);
        let st = VTSessionSetProperty(s, k, n);
        CFRelease(n);
        st
    }
}
