//! `lampiao montar`: native assembly of the final video (no ffmpeg). macOS only.
//!
//! Input: a JSON plan (see `Plan`) with the per-scene video segments, the caption layer
//! (RGBA PNGs with durations, like the concat demuxer), the audio stems and the loudness targets.
//! Output: H.264 MP4 (VideoToolbox) + 48 kHz stereo AAC-LC (AudioToolbox).

#[cfg(target_os = "macos")]
pub mod apple;
#[cfg(target_os = "macos")]
pub mod audio;
#[cfg(target_os = "macos")]
pub mod demux;
#[cfg(target_os = "macos")]
pub mod mux;
pub mod frame;
#[cfg(target_os = "macos")]
pub mod vt;

use serde::{Deserialize, Serialize};

#[derive(Deserialize, Clone)]
pub struct Plan {
    pub w: usize,
    pub h: usize,
    pub fps: u32,
    /// final duration in seconds (trims video and audio)
    pub dur: f64,
    pub video: PlanVideo,
    pub audio: PlanAudio,
}

#[derive(Deserialize, Clone)]
pub struct PlanVideo {
    #[serde(rename = "segmentos")]
    pub segments: Vec<Segment>,
    #[serde(default)]
    #[serde(rename = "nitidez")]
    pub sharpness: f32,
    #[serde(default)]
    #[serde(rename = "camada")]
    pub layer: Vec<LayerItem>,
    /// convert the RGBA layer to limited-range YUV (default: full range, like the base video;
    /// measured against the ffmpeg reference, full range is the one that matches)
    #[serde(default)]
    #[serde(rename = "camada_faixa_limitada")]
    pub layer_limited_range: bool,
    /// time grid of the layer starts (25 = like ffmpeg's concat+image2; 0 = exact)
    #[serde(default = "default_grid")]
    #[serde(rename = "camada_grade")]
    pub layer_grid: f64,
    #[serde(default = "default_bitrate")]
    pub bitrate: i32,
    /// 0..1: VideoToolbox quality mode instead of average bitrate
    #[serde(rename = "qualidade")]
    pub quality: Option<f64>,
}
fn default_true() -> bool { true }
fn default_grid() -> f64 { 25.0 }
fn default_bitrate() -> i32 { 6_000_000 }

#[derive(Deserialize, Clone)]
pub struct Segment {
    pub src: String,
    #[serde(rename = "quadros")]
    pub frames: usize,
}

#[derive(Deserialize, Clone)]
pub struct LayerItem {
    pub png: String,
    pub dur: f64,
}

#[derive(Deserialize, Clone)]
pub struct PlanAudio {
    #[serde(rename = "voz")]
    pub voice: Vec<VoiceClip>,
    #[serde(default)]
    pub sfx: Vec<SoundClip>,
    /// other tracks added to the final mix without processing (e.g. vinheta.mp3)
    #[serde(default)]
    pub extras: Vec<SoundClip>,
    #[serde(rename = "voz_proc")]
    pub voice_proc: Option<VoiceProc>,
    pub room_tone: Option<RoomTone>,
    #[serde(rename = "musica")]
    pub music: Option<Music>,
    #[serde(default = "default_lufs")]
    pub lufs: f64,
    #[serde(default = "default_tp")]
    pub tp: f64,
    #[serde(default = "default_aac")]
    pub bitrate: u32,
    /// reproduces the skill's ffmpeg `amix`: with mono voice on the 1st input the mix comes out mono
    /// (SFX and music summed as 0.5·(L+R)). `false` = true stereo.
    #[serde(default = "default_true")]
    pub mix_mono: bool,
    /// writes the voice stem (before the voice chain) as a 16-bit mono 48 kHz WAV, like the skill's voz-stem.wav
    #[serde(rename = "voz_stem")]
    pub voice_stem: Option<String>,
}
fn default_lufs() -> f64 { -14.0 }
fn default_tp() -> f64 { -1.5 }
fn default_aac() -> u32 { 192_000 }

#[derive(Deserialize, Clone)]
pub struct VoiceClip {
    pub src: String,
    #[serde(rename = "ini")]
    pub start: f64,
}

#[derive(Deserialize, Clone)]
pub struct SoundClip {
    pub src: String,
    #[serde(rename = "ini")]
    pub start: f64,
    #[serde(default = "one")]
    pub vol: f32,
}
fn one() -> f32 { 1.0 }

#[derive(Deserialize, Clone)]
pub struct VoiceProc {
    pub highpass: Option<f64>,
    pub comp: Option<CompJson>,
}

#[derive(Deserialize, Clone, Copy)]
pub struct CompJson {
    pub threshold: f64,
    pub ratio: f64,
    pub attack: f64,
    pub release: f64,
    #[serde(default = "one_f64")]
    pub makeup: f64,
}
fn one_f64() -> f64 { 1.0 }

#[derive(Deserialize, Clone)]
pub struct RoomTone {
    pub amp: f64,
    pub lowpass: Option<f64>,
    #[serde(default = "one")]
    pub vol: f32,
    #[serde(default)]
    #[serde(rename = "semente")]
    pub seed: u64,
}

#[derive(Deserialize, Clone)]
pub struct Music {
    pub src: String,
    pub vol: f32,
    #[serde(default)]
    pub fade_in: f64,
    #[serde(default)]
    pub fade_out: f64,
    #[serde(default = "default_true")]
    pub r#loop: bool,
    /// music start in s (`adelay`); duration and fades count from here
    #[serde(default)]
    #[serde(rename = "ini")]
    pub start: f64,
    pub sidechain: Option<CompJson>,
}

#[derive(Serialize, Default, Debug)]
pub struct Report {
    #[serde(rename = "quadros")]
    pub frames: usize,
    pub ms_total: u128,
    pub ms_audio: u128,
    #[serde(rename = "ms_decod")]
    pub ms_decode: u128,
    #[serde(rename = "ms_filtros")]
    pub ms_filters: u128,
    #[serde(rename = "ms_codif_espera")]
    pub ms_encode_wait: u128,
    pub ms_video: u128,
    pub ms_aac: u128,
    pub ms_mux: u128,
    pub lufs_pre_aac: f64,
    pub tp_pre_aac: f64,
    pub dur_audio: f64,
}

#[cfg(target_os = "macos")]
pub use montar::montar;

#[cfg(target_os = "macos")]
mod montar;

#[cfg(test)]
mod tests {
    use super::*;

    /// The plan keys stay Portuguese (contract with the pipeline that writes `plano.json`); every one of
    /// them must still reach its English field, since serde silently ignores unknown keys.
    #[test]
    fn portuguese_plan_keys_reach_the_fields() {
        let p: Plan = serde_json::from_str(r#"{
          "w": 1080, "h": 1920, "fps": 24, "dur": 2.0,
          "video": {"segmentos": [{"src": "a.mp4", "quadros": 88}], "nitidez": 0.25,
                    "camada": [{"png": "x.png", "dur": 0.12}], "camada_grade": 30, "camada_faixa_limitada": true,
                    "bitrate": 5000000, "qualidade": 0.6},
          "audio": {"voz": [{"src": "v.wav", "ini": 0.12}], "sfx": [{"src": "s.ogg", "ini": 1.5, "vol": 0.3}],
                    "extras": [{"src": "e.mp3", "ini": 0.5}],
                    "voz_proc": {"highpass": 80, "comp": {"threshold": 0.12, "ratio": 2.5, "attack": 8, "release": 120}},
                    "room_tone": {"amp": 0.01, "semente": 2026},
                    "musica": {"src": "m.wav", "vol": 0.22, "ini": 8.0, "loop": false},
                    "lufs": -16.0, "tp": -2.0, "bitrate": 128000, "mix_mono": false, "voz_stem": "stem.wav"}
        }"#).unwrap();
        let v = &p.video;
        assert_eq!((v.segments.len(), v.segments[0].frames, v.sharpness), (1, 88, 0.25));
        assert_eq!((v.layer.len(), v.layer_grid, v.layer_limited_range, v.quality), (1, 30.0, true, Some(0.6)));
        let a = &p.audio;
        assert_eq!((a.voice[0].start, a.sfx[0].start, a.extras[0].start, a.extras[0].vol), (0.12, 1.5, 0.5, 1.0));
        assert!(a.voice_proc.as_ref().and_then(|v| v.comp).is_some_and(|c| c.makeup == 1.0));
        assert_eq!(a.room_tone.as_ref().map(|r| r.seed), Some(2026));
        let m = a.music.as_ref().unwrap();
        assert_eq!((m.start, m.r#loop), (8.0, false));
        assert_eq!((a.lufs, a.tp, a.bitrate, a.mix_mono, a.voice_stem.as_deref()), (-16.0, -2.0, 128000, false, Some("stem.wav")));
    }

    #[test]
    fn report_keeps_its_portuguese_keys() {
        let j = serde_json::to_value(Report { frames: 3, ..Default::default() }).unwrap();
        for k in ["quadros", "ms_decod", "ms_filtros", "ms_codif_espera", "lufs_pre_aac"] {
            assert!(j.get(k).is_some(), "{k}: {j}");
        }
        assert_eq!(j["quadros"], 3);
    }
}
