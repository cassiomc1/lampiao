//! `lampiao montar`: native assembly of the final video (no ffmpeg). macOS only.
//!
//! Input: a JSON plan (see `Plano`) with the per-scene video segments, the caption layer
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
pub mod quadro;
#[cfg(target_os = "macos")]
pub mod vt;

use serde::{Deserialize, Serialize};

#[derive(Deserialize, Clone)]
pub struct Plano {
    pub w: usize,
    pub h: usize,
    pub fps: u32,
    /// final duration in seconds (trims video and audio)
    pub dur: f64,
    pub video: PlanoVideo,
    pub audio: PlanoAudio,
}

#[derive(Deserialize, Clone)]
pub struct PlanoVideo {
    pub segmentos: Vec<Segmento>,
    #[serde(default)]
    pub nitidez: f32,
    #[serde(default)]
    pub camada: Vec<ItemCamada>,
    /// convert the RGBA layer to limited-range YUV (default: full range, like the base video;
    /// measured against the ffmpeg reference, full range is the one that matches)
    #[serde(default)]
    pub camada_faixa_limitada: bool,
    /// time grid of the layer starts (25 = like ffmpeg's concat+image2; 0 = exact)
    #[serde(default = "grade_padrao")]
    pub camada_grade: f64,
    #[serde(default = "bitrate_padrao")]
    pub bitrate: i32,
    /// 0..1: VideoToolbox quality mode instead of average bitrate
    pub qualidade: Option<f64>,
}
fn verdadeiro() -> bool { true }
fn grade_padrao() -> f64 { 25.0 }
fn bitrate_padrao() -> i32 { 6_000_000 }

#[derive(Deserialize, Clone)]
pub struct Segmento {
    pub src: String,
    pub quadros: usize,
}

#[derive(Deserialize, Clone)]
pub struct ItemCamada {
    pub png: String,
    pub dur: f64,
}

#[derive(Deserialize, Clone)]
pub struct PlanoAudio {
    pub voz: Vec<Fala>,
    #[serde(default)]
    pub sfx: Vec<Efeito>,
    /// other tracks added to the final mix without processing (e.g. vinheta.mp3)
    #[serde(default)]
    pub extras: Vec<Efeito>,
    pub voz_proc: Option<VozProc>,
    pub room_tone: Option<RoomTone>,
    pub musica: Option<Musica>,
    #[serde(default = "lufs_padrao")]
    pub lufs: f64,
    #[serde(default = "tp_padrao")]
    pub tp: f64,
    #[serde(default = "aac_padrao")]
    pub bitrate: u32,
    /// reproduces the skill's ffmpeg `amix`: with mono voice on the 1st input the mix comes out mono
    /// (SFX and music summed as 0.5·(L+R)). `false` = true stereo.
    #[serde(default = "verdadeiro")]
    pub mix_mono: bool,
    /// writes the voice stem (before the voice chain) as a 16-bit mono 48 kHz WAV, like the skill's voz-stem.wav
    pub voz_stem: Option<String>,
}
fn lufs_padrao() -> f64 { -14.0 }
fn tp_padrao() -> f64 { -1.5 }
fn aac_padrao() -> u32 { 192_000 }

#[derive(Deserialize, Clone)]
pub struct Fala {
    pub src: String,
    pub ini: f64,
}

#[derive(Deserialize, Clone)]
pub struct Efeito {
    pub src: String,
    pub ini: f64,
    #[serde(default = "um")]
    pub vol: f32,
}
fn um() -> f32 { 1.0 }

#[derive(Deserialize, Clone)]
pub struct VozProc {
    pub highpass: Option<f64>,
    pub comp: Option<CompJson>,
}

#[derive(Deserialize, Clone, Copy)]
pub struct CompJson {
    pub threshold: f64,
    pub ratio: f64,
    pub attack: f64,
    pub release: f64,
    #[serde(default = "um64")]
    pub makeup: f64,
}
fn um64() -> f64 { 1.0 }

#[derive(Deserialize, Clone)]
pub struct RoomTone {
    pub amp: f64,
    pub lowpass: Option<f64>,
    #[serde(default = "um")]
    pub vol: f32,
    #[serde(default)]
    pub semente: u64,
}

#[derive(Deserialize, Clone)]
pub struct Musica {
    pub src: String,
    pub vol: f32,
    #[serde(default)]
    pub fade_in: f64,
    #[serde(default)]
    pub fade_out: f64,
    #[serde(default = "verdadeiro")]
    pub r#loop: bool,
    /// music start in s (`adelay`); duration and fades count from here
    #[serde(default)]
    pub ini: f64,
    pub sidechain: Option<CompJson>,
}

#[derive(Serialize, Default, Debug)]
pub struct Relatorio {
    pub quadros: usize,
    pub ms_total: u128,
    pub ms_audio: u128,
    pub ms_decod: u128,
    pub ms_filtros: u128,
    pub ms_codif_espera: u128,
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
