//! `lampiao montar`: montagem nativa do vídeo final (sem ffmpeg). Só macOS.
//!
//! Entrada: um plano JSON (ver `Plano`) com os segmentos de vídeo por cena, a camada de legendas
//! (PNGs RGBA com duração, como o concat demuxer), os stems de áudio e os alvos de loudness.
//! Saída: MP4 H.264 (VideoToolbox) + AAC-LC 48 kHz estéreo (AudioToolbox).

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
    /// duração final em segundos (corta vídeo e áudio)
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
    /// converter a camada RGBA em YUV de faixa limitada (padrão: faixa cheia, como o vídeo base;
    /// medido contra a referência do ffmpeg, a faixa cheia é a que bate)
    #[serde(default)]
    pub camada_faixa_limitada: bool,
    /// grade de tempo dos inícios da camada (25 = como o concat+image2 do ffmpeg; 0 = exata)
    #[serde(default = "grade_padrao")]
    pub camada_grade: f64,
    #[serde(default = "bitrate_padrao")]
    pub bitrate: i32,
    /// 0..1: modo qualidade do VideoToolbox em vez de bitrate médio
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
    /// outras faixas somadas no mix final sem processamento (ex.: vinheta.mp3)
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
    /// reproduz o `amix` do ffmpeg da skill: com a voz mono na 1ª entrada a mixagem sai em mono
    /// (SFX e música somados 0,5·(L+R)). `false` = estéreo de verdade.
    #[serde(default = "verdadeiro")]
    pub mix_mono: bool,
    /// grava o stem de voz (antes da cadeia da voz) em WAV 16 bits mono 48 kHz, como o voz-stem.wav da skill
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
    /// início da música em s (`adelay`); duração e fades contam a partir daqui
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
