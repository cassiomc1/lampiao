//! Persistent GUI preferences (`~/.config/lampiao/ui_prefs.json`).
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum PreviewQuality {
    Fast,
    Balanced,
    Full,
}

impl Default for PreviewQuality {
    fn default() -> Self {
        Self::Balanced
    }
}

impl PreviewQuality {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Fast => "Light",
            Self::Balanced => "Balanced",
            Self::Full => "Final (Scene)",
        }
    }

    pub fn tooltip(&self) -> &'static str {
        match self {
            Self::Fast => "Light preview: 512px shadows (4 layers), 16 fog steps, 1× scale. Does not change scene.json.",
            Self::Balanced => "Balanced preview: shadows up to 1024px (8 layers), 24 fog steps, Retina when idle. Does not change scene.json.",
            Self::Full => "Exact scene.json quality at native Retina (heavier on the GPU).",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UiPrefs {
    #[serde(default = "d_true")]
    pub show_outliner: bool,
    #[serde(default = "d_true")]
    pub show_inspector: bool,
    #[serde(default = "d_true")]
    pub show_dock: bool,
    #[serde(default = "d_true")]
    pub show_grid: bool,
    #[serde(default = "d_scale")]
    pub ui_scale: f32,
    #[serde(default)]
    pub preview_quality: PreviewQuality,
}

fn d_true() -> bool { true }
fn d_scale() -> f32 { 1.0 }

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            show_outliner: true,
            show_inspector: true,
            show_dock: true,
            show_grid: true,
            ui_scale: 1.0,
            preview_quality: PreviewQuality::Balanced,
        }
    }
}

impl UiPrefs {
    fn path() -> Option<PathBuf> {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config/lampiao/ui_prefs.json"))
    }

    pub fn load() -> Self {
        Self::path()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        if let Some(p) = Self::path() {
            if let Some(dir) = p.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            if let Ok(s) = serde_json::to_string_pretty(self) {
                let _ = std::fs::write(p, s);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefs_roundtrip_json() {
        let p = UiPrefs { show_outliner: false, show_inspector: true, show_dock: false, show_grid: true, ui_scale: 1.15, preview_quality: PreviewQuality::Fast };
        let s = serde_json::to_string(&p).unwrap();
        let back: UiPrefs = serde_json::from_str(&s).unwrap();
        assert!(!back.show_outliner);
        assert_eq!(back.preview_quality, PreviewQuality::Fast);
        assert!((back.ui_scale - 1.15).abs() < 1e-5);
    }
}
