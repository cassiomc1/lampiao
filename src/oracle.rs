//! Oráculo matemático de render (`--strict`, inspirado em `jolteon`): verifica invariantes de qualidade de imagem
//! sem precisar "olhar pixels" (frame vazio/preto, clipping de exposição, contraste dinâmico, energia de bordas,
//! cobertura de assunto e ausência de NaN/Inf).

use serde_json::{json, Value};

#[derive(Clone, Debug)]
pub struct OracleReport {
    pub width: u32,
    pub height: u32,
    pub mean_luma: f32,
    pub p01_luma: f32,
    pub p50_luma: f32,
    pub p99_luma: f32,
    pub contrast: f32,
    pub clipped_white_pct: f32,
    pub clipped_black_pct: f32,
    pub subject_coverage_pct: f32,
    pub edge_energy: f32,
    pub nan_pixels: usize,
    pub violations: Vec<String>,
}

impl OracleReport {
    pub fn ok(&self) -> bool {
        self.violations.is_empty()
    }

    pub fn to_json(&self) -> Value {
        json!({
            "ok": self.ok(),
            "width": self.width,
            "height": self.height,
            "mean_luma": (self.mean_luma * 10000.0).round() / 10000.0,
            "p01_luma": (self.p01_luma * 10000.0).round() / 10000.0,
            "p50_luma": (self.p50_luma * 10000.0).round() / 10000.0,
            "p99_luma": (self.p99_luma * 10000.0).round() / 10000.0,
            "contrast": (self.contrast * 10000.0).round() / 10000.0,
            "clipped_white_pct": (self.clipped_white_pct * 100.0).round() / 100.0,
            "clipped_black_pct": (self.clipped_black_pct * 100.0).round() / 100.0,
            "subject_coverage_pct": (self.subject_coverage_pct * 100.0).round() / 100.0,
            "edge_energy": (self.edge_energy * 10000.0).round() / 10000.0,
            "nan_pixels": self.nan_pixels,
            "violations": self.violations,
        })
    }
}

/// Avalia um buffer RGBA8 (ou RGB8 se `channels == 3`) contra os invariantes matemáticos do oráculo.
pub fn eval_u8(width: u32, height: u32, data: &[u8], channels: usize) -> OracleReport {
    let n = (width as usize).saturating_mul(height as usize);
    if n == 0 || data.len() < n * channels || channels < 3 {
        return OracleReport {
            width,
            height,
            mean_luma: 0.0,
            p01_luma: 0.0,
            p50_luma: 0.0,
            p99_luma: 0.0,
            contrast: 0.0,
            clipped_white_pct: 0.0,
            clipped_black_pct: 100.0,
            subject_coverage_pct: 0.0,
            edge_energy: 0.0,
            nan_pixels: 0,
            violations: vec!["imagem vazia ou buffer inválido".into()],
        };
    }

    let mut hist = [0u32; 256];
    let mut sum_luma = 0.0f64;
    let mut clipped_white = 0usize;
    let mut clipped_black = 0usize;
    let mut luma_buf = vec![0.0f32; n];

    // Estima cor de fundo pela mediana/média dos 4 cantos
    let corner_idx = [
        0usize,
        (width - 1) as usize,
        ((height - 1) * width) as usize,
        ((height - 1) * width + (width - 1)) as usize,
    ];
    let mut bg = [0.0f32; 3];
    for &ci in &corner_idx {
        let o = ci * channels;
        bg[0] += data[o] as f32 / 4.0;
        bg[1] += data[o + 1] as f32 / 4.0;
        bg[2] += data[o + 2] as f32 / 4.0;
    }

    let mut non_bg = 0usize;
    for i in 0..n {
        let o = i * channels;
        let (r, g, b) = (data[o], data[o + 1], data[o + 2]);
        let luma = (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) / 255.0;
        luma_buf[i] = luma;
        sum_luma += luma as f64;
        let bin = (luma * 255.0).round().clamp(0.0, 255.0) as usize;
        hist[bin] += 1;
        if r >= 253 && g >= 253 && b >= 253 {
            clipped_white += 1;
        }
        if r <= 2 && g <= 2 && b <= 2 {
            clipped_black += 1;
        }
        let d_bg = (r as f32 - bg[0]).abs() + (g as f32 - bg[1]).abs() + (b as f32 - bg[2]).abs();
        if d_bg > 18.0 {
            non_bg += 1;
        }
    }

    let pct_bin = |frac: f64| -> f32 {
        let target = ((n as f64) * frac).ceil() as u64;
        let mut acc = 0u64;
        for (i, &c) in hist.iter().enumerate() {
            acc += c as u64;
            if acc >= target {
                return i as f32 / 255.0;
            }
        }
        1.0
    };

    let p01_luma = pct_bin(0.01);
    let p50_luma = pct_bin(0.50);
    let p99_luma = pct_bin(0.99);
    let contrast = (p99_luma - p01_luma).max(0.0);
    let mean_luma = (sum_luma / n as f64) as f32;
    let clipped_white_pct = (clipped_white as f64 / n as f64 * 100.0) as f32;
    let clipped_black_pct = (clipped_black as f64 / n as f64 * 100.0) as f32;
    let subject_coverage_pct = (non_bg as f64 / n as f64 * 100.0) as f32;

    // Energia de bordas (gradiente médio de luminância)
    let mut grad_sum = 0.0f64;
    let mut grad_cnt = 0usize;
    let (w, h) = (width as usize, height as usize);
    for y in 0..h.saturating_sub(1) {
        let row = y * w;
        for x in 0..w.saturating_sub(1) {
            let c = luma_buf[row + x];
            let dx = (luma_buf[row + x + 1] - c).abs();
            let dy = (luma_buf[row + w + x] - c).abs();
            grad_sum += (dx + dy) as f64;
            grad_cnt += 1;
        }
    }
    let edge_energy = if grad_cnt > 0 { (grad_sum / grad_cnt as f64) as f32 } else { 0.0 };

    let mut violations = Vec::new();
    if mean_luma < 0.005 {
        violations.push(format!("frame quase preto (mean_luma={mean_luma:.4} < 0.005)"));
    }
    if contrast < 0.02 {
        violations.push(format!("frame uniforme/sem contraste (contrast={contrast:.4} < 0.02)"));
    }
    if clipped_white_pct > 50.0 {
        violations.push(format!("superexposição severa (clipped_white={clipped_white_pct:.1}% > 50%)"));
    }
    if edge_energy < 1e-4 {
        violations.push(format!("sem detalhes/bordas visíveis (edge_energy={edge_energy:.5})"));
    }

    OracleReport {
        width,
        height,
        mean_luma,
        p01_luma,
        p50_luma,
        p99_luma,
        contrast,
        clipped_white_pct,
        clipped_black_pct,
        subject_coverage_pct,
        edge_energy,
        nan_pixels: 0,
        violations,
    }
}

/// Avalia um buffer linear F32 RGBA (verificando também NaN/Inf).
pub fn eval_f32(width: u32, height: u32, rgba: &[f32]) -> OracleReport {
    let n = (width as usize).saturating_mul(height as usize);
    let mut nan_pixels = 0usize;
    let mut u8_buf = vec![0u8; n * 4];
    for i in 0..n {
        let o = i * 4;
        if o + 3 >= rgba.len() {
            break;
        }
        let (r, g, b, a) = (rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]);
        if !r.is_finite() || !g.is_finite() || !b.is_finite() || !a.is_finite() {
            nan_pixels += 1;
            continue;
        }
        let tm = |v: f32| -> u8 {
            let x = (v.max(0.0) / (1.0 + v.max(0.0))).powf(1.0 / 2.2);
            (x.clamp(0.0, 1.0) * 255.0).round() as u8
        };
        u8_buf[o] = tm(r);
        u8_buf[o + 1] = tm(g);
        u8_buf[o + 2] = tm(b);
        u8_buf[o + 3] = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    let mut rep = eval_u8(width, height, &u8_buf, 4);
    rep.nan_pixels = nan_pixels;
    if nan_pixels > 0 {
        rep.violations.push(format!("{nan_pixels} pixels com NaN/Inf no buffer linear"));
    }
    rep
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oracle_flags_black_frame_and_accepts_gradient() {
        let black = vec![0u8; 32 * 32 * 4];
        let r_black = eval_u8(32, 32, &black, 4);
        assert!(!r_black.ok());
        assert!(!r_black.violations.is_empty());

        let mut grad = vec![0u8; 32 * 32 * 4];
        for y in 0..32 {
            for x in 0..32 {
                let i = (y * 32 + x) * 4;
                let v = ((x * 8) as u8).min(240);
                grad[i] = v;
                grad[i + 1] = ((y * 7) as u8).min(240);
                grad[i + 2] = 100;
                grad[i + 3] = 255;
            }
        }
        let r_ok = eval_u8(32, 32, &grad, 4);
        assert!(r_ok.ok(), "violations: {:?}", r_ok.violations);
        assert!(r_ok.contrast > 0.3);
    }
}
