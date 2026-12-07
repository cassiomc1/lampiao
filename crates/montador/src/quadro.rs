//! Quadro YUV 4:2:0 planar (full range) e os filtros do passo `montar`:
//! escala Lanczos-3 com recorte central (`scale=...:force_original_aspect_ratio=increase,crop`),
//! nitidez CAS (porte de `vf_cas.c`, 3 planos) e sobreposição de camada RGBA.

#[derive(Clone)]
pub struct Quadro {
    pub w: usize,
    pub h: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

impl Quadro {
    pub fn novo(w: usize, h: usize) -> Self {
        Quadro { w, h, y: vec![0; w * h], u: vec![128; (w / 2) * (h / 2)], v: vec![128; (w / 2) * (h / 2)] }
    }
}

/// Pesos de um eixo: para cada amostra de saída, índice inicial e `taps` pesos (soma 1).
struct Eixo {
    ini: Vec<i32>,
    pesos: Vec<f32>,
    taps: usize,
}

fn lanczos(x: f64, a: f64) -> f64 {
    if x == 0.0 { return 1.0; }
    if x.abs() >= a { return 0.0; }
    let px = std::f64::consts::PI * x;
    a * px.sin() * (px / a).sin() / (px * px)
}

/// Eixo de reamostragem: `n_in` → `n_esc` (tamanho escalado), recortado em `n_out` centrado
/// a partir de `corte` amostras. Lanczos a=3; em redução o kernel alarga (antialias).
fn eixo(n_in: usize, n_esc: usize, n_out: usize, corte: usize) -> Eixo {
    let a = 3.0;
    let esc = n_esc as f64 / n_in as f64;
    let largura = if esc < 1.0 { a / esc } else { a };
    let taps = (largura.ceil() as usize) * 2;
    let mut ini = Vec::with_capacity(n_out);
    let mut pesos = Vec::with_capacity(n_out * taps);
    for o in 0..n_out {
        let centro = (o + corte) as f64 + 0.5;
        let src = centro / esc - 0.5;
        let i0 = (src - largura).floor() as i32 + 1;
        let mut w = vec![0f64; taps];
        let mut soma = 0.0;
        for t in 0..taps {
            let x = (i0 + t as i32) as f64 - src;
            let k = if esc < 1.0 { lanczos(x * esc, a) } else { lanczos(x, a) };
            w[t] = k;
            soma += k;
        }
        ini.push(i0);
        pesos.extend(w.iter().map(|k| (k / soma) as f32));
    }
    Eixo { ini, pesos, taps }
}

/// Escalador separável para um plano, com pesos pré-calculados.
pub struct Escala {
    win: usize,
    hin: usize,
    pub wout: usize,
    pub hout: usize,
    hx: Eixo,
    vy: Eixo,
}

impl Escala {
    /// Igual a `scale=W:H:force_original_aspect_ratio=increase:flags=lanczos,crop=W:H`.
    pub fn cobrir(win: usize, hin: usize, wout: usize, hout: usize, sub: usize) -> Escala {
        // dimensões do plano de luma
        let (wl, hl) = (win * sub, hin * sub);
        let (wo, ho) = (wout * sub, hout * sub);
        let r = (wo as f64 / wl as f64).max(ho as f64 / hl as f64);
        // como o scale do ffmpeg: arredonda para par
        let we = (((wl as f64 * r) / 2.0).round() as usize * 2).max(wo);
        let he = (((hl as f64 * r) / 2.0).round() as usize * 2).max(ho);
        let (cx, cy) = ((we - wo) / 2, (he - ho) / 2);
        let (we, he, cx, cy) = (we / sub, he / sub, cx / sub, cy / sub);
        Escala { win, hin, wout, hout, hx: eixo(win, we, wout, cx), vy: eixo(hin, he, hout, cy) }
    }

    pub fn aplicar(&self, src: &[u8], dst: &mut [u8], tmp: &mut Vec<f32>) {
        let (win, hin, wout, hout) = (self.win, self.hin, self.wout, self.hout);
        tmp.resize(wout * hin, 0.0);
        let tx = self.hx.taps;
        // horizontal: hin linhas × wout
        for r in 0..hin {
            let lin = &src[r * win..(r + 1) * win];
            let out = &mut tmp[r * wout..(r + 1) * wout];
            for o in 0..wout {
                let i0 = self.hx.ini[o];
                let p = &self.hx.pesos[o * tx..(o + 1) * tx];
                let mut acc = 0f32;
                if i0 >= 0 && (i0 as usize + tx) <= win {
                    let s = &lin[i0 as usize..i0 as usize + tx];
                    for t in 0..tx { acc += s[t] as f32 * p[t]; }
                } else {
                    for t in 0..tx {
                        let i = (i0 + t as i32).clamp(0, win as i32 - 1) as usize;
                        acc += lin[i] as f32 * p[t];
                    }
                }
                out[o] = acc;
            }
        }
        // vertical: combinação de linhas (vetoriza bem)
        let ty = self.vy.taps;
        let mut acc = vec![0f32; wout];
        for o in 0..hout {
            let i0 = self.vy.ini[o];
            let p = &self.vy.pesos[o * ty..(o + 1) * ty];
            acc.iter_mut().for_each(|a| *a = 0.0);
            for t in 0..ty {
                let r = (i0 + t as i32).clamp(0, hin as i32 - 1) as usize;
                let lin = &tmp[r * wout..(r + 1) * wout];
                let k = p[t];
                for (a, s) in acc.iter_mut().zip(lin) { *a += s * k; }
            }
            let d = &mut dst[o * wout..(o + 1) * wout];
            for (d, a) in d.iter_mut().zip(&acc) { *d = (a + 0.5).clamp(0.0, 255.0) as u8; }
        }
    }
}

/// Porte de `cas_slice8` (vf_cas.c), aplicado a um plano 8 bits.
pub fn cas(src: &[u8], dst: &mut [u8], w: usize, h: usize, forca: f32) {
    let s = -(16.0f32 + forca * (4.01 - 16.0));
    let (w1, h1) = (w - 1, h - 1);
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h1);
        let (la, lb, lc) = (&src[y0 * w..y0 * w + w], &src[y * w..y * w + w], &src[y1 * w..y1 * w + w]);
        let out = &mut dst[y * w..y * w + w];
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w1);
            let (a, b, c) = (la[x0] as i32, la[x] as i32, la[x1] as i32);
            let (d, e, f) = (lb[x0] as i32, lb[x] as i32, lb[x1] as i32);
            let (g, hh, i) = (lc[x0] as i32, lc[x] as i32, lc[x1] as i32);
            let mn = d.min(e).min(f).min(b).min(hh);
            let mn2 = mn.min(a).min(c).min(g).min(i);
            let mn = mn + mn2;
            let mx = d.max(e).max(f).max(b).max(hh);
            let mx2 = mx.max(a).max(c).max(g).max(i);
            let mx = mx + mx2;
            let amp = ((mn.min(511 - mx) as f32 / mx as f32).clamp(0.0, 1.0)).sqrt();
            let peso = amp / s;
            let v = ((b + d + f + hh) as f32 * peso + e as f32) / (1.0 + 4.0 * peso);
            // av_clip_uint8 de um float convertido para int (trunca)
            out[x] = (v as i32).clamp(0, 255) as u8;
        }
    }
}

/// Camada RGBA convertida para YUVA 4:2:0 e recortada às linhas com alfa.
pub struct Camada {
    pub y0: usize,
    pub y1: usize,
    w: usize,
    y: Vec<u8>,
    a: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    ac: Vec<u8>,
}

impl Camada {
    /// BT.601; `limitada` = faixa 16–235 (o padrão do montador é faixa cheia, como o vídeo base).
    pub fn de_rgba(rgba: &[u8], w: usize, h: usize, limitada: bool) -> Option<Camada> {
        let mut y0 = h;
        let mut y1 = 0;
        for r in 0..h {
            if rgba[r * w * 4..(r + 1) * w * 4].chunks_exact(4).any(|p| p[3] != 0) {
                y0 = y0.min(r);
                y1 = r + 1;
            }
        }
        if y0 >= y1 { return None; }
        y0 &= !1;
        y1 = (y1 + 1).min(h) & !1;
        let lh = y1 - y0;
        let (cw, chh) = (w / 2, lh / 2);
        let mut cy = vec![0u8; w * lh];
        let mut ca = vec![0u8; w * lh];
        let mut fu = vec![0f32; w * lh];
        let mut fv = vec![0f32; w * lh];
        for r in 0..lh {
            for c in 0..w {
                let p = &rgba[((r + y0) * w + c) * 4..][..4];
                let (rr, gg, bb) = (p[0] as f32, p[1] as f32, p[2] as f32);
                let yl = 0.299 * rr + 0.587 * gg + 0.114 * bb;
                let (ub, vr) = (bb - yl, rr - yl);
                let i = r * w + c;
                if limitada {
                    cy[i] = (16.0 + yl * 219.0 / 255.0 + 0.5) as u8;
                    fu[i] = 128.0 + ub * 0.5 / 0.886 * 224.0 / 255.0;
                    fv[i] = 128.0 + vr * 0.5 / 0.701 * 224.0 / 255.0;
                } else {
                    cy[i] = (yl + 0.5).clamp(0.0, 255.0) as u8;
                    fu[i] = 128.0 + ub * 0.5 / 0.886;
                    fv[i] = 128.0 + vr * 0.5 / 0.701;
                }
                ca[i] = p[3];
            }
        }
        let mut u = vec![0u8; cw * chh];
        let mut v = vec![0u8; cw * chh];
        let mut ac = vec![0u8; cw * chh];
        for r in 0..chh {
            for c in 0..cw {
                let idx = [(2 * r) * w + 2 * c, (2 * r) * w + 2 * c + 1, (2 * r + 1) * w + 2 * c, (2 * r + 1) * w + 2 * c + 1];
                let su: f32 = idx.iter().map(|&i| fu[i]).sum();
                let sv: f32 = idx.iter().map(|&i| fv[i]).sum();
                let sa: u32 = idx.iter().map(|&i| ca[i] as u32).sum();
                u[r * cw + c] = (su / 4.0 + 0.5).clamp(0.0, 255.0) as u8;
                v[r * cw + c] = (sv / 4.0 + 0.5).clamp(0.0, 255.0) as u8;
                ac[r * cw + c] = (sa >> 2) as u8;
            }
        }
        Some(Camada { y0, y1, w, y: cy, a: ca, u, v, ac })
    }

    pub fn sobrepor(&self, q: &mut Quadro) {
        let w = self.w;
        let mistura = |d: &mut u8, s: u8, a: u8| {
            if a == 0 { return; }
            let a = a as u32;
            *d = ((s as u32 * a + *d as u32 * (255 - a) + 127) / 255) as u8;
        };
        for r in 0..(self.y1 - self.y0) {
            let dl = &mut q.y[(r + self.y0) * w..(r + self.y0 + 1) * w];
            let (sl, al) = (&self.y[r * w..(r + 1) * w], &self.a[r * w..(r + 1) * w]);
            for c in 0..w { mistura(&mut dl[c], sl[c], al[c]); }
        }
        let cw = w / 2;
        for r in 0..(self.y1 - self.y0) / 2 {
            let o = (r + self.y0 / 2) * cw;
            for c in 0..cw {
                let a = self.ac[r * cw + c];
                mistura(&mut q.u[o + c], self.u[r * cw + c], a);
                mistura(&mut q.v[o + c], self.v[r * cw + c], a);
            }
        }
    }
}

/// Escala + CAS de um quadro inteiro, com buffers reaproveitados.
pub struct Processador {
    ey: Escala,
    ec: Escala,
    nitidez: f32,
    tmp: Vec<f32>,
    meio: Vec<u8>,
}

impl Processador {
    pub fn novo(win: usize, hin: usize, wout: usize, hout: usize, nitidez: f32) -> Self {
        Processador { ey: Escala::cobrir(win, hin, wout, hout, 1), ec: Escala::cobrir(win / 2, hin / 2, wout / 2, hout / 2, 2), nitidez, tmp: Vec::new(), meio: Vec::new() }
    }

    pub fn processar(&mut self, q: &Quadro) -> Quadro {
        let (w, h) = (self.ey.wout, self.ey.hout);
        let mut o = Quadro::novo(w, h);
        let planos: [(&[u8], &mut Vec<u8>, &Escala); 3] = [(&q.y, &mut o.y, &self.ey), (&q.u, &mut o.u, &self.ec), (&q.v, &mut o.v, &self.ec)];
        for (src, dst, e) in planos {
            if self.nitidez > 0.0 {
                self.meio.resize(e.wout * e.hout, 0);
                e.aplicar(src, &mut self.meio, &mut self.tmp);
                cas(&self.meio, dst, e.wout, e.hout, self.nitidez);
            } else {
                e.aplicar(src, dst, &mut self.tmp);
            }
        }
        o
    }
}

#[cfg(test)]
mod testes {
    use super::*;

    #[test]
    fn escala_preserva_plano_constante_e_cas_nao_mexe_em_plano_liso() {
        let e = Escala::cobrir(720, 1280, 1080, 1920, 1);
        let src = vec![77u8; 720 * 1280];
        let mut dst = vec![0u8; 1080 * 1920];
        let mut tmp = Vec::new();
        e.aplicar(&src, &mut dst, &mut tmp);
        assert!(dst.iter().all(|&v| v == 77));
        let mut out = vec![0u8; dst.len()];
        cas(&dst, &mut out, 1080, 1920, 0.25);
        assert!(out.iter().all(|&v| v == 77));
    }

    #[test]
    fn cobrir_recorta_no_centro() {
        // 16:9 → 9:16: escala pela altura e recorta as laterais
        let e = Escala::cobrir(1280, 720, 1080, 1920, 1);
        assert_eq!((e.wout, e.hout), (1080, 1920));
    }
}
