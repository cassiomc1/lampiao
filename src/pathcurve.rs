//! Objetos de curva (item 2.4 do PLANO): Bézier cúbica / polilinha com parametrização por comprimento de arco,
//! tangente, tilt e raio. Base para `follow_path`/`clamp_to` (2.2) e curvas em Geometry Nodes (5.4).

use glam::{Quat, Vec3};
use serde::Deserialize;

#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum CurvePtIn {
    Simple([f32; 3]),
    Full {
        co: [f32; 3],
        left: Option<[f32; 3]>,
        right: Option<[f32; 3]>,
        #[serde(default)]
        tilt: f32,
        #[serde(default = "d_one")]
        radius: f32,
    },
}
fn d_one() -> f32 { 1.0 }

#[derive(Clone, Debug)]
pub struct BezPt {
    pub co: Vec3,
    pub left: Vec3,
    pub right: Vec3,
    pub tilt: f32,
    pub radius: f32,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct CurveSample {
    pub pos: Vec3,
    pub tangent: Vec3,
    pub normal: Vec3,
    pub tilt: f32,
    pub radius: f32,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct PathCurve {
    pub pts: Vec<BezPt>,
    pub cyclic: bool,
    pub resolution: usize,
    /// pontos pré-amostrados ao longo da curva + comprimento acumulado
    samples: Vec<(f32, Vec3, Vec3, f32, f32)>,
    total_len: f32,
}

impl PathCurve {
    pub fn from_input(raw: &[CurvePtIn], cyclic: bool, resolution: u32) -> anyhow::Result<Self> {
        anyhow::ensure!(raw.len() >= 2, "curva precisa de pelo menos 2 pontos");
        let n = raw.len();
        let cos: Vec<Vec3> = raw
            .iter()
            .map(|p| match p {
                CurvePtIn::Simple(c) => Vec3::from(*c),
                CurvePtIn::Full { co, .. } => Vec3::from(*co),
            })
            .collect();
        let mut pts = Vec::with_capacity(n);
        for (i, p) in raw.iter().enumerate() {
            let co = cos[i];
            let prev = if i > 0 { cos[i - 1] } else if cyclic { cos[n - 1] } else { co };
            let next = if i + 1 < n { cos[i + 1] } else if cyclic { cos[0] } else { co };
            let auto_tan = (next - prev) * (1.0 / 6.0);
            let (left, right, tilt, radius) = match p {
                CurvePtIn::Simple(_) => (co - auto_tan, co + auto_tan, 0.0, 1.0),
                CurvePtIn::Full { left, right, tilt, radius, .. } => (
                    left.map(Vec3::from).unwrap_or(co - auto_tan),
                    right.map(Vec3::from).unwrap_or(co + auto_tan),
                    *tilt,
                    *radius,
                ),
            };
            pts.push(BezPt { co, left, right, tilt, radius });
        }
        let res = (resolution.clamp(2, 256)) as usize;
        let segs = if cyclic { n } else { n - 1 };
        let mut samples = Vec::with_capacity(segs * res + 1);
        let mut acc = 0.0f32;
        let mut prev_p = pts[0].co;
        for s in 0..segs {
            let a = &pts[s];
            let b = &pts[(s + 1) % n];
            let steps = if s + 1 == segs { res + 1 } else { res };
            for j in 0..steps {
                let t = j as f32 / res as f32;
                let (pos, tan) = eval_cubic(a.co, a.right, b.left, b.co, t);
                if !(s == 0 && j == 0) {
                    acc += (pos - prev_p).length();
                }
                prev_p = pos;
                let tilt = a.tilt + (b.tilt - a.tilt) * t;
                let rad = a.radius + (b.radius - a.radius) * t;
                samples.push((acc, pos, tan.normalize_or_zero(), tilt, rad));
            }
        }
        Ok(PathCurve { pts, cyclic, resolution: res, total_len: acc, samples })
    }

    pub fn total_length(&self) -> f32 {
        self.total_len
    }

    /// Avalia a curva por fração uniforme de comprimento de arco `u` em `[0, 1]` (cicla se `cyclic`).
    pub fn sample_factor(&self, u: f32) -> CurveSample {
        let u = if self.cyclic { u.rem_euclid(1.0) } else { u.clamp(0.0, 1.0) };
        let target = u * self.total_len;
        let idx = self.samples.partition_point(|s| s.0 < target);
        let (pos, tan, tilt, radius) = if idx == 0 {
            let s = self.samples[0];
            (s.1, s.2, s.3, s.4)
        } else if idx >= self.samples.len() {
            let s = *self.samples.last().unwrap();
            (s.1, s.2, s.3, s.4)
        } else {
            let a = self.samples[idx - 1];
            let b = self.samples[idx];
            let denom = (b.0 - a.0).max(1e-7);
            let f = ((target - a.0) / denom).clamp(0.0, 1.0);
            (a.1.lerp(b.1, f), a.2.lerp(b.2, f).normalize_or_zero(), a.3 + (b.3 - a.3) * f, a.4 + (b.4 - a.4) * f)
        };
        let tangent = if tan.length_squared() > 1e-8 { tan } else { Vec3::X };
        let ref_up = if tangent.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
        let side = tangent.cross(ref_up).normalize_or_zero();
        let base_n = side.cross(tangent).normalize_or_zero();
        let normal = if tilt.abs() > 1e-6 { Quat::from_axis_angle(tangent, tilt) * base_n } else { base_n };
        CurveSample { pos, tangent, normal, tilt, radius }
    }

    /// Ponto mais próximo na curva ao ponto `p` (espaço local da curva).
    pub fn closest_point(&self, p: Vec3) -> CurveSample {
        let mut best_d2 = f32::MAX;
        let mut best_u = 0.0f32;
        for i in 0..self.samples.len().saturating_sub(1) {
            let a = self.samples[i];
            let b = self.samples[i + 1];
            let ab = b.1 - a.1;
            let l2 = ab.length_squared();
            let f = if l2 > 1e-10 { ((p - a.1).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
            let q = a.1 + ab * f;
            let d2 = (p - q).length_squared();
            if d2 < best_d2 {
                best_d2 = d2;
                let s = a.0 + (b.0 - a.0) * f;
                best_u = if self.total_len > 1e-7 { s / self.total_len } else { 0.0 };
            }
        }
        self.sample_factor(best_u)
    }
}

fn eval_cubic(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> (Vec3, Vec3) {
    let u = 1.0 - t;
    let pos = p0 * (u * u * u) + p1 * (3.0 * u * u * t) + p2 * (3.0 * u * t * t) + p3 * (t * t * t);
    let tan = (p1 - p0) * (3.0 * u * u) + (p2 - p1) * (6.0 * u * t) + (p3 - p2) * (3.0 * t * t);
    (pos, tan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curva_linear_tem_comprimento_e_parametrizacao_uniforme() {
        let c = PathCurve::from_input(
            &[
                CurvePtIn::Full { co: [0.0, 0.0, 0.0], left: Some([0.0, 0.0, 0.0]), right: Some([1.0, 0.0, 0.0]), tilt: 0.0, radius: 1.0 },
                CurvePtIn::Full { co: [3.0, 0.0, 0.0], left: Some([2.0, 0.0, 0.0]), right: Some([3.0, 0.0, 0.0]), tilt: 0.0, radius: 2.0 },
            ],
            false,
            16,
        )
        .unwrap();
        assert!((c.total_length() - 3.0).abs() < 1e-4);
        let mid = c.sample_factor(0.5);
        assert!((mid.pos - Vec3::new(1.5, 0.0, 0.0)).length() < 1e-3);
        assert!((mid.tangent - Vec3::X).length() < 1e-3);
        assert!((mid.radius - 1.5).abs() < 1e-3);
    }

    #[test]
    fn curva_ciclica_e_ponto_mais_proximo() {
        let c = PathCurve::from_input(
            &[
                CurvePtIn::Simple([1.0, 0.0, 0.0]),
                CurvePtIn::Simple([0.0, 1.0, 0.0]),
                CurvePtIn::Simple([-1.0, 0.0, 0.0]),
                CurvePtIn::Simple([0.0, -1.0, 0.0]),
            ],
            true,
            24,
        )
        .unwrap();
        assert!(c.total_length() > 5.5 && c.total_length() < 7.0);
        let cl = c.closest_point(Vec3::new(5.0, 0.0, 0.0));
        assert!((cl.pos - Vec3::new(1.0, 0.0, 0.0)).length() < 0.05);
    }
}
