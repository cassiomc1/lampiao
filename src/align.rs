//! Fitting one mesh onto another before measuring them (`lampiao compare a b --align`): a turned, moved or rescaled
//! copy should score as the same shape. The ideas follow PyTorch3D's `points_alignment` (iterative closest point
//! with a Umeyama similarity step), written here from the papers:
//! - one step: the rotation that best maps matched points (Horn 1987, the unit quaternion from the largest
//!   eigenvector of a 4×4 matrix), the scale and the offset (Umeyama 1991);
//! - ICP: match every sample of `a` to the closest point of `b`'s surface, drop the worst 10 % of matches (parts one
//!   mesh has and the other lacks), fit, repeat;
//! - ICP only finds the nearest fit, so it starts from the 24 axis-aligned turns of a cube and from the principal axes
//!   of both point sets, and keeps the start whose result is closest both ways.

use crate::mesh_compare::{sample_surface, SurfaceBvh, Tris};
use glam::{DMat3, DQuat, DVec3};

/// x ↦ s R x + t.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sim {
    pub s: f64,
    pub r: DMat3,
    pub t: DVec3,
}

impl Sim {
    pub const IDENTITY: Sim = Sim {
        s: 1.0,
        r: DMat3::IDENTITY,
        t: DVec3::ZERO,
    };

    pub fn apply(&self, p: DVec3) -> DVec3 {
        self.r * p * self.s + self.t
    }

    /// Rotation angle in degrees and its axis.
    pub fn angle_axis(&self) -> (f64, DVec3) {
        let q = DQuat::from_mat3(&self.r).normalize();
        let (axis, ang) = q.to_axis_angle();
        (ang.to_degrees(), axis)
    }
}

/// Eigenvector of the largest eigenvalue of a symmetric 4×4 matrix (cyclic Jacobi).
fn top_eigenvector(mut a: [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [[0.0; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..50 {
        let off: f64 = (0..4)
            .flat_map(|i| (0..4).filter(move |j| *j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        if off < 1e-24 {
            break;
        }
        for p in 0..4 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..4 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let (vkp, vkq) = (row[p], row[q]);
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let k = (0..4)
        .max_by(|&i, &j| a[i][i].total_cmp(&a[j][j]))
        .unwrap_or(0);
    [v[0][k], v[1][k], v[2][k], v[3][k]]
}

/// The similarity (or, with `scale` false, the rigid motion) that maps `src[i]` closest to `dst[i]`.
pub fn umeyama(src: &[DVec3], dst: &[DVec3], scale: bool) -> Sim {
    let n = src.len().min(dst.len());
    if n == 0 {
        return Sim::IDENTITY;
    }
    let ms = src[..n].iter().sum::<DVec3>() / n as f64;
    let md = dst[..n].iter().sum::<DVec3>() / n as f64;
    let mut m = [[0.0; 3]; 3];
    let mut var = 0.0;
    for i in 0..n {
        let (x, y) = (src[i] - ms, dst[i] - md);
        var += x.length_squared();
        for a in 0..3 {
            for b in 0..3 {
                m[a][b] += x[a] * y[b];
            }
        }
    }
    let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = m;
    let nm = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let q = top_eigenvector(nm);
    let r = DMat3::from_quat(DQuat::from_xyzw(q[1], q[2], q[3], q[0]).normalize());
    let s = if scale && var > 1e-300 {
        let num: f64 = (0..n).map(|i| (dst[i] - md).dot(r * (src[i] - ms))).sum();
        (num / var).max(1e-9)
    } else {
        1.0
    };
    Sim {
        s,
        r,
        t: md - r * ms * s,
    }
}

/// The 24 rotations of a cube.
fn cube_turns() -> Vec<DMat3> {
    let mut out = Vec::new();
    let axes = [DVec3::X, DVec3::Y, DVec3::Z];
    for (i, &a) in axes.iter().enumerate() {
        for (j, &b) in axes.iter().enumerate() {
            if i == j {
                continue;
            }
            for sa in [1.0, -1.0] {
                for sb in [1.0, -1.0] {
                    let x = a * sa;
                    let y = b * sb;
                    out.push(DMat3::from_cols(x, y, x.cross(y)));
                }
            }
        }
    }
    out
}

/// Principal axes of a point set (columns, largest spread first), as a proper rotation.
fn principal_axes(p: &[DVec3]) -> DMat3 {
    let m = p.iter().sum::<DVec3>() / p.len().max(1) as f64;
    let mut c = [[0.0; 3]; 3];
    for q in p {
        let d = *q - m;
        for a in 0..3 {
            for b in 0..3 {
                c[a][b] += d[a] * d[b];
            }
        }
    }
    // power iteration with deflation on the covariance
    let cm = DMat3::from_cols_array_2d(&c);
    let mut axes = Vec::new();
    let mut cur = cm;
    for k in 0..2 {
        let mut v = [DVec3::new(1.0, 0.3, 0.1), DVec3::new(0.2, 1.0, 0.4)][k];
        for _ in 0..100 {
            let w = cur * v;
            if w.length_squared() < 1e-300 {
                break;
            }
            v = w.normalize();
        }
        let lam = v.dot(cur * v);
        cur -= DMat3::from_cols(v * v.x, v * v.y, v * v.z) * lam;
        axes.push(v);
    }
    let x = axes[0];
    let y = (axes[1] - x * axes[1].dot(x)).normalize_or(x.any_orthonormal_vector());
    DMat3::from_cols(x, y, x.cross(y))
}

/// Mean distance from each point of `p` to its nearest point of `q` (brute force; small sets).
fn mean_nearest(p: &[DVec3], q: &[DVec3]) -> f64 {
    p.iter()
        .map(|a| {
            q.iter()
                .map(|b| a.distance_squared(*b))
                .fold(f64::MAX, f64::min)
                .sqrt()
        })
        .sum::<f64>()
        / p.len().max(1) as f64
}

/// ICP from one start; returns the fit and its mean distance from `a`'s samples to `b`'s surface.
fn icp(pa: &[DVec3], bvh: &SurfaceBvh, start: Sim, scale: bool, iters: usize) -> (Sim, f64) {
    let mut cur = start;
    let mut last = f64::MAX;
    for _ in 0..iters {
        let mut pairs: Vec<(f64, DVec3, DVec3)> = pa
            .iter()
            .filter_map(|p| bvh.closest(cur.apply(*p)).map(|(q, _, d)| (d, *p, q)))
            .collect();
        if pairs.len() < 3 {
            break;
        }
        pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mean = pairs.iter().map(|x| x.0).sum::<f64>() / pairs.len() as f64;
        pairs.truncate((pairs.len() * 9 / 10).max(3));
        let (src, dst): (Vec<DVec3>, Vec<DVec3>) = pairs.iter().map(|x| (x.1, x.2)).unzip();
        cur = umeyama(&src, &dst, scale);
        if (last - mean).abs() < 1e-9 * (1.0 + mean) {
            break;
        }
        last = mean;
    }
    let mean = pa
        .iter()
        .filter_map(|p| bvh.closest(cur.apply(*p)).map(|(_, _, d)| d))
        .sum::<f64>()
        / pa.len().max(1) as f64;
    (cur, mean)
}

/// The motion (with uniform scale if `scale`) that puts `a` onto `b`.
pub fn fit(a: &Tris, b: &Tris, scale: bool, seed: u64) -> Sim {
    // ICP can pick a different symmetry or introduce sub-voxel drift on an exact match.
    if a.tri == b.tri && a.pos == b.pos {
        return Sim::IDENTITY;
    }
    let seed = seed.wrapping_mul(7);
    let pa = sample_surface(a, 600, seed.wrapping_add(3));
    let pb = sample_surface(b, 600, seed.wrapping_add(5));
    let bvh = SurfaceBvh::new(b);
    let ca = pa.iter().sum::<DVec3>() / pa.len().max(1) as f64;
    let cb = pb.iter().sum::<DVec3>() / pb.len().max(1) as f64;
    let spread = |p: &[DVec3], c: DVec3| {
        (p.iter().map(|x| x.distance_squared(c)).sum::<f64>() / p.len().max(1) as f64).sqrt()
    };
    let s0 = if scale {
        (spread(&pb, cb) / spread(&pa, ca).max(1e-12)).max(1e-9)
    } else {
        1.0
    };
    let mut rots = cube_turns();
    let (ea, eb) = (principal_axes(&pa), principal_axes(&pb));
    for flip in [
        DVec3::new(1.0, 1.0, 1.0),
        DVec3::new(-1.0, -1.0, 1.0),
        DVec3::new(-1.0, 1.0, -1.0),
        DVec3::new(1.0, -1.0, -1.0),
    ] {
        rots.push(eb * DMat3::from_diagonal(flip) * ea.transpose());
    }
    let mut runs: Vec<(Sim, f64)> = rots
        .into_iter()
        .map(|r| {
            let start = Sim {
                s: s0,
                r,
                t: cb - r * ca * s0,
            };
            icp(&pa, &bvh, start, scale, 30)
        })
        .collect();
    runs.sort_by(|x, y| x.1.total_cmp(&y.1));
    // the best few, judged both ways (a part of b that a lacks shows only from b's side)
    runs.into_iter()
        .take(4)
        .map(|(sim, _)| {
            let (sim, ab) = icp(&pa, &bvh, sim, scale, 60);
            let moved: Vec<DVec3> = pa.iter().map(|p| sim.apply(*p)).collect();
            (sim, ab + mean_nearest(&pb, &moved))
        })
        .min_by(|x, y| x.1.total_cmp(&y.1))
        .map(|x| x.0)
        .unwrap_or(Sim::IDENTITY)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn umeyama_recovers_a_similarity() {
        let src: Vec<DVec3> = (0..20)
            .map(|i| {
                DVec3::new(
                    (i as f64 * 0.7).sin(),
                    (i as f64 * 1.3).cos(),
                    i as f64 * 0.1,
                )
            })
            .collect();
        let truth = Sim {
            s: 1.7,
            r: DMat3::from_quat(DQuat::from_axis_angle(
                DVec3::new(1.0, 2.0, 0.5).normalize(),
                2.2,
            )),
            t: DVec3::new(0.3, -4.0, 2.0),
        };
        let dst: Vec<DVec3> = src.iter().map(|p| truth.apply(*p)).collect();
        let f = umeyama(&src, &dst, true);
        assert!((f.s - 1.7).abs() < 1e-9);
        assert!((f.t - truth.t).length() < 1e-9);
        assert!((f.r.x_axis - truth.r.x_axis).length() < 1e-9);
    }

    #[test]
    fn icp_undoes_an_arbitrary_turn_of_an_asymmetric_shape() {
        let mut m = Tris::default();
        // an L made of two boxes: no symmetry to confuse the fit
        m.push_meshdata(&crate::geom::make_box([1.0, 0.3, 0.2]));
        m.push_meshdata(&crate::geom::make_box([0.3, 0.6, 0.2]).transformed(
            &glam::Mat4::from_translation(glam::Vec3::new(0.35, 0.45, 0.0)),
        ));
        let truth = Sim {
            s: 1.0,
            r: DMat3::from_quat(DQuat::from_euler(glam::EulerRot::XYZ, 0.4, -1.1, 2.5)),
            t: DVec3::new(0.2, 0.1, -0.3),
        };
        let turned = Tris {
            pos: m.pos.iter().map(|p| truth.apply(*p)).collect(),
            tri: m.tri.clone(),
        };
        let f = fit(&turned, &m, false, 0);
        // f maps the turned copy back onto the original
        for p in &m.pos {
            assert!((f.apply(truth.apply(*p)) - *p).length() < 1e-3, "{:?}", f);
        }
    }
}
