//! Patch retopology: a quad grid spanned by four boundary curves (bilinearly blended Coons patch), for
//! `prim: "patch"`. Paired with a `shrinkwrap` modifier aimed at a dense reference mesh, the grid lands on that
//! surface: guide curves drawn around a region become a clean quad patch over it.
//!
//! The curves are polylines that go around the patch as a loop — `c0` from corner 00 to 10, `c1` from 10 to 11,
//! `c2` from 11 to 01, `c3` from 01 back to 00 — each resampled by arc length to `u` (c0, c2) or `v` (c1, c3)
//! segments. Corners that do not meet (beyond 1% of the patch size) are an error that names the pair.

use crate::geom::MeshData;
use anyhow::{ensure, Result};
use glam::{Vec2, Vec3};

/// `n + 1` points evenly spaced by arc length along a polyline.
fn resample(c: &[Vec3], n: usize) -> Vec<Vec3> {
    let mut acc = vec![0.0f32];
    for w in c.windows(2) {
        acc.push(acc.last().unwrap() + w[0].distance(w[1]));
    }
    let total = *acc.last().unwrap();
    (0..=n)
        .map(|k| {
            let s = total * k as f32 / n as f32;
            let i = acc.partition_point(|&a| a <= s).clamp(1, c.len() - 1);
            let span = acc[i] - acc[i - 1];
            let t = if span > 0.0 { (s - acc[i - 1]) / span } else { 0.0 };
            c[i - 1].lerp(c[i], t.clamp(0.0, 1.0))
        })
        .collect()
}

pub fn make_patch(curves: &[Vec<[f32; 3]>], u: u32, v: u32) -> Result<MeshData> {
    ensure!(curves.len() == 4, "patch: needs exactly 4 boundary curves (c0..c3 around the loop), got {}", curves.len());
    for (i, c) in curves.iter().enumerate() {
        ensure!(c.len() >= 2, "patch: curve c{i} needs at least 2 points");
    }
    let (nu, nv) = (u.clamp(1, 512) as usize, v.clamp(1, 512) as usize);
    let c: Vec<Vec<Vec3>> = curves.iter().map(|c| c.iter().map(|p| Vec3::from(*p)).collect()).collect();
    let size = c.iter().flatten().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let tol = (size.1 - size.0).length().max(1e-6) * 0.01;
    for i in 0..4 {
        let (end, start) = (*c[i].last().unwrap(), c[(i + 1) % 4][0]);
        ensure!(end.distance(start) <= tol, "patch: c{i} ends at {end} but c{} starts at {start} (curves must form a loop)", (i + 1) % 4);
    }
    let bottom = resample(&c[0], nu);
    let right = resample(&c[1], nv);
    let mut top = resample(&c[2], nu);
    top.reverse();
    let mut left = resample(&c[3], nv);
    left.reverse();
    let (p00, p10, p11, p01) = (bottom[0], bottom[nu], top[nu], top[0]);
    let at = |i: usize, j: usize| -> Vec3 {
        let (s, t) = (i as f32 / nu as f32, j as f32 / nv as f32);
        let ruled_v = bottom[i] * (1.0 - t) + top[i] * t;
        let ruled_u = left[j] * (1.0 - s) + right[j] * s;
        let bilinear = p00 * (1.0 - s) * (1.0 - t) + p10 * s * (1.0 - t) + p01 * (1.0 - s) * t + p11 * s * t;
        ruled_v + ruled_u - bilinear
    };
    let grid: Vec<Vec<Vec3>> = (0..=nv).map(|j| (0..=nu).map(|i| at(i, j)).collect()).collect();
    let mut md = MeshData::default();
    for j in 0..nv {
        for i in 0..nu {
            let q = [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]];
            let n = (q[1] - q[0]).cross(q[3] - q[0]).normalize_or_zero();
            let uv = |a: usize, b: usize| Vec2::new(a as f32 / nu as f32, 1.0 - b as f32 / nv as f32);
            let uvs = [uv(i, j), uv(i + 1, j), uv(i + 1, j + 1), uv(i, j + 1)];
            let ids: Vec<u32> = (0..4).map(|k| md.push_vertex(q[k], n, uvs[k])).collect();
            md.i.extend_from_slice(&[ids[0], ids[1], ids[2], ids[0], ids[2], ids[3]]);
        }
    }
    Ok(md.finish_gen())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Mesh;

    fn arc(a: Vec3, b: Vec3, bulge: Vec3, n: usize) -> Vec<[f32; 3]> {
        (0..=n)
            .map(|k| {
                let t = k as f32 / n as f32;
                (a.lerp(b, t) + bulge * (4.0 * t * (1.0 - t))).to_array()
            })
            .collect()
    }

    #[test]
    fn coons_patch_interpolates_its_boundary_with_quads() {
        let (p00, p10, p11, p01) = (Vec3::ZERO, Vec3::X * 2.0, Vec3::new(2.0, 1.0, 0.0), Vec3::Y);
        let up = Vec3::Z * 0.5;
        let curves = vec![arc(p00, p10, up, 8), arc(p10, p11, Vec3::ZERO, 3), arc(p11, p01, up, 8), arc(p01, p00, Vec3::ZERO, 3)];
        let md = make_patch(&curves, 8, 4).unwrap();
        let m = Mesh::from_meshdata(&md);
        assert_eq!(m.faces.len(), 32);
        assert!(m.faces.iter().all(|f| f.len == 4), "quad grid");
        assert_eq!(m.pos.len(), 9 * 5, "shared grid vertices");
        // the arching boundaries carry into the interior: the middle row bulges by 0.5 as well
        let mid = m.pos.iter().filter(|p| (p.x - 1.0).abs() < 1e-4).map(|p| p.z).fold(f32::MIN, f32::max);
        assert!((mid - 0.5).abs() < 1e-4, "{mid}");
        // corners are exact
        for c in [p00, p10, p11, p01] {
            assert!(m.pos.iter().any(|p| p.distance(c) < 1e-5), "corner {c}");
        }
    }

    #[test]
    fn open_loops_are_refused() {
        let curves = vec![arc(Vec3::ZERO, Vec3::X, Vec3::ZERO, 2), arc(Vec3::X, Vec3::ONE, Vec3::ZERO, 2), arc(Vec3::ONE, Vec3::Y, Vec3::ZERO, 2), arc(Vec3::Y, Vec3::new(0.0, 0.5, 0.0), Vec3::ZERO, 2)];
        let e = make_patch(&curves, 4, 4).err().unwrap().to_string();
        assert!(e.contains("c3") && e.contains("c0"), "{e}");
    }
}
