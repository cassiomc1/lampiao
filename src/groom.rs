//! Stylized locks swept along artist-defined centre lines. The fourth
//! component is the local half-width. Roots and tips are capped.
use crate::geom::MeshData;
use glam::{Vec2, Vec3, Vec4};

pub fn locks(
    guides: &[Vec<[f32; 4]>],
    segments: u32,
    flatness: f32,
    twist: f32,
    normal: [f32; 3],
) -> MeshData {
    let mut mesh = MeshData::default();
    let thickness = flatness.clamp(0.04, 1.0);
    let n = segments.clamp(3, 48);
    const SIDES: u32 = 10;
    for guide in guides.iter().take(1024) {
        let mut points: Vec<Vec4> = Vec::new();
        for &v in guide.iter().take(128) {
            let p = Vec4::from(v);
            if p.is_finite()
                && p.w >= 0.
                && points
                    .last()
                    .is_none_or(|q| (p.truncate() - q.truncate()).length_squared() > 1e-12)
            {
                points.push(p);
            }
        }
        if points.len() < 2 {
            continue;
        }
        let end = points.len() - 1;
        let at = |t: f32| {
            let f = t.clamp(0., 1.) * end as f32;
            let k = (f as usize).min(end - 1);
            let u = f - k as f32;
            let a = points[k.saturating_sub(1)];
            let b = points[k];
            let c = points[k + 1];
            let d = points[(k + 2).min(end)];
            let p = b
                + (c - a) * (u * 0.5)
                + (2. * a - 5. * b + 4. * c - d) * (u * u * 0.5)
                + (-a + 3. * b - 3. * c + d) * (u * u * u * 0.5);
            (p.truncate(), (b.w * (1. - u) + c.w * u).max(0.00001))
        };
        let mut up = Vec3::from(normal);
        let mut tangent = Vec3::Z;
        let base = mesh.v.len() as u32;
        for j in 0..=n {
            let t = j as f32 / n as f32;
            let (p, r) = at(t);
            let v = at(t + 0.001).0 - at(t - 0.001).0;
            tangent = v.try_normalize().unwrap_or(tangent);
            // Reproject the previous normal instead of resetting the frame at poles.
            up = (up - tangent * up.dot(tangent))
                .try_normalize()
                .unwrap_or_else(|| tangent.any_orthonormal_vector());
            let wide = up.cross(tangent);
            let (s, c) = (t * twist).sin_cos();
            let major = c * wide + s * up;
            let minor = c * up - s * wide;
            for k in 0..SIDES {
                let u = k as f32 / SIDES as f32;
                let (sn, cs) = (std::f32::consts::TAU * u).sin_cos();
                let pos = p + r * (major * cs + minor * (sn * thickness));
                let nor = (major * cs + minor * (sn / thickness)).normalize();
                let a = mesh.push_vertex(pos, nor, Vec2::new(u, t));
                if j > 0 {
                    let b = base + j * SIDES + (k + 1) % SIDES;
                    mesh.i
                        .extend_from_slice(&[a - SIDES, b - SIDES, b, a - SIDES, b, a]);
                }
            }
        }
        for k in 1..SIDES - 1 {
            let tip = base + n * SIDES;
            mesh.i
                .extend_from_slice(&[base, base + k + 1, base + k, tip, tip + k, tip + k + 1]);
        }
    }
    mesh.finish_gen()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lock_is_closed_and_tapers_after_repeated_root() {
        let r = [0., 0., 0., 0.1];
        let mesh = locks(
            &[vec![r, r, [0., 0., 1., 0.03], [0.3, 0., 2., 0.]]],
            12,
            0.38,
            0.7,
            [0., 0., 1.],
        );
        assert_eq!(mesh.v.len(), 130);
        assert_eq!(mesh.i.len(), (12 * 20 + 16) * 3);
        assert!(mesh
            .v
            .iter()
            .all(|v| Vec3::from(v.pos).is_finite() && Vec3::from(v.nrm).is_normalized()));
        assert!((Vec3::from(mesh.v[129].pos) - Vec3::new(0.3, 0., 2.)).length() < 0.00002);
        let mut edges = std::collections::HashMap::new();
        for tri in mesh.i.chunks_exact(3) {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        assert!(edges.values().all(|&n| n == 2));
    }
}
