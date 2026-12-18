//! Self contact for welded fabric particles, including the space between them.
use glam::Vec3;
use std::collections::BTreeSet;
#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
    id: usize,
}

#[derive(Default)]
pub(super) struct Surface {
    faces: Vec<[usize; 3]>,
    edges: Vec<[usize; 2]>,
    adjacent: Vec<Vec<usize>>,
    boxes: Vec<Bounds>,
    order: Vec<usize>,
    pub hits: [usize; 2],
}
impl Surface {
    pub fn new(index: &[u32], weld: &[usize]) -> Self {
        let mut edges = BTreeSet::new();
        let mut faces = Vec::new();
        let mut adjacent = vec![Vec::new(); weld.len()];
        for tri in index.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|k| weld[tri[k] as usize]);
            if a == b || b == c || a == c {
                continue;
            }
            faces.push([a, b, c]);
            for (a, b) in [(a, b), (b, c), (c, a)] {
                if edges.insert([a.min(b), a.max(b)]) {
                    adjacent[a].push(b);
                    adjacent[b].push(a);
                }
            }
        }
        let order = (0..weld.len()).filter(|&i| weld[i] == i).collect();
        Self {
            faces,
            edges: edges.into_iter().collect(),
            adjacent,
            order,
            ..Self::default()
        }
    }
    pub fn solve(&mut self, p: &mut [Vec3], prev: &[Vec3], rest: &[Vec3], free: &[bool], gap: f32) {
        if gap <= 0. {
            return;
        }
        let margin = Vec3::splat(gap);
        // Swept bounds include the last substep. Use a stable tie break at seams.
        // Projections mutate p during the sweep, so index the immutable start
        // positions and expand both ends by the largest horizontal displacement.
        self.order
            .sort_unstable_by(|&i, &j| prev[i].x.total_cmp(&prev[j].x).then(i.cmp(&j)));
        let reach = self
            .order
            .iter()
            .map(|&i| (p[i].x - prev[i].x).abs())
            .fold(0f32, f32::max);
        for &[a, b, c] in &self.faces {
            let lo = p[a]
                .min(p[b])
                .min(p[c])
                .min(prev[a])
                .min(prev[b])
                .min(prev[c])
                - margin;
            let hi = p[a]
                .max(p[b])
                .max(p[c])
                .max(prev[a])
                .max(prev[b])
                .max(prev[c])
                + margin;
            let start = self.order.partition_point(|&i| prev[i].x < lo.x - reach);
            for &i in &self.order[start..] {
                if prev[i].x > hi.x + reach {
                    break;
                }
                if p[i].min(prev[i]).cmpgt(hi).any() || p[i].max(prev[i]).cmplt(lo).any() {
                    continue;
                }
                if [a, b, c]
                    .iter()
                    .any(|&j| i == j || self.adjacent[i].contains(&j))
                {
                    continue;
                }
                let ids = [i, a, b, c];
                let Some((weights, axis)) = facet(ids.map(|j| p[j])) else {
                    continue;
                };
                self.hits[0] += resolve(ids, weights, axis, p, prev, rest, free, gap) as usize;
            }
        }
        self.boxes.clear();
        for (id, &[a, b]) in self.edges.iter().enumerate() {
            let lo = p[a].min(p[b]).min(prev[a]).min(prev[b]);
            let hi = p[a].max(p[b]).max(prev[a]).max(prev[b]);
            self.boxes.push(Bounds { lo, hi, id });
        }
        self.boxes
            .sort_unstable_by(|a, b| a.lo.x.total_cmp(&b.lo.x).then(a.id.cmp(&b.id)));
        for (k, x) in self.boxes.iter().enumerate() {
            let [a, b] = self.edges[x.id];
            for y in &self.boxes[k + 1..] {
                if y.lo.x > x.hi.x + gap {
                    break;
                }
                if (x.lo - y.hi).cmpgt(margin).any() || (y.lo - x.hi).cmpgt(margin).any() {
                    continue;
                }
                let [c, d] = self.edges[y.id];
                if [a, b].iter().any(|&i| {
                    i == c
                        || i == d
                        || self.adjacent[i].contains(&c)
                        || self.adjacent[i].contains(&d)
                }) {
                    continue;
                }
                let ids = [a, b, c, d];
                let Some((weights, axis)) = edge_pair(ids.map(|j| p[j])) else {
                    continue;
                };
                self.hits[1] += resolve(ids, weights, axis, p, prev, rest, free, gap) as usize;
            }
        }
    }
}

fn facet([q, a, b, c]: [Vec3; 4]) -> Option<([f32; 4], Vec3)> {
    let (u, v, w) = (b - a, c - a, q - a);
    let n = u.cross(v);
    let det = n.length_squared();
    if det < 1e-16 {
        return None;
    }
    let s = w.cross(v).dot(n) / det;
    let t = u.cross(w).dot(n) / det;
    if s < 0. || t < 0. || s + t > 1. {
        return None;
    }
    Some(([1., s + t - 1., -s, -t], n / det.sqrt()))
}
fn edge_pair([a, b, c, d]: [Vec3; 4]) -> Option<([f32; 4], Vec3)> {
    let (u, v, w) = (b - a, d - c, c - a);
    let n = u.cross(v);
    let det = n.length_squared();
    if det < 1e-16 {
        return None;
    }
    let s = w.cross(v).dot(n) / det;
    let t = w.cross(u).dot(n) / det;
    if !(0.0..=1.).contains(&s) || !(0.0..=1.).contains(&t) {
        return None;
    }
    Some(([1. - s, s, t - 1., -t], n / det.sqrt()))
}

// Signed separation preserves the side occupied before a fast crossing.
// The least-squares projection moves each point by its barycentric share.
#[allow(clippy::too_many_arguments)]
fn resolve(
    ids: [usize; 4],
    w: [f32; 4],
    n: Vec3,
    p: &mut [Vec3],
    prev: &[Vec3],
    rest: &[Vec3],
    free: &[bool],
    gap: f32,
) -> bool {
    let relative = |v: &[Vec3]| (0..4).fold(Vec3::ZERO, |s, k| s + v[ids[k]] * w[k]);
    let before = relative(prev);
    let dist = relative(p).dot(n);
    let old = before.dot(n);
    let sign = if old.abs() > 1e-6 {
        old.signum()
    } else {
        dist.signum()
    };
    let depth = gap - dist * sign;
    if depth <= 0. || relative(rest).length_squared() < gap * gap * 1.01 {
        return false;
    }
    // A newly overlapping projection that approached from outside the
    // primitive must not drag distant particles through a whole panel.
    if dist.abs() > gap && before.length() > old.abs() + gap {
        return false;
    }
    let denom: f32 = (0..4).filter(|&k| free[ids[k]]).map(|k| w[k] * w[k]).sum();
    if denom < 1e-5 {
        return false;
    }
    let offset = n * (depth * sign / denom);
    for k in 0..4 {
        if free[ids[k]] {
            p[ids[k]] += (offset * w[k]).clamp_length_max(gap * 4.);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn folded_panel_stops_inside_triangle_even_after_crossing() {
        let mut mesh = Surface::new(&[0, 1, 2, 3, 4, 5], &[0, 1, 2, 3, 4, 5]);
        let mut rest = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::new(0.25, 0.25, 0.4),
            Vec3::new(0.3, 0.25, 0.5),
            Vec3::new(0.25, 0.3, 0.5),
        ];
        let free = [false, false, false, true, true, true];
        for z in [0.003, -0.021] {
            let mut p = rest;
            p[3].z = z;
            mesh.solve(&mut p, &rest, &rest, &free, 0.012);
            assert!((p[3].z - 0.012).abs() < 1e-6);
            assert_eq!(&p[..3], &rest[..3]);
        }
        assert_eq!(mesh.hits[0], 2);
        rest[3].z = -0.03;
        let mut p = rest;
        p[3].z = 0.002;
        mesh.solve(&mut p, &rest, &rest, &free, 0.012);
        assert!((p[3].z + 0.012).abs() < 1e-6);
    }
    #[test]
    fn edge_interiors_separate_and_pins_hold() {
        let mut mesh = Surface::new(&[0, 1, 2, 3, 4, 5], &[0, 1, 2, 3, 4, 5]);
        let rest = [
            -Vec3::X,
            Vec3::X,
            Vec3::new(0., 0., -1.),
            Vec3::new(0., -1., 0.2),
            Vec3::new(0., 1., 0.2),
            Vec3::Z,
        ];
        let mut p = rest;
        p[3].z = -0.01;
        p[4].z = -0.01;
        mesh.solve(
            &mut p,
            &rest,
            &rest,
            &[false, false, false, true, true, true],
            0.015,
        );
        assert!(mesh.hits[1] > 0);
        assert!(((p[3].z + p[4].z) * 0.5 - 0.015).abs() < 1e-6);
        assert_eq!(&p[..3], &rest[..3]);
    }
}
