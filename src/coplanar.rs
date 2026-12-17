// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Coplanar overlapping faces: two triangles in the same plane, facing the same way and covering the same area.
//! The depth buffer cannot order them, so the render flickers between the two (z-fighting), most visibly in motion.
//! Faces that touch back to back (a box on a floor, two stacked boxes) face opposite ways and are not reported.

use glam::{DVec2, DVec3, Vec3};
use std::collections::{BTreeMap, HashMap};

/// One pair of objects (or one object with itself: duplicated faces) whose faces overlap in a plane.
#[derive(Debug, Clone, PartialEq)]
pub struct Overlap {
    pub a: usize,
    pub b: usize,
    /// overlapping area in m² (scene units squared)
    pub area: f64,
    pub triangle_pairs: usize,
    /// a point inside the largest overlap
    pub at: [f32; 3],
}

struct Tri {
    obj: usize,
    p: [DVec3; 3],
    n: DVec3,
    d: f64,
    area: f64,
    lo: DVec3,
    hi: DVec3,
}

/// Same-facing coplanar overlaps between the given meshes (world space), `tol` the largest plane distance that still
/// counts as coplanar (z-fighting needs about 1e-4 m at a few metres). Overlaps smaller than `min_area` or 1 % of the
/// smaller triangle are ignored (shared edges, slivers). Pairs come sorted by area, largest first.
pub fn find(meshes: &[(&[Vec3], &[[u32; 3]])], tol: f64, min_area: f64) -> Vec<Overlap> {
    let mut groups: HashMap<[i32; 3], Vec<Tri>> = HashMap::new();
    for (obj, (pos, tris)) in meshes.iter().enumerate() {
        for t in tris.iter() {
            let Some(p) = t.iter().map(|&i| pos.get(i as usize).map(|v| v.as_dvec3())).collect::<Option<Vec<_>>>() else { continue };
            let c = (p[1] - p[0]).cross(p[2] - p[0]);
            let len = c.length();
            if len < 1e-12 {
                continue;
            }
            let n = c / len;
            let key = [(n.x * 64.0).round() as i32, (n.y * 64.0).round() as i32, (n.z * 64.0).round() as i32];
            let lo = p[0].min(p[1]).min(p[2]);
            let hi = p[0].max(p[1]).max(p[2]);
            groups.entry(key).or_default().push(Tri { obj, p: [p[0], p[1], p[2]], n, d: n.dot(p[0]), area: len / 2.0, lo, hi });
        }
    }
    let mut acc: BTreeMap<(usize, usize), (f64, usize, f64, DVec3)> = BTreeMap::new();
    for mut g in groups.into_values() {
        g.sort_by(|a, b| a.d.total_cmp(&b.d));
        // clusters of planes closer than `tol`, then a sweep along x inside each one
        let mut start = 0;
        while start < g.len() {
            let mut end = start + 1;
            while end < g.len() && g[end].d - g[end - 1].d < tol {
                end += 1;
            }
            let mut c: Vec<&Tri> = g[start..end].iter().collect();
            start = end;
            if c.len() < 2 {
                continue;
            }
            c.sort_by(|a, b| a.lo.x.total_cmp(&b.lo.x));
            for i in 0..c.len() {
                for j in (i + 1)..c.len() {
                    let (a, b) = (c[i], c[j]);
                    if b.lo.x > a.hi.x + tol {
                        break;
                    }
                    if (a.d - b.d).abs() >= tol || a.n.dot(b.n) < 0.9998 {
                        continue;
                    }
                    if b.lo.y > a.hi.y + tol || a.lo.y > b.hi.y + tol || b.lo.z > a.hi.z + tol || a.lo.z > b.hi.z + tol {
                        continue;
                    }
                    let (area, at) = overlap(a, b);
                    if area < min_area.max(0.01 * a.area.min(b.area)) {
                        continue;
                    }
                    let key = (a.obj.min(b.obj), a.obj.max(b.obj));
                    let e = acc.entry(key).or_insert((0.0, 0, 0.0, at));
                    e.0 += area;
                    e.1 += 1;
                    if area > e.2 {
                        e.2 = area;
                        e.3 = at;
                    }
                }
            }
        }
    }
    let mut out: Vec<Overlap> = acc
        .into_iter()
        .map(|((a, b), (area, n, _, at))| Overlap { a, b, area, triangle_pairs: n, at: [at.x as f32, at.y as f32, at.z as f32] })
        .collect();
    out.sort_by(|x, y| y.area.total_cmp(&x.area));
    out
}

/// Area shared by two coplanar triangles and the centroid of the shared region, clipping `b` by `a` in `a`'s plane.
fn overlap(a: &Tri, b: &Tri) -> (f64, DVec3) {
    let u = (a.p[1] - a.p[0]).normalize();
    let v = a.n.cross(u);
    let o = a.p[0];
    let to2 = |p: DVec3| DVec2::new((p - o).dot(u), (p - o).dot(v));
    let clip = [to2(a.p[0]), to2(a.p[1]), to2(a.p[2])]; // counter-clockwise about a.n by construction
    let mut poly: Vec<DVec2> = b.p.iter().map(|&p| to2(p)).collect();
    for k in 0..3 {
        let (e0, e1) = (clip[k], clip[(k + 1) % 3]);
        let side = |p: DVec2| (e1 - e0).perp_dot(p - e0);
        let mut next = Vec::with_capacity(poly.len() + 2);
        for i in 0..poly.len() {
            let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
            let (sp, sq) = (side(p), side(q));
            if sp >= 0.0 {
                next.push(p);
            }
            if (sp >= 0.0) != (sq >= 0.0) {
                next.push(p + (q - p) * (sp / (sp - sq)));
            }
        }
        poly = next;
        if poly.len() < 3 {
            return (0.0, o);
        }
    }
    let mut area2 = 0.0;
    let mut cen = DVec2::ZERO;
    for i in 0..poly.len() {
        let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
        let cr = p.perp_dot(q);
        area2 += cr;
        cen += (p + q) * cr;
    }
    if area2.abs() < 1e-18 {
        return (0.0, o);
    }
    let c = cen / (3.0 * area2);
    (area2.abs() / 2.0, o + u * c.x + v * c.y)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// an axis-aligned quad as two triangles, normal +z (or -z when `down`)
    fn quad(x0: f32, y0: f32, x1: f32, y1: f32, z: f32, down: bool) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let p = vec![Vec3::new(x0, y0, z), Vec3::new(x1, y0, z), Vec3::new(x1, y1, z), Vec3::new(x0, y1, z)];
        let t = if down { vec![[0, 2, 1], [0, 3, 2]] } else { vec![[0, 1, 2], [0, 2, 3]] };
        (p, t)
    }

    #[test]
    fn same_facing_overlap_is_found_with_its_area() {
        let a = quad(0.0, 0.0, 2.0, 2.0, 0.0, false);
        let b = quad(1.0, 1.0, 3.0, 3.0, 0.00005, false); // 0.05 mm above: still fights
        let hits = find(&[(&a.0, &a.1), (&b.0, &b.1)], 1e-4, 1e-6);
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].a, hits[0].b), (0, 1));
        assert!((hits[0].area - 1.0).abs() < 1e-6, "{}", hits[0].area);
        let at = hits[0].at;
        assert!(at[0] > 1.0 && at[0] < 2.0 && at[1] > 1.0 && at[1] < 2.0, "{at:?}");
    }

    #[test]
    fn touching_back_to_back_or_offset_or_adjacent_is_not_a_fight() {
        let floor = quad(0.0, 0.0, 2.0, 2.0, 0.0, false);
        let box_bottom = quad(0.5, 0.5, 1.5, 1.5, 0.0, true); // a box resting on the floor
        let decal = quad(0.5, 0.5, 1.5, 1.5, 0.002, false); // lifted 2 mm: no fight
        let next = quad(2.0, 0.0, 4.0, 2.0, 0.0, false); // shares only an edge
        let hits = find(&[(&floor.0, &floor.1), (&box_bottom.0, &box_bottom.1), (&decal.0, &decal.1), (&next.0, &next.1)], 1e-4, 1e-6);
        assert!(hits.is_empty(), "{hits:?}");
        // the two triangles of one quad share an edge only
        assert!(find(&[(&floor.0, &floor.1)], 1e-4, 1e-6).is_empty());
    }

    #[test]
    fn duplicated_faces_inside_one_mesh_are_reported_on_that_mesh() {
        let (mut p, mut t) = quad(0.0, 0.0, 1.0, 1.0, 0.0, false);
        let (p2, t2) = quad(0.0, 0.0, 1.0, 1.0, 0.0, false);
        t.extend(t2.iter().map(|x| x.map(|i| i + p.len() as u32)));
        p.extend(p2);
        let hits = find(&[(&p, &t)], 1e-4, 1e-6);
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].a, hits[0].b), (0, 0));
        assert!((hits[0].area - 1.0).abs() < 1e-6);
    }

    #[test]
    fn vertical_walls_in_one_plane_are_found() {
        // two walls drawn along the same line, facing -y
        let wall = |x0: f32, x1: f32| -> (Vec<Vec3>, Vec<[u32; 3]>) {
            (vec![Vec3::new(x0, 0.0, 0.0), Vec3::new(x1, 0.0, 0.0), Vec3::new(x1, 0.0, 3.0), Vec3::new(x0, 0.0, 3.0)], vec![[0, 1, 2], [0, 2, 3]])
        };
        let a = wall(0.0, 4.0);
        let b = wall(3.0, 6.0);
        let hits = find(&[(&a.0, &a.1), (&b.0, &b.1)], 1e-4, 1e-6);
        assert_eq!(hits.len(), 1);
        assert!((hits[0].area - 3.0).abs() < 1e-6, "{}", hits[0].area);
    }
}
