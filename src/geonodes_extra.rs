//! More Geometry Nodes, after ideas in Sverchok's node set (written here from the underlying maths, no Sverchok code):
//! Voronoi fracture, Lloyd-relaxed points, catenary cables, the dual mesh, wireframe struts, filleted polylines and
//! Hobby curves. `geonodes.rs` wires them into the graph.

use crate::mesh::Mesh;
use crate::pathcurve::CurvePtIn;
use anyhow::{bail, ensure};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

/// A mesh from polygons (outward winding), welding equal positions.
pub fn mesh_from_polys(polys: &[Vec<Vec3>], smooth: bool) -> Mesh {
    let mut m = Mesh::default();
    let mut ids: HashMap<[i32; 3], u32> = HashMap::new();
    for poly in polys {
        if poly.len() < 3 {
            continue;
        }
        let vs: Vec<u32> = poly
            .iter()
            .map(|p| {
                let k = [
                    (p.x * 1e5).round() as i32,
                    (p.y * 1e5).round() as i32,
                    (p.z * 1e5).round() as i32,
                ];
                *ids.entry(k).or_insert_with(|| {
                    m.pos.push(*p);
                    m.gen.push(*p);
                    (m.pos.len() - 1) as u32
                })
            })
            .collect();
        let mut vs2 = vs.clone();
        vs2.dedup();
        if vs2.len() >= 3 && vs2.first() != vs2.last() {
            let uv = vec![Vec2::ZERO; vs2.len()];
            let nrm = vec![Vec3::ZERO; vs2.len()];
            m.add_face(&vs2, &uv, &nrm, 0, smooth);
        }
    }
    m.recompute_normals(None);
    m
}

/// Polygons of a mesh (one per face, its vertex positions in order).
fn polys_of(m: &Mesh) -> Vec<Vec<Vec3>> {
    m.faces
        .iter()
        .map(|f| {
            (0..f.len as usize)
                .map(|k| m.pos[m.corner_vert[f.start as usize + k] as usize])
                .collect()
        })
        .collect()
}

// ------------------------------------------------------------------ convex cells and Voronoi fracture

/// Keeps the part of a convex polytope where `n·x <= d`, closing the cut with a new face.
fn clip_convex(polys: &[Vec<Vec3>], n: Vec3, d: f32) -> Vec<Vec<Vec3>> {
    let side = |p: Vec3| n.dot(p) - d;
    let mut out = Vec::new();
    let mut cut: Vec<Vec3> = Vec::new();
    for poly in polys {
        let mut res = Vec::new();
        for i in 0..poly.len() {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            let (sa, sb) = (side(a), side(b));
            if sa <= 0.0 {
                res.push(a);
            }
            if (sa <= 0.0) != (sb <= 0.0) {
                let t = sa / (sa - sb);
                let p = a + (b - a) * t;
                res.push(p);
                cut.push(p);
            }
        }
        if res.len() >= 3 {
            out.push(res);
        }
    }
    if cut.len() >= 3 {
        let c = cut.iter().copied().sum::<Vec3>() / cut.len() as f32;
        let u = n.any_orthonormal_vector();
        let v = n.cross(u);
        cut.sort_by(|a, b| {
            let (da, db) = (*a - c, *b - c);
            da.dot(v)
                .atan2(da.dot(u))
                .total_cmp(&db.dot(v).atan2(db.dot(u)))
        });
        cut.dedup_by(|a, b| a.distance_squared(*b) < 1e-12);
        if cut.len() >= 3 {
            out.push(cut);
        }
    }
    out
}

fn box_polys(lo: Vec3, hi: Vec3) -> Vec<Vec<Vec3>> {
    let p =
        |x: usize, y: usize, z: usize| Vec3::new([lo.x, hi.x][x], [lo.y, hi.y][y], [lo.z, hi.z][z]);
    vec![
        vec![p(0, 0, 0), p(0, 1, 0), p(1, 1, 0), p(1, 0, 0)],
        vec![p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)],
        vec![p(0, 0, 0), p(1, 0, 0), p(1, 0, 1), p(0, 0, 1)],
        vec![p(0, 1, 0), p(0, 1, 1), p(1, 1, 1), p(1, 1, 0)],
        vec![p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), p(0, 1, 0)],
        vec![p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1)],
    ]
}

/// Whether `p` is inside a closed mesh (ray parity along a slightly tilted axis).
pub fn inside(m: &Mesh, p: Vec3) -> bool {
    let dir = Vec3::new(0.000_123, 0.000_371, 1.0).normalize();
    let mut hits = 0;
    for f in 0..m.faces.len() {
        for t in m.triangulate_face(f) {
            let [a, b, c] = t.map(|k| m.pos[m.corner_vert[k as usize] as usize]);
            // Möller–Trumbore
            let (e1, e2) = (b - a, c - a);
            let h = dir.cross(e2);
            let det = e1.dot(h);
            if det.abs() < 1e-12 {
                continue;
            }
            let s = p - a;
            let u = s.dot(h) / det;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let q = s.cross(e1);
            let v = dir.dot(q) / det;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            if e2.dot(q) / det > 0.0 {
                hits += 1;
            }
        }
    }
    hits % 2 == 1
}

/// Breaks a closed mesh into `cells` Voronoi pieces around seeded points inside it. `gap` (m) opens a crack between
/// neighbours; `explode` pushes each piece away from the centre by that fraction of its distance. Each piece is the
/// mesh intersected with its convex cell (`mesh_ops::boolean`), its cut faces on material slot `inner_mat`.
pub fn voronoi_fracture(
    m: &Mesh,
    cells: u32,
    seed: u32,
    gap: f32,
    explode: f32,
    inner_mat: u32,
    rng: impl Fn(u32, u32) -> f32,
) -> anyhow::Result<Vec<Mesh>> {
    ensure!(!m.faces.is_empty(), "voronoi_fracture: empty input mesh");
    let cells = cells.clamp(1, 512);
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in &m.pos {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let size = (hi - lo).max(Vec3::splat(1e-4));
    let mut seeds = Vec::new();
    let mut k = 0;
    while seeds.len() < cells as usize && k < cells * 64 {
        let p = lo + size * Vec3::new(rng(seed, k * 3), rng(seed, k * 3 + 1), rng(seed, k * 3 + 2));
        k += 1;
        if inside(m, p) {
            seeds.push(p);
        }
    }
    ensure!(
        !seeds.is_empty(),
        "voronoi_fracture: no seed point fell inside the mesh (is it closed?)"
    );
    let centre = (lo + hi) * 0.5;
    let pad = size.max_element() * 0.05;
    let outer = box_polys(lo - Vec3::splat(pad), hi + Vec3::splat(pad));
    let mut pieces = Vec::new();
    for (i, &s) in seeds.iter().enumerate() {
        let mut cell = outer.clone();
        for (j, &o) in seeds.iter().enumerate() {
            if i == j {
                continue;
            }
            let n = (o - s).normalize_or_zero();
            if n == Vec3::ZERO {
                continue;
            }
            let mid = (s + o) * 0.5;
            cell = clip_convex(&cell, n, n.dot(mid) - gap * 0.5);
            if cell.is_empty() {
                break;
            }
        }
        if cell.len() < 4 {
            continue;
        }
        let mut cm = mesh_from_polys(&cell, false);
        for f in &mut cm.faces {
            f.mat = inner_mat;
        }
        let mut piece = crate::mesh_ops::boolean(m, &cm, "intersect");
        if piece.faces.is_empty() {
            continue;
        }
        if explode != 0.0 {
            let off = (s - centre) * explode;
            for p in &mut piece.pos {
                *p += off;
            }
        }
        piece.recompute_normals(None);
        pieces.push(piece);
    }
    Ok(pieces)
}

// ------------------------------------------------------------------ Lloyd relaxation of points on a surface

/// Moves each point to the centre of its Voronoi region on the surface (`iterations` rounds of Lloyd's algorithm over
/// dense surface samples `samples`), keeping it on the surface. Returns the new positions and normals.
pub fn lloyd_relax(
    points: &[Vec3],
    samples: &[(Vec3, Vec3)],
    iterations: u32,
) -> (Vec<Vec3>, Vec<Vec3>) {
    let mut pos = points.to_vec();
    let mut nrm = vec![Vec3::Z; pos.len()];
    if pos.is_empty() || samples.is_empty() {
        return (pos, nrm);
    }
    for _ in 0..iterations.min(50) {
        let mut sum = vec![Vec3::ZERO; pos.len()];
        let mut cnt = vec![0u32; pos.len()];
        let mut owner = vec![0usize; samples.len()];
        for (si, (q, _)) in samples.iter().enumerate() {
            let mut best = (f32::MAX, 0usize);
            for (pi, p) in pos.iter().enumerate() {
                let d = p.distance_squared(*q);
                if d < best.0 {
                    best = (d, pi);
                }
            }
            owner[si] = best.1;
            sum[best.1] += *q;
            cnt[best.1] += 1;
        }
        // the centroid leaves a curved surface: snap to the region's sample nearest to it
        let mut snap = vec![(f32::MAX, Vec3::ZERO, Vec3::Z); pos.len()];
        for (si, (q, n)) in samples.iter().enumerate() {
            let o = owner[si];
            if cnt[o] == 0 {
                continue;
            }
            let c = sum[o] / cnt[o] as f32;
            let d = c.distance_squared(*q);
            if d < snap[o].0 {
                snap[o] = (d, *q, *n);
            }
        }
        for i in 0..pos.len() {
            if cnt[i] > 0 {
                pos[i] = snap[i].1;
                nrm[i] = snap[i].2;
            }
        }
    }
    (pos, nrm)
}

// ------------------------------------------------------------------ curves

/// A hanging cable of length `length` between `a` and `b` under gravity along −Z (a catenary), as `n` + 1 points.
pub fn catenary(a: Vec3, b: Vec3, length: f32, n: u32) -> Vec<Vec3> {
    let n = n.clamp(2, 1024);
    let hz = Vec3::new(b.x - a.x, b.y - a.y, 0.0);
    let dh = hz.length() as f64;
    let v = (b.z - a.z) as f64;
    let chord = (dh * dh + v * v).sqrt();
    let l = (length as f64).max(chord * 1.000_001);
    if dh < 1e-6 || chord < 1e-9 {
        // vertical or degenerate: the cable hangs straight
        return (0..=n).map(|i| a.lerp(b, i as f32 / n as f32)).collect();
    }
    // sinh(ξ)/ξ = r, r = √(L² − v²)/dh > 1, ξ = dh / 2a
    let r = (l * l - v * v).sqrt() / dh;
    let (mut lo, mut hi) = (1e-9f64, 1.0f64);
    while hi.sinh() / hi < r {
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid.sinh() / mid < r {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let xi = 0.5 * (lo + hi);
    let ca = dh / (2.0 * xi);
    let x0 = dh / 2.0 - ca * (v / l).atanh();
    let c = a.z as f64 - ca * (-x0 / ca).cosh();
    let dir = hz.normalize();
    (0..=n)
        .map(|i| {
            let x = dh * i as f64 / n as f64;
            let z = ca * ((x - x0) / ca).cosh() + c;
            let p = a + dir * x as f32;
            Vec3::new(p.x, p.y, z as f32)
        })
        .collect()
}

/// A polyline with each inner corner (all of them when `cyclic`) rounded by an arc of `radius` (Bezier points;
/// a corner too tight for the radius gets the largest arc that fits halfway along its edges).
pub fn fillet(points: &[Vec3], radius: f32, cyclic: bool) -> anyhow::Result<Vec<CurvePtIn>> {
    ensure!(points.len() >= 2, "curve_fillet needs at least 2 points");
    let n = points.len();
    let mut out = Vec::new();
    let arr = |v: Vec3| [v.x, v.y, v.z];
    for i in 0..n {
        let corner = cyclic || (i > 0 && i < n - 1);
        if !corner || radius <= 0.0 {
            out.push(CurvePtIn::Simple(arr(points[i])));
            continue;
        }
        let p = points[i];
        let a = points[(i + n - 1) % n];
        let b = points[(i + 1) % n];
        let (u, v) = ((a - p).normalize_or_zero(), (b - p).normalize_or_zero());
        let cosang = u.dot(v).clamp(-1.0, 1.0);
        if u == Vec3::ZERO || v == Vec3::ZERO || cosang < -0.9999 {
            out.push(CurvePtIn::Simple(arr(p)));
            continue;
        }
        let half = cosang.acos() * 0.5;
        let lim = ((a - p).length().min((b - p).length())) * 0.5;
        let t = (radius / half.tan()).min(lim);
        let r = t * half.tan();
        let turn = std::f32::consts::PI - 2.0 * half;
        let h = 4.0 / 3.0 * (turn / 4.0).tan() * r;
        let (t1, t2) = (p + u * t, p + v * t);
        out.push(CurvePtIn::Full {
            co: arr(t1),
            left: Some(arr(t1 + u * h)),
            right: Some(arr(t1 - u * h)),
            tilt: 0.0,
            radius: 1.0,
        });
        out.push(CurvePtIn::Full {
            co: arr(t2),
            left: Some(arr(t2 - v * h)),
            right: Some(arr(t2 + v * h)),
            tilt: 0.0,
            radius: 1.0,
        });
    }
    Ok(out)
}

/// Hobby's velocity function for tension 1 (MetaPost's `velocity`).
fn hobby_rho(th: f64, ph: f64) -> f64 {
    let s5 = 5f64.sqrt();
    let num = 2.0
        + 2f64.sqrt()
            * (th.sin() - ph.sin() / 16.0)
            * (ph.sin() - th.sin() / 16.0)
            * (th.cos() - ph.cos());
    let den = 3.0 * (1.0 + 0.5 * (s5 - 1.0) * th.cos() + 0.5 * (3.0 - s5) * ph.cos());
    num / den
}

fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-14 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let k = a[r][c] / a[c][c];
            if k == 0.0 {
                continue;
            }
            for j in c..n {
                a[r][j] -= k * a[c][j];
            }
            b[r] -= k * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|j| a[r][j] * x[j]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// A smooth curve through `points` by John Hobby's algorithm (tension 1, curl 1 at open ends): the shapes a designer
/// would draw, rounder than Catmull–Rom. Solved in the points' best-fit plane; their distance from it is blended
/// along each segment.
pub fn hobby(points: &[Vec3], cyclic: bool) -> anyhow::Result<Vec<CurvePtIn>> {
    let mut pts = points.to_vec();
    pts.dedup_by(|a, b| a.distance_squared(*b) < 1e-12);
    if cyclic && pts.len() > 2 && pts[0].distance_squared(pts[pts.len() - 1]) < 1e-12 {
        pts.pop();
    }
    ensure!(
        pts.len() >= 2,
        "curve_hobby needs at least 2 distinct points"
    );
    if cyclic {
        ensure!(
            pts.len() >= 3,
            "a cyclic curve_hobby needs at least 3 points"
        );
    }
    // best-fit plane: the two largest principal directions
    let c = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
    let mut cov = [[0f64; 3]; 3];
    for p in &pts {
        let d = (*p - c).as_dvec3();
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j];
            }
        }
    }
    let cm = glam::DMat3::from_cols_array_2d(&cov);
    let mut e1 = glam::DVec3::new(1.0, 0.37, 0.11);
    for _ in 0..100 {
        let w = cm * e1;
        if w.length_squared() < 1e-300 {
            e1 = glam::DVec3::X;
            break;
        }
        e1 = w.normalize();
    }
    let def = cm - glam::DMat3::from_cols(e1 * e1.x, e1 * e1.y, e1 * e1.z) * e1.dot(cm * e1);
    let mut e2 = e1.any_orthonormal_vector();
    for _ in 0..100 {
        let w = def * e2;
        let w = w - e1 * w.dot(e1);
        if w.length_squared() < 1e-300 {
            break;
        }
        e2 = w.normalize();
    }
    let nn = e1.cross(e2).normalize();
    let cd = c.as_dvec3();
    let z: Vec<[f64; 2]> = pts
        .iter()
        .map(|p| {
            let d = p.as_dvec3() - cd;
            [d.dot(e1), d.dot(e2)]
        })
        .collect();
    let h: Vec<f64> = pts.iter().map(|p| (p.as_dvec3() - cd).dot(nn)).collect();
    let np = z.len();
    let segs = if cyclic { np } else { np - 1 };
    let nxt = |k: usize| (k + 1) % np;
    let d: Vec<f64> = (0..segs)
        .map(|k| ((z[nxt(k)][0] - z[k][0]).powi(2) + (z[nxt(k)][1] - z[k][1]).powi(2)).sqrt())
        .collect();
    let alpha: Vec<f64> = (0..segs)
        .map(|k| (z[nxt(k)][1] - z[k][1]).atan2(z[nxt(k)][0] - z[k][0]))
        .collect();
    let wrap = |a: f64| {
        let mut a = a;
        while a > std::f64::consts::PI {
            a -= std::f64::consts::TAU;
        }
        while a <= -std::f64::consts::PI {
            a += std::f64::consts::TAU;
        }
        a
    };
    // turning angle at each point (between the incoming and outgoing chords)
    let psi: Vec<f64> = (0..np)
        .map(|k| {
            if cyclic {
                wrap(alpha[k] - alpha[(k + segs - 1) % segs])
            } else if k == 0 || k == np - 1 {
                0.0
            } else {
                wrap(alpha[k] - alpha[k - 1])
            }
        })
        .collect();
    // unknowns θ_k: outgoing angle at point k relative to chord k (k < segs); φ_{k+1} = −ψ_{k+1} − θ_{k+1}
    let theta: Vec<f64> = if segs == 1 {
        vec![0.0]
    } else {
        let n = segs;
        let mut a = vec![vec![0.0; n]; n];
        let mut b = vec![0.0; n];
        if cyclic {
            for k in 0..n {
                let (km, kp) = ((k + n - 1) % n, (k + 1) % n);
                let (dm, dk) = (d[km], d[k]);
                a[k][km] += 1.0 / dm;
                a[k][k] += 2.0 * (1.0 / dm + 1.0 / dk);
                a[k][kp] += 1.0 / dk;
                b[k] = -2.0 * psi[k] / dm - psi[kp] / dk;
            }
        } else {
            // curl 1 at the start: θ_0 + θ_1 = −ψ_1
            a[0][0] = 1.0;
            a[0][1] = 1.0;
            b[0] = -psi[1];
            for k in 1..n {
                let (dm, dk) = (d[k - 1], d[k]);
                if k < n - 1 {
                    a[k][k - 1] = 1.0 / dm;
                    a[k][k] = 2.0 * (1.0 / dm + 1.0 / dk);
                    a[k][k + 1] = 1.0 / dk;
                    b[k] = -2.0 * psi[k] / dm - psi[k + 1] / dk;
                } else {
                    // last inner point, with curl 1 at the end (φ_n = θ_{n−1})
                    a[k][k - 1] = 2.0 / dm;
                    a[k][k] = 4.0 / dm + 2.0 / dk;
                    b[k] = -4.0 * psi[k] / dm;
                }
            }
        }
        match solve_dense(a, b) {
            Some(t) => t,
            None => {
                bail!("curve_hobby: the points do not give a solvable curve (repeated points?)")
            }
        }
    };
    let phi = |k: usize| -> f64 {
        // incoming angle at the end of segment k
        if !cyclic && k == segs - 1 {
            theta[k] // curl 1 at the end
        } else {
            -psi[nxt(k)] - theta[(k + 1) % segs]
        }
    };
    let to3 = |p: [f64; 2], hh: f64| -> [f32; 3] {
        let v = cd + e1 * p[0] + e2 * p[1] + nn * hh;
        [v.x as f32, v.y as f32, v.z as f32]
    };
    let mut left: Vec<Option<[f32; 3]>> = vec![None; np];
    let mut right: Vec<Option<[f32; 3]>> = vec![None; np];
    for k in 0..segs {
        let (th, ph) = (theta[k], phi(k));
        let (a0, a1) = (alpha[k] + th, alpha[k] - ph);
        let (p0, p1) = (z[k], z[nxt(k)]);
        let r0 = hobby_rho(th, ph) * d[k];
        let r1 = hobby_rho(ph, th) * d[k];
        let c0 = [p0[0] + r0 * a0.cos(), p0[1] + r0 * a0.sin()];
        let c1 = [p1[0] - r1 * a1.cos(), p1[1] - r1 * a1.sin()];
        let (h0, h1) = (h[k], h[nxt(k)]);
        right[k] = Some(to3(c0, h0 + (h1 - h0) / 3.0));
        left[nxt(k)] = Some(to3(c1, h0 + (h1 - h0) * 2.0 / 3.0));
    }
    Ok((0..np)
        .map(|k| {
            let co = to3(z[k], h[k]);
            let l = left[k].unwrap_or(co);
            let r = right[k].unwrap_or(co);
            CurvePtIn::Full {
                co,
                left: Some(l),
                right: Some(r),
                tilt: 0.0,
                radius: 1.0,
            }
        })
        .collect())
}

// ------------------------------------------------------------------ dual mesh and wireframe

/// The dual mesh: a vertex at the centre of each face, a face around each inner vertex (boundary vertices drop out).
pub fn dual_mesh(m: &Mesh) -> Mesh {
    let cent: Vec<Vec3> = polys_of(m)
        .iter()
        .map(|p| p.iter().copied().sum::<Vec3>() / p.len().max(1) as f32)
        .collect();
    // half-edge (from, to) → face
    let mut he: HashMap<(u32, u32), usize> = HashMap::new();
    for (fi, f) in m.faces.iter().enumerate() {
        let n = f.len as usize;
        for k in 0..n {
            let a = m.corner_vert[f.start as usize + k];
            let b = m.corner_vert[f.start as usize + (k + 1) % n];
            he.insert((a, b), fi);
        }
    }
    let mut polys = Vec::new();
    let mut done = vec![false; m.pos.len()];
    for f in &m.faces {
        let n = f.len as usize;
        for k in 0..n {
            let v = m.corner_vert[f.start as usize + k];
            if done[v as usize] {
                continue;
            }
            done[v as usize] = true;
            // walk around v: from the face holding (prev → v), cross the edge (v → next) to the face holding (next → v)
            let mut ring = Vec::new();
            let mut cur = (m.corner_vert[f.start as usize + (k + n - 1) % n], v);
            let mut closed = false;
            for _ in 0..64 {
                let Some(&fi) = he.get(&cur) else { break };
                ring.push(cent[fi]);
                let g = &m.faces[fi];
                let gn = g.len as usize;
                let pos_v = (0..gn).find(|&j| m.corner_vert[g.start as usize + j] == v);
                let Some(j) = pos_v else { break };
                let next = m.corner_vert[g.start as usize + (j + 1) % gn];
                cur = (next, v);
                if he.get(&cur)
                    == Some(&he[&(m.corner_vert[f.start as usize + (k + n - 1) % n], v)])
                {
                    closed = true;
                    break;
                }
            }
            if closed && ring.len() >= 3 {
                // the walk turns clockwise seen from outside: reverse for outward winding
                ring.reverse();
                polys.push(ring);
            }
        }
    }
    let mut out = mesh_from_polys(&polys, false);
    // keep the winding outward (compare with the original vertex normals' side)
    let mut agree = 0i64;
    for (fi, f) in out.faces.iter().enumerate() {
        let p: Vec<Vec3> = (0..f.len as usize)
            .map(|k| out.pos[out.corner_vert[f.start as usize + k] as usize])
            .collect();
        let nrm = crate::mesh::newell(&p);
        let c = p.iter().copied().sum::<Vec3>() / p.len() as f32;
        let mc = m.pos.iter().copied().sum::<Vec3>() / m.pos.len().max(1) as f32;
        agree += if nrm.dot(c - mc) >= 0.0 { 1 } else { -1 };
        let _ = fi;
    }
    if agree < 0 {
        for f in &out.faces {
            out.corner_vert[f.start as usize..(f.start + f.len) as usize].reverse();
        }
        out.recompute_normals(None);
    }
    out
}

/// A strut of `sides` sides and radius `r` along every edge, with a ball at every vertex when `joints` (a printable
/// lattice; Sverchok's wireframe idea).
pub fn wireframe(m: &Mesh, r: f32, sides: u32, joints: bool) -> Mesh {
    let sides = sides.clamp(3, 32) as usize;
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for f in &m.faces {
        let n = f.len as usize;
        for k in 0..n {
            let a = m.corner_vert[f.start as usize + k];
            let b = m.corner_vert[f.start as usize + (k + 1) % n];
            if seen.insert((a.min(b), a.max(b))) {
                edges.push((a.min(b), a.max(b)));
            }
        }
    }
    let mut polys: Vec<Vec<Vec3>> = Vec::new();
    for (a, b) in edges {
        let (pa, pb) = (m.pos[a as usize], m.pos[b as usize]);
        let axis = (pb - pa).normalize_or_zero();
        if axis == Vec3::ZERO {
            continue;
        }
        let u = axis.any_orthonormal_vector();
        let v = axis.cross(u);
        let ring = |c: Vec3| -> Vec<Vec3> {
            (0..sides)
                .map(|k| {
                    let t = std::f32::consts::TAU * k as f32 / sides as f32;
                    c + (u * t.cos() + v * t.sin()) * r
                })
                .collect()
        };
        let (r0, r1) = (ring(pa), ring(pb));
        for k in 0..sides {
            let kn = (k + 1) % sides;
            polys.push(vec![r0[k], r0[kn], r1[kn], r1[k]]);
        }
        let mut cap0 = r0.clone();
        cap0.reverse();
        polys.push(cap0);
        polys.push(r1);
    }
    let mut parts = vec![mesh_from_polys(&polys, false)];
    if joints {
        let ball = Mesh::from_meshdata(&crate::geom::make_sphere(r * 1.25, 8));
        let mut used = vec![false; m.pos.len()];
        for f in &m.faces {
            for k in 0..f.len as usize {
                used[m.corner_vert[f.start as usize + k] as usize] = true;
            }
        }
        for (i, p) in m.pos.iter().enumerate() {
            if used[i] {
                let mut bm = ball.clone();
                for q in &mut bm.pos {
                    *q += *p;
                }
                parts.push(bm);
            }
        }
    }
    let mut out = Mesh::default();
    for src in &parts {
        let voff = out.pos.len() as u32;
        out.pos.extend_from_slice(&src.pos);
        out.gen
            .extend_from_slice(if src.gen.len() == src.pos.len() {
                &src.gen
            } else {
                &src.pos
            });
        for f in &src.faces {
            let s = f.start as usize;
            let vs: Vec<u32> = (0..f.len as usize)
                .map(|k| src.corner_vert[s + k] + voff)
                .collect();
            let uv: Vec<Vec2> = (0..f.len as usize).map(|k| src.corner_uv[s + k]).collect();
            let nr: Vec<Vec3> = (0..f.len as usize).map(|k| src.corner_nrm[s + k]).collect();
            out.add_face(&vs, &uv, &nr, f.mat, f.smooth);
        }
    }
    out.recompute_normals(None);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catenary_has_the_asked_length_and_sags_below_the_chord() {
        let (a, b) = (Vec3::new(0.0, 0.0, 2.0), Vec3::new(4.0, 0.0, 3.0));
        let pts = catenary(a, b, 6.0, 400);
        let len: f32 = pts.windows(2).map(|w| w[0].distance(w[1])).sum();
        assert!((len - 6.0).abs() < 0.01, "{len}");
        assert!(
            pts[0].distance(a) < 1e-4 && pts[400].distance(b) < 1e-3,
            "{:?}",
            pts[400]
        );
        assert!(pts[200].z < 2.5, "{:?}", pts[200]);
        // the lowest point leans toward the lower end
        let low = pts
            .iter()
            .enumerate()
            .min_by(|x, y| x.1.z.total_cmp(&y.1.z))
            .unwrap()
            .0;
        assert!(low < 200);
    }

    #[test]
    fn hobby_through_a_square_makes_a_near_circle() {
        let pts = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
        ];
        let c = hobby(&pts, true).unwrap();
        let CurvePtIn::Full {
            co, right: Some(r), ..
        } = &c[0]
        else {
            panic!()
        };
        // handle at (1, 0) points along +Y with the circle's 0.5523 length
        assert!(
            (co[0] - 1.0).abs() < 1e-5 && r[0].abs() - 1.0 < 1e-4,
            "{co:?} {r:?}"
        );
        assert!(
            (r[1] - 0.5523).abs() < 2e-3 && (r[0] - 1.0).abs() < 1e-3,
            "{r:?}"
        );
        // open, collinear points: a straight line
        let s = hobby(&[Vec3::ZERO, Vec3::X, Vec3::X * 2.0], false).unwrap();
        let CurvePtIn::Full { right: Some(r), .. } = &s[1] else {
            panic!()
        };
        assert!(r[1].abs() < 1e-5 && r[2].abs() < 1e-5, "{r:?}");
    }

    #[test]
    fn fillet_rounds_a_right_angle_with_the_asked_radius() {
        let c = fillet(
            &[
                Vec3::ZERO,
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(2.0, 2.0, 0.0),
            ],
            0.5,
            false,
        )
        .unwrap();
        assert_eq!(c.len(), 4);
        let CurvePtIn::Full {
            co, right: Some(r), ..
        } = &c[1]
        else {
            panic!()
        };
        assert!(
            (co[0] - 1.5).abs() < 1e-5 && (r[0] - (1.5 + 0.2761)).abs() < 1e-3,
            "{co:?} {r:?}"
        );
    }

    #[test]
    fn convex_clip_and_fracture_keep_the_volume() {
        let cube = Mesh::from_meshdata(&crate::geom::make_box([1.0, 1.0, 1.0]));
        let rng = |s: u32, i: u32| -> f32 {
            ((s.wrapping_mul(747796405)
                .wrapping_add(i.wrapping_mul(2891336453))
                >> 8) as f32
                / 16777216.0)
                .fract()
        };
        let pieces = voronoi_fracture(&cube, 5, 3, 0.0, 0.0, 1, rng).unwrap();
        assert!(pieces.len() >= 3, "{}", pieces.len());
        let volume = |m: &Mesh| -> f32 {
            (0..m.faces.len())
                .flat_map(|f| m.triangulate_face(f))
                .map(|t| {
                    let [a, b, c] = t.map(|k| m.pos[m.corner_vert[k as usize] as usize]);
                    a.dot(b.cross(c)) / 6.0
                })
                .sum()
        };
        let vol: f32 = pieces.iter().map(volume).sum();
        assert!((vol - 1.0).abs() < 0.02, "{vol}");
        assert!(pieces.iter().any(|p| p.faces.iter().any(|f| f.mat == 1)));
    }

    #[test]
    fn dual_of_a_cube_is_an_octahedron_and_lloyd_spreads_points() {
        let cube = Mesh::from_meshdata(&crate::geom::make_box([1.0, 1.0, 1.0]));
        let mut c = cube.clone();
        crate::modifiers::merge_by_distance(&mut c, 1e-5, None);
        let d = dual_mesh(&c);
        assert_eq!(d.pos.len(), 6);
        assert_eq!(d.faces.len(), 8);
        let w = wireframe(&c, 0.02, 4, true);
        assert!(w.faces.len() > 12 * 4);
        // Lloyd on a line of samples: two points crowded at one end move to the quarter marks
        let samples: Vec<(Vec3, Vec3)> = (0..1000)
            .map(|i| (Vec3::new(i as f32 / 999.0, 0.0, 0.0), Vec3::Z))
            .collect();
        let (p, _) = lloyd_relax(
            &[Vec3::new(0.01, 0.0, 0.0), Vec3::new(0.02, 0.0, 0.0)],
            &samples,
            30,
        );
        assert!(
            (p[0].x - 0.25).abs() < 0.01 && (p[1].x - 0.75).abs() < 0.01,
            "{p:?}"
        );
    }
}
