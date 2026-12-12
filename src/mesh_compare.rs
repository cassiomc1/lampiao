//! `lampiao compare <a> <b>` on meshes: how close two shapes are, as numbers, without rendering.
//!
//! The metrics follow Code-Any-Shape's CAS-Bench (`code_any_shape/metrics.py`, Apache-2.0), so a score here reads
//! like one there:
//! - both meshes are normalized the same way, with no alignment: centered on the midpoint of their bounding box and
//!   scaled so that the longest side is 1 (`--absolute` keeps the scene units instead);
//! - Chamfer distance: the mean of the two directional mean distances, from `samples` area-weighted surface samples
//!   of one mesh to the surface of the other. CAS-Bench approximates the point-to-surface distance with 32× denser
//!   samples of the other mesh; here it is exact (closest point on a triangle, through a BVH), so values can be a
//!   little lower than CAS-Bench's;
//! - precision / recall / F-score at the distance `tau` (0.02): the share of `a`'s samples within `tau` of `b`, the
//!   share of `b`'s within `tau` of `a`, and their harmonic mean; `b` is the reference;
//! - Hausdorff: the largest of those sample distances;
//! - volumetric IoU of the solid occupancies at the cell centers of a shared `res`³ grid (64): the surface is
//!   voxelized and every cell not reachable from outside is filled, like `trimesh`'s `voxelized().fill()`;
//! - `success`: Chamfer (rounded to 6 decimals) below 0.02, CAS-Bench's main metric (`null` with `--absolute`).
//!
//! - `--align` first fits `a` onto `b` (`align.rs`: rotation, offset and, when normalized, uniform scale; ICP from
//!   24 cube turns and the principal axes), so a turned or rescaled copy scores as the same shape; the fitted motion is reported in the
//!   inputs' units;
//! - `normal_consistency`: the mean |cos| between each sample's face normal and the normal of the nearest face of
//!   the other mesh, both ways (1 = the surfaces face the same way everywhere);
//! - `edge_bend_a` / `edge_bend_b`: each mesh's mean (1 − cos) across shared edges (PyTorch3D's
//!   `mesh_normal_consistency`), a smoothness figure: lower is smoother.
//!
//! Inputs: `.glb`/`.gltf`/USD, `.obj`/`.ply`/`.stl`/`.fbx` (each with its importer's up axis), a GeoFunc program
//! (`.py`, built through `geofunc.rs`), and anything that opens as a scene (`scene.json`, `.ifc`, `.step`, `.blend`:
//! every object at the first frame).

use crate::geom::MeshData;
use anyhow::{bail, ensure, Context, Result};
use glam::{DVec3, Vec3};
use serde_json::{json, Value};

pub const SAMPLES: usize = 8192;
pub const TAU: f64 = 0.02;
pub const SUCCESS: f64 = 0.02;
pub const IOU_RES: usize = 64;

/// A triangle soup in world units (Z up).
#[derive(Clone, Debug, Default)]
pub struct Tris {
    pub pos: Vec<DVec3>,
    pub tri: Vec<[u32; 3]>,
}

impl Tris {
    pub fn push_meshdata(&mut self, md: &MeshData) {
        let base = self.pos.len() as u32;
        self.pos.extend(md.v.iter().map(|v| Vec3::from(v.pos).as_dvec3()));
        self.tri.extend(md.i.chunks_exact(3).map(|t| [base + t[0], base + t[1], base + t[2]]));
    }

    pub fn bounds(&self) -> (DVec3, DVec3) {
        let mut lo = DVec3::splat(f64::MAX);
        let mut hi = DVec3::splat(f64::MIN);
        for t in &self.tri {
            for &k in t {
                lo = lo.min(self.pos[k as usize]);
                hi = hi.max(self.pos[k as usize]);
            }
        }
        (lo, hi)
    }

    /// Unit normal of triangle `t` (zero for a degenerate one).
    pub fn normal(&self, t: usize) -> DVec3 {
        let [a, b, c] = self.corners(t);
        (b - a).cross(c - a).normalize_or_zero()
    }

    pub fn corners(&self, t: usize) -> [DVec3; 3] {
        let [a, b, c] = self.tri[t];
        [self.pos[a as usize], self.pos[b as usize], self.pos[c as usize]]
    }

    fn area(&self) -> f64 {
        (0..self.tri.len()).map(|t| tri_area(self.corners(t))).sum()
    }

    /// The same mesh centered on its box midpoint and scaled to a unit longest side.
    pub fn normalized(&self) -> Tris {
        let (c, s) = norm_of(self);
        Tris { pos: self.pos.iter().map(|p| (*p - c) * s).collect(), tri: self.tri.clone() }
    }
}

fn tri_area([a, b, c]: [DVec3; 3]) -> f64 {
    (b - a).cross(c - a).length() * 0.5
}

/// splitmix64: a small deterministic generator (the same samples on every machine).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `n` area-weighted uniform samples of the surface.
pub fn sample_surface(m: &Tris, n: usize, seed: u64) -> Vec<DVec3> {
    sample_surface_tri(m, n, seed)
        .into_iter()
        .map(|(p, _)| p)
        .collect()
}

/// Like `sample_surface`, with the triangle each sample lies on.
pub fn sample_surface_tri(m: &Tris, n: usize, seed: u64) -> Vec<(DVec3, usize)> {
    let mut cdf = Vec::with_capacity(m.tri.len());
    let mut acc = 0.0;
    for t in 0..m.tri.len() {
        acc += tri_area(m.corners(t));
        cdf.push(acc);
    }
    if acc <= 0.0 {
        // no area (lines, points): the vertices themselves
        return (0..n)
            .filter_map(|k| {
                m.tri
                    .get(k % m.tri.len().max(1))
                    .map(|t| (m.pos[t[0] as usize], k % m.tri.len()))
            })
            .collect();
    }
    let mut rng = Rng(seed);
    (0..n)
        .map(|_| {
            let x = rng.f() * acc;
            let t = cdf.partition_point(|&c| c < x).min(cdf.len() - 1);
            let [a, b, c] = m.corners(t);
            let (mut u, mut v) = (rng.f(), rng.f());
            if u + v > 1.0 {
                u = 1.0 - u;
                v = 1.0 - v;
            }
            (a + (b - a) * u + (c - a) * v, t)
        })
        .collect()
}

// ------------------------------------------------------------------ closest point on the surface

/// Closest point of triangle `abc` to `p` (Ericson, Real-Time Collision Detection 5.1.5).
fn closest_on_tri(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = va + vb + vc;
    if denom.abs() < 1e-300 {
        // degenerate triangle: the closest of its three edges
        let seg = |x: DVec3, y: DVec3| {
            let d = y - x;
            let l = d.length_squared();
            if l < 1e-300 { x } else { x + d * ((p - x).dot(d) / l).clamp(0.0, 1.0) }
        };
        return [seg(a, b), seg(b, c), seg(c, a)].into_iter().min_by(|x, y| x.distance_squared(p).total_cmp(&y.distance_squared(p))).unwrap();
    }
    let (v, w) = (vb / denom, vc / denom);
    a + ab * v + ac * w
}

struct Node {
    lo: DVec3,
    hi: DVec3,
    /// leaf (`count > 0`): triangles `order[first..first + count]`; inner: children `left` and `first`
    left: u32,
    first: u32,
    count: u32,
}

/// Bounding volume hierarchy over triangles, for nearest-surface queries.
pub struct SurfaceBvh<'a> {
    m: &'a Tris,
    nodes: Vec<Node>,
    order: Vec<u32>,
}

impl<'a> SurfaceBvh<'a> {
    pub fn new(m: &'a Tris) -> Self {
        let mut order: Vec<u32> = (0..m.tri.len() as u32).collect();
        let cent: Vec<DVec3> = (0..m.tri.len()).map(|t| { let [a, b, c] = m.corners(t); (a + b + c) / 3.0 }).collect();
        let mut nodes = Vec::with_capacity(2 * m.tri.len().max(1));
        Self::build(m, &cent, &mut order, 0, m.tri.len(), &mut nodes);
        SurfaceBvh { m, nodes, order }
    }

    fn build(m: &Tris, cent: &[DVec3], order: &mut [u32], first: usize, count: usize, nodes: &mut Vec<Node>) -> usize {
        let mut lo = DVec3::splat(f64::MAX);
        let mut hi = DVec3::splat(f64::MIN);
        for &t in &order[first..first + count] {
            for p in m.corners(t as usize) {
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        let id = nodes.len();
        nodes.push(Node { lo, hi, left: 0, first: first as u32, count: count as u32 });
        if count <= 4 {
            return id;
        }
        let (mut clo, mut chi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
        for &t in &order[first..first + count] {
            clo = clo.min(cent[t as usize]);
            chi = chi.max(cent[t as usize]);
        }
        let ext = chi - clo;
        let axis = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
        let half = count / 2;
        order[first..first + count].select_nth_unstable_by(half, |a, b| cent[*a as usize][axis].total_cmp(&cent[*b as usize][axis]));
        let l = Self::build(m, cent, order, first, half, nodes);
        let r = Self::build(m, cent, order, first + half, count - half, nodes);
        nodes[id].left = l as u32;
        nodes[id].first = r as u32; // inner node: `left` and `first` are the two children
        nodes[id].count = 0;
        id
    }

    /// Distance from `p` to the closest point of the surface.
    #[cfg(test)]
    pub fn distance(&self, p: DVec3) -> f64 {
        self.closest(p).map_or(f64::INFINITY, |(_, _, d)| d)
    }

    /// The closest point of the surface to `p`: (point, triangle, distance).
    pub fn closest(&self, p: DVec3) -> Option<(DVec3, usize, f64)> {
        if self.nodes.is_empty() || self.m.tri.is_empty() {
            return None;
        }
        let box_d2 = |n: &Node| {
            let q = p.clamp(n.lo, n.hi);
            q.distance_squared(p)
        };
        let mut best = f64::INFINITY;
        let mut hit = (p, 0usize);
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let n = &self.nodes[i];
            if box_d2(n) >= best {
                continue;
            }
            if n.count > 0 {
                for &t in &self.order[n.first as usize..(n.first + n.count) as usize] {
                    let [a, b, c] = self.m.corners(t as usize);
                    let q = closest_on_tri(p, a, b, c);
                    let d2 = q.distance_squared(p);
                    if d2 < best {
                        best = d2;
                        hit = (q, t as usize);
                    }
                }
            } else {
                let (l, r) = (n.left as usize, n.first as usize);
                let (dl, dr) = (box_d2(&self.nodes[l]), box_d2(&self.nodes[r]));
                // nearer child last, so it is visited first
                if dl < dr {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
        Some((hit.0, hit.1, best.sqrt()))
    }
}

// ------------------------------------------------------------------ occupancy

/// A cubic grid of `res`³ cells starting at `lo`, each `h` wide.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub lo: DVec3,
    pub h: f64,
    pub res: usize,
}

/// Solid occupancy at the cell centers: the cells the surface passes through, plus every cell that cannot be
/// reached from outside the grid without crossing them.
pub fn occupancy(m: &Tris, g: Grid) -> Vec<bool> {
    let n = g.res;
    let p = n + 2; // one padding cell on each side, so "outside" is connected
    let idx = |x: usize, y: usize, z: usize| (z * p + y) * p + x;
    let mut surf = vec![false; p * p * p];
    let cell = |q: DVec3| -> [usize; 3] {
        let f = (q - g.lo) / g.h;
        [0, 1, 2].map(|k| (f[k].floor() as i64).clamp(0, n as i64 - 1) as usize + 1)
    };
    for t in 0..m.tri.len() {
        let [a, b, c] = m.corners(t);
        let e = (b - a).length().max((c - b).length()).max((a - c).length());
        let k = ((e / (g.h * 0.5)).ceil() as usize).clamp(1, 4 * n);
        for i in 0..=k {
            for j in 0..=(k - i) {
                let (u, v) = (i as f64 / k as f64, j as f64 / k as f64);
                let [x, y, z] = cell(a + (b - a) * u + (c - a) * v);
                surf[idx(x, y, z)] = true;
            }
        }
    }
    // flood fill of the outside through free cells
    let mut out = vec![false; p * p * p];
    let mut stack = vec![(0usize, 0usize, 0usize)];
    out[0] = true;
    while let Some((x, y, z)) = stack.pop() {
        let mut visit = |x: usize, y: usize, z: usize| {
            let i = idx(x, y, z);
            if !out[i] && !surf[i] {
                out[i] = true;
                stack.push((x, y, z));
            }
        };
        if x > 0 { visit(x - 1, y, z); }
        if x + 1 < p { visit(x + 1, y, z); }
        if y > 0 { visit(x, y - 1, z); }
        if y + 1 < p { visit(x, y + 1, z); }
        if z > 0 { visit(x, y, z - 1); }
        if z + 1 < p { visit(x, y, z + 1); }
    }
    let mut occ = Vec::with_capacity(n * n * n);
    for z in 1..=n {
        for y in 1..=n {
            for x in 1..=n {
                occ.push(!out[idx(x, y, z)]);
            }
        }
    }
    occ
}

pub fn iou(a: &Tris, b: &Tris, g: Grid) -> f64 {
    let (oa, ob) = (occupancy(a, g), occupancy(b, g));
    let inter = oa.iter().zip(&ob).filter(|(x, y)| **x && **y).count();
    let union = oa.iter().zip(&ob).filter(|(x, y)| **x || **y).count();
    if union == 0 { 0.0 } else { inter as f64 / union as f64 }
}

// ------------------------------------------------------------------ the comparison

#[derive(Clone, Copy, Debug)]
pub struct Opts {
    pub samples: usize,
    pub tau: f64,
    /// 0 = no IoU
    pub res: usize,
    pub absolute: bool,
    pub seed: u64,
    /// fit `a` onto `b` first (rotation, offset and, when normalized, uniform scale)
    pub align: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            samples: SAMPLES,
            tau: TAU,
            res: IOU_RES,
            absolute: false,
            seed: 0,
            align: false,
        }
    }
}

/// Centre and scale factor of `Tris::normalized`.
fn norm_of(m: &Tris) -> (DVec3, f64) {
    let (lo, hi) = m.bounds();
    let s = (hi - lo).max_element();
    ((lo + hi) * 0.5, if s > 1e-9 { 1.0 / s } else { 1.0 })
}

/// Mean of (1 − cos) between the normals of faces that share an edge (PyTorch3D's `mesh_normal_consistency`):
/// 0 for a flat sheet, larger for a more faceted or crumpled surface; `None` without shared edges. Coincident
/// vertices are welded first, so split normals and UV seams do not hide an edge.
pub fn edge_bend(m: &Tris) -> Option<f64> {
    use std::collections::HashMap;
    let (lo, hi) = m.bounds();
    let q = ((hi - lo).max_element() * 1e-7).max(1e-12);
    let mut ids: HashMap<[i64; 3], u32> = HashMap::new();
    let weld: Vec<u32> = m
        .pos
        .iter()
        .map(|p| {
            let k = [
                (p.x / q).round() as i64,
                (p.y / q).round() as i64,
                (p.z / q).round() as i64,
            ];
            let n = ids.len() as u32;
            *ids.entry(k).or_insert(n)
        })
        .collect();
    let mut edges: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (t, tri) in m.tri.iter().enumerate() {
        let w = tri.map(|k| weld[k as usize]);
        if w[0] == w[1] || w[1] == w[2] || w[0] == w[2] {
            continue;
        }
        for (x, y) in [(w[0], w[1]), (w[1], w[2]), (w[2], w[0])] {
            edges.entry((x.min(y), x.max(y))).or_default().push(t);
        }
    }
    let (mut sum, mut n) = (0.0, 0usize);
    for faces in edges.values() {
        for i in 0..faces.len() {
            for j in i + 1..faces.len() {
                let (a, b) = (m.normal(faces[i]), m.normal(faces[j]));
                if a == DVec3::ZERO || b == DVec3::ZERO {
                    continue;
                }
                sum += 1.0 - a.dot(b);
                n += 1;
            }
        }
    }
    (n > 0).then(|| sum / n as f64)
}

fn round(x: f64, d: i32) -> f64 {
    let k = 10f64.powi(d);
    (x * k).round() / k
}

/// Compares `a` (the candidate) with `b` (the reference).
pub fn compare(a: &Tris, b: &Tris, o: Opts) -> Result<Value> {
    ensure!(!a.tri.is_empty(), "compare: the first mesh has no triangles");
    ensure!(!b.tri.is_empty(), "compare: the second mesh has no triangles");
    ensure!(o.samples > 0, "compare: --samples must be at least 1");
    let (sa, sb) = (a.bounds(), b.bounds());
    let (mut na, nb) = if o.absolute {
        (a.clone(), b.clone())
    } else {
        (a.normalized(), b.normalized())
    };
    let mut aligned = Value::Null;
    if o.align {
        let sim = crate::align::fit(&na, &nb, !o.absolute, o.seed);
        na.pos.iter_mut().for_each(|p| *p = sim.apply(*p));
        // the same motion in the inputs' own units: x_b = s' R x_a + t'
        let (ca, sa_) = if o.absolute {
            (DVec3::ZERO, 1.0)
        } else {
            norm_of(a)
        };
        let (cb, sb_) = if o.absolute {
            (DVec3::ZERO, 1.0)
        } else {
            norm_of(b)
        };
        let scale = sim.s * sa_ / sb_;
        let t = (sim.t - sim.r * ca * (sim.s * sa_)) / sb_ + cb;
        let (deg, axis) = sim.angle_axis();
        let r = sim.r.to_cols_array_2d();
        aligned = json!({
            "rotation_deg": round(deg, 3),
            "axis": [round(axis.x, 4), round(axis.y, 4), round(axis.z, 4)],
            "scale": round(scale, 6),
            "translation": [round(t.x, 6), round(t.y, 6), round(t.z, 6)],
            // column-major 4x4 (glTF / glam order), from a's units to b's
            "matrix": [r[0][0] * scale, r[0][1] * scale, r[0][2] * scale, 0.0, r[1][0] * scale, r[1][1] * scale, r[1][2] * scale, 0.0,
                       r[2][0] * scale, r[2][1] * scale, r[2][2] * scale, 0.0, t.x, t.y, t.z, 1.0],
        });
    }
    let (bva, bvb) = (SurfaceBvh::new(&na), SurfaceBvh::new(&nb));
    let sa_t = sample_surface_tri(&na, o.samples, o.seed.wrapping_mul(4));
    let sb_t = sample_surface_tri(&nb, o.samples, o.seed.wrapping_mul(4) + 1);
    let pa: Vec<DVec3> = sa_t.iter().map(|x| x.0).collect();
    let pb: Vec<DVec3> = sb_t.iter().map(|x| x.0).collect();
    // nearest surface point both ways, with the normals there (normal consistency: |cos| of the two faces' normals)
    let near_ab: Vec<Option<(DVec3, usize, f64)>> = pa.iter().map(|p| bvb.closest(*p)).collect();
    let near_ba: Vec<Option<(DVec3, usize, f64)>> = pb.iter().map(|p| bva.closest(*p)).collect();
    let d_ab: Vec<f64> = near_ab
        .iter()
        .map(|x| x.map_or(f64::INFINITY, |h| h.2))
        .collect();
    let d_ba: Vec<f64> = near_ba
        .iter()
        .map(|x| x.map_or(f64::INFINITY, |h| h.2))
        .collect();
    let cos_ab = sa_t
        .iter()
        .zip(&near_ab)
        .filter_map(|((_, ta), h)| h.map(|(_, tb, _)| na.normal(*ta).dot(nb.normal(tb)).abs()));
    let cos_ba = sb_t
        .iter()
        .zip(&near_ba)
        .filter_map(|((_, tb), h)| h.map(|(_, ta, _)| nb.normal(*tb).dot(na.normal(ta)).abs()));
    let cos: Vec<f64> = cos_ab.chain(cos_ba).collect();
    let normal_consistency = cos.iter().sum::<f64>() / cos.len().max(1) as f64;
    let mean = |d: &[f64]| d.iter().sum::<f64>() / d.len().max(1) as f64;
    let within = |d: &[f64]| d.iter().filter(|x| **x < o.tau).count() as f64 / d.len().max(1) as f64;
    let (m_ab, m_ba) = (mean(&d_ab), mean(&d_ba));
    let chamfer = round((m_ab + m_ba) / 2.0, 6);
    let (prec, rec) = (within(&d_ab), within(&d_ba));
    let fscore = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
    let hausdorff = d_ab.iter().chain(&d_ba).fold(0.0f64, |m, x| m.max(*x));
    let iou_v = if o.res > 0 {
        let grid = if o.absolute || o.align {
            // Fit the grid to the surfaces being scored. A pre-fit offset can otherwise
            // collapse both meshes to a single voxel, and a rotation can exceed the unit box.
            let (a_lo, a_hi) = if o.align { na.bounds() } else { sa };
            let (b_lo, b_hi) = if o.absolute { sb } else { nb.bounds() };
            let (lo, hi) = (a_lo.min(b_lo), a_hi.max(b_hi));
            let side = (hi - lo).max_element().max(1e-9);
            Grid { lo: (lo + hi) * 0.5 - DVec3::splat(side * 0.5), h: side / o.res as f64, res: o.res }
        } else {
            Grid { lo: DVec3::splat(-0.5), h: 1.0 / o.res as f64, res: o.res }
        };
        Some(round(iou(&na, &nb, grid), 6))
    } else {
        None
    };
    let size = |(lo, hi): (DVec3, DVec3)| { let d = hi - lo; [d.x, d.y, d.z] };
    Ok(json!({
        "kind": "mesh",
        "mode": if o.absolute { "absolute" } else { "normalized" },
        "tris_a": a.tri.len(),
        "tris_b": b.tri.len(),
        "size_a": size(sa),
        "size_b": size(sb),
        "area_a": round(a.area(), 6),
        "area_b": round(b.area(), 6),
        "samples": o.samples,
        "tau": o.tau,
        "chamfer": chamfer,
        "mean_a_to_b": round(m_ab, 6),
        "mean_b_to_a": round(m_ba, 6),
        "hausdorff": round(hausdorff, 6),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "fscore": round(fscore, 5),
        "iou": iou_v,
        "iou_res": o.res,
        "normal_consistency": round(normal_consistency, 5),
        "edge_bend_a": edge_bend(a).map(|x| round(x, 6)),
        "edge_bend_b": edge_bend(b).map(|x| round(x, 6)),
        "aligned": aligned,
        // CAS-Bench's threshold is in normalized units; in scene units it would mean nothing
        "success": if o.absolute { Value::Null } else { Value::Bool(chamfer < SUCCESS) },
    }))
}

// ------------------------------------------------------------------ loading

fn ext(path: &str) -> String {
    std::path::Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase()
}

/// Whether `compare` treats the file as an image (else as a mesh).
pub fn is_image(path: &str) -> bool {
    matches!(ext(path).as_str(), "png" | "jpg" | "jpeg" | "hdr")
}

fn push_mesh(out: &mut Tris, m: &crate::mesh::Mesh) {
    let base = out.pos.len() as u32;
    out.pos.extend(m.pos.iter().map(|p| p.as_dvec3()));
    for f in 0..m.faces.len() {
        for t in m.triangulate_face(f) {
            out.tri.push(t.map(|c| base + m.corner_vert[c as usize]));
        }
    }
}

/// Every triangle of a mesh file, GeoFunc program or scene, in world units with Z up.
pub fn load(path: &str) -> Result<Tris> {
    use crate::import::{Fmt, Up};
    let mut out = Tris::default();
    match ext(path).as_str() {
        "glb" | "gltf" | "usd" | "usda" | "usdc" | "usdz" => {
            let g = crate::geom::load_glb(path)?;
            for (md, _) in &g.prims {
                out.push_meshdata(md);
            }
        }
        "obj" | "fbx" => {
            let f = if ext(path) == "obj" { Fmt::Obj } else { Fmt::Fbx };
            push_mesh(&mut out, &crate::import::load(path, f, Up::Y)?.mesh);
        }
        "ply" => push_mesh(&mut out, &crate::import::load(path, Fmt::Ply, Up::Z)?.mesh),
        "stl" => push_mesh(&mut out, &crate::import::load(path, Fmt::Stl, Up::Z)?.mesh),
        "py" => {
            let glb = crate::geofunc::build(std::path::Path::new(path), &serde_json::Map::new())?;
            for (md, _) in &crate::geom::load_glb(&glb.to_string_lossy())?.prims {
                out.push_meshdata(md);
            }
        }
        _ => {
            // a scene (or anything that opens as one: .ifc, .step, .blend)
            let ctx = crate::inspect::eval_scene(path, None, None).with_context(|| format!("compare: opening {path}"))?;
            for o in &ctx.exp.objs {
                for xf in &o.xf {
                    for (md, _) in &o.parts {
                        out.push_meshdata(&md.transformed(xf));
                    }
                }
            }
        }
    }
    if out.tri.is_empty() {
        bail!("compare: {path} has no triangles");
    }
    Ok(out)
}

/// `lampiao compare <a> <b> [--samples N] [--tau X] [--res N] [--absolute] [--seed N]` for meshes.
pub fn run_cli(args: &[String], a: &str, b: &str) -> Result<()> {
    let get = |k: &str| super::arg(args, k);
    let mut o = Opts::default();
    if let Some(s) = get("--samples") {
        o.samples = s.parse().with_context(|| format!("--samples {s}: expected an integer"))?;
    }
    if let Some(s) = get("--tau") {
        o.tau = s.parse().with_context(|| format!("--tau {s}: expected a number"))?;
        ensure!(o.tau.is_finite() && o.tau > 0.0, "--tau must be finite and positive");
    }
    if let Some(s) = get("--res") {
        o.res = s.parse().with_context(|| format!("--res {s}: expected an integer (0 = no IoU)"))?;
        ensure!(o.res <= 512, "--res is at most 512");
    }
    if let Some(s) = get("--seed") {
        o.seed = s.parse().with_context(|| format!("--seed {s}: expected an integer"))?;
    }
    o.absolute = args.iter().any(|x| x == "--absolute");
    o.align = args.iter().any(|x| x == "--align");
    ensure!(
        super::arg(args, "--diff").is_none(),
        "compare: --diff is for images; meshes report numbers only"
    );
    let (ma, mb) = (load(a)?, load(b)?);
    let mut report = compare(&ma, &mb, o)?;
    report["a"] = json!(a);
    report["b"] = json!(b);
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom;

    fn tris(md: &MeshData) -> Tris {
        let mut t = Tris::default();
        t.push_meshdata(md);
        t
    }

    #[test]
    fn align_makes_a_turned_copy_score_as_the_same_shape() {
        let mut a = Tris::default();
        a.push_meshdata(&geom::make_box([1.0, 0.3, 0.2]));
        a.push_meshdata(
            &geom::make_box([0.3, 0.6, 0.2])
                .transformed(&glam::Mat4::from_translation(Vec3::new(0.35, 0.45, 0.0))),
        );
        let m = glam::Mat4::from_scale_rotation_translation(
            Vec3::splat(2.5),
            glam::Quat::from_euler(glam::EulerRot::XYZ, 0.3, 0.9, -2.0),
            Vec3::new(4.0, 1.0, 0.0),
        );
        let b = Tris {
            pos: a
                .pos
                .iter()
                .map(|p| m.transform_point3(p.as_vec3()).as_dvec3())
                .collect(),
            tri: a.tri.clone(),
        };
        let plain = compare(
            &a,
            &b,
            Opts {
                samples: 2000,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(plain["chamfer"].as_f64().unwrap() > 0.03, "{plain}");
        let r = compare(
            &a,
            &b,
            Opts {
                samples: 2000,
                align: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(r["chamfer"].as_f64().unwrap() < 1e-3, "{r}");
        assert!(r["normal_consistency"].as_f64().unwrap() > 0.99, "{r}");
        assert!(
            (r["aligned"]["scale"].as_f64().unwrap() - 2.5).abs() < 1e-2,
            "{}",
            r["aligned"]
        );
        // the reported matrix maps a's vertices onto b's
        let mx: Vec<f64> = r["aligned"]["matrix"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let mm = glam::DMat4::from_cols_slice(&mx);
        assert!(
            (mm.transform_point3(a.pos[0]) - b.pos[0]).length() < 0.02,
            "{mm:?}"
        );
        // flat box faces: no bend inside the faces, only at the 90° edges
        assert!(r["edge_bend_a"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn aligned_iou_is_independent_of_the_initial_offset() {
        let a = tris(&geom::make_box([1.0, 1.0, 0.5]));
        let b = tris(&geom::make_box([1.0, 0.7, 0.5]));
        let mut moved = a.clone();
        for p in &mut moved.pos {
            p.x += 1000.0;
        }
        let opts = Opts { absolute: true, align: true, res: 32, samples: 500, ..Default::default() };
        let score = |m| compare(m, &b, opts).unwrap()["iou"].as_f64().unwrap();
        let expected = score(&a);
        assert!(expected < 0.9);
        assert!((score(&moved) - expected).abs() < 0.01);
    }

    #[test]
    fn alignment_keeps_an_identical_symmetric_mesh_in_place() {
        let a = tris(&geom::make_box([1.0, 1.0, 0.5]));
        let r = compare(&a, &a, Opts { align: true, res: 32, ..Default::default() }).unwrap();
        assert_eq!(r["aligned"]["rotation_deg"], 0.0);
        assert_eq!(r["iou"], 1.0);
        assert_eq!(r["hausdorff"], 0.0);
    }

    #[test]
    fn identical_meshes_score_perfectly() {
        let a = tris(&geom::make_box([1.0, 0.6, 0.4]));
        let r = compare(&a, &a, Opts { samples: 2000, ..Default::default() }).unwrap();
        assert_eq!(r["chamfer"], 0.0);
        assert_eq!(r["fscore"], 1.0);
        assert_eq!(r["iou"], 1.0);
        assert_eq!(r["success"], true);
    }

    #[test]
    fn normalization_ignores_scale_and_position_but_absolute_does_not() {
        let a = tris(&geom::make_sphere(0.5, 24));
        let b = tris(&geom::make_sphere(2.0, 24).transformed(&glam::Mat4::from_translation(Vec3::new(5.0, 0.0, 1.0))));
        let r = compare(&a, &b, Opts { samples: 2000, ..Default::default() }).unwrap();
        assert!(r["chamfer"].as_f64().unwrap() < 1e-6, "{r}");
        assert!(r["iou"].as_f64().unwrap() > 0.999, "{r}");
        let r = compare(&a, &b, Opts { samples: 2000, absolute: true, res: 32, ..Default::default() }).unwrap();
        assert!(r["chamfer"].as_f64().unwrap() > 1.0, "{r}");
        assert_eq!(r["iou"], 0.0);
        assert!(r["success"].is_null());
    }

    #[test]
    fn a_thinner_box_is_measured_as_expected() {
        // unit cube against a box 0.9 deep: normalized both have longest side 1, the faces at ±y move by 0.05
        let a = tris(&geom::make_box([1.0, 1.0, 1.0]));
        let b = tris(&geom::make_box([1.0, 0.9, 1.0]));
        let r = compare(&a, &b, Opts { samples: 20000, ..Default::default() }).unwrap();
        let ch = r["chamfer"].as_f64().unwrap();
        assert!(ch > 0.01 && ch < 0.03, "{r}");
        assert!((r["hausdorff"].as_f64().unwrap() - 0.05).abs() < 1e-3, "{r}");
        // solid IoU = 0.9 (up to the 64³ cell size)
        assert!((r["iou"].as_f64().unwrap() - 0.9).abs() < 0.04, "{r}");
    }

    #[test]
    fn closest_point_matches_brute_force() {
        let m = tris(&geom::make_sphere(1.0, 16));
        let bvh = SurfaceBvh::new(&m);
        let mut rng = Rng(7);
        for _ in 0..200 {
            let p = DVec3::new(rng.f() * 4.0 - 2.0, rng.f() * 4.0 - 2.0, rng.f() * 4.0 - 2.0);
            let brute = (0..m.tri.len())
                .map(|t| { let [a, b, c] = m.corners(t); closest_on_tri(p, a, b, c).distance(p) })
                .fold(f64::INFINITY, f64::min);
            assert!((bvh.distance(p) - brute).abs() < 1e-12);
        }
    }

    #[test]
    fn open_surface_occupies_only_its_cells() {
        let a = tris(&geom::make_plane([1.0, 1.0]));
        let occ = occupancy(&a.normalized(), Grid { lo: DVec3::splat(-0.5), h: 1.0 / 16.0, res: 16 });
        let n = occ.iter().filter(|x| **x).count();
        // one layer of 16×16 cells (the plane sits on a cell boundary: one layer, clamped)
        assert!(n >= 256 && n <= 512, "{n}");
    }

    #[test]
    fn mesh_or_image_is_decided_by_extension() {
        assert!(is_image("x.PNG") && is_image("a/b.jpeg") && is_image("sky.hdr"));
        assert!(!is_image("x.glb") && !is_image("scene.json") && !is_image("part.py"));
    }
}
