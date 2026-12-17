//! Advanced mesh operations:
//! - `decimate`: edge collapse by quadric error metric (Garland-Heckbert QEM)
//! - `boolean`: exact CSG via a BSP tree in f64 (`union`, `difference`, `intersect`)
//! - `screw`, `remesh` (Surface Nets SDF), `shrinkwrap`, `lattice` (FFD), `curve_deform`, `skin`

use crate::mesh::{Face, Mesh};
use crate::pathcurve::PathCurve;
use glam::{DVec3, Vec2, Vec3};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

fn push_corner(m: &mut Mesh, v: u32, uv: Vec2) {
    m.corner_vert.push(v);
    m.corner_uv.push(uv);
    m.corner_nrm.push(Vec3::ZERO);
}

// ============================================================================
// 1.5 DECIMATE (Garland-Heckbert QEM)
// ============================================================================

#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn from_plane(a: f64, b: f64, c: f64, d: f64) -> Self {
        Quadric([
            a * a, a * b, a * c, a * d,
            b * b, b * c, b * d,
            c * c, c * d,
            d * d,
        ])
    }
    fn add(&self, o: &Self) -> Self {
        let mut r = [0.0; 10];
        for i in 0..10 { r[i] = self.0[i] + o.0[i]; }
        Quadric(r)
    }
    fn eval(&self, p: DVec3) -> f64 {
        let q = &self.0;
        let (x, y, z) = (p.x, p.y, p.z);
        (q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x
            + q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y
            + q[7] * z * z + 2.0 * q[8] * z
            + q[9]).max(0.0)
    }
    fn optimal(&self, pa: DVec3, pb: DVec3) -> (DVec3, f64) {
        let q = &self.0;
        let a = [
            [q[0], q[1], q[2]],
            [q[1], q[4], q[5]],
            [q[2], q[5], q[7]],
        ];
        let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        if det.abs() > 1e-10 {
            let b = [-q[3], -q[6], -q[8]];
            let inv_det = 1.0 / det;
            let x = (b[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (b[1] * a[2][2] - a[1][2] * b[2])
                + a[0][2] * (b[1] * a[2][1] - a[1][1] * b[2])) * inv_det;
            let y = (a[0][0] * (b[1] * a[2][2] - a[1][2] * b[2])
                - b[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * b[2] - b[1] * a[2][0])) * inv_det;
            let z = (a[0][0] * (a[1][1] * b[2] - b[1] * a[2][1])
                - a[0][1] * (a[1][0] * b[2] - b[1] * a[2][0])
                + b[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])) * inv_det;
            let p = DVec3::new(x, y, z);
            if p.is_finite() && p.distance_squared(pa) < 4.0 * pa.distance_squared(pb).max(1e-6) {
                return (p, self.eval(p));
            }
        }
        let mid = (pa + pb) * 0.5;
        let cands = [(pa, self.eval(pa)), (pb, self.eval(pb)), (mid, self.eval(mid))];
        *cands.iter().min_by(|x, y| x.1.total_cmp(&y.1)).unwrap()
    }
}

#[derive(Clone, Copy)]
struct HeapItem {
    cost: f64,
    u: usize,
    v: usize,
    ver_u: u32,
    ver_v: u32,
    pos: [f64; 3],
}
impl PartialEq for HeapItem { fn eq(&self, o: &Self) -> bool { self.cost == o.cost } }
impl Eq for HeapItem {}
impl PartialOrd for HeapItem { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for HeapItem {
    fn cmp(&self, o: &Self) -> Ordering {
        o.cost.total_cmp(&self.cost).then_with(|| o.u.cmp(&self.u)).then_with(|| o.v.cmp(&self.v))
    }
}

pub fn decimate(m: &Mesh, ratio: f32) -> Mesh {
    let ratio = ratio.clamp(0.01, 1.0);
    if ratio >= 0.999 || m.faces.is_empty() {
        return m.clone();
    }
    let mut tris: Vec<([usize; 3], u32, bool)> = Vec::new();
    let mut tri_uvs: Vec<[Vec2; 3]> = Vec::new();
    for f in &m.faces {
        let n = f.len as usize;
        if n < 3 { continue; }
        let s = f.start as usize;
        let v0 = m.corner_vert[s] as usize;
        let uv0 = m.corner_uv[s];
        for k in 1..n - 1 {
            let v1 = m.corner_vert[s + k] as usize;
            let v2 = m.corner_vert[s + k + 1] as usize;
            if v0 != v1 && v1 != v2 && v2 != v0 {
                tris.push(([v0, v1, v2], f.mat, f.smooth));
                tri_uvs.push([uv0, m.corner_uv[s + k], m.corner_uv[s + k + 1]]);
            }
        }
    }
    let orig_f = tris.len();
    let target_f = ((orig_f as f32 * ratio).round() as usize).max(4);
    if orig_f <= target_f {
        return m.clone();
    }

    let nv = m.pos.len();
    let mut pos: Vec<DVec3> = m.pos.iter().map(|p| DVec3::new(p.x as f64, p.y as f64, p.z as f64)).collect();
    let mut q: Vec<Quadric> = vec![Quadric::default(); nv];
    let mut edge_cnt: HashMap<(usize, usize), u32> = HashMap::new();
    let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];

    for (ti, &(t, _, _)) in tris.iter().enumerate() {
        let (p0, p1, p2) = (pos[t[0]], pos[t[1]], pos[t[2]]);
        let n = (p1 - p0).cross(p2 - p0);
        let len = n.length();
        if len > 1e-12 {
            let n = n / len;
            let d = -n.dot(p0);
            let fq = Quadric::from_plane(n.x, n.y, n.z, d);
            for &v in &t { q[v] = q[v].add(&fq); }
        }
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let ek = if a < b { (a, b) } else { (b, a) };
            *edge_cnt.entry(ek).or_insert(0) += 1;
            v_tris[t[k]].push(ti);
        }
    }
    for (&(a, b), &cnt) in &edge_cnt {
        if cnt == 1 {
            let d = (pos[b] - pos[a]).normalize_or_zero();
            let aux = if d.z.abs() < 0.9 { DVec3::Z } else { DVec3::Y };
            let bn = d.cross(aux).normalize_or_zero();
            let bq = Quadric::from_plane(bn.x * 10.0, bn.y * 10.0, bn.z * 10.0, -bn.dot(pos[a]) * 10.0);
            q[a] = q[a].add(&bq);
            q[b] = q[b].add(&bq);
        }
    }

    let mut alive_v = vec![true; nv];
    let mut alive_t = vec![true; tris.len()];
    let mut ver = vec![0u32; nv];
    let mut heap = BinaryHeap::new();

    let push_edge = |u: usize, v: usize, pos: &[DVec3], q: &[Quadric], ver: &[u32], heap: &mut BinaryHeap<HeapItem>| {
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        let qq = q[a].add(&q[b]);
        let (p, cost) = qq.optimal(pos[a], pos[b]);
        heap.push(HeapItem { cost, u: a, v: b, ver_u: ver[a], ver_v: ver[b], pos: [p.x, p.y, p.z] });
    };

    for &(a, b) in edge_cnt.keys() {
        push_edge(a, b, &pos, &q, &ver, &mut heap);
    }

    let mut cur_f = orig_f;
    while cur_f > target_f {
        let Some(it) = heap.pop() else { break };
        if !alive_v[it.u] || !alive_v[it.v] || ver[it.u] != it.ver_u || ver[it.v] != it.ver_v {
            continue;
        }
        let np = DVec3::from(it.pos);
        let mut flipped = false;
        for &ti in v_tris[it.u].iter().chain(v_tris[it.v].iter()) {
            if !alive_t[ti] { continue; }
            let t = tris[ti].0;
            if t.contains(&it.u) && t.contains(&it.v) { continue; }
            let old_n = (pos[t[1]] - pos[t[0]]).cross(pos[t[2]] - pos[t[0]]);
            let p0 = if t[0] == it.u || t[0] == it.v { np } else { pos[t[0]] };
            let p1 = if t[1] == it.u || t[1] == it.v { np } else { pos[t[1]] };
            let p2 = if t[2] == it.u || t[2] == it.v { np } else { pos[t[2]] };
            let new_n = (p1 - p0).cross(p2 - p0);
            if old_n.dot(new_n) < 0.0 {
                flipped = true;
                break;
            }
        }
        if flipped { continue; }

        pos[it.u] = np;
        q[it.u] = q[it.u].add(&q[it.v]);
        alive_v[it.v] = false;
        ver[it.u] = ver[it.u].wrapping_add(1);

        let moved = std::mem::take(&mut v_tris[it.v]);
        for ti in moved {
            if !alive_t[ti] { continue; }
            let t = &mut tris[ti].0;
            for x in t.iter_mut() {
                if *x == it.v { *x = it.u; }
            }
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                alive_t[ti] = false;
                cur_f -= 1;
            } else {
                v_tris[it.u].push(ti);
            }
        }
        for &ti in &v_tris[it.u] {
            if alive_t[ti] {
                let t = tris[ti].0;
                if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                    alive_t[ti] = false;
                    cur_f -= 1;
                }
            }
        }
        let mut nbrs: HashSet<usize> = HashSet::new();
        for &ti in &v_tris[it.u] {
            if alive_t[ti] {
                for &w in &tris[ti].0 {
                    if w != it.u && alive_v[w] { nbrs.insert(w); }
                }
            }
        }
        for w in nbrs {
            push_edge(it.u, w, &pos, &q, &ver, &mut heap);
        }
    }

    let mut out = Mesh::default();
    let mut remap: HashMap<usize, u32> = HashMap::new();
    for (ti, &(t, mat, smooth)) in tris.iter().enumerate() {
        if !alive_t[ti] { continue; }
        let start = out.corner_vert.len() as u32;
        for k in 0..3 {
            let vi = t[k];
            let nv_idx = *remap.entry(vi).or_insert_with(|| {
                let id = out.pos.len() as u32;
                let p = pos[vi];
                out.pos.push(Vec3::new(p.x as f32, p.y as f32, p.z as f32));
                out.gen.push(m.gen.get(vi).copied().unwrap_or(Vec3::new(p.x as f32, p.y as f32, p.z as f32)));
                id
            });
            push_corner(&mut out, nv_idx, tri_uvs[ti][k]);
        }
        out.faces.push(Face { start, len: 3, mat, smooth });
    }
    out.recompute_normals(None);
    out
}

// ============================================================================
// BOOLEAN CSG (BSP in f64: union, difference, intersect)
// ============================================================================

#[derive(Clone)]
struct BspPoly {
    verts: Vec<DVec3>,
    uvs: Vec<Vec2>,
    nrm: DVec3,
    d: f64,
    mat: u32,
    smooth: bool,
}

impl BspPoly {
    fn new(verts: Vec<DVec3>, uvs: Vec<Vec2>, mat: u32, smooth: bool) -> Option<Self> {
        if verts.len() < 3 { return None; }
        let mut n = DVec3::ZERO;
        for i in 1..verts.len() - 1 {
            n += (verts[i] - verts[0]).cross(verts[i + 1] - verts[0]);
        }
        let l = n.length();
        if l < 1e-12 { return None; }
        let nrm = n / l;
        let d = nrm.dot(verts[0]);
        Some(BspPoly { verts, uvs, nrm, d, mat, smooth })
    }
    fn flip(&mut self) {
        self.verts.reverse();
        self.uvs.reverse();
        self.nrm = -self.nrm;
        self.d = -self.d;
    }
}

const BSP_EPS: f64 = 1e-6;

enum SplitRes {
    CoplanarFront(BspPoly),
    CoplanarBack(BspPoly),
    Front(BspPoly),
    Back(BspPoly),
    Span(Option<BspPoly>, Option<BspPoly>),
}

fn split_poly(p: &BspPoly, pn: DVec3, pd: f64) -> SplitRes {
    let mut ptype = 0u8;
    let mut types = Vec::with_capacity(p.verts.len());
    for &v in &p.verts {
        let t = pn.dot(v) - pd;
        let tp = if t < -BSP_EPS { 2 } else if t > BSP_EPS { 1 } else { 0 };
        ptype |= tp;
        types.push(tp);
    }
    match ptype {
        0 => if pn.dot(p.nrm) > 0.0 { SplitRes::CoplanarFront(p.clone()) } else { SplitRes::CoplanarBack(p.clone()) },
        1 => SplitRes::Front(p.clone()),
        2 => SplitRes::Back(p.clone()),
        _ => {
            let mut fv = Vec::new();
            let mut fu = Vec::new();
            let mut bv = Vec::new();
            let mut bu = Vec::new();
            let n = p.verts.len();
            for i in 0..n {
                let j = (i + 1) % n;
                let (ti, tj) = (types[i], types[j]);
                let (vi, vj) = (p.verts[i], p.verts[j]);
                let (ui, uj) = (p.uvs[i], p.uvs[j]);
                if ti != 2 { fv.push(vi); fu.push(ui); }
                if ti != 1 { bv.push(vi); bu.push(ui); }
                if (ti | tj) == 3 {
                    let denom = pn.dot(vj - vi);
                    let t = if denom.abs() > 1e-12 { ((pd - pn.dot(vi)) / denom).clamp(0.0, 1.0) } else { 0.5 };
                    let vm = vi.lerp(vj, t);
                    let um = ui.lerp(uj, t as f32);
                    fv.push(vm); fu.push(um);
                    bv.push(vm); bu.push(um);
                }
            }
            SplitRes::Span(BspPoly::new(fv, fu, p.mat, p.smooth), BspPoly::new(bv, bu, p.mat, p.smooth))
        }
    }
}

struct BspNode {
    nrm: DVec3,
    d: f64,
    polys: Vec<BspPoly>,
    front: Option<Box<BspNode>>,
    back: Option<Box<BspNode>>,
}

impl BspNode {
    fn build(polys: Vec<BspPoly>, depth: usize) -> Option<Box<Self>> {
        if polys.is_empty() { return None; }
        let (nrm, d) = (polys[0].nrm, polys[0].d);
        if depth > 64 {
            return Some(Box::new(BspNode { nrm, d, polys, front: None, back: None }));
        }
        let mut coplanar = Vec::new();
        let mut front = Vec::new();
        let mut back = Vec::new();
        for p in &polys {
            match split_poly(p, nrm, d) {
                SplitRes::CoplanarFront(x) | SplitRes::CoplanarBack(x) => coplanar.push(x),
                SplitRes::Front(x) => front.push(x),
                SplitRes::Back(x) => back.push(x),
                SplitRes::Span(a, b) => {
                    if let Some(x) = a { front.push(x); }
                    if let Some(x) = b { back.push(x); }
                }
            }
        }
        Some(Box::new(BspNode {
            nrm,
            d,
            polys: coplanar,
            front: Self::build(front, depth + 1),
            back: Self::build(back, depth + 1),
        }))
    }
    fn invert(&mut self) {
        for p in &mut self.polys { p.flip(); }
        self.nrm = -self.nrm;
        self.d = -self.d;
        if let Some(f) = &mut self.front { f.invert(); }
        if let Some(b) = &mut self.back { b.invert(); }
        std::mem::swap(&mut self.front, &mut self.back);
    }
    fn clip_polys(&self, polys: Vec<BspPoly>) -> Vec<BspPoly> {
        let mut front = Vec::new();
        let mut back = Vec::new();
        for p in &polys {
            match split_poly(p, self.nrm, self.d) {
                SplitRes::CoplanarFront(x) | SplitRes::Front(x) => front.push(x),
                SplitRes::CoplanarBack(x) | SplitRes::Back(x) => back.push(x),
                SplitRes::Span(a, b) => {
                    if let Some(x) = a { front.push(x); }
                    if let Some(x) = b { back.push(x); }
                }
            }
        }
        let mut out = if let Some(f) = &self.front { f.clip_polys(front) } else { front };
        if let Some(b) = &self.back {
            out.extend(b.clip_polys(back));
        }
        out
    }
    fn clip_to(&mut self, other: &BspNode) {
        self.polys = other.clip_polys(std::mem::take(&mut self.polys));
        if let Some(f) = &mut self.front { f.clip_to(other); }
        if let Some(b) = &mut self.back { b.clip_to(other); }
    }
    fn all_polys(&self, out: &mut Vec<BspPoly>) {
        out.extend(self.polys.iter().cloned());
        if let Some(f) = &self.front { f.all_polys(out); }
        if let Some(b) = &self.back { b.all_polys(out); }
    }
    fn extend(&mut self, polys: Vec<BspPoly>, depth: usize) {
        if polys.is_empty() || depth > 64 {
            self.polys.extend(polys);
            return;
        }
        let mut front = Vec::new();
        let mut back = Vec::new();
        for p in &polys {
            match split_poly(p, self.nrm, self.d) {
                SplitRes::CoplanarFront(x) | SplitRes::CoplanarBack(x) => self.polys.push(x),
                SplitRes::Front(x) => front.push(x),
                SplitRes::Back(x) => back.push(x),
                SplitRes::Span(a, b) => {
                    if let Some(x) = a { front.push(x); }
                    if let Some(x) = b { back.push(x); }
                }
            }
        }
        if !front.is_empty() {
            match &mut self.front {
                Some(f) => f.extend(front, depth + 1),
                None => self.front = Self::build(front, depth + 1),
            }
        }
        if !back.is_empty() {
            match &mut self.back {
                Some(b) => b.extend(back, depth + 1),
                None => self.back = Self::build(back, depth + 1),
            }
        }
    }
}

fn mesh_to_bsp(m: &Mesh) -> Vec<BspPoly> {
    let mut out = Vec::new();
    for f in &m.faces {
        let s = f.start as usize;
        let n = f.len as usize;
        if n < 3 { continue; }
        let vs: Vec<DVec3> = (0..n).map(|k| {
            let p = m.pos[m.corner_vert[s + k] as usize];
            DVec3::new(p.x as f64, p.y as f64, p.z as f64)
        }).collect();
        let uvs: Vec<Vec2> = (0..n).map(|k| m.corner_uv[s + k]).collect();
        if let Some(bp) = BspPoly::new(vs, uvs, f.mat, f.smooth) {
            out.push(bp);
        }
    }
    out
}

fn bsp_to_mesh(polys: &[BspPoly]) -> Mesh {
    let mut m = Mesh::default();
    let mut vmap: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let quant = |p: DVec3| ((p.x * 1e5).round() as i64, (p.y * 1e5).round() as i64, (p.z * 1e5).round() as i64);
    for bp in polys {
        if bp.verts.len() < 3 { continue; }
        let start = m.corner_vert.len() as u32;
        let mut kept = 0u32;
        for (k, &v) in bp.verts.iter().enumerate() {
            let idx = *vmap.entry(quant(v)).or_insert_with(|| {
                let id = m.pos.len() as u32;
                let pf = Vec3::new(v.x as f32, v.y as f32, v.z as f32);
                m.pos.push(pf);
                m.gen.push(pf);
                id
            });
            push_corner(&mut m, idx, bp.uvs[k]);
            kept += 1;
        }
        if kept >= 3 {
            m.faces.push(Face { start, len: kept, mat: bp.mat, smooth: bp.smooth });
        }
    }
    m.recompute_normals(None);
    m
}

pub fn boolean(a: &Mesh, b: &Mesh, op: &str) -> Mesh {
    let (Some(mut na), Some(mut nb)) = (BspNode::build(mesh_to_bsp(a), 0), BspNode::build(mesh_to_bsp(b), 0)) else {
        return match op {
            "intersect" => Mesh::default(),
            _ => a.clone(),
        };
    };
    match op {
        "difference" => {
            na.invert();
            na.clip_to(&nb);
            nb.clip_to(&na);
            nb.invert();
            nb.clip_to(&na);
            nb.invert();
            let mut bp = Vec::new();
            nb.all_polys(&mut bp);
            na.extend(bp, 0);
            na.invert();
        }
        "intersect" => {
            na.invert();
            nb.clip_to(&na);
            nb.invert();
            na.clip_to(&nb);
            nb.clip_to(&na);
            let mut bp = Vec::new();
            nb.all_polys(&mut bp);
            na.extend(bp, 0);
            na.invert();
        }
        _ => {
            na.clip_to(&nb);
            nb.clip_to(&na);
            nb.invert();
            nb.clip_to(&na);
            nb.invert();
            let mut bp = Vec::new();
            nb.all_polys(&mut bp);
            na.extend(bp, 0);
        }
    }
    let mut out = Vec::new();
    na.all_polys(&mut out);
    bsp_to_mesh(&out)
}

// ============================================================================
// 1.7 EXTRA MODIFIERS: screw, shrinkwrap, lattice, curve_deform, remesh, skin
// ============================================================================

pub fn screw(m: &Mesh, angle: f32, steps: u32, screw_offset: f32, axis: &str) -> Mesh {
    let steps = steps.clamp(3, 256);
    if m.pos.is_empty() { return m.clone(); }
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut seen: HashSet<(usize, usize)> = HashSet::new();
    for f in &m.faces {
        let s = f.start as usize;
        let n = f.len as usize;
        for k in 0..n {
            let a = m.corner_vert[s + k] as usize;
            let b = m.corner_vert[s + (k + 1) % n] as usize;
            let key = if a < b { (a, b) } else { (b, a) };
            if seen.insert(key) { edges.push((a, b)); }
        }
    }
    if edges.is_empty() {
        for i in 0..m.pos.len().saturating_sub(1) { edges.push((i, i + 1)); }
    }
    let ax = match axis { "x" => Vec3::X, "y" => Vec3::Y, _ => Vec3::Z };
    let closed = (angle.abs() - std::f32::consts::TAU).abs() < 1e-3 && screw_offset.abs() < 1e-5;
    let rings = if closed { steps } else { steps + 1 };
    let nv = m.pos.len();
    let mut out = Mesh::default();
    for r in 0..rings {
        let u = r as f32 / steps as f32;
        let q = glam::Quat::from_axis_angle(ax, angle * u);
        let shift = ax * (screw_offset * u);
        for &p in &m.pos {
            let np = q * p + shift;
            out.pos.push(np);
            out.gen.push(np);
        }
    }
    for r in 0..steps {
        let r0 = r as usize;
        let r1 = if closed { ((r + 1) % steps) as usize } else { (r + 1) as usize };
        let u0 = r as f32 / steps as f32;
        let u1 = (r + 1) as f32 / steps as f32;
        for &(a, b) in &edges {
            let v00 = (r0 * nv + a) as u32;
            let v01 = (r0 * nv + b) as u32;
            let v11 = (r1 * nv + b) as u32;
            let v10 = (r1 * nv + a) as u32;
            let start = out.corner_vert.len() as u32;
            push_corner(&mut out, v00, Vec2::new(u0, 0.0));
            push_corner(&mut out, v01, Vec2::new(u0, 1.0));
            push_corner(&mut out, v11, Vec2::new(u1, 1.0));
            push_corner(&mut out, v10, Vec2::new(u1, 0.0));
            out.faces.push(Face { start, len: 4, mat: 0, smooth: true });
        }
    }
    out.recompute_normals(None);
    out
}

fn closest_pt_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 { return a; }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 { return b; }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 { return a + ab * (d1 / (d1 - d3)); }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 { return c; }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 { return a + ac * (d2 / (d2 - d6)); }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

pub fn shrinkwrap(m: &Mesh, target: &Mesh, offset: f32) -> Mesh {
    let mut tris = Vec::new();
    for f in &target.faces {
        let s = f.start as usize;
        let n = f.len as usize;
        if n < 3 { continue; }
        let p0 = target.pos[target.corner_vert[s] as usize];
        for k in 1..n - 1 {
            let p1 = target.pos[target.corner_vert[s + k] as usize];
            let p2 = target.pos[target.corner_vert[s + k + 1] as usize];
            let nrm = (p1 - p0).cross(p2 - p0).normalize_or_zero();
            tris.push((p0, p1, p2, nrm));
        }
    }
    if tris.is_empty() { return m.clone(); }
    let mut out = m.clone();
    for p in &mut out.pos {
        let mut best_d2 = f32::MAX;
        let mut best_p = *p;
        let mut best_n = Vec3::Z;
        for &(a, b, c, nrm) in &tris {
            let q = closest_pt_tri(*p, a, b, c);
            let d2 = p.distance_squared(q);
            if d2 < best_d2 {
                best_d2 = d2;
                best_p = q;
                best_n = nrm;
            }
        }
        *p = best_p + best_n * offset;
    }
    out.recompute_normals(None);
    out
}

pub fn lattice(m: &Mesh, res: [u32; 3], offsets: &[[f32; 3]]) -> Mesh {
    let (nx, ny, nz) = (res[0].max(2) as usize, res[1].max(2) as usize, res[2].max(2) as usize);
    if m.pos.is_empty() || offsets.len() < nx * ny * nz { return m.clone(); }
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for &p in &m.pos { lo = lo.min(p); hi = hi.max(p); }
    let span = (hi - lo).max(Vec3::splat(1e-5));
    let mut out = m.clone();
    let get = |ix: usize, iy: usize, iz: usize| Vec3::from(offsets[ix + nx * (iy + ny * iz)]);
    for p in &mut out.pos {
        let u = ((*p - lo) / span).clamp(Vec3::ZERO, Vec3::ONE);
        let fx = u.x * (nx - 1) as f32;
        let fy = u.y * (ny - 1) as f32;
        let fz = u.z * (nz - 1) as f32;
        let ix = (fx.floor() as usize).min(nx - 2);
        let iy = (fy.floor() as usize).min(ny - 2);
        let iz = (fz.floor() as usize).min(nz - 2);
        let (tx, ty, tz) = (fx - ix as f32, fy - iy as f32, fz - iz as f32);
        let mut disp = Vec3::ZERO;
        for dx in 0..2 {
            let wx = if dx == 0 { 1.0 - tx } else { tx };
            for dy in 0..2 {
                let wy = if dy == 0 { 1.0 - ty } else { ty };
                for dz in 0..2 {
                    let wz = if dz == 0 { 1.0 - tz } else { tz };
                    disp += get(ix + dx, iy + dy, iz + dz) * (wx * wy * wz);
                }
            }
        }
        *p += disp;
    }
    out.recompute_normals(None);
    out
}

pub fn curve_deform(m: &Mesh, curve: &PathCurve, axis: &str) -> Mesh {
    if m.pos.is_empty() { return m.clone(); }
    let len = curve.total_length().max(1e-5);
    let mut out = m.clone();
    for p in &mut out.pos {
        let (along, u1, u2) = match axis {
            "y" => (p.y, p.x, p.z),
            "z" => (p.z, p.x, p.y),
            _ => (p.x, p.y, p.z),
        };
        let s = curve.sample_factor(along / len);
        let t = s.tangent.normalize_or_zero();
        let n = s.normal.normalize_or_zero();
        let b = t.cross(n).normalize_or_zero();
        *p = s.pos + n * u1 + b * u2;
    }
    out.recompute_normals(None);
    out
}

/// Remesh to about `target` faces: the voxel size comes from the surface area (Surface Nets makes about one quad
/// per voxel face the surface crosses, so `faces ≈ area / size²`), then one correction pass rescales it by the
/// count it got. Returns the mesh and the voxel size used. The grid stops at 64 cells per axis, so a target
/// finer than that gets the finest mesh the grid allows. Sizing by a face count instead of a length follows
/// AutoRemesher (MIT, Jeremy Hu).
pub fn remesh_target(m: &Mesh, target: u32, smooth: bool) -> (Mesh, f32) {
    let mut area = 0.0f32;
    for f in &m.faces {
        let s = f.start as usize;
        let p0 = m.pos[m.corner_vert[s] as usize];
        for k in 1..(f.len as usize).saturating_sub(1) {
            let (p1, p2) = (m.pos[m.corner_vert[s + k] as usize], m.pos[m.corner_vert[s + k + 1] as usize]);
            area += 0.5 * (p1 - p0).cross(p2 - p0).length();
        }
    }
    let target = target.max(6) as f32;
    if !(area > 0.0) {
        return (m.clone(), 0.1);
    }
    let first = (area / target).sqrt();
    let a = remesh_voxel(m, first, smooth);
    let got = a.faces.len() as f32;
    if got <= 0.0 {
        return (a, first);
    }
    let second = first * (got / target).sqrt();
    let b = remesh_voxel(m, second, smooth);
    let miss = |mesh: &Mesh| (mesh.faces.len() as f32 / target).ln().abs();
    if miss(&b) < miss(&a) { (b, second) } else { (a, first) }
}

pub fn remesh_voxel(m: &Mesh, voxel_size: f32, smooth: bool) -> Mesh {
    let vs = voxel_size.max(1e-3);
    let mut tris = Vec::new();
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for f in &m.faces {
        let s = f.start as usize;
        let n = f.len as usize;
        if n < 3 { continue; }
        let p0 = m.pos[m.corner_vert[s] as usize];
        lo = lo.min(p0); hi = hi.max(p0);
        for k in 1..n - 1 {
            let p1 = m.pos[m.corner_vert[s + k] as usize];
            let p2 = m.pos[m.corner_vert[s + k + 1] as usize];
            lo = lo.min(p1).min(p2); hi = hi.max(p1).max(p2);
            tris.push((p0, p1, p2));
        }
    }
    if tris.is_empty() { return m.clone(); }
    let pad = Vec3::splat(vs * 2.0);
    let origin = lo - pad;
    let span = (hi + pad) - origin;
    let nx = ((span.x / vs).ceil() as usize + 1).clamp(4, 64);
    let ny = ((span.y / vs).ceil() as usize + 1).clamp(4, 64);
    let nz = ((span.z / vs).ceil() as usize + 1).clamp(4, 64);
    let step = Vec3::new(span.x / (nx - 1) as f32, span.y / (ny - 1) as f32, span.z / (nz - 1) as f32);

    let mut sdf = vec![0.0f32; nx * ny * nz];
    let idx = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let p = origin + Vec3::new(x as f32 * step.x, y as f32 * step.y, z as f32 * step.z);
                let mut min_d2 = f32::MAX;
                let mut omega = 0.0f32;
                for &(a, b, c) in &tris {
                    let q = closest_pt_tri(p, a, b, c);
                    min_d2 = min_d2.min(p.distance_squared(q));
                    let ra = a - p;
                    let rb = b - p;
                    let rc = c - p;
                    let la = ra.length();
                    let lb = rb.length();
                    let lc = rc.length();
                    let num = ra.dot(rb.cross(rc));
                    let den = la * lb * lc + ra.dot(rb) * lc + rb.dot(rc) * la + rc.dot(ra) * lb;
                    omega += 2.0 * num.atan2(den);
                }
                let sign = if omega.abs() > 2.0 * std::f32::consts::PI { -1.0 } else { 1.0 };
                sdf[idx(x, y, z)] = sign * min_d2.sqrt();
            }
        }
    }

    surface_nets(origin, step, [nx, ny, nz], &sdf, smooth)
}

/// Surface Nets over a sampled signed distance field (negative inside): one vertex per sign-changing cell at
/// the mean of its edge crossings, one quad per sign-changing grid edge.
fn surface_nets(origin: Vec3, step: Vec3, n: [usize; 3], sdf: &[f32], smooth: bool) -> Mesh {
    let [nx, ny, nz] = n;
    let idx = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let mut out = Mesh::default();
    let mut cell_v: HashMap<(usize, usize, usize), u32> = HashMap::new();
    const EDGES: [(usize, usize); 12] = [
        (0,1),(2,3),(4,5),(6,7),
        (0,2),(1,3),(4,6),(5,7),
        (0,4),(1,5),(2,6),(3,7),
    ];
    for z in 0..nz - 1 {
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let mut vals = [0.0f32; 8];
                let mut pts = [Vec3::ZERO; 8];
                let mut neg = 0u32;
                for c in 0..8 {
                    let (dx, dy, dz) = (c & 1, (c >> 1) & 1, (c >> 2) & 1);
                    vals[c] = sdf[idx(x + dx, y + dy, z + dz)];
                    if vals[c] < 0.0 { neg += 1; }
                    pts[c] = origin + Vec3::new((x + dx) as f32 * step.x, (y + dy) as f32 * step.y, (z + dz) as f32 * step.z);
                }
                if neg == 0 || neg == 8 { continue; }
                let mut sum = Vec3::ZERO;
                let mut cnt = 0.0f32;
                for &(a, b) in &EDGES {
                    if (vals[a] < 0.0) != (vals[b] < 0.0) {
                        let t = (vals[a] / (vals[a] - vals[b])).clamp(0.0, 1.0);
                        sum += pts[a].lerp(pts[b], t);
                        cnt += 1.0;
                    }
                }
                let vp = if cnt > 0.0 { sum / cnt } else { (pts[0] + pts[7]) * 0.5 };
                let vid = out.pos.len() as u32;
                out.pos.push(vp);
                out.gen.push(vp);
                cell_v.insert((x, y, z), vid);
            }
        }
    }

    let mut emit_quad = |vs: [u32; 4], flip: bool| {
        let start = out.corner_vert.len() as u32;
        let ord = if flip { [vs[0], vs[3], vs[2], vs[1]] } else { vs };
        for v in ord { push_corner(&mut out, v, Vec2::ZERO); }
        out.faces.push(Face { start, len: 4, mat: 0, smooth });
    };
    for z in 1..nz - 1 {
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let v0 = sdf[idx(x, y, z)];
                let vx = sdf[idx(x + 1, y, z)];
                if (v0 < 0.0) != (vx < 0.0) {
                    if let (Some(&a), Some(&b), Some(&c), Some(&d)) = (
                        cell_v.get(&(x, y - 1, z - 1)), cell_v.get(&(x, y, z - 1)),
                        cell_v.get(&(x, y, z)), cell_v.get(&(x, y - 1, z)),
                    ) {
                        emit_quad([a, b, c, d], v0 >= 0.0);
                    }
                }
                let vy = sdf[idx(x, y + 1, z)];
                if (v0 < 0.0) != (vy < 0.0) {
                    if let (Some(&a), Some(&b), Some(&c), Some(&d)) = (
                        cell_v.get(&(x - 1, y, z - 1)), cell_v.get(&(x - 1, y, z)),
                        cell_v.get(&(x, y, z)), cell_v.get(&(x, y, z - 1)),
                    ) {
                        emit_quad([a, b, c, d], v0 >= 0.0);
                    }
                }
                let vz = sdf[idx(x, y, z + 1)];
                if (v0 < 0.0) != (vz < 0.0) {
                    if let (Some(&a), Some(&b), Some(&c), Some(&d)) = (
                        cell_v.get(&(x - 1, y - 1, z)), cell_v.get(&(x, y - 1, z)),
                        cell_v.get(&(x, y, z)), cell_v.get(&(x - 1, y, z)),
                    ) {
                        emit_quad([a, b, c, d], v0 >= 0.0);
                    }
                }
            }
        }
    }
    out.recompute_normals(None);
    out
}

/// Tube graph: the mesh's edges (or its vertex chain, without faces) become one watertight, branching surface —
/// a smooth union of round cones whose radius goes from `radii[a]` to `radii[b]` along each edge (`radius` for
/// vertices without one), blended at junctions by `blend` (polynomial smooth-min, meters), polygonized with
/// Surface Nets at `voxel_size` (each axis capped at 160 cells). Unlike `skin`, junctions are fused.
pub fn tube_graph(m: &Mesh, radius: f32, radii: &[f32], blend: f32, voxel_size: f32, smooth: bool) -> Mesh {
    let mut edges: HashSet<(usize, usize)> = HashSet::new();
    for f in &m.faces {
        let (s, n) = (f.start as usize, f.len as usize);
        for k in 0..n {
            let a = m.corner_vert[s + k] as usize;
            let b = m.corner_vert[s + (k + 1) % n] as usize;
            edges.insert(if a < b { (a, b) } else { (b, a) });
        }
    }
    if edges.is_empty() {
        for i in 0..m.pos.len().saturating_sub(1) {
            edges.insert((i, i + 1));
        }
    }
    let r_of = |i: usize| radii.get(i).copied().unwrap_or(radius).max(1e-4);
    // a fixed order: the smooth-min over three or more segments depends on it
    let mut edges: Vec<(usize, usize)> = edges.into_iter().collect();
    edges.sort_unstable();
    let segs: Vec<(Vec3, Vec3, f32, f32)> = edges.iter().map(|&(a, b)| (m.pos[a], m.pos[b], r_of(a), r_of(b))).collect();
    if segs.is_empty() {
        return m.clone();
    }
    let rmax = segs.iter().map(|s| s.2.max(s.3)).fold(0.0f32, f32::max);
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for s in &segs {
        lo = lo.min(s.0).min(s.1);
        hi = hi.max(s.0).max(s.1);
    }
    let vs = voxel_size.max(1e-3);
    let pad = Vec3::splat(rmax + blend.max(0.0) + vs * 2.0);
    let origin = lo - pad;
    let span = (hi + pad) - origin;
    let cells = |d: f32| ((d / vs).ceil() as usize + 1).clamp(4, 160);
    let (nx, ny, nz) = (cells(span.x), cells(span.y), cells(span.z));
    let step = Vec3::new(span.x / (nx - 1) as f32, span.y / (ny - 1) as f32, span.z / (nz - 1) as f32);
    let k = blend.max(0.0);
    let smin = |a: f32, b: f32| {
        if k <= 0.0 {
            return a.min(b);
        }
        let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
        b + (a - b) * h - k * h * (1.0 - h)
    };
    let mut sdf = vec![0.0f32; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let p = origin + Vec3::new(x as f32 * step.x, y as f32 * step.y, z as f32 * step.z);
                let mut d = f32::MAX;
                for &(a, b, ra, rb) in &segs {
                    let ab = b - a;
                    let t = if ab.length_squared() > 1e-12 { ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0) } else { 0.0 };
                    let di = p.distance(a + ab * t) - (ra + (rb - ra) * t);
                    d = if d == f32::MAX { di } else { smin(d, di) };
                }
                sdf[x + nx * (y + ny * z)] = d;
            }
        }
    }
    surface_nets(origin, step, [nx, ny, nz], &sdf, smooth)
}

/// Polynomial C1 smooth minimum (fillet union) with smoothing radius `k`.
fn sdf_smin(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b * (1.0 - h) + a * h - k * h * (1.0 - h)
}

/// Polynomial C1 smooth maximum (fillet intersection / subtraction).
fn sdf_smax(a: f32, b: f32, k: f32) -> f32 {
    -sdf_smin(-a, -b, k)
}

/// Exact Euclidean SDF of a tapered capsule (round cone) from `a` (radius `r1`) to `b` (radius `r2`).
fn sd_round_cone(p: Vec3, a: Vec3, b: Vec3, r1: f32, r2: f32) -> f32 {
    let r1 = r1.max(1e-4);
    let r2 = r2.max(1e-4);
    let ba = b - a;
    let l2 = ba.length_squared();
    if l2 < 1e-12 {
        return p.distance(a) - r1.max(r2);
    }
    let rr = r1 - r2;
    let a2 = l2 - rr * rr;
    if a2 <= 1e-10 {
        return (p.distance(a) - r1).min(p.distance(b) - r2);
    }
    let il2 = 1.0 / l2;
    let pa = p - a;
    let y = pa.dot(ba);
    let z = y - l2;
    let x2 = (pa * l2 - ba * y).length_squared();
    let y2 = y * y * l2;
    let z2 = z * z * l2;
    let k = rr.signum() * rr * rr * x2;
    if z.signum() * a2 * z2 > k {
        (x2 + z2).sqrt() * il2 - r2
    } else if y.signum() * a2 * y2 < k {
        (x2 + y2).sqrt() * il2 - r1
    } else {
        ((x2 * a2 * il2).sqrt() + y * rr) * il2 - r1
    }
}

/// Exact SDF of an axis-aligned box centered at the origin with full dimensions `size`.
fn sd_box(p: Vec3, size: Vec3) -> f32 {
    let half = size.abs() * 0.5;
    let q = p.abs() - half;
    q.max(Vec3::ZERO).length() + q.x.max(q.y).max(q.z).min(0.0)
}

/// Exact SDF of a vertical (Z-aligned) cylinder or tapered capped cone centered at the origin.
fn sd_cyl(p: Vec3, r1: f32, r2: f32, h: f32) -> f32 {
    let r1 = r1.max(1e-4);
    let r2 = r2.max(1e-4);
    let hh = (h * 0.5).max(1e-4);
    let q = Vec2::new(Vec2::new(p.x, p.y).length(), p.z);
    if (r1 - r2).abs() < 1e-5 {
        let d = Vec2::new(q.x - r1, q.y.abs() - hh);
        return d.max(Vec2::ZERO).length() + d.x.max(d.y).min(0.0);
    }
    let k1 = Vec2::new(r2, hh);
    let k2 = Vec2::new(r2 - r1, 2.0 * hh);
    let ca = Vec2::new(q.x - q.x.min(if q.y < 0.0 { r1 } else { r2 }), q.y.abs() - hh);
    let t = ((k1 - q).dot(k2) / k2.length_squared().max(1e-12)).clamp(0.0, 1.0);
    let cb = q - k1 + k2 * t;
    let s = if cb.x < 0.0 && ca.y < 0.0 { -1.0 } else { 1.0 };
    s * ca.length_squared().min(cb.length_squared()).sqrt()
}

/// Evaluates the smooth-min union of tapered capsules along consecutive `[x, y, z, radius]` points.
fn eval_limb_sdf(p: Vec3, points: &[[f32; 4]], k: f32) -> f32 {
    if points.is_empty() {
        return f32::MAX;
    }
    if points.len() == 1 {
        let q = Vec3::new(points[0][0], points[0][1], points[0][2]);
        return p.distance(q) - points[0][3].max(1e-4);
    }
    let mut d = f32::MAX;
    for w in points.windows(2) {
        let a = Vec3::new(w[0][0], w[0][1], w[0][2]);
        let b = Vec3::new(w[1][0], w[1][1], w[1][2]);
        let di = sd_round_cone(p, a, b, w[0][3], w[1][3]);
        d = if d == f32::MAX { di } else { sdf_smin(d, di, k) };
    }
    d
}

/// Approximate AABB for `Prim::Limb`.
pub fn limb_bounds(points: &[[f32; 4]], k: f32) -> Option<(Vec3, Vec3)> {
    if points.is_empty() {
        return None;
    }
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for &[x, y, z, r] in points {
        let c = Vec3::new(x, y, z);
        let rv = Vec3::splat(r.max(1e-4) + k.max(0.0) * 0.5);
        lo = lo.min(c - rv);
        hi = hi.max(c + rv);
    }
    Some((lo, hi))
}

/// Builds a smooth, watertight mesh for `Prim::Limb` via Surface Nets over the tapered-capsule SDF.
pub fn make_limb_mesh(points: &[[f32; 4]], k: f32, res: u32, smooth: bool) -> Mesh {
    let Some((lo, hi)) = limb_bounds(points, k) else {
        return Mesh::default();
    };
    let k = k.max(0.0);
    let res = res.clamp(8, 128) as usize;
    let raw_span = (hi - lo).max(Vec3::splat(1e-3));
    let max_side = raw_span.max_element();
    let vs = (max_side / res as f32).max(1e-4);
    let pad = Vec3::splat(k * 0.5 + vs * 2.5);
    let origin = lo - pad;
    let span = (hi + pad) - origin;
    let cells = |d: f32| ((d / vs).ceil() as usize + 1).clamp(8, 132);
    let (nx, ny, nz) = (cells(span.x), cells(span.y), cells(span.z));
    let step = Vec3::new(
        span.x / (nx - 1) as f32,
        span.y / (ny - 1) as f32,
        span.z / (nz - 1) as f32,
    );
    let mut sdf = vec![0.0f32; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let p = origin + Vec3::new(x as f32 * step.x, y as f32 * step.y, z as f32 * step.z);
                sdf[x + nx * (y + ny * z)] = eval_limb_sdf(p, points, k);
            }
        }
    }
    let mut m = surface_nets(origin, step, [nx, ny, nz], &sdf, smooth);
    normalize_mesh_gen(&mut m);
    m
}

struct PreparedSdfItem<'a> {
    item: &'a crate::scene::SdfItem,
    loc: Vec3,
    inv_rot: glam::Quat,
    rot: glam::Quat,
    scale: Vec3,
    min_scale: f32,
    op: &'static str,
    k: f32,
    mirror_mask: u8, // bit 0 = x, bit 1 = y, bit 2 = z
}

impl<'a> PreparedSdfItem<'a> {
    fn from_item(item: &'a crate::scene::SdfItem, default_k: f32) -> Self {
        let loc = Vec3::from(item.loc);
        let r = Vec3::from(item.rot);
        let rot = glam::Quat::from_euler(glam::EulerRot::ZYX, r.z, r.y, r.x);
        let inv_rot = rot.inverse();
        let scale = Vec3::new(
            item.scale[0].abs().max(1e-4),
            item.scale[1].abs().max(1e-4),
            item.scale[2].abs().max(1e-4),
        );
        let min_scale = scale.min_element();
        let op = match item.op.to_ascii_lowercase().as_str() {
            "cut" | "sub" | "subtract" | "difference" => "cut",
            "intersect" | "intersection" => "intersect",
            _ => "union",
        };
        let mut mirror_mask = 0u8;
        if let Some(ms) = &item.mirror {
            let ml = ms.to_ascii_lowercase();
            if ml.contains('x') { mirror_mask |= 1; }
            if ml.contains('y') { mirror_mask |= 2; }
            if ml.contains('z') { mirror_mask |= 4; }
        }
        Self {
            item,
            loc,
            inv_rot,
            rot,
            scale,
            min_scale,
            op,
            k: item.k.unwrap_or(default_k).max(0.0),
            mirror_mask,
        }
    }

    fn eval_local(&self, q: Vec3) -> f32 {
        match self.item.prim.to_ascii_lowercase().as_str() {
            "limb" => eval_limb_sdf(q, &self.item.points, self.k),
            "box" | "cube" => sd_box(q, Vec3::from(self.item.size.unwrap_or([1.0, 1.0, 1.0]))),
            "cyl" | "cylinder" | "cone" => {
                let r1 = self.item.r.unwrap_or(0.5);
                let r2 = self.item.r2.unwrap_or(r1);
                let h = self.item.h.unwrap_or(1.0);
                sd_cyl(q, r1, r2, h)
            }
            "capsule" => {
                let r1 = self.item.r.unwrap_or(0.25);
                let r2 = self.item.r2.unwrap_or(r1);
                let (a, b) = match (self.item.a, self.item.b) {
                    (Some(aa), Some(bb)) => (Vec3::from(aa), Vec3::from(bb)),
                    _ => {
                        let hh = self.item.h.unwrap_or(1.0) * 0.5;
                        (Vec3::new(0.0, 0.0, -hh), Vec3::new(0.0, 0.0, hh))
                    }
                };
                sd_round_cone(q, a, b, r1, r2)
            }
            _ => {
                // default: sphere
                let r = self.item.r.unwrap_or(0.5).max(1e-4);
                q.length() - r
            }
        }
    }

    fn eval_single(&self, p: Vec3) -> f32 {
        let q = (self.inv_rot * (p - self.loc)) / self.scale;
        self.eval_local(q) * self.min_scale
    }

    fn eval(&self, p: Vec3) -> f32 {
        if self.mirror_mask == 0 {
            return self.eval_single(p);
        }
        let mut d = self.eval_single(p);
        let xs: &[f32] = if self.mirror_mask & 1 != 0 { &[1.0, -1.0] } else { &[1.0] };
        let ys: &[f32] = if self.mirror_mask & 2 != 0 { &[1.0, -1.0] } else { &[1.0] };
        let zs: &[f32] = if self.mirror_mask & 4 != 0 { &[1.0, -1.0] } else { &[1.0] };
        for &sx in xs {
            for &sy in ys {
                for &sz in zs {
                    if sx == 1.0 && sy == 1.0 && sz == 1.0 {
                        continue;
                    }
                    let pm = Vec3::new(p.x * sx, p.y * sy, p.z * sz);
                    d = d.min(self.eval_single(pm));
                }
            }
        }
        d
    }

    fn local_bounds(&self) -> (Vec3, Vec3) {
        match self.item.prim.to_ascii_lowercase().as_str() {
            "limb" => limb_bounds(&self.item.points, self.k).unwrap_or((Vec3::splat(-0.5), Vec3::splat(0.5))),
            "box" | "cube" => {
                let h = Vec3::from(self.item.size.unwrap_or([1.0, 1.0, 1.0])).abs() * 0.5;
                (-h, h)
            }
            "cyl" | "cylinder" | "cone" => {
                let r = self.item.r.unwrap_or(0.5).max(self.item.r2.unwrap_or(0.0)).max(1e-4);
                let hh = self.item.h.unwrap_or(1.0) * 0.5;
                (Vec3::new(-r, -r, -hh), Vec3::new(r, r, hh))
            }
            "capsule" => {
                let r = self.item.r.unwrap_or(0.25).max(self.item.r2.unwrap_or(0.0)).max(1e-4);
                let (a, b) = match (self.item.a, self.item.b) {
                    (Some(aa), Some(bb)) => (Vec3::from(aa), Vec3::from(bb)),
                    _ => {
                        let hh = self.item.h.unwrap_or(1.0) * 0.5;
                        (Vec3::new(0.0, 0.0, -hh), Vec3::new(0.0, 0.0, hh))
                    }
                };
                (a.min(b) - Vec3::splat(r), a.max(b) + Vec3::splat(r))
            }
            _ => {
                let r = self.item.r.unwrap_or(0.5).max(1e-4);
                (Vec3::splat(-r), Vec3::splat(r))
            }
        }
    }

    fn world_bounds(&self) -> (Vec3, Vec3) {
        let (llo, lhi) = self.local_bounds();
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for xi in 0..2 {
            for yi in 0..2 {
                for zi in 0..2 {
                    let c = Vec3::new(
                        if xi == 0 { llo.x } else { lhi.x },
                        if yi == 0 { llo.y } else { lhi.y },
                        if zi == 0 { llo.z } else { lhi.z },
                    );
                    let w = self.loc + self.rot * (c * self.scale);
                    lo = lo.min(w);
                    hi = hi.max(w);
                }
            }
        }
        if self.mirror_mask != 0 {
            let (base_lo, base_hi) = (lo, hi);
            let xs: &[f32] = if self.mirror_mask & 1 != 0 { &[1.0, -1.0] } else { &[1.0] };
            let ys: &[f32] = if self.mirror_mask & 2 != 0 { &[1.0, -1.0] } else { &[1.0] };
            let zs: &[f32] = if self.mirror_mask & 4 != 0 { &[1.0, -1.0] } else { &[1.0] };
            for &sx in xs {
                for &sy in ys {
                    for &sz in zs {
                        let a = Vec3::new(base_lo.x * sx, base_lo.y * sy, base_lo.z * sz);
                        let b = Vec3::new(base_hi.x * sx, base_hi.y * sy, base_hi.z * sz);
                        lo = lo.min(a).min(b);
                        hi = hi.max(a).max(b);
                    }
                }
            }
        }
        (lo, hi)
    }
}

/// Approximate AABB for `Prim::SdfBlend`.
pub fn sdf_blend_bounds(items: &[crate::scene::SdfItem], k: f32) -> Option<(Vec3, Vec3)> {
    if items.is_empty() {
        return None;
    }
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    let mut any_pos = false;
    for it in items {
        let p = PreparedSdfItem::from_item(it, k);
        if p.op == "cut" {
            continue;
        }
        let (ilo, ihi) = p.world_bounds();
        lo = lo.min(ilo);
        hi = hi.max(ihi);
        any_pos = true;
    }
    if !any_pos {
        return None;
    }
    let pad = Vec3::splat(k.max(0.0) * 0.5);
    Some((lo - pad, hi + pad))
}

/// Builds a smooth, watertight mesh for `Prim::SdfBlend` via polynomial smooth CSG + Surface Nets,
/// optionally decimating to `max_tris` with QEM.
pub fn make_sdf_blend_mesh(
    items: &[crate::scene::SdfItem],
    k: f32,
    res: u32,
    max_tris: Option<usize>,
    smooth: bool,
) -> Mesh {
    let Some((lo, hi)) = sdf_blend_bounds(items, k) else {
        return Mesh::default();
    };
    let prepared: Vec<PreparedSdfItem> = items.iter().map(|it| PreparedSdfItem::from_item(it, k)).collect();
    let max_k = prepared.iter().map(|p| p.k).fold(k.max(0.0), f32::max);
    let res = res.clamp(8, 128) as usize;
    let raw_span = (hi - lo).max(Vec3::splat(1e-3));
    let max_side = raw_span.max_element();
    let vs = (max_side / res as f32).max(1e-4);
    let pad = Vec3::splat(max_k * 0.5 + vs * 2.5);
    let origin = lo - pad;
    let span = (hi + pad) - origin;
    let cells = |d: f32| ((d / vs).ceil() as usize + 1).clamp(8, 132);
    let (nx, ny, nz) = (cells(span.x), cells(span.y), cells(span.z));
    let step = Vec3::new(
        span.x / (nx - 1) as f32,
        span.y / (ny - 1) as f32,
        span.z / (nz - 1) as f32,
    );
    let mut sdf = vec![0.0f32; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let p = origin + Vec3::new(x as f32 * step.x, y as f32 * step.y, z as f32 * step.z);
                let mut d = f32::MAX;
                for it in &prepared {
                    let di = it.eval(p);
                    if d == f32::MAX {
                        d = if it.op == "cut" { -di } else { di };
                    } else {
                        d = match it.op {
                            "cut" => sdf_smax(d, -di, it.k),
                            "intersect" => sdf_smax(d, di, it.k),
                            _ => sdf_smin(d, di, it.k),
                        };
                    }
                }
                sdf[x + nx * (y + ny * z)] = d;
            }
        }
    }
    let mut m = surface_nets(origin, step, [nx, ny, nz], &sdf, smooth);
    if let Some(budget) = max_tris {
        let cur_tris: usize = m.faces.iter().map(|f| (f.len as usize).saturating_sub(2)).sum();
        if budget > 0 && cur_tris > budget {
            let ratio = (budget as f32 / cur_tris as f32).clamp(0.01, 1.0);
            m = decimate(&m, ratio);
        }
    }
    normalize_mesh_gen(&mut m);
    m
}

fn normalize_mesh_gen(m: &mut Mesh) {
    if m.pos.is_empty() {
        return;
    }
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for &p in &m.pos {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let d = (hi - lo).max(Vec3::splat(1e-6));
    m.gen = m.pos.iter().map(|&p| (p - lo) / d).collect();
}

pub fn skin(m: &Mesh, radius: f32) -> Mesh {
    let r = radius.max(1e-4);
    let mut edges: HashSet<(usize, usize)> = HashSet::new();
    for f in &m.faces {
        let s = f.start as usize;
        let n = f.len as usize;
        for k in 0..n {
            let a = m.corner_vert[s + k] as usize;
            let b = m.corner_vert[s + (k + 1) % n] as usize;
            edges.insert(if a < b { (a, b) } else { (b, a) });
        }
    }
    if edges.is_empty() {
        for i in 0..m.pos.len().saturating_sub(1) { edges.insert((i, i + 1)); }
    }
    let mut out = Mesh::default();
    for (a, b) in edges {
        let pa = m.pos[a];
        let pb = m.pos[b];
        let d = (pb - pa).normalize_or_zero();
        if d.length_squared() < 1e-8 { continue; }
        let aux = if d.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
        let u = d.cross(aux).normalize() * r;
        let v = d.cross(u).normalize() * r;
        let base = out.pos.len() as u32;
        let offs = [u + v, -u + v, -u - v, u - v];
        for o in offs { let p = pa + o; out.pos.push(p); out.gen.push(p); }
        for o in offs { let p = pb + o; out.pos.push(p); out.gen.push(p); }
        for k in 0..4u32 {
            let kn = (k + 1) % 4;
            let start = out.corner_vert.len() as u32;
            for vi in [base + k, base + kn, base + 4 + kn, base + 4 + k] {
                push_corner(&mut out, vi, Vec2::ZERO);
            }
            out.faces.push(Face { start, len: 4, mat: 0, smooth: false });
        }
        for cap in [[base + 3, base + 2, base + 1, base], [base + 4, base + 5, base + 6, base + 7]] {
            let start = out.corner_vert.len() as u32;
            for vi in cap { push_corner(&mut out, vi, Vec2::ZERO); }
            out.faces.push(Face { start, len: 4, mat: 0, smooth: false });
        }
    }
    out.recompute_normals(None);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom;

    /// Boundary edges (used by one face) and non-manifold edges (more than two).
    fn open_edges(m: &Mesh) -> usize {
        let mut c: HashMap<(u32, u32), u32> = HashMap::new();
        for f in &m.faces {
            let (s, n) = (f.start as usize, f.len as usize);
            for k in 0..n {
                let (a, b) = (m.corner_vert[s + k], m.corner_vert[s + (k + 1) % n]);
                *c.entry(if a < b { (a, b) } else { (b, a) }).or_default() += 1;
            }
        }
        c.values().filter(|&&n| n != 2).count()
    }

    #[test]
    fn tube_graph_fuses_a_y_junction_into_one_closed_quad_mesh() {
        // a Y: three edges meeting at the origin, no faces
        let mut g = Mesh::default();
        g.pos = vec![Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.7, 0.0, -0.7), Vec3::new(-0.7, 0.0, -0.7)];
        g.gen = g.pos.clone();
        // the edge list comes from faces; a degenerate "face" per edge is how a line graph arrives from `raw`
        for (a, b) in [(0u32, 1u32), (0, 2), (0, 3)] {
            let start = g.corner_vert.len() as u32;
            for v in [a, b] {
                push_corner(&mut g, v, Vec2::ZERO);
            }
            g.faces.push(Face { start, len: 2, mat: 0, smooth: false });
        }
        let t = tube_graph(&g, 0.12, &[0.2], 0.05, 0.04, true);
        assert!(t.faces.len() > 200 && t.faces.iter().all(|f| f.len == 4), "quads only: {}", t.faces.len());
        assert_eq!(open_edges(&t), 0, "watertight and manifold");
        // one connected shell: every vertex reachable from vertex 0
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); t.pos.len()];
        for f in &t.faces {
            let (s, n) = (f.start as usize, f.len as usize);
            for k in 0..n {
                let (a, b) = (t.corner_vert[s + k], t.corner_vert[s + (k + 1) % n]);
                adj[a as usize].push(b);
                adj[b as usize].push(a);
            }
        }
        let mut seen = vec![false; t.pos.len()];
        let mut st = vec![0u32];
        seen[0] = true;
        while let Some(v) = st.pop() {
            for &w in &adj[v as usize] {
                if !seen[w as usize] {
                    seen[w as usize] = true;
                    st.push(w);
                }
            }
        }
        assert!(seen.iter().all(|x| *x), "one shell");
        // the root radius (0.2) is fatter than the tips (0.12)
        let near = |c: Vec3, r: f32| t.pos.iter().filter(|p| p.distance(c) < r).count();
        let lo = t.pos.iter().fold(f32::MAX, |m, p| m.min(p.z));
        assert!(lo < -0.7 - 0.08 && lo > -0.7 - 0.2, "tip cap radius ≈ 0.12: {lo}");
        assert!(near(Vec3::ZERO, 0.25) > 0);
        // reproducible: the same graph gives the same mesh
        let t2 = tube_graph(&g, 0.12, &[0.2], 0.05, 0.04, true);
        assert_eq!(t.pos, t2.pos);
    }

    #[test]
    fn decimate_reduces_the_sphere_triangles() {
        let md = geom::make_sphere(1.0, 24);
        let orig_tris = md.i.len() / 3;
        let m = Mesh::from_meshdata(&md);
        let d = decimate(&m, 0.3);
        assert!(d.faces.len() <= (orig_tris as f32 * 0.35) as usize, "orig_tris={orig_tris} after={}", d.faces.len());
        assert!(d.faces.len() >= 10);
    }

    #[test]
    fn boolean_difference_and_union_produce_a_valid_mesh() {
        let a = Mesh::from_meshdata(&geom::make_box([2.0, 2.0, 2.0]));
        let mut b = Mesh::from_meshdata(&geom::make_box([1.2, 1.2, 3.0]));
        for p in &mut b.pos { *p += Vec3::new(0.4, 0.4, 0.0); }
        let diff = boolean(&a, &b, "difference");
        let uni = boolean(&a, &b, "union");
        let inter = boolean(&a, &b, "intersect");
        assert!(diff.faces.len() >= 10, "diff faces={}", diff.faces.len());
        assert!(uni.faces.len() >= 10, "uni faces={}", uni.faces.len());
        assert!(inter.faces.len() >= 6, "inter faces={}", inter.faces.len());
    }

    #[test]
    fn remesh_hits_a_face_count() {
        let sphere = Mesh::from_meshdata(&geom::make_sphere(1.0, 32));
        for target in [300u32, 1200, 3000] {
            let (rm, size) = remesh_target(&sphere, target, true);
            let got = rm.faces.len() as f32;
            // a coarse grid moves in big steps (one cell fewer per axis is ~20 % fewer faces)
            let tolerance = if target >= 1000 { 0.1 } else { 0.25 };
            assert!((got / target as f32 - 1.0).abs() < tolerance, "target {target}: {got} faces at voxel {size}");
        }
        let bx = Mesh::from_meshdata(&geom::make_box([0.5, 2.0, 0.5]));
        let (rm, _) = remesh_target(&bx, 800, false);
        let got = rm.faces.len() as f32;
        assert!((got / 800.0 - 1.0).abs() < 0.2, "box: {got} faces");
    }

    #[test]
    fn remesh_screw_lattice_and_skin_work() {
        let bx = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        let rm = remesh_voxel(&bx, 0.25, true);
        assert!(rm.faces.len() > 20, "remesh faces={}", rm.faces.len());

        let sc = screw(&bx, std::f32::consts::TAU, 12, 0.0, "z");
        assert!(sc.faces.len() > 50, "screw faces={}", sc.faces.len());

        let sk = skin(&bx, 0.05);
        assert!(sk.faces.len() >= 72, "skin faces={}", sk.faces.len());

        let offs = vec![[0.0, 0.0, 0.5]; 8];
        let lt = lattice(&bx, [2, 2, 2], &offs);
        assert!((lt.pos[0].z - (bx.pos[0].z + 0.5)).abs() < 1e-5);
    }

    #[test]
    fn organic_sdf_limb_and_blend_are_watertight_with_valid_normals_and_bounds() {
        // 1. Limb primitive: tapered 3-point chain
        let pts = vec![
            [0.0, 0.0, 0.0, 0.25],
            [0.0, 0.0, 0.8, 0.18],
            [0.5, 0.0, 1.3, 0.10],
        ];
        let limb = make_limb_mesh(&pts, 0.08, 32, true);
        assert!(limb.faces.len() > 80, "limb should have faces, got {}", limb.faces.len());
        limb.validate().unwrap();
        let topo = limb.topo();
        assert_eq!(topo.boundary_edges(), 0, "limb must be watertight");
        assert_eq!(topo.nonmanifold_edges(), 0, "limb must be manifold");
        assert!(
            limb.corner_nrm.iter().all(|n| n.is_finite() && n.length() > 0.5),
            "limb must have valid unit normals"
        );
        let lo = limb.pos.iter().fold(Vec3::splat(f32::MAX), |a, &b| a.min(b));
        let hi = limb.pos.iter().fold(Vec3::splat(f32::MIN), |a, &b| a.max(b));
        assert!(lo.z < -0.15 && hi.z > 1.3 && hi.x > 0.5, "limb bounds unexpected: lo={lo:?} hi={hi:?}");

        // 2. SdfBlend with union + cut + mirror
        let items: Vec<crate::scene::SdfItem> = serde_json::from_str(
            r#"[
                {"prim": "sphere", "r": 0.6, "op": "union"},
                {"prim": "capsule", "loc": [0.45, 0.0, 0.0], "r": 0.22, "h": 0.5, "mirror": "x", "op": "union"},
                {"prim": "box", "loc": [0.0, 0.0, 0.45], "size": [0.5, 0.5, 0.5], "op": "cut"}
            ]"#,
        )
        .unwrap();
        let blended = make_sdf_blend_mesh(&items, 0.08, 32, None, true);
        assert!(blended.faces.len() > 100, "blended faces={}", blended.faces.len());
        blended.validate().unwrap();
        let btopo = blended.topo();
        assert_eq!(btopo.boundary_edges(), 0, "sdf_blend must be watertight");
        assert_eq!(btopo.nonmanifold_edges(), 0, "sdf_blend must be manifold");
        let blo = blended.pos.iter().fold(Vec3::splat(f32::MAX), |a, &b| a.min(b));
        let bhi = blended.pos.iter().fold(Vec3::splat(f32::MIN), |a, &b| a.max(b));
        // Mirror along X must make the mesh symmetric on -X and +X
        assert!((blo.x + bhi.x).abs() < 0.08, "mirrored blend should be X-symmetric: lo.x={} hi.x={}", blo.x, bhi.x);
        // Cut at +Z should carve into the top of the 0.6 sphere
        let top_center = blended
            .pos
            .iter()
            .filter(|p| p.x.abs() < 0.12 && p.y.abs() < 0.12 && p.z > 0.0)
            .map(|p| p.z)
            .fold(0.0f32, f32::max);
        assert!(top_center < 0.35, "cut box should carve top center below 0.35, got {top_center}");

        // 3. SdfBlend with max_tris decimation
        let dec = make_sdf_blend_mesh(&items, 0.08, 28, Some(300), true);
        let dec_tris: usize = dec.faces.iter().map(|f| (f.len as usize).saturating_sub(2)).sum();
        assert!(dec_tris <= 360 && dec_tris > 20, "decimated tris={dec_tris}");
    }
}
