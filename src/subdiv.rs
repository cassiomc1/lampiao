//! Catmull-Clark subdivision, the `subdivision` modifier: the OpenSubdiv rules Blender
//! uses (semi-sharp creases with sharpness = 10·crease², uniform decrement, hard boundary, linear UV at island borders)
//! and, by default, vertices moved to the limit surface, like Blender's `use_limit_surface`.

use crate::mesh::{ekey, EdgeData, Mesh};
use glam::{Vec2, Vec3};
use std::ops::{Add, Mul};

/// Sharpness at which an edge is infinitely sharp (does not decay), as in OpenSubdiv.
const INF: f32 = 10.0;
/// Face limit of the result.
const MAX_FACES: usize = 16_000_000;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Rule {
    Smooth,
    Crease,
    Corner,
}

#[derive(Clone, Copy, Debug)]
pub struct Opts {
    pub levels: u32,
    pub simple: bool,
    pub limit: bool,
    pub creases: bool,
    /// boundary: a vertex with a single face becomes a corner (`boundary_smooth: "preserve_corners"`)
    pub keep_corners: bool,
    /// UV: smooth inside islands and linear at borders (Blender's default) or all linear
    pub uv_smooth: bool,
    /// isolation level of the limit evaluation (Blender's `quality`)
    pub quality: u32,
}

fn dec(s: f32) -> f32 {
    if s >= INF { s } else { (s - 1.0).max(0.0) }
}

/// Blender: crease weight (0..1) → OpenSubdiv sharpness.
pub fn crease_to_sharpness(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    c * c * 10.0
}
fn sharpness_to_crease(s: f32) -> f32 {
    (s / 10.0).max(0.0).sqrt().min(1.0)
}

/// Adjacency of a level, built once per level.
struct Ring {
    /// edges of each vertex (indices into `topo.edges`)
    v_edges: Vec<Vec<u32>>,
    /// corners of each vertex
    v_corners: Vec<Vec<u32>>,
    /// forced rule (corner) by topology: non-manifold, irregular boundary, `keep_corners`
    forced: Vec<bool>,
}

fn rule_of(count: usize, forced: bool) -> Rule {
    if forced || count > 2 {
        Rule::Corner
    } else if count == 2 {
        Rule::Crease
    } else {
        Rule::Smooth
    }
}

/// OpenSubdiv transition weight (`ComputeFractionalWeightAtVertex`): mean sharpness of the edges that stop
/// being sharp at this level, in 0..1.
fn fractional(s: &[f32]) -> f32 {
    let t: Vec<f32> = s.iter().copied().filter(|&x| x > 0.0 && dec(x) <= 0.0).collect();
    if t.is_empty() { 0.0 } else { (t.iter().sum::<f32>() / t.len() as f32).clamp(0.0, 1.0) }
}

/// Catmull-Clark vertex rule for any value (position, UV): `f` mean of the face points, `r` mean of the
/// edge midpoints, `n` valence, `cr` the two neighbours along sharp edges.
fn vertex_point<T: Copy + Add<Output = T> + Mul<f32, Output = T>>(v: T, f: T, r: T, n: usize, cr: Option<(T, T)>, rule: Rule) -> T {
    match rule {
        Rule::Corner => v,
        Rule::Crease => {
            let (a, b) = cr.expect("crease with two neighbours");
            v * 0.75 + (a + b) * 0.125
        }
        Rule::Smooth => {
            let n = n as f32;
            f * (1.0 / n) + r * (2.0 / n) + v * ((n - 3.0) / n)
        }
    }
}

fn lerp<T: Copy + Add<Output = T> + Mul<f32, Output = T>>(a: T, b: T, w: f32) -> T {
    a * (1.0 - w) + b * w
}

/// Applies `levels` levels. The mesh must have no degenerate faces (the stack's pre-weld takes care of that).
pub fn subdivide(m: &mut Mesh, o: Opts) -> anyhow::Result<()> {
    if o.levels == 0 {
        return Ok(());
    }
    if !(1..=10).contains(&o.quality) {
        anyhow::bail!("subdivision: quality goes from 1 to 10");
    }
    if o.levels > 8 {
        anyhow::bail!("subdivision: levels goes up to 8");
    }
    // Blender crease → sharpness (stored in `crease` during subdivision)
    for d in m.edges.values_mut() {
        d.crease = if o.creases && !o.simple { crease_to_sharpness(d.crease) } else { 0.0 };
    }
    // With the limit surface, Blender evaluates isolated patches up to level `quality` (absolute): up to there the
    // sharpness applies; after that, any leftover semi-sharp crease disappears (infinite ones stay), and a boundary vertex with
    // a single face ("smooth corner") stays at its level-`quality` position, without going to the limit.
    let lim = o.limit && !o.simple;
    let smooth_corner: Vec<u32> = if lim {
        let t = m.topo();
        let mut nf = vec![0u32; m.pos.len()];
        let mut nb = vec![0u32; m.pos.len()];
        for &v in &m.corner_vert {
            nf[v as usize] += 1;
        }
        for (e, cs) in t.edge_corners.iter().enumerate() {
            if cs.len() == 1 {
                nb[t.edges[e].0 as usize] += 1;
                nb[t.edges[e].1 as usize] += 1;
            }
        }
        (0..m.pos.len() as u32).filter(|&v| nf[v as usize] == 1 && nb[v as usize] == 2 && !o.keep_corners).collect()
    } else {
        Vec::new()
    };
    // levels beyond `levels` only when they change the result: a semi-sharp crease left after `levels` or a smooth corner
    let leftover = m.edges.values().any(|d| d.crease > o.levels as f32 && d.crease < INF);
    let top = if lim && o.quality > o.levels && (leftover || !smooth_corner.is_empty()) { o.quality } else { o.levels };
    let corners: usize = m.faces.iter().map(|f| f.len as usize).sum();
    let total = corners.saturating_mul(4usize.saturating_pow(top - 1));
    if total > MAX_FACES {
        anyhow::bail!("subdivision too large: {total} faces at level {top} (limit {MAX_FACES})");
    }
    let mut raw: Vec<Vec3> = Vec::new();
    let mut d: Option<Mesh> = None;
    for l in 1..=top {
        let cur = d.as_ref().unwrap_or(m);
        let nx = level(cur, &o)?;
        if l <= o.levels {
            *m = nx;
        } else {
            d = Some(nx);
        }
        if lim && l == o.quality.min(top) {
            let tgt = d.as_mut().unwrap_or(m);
            raw = smooth_corner.iter().map(|&v| tgt.pos[v as usize]).collect();
            for e in tgt.edges.values_mut() {
                if e.crease < INF {
                    e.crease = 0.0;
                }
            }
        }
    }
    if lim {
        match d {
            Some(mut d) => {
                limit(&mut d, &o);
                let n = m.pos.len();
                m.pos.copy_from_slice(&d.pos[..n]);
                limit_uv(m, &o);
            }
            None => limit(m, &o),
        }
        for (&v, &p) in smooth_corner.iter().zip(&raw) {
            m.pos[v as usize] = p;
        }
    }
    m.edges.retain(|_, d| {
        d.crease = sharpness_to_crease(d.crease);
        *d != EdgeData::default()
    });
    for n in &mut m.corner_nrm {
        *n = Vec3::Z;
    }
    m.recompute_normals(None);
    Ok(())
}

/// Builds the adjacency and the effective sharpness of each edge (boundary and non-manifold = infinite).
fn ring(m: &Mesh, t: &crate::mesh::Topo, o: &Opts) -> (Ring, Vec<f32>) {
    let nv = m.pos.len();
    let mut v_edges = vec![Vec::new(); nv];
    for (e, &(a, b)) in t.edges.iter().enumerate() {
        v_edges[a as usize].push(e as u32);
        v_edges[b as usize].push(e as u32);
    }
    let mut v_corners = vec![Vec::new(); nv];
    for (c, &v) in m.corner_vert.iter().enumerate() {
        v_corners[v as usize].push(c as u32);
    }
    let s: Vec<f32> = (0..t.edges.len())
        .map(|e| if t.edge_corners[e].len() != 2 { INF } else { m.edges.get(&t.edges[e]).map_or(0.0, |d| d.crease) })
        .collect();
    let forced = (0..nv)
        .map(|v| {
            let (ne, nf) = (v_edges[v].len(), v_corners[v].len());
            let nb = v_edges[v].iter().filter(|&&e| t.edge_corners[e as usize].len() == 1).count();
            let nm = v_edges[v].iter().any(|&e| t.edge_corners[e as usize].len() > 2);
            nm || (nb == 0 && ne != nf) || (nb > 0 && (nb != 2 || ne != nf + 1)) || (o.keep_corners && nb == 2 && nf == 1)
        })
        .collect();
    (Ring { v_edges, v_corners, forced }, s)
}

/// The other end of edge `e` from `v`.
fn other(t: &crate::mesh::Topo, e: u32, v: u32) -> u32 {
    let (a, b) = t.edges[e as usize];
    if a == v { b } else { a }
}

fn level(m: &Mesh, o: &Opts) -> anyhow::Result<Mesh> {
    let t = m.topo();
    if t.corner_edge.contains(&u32::MAX) {
        anyhow::bail!("subdivision: degenerate face (repeated vertex)");
    }
    let (nv, ne, nf) = (m.pos.len(), t.edges.len(), m.faces.len());
    let (rg, s) = ring(m, &t, o);
    let next = |c: usize| {
        let f = t.corner_face[c] as usize;
        let r = m.face_corners(f);
        if c + 1 == r.end { r.start } else { c + 1 }
    };
    let prev = |c: usize| {
        let f = t.corner_face[c] as usize;
        let r = m.face_corners(f);
        if c == r.start { r.end - 1 } else { c - 1 }
    };
    let avg3 = |it: &mut dyn Iterator<Item = Vec3>| {
        let (mut a, mut k) = (Vec3::ZERO, 0.0);
        for x in it {
            a += x;
            k += 1.0;
        }
        a / k
    };
    // face points
    let fp: Vec<Vec3> = (0..nf).map(|f| avg3(&mut m.face_corners(f).map(|c| m.pos[m.corner_vert[c] as usize]))).collect();
    let fuv: Vec<Vec2> = (0..nf)
        .map(|f| {
            let r = m.face_corners(f);
            let k = r.len() as f32;
            r.map(|c| m.corner_uv[c]).fold(Vec2::ZERO, |a, b| a + b) / k
        })
        .collect();
    // edge points
    let ep: Vec<Vec3> = (0..ne)
        .map(|e| {
            let (a, b) = t.edges[e];
            let mid = (m.pos[a as usize] + m.pos[b as usize]) * 0.5;
            if o.simple || s[e] >= 1.0 {
                return mid;
            }
            let cs = &t.edge_corners[e];
            let sm = (m.pos[a as usize] + m.pos[b as usize] + fp[t.corner_face[cs[0] as usize] as usize] + fp[t.corner_face[cs[1] as usize] as usize]) * 0.25;
            lerp(sm, mid, s[e])
        })
        .collect();
    // UV continuous across the edge: both faces agree at both ends
    let uv_cont: Vec<bool> = (0..ne)
        .map(|e| {
            let cs = &t.edge_corners[e];
            if cs.len() != 2 {
                return false;
            }
            let (c0, c1) = (cs[0] as usize, cs[1] as usize);
            m.corner_uv[c0] == m.corner_uv[next(c1)] && m.corner_uv[next(c0)] == m.corner_uv[c1]
        })
        .collect();
    // UV of the edge point, per corner (corner c gives the edge c → next, on its face's side)
    let corner_euv: Vec<Vec2> = (0..m.corner_vert.len())
        .map(|c| {
            let e = t.corner_edge[c] as usize;
            let (ua, ub) = (m.corner_uv[c], m.corner_uv[next(c)]);
            let mid = (ua + ub) * 0.5;
            if o.simple || !o.uv_smooth || !uv_cont[e] || s[e] >= 1.0 {
                return mid;
            }
            let cs = &t.edge_corners[e];
            let sm = (ua + ub + fuv[t.corner_face[cs[0] as usize] as usize] + fuv[t.corner_face[cs[1] as usize] as usize]) * 0.25;
            lerp(sm, mid, s[e])
        })
        .collect();
    // vertex points (position and UV)
    let mut vp = m.pos.clone();
    let mut corner_vuv = m.corner_uv.clone();
    if !o.simple {
        for v in 0..nv {
            let es = &rg.v_edges[v];
            if es.is_empty() {
                continue;
            }
            let sv: Vec<f32> = es.iter().map(|&e| s[e as usize]).collect();
            let sharp: Vec<u32> = es.iter().copied().filter(|&e| s[e as usize] > 0.0).collect();
            let pr = rule_of(sharp.len(), rg.forced[v]);
            let cr = rule_of(sv.iter().filter(|&&x| dec(x) > 0.0).count(), rg.forced[v]);
            let n = es.len();
            let p = m.pos[v];
            let f = avg3(&mut rg.v_corners[v].iter().map(|&c| fp[t.corner_face[c as usize] as usize]));
            let r = avg3(&mut es.iter().map(|&e| (p + m.pos[other(&t, e, v as u32) as usize]) * 0.5));
            let pair = |only_child: bool| {
                let l: Vec<Vec3> = es
                    .iter()
                    .filter(|&&e| if only_child { dec(s[e as usize]) > 0.0 } else { s[e as usize] > 0.0 })
                    .map(|&e| m.pos[other(&t, e, v as u32) as usize])
                    .collect();
                (l.len() == 2).then(|| (l[0], l[1]))
            };
            let vpar = vertex_point(p, f, r, n, pair(false), pr);
            vp[v] = if pr == cr { vpar } else { lerp(vertex_point(p, f, r, n, pair(true), cr), vpar, fractional(&sv)) };
            // UV: only where the UV is continuous around an interior vertex (island borders stay linear)
            if o.uv_smooth && !rg.forced[v] && es.iter().all(|&e| uv_cont[e as usize]) {
                let c0 = rg.v_corners[v][0] as usize;
                let u = m.corner_uv[c0];
                let uv_of = |e: u32| {
                    let w = other(&t, e, v as u32);
                    let c = t.edge_corners[e as usize][0] as usize;
                    if m.corner_vert[c] == w { m.corner_uv[c] } else { m.corner_uv[next(c)] }
                };
                let fu = rg.v_corners[v].iter().map(|&c| fuv[t.corner_face[c as usize] as usize]).fold(Vec2::ZERO, |a, b| a + b) / rg.v_corners[v].len() as f32;
                let ru = es.iter().map(|&e| (u + uv_of(e)) * 0.5).fold(Vec2::ZERO, |a, b| a + b) / n as f32;
                let upair = |only_child: bool| {
                    let l: Vec<Vec2> = es
                        .iter()
                        .filter(|&&e| if only_child { dec(s[e as usize]) > 0.0 } else { s[e as usize] > 0.0 })
                        .map(|&e| uv_of(e))
                        .collect();
                    (l.len() == 2).then(|| (l[0], l[1]))
                };
                let upar = vertex_point(u, fu, ru, n, upair(false), pr);
                let nu = if pr == cr { upar } else { lerp(vertex_point(u, fu, ru, n, upair(true), cr), upar, fractional(&sv)) };
                for &c in &rg.v_corners[v] {
                    corner_vuv[c as usize] = nu;
                }
            }
        }
    }
    // new mesh: vertices [vertex points, edge points, face points] (the originals keep their index)
    let mut out = Mesh { groups: m.groups.clone(), ..Default::default() };
    out.pos = vp;
    out.pos.extend_from_slice(&ep);
    out.pos.extend_from_slice(&fp);
    out.gen = m.gen.clone();
    out.gen.extend(t.edges.iter().map(|&(a, b)| (m.gen[a as usize] + m.gen[b as usize]) * 0.5));
    out.gen.extend((0..nf).map(|f| avg3(&mut m.face_corners(f).map(|c| m.gen[m.corner_vert[c] as usize]))));
    for g in &mut out.groups {
        let w = g.w.clone();
        g.w.extend(t.edges.iter().map(|&(a, b)| (w[a as usize] + w[b as usize]) * 0.5));
        g.w.extend((0..nf).map(|f| {
            let r = m.face_corners(f);
            let k = r.len() as f32;
            r.map(|c| w[m.corner_vert[c] as usize]).sum::<f32>() / k
        }));
    }
    let (eb, fb) = (nv as u32, (nv + ne) as u32);
    for f in 0..nf {
        let fc = m.faces[f];
        for c in m.face_corners(f) {
            let (ei, ep_prev) = (t.corner_edge[c], t.corner_edge[prev(c)]);
            let verts = [m.corner_vert[c], eb + ei, fb + f as u32, eb + ep_prev];
            let uv = [corner_vuv[c], corner_euv[c], fuv[f], corner_euv[prev(c)]];
            out.add_face(&verts, &uv, &[Vec3::Z; 4], fc.mat, fc.smooth);
        }
    }
    // edges: both halves inherit (the crease decays one level); inner ones get the default
    for (e, &(a, b)) in t.edges.iter().enumerate() {
        if let Some(d) = m.edges.get(&(a, b)) {
            let d = EdgeData { crease: dec(d.crease), ..*d };
            if d != EdgeData::default() {
                out.edges.insert(ekey(a, eb + e as u32), d);
                out.edges.insert(ekey(b, eb + e as u32), d);
            }
        }
    }
    Ok(out)
}

/// Moves each vertex to the limit surface (Catmull-Clark masks; after one level there are only quads).
/// A remaining semi-sharp crease uses the current rule's mask, like OpenSubdiv's `Limit`.
fn limit(m: &mut Mesh, o: &Opts) {
    limit_impl(m, o, true);
}
fn limit_uv(m: &mut Mesh, o: &Opts) {
    limit_impl(m, o, false);
}
fn limit_impl(m: &mut Mesh, o: &Opts, do_pos: bool) {
    let t = m.topo();
    let (rg, s) = ring(m, &t, o);
    let face_of = |c: usize| m.face_corners(t.corner_face[c] as usize);
    let at = |c: usize, k: usize| {
        let r = face_of(c);
        r.start + (c - r.start + k) % r.len()
    };
    let mut pos = m.pos.clone();
    let mut uv = m.corner_uv.clone();
    let uv_cont = |e: usize| {
        let cs = &t.edge_corners[e];
        cs.len() == 2 && {
            let (c0, c1) = (cs[0] as usize, cs[1] as usize);
            m.corner_uv[c0] == m.corner_uv[at(c1, 1)] && m.corner_uv[at(c0, 1)] == m.corner_uv[c1]
        }
    };
    for v in 0..m.pos.len() {
        let es = &rg.v_edges[v];
        let cs = &rg.v_corners[v];
        if es.is_empty() {
            continue;
        }
        let sharp: Vec<u32> = es.iter().copied().filter(|&e| s[e as usize] > 0.0).collect();
        let rule = rule_of(sharp.len(), rg.forced[v]);
        let quads = cs.iter().all(|&c| face_of(c as usize).len() == 4);
        let mask = |val: &dyn Fn(usize) -> (Vec3, Vec2), pick: &dyn Fn(u32) -> usize| -> Option<(Vec3, Vec2)> {
            match rule {
                Rule::Corner => None,
                Rule::Crease => {
                    let (a, b) = (val(pick(sharp[0])), val(pick(sharp[1])));
                    let p = val(cs[0] as usize);
                    Some(((a.0 + p.0 * 4.0 + b.0) / 6.0, (a.1 + p.1 * 4.0 + b.1) / 6.0))
                }
                Rule::Smooth if quads => {
                    let n = es.len() as f32;
                    let p = val(cs[0] as usize);
                    let (mut se, mut sf) = ((Vec3::ZERO, Vec2::ZERO), (Vec3::ZERO, Vec2::ZERO));
                    for &c in cs {
                        let (e1, d) = (val(at(c as usize, 1)), val(at(c as usize, 2)));
                        se = (se.0 + e1.0, se.1 + e1.1);
                        sf = (sf.0 + d.0, sf.1 + d.1);
                    }
                    let k = 1.0 / (n * (n + 5.0));
                    Some(((p.0 * n * n + se.0 * 4.0 + sf.0) * k, (p.1 * n * n + se.1 * 4.0 + sf.1) * k))
                }
                Rule::Smooth => None,
            }
        };
        // corner (of any face) that has the neighbour across the edge and
        let pick = |e: u32| {
            let w = other(&t, e, v as u32);
            let c = t.edge_corners[e as usize][0] as usize;
            if m.corner_vert[c] == w { c } else { at(c, 1) }
        };
        let val = |c: usize| (m.pos[m.corner_vert[c] as usize], m.corner_uv[c]);
        if let Some((p, u)) = mask(&val, &pick) {
            if do_pos {
                pos[v] = p;
            }
            if o.uv_smooth && !rg.forced[v] && es.iter().all(|&e| uv_cont(e as usize)) {
                for &c in cs {
                    uv[c as usize] = u;
                }
            }
        }
    }
    m.pos = pos;
    m.corner_uv = uv;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom;
    use crate::modifiers::{apply, Modifier};

    fn bounds(m: &Mesh) -> (Vec3, Vec3) {
        m.pos.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(l, h), &p| (l.min(p), h.max(p)))
    }
    fn mean_r(m: &Mesh) -> f32 {
        let c = m.pos.iter().copied().sum::<Vec3>() / m.pos.len() as f32;
        m.pos.iter().map(|p| p.distance(c)).sum::<f32>() / m.pos.len() as f32
    }
    fn sub(levels: u32) -> Modifier {
        Modifier::Subdivision { levels, simple: false, limit: true, use_creases: true, boundary_smooth: Default::default(), uv_smooth: Default::default(), quality: 3 }
    }

    /// Blender 5 numbers (`blender -b`, Subdivision Surface with the same parameters and a crease on every edge
    /// when indicated): vertices, faces, box (symmetric) and mean distance to the center.
    #[test]
    fn matches_blender() {
        let with = |f: &dyn Fn(&mut Modifier)| {
            let mut m = sub(2);
            f(&mut m);
            m
        };
        let cases: Vec<(&str, geom::MeshData, Modifier, Option<f32>, usize, usize, [f32; 3], f32)> = vec![
            ("cube1", geom::make_box([1.0; 3]), sub(1), None, 26, 24, [0.41975; 3], 0.42904),
            ("cube2", geom::make_box([1.0; 3]), sub(2), None, 98, 96, [0.41975; 3], 0.42826),
            ("cube3", geom::make_box([1.0; 3]), sub(3), None, 386, 384, [0.41975; 3], 0.42816),
            ("cube2_nolimit", geom::make_box([1.0; 3]), with(&|m| if let Modifier::Subdivision { limit, .. } = m { *limit = false }), None, 98, 96, [0.43924; 3], 0.44714),
            ("cube2_simple", geom::make_box([1.0; 3]), with(&|m| if let Modifier::Subdivision { simple, .. } = m { *simple = true }), None, 98, 96, [0.5; 3], 0.65844),
            ("cube1_c1", geom::make_box([1.0; 3]), sub(1), Some(1.0), 26, 24, [0.5; 3], 0.70821),
            ("cube3_c07", geom::make_box([1.0; 3]), sub(3), Some(0.7), 386, 384, [0.5; 3], 0.6378),
            ("cube4_c07", geom::make_box([1.0; 3]), sub(4), Some(0.7), 1538, 1536, [0.5; 3], 0.63714),
            ("cube4", geom::make_box([1.0; 3]), sub(4), None, 1538, 1536, [0.41975; 3], 0.42814),
            ("plane4", geom::make_plane([2.0, 2.0]), sub(4), None, 289, 256, [0.91667, 0.91667, 0.0], 0.68639),
            ("cube2_c1", geom::make_box([1.0; 3]), sub(2), Some(1.0), 98, 96, [0.5; 3], 0.65844),
            ("cube2_c05", geom::make_box([1.0; 3]), sub(2), Some(0.5), 98, 96, [0.5; 3], 0.63623),
            ("cube2_c03", geom::make_box([1.0; 3]), sub(2), Some(0.3), 98, 96, [0.49198; 3], 0.57),
            ("cube2_c03_nolimit", geom::make_box([1.0; 3]), with(&|m| if let Modifier::Subdivision { limit, .. } = m { *limit = false }), Some(0.3), 98, 96, [0.49392; 3], 0.59515),
            ("cube1_c05", geom::make_box([1.0; 3]), sub(1), Some(0.5), 26, 24, [0.5; 3], 0.66283),
            ("cube1_c07", geom::make_box([1.0; 3]), sub(1), Some(0.7), 26, 24, [0.5; 3], 0.67796),
            ("cube2_c07", geom::make_box([1.0; 3]), sub(2), Some(0.7), 98, 96, [0.5; 3], 0.64362),
            ("cube1_c09", geom::make_box([1.0; 3]), sub(1), Some(0.9), 26, 24, [0.5; 3], 0.67796),
            ("plane2", geom::make_plane([2.0, 2.0]), sub(2), None, 25, 16, [0.91667, 0.91667, 0.0], 0.76664),
            ("plane2_corners", geom::make_plane([2.0, 2.0]), with(&|m| if let Modifier::Subdivision { boundary_smooth, .. } = m { *boundary_smooth = crate::modifiers::BoundarySmooth::PreserveCorners }), None, 25, 16, [1.0, 1.0, 0.0], 0.93718),
            ("cyl2", geom::make_cyl(0.5, 0.5, 1.0, 12), sub(2), None, 482, 480, [0.46209, 0.46209, 0.5], 0.52857),
        ];
        for (name, md, md_mod, crease, nv, nf, hi, mr) in cases {
            let mut m = Mesh::from_meshdata(&md);
            if let Some(c) = crease {
                for e in m.topo().edges {
                    m.edges.entry(e).or_default().crease = c;
                }
            }
            apply(&mut m, &[md_mod]).unwrap();
            let (l, h) = bounds(&m);
            assert_eq!((m.pos.len(), m.faces.len()), (nv, nf), "{name}");
            assert!(h.distance(Vec3::from(hi)) < 2e-4 && l.distance(-Vec3::from(hi)) < 2e-4, "{name}: {l} {h}");
            assert!((mean_r(&m) - mr).abs() < 2e-4, "{name}: mean radius {} (Blender {mr})", mean_r(&m));
        }
    }

    /// L-shaped mesh (three squares of a 2×2 grid and a loose vertex): boundary corners with a single face and the inner
    /// corner with three; all positions from Blender 5 (level 1).
    #[test]
    fn matches_blender_on_an_l_shape() {
        let mut m = Mesh::default();
        for y in 0..3 {
            for x in 0..3 {
                m.pos.push(Vec3::new(x as f32, y as f32, 0.0));
                m.gen.push(Vec3::ZERO);
            }
        }
        for f in [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6]] {
            m.add_face(&f, &[Vec2::ZERO; 4], &[Vec3::Z; 4], 0, true);
        }
        apply(&mut m, &[sub(1)]).unwrap();
        let blender = [
            (0.0, 1.0), (0.02083, 0.52083), (0.02083, 1.47917), (0.16406, 0.16406), (0.16406, 1.83594), (0.5, 1.95833),
            (0.50347, 1.49653), (0.50694, 0.50694), (0.51389, 1.01389), (0.52083, 0.02083), (0.83594, 1.83594), (1.0, 0.0),
            (1.0, 1.5), (1.01389, 0.51389), (1.16667, 1.16667), (1.47917, 0.02083), (1.49653, 0.50347), (1.5, 1.0),
            (1.83594, 0.16406), (1.83594, 0.83594), (1.95833, 0.5), (2.0, 2.0),
        ];
        let mut ours: Vec<(f32, f32)> = m.pos.iter().map(|p| (p.x, p.y)).collect();
        ours.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(ours.len(), blender.len());
        for (o, b) in ours.iter().zip(blender) {
            assert!((o.0 - b.0).abs() < 1e-4 && (o.1 - b.1).abs() < 1e-4, "{o:?} vs Blender {b:?}");
        }
    }

    /// UV of a 2×2 grid (UV skewed so the smoothing shows) against Blender 5, in both `uv_smooth` modes.
    #[test]
    fn uv_matches_blender() {
        let grade = |lv, us| {
            let mut m = Mesh::default();
            for y in 0..3 {
                for x in 0..3 {
                    m.pos.push(Vec3::new(x as f32, y as f32, 0.0));
                    m.gen.push(Vec3::ZERO);
                }
            }
            for f in [[0u32, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]] {
                let uv: Vec<Vec2> = f.iter().map(|&i| {
                    let p = m.pos[i as usize];
                    Vec2::new(p.x / 2.0 + 0.1 * p.y * p.y / 4.0, p.y / 2.0)
                }).collect();
                m.add_face(&f, &uv, &[Vec3::Z; 4], 0, true);
            }
            subdivide(&mut m, Opts { levels: lv, simple: false, limit: true, creases: true, keep_corners: false, uv_smooth: us, quality: 3 }).unwrap();
            m
        };
        let uv_at = |m: &Mesh, x: f32, y: f32| {
            let c = (0..m.corner_vert.len()).min_by(|&a, &b| {
                let d = |c: usize| m.pos[m.corner_vert[c] as usize].truncate().distance(Vec2::new(x, y));
                d(a).partial_cmp(&d(b)).unwrap()
            }).unwrap();
            m.corner_uv[c]
        };
        // (level, smooth, position, Blender UV)
        let cases = [
            (1, true, (1.0, 0.5), (0.51354, 0.25)), (1, true, (0.5035, 0.5035), (0.26337, 0.25)), (1, true, (1.0, 1.0), (0.53333, 0.5)),
            (1, false, (1.0, 1.0), (0.525, 0.5)),
            (2, true, (0.5, 1.0), (0.28264, 0.5)), (2, true, (0.2848, 0.2848), (0.13131, 0.125)), (2, true, (1.25, 1.0), (0.65825, 0.5)),
            (2, true, (0.1641, 0.1641), (0.0, 0.0)), (2, true, (1.7486, 0.7514), (0.89562, 0.375)),
            (2, false, (0.5, 1.0), (0.275, 0.5)), (2, false, (1.25, 1.0), (0.65, 0.5)), (2, false, (0.2848, 0.2848), (0.13125, 0.125)),
        ];
        for (lv, us, p, b) in cases {
            let u = uv_at(&grade(lv, us), p.0, p.1);
            assert!(u.distance(Vec2::new(b.0, b.1)) < 2e-5, "level {lv} smooth {us} at {p:?}: {u} (Blender {b:?})");
        }
    }

    #[test]
    fn closed_sphere_and_cone() {
        for md in [geom::make_sphere(1.0, 16), geom::make_cyl(0.5, 0.0, 1.0, 8)] {
            let mut m = Mesh::from_meshdata(&md);
            apply(&mut m, &[sub(2)]).unwrap();
            let t = m.topo();
            assert_eq!((t.boundary_edges(), t.nonmanifold_edges()), (0, 0));
            assert!(m.faces.iter().all(|f| f.len == 4));
        }
    }

    #[test]
    fn uv_stays_linear_at_the_seam_and_smooth_inside() {
        // 2×2 plane subdivided once beforehand (4 quads, continuous UV): the middle vertex has a smoothable UV
        let mut m = Mesh::from_meshdata(&geom::make_plane([2.0, 2.0]));
        subdivide(&mut m, Opts { levels: 1, simple: true, limit: false, creases: true, keep_corners: false, uv_smooth: true, quality: 3 }).unwrap();
        let before: Vec<Vec2> = m.corner_uv.clone();
        subdivide(&mut m, Opts { levels: 2, simple: false, limit: true, creases: true, keep_corners: false, uv_smooth: true, quality: 3 }).unwrap();
        // the UV of each border vertex stays on the border of the 0..1 square (linear) and the UV box does not change
        let (lo, hi) = m.corner_uv.iter().fold((Vec2::MAX, Vec2::MIN), |(l, h), &u| (l.min(u), h.max(u)));
        let (blo, bhi) = before.iter().fold((Vec2::MAX, Vec2::MIN), |(l, h), &u| (l.min(u), h.max(u)));
        assert!(lo.distance(blo) < 1e-6 && hi.distance(bhi) < 1e-6, "{lo} {hi}");
        // UV maps the position (plane: subdivision is affine inside it too)
        for (c, &v) in m.corner_vert.iter().enumerate() {
            let p = m.pos[v as usize];
            let u = m.corner_uv[c];
            let d = (u.x - (p.x / 2.0 + 0.5)).abs().min((u.x - (0.5 - p.x / 2.0)).abs());
            assert!(d < 0.09, "canto {c}: uv {u} pos {p}");
        }
        // cube: seams stay where they were; UVs of corners of the same vertex in the same island match
        let mut b = Mesh::from_meshdata(&geom::make_box([1.0; 3]));
        apply(&mut b, &[sub(2)]).unwrap();
        b.validate().unwrap();
        assert!(b.corner_uv.iter().all(|u| u.is_finite()));
    }

    #[test]
    fn crease_round_trips_and_corners_follow() {
        assert!((sharpness_to_crease(crease_to_sharpness(0.3)) - 0.3).abs() < 1e-6);
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0; 3]));
        let e0 = m.topo().edges[0];
        m.edges.entry(e0).or_default().crease = 0.5;
        apply(&mut m, &[sub(1)]).unwrap();
        // the creased edge becomes two halves with a crease of sharpness 2.5 − 1 = 1.5
        let left: Vec<f32> = m.edges.values().map(|d| d.crease).filter(|&c| c > 0.0).collect();
        assert_eq!(left.len(), 2);
        assert!((left[0] - sharpness_to_crease(1.5)).abs() < 1e-6);
        // a box with flat faces stays flat: all corner normals = face normal
        for f in 0..m.faces.len() {
            let n = m.face_normal(f);
            for c in m.face_corners(f) {
                assert!(m.corner_nrm[c].distance(n) < 1e-4);
            }
        }
    }

    #[test]
    fn crease_by_angle_and_json() {
        let v: Vec<Modifier> = serde_json::from_str(r#"[{"type":"crease","weight":0.5},{"type":"subdivision","levels":2}]"#).unwrap();
        assert_eq!(v[1], sub(2));
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0; 3]));
        apply(&mut m, &v).unwrap();
        // same as the cube with a 0.5 crease on every edge (Blender: mean radius 0.63623)
        assert!((mean_r(&m) - 0.63623).abs() < 2e-4, "{}", mean_r(&m));
        assert!(serde_json::from_str::<Vec<Modifier>>(r#"[{"type":"subdivision","level":2}]"#).is_err());
    }

    #[test]
    fn face_limits() {
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0; 3]));
        assert!(apply(&mut m, &[sub(12)]).is_err());
        // quality counts in the size when it forces refining beyond levels (the plane's smooth corner)
        let mut g = Mesh::from_meshdata(&geom::make_plane([1.0, 1.0]));
        for _ in 0..7 {
            crate::subdiv::subdivide(&mut g, Opts { levels: 1, simple: true, limit: false, creases: true, keep_corners: false, uv_smooth: true, quality: 3 }).unwrap();
        }
        let q10 = Modifier::Subdivision { levels: 1, simple: false, limit: true, use_creases: true, boundary_smooth: Default::default(), uv_smooth: Default::default(), quality: 10 };
        assert!(apply(&mut g, &[q10]).is_err(), "16 thousand faces × 4⁹ does not fit");
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0; 3]));
        apply(&mut m, &[sub(0)]).unwrap();
        assert_eq!(m.faces.len(), 6);
    }
}
