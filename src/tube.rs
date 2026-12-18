//! `tube_graph` with `method: "rings"`: an explicit, flow-aligned surface for a graph of edges. Every chain of
//! edges (between branch points or ends) is swept by rings of `sides` vertices, with frames parallel-transported
//! along it (no twisting; a closed loop spreads its holonomy evenly), so quads run along and around each tube.
//! Free ends get a rounded cap closed by quads. At a branch point the incident tubes stop where their rings all lie
//! on one sphere around the node; the convex hull of those rings closes the junction (coplanar hull faces become
//! one polygon, triangles are paired into quads where they are nearly flat). The result is watertight.

use crate::mesh::Mesh;
use glam::{Quat, Vec2, Vec3};
use std::collections::{HashMap, HashSet};

/// Smoothly evaluates variable width points `[t_0_to_1, radius_scale]` along normalized arc length `t` in `[0, 1]`
/// using monotone cubic Hermite (Fritsch–Carlson) interpolation so widths never overshoot or dip negative.
/// Returns `1.0` when `widths` is empty.
pub fn eval_widths(widths: &[[f32; 2]], t: f32) -> f32 {
    if widths.is_empty() {
        return 1.0;
    }
    let t = t.clamp(0.0, 1.0);
    if widths.len() == 1 {
        return widths[0][1].max(0.0);
    }
    let mut pts: Vec<[f32; 2]> = widths.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
    // Deduplicate identical t positions (keep last value at that t)
    let mut clean: Vec<[f32; 2]> = Vec::with_capacity(pts.len());
    for p in pts {
        if let Some(last) = clean.last_mut() {
            if (p[0] - last[0]).abs() < 1e-6 {
                last[1] = p[1];
                continue;
            }
        }
        clean.push(p);
    }
    if clean.len() == 1 || t <= clean[0][0] {
        return clean[0][1].max(0.0);
    }
    let n = clean.len();
    if t >= clean[n - 1][0] {
        return clean[n - 1][1].max(0.0);
    }
    let d: Vec<f32> = (0..n - 1).map(|i| (clean[i + 1][1] - clean[i][1]) / (clean[i + 1][0] - clean[i][0])).collect();
    let mut m = vec![0.0f32; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for i in 1..n - 1 {
        m[i] = if d[i - 1] * d[i] <= 0.0 { 0.0 } else { 0.5 * (d[i - 1] + d[i]) };
    }
    for i in 0..n - 1 {
        if d[i].abs() < 1e-9 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
            continue;
        }
        let (a, b) = (m[i] / d[i], m[i + 1] / d[i]);
        let s = a * a + b * b;
        if s > 9.0 {
            let k = 3.0 / s.sqrt();
            m[i] = k * a * d[i];
            m[i + 1] = k * b * d[i];
        }
    }
    let i = clean.partition_point(|p| p[0] <= t).clamp(1, n - 1) - 1;
    let h = (clean[i + 1][0] - clean[i][0]).max(1e-7);
    let u = ((t - clean[i][0]) / h).clamp(0.0, 1.0);
    let u2 = u * u;
    let u3 = u2 * u;
    let y = (2.0 * u3 - 3.0 * u2 + 1.0) * clean[i][1]
        + (u3 - 2.0 * u2 + u) * h * m[i]
        + (-2.0 * u3 + 3.0 * u2) * clean[i + 1][1]
        + (u3 - u2) * h * m[i + 1];
    y.max(0.0)
}

/// The graph's edges: the faces' edges, or the vertex chain when there are no faces (sorted, unique).
pub fn graph_edges(m: &Mesh) -> Vec<(usize, usize)> {
    let mut edges: HashSet<(usize, usize)> = HashSet::new();
    for f in &m.faces {
        let (s, n) = (f.start as usize, f.len as usize);
        for k in 0..n {
            let a = m.corner_vert[s + k] as usize;
            let b = m.corner_vert[s + (k + 1) % n] as usize;
            if a != b {
                edges.insert(if a < b { (a, b) } else { (b, a) });
            }
        }
    }
    if edges.is_empty() {
        for i in 0..m.pos.len().saturating_sub(1) {
            edges.insert((i, i + 1));
        }
    }
    let mut v: Vec<(usize, usize)> = edges.into_iter().filter(|&(a, b)| m.pos[a].distance(m.pos[b]) > 1e-6).collect();
    v.sort_unstable();
    v
}

fn perp(t: Vec3) -> Vec3 {
    let a = if t.x.abs() < 0.6 { Vec3::X } else if t.y.abs() < 0.6 { Vec3::Y } else { Vec3::Z };
    (a - t * a.dot(t)).normalize()
}

struct Out {
    m: Mesh,
}

impl Out {
    fn vert(&mut self, p: Vec3) -> u32 {
        self.m.pos.push(p);
        self.m.gen.push(p);
        (self.m.pos.len() - 1) as u32
    }
    /// A face oriented so its normal points along `out`.
    fn face(&mut self, mut vs: Vec<u32>, mut uv: Vec<Vec2>, out: Vec3, smooth: bool) {
        let n = newell(&self.m.pos, &vs);
        if n.dot(out) < 0.0 {
            vs.reverse();
            uv.reverse();
        }
        let nrm = vec![Vec3::ZERO; vs.len()];
        self.m.add_face(&vs, &uv, &nrm, 0, smooth);
    }
}

fn newell(pos: &[Vec3], vs: &[u32]) -> Vec3 {
    let mut n = Vec3::ZERO;
    for k in 0..vs.len() {
        let (a, b) = (pos[vs[k] as usize], pos[vs[(k + 1) % vs.len()] as usize]);
        n += Vec3::new((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y));
    }
    n
}

/// A chain of graph nodes: its ends are branch points or free ends; `closed` for a loop of degree-2 nodes.
struct Chain {
    nodes: Vec<usize>,
    closed: bool,
}

fn chains(n: usize, edges: &[(usize, usize)]) -> (Vec<Vec<usize>>, Vec<Chain>) {
    let mut adj = vec![Vec::new(); n];
    for &(a, b) in edges {
        adj[a].push(b);
        adj[b].push(a);
    }
    adj.iter_mut().for_each(|v| v.sort_unstable());
    let mut used: HashSet<(usize, usize)> = HashSet::new();
    let key = |a: usize, b: usize| if a < b { (a, b) } else { (b, a) };
    let mut out = Vec::new();
    for s in 0..n {
        if adj[s].len() == 2 || adj[s].is_empty() {
            continue;
        }
        for &nb in &adj[s] {
            if used.contains(&key(s, nb)) {
                continue;
            }
            let mut path = vec![s, nb];
            used.insert(key(s, nb));
            let (mut prev, mut cur) = (s, nb);
            while adj[cur].len() == 2 {
                let next = if adj[cur][0] == prev { adj[cur][1] } else { adj[cur][0] };
                if used.contains(&key(cur, next)) {
                    break;
                }
                used.insert(key(cur, next));
                path.push(next);
                prev = cur;
                cur = next;
            }
            out.push(Chain { nodes: path, closed: false });
        }
    }
    // loops made only of degree-2 nodes
    for s in 0..n {
        for &nb in &adj[s] {
            if used.contains(&key(s, nb)) {
                continue;
            }
            let mut path = vec![s];
            let (mut prev, mut cur) = (s, nb);
            used.insert(key(s, nb));
            while cur != s {
                path.push(cur);
                let next = if adj[cur][0] == prev { adj[cur][1] } else { adj[cur][0] };
                used.insert(key(cur, next));
                prev = cur;
                cur = next;
            }
            out.push(Chain { nodes: path, closed: true });
        }
    }
    (adj, out)
}

/// Builds the ring surface. `sides` is rounded up to an even number (≥ 4) so caps close with quads.
pub fn tube_rings(m: &Mesh, radius: f32, radii: &[f32], sides: usize, smooth: bool) -> (Mesh, Vec<String>) {
    let k = (sides.max(4) + 1) / 2 * 2;
    let edges = graph_edges(m);
    let mut warns = Vec::new();
    if edges.is_empty() {
        return (m.clone(), warns);
    }
    let n = m.pos.len();
    let pos = &m.pos;
    let r_of = |i: usize| radii.get(i).copied().unwrap_or(radius).max(1e-4);
    let (adj, chains) = chains(n, &edges);
    // branch points: how far each incident tube stops so that every end ring sits on one sphere
    // (cut distance, ring radius there)
    let mut cut: HashMap<usize, (f32, f32)> = HashMap::new();
    for v in 0..n {
        if adj[v].len() < 3 {
            continue;
        }
        let rn = r_of(v);
        let dirs: Vec<Vec3> = adj[v].iter().map(|&u| (pos[u] - pos[v]).normalize()).collect();
        let mut theta = std::f32::consts::PI;
        for a in 0..dirs.len() {
            for b in a + 1..dirs.len() {
                theta = theta.min(dirs[a].angle_between(dirs[b]));
            }
        }
        // rings of radius r at distance c stay apart when c ≥ r / tan(θ/2) (θ: the narrowest pair of branches)
        let tan = (theta * 0.5).tan().max(1e-3);
        let shortest = adj[v].iter().map(|&u| pos[u].distance(pos[v])).fold(f32::MAX, f32::min);
        let mut r = rn;
        let mut c = (r * 1.2).max(r / tan * 1.15);
        if c > shortest * 0.45 {
            // no room on the edges: the tubes narrow into the junction instead
            c = shortest * 0.45;
            r = (c * tan / 1.15).min(c / 1.2);
            warns.push(format!("tube_graph: the branches at vertex {v} are close in angle; their tubes narrow to {r:.3} m at the junction"));
        }
        cut.insert(v, (c, r));
    }
    let mut o = Out { m: Mesh::default() };
    // end rings at each branch point: (node, ring vertex ids)
    let mut ends: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let ring_dir = |j: usize| (std::f32::consts::TAU * j as f32 / k as f32).sin_cos();
    for ch in &chains {
        let nodes = &ch.nodes;
        let mut pts: Vec<Vec3> = nodes.iter().map(|&i| pos[i]).collect();
        let mut rad: Vec<f32> = nodes.iter().map(|&i| r_of(i)).collect();
        if ch.closed {
            pts.push(pts[0]);
            rad.push(rad[0]);
        }
        let mut cum = vec![0.0f32];
        for w in pts.windows(2) {
            cum.push(cum.last().unwrap() + w[0].distance(w[1]));
        }
        let total = *cum.last().unwrap();
        let first = nodes[0];
        let last = if ch.closed { nodes[0] } else { *nodes.last().unwrap() };
        let s0 = if ch.closed { 0.0 } else { cut.get(&first).map(|x| x.0).unwrap_or(0.0) };
        let s1 = if ch.closed { total } else { total - cut.get(&last).map(|x| x.0).unwrap_or(0.0) };
        if s1 <= s0 + 1e-6 {
            warns.push(format!("tube_graph: the edge chain from vertex {first} to {last} is shorter than its junctions (skipped)"));
            continue;
        }
        // stations: every node inside (s0, s1) plus even subdivisions about one ring spacing apart
        let at = |s: f32| -> (Vec3, f32, Vec3) {
            let j = cum.partition_point(|&c| c <= s).clamp(1, cum.len() - 1) - 1;
            let u = ((s - cum[j]) / (cum[j + 1] - cum[j]).max(1e-9)).clamp(0.0, 1.0);
            let dir = (pts[j + 1] - pts[j]).normalize();
            (pts[j].lerp(pts[j + 1], u), rad[j] + (rad[j + 1] - rad[j]) * u, dir)
        };
        let mut st: Vec<(Vec3, f32, Vec3, f32)> = Vec::new();
        let mut marks: Vec<f32> = vec![s0];
        for j in 0..pts.len() - 1 {
            let (a, b) = (cum[j].max(s0), cum[j + 1].min(s1));
            if b <= a {
                continue;
            }
            let r = rad[j].max(rad[j + 1]);
            let steps = (((b - a) / (std::f32::consts::TAU * r / k as f32)).ceil() as usize).max(1);
            for q in 1..=steps {
                marks.push(a + (b - a) * q as f32 / steps as f32);
            }
        }
        marks.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        for &s in &marks {
            let (p, r, mut t) = at(s);
            // at an inner node: the bisector of its two edges
            if let Some(j) = cum.iter().position(|&c| (c - s).abs() < 1e-6) {
                if j > 0 && j + 1 < pts.len() {
                    t = ((pts[j] - pts[j - 1]).normalize() + (pts[j + 1] - pts[j]).normalize()).normalize_or(t);
                } else if ch.closed && (j == 0 || j + 1 == pts.len()) {
                    let m = pts.len() - 1;
                    t = ((pts[m] - pts[m - 1]).normalize() + (pts[1] - pts[0]).normalize()).normalize_or(t);
                }
            }
            st.push((p, r, t, s));
        }
        if ch.closed {
            st.pop(); // the last station is the first one again
        } else {
            // junction rings: the radius chosen for their branch point
            if let Some(&(_, r)) = cut.get(&first) {
                st[0].1 = r;
            }
            if let Some(&(_, r)) = cut.get(&last) {
                st.last_mut().unwrap().1 = r;
            }
        }
        // parallel-transported frames
        let mut nrm = vec![perp(st[0].2)];
        for i in 1..st.len() {
            let q = Quat::from_rotation_arc(st[i - 1].2, st[i].2);
            let v = q * nrm[i - 1];
            nrm.push((v - st[i].2 * v.dot(st[i].2)).normalize_or(perp(st[i].2)));
        }
        if ch.closed {
            // holonomy: the frame carried around the loop comes back rotated; spread the correction
            let q = Quat::from_rotation_arc(st[st.len() - 1].2, st[0].2);
            let back = q * nrm[st.len() - 1];
            let t0 = st[0].2;
            let ang = nrm[0].cross(back).dot(t0).atan2(nrm[0].dot(back));
            let nn = st.len() as f32;
            for (i, v) in nrm.iter_mut().enumerate() {
                *v = Quat::from_axis_angle(st[i].2, -ang * (i as f32 + 1.0) / nn) * *v;
            }
        }
        // rings
        let mut rings: Vec<Vec<u32>> = Vec::new();
        for (i, (p, r, t, _)) in st.iter().enumerate() {
            let b = t.cross(nrm[i]);
            rings.push((0..k).map(|j| {
                let (s, c) = ring_dir(j);
                o.vert(*p + (nrm[i] * c + b * s) * *r)
            }).collect());
        }
        let around = |i: usize, j: usize, o: &Out| -> Vec3 { (o.m.pos[rings[i][j] as usize] - st[i].0).normalize_or_zero() };
        let pairs = if ch.closed { rings.len() } else { rings.len() - 1 };
        for i in 0..pairs {
            let i2 = (i + 1) % rings.len();
            let (v0, v1) = (st[i].3 / (std::f32::consts::TAU * st[i].1), st[i2].3 / (std::f32::consts::TAU * st[i2].1));
            for j in 0..k {
                let j2 = (j + 1) % k;
                let vs = vec![rings[i][j], rings[i2][j], rings[i2][j2], rings[i][j2]];
                let uv = vec![Vec2::new(j as f32 / k as f32, v0), Vec2::new(j as f32 / k as f32, v1), Vec2::new((j + 1) as f32 / k as f32, v1), Vec2::new((j + 1) as f32 / k as f32, v0)];
                let out = around(i, j, &o) + around(i, j2, &o);
                o.face(vs, uv, out, smooth);
            }
        }
        if ch.closed {
            continue;
        }
        // ends: caps on free ends, rings handed to the junctions
        for (end, ri, sign) in [(first, 0usize, -1.0f32), (last, rings.len() - 1, 1.0)] {
            if adj[end].len() >= 3 {
                ends.entry(end).or_default().push(rings[ri].clone());
                continue;
            }
            let (p, r, t, _) = st[ri];
            let b = t.cross(nrm[ri]);
            let mut prev = rings[ri].clone();
            for a in [30f32, 60.0] {
                let (sa, ca) = a.to_radians().sin_cos();
                let c = p + t * (sign * r * sa);
                let ring: Vec<u32> = (0..k).map(|j| {
                    let (s, cc) = ring_dir(j);
                    o.vert(c + (nrm[ri] * cc + b * s) * (r * ca))
                }).collect();
                for j in 0..k {
                    let j2 = (j + 1) % k;
                    let out = (o.m.pos[prev[j] as usize] - p).normalize_or_zero() + t * sign;
                    o.face(vec![prev[j], ring[j], ring[j2], prev[j2]], vec![Vec2::ZERO; 4], out, smooth);
                }
                prev = ring;
            }
            // close the last ring with a zipper of quads
            for i in 0..k / 2 - 1 {
                let vs = vec![prev[i], prev[i + 1], prev[k - 2 - i], prev[k - 1 - i]];
                o.face(vs, vec![Vec2::ZERO; 4], t * sign, smooth);
            }
        }
    }
    // junctions: convex hull of the end rings around each branch point
    let mut keys: Vec<usize> = ends.keys().copied().collect();
    keys.sort_unstable();
    for v in keys {
        let rings = &ends[&v];
        let c = pos[v];
        let ids: Vec<u32> = rings.iter().flatten().copied().collect();
        let ring_of: HashMap<u32, usize> = rings.iter().enumerate().flat_map(|(ri, r)| r.iter().map(move |&x| (x, ri))).collect();
        let p = |i: u32| o.m.pos[i as usize];
        let scale = ids.iter().map(|&i| p(i).distance(c)).fold(0.0f32, f32::max).max(1e-6);
        let eps = scale * 1e-4;
        let mut seen: HashSet<Vec<u32>> = HashSet::new();
        let mut tris: Vec<Vec<u32>> = Vec::new();
        let mut polys: Vec<Vec<u32>> = Vec::new();
        let nn = ids.len();
        for a in 0..nn {
            for b in a + 1..nn {
                for d in b + 1..nn {
                    let (pa, pb, pd) = (p(ids[a]), p(ids[b]), p(ids[d]));
                    let mut nv = (pb - pa).cross(pd - pa);
                    if nv.length() < eps * eps {
                        continue;
                    }
                    nv = nv.normalize();
                    if nv.dot(pa - c) < 0.0 {
                        nv = -nv;
                    }
                    let mut on: Vec<u32> = Vec::new();
                    let mut ok = true;
                    for &q in &ids {
                        let dd = nv.dot(p(q) - pa);
                        if dd > eps {
                            ok = false;
                            break;
                        }
                        if dd.abs() <= eps {
                            on.push(q);
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let mut key = on.clone();
                    key.sort_unstable();
                    if !seen.insert(key) {
                        continue;
                    }
                    // a ring's own plane is where its tube comes in
                    let r0 = ring_of[&on[0]];
                    if on.iter().all(|q| ring_of[q] == r0) {
                        continue;
                    }
                    // order the coplanar points around their centroid
                    let cen = on.iter().fold(Vec3::ZERO, |s, &q| s + p(q)) / on.len() as f32;
                    let ax = (p(on[0]) - cen).normalize_or(perp(nv));
                    let ay = nv.cross(ax);
                    on.sort_by(|&x, &y| {
                        let (dx, dy) = (p(x) - cen, p(y) - cen);
                        dy.dot(ay).atan2(dy.dot(ax)).total_cmp(&dx.dot(ay).atan2(dx.dot(ax))).reverse()
                    });
                    match on.len() {
                        3 => tris.push(on),
                        4 => polys.push(on),
                        _ => {
                            for t in 1..on.len() - 1 {
                                tris.push(vec![on[0], on[t], on[t + 1]]);
                            }
                        }
                    }
                }
            }
        }
        // pair nearly flat neighbor triangles into quads (sharing an edge that is not a ring edge)
        let mut used = vec![false; tris.len()];
        let mut edge_tris: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (ti, t) in tris.iter().enumerate() {
            for e in 0..3 {
                let (x, y) = (t[e], t[(e + 1) % 3]);
                edge_tris.entry(if x < y { (x, y) } else { (y, x) }).or_default().push(ti);
            }
        }
        let tnorm = |t: &Vec<u32>| (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).normalize_or_zero();
        let mut ekeys: Vec<(u32, u32)> = edge_tris.keys().copied().collect();
        ekeys.sort_unstable();
        let mut cands: Vec<(f32, usize, usize, (u32, u32))> = Vec::new();
        for e in ekeys {
            let ts = &edge_tris[&e];
            if ts.len() != 2 || ring_of[&e.0] == ring_of[&e.1] {
                continue;
            }
            // the hull triangles are not yet consistently oriented: compare their planes, not their sides
            let a = tnorm(&tris[ts[0]]).angle_between(tnorm(&tris[ts[1]]));
            let ang = a.min(std::f32::consts::PI - a);
            if ang.is_finite() && ang < 25f32.to_radians() {
                cands.push((ang, ts[0], ts[1], e));
            }
        }
        cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, ta, tb, e) in cands {
            if used[ta] || used[tb] {
                continue;
            }
            let other = |t: &Vec<u32>| *t.iter().find(|&&x| x != e.0 && x != e.1).unwrap();
            let (oa, ob) = (other(&tris[ta]), other(&tris[tb]));
            let q = vec![oa, e.0, ob, e.1];
            // convex quad only
            let n0 = newell(&o.m.pos, &q);
            let turn: Vec<f32> = (0..4)
                .map(|i| {
                    let (a, b, cc) = (p(q[i]), p(q[(i + 1) % 4]), p(q[(i + 3) % 4]));
                    (b - a).cross(cc - a).dot(n0)
                })
                .collect();
            let convex = turn.iter().all(|x| *x > 0.0) || turn.iter().all(|x| *x < 0.0);
            if !convex {
                continue;
            }
            used[ta] = true;
            used[tb] = true;
            polys.push(q);
        }
        for (ti, t) in tris.into_iter().enumerate() {
            if !used[ti] {
                polys.push(t);
            }
        }
        let outs: Vec<Vec3> = polys.iter().map(|f| f.iter().fold(Vec3::ZERO, |s, &q| s + p(q)) / f.len() as f32 - c).collect();
        for (f, out) in polys.into_iter().zip(outs) {
            let n = f.len();
            o.face(f, vec![Vec2::ZERO; n], out, smooth);
        }
    }
    let mut out = o.m;
    out.recompute_normals(None);
    (out, warns)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(points: &[[f32; 3]], edges: &[[u32; 2]]) -> Mesh {
        let mut g = Mesh::default();
        g.pos = points.iter().map(|p| Vec3::from(*p)).collect();
        g.gen = g.pos.clone();
        for e in edges {
            let start = g.corner_vert.len() as u32;
            for v in e {
                g.corner_vert.push(*v);
                g.corner_uv.push(Vec2::ZERO);
                g.corner_nrm.push(Vec3::Z);
            }
            g.faces.push(crate::mesh::Face { start, len: 2, mat: 0, smooth: false });
        }
        g
    }

    /// Every edge shared by exactly two faces, in opposite directions (closed and consistently oriented).
    fn watertight(m: &Mesh) -> bool {
        let mut e: HashMap<(u32, u32), i32> = HashMap::new();
        for f in &m.faces {
            let (s, n) = (f.start as usize, f.len as usize);
            for k in 0..n {
                let (a, b) = (m.corner_vert[s + k], m.corner_vert[s + (k + 1) % n]);
                *e.entry((a, b)).or_default() += 1;
            }
        }
        e.iter().all(|(&(a, b), &c)| c == 1 && e.get(&(b, a)) == Some(&1))
    }

    fn volume(m: &Mesh) -> f32 {
        let mut v = 0.0;
        for f in &m.faces {
            let c: Vec<Vec3> = (0..f.len as usize).map(|k| m.pos[m.corner_vert[f.start as usize + k] as usize]).collect();
            for t in 1..c.len() - 1 {
                v += c[0].dot(c[t].cross(c[t + 1])) / 6.0;
            }
        }
        v
    }

    #[test]
    fn a_y_branch_is_closed_outward_and_mostly_quads_along_the_edges() {
        let g = graph(&[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.0, 1.6], [-0.6, 0.0, 1.6]], &[[0, 1], [1, 2], [1, 3]]);
        let (t, w) = tube_rings(&g, 0.1, &[], 12, true);
        assert!(w.is_empty(), "{w:?}");
        assert!(watertight(&t), "closed, consistently oriented");
        assert!(volume(&t) > 0.0, "normals point outward");
        let quads = t.faces.iter().filter(|f| f.len == 4).count();
        assert!(quads as f32 / t.faces.len() as f32 > 0.85, "{quads} of {}", t.faces.len());
        // the tube surface stays at its radius from the trunk axis
        let trunk: Vec<f32> = t.pos.iter().filter(|p| p.z > 0.2 && p.z < 0.6).map(|p| Vec2::new(p.x, p.y).length()).collect();
        assert!(!trunk.is_empty() && trunk.iter().all(|r| (r - 0.1).abs() < 1e-4), "{trunk:?}");
    }

    #[test]
    fn narrow_branch_angles_still_close() {
        // five branches, two of them 22° apart, with short edges: the tubes narrow into the junction
        let g = graph(
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.0, 1.6], [-0.5, 0.2, 1.7], [0.0, 0.0, 1.9], [0.1, -0.5, 1.3]],
            &[[0, 1], [1, 2], [1, 3], [1, 4], [1, 5]],
        );
        for sides in [8, 12, 16] {
            let (t, w) = tube_rings(&g, 0.08, &[0.16, 0.12, 0.06, 0.06, 0.07, 0.04], sides, true);
            assert!(watertight(&t), "sides {sides}");
            assert!(volume(&t) > 0.0);
            assert!(w.iter().all(|x| x.contains("narrow")), "{w:?}");
        }
    }

    #[test]
    fn a_closed_loop_has_no_caps_and_no_twist() {
        let pts: Vec<[f32; 3]> = (0..8).map(|i| {
            let a = i as f32 / 8.0 * std::f32::consts::TAU;
            [a.cos(), a.sin(), 0.0]
        }).collect();
        let e: Vec<[u32; 2]> = (0..8).map(|i| [i as u32, ((i + 1) % 8) as u32]).collect();
        let (t, _) = tube_rings(&graph(&pts, &e), 0.15, &[], 8, true);
        assert!(watertight(&t));
        assert!(t.faces.iter().all(|f| f.len == 4), "a torus is all quads");
        assert!(volume(&t) > 0.0);
    }

    #[test]
    fn a_four_way_cross_and_tapered_radii() {
        let g = graph(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], &[[0, 1], [0, 2], [0, 3], [0, 4]]);
        let (t, _) = tube_rings(&g, 0.1, &[0.15, 0.05], 16, true);
        assert!(watertight(&t));
        assert!(volume(&t) > 0.0);
        // the tip at x = 1 tapers to 0.05
        let tip: f32 = t.pos.iter().filter(|p| (p.x - 1.0).abs() < 1e-4).map(|p| Vec2::new(p.y, p.z).length()).fold(0.0, f32::max);
        assert!((tip - 0.05).abs() < 1e-3, "{tip}");
    }

    #[test]
    fn eval_widths_interpolates_smoothly_without_overshoot() {
        assert_eq!(eval_widths(&[], 0.5), 1.0);
        let w = [[0.0, 0.2], [0.5, 2.0], [1.0, 0.2]];
        assert!((eval_widths(&w, 0.0) - 0.2).abs() < 1e-5);
        assert!((eval_widths(&w, 0.5) - 2.0).abs() < 1e-5);
        assert!((eval_widths(&w, 1.0) - 0.2).abs() < 1e-5);
        let q = eval_widths(&w, 0.25);
        assert!(q > 0.2 && q < 2.0, "quarter={q}");
        // Unsorted points produce the same result and never overshoot the peak
        let unsorted = [[1.0, 0.2], [0.0, 0.2], [0.5, 2.0]];
        for k in 0..=40 {
            let t = k as f32 / 40.0;
            let v = eval_widths(&unsorted, t);
            assert!((v - eval_widths(&w, t)).abs() < 1e-5);
            assert!(v >= 0.2 - 1e-5 && v <= 2.0 + 1e-5, "t={t} v={v}");
        }
    }
}
