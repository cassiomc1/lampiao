//! `bevel` modifier: bevels edges by dihedral angle or bevel weight,
//! with multiple segments, a superellipse profile (`profile`), `clamp_overlap` and manifold closing of the corners.

use crate::mesh::{ekey, Face, Mesh};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

pub struct BevelOpts {
    pub width: f32,
    pub segments: u32,
    pub profile: f32,
    pub angle: f32,
    pub clamp_overlap: bool,
    pub smooth: Option<bool>,
    /// optional semantic selector ("top", "bottom", "sides", "vertical", "top_rim", "bottom_rim", "outer_rim")
    pub selector: Option<String>,
}

/// Point on the superellipse curve between `a0` (t = 0) and `a1` (t = 1) with the original corner at `p`.
/// `profile`: 0.25 = straight chamfer, 0.5 = circular arc, 1.0 = sharp corner, < 0.25 = concave.
fn superellipse(p: Vec3, a0: Vec3, a1: Vec3, t: f32, profile: f32) -> Vec3 {
    let th = t.clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2;
    let e = -(profile.clamp(0.05, 1.0)).log2();
    let x = th.cos().max(0.0).powf(e);
    let y = th.sin().max(0.0).powf(e);
    p + (x - 1.0) * (p - a1) + (y - 1.0) * (p - a0)
}

fn face_normal(m: &Mesh, f: usize) -> Vec3 {
    let r = m.face_corners(f);
    let mut n = Vec3::ZERO;
    for i in 0..r.len() {
        let a = m.pos[m.corner_vert[r.start + i] as usize];
        let b = m.pos[m.corner_vert[r.start + (i + 1) % r.len()] as usize];
        n += a.cross(b);
    }
    n.normalize_or_zero()
}

pub fn bevel(m: &Mesh, opts: &BevelOpts) -> Mesh {
    let width = opts.width.max(0.0);
    let segs = opts.segments.max(1) as usize;
    if width <= 1e-7 || m.faces.is_empty() {
        return m.clone();
    }
    let topo = m.topo();
    let nf = m.faces.len();
    let nv = m.pos.len();
    let ne = topo.edges.len();
    let f_nrm: Vec<Vec3> = (0..nf).map(|f| face_normal(m, f)).collect();

    // 1. Selection of beveled edges (only manifold edges with 2 faces)
    let sel_edges = opts
        .selector
        .as_deref()
        .and_then(|s| crate::place::Selector::parse(s).ok())
        .map(|sel| crate::place::select_edges(m, sel));
    let mut edge_w = vec![0.0f32; ne];
    let mut any_bev = false;
    for e in 0..ne {
        let cs = &topo.edge_corners[e];
        if cs.len() != 2 {
            continue;
        }
        let (a, b) = topo.edges[e];
        if let Some(ref set) = sel_edges {
            if !set.contains(&ekey(a, b)) {
                continue;
            }
        }
        let ed = m.edges.get(&ekey(a, b)).copied().unwrap_or_default();
        let f0 = topo.corner_face[cs[0] as usize] as usize;
        let f1 = topo.corner_face[cs[1] as usize] as usize;
        let cos_a = f_nrm[f0].dot(f_nrm[f1]).clamp(-1.0, 1.0);
        let dih = cos_a.acos();
        let w = if ed.bevel > 0.0 {
            width * ed.bevel
        } else if opts.angle <= 0.0 || dih >= opts.angle {
            width
        } else {
            0.0
        };
        if w > 1e-7 {
            edge_w[e] = w;
            any_bev = true;
        }
    }
    if !any_bev {
        return m.clone();
    }

    // 2. Clamp overlap: limits each edge's width by the shortest neighbouring edge on the adjacent faces
    if opts.clamp_overlap {
        let mut v_min_len = vec![f32::MAX; nv];
        for &(a, b) in &topo.edges {
            let l = (m.pos[a as usize] - m.pos[b as usize]).length();
            if l > 1e-6 {
                v_min_len[a as usize] = v_min_len[a as usize].min(l);
                v_min_len[b as usize] = v_min_len[b as usize].min(l);
            }
        }
        for e in 0..ne {
            if edge_w[e] > 0.0 {
                let (a, b) = topo.edges[e];
                let lim = 0.48 * v_min_len[a as usize].min(v_min_len[b as usize]);
                if lim.is_finite() {
                    edge_w[e] = edge_w[e].min(lim);
                }
            }
        }
    }

    // count how many beveled edges meet at each vertex
    let mut v_bev_deg = vec![0usize; nv];
    for e in 0..ne {
        if edge_w[e] > 0.0 {
            let (a, b) = topo.edges[e];
            v_bev_deg[a as usize] += 1;
            v_bev_deg[b as usize] += 1;
        }
    }

    // 3. New mesh: vertices and corners offset per face
    let mut out = Mesh::default();
    let mut push_vert = |p: Vec3, g: Vec3| -> u32 {
        let id = out.pos.len() as u32;
        out.pos.push(p);
        out.gen.push(g);
        id
    };

    // vertices not touched by any beveled edge keep a single shared vertex
    let mut untouched_v: Vec<Option<u32>> = vec![None; nv];
    for v in 0..nv {
        if v_bev_deg[v] == 0 {
            let g = m.gen.get(v).copied().unwrap_or(Vec3::ZERO);
            untouched_v[v] = Some(push_vert(m.pos[v], g));
        }
    }

    // for each original corner c, store the corresponding offset vertex on face f
    let nc = m.corner_vert.len();
    let mut corner_new_v = vec![0u32; nc];
    let mut corner_new_uv = vec![Vec2::ZERO; nc];

    for f in 0..nf {
        let r = m.face_corners(f);
        let k = r.len();
        let fnrm = f_nrm[f];
        // face center and bbox for a safety clamp
        let mut f_center = Vec3::ZERO;
        for i in 0..k {
            f_center += m.pos[m.corner_vert[r.start + i] as usize];
        }
        f_center /= k as f32;

        for i in 0..k {
            let c = r.start + i;
            let c_prev = r.start + (i + k - 1) % k;
            let c_next = r.start + (i + 1) % k;
            let v = m.corner_vert[c] as usize;
            let v_prev = m.corner_vert[c_prev] as usize;
            let v_next = m.corner_vert[c_next] as usize;
            let p = m.pos[v];
            let g = m.gen.get(v).copied().unwrap_or(Vec3::ZERO);
            let uv = m.corner_uv[c];

            if let Some(id) = untouched_v[v] {
                corner_new_v[c] = id;
                corner_new_uv[c] = uv;
                continue;
            }

            let e_prev = topo.corner_edge[c_prev];
            let e_next = topo.corner_edge[c];
            let w_prev = if (e_prev as usize) < ne { edge_w[e_prev as usize] } else { 0.0 };
            let w_next = if (e_next as usize) < ne { edge_w[e_next as usize] } else { 0.0 };

            let d_prev = m.pos[v_prev] - p;
            let d_next = m.pos[v_next] - p;
            let l_prev = d_prev.length().max(1e-6);
            let l_next = d_next.length().max(1e-6);
            let u_prev = d_prev / l_prev;
            let u_next = d_next / l_next;

            // inward normals of the face perpendicular to the edges
            let in_prev = fnrm.cross(-u_prev).normalize_or_zero();
            let in_next = fnrm.cross(u_next).normalize_or_zero();

            let offset = if w_prev > 0.0 && w_next > 0.0 {
                // intersection of the two offset lines: (offset · in_prev = w_prev) and (offset · in_next = w_next)
                // solved in the (u_prev, u_next) plane or via a 2x2 system in (in_prev, in_next)
                let a = in_prev.dot(in_prev);
                let b = in_prev.dot(in_next);
                let d_ = in_next.dot(in_next);
                let det = a * d_ - b * b;
                if det.abs() > 1e-6 {
                    let c1 = (w_prev * d_ - w_next * b) / det;
                    let c2 = (a * w_next - b * w_prev) / det;
                    in_prev * c1 + in_next * c2
                } else {
                    in_prev * w_prev.max(w_next)
                }
            } else if w_prev > 0.0 {
                // slide along the non-beveled edge `u_next`
                let s = u_next.dot(in_prev).max(0.2);
                u_next * (w_prev / s).min(l_next * 0.48)
            } else if w_next > 0.0 {
                // slide along the non-beveled edge `u_prev`
                let s = u_prev.dot(in_next).max(0.2);
                u_prev * (w_next / s).min(l_prev * 0.48)
            } else {
                // both non-beveled, but the vertex has another beveled edge on another face: stays at the vertex
                Vec3::ZERO
            };

            let new_p = p + offset;
            // approximate interpolation of UV and gen along u_prev and u_next
            let alpha_p = (offset.dot(u_prev) / l_prev).clamp(0.0, 0.49);
            let alpha_n = (offset.dot(u_next) / l_next).clamp(0.0, 0.49);
            let uv_p = m.corner_uv[c_prev];
            let uv_n = m.corner_uv[c_next];
            let new_uv = uv + (uv_p - uv) * alpha_p + (uv_n - uv) * alpha_n;
            let g_p = m.gen.get(v_prev).copied().unwrap_or(g);
            let g_n = m.gen.get(v_next).copied().unwrap_or(g);
            let new_g = g + (g_p - g) * alpha_p + (g_n - g) * alpha_n;

            corner_new_v[c] = push_vert(new_p, new_g);
            corner_new_uv[c] = new_uv;
        }
    }

    // helper to add a face to the output mesh
    let mut add_face = |verts: &[u32], uvs: &[Vec2], mat: u32, smooth: bool| {
        if verts.len() < 3 {
            return;
        }
        // remove consecutive duplicate vertices
        let mut fv = Vec::with_capacity(verts.len());
        let mut fu = Vec::with_capacity(verts.len());
        for i in 0..verts.len() {
            let prev = if i == 0 { verts[verts.len() - 1] } else { verts[i - 1] };
            if verts[i] != prev {
                fv.push(verts[i]);
                fu.push(uvs[i]);
            }
        }
        if fv.len() < 3 {
            return;
        }
        let start = out.corner_vert.len() as u32;
        out.corner_vert.extend_from_slice(&fv);
        out.corner_uv.extend_from_slice(&fu);
        out.corner_nrm.resize(out.corner_vert.len(), Vec3::Z);
        out.faces.push(Face { start, len: fv.len() as u32, mat, smooth });
    };

    // add all the original faces (shrunk)
    for f in 0..nf {
        let r = m.face_corners(f);
        let fv: Vec<u32> = r.clone().map(|c| corner_new_v[c]).collect();
        let fu: Vec<Vec2> = r.map(|c| corner_new_uv[c]).collect();
        add_face(&fv, &fu, m.faces[f].mat, m.faces[f].smooth);
    }

    // 4. Profile chains per (beveled edge, end):
    // For each beveled edge e = (u, v) with half-edges c0 (on f0) and c1 (on f1):
    // At end `u`, the chain goes from the corner on f0 to the corner on f1 (segs + 1 vertices).
    // We store by (orig_vertex, edge_idx) -> (corner_f0, corner_f1, chain_verts, chain_uvs)
    // where the chain goes from the face on the left of the edge leaving `v` to the face on the right.
    let bev_smooth = opts.smooth.unwrap_or(segs > 1);
    // map: (v_orig, corner_out_from_v) -> chain of vertices leaving corner_new_v[c_out] up to the corner on the twin face
    let mut half_chain: HashMap<(usize, usize), (Vec<u32>, Vec<Vec2>, u32)> = HashMap::new();

    for e in 0..ne {
        if edge_w[e] <= 0.0 {
            continue;
        }
        let cs = &topo.edge_corners[e];
        let c0 = cs[0] as usize;
        let c1 = cs[1] as usize;
        let f0 = topo.corner_face[c0] as usize;
        let f1 = topo.corner_face[c1] as usize;
        let r0 = m.face_corners(f0);
        let r1 = m.face_corners(f1);
        let c0_next = if c0 + 1 == r0.end { r0.start } else { c0 + 1 };
        let c1_next = if c1 + 1 == r1.end { r1.start } else { c1 + 1 };

        // c0 goes u -> v on f0; c1 goes v -> u on f1 (on a consistently oriented mesh)
        let u = m.corner_vert[c0] as usize;
        let v = m.corner_vert[c0_next] as usize;
        // make sure the corners on f1 correspond
        let (c1_u, c1_v) = if m.corner_vert[c1] as usize == v && m.corner_vert[c1_next] as usize == u {
            (c1_next, c1)
        } else {
            (c1, c1_next)
        };

        let build_chain = |orig_v: usize, ca: usize, cb: usize, out_pos: &mut Vec<Vec3>, out_gen: &mut Vec<Vec3>| -> (Vec<u32>, Vec<Vec2>) {
            let va = corner_new_v[ca];
            let vb = corner_new_v[cb];
            let pa = out_pos[va as usize];
            let pb = out_pos[vb as usize];
            let ga = out_gen[va as usize];
            let gb = out_gen[vb as usize];
            let uva = corner_new_uv[ca];
            let uvb = corner_new_uv[cb];
            let p_orig = m.pos[orig_v];
            let mut cv = Vec::with_capacity(segs + 1);
            let mut cuv = Vec::with_capacity(segs + 1);
            cv.push(va);
            cuv.push(uva);
            for s in 1..segs {
                let t = s as f32 / segs as f32;
                let pt = superellipse(p_orig, pa, pb, t, opts.profile);
                let id = out_pos.len() as u32;
                out_pos.push(pt);
                out_gen.push(ga.lerp(gb, t));
                cv.push(id);
                cuv.push(uva.lerp(uvb, t));
            }
            cv.push(vb);
            cuv.push(uvb);
            (cv, cuv)
        };

        let (cu_v, cu_uv) = build_chain(u, c0, c1_u, &mut out.pos, &mut out.gen);
        let (cv_v, cv_uv) = build_chain(v, c0_next, c1_v, &mut out.pos, &mut out.gen);

        let mat = m.faces[f0].mat;
        // quads along the edge: c0 went u -> v on face f0, so in the bevel the edge next to f0 goes v -> u
        // (opposite orientation to f0's to keep an oriented manifold!)
        for s in 0..segs {
            add_face(
                &[cv_v[s], cu_v[s], cu_v[s + 1], cv_v[s + 1]],
                &[cv_uv[s], cu_uv[s], cu_uv[s + 1], cv_uv[s + 1]],
                mat,
                bev_smooth,
            );
        }

        // store the directed chains to close the corners at vertices u and v
        half_chain.insert((u, c0), (cu_v.clone(), cu_uv.clone(), mat));
        let mut cv_rev = cv_v.clone();
        cv_rev.reverse();
        let mut cv_uv_rev = cv_uv.clone();
        cv_uv_rev.reverse();
        half_chain.insert((v, c1_v), (cv_rev, cv_uv_rev, mat));
    }

    // 5. Vertex closing (corners where >= 2 beveled edges meet, or 1 beveled edge)
    // Group the corners incident to each original vertex
    let mut v_corners: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for c in 0..nc {
        v_corners[m.corner_vert[c] as usize].push(c);
    }

    for v in 0..nv {
        if v_bev_deg[v] == 0 {
            continue;
        }
        // Build the transition map around `v` following the fan of faces:
        // On each face f with corner c at v: the edge leaving v is `e_out = corner_edge[c]`,
        // and the edge entering v is `e_in = corner_edge[c_prev]`.
        // Crossing face f clockwise around v (seen from outside), we go from the outgoing half-edge
        // `c` to the neighbouring face through `e_in` (twin of `c_prev`, whose next corner is `c_next_face` at v).
        let inc = &v_corners[v];
        if inc.is_empty() {
            continue;
        }
        // Map corner `c` (at `v`) → next corner `c2` (at `v`) crossing the edge leaving `c` (e_out = corner_edge[c])
        let mut step_across_out: HashMap<usize, usize> = HashMap::new();
        for &c in inc {
            if let Some(tw) = topo.twin(c as u32) {
                let ft = topo.corner_face[tw as usize] as usize;
                let rt = m.face_corners(ft);
                let tw_next = if (tw as usize) + 1 == rt.end { rt.start } else { tw as usize + 1 };
                if m.corner_vert[tw_next] as usize == v {
                    step_across_out.insert(c, tw_next);
                }
            }
        }

        // Walk the cycle around `v` starting at the first incident corner
        let mut visited = vec![false; inc.len()];
        let idx_of = |c: usize| inc.iter().position(|&x| x == c);
        for start_i in 0..inc.len() {
            if visited[start_i] {
                continue;
            }
            let mut loop_v: Vec<u32> = Vec::new();
            let mut loop_uv: Vec<Vec2> = Vec::new();
            let mut mat = 0u32;
            let mut cur = inc[start_i];
            let mut closed = false;
            for _ in 0..=inc.len() {
                if let Some(ii) = idx_of(cur) {
                    if visited[ii] {
                        closed = cur == inc[start_i];
                        break;
                    }
                    visited[ii] = true;
                }
                let f_cur = topo.corner_face[cur] as usize;
                mat = m.faces[f_cur].mat;
                if let Some((ch_v, ch_uv, _)) = half_chain.get(&(v, cur)) {
                    // add all except the last (which will be the start of the next corner)
                    for j in 0..ch_v.len().saturating_sub(1) {
                        loop_v.push(ch_v[j]);
                        loop_uv.push(ch_uv[j]);
                    }
                } else {
                    loop_v.push(corner_new_v[cur]);
                    loop_uv.push(corner_new_uv[cur]);
                }
                let Some(&nxt) = step_across_out.get(&cur) else { break; };
                cur = nxt;
            }
            if !closed || loop_v.len() < 3 {
                continue;
            }
            // compute the mean normal of the faces incident to `v` to make sure the orientation points outwards
            let mut avg_n = Vec3::ZERO;
            for &c in inc {
                avg_n += f_nrm[topo.corner_face[c] as usize];
            }
            avg_n = avg_n.normalize_or_zero();

            // check the loop orientation
            let mut poly_n = Vec3::ZERO;
            for i in 0..loop_v.len() {
                let a = out.pos[loop_v[i] as usize];
                let b = out.pos[loop_v[(i + 1) % loop_v.len()] as usize];
                poly_n += a.cross(b);
            }
            if poly_n.dot(avg_n) < 0.0 {
                loop_v.reverse();
                loop_uv.reverse();
            }

            if segs == 1 || loop_v.len() <= 4 {
                add_face(&loop_v, &loop_uv, mat, bev_smooth);
            } else {
                // Close the multi-segment corner smoothly with a center vertex on the superellipse + a triangle fan
                let mut sum_p = Vec3::ZERO;
                let mut sum_g = Vec3::ZERO;
                let mut sum_uv = Vec2::ZERO;
                for i in 0..loop_v.len() {
                    sum_p += out.pos[loop_v[i] as usize];
                    sum_g += out.gen[loop_v[i] as usize];
                    sum_uv += loop_uv[i];
                }
                let inv_n = 1.0 / loop_v.len() as f32;
                let centroid = sum_p * inv_n;
                // pull the center towards the original vertex according to `profile` (spherical rounding of the corner)
                let pull = (opts.profile.clamp(0.05, 1.0) - 0.25).clamp(-0.2, 0.75) * 0.55;
                let center_p = centroid.lerp(m.pos[v], pull);
                let cid = out.pos.len() as u32;
                out.pos.push(center_p);
                out.gen.push(sum_g * inv_n);
                let cuv = sum_uv * inv_n;
                for i in 0..loop_v.len() {
                    let j = (i + 1) % loop_v.len();
                    add_face(&[loop_v[i], loop_v[j], cid], &[loop_uv[i], loop_uv[j], cuv], mat, bev_smooth);
                }
            }
        }
    }

    out.recompute_normals(None);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom;

    fn cube_mesh() -> Mesh {
        let mut m = Mesh::from_meshdata(&geom::make_box([2.0, 2.0, 2.0]));
        crate::modifiers::merge_by_distance(&mut m, 1e-5, None);
        m
    }

    #[test]
    fn bevel_cube_1_seg_is_closed_and_manifold() {
        let m = cube_mesh();
        let b = bevel(&m, &BevelOpts { width: 0.2, segments: 1, profile: 0.5, angle: 0.5, clamp_overlap: true, smooth: None, selector: None });
        // beveled cube 1 seg: 6 original faces + 12 edges + 8 corners = 26 faces, 24 vertices
        assert_eq!(b.faces.len(), 26);
        assert_eq!(b.pos.len(), 24);
        let t = b.topo();
        assert_eq!(t.boundary_edges(), 0, "must not have open edges");
        assert_eq!(t.nonmanifold_edges(), 0, "must not have non-manifold edges");
        // Euler characteristic V - E + F = 2
        assert_eq!(b.pos.len() as i32 - t.edges.len() as i32 + b.faces.len() as i32, 2);
    }

    #[test]
    fn bevel_cube_3_segs_is_rounded_and_closed() {
        let m = cube_mesh();
        let b = bevel(&m, &BevelOpts { width: 0.25, segments: 3, profile: 0.5, angle: 0.5, clamp_overlap: true, smooth: None, selector: None });
        let t = b.topo();
        assert_eq!(t.boundary_edges(), 0, "must not have open edges");
        assert_eq!(t.nonmanifold_edges(), 0, "must not have non-manifold edges");
        assert_eq!(b.pos.len() as i32 - t.edges.len() as i32 + b.faces.len() as i32, 2);
        // bounds preserved (inside [-1, 1]³)
        for p in &b.pos {
            assert!(p.x.abs() <= 1.001 && p.y.abs() <= 1.001 && p.z.abs() <= 1.001, "outside the box: {p}");
        }
    }

    #[test]
    fn bevel_clamp_overlap_avoids_inversion() {
        let m = cube_mesh();
        let b = bevel(&m, &BevelOpts { width: 5.0, segments: 2, profile: 0.5, angle: 0.5, clamp_overlap: true, smooth: None, selector: None });
        let t = b.topo();
        assert_eq!(t.boundary_edges(), 0);
        assert_eq!(t.nonmanifold_edges(), 0);
    }
}
