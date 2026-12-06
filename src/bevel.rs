//! Modificador `bevel` (item 1.3 do PLANO): chanfra arestas por ângulo diedro ou peso de bevel,
//! com múltiplos segmentos, perfil superelipse (`profile`), `clamp_overlap` e fechamento manifold dos cantos.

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
    /// seletor semântico opcional ("top", "bottom", "sides", "vertical", "top_rim", "bottom_rim", "outer_rim")
    pub selector: Option<String>,
}

/// Ponto na curva superelipse entre `a0` (t = 0) e `a1` (t = 1) com quina original em `p`.
/// `profile`: 0.25 = chanfro reto, 0.5 = arco circular, 1.0 = quina viva, < 0.25 = côncavo.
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

    // 1. Seleção de arestas chanfradas (apenas arestas manifold com 2 faces)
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

    // 2. Clamp overlap: limita a largura de cada aresta pela menor aresta vizinha nas faces adjacentes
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

    // conta quantas arestas chanfradas incidem em cada vértice
    let mut v_bev_deg = vec![0usize; nv];
    for e in 0..ne {
        if edge_w[e] > 0.0 {
            let (a, b) = topo.edges[e];
            v_bev_deg[a as usize] += 1;
            v_bev_deg[b as usize] += 1;
        }
    }

    // 3. Novo mesh: vértices e cantos deslocados por face
    let mut out = Mesh::default();
    let mut push_vert = |p: Vec3, g: Vec3| -> u32 {
        let id = out.pos.len() as u32;
        out.pos.push(p);
        out.gen.push(g);
        id
    };

    // vértices não afetados por nenhuma aresta chanfrada mantêm um único vértice compartilhado
    let mut untouched_v: Vec<Option<u32>> = vec![None; nv];
    for v in 0..nv {
        if v_bev_deg[v] == 0 {
            let g = m.gen.get(v).copied().unwrap_or(Vec3::ZERO);
            untouched_v[v] = Some(push_vert(m.pos[v], g));
        }
    }

    // para cada canto original c, guarda o vértice deslocado correspondente na face f
    let nc = m.corner_vert.len();
    let mut corner_new_v = vec![0u32; nc];
    let mut corner_new_uv = vec![Vec2::ZERO; nc];

    for f in 0..nf {
        let r = m.face_corners(f);
        let k = r.len();
        let fnrm = f_nrm[f];
        // centro e bbox da face para clamp de segurança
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

            // normais para dentro da face perpendiculares às arestas
            let in_prev = fnrm.cross(-u_prev).normalize_or_zero();
            let in_next = fnrm.cross(u_next).normalize_or_zero();

            let offset = if w_prev > 0.0 && w_next > 0.0 {
                // interseção das duas retas deslocadas: (offset · in_prev = w_prev) e (offset · in_next = w_next)
                // resolvido no plano (u_prev, u_next) ou via sistema 2x2 em (in_prev, in_next)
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
                // desliza ao longo da aresta não-chanfrada `u_next`
                let s = u_next.dot(in_prev).max(0.2);
                u_next * (w_prev / s).min(l_next * 0.48)
            } else if w_next > 0.0 {
                // desliza ao longo da aresta não-chanfrada `u_prev`
                let s = u_prev.dot(in_next).max(0.2);
                u_prev * (w_next / s).min(l_prev * 0.48)
            } else {
                // ambas não-chanfradas, mas o vértice tem outra aresta chanfrada em outra face: fica no vértice
                Vec3::ZERO
            };

            let new_p = p + offset;
            // interpolação aproximada de UV e gen ao longo de u_prev e u_next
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

    // helper para adicionar uma face ao mesh de saída
    let mut add_face = |verts: &[u32], uvs: &[Vec2], mat: u32, smooth: bool| {
        if verts.len() < 3 {
            return;
        }
        // remove vértices consecutivos duplicados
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

    // adiciona todas as faces originais (encolhidas)
    for f in 0..nf {
        let r = m.face_corners(f);
        let fv: Vec<u32> = r.clone().map(|c| corner_new_v[c]).collect();
        let fu: Vec<Vec2> = r.map(|c| corner_new_uv[c]).collect();
        add_face(&fv, &fu, m.faces[f].mat, m.faces[f].smooth);
    }

    // 4. Cadeias de perfil por (aresta chanfrada, extremidade):
    // Para cada aresta chanfrada e = (u, v) com meias-arestas c0 (em f0) e c1 (em f1):
    // Na ponta `u`, a cadeia vai do canto em f0 para o canto em f1 (segs + 1 vértices).
    // Guardamos por (vertice_orig, edge_idx) -> (canto_f0, canto_f1, chain_verts, chain_uvs)
    // onde a cadeia vai da face à esquerda da aresta saindo de `v` para a face à direita.
    let bev_smooth = opts.smooth.unwrap_or(segs > 1);
    // mapa: (v_orig, corner_out_from_v) -> cadeia de vértices saindo de corner_new_v[c_out] até o canto na face gêmea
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

        // c0 vai de u -> v em f0; c1 vai de v -> u em f1 (em malha orientada consistentemente)
        let u = m.corner_vert[c0] as usize;
        let v = m.corner_vert[c0_next] as usize;
        // garante correspondência dos cantos em f1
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
        // quads ao longo da aresta: c0 ia u -> v na face f0, então no chanfro a aresta junto a f0 vai v -> u
        // (orientação oposta à de f0 para manter manifold orientado!)
        for s in 0..segs {
            add_face(
                &[cv_v[s], cu_v[s], cu_v[s + 1], cv_v[s + 1]],
                &[cv_uv[s], cu_uv[s], cu_uv[s + 1], cv_uv[s + 1]],
                mat,
                bev_smooth,
            );
        }

        // guarda as cadeias direcionadas para o fechamento dos cantos nos vértices u e v
        half_chain.insert((u, c0), (cu_v.clone(), cu_uv.clone(), mat));
        let mut cv_rev = cv_v.clone();
        cv_rev.reverse();
        let mut cv_uv_rev = cv_uv.clone();
        cv_uv_rev.reverse();
        half_chain.insert((v, c1_v), (cv_rev, cv_uv_rev, mat));
    }

    // 5. Fechamento dos vértices (cantos onde >= 2 arestas chanfradas se encontram, ou 1 aresta chanfrada)
    // Agrupa os cantos incidentes a cada vértice original
    let mut v_corners: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for c in 0..nc {
        v_corners[m.corner_vert[c] as usize].push(c);
    }

    for v in 0..nv {
        if v_bev_deg[v] == 0 {
            continue;
        }
        // Constrói o mapa de transições ao redor de `v` seguindo o leque de faces:
        // Em cada face f com canto c em v: a aresta que sai de v é `e_out = corner_edge[c]`,
        // e a aresta que entra em v é `e_in = corner_edge[c_prev]`.
        // Atravessando a face f no sentido horário ao redor de v (olhando de fora), vamos da meia-aresta
        // de saída `c` para a face vizinha através de `e_in` (twin de `c_prev`, cujo próximo canto é `c_next_face` em v).
        let inc = &v_corners[v];
        if inc.is_empty() {
            continue;
        }
        // Mapeia canto `c` (em `v`) → próximo canto `c2` (em `v`) atravessando a aresta que sai de `c` (e_out = corner_edge[c])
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

        // Caminha no ciclo ao redor de `v` começando no primeiro canto incidente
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
                    // adiciona todos exceto o último (que será o início do próximo canto)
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
            // calcula normal média das faces incidentes a `v` para garantir orientação para fora
            let mut avg_n = Vec3::ZERO;
            for &c in inc {
                avg_n += f_nrm[topo.corner_face[c] as usize];
            }
            avg_n = avg_n.normalize_or_zero();

            // verifica orientação do loop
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
                // Fecha o canto multi-segmento suavemente com vértice central na superelipse + leque de triângulos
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
                // puxa o centro em direção ao vértice original segundo `profile` (arredondamento esférico do canto)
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
    fn bevel_cubo_1_seg_e_fechado_e_manifold() {
        let m = cube_mesh();
        let b = bevel(&m, &BevelOpts { width: 0.2, segments: 1, profile: 0.5, angle: 0.5, clamp_overlap: true, smooth: None, selector: None });
        // cubo chanfrado 1 seg: 6 faces originais + 12 arestas + 8 cantos = 26 faces, 24 vértices
        assert_eq!(b.faces.len(), 26);
        assert_eq!(b.pos.len(), 24);
        let t = b.topo();
        assert_eq!(t.boundary_edges(), 0, "não pode ter arestas abertas");
        assert_eq!(t.nonmanifold_edges(), 0, "não pode ter arestas não-manifold");
        // característica de Euler V - E + F = 2
        assert_eq!(b.pos.len() as i32 - t.edges.len() as i32 + b.faces.len() as i32, 2);
    }

    #[test]
    fn bevel_cubo_3_segs_arredondado_e_fechado() {
        let m = cube_mesh();
        let b = bevel(&m, &BevelOpts { width: 0.25, segments: 3, profile: 0.5, angle: 0.5, clamp_overlap: true, smooth: None, selector: None });
        let t = b.topo();
        assert_eq!(t.boundary_edges(), 0, "não pode ter arestas abertas");
        assert_eq!(t.nonmanifold_edges(), 0, "não pode ter arestas não-manifold");
        assert_eq!(b.pos.len() as i32 - t.edges.len() as i32 + b.faces.len() as i32, 2);
        // bounds preservados (dentro de [-1, 1]³)
        for p in &b.pos {
            assert!(p.x.abs() <= 1.001 && p.y.abs() <= 1.001 && p.z.abs() <= 1.001, "fora da caixa: {p}");
        }
    }

    #[test]
    fn bevel_clamp_overlap_evita_inversao() {
        let m = cube_mesh();
        let b = bevel(&m, &BevelOpts { width: 5.0, segments: 2, profile: 0.5, angle: 0.5, clamp_overlap: true, smooth: None, selector: None });
        let t = b.topo();
        assert_eq!(t.boundary_edges(), 0);
        assert_eq!(t.nonmanifold_edges(), 0);
    }
}
