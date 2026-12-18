//! Clean-room pure-Rust Voronoi fracture for closed polygon meshes.
//!
//! Samples `count` deterministic cell sites inside the mesh AABB, clips the mesh against
//! Voronoi bisector half-spaces using exact `f64` polygon plane clipping + oriented planar
//! cap reconstruction, optionally applies deterministic interior-face `relief` displacement
//! (vanishing on exterior seams so shards stay watertight), and returns centered watertight
//! shard meshes alongside adjacent-shard interface links for breakable `fixed` joints.

use crate::mesh::Mesh;
use anyhow::{ensure, Result};
use glam::{DVec3, Vec2, Vec3};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

fn d_frac_count() -> u32 { 8 }

/// Fracture configuration attached to an object in `scene.json`.
#[derive(Deserialize, Clone, Debug)]
pub struct FractureSpec {
    #[serde(default = "d_frac_count")]
    pub count: u32,
    #[serde(default)]
    pub seed: u32,
    /// Optional interior fracture-face relief displacement in meters (0 = flat planar cuts).
    #[serde(default)]
    pub relief: f32,
    /// Optional material name assigned to interior cut faces.
    #[serde(default)]
    pub material: Option<String>,
    /// Optional break impulse (N·s) for fixed joints connecting adjacent shards.
    #[serde(default)]
    pub break_impulse: Option<f32>,
    /// Optional break force (N) for fixed joints connecting adjacent shards.
    #[serde(default)]
    pub break_force: Option<f32>,
}

impl Default for FractureSpec {
    fn default() -> Self {
        Self {
            count: d_frac_count(),
            seed: 0,
            relief: 0.0,
            material: None,
            break_impulse: None,
            break_force: None,
        }
    }
}

/// One watertight rigid shard produced by Voronoi fracture.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct FractureShard {
    /// Shard mesh re-centered around `center` (local origin = centroid).
    pub mesh: Mesh,
    /// Centroid of the shard in the original mesh's local space.
    pub center: Vec3,
    /// Positive enclosed volume of the shard (m³).
    pub volume: f32,
    /// Original Voronoi site in the input mesh's local space.
    pub site: Vec3,
}

/// Connectivity pair between two adjacent shards that share a Voronoi bisector plane.
#[derive(Clone, Copy, Debug)]
pub struct FractureLink {
    pub a: usize,
    pub b: usize,
    /// Midpoint on the shared interface in the original mesh's local space.
    pub anchor: Vec3,
}

/// Complete output of `voronoi_fracture_mesh`.
#[derive(Clone, Debug)]
pub struct FractureResult {
    pub shards: Vec<FractureShard>,
    pub links: Vec<FractureLink>,
}

#[derive(Clone, Debug)]
struct ClipPoly {
    verts: Vec<DVec3>,
    is_cut: bool,
    /// normal of the cut plane, oriented from the lower to the higher site index of the pair that made it, so
    /// both shards of an interface see the same vector
    cut_normal: DVec3,
    /// seed shared by the two shards of an interface (relief must match on both sides)
    cut_seed: u32,
}

fn rng_f32(seed: u32, idx: u32) -> f32 {
    let mut x = seed.wrapping_add(idx.wrapping_mul(0x9E37_79B9));
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    (x & 0x00FF_FFFF) as f32 / 16_777_216.0
}

fn noise3_det(p: DVec3, seed: u32) -> f64 {
    let s = seed as f64 * 0.137;
    let a = (p.x * 11.3 + p.y * 17.7 + p.z * 7.9 + s).sin();
    let b = (p.y * 23.1 - p.z * 13.4 + p.x * 5.7 - s * 1.7).cos();
    let c = (p.z * 31.7 + p.x * 19.3 - p.y * 9.1 + s * 2.3).sin();
    (a * b * 0.6 + c * 0.4).clamp(-1.0, 1.0)
}

fn mesh_to_clip_polys(m: &Mesh) -> Vec<ClipPoly> {
    let mut out = Vec::with_capacity(m.faces.len());
    for f in &m.faces {
        let s = f.start as usize;
        let len = f.len as usize;
        if len < 3 {
            continue;
        }
        let verts: Vec<DVec3> = (0..len)
            .map(|k| m.pos[m.corner_vert[s + k] as usize].as_dvec3())
            .collect();
        out.push(ClipPoly {
            verts,
            is_cut: false,
            cut_normal: DVec3::ZERO,
            cut_seed: 0,
        });
    }
    out
}

/// Clips a closed polygon soup against the half-space `n · x <= d` and closes the cut
/// plane with oriented cap polygon(s). Returns `(clipped_polys, did_clip)`.
fn clip_polys_halfspace(polys: &[ClipPoly], n: DVec3, d: f64, canon: DVec3, cut_seed: u32) -> (Vec<ClipPoly>, bool) {
    const EPS: f64 = 1e-7;
    let mut out: Vec<ClipPoly> = Vec::with_capacity(polys.len() + 1);
    let mut cap_edges: Vec<(DVec3, DVec3)> = Vec::new();
    let mut cut_pts: Vec<DVec3> = Vec::new();
    let mut clipped_any = false;

    for poly in polys {
        let m = poly.verts.len();
        if m < 3 {
            continue;
        }
        let dists: Vec<f64> = poly.verts.iter().map(|&p| n.dot(p) - d).collect();
        let all_in = dists.iter().all(|&s| s <= EPS);
        if all_in {
            out.push(poly.clone());
            continue;
        }
        let all_out = dists.iter().all(|&s| s >= -EPS);
        if all_out {
            clipped_any = true;
            continue;
        }
        clipped_any = true;

        let mut res: Vec<DVec3> = Vec::with_capacity(m + 2);
        let mut p_exit: Option<DVec3> = None;
        let mut p_enter: Option<DVec3> = None;
        for i in 0..m {
            let j = (i + 1) % m;
            let (a, b) = (poly.verts[i], poly.verts[j]);
            let (sa, sb) = (dists[i], dists[j]);
            let in_a = sa <= EPS;
            let in_b = sb <= EPS;
            if in_a {
                res.push(a);
            }
            if in_a != in_b {
                let denom = sa - sb;
                let t = if denom.abs() > 1e-14 { (sa / denom).clamp(0.0, 1.0) } else { 0.5 };
                let p = a + (b - a) * t;
                res.push(p);
                cut_pts.push(p);
                if in_a && !in_b {
                    p_exit = Some(p);
                } else {
                    p_enter = Some(p);
                }
            }
        }
        // Deduplicate near-identical consecutive vertices
        let mut clean: Vec<DVec3> = Vec::with_capacity(res.len());
        for p in res {
            if clean.last().is_none_or(|&q| q.distance_squared(p) > 1e-14) {
                clean.push(p);
            }
        }
        if clean.len() >= 2 && clean.first().unwrap().distance_squared(*clean.last().unwrap()) <= 1e-14 {
            clean.pop();
        }
        if clean.len() >= 3 {
            out.push(ClipPoly {
                verts: clean,
                is_cut: poly.is_cut,
                cut_normal: poly.cut_normal,
                cut_seed: poly.cut_seed,
            });
        }
        if let (Some(pe), Some(px)) = (p_enter, p_exit) {
            if pe.distance_squared(px) > 1e-14 {
                // Opposite to clipped face edge (px -> pe): cap edge runs pe -> px (CCW looking from +n)
                cap_edges.push((pe, px));
            }
        }
    }

    if !clipped_any || out.is_empty() {
        return (out, clipped_any);
    }

    // Reconstruct closed planar cap loop(s) on plane `n · x = d`
    let u = n.any_orthonormal_vector();
    let v = n.cross(u);
    let mut added_cap = false;

    if cap_edges.len() >= 3 {
        let loops = chain_cap_loops(&cap_edges);
        for lp in loops {
            if lp.len() >= 3 {
                let area2 = polygon_area_2d(&lp, u, v);
                if area2.abs() > 1e-10 {
                    let mut verts = lp;
                    if area2 < 0.0 {
                        verts.reverse();
                    }
                    out.push(ClipPoly {
                        verts,
                        is_cut: true,
                        cut_normal: canon,
                        cut_seed,
                    });
                    added_cap = true;
                }
            }
        }
    }

    // Fallback: angle-sorted convex cap if edge chaining could not close (e.g. near-tangent hit)
    if !added_cap && cut_pts.len() >= 3 {
        let mut unique: Vec<DVec3> = Vec::new();
        for p in cut_pts {
            if !unique.iter().any(|&q| q.distance_squared(p) < 1e-12) {
                unique.push(p);
            }
        }
        if unique.len() >= 3 {
            let c = unique.iter().copied().sum::<DVec3>() / unique.len() as f64;
            unique.sort_by(|a, b| {
                let (da, db) = (*a - c, *b - c);
                da.dot(v)
                    .atan2(da.dot(u))
                    .total_cmp(&db.dot(v).atan2(db.dot(u)))
            });
            let area2 = polygon_area_2d(&unique, u, v);
            if area2.abs() > 1e-10 {
                if area2 < 0.0 {
                    unique.reverse();
                }
                out.push(ClipPoly {
                    verts: unique,
                    is_cut: true,
                    cut_normal: canon,
                    cut_seed,
                });
            }
        }
    }

    (out, clipped_any)
}

fn polygon_area_2d(pts: &[DVec3], u: DVec3, v: DVec3) -> f64 {
    let mut sum = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        sum += a.dot(u) * b.dot(v) - b.dot(u) * a.dot(v);
    }
    sum * 0.5
}

fn chain_cap_loops(edges: &[(DVec3, DVec3)]) -> Vec<Vec<DVec3>> {
    let mut used = vec![false; edges.len()];
    let mut loops = Vec::new();
    const MATCH_EPS2: f64 = 1e-8;

    for start in 0..edges.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut lp = vec![edges[start].0, edges[start].1];
        let origin = edges[start].0;
        let mut closed = false;

        for _ in 0..edges.len() {
            let tail = *lp.last().unwrap();
            if lp.len() >= 3 && tail.distance_squared(origin) < MATCH_EPS2 {
                lp.pop();
                closed = true;
                break;
            }
            let mut best: Option<(usize, f64)> = None;
            for (i, &(ea, _)) in edges.iter().enumerate() {
                if used[i] {
                    continue;
                }
                let d2 = tail.distance_squared(ea);
                if d2 < MATCH_EPS2 && best.is_none_or(|(_, bd)| d2 < bd) {
                    best = Some((i, d2));
                }
            }
            if let Some((ni, _)) = best {
                used[ni] = true;
                let nb = edges[ni].1;
                if nb.distance_squared(tail) > 1e-14 {
                    lp.push(nb);
                }
            } else {
                break;
            }
        }
        if closed && lp.len() >= 3 {
            loops.push(lp);
        }
    }
    loops
}

/// Converts clipped polygons into a welded `Mesh`, optionally applying deterministic interior
/// relief displacement on cut faces (vanishing at exterior seams so watertightness is preserved).
fn build_shard_mesh(polys: &[ClipPoly], relief: f32) -> Mesh {
    let mut m = Mesh::default();
    let mut vmap: HashMap<[i64; 3], u32> = HashMap::new();
    let quant = |p: DVec3| -> [i64; 3] {
        [
            (p.x * 1e5).round() as i64,
            (p.y * 1e5).round() as i64,
            (p.z * 1e5).round() as i64,
        ]
    };
    let mut get_or_add = |m: &mut Mesh, p: DVec3| -> u32 {
        *vmap.entry(quant(p)).or_insert_with(|| {
            let v = p.as_vec3();
            m.pos.push(v);
            m.gen.push(v);
            (m.pos.len() - 1) as u32
        })
    };

    for poly in polys {
        if poly.verts.len() < 3 {
            continue;
        }
        let mat_slot = if poly.is_cut { 1u32 } else { 0u32 };
        if poly.is_cut && relief.abs() > 1e-6 && poly.verts.len() >= 3 {
            // Subdivide cut polygon with a displaced center vertex so boundary stays watertight
            let center = poly.verts.iter().copied().sum::<DVec3>() / poly.verts.len() as f64;
            let disp = poly.cut_normal * (relief as f64 * noise3_det(center, poly.cut_seed));
            let c_pos = center + disp;
            let cv = get_or_add(&mut m, c_pos);
            let ring: Vec<u32> = poly.verts.iter().map(|&p| get_or_add(&mut m, p)).collect();
            for k in 0..ring.len() {
                let a = ring[k];
                let b = ring[(k + 1) % ring.len()];
                if a != b && a != cv && b != cv {
                    let uv = [Vec2::ZERO; 3];
                    let nrm = [Vec3::ZERO; 3];
                    m.add_face(&[cv, a, b], &uv, &nrm, mat_slot, false);
                }
            }
        } else {
            let mut vs: Vec<u32> = poly.verts.iter().map(|&p| get_or_add(&mut m, p)).collect();
            vs.dedup();
            if vs.len() >= 2 && vs.first() == vs.last() {
                vs.pop();
            }
            if vs.len() >= 3 {
                let uv = vec![Vec2::ZERO; vs.len()];
                let nrm = vec![Vec3::ZERO; vs.len()];
                m.add_face(&vs, &uv, &nrm, mat_slot, false);
            }
        }
    }
    m.recompute_normals(None);
    m
}

/// Computes signed volume and volume-weighted centroid of a closed mesh via the divergence theorem.
pub fn mesh_volume_and_centroid(m: &Mesh) -> (f32, Vec3) {
    let mut vol6 = 0.0f64;
    let mut cm_acc = DVec3::ZERO;
    for f in 0..m.faces.len() {
        for tri in m.triangulate_face(f) {
            let a = m.pos[m.corner_vert[tri[0] as usize] as usize].as_dvec3();
            let b = m.pos[m.corner_vert[tri[1] as usize] as usize].as_dvec3();
            let c = m.pos[m.corner_vert[tri[2] as usize] as usize].as_dvec3();
            let v6 = a.dot(b.cross(c));
            vol6 += v6;
            cm_acc += (a + b + c) * (v6 * 0.25);
        }
    }
    let vol = (vol6 / 6.0) as f32;
    if vol6.abs() > 1e-12 {
        (vol, (cm_acc / vol6).as_vec3())
    } else if !m.pos.is_empty() {
        let avg = m.pos.iter().copied().sum::<Vec3>() / m.pos.len() as f32;
        (0.0, avg)
    } else {
        (0.0, Vec3::ZERO)
    }
}

/// Fractures a closed mesh into Voronoi rigid shards using exact half-space clipping,
/// returning centered watertight shard meshes and adjacent-shard interface links.
pub fn voronoi_fracture_mesh(mesh: &Mesh, spec: &FractureSpec) -> Result<FractureResult> {
    ensure!(!mesh.faces.is_empty(), "fracture: empty input mesh");
    let count = spec.count.clamp(2, 256) as usize;

    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for &p in &mesh.pos {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let size = (hi - lo).max(Vec3::splat(1e-4));

    // Sample deterministic Voronoi sites inside the mesh (falling back to jittered AABB points)
    let mut sites: Vec<Vec3> = Vec::with_capacity(count);
    let mut k = 0u32;
    let max_tries = (count as u32).saturating_mul(64).max(256);
    while sites.len() < count && k < max_tries {
        let rx = rng_f32(spec.seed, k * 3 + 1);
        let ry = rng_f32(spec.seed, k * 3 + 2);
        let rz = rng_f32(spec.seed, k * 3 + 3);
        k += 1;
        let p = lo + size * Vec3::new(rx, ry, rz);
        if crate::geonodes_extra::inside(mesh, p) && !sites.iter().any(|s| s.distance_squared(p) < 1e-8) {
            sites.push(p);
        }
    }
    // Fill remaining sites inside shrunk AABB if mesh is very thin/open
    while sites.len() < count {
        let rx = 0.05 + 0.9 * rng_f32(spec.seed ^ 0x5A5A, k * 3 + 1);
        let ry = 0.05 + 0.9 * rng_f32(spec.seed ^ 0x5A5A, k * 3 + 2);
        let rz = 0.05 + 0.9 * rng_f32(spec.seed ^ 0x5A5A, k * 3 + 3);
        k += 1;
        let p = lo + size * Vec3::new(rx, ry, rz);
        if !sites.iter().any(|s| s.distance_squared(p) < 1e-8) {
            sites.push(p);
        }
    }

    let base_polys = mesh_to_clip_polys(mesh);
    let mut shards: Vec<FractureShard> = Vec::new();
    let mut site_to_shard: HashMap<usize, usize> = HashMap::new();
    let mut raw_neighbors: Vec<(usize, usize, Vec3)> = Vec::new();

    for (i, &si) in sites.iter().enumerate() {
        let mut cell = base_polys.clone();
        // Sort neighbor sites by distance to `si` so closer bisectors clip first (faster & cleaner)
        let mut order: Vec<usize> = (0..sites.len()).filter(|&j| j != i).collect();
        order.sort_by(|&a, &b| {
            sites[a]
                .distance_squared(si)
                .total_cmp(&sites[b].distance_squared(si))
        });

        let mut clipped_by: Vec<(usize, Vec3)> = Vec::new();
        for j in order {
            let sj = sites[j];
            let diff = (sj - si).as_dvec3();
            let len = diff.length();
            if len < 1e-9 {
                continue;
            }
            let n = diff / len;
            let mid = ((si + sj) * 0.5).as_dvec3();
            let d = n.dot(mid);
            let canon = if i < j { n } else { -n };
            let (lo_i, hi_i) = (i.min(j) as u32, i.max(j) as u32);
            let cut_seed = spec.seed ^ lo_i.wrapping_mul(0x9E37_79B9) ^ hi_i.wrapping_mul(0x85EB_CA6B);
            let (next_cell, did_clip) = clip_polys_halfspace(&cell, n, d, canon, cut_seed);
            cell = next_cell;
            if did_clip {
                clipped_by.push((j, mid.as_vec3()));
            }
            if cell.is_empty() {
                break;
            }
        }
        if cell.len() < 4 {
            continue;
        }
        let mut sm = build_shard_mesh(&cell, spec.relief);
        if sm.faces.len() < 4 {
            continue;
        }
        let (vol, center) = mesh_volume_and_centroid(&sm);
        if vol <= 1e-8 {
            continue;
        }
        // Re-center shard around its centroid and normalize `gen`
        for p in &mut sm.pos {
            *p -= center;
        }
        let (mut slo, mut shi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &p in &sm.pos {
            slo = slo.min(p);
            shi = shi.max(p);
        }
        let sd = (shi - slo).max(Vec3::splat(1e-6));
        sm.gen = sm.pos.iter().map(|&p| (p - slo) / sd).collect();
        sm.recompute_normals(None);

        let shard_idx = shards.len();
        site_to_shard.insert(i, shard_idx);
        shards.push(FractureShard {
            mesh: sm,
            center,
            volume: vol,
            site: si,
        });
        for (j, mid) in clipped_by {
            raw_neighbors.push((i, j, mid));
        }
    }

    // Build deduplicated adjacent-shard links where both cells survived
    let mut seen_pairs: HashSet<(usize, usize)> = HashSet::new();
    let mut links: Vec<FractureLink> = Vec::new();
    for (si, sj, mid) in raw_neighbors {
        if let (Some(&sa), Some(&sb)) = (site_to_shard.get(&si), site_to_shard.get(&sj)) {
            if sa == sb {
                continue;
            }
            let pair = if sa < sb { (sa, sb) } else { (sb, sa) };
            if seen_pairs.insert(pair) {
                links.push(FractureLink {
                    a: pair.0,
                    b: pair.1,
                    anchor: mid,
                });
            }
        }
    }

    Ok(FractureResult { shards, links })
}

/// World matrix of object `i`, following its parent chain.
fn object_world(sc: &crate::scene::Scene, i: usize) -> glam::Mat4 {
    let mut m = glam::Mat4::IDENTITY;
    let mut cur = Some(i);
    let mut guard = 0;
    while let Some(k) = cur {
        let Some(o) = sc.objects.get(k) else { break };
        let r = glam::Quat::from_euler(glam::EulerRot::ZYX, o.rot[2], o.rot[1], o.rot[0]);
        m = glam::Mat4::from_scale_rotation_translation(Vec3::from(o.scale), r, Vec3::from(o.loc)) * m;
        cur = o.parent;
        guard += 1;
        if guard > 256 {
            break;
        }
    }
    m
}

/// Expands any `Object` with `fracture: Some(...)` in `sc` into watertight rigid shard objects
/// plus optional breakable `fixed` joints connecting neighboring shards.
pub fn expand_fractures(sc: &mut crate::scene::Scene, base_dir: &std::path::Path) -> Result<()> {
    use crate::scene::{Body, JointSpec, Kind, Object, Prim};

    let targets: Vec<usize> = sc
        .objects
        .iter()
        .enumerate()
        .filter(|(_, o)| o.fracture.is_some())
        .map(|(i, _)| i)
        .collect();
    if targets.is_empty() {
        return Ok(());
    }

    let mut new_objs: Vec<Object> = Vec::new();
    let mut new_joints: Vec<JointSpec> = Vec::new();
    let base_count = sc.objects.len();

    for oi in targets {
        let orig = sc.objects[oi].clone();
        let Some(spec) = orig.fracture.clone() else { continue };
        let Kind::Mesh { ref mesh, ref mat, ref modifiers } = orig.kind else {
            continue;
        };

        // Build base mesh in scaled local space
        let resolve = |p: &str| {
            let pb = std::path::Path::new(p);
            if pb.is_absolute() {
                p.to_string()
            } else {
                base_dir.join(pb).to_string_lossy().to_string()
            }
        };
        let md = match mesh {
            Prim::Box { size } => crate::geom::make_box(*size),
            Prim::Plane { size } => crate::geom::make_plane(*size),
            Prim::Cyl { r, r2, h, v } => crate::geom::make_cyl(*r, r2.unwrap_or(*r), *h, *v),
            Prim::Sphere { r, segs } => crate::geom::make_sphere(*r, *segs),
            Prim::QuadSphere { r, segs } => crate::geom::make_quad_sphere(*r, *segs),
            Prim::Rock { radius, seed, detail, fractures } => crate::geom::make_rock(*radius, *seed, *detail, *fractures),
            Prim::Limb { points, k, res, smooth } => crate::mesh_ops::make_limb_mesh(points, *k, *res, *smooth).to_meshdata(),
            Prim::SdfBlend { items, k, res, max_tris, smooth } => crate::mesh_ops::make_sdf_blend_mesh(items, *k, *res, *max_tris, *smooth).to_meshdata(),
            Prim::Inline { mesh: m, .. } => m.to_meshdata(),
            Prim::Raw { path } => crate::geom::load_raw(&resolve(path))?,
            p => match p.file() {
                Some((path, fmt, up)) => crate::import::load(&resolve(path), fmt, up)?.mesh.to_meshdata(),
                None => continue,
            },
        };
        let mut poly = Mesh::from_meshdata(&md);
        if !modifiers.is_empty() {
            crate::modifiers::apply_with(&mut poly, &crate::modifiers::resolve_paths(modifiers, &resolve), None)?;
        }
        let sc_v = Vec3::from(orig.scale);
        for p in &mut poly.pos {
            *p *= sc_v;
        }
        poly.recompute_normals(None);

        let frac = voronoi_fracture_mesh(&poly, &spec)?;
        if frac.shards.is_empty() {
            continue;
        }

        // Hide original intact object and disable its rigid body so only shards render & simulate
        sc.objects[oi].hide = true;
        sc.objects[oi].rigid = None;
        sc.objects[oi].fracture = None;

        let total_vol: f32 = frac.shards.iter().map(|s| s.volume).sum::<f32>().max(1e-6);
        let orig_mass = orig.rigid.as_ref().map(|b| b.mass).unwrap_or(1.0);
        let orig_rot = glam::Quat::from_euler(glam::EulerRot::ZYX, orig.rot[2], orig.rot[1], orig.rot[0]);
        let orig_loc = Vec3::from(orig.loc);
        let parent_w = orig.parent.map(|p| object_world(sc, p)).unwrap_or(glam::Mat4::IDENTITY);
        let (_, parent_rot, _) = parent_w.to_scale_rotation_translation();
        let (rz, ry, rx) = (parent_rot * orig_rot).to_euler(glam::EulerRot::ZYX);
        let shard_rot = [rx, ry, rz];

        let shard_start_idx = base_count + new_objs.len();
        for (si, shard) in frac.shards.iter().enumerate() {
            // shards are rigid bodies, which take no parent: place them in world space
            let world_center = parent_w.transform_point3(orig_loc + orig_rot * shard.center);
            let mut body = orig.rigid.clone().unwrap_or(Body {
                kind: "active".into(),
                size: None,
                radius: None,
                center: None,
                bounce: 0.25,
                friction: 0.6,
                mass: 1.0,
                vel: [0.0; 3],
                spin: [0.0; 3],
                shape: None,
                max_hulls: 8,
                follow: None,
            });
            body.mass = (orig_mass * (shard.volume / total_vol)).max(0.05);
            body.size = None;
            body.radius = None;
            body.center = None;
            // the object's material on the outside; `fracture.material` (else the same material) on the cut faces
            let shard_mat = mat.clone();
            let inner_mat = spec.material.clone().or_else(|| mat.clone());
            new_objs.push(Object {
                name: format!("{}_shard_{si}", orig.name),
                parent: None,
                loc: world_center.to_array(),
                rot: shard_rot,
                scale: [1.0, 1.0, 1.0],
                hide: false,
                rigid: Some(body),
                fabric: None,
                vis: orig.vis.clone(),
                light_group: orig.light_group.clone(),
                constraints: Vec::new(),
                place: None,
                props: orig.props.clone(),
                squash: None,
                split: None,
                fracture: None,
                variations: Default::default(),
                variation: None,
                kind: Kind::Mesh {
                    mesh: Prim::Inline { mesh: Box::new(shard.mesh.clone()), inner_mat },
                    mat: shard_mat,
                    modifiers: Vec::new(),
                },
            });
        }

        if spec.break_impulse.is_some() || spec.break_force.is_some() {
            for link in &frac.links {
                let ca = frac.shards[link.a].center;
                let cb = frac.shards[link.b].center;
                new_joints.push(JointSpec {
                    kind: "fixed".into(),
                    a: shard_start_idx + link.a,
                    b: shard_start_idx + link.b,
                    anchor_a: (link.anchor - ca).to_array(),
                    anchor_b: (link.anchor - cb).to_array(),
                    axis: [0.0, 0.0, 1.0],
                    limits: None,
                    motor: None,
                    break_impulse: spec.break_impulse,
                    break_force: spec.break_force,
                });
            }
        }
    }

    sc.objects.extend(new_objs);
    sc.joints.extend(new_joints);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voronoi_fracture_produces_closed_positive_volume_shards_and_links() {
        let bx = Mesh::from_meshdata(&crate::geom::make_box([1.0, 1.0, 1.0]));
        let spec = FractureSpec {
            count: 8,
            seed: 42,
            relief: 0.015,
            material: Some("inner".into()),
            break_impulse: Some(5.0),
            break_force: None,
        };
        let res = voronoi_fracture_mesh(&bx, &spec).unwrap();
        assert_eq!(res.shards.len(), 8, "expected 8 shards, got {}", res.shards.len());
        assert!(!res.links.is_empty(), "neighboring shards should produce connectivity links");

        let mut total_vol = 0.0f32;
        for (i, s) in res.shards.iter().enumerate() {
            assert!(s.volume > 0.005, "shard {i} volume too small: {}", s.volume);
            total_vol += s.volume;
            s.mesh.validate().unwrap();
            let topo = s.mesh.topo();
            assert_eq!(topo.boundary_edges(), 0, "shard {i} must be closed/watertight");
            assert_eq!(topo.nonmanifold_edges(), 0, "shard {i} must be manifold");
        }
        // Sum of shard volumes should closely match the original 1×1×1 cube volume (= 1.0)
        assert!(
            (total_vol - 1.0).abs() < 0.08,
            "sum of shard volumes should ≈ 1.0, got {total_vol}"
        );
    }

    #[test]
    fn fractured_wall_expands_breaks_on_impact_and_triggers_debris_and_smoke() {
        let mut sc: crate::scene::Scene = serde_json::from_str(r#"{
            "width": 64, "height": 64, "fps": 24,
            "objects": [
                {"name": "floor", "kind": "mesh", "mesh": {"prim": "plane", "size": [10, 10]}, "loc": [0, 0, 0], "rigid": {"type": "passive"}},
                {"name": "wall", "kind": "mesh", "mesh": {"prim": "box", "size": [1.0, 0.4, 1.0]}, "loc": [0, 0, 0.5],
                 "rigid": {"type": "active", "mass": 4.0},
                 "fracture": {"count": 6, "seed": 7, "relief": 0.01, "break_impulse": 2.0}},
                {"name": "projectile", "kind": "mesh", "mesh": {"prim": "sphere", "r": 0.25}, "loc": [0, -1.5, 0.5],
                 "rigid": {"type": "active", "mass": 4.0, "vel": [0, 16.0, 0]}}
            ]
        }"#).unwrap();
        expand_fractures(&mut sc, std::path::Path::new(".")).unwrap();
        // Original wall hidden, 6 shards + breakable fixed joints created
        assert!(sc.objects[1].hide);
        assert!(sc.objects.len() >= 9, "expected shards added, got {}", sc.objects.len());
        assert!(!sc.joints.is_empty(), "expected breakable fixed joints between adjacent shards");

        let frames: Vec<crate::scene::Frame> = (0..=24).map(|f| crate::scene::Frame { f, ..Default::default() }).collect();
        let sim = crate::physics::simulate(&sc, &frames).unwrap();
        let breaks: Vec<&crate::physics::PhysicsEvent> = sim
            .events
            .iter()
            .filter(|e| e.kind == crate::physics::PhysicsEventKind::Break)
            .collect();
        assert!(!breaks.is_empty(), "projectile should shatter bonded wall shards, events={:?}", sim.events);

        // Trigger debris particles from the break events
        let debris_spec: crate::particles::ParticleSpec = serde_json::from_str(r#"{
            "count": 30, "lifetime": 1.5, "on_break": true, "source_object": "wall", "seed": 3
        }"#).unwrap();
        let fts: Vec<(i64, f32)> = frames.iter().map(|f| (f.f, f.f as f32 / 24.0)).collect();
        let pcache = crate::particles::simulate_with_events(&debris_spec, 24.0, 1.0, &fts, &sim.events, glam::Mat4::IDENTITY);
        assert!(pcache.frames[&0].is_empty(), "no debris before impact");
        let peak_particles = pcache.frames.values().map(|v| v.len()).max().unwrap_or(0);
        assert!(peak_particles >= 10, "debris particles should spawn on wall break, peak={peak_particles}");

        // Trigger smoke puff from the break events
        let inj: Vec<crate::sim::SmokeInjection> = breaks
            .iter()
            .map(|ev| crate::sim::SmokeInjection {
                pos_local: Vec3::from(ev.pos) - Vec3::new(0.0, 0.0, 0.5),
                step: 2,
                radius: 2.0,
                strength: 1.4,
            })
            .collect();
        let smoke = crate::sim::simulate_smoke_with_events([2.0, 2.0, 2.0], 12, 10, 2.0, 0.15, &inj);
        assert!(smoke.total_density > 5.0 && smoke.mesh.faces.len() > 10);
    }

    #[test]
    fn heavy_resting_bodies_neither_break_nor_report_impacts() {
        let mut sc: crate::scene::Scene = serde_json::from_str(r#"{
            "width": 64, "height": 64, "fps": 24,
            "objects": [
                {"name": "floor", "kind": "mesh", "mesh": {"prim": "plane", "size": [10, 10]}, "loc": [0, 0, 0], "rigid": {"type": "passive"}},
                {"name": "wall", "kind": "mesh", "mesh": {"prim": "box", "size": [1.0, 0.4, 1.0]}, "loc": [0, 0, 0.5],
                 "rigid": {"type": "active", "mass": 60.0},
                 "fracture": {"count": 6, "seed": 7, "break_impulse": 2.0}},
                {"name": "crate", "kind": "mesh", "mesh": {"prim": "box", "size": [0.5, 0.5, 0.5]}, "loc": [3, 0, 0.25],
                 "rigid": {"type": "active", "mass": 20.0}}
            ]
        }"#).unwrap();
        expand_fractures(&mut sc, std::path::Path::new(".")).unwrap();
        let frames: Vec<crate::scene::Frame> = (0..=48).map(|f| crate::scene::Frame { f, ..Default::default() }).collect();
        let sim = crate::physics::simulate(&sc, &frames).unwrap();
        let breaks = sim.events.iter().filter(|e| e.kind == crate::physics::PhysicsEventKind::Break).count();
        assert_eq!(breaks, 0, "a resting wall must not break under its own weight: {:?}", sim.events);
        let crate_hits: Vec<i64> = sim
            .events
            .iter()
            .filter(|e| e.kind == crate::physics::PhysicsEventKind::Impact && (e.name_a == "crate" || e.name_b == "crate"))
            .map(|e| e.frame)
            .collect();
        assert!(crate_hits.is_empty(), "a crate resting on the floor is not an impact: frames {crate_hits:?}");
    }

    #[test]
    fn relief_matches_on_both_sides_of_each_cut() {
        let bx = Mesh::from_meshdata(&crate::geom::make_box([1.0, 1.0, 1.0]));
        let spec = FractureSpec { count: 8, seed: 3, relief: 0.08, ..Default::default() };
        let res = voronoi_fracture_mesh(&bx, &spec).unwrap();
        let total: f32 = res.shards.iter().map(|s| s.volume).sum();
        // matching relief only moves volume between neighbours: the shards still fill the cube exactly
        assert!((total - 1.0).abs() < 0.01, "relief must not open gaps or overlaps between shards: total volume {total}");
    }

    #[test]
    fn shards_keep_the_parent_placement_and_get_the_interior_material() {
        let mut sc: crate::scene::Scene = serde_json::from_str(r#"{
            "width": 64, "height": 64, "fps": 24,
            "objects": [
                {"name": "base", "kind": "empty", "loc": [10, 0, 0]},
                {"name": "vase", "kind": "mesh", "mesh": {"prim": "box", "size": [0.5, 0.5, 0.5]}, "mat": "clay", "parent": 0, "loc": [0, 0, 1],
                 "fracture": {"count": 4, "seed": 1, "material": "inner"}}
            ]
        }"#).unwrap();
        expand_fractures(&mut sc, std::path::Path::new(".")).unwrap();
        let shards: Vec<&crate::scene::Object> = sc.objects.iter().filter(|o| o.name.starts_with("vase_shard_")).collect();
        assert_eq!(shards.len(), 4);
        for o in shards {
            assert!(o.loc[0] > 9.5 && o.loc[0] < 10.5 && o.loc[2] > 0.5, "shard placed in world space under the parent: {:?}", o.loc);
            let crate::scene::Kind::Mesh { mesh: crate::scene::Prim::Inline { mesh: m, inner_mat: inner }, mat, .. } = &o.kind else { panic!("inline shard") };
            assert_eq!(mat.as_deref(), Some("clay"));
            assert_eq!(inner.as_deref(), Some("inner"));
            assert!(m.mat_slots().contains(&1), "cut faces are in material slot 1");
        }
    }
}
