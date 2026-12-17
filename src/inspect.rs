//! Inspection tools, geometry validation (`check`), spatial measurement (`measure`),
//! scene summary (`inspect`) and studio setup (`stage`) in pure Rust.
//! All of them evaluate the scene without a GPU (`World::load_opts(..., true)` + `w.export`).

use crate::export::ExpScene;
use crate::{curves, scene, world};
use anyhow::{bail, Context, Result};
use glam::Vec3;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

// ------------------------------------------------------------------ shared evaluation

pub struct EvalCtx {
    pub scene: scene::Scene,
    pub frame_num: i64,
    pub exp: ExpScene,
    pub warns: Vec<String>,
}

pub fn eval_scene(scene_path: &str, frames_path: Option<&str>, want_frame: Option<i64>) -> Result<EvalCtx> {
    // .ifc / .step / .blend open directly through their cached conversion
    let (resolved, auto_frames) = crate::cad::resolve(scene_path)?;
    let scene_path = resolved.as_str();
    let frames_path = frames_path.or(auto_frames.as_deref());
    let sc: scene::Scene = scene::read(scene_path)?;
    let mut frames = match frames_path {
        Some(fp) => scene::load_frames(fp)?,
        None => vec![serde_json::from_str::<scene::Frame>(r#"{"f": 1}"#)?],
    };
    anyhow::ensure!(!frames.is_empty(), "frames.jsonl has no frames");
    curves::apply(&sc, &mut frames)?;
    let fps = sc.fps;
    let n = match want_frame {
        Some(w) => frames
            .iter()
            .position(|f| f.f == w)
            .ok_or_else(|| anyhow::anyhow!("--frame {w}: frame does not exist in frames.jsonl"))?,
        None => 0,
    };
    let base = Path::new(scene_path).parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut w = world::World::load_opts(sc.clone(), &frames[..=n], &base, true)?;
    for f in &frames[..=n] {
        w.frame(f, false);
    }
    let f = &frames[n];
    let (exp, warns) = w.export(f.t.unwrap_or(f.f as f32 / fps))?;
    Ok(EvalCtx { scene: sc, frame_num: f.f, exp, warns })
}

// ------------------------------------------------------------------ bounds & filtering

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Self { min: Vec3::splat(f32::INFINITY), max: Vec3::splat(f32::NEG_INFINITY) }
    }
    pub fn expand(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }
    pub fn merge(&mut self, other: Aabb) {
        if other.is_valid() {
            self.min = self.min.min(other.min);
            self.max = self.max.max(other.max);
        }
    }
    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x && self.min.y <= self.max.y && self.min.z <= self.max.z
    }
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
    pub fn size(&self) -> Vec3 {
        (self.max - self.min).max(Vec3::ZERO)
    }
    pub fn corners(&self) -> [Vec3; 8] {
        let (a, b) = (self.min, self.max);
        [
            Vec3::new(a.x, a.y, a.z),
            Vec3::new(b.x, a.y, a.z),
            Vec3::new(a.x, b.y, a.z),
            Vec3::new(b.x, b.y, a.z),
            Vec3::new(a.x, a.y, b.z),
            Vec3::new(b.x, a.y, b.z),
            Vec3::new(a.x, b.y, b.z),
            Vec3::new(b.x, b.y, b.z),
        ]
    }
}

pub fn obj_world_aabb(obj: &crate::export::ExpObj) -> Aabb {
    let mut b = Aabb::empty();
    for xf in &obj.xf {
        for (md, _) in &obj.parts {
            for v in &md.v {
                b.expand(xf.transform_point3(Vec3::from(v.pos)));
            }
        }
    }
    b
}

/// Selects objects by name (with simple `*` prefix support) or all scene objects
/// (excluding `Stage_*` when `exclude_stage` is true and no filter was given).
pub fn select_exp_objects<'a>(
    exp: &'a ExpScene,
    filter: &[String],
    exclude_stage: bool,
) -> Result<Vec<&'a crate::export::ExpObj>> {
    if filter.is_empty() {
        let mut out: Vec<_> = exp
            .objs
            .iter()
            .filter(|o| !exclude_stage || !o.name.starts_with("Stage_"))
            .collect();
        if out.is_empty() {
            out = exp.objs.iter().collect();
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for pat in filter {
        let matched: Vec<_> = if let Some(prefix) = pat.strip_suffix('*') {
            exp.objs.iter().filter(|o| o.name.starts_with(prefix)).collect()
        } else {
            exp.objs.iter().filter(|o| o.name == *pat).collect()
        };
        if matched.is_empty() {
            let valid: Vec<&str> = exp.objs.iter().map(|o| o.name.as_str()).collect();
            bail!("object \"{pat}\" not found. Available: {}", valid.join(", "));
        }
        for m in matched {
            if !out.iter().any(|x: &&crate::export::ExpObj| std::ptr::eq(*x, m)) {
                out.push(m);
            }
        }
    }
    Ok(out)
}

fn r3(v: Vec3) -> [f32; 3] {
    let round = |x: f32| (x * 10000.0).round() / 10000.0;
    [round(v.x), round(v.y), round(v.z)]
}

fn fmt3(v: Vec3) -> String {
    format!("({:.4}, {:.4}, {:.4})", v.x, v.y, v.z)
}

// ------------------------------------------------------------------ geometry analysis (check)

#[derive(Debug, Default, Clone)]
pub struct UvStats {
    pub outside: usize,
    pub collapsed_faces: usize,
}

#[derive(Debug, Default, Clone)]
pub struct MeshAnalysis {
    pub verts: usize,
    pub tris: usize,
    pub boundary_edges: usize,
    pub nonmanifold_edges: usize,
    pub flipped_edges: usize,
    pub degenerate_faces: usize,
    pub zero_length_edges: usize,
    pub duplicate_verts: usize,
    pub shells: usize,
    pub unique_verts: usize,
    pub unique_edges: usize,
    pub euler_genus: Option<i64>,
    pub closed: bool,
    pub volume: f64,
    pub area: f64,
    pub size: [f64; 3],
    pub uv: Option<UvStats>,
}

impl MeshAnalysis {
    pub fn watertight(&self) -> bool {
        self.closed && self.flipped_edges == 0
    }
}

/// Analyzes a list of vertices + triangles in world space (pure Rust, no external dependencies).
/// Support needs for FDM printing with `up` as the print direction (positions in metres): the area of triangles
/// facing down more than `limit_deg` from vertical, leaving out those lying on the build plate (within 0.2 mm of
/// `floor` along `up`; `None`: the lowest point of these triangles), the total surface area and the steepest such
/// face (degrees from vertical; 90 = facing straight down).
pub(crate) fn overhang(
    pos: &[Vec3],
    tris: &[[u32; 3]],
    up: Vec3,
    limit_deg: f32,
    floor: Option<f32>,
) -> (f64, f64, f32) {
    let up = up.normalize_or_zero();
    let floor =
        floor.unwrap_or_else(|| pos.iter().map(|p| p.dot(up)).fold(f32::INFINITY, f32::min));
    let lim = limit_deg.to_radians().sin();
    let (mut over, mut total, mut steepest) = (0.0f64, 0.0f64, 0.0f32);
    for t in tris {
        let [a, b, c] = t.map(|i| pos[i as usize]);
        let cr = (b - a).cross(c - a);
        let area = 0.5 * cr.length();
        if area <= 1e-14 {
            continue;
        }
        total += f64::from(area);
        let down = -cr.normalize().dot(up); // sin of the angle from vertical, for a face looking down
        let on_plate = [a, b, c].iter().all(|p| p.dot(up) - floor < 2e-4);
        if down > lim && !on_plate {
            over += f64::from(area);
            steepest = steepest.max(down.clamp(-1.0, 1.0).asin().to_degrees());
        }
    }
    (over, total, steepest)
}

pub fn analyze_triangles(pos: &[Vec3], uv: Option<&[[f32; 2]]>, tris: &[[u32; 3]]) -> MeshAnalysis {
    let mut a = MeshAnalysis { verts: pos.len(), tris: tris.len(), ..Default::default() };
    if pos.is_empty() || tris.is_empty() {
        return a;
    }

    // Bounding box and duplicate vertex detection (1e-5 m grid)
    let mut bb_min = [f64::INFINITY; 3];
    let mut bb_max = [f64::NEG_INFINITY; 3];
    let mut pos_map: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(pos.len());
    let mut welded = vec![0u32; pos.len()];
    let mut unique_count = 0u32;
    for (i, p) in pos.iter().enumerate() {
        let (x, y, z) = (p.x as f64, p.y as f64, p.z as f64);
        bb_min[0] = bb_min[0].min(x);
        bb_min[1] = bb_min[1].min(y);
        bb_min[2] = bb_min[2].min(z);
        bb_max[0] = bb_max[0].max(x);
        bb_max[1] = bb_max[1].max(y);
        bb_max[2] = bb_max[2].max(z);
        let key = ((x * 1e5).round() as i64, (y * 1e5).round() as i64, (z * 1e5).round() as i64);
        let id = *pos_map.entry(key).or_insert_with(|| {
            let id = unique_count;
            unique_count += 1;
            id
        });
        welded[i] = id;
    }
    // In triangulated meshes with split UVs/normals, vertices at the same location may be seams.
    // We count duplicates using exact welded positions for the edge topology.
    a.duplicate_verts = pos.len().saturating_sub(unique_count as usize);
    a.size = [bb_max[0] - bb_min[0], bb_max[1] - bb_min[1], bb_max[2] - bb_min[2]];

    // Edges (over welded vertices so UV/normal seams do not produce false boundary_edges)
    // Value: (count, forward_count, backward_count)
    let mut edge_uses: HashMap<(u32, u32), (u32, u32, u32)> = HashMap::with_capacity(tris.len() * 2);
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); unique_count as usize];
    let mut uv_stats = uv.map(|_| UvStats::default());

    for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
        let (p0, p1, p2) = (pos[i0 as usize].as_dvec3(), pos[i1 as usize].as_dvec3(), pos[i2 as usize].as_dvec3());
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let cross = e1.cross(e2);
        let area2 = cross.length();
        if area2 < 1e-12 {
            a.degenerate_faces += 1;
        } else {
            a.area += area2 * 0.5;
            a.volume += p0.dot(p1.cross(p2)) / 6.0;
        }

        if let (Some(uvs), Some(st)) = (uv, uv_stats.as_mut()) {
            let (u0, u1, u2) = (uvs[i0 as usize], uvs[i1 as usize], uvs[i2 as usize]);
            for u in [u0, u1, u2] {
                if u[0] < -1e-4 || u[0] > 1.0 + 1e-4 || u[1] < -1e-4 || u[1] > 1.0 + 1e-4 {
                    st.outside += 1;
                }
            }
            if area2 >= 1e-12 {
                let uv_area = ((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0])).abs();
                if uv_area < 1e-10 {
                    st.collapsed_faces += 1;
                }
            }
        }

        let w = [welded[i0 as usize], welded[i1 as usize], welded[i2 as usize]];
        for &(wa, wb, pa, pb) in &[(w[0], w[1], p0, p1), (w[1], w[2], p1, p2), (w[2], w[0], p2, p0)] {
            if (pb - pa).length_squared() < 1e-14 {
                a.zero_length_edges += 1;
            }
            if wa == wb {
                continue;
            }
            let (lo, hi, fwd) = if wa < wb { (wa, wb, true) } else { (wb, wa, false) };
            let entry = edge_uses.entry((lo, hi)).or_insert((0, 0, 0));
            entry.0 += 1;
            if fwd {
                entry.1 += 1;
            } else {
                entry.2 += 1;
            }
        }
        adj[w[0] as usize].push(ti);
        adj[w[1] as usize].push(ti);
        adj[w[2] as usize].push(ti);
    }

    for &(cnt, fwd, bwd) in edge_uses.values() {
        if cnt == 1 {
            a.boundary_edges += 1;
        } else if cnt > 2 {
            a.nonmanifold_edges += 1;
        } else if cnt == 2 && (fwd == 2 || bwd == 2) {
            a.flipped_edges += 1;
        }
    }

    // Count of connected shells (connected components of triangles)
    let mut visited = vec![false; tris.len()];
    let mut stack = Vec::new();
    for start in 0..tris.len() {
        if visited[start] {
            continue;
        }
        a.shells += 1;
        visited[start] = true;
        stack.push(start);
        while let Some(t) = stack.pop() {
            let [i0, i1, i2] = tris[t];
            for v in [welded[i0 as usize], welded[i1 as usize], welded[i2 as usize]] {
                for &nt in &adj[v as usize] {
                    if !visited[nt] {
                        visited[nt] = true;
                        stack.push(nt);
                    }
                }
            }
        }
    }

    a.unique_verts = unique_count as usize;
    a.unique_edges = edge_uses.len();
    a.closed = a.tris > 0 && a.boundary_edges == 0 && a.nonmanifold_edges == 0;
    if a.closed {
        // V - E + F = 2 * (shells - g)  =>  g = shells - (V - E + F) / 2
        let chi = a.unique_verts as i64 - a.unique_edges as i64 + a.tris as i64;
        let g = a.shells as i64 - chi / 2;
        a.euler_genus = Some(g.max(0));
    }
    a.uv = uv_stats;
    a
}

pub(crate) fn collect_world_tris(obj: &crate::export::ExpObj) -> (Vec<Vec3>, Vec<[f32; 2]>, Vec<[u32; 3]>, bool, bool) {
    let mut pos = Vec::new();
    let mut uvs = Vec::new();
    let mut tris = Vec::new();
    let mut has_uv = false;
    let mut neg_det = false;
    for xf in &obj.xf {
        let flip = xf.determinant() < 0.0;
        if flip {
            neg_det = true;
        }
        for (md, _) in &obj.parts {
            let base = pos.len() as u32;
            for v in &md.v {
                pos.push(xf.transform_point3(Vec3::from(v.pos)));
                uvs.push(v.uv);
                if v.uv[0] != 0.0 || v.uv[1] != 0.0 {
                    has_uv = true;
                }
            }
            for c in md.i.chunks_exact(3) {
                let tri = if flip { [base + c[0], base + c[2], base + c[1]] } else { [base + c[0], base + c[1], base + c[2]] };
                tris.push(tri);
            }
        }
    }
    (pos, uvs, tris, has_uv, neg_det)
}

pub fn run_check(
    scene_path: &str,
    frames_path: Option<&str>,
    frame: Option<i64>,
    profile: &str,
    max_tris: Option<usize>,
    objects: &[String],
    target: Option<&str>,
) -> Result<Value> {
    if !matches!(profile, "general" | "game" | "print") {
        bail!("invalid profile \"{profile}\". Use: general, game or print");
    }
    // `--target` adds target budgets (triangles, texture) on top of the profile check
    let target = target.map(crate::budgets::find).transpose().map_err(anyhow::Error::msg)?;
    let ctx = eval_scene(scene_path, frames_path, frame)?;
    let selected = select_exp_objects(&ctx.exp, objects, false)?;
    if selected.is_empty() {
        return Ok(json!({"ev": "check", "profile": profile, "frame": ctx.frame_num, "objects": [], "summary": "no mesh to check"}));
    }
    let game = profile == "game";
    let print = profile == "print";
    let budget = max_tris.or(if game { Some(100_000) } else { None });

    // print: the build plate is the lowest point of everything checked, per candidate print direction (metres)
    let print_ups = [
        (Vec3::Z, "+Z"),
        (Vec3::NEG_Z, "-Z"),
        (Vec3::X, "+X"),
        (Vec3::NEG_X, "-X"),
        (Vec3::Y, "+Y"),
        (Vec3::NEG_Y, "-Y"),
    ];
    let us = ctx.scene.unit_scale();
    let plates: Vec<f32> = if print {
        let world: Vec<Vec<Vec3>> = selected.iter().map(|o| collect_world_tris(o).0).collect();
        print_ups
            .iter()
            .map(|(u, _)| {
                world
                    .iter()
                    .flatten()
                    .map(|p| (*p * us).dot(*u))
                    .fold(f32::INFINITY, f32::min)
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut total_tris = 0usize;
    let mut total_errors = 0usize;
    let mut total_warnings = 0usize;
    let mut report_lines = Vec::new();
    let mut items = Vec::new();

    for obj in &selected {
        let (pos, uvs, tris, has_uv, neg_det) = collect_world_tris(obj);
        let s = analyze_triangles(&pos, if has_uv { Some(&uvs) } else { None }, &tris);
        total_tris += s.tris;

        let mut errs: Vec<String> = Vec::new();
        let mut warns: Vec<String> = Vec::new();
        let mut infos: Vec<String> = Vec::new();

        if s.nonmanifold_edges > 0 {
            errs.push(format!("{} non-manifold edges (3+ faces share the same edge)", s.nonmanifold_edges));
        }
        if s.flipped_edges > 0 {
            errs.push(format!("{} edges with flipped normals between neighbouring faces", s.flipped_edges));
        } else if s.closed && s.volume < 0.0 {
            errs.push("inside-out mesh (negative volume: all normals point inwards)".into());
        }
        if s.boundary_edges > 0 {
            let msg = format!("{} boundary edges (open surface)", s.boundary_edges);
            if print {
                errs.push(format!("not watertight: {msg}"));
            } else {
                infos.push(msg);
            }
        }
        if s.degenerate_faces > 0 {
            warns.push(format!("{} degenerate triangles (area ~ 0)", s.degenerate_faces));
        }
        if s.zero_length_edges > 0 {
            warns.push(format!("{} zero-length edges", s.zero_length_edges));
        }
        if neg_det {
            warns.push("transform with a negative scale (mirrored)".into());
        }
        if game {
            match &s.uv {
                None => warns.push("no UV coordinates".into()),
                Some(uv) => {
                    if uv.collapsed_faces > 0 {
                        warns.push(format!("{} faces with zero UV area", uv.collapsed_faces));
                    }
                    if uv.outside > 0 {
                        infos.push(format!("{} corners with UV outside 0..1 (ok if the texture repeats)", uv.outside));
                    }
                }
            }
        }
        if let Some(lim) = budget {
            if s.tris > lim {
                warns.push(format!("{} triangles exceed the budget of {lim}", s.tris));
            }
        }
        if let Some(t) = target {
            let sides = target_texture_sides(&ctx.exp, obj);
            for v in crate::budgets::violations(t, s.tris, &sides) {
                warns.push(format!("target {}: {v}", t.name));
            }
        }
        if print {
            if s.shells > 1 {
                warns.push(format!("{} separate shells (slicers may treat them as loose parts)", s.shells));
            }
            // print sizes are in millimetres whatever the scene's `units`
            infos.push(format!(
                "dimensions {:.1} x {:.1} x {:.1} mm",
                s.size[0] * f64::from(us) * 1000.0,
                s.size[1] * f64::from(us) * 1000.0,
                s.size[2] * f64::from(us) * 1000.0
            ));
            if s.watertight() {
                infos.push(format!(
                    "volume {:.2} cm³",
                    s.volume.abs() * f64::from(us).powi(3) * 1e6
                ));
            }
            // overhangs past 45° need supports; also say which axis-aligned print direction needs the fewest
            let pos: Vec<Vec3> = pos.iter().map(|p| *p * us).collect();
            let (over, total, steepest) = overhang(&pos, &tris, Vec3::Z, 45.0, Some(plates[0]));
            if total > 0.0 && over / total > 0.001 {
                let (best, best_area) = print_ups
                    .iter()
                    .zip(&plates)
                    .map(|((u, n), plate)| (*n, overhang(&pos, &tris, *u, 45.0, Some(*plate)).0))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap_or(("+Z", over));
                let mut msg = format!(
                    "{:.2} cm² ({:.1}% of the surface) faces down more than 45° from vertical (steepest {steepest:.0}°): needs supports",
                    over * 1e4,
                    over / total * 100.0
                );
                if best != "+Z" && best_area < over * 0.7 {
                    msg.push_str(&format!(
                        "; printed with {best} up it would be {:.2} cm²",
                        best_area * 1e4
                    ));
                }
                warns.push(msg);
            } else if total > 0.0 {
                infos.push("no overhang past 45° (prints without supports, +Z up)".into());
            }
        }

        total_errors += errs.len();
        total_warnings += warns.len();
        let state = if s.watertight() {
            "watertight"
        } else if s.closed {
            "closed"
        } else {
            "open"
        };
        let mut line = format!(
            "{}: {}v {}t | {:.3} x {:.3} x {:.3} m | {} shell(s) | {state}",
            obj.name, s.verts, s.tris, s.size[0], s.size[1], s.size[2], s.shells
        );
        for e in &errs {
            line.push_str(&format!("\n  ERROR: {e}"));
        }
        for w in &warns {
            line.push_str(&format!("\n  WARN: {w}"));
        }
        for i in &infos {
            line.push_str(&format!("\n  INFO: {i}"));
        }
        report_lines.push(line);

        let inertia = crate::condition::polyhedral_inertia(&pos, &tris, 1.0);
        let stab = crate::condition::check_stability(&pos, &tris);
        items.push(json!({
            "name": obj.name,
            "verts": s.verts,
            "tris": s.tris,
            "shells": s.shells,
            "euler_genus": s.euler_genus,
            "state": state,
            "size_m": [s.size[0], s.size[1], s.size[2]],
            "area_m2": s.area,
            "volume_m3": if s.closed { Some(s.volume) } else { None },
            "center_of_mass": inertia.center_of_mass,
            "inertia_tensor": inertia.inertia,
            "stable": stab.stable,
            "stability_margin_m": stab.margin_m,
            "boundary_edges": s.boundary_edges,
            "nonmanifold_edges": s.nonmanifold_edges,
            "flipped_edges": s.flipped_edges,
            "degenerate_faces": s.degenerate_faces,
            "errors": errs,
            "warnings": warns,
            "info": infos,
        }));
    }

    // Same-facing coplanar faces (z-fighting): across objects, and duplicated faces inside one object
    let world: Vec<(Vec<Vec3>, Vec<[u32; 3]>)> = selected.iter().map(|o| { let (p, _, t, _, _) = collect_world_tris(o); (p, t) }).collect();
    let refs: Vec<(&[Vec3], &[[u32; 3]])> = world.iter().map(|(p, t)| (p.as_slice(), t.as_slice())).collect();
    let mut coplanar = Vec::new();
    for h in crate::coplanar::find(&refs, 1e-4 / f64::from(us), 1e-6 / f64::from(us * us)) {
        let (na, nb) = (selected[h.a].name.as_str(), selected[h.b].name.as_str());
        let cm2 = h.area * f64::from(us * us) * 1e4;
        let msg = if h.a == h.b {
            format!("{cm2:.2} cm² of duplicated faces (same plane, same side): z-fighting flicker; delete the copy")
        } else {
            format!("{cm2:.2} cm² of faces coplanar with \"{nb}\" (same plane, same side): z-fighting flicker; move one by 0.5 mm or more, or remove the hidden face")
        };
        if let Some(item) = items.get_mut(h.a) {
            if let Some(w) = item["warnings"].as_array_mut() {
                w.push(json!(msg));
            }
        }
        if let (true, Some(item)) = (h.a != h.b, items.get_mut(h.b)) {
            if let Some(w) = item["warnings"].as_array_mut() {
                w.push(json!(format!("{cm2:.2} cm² of faces coplanar with \"{na}\" (same plane, same side): z-fighting flicker; move one by 0.5 mm or more, or remove the hidden face")));
            }
        }
        report_lines.push(format!("{na} / {nb}: WARN coplanar faces, {cm2:.2} cm² at [{:.3}, {:.3}, {:.3}]", h.at[0], h.at[1], h.at[2]));
        total_warnings += if h.a == h.b { 1 } else { 2 };
        coplanar.push(json!({"a": na, "b": nb, "area_cm2": (cm2 * 100.0).round() / 100.0, "triangle_pairs": h.triangle_pairs, "at": h.at}));
    }

    // Pairwise contact graph between the selected objects (INTERSECTING / CONTACT / NEAR_GAP / DISJOINT)
    let mut contacts = Vec::new();
    let boxes: Vec<(&str, Aabb)> = selected.iter().map(|o| (o.name.as_str(), obj_world_aabb(o))).collect();
    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            let (na, ba) = boxes[i];
            let (nb, bb) = boxes[j];
            if !ba.is_valid() || !bb.is_valid() {
                continue;
            }
            let gap = aabb_gap(ba, bb);
            let max_gap = gap.x.max(gap.y).max(gap.z);
            let status = if max_gap < -1e-3 {
                "INTERSECTING"
            } else if max_gap <= 5e-3 {
                "CONTACT"
            } else if max_gap <= 0.05 {
                "NEAR_GAP"
            } else {
                "DISJOINT"
            };
            if status != "DISJOINT" {
                contacts.push(json!({
                    "a": na,
                    "b": nb,
                    "status": status,
                    "gap_m": (max_gap * 10000.0).round() / 10000.0,
                }));
            }
        }
    }

    let ok = total_errors == 0;
    let summary = format!(
        "profile={profile} | {} object(s) | {total_tris} triangles | {} contact(s) | {} coplanar overlap(s) | {total_errors} error(s), {total_warnings} warning(s)",
        items.len(),
        contacts.len(),
        coplanar.len()
    );
    Ok(json!({
        "ev": "check",
        "ok": ok,
        "profile": profile,
        "frame": ctx.frame_num,
        "total_tris": total_tris,
        "errors": total_errors,
        "warnings": total_warnings,
        "summary": summary,
        "report": report_lines.join("\n"),
        "warns": ctx.warns,
        "contacts": contacts,
        "coplanar": coplanar,
        "objects": items,
        "target": target.map(crate::budgets::json_of),
    }))
}

// ------------------------------------------------------------------ spatial measurement (measure)

/// Textures used by an object's materials, as (path, width, height). Files are read only for their header
/// (`image::image_dimensions`); textures already in memory use the size they carry.
fn target_texture_sides(exp: &ExpScene, obj: &crate::export::ExpObj) -> Vec<(String, u32, u32)> {
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for (_, mat) in &obj.parts {
        let Some(m) = exp.mats.get(*mat) else { continue };
        for img in m.img.iter().flatten() {
            if !seen.insert(*img) {
                continue;
            }
            match exp.imgs.get(*img) {
                Some(crate::export::ImgSrc::File(p)) => {
                    if let Ok((w, h)) = image::image_dimensions(p) {
                        out.push((p.clone(), w, h));
                    }
                }
                Some(crate::export::ImgSrc::Rgba { w, h, .. }) => out.push((format!("in-memory texture #{img}"), *w, *h)),
                None => {}
            }
        }
    }
    out
}

pub(crate) fn point_tri_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f32, Vec3) {
    // Ericson, Real-Time Collision Detection (ClosestPtPointTriangle)
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (p.distance_squared(a), a);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (p.distance_squared(b), b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = a + ab * v;
        return (p.distance_squared(q), q);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (p.distance_squared(c), c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = a + ac * w;
        return (p.distance_squared(q), q);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = b + (c - b) * w;
        return (p.distance_squared(q), q);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q = a + ab * v + ac * w;
    (p.distance_squared(q), q)
}

pub(crate) fn nearest_surface(pts_a: &[Vec3], pts_b: &[Vec3], tris_b: &[[u32; 3]]) -> Option<(f32, Vec3, Vec3)> {
    if pts_a.is_empty() || tris_b.is_empty() {
        return None;
    }
    let step_a = (pts_a.len() / 512).max(1);
    let step_t = (tris_b.len() / 2048).max(1);
    let mut best_d2 = f32::INFINITY;
    let mut best_pair = (Vec3::ZERO, Vec3::ZERO);
    for &p in pts_a.iter().step_by(step_a) {
        for &[i0, i1, i2] in tris_b.iter().step_by(step_t) {
            let (d2, q) = point_tri_dist_sq(p, pts_b[i0 as usize], pts_b[i1 as usize], pts_b[i2 as usize]);
            if d2 < best_d2 {
                best_d2 = d2;
                best_pair = (p, q);
            }
        }
    }
    if best_d2.is_finite() {
        Some((best_d2.sqrt(), best_pair.0, best_pair.1))
    } else {
        None
    }
}

fn aabb_gap(a: Aabb, b: Aabb) -> Vec3 {
    Vec3::new(
        (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0),
        (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0),
        (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0),
    )
}

pub fn run_measure(
    scene_path: &str,
    frames_path: Option<&str>,
    frame: Option<i64>,
    action: &str,
    objects: &[String],
) -> Result<Value> {
    let ctx = eval_scene(scene_path, frames_path, frame)?;
    match action {
        "bounds" => {
            let selected = select_exp_objects(&ctx.exp, objects, false)?;
            let mut total = Aabb::empty();
            let mut rows = Vec::new();
            let mut lines = Vec::new();
            for o in selected {
                let b = obj_world_aabb(o);
                if !b.is_valid() {
                    continue;
                }
                total.merge(b);
                lines.push(format!(
                    "{}: min {} max {} | center {} | size {}",
                    o.name,
                    fmt3(b.min),
                    fmt3(b.max),
                    fmt3(b.center()),
                    fmt3(b.size())
                ));
                rows.push(json!({
                    "name": o.name,
                    "min": r3(b.min),
                    "max": r3(b.max),
                    "center": r3(b.center()),
                    "size": r3(b.size()),
                }));
            }
            let overall = if total.is_valid() {
                json!({"min": r3(total.min), "max": r3(total.max), "center": r3(total.center()), "size": r3(total.size())})
            } else {
                Value::Null
            };
            Ok(json!({
                "ev": "measure",
                "action": "bounds",
                "frame": ctx.frame_num,
                "overall": overall,
                "objects": rows,
                "report": lines.join("\n"),
            }))
        }
        "distance" => {
            let selected = select_exp_objects(&ctx.exp, objects, false)?;
            anyhow::ensure!(selected.len() == 2, "measure distance needs exactly 2 objects (got {})", selected.len());
            let (oa, ob) = (selected[0], selected[1]);
            let (ba, bb) = (obj_world_aabb(oa), obj_world_aabb(ob));
            let gap = aabb_gap(ba, bb);
            let aabb_overlap = gap.length_squared() == 0.0;
            let (orig_a, orig_b) = (
                oa.xf.first().map(|m| m.transform_point3(Vec3::ZERO)).unwrap_or(ba.center()),
                ob.xf.first().map(|m| m.transform_point3(Vec3::ZERO)).unwrap_or(bb.center()),
            );
            let orig_d = orig_a.distance(orig_b);
            let (pa, _, ta, _, _) = collect_world_tris(oa);
            let (pb, _, tb, _, _) = collect_world_tris(ob);
            let ab = nearest_surface(&pa, &pb, &tb);
            let ba_s = nearest_surface(&pb, &pa, &ta).map(|(d, q, p)| (d, p, q));
            let best = match (ab, ba_s) {
                (Some(x), Some(y)) => Some(if x.0 <= y.0 { x } else { y }),
                (x, y) => x.or(y),
            };
            let mut report = format!(
                "{} -> {}\n  origins: {:.4} m apart, offset {}\n  aabb gap: {} ({})",
                oa.name,
                ob.name,
                orig_d,
                fmt3(orig_b - orig_a),
                fmt3(gap),
                if aabb_overlap { "AABBs overlap" } else { "separate" }
            );
            let surface_json = if let Some((d, p_on_a, p_on_b)) = best {
                report.push_str(&format!(
                    "\n  surface closest: {:.4} m ({} at {}, {} at {})",
                    d,
                    fmt3(p_on_a),
                    oa.name,
                    fmt3(p_on_b),
                    ob.name
                ));
                json!({"distance_m": d, "point_a": r3(p_on_a), "point_b": r3(p_on_b)})
            } else {
                Value::Null
            };
            Ok(json!({
                "ev": "measure",
                "action": "distance",
                "frame": ctx.frame_num,
                "a": oa.name,
                "b": ob.name,
                "origin_distance_m": orig_d,
                "origin_offset": r3(orig_b - orig_a),
                "aabb_gap": r3(gap),
                "aabb_overlap": aabb_overlap,
                "surface": surface_json,
                "report": report,
            }))
        }
        "overlaps" => {
            let selected = select_exp_objects(&ctx.exp, objects, true)?;
            let bbs: Vec<(&str, Aabb)> = selected
                .iter()
                .map(|o| (o.name.as_str(), obj_world_aabb(o)))
                .filter(|(_, b)| b.is_valid())
                .collect();
            let mut pairs = Vec::new();
            let mut lines = Vec::new();
            for i in 0..bbs.len() {
                for j in (i + 1)..bbs.len() {
                    let gap = aabb_gap(bbs[i].1, bbs[j].1);
                    if gap.length_squared() == 0.0 {
                        let ov_min = bbs[i].1.min.max(bbs[j].1.min);
                        let ov_max = bbs[i].1.max.min(bbs[j].1.max);
                        let ov_sz = (ov_max - ov_min).max(Vec3::ZERO);
                        lines.push(format!("{} <-> {}: overlap AABB {}", bbs[i].0, bbs[j].0, fmt3(ov_sz)));
                        pairs.push(json!({"a": bbs[i].0, "b": bbs[j].0, "overlap_size": r3(ov_sz)}));
                    }
                }
            }
            Ok(json!({
                "ev": "measure",
                "action": "overlaps",
                "frame": ctx.frame_num,
                "count": pairs.len(),
                "pairs": pairs,
                "report": if lines.is_empty() { "no AABB overlap found".into() } else { lines.join("\n") },
            }))
        }
        other => bail!("invalid action \"{other}\". Use: bounds, distance or overlaps"),
    }
}

// ------------------------------------------------------------------ scene summary (inspect)

fn kind_info(k: &scene::Kind) -> (&'static str, Option<&str>, usize) {
    match k {
        scene::Kind::Empty => ("empty", None, 0),
        scene::Kind::Mesh { mat, modifiers, .. } => ("mesh", mat.as_deref(), modifiers.len()),
        scene::Kind::Light { .. } => ("light", None, 0),
        scene::Kind::Fog { .. } => ("fog", None, 0),
        scene::Kind::Glb { .. } => ("glb", None, 0),
        scene::Kind::Curve { .. } => ("curve", None, 0),
        scene::Kind::Particles(_) => ("particles", None, 0),
        scene::Kind::Hair { mat, .. } => ("hair", mat.as_deref(), 0),
        _ => ("other", None, 0),
    }
}

/// The raw JSON of one object of a scene file (for its fingerprint, as `edit-scene --identity` checks it).
fn object_json(scene_path: &str, name: &str) -> Option<Value> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(scene_path).ok()?).ok()?;
    v.get("objects")?.as_array()?.iter().find(|o| o.get("name").and_then(|n| n.as_str()) == Some(name)).cloned()
}

pub fn run_inspect(
    scene_path: &str,
    frames_path: Option<&str>,
    frame: Option<i64>,
    object_name: Option<&str>,
) -> Result<Value> {
    let ctx = eval_scene(scene_path, frames_path, frame)?;
    let exp_map: HashMap<&str, &crate::export::ExpObj> =
        ctx.exp.objs.iter().map(|o| (o.name.as_str(), o)).collect();

    if let Some(name) = object_name {
        let Some(so) = ctx.scene.objects.iter().find(|o| o.name == name) else {
            let valid: Vec<&str> = ctx.scene.objects.iter().map(|o| o.name.as_str()).collect();
            bail!("object \"{name}\" not found. Available: {}", valid.join(", "));
        };
        let (kind_name, mat_name, mod_count) = kind_info(&so.kind);
        let bounds = exp_map.get(name).map(|eo| {
            let b = obj_world_aabb(eo);
            let tris: usize = eo.parts.iter().map(|(m, _)| m.i.len() / 3).sum::<usize>() * eo.xf.len();
            json!({
                "min": r3(b.min),
                "max": r3(b.max),
                "center": r3(b.center()),
                "size": r3(b.size()),
                "tris": tris,
                "instances": eo.xf.len(),
            })
        });
        return Ok(json!({
            "ev": "inspect",
            "frame": ctx.frame_num,
            "object": {
                "name": so.name,
                "kind": kind_name,
                "loc": so.loc,
                "rot": so.rot,
                "scale": so.scale,
                "mat": mat_name,
                "parent": so.parent,
                "hide": so.hide,
                "modifiers": mod_count,
                "bounds": bounds,
                "props": so.props,
                "fp": crate::rehearse::fingerprint(&object_json(scene_path, name).unwrap_or(Value::Null)),
            }
        }));
    }

    let mut objs_json = Vec::new();
    let mut lines = Vec::new();
    let mut total_tris = 0usize;
    let mut lights = 0usize;

    for so in &ctx.scene.objects {
        let (kind_name, mat_name, _) = kind_info(&so.kind);
        if matches!(so.kind, scene::Kind::Light { .. }) {
            lights += 1;
        }
        let eo = exp_map.get(so.name.as_str());
        let tris = eo.map(|e| e.parts.iter().map(|(m, _)| m.i.len() / 3).sum::<usize>() * e.xf.len()).unwrap_or(0);
        total_tris += tris;
        let b = eo.map(|e| obj_world_aabb(e)).filter(|b| b.is_valid());
        let sz = b.map(|b| format!(" | size {}", fmt3(b.size()))).unwrap_or_default();
        lines.push(format!(
            "- {} [{}] mat={} loc={} tris={tris}{sz}",
            so.name,
            kind_name,
            mat_name.unwrap_or("-"),
            fmt3(Vec3::from(so.loc))
        ));
        objs_json.push(json!({
            "name": so.name,
            "kind": kind_name,
            "mat": mat_name,
            "loc": so.loc,
            "tris": tris,
            "size": b.map(|b| r3(b.size())),
            "center": b.map(|b| r3(b.center())),
        }));
        if let Some(p) = &so.props {
            let o = objs_json.last_mut().unwrap();
            for k in ["ifc_class", "guid", "storey"] {
                if let Some(v) = p.get(k) {
                    o[k] = v.clone();
                }
            }
        }
    }

    let mut mats: Vec<&String> = ctx.scene.materials.keys().collect();
    mats.sort();

    Ok(json!({
        "ev": "inspect",
        "frame": ctx.frame_num,
        "resolution": [ctx.scene.width, ctx.scene.height],
        "format": ctx.scene.format,
        "engine": ctx.scene.post.engine,
        "fps": ctx.scene.fps,
        "object_count": ctx.scene.objects.len(),
        "light_count": lights,
        "total_tris": total_tris,
        "materials": mats,
        "anim_curves": ctx.scene.anim.len(),
        "warns": ctx.warns,
        "objects": objs_json,
        "report": format!(
            "scene {}x{} ({}, engine={}) | {} object(s), {} light(s), {} material(s), {total_tris} triangles\n{}",
            ctx.scene.width,
            ctx.scene.height,
            ctx.scene.format,
            ctx.scene.post.engine,
            ctx.scene.objects.len(),
            lights,
            mats.len(),
            lines.join("\n")
        ),
    }))
}

// ------------------------------------------------------------------ automatic staging (stage)

pub fn angle_dir(name: &str) -> Option<Vec3> {
    Some(match name {
        "front" => Vec3::new(0.0, -1.0, 0.0),
        "back" => Vec3::new(0.0, 1.0, 0.0),
        "right" => Vec3::new(1.0, 0.0, 0.0),
        "left" => Vec3::new(-1.0, 0.0, 0.0),
        "top" => Vec3::new(0.0, 0.0, 1.0),
        "bottom" => Vec3::new(0.0, 0.0, -1.0),
        "iso" => Vec3::new(1.0, -1.0, 0.72).normalize(),
        "iso_back" => Vec3::new(-1.0, 1.0, 0.72).normalize(),
        _ => return None,
    })
}

/// Computes the position and target of a perspective camera (36 mm sensor) that frames `b` comfortably.
pub fn frame_camera(b: Aabb, dir: Vec3, lens_mm: f32, margin: f32) -> ([f32; 3], [f32; 3]) {
    let dir = dir.normalize_or_zero();
    let dir = if dir.length_squared() < 1e-6 { Vec3::new(1.0, -1.0, 0.72).normalize() } else { dir };
    let up_hint = if dir.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
    let right = up_hint.cross(dir).normalize();
    let up = dir.cross(right);
    let center = b.center();
    let (mut hw, mut hh, mut depth) = (0.0f32, 0.0f32, 0.0f32);
    for c in b.corners() {
        let rel = c - center;
        hw = hw.max(rel.dot(right).abs());
        hh = hh.max(rel.dot(up).abs());
        depth = depth.max(rel.dot(dir).abs());
    }
    let half_extent = hw.max(hh).max(0.05) * margin;
    // tan(hfov/2) = 18 / lens_mm (sensor 36mm)
    let tan_half = (18.0 / lens_mm.max(10.0)).max(0.05);
    let dist = depth + half_extent / tan_half;
    let pos = center + dir * dist.max(0.2);
    (pos.to_array(), center.to_array())
}

pub fn run_stage(
    scene_path: &str,
    out_scene: Option<&str>,
    frames_out: Option<&str>,
    view: &str,
    preset: &str,
    objects: &[String],
) -> Result<Value> {
    let dir = angle_dir(view).ok_or_else(|| {
        anyhow::anyhow!("invalid view \"{view}\". Use: iso, iso_back, front, back, right, left, top, bottom")
    })?;
    if !matches!(preset, "studio" | "dark" | "bright") {
        bail!("invalid preset \"{preset}\". Use: studio, dark or bright");
    }

    let ctx = eval_scene(scene_path, None, None)?;
    let targets = select_exp_objects(&ctx.exp, objects, true)?;
    let mut bounds = Aabb::empty();
    for o in &targets {
        bounds.merge(obj_world_aabb(o));
    }
    if !bounds.is_valid() {
        bounds = Aabb { min: Vec3::splat(-1.0), max: Vec3::splat(1.0) };
    }

    let center = bounds.center();
    let radius = (bounds.size().length() * 0.5).max(0.5);
    let (cam_pos, cam_target) = frame_camera(bounds, dir, 50.0, 1.35);

    // Edits the raw JSON keeping the rest of the scene
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(scene_path)?)?;
    let root = doc.as_object_mut().ok_or_else(|| anyhow::anyhow!("scene.json is not a JSON object"))?;

    let (bg_color, ground_color, key_e, fill_e, rim_e) = match preset {
        "dark" => ([0.02, 0.025, 0.035], [0.06, 0.065, 0.075], 90.0, 28.0, 55.0),
        "bright" => ([0.55, 0.58, 0.62], [0.65, 0.65, 0.65], 120.0, 55.0, 45.0),
        _ => ([0.10, 0.11, 0.13], [0.22, 0.23, 0.25], 100.0, 38.0, 50.0),
    };
    let e_scale = (radius / 1.5).powi(2).max(0.25);

    // World
    root.insert("world".into(), json!({"color": bg_color}));

    // Floor material
    let mats = root.entry("materials").or_insert_with(|| json!({})).as_object_mut().unwrap();
    mats.insert(
        "Stage_GroundMat".into(),
        json!({"base": ground_color, "rough": 0.72, "metal": 0.0}),
    );

    // Remove old Stage_* objects and add new ones
    let objs = root.entry("objects").or_insert_with(|| json!([])).as_array_mut().unwrap();
    objs.retain(|o| !o.get("name").and_then(|n| n.as_str()).is_some_and(|n| n.starts_with("Stage_")));

    let ground_size = (radius * 10.0).max(6.0);
    let key_pos = center + Vec3::new(radius * 2.2, -radius * 2.0, radius * 2.4);
    let fill_pos = center + Vec3::new(-radius * 2.4, -radius * 1.4, radius * 1.2);
    let rim_pos = center + Vec3::new(-radius * 0.8, radius * 2.5, radius * 2.0);

    objs.push(json!({
        "name": "Stage_Ground",
        "kind": "mesh",
        "mesh": {"prim": "plane", "size": [ground_size, ground_size]},
        "loc": [center.x, center.y, bounds.min.z - 0.001],
        "mat": "Stage_GroundMat"
    }));
    objs.push(json!({
        "name": "Stage_Key",
        "kind": "light",
        "type": "POINT",
        "loc": key_pos.to_array(),
        "color": [1.0, 0.96, 0.90],
        "energy": key_e * e_scale,
        "size": radius * 0.45
    }));
    objs.push(json!({
        "name": "Stage_Fill",
        "kind": "light",
        "type": "POINT",
        "loc": fill_pos.to_array(),
        "color": [0.82, 0.90, 1.0],
        "energy": fill_e * e_scale,
        "size": radius * 0.7
    }));
    objs.push(json!({
        "name": "Stage_Rim",
        "kind": "light",
        "type": "POINT",
        "loc": rim_pos.to_array(),
        "color": [0.95, 0.97, 1.0],
        "energy": rim_e * e_scale,
        "size": radius * 0.35
    }));

    // Validate before writing
    let _: scene::Scene = scene::from_value(doc.clone(), None).context("stage: invalid resulting scene")?;
    let dest_scene = out_scene.unwrap_or(scene_path);
    let txt = serde_json::to_string_pretty(&doc)?;
    std::fs::write(dest_scene, txt.as_bytes()).with_context(|| format!("writing {dest_scene}"))?;

    let cam_line = json!({
        "f": 1,
        "cam": {"pos": cam_pos, "target": cam_target, "lens": 50.0},
        "env": {"world": 0.45, "exposure": 0.0}
    });
    if let Some(fp) = frames_out {
        std::fs::write(fp, format!("{cam_line}\n")).with_context(|| format!("writing {fp}"))?;
    }

    Ok(json!({
        "ev": "stage",
        "scene": dest_scene,
        "frames": frames_out,
        "preset": preset,
        "view": view,
        "bounds": {"min": r3(bounds.min), "max": r3(bounds.max), "center": r3(center), "size": r3(bounds.size())},
        "cam": cam_line["cam"],
    }))
}

// ------------------------------------------------------------------ scene diff for edit-scene

/// Produces a compact summary of the differences between two `scene.json` (before and after a patch).
pub fn diff_scene_json(before: &Value, after: &Value) -> Value {
    let mut added_objs = Vec::new();
    let mut removed_objs = Vec::new();
    let mut changed_objs = Vec::new();

    fn obj_map(v: &Value) -> BTreeMap<String, &Value> {
        v.get("objects")
            .and_then(|o| o.as_array())
            .map(|arr| {
                arr.iter()
                    .enumerate()
                    .map(|(i, o)| {
                        let name = o.get("name").and_then(|n| n.as_str()).map(String::from).unwrap_or_else(|| format!("#{i}"));
                        (name, o)
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
    let bm = obj_map(before);
    let am = obj_map(after);
    let all_names: HashSet<&String> = bm.keys().chain(am.keys()).collect();
    let mut sorted_names: Vec<&String> = all_names.into_iter().collect();
    sorted_names.sort();
    for name in sorted_names {
        match (bm.get(name), am.get(name)) {
            (None, Some(_)) => added_objs.push(name.clone()),
            (Some(_), None) => removed_objs.push(name.clone()),
            (Some(b), Some(a)) if b != a => {
                let mut fields = Vec::new();
                if let (Some(bo), Some(ao)) = (b.as_object(), a.as_object()) {
                    let keys: HashSet<&String> = bo.keys().chain(ao.keys()).collect();
                    let mut ks: Vec<&String> = keys.into_iter().collect();
                    ks.sort();
                    for k in ks {
                        if bo.get(k) != ao.get(k) {
                            fields.push(k.clone());
                        }
                    }
                }
                changed_objs.push(json!({"name": name, "fields": fields}));
            }
            _ => {}
        }
    }

    fn mat_keys(v: &Value) -> BTreeMap<String, &Value> {
        v.get("materials")
            .and_then(|m| m.as_object())
            .map(|o| o.iter().map(|(k, v)| (k.clone(), v)).collect())
            .unwrap_or_default()
    }
    let bmat = mat_keys(before);
    let amat = mat_keys(after);
    let mut mats_changed = Vec::new();
    for (k, v) in &amat {
        if bmat.get(k) != Some(v) {
            mats_changed.push(format!("+/{k}"));
        }
    }
    for k in bmat.keys() {
        if !amat.contains_key(k) {
            mats_changed.push(format!("-{k}"));
        }
    }

    let mut top_changed = Vec::new();
    for k in ["width", "height", "ss", "fps", "quality", "format", "world", "post", "anim", "drivers", "compositor"] {
        if before.get(k) != after.get(k) {
            top_changed.push(k);
        }
    }

    json!({
        "objects_added": added_objs,
        "objects_removed": removed_objs,
        "objects_changed": changed_objs,
        "materials_changed": mats_changed,
        "top_changed": top_changed,
    })
}

#[cfg(test)]
mod tests {

    #[test]
    fn overhang_counts_faces_looking_down_but_not_the_plate() {
        // a unit cube resting on z = 0: the bottom lies on the plate, nothing else faces down
        let pos: Vec<Vec3> = (0..8)
            .map(|i| Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32))
            .collect();
        let quads = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let tris: Vec<[u32; 3]> = quads
            .iter()
            .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
            .collect();
        let (over, total, _) = overhang(&pos, &tris, Vec3::Z, 45.0, None);
        assert!(over < 1e-9 && (total - 6.0).abs() < 1e-5, "{over} {total}");
        // lifted off the plate (a bridge), the bottom face needs support: 1 m² at 90°
        let lifted: Vec<Vec3> = pos.iter().map(|p| *p + Vec3::Z).collect();
        let mut both = pos.clone();
        both.extend(lifted.iter().map(|p| *p + Vec3::new(3.0, 0.0, 0.0)));
        let mut t2 = tris.clone();
        t2.extend(tris.iter().map(|t| t.map(|i| i + 8)));
        let (over, _, steep) = overhang(&both, &t2, Vec3::Z, 45.0, None);
        assert!(
            (over - 1.0).abs() < 1e-5 && (steep - 90.0).abs() < 0.1,
            "{over} {steep}"
        );
    }
    use super::*;

    fn unit_cube() -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let p = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(0.0, 1.0, 1.0),
        ];
        // Outward CCW faces
        let t = vec![
            [0, 2, 1], [0, 3, 2], // bottom -Z
            [4, 5, 6], [4, 6, 7], // top +Z
            [0, 1, 5], [0, 5, 4], // front -Y
            [2, 3, 7], [2, 7, 6], // back +Y
            [1, 2, 6], [1, 6, 5], // right +X
            [3, 0, 4], [3, 4, 7], // left -X
        ];
        (p, t)
    }

    #[test]
    fn cube_is_watertight_with_volume_one() {
        let (p, t) = unit_cube();
        let a = analyze_triangles(&p, None, &t);
        assert!(a.watertight());
        assert_eq!(a.shells, 1);
        assert_eq!(a.boundary_edges, 0);
        assert_eq!(a.nonmanifold_edges, 0);
        assert_eq!(a.flipped_edges, 0);
        assert!((a.volume - 1.0).abs() < 1e-5, "vol={}", a.volume);
        assert!((a.area - 6.0).abs() < 1e-5, "area={}", a.area);
    }

    #[test]
    fn open_box_detects_boundary_edges() {
        let (p, mut t) = unit_cube();
        t.truncate(10); // remove left face
        let a = analyze_triangles(&p, None, &t);
        assert!(!a.closed);
        assert!(!a.watertight());
        assert_eq!(a.boundary_edges, 4);
    }

    #[test]
    fn flipped_face_detects_flipped_edges() {
        let (p, mut t) = unit_cube();
        t[0].swap(1, 2); // flip one triangle
        let a = analyze_triangles(&p, None, &t);
        assert!(a.flipped_edges > 0);
        assert!(!a.watertight());
    }

    #[test]
    fn diff_scene_reports_changes() {
        let b = json!({"width": 640, "objects": [{"name": "A", "loc": [0, 0, 0]}, {"name": "B", "loc": [1, 0, 0]}], "materials": {"m1": {"rough": 0.5}}});
        let a = json!({"width": 1280, "objects": [{"name": "A", "loc": [0, 0, 2]}, {"name": "C", "loc": [0, 0, 0]}], "materials": {"m1": {"rough": 0.2}}});
        let d = diff_scene_json(&b, &a);
        assert_eq!(d["objects_added"], json!(["C"]));
        assert_eq!(d["objects_removed"], json!(["B"]));
        assert_eq!(d["objects_changed"][0]["name"], "A");
        assert_eq!(d["objects_changed"][0]["fields"], json!(["loc"]));
        assert_eq!(d["top_changed"], json!(["width"]));
    }
}
