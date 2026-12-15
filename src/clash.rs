//! Clash detection (`lampiao clash`), in the spirit of ifcclash / Navisworks clash tests.
//!
//! Two kinds of clash between objects of group A and group B (all against all when no group is given):
//! - `hard`: the surfaces cross (a triangle-triangle intersection that is not mere face contact, within
//!   `--tolerance`), or one object sits entirely inside the other (`contained`);
//! - `clearance`: no hard clash, but the surfaces come closer than `--clearance` (soft / clearance clash).
//!
//! Results are grouped by the pair of group keys (`--group-by ifc_class|material|<prop>|object`), written as
//! JSON, merged into `review.json` as 3D pins (which `lampiao ui` shows) and optionally exported as a BCF 2.1
//! archive (`--bcf clashes.bcfzip`) whose topics carry the IFC GUIDs of the two objects.
//!
//! `--camera` instead walks the take (every `--every N` frames, default 12, and the last one) and reports the
//! frames where the camera sits inside a closed object. From inside, the depth AOV only sees the inner walls at
//! an ordinary distance, so the `--strict` render oracle passes such a frame. An object that also holds the
//! camera target and is at least 1.5 m across in every direction (a room, a sky dome) is the set the shot plays
//! in and is not reported; a smaller one (a lens pushed into a head) is. Adapted from the Imaginaí studio's
//! posed-mesh QA.

use crate::export::ExpObj;
use crate::inspect::{collect_world_tris, eval_scene, nearest_surface, Aabb};
use anyhow::{Context, Result};
use glam::Vec3;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

/// One object ready for clash tests: world triangles and bounds.
pub struct Body {
    pub name: String,
    pub props: Value,
    pub material: String,
    pub pos: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    pub bb: Aabb,
}

impl Body {
    pub fn from_exp(o: &ExpObj, props: Value, material: String) -> Body {
        let (pos, _, tris, _, _) = collect_world_tris(o);
        let mut bb = Aabb::empty();
        for p in &pos {
            bb.expand(*p);
        }
        Body { name: o.name.clone(), props, material, pos, tris, bb }
    }
    fn tri(&self, t: usize) -> [Vec3; 3] {
        let [a, b, c] = self.tris[t];
        [self.pos[a as usize], self.pos[b as usize], self.pos[c as usize]]
    }
}

fn tri_bb(t: &[Vec3; 3]) -> Aabb {
    let mut b = Aabb::empty();
    for p in t {
        b.expand(*p);
    }
    b
}

fn overlap(a: &Aabb, b: &Aabb, pad: f32) -> bool {
    a.min.x <= b.max.x + pad && b.min.x <= a.max.x + pad && a.min.y <= b.max.y + pad && b.min.y <= a.max.y + pad && a.min.z <= b.max.z + pad && b.min.z <= a.max.z + pad
}

/// Interval of a triangle on the line `o + t·d` cut by the plane of the other triangle (`dist` = signed distances).
fn interval(v: &[Vec3; 3], dist: [f32; 3], o: Vec3, d: Vec3) -> Option<(f32, f32)> {
    let proj: Vec<f32> = v.iter().map(|p| (*p - o).dot(d)).collect();
    let mut ts = Vec::with_capacity(2);
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let (di, dj) = (dist[i], dist[j]);
        if di == 0.0 {
            ts.push(proj[i]);
        }
        if (di > 0.0 && dj < 0.0) || (di < 0.0 && dj > 0.0) {
            ts.push(proj[i] + (proj[j] - proj[i]) * di / (di - dj));
        }
    }
    if ts.is_empty() {
        return None;
    }
    let lo = ts.iter().cloned().fold(f32::INFINITY, f32::min);
    let hi = ts.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    Some((lo, hi))
}

/// Triangle-triangle crossing (Möller's interval test) that ignores coplanar and edge/face contact within `tol`:
/// returns the length of the shared segment when the triangles truly cross.
pub fn tri_cross(a: &[Vec3; 3], b: &[Vec3; 3], tol: f32) -> Option<f32> {
    let nb = (b[1] - b[0]).cross(b[2] - b[0]);
    let na = (a[1] - a[0]).cross(a[2] - a[0]);
    if nb.length_squared() < 1e-20 || na.length_squared() < 1e-20 {
        return None;
    }
    let (nb, na) = (nb.normalize(), na.normalize());
    let snap = |x: f32| if x.abs() <= tol { 0.0 } else { x };
    let da = [snap(nb.dot(a[0] - b[0])), snap(nb.dot(a[1] - b[0])), snap(nb.dot(a[2] - b[0]))];
    if da.iter().all(|&x| x >= 0.0) || da.iter().all(|&x| x <= 0.0) {
        return None; // all on one side, or touching / coplanar
    }
    let db = [snap(na.dot(b[0] - a[0])), snap(na.dot(b[1] - a[0])), snap(na.dot(b[2] - a[0]))];
    if db.iter().all(|&x| x >= 0.0) || db.iter().all(|&x| x <= 0.0) {
        return None;
    }
    let d = na.cross(nb);
    if d.length_squared() < 1e-12 {
        return None;
    }
    let d = d.normalize();
    let o = a[0];
    let (a0, a1) = interval(a, da, o, d)?;
    let (b0, b1) = interval(b, db, o, d)?;
    let len = a1.min(b1) - a0.max(b0);
    (len > tol).then_some(len)
}

/// Ray-parity point-in-mesh test (+X ray, with a small skew to dodge edges).
pub fn inside(p: Vec3, body: &Body) -> bool {
    parity(p, body, Vec3::new(1.0, 1.3e-3, 0.7e-3).normalize())
}

/// Point-in-mesh by majority over three skewed rays: one ray grazing an edge or leaving through a small hole
/// does not decide alone, and a point next to an open sheet (a floor) is outside.
pub fn inside_votes(p: Vec3, body: &Body) -> bool {
    let dirs = [Vec3::new(1.0, 1.3e-3, 0.7e-3), Vec3::new(0.9e-3, 1.0, 1.1e-3), Vec3::new(0.31, 0.47, 0.83)];
    dirs.iter().filter(|d| parity(p, body, d.normalize())).count() >= 2
}

fn parity(p: Vec3, body: &Body, d: Vec3) -> bool {
    if !overlap(&body.bb, &Aabb { min: p, max: p }, 0.0) {
        return false;
    }
    let mut hits = 0;
    for t in 0..body.tris.len() {
        let [a, b, c] = body.tri(t);
        // Möller–Trumbore
        let e1 = b - a;
        let e2 = c - a;
        let h = d.cross(e2);
        let det = e1.dot(h);
        if det.abs() < 1e-12 {
            continue;
        }
        let f = 1.0 / det;
        let s = p - a;
        let u = f * s.dot(h);
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = s.cross(e1);
        let v = f * d.dot(q);
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        if f * e2.dot(q) > 1e-7 {
            hits += 1;
        }
    }
    hits % 2 == 1
}

/// Hard-clash test between two bodies: crossing triangles (returns the deepest crossing point) or containment.
pub fn hard_clash(a: &Body, b: &Body, tol: f32) -> Option<(&'static str, Vec3, f32)> {
    let mut shared = a.bb;
    shared.min = shared.min.max(b.bb.min - Vec3::splat(tol));
    shared.max = shared.max.min(b.bb.max + Vec3::splat(tol));
    if !shared.is_valid() {
        return None;
    }
    let ta: Vec<(usize, Aabb)> = (0..a.tris.len()).map(|t| (t, tri_bb(&a.tri(t)))).filter(|(_, bb)| overlap(bb, &shared, tol)).collect();
    let tb: Vec<(usize, Aabb)> = (0..b.tris.len()).map(|t| (t, tri_bb(&b.tri(t)))).filter(|(_, bb)| overlap(bb, &shared, tol)).collect();
    let mut best: Option<(Vec3, f32)> = None;
    let budget = 4_000_000usize;
    let mut work = 0usize;
    'outer: for (i, bi) in &ta {
        let tri_a = a.tri(*i);
        for (j, bj) in &tb {
            if !overlap(bi, bj, 0.0) {
                continue;
            }
            work += 1;
            if work > budget {
                break 'outer;
            }
            if let Some(len) = tri_cross(&tri_a, &b.tri(*j), tol) {
                if best.map(|(_, l)| len > l).unwrap_or(true) {
                    let c = (tri_a[0] + tri_a[1] + tri_a[2]) / 3.0;
                    best = Some((c, len));
                }
            }
        }
    }
    if let Some((p, len)) = best {
        return Some(("hard", p, len));
    }
    // containment: a vertex of one well inside the other (no crossing means all of it is)
    let probe = |x: &Body, y: &Body| -> Option<Vec3> {
        if !overlap(&x.bb, &y.bb, 0.0) {
            return None;
        }
        // a point strictly inside x: its box center when that is inside, else the centroid of its first triangle
        // nudged inward along the normal
        let c = x.bb.center();
        let p = if inside(c, x) {
            c
        } else {
            let [a, b, cc] = x.tri(0);
            let n = (b - a).cross(cc - a).normalize_or_zero();
            (a + b + cc) / 3.0 - n * (x.bb.size().min_element().max(1e-4) * 0.01)
        };
        inside(p, y).then_some(p)
    };
    if let Some(p) = probe(a, b).or_else(|| probe(b, a)) {
        return Some(("contained", p, 0.0));
    }
    None
}

/// Selector: comma list of name patterns (`Duct*`) or `prop=value` filters (`ifc_class=IfcDuct*`).
pub fn matches(sel: &str, body: &Body) -> bool {
    sel.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).any(|s| {
        let glob = |pat: &str, v: &str| match pat.strip_suffix('*') {
            Some(pre) => v.starts_with(pre),
            None => v == pat,
        };
        match s.split_once('=') {
            Some((k, pat)) => {
                let v = match k {
                    "name" => Some(body.name.clone()),
                    "material" | "mat" => Some(body.material.clone()),
                    _ => body.props.get(k).map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_string())),
                };
                v.map(|v| glob(pat, &v)).unwrap_or(false)
            }
            None => glob(s, &body.name),
        }
    })
}

fn group_key(b: &Body, by: &str) -> String {
    match by {
        "object" => b.name.clone(),
        "material" => b.material.clone(),
        k => b.props.get(k).and_then(|v| v.as_str()).map(String::from).unwrap_or_else(|| "(none)".into()),
    }
}

/// Deterministic UUID (v4 layout) from text, for BCF topics and viewpoints.
pub fn uuid_from(text: &str) -> String {
    let h = crate::sha256::hex(text.as_bytes());
    format!("{}-{}-4{}-a{}-{}", &h[0..8], &h[8..12], &h[13..16], &h[17..20], &h[20..32])
}

pub struct Opts {
    pub a: Option<String>,
    pub b: Option<String>,
    pub clearance: f32,
    pub tolerance: f32,
    pub group_by: String,
}

pub fn run(bodies: &[Body], o: &Opts) -> Value {
    let ia: Vec<usize> = (0..bodies.len()).filter(|&i| o.a.as_deref().map(|s| matches(s, &bodies[i])).unwrap_or(true)).collect();
    let ib: Vec<usize> = (0..bodies.len()).filter(|&i| o.b.as_deref().map(|s| matches(s, &bodies[i])).unwrap_or(true)).collect();
    let mut clashes = Vec::new();
    let mut groups: BTreeMap<(String, String), (usize, usize)> = BTreeMap::new();
    let mut seen = std::collections::HashSet::new();
    let mut tested = 0usize;
    for &i in &ia {
        for &j in &ib {
            if i == j || !seen.insert((i.min(j), i.max(j))) {
                continue;
            }
            let (a, b) = (&bodies[i], &bodies[j]);
            // parts of one product (same GUID) never clash with each other
            let ga = a.props.get("guid").and_then(|g| g.as_str());
            if ga.is_some() && ga == b.props.get("guid").and_then(|g| g.as_str()) {
                continue;
            }
            if a.tris.is_empty() || b.tris.is_empty() || !overlap(&a.bb, &b.bb, o.clearance.max(o.tolerance)) {
                continue;
            }
            tested += 1;
            let (kind, at, dist) = if let Some((k, p, len)) = hard_clash(a, b, o.tolerance) {
                (k, p, -len)
            } else if o.clearance > 0.0 {
                let near = nearest_surface(&a.pos, &b.pos, &b.tris)
                    .into_iter()
                    .chain(nearest_surface(&b.pos, &a.pos, &a.tris))
                    .min_by(|x, y| x.0.total_cmp(&y.0));
                match near {
                    Some((d, p, q)) if d < o.clearance => ("clearance", (p + q) * 0.5, d),
                    _ => continue,
                }
            } else {
                continue;
            };
            let (ka, kb) = (group_key(a, &o.group_by), group_key(b, &o.group_by));
            let e = groups.entry(if ka <= kb { (ka, kb) } else { (kb, ka) }).or_default();
            if kind == "clearance" {
                e.1 += 1
            } else {
                e.0 += 1
            }
            let r = |x: f32| (x as f64 * 1e4).round() / 1e4;
            clashes.push(json!({
                "a": a.name, "b": b.name, "type": kind,
                "distance_m": r(dist),
                "at": [r(at.x), r(at.y), r(at.z)],
                "guid_a": a.props.get("guid"), "guid_b": b.props.get("guid"),
                "class_a": a.props.get("ifc_class"), "class_b": b.props.get("ifc_class"),
            }));
        }
    }
    let hard = clashes.iter().filter(|c| c["type"] != "clearance").count();
    let by_group: Vec<Value> =
        groups.into_iter().map(|((x, y), (h, c))| json!({"a": x, "b": y, "hard": h, "clearance": c})).collect();
    json!({
        "ev": "clash",
        "ok": hard == 0,
        "pairs_tested": tested,
        "hard": hard,
        "clearance": clashes.len() - hard,
        "tolerance_m": (o.tolerance as f64 * 1e6).round() / 1e6,
        "clearance_m": (o.clearance as f64 * 1e6).round() / 1e6,
        "group_by": o.group_by,
        "by_group": by_group,
        "clashes": clashes,
    })
}

/// Merges the clashes into `review.json` (array of pins `{pos, text, ...}`), replacing earlier clash pins.
pub fn write_review(path: &std::path::Path, rep: &Value) -> Result<usize> {
    let mut pins: Vec<Value> = std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str::<Vec<Value>>(&t).ok())
        .unwrap_or_default();
    pins.retain(|p| p.get("source").and_then(|s| s.as_str()) != Some("clash"));
    let mut n = 0;
    for c in rep["clashes"].as_array().into_iter().flatten() {
        let text = format!(
            "{} clash {} × {} ({} m)",
            c["type"].as_str().unwrap_or(""),
            c["a"].as_str().unwrap_or(""),
            c["b"].as_str().unwrap_or(""),
            c["distance_m"]
        );
        let id = uuid_from(&format!("{}|{}|{}", c["a"], c["b"], c["type"]));
        pins.push(json!({"pos": c["at"], "text": text, "source": "clash", "guid": id, "status": "open",
                         "objects": [c["a"], c["b"]], "ifc_guids": [c["guid_a"], c["guid_b"]]}));
        n += 1;
    }
    std::fs::write(path, serde_json::to_string_pretty(&pins)?)?;
    Ok(n)
}

fn xml(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// BCF 2.1 archive: one topic per clash, with a viewpoint looking at the clash point and the two components
/// selected by IFC GUID (when the objects carry `props.guid`).
pub fn bcf_zip(rep: &Value) -> Vec<u8> {
    let mut files: Vec<(String, Vec<u8>)> = vec![(
        "bcf.version".into(),
        br#"<?xml version="1.0" encoding="UTF-8"?>
<Version VersionId="2.1" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><DetailedVersion>2.1</DetailedVersion></Version>"#
            .to_vec(),
    )];
    for c in rep["clashes"].as_array().into_iter().flatten() {
        let (a, b) = (c["a"].as_str().unwrap_or(""), c["b"].as_str().unwrap_or(""));
        let topic = uuid_from(&format!("topic|{a}|{b}|{}", c["type"]));
        let vp = uuid_from(&format!("vp|{topic}"));
        let at: Vec<f64> = (0..3).map(|k| c["at"][k].as_f64().unwrap_or(0.0)).collect();
        let title = format!("{} clash: {a} × {b}", c["type"].as_str().unwrap_or(""));
        let markup = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<Markup xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <Topic Guid="{topic}" TopicType="Clash" TopicStatus="Open">
    <Title>{}</Title>
    <CreationDate>2000-01-01T00:00:00Z</CreationDate>
    <CreationAuthor>lampiao</CreationAuthor>
    <Description>{} (distance {} m) at [{:.4}, {:.4}, {:.4}]</Description>
  </Topic>
  <Viewpoints Guid="{vp}"><Viewpoint>viewpoint.bcfv</Viewpoint></Viewpoints>
</Markup>"#,
            xml(&title),
            xml(&title),
            c["distance_m"],
            at[0],
            at[1],
            at[2]
        );
        let comp = |g: &Value, name: &str| match g.as_str() {
            Some(g) => format!(r#"<Component IfcGuid="{}" AuthoringToolId="{}"/>"#, xml(g), xml(name)),
            None => format!(r#"<Component AuthoringToolId="{}"/>"#, xml(name)),
        };
        let eye = [at[0] + 4.0, at[1] - 4.0, at[2] + 3.0];
        let dir = {
            let d = [at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            [d[0] / l, d[1] / l, d[2] / l]
        };
        let viewpoint = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<VisualizationInfo Guid="{vp}" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <Components><Selection>{}{}</Selection><Visibility DefaultVisibility="true"/></Components>
  <PerspectiveCamera>
    <CameraViewPoint><X>{:.4}</X><Y>{:.4}</Y><Z>{:.4}</Z></CameraViewPoint>
    <CameraDirection><X>{:.4}</X><Y>{:.4}</Y><Z>{:.4}</Z></CameraDirection>
    <CameraUpVector><X>0</X><Y>0</Y><Z>1</Z></CameraUpVector>
    <FieldOfView>60</FieldOfView>
  </PerspectiveCamera>
</VisualizationInfo>"#,
            comp(&c["guid_a"], a),
            comp(&c["guid_b"], b),
            eye[0],
            eye[1],
            eye[2],
            dir[0],
            dir[1],
            dir[2]
        );
        files.push((format!("{topic}/markup.bcf"), markup.into_bytes()));
        files.push((format!("{topic}/viewpoint.bcfv"), viewpoint.into_bytes()));
    }
    let refs: Vec<(&str, &[u8])> = files.iter().map(|(n, d)| (n.as_str(), d.as_slice())).collect();
    crate::export::zip_store(&refs, false)
}

/// Builds the clash bodies of an evaluated scene (props and first material per object).
pub fn bodies(ctx: &crate::inspect::EvalCtx) -> Vec<Body> {
    let props: HashMap<&str, Value> =
        ctx.scene.objects.iter().map(|o| (o.name.as_str(), o.props.clone().unwrap_or(Value::Null))).collect();
    ctx.exp
        .objs
        .iter()
        .filter(|o| !o.name.starts_with("Stage_"))
        .map(|o| {
            let mat = o.parts.first().and_then(|(_, m)| ctx.exp.mats.get(*m)).map(|m| m.name.clone()).unwrap_or_default();
            Body::from_exp(o, props.get(o.name.as_str()).cloned().unwrap_or(Value::Null), mat)
        })
        .collect()
}

/// Smallest extent (m) of an object that holds both the camera and its target and still counts as the set.
pub const SET_EXTENT: f32 = 1.5;

/// The smallest object that holds the camera, unless it is the set the shot plays inside (see the module notes).
pub fn camera_inside<'a>(bodies: &'a [Body], cam: Vec3, target: Vec3) -> Option<&'a Body> {
    bodies
        .iter()
        .filter(|b| inside_votes(cam, b) && !(inside_votes(target, b) && b.bb.size().min_element() >= SET_EXTENT))
        .min_by(|a, b| a.bb.size().element_product().total_cmp(&b.bb.size().element_product()))
}

/// `clash --camera`: posed objects at every `every` frames (and the last), camera from frames.jsonl.
pub fn camera_run(scene_path: &str, frames_path: Option<&str>, every: usize) -> Result<Value> {
    let (resolved, auto_frames) = crate::cad::resolve(scene_path)?;
    let scene_path = resolved.as_str();
    let frames_path = frames_path.or(auto_frames.as_deref());
    let sc: crate::scene::Scene = crate::scene::read(scene_path)?;
    let mut frames = match frames_path {
        Some(fp) => crate::scene::load_frames(fp)?,
        None => anyhow::bail!("clash --camera: needs frames.jsonl (the camera lives there)"),
    };
    anyhow::ensure!(!frames.is_empty(), "frames.jsonl has no frames");
    crate::curves::apply(&sc, &mut frames)?;
    let base = std::path::Path::new(scene_path).parent().unwrap_or(std::path::Path::new(".")).to_path_buf();
    let mut w = crate::world::World::load_opts(sc.clone(), &frames, &base, true)?;
    let (mut cam, mut hits, mut checked) = (None, Vec::new(), 0usize);
    let last = frames.len() - 1;
    for (k, f) in frames.iter().enumerate() {
        w.frame(f, false);
        if let Some(c) = &f.cam {
            cam = Some(c.clone());
        }
        let Some(c) = cam.as_ref().filter(|_| k % every.max(1) == 0 || k == last) else { continue };
        let (exp, warns) = w.export(f.t.unwrap_or(f.f as f32 / sc.fps))?;
        let ctx = crate::inspect::EvalCtx { scene: sc.clone(), frame_num: f.f, exp, warns };
        checked += 1;
        if let Some(b) = camera_inside(&bodies(&ctx), Vec3::from(c.pos), Vec3::from(c.target)) {
            hits.push(json!({"frame": f.f, "object": b.name, "cam": c.pos}));
        }
    }
    let mut runs: Vec<Value> = Vec::new();
    for h in &hits {
        match runs.last_mut() {
            Some(r) if r["object"] == h["object"] => r["last"] = h["frame"].clone(),
            _ => runs.push(json!({"object": h["object"], "first": h["frame"], "last": h["frame"]})),
        }
    }
    Ok(json!({"ok": hits.is_empty(), "checked_frames": checked, "every": every.max(1), "inside": runs, "frames": hits}))
}

pub fn run_cli(a: &[String]) -> Result<()> {
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    let sp = a.get(2).filter(|x| !x.starts_with("--")).context("clash: missing scene.json")?;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    if a.iter().any(|x| x == "--camera") {
        let every = get("--every").map(|s| s.parse::<usize>().context("--every")).transpose()?.unwrap_or(12);
        let rep = camera_run(sp, fp, every)?;
        if let Some(out) = get("--out") {
            std::fs::write(out, serde_json::to_string_pretty(&rep)?)?;
        }
        println!("{}", serde_json::to_string_pretty(&rep)?);
        return Ok(());
    }
    let frame = get("--frame").map(|s| s.parse::<i64>().context("--frame")).transpose()?;
    let ctx = eval_scene(sp, fp, frame)?;
    let o = Opts {
        a: get("--a"),
        b: get("--b"),
        clearance: get("--clearance").map(|s| s.parse::<f32>().context("--clearance")).transpose()?.unwrap_or(0.0),
        tolerance: get("--tolerance").map(|s| s.parse::<f32>().context("--tolerance")).transpose()?.unwrap_or(1e-3),
        group_by: get("--group-by").unwrap_or_else(|| "ifc_class".into()),
    };
    let mut rep = run(&bodies(&ctx), &o);
    rep["frame"] = json!(ctx.frame_num);
    let review = get("--review").map(std::path::PathBuf::from).or_else(|| {
        a.iter().any(|x| x == "--pins").then(|| std::path::Path::new(sp).parent().unwrap_or(std::path::Path::new(".")).join("review.json"))
    });
    if let Some(rv) = review {
        let n = write_review(&rv, &rep)?;
        rep["review"] = json!({"path": rv, "pins": n});
    }
    if let Some(bcf) = get("--bcf") {
        std::fs::write(&bcf, bcf_zip(&rep))?;
        rep["bcf"] = json!(bcf);
    }
    if let Some(out) = get("--out") {
        std::fs::write(out, serde_json::to_string_pretty(&rep)?)?;
    }
    println!("{}", serde_json::to_string_pretty(&rep)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boxb(name: &str, c: Vec3, s: Vec3) -> Body {
        let mut pos = Vec::new();
        for i in 0..8 {
            pos.push(c + Vec3::new(if i & 1 == 1 { 0.5 } else { -0.5 }, if i & 2 == 2 { 0.5 } else { -0.5 }, if i & 4 == 4 { 0.5 } else { -0.5 }) * s);
        }
        let tris = vec![
            [0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
            [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5],
        ];
        let mut bb = Aabb::empty();
        for p in &pos {
            bb.expand(*p);
        }
        Body { name: name.into(), props: json!({"ifc_class": name}), material: String::new(), pos, tris, bb }
    }

    #[test]
    fn camera_inside_a_prop_but_not_inside_the_room() {
        let room = boxb("room", Vec3::ZERO, Vec3::splat(20.0));
        let prop = boxb("prop", Vec3::new(2.0, 0.0, 0.0), Vec3::ONE);
        let bodies = [room, prop];
        let target = Vec3::new(0.0, 5.0, 0.0);
        assert_eq!(camera_inside(&bodies, Vec3::new(2.1, 0.1, 0.0), target).map(|b| b.name.as_str()), Some("prop"));
        assert!(camera_inside(&bodies, Vec3::new(-3.0, 0.0, 0.0), target).is_none());
        // a lens pushed into the prop, looking at a point inside it, is still inside the prop
        assert_eq!(camera_inside(&bodies, Vec3::new(2.1, 0.1, 0.0), Vec3::new(2.2, 0.0, 0.0)).map(|b| b.name.as_str()), Some("prop"));
    }

    fn opts(clear: f32) -> Opts {
        Opts { a: None, b: None, clearance: clear, tolerance: 1e-3, group_by: "ifc_class".into() }
    }

    #[test]
    fn crossing_touching_contained_and_clearance() {
        let a = boxb("A", Vec3::ZERO, Vec3::ONE);
        // crossing
        let b = boxb("B", Vec3::new(0.7, 0.2, 0.1), Vec3::ONE);
        assert_eq!(hard_clash(&a, &b, 1e-3).map(|x| x.0), Some("hard"));
        // face contact (stacked) is not a clash
        let c = boxb("C", Vec3::new(0.0, 0.0, 1.0), Vec3::ONE);
        assert!(hard_clash(&a, &c, 1e-3).is_none());
        // fully inside
        let d = boxb("D", Vec3::ZERO, Vec3::splat(0.3));
        assert_eq!(hard_clash(&a, &d, 1e-3).map(|x| x.0), Some("contained"));
        // 2 cm gap: clearance clash at 5 cm, nothing at 1 cm
        let e = boxb("E", Vec3::new(1.02, 0.0, 0.0), Vec3::ONE);
        let r = run(&[boxb("A", Vec3::ZERO, Vec3::ONE), e], &opts(0.05));
        assert_eq!(r["clearance"], 1, "{r}");
        let e = boxb("E", Vec3::new(1.02, 0.0, 0.0), Vec3::ONE);
        let r = run(&[boxb("A", Vec3::ZERO, Vec3::ONE), e], &opts(0.01));
        assert_eq!(r["clearance"], 0);
    }

    #[test]
    fn selectors_and_groups() {
        let mut duct = boxb("Duct1", Vec3::ZERO, Vec3::ONE);
        duct.props = json!({"ifc_class": "IfcDuctSegment"});
        let mut beam = boxb("Beam1", Vec3::new(0.5, 0.0, 0.0), Vec3::ONE);
        beam.props = json!({"ifc_class": "IfcBeam"});
        assert!(matches("ifc_class=IfcDuct*", &duct));
        assert!(!matches("ifc_class=IfcDuct*", &beam));
        assert!(matches("Beam*", &beam));
        let o = Opts { a: Some("ifc_class=IfcDuct*".into()), b: Some("ifc_class=IfcBeam".into()), ..opts(0.0) };
        let r = run(&[duct, beam], &o);
        assert_eq!(r["hard"], 1);
        assert_eq!(r["by_group"][0]["a"], "IfcBeam");
        let z = bcf_zip(&r);
        assert!(String::from_utf8_lossy(&z).contains("markup.bcf"));
    }
}
