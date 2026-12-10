//! Drawing sheets (`lampiao draw --sheet`): an A3 SVG with a plan cut at a chosen height, vertical sections,
//! elevations, hidden lines dashed, a quantity table and a title block, at a common standard scale.
//!
//! Each view is an orthographic projection with an optional cut plane (geometry in front of the plane is
//! removed). Visibility comes from a software depth buffer: every feature edge is sampled against it, and runs
//! become visible (solid) or hidden (dashed) lines. Where the plane cuts a solid, the section outline is drawn
//! thick and filled (poche). The table is `qto` grouped by `--by`.

use crate::inspect::{eval_scene, select_exp_objects, Aabb};
use anyhow::{bail, Result};
use glam::{Vec2, Vec3};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fmt::Write as _;

/// One orthographic view.
#[derive(Clone, Debug)]
pub struct View {
    pub title: String,
    /// viewing direction (from the viewer into the scene)
    pub dir: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    /// cut plane: (point, normal); geometry with `(p - point)·normal < 0` is removed
    pub cut: Option<(Vec3, Vec3)>,
}

impl View {
    fn uv(&self, p: Vec3) -> Vec2 {
        Vec2::new(p.dot(self.right), p.dot(self.up))
    }
    fn depth(&self, p: Vec3) -> f32 {
        p.dot(self.dir)
    }
    fn keep(&self, p: Vec3) -> f32 {
        self.cut.map(|(o, n)| (p - o).dot(n)).unwrap_or(1.0)
    }
}

/// Parses a view name: `plan[@z]`, `front|back|left|right`, `section:x=V` / `section:y=V`.
pub fn parse_view(name: &str, bounds: Aabb, plan_z: Option<f32>) -> Result<View> {
    let mk = |t: &str, d: Vec3, r: Vec3, u: Vec3, cut| View { title: t.to_string(), dir: d, right: r, up: u, cut };
    Ok(match name {
        "plan" => {
            let z = plan_z.unwrap_or(bounds.min.z + 1.2_f32.min(bounds.size().z * 0.5));
            mk(&format!("PLAN AT Z = {z:.2} m"), -Vec3::Z, Vec3::X, Vec3::Y, Some((Vec3::new(0.0, 0.0, z), -Vec3::Z)))
        }
        "top" => mk("TOP", -Vec3::Z, Vec3::X, Vec3::Y, None),
        "front" => mk("FRONT ELEVATION", Vec3::Y, Vec3::X, Vec3::Z, None),
        "back" => mk("BACK ELEVATION", -Vec3::Y, -Vec3::X, Vec3::Z, None),
        "right" => mk("RIGHT ELEVATION", -Vec3::X, Vec3::Y, Vec3::Z, None),
        "left" => mk("LEFT ELEVATION", Vec3::X, -Vec3::Y, Vec3::Z, None),
        s if s.starts_with("section") => {
            let spec = s.trim_start_matches("section").trim_start_matches([':', '@']);
            let (axis, v) = spec.split_once('=').unwrap_or(("y", ""));
            let c = bounds.center();
            match axis {
                "x" => {
                    let x = v.parse::<f32>().unwrap_or(c.x);
                    mk(&format!("SECTION X = {x:.2} m"), Vec3::X, -Vec3::Y, Vec3::Z, Some((Vec3::new(x, 0.0, 0.0), Vec3::X)))
                }
                "y" => {
                    let y = v.parse::<f32>().unwrap_or(c.y);
                    mk(&format!("SECTION Y = {y:.2} m"), Vec3::Y, Vec3::X, Vec3::Z, Some((Vec3::new(0.0, y, 0.0), Vec3::Y)))
                }
                a => bail!("section axis must be x or y (got {a})"),
            }
        }
        v => bail!("unknown view \"{v}\" (plan, top, front, back, left, right, section:x=V, section:y=V)"),
    })
}

pub struct Mesh {
    pub pos: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
}

/// Line work of one view, in view-plane coordinates (meters).
#[derive(Default)]
pub struct Lines {
    pub visible: Vec<(Vec2, Vec2)>,
    pub hidden: Vec<(Vec2, Vec2)>,
    /// closed section loops per object (filled as poche)
    pub cut_loops: Vec<Vec<Vec<Vec2>>>,
    pub cut_segments: usize,
    pub min: Vec2,
    pub max: Vec2,
}

fn feature_edges(m: &Mesh, angle_deg: f32) -> Vec<(Vec3, Vec3)> {
    let cos_thr = angle_deg.to_radians().cos();
    // weld by position so split-normal meshes share edges
    let key = |p: Vec3| ((p.x * 1e4).round() as i64, (p.y * 1e4).round() as i64, (p.z * 1e4).round() as i64);
    let mut ids: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let w: Vec<u32> = m.pos.iter().map(|p| { let n = ids.len() as u32; *ids.entry(key(*p)).or_insert(n) }).collect();
    let mut faces: HashMap<(u32, u32), Vec<(Vec3, usize)>> = HashMap::new();
    for (ti, t) in m.tris.iter().enumerate() {
        let (a, b, c) = (m.pos[t[0] as usize], m.pos[t[1] as usize], m.pos[t[2] as usize]);
        let n = (b - a).cross(c - a).normalize_or_zero();
        if n == Vec3::ZERO {
            continue;
        }
        for k in 0..3 {
            let (u, v) = (t[k], t[(k + 1) % 3]);
            let (wu, wv) = (w[u as usize], w[v as usize]);
            faces.entry((wu.min(wv), wu.max(wv))).or_default().push((n, ti));
            let _ = (u, v);
        }
    }
    let mut first: HashMap<u32, Vec3> = HashMap::new();
    for (i, p) in m.pos.iter().enumerate() {
        first.entry(w[i]).or_insert(*p);
    }
    let mut out = Vec::new();
    for ((a, b), f) in faces {
        let keep = f.len() != 2 || f[0].0.dot(f[1].0) < cos_thr;
        if keep {
            out.push((first[&a], first[&b]));
        }
    }
    out
}

struct ZBuf {
    w: usize,
    h: usize,
    min: Vec2,
    px: f32,
    z: Vec<f32>,
}

impl ZBuf {
    fn to_px(&self, uv: Vec2) -> Vec2 {
        (uv - self.min) / self.px
    }
    fn raster(&mut self, view: &View, a: Vec3, b: Vec3, c: Vec3) {
        let (pa, pb, pc) = (self.to_px(view.uv(a)), self.to_px(view.uv(b)), self.to_px(view.uv(c)));
        let (da, db, dc) = (view.depth(a), view.depth(b), view.depth(c));
        let (ka, kb, kc) = (view.keep(a), view.keep(b), view.keep(c));
        if ka < 0.0 && kb < 0.0 && kc < 0.0 {
            return;
        }
        let area = (pb - pa).perp_dot(pc - pa);
        if area.abs() < 1e-9 {
            return;
        }
        let x0 = pa.x.min(pb.x).min(pc.x).floor().max(0.0) as usize;
        let x1 = (pa.x.max(pb.x).max(pc.x).ceil() as usize).min(self.w.saturating_sub(1));
        let y0 = pa.y.min(pb.y).min(pc.y).floor().max(0.0) as usize;
        let y1 = (pa.y.max(pb.y).max(pc.y).ceil() as usize).min(self.h.saturating_sub(1));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let w0 = (pc - pb).perp_dot(p - pb) / area;
                let w1 = (pa - pc).perp_dot(p - pc) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }
                if ka * w0 + kb * w1 + kc * w2 < 0.0 {
                    continue;
                }
                let d = da * w0 + db * w1 + dc * w2;
                let i = y * self.w + x;
                if d < self.z[i] {
                    self.z[i] = d;
                }
            }
        }
    }
    /// true when a point at depth `d` is not behind the buffer (3×3 neighborhood, tolerance `eps`)
    fn visible(&self, uv: Vec2, d: f32, eps: f32) -> bool {
        let p = self.to_px(uv);
        let (cx, cy) = (p.x.floor() as i64, p.y.floor() as i64);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (x, y) = (cx + dx, cy + dy);
                if x < 0 || y < 0 || x >= self.w as i64 || y >= self.h as i64 {
                    return true;
                }
                if d <= self.z[y as usize * self.w + x as usize] + eps {
                    return true;
                }
            }
        }
        false
    }
}

fn chain_loops(segs: &[(Vec2, Vec2)]) -> Vec<Vec<Vec2>> {
    let key = |p: Vec2| ((p.x * 1e4).round() as i64, (p.y * 1e4).round() as i64);
    let mut adj: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, (a, b)) in segs.iter().enumerate() {
        adj.entry(key(*a)).or_default().push(i);
        adj.entry(key(*b)).or_default().push(i);
    }
    let mut used = vec![false; segs.len()];
    let mut loops = Vec::new();
    for s in 0..segs.len() {
        if used[s] {
            continue;
        }
        used[s] = true;
        let mut pts = vec![segs[s].0, segs[s].1];
        let mut cur = segs[s].1;
        for _ in 0..segs.len() {
            let Some(&n) = adj.get(&key(cur)).and_then(|v| v.iter().find(|&&i| !used[i])) else { break };
            used[n] = true;
            let (a, b) = segs[n];
            cur = if key(a) == key(cur) { b } else { a };
            pts.push(cur);
            if key(cur) == key(pts[0]) {
                break;
            }
        }
        if pts.len() >= 4 {
            loops.push(pts);
        }
    }
    loops
}

/// Computes the line work of one view.
pub fn view_lines(view: &View, meshes: &[Mesh], px_per_m: f32) -> Lines {
    let mut lo = Vec2::splat(f32::INFINITY);
    let mut hi = Vec2::splat(f32::NEG_INFINITY);
    for m in meshes {
        for p in &m.pos {
            if view.keep(*p) >= 0.0 || view.cut.is_none() {
                let q = view.uv(*p);
                lo = lo.min(q);
                hi = hi.max(q);
            }
        }
    }
    if !lo.x.is_finite() {
        return Lines::default();
    }
    let ext = (hi - lo).max(Vec2::splat(1e-3));
    let px = (1.0 / px_per_m).max(ext.max_element() / 2400.0);
    let (w, h) = (((ext.x / px).ceil() as usize + 3).max(4), ((ext.y / px).ceil() as usize + 3).max(4));
    let mut zb = ZBuf { w, h, min: lo - Vec2::splat(px), px, z: vec![f32::INFINITY; w * h] };
    for m in meshes {
        for t in &m.tris {
            zb.raster(view, m.pos[t[0] as usize], m.pos[t[1] as usize], m.pos[t[2] as usize]);
        }
    }
    let eps = px * 2.5 + ext.max_element() * 1e-4;
    let mut out = Lines { min: lo, max: hi, ..Default::default() };
    for m in meshes {
        // section cut of this object
        if let Some((o, n)) = view.cut {
            let mut segs = Vec::new();
            for t in &m.tris {
                let p = [m.pos[t[0] as usize], m.pos[t[1] as usize], m.pos[t[2] as usize]];
                let s = [(p[0] - o).dot(n), (p[1] - o).dot(n), (p[2] - o).dot(n)];
                let mut hits = Vec::new();
                for k in 0..3 {
                    let (a, b) = (k, (k + 1) % 3);
                    if (s[a] < 0.0) != (s[b] < 0.0) {
                        let t = s[a] / (s[a] - s[b]);
                        hits.push(view.uv(p[a].lerp(p[b], t)));
                    }
                }
                if hits.len() == 2 && hits[0].distance_squared(hits[1]) > 1e-12 {
                    segs.push((hits[0], hits[1]));
                }
            }
            out.cut_segments += segs.len();
            let loops = chain_loops(&segs);
            if !loops.is_empty() {
                out.cut_loops.push(loops);
            }
        }
        for (a, b) in feature_edges(m, 22.0) {
            // clip to the kept half-space
            let (ka, kb) = (view.keep(a), view.keep(b));
            if ka < 0.0 && kb < 0.0 {
                continue;
            }
            let (a, b) = if ka < 0.0 {
                (a.lerp(b, ka / (ka - kb)), b)
            } else if kb < 0.0 {
                (a, a.lerp(b, ka / (ka - kb)))
            } else {
                (a, b)
            };
            let (ua, ub) = (view.uv(a), view.uv(b));
            let n = (((ub - ua).length() / px).ceil() as usize).clamp(1, 4000);
            let mut run_start = ua;
            let mut run_vis: Option<bool> = None;
            for k in 0..=n {
                let t = k as f32 / n as f32;
                let (q, d) = (ua.lerp(ub, t), view.depth(a.lerp(b, t)));
                let v = zb.visible(q, d, eps);
                match run_vis {
                    None => {
                        run_vis = Some(v);
                        run_start = q;
                    }
                    Some(rv) if rv != v => {
                        if run_start.distance_squared(q) > 1e-12 {
                            if rv { out.visible.push((run_start, q)) } else { out.hidden.push((run_start, q)) }
                        }
                        run_vis = Some(v);
                        run_start = q;
                    }
                    _ => {}
                }
            }
            if let Some(rv) = run_vis {
                if run_start.distance_squared(ub) > 1e-12 {
                    if rv { out.visible.push((run_start, ub)) } else { out.hidden.push((run_start, ub)) }
                }
            }
        }
    }
    out
}

const SCALES: &[f32] = &[1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0];

/// Smallest standard scale denominator at which every extent fits its cell (mm).
pub fn pick_scale(extents_m: &[Vec2], cell_mm: Vec2) -> f32 {
    for &s in SCALES {
        if extents_m.iter().all(|e| e.x * 1000.0 / s <= cell_mm.x && e.y * 1000.0 / s <= cell_mm.y) {
            return s;
        }
    }
    let worst = extents_m.iter().map(|e| (e.x * 1000.0 / cell_mm.x).max(e.y * 1000.0 / cell_mm.y)).fold(1.0, f32::max);
    (worst / 1000.0).ceil() * 1000.0
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

pub struct SheetOpts<'a> {
    pub views: Vec<String>,
    pub plan_z: Option<f32>,
    pub by: Option<String>,
    pub title: Option<String>,
    pub objects: &'a [String],
    pub hidden: bool,
}

pub fn run_sheet(scene: &str, frames: Option<&str>, frame: Option<i64>, out_svg: &str, o: &SheetOpts) -> Result<Value> {
    let ctx = eval_scene(scene, frames, frame)?;
    let targets = select_exp_objects(&ctx.exp, o.objects, true)?;
    let us = ctx.scene.unit_scale();
    let mut meshes = Vec::new();
    let mut bounds = Aabb::empty();
    for obj in &targets {
        let (pos, _, tris, _, _) = crate::inspect::collect_world_tris(obj);
        let pos: Vec<Vec3> = pos.into_iter().map(|p| p * us).collect();
        for p in &pos {
            bounds.expand(*p);
        }
        if !tris.is_empty() {
            meshes.push(Mesh { pos, tris });
        }
    }
    if !bounds.is_valid() {
        bail!("draw --sheet: nothing to draw (no mesh objects)");
    }
    let views: Vec<View> = o.views.iter().map(|v| parse_view(v, bounds, o.plan_z)).collect::<Result<_>>()?;
    // A3 landscape: drawing area 4 cells on the left, table + title block on the right
    let (pw, ph) = (420.0f32, 297.0f32);
    let margin = 10.0;
    let side = 105.0;
    let area_w = pw - 2.0 * margin - side - 5.0;
    let area_h = ph - 2.0 * margin;
    let cols = if views.len() <= 1 { 1 } else { 2 };
    let rows = views.len().div_ceil(cols).max(1);
    let cell = Vec2::new(area_w / cols as f32, area_h / rows as f32);
    let draw_cell = cell - Vec2::new(16.0, 22.0);
    let lines: Vec<Lines> = views.iter().map(|v| view_lines(v, &meshes, 250.0)).collect();
    let extents: Vec<Vec2> = lines.iter().map(|l| (l.max - l.min).max(Vec2::splat(1e-3))).collect();
    let denom = pick_scale(&extents, draw_cell);
    let mm = |m: f32| m * 1000.0 / denom;

    let mut svg = String::with_capacity(1 << 16);
    writeln!(svg, r#"<svg xmlns="http://www.w3.org/2000/svg" width="{pw}mm" height="{ph}mm" viewBox="0 0 {pw} {ph}" font-family="Helvetica, Arial, sans-serif">"#)?;
    writeln!(svg, r##"<rect width="{pw}" height="{ph}" fill="#ffffff"/>"##)?;
    writeln!(svg, r##"<rect x="{margin}" y="{margin}" width="{}" height="{}" fill="none" stroke="#000" stroke-width="0.5"/>"##, pw - 2.0 * margin, ph - 2.0 * margin)?;
    let mut view_reports = Vec::new();
    for (i, (v, l)) in views.iter().zip(&lines).enumerate() {
        let (c, r) = (i % cols, i / cols);
        let ox = margin + c as f32 * cell.x;
        let oy = margin + r as f32 * cell.y;
        let ext = extents[i];
        // view origin: center the drawing in its cell; v-up becomes SVG y-down
        let cx = ox + cell.x * 0.5 - mm(ext.x) * 0.5;
        let cy = oy + 12.0 + (cell.y - 22.0) * 0.5 + mm(ext.y) * 0.5;
        let tx = |p: Vec2| (cx + mm(p.x - l.min.x), cy - mm(p.y - l.min.y));
        writeln!(svg, r##"<text x="{:.2}" y="{:.2}" font-size="3.5" font-weight="bold">{}</text>"##, ox + 4.0, oy + 7.0, esc(&v.title))?;
        writeln!(svg, r##"<text x="{:.2}" y="{:.2}" font-size="2.5" fill="#444">1:{denom}</text>"##, ox + 4.0, oy + 10.5)?;
        // poche
        for obj in &l.cut_loops {
            let mut d = String::new();
            for lp in obj {
                for (k, p) in lp.iter().enumerate() {
                    let (x, y) = tx(*p);
                    let _ = write!(d, "{}{x:.2},{y:.2}", if k == 0 { "M" } else { "L" });
                }
                d.push('Z');
            }
            writeln!(svg, r##"<path d="{d}" fill="#c8c8c8" fill-rule="evenodd" stroke="#000" stroke-width="0.5"/>"##)?;
        }
        if o.hidden && !l.hidden.is_empty() {
            let mut d = String::new();
            for (a, b) in &l.hidden {
                let ((x0, y0), (x1, y1)) = (tx(*a), tx(*b));
                let _ = write!(d, "M{x0:.2},{y0:.2}L{x1:.2},{y1:.2}");
            }
            writeln!(svg, r##"<path d="{d}" fill="none" stroke="#666" stroke-width="0.13" stroke-dasharray="1.2 0.8"/>"##)?;
        }
        let mut d = String::new();
        for (a, b) in &l.visible {
            let ((x0, y0), (x1, y1)) = (tx(*a), tx(*b));
            let _ = write!(d, "M{x0:.2},{y0:.2}L{x1:.2},{y1:.2}");
        }
        writeln!(svg, r##"<path d="{d}" fill="none" stroke="#000" stroke-width="0.25" stroke-linecap="round"/>"##)?;
        // overall dimensions (horizontal below, vertical left)
        let (x0, y0) = tx(l.min);
        let (x1, y1) = tx(l.max);
        let dy = y0 + 5.0;
        writeln!(svg, r##"<g stroke="#0057b7" stroke-width="0.18" fill="#0057b7" font-size="2.5"><line x1="{x0:.2}" y1="{dy:.2}" x2="{x1:.2}" y2="{dy:.2}"/><line x1="{x0:.2}" y1="{:.2}" x2="{x0:.2}" y2="{:.2}"/><line x1="{x1:.2}" y1="{:.2}" x2="{x1:.2}" y2="{:.2}"/><text x="{:.2}" y="{:.2}" stroke="none" text-anchor="middle">{:.0}</text></g>"##,
            dy - 1.5, dy + 1.5, dy - 1.5, dy + 1.5, (x0 + x1) * 0.5, dy - 1.0, ext.x * 1000.0)?;
        let dx = x0 - 5.0;
        writeln!(svg, r##"<g stroke="#0057b7" stroke-width="0.18" fill="#0057b7" font-size="2.5"><line x1="{dx:.2}" y1="{y0:.2}" x2="{dx:.2}" y2="{y1:.2}"/><line x1="{:.2}" y1="{y0:.2}" x2="{:.2}" y2="{y0:.2}"/><line x1="{:.2}" y1="{y1:.2}" x2="{:.2}" y2="{y1:.2}"/><text x="{:.2}" y="{:.2}" stroke="none" text-anchor="middle" transform="rotate(-90 {:.2} {:.2})">{:.0}</text></g>"##,
            dx - 1.5, dx + 1.5, dx - 1.5, dx + 1.5, dx - 1.0, (y0 + y1) * 0.5, dx - 1.0, (y0 + y1) * 0.5, ext.y * 1000.0)?;
        view_reports.push(json!({"view": v.title, "visible": l.visible.len(), "hidden": l.hidden.len(), "cut_segments": l.cut_segments,
                                 "size_m": [ext.x, ext.y]}));
    }
    // quantity table
    let tx0 = pw - margin - side;
    writeln!(svg, r##"<line x1="{tx0}" y1="{margin}" x2="{tx0}" y2="{}" stroke="#000" stroke-width="0.35"/>"##, ph - margin)?;
    let has_class = ctx.scene.objects.iter().any(|ob| ob.props.as_ref().and_then(|p| p.get("ifc_class")).is_some());
    let by = o.by.clone().unwrap_or_else(|| if has_class { "ifc_class".into() } else { "material".into() });
    let qrows = crate::qto::rows(&ctx, &HashMap::new());
    let groups = crate::qto::group(&qrows, &by);
    writeln!(svg, r##"<text x="{:.2}" y="{:.2}" font-size="3.5" font-weight="bold">QUANTITIES BY {}</text>"##, tx0 + 3.0, margin + 7.0, esc(&by.to_uppercase()))?;
    let cols_x = [tx0 + 3.0, tx0 + 52.0, tx0 + 64.0, tx0 + 84.0];
    let mut y = margin + 14.0;
    for (k, h) in ["item", "n", "area m²", "vol m³"].iter().enumerate() {
        writeln!(svg, r##"<text x="{:.2}" y="{y:.2}" font-size="2.6" font-weight="bold">{h}</text>"##, cols_x[k])?;
    }
    writeln!(svg, r##"<line x1="{tx0}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#000" stroke-width="0.2"/>"##, y + 1.5, pw - margin, y + 1.5)?;
    let max_rows = 34;
    let mut shown = 0;
    let mut table = Vec::new();
    for (key, q) in &groups {
        table.push(json!({"key": key, "count": q.count, "area_m2": q.area, "volume_m3": q.volume}));
        if shown >= max_rows {
            continue;
        }
        y += 4.6;
        let name: String = key.chars().take(26).collect();
        writeln!(svg, r##"<text x="{:.2}" y="{y:.2}" font-size="2.5">{}</text><text x="{:.2}" y="{y:.2}" font-size="2.5">{}</text><text x="{:.2}" y="{y:.2}" font-size="2.5">{:.2}</text><text x="{:.2}" y="{y:.2}" font-size="2.5">{:.3}</text>"##,
            cols_x[0], esc(&name), cols_x[1], q.count, cols_x[2], q.area, cols_x[3], q.volume)?;
        shown += 1;
    }
    if groups.len() > shown {
        y += 4.6;
        writeln!(svg, r##"<text x="{:.2}" y="{y:.2}" font-size="2.5" fill="#666">+{} more (see lampiao qto)</text>"##, cols_x[0], groups.len() - shown)?;
    }
    // title block
    let tb_y = ph - margin - 38.0;
    writeln!(svg, r##"<rect x="{tx0}" y="{tb_y}" width="{side}" height="38" fill="none" stroke="#000" stroke-width="0.35"/>"##)?;
    let title = o.title.clone().unwrap_or_else(|| std::path::Path::new(scene).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
    writeln!(svg, r##"<text x="{:.2}" y="{:.2}" font-size="5" font-weight="bold">{}</text>"##, tx0 + 3.0, tb_y + 9.0, esc(&title))?;
    for (k, line) in [
        format!("Scale 1:{denom} (A3)   Units: mm"),
        format!("Frame {}   Objects {}", ctx.frame_num, targets.len()),
        format!("Views: {}", o.views.join(", ")),
        "Drawn by lampiao draw --sheet".to_string(),
    ]
    .iter()
    .enumerate()
    {
        writeln!(svg, r##"<text x="{:.2}" y="{:.2}" font-size="2.8">{}</text>"##, tx0 + 3.0, tb_y + 16.0 + k as f32 * 5.0, esc(line))?;
    }
    writeln!(svg, "</svg>")?;
    if let Some(par) = std::path::Path::new(out_svg).parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(par)?;
    }
    std::fs::write(out_svg, svg.as_bytes())?;
    Ok(json!({"ev": "sheet", "out": out_svg, "scale": format!("1:{denom}"), "paper": "A3", "views": view_reports, "table_by": by, "table": table}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(c: Vec3, s: f32) -> Mesh {
        let pos: Vec<Vec3> = (0..8).map(|i| c + Vec3::new((i & 1) as f32 - 0.5, ((i >> 1) & 1) as f32 - 0.5, ((i >> 2) & 1) as f32 - 0.5) * s).collect();
        let tris = vec![
            [0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
            [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5],
        ];
        Mesh { pos, tris }
    }

    #[test]
    fn hidden_lines_behind_a_box() {
        // a small box hidden behind a big one, seen from the front (+Y)
        let big = cube(Vec3::new(0.0, 0.0, 0.0), 2.0);
        let small = cube(Vec3::new(0.0, 3.0, 0.0), 1.0);
        let b = Aabb { min: Vec3::splat(-2.0), max: Vec3::splat(4.0) };
        let v = parse_view("front", b, None).unwrap();
        let l = view_lines(&v, &[big, small], 200.0);
        assert!(!l.hidden.is_empty(), "small box edges should be hidden");
        assert!(l.visible.len() >= 4);
        let hidden_len: f32 = l.hidden.iter().map(|(a, b)| a.distance(*b)).sum();
        assert!(hidden_len > 3.0, "{hidden_len}");
    }

    #[test]
    fn plan_cut_makes_a_closed_section_loop() {
        let wall = cube(Vec3::new(0.0, 0.0, 1.0), 2.0);
        let b = Aabb { min: Vec3::new(-1.0, -1.0, 0.0), max: Vec3::new(1.0, 1.0, 2.0) };
        let v = parse_view("plan", b, Some(1.0)).unwrap();
        let l = view_lines(&v, &[wall], 200.0);
        assert_eq!(l.cut_loops.len(), 1);
        let lp = &l.cut_loops[0][0];
        assert!(lp.len() >= 5 && lp[0].distance(*lp.last().unwrap()) < 1e-4);
    }

    #[test]
    fn scale_picks_standard_denominator() {
        assert_eq!(pick_scale(&[Vec2::new(10.0, 6.0)], Vec2::new(140.0, 120.0)), 100.0);
        assert_eq!(pick_scale(&[Vec2::new(0.1, 0.1)], Vec2::new(140.0, 120.0)), 1.0);
    }
}
