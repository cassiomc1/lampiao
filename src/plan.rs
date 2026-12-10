//! `lampiao plan`: an agent-guided floor plan → 3D model with finishes, for games and architecture.
//!
//! The input is a declarative `plan.json` whose elements are maps keyed by id (`walls`, `openings`, `rooms`,
//! `slabs`, `pools`, `stairs`), so an agent changes one wall with a JSON merge patch (`--patch`) without
//! rewriting the rest, and rebuilding is deterministic (same ids → same object names and GUIDs, so `diff` shows
//! only what changed). The output is a normal Lampião scene: closed meshes with UVs in texture repeats (a 30 cm
//! tile is 30 cm everywhere), finish materials with seamless PNG textures (they survive GLB/USD export), a sun and
//! a sky, an iso camera, `props` for BIM (`ifc_class`, `guid`, `storey`, `material`, quantities) so `qto`,
//! `draw --sheet`, `check --rules`, `clash` and `export x.ifc` work unchanged, and game hints in `props.game`
//! (collider kind, door hinge). It also writes a dimensioned 2D plan (`plan.svg`) and reports problems (an
//! opening past its wall, overlapping openings, an unknown finish) instead of silently building them.

use crate::geom::MeshData;
use crate::plan_tex::{finish, write_textures, Finish};
use anyhow::{bail, Context, Result};
use glam::{DVec2, DVec3, Vec2, Vec3};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fmt::Write as _;

// ------------------------------------------------------------------ input format

#[derive(Deserialize, Default, Clone)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    #[serde(default)]
    pub name: Option<String>,
    /// `arch` (default) or `game`: game adds collider hints and keeps door leaves as separate pivoted objects
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub levels: BTreeMap<String, Level>,
    #[serde(default)]
    pub defaults: Defaults,
    #[serde(default)]
    pub walls: BTreeMap<String, Wall>,
    #[serde(default)]
    pub openings: BTreeMap<String, Opening>,
    #[serde(default)]
    pub rooms: BTreeMap<String, Room>,
    #[serde(default)]
    pub slabs: BTreeMap<String, Slab>,
    #[serde(default)]
    pub pools: BTreeMap<String, Pool>,
    #[serde(default)]
    pub stairs: BTreeMap<String, Stair>,
    /// ground around the building: `{"finish": "grass", "margin": 4}`, or `false` for none
    #[serde(default)]
    pub ground: Option<Value>,
    /// extra scene objects (furniture, lights) copied as they are
    #[serde(default)]
    pub objects: Vec<Value>,
    /// extra scene materials for those objects
    #[serde(default)]
    pub materials: Map<String, Value>,
    /// scene fields copied over the generated ones (`width`, `height`, `post`, `world`…)
    #[serde(default)]
    pub scene: Map<String, Value>,
}

#[derive(Deserialize, Clone, Copy)]
#[serde(deny_unknown_fields)]
pub struct Level {
    #[serde(default)]
    pub z: f64,
    #[serde(default = "d_height")]
    pub height: f64,
    /// typical floor: this level and everything on it repeats `repeat` times upward (`T`, `T.2`, `T.3`…)
    #[serde(default)]
    pub repeat: Option<usize>,
}

fn d_height() -> f64 {
    2.8
}

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Defaults {
    #[serde(default = "d_thick")]
    pub wall_thickness: f64,
    #[serde(default = "d_wall")]
    pub wall: String,
    #[serde(default = "d_floor")]
    pub floor: String,
    #[serde(default = "d_door")]
    pub door: String,
    #[serde(default = "d_frame")]
    pub window_frame: String,
    #[serde(default = "d_glass")]
    pub glass: String,
    #[serde(default = "d_slab")]
    pub slab: String,
}

impl Default for Defaults {
    fn default() -> Self {
        Defaults { wall_thickness: d_thick(), wall: d_wall(), floor: d_floor(), door: d_door(), window_frame: d_frame(), glass: d_glass(), slab: d_slab() }
    }
}

fn d_thick() -> f64 {
    0.15
}
fn d_wall() -> String {
    "paint:white".into()
}
fn d_floor() -> String {
    "polished_concrete".into()
}
fn d_door() -> String {
    "wood_solid".into()
}
fn d_frame() -> String {
    "aluminum".into()
}
fn d_glass() -> String {
    "glass".into()
}
fn d_slab() -> String {
    "concrete".into()
}

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Wall {
    /// centerline points `[[x, y], …]` in meters (two or more)
    pub path: Vec<[f64; 2]>,
    #[serde(default)]
    pub closed: bool,
    pub thickness: Option<f64>,
    pub height: Option<f64>,
    pub level: Option<String>,
    /// finish of the wall body (both faces unless `left`/`right`/`inner`/`outer` say otherwise)
    pub finish: Option<String>,
    /// finish of the face on the left of the path direction (cladding layer when it differs from `finish`)
    pub left: Option<String>,
    pub right: Option<String>,
    /// closed paths only: the face towards the enclosed area / away from it
    pub inner: Option<String>,
    pub outer: Option<String>,
    /// `IfcWall` by default
    pub ifc_class: Option<String>,
    /// ruined wall: broken top, holes and rubble
    pub damage: Option<Damage>,
}

/// Damage of a ruined element. Deterministic: the same `seed` breaks it the same way.
#[derive(Deserialize, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct Damage {
    /// share of the height that may be lost along a broken top (0..1, default 0.5)
    pub amount: Option<f64>,
    #[serde(default)]
    pub seed: u64,
    /// irregular holes punched through (default: one per 3 m)
    pub holes: Option<usize>,
    /// rubble pieces at the base (default: grows with amount and length)
    pub rubble: Option<usize>,
}

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Opening {
    pub wall: String,
    /// segment index of the wall path (0 = from point 0 to point 1)
    #[serde(default)]
    pub seg: usize,
    /// distance in meters from the segment's start point to the opening's near edge
    pub at: f64,
    pub width: f64,
    /// door 2.1, window 1.2, opening 2.1
    pub height: Option<f64>,
    /// door 0, window 1.0
    pub sill: Option<f64>,
    /// `door` (default), `window`, `sliding_door`, `opening` (a plain hole)
    #[serde(default = "d_kind")]
    pub kind: String,
    /// leaf/frame finishes
    pub finish: Option<String>,
    pub frame: Option<String>,
    pub glass: Option<String>,
    /// door hinge at the opening's `start` or `end` edge, swinging to the `left` or `right` side of the wall
    #[serde(default = "d_hinge")]
    pub hinge: String,
    #[serde(default = "d_swing")]
    pub swing: String,
    /// door leaf opening angle in degrees (0 = closed)
    #[serde(default)]
    pub open: f64,
    /// ruined: no glass and no leaf, only what is left of the frame
    #[serde(default)]
    pub broken: bool,
}

fn d_kind() -> String {
    "door".into()
}
fn d_hinge() -> String {
    "start".into()
}
fn d_swing() -> String {
    "left".into()
}

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Room {
    /// floor outline `[[x, y], …]` (interior faces of the walls)
    pub poly: Vec<[f64; 2]>,
    pub name: Option<String>,
    pub level: Option<String>,
    /// floor finish (defaults.floor); `false`-like `"none"` skips the floor layer
    pub floor: Option<String>,
    /// ceiling finish; no ceiling when absent
    pub ceiling: Option<String>,
    /// floor finish thickness in meters (0.02)
    pub floor_thickness: Option<f64>,
}

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Slab {
    pub poly: Vec<[f64; 2]>,
    #[serde(default)]
    pub holes: Vec<Vec<[f64; 2]>>,
    pub level: Option<String>,
    /// top of the slab relative to the level (0); a roof slab on a 2.8 m level: 2.8 + thickness
    pub top: Option<f64>,
    pub thickness: Option<f64>,
    pub finish: Option<String>,
    /// `floor` (default) or `roof`
    pub kind: Option<String>,
    /// collapsed parts: irregular holes (`holes`, default one per 12 m²) and rubble below them
    pub damage: Option<Damage>,
}

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Pool {
    pub poly: Vec<[f64; 2]>,
    pub level: Option<String>,
    pub depth: Option<f64>,
    pub finish: Option<String>,
    pub coping: Option<String>,
    pub coping_width: Option<f64>,
    /// water surface below the coping (0.1 m); `water: false` leaves it empty
    pub freeboard: Option<f64>,
    pub water: Option<bool>,
    pub water_finish: Option<String>,
}

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Stair {
    /// bottom of the first riser, center of the flight
    pub start: [f64; 2],
    /// walking direction in degrees (0 = +x, 90 = +y)
    #[serde(default)]
    pub dir: f64,
    pub width: Option<f64>,
    /// total rise (the level height)
    pub rise: Option<f64>,
    /// tread depth (0.28)
    pub run: Option<f64>,
    pub level: Option<String>,
    pub finish: Option<String>,
}

// ------------------------------------------------------------------ mesh helpers

struct Mesh {
    md: MeshData,
}

impl Mesh {
    fn new() -> Self {
        Mesh { md: MeshData::default() }
    }
    fn vert(&mut self, p: DVec3, n: DVec3, uv: DVec2) -> u32 {
        self.md.push_vertex(p.as_vec3(), n.as_vec3(), uv.as_vec2())
    }
    /// Convex planar polygon (fan); `uv` per point.
    fn poly(&mut self, pts: &[DVec3], uv: &[DVec2], n: DVec3) {
        if pts.len() < 3 {
            return;
        }
        let ids: Vec<u32> = pts.iter().zip(uv).map(|(p, t)| self.vert(*p, n, *t)).collect();
        for k in 1..ids.len() - 1 {
            self.tri_oriented(ids[0], ids[k], ids[k + 1], n);
        }
    }
    fn tri_oriented(&mut self, a: u32, b: u32, c: u32, n: DVec3) {
        let p = |i: u32| DVec3::from(self.md.v[i as usize].pos.map(|x| x as f64));
        let face = (p(b) - p(a)).cross(p(c) - p(a));
        if face.length_squared() < 1e-20 {
            return;
        }
        if face.dot(n) >= 0.0 {
            self.md.i.extend([a, b, c]);
        } else {
            self.md.i.extend([a, c, b]);
        }
    }
    /// Axis-aligned rectangle in a vertical plane: origin `o`, along `d` from s0 to s1, height z0..z1, normal `n`.
    fn vrect(&mut self, o: DVec3, d: DVec3, n: DVec3, s0: f64, s1: f64, z0: f64, z1: f64, u0: f64, tile: [f64; 2]) {
        if s1 - s0 < 1e-6 || z1 - z0 < 1e-6 {
            return;
        }
        let z = DVec3::Z;
        let p = |s: f64, h: f64| o + d * s + z * h;
        let t = |s: f64, h: f64| DVec2::new((u0 + s) / tile[0], h / tile[1]);
        self.poly(&[p(s0, z0), p(s1, z0), p(s1, z1), p(s0, z1)], &[t(s0, z0), t(s1, z0), t(s1, z1), t(s0, z1)], n);
    }
    /// Horizontal polygon (any shape, with holes) at height z, facing up or down, world-planar UVs.
    fn hpoly(&mut self, outer: &[DVec2], holes: &[Vec<DVec2>], z: f64, up: bool, tile: [f64; 2]) {
        let (pts, tris) = crate::ifc::triangulate(outer, holes);
        let n = if up { DVec3::Z } else { -DVec3::Z };
        let base = self.md.v.len() as u32;
        for p in &pts {
            self.vert(DVec3::new(p.x, p.y, z), n, DVec2::new(p.x / tile[0], p.y / tile[1]));
        }
        for t in tris {
            self.tri_oriented(base + t[0], base + t[1], base + t[2], n);
        }
    }
    fn is_empty(&self) -> bool {
        self.md.i.is_empty()
    }
}

fn v2(p: [f64; 2]) -> DVec2 {
    DVec2::new(p[0], p[1])
}

fn signed_area(p: &[DVec2]) -> f64 {
    let mut a = 0.0;
    for i in 0..p.len() {
        let (u, v) = (p[i], p[(i + 1) % p.len()]);
        a += u.x * v.y - v.x * u.y;
    }
    a * 0.5
}

fn ccw(mut p: Vec<DVec2>) -> Vec<DVec2> {
    if signed_area(&p) < 0.0 {
        p.reverse();
    }
    p
}

fn centroid(p: &[DVec2]) -> DVec2 {
    let a = signed_area(p);
    if a.abs() < 1e-12 {
        return p.iter().copied().sum::<DVec2>() / p.len().max(1) as f64;
    }
    let mut c = DVec2::ZERO;
    for i in 0..p.len() {
        let (u, v) = (p[i], p[(i + 1) % p.len()]);
        let k = u.x * v.y - v.x * u.y;
        c += (u + v) * k;
    }
    c / (6.0 * a)
}

/// Offset points of a polyline at signed distance `d` to the left (mitred joints, limited at sharp angles).
fn offset_line(pts: &[DVec2], closed: bool, d: f64) -> Vec<DVec2> {
    let n = pts.len();
    let dir = |i: usize, j: usize| (pts[j] - pts[i]).normalize_or_zero();
    let left = |v: DVec2| DVec2::new(-v.y, v.x);
    (0..n)
        .map(|i| {
            let prev = if i > 0 { Some(i - 1) } else if closed { Some(n - 1) } else { None };
            let next = if i + 1 < n { Some(i + 1) } else if closed { Some(0) } else { None };
            match (prev, next) {
                (Some(p), Some(q)) => {
                    let (n0, n1) = (left(dir(p, i)), left(dir(i, q)));
                    let m = (n0 + n1).normalize_or_zero();
                    let c = m.dot(n0);
                    if m == DVec2::ZERO || c < 0.25 {
                        pts[i] + n0 * d
                    } else {
                        pts[i] + m * (d / c)
                    }
                }
                (None, Some(q)) => pts[i] + left(dir(i, q)) * d,
                (Some(p), None) => pts[i] + left(dir(p, i)) * d,
                (None, None) => pts[i],
            }
        })
        .collect()
}

/// A wall opening on one segment, in segment coordinates.
#[derive(Clone, Copy, Debug)]
struct Hole {
    a: f64,
    b: f64,
    sill: f64,
    head: f64,
}

/// Builds a closed wall solid: centerline `pts`, faces at +dl (left) and −dr (right), base z0, height h.
/// `ext0`/`ext1` move the open path's start/end along the wall (+ = longer); `holes` per segment.
#[allow(clippy::too_many_arguments)]
fn wall_solid(pts: &[DVec2], closed: bool, dl: f64, dr: f64, z0: f64, h: f64, ext: (f64, f64), holes: &[Vec<Hole>], tile: [f64; 2]) -> Mesh {
    let mut m = Mesh::new();
    let nseg = if closed { pts.len() } else { pts.len() - 1 };
    let lp = offset_line(pts, closed, dl);
    let rp = offset_line(pts, closed, -dr);
    let mut zs: Vec<f64> = vec![0.0, h];
    zs.extend(holes.iter().flatten().flat_map(|x| [x.sill, x.head]).filter(|z| *z > 1e-9 && *z < h - 1e-9));
    zs.sort_by(f64::total_cmp);
    zs.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    let mut u_acc = 0.0;
    for i in 0..nseg {
        let j = (i + 1) % pts.len();
        let (p, q) = (pts[i], pts[j]);
        let len = (q - p).length();
        if len < 1e-9 {
            continue;
        }
        let d = (q - p) / len;
        let nl = DVec2::new(-d.y, d.x);
        let (d3, nl3) = (d.extend(0.0), nl.extend(0.0));
        // along-wall extents of the two faces (mitred joints, or extended/trimmed open ends)
        let s_on = |pt: DVec2| (pt - p).dot(d);
        let first = !closed && i == 0;
        let last = !closed && i == nseg - 1;
        let (sl0, sr0) = if first { (-ext.0, -ext.0) } else { (s_on(lp[i]), s_on(rp[i])) };
        let (sl1, sr1) = if last { (len + ext.1, len + ext.1) } else { (s_on(lp[j]), s_on(rp[j])) };
        let lo = p.extend(z0) + nl3 * dl;
        let ro = p.extend(z0) - nl3 * dr;
        let hs = &holes[i];
        // every face is cut on one grid (the openings' edges along the wall, and every sill/head height of the
        // wall vertically), so faces share their edges exactly and the solid is watertight
        let mut ss: Vec<f64> = hs.iter().flat_map(|x| [x.a, x.b]).collect();
        ss.sort_by(f64::total_cmp);
        let in_hole = |s0: f64, s1: f64, za: f64, zb: f64| hs.iter().any(|x| s0 >= x.a - 1e-9 && s1 <= x.b + 1e-9 && za >= x.sill - 1e-9 && zb <= x.head + 1e-9);
        for (o, n3, f0, f1) in [(lo, nl3, sl0, sl1), (ro, -nl3, sr0, sr1)] {
            let mut cols = vec![f0];
            cols.extend(ss.iter().copied());
            cols.push(f1);
            for c in cols.windows(2) {
                for zz in zs.windows(2) {
                    if !in_hole(c[0], c[1], zz[0], zz[1]) {
                        m.vrect(o, d3, n3, c[0], c[1], zz[0], zz[1], u_acc, tile);
                    }
                }
            }
        }
        // top and bottom: footprint pieces between the breakpoints, skipping where an opening cuts through
        let lpt = |s: f64| p + d * s + nl * dl;
        let rpt = |s: f64| p + d * s - nl * dr;
        let mut bps: Vec<(DVec2, DVec2)> = vec![(lpt(sl0), rpt(sr0))];
        bps.extend(ss.iter().map(|&x| (lpt(x), rpt(x))));
        bps.push((lpt(sl1), rpt(sr1)));
        for (z, up) in [(z0 + h, true), (z0, false)] {
            for (k, w) in bps.windows(2).enumerate() {
                // piece k lies between breakpoint k and k+1; inside an opening when k is odd
                if k % 2 == 1 {
                    let x = &hs[k / 2];
                    if (up && x.head >= h - 1e-9) || (!up && x.sill <= 1e-9) {
                        continue;
                    }
                }
                let poly = [w[0].0, w[1].0, w[1].1, w[0].1];
                let pts3: Vec<DVec3> = poly.iter().map(|v| v.extend(z)).collect();
                let uv: Vec<DVec2> = poly.iter().map(|v| *v / DVec2::new(tile[0], tile[0])).collect();
                m.poly(&pts3, &uv, if up { DVec3::Z } else { -DVec3::Z });
            }
        }
        // reveals: jambs (split on the height grid), head and sill
        let t = dl + dr;
        for x in hs {
            for (s, n3) in [(x.a, d3), (x.b, -d3)] {
                for zz in zs.windows(2).filter(|zz| zz[0] >= x.sill - 1e-9 && zz[1] <= x.head + 1e-9) {
                    let c = |w: f64, z: f64| ro + d3 * s + nl3 * w + DVec3::Z * z;
                    let uv = |w: f64, z: f64| DVec2::new(w / tile[0], z / tile[1]);
                    m.poly(&[c(0.0, zz[0]), c(t, zz[0]), c(t, zz[1]), c(0.0, zz[1])], &[uv(0.0, zz[0]), uv(t, zz[0]), uv(t, zz[1]), uv(0.0, zz[1])], n3);
                }
            }
            for (z, n3) in [(x.head, -DVec3::Z), (x.sill, DVec3::Z)] {
                if (n3.z < 0.0 && z >= h - 1e-9) || (n3.z > 0.0 && z <= 1e-9) {
                    continue;
                }
                let c = |s: f64, w: f64| ro + d3 * s + nl3 * w + DVec3::Z * z;
                let uv = |s: f64, w: f64| DVec2::new((u_acc + s) / tile[0], w / tile[1]);
                m.poly(&[c(x.a, 0.0), c(x.b, 0.0), c(x.b, t), c(x.a, t)], &[uv(x.a, 0.0), uv(x.b, 0.0), uv(x.b, t), uv(x.a, t)], n3);
            }
        }
        // end caps of an open path (split on the height grid too)
        let caps: Vec<(f64, DVec3)> = [(first, sl0, -d3), (last, sl1, d3)].into_iter().filter(|c| c.0).map(|c| (c.1, c.2)).collect();
        for (s, n3) in caps {
            for zz in zs.windows(2) {
                let c = |w: f64, z: f64| p.extend(z0) + d3 * s + nl3 * w + DVec3::Z * z;
                let uv = |w: f64, z: f64| DVec2::new(w / tile[0], z / tile[1]);
                m.poly(&[c(-dr, zz[0]), c(dl, zz[0]), c(dl, zz[1]), c(-dr, zz[1])], &[uv(-dr, zz[0]), uv(dl, zz[0]), uv(dl, zz[1]), uv(-dr, zz[1])], n3);
            }
        }
        u_acc += len;
    }
    m
}

/// Closed prism of a horizontal outline (with holes) between z0 and z1; the sides of holes face into the hole.
fn prism(outer: &[DVec2], holes: &[Vec<DVec2>], z0: f64, z1: f64, tile: [f64; 2]) -> Mesh {
    let mut m = Mesh::new();
    let outer = ccw(outer.to_vec());
    let holes: Vec<Vec<DVec2>> = holes.iter().map(|h| {
        let mut h = h.clone();
        if signed_area(&h) > 0.0 {
            h.reverse();
        }
        h
    }).collect();
    m.hpoly(&outer, &holes, z1, true, tile);
    m.hpoly(&outer, &holes, z0, false, tile);
    for ring in std::iter::once(&outer).chain(holes.iter()) {
        let mut u = 0.0;
        for i in 0..ring.len() {
            let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
            let len = (b - a).length();
            if len < 1e-9 {
                continue;
            }
            let d = (b - a) / len;
            let n = DVec3::new(d.y, -d.x, 0.0);
            m.vrect(a.extend(0.0), d.extend(0.0), n, 0.0, len, z0, z1, u, tile);
            u += len;
        }
    }
    m
}

/// Closed cup (a pool basin): outer outline from `zb` to `zt`, with the inner outline dug down to `zf`.
fn cup(outer: &[DVec2], inner: &[DVec2], zb: f64, zf: f64, zt: f64, tile: [f64; 2]) -> Mesh {
    let mut m = Mesh::new();
    let outer = ccw(outer.to_vec());
    let inner = ccw(inner.to_vec());
    let mut hole = inner.clone();
    hole.reverse();
    m.hpoly(&outer, std::slice::from_ref(&hole), zt, true, tile);
    m.hpoly(&inner, &[], zf, true, tile);
    m.hpoly(&outer, &[], zb, false, tile);
    for (ring, z0, inward) in [(&outer, zb, false), (&inner, zf, true)] {
        let mut u = 0.0;
        for i in 0..ring.len() {
            let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
            let len = (b - a).length();
            if len < 1e-9 {
                continue;
            }
            let d = (b - a) / len;
            let n = DVec3::new(d.y, -d.x, 0.0) * if inward { -1.0 } else { 1.0 };
            m.vrect(a.extend(0.0), d.extend(0.0), n, 0.0, len, z0, zt, u, tile);
            u += len;
        }
    }
    m
}

/// Closed solid of a vertical profile (x along `dir`, y up) extruded across `width`, centered on `origin`.
fn profile_solid(profile: &[DVec2], origin: DVec3, dir: DVec2, width: f64, tile: [f64; 2]) -> Mesh {
    let mut m = Mesh::new();
    let ex = dir.extend(0.0);
    let ey = DVec3::Z;
    let ez = ex.cross(ey);
    let at = |p: DVec2, w: f64| origin + ex * p.x + ey * p.y + ez * w;
    let prof = ccw(profile.to_vec());
    let (pts, tris) = crate::ifc::triangulate(&prof, &[]);
    for (w, n) in [(width * 0.5, ez), (-width * 0.5, -ez)] {
        let base = m.md.v.len() as u32;
        for p in &pts {
            m.vert(at(*p, w), n, DVec2::new(p.x / tile[0], p.y / tile[1]));
        }
        for t in &tris {
            m.tri_oriented(base + t[0], base + t[1], base + t[2], n);
        }
    }
    for i in 0..prof.len() {
        let (a, b) = (prof[i], prof[(i + 1) % prof.len()]);
        let len = (b - a).length();
        if len < 1e-9 {
            continue;
        }
        let d2 = (b - a) / len;
        let n = (ex * d2.y - ey * d2.x).normalize();
        let pts3 = [at(a, -width * 0.5), at(b, -width * 0.5), at(b, width * 0.5), at(a, width * 0.5)];
        let uv = [DVec2::new(0.0, 0.0), DVec2::new(len / tile[0], 0.0), DVec2::new(len / tile[0], width / tile[1]), DVec2::new(0.0, width / tile[1])];
        m.poly(&pts3, &uv, n);
    }
    m
}

/// Axis box from local `lo` to `hi` (UVs per face in meters / tile).
fn boxm(lo: DVec3, hi: DVec3, tile: [f64; 2]) -> Mesh {
    let mut m = Mesh::new();
    let s = hi - lo;
    for (axis, sign) in [(0usize, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0)] {
        let mut n = DVec3::ZERO;
        n[axis] = sign;
        let (ua, va) = match axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let mut c = [DVec3::ZERO; 4];
        let mut uv = [DVec2::ZERO; 4];
        for (k, (a, b)) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].iter().enumerate() {
            let mut p = lo;
            p[axis] = if sign > 0.0 { hi[axis] } else { lo[axis] };
            p[ua] = lo[ua] + s[ua] * a;
            p[va] = lo[va] + s[va] * b;
            c[k] = p;
            uv[k] = DVec2::new(s[ua] * a / tile[0], s[va] * b / tile[1]);
        }
        m.poly(&c, &uv, n);
    }
    m
}


// ------------------------------------------------------------------ buildings and ruins

/// Expands typical floors (`levels.X.repeat = n`): copies of the level at z + k·height, with every element on it
/// copied under the id `<id>@<level>` (openings follow their wall). A roof slab (`kind: "roof"`) on the typical
/// level moves to the top copy instead of repeating.
pub fn expand_levels(mut plan: Plan) -> Plan {
    let first = plan.levels.keys().next().cloned().unwrap_or_else(|| "L0".into());
    let reps: Vec<(String, Level)> = plan.levels.iter().filter(|(_, l)| l.repeat.unwrap_or(1) > 1).map(|(k, l)| (k.clone(), *l)).collect();
    for (name, lv) in reps {
        let n = lv.repeat.unwrap_or(1).min(200);
        let on = |l: &Option<String>| l.clone().unwrap_or_else(|| first.clone()) == name;
        for k in 2..=n {
            let ln = format!("{name}.{k}");
            plan.levels.insert(ln.clone(), Level { z: lv.z + lv.height * (k - 1) as f64, height: lv.height, repeat: None });
            let sid = |id: &str| format!("{id}@{ln}");
            let walls: Vec<(String, Wall)> = plan.walls.iter().filter(|(_, w)| on(&w.level)).map(|(i, w)| (i.clone(), w.clone())).collect();
            for (i, mut w) in walls {
                w.level = Some(ln.clone());
                if let Some(d) = &mut w.damage {
                    d.seed = d.seed.wrapping_add(k as u64 * 7919);
                }
                plan.walls.insert(sid(&i), w);
            }
            let ops: Vec<(String, Opening)> = plan.openings.iter().filter(|(_, o)| plan.walls.get(&o.wall).is_some_and(|w| on(&w.level))).map(|(i, o)| (i.clone(), o.clone())).collect();
            for (i, mut o) in ops {
                o.wall = sid(&o.wall);
                plan.openings.insert(sid(&i), o);
            }
            let rooms: Vec<(String, Room)> = plan.rooms.iter().filter(|(_, r)| on(&r.level)).map(|(i, r)| (i.clone(), r.clone())).collect();
            for (i, mut r) in rooms {
                r.level = Some(ln.clone());
                plan.rooms.insert(sid(&i), r);
            }
            let is_roof = |x: &Slab| x.kind.as_deref() == Some("roof");
            let slabs: Vec<(String, Slab)> = plan.slabs.iter().filter(|(_, x)| on(&x.level) && !is_roof(x)).map(|(i, x)| (i.clone(), x.clone())).collect();
            // a roof on a typical floor goes on the top copy only
            if k == n {
                for x in plan.slabs.values_mut().filter(|x| on(&x.level) && is_roof(x)) {
                    x.level = Some(ln.clone());
                }
            }
            for (i, mut x) in slabs {
                x.level = Some(ln.clone());
                if let Some(d) = &mut x.damage {
                    d.seed = d.seed.wrapping_add(k as u64 * 7919);
                }
                plan.slabs.insert(sid(&i), x);
            }
            let stairs: Vec<(String, Stair)> = plan.stairs.iter().filter(|(_, x)| on(&x.level)).map(|(i, x)| (i.clone(), x.clone())).collect();
            for (i, mut x) in stairs {
                x.level = Some(ln.clone());
                plan.stairs.insert(sid(&i), x);
            }
        }
        if let Some(l) = plan.levels.get_mut(&name) {
            l.repeat = None;
        }
    }
    plan
}

/// Small deterministic generator (splitmix64).
struct Rng(u64);

impl Rng {
    fn new(seed: u64, salt: &str) -> Self {
        let mut h = seed ^ 0x9E37_79B9_7F4A_7C15;
        for b in salt.bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01B3);
        }
        Rng(h)
    }
    fn f(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.f()
    }
}

/// An irregular, roughly round polygon (CCW).
fn blob(c: DVec2, r: f64, rng: &mut Rng) -> Vec<DVec2> {
    let n = 7 + (rng.f() * 4.0) as usize;
    (0..n).map(|k| {
        let a = std::f64::consts::TAU * (k as f64 + rng.range(-0.25, 0.25)) / n as f64;
        c + DVec2::new(a.cos(), a.sin()) * r * rng.range(0.6, 1.15)
    }).collect()
}

fn inside(p: DVec2, poly: &[DVec2]) -> bool {
    let mut c = false;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x) {
            c = !c;
        }
    }
    c
}

fn dist_to_ring(p: DVec2, poly: &[DVec2]) -> f64 {
    (0..poly.len()).map(|i| {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-12)).clamp(0.0, 1.0);
        (p - (a + (b - a) * t)).length()
    }).fold(f64::MAX, f64::min)
}

/// A rubble chunk: a box with jittered corners, tilted and turned, resting at `base` (closed, 8 corners).
fn chunk(base: DVec3, size: f64, rng: &mut Rng, tile: [f64; 2]) -> Mesh {
    let mut m = boxm(DVec3::splat(-1.0), DVec3::splat(1.0), tile);
    let jit: Vec<DVec3> = (0..8).map(|_| DVec3::new(rng.range(0.6, 1.25), rng.range(0.6, 1.25), rng.range(0.5, 1.0))).collect();
    let (yaw, tilt) = (rng.range(0.0, std::f64::consts::TAU), rng.range(-0.35, 0.35));
    let stretch = DVec3::new(size * rng.range(0.8, 1.6), size * rng.range(0.6, 1.1), size * rng.range(0.35, 0.7));
    let rot = glam::DQuat::from_rotation_z(yaw) * glam::DQuat::from_rotation_x(tilt);
    for v in &mut m.md.v {
        let p = DVec3::from(v.pos.map(|x| x as f64));
        let k = (p.x > 0.0) as usize | ((p.y > 0.0) as usize) << 1 | ((p.z > 0.0) as usize) << 2;
        let q = rot * (p * jit[k] * stretch);
        v.pos = (q + base + DVec3::Z * stretch.z * 0.6).as_vec3().into();
        v.nrm = (rot * DVec3::from(v.nrm.map(|x| x as f64))).as_vec3().into();
    }
    m
}

/// Closed solid of a vertical profile with holes, extruded across `width` (x along `dir`, y up).
fn profile_solid_holes(outer: &[DVec2], holes: &[Vec<DVec2>], origin: DVec3, dir: DVec2, width: f64, tile: [f64; 2]) -> Mesh {
    let mut m = Mesh::new();
    let ex = dir.extend(0.0);
    let ey = DVec3::Z;
    let ez = ex.cross(ey);
    let at = |p: DVec2, w: f64| origin + ex * p.x + ey * p.y + ez * w;
    let outer = ccw(outer.to_vec());
    let holes: Vec<Vec<DVec2>> = holes.iter().map(|h| {
        let mut h = h.clone();
        if signed_area(&h) > 0.0 {
            h.reverse();
        }
        h
    }).collect();
    let (pts, tris) = crate::ifc::triangulate(&outer, &holes);
    for (w, n) in [(width * 0.5, ez), (-width * 0.5, -ez)] {
        let base = m.md.v.len() as u32;
        for p in &pts {
            m.vert(at(*p, w), n, DVec2::new(p.x / tile[0], p.y / tile[1]));
        }
        for t in &tris {
            m.tri_oriented(base + t[0], base + t[1], base + t[2], n);
        }
    }
    for ring in std::iter::once(&outer).chain(holes.iter()) {
        for i in 0..ring.len() {
            let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
            let len = (b - a).length();
            if len < 1e-9 {
                continue;
            }
            let d2 = (b - a) / len;
            let n = (ex * d2.y - ey * d2.x).normalize();
            let pts3 = [at(a, -width * 0.5), at(b, -width * 0.5), at(b, width * 0.5), at(a, width * 0.5)];
            let uv = [DVec2::new(0.0, 0.0), DVec2::new(len / tile[0], 0.0), DVec2::new(len / tile[0], width / tile[1]), DVec2::new(0.0, width / tile[1])];
            m.poly(&pts3, &uv, n);
        }
    }
    m
}

/// A ruined wall: per segment a vertical profile with a broken top, door notches, window holes and damage holes.
/// Returns the mesh and rubble spots `(point, base z, size)`.
#[allow(clippy::too_many_arguments)]
fn damaged_wall(pts: &[DVec2], closed: bool, t: f64, z0: f64, h: f64, ext: (f64, f64), holes: &[Vec<Hole>], dmg: &Damage, id: &str, tile: [f64; 2]) -> (Mesh, Vec<(DVec2, f64, f64)>) {
    let mut m = Mesh::new();
    let mut rng = Rng::new(dmg.seed, id);
    let amount = dmg.amount.unwrap_or(0.5).clamp(0.0, 0.95);
    let nseg = if closed { pts.len() } else { pts.len() - 1 };
    let mut rubble = Vec::new();
    let total: f64 = (0..nseg).map(|i| (pts[(i + 1) % pts.len()] - pts[i]).length()).sum();
    let n_holes = dmg.holes.unwrap_or((total / 3.0).round() as usize);
    let n_rubble = dmg.rubble.unwrap_or(((amount * total * 1.5).round() as usize).max(if amount > 0.0 { 2 } else { 0 }));
    // spread the requested holes over the segments by length
    let mut holes_left = n_holes;
    for i in 0..nseg {
        let j = (i + 1) % pts.len();
        let (p, q) = (pts[i], pts[j]);
        let len = (q - p).length();
        if len < 1e-9 {
            continue;
        }
        let d = (q - p) / len;
        // joints: the earlier segment runs through the corner, the later one starts at the face
        let s0 = if !closed && i == 0 { -ext.0 } else if i == 0 { -t * 0.5 } else { t * 0.5 };
        let s1 = if !closed && i == nseg - 1 { len + ext.1 } else if closed && i == nseg - 1 { len - t * 0.5 } else { len + t * 0.5 };
        let hs = &holes[i];
        // broken top: a ragged line, never below an opening's head
        let mut top = Vec::new();
        let steps = (((s1 - s0) / 0.25).ceil() as usize).max(2);
        let (mut phase, mut level) = (rng.f() * 10.0, 1.0 - amount * rng.f());
        for k in 0..=steps {
            let s = s0 + (s1 - s0) * k as f64 / steps as f64;
            phase += 0.4;
            if rng.f() < 0.2 {
                level = 1.0 - amount * rng.f();
            }
            let wobble = (phase.sin() * 0.5 + 0.5) * 0.15 * amount;
            let mut z = (h * (level - wobble) + rng.range(-0.06, 0.06) * amount * h).min(h);
            for x in hs {
                if s > x.a - 0.15 && s < x.b + 0.15 {
                    z = z.max(x.head + 0.12);
                }
            }
            z = z.max(0.25).min(h);
            top.push(DVec2::new(s, z));
        }
        // outline: bottom with door notches, then the top back to the start
        let mut outer = vec![DVec2::new(s0, 0.0)];
        for x in hs.iter().filter(|x| x.sill <= 1e-9) {
            outer.extend([DVec2::new(x.a, 0.0), DVec2::new(x.a, x.head), DVec2::new(x.b, x.head), DVec2::new(x.b, 0.0)]);
        }
        outer.push(DVec2::new(s1, 0.0));
        outer.extend(top.iter().rev());
        let mut rings: Vec<Vec<DVec2>> = hs.iter().filter(|x| x.sill > 1e-9).map(|x| vec![DVec2::new(x.a, x.sill), DVec2::new(x.b, x.sill), DVec2::new(x.b, x.head), DVec2::new(x.a, x.head)]).collect();
        // damage holes, kept clear of the openings, the ends, the ground and the broken top
        let mine = if i == nseg - 1 { holes_left } else { ((n_holes as f64 * len / total).round() as usize).min(holes_left) };
        let mut placed = 0;
        for _ in 0..mine * 12 {
            if placed >= mine {
                break;
            }
            let r = rng.range(0.18, 0.45).min(h * 0.2);
            let c = DVec2::new(rng.range(s0 + r + 0.2, (s1 - r - 0.2).max(s0 + r + 0.2)), rng.range(r + 0.25, h));
            let top_here = top.iter().filter(|p| (p.x - c.x).abs() < r + 0.3).map(|p| p.y).fold(h, f64::min);
            if c.y + r + 0.2 > top_here {
                continue;
            }
            let clear_open = hs.iter().all(|x| c.x + r + 0.15 < x.a || c.x - r - 0.15 > x.b || c.y + r + 0.15 < x.sill || c.y - r - 0.15 > x.head);
            let clear_holes = rings.iter().skip(hs.iter().filter(|x| x.sill > 1e-9).count()).all(|b| {
                let bc = b.iter().copied().sum::<DVec2>() / b.len() as f64;
                (bc - c).length() > r * 2.4 + 0.2
            });
            if clear_open && clear_holes {
                rings.push(blob(c, r, &mut rng));
                placed += 1;
            }
        }
        holes_left -= placed.min(holes_left);
        let origin = p.extend(z0);
        let seg = profile_solid_holes(&outer, &rings, origin, d, t, tile);
        let b = m.md.v.len() as u32;
        m.md.v.extend(seg.md.v);
        m.md.i.extend(seg.md.i.into_iter().map(|x| x + b));
        // rubble along this segment, on both sides
        let mine_r = ((n_rubble as f64 * len / total).round() as usize).max(if n_rubble > 0 { 1 } else { 0 });
        let nl = DVec2::new(-d.y, d.x);
        for _ in 0..mine_r {
            let s = rng.range(s0.max(0.0), s1.min(len));
            let side = if rng.f() < 0.5 { 1.0 } else { -1.0 };
            let off = t * 0.5 + rng.range(0.05, 0.9);
            let size = rng.range(0.08, 0.28) * (0.5 + amount);
            rubble.push((p + d * s + nl * off * side, z0, size));
        }
    }
    (m, rubble)
}

// ------------------------------------------------------------------ building

/// One generated scene object.
struct Out {
    name: String,
    mesh: Mesh,
    finish: Finish,
    props: Map<String, Value>,
    /// pivot: the object's location; the mesh is written relative to it
    pivot: DVec3,
    rot_z: f64,
}

#[derive(Default)]
pub struct Report {
    pub issues: Vec<Value>,
}

impl Report {
    fn err(&mut self, id: &str, msg: String) {
        self.issues.push(json!({"severity": "error", "id": id, "msg": msg}));
    }
    fn warn(&mut self, id: &str, msg: String) {
        self.issues.push(json!({"severity": "warning", "id": id, "msg": msg}));
    }
}

struct Ctx<'a> {
    plan: &'a Plan,
    rep: Report,
    finishes: BTreeMap<String, Finish>,
    outs: Vec<Out>,
    /// extra scene objects (rubble rocks)
    game: bool,
}

impl Ctx<'_> {
    fn fin(&mut self, id: &str, spec: &str, fallback: &str) -> Finish {
        match finish(spec) {
            Ok(f) => f,
            Err(e) => {
                self.rep.err(id, format!("{e:#}; using {fallback}"));
                finish(fallback).expect("fallback finish")
            }
        }
    }
    fn level(&mut self, id: &str, name: Option<&String>) -> (String, Level) {
        let key = name.cloned().unwrap_or_else(|| self.plan.levels.keys().next().cloned().unwrap_or_else(|| "L0".into()));
        match self.plan.levels.get(&key) {
            Some(l) => (key, *l),
            None => {
                if !self.plan.levels.is_empty() || name.is_some() {
                    if !self.plan.levels.is_empty() {
                        self.rep.err(id, format!("unknown level \"{key}\" (levels: {})", self.plan.levels.keys().cloned().collect::<Vec<_>>().join(", ")));
                    }
                }
                (key, Level { z: 0.0, height: d_height(), repeat: None })
            }
        }
    }
    fn push(&mut self, name: String, mesh: Mesh, finish: Finish, mut props: Map<String, Value>, guid_key: &str, storey: &str, collider: &str) {
        if mesh.is_empty() {
            return;
        }
        props.entry("guid").or_insert_with(|| json!(crate::ifc_export::guid_from(&format!("plan|{guid_key}"))));
        props.insert("storey".into(), json!(storey));
        props.entry("material").or_insert_with(|| json!(finish.label));
        if let Some(d) = finish.density {
            props.entry("density").or_insert(json!(d));
        }
        if self.game {
            // keep game hints the element set (door hinge, water trigger); add the collider
            let g = props.entry("game").or_insert_with(|| json!({}));
            if g.get("collider").is_none() {
                g["collider"] = json!(collider);
            }
        }
        self.finishes.insert(finish.key.clone(), finish.clone());
        // pivot at the bottom center of the bounds, so objects move and rotate sensibly in a game engine
        let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
        for v in &mesh.md.v {
            let p = DVec3::from(v.pos.map(|x| x as f64));
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let pivot = DVec3::new((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, lo.z);
        self.outs.push(Out { name, mesh, finish, props, pivot, rot_z: 0.0 });
    }
}

fn props(class: &str, extra: Value) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("ifc_class".into(), json!(class));
    if let Value::Object(e) = extra {
        m.extend(e);
    }
    m
}

/// Wall end adjustments for separate walls that meet: (extend start, extend end) in meters.
fn wall_ends(plan: &Plan, thick: &BTreeMap<String, f64>) -> BTreeMap<String, (f64, f64)> {
    let mut out = BTreeMap::new();
    for (id, w) in &plan.walls {
        if w.closed || w.path.len() < 2 {
            out.insert(id.clone(), (0.0, 0.0));
            continue;
        }
        let pts: Vec<DVec2> = w.path.iter().map(|p| v2(*p)).collect();
        let mut ext = [0.0f64; 2];
        for (k, (end, inner)) in [(pts[0], pts[1]), (pts[pts.len() - 1], pts[pts.len() - 2])].into_iter().enumerate() {
            let dir = (end - inner).normalize_or_zero();
            for (oid, o) in &plan.walls {
                if oid == id || o.path.len() < 2 {
                    continue;
                }
                let ot = thick[oid];
                let opts: Vec<DVec2> = o.path.iter().map(|p| v2(*p)).collect();
                let oseg = if o.closed { opts.len() } else { opts.len() - 1 };
                for s in 0..oseg {
                    let (a, b) = (opts[s], opts[(s + 1) % opts.len()]);
                    let len = (b - a).length();
                    if len < 1e-9 {
                        continue;
                    }
                    let od = (b - a) / len;
                    let t = (end - a).dot(od);
                    let dist = (end - a - od * t).length();
                    if dist > 1e-3 || t < -1e-3 || t > len + 1e-3 {
                        continue;
                    }
                    let sin = dir.perp_dot(od).abs().max(0.2);
                    let is_end = !o.closed && ((s == 0 && t < 1e-3) || (s == oseg - 1 && t > len - 1e-3));
                    // corner between two walls' ends: the first id extends to cover the corner, the other stops at its face
                    if is_end && id < oid {
                        ext[k] = ext[k].max(ot * 0.5 / sin);
                    } else if ext[k] <= 0.0 {
                        ext[k] = ext[k].min(-ot * 0.5 / sin);
                    }
                }
            }
        }
        out.insert(id.clone(), (ext[0], ext[1]));
    }
    out
}

/// Builds every element; returns the scene objects and the report.
fn build(plan: &Plan) -> (Ctx<'_>, Vec<(String, Vec<(DVec2, DVec2)>, f64)>) {
    let game = plan.target.as_deref() == Some("game");
    let mut cx = Ctx { plan, rep: Report::default(), finishes: BTreeMap::new(), outs: Vec::new(), game };
    if let Some(t) = &plan.target {
        if t != "arch" && t != "game" {
            cx.rep.err("target", format!("target must be \"arch\" or \"game\" (got \"{t}\")"));
        }
    }
    let defs = plan.defaults.clone();
    let thick: BTreeMap<String, f64> = plan.walls.iter().map(|(id, w)| (id.clone(), w.thickness.unwrap_or(defs.wall_thickness))).collect();
    let ends = wall_ends(plan, &thick);
    // rubble pieces, pushed after the element that made them
    let mut pending: Vec<(String, Mesh, Finish, Map<String, Value>, String, String)> = Vec::new();
    // openings per wall segment
    let mut holes: BTreeMap<String, Vec<Vec<(String, Hole)>>> = BTreeMap::new();
    let mut footprints = Vec::new();
    for (id, w) in &plan.walls {
        let nseg = if w.closed { w.path.len() } else { w.path.len().saturating_sub(1) };
        holes.insert(id.clone(), vec![Vec::new(); nseg]);
    }
    for (oid, o) in &plan.openings {
        let Some(w) = plan.walls.get(&o.wall) else {
            cx.rep.err(oid, format!("opening on unknown wall \"{}\"", o.wall));
            continue;
        };
        let segs = holes.get_mut(&o.wall).unwrap();
        if o.seg >= segs.len() {
            cx.rep.err(oid, format!("wall \"{}\" has {} segment(s); seg {} does not exist", o.wall, segs.len(), o.seg));
            continue;
        }
        let (_, lv) = {
            let key = w.level.clone().unwrap_or_else(|| plan.levels.keys().next().cloned().unwrap_or_else(|| "L0".into()));
            (key.clone(), plan.levels.get(&key).copied().unwrap_or(Level { z: 0.0, height: d_height(), repeat: None }))
        };
        let h = w.height.unwrap_or(lv.height);
        let window = o.kind == "window";
        let sill = o.sill.unwrap_or(if window { 1.0 } else { 0.0 });
        let height = o.height.unwrap_or(if window { 1.2 } else { 2.1 });
        let (p, q) = (v2(w.path[o.seg]), v2(w.path[(o.seg + 1) % w.path.len()]));
        let len = (q - p).length();
        let t = thick[&o.wall];
        let (a, b) = (o.at, o.at + o.width);
        if !["door", "window", "sliding_door", "opening"].contains(&o.kind.as_str()) {
            cx.rep.err(oid, format!("kind must be door, window, sliding_door or opening (got \"{}\")", o.kind));
            continue;
        }
        if o.width <= 0.05 || height <= 0.05 {
            cx.rep.err(oid, "width and height must be more than 5 cm".into());
            continue;
        }
        // keep clear of the wall's corners (the joint region of a mitred corner is shared)
        let margin = if w.closed || o.seg > 0 { t * 0.5 } else { 0.0 };
        let margin_end = if w.closed || o.seg + 1 < segs.len() { t * 0.5 } else { 0.0 };
        if a < margin - 1e-9 || b > len - margin_end + 1e-9 {
            cx.rep.err(oid, format!("opening {a:.2}–{b:.2} m runs past wall \"{}\" segment {} (usable {:.2}–{:.2} m of {len:.2} m)", o.wall, o.seg, margin, len - margin_end));
            continue;
        }
        if sill + height > h - 0.01 {
            cx.rep.err(oid, format!("sill {sill:.2} + height {height:.2} reaches the wall top ({h:.2} m); keep a lintel of at least 1 cm"));
            continue;
        }
        if let Some((other, _)) = segs[o.seg].iter().find(|(_, x)| a < x.b - 1e-9 && b > x.a + 1e-9) {
            cx.rep.err(oid, format!("overlaps opening \"{other}\" on the same wall segment"));
            continue;
        }
        segs[o.seg].push((oid.clone(), Hole { a, b, sill, head: sill + height }));
    }
    for segs in holes.values_mut() {
        for s in segs.iter_mut() {
            s.sort_by(|x, y| x.1.a.total_cmp(&y.1.a));
        }
    }

    // walls (body + optional cladding layers)
    for (id, w) in &plan.walls {
        if w.path.len() < 2 || (w.closed && w.path.len() < 3) {
            cx.rep.err(id, "a wall path needs 2 points (3 when closed)".into());
            continue;
        }
        let (storey, lv) = cx.level(id, w.level.as_ref());
        let h = w.height.unwrap_or(lv.height);
        let t = thick[id];
        if t <= 0.0 || h <= 0.0 {
            cx.rep.err(id, "thickness and height must be positive".into());
            continue;
        }
        let pts: Vec<DVec2> = w.path.iter().map(|p| v2(*p)).collect();
        let body_spec = w.finish.clone().unwrap_or_else(|| defs.wall.clone());
        let mut body = cx.fin(id, &body_spec, "paint:white");
        // a painted or plastered wall is still masonry underneath: give its body a mass for take-off
        if body.density.is_none() {
            body.density = Some(1800.0);
        }
        let ccw_path = w.closed && signed_area(&pts) > 0.0;
        let (mut left, mut right) = (w.left.clone(), w.right.clone());
        if w.inner.is_some() || w.outer.is_some() {
            if !w.closed {
                cx.rep.warn(id, "inner/outer apply to closed paths only; use left/right".into());
            } else if ccw_path {
                left = left.or(w.inner.clone());
                right = right.or(w.outer.clone());
            } else {
                left = left.or(w.outer.clone());
                right = right.or(w.inner.clone());
            }
        }
        // per segment, openings in order along the wall (the face and footprint builders rely on it)
        let hs: Vec<Vec<Hole>> = holes[id]
            .iter()
            .map(|s| {
                let mut v: Vec<Hole> = s.iter().map(|x| x.1).collect();
                v.sort_by(|a, b| a.a.total_cmp(&b.a));
                v
            })
            .collect();
        let ext = ends[id];
        let m = if let Some(dmg) = &w.damage {
            if left.is_some() || right.is_some() {
                cx.rep.warn(id, "a damaged wall uses its body finish on both faces (left/right/inner/outer ignored)".into());
                left = None;
                right = None;
            }
            let (m, rubble) = damaged_wall(&pts, w.closed, t, lv.z, h, ext, &hs, dmg, id, body.tile_m);
            let mut rng = Rng::new(dmg.seed, &format!("rubble|{id}"));
            for (k, (p, z, size)) in rubble.into_iter().enumerate() {
                let piece = chunk(p.extend(z), size, &mut rng, body.tile_m);
                let pr = props("IfcBuildingElementProxy", json!({"name": format!("{id} rubble {k}"), "object_type": "RUBBLE", "part_of": format!("wall_{id}")}));
                pending.push((format!("rubble_{id}_{k}"), piece, body.clone(), pr, format!("rubble|{id}|{k}"), storey.clone()));
            }
            m
        } else {
            wall_solid(&pts, w.closed, t * 0.5, t * 0.5, lv.z, h, ext, &hs, body.tile_m)
        };
        let class = w.ifc_class.clone().unwrap_or_else(|| "IfcWall".into());
        let length: f64 = (0..if w.closed { pts.len() } else { pts.len() - 1 }).map(|i| (pts[(i + 1) % pts.len()] - pts[i]).length()).sum();
        let open_area: f64 = hs.iter().flatten().map(|x| (x.b - x.a) * (x.head - x.sill)).sum();
        let pr = props(&class, json!({"name": id, "psets": {"Qto_WallBaseQuantities": {"Length": length, "Height": h, "Width": t,
            "GrossSideArea": length * h, "NetSideArea": length * h - open_area}}}));
        cx.push(format!("wall_{id}"), m, body.clone(), pr, &format!("wall|{id}"), &storey, "mesh");
        // cladding layers: a 1 cm closed skin on the face whose finish differs from the body
        for (side, spec) in [("left", left), ("right", right)] {
            let Some(spec) = spec else { continue };
            let f = cx.fin(id, &spec, &body_spec);
            if f.key == body.key {
                continue;
            }
            let skin = 0.01;
            let (dl, dr) = if side == "left" { (t * 0.5 + skin, -t * 0.5) } else { (-t * 0.5, t * 0.5 + skin) };
            let m = wall_solid(&pts, w.closed, dl, dr, lv.z, h, ext, &hs, f.tile_m);
            let pr = props("IfcCovering", json!({"name": format!("{id} {side} finish"), "predefined_type": "CLADDING", "part_of": format!("wall_{id}")}));
            cx.push(format!("wall_{id}.{side}"), m, f, pr, &format!("wall|{id}|{side}"), &storey, "none");
        }
        // 2D footprint pieces for the plan drawing (between openings)
        let lp = offset_line(&pts, w.closed, t * 0.5);
        let rp = offset_line(&pts, w.closed, -t * 0.5);
        let nseg = if w.closed { pts.len() } else { pts.len() - 1 };
        let mut pieces = Vec::new();
        for i in 0..nseg {
            let j = (i + 1) % pts.len();
            let (p, q) = (pts[i], pts[j]);
            let len = (q - p).length();
            if len < 1e-9 {
                continue;
            }
            let d = (q - p) / len;
            let nl = DVec2::new(-d.y, d.x);
            let first = !w.closed && i == 0;
            let last = !w.closed && i == nseg - 1;
            let (l0, r0) = if first { (p - d * ext.0 + nl * t * 0.5, p - d * ext.0 - nl * t * 0.5) } else { (lp[i], rp[i]) };
            let (l1, r1) = if last { (q + d * ext.1 + nl * t * 0.5, q + d * ext.1 - nl * t * 0.5) } else { (lp[j], rp[j]) };
            let mut cuts = vec![(l0, r0)];
            for x in &hs[i] {
                cuts.push((p + d * x.a + nl * t * 0.5, p + d * x.a - nl * t * 0.5));
                cuts.push((p + d * x.b + nl * t * 0.5, p + d * x.b - nl * t * 0.5));
            }
            cuts.push((l1, r1));
            for k in (0..cuts.len()).step_by(2) {
                pieces.push(cuts[k]);
                pieces.push(cuts[k + 1]);
            }
        }
        footprints.push((id.clone(), pieces, t));
    }

    // doors and windows
    for (oid, o) in &plan.openings {
        let Some(w) = plan.walls.get(&o.wall) else { continue };
        let Some((_, hole)) = holes.get(&o.wall).and_then(|s| s.get(o.seg)).and_then(|s| s.iter().find(|(n, _)| n == oid)).cloned() else { continue };
        if o.kind == "opening" {
            continue;
        }
        let (storey, lv) = cx.level(oid, w.level.as_ref());
        let t = thick[&o.wall];
        let (p, q) = (v2(w.path[o.seg]), v2(w.path[(o.seg + 1) % w.path.len()]));
        let d = (q - p).normalize();
        let nl = DVec2::new(-d.y, d.x);
        let ang = d.y.atan2(d.x);
        let width = hole.b - hole.a;
        let height = hole.head - hole.sill;
        let z = lv.z + hole.sill;
        let fr = 0.05f64.min(width * 0.2);
        let frame_spec = o.frame.clone().unwrap_or_else(|| if o.kind == "door" { defs.door.clone() } else { defs.window_frame.clone() });
        let frame_f = cx.fin(oid, &frame_spec, "aluminum");
        // frame lining the reveal (two jambs + head [+ sill for windows]), in the opening's local frame
        let depth = (t + 0.01).min(t + 0.02);
        let mut frame = Mesh::new();
        let add = |m: Mesh, dst: &mut Mesh| {
            let b = dst.md.v.len() as u32;
            dst.md.v.extend(m.md.v);
            dst.md.i.extend(m.md.i.into_iter().map(|i| i + b));
        };
        add(boxm(DVec3::new(0.0, -depth * 0.5, 0.0), DVec3::new(fr, depth * 0.5, height), frame_f.tile_m), &mut frame);
        add(boxm(DVec3::new(width - fr, -depth * 0.5, 0.0), DVec3::new(width, depth * 0.5, height), frame_f.tile_m), &mut frame);
        // head and sill sit between the jambs with a 0.5 mm gap, so each piece stays a separate closed solid
        let g = 0.0005;
        add(boxm(DVec3::new(fr + g, -depth * 0.5, height - fr), DVec3::new(width - fr - g, depth * 0.5, height), frame_f.tile_m), &mut frame);
        if o.kind != "door" && hole.sill > 0.0 {
            add(boxm(DVec3::new(fr + g, -depth * 0.5, 0.0), DVec3::new(width - fr - g, depth * 0.5, fr), frame_f.tile_m), &mut frame);
        }
        let origin = (p + d * hole.a).extend(z);
        let class = if o.kind == "window" { "IfcWindow" } else { "IfcDoor" };
        let pt = match o.kind.as_str() {
            "window" => "WINDOW",
            "sliding_door" => "DOOR",
            _ => "DOOR",
        };
        let base_props = json!({"name": oid, "predefined_type": pt, "psets": {"Pset_OpeningCommon": {"Width": width, "Height": height, "Sill": hole.sill}}});
        let leaf_name = format!("{}_{oid}", if o.kind == "window" { "window" } else { "door" });
        let frame_props = props(class, json!({"name": format!("{oid} frame"), "part_of": leaf_name.clone(), "guid": crate::ifc_export::guid_from(&format!("plan|open|{oid}"))}));
        cx.push(format!("{leaf_name}.frame"), frame, frame_f, frame_props, &format!("open|{oid}|frame"), &storey, "mesh");
        let last = cx.outs.len() - 1;
        cx.outs[last].pivot = origin;
        cx.outs[last].rot_z = ang;
        if o.broken {
            continue;
        }
        let fill_spec = match o.kind.as_str() {
            "door" => o.finish.clone().unwrap_or_else(|| defs.door.clone()),
            _ => o.glass.clone().unwrap_or_else(|| defs.glass.clone()),
        };
        let fill = cx.fin(oid, &fill_spec, if o.kind == "door" { "wood_solid" } else { "glass" });
        let (lw, lh) = (width - 2.0 * fr, height - fr - if o.kind != "door" && hole.sill > 0.0 { fr } else { 0.005 });
        let z0 = if o.kind != "door" && hole.sill > 0.0 { fr } else { 0.005 };
        let mut lp = props(class, base_props.clone());
        lp.insert("guid".into(), json!(crate::ifc_export::guid_from(&format!("plan|open|{oid}"))));
        if o.kind == "door" {
            // leaf pivoted at its hinge: rotating the object about z opens the door
            let lt = 0.04f64.min(t * 0.6);
            let hinge_end = o.hinge == "end";
            let leaf = boxm(DVec3::new(0.0, -lt * 0.5, 0.0), DVec3::new(lw, lt * 0.5, lh), fill.tile_m);
            let hinge_s = if hinge_end { width - fr } else { fr };
            let hinge = (p + d * (hole.a + hinge_s)).extend(lv.z + hole.sill + z0);
            let dir_ang = if hinge_end { ang + std::f64::consts::PI } else { ang };
            let sign = if (o.swing == "left") != hinge_end { 1.0 } else { -1.0 };
            let open = o.open.to_radians() * sign;
            if cx.game {
                lp.insert("game".into(), json!({"collider": "box", "interactive": "door", "hinge_axis": [0, 0, 1], "open_sign": sign}));
            }
            lp.insert("hinge".into(), json!(if hinge_end { "end" } else { "start" }));
            cx.push(leaf_name.clone(), leaf, fill, lp, &format!("open|{oid}|leaf"), &storey, "box");
            let last = cx.outs.len() - 1;
            cx.outs[last].pivot = hinge;
            cx.outs[last].rot_z = dir_ang + open;
            let _ = nl;
        } else {
            let gt = 0.012;
            let panes = if o.kind == "sliding_door" { 2 } else { 1 };
            let mut glass = Mesh::new();
            for k in 0..panes {
                let w0 = fr + lw * k as f64 / panes as f64;
                let y = if panes == 2 { (k as f64 - 0.5) * 0.03 } else { 0.0 };
                let b = boxm(DVec3::new(w0, y - gt * 0.5, z0), DVec3::new(w0 + lw / panes as f64 + if panes == 2 { 0.02 } else { 0.0 }, y + gt * 0.5, z0 + lh), fill.tile_m);
                let base = glass.md.v.len() as u32;
                glass.md.v.extend(b.md.v);
                glass.md.i.extend(b.md.i.into_iter().map(|i| i + base));
            }
            if cx.game {
                lp.insert("game".into(), json!({"collider": "box"}));
            }
            cx.push(leaf_name.clone(), glass, fill, lp, &format!("open|{oid}|glass"), &storey, "box");
            let last = cx.outs.len() - 1;
            cx.outs[last].pivot = origin;
            cx.outs[last].rot_z = ang;
        }
    }

    // rooms: floor finish layer and optional ceiling
    for (id, r) in &plan.rooms {
        if r.poly.len() < 3 {
            cx.rep.err(id, "a room poly needs 3 points".into());
            continue;
        }
        let (storey, lv) = cx.level(id, r.level.as_ref());
        let poly: Vec<DVec2> = r.poly.iter().map(|p| v2(*p)).collect();
        let area = signed_area(&poly).abs();
        let name = r.name.clone().unwrap_or_else(|| id.clone());
        let ft = r.floor_thickness.unwrap_or(0.02);
        let floor_spec = r.floor.clone().unwrap_or_else(|| defs.floor.clone());
        if floor_spec != "none" {
            let f = cx.fin(id, &floor_spec, "polished_concrete");
            let m = prism(&poly, &[], lv.z, lv.z + ft, f.tile_m);
            let pr = props("IfcCovering", json!({"name": format!("{name} floor"), "predefined_type": "FLOORING", "room": name,
                "psets": {"Qto_SpaceBaseQuantities": {"NetFloorArea": area}}}));
            cx.push(format!("floor_{id}"), m, f, pr, &format!("room|{id}|floor"), &storey, "mesh");
        }
        if let Some(c) = &r.ceiling {
            let f = cx.fin(id, c, "paint:white");
            let top = lv.z + lv.height;
            let m = prism(&poly, &[], top - 0.02, top, f.tile_m);
            let pr = props("IfcCovering", json!({"name": format!("{name} ceiling"), "predefined_type": "CEILING", "room": name}));
            cx.push(format!("ceiling_{id}"), m, f, pr, &format!("room|{id}|ceiling"), &storey, "mesh");
        }
    }

    // slabs
    for (id, s) in &plan.slabs {
        if s.poly.len() < 3 {
            cx.rep.err(id, "a slab poly needs 3 points".into());
            continue;
        }
        let (storey, lv) = cx.level(id, s.level.as_ref());
        let th = s.thickness.unwrap_or(0.2);
        let top = lv.z + s.top.unwrap_or(0.0);
        let f = cx.fin(id, &s.finish.clone().unwrap_or_else(|| defs.slab.clone()), "concrete");
        let poly: Vec<DVec2> = s.poly.iter().map(|p| v2(*p)).collect();
        let mut holes: Vec<Vec<DVec2>> = s.holes.iter().map(|h| h.iter().map(|p| v2(*p)).collect()).collect();
        if let Some(dmg) = &s.damage {
            let mut rng = Rng::new(dmg.seed, id);
            let area = signed_area(&poly).abs();
            let want = dmg.holes.unwrap_or(((area / 12.0).round() as usize).max(1));
            let (mut lo, mut hi) = (DVec2::splat(f64::MAX), DVec2::splat(f64::MIN));
            poly.iter().for_each(|p| { lo = lo.min(*p); hi = hi.max(*p); });
            let mut placed = 0;
            let scale = dmg.amount.unwrap_or(0.5).clamp(0.1, 1.0);
            for _ in 0..want * 20 {
                if placed >= want {
                    break;
                }
                let r = rng.range(0.4, 1.4) * scale;
                let c = DVec2::new(rng.range(lo.x, hi.x), rng.range(lo.y, hi.y));
                if !inside(c, &poly) || dist_to_ring(c, &poly) < r * 1.2 + 0.2 {
                    continue;
                }
                if holes.iter().any(|h| inside(c, h) || dist_to_ring(c, h) < r * 1.2 + 0.3) {
                    continue;
                }
                let b = blob(c, r, &mut rng);
                // rubble of the collapsed part below the hole
                for k in 0..3 {
                    let p = c + DVec2::new(rng.range(-r, r), rng.range(-r, r)) * 0.6;
                    let size = rng.range(0.15, 0.4) * scale;
                    let piece = chunk(p.extend(lv.z), size, &mut rng, f.tile_m);
                    let pr = props("IfcBuildingElementProxy", json!({"name": format!("{id} rubble {placed}.{k}"), "object_type": "RUBBLE", "part_of": format!("slab_{id}")}));
                    pending.push((format!("rubble_{id}_{placed}_{k}"), piece, f.clone(), pr, format!("rubble|{id}|{placed}|{k}"), storey.clone()));
                }
                holes.push(b);
                placed += 1;
            }
        }
        let m = prism(&poly, &holes, top - th, top, f.tile_m);
        let kind = s.kind.clone().unwrap_or_else(|| "floor".into());
        let pr = props(if kind == "roof" { "IfcRoof" } else { "IfcSlab" }, json!({"name": id, "predefined_type": if kind == "roof" { "FLAT_ROOF" } else { "FLOOR" }}));
        cx.push(format!("slab_{id}"), m, f, pr, &format!("slab|{id}"), &storey, "mesh");
    }

    // pools: tiled shell, coping, water volume
    let mut ground_holes = Vec::new();
    for (id, p) in &plan.pools {
        if p.poly.len() < 3 {
            cx.rep.err(id, "a pool poly needs 3 points".into());
            continue;
        }
        let (storey, lv) = cx.level(id, p.level.as_ref());
        let poly = ccw(p.poly.iter().map(|q| v2(*q)).collect());
        let depth = p.depth.unwrap_or(1.4).max(0.2);
        let tile = cx.fin(id, &p.finish.clone().unwrap_or_else(|| "pool_tile".into()), "pool_tile");
        let wall_t = 0.2;
        let shell_out = offset_line(&poly, true, -wall_t);
        let z = lv.z;
        let shell = cup(&shell_out, &poly, z - depth - wall_t, z - depth, z, tile.tile_m);
        let area = signed_area(&poly).abs();
        let pr = props("IfcBuildingElementProxy", json!({"name": id, "object_type": "POOL", "psets": {"Pset_Pool": {"Depth": depth, "WaterArea": area, "WaterVolume": area * (depth - p.freeboard.unwrap_or(0.1))}}}));
        cx.push(format!("pool_{id}"), shell, tile, pr, &format!("pool|{id}"), &storey, "mesh");
        let cw = p.coping_width.unwrap_or(0.3);
        let cop_f = cx.fin(id, &p.coping.clone().unwrap_or_else(|| "stone".into()), "stone");
        let cop_out = offset_line(&poly, true, -cw.max(wall_t));
        let cop = prism(&cop_out, &[poly.clone()], z, z + 0.03, cop_f.tile_m);
        let pr = props("IfcCovering", json!({"name": format!("{id} coping"), "predefined_type": "COPING", "part_of": format!("pool_{id}")}));
        cx.push(format!("pool_{id}.coping"), cop, cop_f, pr, &format!("pool|{id}|coping"), &storey, "mesh");
        if p.water.unwrap_or(true) {
            let wf = cx.fin(id, &p.water_finish.clone().unwrap_or_else(|| "water".into()), "water");
            let fb = p.freeboard.unwrap_or(0.1).clamp(0.0, depth - 0.05);
            let water = prism(&poly, &[], z - depth + 0.001, z - fb, wf.tile_m);
            let mut pr = props("IfcBuildingElementProxy", json!({"name": format!("{id} water"), "object_type": "WATER", "part_of": format!("pool_{id}")}));
            pr.insert("density".into(), json!(1000.0));
            cx.push(format!("pool_{id}.water"), water, wf, pr, &format!("pool|{id}|water"), &storey, "none");
            if cx.game {
                let last = cx.outs.len() - 1;
                cx.outs[last].props.insert("game".into(), json!({"collider": "none", "trigger": "water"}));
            }
        }
        ground_holes.push(cop_out);
    }

    // stairs
    for (id, s) in &plan.stairs {
        let (storey, lv) = cx.level(id, s.level.as_ref());
        let rise = s.rise.unwrap_or(lv.height);
        let n = ((rise / 0.175).round() as usize).max(2);
        let r = rise / n as f64;
        let run = s.run.unwrap_or(0.28);
        if !(0.2..=0.4).contains(&run) {
            cx.rep.warn(id, format!("tread depth {run:.2} m is outside 0.20–0.40 m"));
        }
        if 2.0 * r + run < 0.6 || 2.0 * r + run > 0.66 {
            cx.rep.warn(id, format!("2 risers + tread = {:.2} m (comfortable stairs: 0.60–0.66 m, Blondel)", 2.0 * r + run));
        }
        let mut prof = vec![DVec2::new(0.0, 0.0)];
        for k in 0..n {
            prof.push(DVec2::new(k as f64 * run, (k + 1) as f64 * r));
            prof.push(DVec2::new((k + 1) as f64 * run, (k + 1) as f64 * r));
        }
        prof.push(DVec2::new(n as f64 * run, 0.0));
        let a = s.dir.to_radians();
        let dir = DVec2::new(a.cos(), a.sin());
        let f = cx.fin(id, &s.finish.clone().unwrap_or_else(|| "concrete".into()), "concrete");
        let m = profile_solid(&prof, v2(s.start).extend(lv.z), dir, s.width.unwrap_or(1.0), f.tile_m);
        let pr = props("IfcStair", json!({"name": id, "predefined_type": "STRAIGHT_RUN_STAIR", "psets": {"Pset_StairCommon": {"NumberOfRiser": n, "NumberOfTreads": n, "RiserHeight": r, "TreadLength": run}}}));
        cx.push(format!("stair_{id}"), m, f, pr, &format!("stair|{id}"), &storey, "mesh");
    }

    for (name, mesh, f, pr, key, storey) in pending {
        cx.push(name, mesh, f, pr, &key, &storey, "convex");
    }
    // ground around everything, with holes for pools
    let ground = plan.ground.clone().unwrap_or(json!({}));
    if ground != json!(false) {
        let (mut lo, mut hi) = (DVec2::splat(f64::MAX), DVec2::splat(f64::MIN));
        for o in &cx.outs {
            for v in &o.mesh.md.v {
                let p = DVec2::new(v.pos[0] as f64, v.pos[1] as f64);
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        if lo.x <= hi.x {
            let margin = ground.get("margin").and_then(|m| m.as_f64()).unwrap_or(4.0);
            let (lo, hi) = (lo - DVec2::splat(margin), hi + DVec2::splat(margin));
            let spec = ground.get("finish").and_then(|f| f.as_str()).unwrap_or("grass").to_string();
            let f = cx.fin("ground", &spec, "grass");
            let z = plan.levels.values().map(|l| l.z).fold(f64::MAX, f64::min);
            let z = if z == f64::MAX { 0.0 } else { z };
            let rect = vec![lo, DVec2::new(hi.x, lo.y), hi, DVec2::new(lo.x, hi.y)];
            let m = prism(&rect, &ground_holes, z - 0.3, z - 0.001, f.tile_m);
            let pr = props("IfcGeographicElement", json!({"name": "ground", "predefined_type": "TERRAIN"}));
            let storey = plan.levels.keys().next().cloned().unwrap_or_else(|| "L0".into());
            cx.push("ground".into(), m, f, pr, "ground", &storey, "mesh");
        }
    }
    (cx, footprints)
}

// ------------------------------------------------------------------ output

/// Applies an RFC 7396 merge patch to the plan file text.
pub fn patch_plan(path: &str, patch: &str) -> Result<()> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let mut v: Value = serde_json::from_str(&text).with_context(|| format!("{path}: invalid JSON"))?;
    let p: Value = if std::path::Path::new(patch).is_file() {
        serde_json::from_str(&std::fs::read_to_string(patch)?)?
    } else {
        serde_json::from_str(patch).context("--patch: neither a file nor valid JSON")?
    };
    crate::json_merge_patch(&mut v, &p);
    // validate before writing
    serde_json::from_value::<Plan>(v.clone()).map_err(|e| anyhow::anyhow!("patched plan is invalid: {e}"))?;
    std::fs::write(path, serde_json::to_string_pretty(&v)? + "\n")?;
    Ok(())
}

pub struct Opts {
    pub svg: bool,
    pub level: Option<String>,
}

pub fn run(plan_path: &str, out_dir: &str, o: &Opts) -> Result<Value> {
    let text = std::fs::read_to_string(plan_path).with_context(|| format!("reading {plan_path}"))?;
    let plan: Plan = serde_json::from_str(&text).map_err(|e| anyhow::anyhow!("{plan_path}: {e} (see `lampiao spec --topic plan`)"))?;
    let base = std::path::Path::new(plan_path).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let plan = expand_levels(plan);
    let out = std::path::Path::new(out_dir);
    std::fs::create_dir_all(out.join("meshes"))?;
    let (cx, footprints) = build(&plan);
    if cx.outs.is_empty() {
        bail!("plan: nothing to build ({} issue(s): {})", cx.rep.issues.len(), serde_json::to_string(&cx.rep.issues)?);
    }
    // stale meshes from an earlier build would linger; the folder is ours
    for e in std::fs::read_dir(out.join("meshes"))?.flatten() {
        if e.path().extension().is_some_and(|x| x == "raw") {
            let _ = std::fs::remove_file(e.path());
        }
    }
    let mut materials = Map::new();
    for (k, f) in &cx.finishes {
        write_textures(f, &out.join("textures"), base)?;
        materials.insert(k.clone(), f.mat.clone());
    }
    for (k, v) in &plan.materials {
        materials.insert(k.clone(), v.clone());
    }
    let mut objects = Vec::new();
    let mut tris = 0usize;
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for ob in &cx.outs {
        // vertices relative to the pivot (and unrotated for rotated objects, whose meshes are built local)
        let local = ob.rot_z != 0.0 || ob.name.starts_with("door_") || ob.name.starts_with("window_");
        let mut md = ob.mesh.md.clone();
        if !local {
            for v in &mut md.v {
                v.pos = (Vec3::from(v.pos) - ob.pivot.as_vec3()).into();
                v.opos = v.pos;
            }
        }
        for v in &ob.mesh.md.v {
            let p = if local {
                let (s, c) = (ob.rot_z.sin() as f32, ob.rot_z.cos() as f32);
                let q = Vec3::from(v.pos);
                ob.pivot.as_vec3() + Vec3::new(q.x * c - q.y * s, q.x * s + q.y * c, q.z)
            } else {
                Vec3::from(v.pos)
            };
            lo = lo.min(p);
            hi = hi.max(p);
        }
        tris += md.i.len() / 3;
        let file = format!("meshes/{}.raw", ob.name.replace(['/', '\\', ' '], "_"));
        std::fs::write(out.join(&file), crate::ifc::raw_bytes(&md))?;
        let mut obj = json!({"name": ob.name, "kind": "mesh", "mesh": {"prim": "raw", "path": file}, "mat": ob.finish.key,
                             "loc": [ob.pivot.x, ob.pivot.y, ob.pivot.z], "props": Value::Object(ob.props.clone())});
        if ob.rot_z != 0.0 {
            obj["rot"] = json!([0.0, 0.0, ob.rot_z]);
        }
        objects.push(obj);
    }
    let rubble = cx.outs.iter().filter(|o| o.name.starts_with("rubble_")).count();
    for x in &plan.objects {
        objects.push(x.clone());
    }
    // a default sun, unless the plan brings its own (objects named "Sun")
    if !plan.objects.iter().any(|o| o["name"] == "Sun") {
        objects.push(json!({"name": "Sun", "kind": "light", "type": "SUN", "energy": 4.0, "rot": [0.8, 0.0, 0.6], "size": 0.02}));
    }
    let mut scene = json!({"width": 1280, "height": 720, "units": "m", "world": {"sky": {"sun_elevation": 0.8, "sun_rotation": 0.6}},
                           "materials": materials, "objects": objects});
    for (k, v) in &plan.scene {
        scene[k] = v.clone();
    }
    std::fs::write(out.join("scene.json"), serde_json::to_string_pretty(&scene)? + "\n")?;
    let bb = crate::inspect::Aabb { min: lo, max: hi };
    // frame the building, not the ground margin
    let core = building_bounds(&cx).unwrap_or(bb);
    let (cam, target) = crate::inspect::frame_camera(core, crate::inspect::angle_dir("iso").unwrap_or(Vec3::new(1.0, -1.0, 0.7)), 35.0, 1.1);
    let diag = bb.size().length().max(1.0);
    let frame = json!({"f": 1, "cam": {"pos": cam, "target": target, "lens": 35, "clip": [0.05, (diag * 6.0).max(100.0)]}});
    std::fs::write(out.join("frames.jsonl"), format!("{frame}\n"))?;
    let svg_path = out.join("plan.svg");
    if o.svg {
        let svg = plan_svg(&plan, &cx, &footprints, o.level.as_deref())?;
        std::fs::write(&svg_path, svg)?;
    }
    // report: rooms with areas, counts, issues
    let rooms: Vec<Value> = plan.rooms.iter().map(|(id, r)| {
        let poly: Vec<DVec2> = r.poly.iter().map(|p| v2(*p)).collect();
        json!({"id": id, "name": r.name.clone().unwrap_or_else(|| id.clone()), "area_m2": (signed_area(&poly).abs() * 100.0).round() / 100.0,
               "level": r.level.clone().unwrap_or_else(|| plan.levels.keys().next().cloned().unwrap_or_else(|| "L0".into()))})
    }).collect();
    let errors = cx.rep.issues.iter().filter(|i| i["severity"] == "error").count();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for k in ["walls", "openings", "rooms", "slabs", "pools", "stairs"] {
        counts.insert(k, match k {
            "walls" => plan.walls.len(),
            "openings" => plan.openings.len(),
            "rooms" => plan.rooms.len(),
            "slabs" => plan.slabs.len(),
            "pools" => plan.pools.len(),
            _ => plan.stairs.len(),
        });
    }
    Ok(json!({
        "ev": "plan",
        "ok": errors == 0,
        "out": out_dir,
        "scene": out.join("scene.json"),
        "frames": out.join("frames.jsonl"),
        "svg": if o.svg { json!(svg_path) } else { Value::Null },
        "target": plan.target.clone().unwrap_or_else(|| "arch".into()),
        "elements": counts,
        "objects": cx.outs.len(),
        "rubble": rubble,
        "levels": plan.levels.iter().map(|(k, l)| json!({"name": k, "z": l.z, "height": l.height})).collect::<Vec<_>>(),
        "triangles": tris,
        "finishes": cx.finishes.values().map(|f| json!({"key": f.key, "label": f.label, "tile_m": f.tile_m})).collect::<Vec<_>>(),
        "rooms": rooms,
        "size_m": [(hi.x - lo.x) as f64, (hi.y - lo.y) as f64, (hi.z - lo.z) as f64],
        "issues": cx.rep.issues,
        "next": "look at it: lampiao look <out>/scene.json <out>/frames.jsonl --views iso,top --out look.jpg; game: lampiao export <out>/scene.json --out x.glb --validate; architecture: lampiao export <out>/scene.json --out x.ifc, lampiao draw <out>/scene.json --sheet --out sheet.svg",
    }))
}

fn building_bounds(cx: &Ctx) -> Option<crate::inspect::Aabb> {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for o in cx.outs.iter().filter(|o| o.name != "ground") {
        for v in &o.mesh.md.v {
            let p = if o.rot_z != 0.0 || o.name.starts_with("door_") || o.name.starts_with("window_") {
                o.pivot.as_vec3()
            } else {
                Vec3::from(v.pos)
            };
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    (lo.x <= hi.x).then_some(crate::inspect::Aabb { min: lo, max: hi })
}

// ------------------------------------------------------------------ 2D plan drawing

fn plan_svg(plan: &Plan, cx: &Ctx, footprints: &[(String, Vec<(DVec2, DVec2)>, f64)], level: Option<&str>) -> Result<String> {
    let first_level = plan.levels.keys().next().cloned().unwrap_or_else(|| "L0".into());
    let level = level.map(String::from).unwrap_or(first_level.clone());
    let on_level = |l: &Option<String>| l.clone().unwrap_or_else(|| first_level.clone()) == level;
    // bounds of what is drawn
    let (mut lo, mut hi) = (DVec2::splat(f64::MAX), DVec2::splat(f64::MIN));
    let mut grow = |p: DVec2| {
        lo = lo.min(p);
        hi = hi.max(p);
    };
    for (id, pieces, _) in footprints {
        if !plan.walls.get(id).is_some_and(|w| on_level(&w.level)) {
            continue;
        }
        for (a, b) in pieces {
            grow(*a);
            grow(*b);
        }
    }
    for r in plan.rooms.values().filter(|r| on_level(&r.level)) {
        r.poly.iter().for_each(|p| grow(v2(*p)));
    }
    for p in plan.pools.values().filter(|p| on_level(&p.level)) {
        p.poly.iter().for_each(|q| grow(v2(*q) ));
    }
    if lo.x > hi.x {
        bail!("plan.svg: nothing on level \"{level}\"");
    }
    let ext = (hi - lo).max(DVec2::splat(0.5));
    let (pw, ph, margin) = (420.0f64, 297.0f64, 12.0f64);
    let area = DVec2::new(pw - 2.0 * margin - 20.0, ph - 2.0 * margin - 40.0);
    let denom = crate::sheet::pick_scale(&[Vec2::new(ext.x as f32, ext.y as f32)], Vec2::new(area.x as f32, area.y as f32)) as f64;
    let mm = |m: f64| m * 1000.0 / denom;
    let ox = margin + 10.0 + (area.x - mm(ext.x)) * 0.5;
    let oy = margin + 20.0 + (area.y - mm(ext.y)) * 0.5 + mm(ext.y);
    let tx = |p: DVec2| (ox + mm(p.x - lo.x), oy - mm(p.y - lo.y));
    let path = |pts: &[DVec2]| {
        let mut d = String::new();
        for (k, p) in pts.iter().enumerate() {
            let (x, y) = tx(*p);
            let _ = write!(d, "{}{x:.2},{y:.2}", if k == 0 { "M" } else { "L" });
        }
        d + "Z"
    };
    let esc = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    let mut s = String::new();
    writeln!(s, r#"<svg xmlns="http://www.w3.org/2000/svg" width="{pw}mm" height="{ph}mm" viewBox="0 0 {pw} {ph}" font-family="Helvetica, Arial, sans-serif">"#)?;
    writeln!(s, r##"<rect width="{pw}" height="{ph}" fill="#fff"/><rect x="{margin}" y="{margin}" width="{}" height="{}" fill="none" stroke="#000" stroke-width="0.5"/>"##, pw - 2.0 * margin, ph - 2.0 * margin)?;
    // pools
    for (id, p) in plan.pools.iter().filter(|(_, p)| on_level(&p.level)) {
        let poly = ccw(p.poly.iter().map(|q| v2(*q)).collect());
        let cop = offset_line(&poly, true, -p.coping_width.unwrap_or(0.3).max(0.2));
        writeln!(s, r##"<path d="{}" fill="#e7e4de" stroke="#555" stroke-width="0.2"/><path d="{}" fill="#bfe3f0" stroke="#1d6f99" stroke-width="0.3"/>"##, path(&cop), path(&poly))?;
        let c = tx(centroid(&poly));
        writeln!(s, r##"<text x="{:.2}" y="{:.2}" font-size="3" text-anchor="middle" fill="#1d6f99">{} {:.1} m²</text>"##, c.0, c.1, esc(id), signed_area(&poly).abs())?;
    }
    // rooms
    for (id, r) in plan.rooms.iter().filter(|(_, r)| on_level(&r.level)) {
        let poly: Vec<DVec2> = r.poly.iter().map(|p| v2(*p)).collect();
        writeln!(s, r##"<path d="{}" fill="#f6f3ec" stroke="none"/>"##, path(&poly))?;
        let c = tx(centroid(&poly));
        let name = r.name.clone().unwrap_or_else(|| id.clone());
        writeln!(s, r##"<text x="{:.2}" y="{:.2}" font-size="3.2" font-weight="bold" text-anchor="middle">{}</text><text x="{:.2}" y="{:.2}" font-size="2.6" text-anchor="middle" fill="#444">{:.2} m²</text>"##,
            c.0, c.1, esc(&name), c.0, c.1 + 3.6, signed_area(&poly).abs())?;
    }
    // stairs
    for (_, st) in plan.stairs.iter().filter(|(_, st)| on_level(&st.level)) {
        let lv = st.level.as_ref().and_then(|l| plan.levels.get(l)).copied().unwrap_or(Level { z: 0.0, height: d_height(), repeat: None });
        let rise = st.rise.unwrap_or(lv.height);
        let n = ((rise / 0.175).round() as usize).max(2);
        let run = st.run.unwrap_or(0.28);
        let a = st.dir.to_radians();
        let (d, nl) = (DVec2::new(a.cos(), a.sin()), DVec2::new(-a.sin(), a.cos()));
        let w = st.width.unwrap_or(1.0) * 0.5;
        let o = v2(st.start);
        let mut dd = String::new();
        for k in 0..=n {
            let (p, q) = (tx(o + d * (k as f64 * run) + nl * w), tx(o + d * (k as f64 * run) - nl * w));
            let _ = write!(dd, "M{:.2},{:.2}L{:.2},{:.2}", p.0, p.1, q.0, q.1);
        }
        let (p, q) = (tx(o + nl * w), tx(o + d * (n as f64 * run) + nl * w));
        let _ = write!(dd, "M{:.2},{:.2}L{:.2},{:.2}", p.0, p.1, q.0, q.1);
        let (p, q) = (tx(o - nl * w), tx(o + d * (n as f64 * run) - nl * w));
        let _ = write!(dd, "M{:.2},{:.2}L{:.2},{:.2}", p.0, p.1, q.0, q.1);
        let (a0, a1) = (tx(o + d * (run * 0.5)), tx(o + d * (n as f64 * run - run * 0.5)));
        writeln!(s, r##"<path d="{dd}" fill="none" stroke="#333" stroke-width="0.18"/><path d="M{:.2},{:.2}L{:.2},{:.2}" stroke="#333" stroke-width="0.25" marker-end="url(#arrow)"/>"##, a0.0, a0.1, a1.0, a1.1)?;
    }
    // walls (cut at the plan height: solid)
    let mut wd = String::new();
    for (id, pieces, _) in footprints {
        if !plan.walls.get(id).is_some_and(|w| on_level(&w.level)) {
            continue;
        }
        for k in (0..pieces.len()).step_by(2) {
            let ((l0, r0), (l1, r1)) = (pieces[k], pieces[k + 1]);
            wd += &path(&[l0, l1, r1, r0]);
        }
    }
    writeln!(s, r##"<path d="{wd}" fill="#1e1e1e" stroke="#1e1e1e" stroke-width="0.1"/>"##)?;
    // doors and windows
    for (oid, o) in &plan.openings {
        let Some(w) = plan.walls.get(&o.wall) else { continue };
        if !on_level(&w.level) || o.seg + 1 > w.path.len() || (!w.closed && o.seg + 1 >= w.path.len()) {
            continue;
        }
        if !cx.rep.issues.iter().all(|i| i["id"] != json!(oid) || i["severity"] != "error") {
            continue;
        }
        let t = w.thickness.unwrap_or(plan.defaults.wall_thickness);
        let (p, q) = (v2(w.path[o.seg]), v2(w.path[(o.seg + 1) % w.path.len()]));
        let d = (q - p).normalize();
        let nl = DVec2::new(-d.y, d.x);
        let (a, b) = (p + d * o.at, p + d * (o.at + o.width));
        match o.kind.as_str() {
            "door" => {
                let hinge_end = o.hinge == "end";
                let (h, f) = if hinge_end { (b, a) } else { (a, b) };
                let side = if o.swing == "left" { nl } else { -nl };
                let face = h + side * (t * 0.5);
                let tip = face + side * o.width;
                let (hx, fx, tp) = (tx(face), tx(f + side * (t * 0.5)), tx(tip));
                let r = mm(o.width);
                // the arc goes from the leaf tip (open, 90°) to the closed position at the far jamb
                let sweep = if (o.swing == "left") != hinge_end { 1 } else { 0 };
                writeln!(s, r##"<path d="M{:.2},{:.2}L{:.2},{:.2}" stroke="#000" stroke-width="0.35"/><path d="M{:.2},{:.2}A{r:.2},{r:.2} 0 0 {} {:.2},{:.2}" fill="none" stroke="#000" stroke-width="0.15" stroke-dasharray="0.8 0.5"/>"##,
                    hx.0, hx.1, tp.0, tp.1, tp.0, tp.1, 1 - sweep, fx.0, fx.1)?;
            }
            "window" | "sliding_door" => {
                for off in [-t * 0.5, 0.0, t * 0.5] {
                    let (x0, x1) = (tx(a + nl * off), tx(b + nl * off));
                    writeln!(s, r##"<path d="M{:.2},{:.2}L{:.2},{:.2}" stroke="#1d6f99" stroke-width="{}"/>"##, x0.0, x0.1, x1.0, x1.1, if off == 0.0 { 0.3 } else { 0.15 })?;
                }
            }
            _ => {}
        }
    }
    // overall dimensions
    let (x0, y0) = tx(lo);
    let (x1, y1) = tx(hi);
    let dy = y0 + 8.0;
    writeln!(s, r##"<g stroke="#0057b7" stroke-width="0.18" fill="#0057b7" font-size="2.8"><path d="M{x0:.2},{dy:.2}L{x1:.2},{dy:.2}M{x0:.2},{:.2}L{x0:.2},{:.2}M{x1:.2},{:.2}L{x1:.2},{:.2}"/><text x="{:.2}" y="{:.2}" stroke="none" text-anchor="middle">{:.2} m</text></g>"##,
        dy - 1.5, dy + 1.5, dy - 1.5, dy + 1.5, (x0 + x1) * 0.5, dy - 1.0, ext.x)?;
    let dx = x0 - 8.0;
    writeln!(s, r##"<g stroke="#0057b7" stroke-width="0.18" fill="#0057b7" font-size="2.8"><path d="M{dx:.2},{y0:.2}L{dx:.2},{y1:.2}M{:.2},{y0:.2}L{:.2},{y0:.2}M{:.2},{y1:.2}L{:.2},{y1:.2}"/><text x="{:.2}" y="{:.2}" stroke="none" text-anchor="middle" transform="rotate(-90 {:.2} {:.2})">{:.2} m</text></g>"##,
        dx - 1.5, dx + 1.5, dx - 1.5, dx + 1.5, dx - 1.2, (y0 + y1) * 0.5, dx - 1.2, (y0 + y1) * 0.5, ext.y)?;
    // title, scale bar, north
    let title = plan.name.clone().unwrap_or_else(|| "Plan".into());
    let total: f64 = plan.rooms.values().filter(|r| on_level(&r.level)).map(|r| signed_area(&r.poly.iter().map(|p| v2(*p)).collect::<Vec<_>>()).abs()).sum();
    writeln!(s, r##"<text x="{:.2}" y="{:.2}" font-size="5" font-weight="bold">{} — {}</text><text x="{:.2}" y="{:.2}" font-size="3">Scale 1:{denom} (A3) · rooms {:.2} m²</text>"##,
        margin + 4.0, margin + 8.0, esc(&title), esc(&level), margin + 4.0, margin + 13.0, total)?;
    let bar = mm(if denom >= 200.0 { 10.0 } else { 5.0 });
    let (bx, by) = (pw - margin - 10.0 - bar, ph - margin - 8.0);
    writeln!(s, r##"<path d="M{bx:.2},{by:.2}h{bar:.2}" stroke="#000" stroke-width="0.8"/><text x="{:.2}" y="{:.2}" font-size="2.6" text-anchor="middle">{} m</text>"##, bx + bar * 0.5, by - 2.0, if denom >= 200.0 { 10 } else { 5 })?;
    let (nx, ny) = (pw - margin - 12.0, margin + 14.0);
    writeln!(s, r##"<path d="M{nx:.2},{:.2}L{:.2},{:.2}L{nx:.2},{:.2}L{:.2},{:.2}Z" fill="#000"/><text x="{nx:.2}" y="{:.2}" font-size="3" text-anchor="middle">N</text>"##, ny - 6.0, nx + 2.5, ny + 2.0, ny, nx - 2.5, ny + 2.0, ny - 7.5)?;
    writeln!(s, r##"<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4" markerHeight="4" orient="auto"><path d="M0,0L10,5L0,10z" fill="#333"/></marker></defs>"##)?;
    writeln!(s, "</svg>")?;
    Ok(s)
}

// ------------------------------------------------------------------ CLI

pub fn run_cli(a: &[String]) -> Result<()> {
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    if a.iter().any(|x| x == "--example") {
        println!("{EXAMPLE}");
        return Ok(());
    }
    let pp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("plan: missing plan.json (`lampiao plan --example` prints one)"))?;
    if let Some(p) = get("--patch") {
        patch_plan(pp, &p)?;
    }
    let out = get("--out").unwrap_or_else(|| {
        let stem = std::path::Path::new(pp).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "plan".into());
        format!("{stem}_build")
    });
    let rep = run(pp, &out, &Opts { svg: !a.iter().any(|x| x == "--no-svg"), level: get("--level") })?;
    let ok = rep["ok"].as_bool().unwrap_or(false);
    eprintln!("{}", serde_json::to_string_pretty(&rep)?);
    if !ok && a.iter().any(|x| x == "--strict") {
        bail!("plan has errors (see issues)");
    }
    Ok(())
}

/// A small house with a pool: the starting point `lampiao plan --example` prints.
pub const EXAMPLE: &str = r##"{
  "name": "Pool house",
  "target": "arch",
  "levels": {"L0": {"z": 0, "height": 2.8}},
  "defaults": {"wall_thickness": 0.2, "wall": "paint:offwhite", "floor": "wood:oak"},
  "walls": {
    "outer": {"path": [[0, 0], [10, 0], [10, 7], [0, 7]], "closed": true, "outer": "concrete", "inner": "paint:offwhite"},
    "middle": {"path": [[6, 0], [6, 7]], "thickness": 0.12}
  },
  "openings": {
    "front_door": {"wall": "outer", "seg": 0, "at": 1.5, "width": 1.0, "kind": "door", "swing": "left", "open": 35},
    "living_glass": {"wall": "outer", "seg": 1, "at": 1.0, "width": 3.0, "kind": "sliding_door", "height": 2.3},
    "kitchen_window": {"wall": "outer", "seg": 2, "at": 6.0, "width": 1.6, "kind": "window", "sill": 1.1, "height": 1.0},
    "inner_door": {"wall": "middle", "seg": 0, "at": 4.5, "width": 0.9, "kind": "door", "swing": "right"}
  },
  "rooms": {
    "living": {"name": "Living", "poly": [[6.06, 0.1], [9.9, 0.1], [9.9, 6.9], [6.06, 6.9]], "floor": "wood:oak"},
    "kitchen": {"name": "Kitchen", "poly": [[0.1, 0.1], [5.94, 0.1], [5.94, 6.9], [0.1, 6.9]], "floor": "tile:white:0.6"}
  },
  "slabs": {
    "roof": {"poly": [[-0.4, -0.4], [10.4, -0.4], [10.4, 7.4], [-0.4, 7.4]], "top": 3.0, "thickness": 0.2, "kind": "roof", "finish": "concrete"}
  },
  "pools": {
    "pool": {"poly": [[12, 1], [20, 1], [20, 5], [12, 5]], "depth": 1.5, "coping": "stone"}
  },
  "ground": {"finish": "grass", "margin": 4}
}"##;

#[cfg(test)]
mod tests {
    use super::*;

    fn closed_and_volume(m: &MeshData) -> (bool, f64) {
        let pos: Vec<Vec3> = m.v.iter().map(|v| Vec3::from(v.pos)).collect();
        let tris: Vec<[u32; 3]> = m.i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        let (_, v, closed) = crate::qto::measure_tris(&pos, &tris);
        (closed, v as f64)
    }

    #[test]
    fn wall_with_openings_is_closed_with_the_right_volume() {
        // 4 m × 0.2 m × 2.5 m wall with a door (1 × 2.1) and a window (1 × 1 at 1 m)
        let pts = [DVec2::new(0.0, 0.0), DVec2::new(4.0, 0.0)];
        let holes = vec![vec![Hole { a: 0.5, b: 1.5, sill: 0.0, head: 2.1 }, Hole { a: 2.5, b: 3.5, sill: 1.0, head: 2.0 }]];
        let m = wall_solid(&pts, false, 0.1, 0.1, 0.0, 2.5, (0.0, 0.0), &holes, [1.0, 1.0]);
        let (closed, v) = closed_and_volume(&m.md);
        assert!(closed, "wall mesh must be closed");
        let expect = 4.0 * 0.2 * 2.5 - 1.0 * 2.1 * 0.2 - 1.0 * 1.0 * 0.2;
        assert!((v - expect).abs() < 1e-4, "volume {v} vs {expect}");
        assert!(v > 0.0, "faces must point outwards");
    }

    #[test]
    fn closed_wall_loop_is_closed_and_mitred() {
        let pts = [DVec2::new(0.0, 0.0), DVec2::new(5.0, 0.0), DVec2::new(5.0, 4.0), DVec2::new(0.0, 4.0)];
        let m = wall_solid(&pts, true, 0.1, 0.1, 0.0, 3.0, (0.0, 0.0), &vec![vec![]; 4], [1.0, 1.0]);
        let (closed, v) = closed_and_volume(&m.md);
        assert!(closed);
        // (5.2 × 4.2 − 4.8 × 3.8) × 3
        let expect = (5.2 * 4.2 - 4.8 * 3.8) * 3.0;
        assert!((v - expect).abs() < 1e-3, "{v} vs {expect}");
    }

    #[test]
    fn pool_room_and_stairs_are_closed() {
        let sq = vec![DVec2::new(0.0, 0.0), DVec2::new(4.0, 0.0), DVec2::new(4.0, 2.0), DVec2::new(0.0, 2.0)];
        let shell = prism(&offset_line(&sq, true, -0.2), &[sq.clone()], -1.5, 0.0, [1.0, 1.0]);
        let (closed, v) = closed_and_volume(&shell.md);
        assert!(closed && (v - (4.4 * 2.4 - 8.0) * 1.5).abs() < 1e-3, "{closed} {v}");
        let prof = vec![DVec2::new(0.0, 0.0), DVec2::new(0.0, 0.2), DVec2::new(0.3, 0.2), DVec2::new(0.3, 0.4), DVec2::new(0.6, 0.4), DVec2::new(0.6, 0.0)];
        let st = profile_solid(&prof, DVec3::ZERO, DVec2::X, 1.0, [1.0, 1.0]);
        let (closed, v) = closed_and_volume(&st.md);
        assert!(closed && (v - (0.6 * 0.2 + 0.3 * 0.2)).abs() < 1e-4, "{closed} {v}");
        let b = boxm(DVec3::ZERO, DVec3::new(1.0, 2.0, 3.0), [1.0, 1.0]);
        let (closed, v) = closed_and_volume(&b.md);
        assert!(closed && (v - 6.0).abs() < 1e-5);
    }

    #[test]
    fn example_builds_without_errors_and_reports_bad_openings() {
        let mut plan: Plan = serde_json::from_str(EXAMPLE).unwrap();
        let (cx, _) = build(&plan);
        assert!(cx.rep.issues.iter().all(|i| i["severity"] != "error"), "{:?}", cx.rep.issues);
        let names: Vec<&str> = cx.outs.iter().map(|o| o.name.as_str()).collect();
        for n in ["wall_outer", "wall_outer.right", "wall_middle", "door_front_door", "door_living_glass", "window_kitchen_window", "floor_living", "pool_pool", "pool_pool.water", "ground", "slab_roof"] {
            assert!(names.contains(&n), "{n} missing from {names:?}");
        }
        // every object is a closed solid
        for o in &cx.outs {
            let (closed, _) = closed_and_volume(&o.mesh.md);
            assert!(closed, "{} is not closed", o.name);
        }
        // an opening past the end of its wall is reported, not built
        plan.openings.insert("bad".into(), serde_json::from_value(json!({"wall": "middle", "at": 6.5, "width": 1.0})).unwrap());
        let (cx, _) = build(&plan);
        assert!(cx.rep.issues.iter().any(|i| i["id"] == "bad" && i["severity"] == "error"));
        assert!(!cx.outs.iter().any(|o| o.name == "door_bad"));
    }

    #[test]
    fn separate_walls_meeting_at_a_corner_do_not_overlap() {
        let plan: Plan = serde_json::from_value(json!({"walls": {
            "a": {"path": [[0, 0], [4, 0]], "thickness": 0.2},
            "b": {"path": [[4, 0], [4, 3]], "thickness": 0.2}
        }, "ground": false})).unwrap();
        let (cx, _) = build(&plan);
        let vol: f64 = cx.outs.iter().map(|o| closed_and_volume(&o.mesh.md).1).sum();
        // L of centerline lengths 4 and 3, 0.2 thick, 2.8 high: (4.1 × 0.2 + 3.1 × 0.2 − 0.2 × 0.2) … exact union
        let expect = (4.1 * 0.2 + (3.0 - 0.1 + 0.0) * 0.2) * 2.8;
        assert!((vol - expect).abs() < 1e-3, "{vol} vs {expect}");
    }
    #[test]
    fn typical_floors_repeat_and_ruins_stay_closed() {
        let plan: Plan = serde_json::from_value(json!({
            "levels": {"G": {"z": 0, "height": 3}, "T": {"z": 3, "height": 3, "repeat": 4}},
            "walls": {
                "core": {"path": [[0, 0], [8, 0], [8, 6], [0, 6]], "closed": true, "level": "T", "thickness": 0.25},
                "ruin": {"path": [[0, -3], [8, -3]], "level": "G", "thickness": 0.3, "damage": {"amount": 0.7, "seed": 5}}
            },
            "openings": {"win": {"wall": "core", "seg": 0, "at": 2, "width": 1.5, "kind": "window"},
                         "gap": {"wall": "ruin", "at": 3, "width": 1.0, "kind": "door", "broken": true}},
            "slabs": {"floor": {"poly": [[0, 0], [8, 0], [8, 6], [0, 6]], "level": "T", "damage": {"seed": 2, "holes": 2}}},
            "ground": false
        })).unwrap();
        let plan = expand_levels(plan);
        assert_eq!(plan.levels.len(), 5);
        assert!((plan.levels["T.4"].z - 12.0).abs() < 1e-9);
        assert!(plan.walls.contains_key("core@T.3") && plan.openings["win@T.3"].wall == "core@T.3");
        let (cx, _) = build(&plan);
        assert!(cx.rep.issues.iter().all(|i| i["severity"] != "error"), "{:?}", cx.rep.issues);
        for o in &cx.outs {
            let (closed, v) = closed_and_volume(&o.mesh.md);
            assert!(closed && v > 0.0, "{} closed={closed} v={v}", o.name);
        }
        // the ruin lost material: less than the intact wall minus its door
        let ruin = cx.outs.iter().find(|o| o.name == "wall_ruin").unwrap();
        let (_, v) = closed_and_volume(&ruin.mesh.md);
        assert!(v < 8.0 * 0.3 * 3.0 - 1.0 * 2.1 * 0.3 - 0.1, "{v}");
        assert!(cx.outs.iter().any(|o| o.name.starts_with("rubble_ruin")));
        assert!(!cx.outs.iter().any(|o| o.name == "door_gap"), "a broken door has no leaf");
        // the same seed breaks it the same way
        let (cx2, _) = build(&plan);
        let v2r = closed_and_volume(&cx2.outs.iter().find(|o| o.name == "wall_ruin").unwrap().mesh.md).1;
        assert_eq!(v, v2r);
    }
    #[test]
    fn openings_listed_out_of_order_still_make_a_closed_wall() {
        let plan: Plan = serde_json::from_value(json!({
            "walls": {"w": {"path": [[0, 0], [10, 0]], "thickness": 0.2},
                      "r": {"path": [[0, 3], [10, 3]], "thickness": 0.3, "damage": {"seed": 9}}},
            "openings": {"a_far": {"wall": "w", "at": 7, "width": 1.2, "kind": "window"},
                         "b_mid": {"wall": "w", "at": 4, "width": 0.9, "kind": "door"},
                         "c_near": {"wall": "w", "at": 1, "width": 1.0, "kind": "window"},
                         "d_far": {"wall": "r", "at": 6, "width": 1.0, "kind": "door"},
                         "e_near": {"wall": "r", "at": 1.5, "width": 1.0, "kind": "window"}},
            "ground": false
        })).unwrap();
        let (cx, _) = build(&plan);
        assert!(cx.rep.issues.is_empty(), "{:?}", cx.rep.issues);
        for o in cx.outs.iter().filter(|o| o.name.starts_with("wall_")) {
            let (closed, v) = closed_and_volume(&o.mesh.md);
            assert!(closed && v > 0.0, "{} closed={closed} v={v}", o.name);
        }
        let w = cx.outs.iter().find(|o| o.name == "wall_w").unwrap();
        let v = closed_and_volume(&w.mesh.md).1;
        let expect = 0.2 * (10.0 * 2.8 - 1.2 * 1.2 - 0.9 * 2.1 - 1.0 * 1.2);
        assert!((v - expect).abs() < 0.02, "{v} vs {expect}");
    }
}
