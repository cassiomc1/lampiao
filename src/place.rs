//! Relational placement (`place`) and semantic edge/face selectors (`top`, `sides`, `vertical`, `top_rim`, …).
//! Inspired by `forma` (wrong-nebula): removes manual coordinate math by the agent and replaces fragile integer
//! indices with deterministic geometric selectors.

use crate::mesh::{ekey, Mesh};
use crate::scene::{Kind, Prim, Scene};
use anyhow::{bail, Result};
use glam::{EulerRot, Mat4, Quat, Vec3};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum AlignMode {
    Min,
    Center,
    Max,
}

#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
pub struct AlignSpec {
    pub x: Option<AlignMode>,
    pub y: Option<AlignMode>,
    pub z: Option<AlignMode>,
}

/// Relational placement in `Object.place`: rests and aligns an object relative to another (target object name).
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
pub struct PlaceSpec {
    /// Rests this object's base (min Z) on the target's top (max Z).
    pub on: Option<String>,
    /// Puts this object's top (max Z) right under the target's base (min Z).
    pub under: Option<String>,
    /// Reference for alignment when `on`/`under` are not used.
    pub target: Option<String>,
    /// Per-axis alignment (`min` | `center` | `max`) relative to the target's AABB.
    #[serde(default)]
    pub align: AlignSpec,
    /// Extra gap in meters along Z (positive moves away from the target).
    #[serde(default)]
    pub gap: f32,
    /// Final world-space offset added after the relational placement.
    #[serde(default)]
    pub offset: [f32; 3],
}

impl PlaceSpec {
    pub fn ref_name(&self) -> Option<&str> {
        self.on.as_deref().or(self.under.as_deref()).or(self.target.as_deref())
    }
}

fn local_aabb_prim(prim: &Prim, base_dir: &Path) -> Option<(Vec3, Vec3)> {
    match prim {
        Prim::Box { size } => {
            let h = Vec3::from(*size) * 0.5;
            Some((-h, h))
        }
        Prim::Plane { size } => {
            let hx = size[0] * 0.5;
            let hy = size[1] * 0.5;
            Some((Vec3::new(-hx, -hy, 0.0), Vec3::new(hx, hy, 0.0)))
        }
        Prim::Cyl { r, r2, h, .. } => {
            let rm = r.max(r2.unwrap_or(*r));
            Some((Vec3::new(-rm, -rm, -h * 0.5), Vec3::new(rm, rm, h * 0.5)))
        }
        Prim::Sphere { r, .. } => Some((Vec3::splat(-*r), Vec3::splat(*r))),
        Prim::QuadSphere { r, .. } => Some((Vec3::splat(-*r), Vec3::splat(*r))),
        Prim::Rock { radius, .. } => Some((Vec3::splat(-*radius), Vec3::splat(*radius))),
        Prim::Limb { points, k, .. } => crate::mesh_ops::limb_bounds(points, *k),
        Prim::SdfBlend { items, k, .. } => crate::mesh_ops::sdf_blend_bounds(items, *k),
        Prim::Inline { mesh: m, .. } => {
            if m.pos.is_empty() {
                None
            } else {
                let mut lo = Vec3::splat(f32::MAX);
                let mut hi = Vec3::splat(f32::MIN);
                for &p in &m.pos {
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
                Some((lo, hi))
            }
        }
        _ => {
            if let Some((path, fmt, up)) = prim.file() {
                let full = base_dir.join(path);
                if let Ok(imp) = crate::import::load(&full.to_string_lossy(), fmt, up) {
                    let mut mn = Vec3::splat(f32::INFINITY);
                    let mut mx = Vec3::splat(f32::NEG_INFINITY);
                    for p in &imp.mesh.pos {
                        mn = mn.min(*p);
                        mx = mx.max(*p);
                    }
                    if mn.x.is_finite() {
                        return Some((mn, mx));
                    }
                }
            }
            None
        }
    }
}

fn local_aabb_object(obj: &crate::scene::Object, base_dir: &Path) -> (Vec3, Vec3) {
    match &obj.kind {
        Kind::Mesh { mesh, .. } => local_aabb_prim(mesh, base_dir).unwrap_or((Vec3::splat(-0.5), Vec3::splat(0.5))),
        Kind::Fog { size, .. } => {
            let h = Vec3::from(*size) * 0.5;
            (-h, h)
        }
        Kind::Grass { size, length, .. } => {
            (Vec3::new(-size[0] * 0.5, -size[1] * 0.5, 0.0), Vec3::new(size[0] * 0.5, size[1] * 0.5, *length))
        }
        Kind::Hair { guides, segments, flatness, twist, guide_normal, .. } if !guides.is_empty() => {
            let mesh = crate::groom::locks(guides, *segments, *flatness, *twist, *guide_normal);
            let Some(first) = mesh.v.first() else { return (Vec3::ZERO, Vec3::ZERO) };
            let anchor = Vec3::from(first.pos);
            mesh.v.iter().fold((anchor, anchor), |(lo, hi), v| {
                (lo.min(v.pos.into()), hi.max(v.pos.into()))
            })
        }
        Kind::Hair { size, length, .. } => {
            (Vec3::new(-size[0] * 0.5, -size[1] * 0.5, 0.0), Vec3::new(size[0] * 0.5, size[1] * 0.5, *length))
        }
        Kind::Glb { path, .. } => {
            let full = base_dir.join(path);
            if let Ok((doc, bufs, _)) = gltf::import(&full) {
                let mut mn = Vec3::splat(f32::INFINITY);
                let mut mx = Vec3::splat(f32::NEG_INFINITY);
                for m in doc.meshes() {
                    for p in m.primitives() {
                        if let Some(iter) = p.reader(|b| Some(&bufs[b.index()])).read_positions() {
                            for v in iter {
                                // glTF Y-up -> Lampião Z-up: (x, -z, y)
                                let q = Vec3::new(v[0], -v[2], v[1]);
                                mn = mn.min(q);
                                mx = mx.max(q);
                            }
                        }
                    }
                }
                if mn.x.is_finite() {
                    return (mn, mx);
                }
            }
            (Vec3::splat(-0.5), Vec3::splat(0.5))
        }
        _ => (Vec3::ZERO, Vec3::ZERO),
    }
}

fn world_aabb_from_local(loc: [f32; 3], rot: [f32; 3], scale: [f32; 3], lmin: Vec3, lmax: Vec3) -> (Vec3, Vec3) {
    let q = Quat::from_euler(EulerRot::ZYX, rot[2], rot[1], rot[0]);
    let mat = Mat4::from_scale_rotation_translation(Vec3::from(scale), q, Vec3::from(loc));
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for &x in &[lmin.x, lmax.x] {
        for &y in &[lmin.y, lmax.y] {
            for &z in &[lmin.z, lmax.z] {
                let p = mat.transform_point3(Vec3::new(x, y, z));
                mn = mn.min(p);
                mx = mx.max(p);
            }
        }
    }
    (mn, mx)
}

/// Resolves `Object.place` in topological order, writing the final `loc` into each object.
pub fn resolve_placements(sc: &mut Scene, base_dir: &Path) -> Result<()> {
    if !sc.objects.iter().any(|o| o.place.is_some()) {
        return Ok(());
    }
    let name_to_idx: HashMap<String, usize> =
        sc.objects.iter().enumerate().map(|(i, o)| (o.name.clone(), i)).collect();

    // Topological order (detects cycles and missing targets)
    let n = sc.objects.len();
    let mut state = vec![0u8; n]; // 0 = unvisited, 1 = visiting, 2 = done
    let mut order = Vec::with_capacity(n);

    fn dfs(
        i: usize,
        sc: &Scene,
        name_to_idx: &HashMap<String, usize>,
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) -> Result<()> {
        if state[i] == 2 {
            return Ok(());
        }
        if state[i] == 1 {
            bail!("place: cycle detected involving \"{}\"", sc.objects[i].name);
        }
        state[i] = 1;
        if let Some(p) = &sc.objects[i].place {
            if let Some(ref_name) = p.ref_name() {
                let &ti = name_to_idx
                    .get(ref_name)
                    .ok_or_else(|| anyhow::anyhow!("place: target object \"{ref_name}\" not found (referenced by \"{}\")", sc.objects[i].name))?;
                if ti == i {
                    bail!("place: object \"{}\" cannot reference itself", sc.objects[i].name);
                }
                dfs(ti, sc, name_to_idx, state, order)?;
            }
        }
        if let Some(parent) = sc.objects[i].parent {
            if parent < sc.objects.len() {
                dfs(parent, sc, name_to_idx, state, order)?;
            }
        }
        state[i] = 2;
        order.push(i);
        Ok(())
    }

    for i in 0..n {
        dfs(i, sc, &name_to_idx, &mut state, &mut order)?;
    }

    let local_aabbs: Vec<(Vec3, Vec3)> = sc.objects.iter().map(|o| local_aabb_object(o, base_dir)).collect();
    let mut world_aabbs: Vec<(Vec3, Vec3)> = (0..n)
        .map(|i| {
            let o = &sc.objects[i];
            world_aabb_from_local(o.loc, o.rot, o.scale, local_aabbs[i].0, local_aabbs[i].1)
        })
        .collect();

    for i in order {
        let Some(place) = sc.objects[i].place.clone() else {
            continue;
        };
        let Some(ref_name) = place.ref_name() else {
            continue;
        };
        let ti = name_to_idx[ref_name];
        let (tmin, tmax) = world_aabbs[ti];
        let o = &sc.objects[i];
        let (omin, omax) = world_aabb_from_local(o.loc, o.rot, o.scale, local_aabbs[i].0, local_aabbs[i].1);
        let mut delta = Vec3::ZERO;

        let align_axis = |mode: AlignMode, o_lo: f32, o_hi: f32, t_lo: f32, t_hi: f32| -> f32 {
            match mode {
                AlignMode::Min => t_lo - o_lo,
                AlignMode::Center => 0.5 * (t_lo + t_hi) - 0.5 * (o_lo + o_hi),
                AlignMode::Max => t_hi - o_hi,
            }
        };

        if let Some(ax) = place.align.x {
            delta.x = align_axis(ax, omin.x, omax.x, tmin.x, tmax.x);
        }
        if let Some(ay) = place.align.y {
            delta.y = align_axis(ay, omin.y, omax.y, tmin.y, tmax.y);
        }
        if let Some(az) = place.align.z {
            delta.z = align_axis(az, omin.z, omax.z, tmin.z, tmax.z);
        }

        if place.on.is_some() {
            delta.z = (tmax.z + place.gap) - omin.z;
        } else if place.under.is_some() {
            delta.z = (tmin.z - place.gap) - omax.z;
        }

        delta += Vec3::from(place.offset);
        sc.objects[i].loc = [
            sc.objects[i].loc[0] + delta.x,
            sc.objects[i].loc[1] + delta.y,
            sc.objects[i].loc[2] + delta.z,
        ];
        world_aabbs[i] = (omin + delta, omax + delta);
    }

    Ok(())
}

// ------------------------------------------------------------------ semantic edge/face selectors

/// Semantic geometric selector (replaces fragile integer indices in `bevel` / `crease`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selector {
    All,
    Top,
    Bottom,
    Sides,
    Vertical,
    TopRim,
    BottomRim,
    OuterRim,
}

impl Selector {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "all" => Ok(Self::All),
            "top" => Ok(Self::Top),
            "bottom" => Ok(Self::Bottom),
            "sides" => Ok(Self::Sides),
            "vertical" => Ok(Self::Vertical),
            "top_rim" => Ok(Self::TopRim),
            "bottom_rim" => Ok(Self::BottomRim),
            "outer_rim" => Ok(Self::OuterRim),
            other => bail!(
                "invalid semantic selector \"{other}\" (use: all, top, bottom, sides, vertical, top_rim, bottom_rim, outer_rim)"
            ),
        }
    }
}

/// Returns the set of edges (`ekey(u, v)`) matching the given semantic selector.
pub fn select_edges(m: &Mesh, sel: Selector) -> HashSet<(u32, u32)> {
    let mut out = HashSet::new();
    if m.pos.is_empty() || m.faces.is_empty() {
        return out;
    }

    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for p in &m.pos {
        mn = mn.min(*p);
        mx = mx.max(*p);
    }
    let eps_z = ((mx.z - mn.z) * 0.02).max(1e-4);
    let center_xy = Vec3::new((mn.x + mx.x) * 0.5, (mn.y + mx.y) * 0.5, 0.0);
    let max_r = m
        .pos
        .iter()
        .map(|p| (p.x - center_xy.x).hypot(p.y - center_xy.y))
        .fold(0.0f32, f32::max);

    let fnorms: Vec<Vec3> = (0..m.faces.len()).map(|fi| m.face_normal(fi)).collect();
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for fi in 0..m.faces.len() {
        let r = m.face_corners(fi);
        let k = r.len();
        for j in 0..k {
            let u = m.corner_vert[r.start + j];
            let v = m.corner_vert[r.start + (j + 1) % k];
            let key = ekey(u, v);
            edge_faces.entry(key).or_default().push(fi);
        }
    }

    for (key, fis) in edge_faces {
        let p0 = m.pos[key.0 as usize];
        let p1 = m.pos[key.1 as usize];
        let dir = (p1 - p0).normalize_or_zero();
        let mid_z = 0.5 * (p0.z + p1.z);
        let has_top = fis.iter().any(|&fi| fnorms[fi].z > 0.7);
        let has_bottom = fis.iter().any(|&fi| fnorms[fi].z < -0.7);
        let has_side = fis.iter().any(|&fi| fnorms[fi].z.abs() <= 0.7);

        let keep = match sel {
            Selector::All => true,
            Selector::Top => has_top,
            Selector::Bottom => has_bottom,
            Selector::Sides => has_side,
            Selector::Vertical => dir.z.abs() > 0.8,
            Selector::TopRim => (has_top && has_side) || (has_top && mid_z >= mx.z - eps_z && fis.len() == 1),
            Selector::BottomRim => (has_bottom && has_side) || (has_bottom && mid_z <= mn.z + eps_z && fis.len() == 1),
            Selector::OuterRim => {
                let r0 = (p0.x - center_xy.x).hypot(p0.y - center_xy.y);
                let r1 = (p1.x - center_xy.x).hypot(p1.y - center_xy.y);
                max_r > 1e-6 && r0 >= max_r * 0.92 && r1 >= max_r * 0.92
            }
        };
        if keep {
            out.insert(key);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relational_placement_stacks_and_aligns() {
        let mut sc: Scene = serde_json::from_str(
            r#"{
                "width": 64, "height": 64,
                "objects": [
                    {"name": "floor", "kind": "mesh", "mesh": {"prim": "box", "size": [10, 10, 0.2]}, "loc": [0, 0, -0.1]},
                    {"name": "table", "kind": "mesh", "mesh": {"prim": "box", "size": [2, 1, 0.8]}, "place": {"on": "floor", "align": {"x": "center", "y": "center"}}},
                    {"name": "mug", "kind": "mesh", "mesh": {"prim": "cyl", "r": 0.05, "h": 0.12}, "place": {"on": "table", "align": {"x": "max", "y": "min"}, "offset": [-0.1, 0.1, 0.0]}}
                ]
            }"#,
        )
        .unwrap();
        resolve_placements(&mut sc, Path::new(".")).unwrap();
        // floor top = 0.0 => table center z = 0.4
        assert!((sc.objects[1].loc[2] - 0.4).abs() < 1e-4, "table loc: {:?}", sc.objects[1].loc);
        // table top = 0.8 => mug center z = 0.86, x = 1.0 - 0.05 - 0.1 = 0.85, y = -0.5 + 0.05 + 0.1 = -0.35
        assert!((sc.objects[2].loc[2] - 0.86).abs() < 1e-4, "mug loc: {:?}", sc.objects[2].loc);
        assert!((sc.objects[2].loc[0] - 0.85).abs() < 1e-4, "mug loc: {:?}", sc.objects[2].loc);
        assert!((sc.objects[2].loc[1] - (-0.35)).abs() < 1e-4, "mug loc: {:?}", sc.objects[2].loc);
    }

    #[test]
    fn semantic_selectors_box_edges() {
        let m = Mesh::from_meshdata(&crate::geom::make_box([2.0, 2.0, 2.0]));
        assert_eq!(select_edges(&m, Selector::TopRim).len(), 4);
        assert_eq!(select_edges(&m, Selector::BottomRim).len(), 4);
        assert_eq!(select_edges(&m, Selector::Vertical).len(), 4);
        assert_eq!(select_edges(&m, Selector::All).len(), 12);
    }
}
