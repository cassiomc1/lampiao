//! Modifier stack, applied to the polygon mesh (`mesh.rs`) at load, in list
//! order, as in Blender: `"modifiers": [{"type": "mirror"}, {"type": "array", "count": 3}, …]` on a `mesh` object.
//! Parameters and defaults follow Blender's (angles in radians, like `rot`).

use crate::mesh::{ekey, EdgeData, Face, Mesh};
use glam::{Vec2, Vec3};
use serde::Deserialize;
use std::collections::HashMap;

fn d_true() -> bool { true }
fn d_axis() -> [bool; 3] { [true, false, false] }
fn d_mirror_dist() -> f32 { 0.001 }
fn d_count() -> u32 { 2 }
fn d_rel() -> [f32; 3] { [1.0, 0.0, 0.0] }
fn d_array_dist() -> f32 { 0.01 }
fn d_thick() -> f32 { 0.01 }
fn d_offset() -> f32 { -1.0 }
fn d_weld() -> f32 { 0.001 }
fn d_min_vertices() -> u32 { 4 }
fn d_angle() -> f32 { 30f32.to_radians() }
fn d_levels() -> u32 { 1 }
fn d_one() -> f32 { 1.0 }
fn d_mid() -> f32 { 0.5 }
fn d_bevel_w() -> f32 { 0.1 }
fn d_tau() -> f32 { std::f32::consts::TAU }
fn d_steps() -> u32 { 16 }
fn d_axis_z() -> String { "z".into() }
fn d_axis_x() -> String { "x".into() }
fn d_voxel() -> f32 { 0.1 }
fn d_skin_r() -> f32 { 0.05 }
fn d_tube_sides() -> usize { 12 }
fn d_tube_blend() -> f32 { 0.02 }
fn d_tube_voxel() -> f32 { 0.02 }
fn d_bool_op() -> String { "difference".into() }
fn d_ones3() -> [f32; 3] { [1.0, 1.0, 1.0] }
fn d_lat_res() -> [u32; 3] { [2, 2, 2] }
fn d_uv_angle() -> f32 { 66f32.to_radians() }
fn d_uv_margin() -> f32 { 0.02 }
fn d_sim_steps() -> u32 { 30 }
fn d_sim_dt() -> f32 { 1.0 / 24.0 }
fn d_sim_stiff() -> f32 { 0.85 }
fn d_sim_res() -> u32 { 16 }
fn d_smoke_buoy() -> f32 { 2.5 }
fn d_smoke_thr() -> f32 { 0.2 }
fn d_liq_count() -> u32 { 80 }
fn d_cloth_thick() -> f32 { 0.015 }
fn d_stitch_stiff() -> f32 { 0.8 }

/// Direction of `displace` (Blender's `direction`).
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum DispDir {
    #[default]
    Normal,
    X,
    Y,
    Z,
}

/// Per-vertex height from a material's `height` output (name, inputs) → heights. Provided by whoever has the GPU.
pub type HeightFn<'a> = &'a dyn Fn(&str, &[crate::heighteval::HIn]) -> anyhow::Result<Vec<f32>>;
fn d_quality() -> u32 { 3 }

/// Boundary in subdivision (Blender's `boundary_smooth`).
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum BoundarySmooth {
    #[default]
    All,
    PreserveCorners,
}

/// UV in subdivision (Blender's `uv_smooth`): smooth inside islands and linear at borders, or all linear.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum UvSmooth {
    #[default]
    PreserveBoundaries,
    None,
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Modifier {
    /// mirrors on the local axis(es), in X, Y, Z order; `merge` welds what lies within `merge_dist` of the plane
    Mirror {
        #[serde(default = "d_axis")]
        axis: [bool; 3],
        #[serde(default = "d_true")]
        merge: bool,
        #[serde(default = "d_mirror_dist")]
        merge_dist: f32,
    },
    /// `count` copies; offset = `relative` × box size + `constant` (m); `merge` welds vertices within
    /// `merge_dist` (over the whole result, not only between neighbouring copies like Blender)
    Array {
        #[serde(default = "d_count")]
        count: u32,
        #[serde(default = "d_rel")]
        relative: [f32; 3],
        #[serde(default)]
        constant: [f32; 3],
        #[serde(default)]
        merge: bool,
        #[serde(default = "d_array_dist")]
        merge_dist: f32,
    },
    /// shell with thickness: `offset` -1 = inwards (Blender's default), 1 = outwards, 0 = centered; `even` keeps the
    /// thickness at corners; `rim` closes open borders
    Solidify {
        #[serde(default = "d_thick")]
        thickness: f32,
        #[serde(default = "d_offset")]
        offset: f32,
        #[serde(default)]
        even: bool,
        #[serde(default = "d_true")]
        rim: bool,
    },
    /// merges vertices within `distance` (Merge by Distance)
    Weld {
        #[serde(default = "d_weld")]
        distance: f32,
    },
    /// faces with `min_vertices` or more sides become triangles
    Triangulate {
        #[serde(default = "d_min_vertices")]
        min_vertices: u32,
    },
    /// all smooth, sharp at edges whose angle between faces exceeds `angle` (radians; default 30°)
    SmoothByAngle {
        #[serde(default = "d_angle")]
        angle: f32,
    },
    /// moves each vertex by (`height` of the `material` graph − `midlevel`) × `strength`, along `direction`; the graph
    /// sees object coordinates (generated, object/position, uv, vertex normal), time 0; `adaptive_levels` > 0
    /// subdivides automatically before displacing (true displacement)
    Displace {
        material: String,
        #[serde(default = "d_one")]
        strength: f32,
        #[serde(default = "d_mid")]
        midlevel: f32,
        #[serde(default)]
        direction: DispDir,
        #[serde(default)]
        adaptive_levels: u32,
    },
    /// crease (0..1, like Blender's edge `crease`) on edges whose angle between faces exceeds `angle`
    /// (radians; default 30°); a Lampião extension to mark creases before `subdivision`
    Crease {
        #[serde(default = "d_one")]
        weight: f32,
        #[serde(default = "d_angle")]
        angle: f32,
        #[serde(default)]
        selector: Option<String>,
    },
    /// Catmull-Clark (`simple`: only splits, no smoothing); `limit` moves vertices to the limit surface; edge creases
    /// (`crease`) apply with `use_creases`
    Subdivision {
        #[serde(default = "d_levels")]
        levels: u32,
        #[serde(default)]
        simple: bool,
        #[serde(default = "d_true")]
        limit: bool,
        #[serde(default = "d_true")]
        use_creases: bool,
        #[serde(default)]
        boundary_smooth: BoundarySmooth,
        #[serde(default)]
        uv_smooth: UvSmooth,
        /// isolation level of the limit evaluation (semi-sharp creases and boundary corners), as in Blender
        #[serde(default = "d_quality")]
        quality: u32,
    },
    /// bevels edges by dihedral angle or bevel weight (`segments`, `profile`, `clamp_overlap`)
    Bevel {
        #[serde(default = "d_bevel_w")]
        width: f32,
        #[serde(default = "d_levels")]
        segments: u32,
        #[serde(default = "d_mid")]
        profile: f32,
        #[serde(default = "d_angle")]
        angle: f32,
        #[serde(default = "d_true")]
        clamp_overlap: bool,
        #[serde(default)]
        smooth: Option<bool>,
        #[serde(default)]
        selector: Option<String>,
    },
    /// reduces triangles by QEM (Garland-Heckbert) down to `ratio` (0.01..1) of the original faces
    Decimate {
        #[serde(default = "d_mid")]
        ratio: f32,
    },
    /// CSG boolean (`union` | `difference` | `intersect`) against a primitive placed in local space
    Boolean {
        #[serde(default = "d_bool_op")]
        op: String,
        mesh: crate::scene::Prim,
        #[serde(default)]
        loc: [f32; 3],
        #[serde(default)]
        rot: [f32; 3],
        #[serde(default = "d_ones3")]
        scale: [f32; 3],
    },
    /// revolution / helix around `axis` ("x" | "y" | "z")
    Screw {
        #[serde(default = "d_tau")]
        angle: f32,
        #[serde(default = "d_steps")]
        steps: u32,
        #[serde(default)]
        screw_offset: f32,
        #[serde(default = "d_axis_z")]
        axis: String,
    },
    /// voxel remesh (Surface Nets over an SDF) with voxel size `voxel_size`
    Remesh {
        #[serde(default = "d_voxel")]
        voxel_size: f32,
        #[serde(default = "d_true")]
        smooth: bool,
        /// about this many faces instead of `voxel_size` (the voxel size then comes from the surface area)
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_faces: Option<u32>,
    },
    /// projects vertices onto the surface of a target primitive (`offset` along the normal)
    Shrinkwrap {
        mesh: crate::scene::Prim,
        #[serde(default)]
        loc: [f32; 3],
        #[serde(default)]
        rot: [f32; 3],
        #[serde(default = "d_ones3")]
        scale: [f32; 3],
        #[serde(default)]
        offset: f32,
    },
    /// trilinear FFD deformation (grid `res` with offsets `offsets`)
    Lattice {
        #[serde(default = "d_lat_res")]
        res: [u32; 3],
        offsets: Vec<[f32; 3]>,
    },
    /// deforms the mesh along a Bézier/polyline curve
    Curve {
        points: Vec<crate::pathcurve::CurvePtIn>,
        #[serde(default)]
        cyclic: bool,
        #[serde(default = "d_axis_x")]
        axis: String,
    },
    /// wraps the mesh edges in square tubes of radius `radius`
    Skin {
        #[serde(default = "d_skin_r")]
        radius: f32,
    },
    /// fused, watertight branching tubes from the mesh's edges (or an inline `points` + `edges` graph)
    TubeGraph {
        #[serde(default = "d_skin_r")]
        radius: f32,
        /// per-vertex radius (index = vertex); missing entries use `radius`
        #[serde(default)]
        radii: Vec<f32>,
        /// junction smoothing (smooth-min width, m)
        #[serde(default = "d_tube_blend")]
        blend: f32,
        #[serde(default = "d_tube_voxel")]
        voxel_size: f32,
        #[serde(default = "d_true")]
        smooth: bool,
        /// inline graph replacing the input mesh
        #[serde(default)]
        points: Vec<[f32; 3]>,
        #[serde(default)]
        edges: Vec<[u32; 2]>,
        /// "sdf" (fused smooth union, Surface Nets; default) or "rings" (flow-aligned quad rings, hull junctions)
        #[serde(default)]
        method: Option<String>,
        /// ring vertices for "rings" (even, ≥ 4)
        #[serde(default = "d_tube_sides")]
        sides: usize,
    },
    /// unwraps UVs automatically (Smart UV Project by dihedral angle + seams + packing into [0,1]²)
    UvUnwrap {
        #[serde(default = "d_uv_angle")]
        angle: f32,
        #[serde(default = "d_uv_margin")]
        margin: f32,
        /// chart flattening: "planar" (projection, default) or "lscm" (angle-preserving)
        #[serde(default)]
        method: Option<String>,
    },
    /// Geometry Nodes graph evaluated on the CPU
    Nodes {
        nodes: std::collections::BTreeMap<String, serde_json::Value>,
        out: String,
    },
    /// XPBD cloth simulation (+ bending, spatial-hash self-collision, C¹ friction and stitches)
    Cloth {
        #[serde(default = "d_sim_steps")]
        steps: u32,
        #[serde(default = "d_sim_dt")]
        dt: f32,
        #[serde(default = "d_one")]
        gravity: f32,
        #[serde(default)]
        wind: [f32; 3],
        #[serde(default = "d_sim_stiff")]
        stiffness: f32,
        #[serde(default)]
        bending: f32,
        #[serde(default)]
        self_collision: bool,
        #[serde(default = "d_cloth_thick")]
        thickness: f32,
        #[serde(default)]
        friction: f32,
        #[serde(default)]
        stitches: Vec<[u32; 2]>,
        #[serde(default = "d_stitch_stiff")]
        stitch_stiffness: f32,
        #[serde(default)]
        pin_y_above: Option<f32>,
        #[serde(default)]
        pin_z_above: Option<f32>,
        #[serde(default)]
        floor_z: Option<f32>,
        #[serde(default)]
        collider_sphere: Option<[f32; 4]>,
    },
    /// XPBD soft body simulation (+ polar rotational shape matching, volume preservation and C¹ friction)
    SoftBody {
        #[serde(default = "d_sim_steps")]
        steps: u32,
        #[serde(default = "d_sim_dt")]
        dt: f32,
        #[serde(default = "d_one")]
        gravity: f32,
        #[serde(default = "d_mid")]
        stiffness: f32,
        #[serde(default)]
        floor_z: f32,
        #[serde(default)]
        polar: bool,
        #[serde(default)]
        volume_preserve: f32,
        #[serde(default)]
        friction: f32,
    },
    /// 3D Eulerian smoke/fire simulation -> isosurface (optionally triggered by physics Impact/Break events)
    Smoke {
        #[serde(default = "d_ones3")]
        size: [f32; 3],
        #[serde(default = "d_sim_res")]
        res: u32,
        #[serde(default = "d_sim_steps")]
        steps: u32,
        #[serde(default = "d_smoke_buoy")]
        buoyancy: f32,
        #[serde(default = "d_smoke_thr")]
        threshold: f32,
        #[serde(default)]
        on_impact: bool,
        #[serde(default)]
        on_break: bool,
        #[serde(default)]
        source_object: Option<String>,
        #[serde(default)]
        min_impulse: f32,
    },
    /// SPH liquid simulation -> Surface Nets surface
    Liquid {
        #[serde(default = "d_ones3")]
        size: [f32; 3],
        #[serde(default = "d_liq_count")]
        count: u32,
        #[serde(default = "d_sim_steps")]
        steps: u32,
        #[serde(default = "d_sim_res")]
        res: u32,
    },
}

/// Automatic weld distance before the stack: closes the seams and poles of the primitives (which differ in the last
/// f32 bit), leaving the mesh closed like Blender's primitives.
pub const PRE_WELD: f32 = 1e-5;

/// Applies the stack in order (after welding the mesh at `PRE_WELD`).
#[allow(dead_code)]
/// Modifiers with the file paths of their target primitives (`shrinkwrap`/`boolean` on an imported mesh)
/// resolved against the scene folder.
pub fn resolve_paths(mods: &[Modifier], resolve: &dyn Fn(&str) -> String) -> Vec<Modifier> {
    use crate::scene::Prim;
    let fix = |p: &Prim| -> Prim {
        let mut p = p.clone();
        match &mut p {
            Prim::Raw { path } | Prim::Obj { path, .. } | Prim::Ply { path, .. } | Prim::Stl { path, .. } | Prim::Usda { path, .. } | Prim::Fbx { path, .. } | Prim::Glb { path } | Prim::Geofunc { path, .. } => {
                *path = resolve(path)
            }
            _ => {}
        }
        p
    };
    mods.iter()
        .map(|m| match m {
            Modifier::Shrinkwrap { mesh, loc, rot, scale, offset } => {
                Modifier::Shrinkwrap { mesh: fix(mesh), loc: *loc, rot: *rot, scale: *scale, offset: *offset }
            }
            Modifier::Boolean { op, mesh, loc, rot, scale } => {
                Modifier::Boolean { op: op.clone(), mesh: fix(mesh), loc: *loc, rot: *rot, scale: *scale }
            }
            other => other.clone(),
        })
        .collect()
}

pub fn apply(m: &mut Mesh, mods: &[Modifier]) -> anyhow::Result<()> {
    apply_with(m, mods, None)
}

/// Like `apply`, with the `displace` height evaluator.
pub fn apply_with(m: &mut Mesh, mods: &[Modifier], height: Option<HeightFn>) -> anyhow::Result<()> {
    apply_with_events(m, mods, height, &[], glam::Mat4::IDENTITY)
}

/// Like `apply_with`, also forwarding rigid-body physics events (for event-triggered smoke emitters).
pub fn apply_with_events(
    m: &mut Mesh,
    mods: &[Modifier],
    height: Option<HeightFn>,
    events: &[crate::physics::PhysicsEvent],
    obj_world_inv: glam::Mat4,
) -> anyhow::Result<()> {
    if !mods.is_empty() {
        merge_by_distance(m, PRE_WELD, None);
    }
    for (i, md) in mods.iter().enumerate() {
        let r = match md {
            Modifier::Mirror { axis, merge, merge_dist } => {
                for k in 0..3 {
                    if axis[k] {
                        mirror(m, k, if *merge { Some(*merge_dist) } else { None });
                    }
                }
                Ok(())
            }
            Modifier::Array { count, relative, constant, merge, merge_dist } => {
                array(m, *count, Vec3::from(*relative), Vec3::from(*constant), if *merge { Some(*merge_dist) } else { None })
            }
            Modifier::Solidify { thickness, offset, even, rim } => {
                solidify(m, *thickness, *offset, *even, *rim);
                Ok(())
            }
            Modifier::Weld { distance } => {
                merge_by_distance(m, *distance, None);
                Ok(())
            }
            Modifier::Triangulate { min_vertices } => {
                triangulate(m, *min_vertices);
                Ok(())
            }
            Modifier::SmoothByAngle { angle } => {
                smooth_by_angle(m, *angle);
                Ok(())
            }
            Modifier::Displace { material, strength, midlevel, direction, adaptive_levels } => match height {
                Some(h) => {
                    if *adaptive_levels > 0 {
                        crate::subdiv::subdivide(
                            m,
                            crate::subdiv::Opts {
                                levels: (*adaptive_levels).min(5),
                                simple: false,
                                limit: true,
                                creases: true,
                                keep_corners: false,
                                uv_smooth: true,
                                quality: 3,
                            },
                        )?;
                    }
                    displace(m, |inp| h(material, inp), *strength, *midlevel, *direction)
                }
                None => Err(anyhow::anyhow!("displace without a height evaluator")),
            },
            Modifier::Crease { weight, angle, selector } => {
                crease_by_angle_sel(m, *weight, *angle, selector.as_deref())?;
                Ok(())
            }
            Modifier::Subdivision { levels, simple, limit, use_creases, boundary_smooth, uv_smooth, quality } => crate::subdiv::subdivide(
                m,
                crate::subdiv::Opts {
                    levels: *levels,
                    simple: *simple,
                    limit: *limit,
                    creases: *use_creases,
                    keep_corners: *boundary_smooth == BoundarySmooth::PreserveCorners,
                    uv_smooth: *uv_smooth == UvSmooth::PreserveBoundaries,
                    quality: *quality,
                },
            ),
            Modifier::Bevel { width, segments, profile, angle, clamp_overlap, smooth, selector } => {
                *m = crate::bevel::bevel(
                    m,
                    &crate::bevel::BevelOpts {
                        width: *width,
                        segments: *segments,
                        profile: *profile,
                        angle: *angle,
                        clamp_overlap: *clamp_overlap,
                        smooth: *smooth,
                        selector: selector.clone(),
                    },
                );
                Ok(())
            }
            Modifier::Decimate { ratio } => {
                *m = crate::mesh_ops::decimate(m, *ratio);
                Ok(())
            }
            Modifier::Boolean { op, mesh, loc, rot, scale } => {
                let b = prim_to_local_mesh(mesh, *loc, *rot, *scale)?;
                *m = crate::mesh_ops::boolean(m, &b, op);
                Ok(())
            }
            Modifier::Screw { angle, steps, screw_offset, axis } => {
                *m = crate::mesh_ops::screw(m, *angle, *steps, *screw_offset, axis);
                Ok(())
            }
            Modifier::Remesh { voxel_size, smooth, target_faces } => {
                *m = match target_faces {
                    Some(n) => crate::mesh_ops::remesh_target(m, *n, *smooth).0,
                    None => crate::mesh_ops::remesh_voxel(m, *voxel_size, *smooth),
                };
                Ok(())
            }
            Modifier::Shrinkwrap { mesh, loc, rot, scale, offset } => {
                let target = prim_to_local_mesh(mesh, *loc, *rot, *scale)?;
                *m = crate::mesh_ops::shrinkwrap(m, &target, *offset);
                Ok(())
            }
            Modifier::Lattice { res, offsets } => {
                *m = crate::mesh_ops::lattice(m, *res, offsets);
                Ok(())
            }
            Modifier::Curve { points, cyclic, axis } => {
                let c = crate::pathcurve::PathCurve::from_input(points, *cyclic, 32)?;
                *m = crate::mesh_ops::curve_deform(m, &c, axis);
                Ok(())
            }
            Modifier::Skin { radius } => {
                *m = crate::mesh_ops::skin(m, *radius);
                Ok(())
            }
            Modifier::TubeGraph { radius, radii, blend, voxel_size, smooth, points, edges, method, sides } => {
                let src = if points.is_empty() {
                    None
                } else {
                    let mut g = Mesh::default();
                    g.pos = points.iter().map(|p| glam::Vec3::from(*p)).collect();
                    g.gen = g.pos.clone();
                    for e in edges {
                        anyhow::ensure!((e[0] as usize) < g.pos.len() && (e[1] as usize) < g.pos.len(), "tube_graph: edge {:?} out of range", e);
                        let start = g.corner_vert.len() as u32;
                        for v in e {
                            g.corner_vert.push(*v);
                            g.corner_uv.push(glam::Vec2::ZERO);
                            g.corner_nrm.push(glam::Vec3::Z);
                        }
                        g.faces.push(crate::mesh::Face { start, len: 2, mat: 0, smooth: false });
                    }
                    Some(g)
                };
                let g = src.as_ref().unwrap_or(m);
                *m = match method.as_deref() {
                    None | Some("sdf") => crate::mesh_ops::tube_graph(g, *radius, radii, *blend, *voxel_size, *smooth),
                    Some("rings") => {
                        let (t, warns) = crate::tube::tube_rings(g, *radius, radii, *sides, *smooth);
                        for w in warns {
                            eprintln!("{}", serde_json::json!({"ev": "warn", "msg": w}));
                        }
                        t
                    }
                    Some(o) => anyhow::bail!("tube_graph: method \"{o}\" unknown (sdf|rings)"),
                };
                Ok(())
            }
            Modifier::UvUnwrap { angle, margin, method } => {
                let lscm = match method.as_deref() {
                    None | Some("planar") => false,
                    Some("lscm") => true,
                    Some(o) => anyhow::bail!("uv_unwrap: method \"{o}\" unknown (planar|lscm)"),
                };
                crate::uv_bake::uv_unwrap_opts(m, *angle, *margin, lscm);
                Ok(())
            }
            Modifier::Nodes { nodes, out } => {
                *m = crate::geonodes::eval_graph(m, nodes, out)?;
                Ok(())
            }
            Modifier::Cloth {
                steps, dt, gravity, wind, stiffness, bending, self_collision, thickness, friction,
                stitches, stitch_stiffness, pin_y_above, pin_z_above, floor_z, collider_sphere,
            } => {
                *m = crate::sim::simulate_cloth_opts(
                    m,
                    &crate::sim::ClothOpts {
                        steps: *steps,
                        dt: *dt,
                        gravity: *gravity,
                        wind: Vec3::from(*wind),
                        stiffness: *stiffness,
                        bending: *bending,
                        self_collision: *self_collision,
                        thickness: *thickness,
                        friction: *friction,
                        stitches: stitches.clone(),
                        stitch_stiffness: *stitch_stiffness,
                        pin_y_above: *pin_y_above,
                        pin_z_above: *pin_z_above,
                        floor_z: *floor_z,
                        collider_sphere: *collider_sphere,
                    },
                );
                Ok(())
            }
            Modifier::SoftBody { steps, dt, gravity, stiffness, floor_z, polar, volume_preserve, friction } => {
                *m = crate::sim::simulate_soft_body_opts(m, *steps, *dt, *gravity, *stiffness, *floor_z, *polar, *volume_preserve, *friction);
                Ok(())
            }
            Modifier::Smoke { size, res, steps, buoyancy, threshold, on_impact, on_break, source_object, min_impulse } => {
                if *on_impact || *on_break {
                    let matched: Vec<&crate::physics::PhysicsEvent> = events
                        .iter()
                        .filter(|ev| crate::particles::event_matches_filter(ev, *on_impact, *on_break, source_object.as_deref(), *min_impulse))
                        .collect();
                    let min_f = matched.iter().map(|e| e.frame).min().unwrap_or(0);
                    let injections: Vec<crate::sim::SmokeInjection> = matched
                        .iter()
                        .map(|ev| crate::sim::SmokeInjection {
                            pos_local: obj_world_inv.transform_point3(Vec3::from(ev.pos)),
                            step: ((ev.frame - min_f).max(0) as u32).min((*steps).saturating_sub(3)),
                            radius: 2.0,
                            strength: (1.0 + (ev.impulse * 0.08).min(1.5)).clamp(0.5, 2.5),
                        })
                        .collect();
                    *m = crate::sim::simulate_smoke_with_events(*size, *res, *steps, *buoyancy, *threshold, &injections).mesh;
                } else {
                    *m = crate::sim::simulate_smoke_mesh(*size, *res, *steps, *buoyancy, *threshold);
                }
                Ok(())
            }
            Modifier::Liquid { size, count, steps, res } => {
                *m = crate::sim::simulate_liquid_mesh(*size, *count, *steps, *res);
                Ok(())
            }
        };
        r.and_then(|_| m.validate().map_err(|e| anyhow::anyhow!(e))).map_err(|e| anyhow::anyhow!("modifier {i} ({md:?}): {e}"))?;
    }
    Ok(())
}

fn prim_to_local_mesh(prim: &crate::scene::Prim, loc: [f32; 3], rot: [f32; 3], scale: [f32; 3]) -> anyhow::Result<Mesh> {
    use crate::scene::Prim;
    let md = match prim {
        Prim::Box { size } => crate::geom::make_box(*size),
        Prim::Plane { size } => crate::geom::make_plane(*size),
        Prim::Cyl { r, r2, h, v } => crate::geom::make_cyl(*r, r2.unwrap_or(*r), *h, *v),
        Prim::Sphere { r, segs } => crate::geom::make_sphere(*r, *segs),
        Prim::Rock { radius, seed, detail, fractures } => crate::geom::make_rock(*radius, *seed, *detail, *fractures),
        Prim::Limb { points, k, res, smooth } => crate::mesh_ops::make_limb_mesh(points, *k, *res, *smooth).to_meshdata(),
        Prim::SdfBlend { items, k, res, max_tris, smooth } => crate::mesh_ops::make_sdf_blend_mesh(items, *k, *res, *max_tris, *smooth).to_meshdata(),
        Prim::Inline { mesh: m, .. } => m.to_meshdata(),
        Prim::QuadSphere { r, segs } => crate::geom::make_quad_sphere(*r, *segs),
        Prim::Patch { curves, u, v } => crate::patch::make_patch(curves, *u, *v)?,
        Prim::Raw { path } => crate::geom::load_raw(path)?,
        // an imported reference mesh (scan, sculpt): patch retopology shrinkwraps onto it
        p => match p.file() {
            Some((path, fmt, up)) => {
                let mut im = crate::import::load(path, fmt, up)?.mesh;
                let xf = glam::Mat4::from_scale_rotation_translation(
                    Vec3::from(scale),
                    glam::Quat::from_euler(glam::EulerRot::ZYX, rot[2], rot[1], rot[0]),
                    Vec3::from(loc),
                );
                im.pos.iter_mut().for_each(|q| *q = xf.transform_point3(*q));
                return Ok(im);
            }
            None => anyhow::bail!("boolean/shrinkwrap: target must be a primitive or a mesh file"),
        },
    };
    let xf = glam::Mat4::from_scale_rotation_translation(
        Vec3::from(scale),
        glam::Quat::from_euler(glam::EulerRot::ZYX, rot[2], rot[1], rot[0]),
        Vec3::from(loc),
    );
    Ok(Mesh::from_meshdata(&md.transformed(&xf)))
}

/// Merges vertices within `dist` (hash grid; the first of each group stays). `mask`: only these may merge.
/// Faces lose consecutive repeated corners and disappear if left with fewer than 3.
pub fn merge_by_distance(m: &mut Mesh, dist: f32, mask: Option<&[bool]>) {
    let n = m.pos.len();
    let cell = dist.max(1e-9);
    let key = |p: Vec3| ((p.x / cell).floor() as i64, (p.y / cell).floor() as i64, (p.z / cell).floor() as i64);
    let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
    let mut rep: Vec<u32> = (0..n as u32).collect();
    for v in 0..n {
        if mask.is_some_and(|mk| !mk[v]) {
            continue;
        }
        let p = m.pos[v];
        let (x, y, z) = key(p);
        let mut found = None;
        'busca: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(l) = grid.get(&(x + dx, y + dy, z + dz)) {
                        for &r in l {
                            if m.pos[r as usize].distance(p) <= dist {
                                found = Some(r);
                                break 'busca;
                            }
                        }
                    }
                }
            }
        }
        match found {
            Some(r) => rep[v] = r,
            None => grid.entry((x, y, z)).or_default().push(v as u32),
        }
    }
    // compact
    let mut newi = vec![u32::MAX; n];
    let mut pos = Vec::new();
    let mut gen = Vec::new();
    for v in 0..n {
        if rep[v] == v as u32 {
            newi[v] = pos.len() as u32;
            pos.push(m.pos[v]);
            gen.push(m.gen[v]);
        }
    }
    let map = |v: u32| newi[rep[v as usize] as usize];
    for g in &mut m.groups {
        let mut w = vec![0.0; pos.len()];
        for v in 0..n {
            let t = map(v as u32) as usize;
            w[t] = f32::max(w[t], g.w[v]);
        }
        g.w = w;
    }
    let mut edges: HashMap<(u32, u32), EdgeData> = HashMap::new();
    for (&(a, b), d) in &m.edges {
        let (a, b) = (map(a), map(b));
        if a == b {
            continue;
        }
        let e = edges.entry(ekey(a, b)).or_default();
        e.crease = e.crease.max(d.crease);
        e.bevel = e.bevel.max(d.bevel);
        e.sharp |= d.sharp;
        e.seam |= d.seam;
    }
    let old = std::mem::take(m);
    *m = Mesh { pos, gen, edges, groups: old.groups.clone(), ..Default::default() };
    let mut seen: std::collections::HashSet<Vec<u32>> = std::collections::HashSet::new();
    for f in 0..old.faces.len() {
        let r = old.face_corners(f);
        let mut cs: Vec<usize> = Vec::new();
        for c in r {
            let v = map(old.corner_vert[c]);
            if cs.last().is_some_and(|&l| map(old.corner_vert[l]) == v) {
                continue;
            }
            cs.push(c);
        }
        while cs.len() > 1 && map(old.corner_vert[cs[0]]) == map(old.corner_vert[*cs.last().unwrap()]) {
            cs.pop();
        }
        if cs.len() < 3 {
            continue;
        }
        // a face left with the same vertices as another (the inner walls of a welded array): the first one stays
        let mut set: Vec<u32> = cs.iter().map(|&c| map(old.corner_vert[c])).collect();
        set.sort_unstable();
        if !seen.insert(set) {
            continue;
        }
        let fc = old.faces[f];
        let verts: Vec<u32> = cs.iter().map(|&c| map(old.corner_vert[c])).collect();
        let uv: Vec<Vec2> = cs.iter().map(|&c| old.corner_uv[c]).collect();
        let nrm: Vec<Vec3> = cs.iter().map(|&c| old.corner_nrm[c]).collect();
        m.add_face(&verts, &uv, &nrm, fc.mat, fc.smooth);
    }
}

/// Copies `src` into `m` with vertices transformed by `fp`, normals by `fnrm` and, if `flip`, faces
/// with reversed corner order (keeping the first). Returns the index offset of the new vertices.
fn append_copy(m: &mut Mesh, src: &Mesh, fp: impl Fn(Vec3) -> Vec3, fnrm: impl Fn(Vec3) -> Vec3, flip: bool) -> u32 {
    let base = m.pos.len() as u32;
    m.pos.extend(src.pos.iter().map(|&p| fp(p)));
    m.gen.extend_from_slice(&src.gen);
    for g in &mut m.groups {
        if let Some(sg) = src.groups.iter().find(|s| s.name == g.name) {
            g.w.extend_from_slice(&sg.w);
        } else {
            g.w.extend(std::iter::repeat_n(0.0, src.pos.len()));
        }
    }
    for (&(a, b), d) in &src.edges {
        m.edges.insert(ekey(a + base, b + base), *d);
    }
    for f in 0..src.faces.len() {
        let r = src.face_corners(f);
        let mut cs: Vec<usize> = r.collect();
        if flip {
            cs[1..].reverse();
        }
        let fc: Face = src.faces[f];
        let verts: Vec<u32> = cs.iter().map(|&c| src.corner_vert[c] + base).collect();
        let uv: Vec<Vec2> = cs.iter().map(|&c| src.corner_uv[c]).collect();
        let nrm: Vec<Vec3> = cs.iter().map(|&c| fnrm(src.corner_nrm[c])).collect();
        m.add_face(&verts, &uv, &nrm, fc.mat, fc.smooth);
    }
    base
}

pub fn mirror(m: &mut Mesh, axis: usize, merge: Option<f32>) {
    let src = m.clone();
    let mut s = Vec3::ONE;
    s[axis] = -1.0;
    append_copy(m, &src, |p| p * s, |n| n * s, true);
    if let Some(d) = merge {
        let mask: Vec<bool> = m.pos.iter().map(|p| p[axis].abs() <= d).collect();
        merge_by_distance(m, d, Some(&mask));
    }
}

pub fn array(m: &mut Mesh, count: u32, relative: Vec3, constant: Vec3, merge: Option<f32>) -> anyhow::Result<()> {
    anyhow::ensure!((1..=10_000).contains(&count), "count {count} (use 1..10000)");
    let (lo, hi) = bounds(m);
    let step = relative * (hi - lo) + constant;
    let src = m.clone();
    for i in 1..count {
        let o = step * i as f32;
        append_copy(m, &src, |p| p + o, |n| n, false);
    }
    if let Some(d) = merge {
        merge_by_distance(m, d, None);
    }
    Ok(())
}

fn bounds(m: &Mesh) -> (Vec3, Vec3) {
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for &p in &m.pos {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    if lo.x > hi.x { (Vec3::ZERO, Vec3::ZERO) } else { (lo, hi) }
}

/// Normal of each vertex: mean of the surrounding faces weighted by the corner angle; and the even-thickness factor
/// (1 / mean cosine between the vertex normal and the face normals, clamped to 1..3).
fn vertex_normals(m: &Mesh) -> (Vec<Vec3>, Vec<f32>) {
    let mut acc = vec![Vec3::ZERO; m.pos.len()];
    let fnrm: Vec<Vec3> = (0..m.faces.len()).map(|f| m.face_normal(f)).collect();
    for f in 0..m.faces.len() {
        if m.is_degenerate(f) {
            continue;
        }
        let r = m.face_corners(f);
        let len = r.len();
        for (i, c) in r.clone().enumerate() {
            let p = m.pos[m.corner_vert[c] as usize];
            let a = m.pos[m.corner_vert[r.start + (i + len - 1) % len] as usize] - p;
            let b = m.pos[m.corner_vert[r.start + (i + 1) % len] as usize] - p;
            let ang = a.normalize_or_zero().dot(b.normalize_or_zero()).clamp(-1.0, 1.0).acos();
            acc[m.corner_vert[c] as usize] += fnrm[f] * ang;
        }
    }
    let vn: Vec<Vec3> = acc.iter().map(|a| a.normalize_or_zero()).collect();
    let mut cs = vec![(0f32, 0u32); m.pos.len()];
    for f in 0..m.faces.len() {
        for c in m.face_corners(f) {
            let v = m.corner_vert[c] as usize;
            cs[v].0 += vn[v].dot(fnrm[f]).max(0.0);
            cs[v].1 += 1;
        }
    }
    let k = cs.iter().map(|&(s, n)| if n == 0 || s <= 0.0 { 1.0 } else { (n as f32 / s).clamp(1.0, 3.0) }).collect();
    (vn, k)
}

pub fn solidify(m: &mut Mesh, thickness: f32, offset: f32, even: bool, rim: bool) {
    let (vn, k) = vertex_normals(m);
    let topo = m.topo();
    let src = m.clone();
    let n = src.pos.len() as u32;
    let sh = |v: usize, s: f32| src.pos[v] + vn[v] * thickness * s * if even { k[v] } else { 1.0 };
    // outer shell: the same vertices, moved by (offset + 1) / 2; inner shell: (offset - 1) / 2, flipped
    *m = Mesh { groups: src.groups.iter().map(|g| crate::mesh::VertexGroup { name: g.name.clone(), w: Vec::new() }).collect(), ..Default::default() };
    let outer: Vec<Vec3> = (0..n as usize).map(|v| sh(v, (offset + 1.0) * 0.5)).collect();
    let inner: Vec<Vec3> = (0..n as usize).map(|v| sh(v, (offset - 1.0) * 0.5)).collect();
    append_copy(m, &src, |p| p, |x| x, false);
    m.pos.copy_from_slice(&outer);
    append_copy(m, &src, |p| p, |x| -x, true);
    m.pos[n as usize..].copy_from_slice(&inner);
    if rim {
        for (e, cs) in topo.edge_corners.iter().enumerate() {
            if cs.len() != 1 {
                continue;
            }
            let c = cs[0] as usize;
            let f = topo.corner_face[c] as usize;
            let r = src.face_corners(f);
            let cn = if c + 1 == r.end { r.start } else { c + 1 };
            let (a, b) = (src.corner_vert[c], src.corner_vert[cn]);
            let (ua, ub) = (src.corner_uv[c], src.corner_uv[cn]);
            m.add_face(&[b, a, a + n, b + n], &[ub, ua, ua, ub], &[Vec3::ZERO; 4], src.faces[f].mat, false);
            let _ = e;
        }
    }
    m.recompute_normals(None);
}

pub fn triangulate(m: &mut Mesh, min_vertices: u32) {
    let old = std::mem::take(m);
    *m = Mesh { pos: old.pos.clone(), gen: old.gen.clone(), edges: old.edges.clone(), groups: old.groups.clone(), ..Default::default() };
    for f in 0..old.faces.len() {
        let fc = old.faces[f];
        let tris: Vec<Vec<u32>> = if fc.len >= min_vertices.max(4) {
            old.triangulate_face(f).into_iter().map(|t| t.to_vec()).collect()
        } else {
            vec![old.face_corners(f).map(|c| c as u32).collect()]
        };
        for cs in tris {
            let verts: Vec<u32> = cs.iter().map(|&c| old.corner_vert[c as usize]).collect();
            let uv: Vec<Vec2> = cs.iter().map(|&c| old.corner_uv[c as usize]).collect();
            let nrm: Vec<Vec3> = cs.iter().map(|&c| old.corner_nrm[c as usize]).collect();
            m.add_face(&verts, &uv, &nrm, fc.mat, fc.smooth);
        }
    }
}

pub fn smooth_by_angle(m: &mut Mesh, angle: f32) {
    let topo = m.topo();
    let fnrm: Vec<Vec3> = (0..m.faces.len()).map(|f| m.face_normal(f)).collect();
    for f in &mut m.faces {
        f.smooth = true;
    }
    let cl = angle.cos();
    for (e, cs) in topo.edge_corners.iter().enumerate() {
        if cs.len() != 2 {
            continue;
        }
        let (fa, fb) = (topo.corner_face[cs[0] as usize] as usize, topo.corner_face[cs[1] as usize] as usize);
        if fnrm[fa].dot(fnrm[fb]) < cl {
            m.edges.entry(topo.edges[e]).or_default().sharp = true;
        }
    }
    m.recompute_normals(None);
}

/// One sample per welded vertex (UV of the vertex's first corner, angle-weighted normal): UV seams and
/// flat faces do not open the mesh.
pub fn displace(m: &mut Mesh, h: impl Fn(&[crate::heighteval::HIn]) -> anyhow::Result<Vec<f32>>, strength: f32, midlevel: f32, dir: DispDir) -> anyhow::Result<()> {
    let (vn, _) = vertex_normals(m);
    let mut uv = vec![None; m.pos.len()];
    for (c, &v) in m.corner_vert.iter().enumerate() {
        uv[v as usize].get_or_insert(m.corner_uv[c]);
    }
    let inp: Vec<crate::heighteval::HIn> = (0..m.pos.len())
        .map(|v| crate::heighteval::HIn { gen: m.gen[v], pos: m.pos[v], uv: uv[v].unwrap_or(Vec2::ZERO), n: vn[v] })
        .collect();
    let hs = h(&inp)?;
    anyhow::ensure!(hs.len() == m.pos.len(), "displace: {} heights for {} vertices", hs.len(), m.pos.len());
    for (v, &hv) in hs.iter().enumerate() {
        let d = match dir {
            DispDir::Normal => vn[v],
            DispDir::X => Vec3::X,
            DispDir::Y => Vec3::Y,
            DispDir::Z => Vec3::Z,
        };
        anyhow::ensure!(hv.is_finite(), "displace: invalid height ({hv}) at vertex {v}");
        m.pos[v] += d * ((hv - midlevel) * strength);
    }
    m.recompute_normals(None);
    Ok(())
}

#[allow(dead_code)]
pub fn crease_by_angle(m: &mut Mesh, weight: f32, angle: f32) {
    let _ = crease_by_angle_sel(m, weight, angle, None);
}

pub fn crease_by_angle_sel(m: &mut Mesh, weight: f32, angle: f32, selector: Option<&str>) -> anyhow::Result<()> {
    let sel_edges = match selector {
        Some(s) if !s.trim().is_empty() => Some(crate::place::select_edges(m, crate::place::Selector::parse(s)?)),
        _ => None,
    };
    let topo = m.topo();
    let fnrm: Vec<Vec3> = (0..m.faces.len()).map(|f| m.face_normal(f)).collect();
    let cl = angle.cos();
    for (e, cs) in topo.edge_corners.iter().enumerate() {
        if cs.len() != 2 {
            continue;
        }
        if let Some(ref set) = sel_edges {
            if !set.contains(&topo.edges[e]) {
                continue;
            }
        }
        let (fa, fb) = (topo.corner_face[cs[0] as usize] as usize, topo.corner_face[cs[1] as usize] as usize);
        if fnrm[fa].dot(fnrm[fb]) < cl || sel_edges.is_some() {
            m.edges.entry(topo.edges[e]).or_default().crease = weight.clamp(0.0, 1.0);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom;

    fn closed(m: &Mesh) -> bool {
        let t = m.topo();
        t.boundary_edges() == 0 && t.nonmanifold_edges() == 0
    }

    #[test]
    fn json_with_blender_defaults() {
        let v: Vec<Modifier> = serde_json::from_str(
            r#"[{"type":"mirror"},{"type":"array","count":3},{"type":"solidify"},{"type":"weld"},{"type":"triangulate"},{"type":"smooth_by_angle"}]"#,
        )
        .unwrap();
        assert_eq!(v[0], Modifier::Mirror { axis: [true, false, false], merge: true, merge_dist: 0.001 });
        assert_eq!(v[1], Modifier::Array { count: 3, relative: [1.0, 0.0, 0.0], constant: [0.0; 3], merge: false, merge_dist: 0.01 });
        assert_eq!(v[2], Modifier::Solidify { thickness: 0.01, offset: -1.0, even: false, rim: true });
        assert!(serde_json::from_str::<Vec<Modifier>>(r#"[{"type":"bevell"}]"#).is_err());
        assert!(serde_json::from_str::<Vec<Modifier>>(r#"[{"type":"array","cont":5}]"#).is_err(), "a wrong field does not pass silently");
    }

    #[test]
    fn weld_closes_the_sphere() {
        let mut s = Mesh::from_meshdata(&geom::make_sphere(1.0, 16));
        assert!(!closed(&s));
        merge_by_distance(&mut s, 1e-4, None);
        s.validate().unwrap();
        assert!(closed(&s), "seam and poles welded");
        // 16 segments × 7 inner rings + 2 poles
        assert_eq!(s.pos.len(), 16 * 7 + 2);
        let t = s.topo();
        assert_eq!(s.pos.len() as i64 - t.edges.len() as i64 + s.faces.len() as i64, 2);
    }

    #[test]
    fn mirror_doubles_and_welds_at_the_plane() {
        // half box touching the X = 0 plane (a 1 m box moved +0.5 in X), open at x = 0: removes the -X face
        let mut md = geom::make_box([1.0, 1.0, 1.0]).transformed(&glam::Mat4::from_translation(Vec3::X * 0.5));
        md.i.drain(6..12); // face -X (2nd quad of make_box)
        let mut m = Mesh::from_meshdata(&md);
        assert_eq!(m.topo().boundary_edges(), 4);
        apply(&mut m, &[Modifier::Mirror { axis: [true, false, false], merge: true, merge_dist: 0.001 }]).unwrap();
        assert_eq!(m.pos.len(), 12, "4 plane vertices welded");
        assert_eq!(m.faces.len(), 10);
        assert!(closed(&m));
        let (lo, hi) = bounds(&m);
        assert_eq!((lo.x, hi.x), (-1.0, 1.0));
        // the mirrored half points outwards: face normal at -X
        let f = (0..m.faces.len()).map(|f| m.face_normal(f)).find(|n| n.x < -0.9).expect("face -X");
        assert!(f.x < -0.99);
        // without merge it stays open (two borders on the plane)
        let mut m2 = Mesh::from_meshdata(&md);
        mirror(&mut m2, 0, None);
        assert_eq!(m2.pos.len(), 16);
        assert_eq!(m2.topo().boundary_edges(), 8);
    }

    #[test]
    fn relative_array_and_merge() {
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        apply(&mut m, &[Modifier::Array { count: 3, relative: [1.0, 0.0, 0.0], constant: [0.0, 0.0, 0.5], merge: false, merge_dist: 0.01 }]).unwrap();
        assert_eq!((m.pos.len(), m.faces.len()), (24, 18));
        let (lo, hi) = bounds(&m);
        assert!((hi.x - lo.x - 3.0).abs() < 1e-5 && (hi.z - lo.z - 2.0).abs() < 1e-5);
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        apply(&mut m, &[Modifier::Array { count: 3, relative: [1.0, 0.0, 0.0], constant: [0.0; 3], merge: true, merge_dist: 0.01 }]).unwrap();
        assert_eq!((m.pos.len(), m.faces.len()), (16, 16), "touching copies share 4 vertices; a double inner wall becomes one (Blender)");
        assert!(apply(&mut m, &[Modifier::Array { count: 0, relative: [1.0, 0.0, 0.0], constant: [0.0; 3], merge: false, merge_dist: 0.01 }]).is_err());
    }

    #[test]
    fn solidify_turns_a_plane_into_a_thin_box() {
        let mut m = Mesh::from_meshdata(&geom::make_plane([2.0, 2.0]));
        apply(&mut m, &[Modifier::Solidify { thickness: 0.1, offset: -1.0, even: false, rim: true }]).unwrap();
        assert_eq!((m.pos.len(), m.faces.len()), (8, 6));
        assert!(closed(&m));
        let (lo, hi) = bounds(&m);
        assert!((lo.z + 0.1).abs() < 1e-6 && hi.z.abs() < 1e-6, "inwards (−Z, against the normal) {lo} {hi}");
        // signed volume (divergence): positive = normals pointing out
        let vol: f32 = (0..m.faces.len())
            .flat_map(|f| m.triangulate_face(f))
            .map(|t| {
                let p = t.map(|c| m.pos[m.corner_vert[c as usize] as usize]);
                p[0].dot(p[1].cross(p[2])) / 6.0
            })
            .sum();
        assert!((vol - 0.4).abs() < 1e-4, "{vol}");
        // centered and without rim: two loose shells
        let mut m = Mesh::from_meshdata(&geom::make_plane([2.0, 2.0]));
        solidify(&mut m, 0.1, 0.0, false, false);
        let (lo, hi) = bounds(&m);
        assert!((lo.z + 0.05).abs() < 1e-6 && (hi.z - 0.05).abs() < 1e-6);
        assert_eq!(m.faces.len(), 2);
        // uniform thickness on a box: the corner moves √3 × the thickness
        let mut b = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        solidify(&mut b, 0.1, -1.0, true, true);
        let inner = b.pos[8..].iter().map(|p| p.x.abs()).fold(0f32, f32::max);
        assert!((inner - 0.4).abs() < 1e-4, "0.1 wall on the faces {inner}");
    }

    /// Blender 5 numbers (`blender -b`, modifiers with the same parameters, cylinder with a TRIFAN cap):
    /// vertices, faces and box of the evaluated result.
    #[test]
    fn matches_blender() {
        let mut half = geom::make_box([1.0, 1.0, 1.0]).transformed(&glam::Mat4::from_translation(Vec3::X * 0.5));
        half.i.drain(6..12);
        let solid = |t, o| Modifier::Solidify { thickness: t, offset: o, even: false, rim: true };
        let arr = |c: [f32; 3], merge| Modifier::Array { count: 3, relative: [1.0, 0.0, 0.0], constant: c, merge, merge_dist: 0.01 };
        let cases: Vec<(&str, geom::MeshData, Vec<Modifier>, usize, usize, [f32; 3], [f32; 3])> = vec![
            ("array3_merge", geom::make_box([1.0; 3]), vec![arr([0.0; 3], true)], 16, 16, [-0.5; 3], [2.5, 0.5, 0.5]),
            ("array3_const", geom::make_box([1.0; 3]), vec![arr([0.0, 0.0, 0.5], false)], 24, 18, [-0.5; 3], [2.5, 0.5, 1.5]),
            ("plane_solid", geom::make_plane([2.0, 2.0]), vec![solid(0.1, -1.0)], 8, 6, [-1.0, -1.0, -0.1], [1.0, 1.0, 0.0]),
            ("box_solid_even", geom::make_box([1.0; 3]), vec![Modifier::Solidify { thickness: 0.1, offset: -1.0, even: true, rim: true }], 16, 12, [-0.5; 3], [0.5; 3]),
            ("sphere_solid", geom::make_sphere(1.0, 16), vec![solid(0.05, 1.0)], 228, 256, [-1.05; 3], [1.05; 3]),
            ("cyl_solid", geom::make_cyl(0.5, 0.5, 1.0, 12), vec![solid(0.05, 1.0)], 52, 72, [-0.5379, -0.5379, -0.55], [0.5379, 0.5379, 0.55]),
            ("halfbox_mirror", half, vec![Modifier::Mirror { axis: [true, false, false], merge: true, merge_dist: 0.001 }], 12, 10, [-1.0, -0.5, -0.5], [1.0, 0.5, 0.5]),
            ("box_tri", geom::make_box([1.0; 3]), vec![Modifier::Triangulate { min_vertices: 4 }], 8, 12, [-0.5; 3], [0.5; 3]),
        ];
        for (name, md, mods, nv, nf, lo, hi) in cases {
            let mut m = Mesh::from_meshdata(&md);
            apply(&mut m, &mods).unwrap();
            let (l, h) = bounds(&m);
            assert_eq!((m.pos.len(), m.faces.len()), (nv, nf), "{name}");
            assert!(l.distance(Vec3::from(lo)) < 1e-3 && h.distance(Vec3::from(hi)) < 1e-3, "{name}: {l} {h}");
        }
    }

    /// `displace` with constant height 1 (what Blender uses without a texture) against Blender 5: mesh box.
    #[test]
    fn displace_matches_blender() {
        let um = |_: &str, inp: &[crate::heighteval::HIn]| -> anyhow::Result<Vec<f32>> { Ok(vec![1.0; inp.len()]) };
        let d = |dir, strength, midlevel| Modifier::Displace { material: "m".into(), strength, midlevel, direction: dir, adaptive_levels: 0 };
        let cases: Vec<(geom::MeshData, Modifier, usize, [f32; 3], [f32; 3])> = vec![
            (geom::make_box([1.0; 3]), d(DispDir::Normal, 1.0, 0.5), 8, [-0.78868; 3], [0.78868; 3]),
            (geom::make_cyl(0.5, 0.5, 1.0, 12), d(DispDir::Normal, 1.0, 0.5), 26, [-0.87858, -0.87858, -1.0], [0.87858, 0.87858, 1.0]),
            (geom::make_box([1.0; 3]), d(DispDir::Z, 2.0, 0.25), 8, [-0.5, -0.5, 1.0], [0.5, 0.5, 2.0]),
        ];
        for (md, dm, nv, lo, hi) in cases {
            let mut m = Mesh::from_meshdata(&md);
            apply_with(&mut m, &[dm.clone()], Some(&um)).unwrap();
            let (l, h) = bounds(&m);
            assert_eq!(m.pos.len(), nv);
            assert!(l.distance(Vec3::from(lo)) < 1e-4 && h.distance(Vec3::from(hi)) < 1e-4, "{dm:?}: {l} {h}");
            let t = m.topo();
            assert_eq!(t.boundary_edges(), 0, "no cracks at UV seams");
        }
        // without an evaluator, a wrong material and an invalid height give errors
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0; 3]));
        assert!(apply(&mut m, &[d(DispDir::Normal, 1.0, 0.5)]).is_err());
        let nan = |_: &str, inp: &[crate::heighteval::HIn]| -> anyhow::Result<Vec<f32>> { Ok(vec![f32::NAN; inp.len()]) };
        assert!(apply_with(&mut m, &[d(DispDir::Normal, 1.0, 0.5)], Some(&nan)).is_err());
        assert!(serde_json::from_str::<Vec<Modifier>>(r#"[{"type":"displace"}]"#).is_err(), "material is required");
        let v: Vec<Modifier> = serde_json::from_str(r#"[{"type":"displace","material":"m"}]"#).unwrap();
        assert_eq!(v[0], d(DispDir::Normal, 1.0, 0.5));
    }

    #[test]
    fn round_primitives_stay_closed() {
        for md in [geom::make_sphere(1.0, 16), geom::make_cyl(0.5, 0.5, 1.0, 12), geom::make_cyl(0.5, 0.0, 1.0, 8)] {
            let mut m = Mesh::from_meshdata(&md);
            apply(&mut m, &[Modifier::Solidify { thickness: 0.05, offset: 1.0, even: false, rim: true }]).unwrap();
            assert!(closed(&m), "solidify alone does not open a rim at the seam");
            assert_eq!(m.topo().boundary_edges(), 0);
            let mut s = Mesh::from_meshdata(&md);
            apply(&mut s, &[Modifier::SmoothByAngle { angle: 0.5 }]).unwrap();
            // without seams: every corner of the same vertex in a smooth region has the same normal
            let t = s.topo();
            for (e, cs) in t.edge_corners.iter().enumerate() {
                if cs.len() == 2 && !s.edges.get(&t.edges[e]).is_some_and(|d| d.sharp) {
                    let (fa, fb) = (t.corner_face[cs[0] as usize] as usize, t.corner_face[cs[1] as usize] as usize);
                    let r = s.face_corners(fb);
                    let nb = if cs[1] as usize + 1 == r.end { r.start } else { cs[1] as usize + 1 };
                    assert!(s.corner_nrm[cs[0] as usize].distance(s.corner_nrm[nb]) < 1e-5, "faces {fa}/{fb}");
                }
            }
        }
    }

    #[test]
    fn triangulate_e_smooth_by_angle() {
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        let before = m.to_meshdata();
        triangulate(&mut m, 4);
        assert!(m.faces.iter().all(|f| f.len == 3));
        assert_eq!(m.faces.len(), 12);
        assert_eq!(m.to_meshdata().i.len(), before.i.len());
        // whole box smooth and then by angle: 90° > 30° → sharp edges, face normals again
        let mut b = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        let orig = b.corner_nrm.clone();
        smooth_by_angle(&mut b, 30f32.to_radians());
        assert!(b.faces.iter().all(|f| f.smooth));
        assert!(orig.iter().zip(&b.corner_nrm).all(|(x, y)| x.distance(*y) < 1e-5));
        // with 100° nothing becomes sharp: diagonal normal
        let mut b = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        smooth_by_angle(&mut b, 100f32.to_radians());
        let c = b.corner_nrm[0];
        assert!((c.x.abs() - c.z.abs()).abs() < 1e-5, "{c}");
    }
}
