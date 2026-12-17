//! Rigid-body physics (rapier3d), precomputed at load: same result for any --only/--every.
//! Supports `active` (dynamic), `passive` (static) and `kinematic` (animated) bodies, and joints
//! (`fixed`, `revolute`, `spherical`, `prismatic`), with optional position motors whose target can be keyed.
//! Powered ragdolls: an active body with `follow` is pulled towards its animated pose every substep (velocity
//! blend by `strength`, error halved every `halflife` s), so `strength` keyed from 1 to 0 hands an animated body
//! over to physics.
use crate::scene::{Frame, Kind, Prim, Scene};
use glam::{EulerRot, Quat, Vec3};
use rapier3d::na::{Quaternion, Translation3, Unit, UnitQuaternion};
use rapier3d::prelude::*;
use std::collections::HashMap;

/// Kind of discrete physics event recorded during rigid-body simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysicsEventKind {
    Break,
    Impact,
}

/// Event emitted when a breakable joint detaches or a significant rigid-body impact occurs.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct PhysicsEvent {
    pub kind: PhysicsEventKind,
    pub frame: i64,
    pub time: f32,
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub impulse: f32,
    pub object_a: usize,
    pub object_b: usize,
    pub name_a: String,
    pub name_b: String,
}

/// pose (position, XYZ Euler) of each active body per frame (`f`), plus recorded physics events
pub struct Sim {
    pub poses: HashMap<i64, Vec<(usize, Vec3, Vec3)>>,
    pub active: Vec<usize>,
    pub events: Vec<PhysicsEvent>,
}

fn shape(sc: &Scene, i: usize) -> Option<(SharedShape, Isometry<f32>)> {
    let o = &sc.objects[i];
    let b = o.rigid.as_ref()?;
    let s = Vec3::from(o.scale).abs();
    let c = b.center.unwrap_or([0.0; 3]);
    let iso = |rot: Option<UnitQuaternion<f32>>| Isometry::from_parts(Translation3::new(c[0] * s.x, c[1] * s.y, c[2] * s.z), rot.unwrap_or_else(UnitQuaternion::identity));
    if let Some(sz) = b.size {
        return Some((SharedShape::cuboid(sz[0] * s.x / 2.0, sz[1] * s.y / 2.0, sz[2] * s.z / 2.0), iso(None)));
    }
    if let Some(r) = b.radius {
        return Some((SharedShape::ball(r * s.max_element()), iso(None)));
    }
    let Kind::Mesh { mesh, .. } = &o.kind else { return None };
    if b.shape.as_deref() == Some("convex_hulls") {
        let md = match mesh {
            Prim::Box { size } => Some(crate::geom::make_box(*size)),
            Prim::Sphere { r, segs } => Some(crate::geom::make_sphere(*r, *segs)),
            Prim::Cyl { r, r2, h, v } => Some(crate::geom::make_cyl(*r, r2.unwrap_or(*r), *h, *v)),
            Prim::Rock { radius, seed, detail, fractures } => Some(crate::geom::make_rock(*radius, *seed, *detail, *fractures)),
            Prim::Limb { points, k, res, smooth } => Some(crate::mesh_ops::make_limb_mesh(points, *k, *res, *smooth).to_meshdata()),
            Prim::SdfBlend { items, k, res, max_tris, smooth } => Some(crate::mesh_ops::make_sdf_blend_mesh(items, *k, *res, *max_tris, *smooth).to_meshdata()),
            Prim::Inline { mesh: m, .. } => Some(m.to_meshdata()),
            _ => None,
        };
        if let Some(md) = md {
            let pos: Vec<Vec3> = md.v.iter().map(|v| Vec3::from(v.pos) * s).collect();
            let tris: Vec<[u32; 3]> = md.i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
            let hulls = crate::condition::decompose_convex_hulls(&pos, &tris, b.max_hulls);
            let mut parts: Vec<(Isometry<f32>, SharedShape)> = Vec::new();
            for h in hulls {
                let pts: Vec<Point<f32>> = h.verts.iter().map(|p| Point::new(p.x, p.y, p.z)).collect();
                if let Some(sh) = SharedShape::convex_hull(&pts) {
                    parts.push((Isometry::identity(), sh));
                }
            }
            if !parts.is_empty() {
                return Some((SharedShape::compound(parts), iso(None)));
            }
        }
    }
    Some(match mesh {
        Prim::Box { size } => (SharedShape::cuboid(size[0] * s.x / 2.0, size[1] * s.y / 2.0, size[2] * s.z / 2.0), iso(None)),
        Prim::Plane { size } => {
            // thin slab with its top on the plane
            let t = 0.05;
            (SharedShape::cuboid(size[0] * s.x / 2.0, size[1] * s.y / 2.0, t), Isometry::translation(0.0, 0.0, -t))
        }
        Prim::Sphere { r, .. } => (SharedShape::ball(r * s.max_element()), iso(None)),
        Prim::QuadSphere { r, .. } => (SharedShape::ball(r * s.max_element()), iso(None)),
        Prim::Rock { radius, seed, detail, fractures } => {
            let md = crate::geom::make_rock(*radius, *seed, *detail, *fractures);
            let pts: Vec<Point<f32>> = md.v.iter().map(|v| Point::new(v.pos[0] * s.x, v.pos[1] * s.y, v.pos[2] * s.z)).collect();
            let sh = SharedShape::convex_hull(&pts).unwrap_or_else(|| SharedShape::ball(radius * s.max_element()));
            (sh, iso(None))
        }
        Prim::Limb { points, k, res, smooth } => {
            let md = crate::mesh_ops::make_limb_mesh(points, *k, (*res).min(24), *smooth).to_meshdata();
            let pts: Vec<Point<f32>> = md.v.iter().map(|v| Point::new(v.pos[0] * s.x, v.pos[1] * s.y, v.pos[2] * s.z)).collect();
            let sh = SharedShape::convex_hull(&pts).unwrap_or_else(|| SharedShape::ball(0.25 * s.max_element()));
            (sh, iso(None))
        }
        Prim::SdfBlend { items, k, res, max_tris, smooth } => {
            let md = crate::mesh_ops::make_sdf_blend_mesh(items, *k, (*res).min(24), *max_tris, *smooth).to_meshdata();
            let pts: Vec<Point<f32>> = md.v.iter().map(|v| Point::new(v.pos[0] * s.x, v.pos[1] * s.y, v.pos[2] * s.z)).collect();
            let sh = SharedShape::convex_hull(&pts).unwrap_or_else(|| SharedShape::ball(0.25 * s.max_element()));
            (sh, iso(None))
        }
        Prim::Inline { mesh: m, .. } => {
            let pts: Vec<Point<f32>> = m.pos.iter().map(|p| Point::new(p.x * s.x, p.y * s.y, p.z * s.z)).collect();
            let sh = SharedShape::convex_hull(&pts).unwrap_or_else(|| SharedShape::ball(0.1 * s.max_element()));
            (sh, iso(None))
        }
        Prim::Raw { .. } | Prim::Patch { .. } | Prim::Obj { .. } | Prim::Ply { .. } | Prim::Stl { .. } | Prim::Usda { .. } | Prim::Fbx { .. } | Prim::Glb { .. } | Prim::Geofunc { .. } => return None,
        Prim::Cyl { r, r2, h, .. } => {
            // rapier's cylinder is along Y; ours is along Z
            let rr = r.max(r2.unwrap_or(*r)) * s.x.max(s.y);
            (SharedShape::cylinder(h * s.z / 2.0, rr), iso(Some(UnitQuaternion::from_axis_angle(&Vector::x_axis(), std::f32::consts::FRAC_PI_2))))
        }
    })
}

fn to_iso(loc: Vec3, rot: Vec3) -> Isometry<f32> {
    let q = Quat::from_euler(EulerRot::ZYX, rot.z, rot.y, rot.x);
    Isometry::from_parts(
        Translation3::new(loc.x, loc.y, loc.z),
        UnitQuaternion::from_quaternion(Quaternion::new(q.w, q.x, q.y, q.z)),
    )
}

/// Timeline (t, loc, rot) of each kinematic body from the frames.
fn kinematic_tracks(sc: &Scene, frames: &[Frame], kin: &[usize]) -> HashMap<usize, Vec<(f32, Vec3, Vec3)>> {
    let mut out: HashMap<usize, Vec<(f32, Vec3, Vec3)>> = HashMap::new();
    if kin.is_empty() {
        return out;
    }
    let mut cur: HashMap<usize, (Vec3, Vec3)> = kin
        .iter()
        .map(|&i| (i, (Vec3::from(sc.objects[i].loc), Vec3::from(sc.objects[i].rot))))
        .collect();
    let mut sorted: Vec<&Frame> = frames.iter().collect();
    sorted.sort_by(|a, b| {
        let ta = a.t.unwrap_or(a.f as f32 / sc.fps);
        let tb = b.t.unwrap_or(b.f as f32 / sc.fps);
        ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
    });
    for f in sorted {
        let t = f.t.unwrap_or(f.f as f32 / sc.fps);
        for &i in kin {
            if let Some(d) = f.set.get(&i.to_string()) {
                let e = cur.get_mut(&i).unwrap();
                if let Some(l) = d.loc { e.0 = Vec3::from(l); }
                if let Some(r) = d.rot { e.1 = Vec3::from(r); }
            }
            let (l, r) = cur[&i];
            out.entry(i).or_default().push((t, l, r));
        }
    }
    out
}

fn sample_track(tr: &[(f32, Vec3, Vec3)], t: f32) -> (Vec3, Vec3) {
    if tr.len() <= 1 || t <= tr[0].0 {
        return (tr[0].1, tr[0].2);
    }
    let last = tr.len() - 1;
    if t >= tr[last].0 {
        return (tr[last].1, tr[last].2);
    }
    let k = tr.partition_point(|x| x.0 <= t).saturating_sub(1);
    let (t0, l0, r0) = tr[k];
    let (t1, l1, r1) = tr[k + 1];
    let u = if t1 > t0 { ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { 0.0 };
    let q0 = Quat::from_euler(EulerRot::ZYX, r0.z, r0.y, r0.x);
    let q1 = Quat::from_euler(EulerRot::ZYX, r1.z, r1.y, r1.x);
    let (z, y, x) = q0.slerp(q1, u).to_euler(EulerRot::ZYX);
    (l0.lerp(l1, u), Vec3::new(x, y, z))
}

/// Velocity blend of a body towards an animated pose `a` (position, rotation) that moves to `b` within `dt`:
/// the animation's velocity is fed forward and the remaining error shrinks by `gain` per step; `s` blends from
/// the body's own velocity (0) to the wanted one (1).
fn pull(rb: &mut RigidBody, a: (Vec3, Quat), b: (Vec3, Quat), dt: f32, gain: f32, s: f32) {
    let anim_v = (b.0 - a.0) / dt;
    let mut dq_a = b.1 * a.1.conjugate();
    if dq_a.w < 0.0 {
        dq_a = -dq_a;
    }
    let (ax_a, an_a) = dq_a.to_axis_angle();
    let anim_w = if an_a.is_finite() { ax_a * an_a / dt } else { Vec3::ZERO };
    let p = rb.translation();
    let want_v = anim_v + (a.0 - Vec3::new(p.x, p.y, p.z)) * (gain / dt);
    let v = rb.linvel();
    let nv = Vec3::new(v.x, v.y, v.z).lerp(want_v, s);
    let q = rb.rotation();
    let cur = Quat::from_xyzw(q.i, q.j, q.k, q.w);
    let mut dq = a.1 * cur.conjugate();
    if dq.w < 0.0 {
        dq = -dq;
    }
    let (axis, ang) = dq.to_axis_angle();
    let want_w = anim_w + if ang.is_finite() { axis * ang * (gain / dt) } else { Vec3::ZERO };
    let w = rb.angvel();
    let nw = Vec3::new(w.x, w.y, w.z).lerp(want_w, s);
    rb.set_linvel(vector![nv.x, nv.y, nv.z], true);
    rb.set_angvel(vector![nw.x, nw.y, nw.z], true);
}

fn iso_of(t: Vec3, r: Quat) -> Isometry<f32> {
    Isometry::from_parts(Translation3::new(t.x, t.y, t.z), UnitQuaternion::from_quaternion(Quaternion::new(r.w, r.x, r.y, r.z)))
}

/// Ragdoll result: per frame (`f`), the rig-space global matrix of every simulated bone.
pub type BonePoses = HashMap<i64, HashMap<usize, glam::Mat4>>;

/// Simulates a GLB skeleton (`kind: "glb"` + `ragdoll`). `pose_at(t)` gives the animated rig-space globals at scene
/// time `t`; `obj_xf` places the rig in the world (taken as fixed).
/// `obj_xf(t)`: the object's world matrix at time t (it may move: the bones are simulated in world space).
pub fn simulate_ragdoll(sc: &Scene, frames: &[Frame], obj_xf: &dyn Fn(f32) -> glam::Mat4, rig: &crate::anim::Rig, pose_at: &dyn Fn(f32) -> Vec<glam::Mat4>, spec: &crate::scene::Ragdoll, name: &str) -> Option<BonePoses> {
    let warn = |m: String| eprintln!("{}", serde_json::json!({"ev": "warn", "msg": format!("ragdoll {name}: {m}")}));
    let mut bones: Vec<usize> = if spec.bones.is_empty() {
        let mut v: Vec<usize> = rig.skins.iter().flat_map(|s| s.joints.iter().copied()).collect();
        v.sort_unstable();
        v.dedup();
        v
    } else {
        spec.bones
            .iter()
            .filter_map(|b| {
                let i = rig.nodes.iter().position(|n| &n.name == b);
                if i.is_none() {
                    warn(format!("no bone named {b}"));
                }
                i
            })
            .collect()
    };
    bones.sort_unstable();
    bones.dedup();
    if bones.is_empty() {
        warn("no bones to simulate (no skin and no `bones`)".into());
        return None;
    }
    let mut fs: Vec<(i64, f32)> = frames.iter().map(|f| (f.f, f.t.unwrap_or(f.f as f32 / sc.fps))).collect();
    fs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let t0 = fs.first().map(|x| x.1).unwrap_or(0.0);
    let x0 = obj_xf(t0);
    let world_of = |x: glam::Mat4, g: &[glam::Mat4], j: usize| x * g[j];
    let g0 = pose_at(t0);
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let mut ij = ImpulseJointSet::new();
    let bone_group = InteractionGroups::new(Group::GROUP_1, if spec.self_collide { Group::ALL } else { Group::GROUP_2 });
    let world_group = InteractionGroups::new(Group::GROUP_2, Group::ALL);
    let mut handles: Vec<(usize, RigidBodyHandle, Vec3)> = Vec::new();
    let mut by_bone: HashMap<usize, (RigidBodyHandle, Isometry<f32>)> = HashMap::new();
    for &j in &bones {
        let (sc_j, r, t) = world_of(x0, &g0, j).to_scale_rotation_translation();
        let r = r.normalize();
        let iso = iso_of(t, r);
        let kids: Vec<Vec3> = (0..rig.nodes.len()).filter(|&k| rig.nodes[k].parent == Some(j)).map(|k| world_of(x0, &g0, k).w_axis.truncate()).collect();
        let tail = if !kids.is_empty() {
            kids.iter().fold(Vec3::ZERO, |a, b| a + *b) / kids.len() as f32
        } else if let Some(p) = rig.nodes[j].parent {
            t + (t - world_of(x0, &g0, p).w_axis.truncate()) * 0.5
        } else {
            t + r * Vec3::Y * spec.radius * 4.0
        };
        let lt = r.inverse() * (tail - t);
        let rad = spec.radius.max(1e-3);
        let sh = if lt.length() > rad * 2.5 {
            SharedShape::capsule(point![lt.x * 0.1, lt.y * 0.1, lt.z * 0.1], point![lt.x * 0.9, lt.y * 0.9, lt.z * 0.9], rad)
        } else {
            SharedShape::ball(rad)
        };
        let h = bodies.insert(RigidBodyBuilder::dynamic().position(iso).build());
        let col = ColliderBuilder::new(sh).mass(spec.mass.max(1e-3)).friction(spec.friction).collision_groups(bone_group).build();
        colliders.insert_with_parent(col, h, &mut bodies);
        handles.push((j, h, sc_j));
        by_bone.insert(j, (h, iso));
    }
    for &j in &bones {
        let mut p = rig.nodes[j].parent;
        while let Some(pi) = p {
            if by_bone.contains_key(&pi) {
                break;
            }
            p = rig.nodes[pi].parent;
        }
        let Some(pi) = p else { continue };
        let (hp, isop) = by_bone[&pi];
        let (hj, isoj) = by_bone[&j];
        let head = isoj.translation.vector;
        let a1 = isop.inverse_transform_point(&point![head.x, head.y, head.z]);
        let mut jb = SphericalJointBuilder::new().local_anchor1(a1).local_anchor2(point![0.0, 0.0, 0.0]);
        if let Some(l) = spec.limit {
            let l = l.abs();
            // the limits are measured from the rest of the joint frames: align frame 2 with frame 1 at the start
            let rel = isop.rotation.inverse() * isoj.rotation;
            jb = jb.local_frame1(Isometry::from_parts(Translation3::new(a1.x, a1.y, a1.z), rel));
            for ax in [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ] {
                jb = jb.limits(ax, [-l, l]);
            }
        }
        let mut joint: GenericJoint = jb.build().into();
        joint.set_contacts_enabled(false);
        ij.insert(hp, hj, joint, true);
    }
    // the world: passive rigid bodies and the ground
    for (i, o) in sc.objects.iter().enumerate() {
        let Some(b) = &o.rigid else { continue };
        if b.kind != "passive" {
            continue;
        }
        let Some((sh, off)) = shape(sc, i) else { continue };
        let h = bodies.insert(RigidBodyBuilder::fixed().position(to_iso(Vec3::from(o.loc), Vec3::from(o.rot))).build());
        colliders.insert_with_parent(ColliderBuilder::new(sh).position(off).friction(b.friction).collision_groups(world_group).build(), h, &mut bodies);
    }
    if let Some(z) = spec.ground {
        colliders.insert(ColliderBuilder::halfspace(Vector::z_axis()).translation(vector![0.0, 0.0, z]).friction(spec.friction).collision_groups(world_group).build());
    }
    let gravity = vector![0.0, 0.0, -9.81 * sc.post.gravity];
    let sub = 4.0;
    let params = IntegrationParameters { dt: 1.0 / (sc.fps * sub), ..Default::default() };
    let (mut pipe, mut islands, mut broad, mut narrow) = (PhysicsPipeline::new(), IslandManager::new(), DefaultBroadPhase::new(), NarrowPhase::new());
    let (mut mj, mut ccd, mut qp) = (MultibodyJointSet::new(), CCDSolver::new(), QueryPipeline::new());
    let mut out: BonePoses = HashMap::new();
    let mut now = t0;
    for (f, t) in fs {
        while now + params.dt * 0.5 < t {
            let next_t = now + params.dt;
            if let Some(fo) = &spec.follow {
                let s = fo.strength.at(next_t)[0].clamp(0.0, 1.0);
                if s > 0.0 {
                    let (ga, gb) = (pose_at(next_t), pose_at(next_t + params.dt));
                    let gain = 1.0 - (-std::f32::consts::LN_2 * params.dt / fo.halflife.max(1e-4)).exp();
                    let (xa, xb) = (obj_xf(next_t), obj_xf(next_t + params.dt));
                    for &(j, h, _) in &handles {
                        let (_, ra, ta) = world_of(xa, &ga, j).to_scale_rotation_translation();
                        let (_, rb_, tb) = world_of(xb, &gb, j).to_scale_rotation_translation();
                        pull(&mut bodies[h], (ta, ra.normalize()), (tb, rb_.normalize()), params.dt, gain, s);
                    }
                }
            }
            pipe.step(&gravity, &params, &mut islands, &mut broad, &mut narrow, &mut bodies, &mut colliders, &mut ij, &mut mj, &mut ccd, Some(&mut qp), &(), &());
            now = next_t;
        }
        let obj_inv = obj_xf(t).inverse();
        let m: HashMap<usize, glam::Mat4> = handles
            .iter()
            .map(|&(j, h, scale)| {
                let rb = &bodies[h];
                let p = rb.translation();
                let q = rb.rotation();
                let w = glam::Mat4::from_scale_rotation_translation(scale, Quat::from_xyzw(q.i, q.j, q.k, q.w), Vec3::new(p.x, p.y, p.z));
                (j, obj_inv * w)
            })
            .collect();
        out.insert(f, m);
    }
    Some(out)
}

pub fn simulate(sc: &Scene, frames: &[Frame]) -> Option<Sim> {
    let ids: Vec<usize> = (0..sc.objects.len()).filter(|&i| sc.objects[i].rigid.is_some()).collect();
    if ids.is_empty() {
        return None;
    }
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let mut handles = Vec::new();
    let mut active = Vec::new();
    let mut kin_handles: Vec<(usize, RigidBodyHandle)> = Vec::new();
    let mut by_obj: HashMap<usize, RigidBodyHandle> = HashMap::new();
    let mut col_to_obj: HashMap<ColliderHandle, usize> = HashMap::new();
    for &i in &ids {
        let o = &sc.objects[i];
        let b = o.rigid.as_ref().unwrap();
        if o.parent.is_some() {
            eprintln!("{{\"ev\":\"warn\",\"msg\":\"physics: object {} has a parent; use bodies without parents\"}}", o.name);
            continue;
        }
        let Some((sh, off)) = shape(sc, i) else {
            eprintln!("{{\"ev\":\"warn\",\"msg\":\"physics: object {} has no shape (give rigid.size or rigid.radius)\"}}", o.name);
            continue;
        };
        let pos = to_iso(Vec3::from(o.loc), Vec3::from(o.rot));
        let (builder, is_active, is_kin) = match b.kind.as_str() {
            "passive" => (RigidBodyBuilder::fixed(), false, false),
            "kinematic" => (RigidBodyBuilder::kinematic_position_based(), false, true),
            _ => (RigidBodyBuilder::dynamic(), true, false),
        };
        let rb = builder
            .position(pos)
            .linvel(vector![b.vel[0], b.vel[1], b.vel[2]])
            .angvel(vector![b.spin[0], b.spin[1], b.spin[2]])
            .ccd_enabled(is_active)
            .build();
        let h = bodies.insert(rb);
        by_obj.insert(i, h);
        let col = ColliderBuilder::new(sh)
            .position(off)
            .restitution(b.bounce)
            .friction(b.friction)
            .mass(b.mass.max(1e-3))
            .active_events(ActiveEvents::CONTACT_FORCE_EVENTS)
            .contact_force_event_threshold(0.0)
            .build();
        let ch = colliders.insert_with_parent(col, h, &mut bodies);
        col_to_obj.insert(ch, i);
        if is_active {
            handles.push((i, h));
            active.push(i);
        } else if is_kin {
            kin_handles.push((i, h));
        }
    }
    let mut kin_ids: Vec<usize> = kin_handles.iter().map(|&(i, _)| i).collect();
    // bodies with `follow` read their animated pose from the same tracks
    let followers: Vec<(usize, RigidBodyHandle, crate::scene::Follow)> = handles
        .iter()
        .filter_map(|&(i, h)| sc.objects[i].rigid.as_ref().and_then(|b| b.follow.clone()).map(|f| (i, h, f)))
        .collect();
    kin_ids.extend(followers.iter().map(|f| f.0));
    let kin_tr = kinematic_tracks(sc, frames, &kin_ids);

    struct BreakableJoint {
        jh: ImpulseJointHandle,
        a: usize,
        b: usize,
        ha: RigidBodyHandle,
        hb: RigidBodyHandle,
        anchor_a: Point<f32>,
        break_impulse: Option<f32>,
        break_force: Option<f32>,
        broken: bool,
    }

    let mut ij = ImpulseJointSet::new();
    let mut motors: Vec<(ImpulseJointHandle, &'static [JointAxis], crate::scene::Motor)> = Vec::new();
    let mut breakables: Vec<BreakableJoint> = Vec::new();
    let mut bonded_pairs: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    for j in &sc.joints {
        let (Some(&ha), Some(&hb)) = (by_obj.get(&j.a), by_obj.get(&j.b)) else {
            eprintln!("{{\"ev\":\"warn\",\"msg\":\"physics: joint ({} ↔ {}) needs two rigid bodies\"}}", j.a, j.b);
            continue;
        };
        let aa = point![j.anchor_a[0], j.anchor_a[1], j.anchor_a[2]];
        let ab = point![j.anchor_b[0], j.anchor_b[1], j.anchor_b[2]];
        let ax_v = vector![j.axis[0], j.axis[1], j.axis[2]];
        let ax = Unit::try_new(ax_v, 1e-6).unwrap_or_else(Vector::z_axis);
        let mut joint: GenericJoint = match j.kind.as_str() {
            "fixed" => {
                // Preserve exact initial relative orientation so bonded bodies rest with zero sag
                let rel_rot = bodies[ha].rotation().inverse() * bodies[hb].rotation();
                FixedJointBuilder::new()
                    .local_frame1(Isometry::from_parts(Translation3::from(aa.coords), rel_rot))
                    .local_frame2(Isometry::from_parts(Translation3::from(ab.coords), UnitQuaternion::identity()))
                    .build()
                    .into()
            }
            "revolute" => {
                let mut jb = RevoluteJointBuilder::new(ax).local_anchor1(aa).local_anchor2(ab);
                if let Some(lim) = j.limits { jb = jb.limits(lim); }
                jb.build().into()
            }
            "spherical" => SphericalJointBuilder::new().local_anchor1(aa).local_anchor2(ab).build().into(),
            "prismatic" => {
                let mut jb = PrismaticJointBuilder::new(ax).local_anchor1(aa).local_anchor2(ab);
                if let Some(lim) = j.limits { jb = jb.limits(lim); }
                jb.build().into()
            }
            other => {
                eprintln!("{{\"ev\":\"warn\",\"msg\":\"physics: unknown joint type {}\"}}", other);
                continue;
            }
        };
        joint.set_contacts_enabled(false);
        let axes: &'static [JointAxis] = match j.kind.as_str() {
            "revolute" => &[JointAxis::AngX],
            "prismatic" => &[JointAxis::LinX],
            "spherical" => &[JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ],
            _ => &[],
        };
        if let Some(m) = &j.motor {
            if axes.is_empty() {
                eprintln!("{{\"ev\":\"warn\",\"msg\":\"physics: a {} joint has no motor axis (motor ignored)\"}}", j.kind);
            }
            let tgt = m.target.at(0.0);
            for (k, ax) in axes.iter().enumerate() {
                // force-based: stiffness is N·m/rad (N/m on prismatic) about the joint, whatever the body's own inertia
                // (rapier's default acceleration-based model scales by the body's inertia about its center, which
                // makes a long limb sag)
                joint.set_motor_model(*ax, MotorModel::ForceBased);
                joint.set_motor_position(*ax, tgt[k], m.stiffness, m.damping);
                if let Some(f) = m.max_force {
                    joint.set_motor_max_force(*ax, f);
                }
            }
        }
        let jh = ij.insert(ha, hb, joint, true);
        if let Some(m) = &j.motor {
            if !axes.is_empty() {
                motors.push((jh, axes, m.clone()));
            }
        }
        if j.kind == "fixed" && (j.break_impulse.is_some() || j.break_force.is_some()) {
            let pair = if j.a < j.b { (j.a, j.b) } else { (j.b, j.a) };
            bonded_pairs.insert(pair);
            breakables.push(BreakableJoint {
                jh,
                a: j.a,
                b: j.b,
                ha,
                hb,
                anchor_a: aa,
                break_impulse: j.break_impulse,
                break_force: j.break_force,
                broken: false,
            });
        }
    }

    let gravity = vector![0.0, 0.0, -9.81 * sc.post.gravity];
    let sub = 4.0;
    let mut params = IntegrationParameters { dt: 1.0 / (sc.fps * sub), ..Default::default() };
    if !breakables.is_empty() {
        params.num_solver_iterations = std::num::NonZeroUsize::new(12).unwrap();
    }
    let mut pipe = PhysicsPipeline::new();
    let mut islands = IslandManager::new();
    let mut broad = DefaultBroadPhase::new();
    let mut narrow = NarrowPhase::new();
    let mut mj = MultibodyJointSet::new();
    let mut ccd = CCDSolver::new();
    let mut qp = QueryPipeline::new();
    struct ContactHit {
        c1: ColliderHandle,
        c2: ColliderHandle,
        impulse: f32,
        pos: Vec3,
        normal: Vec3,
    }
    struct ContactCollector(std::sync::Mutex<Vec<ContactHit>>);
    impl EventHandler for ContactCollector {
        fn handle_collision_event(
            &self,
            _bodies: &RigidBodySet,
            _colliders: &ColliderSet,
            _event: CollisionEvent,
            _contact_pair: Option<&ContactPair>,
        ) {
        }
        fn handle_contact_force_event(
            &self,
            dt: Real,
            _bodies: &RigidBodySet,
            colliders: &ColliderSet,
            pair: &ContactPair,
            total_force_magnitude: Real,
        ) {
            let imp = (total_force_magnitude * dt).abs();
            if imp <= 1e-4 {
                return;
            }
            let mut best_imp = -1.0f32;
            let mut best_pos = Vec3::ZERO;
            let mut best_nrm = Vec3::Z;
            let p1 = colliders.get(pair.collider1).map(|c| *c.position()).unwrap_or_else(Isometry::identity);
            for man in &pair.manifolds {
                let n_world = Vec3::new(man.data.normal.x, man.data.normal.y, man.data.normal.z);
                for pt in &man.points {
                    let pi = pt.data.impulse.abs();
                    if pi > best_imp {
                        best_imp = pi;
                        let wp = p1.transform_point(&pt.local_p1);
                        best_pos = Vec3::new(wp.x, wp.y, wp.z);
                        best_nrm = n_world;
                    }
                }
            }
            if let Ok(mut guard) = self.0.lock() {
                guard.push(ContactHit {
                    c1: pair.collider1,
                    c2: pair.collider2,
                    impulse: imp,
                    pos: best_pos,
                    normal: best_nrm,
                });
            }
        }
    }

    let collector = ContactCollector(std::sync::Mutex::new(Vec::new()));
    let mut fs: Vec<(i64, f32)> = frames.iter().map(|f| (f.f, f.t.unwrap_or(f.f as f32 / sc.fps))).collect();
    fs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let t0 = fs.first().map(|x| x.1).unwrap_or(0.0);
    let mut now = t0;
    let mut poses = HashMap::new();
    let mut events: Vec<PhysicsEvent> = Vec::new();
    // Contact impulse of each touching pair on the previous substep. Only the rise over it counts as a shock:
    // resting support (a heavy wall on the floor, a crate on a table) is a steady impulse, not an impact.
    let mut prev_contact: HashMap<(usize, usize), f32> = HashMap::new();
    let mut first_step = true;
    for (f, t) in fs {
        let mut frame_impacts: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
        while now + params.dt * 0.5 < t {
            let next_t = now + params.dt;
            for &(ki, kh) in &kin_handles {
                if let Some(tr) = kin_tr.get(&ki) {
                    let (l, r) = sample_track(tr, next_t);
                    bodies[kh].set_next_kinematic_position(to_iso(l, r));
                }
            }
            for (jh, axes, m) in &motors {
                let tgt = m.target.at(next_t);
                if let Some(j) = ij.get_mut(*jh) {
                    for (k, ax) in axes.iter().enumerate() {
                        j.data.set_motor_position(*ax, tgt[k], m.stiffness, m.damping);
                    }
                }
            }
            for (fi, fh, fo) in &followers {
                let s = fo.strength.at(next_t)[0].clamp(0.0, 1.0);
                if s <= 0.0 {
                    continue;
                }
                let Some(tr) = kin_tr.get(fi) else { continue };
                let (l, r) = sample_track(tr, next_t);
                let dt = params.dt;
                // feed-forward: the animation's own velocity, so a moving target is tracked without lag
                let (l2, r2) = sample_track(tr, next_t + dt);
                let q_a = Quat::from_euler(EulerRot::ZYX, r.z, r.y, r.x);
                let q_b = Quat::from_euler(EulerRot::ZYX, r2.z, r2.y, r2.x);
                let gain = 1.0 - (-std::f32::consts::LN_2 * dt / fo.halflife.max(1e-4)).exp();
                pull(&mut bodies[*fh], (l, q_a), (l2, q_b), dt, gain, s);
            }
            if let Ok(mut guard) = collector.0.lock() {
                guard.clear();
            }
            pipe.step(&gravity, &params, &mut islands, &mut broad, &mut narrow, &mut bodies, &mut colliders, &mut ij, &mut mj, &mut ccd, Some(&mut qp), &(), &collector);

            // 1. Inspect solver-reported contact impulses for Impact events and external shock loads on bonded bodies
            let mut ext_shock: HashMap<usize, (f32, Vec3, Vec3)> = HashMap::new();
            let hits: Vec<ContactHit> = collector
                .0
                .lock()
                .map(|mut g| std::mem::take(&mut *g))
                .unwrap_or_default();
            let mut cur_contact: HashMap<(usize, usize), f32> = HashMap::with_capacity(hits.len());
            for hit in hits {
                let (Some(&oa), Some(&ob)) = (col_to_obj.get(&hit.c1), col_to_obj.get(&hit.c2)) else {
                    continue;
                };
                let pkey = if oa < ob { (oa, ob) } else { (ob, oa) };
                cur_contact.insert(pkey, hit.impulse);
                // contacts already present when the simulation starts are the scene's resting state
                if first_step {
                    continue;
                }
                let shock = (hit.impulse - prev_contact.get(&pkey).copied().unwrap_or(0.0)).max(0.0);
                if !bonded_pairs.contains(&pkey) {
                    for oid in [oa, ob] {
                        let e = ext_shock.entry(oid).or_insert((0.0, hit.pos, hit.normal));
                        if shock > e.0 {
                            *e = (shock, hit.pos, hit.normal);
                        }
                    }
                }
                if shock > 0.5 && !bonded_pairs.contains(&pkey) && frame_impacts.insert(pkey) {
                    events.push(PhysicsEvent {
                        kind: PhysicsEventKind::Impact,
                        frame: f,
                        time: next_t,
                        pos: hit.pos.to_array(),
                        normal: hit.normal.normalize_or_zero().to_array(),
                        impulse: shock,
                        object_a: oa,
                        object_b: ob,
                        name_a: sc.objects[oa].name.clone(),
                        name_b: sc.objects[ob].name.clone(),
                    });
                }
            }
            prev_contact = cur_contact;
            first_step = false;

            // 2. Check breakable fixed joints against solver impulse / force and external shock
            if !breakables.is_empty() {
                for bj in &mut breakables {
                    if bj.broken {
                        continue;
                    }
                    let Some(joint) = ij.get(bj.jh) else {
                        bj.broken = true;
                        continue;
                    };
                    let j_lin = Vec3::new(joint.impulses[0], joint.impulses[1], joint.impulses[2]).length();
                    let j_ang = Vec3::new(joint.impulses[3], joint.impulses[4], joint.impulses[5]).length();
                    let joint_imp = j_lin.max(j_ang);
                    let shock_a = ext_shock.get(&bj.a).map(|x| x.0).unwrap_or(0.0);
                    let shock_b = ext_shock.get(&bj.b).map(|x| x.0).unwrap_or(0.0);
                    let shock_max = shock_a.max(shock_b);
                    let eff_imp = joint_imp.max(shock_max);

                    let mut should_break = false;
                    if let Some(th) = bj.break_impulse {
                        if eff_imp > th {
                            should_break = true;
                        }
                    }
                    if let Some(bf) = bj.break_force {
                        let force_est = eff_imp / params.dt.max(1e-6);
                        if force_est > bf {
                            should_break = true;
                        }
                    }

                    if should_break {
                        let wp = bodies[bj.ha].position().transform_point(&bj.anchor_a);
                        let pos = Vec3::new(wp.x, wp.y, wp.z);
                        let nrm = (Vec3::new(
                            bodies[bj.hb].translation().x - bodies[bj.ha].translation().x,
                            bodies[bj.hb].translation().y - bodies[bj.ha].translation().y,
                            bodies[bj.hb].translation().z - bodies[bj.ha].translation().z,
                        ))
                        .normalize_or_zero();
                        let nrm = if nrm.length_squared() > 1e-4 { nrm } else { Vec3::Z };
                        ij.remove(bj.jh, true);
                        bodies[bj.ha].wake_up(true);
                        bodies[bj.hb].wake_up(true);
                        bj.broken = true;
                        let pkey = if bj.a < bj.b { (bj.a, bj.b) } else { (bj.b, bj.a) };
                        bonded_pairs.remove(&pkey);
                        events.push(PhysicsEvent {
                            kind: PhysicsEventKind::Break,
                            frame: f,
                            time: next_t,
                            pos: pos.to_array(),
                            normal: nrm.to_array(),
                            impulse: eff_imp,
                            object_a: bj.a,
                            object_b: bj.b,
                            name_a: sc.objects[bj.a].name.clone(),
                            name_b: sc.objects[bj.b].name.clone(),
                        });
                    }
                }
            }
            now = next_t;
        }
        let v: Vec<(usize, Vec3, Vec3)> = handles
            .iter()
            .map(|&(i, h)| {
                let rb = &bodies[h];
                let p = rb.translation();
                let r = rb.rotation();
                let q = Quat::from_xyzw(r.i, r.j, r.k, r.w);
                let (z, y, x) = q.to_euler(EulerRot::ZYX);
                (i, Vec3::new(p.x, p.y, p.z), Vec3::new(x, y, z))
            })
            .collect();
        poses.insert(f, v);
    }
    Some(Sim { poses, active, events })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A standing three-bone chain (hip → thigh → shin, about 0.4 m each, slightly bent so it can topple), Z-up.
    fn leg_rig() -> crate::anim::Rig {
        use crate::anim::{NodeRest, Rig, Skin};
        let node = |name: &str, t: Vec3, parent| NodeRest { name: name.into(), t, r: Quat::IDENTITY, s: Vec3::ONE, parent };
        let nodes = vec![node("hip", Vec3::new(0.0, 0.0, 1.2), None), node("thigh", Vec3::new(0.08, 0.0, -0.4), Some(0)), node("shin", Vec3::new(0.08, 0.0, -0.4), Some(1))];
        Rig { nodes, order: vec![0, 1, 2], skins: vec![Skin { joints: vec![0, 1, 2], ibm: vec![glam::Mat4::IDENTITY; 3] }], anims: Vec::new(), prims: Vec::new(), root: glam::Mat4::IDENTITY }
    }

    fn rag(json: &str) -> (Vec<f32>, Vec<f32>) {
        let sc: Scene = serde_json::from_str(r#"{"width": 64, "height": 64, "fps": 24, "objects": []}"#).unwrap();
        let rig = leg_rig();
        let spec: crate::scene::Ragdoll = serde_json::from_str(json).unwrap();
        let frames: Vec<Frame> = (0..=48).map(|f| Frame { f, ..Default::default() }).collect();
        let pose = |_: f32| rig.pose_full(None, 0.0, false, &Default::default(), &[], &[], &[]).0;
        let out = simulate_ragdoll(&sc, &frames, &|_| glam::Mat4::IDENTITY, &rig, &pose, &spec, "leg").unwrap();
        let z = |f: i64| (0..3).map(|j| out[&f][&j].w_axis.z).collect::<Vec<f32>>();
        (z(0), z(48))
    }

    #[test]
    fn limp_skeleton_falls_onto_the_ground_and_a_followed_one_stands() {
        let (start, end) = rag(r#"{"radius": 0.03, "ground": 0}"#);
        assert!((start[0] - 1.2).abs() < 1e-4 && (start[2] - 0.4).abs() < 1e-4, "{start:?}");
        assert!(end.iter().all(|z| *z < 0.12 && *z > -0.01), "lying on the ground after 2 s: {end:?}");
        let (_, held) = rag(r#"{"radius": 0.03, "ground": 0, "follow": {"strength": 1}}"#);
        assert!((held[0] - 1.2).abs() < 0.02 && (held[2] - 0.4).abs() < 0.02, "held in pose: {held:?}");
        // keyed strength 1 → 0 at 1 s: stands, then falls
        let (_, released) = rag(r#"{"radius": 0.03, "ground": 0, "follow": {"strength": [[0, 1], [0.9, 1], [1.0, 0]]}}"#);
        assert!(released[0] < 0.2, "released at 1 s, down by 2 s: {released:?}");
    }

    #[test]
    fn a_moving_object_carries_a_followed_ragdoll_and_leaves_a_limp_one_behind() {
        let sc: Scene = serde_json::from_str(r#"{"width": 64, "height": 64, "fps": 24, "objects": []}"#).unwrap();
        let rig = leg_rig();
        let frames: Vec<Frame> = (0..=48).map(|f| Frame { f, ..Default::default() }).collect();
        let pose = |_: f32| rig.pose_full(None, 0.0, false, &Default::default(), &[], &[], &[]).0;
        // the object walks 1 m/s along +x
        let xf = |t: f32| glam::Mat4::from_translation(Vec3::new(t, 0.0, 0.0));
        let run = |json: &str| {
            let spec: crate::scene::Ragdoll = serde_json::from_str(json).unwrap();
            let out = simulate_ragdoll(&sc, &frames, &xf, &rig, &pose, &spec, "leg").unwrap();
            out[&48][&0].w_axis.truncate()
        };
        // bones come back in object space: a followed hip stays where the pose puts it
        let held = run(r#"{"radius": 0.03, "ground": 0, "follow": {"strength": 1}}"#);
        let rest = pose(0.0)[0].w_axis.truncate();
        assert!(held.distance(rest) < 0.05, "{held} vs {rest}");
        // a limp one falls where it stood, 2 m behind the object after 2 s
        let limp = run(r#"{"radius": 0.03, "ground": 0}"#);
        assert!((limp.x - (rest.x - 2.0)).abs() < 0.3 && limp.z < 0.15, "{limp}");
    }

    #[test]
    fn joint_limits_keep_the_chain_connected() {
        let (_, end) = rag(r#"{"radius": 0.03, "ground": 0, "limit": 0.3}"#);
        assert!(end.iter().all(|z| z.is_finite() && *z > -0.05), "{end:?}");
    }

    #[test]
    fn revolute_pendulum_swings_without_falling() {
        let sc: Scene = serde_json::from_str(r#"{
            "width": 64, "height": 64, "fps": 24,
            "objects": [
                {"name": "pivo", "kind": "mesh", "mesh": {"prim": "box", "size": [0.2, 0.2, 0.2]}, "loc": [0, 0, 2], "rigid": {"type": "passive"}},
                {"name": "peso", "kind": "mesh", "mesh": {"prim": "sphere", "r": 0.2}, "loc": [1.0, 0, 2], "rigid": {"type": "active"}}
            ],
            "joints": [
                {"type": "revolute", "a": 0, "b": 1, "anchor_a": [0, 0, 0], "anchor_b": [-1.0, 0, 0], "axis": [0, 1, 0]}
            ]
        }"#).unwrap();
        let frames: Vec<Frame> = (0..=15).map(|f| Frame { f, ..Default::default() }).collect();
        let sim = simulate(&sc, &frames).unwrap();
        let p = sim.poses[&15][0].1;
        // kept a distance of ~1.0 from the pivot (0,0,2) and fell below z=2
        let dist = (p - Vec3::new(0.0, 0.0, 2.0)).length();
        assert!((dist - 1.0).abs() < 0.08, "dist={dist}");
        assert!(p.z < 1.8, "z={}", p.z);
    }

    fn pendulum(motor: &str) -> Scene {
        serde_json::from_str(&format!(r#"{{
            "width": 64, "height": 64, "fps": 24,
            "objects": [
                {{"name": "pivot", "kind": "mesh", "mesh": {{"prim": "box", "size": [0.2, 0.2, 0.2]}}, "loc": [0, 0, 2], "rigid": {{"type": "passive"}}}},
                {{"name": "bob", "kind": "mesh", "mesh": {{"prim": "sphere", "r": 0.2}}, "loc": [1.0, 0, 2], "rigid": {{"type": "active"}}}}
            ],
            "joints": [
                {{"type": "revolute", "a": 0, "b": 1, "anchor_a": [0, 0, 0], "anchor_b": [-1.0, 0, 0], "axis": [0, 1, 0]{motor}}}
            ]
        }}"#)).unwrap()
    }

    #[test]
    fn revolute_motor_holds_and_drives_the_arm() {
        let frames: Vec<Frame> = (0..=24).map(|f| Frame { f, ..Default::default() }).collect();
        let hold = simulate(&pendulum(r#", "motor": {"target": 0}"#), &frames).unwrap();
        let p = hold.poses[&24][0].1;
        assert!((p.z - 2.0).abs() < 0.1, "the motor holds the arm level: z={}", p.z);
        // keyed target: rotate −90° about +Y over the second → the bob ends above the pivot
        let up = simulate(&pendulum(r#", "motor": {"target": [[0, 0], [1, -1.5708]]}"#), &frames).unwrap();
        let q = up.poses[&24][0].1;
        assert!(q.z > 2.8 && q.x.abs() < 0.25, "driven up: {q}");
    }

    #[test]
    fn follow_tracks_animation_then_goes_limp() {
        let sc: Scene = serde_json::from_str(r#"{
            "width": 64, "height": 64, "fps": 24,
            "objects": [
                {"name": "body", "kind": "mesh", "mesh": {"prim": "box", "size": [0.3, 0.3, 0.3]}, "loc": [0, 0, 2],
                 "rigid": {"type": "active", "follow": {"strength": [[0, 1], [1, 1], [1.01, 0]]}}}
            ]
        }"#).unwrap();
        let mut frames: Vec<Frame> = Vec::new();
        for f in 0..=48 {
            let mut fr = Frame { f, ..Default::default() };
            let x = (f.min(24) as f32 / 24.0) * 2.0;
            fr.set.insert("0".into(), crate::scene::Delta { loc: Some([x, 0.0, 2.0]), ..Default::default() });
            frames.push(fr);
        }
        let sim = simulate(&sc, &frames).unwrap();
        let at = |f: i64| sim.poses[&f][0].1;
        // while strength is 1 it tracks the keyed path against gravity
        assert!((at(12) - Vec3::new(1.0, 0.0, 2.0)).length() < 0.1, "{}", at(12));
        assert!((at(24) - Vec3::new(2.0, 0.0, 2.0)).length() < 0.1, "{}", at(24));
        // after strength drops to 0 it falls freely
        assert!(at(48).z < 0.0, "limp body falls: {}", at(48));
    }

    #[test]
    fn keyed_values_interpolate_and_hold() {
        let k: crate::scene::Keyed = serde_json::from_str("[[0, 0], [2, 4]]").unwrap();
        assert_eq!(k.at(-1.0), [0.0; 3]);
        assert_eq!(k.at(1.0), [2.0; 3]);
        assert_eq!(k.at(9.0), [4.0; 3]);
        let v: crate::scene::Keyed = serde_json::from_str("[1, 2, 3]").unwrap();
        assert_eq!(v.at(5.0), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn kinematic_body_pushes_active_one() {
        let sc: Scene = serde_json::from_str(r#"{
            "width": 64, "height": 64, "fps": 24, "post": {"gravity": 0.0},
            "objects": [
                {"name": "empurrador", "kind": "mesh", "mesh": {"prim": "box", "size": [0.5, 0.5, 0.5]}, "loc": [-1.0, 0, 0.5], "rigid": {"type": "kinematic"}},
                {"name": "bola", "kind": "mesh", "mesh": {"prim": "sphere", "r": 0.25}, "loc": [0.0, 0, 0.5], "rigid": {"type": "active"}}
            ]
        }"#).unwrap();
        let mut frames: Vec<Frame> = Vec::new();
        for f in 0..=12 {
            let mut fr = Frame { f, ..Default::default() };
            let x = -1.0 + (f as f32 / 12.0) * 1.5;
            fr.set.insert("0".into(), crate::scene::Delta { loc: Some([x, 0.0, 0.5]), ..Default::default() });
            frames.push(fr);
        }
        let sim = simulate(&sc, &frames).unwrap();
        let p = sim.poses[&12][0].1;
        assert!(p.x > 0.6, "the ball should be pushed towards +x, ended at {}", p.x);
    }

    #[test]
    fn breakable_fixed_joint_holds_at_rest_and_breaks_on_high_impulse() {
        // 1. Resting bonded block attached to a passive wall: stays intact with zero sag under gravity
        let rest_sc: Scene = serde_json::from_str(r#"{
            "width": 64, "height": 64, "fps": 24,
            "objects": [
                {"name": "anchor", "kind": "mesh", "mesh": {"prim": "box", "size": [1.0, 1.0, 1.0]}, "loc": [0, 0, 2.0], "rigid": {"type": "passive"}},
                {"name": "block", "kind": "mesh", "mesh": {"prim": "box", "size": [1.0, 1.0, 1.0]}, "loc": [1.0, 0, 2.0], "rigid": {"type": "active", "mass": 1.0}}
            ],
            "joints": [
                {"type": "fixed", "a": 0, "b": 1, "anchor_a": [0.5, 0, 0], "anchor_b": [-0.5, 0, 0], "break_impulse": 2.5}
            ]
        }"#).unwrap();
        let frames: Vec<Frame> = (0..=24).map(|f| Frame { f, ..Default::default() }).collect();
        let sim_rest = simulate(&rest_sc, &frames).unwrap();
        let p_rest = sim_rest.poses[&24].iter().find(|x| x.0 == 1).unwrap().1;
        assert!((p_rest.z - 2.0).abs() < 0.03, "bonded block should have near-zero sag at rest: z={}", p_rest.z);
        assert!(
            !sim_rest.events.iter().any(|e| e.kind == PhysicsEventKind::Break),
            "resting joint should not break, got {:?}",
            sim_rest.events
        );

        // 2. Fast projectile hits the bonded block above break_impulse: joint snaps and records Break event
        let hit_sc: Scene = serde_json::from_str(r#"{
            "width": 64, "height": 64, "fps": 24,
            "objects": [
                {"name": "anchor", "kind": "mesh", "mesh": {"prim": "box", "size": [1.0, 1.0, 1.0]}, "loc": [0, 0, 2.0], "rigid": {"type": "passive"}},
                {"name": "block", "kind": "mesh", "mesh": {"prim": "box", "size": [1.0, 1.0, 1.0]}, "loc": [1.0, 0, 2.0], "rigid": {"type": "active", "mass": 1.0}},
                {"name": "bullet", "kind": "mesh", "mesh": {"prim": "sphere", "r": 0.3}, "loc": [1.0, -1.2, 2.0], "rigid": {"type": "active", "mass": 3.0, "vel": [0, 14.0, 0]}}
            ],
            "joints": [
                {"type": "fixed", "a": 0, "b": 1, "anchor_a": [0.5, 0, 0], "anchor_b": [-0.5, 0, 0], "break_impulse": 2.5}
            ]
        }"#).unwrap();
        let sim_hit = simulate(&hit_sc, &frames).unwrap();
        let breaks: Vec<&PhysicsEvent> = sim_hit.events.iter().filter(|e| e.kind == PhysicsEventKind::Break).collect();
        assert!(!breaks.is_empty(), "fast projectile should break the fixed joint, events={:?}", sim_hit.events);
        assert_eq!(breaks[0].object_a, 0);
        assert_eq!(breaks[0].object_b, 1);
        assert!(breaks[0].impulse > 2.5);
        let p_after = sim_hit.poses[&24].iter().find(|x| x.0 == 1).unwrap().1;
        assert!(p_after.y > 0.5 || p_after.z < 1.5, "detached block should fly away/fall: {p_after:?}");
    }
}
