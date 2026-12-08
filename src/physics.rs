//! Física de corpo rígido (rapier3d), pré-calculada no carregamento: mesmo resultado em qualquer --only/--every.
//! Suporta corpos `active` (dinâmicos), `passive` (estáticos) e `kinematic` (animados), e juntas
//! (`fixed`, `revolute`, `spherical`, `prismatic`).
use crate::scene::{Frame, Kind, Prim, Scene};
use glam::{EulerRot, Quat, Vec3};
use rapier3d::na::{Quaternion, Translation3, Unit, UnitQuaternion};
use rapier3d::prelude::*;
use std::collections::HashMap;

/// pose (posição, Euler XYZ) de cada corpo ativo por quadro (`f`)
pub struct Sim {
    pub poses: HashMap<i64, Vec<(usize, Vec3, Vec3)>>,
    pub active: Vec<usize>,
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
            // placa fina com o topo no plano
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
        Prim::Raw { .. } | Prim::Obj { .. } | Prim::Ply { .. } | Prim::Stl { .. } | Prim::Usda { .. } | Prim::Fbx { .. } => return None,
        Prim::Cyl { r, r2, h, .. } => {
            // cilindro do rapier é em Y; o nosso é em Z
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

/// Linha do tempo (t, loc, rot) de cada corpo cinemático a partir dos quadros.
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
    for &i in &ids {
        let o = &sc.objects[i];
        let b = o.rigid.as_ref().unwrap();
        if o.parent.is_some() {
            eprintln!("{{\"ev\":\"warn\",\"msg\":\"física: objeto {} tem pai; use corpos sem pai\"}}", o.name);
            continue;
        }
        let Some((sh, off)) = shape(sc, i) else {
            eprintln!("{{\"ev\":\"warn\",\"msg\":\"física: objeto {} sem forma (dê rigid.size ou rigid.radius)\"}}", o.name);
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
        let col = ColliderBuilder::new(sh).position(off).restitution(b.bounce).friction(b.friction).density(b.mass.max(1e-3) / 1.0).build();
        colliders.insert_with_parent(col, h, &mut bodies);
        if is_active {
            handles.push((i, h));
            active.push(i);
        } else if is_kin {
            kin_handles.push((i, h));
        }
    }
    let kin_ids: Vec<usize> = kin_handles.iter().map(|&(i, _)| i).collect();
    let kin_tr = kinematic_tracks(sc, frames, &kin_ids);

    let mut ij = ImpulseJointSet::new();
    for j in &sc.joints {
        let (Some(&ha), Some(&hb)) = (by_obj.get(&j.a), by_obj.get(&j.b)) else {
            eprintln!("{{\"ev\":\"warn\",\"msg\":\"física: junta ({} ↔ {}) precisa de dois corpos rígidos\"}}", j.a, j.b);
            continue;
        };
        let aa = point![j.anchor_a[0], j.anchor_a[1], j.anchor_a[2]];
        let ab = point![j.anchor_b[0], j.anchor_b[1], j.anchor_b[2]];
        let ax_v = vector![j.axis[0], j.axis[1], j.axis[2]];
        let ax = Unit::try_new(ax_v, 1e-6).unwrap_or_else(Vector::z_axis);
        let mut joint: GenericJoint = match j.kind.as_str() {
            "fixed" => FixedJointBuilder::new().local_anchor1(aa).local_anchor2(ab).build().into(),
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
                eprintln!("{{\"ev\":\"warn\",\"msg\":\"física: tipo de junta desconhecido {}\"}}", other);
                continue;
            }
        };
        joint.set_contacts_enabled(false);
        ij.insert(ha, hb, joint, true);
    }

    let gravity = vector![0.0, 0.0, -9.81 * sc.post.gravity];
    let sub = 4.0;
    let params = IntegrationParameters { dt: 1.0 / (sc.fps * sub), ..Default::default() };
    let mut pipe = PhysicsPipeline::new();
    let mut islands = IslandManager::new();
    let mut broad = DefaultBroadPhase::new();
    let mut narrow = NarrowPhase::new();
    let mut mj = MultibodyJointSet::new();
    let mut ccd = CCDSolver::new();
    let mut qp = QueryPipeline::new();
    let mut fs: Vec<(i64, f32)> = frames.iter().map(|f| (f.f, f.t.unwrap_or(f.f as f32 / sc.fps))).collect();
    fs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let t0 = fs.first().map(|x| x.1).unwrap_or(0.0);
    let mut now = t0;
    let mut poses = HashMap::new();
    for (f, t) in fs {
        while now + params.dt * 0.5 < t {
            let next_t = now + params.dt;
            for &(ki, kh) in &kin_handles {
                if let Some(tr) = kin_tr.get(&ki) {
                    let (l, r) = sample_track(tr, next_t);
                    bodies[kh].set_next_kinematic_position(to_iso(l, r));
                }
            }
            pipe.step(&gravity, &params, &mut islands, &mut broad, &mut narrow, &mut bodies, &mut colliders, &mut ij, &mut mj, &mut ccd, Some(&mut qp), &(), &());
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
    Some(Sim { poses, active })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pendulo_revolute_balanca_sem_cair() {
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
        // manteve distância ~1.0 do pivô (0,0,2) e caiu abaixo de z=2
        let dist = (p - Vec3::new(0.0, 0.0, 2.0)).length();
        assert!((dist - 1.0).abs() < 0.08, "dist={dist}");
        assert!(p.z < 1.8, "z={}", p.z);
    }

    #[test]
    fn corpo_kinematic_empurra_ativo() {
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
        assert!(p.x > 0.6, "bola deveria ser empurrada para +x, ficou em {}", p.x);
    }
}
