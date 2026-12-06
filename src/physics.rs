//! Física de corpo rígido (rapier3d), pré-calculada no carregamento: mesmo resultado em qualquer --only/--every.
use crate::scene::{Frame, Kind, Prim, Scene};
use glam::{EulerRot, Quat, Vec3};
use rapier3d::na::{Quaternion, Translation3, UnitQuaternion};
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
    Some(match mesh {
        Prim::Box { size } => (SharedShape::cuboid(size[0] * s.x / 2.0, size[1] * s.y / 2.0, size[2] * s.z / 2.0), iso(None)),
        Prim::Plane { size } => {
            // placa fina com o topo no plano
            let t = 0.05;
            (SharedShape::cuboid(size[0] * s.x / 2.0, size[1] * s.y / 2.0, t), Isometry::translation(0.0, 0.0, -t))
        }
        Prim::Sphere { r, .. } => (SharedShape::ball(r * s.max_element()), iso(None)),
        Prim::Raw { .. } | Prim::Obj { .. } | Prim::Ply { .. } | Prim::Stl { .. } => return None,
        Prim::Cyl { r, r2, h, .. } => {
            // cilindro do rapier é em Y; o nosso é em Z
            let rr = r.max(r2.unwrap_or(*r)) * s.x.max(s.y);
            (SharedShape::cylinder(h * s.z / 2.0, rr), iso(Some(UnitQuaternion::from_axis_angle(&Vector::x_axis(), std::f32::consts::FRAC_PI_2))))
        }
    })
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
        let q = Quat::from_euler(EulerRot::ZYX, o.rot[2], o.rot[1], o.rot[0]);
        let pos = Isometry::from_parts(Translation3::new(o.loc[0], o.loc[1], o.loc[2]), UnitQuaternion::from_quaternion(Quaternion::new(q.w, q.x, q.y, q.z)));
        let dynamic = b.kind != "passive";
        let rb = if dynamic { RigidBodyBuilder::dynamic() } else { RigidBodyBuilder::fixed() }
            .position(pos)
            .linvel(vector![b.vel[0], b.vel[1], b.vel[2]])
            .angvel(vector![b.spin[0], b.spin[1], b.spin[2]])
            .ccd_enabled(dynamic)
            .build();
        let h = bodies.insert(rb);
        let col = ColliderBuilder::new(sh).position(off).restitution(b.bounce).friction(b.friction).density(b.mass.max(1e-3) / 1.0).build();
        colliders.insert_with_parent(col, h, &mut bodies);
        if dynamic {
            handles.push((i, h));
            active.push(i);
        }
    }
    let gravity = vector![0.0, 0.0, -9.81 * sc.post.gravity];
    let sub = 4.0;
    let params = IntegrationParameters { dt: 1.0 / (sc.fps * sub), ..Default::default() };
    let mut pipe = PhysicsPipeline::new();
    let mut islands = IslandManager::new();
    let mut broad = DefaultBroadPhase::new();
    let mut narrow = NarrowPhase::new();
    let mut ij = ImpulseJointSet::new();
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
            pipe.step(&gravity, &params, &mut islands, &mut broad, &mut narrow, &mut bodies, &mut colliders, &mut ij, &mut mj, &mut ccd, Some(&mut qp), &(), &());
            now += params.dt;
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
