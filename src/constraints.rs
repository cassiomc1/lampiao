//! Restrições (Constraints, item 2.2 do PLANO) avaliadas por quadro em ordem topológica após parenting.

use crate::pathcurve::PathCurve;
use glam::{EulerRot, Mat3, Mat4, Quat, Vec3};
use serde::Deserialize;

fn d_one() -> f32 { 1.0 }
fn d_axes() -> [bool; 3] { [true, true, true] }
fn d_track() -> String { "-z".into() }
fn d_up() -> String { "y".into() }
fn d_fwd() -> String { "+x".into() }
fn d_floor_axis() -> String { "+z".into() }
fn d_dist_mode() -> String { "inside".into() }

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Constraint {
    CopyLocation {
        target: usize,
        #[serde(default = "d_axes")]
        axes: [bool; 3],
        #[serde(default)]
        offset: bool,
        #[serde(default = "d_one")]
        influence: f32,
    },
    CopyRotation {
        target: usize,
        #[serde(default = "d_axes")]
        axes: [bool; 3],
        #[serde(default = "d_one")]
        influence: f32,
    },
    CopyScale {
        target: usize,
        #[serde(default = "d_axes")]
        axes: [bool; 3],
        #[serde(default = "d_one")]
        influence: f32,
    },
    CopyTransforms {
        target: usize,
        #[serde(default = "d_one")]
        influence: f32,
    },
    LimitLocation {
        min_x: Option<f32>, max_x: Option<f32>,
        min_y: Option<f32>, max_y: Option<f32>,
        min_z: Option<f32>, max_z: Option<f32>,
        #[serde(default = "d_one")]
        influence: f32,
    },
    LimitRotation {
        min_x: Option<f32>, max_x: Option<f32>,
        min_y: Option<f32>, max_y: Option<f32>,
        min_z: Option<f32>, max_z: Option<f32>,
        #[serde(default = "d_one")]
        influence: f32,
    },
    LimitScale {
        min_x: Option<f32>, max_x: Option<f32>,
        min_y: Option<f32>, max_y: Option<f32>,
        min_z: Option<f32>, max_z: Option<f32>,
        #[serde(default = "d_one")]
        influence: f32,
    },
    LimitDistance {
        target: usize,
        distance: f32,
        /// "inside" | "outside" | "on_surface"
        #[serde(default = "d_dist_mode")]
        mode: String,
        #[serde(default = "d_one")]
        influence: f32,
    },
    TrackTo {
        target: usize,
        #[serde(default = "d_track")]
        track_axis: String,
        #[serde(default = "d_up")]
        up_axis: String,
        #[serde(default = "d_one")]
        influence: f32,
    },
    DampedTrack {
        target: usize,
        #[serde(default = "d_track")]
        track_axis: String,
        #[serde(default = "d_one")]
        influence: f32,
    },
    FollowPath {
        target: usize,
        /// posição ao longo da curva (0..1); sobrescrita por `path_offset` quando animado
        #[serde(default)]
        offset: f32,
        #[serde(default)]
        follow_curve: bool,
        #[serde(default = "d_fwd")]
        forward_axis: String,
        #[serde(default = "d_up")]
        up_axis: String,
        #[serde(default = "d_one")]
        influence: f32,
    },
    ChildOf {
        target: usize,
        #[serde(default = "d_one")]
        influence: f32,
    },
    Floor {
        target: usize,
        #[serde(default)]
        offset: f32,
        #[serde(default = "d_floor_axis")]
        axis: String,
        #[serde(default = "d_one")]
        influence: f32,
    },
    ClampTo {
        target: usize,
        #[serde(default = "d_one")]
        influence: f32,
    },
    StretchTo {
        target: usize,
        #[serde(default = "d_one")]
        rest_length: f32,
        #[serde(default = "d_one")]
        influence: f32,
    },
}

impl Constraint {
    pub fn target(&self) -> Option<usize> {
        match self {
            Constraint::CopyLocation { target, .. }
            | Constraint::CopyRotation { target, .. }
            | Constraint::CopyScale { target, .. }
            | Constraint::CopyTransforms { target, .. }
            | Constraint::LimitDistance { target, .. }
            | Constraint::TrackTo { target, .. }
            | Constraint::DampedTrack { target, .. }
            | Constraint::FollowPath { target, .. }
            | Constraint::ChildOf { target, .. }
            | Constraint::Floor { target, .. }
            | Constraint::ClampTo { target, .. }
            | Constraint::StretchTo { target, .. } => Some(*target),
            Constraint::LimitLocation { .. } | Constraint::LimitRotation { .. } | Constraint::LimitScale { .. } => None,
        }
    }
}

/// Ordem topológica combinando `parent` + `constraints[*].target`. Erro claro se houver ciclo ou alvo inválido.
pub fn dep_order(n: usize, parents: &[Option<usize>], constraints: &[&[Constraint]]) -> anyhow::Result<Vec<usize>> {
    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        if let Some(p) = parents[i] {
            anyhow::ensure!(p < n, "objeto {i}: parent {p} fora do intervalo (0..{n})");
            deps[i].push(p);
        }
        for c in constraints[i] {
            if let Some(t) = c.target() {
                anyhow::ensure!(t < n, "objeto {i}: constraint target {t} fora do intervalo (0..{n})");
                if !deps[i].contains(&t) {
                    deps[i].push(t);
                }
            }
        }
    }
    let mut state = vec![0u8; n]; // 0 = não visitado, 1 = visitando, 2 = pronto
    let mut order = Vec::with_capacity(n);
    fn dfs(u: usize, deps: &[Vec<usize>], state: &mut [u8], order: &mut Vec<usize>) -> anyhow::Result<()> {
        state[u] = 1;
        for &d in &deps[u] {
            if state[d] == 1 {
                anyhow::bail!("ciclo de dependência entre objetos {u} e {d} (parent/constraints)");
            }
            if state[d] == 0 {
                dfs(d, deps, state, order)?;
            }
        }
        state[u] = 2;
        order.push(u);
        Ok(())
    }
    for i in 0..n {
        if state[i] == 0 {
            dfs(i, &deps, &mut state, &mut order)?;
        }
    }
    Ok(order)
}

fn axis_vec(s: &str) -> Vec3 {
    match s.to_ascii_lowercase().as_str() {
        "x" | "+x" => Vec3::X,
        "-x" => -Vec3::X,
        "y" | "+y" => Vec3::Y,
        "-y" => -Vec3::Y,
        "z" | "+z" => Vec3::Z,
        "-z" => -Vec3::Z,
        _ => Vec3::Z,
    }
}

fn basis_from_track(dir: Vec3, track: &str, up_name: &str) -> Quat {
    let fwd = dir.normalize_or_zero();
    if fwd.length_squared() < 1e-8 {
        return Quat::IDENTITY;
    }
    let world_up = if fwd.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
    let right = fwd.cross(world_up).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();
    // mapeia os eixos locais (track -> fwd, up -> up) para a matriz de rotação
    let t_ax = axis_vec(track);
    let mut u_ax = axis_vec(up_name);
    if t_ax.dot(u_ax).abs() > 0.9 {
        u_ax = if t_ax.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
    }
    let s_ax = t_ax.cross(u_ax).normalize_or_zero();
    let u_ax = s_ax.cross(t_ax).normalize_or_zero();
    let local_m = Mat3::from_cols(t_ax, u_ax, s_ax);
    let world_m = Mat3::from_cols(fwd, up, fwd.cross(up).normalize_or_zero());
    Quat::from_mat3(&(world_m * local_m.transpose()))
}

fn clamp_opt(v: f32, mn: Option<f32>, mx: Option<f32>) -> f32 {
    let v = mn.map(|a| v.max(a)).unwrap_or(v);
    mx.map(|b| v.min(b)).unwrap_or(v)
}

/// Aplica a lista de constraints de um objeto sobre sua matriz `world[i]` (já após parenting).
pub fn apply_constraints(
    m: Mat4,
    cs: &[Constraint],
    world: &[Mat4],
    curves: &[Option<PathCurve>],
    path_offset_override: Option<f32>,
) -> Mat4 {
    let mut cur = m;
    for c in cs {
        let (sc, rot, tr) = cur.to_scale_rotation_translation();
        match c {
            Constraint::CopyLocation { target, axes, offset, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                if inf <= 0.0 { continue; }
                let (_, _, tt) = world[*target].to_scale_rotation_translation();
                let mut nt = tr;
                if axes[0] { nt.x = if *offset { tr.x + tt.x } else { tt.x }; }
                if axes[1] { nt.y = if *offset { tr.y + tt.y } else { tt.y }; }
                if axes[2] { nt.z = if *offset { tr.z + tt.z } else { tt.z }; }
                cur = Mat4::from_scale_rotation_translation(sc, rot, tr.lerp(nt, inf));
            }
            Constraint::CopyRotation { target, axes, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                if inf <= 0.0 { continue; }
                let (_, trt, _) = world[*target].to_scale_rotation_translation();
                let nr = if axes[0] && axes[1] && axes[2] {
                    trt
                } else {
                    let (ez, ey, ex) = rot.to_euler(EulerRot::ZYX);
                    let (tz, ty, tx) = trt.to_euler(EulerRot::ZYX);
                    Quat::from_euler(EulerRot::ZYX, if axes[2] { tz } else { ez }, if axes[1] { ty } else { ey }, if axes[0] { tx } else { ex })
                };
                cur = Mat4::from_scale_rotation_translation(sc, rot.slerp(nr, inf), tr);
            }
            Constraint::CopyScale { target, axes, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                if inf <= 0.0 { continue; }
                let (ts, _, _) = world[*target].to_scale_rotation_translation();
                let ns = Vec3::new(if axes[0] { ts.x } else { sc.x }, if axes[1] { ts.y } else { sc.y }, if axes[2] { ts.z } else { sc.z });
                cur = Mat4::from_scale_rotation_translation(sc.lerp(ns, inf), rot, tr);
            }
            Constraint::CopyTransforms { target, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                if inf <= 0.0 { continue; }
                let (ts, trt, tt) = world[*target].to_scale_rotation_translation();
                cur = Mat4::from_scale_rotation_translation(sc.lerp(ts, inf), rot.slerp(trt, inf), tr.lerp(tt, inf));
            }
            Constraint::LimitLocation { min_x, max_x, min_y, max_y, min_z, max_z, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                let nt = Vec3::new(clamp_opt(tr.x, *min_x, *max_x), clamp_opt(tr.y, *min_y, *max_y), clamp_opt(tr.z, *min_z, *max_z));
                cur = Mat4::from_scale_rotation_translation(sc, rot, tr.lerp(nt, inf));
            }
            Constraint::LimitRotation { min_x, max_x, min_y, max_y, min_z, max_z, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                let (ez, ey, ex) = rot.to_euler(EulerRot::ZYX);
                let nr = Quat::from_euler(EulerRot::ZYX, clamp_opt(ez, *min_z, *max_z), clamp_opt(ey, *min_y, *max_y), clamp_opt(ex, *min_x, *max_x));
                cur = Mat4::from_scale_rotation_translation(sc, rot.slerp(nr, inf), tr);
            }
            Constraint::LimitScale { min_x, max_x, min_y, max_y, min_z, max_z, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                let ns = Vec3::new(clamp_opt(sc.x, *min_x, *max_x), clamp_opt(sc.y, *min_y, *max_y), clamp_opt(sc.z, *min_z, *max_z));
                cur = Mat4::from_scale_rotation_translation(sc.lerp(ns, inf), rot, tr);
            }
            Constraint::LimitDistance { target, distance, mode, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                let (_, _, tt) = world[*target].to_scale_rotation_translation();
                let d = tr - tt;
                let len = d.length();
                let dist = distance.max(0.0);
                let nt = match mode.as_str() {
                    "outside" if len < dist => tt + if len > 1e-6 { d / len * dist } else { Vec3::X * dist },
                    "on_surface" => tt + if len > 1e-6 { d / len * dist } else { Vec3::X * dist },
                    _ if len > dist => tt + d / len * dist,
                    _ => tr,
                };
                cur = Mat4::from_scale_rotation_translation(sc, rot, tr.lerp(nt, inf));
            }
            Constraint::TrackTo { target, track_axis, up_axis, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                let (_, _, tt) = world[*target].to_scale_rotation_translation();
                let nr = basis_from_track(tt - tr, track_axis, up_axis);
                cur = Mat4::from_scale_rotation_translation(sc, rot.slerp(nr, inf), tr);
            }
            Constraint::DampedTrack { target, track_axis, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                let (_, _, tt) = world[*target].to_scale_rotation_translation();
                let to_t = (tt - tr).normalize_or_zero();
                if to_t.length_squared() > 1e-8 {
                    let cur_ax = (rot * axis_vec(track_axis)).normalize_or_zero();
                    let dq = Quat::from_rotation_arc(cur_ax, to_t);
                    cur = Mat4::from_scale_rotation_translation(sc, rot.slerp(dq * rot, inf), tr);
                }
            }
            Constraint::FollowPath { target, offset, follow_curve, forward_axis, up_axis, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                if let Some(Some(curve)) = curves.get(*target) {
                    let u = path_offset_override.unwrap_or(*offset);
                    let smp = curve.sample_factor(u);
                    let wm = world[*target];
                    let wp = wm.transform_point3(smp.pos);
                    let nr = if *follow_curve {
                        let wt = wm.transform_vector3(smp.tangent).normalize_or_zero();
                        basis_from_track(wt, forward_axis, up_axis)
                    } else {
                        rot
                    };
                    cur = Mat4::from_scale_rotation_translation(sc, rot.slerp(nr, inf), tr.lerp(wp, inf));
                }
            }
            Constraint::ChildOf { target, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                let combined = world[*target] * cur;
                let (cs_, cr, ct) = combined.to_scale_rotation_translation();
                cur = Mat4::from_scale_rotation_translation(sc.lerp(cs_, inf), rot.slerp(cr, inf), tr.lerp(ct, inf));
            }
            Constraint::Floor { target, offset, axis, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                let (_, _, tt) = world[*target].to_scale_rotation_translation();
                let mut nt = tr;
                match axis.to_ascii_lowercase().as_str() {
                    "+z" | "z" => nt.z = tr.z.max(tt.z + offset),
                    "-z" => nt.z = tr.z.min(tt.z - offset),
                    "+x" | "x" => nt.x = tr.x.max(tt.x + offset),
                    "-x" => nt.x = tr.x.min(tt.x - offset),
                    "+y" | "y" => nt.y = tr.y.max(tt.y + offset),
                    "-y" => nt.y = tr.y.min(tt.y - offset),
                    _ => nt.z = tr.z.max(tt.z + offset),
                }
                cur = Mat4::from_scale_rotation_translation(sc, rot, tr.lerp(nt, inf));
            }
            Constraint::ClampTo { target, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                if let Some(Some(curve)) = curves.get(*target) {
                    let wm = world[*target];
                    let lp = wm.inverse().transform_point3(tr);
                    let smp = curve.closest_point(lp);
                    let wp = wm.transform_point3(smp.pos);
                    cur = Mat4::from_scale_rotation_translation(sc, rot, tr.lerp(wp, inf));
                }
            }
            Constraint::StretchTo { target, rest_length, influence } => {
                let inf = influence.clamp(0.0, 1.0);
                let (_, _, tt) = world[*target].to_scale_rotation_translation();
                let d = tt - tr;
                let len = d.length();
                if len > 1e-6 {
                    let nr = basis_from_track(d, "+y", "z");
                    let ratio = (len / rest_length.max(1e-4)).max(1e-3);
                    let inv_s = ratio.recip().sqrt();
                    let ns = Vec3::new(sc.x * inv_s, sc.y * ratio, sc.z * inv_s);
                    cur = Mat4::from_scale_rotation_translation(sc.lerp(ns, inf), rot.slerp(nr, inf), tr);
                }
            }
        }
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pathcurve::CurvePtIn;

    #[test]
    fn ciclo_de_constraints_da_erro() {
        let c0 = vec![Constraint::CopyLocation { target: 1, axes: [true; 3], offset: false, influence: 1.0 }];
        let c1 = vec![Constraint::CopyLocation { target: 0, axes: [true; 3], offset: false, influence: 1.0 }];
        assert!(dep_order(2, &[None, None], &[&c0, &c1]).is_err());
    }

    #[test]
    fn follow_path_e_track_to_funcionam() {
        let curve = PathCurve::from_input(&[CurvePtIn::Simple([0.0, 0.0, 0.0]), CurvePtIn::Simple([4.0, 0.0, 0.0])], false, 16).unwrap();
        let curves = vec![Some(curve), None];
        let world = vec![Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0)), Mat4::IDENTITY];
        let fp = vec![Constraint::FollowPath { target: 0, offset: 0.5, follow_curve: true, forward_axis: "+x".into(), up_axis: "z".into(), influence: 1.0 }];
        let m = apply_constraints(Mat4::IDENTITY, &fp, &world, &curves, None);
        let (_, _, pos) = m.to_scale_rotation_translation();
        assert!((pos - Vec3::new(2.0, 2.0, 0.0)).length() < 1e-2, "pos={pos}");

        // Floor impede de cair abaixo de z = 0.5
        let fl = vec![Constraint::Floor { target: 0, offset: 0.5, axis: "+z".into(), influence: 1.0 }];
        let m2 = apply_constraints(Mat4::from_translation(Vec3::new(0.0, 0.0, -3.0)), &fl, &world, &curves, None);
        assert!((m2.w_axis.z - 0.5).abs() < 1e-5);
    }
}
