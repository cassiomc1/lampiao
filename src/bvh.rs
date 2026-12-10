//! BVH (Biovision hierarchy) motion capture reader: builds an animation `Rig` that `retarget` can use as a
//! source (`"retarget": {"from": "walk.bvh"}`), so mocap drives a glTF skeleton through the same rest-pose
//! compensation as a GLB source.
//!
//! Conventions: BVH is Y-up (the rig root maps it to Lampião's Z-up, like a glTF); Euler angles are degrees,
//! composed in the order the `CHANNELS` line lists them (`Zrotation Xrotation Yrotation` → Rz·Rx·Ry); a joint
//! with position channels takes them as its local translation (the root, normally), the others keep `OFFSET`.
//! `End Site` blocks carry no motion and are skipped. A joint with position channels rests at its first-frame
//! position, so retarget moves the destination root by the motion relative to that frame. Units are whatever the file uses: retarget scales the
//! root motion by the ratio of skeleton sizes, so centimeter mocap drives a meter rig.

use crate::anim::{Anim, Chan, NodeRest, Path, Rig};
use anyhow::{bail, ensure, Context, Result};
use glam::{Quat, Vec3, Vec4};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Ch {
    Px,
    Py,
    Pz,
    Rx,
    Ry,
    Rz,
}

pub fn load(path: &str) -> Result<Rig> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    parse(&text).with_context(|| format!("{path}: invalid BVH"))
}

pub fn parse(text: &str) -> Result<Rig> {
    let mut tok = text.split_whitespace().peekable();
    ensure!(tok.next().map(|t| t.eq_ignore_ascii_case("HIERARCHY")) == Some(true), "missing HIERARCHY");
    let mut nodes: Vec<NodeRest> = Vec::new();
    let mut chans: Vec<(usize, Vec<Ch>)> = Vec::new();
    let mut stack: Vec<Option<usize>> = Vec::new(); // None = End Site
    let num = |t: Option<&str>| -> Result<f32> {
        let s = t.context("unexpected end of file")?;
        s.parse::<f32>().with_context(|| format!("expected a number, found \"{s}\""))
    };
    loop {
        let Some(t) = tok.next() else { bail!("missing MOTION") };
        match t.to_ascii_uppercase().as_str() {
            "ROOT" | "JOINT" => {
                let name = tok.next().context("joint without a name")?.to_string();
                ensure!(tok.next() == Some("{"), "expected {{ after {name}");
                let parent = stack.iter().rev().find_map(|x| *x);
                ensure!(t.eq_ignore_ascii_case("ROOT") || parent.is_some(), "JOINT {name} outside a ROOT");
                nodes.push(NodeRest { name, t: Vec3::ZERO, r: Quat::IDENTITY, s: Vec3::ONE, parent });
                stack.push(Some(nodes.len() - 1));
            }
            "END" => {
                ensure!(tok.next().map(|s| s.eq_ignore_ascii_case("Site")) == Some(true), "expected End Site");
                ensure!(tok.next() == Some("{"), "expected {{ after End Site");
                stack.push(None);
            }
            "OFFSET" => {
                let v = Vec3::new(num(tok.next())?, num(tok.next())?, num(tok.next())?);
                if let Some(Some(i)) = stack.last() {
                    nodes[*i].t = v;
                }
            }
            "CHANNELS" => {
                let n = num(tok.next())? as usize;
                let mut list = Vec::with_capacity(n);
                for _ in 0..n {
                    let c = tok.next().context("missing channel")?;
                    list.push(match c.to_ascii_lowercase().as_str() {
                        "xposition" => Ch::Px,
                        "yposition" => Ch::Py,
                        "zposition" => Ch::Pz,
                        "xrotation" => Ch::Rx,
                        "yrotation" => Ch::Ry,
                        "zrotation" => Ch::Rz,
                        other => bail!("unknown channel \"{other}\""),
                    });
                }
                let Some(Some(i)) = stack.last() else { bail!("CHANNELS outside a joint") };
                chans.push((*i, list));
            }
            "}" => {
                ensure!(stack.pop().is_some(), "unbalanced }}");
            }
            "MOTION" => break,
            other => bail!("unexpected \"{other}\" in HIERARCHY"),
        }
    }
    ensure!(stack.is_empty(), "unclosed joint block");
    ensure!(!nodes.is_empty(), "no joints");
    ensure!(tok.next().map(|t| t.eq_ignore_ascii_case("Frames:")) == Some(true), "expected Frames:");
    let frames = num(tok.next())? as usize;
    ensure!(tok.next().map(|t| t.eq_ignore_ascii_case("Frame")) == Some(true), "expected Frame Time:");
    ensure!(tok.next().map(|t| t.eq_ignore_ascii_case("Time:")) == Some(true), "expected Frame Time:");
    let dt = num(tok.next())?;
    ensure!(dt > 0.0, "Frame Time must be positive");
    let per: usize = chans.iter().map(|(_, c)| c.len()).sum();
    let vals: Vec<f32> = tok.map(|s| s.parse::<f32>().with_context(|| format!("bad motion value \"{s}\""))).collect::<Result<_>>()?;
    ensure!(vals.len() >= frames * per, "MOTION has {} values, {frames} frames × {per} channels need {}", vals.len(), frames * per);

    let times: Vec<f32> = (0..frames).map(|f| f as f32 * dt).collect();
    let mut out = Vec::new();
    let mut col = 0usize;
    for (node, list) in &chans {
        let mut rot = Vec::with_capacity(frames);
        let mut pos = Vec::with_capacity(frames);
        let has_pos = list.iter().any(|c| matches!(c, Ch::Px | Ch::Py | Ch::Pz));
        let has_rot = list.iter().any(|c| matches!(c, Ch::Rx | Ch::Ry | Ch::Rz));
        for f in 0..frames {
            let row = &vals[f * per + col..f * per + col + list.len()];
            let mut q = Quat::IDENTITY;
            let mut p = nodes[*node].t;
            for (c, &v) in list.iter().zip(row) {
                let a = v.to_radians();
                match c {
                    Ch::Rx => q *= Quat::from_rotation_x(a),
                    Ch::Ry => q *= Quat::from_rotation_y(a),
                    Ch::Rz => q *= Quat::from_rotation_z(a),
                    Ch::Px => p.x = v,
                    Ch::Py => p.y = v,
                    Ch::Pz => p.z = v,
                }
            }
            rot.push(Vec4::from(q.normalize()));
            pos.push(p.extend(0.0));
        }
        col += list.len();
        // the rest pose takes the first frame's position: BVH roots usually sit at OFFSET 0 with their real height
        // in the motion, and retarget measures root motion from the rest position
        if has_pos {
            if let Some(p0) = pos.first() {
                nodes[*node].t = p0.truncate();
            }
        }
        if has_rot {
            out.push(Chan { node: *node, path: Path::R, times: times.clone(), vals: rot, wvals: Vec::new(), step: false });
        }
        if has_pos {
            out.push(Chan { node: *node, path: Path::T, times: times.clone(), vals: pos, wvals: Vec::new(), step: false });
        }
    }
    let order: Vec<usize> = (0..nodes.len()).collect(); // parents are always declared before their children
    let dur = times.last().copied().unwrap_or(0.0);
    Ok(Rig {
        nodes,
        order,
        skins: Vec::new(),
        anims: vec![Anim { name: "bvh".into(), chans: out, dur }],
        prims: Vec::new(),
        root: crate::geom::y_to_z(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::Over;

    pub const SAMPLE: &str = "HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT LeftUpLeg
  {
    OFFSET 10 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftLeg
    {
      OFFSET 0 -40 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 0 -40 0
      }
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.5
0 90 0 0 0 0 0 0 0 0 0 0
0 90 20 0 0 0 0 90 0 0 0 0
";

    #[test]
    fn parses_hierarchy_and_motion() {
        let r = parse(SAMPLE).unwrap();
        assert_eq!(r.nodes.len(), 3);
        assert_eq!(r.nodes[2].parent, Some(1));
        assert_eq!(r.nodes[1].t, Vec3::new(10.0, 0.0, 0.0));
        assert!((r.anims[0].dur - 0.5).abs() < 1e-6);
        // root: position + rotation channels; the two joints: rotation only
        assert_eq!(r.anims[0].chans.len(), 4);
    }

    #[test]
    fn y_up_root_moves_along_world_z_and_x_rotation_swings_the_leg() {
        let r = parse(SAMPLE).unwrap();
        let (g0, _) = r.pose(Some(0), 0.0, false, &Over::default());
        let (g1, _) = r.pose(Some(0), 0.5, false, &Over::default());
        // BVH Y (up) → world Z; Z (forward) → world −Y
        let hips0 = g0[0].w_axis.truncate();
        assert!((hips0 - Vec3::new(0.0, 0.0, 90.0)).length() < 1e-3, "{hips0}");
        assert_eq!(r.nodes[0].t, Vec3::new(0.0, 90.0, 0.0), "rest = first frame");
        let hips1 = g1[0].w_axis.truncate();
        assert!((hips1 - Vec3::new(0.0, -20.0, 90.0)).length() < 1e-3, "{hips1}");
        // 90° about X at the hip: the knee swings from below the hip to BVH −Z, which is world +Y
        let knee0 = g0[2].w_axis.truncate() - g0[1].w_axis.truncate();
        let knee1 = g1[2].w_axis.truncate() - g1[1].w_axis.truncate();
        assert!((knee0 - Vec3::new(0.0, 0.0, -40.0)).length() < 1e-3, "{knee0}");
        assert!((knee1 - Vec3::new(0.0, 40.0, 0.0)).length() < 1e-3, "{knee1}");
    }

    #[test]
    fn retargets_onto_a_meter_rig_with_other_names() {
        let src = parse(SAMPLE).unwrap();
        // glTF-style destination: Y-up nodes in meters under the Y→Z root, VRM-like names
        let node = |name: &str, t: Vec3, parent| NodeRest { name: name.into(), t, r: Quat::IDENTITY, s: Vec3::ONE, parent };
        let dst = Rig {
            nodes: vec![
                node("hips", Vec3::new(0.0, 0.9, 0.0), None),
                node("leftUpperLeg", Vec3::new(0.1, 0.0, 0.0), Some(0)),
                node("leftLowerLeg", Vec3::new(0.0, -0.4, 0.0), Some(1)),
            ],
            order: vec![0, 1, 2],
            skins: Vec::new(),
            anims: Vec::new(),
            prims: Vec::new(),
            root: crate::geom::y_to_z(),
        };
        let an = crate::anim::retarget_anim(&src, 0, &dst, Some("auto"), &Default::default(), true).unwrap();
        let (g, _) = dst.pose_full(None, 0.5, false, &Over::default(), &[], &[an], &[]);
        // root moved 20 cm along BVH +Z = 0.2 m along world −Y; height unchanged
        let hips = g[0].w_axis.truncate();
        assert!((hips - Vec3::new(0.0, -0.2, 0.9)).length() < 1e-3, "{hips}");
        // the same take starting far from the origin moves the rig by the same amount
        let far_text = SAMPLE.replace("0 90 0 0 0 0 0 0 0 0 0 0\n0 90 20", "300 90 200 0 0 0 0 0 0 0 0 0\n300 90 220");
        assert_ne!(far_text, SAMPLE);
        let far = parse(&far_text).unwrap();
        let an2 = crate::anim::retarget_anim(&far, 0, &dst, Some("auto"), &Default::default(), true).unwrap();
        let (g2, _) = dst.pose_full(None, 0.5, false, &Over::default(), &[], &[an2], &[]);
        let hips2 = g2[0].w_axis.truncate();
        assert!((hips2 - Vec3::new(0.0, -0.2, 0.9)).length() < 1e-3, "start-independent: {hips2}");
        // the leg swung like the source: the knee points along world +Y
        let shin = (g[2].w_axis.truncate() - g[1].w_axis.truncate()).normalize();
        assert!(shin.dot(Vec3::Y) > 0.999, "{shin}");
    }

    #[test]
    fn rejects_short_motion_and_bad_channels() {
        let short = SAMPLE.replace("Frames: 2", "Frames: 3");
        assert!(format!("{:#}", parse(&short).err().unwrap()).contains("need"));
        let bad = SAMPLE.replacen("Zrotation", "Wrotation", 1);
        assert!(format!("{:#}", parse(&bad).err().unwrap()).contains("unknown channel"));
    }
}
