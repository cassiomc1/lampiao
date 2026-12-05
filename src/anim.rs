//! Esqueleto e animação de GLB: pose dos nós no tempo t (TRS com interpolação) e skinning na CPU.
use crate::geom::Vertex;
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};

#[derive(Clone)]
pub struct NodeRest {
    pub name: String,
    pub t: Vec3,
    pub r: Quat,
    pub s: Vec3,
    pub parent: Option<usize>,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Path {
    T,
    R,
    S,
    W,
}

#[derive(Clone)]
pub struct Chan {
    pub node: usize,
    pub path: Path,
    pub times: Vec<f32>,
    pub vals: Vec<Vec4>,
    /// pesos de morph por chave (Path::W)
    pub wvals: Vec<Vec<f32>>,
    pub step: bool,
}

#[derive(Clone)]
pub struct Anim {
    pub name: String,
    pub chans: Vec<Chan>,
    pub dur: f32,
}

#[derive(Clone)]
pub struct Skin {
    pub joints: Vec<usize>,
    pub ibm: Vec<Mat4>,
}

/// Primitiva no espaço do próprio nó (ou do esqueleto, se tem skin), com os pesos.
#[derive(Clone)]
pub struct RigPrim {
    pub node: usize,
    pub skin: Option<usize>,
    pub verts: Vec<Vertex>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    /// deslocamentos de posição/normal de cada morph target
    pub morph_pos: Vec<Vec<[f32; 3]>>,
    pub morph_nrm: Vec<Vec<[f32; 3]>>,
    /// pesos padrão da malha e nomes dos alvos (extras.targetNames, como o exportador do Blender grava)
    pub morph_default: Vec<f32>,
    pub morph_names: Vec<String>,
}

/// Pose extra por quadro: ossos (por nome do nó) e pesos de morph (por nome ou índice).
#[derive(Default, Clone)]
pub struct Over {
    pub bones: std::collections::HashMap<String, (Vec3, Vec3, Option<Vec3>)>,
    pub morph: std::collections::HashMap<String, f32>,
}

#[derive(Clone)]
pub struct Rig {
    pub nodes: Vec<NodeRest>,
    pub order: Vec<usize>,
    pub skins: Vec<Skin>,
    pub anims: Vec<Anim>,
    pub prims: Vec<RigPrim>,
    pub root: Mat4,
}

fn sample_w(c: &Chan, t: f32) -> Vec<f32> {
    let n = c.times.len();
    if n == 0 || c.wvals.is_empty() {
        return Vec::new();
    }
    if t <= c.times[0] {
        return c.wvals[0].clone();
    }
    if t >= c.times[n - 1] {
        return c.wvals[n - 1].clone();
    }
    let k = c.times.partition_point(|&x| x <= t).max(1) - 1;
    let (t0, t1) = (c.times[k], c.times[k + 1]);
    let u = if c.step || t1 <= t0 { 0.0 } else { (t - t0) / (t1 - t0) };
    c.wvals[k].iter().zip(&c.wvals[k + 1]).map(|(a, b)| a + (b - a) * u).collect()
}

fn sample(c: &Chan, t: f32) -> Vec4 {
    let n = c.times.len();
    if n == 0 {
        return Vec4::ZERO;
    }
    if t <= c.times[0] {
        return c.vals[0];
    }
    if t >= c.times[n - 1] {
        return c.vals[n - 1];
    }
    let k = c.times.partition_point(|&x| x <= t).max(1) - 1;
    let (t0, t1) = (c.times[k], c.times[k + 1]);
    let u = if c.step || t1 <= t0 { 0.0 } else { (t - t0) / (t1 - t0) };
    let (a, b) = (c.vals[k], c.vals[k + 1]);
    if c.path == Path::R {
        let q = Quat::from_vec4(a).normalize().slerp(Quat::from_vec4(b).normalize(), u);
        return Vec4::from(q);
    }
    a.lerp(b, u)
}

impl Rig {
    pub fn find(&self, name: &str) -> Option<usize> {
        if let Ok(i) = name.parse::<usize>() {
            if i < self.anims.len() {
                return Some(i);
            }
        }
        self.anims.iter().position(|a| a.name == name).or_else(|| self.anims.iter().position(|a| a.name.contains(name)))
    }

    /// Matrizes globais de todos os nós (já com Y-up → Z-up) na animação `a` no tempo t (s, em laço).
    /// Devolve as matrizes globais e os pesos de morph animados por nó.
    pub fn pose(&self, a: Option<usize>, t: f32, looped: bool, ov: &Over) -> (Vec<Mat4>, Vec<Option<Vec<f32>>>) {
        let mut trs: Vec<(Vec3, Quat, Vec3)> = self.nodes.iter().map(|n| (n.t, n.r, n.s)).collect();
        let mut wts: Vec<Option<Vec<f32>>> = vec![None; self.nodes.len()];
        if let Some(an) = a.and_then(|i| self.anims.get(i)) {
            let tt = if an.dur > 0.0 { if looped { t.rem_euclid(an.dur) } else { t.clamp(0.0, an.dur) } } else { 0.0 };
            for c in &an.chans {
                if c.path == Path::W {
                    wts[c.node] = Some(sample_w(c, tt));
                    continue;
                }
                let v = sample(c, tt);
                let e = &mut trs[c.node];
                match c.path {
                    Path::T => e.0 = v.truncate(),
                    Path::R => e.1 = Quat::from_vec4(v).normalize(),
                    Path::S => e.2 = v.truncate(),
                    Path::W => {}
                }
            }
        }
        // pose manual (como o Pose Mode do Blender: relativa ao repouso/animação, no espaço do próprio osso)
        // ponte Blender→glTF: o eixo do osso vira Y no glTF (mesma convenção), então rot/loc valem direto
        if !ov.bones.is_empty() {
            for (i, nd) in self.nodes.iter().enumerate() {
                if let Some((r, l, sc)) = ov.bones.get(&nd.name) {
                    let e = &mut trs[i];
                    let dq = Quat::from_euler(glam::EulerRot::XYZ, r.x, r.y, r.z);
                    e.0 += e.1 * *l;
                    e.1 = (e.1 * dq).normalize();
                    if let Some(s3) = sc {
                        e.2 *= *s3;
                    }
                }
            }
        }
        let mut g = vec![Mat4::IDENTITY; self.nodes.len()];
        for &i in &self.order {
            let (t, r, s) = trs[i];
            let l = Mat4::from_scale_rotation_translation(s, r, t);
            g[i] = match self.nodes[i].parent { Some(p) => g[p] * l, None => self.root * l };
        }
        (g, wts)
    }

    /// Pesos de morph efetivos da primitiva: padrão da malha ← animação ← pose manual.
    fn morph_w(&self, p: &RigPrim, anim: Option<&Vec<f32>>, ov: &Over) -> Vec<f32> {
        let mut w = p.morph_default.clone();
        w.resize(p.morph_pos.len(), 0.0);
        if let Some(a) = anim {
            for (k, v) in a.iter().enumerate().take(w.len()) {
                w[k] = *v;
            }
        }
        for (name, v) in &ov.morph {
            let k = p.morph_names.iter().position(|n| n == name).or_else(|| name.parse::<usize>().ok());
            if let Some(k) = k.filter(|&k| k < w.len()) {
                w[k] = *v;
            }
        }
        w
    }

    /// Vértices da primitiva `pi` na pose dada (posição, normal; UV e "generated" ficam os de repouso).
    pub fn skin(&self, pi: usize, g: &[Mat4], wts: &[Option<Vec<f32>>], ov: &Over) -> Vec<Vertex> {
        let p = &self.prims[pi];
        let mut out = p.verts.clone();
        if !p.morph_pos.is_empty() {
            let w = self.morph_w(p, wts.get(p.node).and_then(|x| x.as_ref()), ov);
            for (k, &wk) in w.iter().enumerate() {
                if wk.abs() < 1e-5 {
                    continue;
                }
                let dp = &p.morph_pos[k];
                let dn = p.morph_nrm.get(k);
                for (vi, v) in out.iter_mut().enumerate() {
                    if let Some(d) = dp.get(vi) {
                        v.pos = (Vec3::from(v.pos) + Vec3::from(*d) * wk).into();
                    }
                    if let Some(d) = dn.and_then(|x| x.get(vi)) {
                        v.nrm = (Vec3::from(v.nrm) + Vec3::from(*d) * wk).into();
                    }
                }
            }
        }
        match p.skin.and_then(|s| self.skins.get(s)) {
            Some(sk) => {
                // glTF: o nó da malha com skin é ignorado; vale só o esqueleto (que já inclui a raiz Y→Z)
                let jm: Vec<Mat4> = sk.joints.iter().zip(&sk.ibm).map(|(&j, ibm)| g[j] * *ibm).collect();
                for (k, v) in out.iter_mut().enumerate() {
                    let (js, ws) = (p.joints[k], p.weights[k]);
                    let mut m = Mat4::ZERO;
                    let mut wt = 0.0;
                    for c in 0..4 {
                        let w = ws[c];
                        if w > 0.0 {
                            if let Some(jj) = jm.get(js[c] as usize) {
                                m += *jj * w;
                                wt += w;
                            }
                        }
                    }
                    if wt <= 0.0 {
                        m = self.root;
                    } else if (wt - 1.0).abs() > 1e-3 {
                        m = m * (1.0 / wt);
                    }
                    let n3 = Mat3::from_mat4(m).inverse().transpose();
                    v.pos = m.transform_point3(Vec3::from(v.pos)).into();
                    v.nrm = (n3 * Vec3::from(v.nrm)).normalize_or_zero().into();
                }
            }
            None => {
                let m = g[p.node];
                let n3 = Mat3::from_mat4(m).inverse().transpose();
                for v in out.iter_mut() {
                    v.pos = m.transform_point3(Vec3::from(v.pos)).into();
                    v.nrm = (n3 * Vec3::from(v.nrm)).normalize_or_zero().into();
                }
            }
        }
        for v in out.iter_mut() {
            v.opos = v.pos;
        }
        out
    }
}

pub fn load(doc: &gltf::Document, bufs: &[gltf::buffer::Data], root: Mat4) -> Option<Rig> {
    let has_morph = doc.meshes().any(|m| m.primitives().any(|p| p.morph_targets().count() > 0));
    if doc.animations().count() == 0 && doc.skins().count() == 0 && !has_morph {
        return None;
    }
    let mut nodes: Vec<NodeRest> = doc
        .nodes()
        .map(|n| {
            let (t, r, s) = n.transform().decomposed();
            NodeRest { name: n.name().unwrap_or("").to_string(), t: t.into(), r: Quat::from_array(r), s: s.into(), parent: None }
        })
        .collect();
    for n in doc.nodes() {
        for c in n.children() {
            nodes[c.index()].parent = Some(n.index());
        }
    }
    // ordem: pais antes dos filhos
    let mut order = Vec::new();
    let mut done = vec![false; nodes.len()];
    fn visit(i: usize, nodes: &[NodeRest], done: &mut Vec<bool>, order: &mut Vec<usize>) {
        if done[i] {
            return;
        }
        if let Some(p) = nodes[i].parent {
            visit(p, nodes, done, order);
        }
        done[i] = true;
        order.push(i);
    }
    for i in 0..nodes.len() {
        visit(i, &nodes, &mut done, &mut order);
    }
    let skins = doc
        .skins()
        .map(|s| {
            let joints: Vec<usize> = s.joints().map(|j| j.index()).collect();
            let r = s.reader(|b| Some(&bufs[b.index()]));
            let ibm: Vec<Mat4> = match r.read_inverse_bind_matrices() {
                Some(x) => x.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
                None => vec![Mat4::IDENTITY; joints.len()],
            };
            Skin { joints, ibm }
        })
        .collect();
    let anims = doc
        .animations()
        .enumerate()
        .map(|(ai, a)| {
            let mut chans = Vec::new();
            let mut dur: f32 = 0.0;
            for ch in a.channels() {
                let r = ch.reader(|b| Some(&bufs[b.index()]));
                let times: Vec<f32> = match r.read_inputs() {
                    Some(x) => x.collect(),
                    None => continue,
                };
                use gltf::animation::util::ReadOutputs as O;
                let interp = ch.sampler().interpolation();
                let (path, mut vals): (Path, Vec<Vec4>) = match r.read_outputs() {
                    Some(O::Translations(x)) => (Path::T, x.map(|v| Vec3::from(v).extend(0.0)).collect()),
                    Some(O::Scales(x)) => (Path::S, x.map(|v| Vec3::from(v).extend(0.0)).collect()),
                    Some(O::Rotations(x)) => (Path::R, x.into_f32().map(Vec4::from).collect()),
                    Some(O::MorphTargetWeights(x)) => {
                        let flat: Vec<f32> = x.into_f32().collect();
                        let nk = times.len().max(1);
                        let mut per = flat.len() / nk;
                        let cubic = interp == gltf::animation::Interpolation::CubicSpline;
                        if cubic {
                            per /= 3;
                        }
                        if per == 0 {
                            continue;
                        }
                        let wv: Vec<Vec<f32>> = (0..nk)
                            .map(|k| {
                                let b = if cubic { (3 * k + 1) * per } else { k * per };
                                flat.get(b..b + per).map(|s| s.to_vec()).unwrap_or_else(|| vec![0.0; per])
                            })
                            .collect();
                        dur = dur.max(*times.last().unwrap_or(&0.0));
                        chans.push(Chan { node: ch.target().node().index(), path: Path::W, times, vals: Vec::new(), wvals: wv, step: interp == gltf::animation::Interpolation::Step });
                        continue;
                    }
                    _ => continue,
                };
                if interp == gltf::animation::Interpolation::CubicSpline && vals.len() == times.len() * 3 {
                    vals = vals.chunks(3).map(|c| c[1]).collect();
                }
                if vals.len() != times.len() {
                    continue;
                }
                dur = dur.max(*times.last().unwrap_or(&0.0));
                chans.push(Chan { node: ch.target().node().index(), path, times, vals, wvals: Vec::new(), step: interp == gltf::animation::Interpolation::Step });
            }
            Anim { name: a.name().map(String::from).unwrap_or_else(|| format!("{ai}")), chans, dur }
        })
        .collect();
    Some(Rig { nodes, order, skins, anims, prims: Vec::new(), root })
}
