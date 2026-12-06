//! Pilha de modificadores (item 1.1 do PLANO), aplicada na malha poligonal (`mesh.rs`) no carregamento, na ordem da
//! lista, como no Blender: `"modifiers": [{"type": "mirror"}, {"type": "array", "count": 3}, …]` num objeto `mesh`.
//! Parâmetros e padrões seguem os do Blender (ângulos em radianos, como `rot`).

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

/// Direção do `displace` (`direction` do Blender).
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum DispDir {
    #[default]
    Normal,
    X,
    Y,
    Z,
}

/// Altura por vértice da saída `height` de um material (nome, entradas) → alturas. Fornecida por quem tem a GPU.
pub type HeightFn<'a> = &'a dyn Fn(&str, &[crate::heighteval::HIn]) -> anyhow::Result<Vec<f32>>;
fn d_quality() -> u32 { 3 }

/// Borda na subdivisão (`boundary_smooth` do Blender).
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum BoundarySmooth {
    #[default]
    All,
    PreserveCorners,
}

/// UV na subdivisão (`uv_smooth` do Blender): suave dentro das ilhas e linear nas bordas, ou toda linear.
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
    /// espelha no(s) eixo(s) local(is), na ordem X, Y, Z; `merge` solda o que fica a `merge_dist` do plano
    Mirror {
        #[serde(default = "d_axis")]
        axis: [bool; 3],
        #[serde(default = "d_true")]
        merge: bool,
        #[serde(default = "d_mirror_dist")]
        merge_dist: f32,
    },
    /// `count` cópias; deslocamento = `relative` × tamanho da caixa + `constant` (m); `merge` solda vértices a
    /// `merge_dist` (no resultado todo, não só entre cópias vizinhas como o Blender)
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
    /// casca com espessura: `offset` -1 = para dentro (padrão do Blender), 1 = para fora, 0 = centrada; `even` mantém a
    /// espessura nos cantos; `rim` fecha as bordas abertas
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
    /// junta vértices a até `distance` (Merge by Distance)
    Weld {
        #[serde(default = "d_weld")]
        distance: f32,
    },
    /// faces com `min_vertices` ou mais lados viram triângulos
    Triangulate {
        #[serde(default = "d_min_vertices")]
        min_vertices: u32,
    },
    /// tudo suave, com quina nas arestas cujo ângulo entre faces passa de `angle` (radianos; padrão 30°)
    SmoothByAngle {
        #[serde(default = "d_angle")]
        angle: f32,
    },
    /// desloca cada vértice por (`height` do grafo do `material` − `midlevel`) × `strength`, na `direction`; o grafo
    /// vê coordenadas do objeto (generated, object/position, uv, normal do vértice), tempo 0; `adaptive_levels` > 0
    /// subdivide automaticamente antes do deslocamento (true displacement, item 3.10)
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
    /// vinco (0..1, como o `crease` das arestas do Blender) nas arestas cujo ângulo entre faces passa de `angle`
    /// (radianos; padrão 30°); extensão do lampião para marcar vincos antes da `subdivision`
    Crease {
        #[serde(default = "d_one")]
        weight: f32,
        #[serde(default = "d_angle")]
        angle: f32,
        #[serde(default)]
        selector: Option<String>,
    },
    /// Catmull-Clark (`simple`: só divide, sem suavizar); `limit` leva os vértices à superfície limite; vincos das
    /// arestas (`crease`) valem com `use_creases`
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
        /// nível de isolamento da avaliação no limite (vincos semi-agudos e cantos de borda), como no Blender
        #[serde(default = "d_quality")]
        quality: u32,
    },
    /// chanfra arestas por ângulo diedro ou peso de bevel (`segments`, `profile`, `clamp_overlap`)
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
    /// reduz triângulos por QEM (Garland-Heckbert) até `ratio` (0.01..1) das faces originais
    Decimate {
        #[serde(default = "d_mid")]
        ratio: f32,
    },
    /// booleana CSG (`union` | `difference` | `intersect`) contra uma primitiva posicionada em espaço local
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
    /// revolução / hélice em torno de `axis` ("x" | "y" | "z")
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
    /// voxel remesh (Surface Nets sobre SDF) com tamanho de voxel `voxel_size`
    Remesh {
        #[serde(default = "d_voxel")]
        voxel_size: f32,
        #[serde(default = "d_true")]
        smooth: bool,
    },
    /// projeta vértices sobre a superfície de uma primitiva alvo (`offset` ao longo da normal)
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
    /// deformação FFD trilinear (grade `res` com deslocamentos `offsets`)
    Lattice {
        #[serde(default = "d_lat_res")]
        res: [u32; 3],
        offsets: Vec<[f32; 3]>,
    },
    /// deforma a malha ao longo de uma curva Bézier/polilinha
    Curve {
        points: Vec<crate::pathcurve::CurvePtIn>,
        #[serde(default)]
        cyclic: bool,
        #[serde(default = "d_axis_x")]
        axis: String,
    },
    /// envolve as arestas da malha em tubos quadrados de raio `radius`
    Skin {
        #[serde(default = "d_skin_r")]
        radius: f32,
    },
    /// desdobra UVs automaticamente (Smart UV Project por ângulo diedro + costuras + empacotamento em [0,1]²)
    UvUnwrap {
        #[serde(default = "d_uv_angle")]
        angle: f32,
        #[serde(default = "d_uv_margin")]
        margin: f32,
    },
    /// grafo de Geometry Nodes avaliado na CPU (Fase 5)
    Nodes {
        nodes: std::collections::BTreeMap<String, serde_json::Value>,
        out: String,
    },
    /// simulação XPBD de tecido (item 4.2 + bending, self-collision spatial hash, atrito C¹ e stitches)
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
    /// simulação XPBD de corpo macio (item 4.3 + shape matching rotacional polar, preservação de volume e atrito C¹)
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
    /// simulação Euleriana 3D de fumaça/fogo -> isosuperfície (item 4.4)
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
    },
    /// simulação SPH de líquido -> superfície Surface Nets (item 4.5)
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

/// Distância da soldagem automática antes da pilha: fecha as costuras e polos das primitivas (que diferem no último
/// bit em f32), deixando a malha fechada como as primitivas do Blender.
pub const PRE_WELD: f32 = 1e-5;

/// Aplica a pilha em ordem (depois de soldar a malha a `PRE_WELD`).
#[allow(dead_code)]
pub fn apply(m: &mut Mesh, mods: &[Modifier]) -> anyhow::Result<()> {
    apply_with(m, mods, None)
}

/// Como `apply`, com o avaliador de altura do `displace`.
pub fn apply_with(m: &mut Mesh, mods: &[Modifier], height: Option<HeightFn>) -> anyhow::Result<()> {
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
                None => Err(anyhow::anyhow!("displace sem avaliador de altura")),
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
            Modifier::Remesh { voxel_size, smooth } => {
                *m = crate::mesh_ops::remesh_voxel(m, *voxel_size, *smooth);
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
            Modifier::UvUnwrap { angle, margin } => {
                crate::uv_bake::uv_unwrap(m, *angle, *margin);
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
            Modifier::Smoke { size, res, steps, buoyancy, threshold } => {
                *m = crate::sim::simulate_smoke_mesh(*size, *res, *steps, *buoyancy, *threshold);
                Ok(())
            }
            Modifier::Liquid { size, count, steps, res } => {
                *m = crate::sim::simulate_liquid_mesh(*size, *count, *steps, *res);
                Ok(())
            }
        };
        r.and_then(|_| m.validate().map_err(|e| anyhow::anyhow!(e))).map_err(|e| anyhow::anyhow!("modificador {i} ({md:?}): {e}"))?;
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
        _ => anyhow::bail!("boolean/shrinkwrap: use primitiva box, plane, cyl ou sphere"),
    };
    let xf = glam::Mat4::from_scale_rotation_translation(
        Vec3::from(scale),
        glam::Quat::from_euler(glam::EulerRot::ZYX, rot[2], rot[1], rot[0]),
        Vec3::from(loc),
    );
    Ok(Mesh::from_meshdata(&md.transformed(&xf)))
}

/// Junta vértices a até `dist` (grade de hash; o primeiro de cada grupo fica). `mask`: só esses podem se juntar.
/// Faces perdem cantos repetidos em sequência e somem se ficarem com menos de 3.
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
    // compacta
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
        // face que ficou com os mesmos vértices de outra (as paredes internas de um array soldado): fica a primeira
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

/// Copia `src` para dentro de `m` com os vértices transformados por `fp`, as normais por `fnrm` e, se `flip`, as faces
/// com a ordem dos cantos invertida (mantendo o primeiro). Devolve o deslocamento dos índices dos vértices novos.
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

/// Normal de cada vértice: média das faces em volta pesada pelo ângulo do canto; e o fator da espessura uniforme
/// (1 / média do cosseno entre a normal do vértice e as das faces, limitado a 1..3).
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
    // casca de fora: os mesmos vértices, deslocados por (offset + 1) / 2; casca de dentro: (offset - 1) / 2, invertida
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

/// Uma amostra por vértice soldado (UV do primeiro canto do vértice, normal pesada pelo ângulo): costura de UV e
/// faces chapadas não abrem a malha.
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
    anyhow::ensure!(hs.len() == m.pos.len(), "displace: {} alturas para {} vértices", hs.len(), m.pos.len());
    for (v, &hv) in hs.iter().enumerate() {
        let d = match dir {
            DispDir::Normal => vn[v],
            DispDir::X => Vec3::X,
            DispDir::Y => Vec3::Y,
            DispDir::Z => Vec3::Z,
        };
        anyhow::ensure!(hv.is_finite(), "displace: altura inválida ({hv}) no vértice {v}");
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
    fn json_com_padroes_do_blender() {
        let v: Vec<Modifier> = serde_json::from_str(
            r#"[{"type":"mirror"},{"type":"array","count":3},{"type":"solidify"},{"type":"weld"},{"type":"triangulate"},{"type":"smooth_by_angle"}]"#,
        )
        .unwrap();
        assert_eq!(v[0], Modifier::Mirror { axis: [true, false, false], merge: true, merge_dist: 0.001 });
        assert_eq!(v[1], Modifier::Array { count: 3, relative: [1.0, 0.0, 0.0], constant: [0.0; 3], merge: false, merge_dist: 0.01 });
        assert_eq!(v[2], Modifier::Solidify { thickness: 0.01, offset: -1.0, even: false, rim: true });
        assert!(serde_json::from_str::<Vec<Modifier>>(r#"[{"type":"bevell"}]"#).is_err());
        assert!(serde_json::from_str::<Vec<Modifier>>(r#"[{"type":"array","cont":5}]"#).is_err(), "campo errado não passa calado");
    }

    #[test]
    fn weld_fecha_a_esfera() {
        let mut s = Mesh::from_meshdata(&geom::make_sphere(1.0, 16));
        assert!(!closed(&s));
        merge_by_distance(&mut s, 1e-4, None);
        s.validate().unwrap();
        assert!(closed(&s), "costura e polos soldados");
        // 16 segmentos × 7 anéis internos + 2 polos
        assert_eq!(s.pos.len(), 16 * 7 + 2);
        let t = s.topo();
        assert_eq!(s.pos.len() as i64 - t.edges.len() as i64 + s.faces.len() as i64, 2);
    }

    #[test]
    fn mirror_dobra_e_solda_no_plano() {
        // meia caixa encostada no plano X = 0 (uma caixa de 1 m deslocada +0,5 em X), aberta em x = 0: tira a face -X
        let mut md = geom::make_box([1.0, 1.0, 1.0]).transformed(&glam::Mat4::from_translation(Vec3::X * 0.5));
        md.i.drain(6..12); // face -X (2ª quad de make_box)
        let mut m = Mesh::from_meshdata(&md);
        assert_eq!(m.topo().boundary_edges(), 4);
        apply(&mut m, &[Modifier::Mirror { axis: [true, false, false], merge: true, merge_dist: 0.001 }]).unwrap();
        assert_eq!(m.pos.len(), 12, "4 vértices do plano soldados");
        assert_eq!(m.faces.len(), 10);
        assert!(closed(&m));
        let (lo, hi) = bounds(&m);
        assert_eq!((lo.x, hi.x), (-1.0, 1.0));
        // a metade espelhada aponta para fora: normal da face em -X
        let f = (0..m.faces.len()).map(|f| m.face_normal(f)).find(|n| n.x < -0.9).expect("face -X");
        assert!(f.x < -0.99);
        // sem merge fica aberto (duas bordas no plano)
        let mut m2 = Mesh::from_meshdata(&md);
        mirror(&mut m2, 0, None);
        assert_eq!(m2.pos.len(), 16);
        assert_eq!(m2.topo().boundary_edges(), 8);
    }

    #[test]
    fn array_relativo_e_merge() {
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        apply(&mut m, &[Modifier::Array { count: 3, relative: [1.0, 0.0, 0.0], constant: [0.0, 0.0, 0.5], merge: false, merge_dist: 0.01 }]).unwrap();
        assert_eq!((m.pos.len(), m.faces.len()), (24, 18));
        let (lo, hi) = bounds(&m);
        assert!((hi.x - lo.x - 3.0).abs() < 1e-5 && (hi.z - lo.z - 2.0).abs() < 1e-5);
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        apply(&mut m, &[Modifier::Array { count: 3, relative: [1.0, 0.0, 0.0], constant: [0.0; 3], merge: true, merge_dist: 0.01 }]).unwrap();
        assert_eq!((m.pos.len(), m.faces.len()), (16, 16), "cópias encostadas dividem 4 vértices; parede interna dupla vira uma (Blender)");
        assert!(apply(&mut m, &[Modifier::Array { count: 0, relative: [1.0, 0.0, 0.0], constant: [0.0; 3], merge: false, merge_dist: 0.01 }]).is_err());
    }

    #[test]
    fn solidify_do_plano_vira_caixa_fina() {
        let mut m = Mesh::from_meshdata(&geom::make_plane([2.0, 2.0]));
        apply(&mut m, &[Modifier::Solidify { thickness: 0.1, offset: -1.0, even: false, rim: true }]).unwrap();
        assert_eq!((m.pos.len(), m.faces.len()), (8, 6));
        assert!(closed(&m));
        let (lo, hi) = bounds(&m);
        assert!((lo.z + 0.1).abs() < 1e-6 && hi.z.abs() < 1e-6, "para dentro (−Z, contra a normal) {lo} {hi}");
        // volume com sinal (divergência): positivo = normais para fora
        let vol: f32 = (0..m.faces.len())
            .flat_map(|f| m.triangulate_face(f))
            .map(|t| {
                let p = t.map(|c| m.pos[m.corner_vert[c as usize] as usize]);
                p[0].dot(p[1].cross(p[2])) / 6.0
            })
            .sum();
        assert!((vol - 0.4).abs() < 1e-4, "{vol}");
        // centrado e sem aro: duas cascas soltas
        let mut m = Mesh::from_meshdata(&geom::make_plane([2.0, 2.0]));
        solidify(&mut m, 0.1, 0.0, false, false);
        let (lo, hi) = bounds(&m);
        assert!((lo.z + 0.05).abs() < 1e-6 && (hi.z - 0.05).abs() < 1e-6);
        assert_eq!(m.faces.len(), 2);
        // espessura uniforme numa caixa: o canto anda √3 × a espessura
        let mut b = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        solidify(&mut b, 0.1, -1.0, true, true);
        let inner = b.pos[8..].iter().map(|p| p.x.abs()).fold(0f32, f32::max);
        assert!((inner - 0.4).abs() < 1e-4, "parede de 0,1 nas faces {inner}");
    }

    /// Números do Blender 5 (`blender -b`, modificadores com os mesmos parâmetros, cilindro com tampa TRIFAN):
    /// vértices, faces e caixa do resultado avaliado.
    #[test]
    fn bate_com_o_blender() {
        let mut half = geom::make_box([1.0, 1.0, 1.0]).transformed(&glam::Mat4::from_translation(Vec3::X * 0.5));
        half.i.drain(6..12);
        let solid = |t, o| Modifier::Solidify { thickness: t, offset: o, even: false, rim: true };
        let arr = |c: [f32; 3], merge| Modifier::Array { count: 3, relative: [1.0, 0.0, 0.0], constant: c, merge, merge_dist: 0.01 };
        let casos: Vec<(&str, geom::MeshData, Vec<Modifier>, usize, usize, [f32; 3], [f32; 3])> = vec![
            ("array3_merge", geom::make_box([1.0; 3]), vec![arr([0.0; 3], true)], 16, 16, [-0.5; 3], [2.5, 0.5, 0.5]),
            ("array3_const", geom::make_box([1.0; 3]), vec![arr([0.0, 0.0, 0.5], false)], 24, 18, [-0.5; 3], [2.5, 0.5, 1.5]),
            ("plane_solid", geom::make_plane([2.0, 2.0]), vec![solid(0.1, -1.0)], 8, 6, [-1.0, -1.0, -0.1], [1.0, 1.0, 0.0]),
            ("box_solid_even", geom::make_box([1.0; 3]), vec![Modifier::Solidify { thickness: 0.1, offset: -1.0, even: true, rim: true }], 16, 12, [-0.5; 3], [0.5; 3]),
            ("sphere_solid", geom::make_sphere(1.0, 16), vec![solid(0.05, 1.0)], 228, 256, [-1.05; 3], [1.05; 3]),
            ("cyl_solid", geom::make_cyl(0.5, 0.5, 1.0, 12), vec![solid(0.05, 1.0)], 52, 72, [-0.5379, -0.5379, -0.55], [0.5379, 0.5379, 0.55]),
            ("halfbox_mirror", half, vec![Modifier::Mirror { axis: [true, false, false], merge: true, merge_dist: 0.001 }], 12, 10, [-1.0, -0.5, -0.5], [1.0, 0.5, 0.5]),
            ("box_tri", geom::make_box([1.0; 3]), vec![Modifier::Triangulate { min_vertices: 4 }], 8, 12, [-0.5; 3], [0.5; 3]),
        ];
        for (nome, md, mods, nv, nf, lo, hi) in casos {
            let mut m = Mesh::from_meshdata(&md);
            apply(&mut m, &mods).unwrap();
            let (l, h) = bounds(&m);
            assert_eq!((m.pos.len(), m.faces.len()), (nv, nf), "{nome}");
            assert!(l.distance(Vec3::from(lo)) < 1e-3 && h.distance(Vec3::from(hi)) < 1e-3, "{nome}: {l} {h}");
        }
    }

    /// `displace` com altura constante 1 (o que o Blender usa sem textura) contra o Blender 5: caixa da malha.
    #[test]
    fn displace_bate_com_o_blender() {
        let um = |_: &str, inp: &[crate::heighteval::HIn]| -> anyhow::Result<Vec<f32>> { Ok(vec![1.0; inp.len()]) };
        let d = |dir, strength, midlevel| Modifier::Displace { material: "m".into(), strength, midlevel, direction: dir, adaptive_levels: 0 };
        let casos: Vec<(geom::MeshData, Modifier, usize, [f32; 3], [f32; 3])> = vec![
            (geom::make_box([1.0; 3]), d(DispDir::Normal, 1.0, 0.5), 8, [-0.78868; 3], [0.78868; 3]),
            (geom::make_cyl(0.5, 0.5, 1.0, 12), d(DispDir::Normal, 1.0, 0.5), 26, [-0.87858, -0.87858, -1.0], [0.87858, 0.87858, 1.0]),
            (geom::make_box([1.0; 3]), d(DispDir::Z, 2.0, 0.25), 8, [-0.5, -0.5, 1.0], [0.5, 0.5, 2.0]),
        ];
        for (md, dm, nv, lo, hi) in casos {
            let mut m = Mesh::from_meshdata(&md);
            apply_with(&mut m, &[dm.clone()], Some(&um)).unwrap();
            let (l, h) = bounds(&m);
            assert_eq!(m.pos.len(), nv);
            assert!(l.distance(Vec3::from(lo)) < 1e-4 && h.distance(Vec3::from(hi)) < 1e-4, "{dm:?}: {l} {h}");
            let t = m.topo();
            assert_eq!(t.boundary_edges(), 0, "sem rachar nas costuras de UV");
        }
        // sem avaliador, material errado e altura inválida dão erro
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0; 3]));
        assert!(apply(&mut m, &[d(DispDir::Normal, 1.0, 0.5)]).is_err());
        let nan = |_: &str, inp: &[crate::heighteval::HIn]| -> anyhow::Result<Vec<f32>> { Ok(vec![f32::NAN; inp.len()]) };
        assert!(apply_with(&mut m, &[d(DispDir::Normal, 1.0, 0.5)], Some(&nan)).is_err());
        assert!(serde_json::from_str::<Vec<Modifier>>(r#"[{"type":"displace"}]"#).is_err(), "material é obrigatório");
        let v: Vec<Modifier> = serde_json::from_str(r#"[{"type":"displace","material":"m"}]"#).unwrap();
        assert_eq!(v[0], d(DispDir::Normal, 1.0, 0.5));
    }

    #[test]
    fn primitivas_redondas_ficam_fechadas() {
        for md in [geom::make_sphere(1.0, 16), geom::make_cyl(0.5, 0.5, 1.0, 12), geom::make_cyl(0.5, 0.0, 1.0, 8)] {
            let mut m = Mesh::from_meshdata(&md);
            apply(&mut m, &[Modifier::Solidify { thickness: 0.05, offset: 1.0, even: false, rim: true }]).unwrap();
            assert!(closed(&m), "solidify sozinho não abre aro na costura");
            assert_eq!(m.topo().boundary_edges(), 0);
            let mut s = Mesh::from_meshdata(&md);
            apply(&mut s, &[Modifier::SmoothByAngle { angle: 0.5 }]).unwrap();
            // sem costura: todo canto do mesmo vértice numa região suave tem a mesma normal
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
        // caixa toda suave e então por ângulo: 90° > 30° → quinas, normais das faces de novo
        let mut b = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        let orig = b.corner_nrm.clone();
        smooth_by_angle(&mut b, 30f32.to_radians());
        assert!(b.faces.iter().all(|f| f.smooth));
        assert!(orig.iter().zip(&b.corner_nrm).all(|(x, y)| x.distance(*y) < 1e-5));
        // com 100° nada vira quina: normal na diagonal
        let mut b = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        smooth_by_angle(&mut b, 100f32.to_radians());
        let c = b.corner_nrm[0];
        assert!((c.x.abs() - c.z.abs()).abs() < 1e-5, "{c}");
    }
}
