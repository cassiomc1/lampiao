//! Running scene: object state, static geometry merging, GPU materials and assembly of each frame.
use crate::geom::{self, MeshData, Vertex};
use crate::gpu::{Draw, FogU, FrameU, Gpu, GpuMat, Instance, LightU, MatU, MAX_FOGS, MAX_LIGHTS, SHADOW_LAYERS};
use crate::scene::{Delta, Frame, Kind, Material, Prim, Proj, Scene};
use crate::tex;
use glam::{EulerRot, Mat4, Quat, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

#[derive(Clone)]
struct ObjState {
    loc: Vec3,
    rot: Vec3,
    scale: Vec3,
    hide: bool,
    energy: f32,
    emit_k: f32,
    body: String,
    anim_t: Option<f32>,
    pose: crate::anim::Over,
    path_offset: Option<f32>,
    trim: [f32; 2],
    mat_override: Option<usize>,
}

struct CurveJob {
    obj: usize,
    first: u32,
    mesh: usize,
    radius: f32,
    sides: u32,
    steps: u32,
    caps: bool,
    miter_scale: Option<f32>,
    widths: Vec<[f32; 2]>,
    last_trim: [f32; 2],
}

struct SkinJob {
    obj: usize,
    glb: Rc<geom::Glb>,
    prim: usize,
    first: u32,
    /// mesh of this part (so the box follows the pose)
    mesh: usize,
    anim: Option<usize>,
    speed: f32,
    offset: f32,
    looped: bool,
    nla: Vec<crate::anim::NlaStrip>,
    ik: Vec<crate::anim::IkSpec>,
    cor: bool,
    extra_anims: Vec<crate::anim::Anim>,
    /// simulated bone globals per frame time (ragdoll), applied over the animated pose
    ragdoll: Option<Rc<Vec<(f32, HashMap<usize, Mat4>)>>>,
}

#[derive(Clone, Copy)]
struct Src {
    mesh: usize,
    mat: usize,
}

enum Rend {
    None,
    Dyn(Vec<Src>),
    Text(HashMap<String, Src>),
    Rain { src: Src, drops: Vec<[f32; 5]> },
    /// procedural camera-anchored rain/snow + BVH ground/roof splashes
    Precipitation { rain: Src, snow: Src, splash: Src, spec: crate::weather::PrecipSpec },
    /// procedural branching lightning bolt with leader/return-stroke timing
    Lightning {
        src: Src,
        steps: Vec<(f32, u32)>,
        time_start: Option<f32>,
        strength: f32,
        emit: f32,
        color: [f32; 3],
        light_energy: f32,
        mid: Vec3,
        strike_id: u32,
    },
    /// instances of a single mesh: local matrix of each copy (Alt+D / Blender's instanced collection)
    Inst { parts: Vec<Src>, mats: Vec<Mat4> },
    /// particle system pre-simulated or loaded from a `.lptc` cache
    Particles { parts: Vec<Src>, cache: crate::particles::ParticleCache },
}

struct WeatherBolt {
    id: u32,
    src: Src,
    steps: Vec<(f32, u32)>,
    mid: Vec3,
}

struct Batch {
    src: Src,
    rep: usize,
}

struct MeshRange {
    first: u32,
    count: u32,
    base: i32,
    center: Vec3,
    lo: Vec3,
    hi: Vec3,
}

pub struct World {
    pub sc: Scene,
    /// objects shown only from a frame on (event-triggered smoke appears at its first impact or break):
    /// (object, first visible frame, the object's own hide state)
    reveal_at: Vec<(usize, i64, bool)>,
    st: Vec<ObjState>,
    /// base state before applying named `variations` (Some only for objects with non-empty `variations`)
    base_st: Vec<Option<ObjState>>,
    world: Vec<Mat4>,
    order: Vec<usize>,
    curves: Vec<Option<crate::pathcurve::PathCurve>>,
    curve_jobs: Vec<CurveJob>,
    fabrics: Vec<(usize, usize, usize, crate::fabric::State)>,
    drivers: Vec<crate::drivers::Driver>,
    rend: Vec<Rend>,
    batches: Vec<Batch>,
    meshes: Vec<MeshRange>,
    pub mats: Vec<MatU>,
    gmats: Vec<GpuMat>,
    mat_ix: HashMap<String, usize>,
    flame_obj: Vec<bool>,
    cam: crate::scene::Cam,
    env: [f32; 4],
    cam_bg: [f32; 4],
    pub gpu: Gpu,
    frame_no: u32,
    skin_jobs: Vec<SkinJob>,
    sim: Option<crate::physics::Sim>,
    prev_world: Vec<Mat4>,
    /// path with motion blur: matrices, eye and target at shutter open and its duration (s)
    mb_open: Option<(Vec<Mat4>, Vec3, Vec3, f32)>,
    prev_cam: crate::scene::Cam,
    prev_sig: u64,
    have_prev: bool,
    /// panoramic camera warning in raster already emitted (once per run)
    proj_warned: bool,
    /// "path" engine: CPU copy of the geometry (for the BVH), images per material and the tracer
    path: bool,
    cpu_v: Vec<Vertex>,
    cpu_i: Vec<u32>,
    pt_imgs: Vec<[Option<Rc<crate::pt::Img>>; 3]>,
    /// owner object of each triangle of the merged static batches (u32::MAX = the owner is the draw's)
    tri_obj: Vec<u32>,
    /// material names (`material` pass) and requested passes
    pub mat_names: Vec<String>,
    aov: Vec<String>,
    /// when true (e.g. during interactive dragging in the GUI), skips the AOV pass to keep 60+ FPS
    pub skip_aov: bool,
    /// passes of the last rendered frame, for the caller to write
    pub aov_out: Vec<crate::pt::AovImg>,
    pt: Option<crate::pt::Pt>,
    env_tex: tex::Env,
    skin_ver: u64,
    /// WGSL of the node graphs (the path tracer is created later and needs it)
    graph_wgsl: String,
    /// current values of the graphs' animated inputs (`ngp` buffer in both engines) and the index of each
    ngp: Vec<[f32; 4]>,
    ngp_ix: HashMap<(String, String, String), usize>,
    /// deterministic mapping of light group names to IDs (1..N; 0 = default)
    light_groups: HashMap<String, u32>,
    /// export (`load_opts(.., keep = true)`): local meshes per object, text per body, instances and images
    /// of each material (color, normal, metal/roughness, emission), aligned with `mats`
    exp: Option<Exp>,
    /// Materials opting into dynamic `world.weather` wetness: `(mat_index, base_rain_skin, weather_wet_factor)`
    weather_mat_wet: Vec<(usize, f32, f32)>,
    /// Shared rain/snow/splash prototype meshes for `world.weather.auto_precip`
    weather_precip: Option<(Src, Src, Src)>,
    /// Pre-built timed lightning bolt meshes for `world.weather.auto_lightning`
    weather_bolts: Vec<WeatherBolt>,
    /// Lightweight XY BVH over static scene geometry for precipitation roof/ground collision
    col_bvh: Option<crate::weather::ColumnBvh>,
    /// Last baked weather sky key `(time_bucket, charge_bucket, clouds_bucket)`
    weather_sky_key: Option<(i32, i32, i32)>,
    /// Current frame analytic exponential aerial perspective uniforms `(air0, air1)`
    cur_air: ([f32; 4], [f32; 4]),
}

#[derive(Default)]
struct Exp {
    parts: Vec<Vec<(Rc<MeshData>, usize)>>,
    text: Vec<HashMap<String, (Rc<MeshData>, usize)>>,
    inst: Vec<Option<(Vec<(Rc<MeshData>, usize)>, Vec<Mat4>)>>,
    img: Vec<[Option<crate::export::ImgSrc>; 4]>,
}

fn lerp_m(a: &Mat4, b: &Mat4, u: f32) -> Mat4 {
    let (sa, ra, ta) = a.to_scale_rotation_translation();
    let (sb, rb, tb) = b.to_scale_rotation_translation();
    Mat4::from_scale_rotation_translation(sa.lerp(sb, u), ra.slerp(rb, u), ta.lerp(tb, u))
}

/// An object's world matrix at each frame time, replaying frames.jsonl (changes persist) and the rigid simulation
/// over the load-time states. Drivers are not replayed.
fn world_track(
    sc: &Scene,
    st0: &[ObjState],
    order: &[usize],
    curves: &[Option<crate::pathcurve::PathCurve>],
    sim: Option<&crate::physics::Sim>,
    frames: &[Frame],
    obj: usize,
) -> Vec<(f32, Mat4)> {
    let mut st = st0.to_vec();
    let mut world = vec![Mat4::IDENTITY; st.len()];
    let mut fs: Vec<&Frame> = frames.iter().collect();
    fs.sort_by_key(|f| f.f);
    let mut out = Vec::with_capacity(fs.len());
    for f in fs {
        for (k, d) in &f.set {
            if let Some(s) = k.parse::<usize>().ok().and_then(|i| st.get_mut(i)) {
                if let Some(v) = d.loc { s.loc = v.into(); }
                if let Some(v) = d.rot { s.rot = v.into(); }
                if let Some(v) = d.scale { s.scale = v.into(); }
                if let Some(v) = d.path_offset { s.path_offset = Some(v); }
            }
        }
        if let Some(p) = sim.and_then(|s| s.poses.get(&f.f)) {
            for &(i, l, r) in p {
                st[i].loc = l;
                st[i].rot = r;
            }
        }
        for &i in order {
            let l = local(&st[i]);
            let mut m = match sc.objects[i].parent { Some(p) => world[p] * l, None => l };
            if !sc.objects[i].constraints.is_empty() {
                m = crate::constraints::apply_constraints(m, &sc.objects[i].constraints, &world, curves, st[i].path_offset);
            }
            world[i] = m;
        }
        out.push((f.t.unwrap_or(f.f as f32 / sc.fps), world[obj]));
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// A track's matrix at time t: TRS interpolated between its samples, held before the first and after the last.
fn sample_track(track: &[(f32, Mat4)], t: f32) -> Mat4 {
    let k = track.partition_point(|x| x.0 <= t);
    if k == 0 {
        return track.first().map(|x| x.1).unwrap_or(Mat4::IDENTITY);
    }
    if k >= track.len() {
        return track[k - 1].1;
    }
    let ((t0, a), (t1, b)) = (track[k - 1], track[k]);
    let u = ((t - t0) / (t1 - t0).max(1e-9)).clamp(0.0, 1.0);
    let (sa, ra, pa) = a.to_scale_rotation_translation();
    let (sb, rb, pb) = b.to_scale_rotation_translation();
    Mat4::from_scale_rotation_translation(sa.lerp(sb, u), ra.slerp(rb, u), pa.lerp(pb, u))
}

fn local(s: &ObjState) -> Mat4 {
    Mat4::from_scale_rotation_translation(s.scale, Quat::from_euler(EulerRot::ZYX, s.rot.z, s.rot.y, s.rot.x), s.loc)
}

fn mat_u(m: &Material, has_albedo: bool, has_bump: bool, has_emit_tex: bool, graph: Option<crate::nodes::Graph>) -> MatU {
    let p = m.plaster.unwrap_or([0.5; 3]);
    // graph with emission and emit_k 0 (the default): strength 1, otherwise the emit output would not light up; a frame can still zero it
    let ek = match graph {
        Some(g) if g.sets & crate::nodes::F_EMIT != 0 && m.emit_k == 0.0 => 1.0,
        _ => m.emit_k,
    };
    MatU {
        base: [m.base[0], m.base[1], m.base[2], m.alpha],
        emit: [m.emit[0], m.emit[1], m.emit[2], ek],
        p0: [m.rough, m.metal, m.transm, m.tex_scale],
        p1: [m.bump, m.wet, if m.box_map { 1.0 } else { 0.0 }, if m.plaster.is_some() { 1.0 } else { 0.0 }],
        tint: [m.tint[0], m.tint[1], m.tint[2], if has_albedo { 1.0 } else { 0.0 }],
        // w = subsurface radius (m); rgb is the plaster color (if any)
        plaster: [p[0], p[1], p[2], m.sss_radius],
        f: [if has_bump { 1.0 } else { 0.0 }, 0.0, if has_emit_tex { 1.0 } else { 0.0 }, 0.0],
        flame: [0.0; 4],
        // w = subsurface (0..1)
        g: [if m.alpha_test { 1.0 } else { 0.0 }, m.toon as f32, if m.unlit { 1.0 } else { 0.0 }, m.sss],
        x: [graph.map(|g| g.id as f32).unwrap_or(0.0), m.bump_dist, m.dispersion.max(0.0), m.diffuse_rough.clamp(0.0, 1.0)],
        p2: [m.ior.max(1.0), m.coat.clamp(0.0, 1.0), m.coat_rough.clamp(0.0, 1.0), m.sheen.clamp(0.0, 1.0)],
        p3: [m.sheen_tint[0], m.sheen_tint[1], m.sheen_tint[2], m.aniso.clamp(0.0, 0.99)],
        p4: [m.spec_tint[0], m.spec_tint[1], m.spec_tint[2], m.thin_film.max(0.0)],
        p5: [m.rain_skin.clamp(0.0, 1.0), m.rain_skin_scale.max(1e-4), 0.0, 0.0],
    }
}

impl World {
    pub fn load(sc: Scene, frames: &[Frame], base_dir: &std::path::Path) -> anyhow::Result<World> {
        Self::load_opts(sc, frames, base_dir, false)
    }

    /// `keep`: keeps each object's local geometry and the material images, for `export`.
    pub fn load_opts(mut sc: Scene, frames: &[Frame], base_dir: &std::path::Path, keep: bool) -> anyhow::Result<World> {
        let t0 = std::time::Instant::now();
        // Expands calibrated PBR presets (`preset:*`), inline shaders (`Material.shader`) and relational placement (`Object.place`)
        crate::presets::expand_scene(&mut sc)?;
        crate::place::resolve_placements(&mut sc, base_dir)?;
        crate::fracture::expand_fractures(&mut sc, base_dir)?;
        // material nodes: each graph becomes WGSL, compiled together with the shaders of both engines
        let graphs = {
            let mut names: Vec<&String> = sc.materials.keys().collect();
            names.sort();
            let list: Vec<(&String, &Material)> = names.into_iter().map(|k| (k, &sc.materials[k])).collect();
            // node inputs that some frame changes (the `anim` curves were already written into the frames)
            let mut anim = crate::nodes::Anim::new();
            for f in frames {
                for (m, d) in &f.mat {
                    for (n, ins) in &d.nodes {
                        for i in ins.keys() {
                            anim.insert((m.clone(), n.clone(), i.clone()));
                        }
                    }
                }
            }
            crate::nodes::compile(&list, &anim)?
        };
        // values of the animated inputs and where each one sits in `ngp`
        let mut ngp: Vec<[f32; 4]> = graphs.params.iter().map(|p| p.init).collect();
        let ngp_ix: HashMap<(String, String, String), usize> = graphs.params.iter().enumerate().map(|(i, p)| ((p.mat.clone(), p.node.clone(), p.input.clone()), i)).collect();
        for f in frames {
            for (m, d) in &f.mat {
                for (n, ins) in &d.nodes {
                    for (i, v) in ins {
                        let k = ngp_ix.get(&(m.clone(), n.clone(), i.clone())).copied();
                        let dim = k.map(|k| graphs.params[k].dim).unwrap_or(1);
                        anyhow::ensure!(
                            dim == 3 || matches!(v, crate::scene::NVal::N(_)),
                            "frame {}: mat.{m}.nodes.{n}.{i} is a number, got a vector",
                            f.f
                        );
                    }
                }
            }
        }
        ngp.shrink_to_fit();
        anyhow::ensure!(
            crate::FORMATS.contains(&sc.format.as_str()),
            "format: \"{}\" (use {:?})",
            sc.format,
            crate::FORMATS
        );
        let mut gpu = Gpu::new(sc.post.shadow_res, &graphs.wgsl)?;
        gpu.depth = match sc.format.as_str() {
            "exr" | "exr32" => crate::gpu::Depth::F32,
            "png16" => crate::gpu::Depth::U16,
            _ => crate::gpu::Depth::U8,
        };
        let resolve = |p: &str| -> String {
            let pp = std::path::Path::new(p);
            if pp.is_absolute() { p.to_string() } else { base_dir.join(pp).to_string_lossy().to_string() }
        };
        let n = sc.objects.len();
        // objects used as instance prototypes: their mesh is kept once, in local space
        let used_src = {
            let mut u = vec![false; n];
            for o in &sc.objects {
                match &o.kind {
                    Kind::Instance { of, .. } if *of < n => u[*of] = true,
                    Kind::Particles(sp) => if let Some(of) = sp.of.filter(|&k| k < n) { u[of] = true; },
                    _ => {}
                }
            }
            u
        };
        // ---- initial state and what changes across frames
        let mut st: Vec<ObjState> = sc
            .objects
            .iter()
            .map(|o| {
                let (energy, emit_k, body, trim) = match &o.kind {
                    Kind::Light { energy, .. } => (*energy, 0.0, String::new(), [0.0, 1.0]),
                    Kind::Glb { emit_k, .. } => (0.0, *emit_k, String::new(), [0.0, 1.0]),
                    Kind::Text { body, .. } => (0.0, 0.0, body.clone(), [0.0, 1.0]),
                    Kind::Curve { trim, .. } => (0.0, -1.0, String::new(), *trim),
                    _ => (0.0, -1.0, String::new(), [0.0, 1.0]),
                };
                ObjState { loc: o.loc.into(), rot: o.rot.into(), scale: o.scale.into(), hide: o.hide, energy, emit_k, body, anim_t: None, pose: Default::default(), path_offset: None, trim, mat_override: None }
            })
            .collect();
        let mut base_st: Vec<Option<ObjState>> = vec![None; n];
        let mut moves = vec![false; n];
        let mut other = vec![false; n];
        let mut trimmed = vec![false; n];
        let mut light_groups: HashMap<String, u32> = HashMap::new();
        for (i, o) in sc.objects.iter().enumerate() {
            if !o.variations.is_empty() {
                base_st[i] = Some(st[i].clone());
            }
            if let Some(vname) = o.variation.as_deref().filter(|v| !v.is_empty()) {
                let vs = o.variations.get(vname).ok_or_else(|| {
                    let known: Vec<&str> = o.variations.keys().map(|s| s.as_str()).collect();
                    anyhow::anyhow!("object \"{}\": unknown variation \"{vname}\" (known: {:?})", o.name, known)
                })?;
                if let Some(v) = vs.loc { st[i].loc = v.into(); }
                if let Some(v) = vs.rot { st[i].rot = v.into(); }
                if let Some(v) = vs.scale { st[i].scale = v.into(); }
                if let Some(v) = vs.hide { st[i].hide = v; }
                if let Some(v) = vs.emit_k { st[i].emit_k = v; other[i] = true; }
                if let Some(v) = &vs.body { st[i].body = v.clone(); }
                if vs.mat.is_some() { other[i] = true; }
                if let Some(b) = &vs.bones {
                    for (bn, bp) in b {
                        st[i].pose.bones.insert(bn.clone(), (Vec3::from(bp.rot), Vec3::from(bp.loc), bp.scale.map(Vec3::from)));
                    }
                }
                if let Some(m) = &vs.morph {
                    for (mk, mv) in m {
                        st[i].pose.morph.insert(mk.clone(), *mv);
                    }
                }
            }
            for (vname, vs) in &o.variations {
                if let Some(m) = &vs.mat {
                    anyhow::ensure!(sc.materials.contains_key(m), "object \"{}\": variation \"{vname}\" references unknown material \"{m}\"", o.name);
                }
            }
            if o.vis.holdout || o.vis.shadow_catcher || o.light_group.is_some() {
                other[i] = true;
            }
            if let Some(g) = &o.light_group {
                let next_id = light_groups.len() as u32 + 1;
                light_groups.entry(g.clone()).or_insert(next_id);
            }
            if let Kind::Light { group: Some(g), .. } = &o.kind {
                let next_id = light_groups.len() as u32 + 1;
                light_groups.entry(g.clone()).or_insert(next_id);
            }
        }
        let mut posed = vec![false; n];   // GLB with a bone/morph pose in some frame: per-frame skinning
        for (i, o) in sc.objects.iter().enumerate() {
            if !st[i].pose.bones.is_empty() || !st[i].pose.morph.is_empty() {
                posed[i] = true;
            }
            let _ = o;
        }
        let mut vis_key: Vec<String> = sc.objects.iter().enumerate().map(|(i, o)| {
            // camera/shadow also split batches: each draw carries its own flags
            format!(
                "{}{}{}{}",
                if st[i].hide { "h" } else { "v" },
                o.vis.bits() as u32,
                if o.vis.cam { "c" } else { "-" },
                if o.vis.shadow { "s" } else { "-" },
            )
        }).collect();
        let mut bodies: Vec<Vec<String>> = st.iter().map(|s| vec![s.body.clone()]).collect();
        for (i, o) in sc.objects.iter().enumerate() {
            if let Some(b0) = &base_st[i] {
                if !bodies[i].contains(&b0.body) {
                    bodies[i].push(b0.body.clone());
                }
            }
            for vs in o.variations.values() {
                if let Some(b) = &vs.body {
                    if !bodies[i].contains(b) {
                        bodies[i].push(b.clone());
                    }
                }
            }
        }
        for (fi, f) in frames.iter().enumerate() {
            for (k, d) in &f.set {
                let i: usize = k.parse().map_err(|_| anyhow::anyhow!("frame {}: invalid object index {k}", f.f))?;
                anyhow::ensure!(i < n, "frame {}: object {i} does not exist", f.f);
                if d.loc.is_some() || d.rot.is_some() || d.scale.is_some() || d.path_offset.is_some() {
                    moves[i] = true;
                }
                if d.energy.is_some() || d.emit_k.is_some() || d.body.is_some() {
                    other[i] = true;
                }
                if d.trim.is_some() {
                    trimmed[i] = true;
                    other[i] = true;
                }
                if let Some(vname) = &d.variation {
                    if !vname.is_empty() {
                        anyhow::ensure!(
                            sc.objects[i].variations.contains_key(vname),
                            "frame {}: object \"{}\" has no variation \"{vname}\"",
                            f.f,
                            sc.objects[i].name
                        );
                    }
                    // Mark whichever capabilities the object's variations can touch
                    for vs in sc.objects[i].variations.values() {
                        if vs.loc.is_some() || vs.rot.is_some() || vs.scale.is_some() {
                            moves[i] = true;
                        }
                        if vs.mat.is_some() || vs.emit_k.is_some() || vs.body.is_some() {
                            other[i] = true;
                        }
                        if vs.bones.is_some() || vs.morph.is_some() {
                            posed[i] = true;
                        }
                        if vs.hide.is_some() {
                            vis_key[i].push_str(&format!("|{fi}v"));
                        }
                    }
                }
                if d.bones.is_some() || d.morph.is_some() {
                    posed[i] = true;
                }
                if let Some(h) = d.hide {
                    vis_key[i].push_str(&format!("|{fi}{}", if h { 'h' } else { 'v' }));
                }
                if let Some(b) = &d.body {
                    if !bodies[i].contains(b) {
                        bodies[i].push(b.clone());
                    }
                }
            }
        }
        let sim = crate::physics::simulate(&sc, frames);
        if let Some(s) = &sim {
            for &i in &s.active {
                moves[i] = true;
            }
        }
        // an event-triggered smoke mesh is the cloud after its events: hide it until the first matching one
        let reveal_at: Vec<(usize, i64, bool)> =
            event_reveal_frames(&sc, sim.as_ref()).into_iter().map(|(i, first)| (i, first, sc.objects[i].hide)).collect();
        for &(i, _, _) in &reveal_at {
            vis_key[i].push_str(&format!("|evt{i}"));
        }
        let drivers = crate::drivers::compile(&sc)?;
        for d in &drivers {
            use crate::drivers::Prop;
            match &d.target {
                Prop::ObjLoc(i, _) | Prop::ObjRot(i, _) | Prop::ObjScale(i, _) | Prop::ObjPathOffset(i) => moves[*i] = true,
                Prop::ObjEnergy(i) | Prop::ObjEmitK(i) => other[*i] = true,
                Prop::ObjMorph(i, _) | Prop::ObjBoneRot(i, _, _) | Prop::ObjBoneLoc(i, _, _) => posed[*i] = true,
                Prop::ObjHide(i) => vis_key[*i].push_str("|drv"),
                _ => {}
            }
        }
        // 3D curves (kind: "curve")
        let mut curves: Vec<Option<crate::pathcurve::PathCurve>> = Vec::with_capacity(n);
        for (i, o) in sc.objects.iter().enumerate() {
            if let Kind::Curve { points, cyclic, resolution, .. } = &o.kind {
                let c = crate::pathcurve::PathCurve::from_input(points, *cyclic, *resolution)
                    .map_err(|e| anyhow::anyhow!("object {i} (\"{}\"): {e:#}", o.name))?;
                curves.push(Some(c));
            } else {
                curves.push(None);
            }
        }
        // topological order (parents + constraint targets before dependents) and propagated "moves"
        let parents: Vec<Option<usize>> = sc.objects.iter().map(|o| o.parent).collect();
        let cs_refs: Vec<&[crate::constraints::Constraint]> = sc.objects.iter().map(|o| o.constraints.as_slice()).collect();
        let order = crate::constraints::dep_order(n, &parents, &cs_refs)?;
        for &i in &order {
            if let Some(p) = sc.objects[i].parent {
                if moves[p] { moves[i] = true; }
            }
            for c in &sc.objects[i].constraints {
                if let Some(t) = c.target() {
                    if moves[t] { moves[i] = true; }
                }
            }
        }
        let mut world = vec![Mat4::IDENTITY; n];
        for &i in &order {
            let l = local(&st[i]);
            let mut m = match sc.objects[i].parent { Some(p) => world[p] * l, None => l };
            if !sc.objects[i].constraints.is_empty() {
                m = crate::constraints::apply_constraints(m, &sc.objects[i].constraints, &world, &curves, st[i].path_offset);
            }
            world[i] = m;
        }

        // ---- materiais
        for a in &sc.post.aov {
            anyhow::ensure!(crate::pt::AOV_NAMES.contains(&a.as_str()), "post.aov: \"{a}\" (use {:?})", crate::pt::AOV_NAMES);
        }
        // CPU geometry and images: for the path tracer and for the passes (AOV), which use the same BVH
        let use_pt = sc.post.engine == "path" || !sc.post.aov.is_empty();
        let path = sc.post.engine == "path";
        if path {
            // what the path engine does not do yet (bump and normal map already work): warn instead of silently ignoring
            // labels come from the parity matrix (src/parity.rs), the same one that generates the FORMATO.md table
            let mut ign: Vec<&str> = Vec::new();
            if sc.post.gi > 0.0 { ign.push(crate::parity::label("gi")); }
            if sc.objects.iter().any(|o| !o.vis.diffuse || !o.vis.glossy) { ign.push(crate::parity::label("vis_diffuse_glossy")); }
            if !ign.is_empty() {
                eprintln!("{}", serde_json::json!({"ev": "warn", "msg": "ignored in the path engine", "what": ign}));
            }
        } else {
            let ign: Vec<&str> = if sc.materials.values().any(|m| m.alpha_test && m.out.as_ref().is_some_and(|o| o.contains_key("alpha"))) {
                vec![crate::parity::label("graph_alpha_shadow")]
            } else {
                vec![]
            };
            if !ign.is_empty() {
                eprintln!("{}", serde_json::json!({"ev": "warn", "msg": "ignored in the raster engine", "what": ign}));
            }
        }
        anyhow::ensure!(path || sc.post.engine == "raster", "post.engine: \"{}\" (use \"raster\" or \"path\")", sc.post.engine);
        let mut pt_imgs: Vec<[Option<Rc<crate::pt::Img>>; 3]> = Vec::new();
        let mut exp = Exp::default();
        let mut exp_rgba: HashMap<(String, usize), Rc<Vec<u8>>> = HashMap::new();
        let mut mat_names: Vec<String> = Vec::new();
        let mut cpu_img: HashMap<(String, bool), Rc<crate::pt::Img>> = HashMap::new();
        let mut file_img = |p: &str, srgb: bool| -> anyhow::Result<Option<Rc<crate::pt::Img>>> {
            if !use_pt {
                return Ok(None);
            }
            if let Some(i) = cpu_img.get(&(p.to_string(), srgb)) {
                return Ok(Some(i.clone()));
            }
            let im = image::open(p).map_err(|e| anyhow::anyhow!("{p}: {e}"))?.to_rgba8();
            let (w, h) = im.dimensions();
            let rc = Rc::new(crate::pt::Img { w, h, rgba: im.into_raw(), srgb });
            cpu_img.insert((p.to_string(), srgb), rc.clone());
            Ok(Some(rc))
        };
        let mut cache = tex::Cache::default();
        let white = Rc::new(tex::solid(&gpu.dev, &gpu.q, [255, 255, 255, 255], true));
        let flat = Rc::new(tex::solid(&gpu.dev, &gpu.q, [128, 128, 255, 255], false));
        let mut mats: Vec<MatU> = Vec::new();
        let mut gmats: Vec<GpuMat> = Vec::new();
        let mut mat_ix: HashMap<String, usize> = HashMap::new();
        let mut weather_mat_wet: Vec<(usize, f32, f32)> = Vec::new();
        let add_mat = |u: MatU, a: &Rc<tex::Tex>, b: &Rc<tex::Tex>, c: &Rc<tex::Tex>, blend: bool, nearest: bool, mats: &mut Vec<MatU>, gmats: &mut Vec<GpuMat>| -> usize {
            mats.push(u);
            gmats.push(GpuMat { u, bind: gpu.mat_bind(&a.view, &b.view, &c.view, nearest), blend, nearest });
            mats.len() - 1
        };
        // textures of each material (albedo, emission, bump: the slot order of the `image` node), for `displace`
        let mut mat_tex: HashMap<String, [Rc<tex::Tex>; 3]> = HashMap::new();
        let mut names: Vec<&String> = sc.materials.keys().collect();
        names.sort();
        for name in names {
            let m = &sc.materials[name];
            let a = match &m.albedo_tex { Some(p) => cache.get(&gpu.dev, &gpu.q, &resolve(p), true)?, None => white.clone() };
            let b = match &m.bump_tex { Some(p) => cache.get(&gpu.dev, &gpu.q, &resolve(p), false)?, None => flat.clone() };
            let c = match &m.emit_tex { Some(p) => cache.get(&gpu.dev, &gpu.q, &resolve(p), true)?, None => white.clone() };
            // with a graph, textures only come in through the `image` node (they stay bound, but the fixed path does not apply them)
            let g = graphs.graphs.get(name).copied();
            let fixed = g.is_none();
            let u = mat_u(m, fixed && m.albedo_tex.is_some(), fixed && m.bump_tex.is_some(), fixed && m.emit_tex.is_some(), g);
            let g_blend = g.is_some_and(|g| g.sets & (crate::nodes::F_ALPHA | crate::nodes::F_TRANSM) != 0);
            let blend = m.transm > 0.0 || (m.alpha < 1.0 && !m.alpha_test) || (g_blend && !m.alpha_test);
            mat_tex.insert(name.clone(), [a.clone(), c.clone(), b.clone()]);
            let id = add_mat(u, &a, &b, &c, blend, m.nearest, &mut mats, &mut gmats);
            pt_imgs.push([
                match &m.albedo_tex { Some(p) => file_img(&resolve(p), true)?, None => None },
                match &m.emit_tex { Some(p) => file_img(&resolve(p), true)?, None => None },
                match &m.bump_tex { Some(p) => file_img(&resolve(p), false)?, None => None },
            ]);
            let file = |p: &Option<String>| p.as_ref().map(|p| crate::export::ImgSrc::File(resolve(p)));
            exp.img.push([file(&m.albedo_tex), None, None, file(&m.emit_tex)]);
            mat_names.push(name.clone());
            mat_ix.insert(name.clone(), id);
            if m.weather_wet > 0.0 {
                weather_mat_wet.push((id, m.rain_skin.clamp(0.0, 1.0), m.weather_wet.clamp(0.0, 1.0)));
            }
        }
        let default_mat = add_mat(mat_u(&serde_json::from_str::<Material>("{}")?, false, false, false, None), &white, &flat, &white, false, false, &mut mats, &mut gmats);
        pt_imgs.push([None, None, None]);
        exp.img.push([None, None, None, None]);
        mat_names.push("(padrão)".into()); // pt-ok: output name kept, it is written to aov_ids.json and the golden refs
        let mid = |m: &Option<String>| m.as_ref().and_then(|x| mat_ix.get(x).copied()).unwrap_or(default_mat);
        // Resolve initial variation material overrides now that `mat_ix` is populated
        for (i, o) in sc.objects.iter().enumerate() {
            if let Some(vname) = o.variation.as_deref().filter(|v| !v.is_empty()) {
                if let Some(m) = o.variations.get(vname).and_then(|vs| vs.mat.as_ref()) {
                    st[i].mat_override = mat_ix.get(m).copied();
                }
            }
        }

        // ---- geometry: static merged by (material, visibility); dynamic one mesh per object
        let mut all_v: Vec<Vertex> = Vec::new();
        let mut all_i: Vec<u32> = Vec::new();
        let mut meshes: Vec<MeshRange> = Vec::new();
        let push_mesh = |md: &MeshData, all_v: &mut Vec<Vertex>, all_i: &mut Vec<u32>, meshes: &mut Vec<MeshRange>| -> usize {
            let (lo, hi) = md.bounds();
            meshes.push(MeshRange { first: all_i.len() as u32, count: md.i.len() as u32, base: all_v.len() as i32, center: (lo + hi) * 0.5, lo, hi });
            all_v.extend_from_slice(&md.v);
            all_i.extend_from_slice(&md.i);
            meshes.len() - 1
        };
        let mut prim_cache: HashMap<String, Rc<MeshData>> = HashMap::new();
        let mut glb_cache: HashMap<String, Rc<geom::Glb>> = HashMap::new();
        let mut bvh_cache: HashMap<String, Rc<crate::anim::Rig>> = HashMap::new();
        let mut glb_mats: HashMap<(String, bool), Vec<usize>> = HashMap::new();
        let mut glb_tex: HashMap<(String, usize, bool), Rc<tex::Tex>> = HashMap::new();
        let mut orm_tex: HashMap<(String, Option<usize>, usize), Rc<tex::Tex>> = HashMap::new();
        let mut glb_cpu: HashMap<(String, usize, bool), Rc<crate::pt::Img>> = HashMap::new();
        // file materials (GLB, MTL) → scene materials; textures shared by (file, image, sRGB)
        let mut reg_mats = |src: &[geom::GlbMat], images: &[geom::GlbImage], p: &str, flame: Option<[f32; 4]>, label: &dyn Fn(usize) -> String,
                            mats: &mut Vec<MatU>, gmats: &mut Vec<GpuMat>, pt_imgs: &mut Vec<[Option<Rc<crate::pt::Img>>; 3]>, mat_names: &mut Vec<String>,
                            exp_img: &mut Vec<[Option<crate::export::ImgSrc>; 4]>| -> Vec<usize> {
            let mut ids = Vec::new();
            for gm in src {
                let mut get = |ix: Option<usize>, srgb: bool, fallback: &Rc<tex::Tex>| -> Rc<tex::Tex> {
                    match ix {
                        Some(k) if k < images.len() => glb_tex
                            .entry((p.to_string(), k, srgb))
                            .or_insert_with(|| {
                                let im = &images[k];
                                Rc::new(tex::upload_rgba(&gpu.dev, &gpu.q, im.w, im.h, im.rgba.clone(), srgb, "glb"))
                            })
                            .clone(),
                        _ => fallback.clone(),
                    }
                };
                let a = get(gm.base_tex, true, &white);
                let b = get(gm.normal_tex, false, &flat);
                // occlusion: packed into R of the metal/roughness texture (already there when the file is ORM)
                let occ = gm.occ_tex.filter(|k| *k < images.len() && gm.occ_strength > 0.0);
                let c = match occ {
                    Some(o) if gm.mr_tex != Some(o) => orm_tex
                        .entry((p.to_string(), gm.mr_tex.filter(|k| *k < images.len()), o))
                        .or_insert_with(|| {
                            let im = geom::orm_image(gm.mr_tex.and_then(|k| images.get(k)), &images[o]);
                            Rc::new(tex::upload_rgba(&gpu.dev, &gpu.q, im.w, im.h, im.rgba, false, "glb_orm"))
                        })
                        .clone(),
                    _ => get(gm.mr_tex, false, &white),
                };
                // f.w: 0 = no metal/roughness texture, 1 = G/B only, 1 + s = R also holds occlusion of strength s
                let mr_flag = match occ {
                    Some(_) => 1.0 + gm.occ_strength,
                    None if gm.mr_tex.is_some() => 1.0,
                    None => 0.0,
                };
                let mut u = MatU {
                    base: [1.0, 1.0, 1.0, gm.base[3]],
                    emit: [gm.emit[0], gm.emit[1], gm.emit[2], 1.0],
                    p0: [gm.rough, gm.metal, 0.0, 1.0],
                    p1: [1.0, 0.0, 0.0, 0.0],
                    tint: [gm.base[0], gm.base[1], gm.base[2], if gm.base_tex.is_some() { 1.0 } else { 0.0 }],
                    plaster: [0.0; 4],
                    f: [if gm.normal_tex.is_some() { 1.0 } else { 0.0 }, 1.0, 0.0, mr_flag],
                    flame: flame.unwrap_or([0.0; 4]),
                    g: [if gm.alpha_mask { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
                    x: [0.0; 4],
                    p2: [1.45, 0.0, 0.03, 0.0],
                    p3: [1.0, 1.0, 1.0, 0.0],
                    p4: [1.0, 1.0, 1.0, 0.0],
                    p5: [0.0; 4],
                };
                if gm.base_tex.is_none() {
                    u.base = [gm.base[0], gm.base[1], gm.base[2], gm.base[3]];
                }
                ids.push(add_mat(u, &a, &b, &c, gm.alpha_blend, gm.nearest, mats, gmats));
                let mut cpu = |ix: Option<usize>, srgb: bool| -> Option<Rc<crate::pt::Img>> {
                    let k = ix.filter(|k| use_pt && *k < images.len())?;
                    Some(glb_cpu.entry((p.to_string(), k, srgb)).or_insert_with(|| {
                        let im = &images[k];
                        Rc::new(crate::pt::Img { w: im.w, h: im.h, rgba: im.rgba.clone(), srgb })
                    }).clone())
                };
                pt_imgs.push([cpu(gm.base_tex, true), cpu(gm.mr_tex, false), cpu(gm.normal_tex, false)]);
                let mut ex = |ix: Option<usize>| -> Option<crate::export::ImgSrc> {
                    let k = ix.filter(|k| keep && *k < images.len())?;
                    let im = &images[k];
                    let rgba = exp_rgba.entry((p.to_string(), k)).or_insert_with(|| Rc::new(im.rgba.clone())).clone();
                    Some(crate::export::ImgSrc::Rgba { w: im.w, h: im.h, rgba })
                };
                exp_img.push([ex(gm.base_tex), ex(gm.normal_tex), ex(gm.mr_tex), None]);
                mat_names.push(label(ids.len() - 1));
            }
            ids
        };
        // imported files (OBJ/PLY/STL): polygon mesh and MTL materials, by path
        let mut imp_cache: HashMap<String, Rc<crate::import::Imported>> = HashMap::new();
        let mut imp_mats: HashMap<String, Vec<usize>> = HashMap::new();
        let mut imp_parts: HashMap<String, Rc<Vec<(u32, Rc<MeshData>)>>> = HashMap::new();
        let mut buckets: BTreeMap<(usize, String), (MeshData, usize, Vec<u32>)> = BTreeMap::new();
        let mut rend: Vec<Rend> = (0..n).map(|_| Rend::None).collect();
        let mut flame_obj = vec![false; n];
        let mut dyn_mesh_cache: HashMap<String, usize> = HashMap::new();
        let mut skin_jobs: Vec<SkinJob> = Vec::new();
        let mut fabrics = Vec::new();
        let mut curve_jobs: Vec<CurveJob> = Vec::new();
        let mut skinned_parts: Vec<Src> = Vec::new();
        // local mesh (in rest position) of the objects used by `kind: "instance"`
        let mut proto: Vec<Option<Vec<(Rc<MeshData>, usize)>>> = vec![None; n];
        // GPU evaluator of graph heights: built at the first `displace`
        let height_eval: std::cell::RefCell<Option<crate::heighteval::HeightEval>> = Default::default();
        exp.parts = vec![Vec::new(); n];
        exp.text = vec![HashMap::new(); n];
        exp.inst = vec![None; n];
        for i in 0..n {
            let o = &sc.objects[i];
            let rigged = matches!(
                &o.kind,
                Kind::Glb { anim: Some(_), .. } | Kind::Glb { retarget: Some(_), .. } | Kind::Glb { ragdoll: Some(_), .. }
            ) || matches!(&o.kind, Kind::Glb { nla, ik, .. } if !nla.is_empty() || !ik.is_empty())
                || posed[i];
            let weather_grass = sc.world.weather.is_some() && matches!(o.kind, Kind::Grass { .. });
            let is_static = !moves[i] && !other[i] && !rigged && !weather_grass;
            // (local mesh, material, mesh key for reuse)
            let mut parts: Vec<(Rc<MeshData>, usize, String)> = Vec::new();
            match &o.kind {
                Kind::Mesh { mesh, mat, modifiers } => {
                    let height = |mat: &str, inp: &[crate::heighteval::HIn]| -> anyhow::Result<Vec<f32>> {
                        let g = graphs.graphs.get(mat).filter(|g| g.sets & crate::nodes::F_HEIGHT != 0).ok_or_else(|| {
                            anyhow::anyhow!("displace: material \"{mat}\" does not exist or does not link \"height\" in the graph (nodes + out.height)")
                        })?;
                        let mut he = height_eval.borrow_mut();
                        let he = he.get_or_insert_with(|| crate::heighteval::HeightEval::new(&gpu, &graphs.wgsl, &ngp));
                        let t = &mat_tex[mat];
                        Ok(he.eval(&gpu, g.id, [&t[0].view, &t[1].view, &t[2].view], inp))
                    };
                    // Inline meshes (fracture shards) are unique per object: no need to print the whole mesh as a key.
                    // Event-triggered smoke depends on where the object is, so it is cached per object too.
                    let per_object = matches!(mesh, crate::scene::Prim::Inline { .. })
                        || modifiers.iter().any(|m| matches!(m, crate::modifiers::Modifier::Smoke { on_impact, on_break, .. } if *on_impact || *on_break));
                    let key = if per_object { format!("obj{i}{modifiers:?}") } else { format!("{mesh:?}{modifiers:?}") };
                    if let crate::scene::Prim::Geofunc { path, .. } = mesh {
                        anyhow::bail!("object \"{}\": GeoFunc program {path} was not built (read the scene with scene::read)", o.name);
                    }
                    if let Some((path, fmt, up)) = mesh.file() {
                        let p = resolve(path);
                        let im = match imp_cache.get(&format!("{p}{up:?}")) {
                            Some(x) => x.clone(),
                            None => {
                                let x = Rc::new(crate::import::load(&p, fmt, up).map_err(|e| anyhow::anyhow!("object \"{}\": {e:#}", o.name))?);
                                for w in &x.warns {
                                    eprintln!("{}", serde_json::json!({"ev": "warn", "msg": format!("{path}: {w}")}));
                                }
                                imp_cache.insert(format!("{p}{up:?}"), x.clone());
                                x
                            }
                        };
                        if !imp_parts.contains_key(&key) {
                            let mut pm = im.mesh.clone();
                            if !modifiers.is_empty() {
                                let sim_ev = sim.as_ref().map(|s| s.events.as_slice()).unwrap_or(&[]);
                                crate::modifiers::apply_with_events(&mut pm, &crate::modifiers::resolve_paths(modifiers, &resolve), Some(&height), sim_ev, world[i].inverse()).map_err(|e| anyhow::anyhow!("object \"{}\": {e}", o.name))?;
                            }
                            let v: Vec<(u32, Rc<MeshData>)> = pm.mat_slots().into_iter().map(|k| (k, Rc::new(pm.to_meshdata_where(Some(k))))).collect();
                            imp_parts.insert(key.clone(), Rc::new(v));
                        }
                        // the object's `mat` applies to the whole mesh; without it, the MTL materials (face without `usemtl`: the default)
                        let ids = if mat.is_some() || im.mats.is_empty() {
                            Vec::new()
                        } else {
                            imp_mats
                                .entry(p.clone())
                                .or_insert_with(|| {
                                    let fname = std::path::Path::new(&p).file_name().map(|x| x.to_string_lossy().to_string()).unwrap_or_default();
                                    reg_mats(&im.mats, &im.images, &p, None, &|k| format!("obj:{fname}#{}", im.mat_names[k]), &mut mats, &mut gmats, &mut pt_imgs, &mut mat_names, &mut exp.img)
                                })
                                .clone()
                        };
                        for (k, md) in imp_parts[&key].iter() {
                            let m = if mat.is_some() || *k == 0 { mid(mat) } else { ids.get(*k as usize - 1).copied().unwrap_or(default_mat) };
                            parts.push((md.clone(), m, format!("{key}#{k}")));
                        }
                    } else {
                        if !modifiers.is_empty() && !prim_cache.contains_key(&key) {
                            let base = prim_mesh(mesh, &resolve);
                            let mut pm = crate::mesh::Mesh::from_meshdata(&base);
                            let sim_ev = sim.as_ref().map(|s| s.events.as_slice()).unwrap_or(&[]);
                            crate::modifiers::apply_with_events(&mut pm, &crate::modifiers::resolve_paths(modifiers, &resolve), Some(&height), sim_ev, world[i].inverse()).map_err(|e| anyhow::anyhow!("object \"{}\": {e}", o.name))?;
                            prim_cache.insert(key.clone(), Rc::new(pm.to_meshdata()));
                        }
                        let md = prim_cache
                            .entry(key.clone())
                            .or_insert_with(|| Rc::new(crate::mesh::debug_roundtrip(prim_mesh(mesh, &resolve))))
                            .clone();
                        // fracture shards: cut faces (material slot 1) take their own material
                        if let (crate::scene::Prim::Inline { mesh: sm, inner_mat: Some(inner) }, true) = (mesh, modifiers.is_empty()) {
                            for k in sm.mat_slots() {
                                let m = if k == 1 { mid(&Some(inner.clone())) } else { mid(mat) };
                                parts.push((Rc::new(sm.to_meshdata_where(Some(k))), m, format!("{key}#{k}")));
                            }
                        } else {
                            parts.push((md, mid(mat), key));
                        }
                    }
                }
                Kind::Grass { size, count, length, radius, mat, seed } => {
                    let md = Rc::new(crate::mesh::debug_roundtrip(geom::make_grass(*size, *count, *length, *radius, *seed + i as u32)));
                    parts.push((md, mid(mat), format!("grass{i}")));
                }
                Kind::Hair { size, count, length, radius, segments, curl, droop, mat, seed, guides, flatness, twist, guide_normal } => {
                    let md = Rc::new(if guides.is_empty() {
                        geom::make_hair(*size, *count, *length, *radius, *segments, *curl, *droop, seed.wrapping_add(i as u32))
                    } else {
                        crate::groom::locks(guides, *segments, *flatness, *twist, *guide_normal)
                    });
                    if !guides.is_empty() && md.v.is_empty() { anyhow::bail!("hair {i}: expected a guide with two distinct points"); }
                    parts.push((md, mid(mat), format!("hair{i}")));
                }
                Kind::Splat { path, splats, style, scale_mult, max_splats, mat } => {
                    let mut items = splats.clone();
                    if let Some(sp) = path {
                        let full = std::path::PathBuf::from(resolve(sp));
                        let is_spz = full.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("spz")).unwrap_or(false);
                        if is_spz {
                            items.extend(crate::splat::load_spz_splats(&full, *max_splats)?);
                        } else {
                            items.extend(crate::splat::load_ply_splats(&full, *max_splats)?);
                        }
                    }
                    let (v, tris) = crate::splat::build_splat_mesh(&items, style, *scale_mult);
                    let idx: Vec<u32> = tris.into_iter().flat_map(|t| t).collect();
                    let md = Rc::new(MeshData { v, i: idx }.finish_gen());
                    parts.push((md, mid(mat), format!("splat{i}")));
                }
                Kind::Glb { path, flame, .. } => {
                    let p = resolve(path);
                    let g = match glb_cache.get(&p) {
                        Some(g) => g.clone(),
                        None => {
                            let g = Rc::new(geom::load_glb(&p)?);
                            glb_cache.insert(p.clone(), g.clone());
                            g
                        }
                    };
                    let fl = flame.is_some();
                    flame_obj[i] = fl;
                    let key = (p.clone(), fl);
                    if !glb_mats.contains_key(&key) {
                        let fname = std::path::Path::new(&p).file_name().map(|x| x.to_string_lossy().to_string()).unwrap_or_default();
                        let ids = reg_mats(&g.mats, &g.images, &p, *flame, &|k| format!("glb:{fname}#{k}"), &mut mats, &mut gmats, &mut pt_imgs, &mut mat_names, &mut exp.img);
                        glb_mats.insert(key.clone(), ids);
                    }
                    let ids = &glb_mats[&key];
                    let mut extra_anims: Vec<crate::anim::Anim> = Vec::new();
                    if let (Kind::Glb { retarget: Some(rt), .. }, Some(dst_rig)) = (&o.kind, &g.rig) {
                        let rp = resolve(&rt.from);
                        let is_bvh = rp.to_ascii_lowercase().ends_with(".bvh");
                        let (bvh_rig, src_glb);
                        let src_rig: Option<&crate::anim::Rig> = if is_bvh {
                            bvh_rig = match bvh_cache.get(&rp) {
                                Some(x) => x.clone(),
                                None => {
                                    let x = Rc::new(crate::bvh::load(&rp)?);
                                    bvh_cache.insert(rp.clone(), x.clone());
                                    x
                                }
                            };
                            Some(&*bvh_rig)
                        } else {
                            src_glb = match glb_cache.get(&rp) {
                                Some(x) => x.clone(),
                                None => {
                                    let x = Rc::new(geom::load_glb(&rp)?);
                                    glb_cache.insert(rp.clone(), x.clone());
                                    x
                                }
                            };
                            src_glb.rig.as_ref()
                        };
                        if let Some(src_rig) = src_rig {
                            let sai = rt.anim.as_deref().and_then(|a| src_rig.find(a)).unwrap_or(0);
                            if let Some(an) = crate::anim::retarget_anim(src_rig, sai, dst_rig, rt.preset.as_deref(), &rt.map, is_bvh) {
                                extra_anims.push(an);
                            }
                        }
                    }
                    let ai = match (&o.kind, &g.rig) {
                        (Kind::Glb { anim: Some(a), .. }, Some(r)) => r.find(a).map(Some).or(if posed[i] || !extra_anims.is_empty() { Some(None) } else { None }),
                        (Kind::Glb { nla, ik, ragdoll, .. }, Some(_)) if !nla.is_empty() || !ik.is_empty() || !extra_anims.is_empty() || ragdoll.is_some() => Some(None),
                        (_, Some(_)) if posed[i] => Some(None),
                        // shape keys with default weight ≠ 0: needs the morph path even without a pose
                        (_, Some(r)) if r.prims.iter().any(|p| !p.morph_pos.is_empty() && p.morph_default.iter().any(|w| *w != 0.0)) => Some(None),
                        _ => None,
                    };
                    // ragdoll: simulated once per object over the whole frame list
                    let ragdoll = match (&o.kind, &g.rig, ai) {
                        (Kind::Glb { ragdoll: Some(rd), anim_speed, anim_offset, anim_loop, nla, .. }, Some(r), Some(a)) => {
                            let ov = crate::anim::Over::default();
                            let pose_at = |t: f32| r.pose_full(a, t * anim_speed + anim_offset, *anim_loop, &ov, nla, &extra_anims, &[]).0;
                            // the object's world matrix over time: parents, constraints, frames.jsonl and the rigid simulation
                            let track = if moves[i] { world_track(&sc, &st, &order, &curves, sim.as_ref(), frames, i) } else { vec![(0.0, world[i])] };
                            let obj_xf = |t: f32| sample_track(&track, t);
                            crate::physics::simulate_ragdoll(&sc, frames, &obj_xf, r, &pose_at, rd, &o.name).map(|bp| {
                                let mut v: Vec<(f32, HashMap<usize, Mat4>)> = frames
                                    .iter()
                                    .filter_map(|f| bp.get(&f.f).map(|m| (f.t.unwrap_or(f.f as f32 / sc.fps), m.clone())))
                                    .collect();
                                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                                Rc::new(v)
                            })
                        }
                        _ => None,
                    };
                    for (pi, (md, mi)) in g.prims.iter().enumerate() {
                        let m = mi.and_then(|k| ids.get(k).copied()).unwrap_or(default_mat);
                        if let (Some(a), Kind::Glb { anim_speed, anim_offset, anim_loop, nla, ik, skinning, .. }) = (ai, &o.kind) {
                            // this object's own mesh: the vertices change every frame
                            let mesh = push_mesh(md, &mut all_v, &mut all_i, &mut meshes);
                            skin_jobs.push(SkinJob {
                                obj: i, glb: g.clone(), prim: pi, first: meshes[mesh].base as u32, mesh, anim: a,
                                speed: *anim_speed, offset: *anim_offset, looped: *anim_loop, cor: skinning.eq_ignore_ascii_case("cor"),
                                nla: nla.clone(), ik: ik.clone(), extra_anims: extra_anims.clone(), ragdoll: ragdoll.clone(),
                            });
                            skinned_parts.push(Src { mesh, mat: m });
                            continue;
                        }
                        parts.push((Rc::new(md.clone()), m, format!("{p}#{pi}#{fl}")));
                    }
                    if !skinned_parts.is_empty() {
                        rend[i] = Rend::Dyn(std::mem::take(&mut skinned_parts));
                        continue;
                    }
                }
                Kind::Text { size, font, align_x, align_y, mat, .. } => {
                    let base = mid(mat);
                    let mut vars = HashMap::new();
                    for b in &bodies[i] {
                        if b.is_empty() {
                            continue;
                        }
                        let ti = geom::render_text(b, *size, font.as_deref().map(|f| resolve(f)).as_deref(), align_x, align_y)?;
                        let ti_exp = keep.then(|| crate::export::ImgSrc::Rgba { w: ti.w, h: ti.h, rgba: Rc::new(ti.rgba.clone()) });
                        let ti_cpu = if use_pt { Some(Rc::new(crate::pt::Img { w: ti.w, h: ti.h, rgba: ti.rgba.clone(), srgb: true })) } else { None };
                        let t = Rc::new(tex::upload_rgba(&gpu.dev, &gpu.q, ti.w, ti.h, ti.rgba, true, "text"));
                        let mut u = mats[base];
                        u.tint = [u.base[0], u.base[1], u.base[2], 1.0];
                        u.p0[3] = 1.0;
                        u.p1[2] = 0.0;
                        u.g[0] = 1.0;
                        u.x = [0.0; 4];   // text uses only the material color, without the graph
                        let m = add_mat(u, &t, &flat, &white, false, false, &mut mats, &mut gmats);
                        pt_imgs.push([ti_cpu, None, None]);
                        exp.img.push([ti_exp, None, None, None]);
                        mat_names.push(format!("text:{}", o.name));
                        let md = geom::make_plane(ti.size).transformed(&Mat4::from_translation(Vec3::new(ti.offset[0], ti.offset[1], 0.0)));
                        if keep {
                            exp.text[i].insert(b.clone(), (Rc::new(md.clone()), m));
                        }
                        vars.insert(b.clone(), Src { mesh: push_mesh(&md, &mut all_v, &mut all_i, &mut meshes), mat: m });
                    }
                    rend[i] = Rend::Text(vars);
                    continue;
                }
                Kind::Rain { drops, radius, len, mat } => {
                    let md = geom::make_drop(*radius, *len);
                    rend[i] = Rend::Rain { src: Src { mesh: push_mesh(&md, &mut all_v, &mut all_i, &mut meshes), mat: mid(mat) }, drops: drops.clone() };
                    continue;
                }
                Kind::Precipitation(spec) => {
                    let rain_m = if spec.mat.is_some() {
                        mid(&spec.mat)
                    } else {
                        let mut m: Material = serde_json::from_str("{}")?;
                        m.base = [0.78, 0.86, 0.96];
                        m.rough = 0.08;
                        m.alpha = 0.42;
                        let u = mat_u(&m, false, false, false, None);
                        let id = add_mat(u, &white, &flat, &white, true, false, &mut mats, &mut gmats);
                        pt_imgs.push([None, None, None]);
                        exp.img.push([None, None, None, None]);
                        mat_names.push(format!("precip_rain:{}", o.name));
                        id
                    };
                    let snow_m = if spec.snow_mat.is_some() {
                        mid(&spec.snow_mat)
                    } else {
                        let mut m: Material = serde_json::from_str("{}")?;
                        m.base = [0.95, 0.97, 1.0];
                        m.rough = 0.85;
                        m.alpha = 0.92;
                        let u = mat_u(&m, false, false, false, None);
                        let id = add_mat(u, &white, &flat, &white, true, false, &mut mats, &mut gmats);
                        pt_imgs.push([None, None, None]);
                        exp.img.push([None, None, None, None]);
                        mat_names.push(format!("precip_snow:{}", o.name));
                        id
                    };
                    let drop_mesh = push_mesh(&geom::make_drop(1.0, 1.0), &mut all_v, &mut all_i, &mut meshes);
                    let flake_mesh = push_mesh(&geom::make_cyl(1.0, 1.0, 1.0, 6), &mut all_v, &mut all_i, &mut meshes);
                    let splash_mesh = push_mesh(&geom::make_cyl(1.0, 0.7, 1.0, 10), &mut all_v, &mut all_i, &mut meshes);
                    rend[i] = Rend::Precipitation {
                        rain: Src { mesh: drop_mesh, mat: rain_m },
                        snow: Src { mesh: flake_mesh, mat: snow_m },
                        splash: Src { mesh: splash_mesh, mat: rain_m },
                        spec: spec.clone(),
                    };
                    continue;
                }
                Kind::Lightning { from, to, height, seed, strike_id, radius, time_start, strength, color, emit, light_energy, max_segments, mat } => {
                    let ground = to.map(Vec3::from).unwrap_or_else(|| world[i].transform_point3(Vec3::ZERO));
                    let cloud = from.map(Vec3::from).unwrap_or(Vec3::new(ground.x, ground.y, ground.z + height.max(1.0)));
                    let segs = crate::weather::build_lightning_channel(cloud, ground, *seed, *strike_id, *max_segments as usize);
                    let (md, steps) = crate::weather::lightning_mesh_timed(&segs, *radius);
                    let lm = if mat.is_some() {
                        mid(mat)
                    } else {
                        let mut m: Material = serde_json::from_str("{}")?;
                        m.base = *color;
                        m.emit = *color;
                        m.emit_k = *emit;
                        m.unlit = true;
                        let u = mat_u(&m, false, false, false, None);
                        let id = add_mat(u, &white, &flat, &white, false, false, &mut mats, &mut gmats);
                        pt_imgs.push([None, None, None]);
                        exp.img.push([None, None, None, None]);
                        mat_names.push(format!("lightning:{}", o.name));
                        id
                    };
                    let mesh = push_mesh(&md, &mut all_v, &mut all_i, &mut meshes);
                    rend[i] = Rend::Lightning {
                        src: Src { mesh, mat: lm },
                        steps,
                        time_start: *time_start,
                        strength: *strength,
                        emit: *emit,
                        color: *color,
                        light_energy: *light_energy,
                        mid: (cloud + ground) * 0.5,
                        strike_id: *strike_id,
                    };
                    continue;
                }
                Kind::Instance { of, grid, spacing, jitter, spin, seed } => {
                    anyhow::ensure!(*of < i, "instance {i}: \"of\" ({of}) must point to an earlier object");
                    let src = proto[*of].clone().ok_or_else(|| anyhow::anyhow!(
                        "instance {i}: object {of} is not a mesh (empty, light, fog, text, rain or another instance)"
                    ))?;
                    // the copies start from the prototype's position (its `loc/rot/scale` and parents, at load);
                    // the grid is this instancing object's
                    let base = world[*of];
                    let places: Vec<Mat4> = placements(*grid, *spacing, *jitter, *spin, *seed)
                        .into_iter()
                        .map(|p| base * p)
                        .collect();
                    anyhow::ensure!(places.len() <= 65536, "instance {i}: {} copies (max 65536)", places.len());
                    let mut v = Vec::new();
                    for (k, (md, m)) in src.iter().enumerate() {
                        let mesh = *dyn_mesh_cache
                            .entry(format!("inst{i}#{k}"))
                            .or_insert_with(|| push_mesh(md, &mut all_v, &mut all_i, &mut meshes));
                        v.push(Src { mesh, mat: *m });
                    }
                    if keep {
                        exp.inst[i] = Some((src.clone(), places.clone()));
                    }
                    rend[i] = Rend::Inst { parts: v, mats: places };
                    continue;
                }
                Kind::Particles(spec) => {
                    let fts: Vec<(i64, f32)> = frames.iter().map(|f| (f.f, f.t.unwrap_or(f.f as f32 / sc.fps))).collect();
                    let cache = if let Some(cp) = &spec.cache {
                        let p = resolve(cp);
                        crate::particles::load_cache(std::path::Path::new(&p))?
                    } else {
                        let sim_ev = sim.as_ref().map(|s| s.events.as_slice()).unwrap_or(&[]);
                        crate::particles::simulate_with_events(spec, sc.fps, sc.post.gravity, &fts, sim_ev, world[i].inverse())
                    };
                    let mut v = Vec::new();
                    if let Some(of) = spec.of {
                        anyhow::ensure!(of < i, "particles {i}: \"of\" ({of}) must point to an earlier object");
                        let src = proto[of].clone().ok_or_else(|| anyhow::anyhow!("particles {i}: object {of} is not a mesh"))?;
                        for (k, (md, m)) in src.iter().enumerate() {
                            let mesh = *dyn_mesh_cache.entry(format!("ptc{i}#{k}")).or_insert_with(|| push_mesh(md, &mut all_v, &mut all_i, &mut meshes));
                            v.push(Src { mesh, mat: *m });
                        }
                    } else {
                        let md = geom::make_sphere(spec.size.max(0.005), 10);
                        let mesh = push_mesh(&md, &mut all_v, &mut all_i, &mut meshes);
                        v.push(Src { mesh, mat: mid(&spec.mat) });
                    }
                    rend[i] = Rend::Particles { parts: v, cache };
                    continue;
                }
                Kind::Curve { points, cyclic, resolution, trim, widths, radius, sides, steps, caps, miter_scale, mat } => {
                    let eff_radius = match radius {
                        Some(r) => *r,
                        None => {
                            if mat.is_some() || !widths.is_empty() || *trim != [0.0, 1.0] || trimmed[i] {
                                0.02
                            } else {
                                0.0
                            }
                        }
                    };
                    if eff_radius > 0.0 {
                        if let Some(c) = curves[i].as_ref() {
                            let segs = if *cyclic { points.len() } else { points.len().saturating_sub(1) };
                            let st_n = steps.unwrap_or((segs * (*resolution as usize)).clamp(8, 256) as u32).clamp(2, 256);
                            if trimmed[i] {
                                let md = crate::geonodes::curve_to_meshdata_fixed(
                                    c, eff_radius, *sides, st_n, *caps, *miter_scale, *trim, widths,
                                );
                                let mesh = push_mesh(&md, &mut all_v, &mut all_i, &mut meshes);
                                curve_jobs.push(CurveJob {
                                    obj: i,
                                    first: meshes[mesh].base as u32,
                                    mesh,
                                    radius: eff_radius,
                                    sides: *sides,
                                    steps: st_n,
                                    caps: *caps,
                                    miter_scale: *miter_scale,
                                    widths: widths.clone(),
                                    last_trim: *trim,
                                });
                                rend[i] = Rend::Dyn(vec![Src { mesh, mat: mid(mat) }]);
                                continue;
                            } else {
                                let md = Rc::new(
                                    crate::geonodes::curve_to_mesh_opts(
                                        c, eff_radius, *sides, st_n, *caps, *miter_scale, *trim, widths,
                                    ).to_meshdata(),
                                );
                                parts.push((md, mid(mat), format!("curve{i}")));
                            }
                        }
                    }
                }
                _ => {}
            }
            if let Some(spec) = &o.fabric {
                anyhow::ensure!(matches!(o.kind, Kind::Mesh { .. }) && parts.len()==1 && !used_src[i], "fabric requires a single non-instanced mesh");
                let (md, mat, _) = &parts[0];
                anyhow::ensure!(spec.capsules.iter().all(|c| c.object<n), "fabric collider object out of range");
                let sim = crate::fabric::State::new((**md).clone(), spec.clone())?;
                let mesh = push_mesh(md, &mut all_v, &mut all_i, &mut meshes);
                fabrics.push((i, mesh, *mat, sim));
                rend[i] = Rend::Dyn(vec![Src { mesh, mat:*mat }]);
                continue;
            }
            if used_src[i] && !parts.is_empty() {
                proto[i] = Some(parts.iter().map(|(md, m, _)| (md.clone(), *m)).collect());
            }
            if parts.is_empty() {
                continue;
            }
            if keep {
                exp.parts[i] = parts.iter().map(|(md, m, _)| (md.clone(), *m)).collect();
            }
            if is_static {
                for (md, m, _) in parts {
                    let e = buckets.entry((m, vis_key[i].clone())).or_insert_with(|| (MeshData::default(), i, Vec::new()));
                    e.0.append(&md.transformed(&world[i]));
                    if use_pt {
                        e.2.extend(std::iter::repeat(i as u32).take(md.i.len() / 3));
                    }
                }
            } else {
                let mut v = Vec::new();
                for (md, m, key) in parts {
                    let mesh = *dyn_mesh_cache.entry(key).or_insert_with(|| push_mesh(&md, &mut all_v, &mut all_i, &mut meshes));
                    v.push(Src { mesh, mat: m });
                }
                rend[i] = Rend::Dyn(v);
            }
        }
        let mut batches = Vec::new();
        let mut owners: Vec<(u32, Vec<u32>)> = Vec::new();
        let needs_col_bvh = rend.iter().any(|r| matches!(r, Rend::Precipitation { spec, .. } if spec.collide))
            || sc.world.weather.as_ref().is_some_and(|w| w.auto_precip);
        let mut col_tris: Vec<[Vec3; 3]> = Vec::new();
        for ((m, _), (md, rep, objs)) in buckets {
            if needs_col_bvh {
                for tri in md.i.chunks_exact(3) {
                    col_tris.push([
                        Vec3::from(md.v[tri[0] as usize].pos),
                        Vec3::from(md.v[tri[1] as usize].pos),
                        Vec3::from(md.v[tri[2] as usize].pos),
                    ]);
                }
            }
            // split huge batches so the index buffer does not exceed draw limits
            let mesh = push_mesh(&md, &mut all_v, &mut all_i, &mut meshes);
            batches.push(Batch { src: Src { mesh, mat: m }, rep });
            owners.push((meshes[mesh].first / 3, objs));
        }
        let col_bvh = if needs_col_bvh { Some(crate::weather::ColumnBvh::build(col_tris)) } else { None };
        let mut weather_precip: Option<(Src, Src, Src)> = None;
        let mut weather_bolts: Vec<WeatherBolt> = Vec::new();
        if let Some(ref ws) = sc.world.weather {
            if ws.auto_precip {
                let mut rm: Material = serde_json::from_str("{}")?;
                rm.base = [0.78, 0.86, 0.96];
                rm.rough = 0.08;
                rm.alpha = 0.42;
                let rain_m = add_mat(mat_u(&rm, false, false, false, None), &white, &flat, &white, true, false, &mut mats, &mut gmats);
                pt_imgs.push([None, None, None]);
                exp.img.push([None, None, None, None]);
                mat_names.push("weather:rain".into());
                let mut sm: Material = serde_json::from_str("{}")?;
                sm.base = [0.95, 0.97, 1.0];
                sm.rough = 0.85;
                sm.alpha = 0.92;
                let snow_m = add_mat(mat_u(&sm, false, false, false, None), &white, &flat, &white, true, false, &mut mats, &mut gmats);
                pt_imgs.push([None, None, None]);
                exp.img.push([None, None, None, None]);
                mat_names.push("weather:snow".into());
                let drop_mesh = push_mesh(&geom::make_drop(1.0, 1.0), &mut all_v, &mut all_i, &mut meshes);
                let flake_mesh = push_mesh(&geom::make_cyl(1.0, 1.0, 1.0, 6), &mut all_v, &mut all_i, &mut meshes);
                let splash_mesh = push_mesh(&geom::make_cyl(1.0, 0.7, 1.0, 10), &mut all_v, &mut all_i, &mut meshes);
                weather_precip = Some((
                    Src { mesh: drop_mesh, mat: rain_m },
                    Src { mesh: flake_mesh, mat: snow_m },
                    Src { mesh: splash_mesh, mat: rain_m },
                ));
            }
            if ws.auto_lightning {
                let events: Vec<crate::weather::LightningEvent> = if let Some(ref sf) = ws.storm_front {
                    if sf.flashes { sf.events().to_vec() } else { Vec::new() }
                } else {
                    let st0 = ws.evaluate(0.0, Vec3::ZERO);
                    crate::weather::ordinary_storm_events(ws.seed, st0.storm, Vec3::ZERO, 120.0).into_iter().take(8).collect()
                };
                if !events.is_empty() {
                    let mut bm: Material = serde_json::from_str("{}")?;
                    bm.base = [0.74, 0.85, 1.0];
                    bm.emit = [0.74, 0.85, 1.0];
                    bm.emit_k = 60.0;
                    bm.unlit = true;
                    let bolt_m = add_mat(mat_u(&bm, false, false, false, None), &white, &flat, &white, false, false, &mut mats, &mut gmats);
                    pt_imgs.push([None, None, None]);
                    exp.img.push([None, None, None, None]);
                    mat_names.push("weather:lightning".into());
                    for ev in events {
                        let segs = crate::weather::build_lightning_channel(ev.cloud, ev.ground, ws.seed, ev.id, 600);
                        let (md, steps) = crate::weather::lightning_mesh_timed(&segs, 0.35);
                        let mesh = push_mesh(&md, &mut all_v, &mut all_i, &mut meshes);
                        weather_bolts.push(WeatherBolt {
                            id: ev.id,
                            src: Src { mesh, mat: bolt_m },
                            steps,
                            mid: (ev.cloud + ev.ground) * 0.5,
                        });
                    }
                }
            }
        }
        let mut tri_obj = Vec::new();
        if use_pt {
            tri_obj = vec![u32::MAX; all_i.len() / 3];
            for (t0, objs) in owners {
                tri_obj[t0 as usize..t0 as usize + objs.len()].copy_from_slice(&objs);
            }
        }
        let init_sky = if let Some(ref ws) = sc.world.weather {
            if ws.drive_sky && sc.world.hdr.is_none() {
                let st0 = ws.evaluate(0.0, Vec3::ZERO);
                let mut sk = sc.world.sky.clone().unwrap_or_default();
                sk.hour = Some(st0.hour);
                sk.day = st0.day;
                sk.latitude = ws.latitude;
                sk.north = ws.north;
                sk.clouds = Some(ws.to_sky_clouds(&st0));
                Some(sk)
            } else {
                sc.world.sky.clone()
            }
        } else {
            sc.world.sky.clone()
        };
        let env = tex::load_env(&gpu.dev, &gpu.q, sc.world.hdr.as_deref().map(|p| resolve(p)).as_deref(), init_sky.as_ref(), sc.world.color.unwrap_or([0.02, 0.025, 0.035]))?;
        let mut gpu = gpu;
        gpu.upload(&all_v, &all_i, &mats, &ngp, &env);
        debug_assert_eq!(pt_imgs.len(), mats.len());
        eprintln!(
            "{{\"ev\":\"load\",\"gpu\":{:?},\"objects\":{n},\"static_batches\":{},\"vertices\":{},\"triangles\":{},\"materials\":{},\"ms\":{}}}",
            gpu.info,
            batches.len(),
            all_v.len(),
            all_i.len() / 3,
            mats.len(),
            t0.elapsed().as_millis()
        );
        let sc_aov = sc.post.aov.clone();
        let init_air = crate::weather::pack_air(sc.world.air.as_ref());
        Ok(World {
            reveal_at,
            cam: crate::scene::Cam { pos: [0.0, -5.0, 1.6], target: [0.0; 3], lens: 50.0, clip: [0.02, 400.0], fstop: None, focus: None, projection: Proj::Persp, fov: None },
            env: [1.0, 0.0, 0.0, 0.0],
            cam_bg: match sc.world.cam_color { Some(c) => [c[0], c[1], c[2], 1.0], None => [0.0; 4] },
            sc,
            st,
            base_st,
            world,
            order,
            curves,
            curve_jobs,
            fabrics,
            drivers,
            rend,
            batches,
            meshes,
            mats,
            gmats,
            mat_ix,
            flame_obj,
            gpu,
            frame_no: 0,
            skin_jobs,
            sim,
            prev_world: Vec::new(),
            mb_open: None,
            prev_cam: crate::scene::Cam { pos: [0.0; 3], target: [0.0; 3], lens: 50.0, clip: [0.02, 400.0], fstop: None, focus: None, projection: Proj::Persp, fov: None },
            prev_sig: 0,
            have_prev: false,
            proj_warned: false,
            path,
            cpu_v: if use_pt { all_v } else { Vec::new() },
            cpu_i: if use_pt { all_i } else { Vec::new() },
            pt_imgs,
            tri_obj,
            mat_names,
            aov: sc_aov,
            skip_aov: false,
            aov_out: Vec::new(),
            pt: None,
            env_tex: env,
            skin_ver: 0,
            graph_wgsl: graphs.wgsl,
            ngp,
            ngp_ix,
            light_groups,
            exp: keep.then_some(exp),
            weather_mat_wet,
            weather_precip,
            weather_bolts,
            col_bvh,
            weather_sky_key: None,
            cur_air: init_air,
        })
    }

    fn apply(&mut self, f: &Frame) {
        if let Some(c) = &f.cam {
            self.cam = c.clone();
        }
        if let Some(e) = &f.env {
            if let Some(v) = e.world { self.env[0] = v; }
            if let Some(v) = e.dawn { self.env[1] = v; }
            if let Some(v) = e.env_rot { self.env[2] = v; }
            if let Some(v) = e.exposure { self.env[3] = v; }
            if let Some(c) = e.cam_color { self.cam_bg = [c[0], c[1], c[2], 1.0]; }
        }
        for (k, d) in &f.set {
            let i: usize = k.parse().unwrap_or(usize::MAX);
            if let Some(s) = self.st.get_mut(i) {
                let Delta { loc, rot, scale, hide, energy, emit_k, body, anim_t, bones, morph, path_offset, trim, variation } = d;
                if let Some(vname) = variation {
                    if let Some(base) = self.base_st.get(i).and_then(|x| x.as_ref()) {
                        s.loc = base.loc;
                        s.rot = base.rot;
                        s.scale = base.scale;
                        s.hide = base.hide;
                        s.emit_k = base.emit_k;
                        s.body = base.body.clone();
                        s.mat_override = None;
                        s.pose.bones.clear();
                        s.pose.morph.clear();
                    }
                    if !vname.is_empty() {
                        if let Some(vs) = self.sc.objects[i].variations.get(vname) {
                            if let Some(v) = vs.loc { s.loc = v.into(); }
                            if let Some(v) = vs.rot { s.rot = v.into(); }
                            if let Some(v) = vs.scale { s.scale = v.into(); }
                            if let Some(v) = vs.hide { s.hide = v; }
                            if let Some(v) = vs.emit_k { s.emit_k = v; }
                            if let Some(v) = &vs.body { s.body = v.clone(); }
                            if let Some(m) = &vs.mat { s.mat_override = self.mat_ix.get(m).copied(); }
                            if let Some(b) = &vs.bones {
                                for (bn, p) in b {
                                    s.pose.bones.insert(bn.clone(), (Vec3::from(p.rot), Vec3::from(p.loc), p.scale.map(Vec3::from)));
                                }
                            }
                            if let Some(m) = &vs.morph {
                                for (mk, v) in m {
                                    s.pose.morph.insert(mk.clone(), *v);
                                }
                            }
                        }
                    }
                }
                if let Some(v) = anim_t { s.anim_t = Some(*v); }
                if let Some(v) = path_offset { s.path_offset = Some(*v); }
                if let Some(v) = trim { s.trim = *v; }
                if let Some(b) = bones {
                    for (k, p) in b {
                        s.pose.bones.insert(k.clone(), (Vec3::from(p.rot), Vec3::from(p.loc), p.scale.map(Vec3::from)));
                    }
                }
                if let Some(m) = morph {
                    for (k, v) in m {
                        s.pose.morph.insert(k.clone(), *v);
                    }
                }
                if let Some(v) = loc { s.loc = (*v).into(); }
                if let Some(v) = rot { s.rot = (*v).into(); }
                if let Some(v) = scale { s.scale = (*v).into(); }
                if let Some(v) = hide { s.hide = *v; }
                if let Some(v) = energy { s.energy = *v; }
                if let Some(v) = emit_k { s.emit_k = *v; }
                if let Some(v) = body { s.body = v.clone(); }
            }
        }
        for (name, d) in &f.mat {
            if let Some(&i) = self.mat_ix.get(name) {
                let m = &mut self.mats[i];
                if let Some(v) = d.emit_k { m.emit[3] = v; }
                if let Some(v) = d.rough { m.p0[0] = v; }
                if let Some(v) = d.alpha { m.base[3] = v; }
                if let Some(v) = d.base { m.base[0] = v[0]; m.base[1] = v[1]; m.base[2] = v[2]; }
                if let Some(v) = d.rain_skin { m.p5[0] = v.clamp(0.0, 1.0); }
            }
            for (n, ins) in &d.nodes {
                for (i, v) in ins {
                    if let Some(&k) = self.ngp_ix.get(&(name.clone(), n.clone(), i.clone())) {
                        self.ngp[k] = match v {
                            crate::scene::NVal::N(x) => [*x, *x, *x, 0.0],
                            crate::scene::NVal::V(x) => [x[0], x[1], x[2], 0.0],
                        };
                    }
                }
            }
        }
        if f.mat.values().any(|d| !d.nodes.is_empty()) {
            self.gpu.write_ngp(&self.ngp);
        }
    }

    fn eval_drivers(&mut self, frame: i64, t: f32) {
        use crate::drivers::Prop;
        for di in 0..self.drivers.len() {
            let mut env: HashMap<&str, f64> = HashMap::new();
            env.insert("t", t as f64);
            env.insert("time", t as f64);
            env.insert("f", frame as f64);
            env.insert("frame", frame as f64);
            for (k, prop) in &self.drivers[di].vars {
                let val: f32 = match prop {
                    Prop::Time => t,
                    Prop::Frame => frame as f32,
                    Prop::AudioLow => crate::video::audio_bands_procedural(t)[0],
                    Prop::AudioMid => crate::video::audio_bands_procedural(t)[1],
                    Prop::AudioHigh => crate::video::audio_bands_procedural(t)[2],
                    Prop::AudioEnergy => crate::video::audio_bands_procedural(t)[3],
                    Prop::ObjLoc(i, a) => self.st[*i].loc[*a],
                    Prop::ObjRot(i, a) => self.st[*i].rot[*a],
                    Prop::ObjScale(i, a) => self.st[*i].scale[*a],
                    Prop::ObjEnergy(i) => self.st[*i].energy,
                    Prop::ObjEmitK(i) => self.st[*i].emit_k,
                    Prop::ObjPathOffset(i) => self.st[*i].path_offset.unwrap_or(0.0),
                    Prop::ObjHide(i) => if self.st[*i].hide { 1.0 } else { 0.0 },
                    Prop::ObjMorph(i, m) => self.st[*i].pose.morph.get(m).copied().unwrap_or(0.0),
                    Prop::ObjBoneRot(i, b, a) => self.st[*i].pose.bones.get(b).map(|x| x.0[*a]).unwrap_or(0.0),
                    Prop::ObjBoneLoc(i, b, a) => self.st[*i].pose.bones.get(b).map(|x| x.1[*a]).unwrap_or(0.0),
                    Prop::MatRough(m) => self.mat_ix.get(m).map(|&i| self.mats[i].p0[0]).unwrap_or(0.5),
                    Prop::MatAlpha(m) => self.mat_ix.get(m).map(|&i| self.mats[i].base[3]).unwrap_or(1.0),
                    Prop::MatEmitK(m) => self.mat_ix.get(m).map(|&i| self.mats[i].emit[3]).unwrap_or(0.0),
                    Prop::MatBase(m, a) => self.mat_ix.get(m).map(|&i| self.mats[i].base[*a]).unwrap_or(0.8),
                };
                env.insert(k.as_str(), val as f64);
            }
            let out = crate::drivers::eval(&self.drivers[di].ast, &env) as f32;
            match &self.drivers[di].target {
                Prop::ObjLoc(i, a) => self.st[*i].loc[*a] = out,
                Prop::ObjRot(i, a) => self.st[*i].rot[*a] = out,
                Prop::ObjScale(i, a) => self.st[*i].scale[*a] = out,
                Prop::ObjEnergy(i) => self.st[*i].energy = out,
                Prop::ObjEmitK(i) => self.st[*i].emit_k = out,
                Prop::ObjPathOffset(i) => self.st[*i].path_offset = Some(out),
                Prop::ObjHide(i) => self.st[*i].hide = out >= 0.5,
                Prop::ObjMorph(i, m) => { self.st[*i].pose.morph.insert(m.clone(), out); }
                Prop::ObjBoneRot(i, b, a) => {
                    let e = self.st[*i].pose.bones.entry(b.clone()).or_insert((Vec3::ZERO, Vec3::ZERO, None));
                    e.0[*a] = out;
                }
                Prop::ObjBoneLoc(i, b, a) => {
                    let e = self.st[*i].pose.bones.entry(b.clone()).or_insert((Vec3::ZERO, Vec3::ZERO, None));
                    e.1[*a] = out;
                }
                Prop::MatRough(m) => if let Some(&i) = self.mat_ix.get(m) { self.mats[i].p0[0] = out; },
                Prop::MatAlpha(m) => if let Some(&i) = self.mat_ix.get(m) { self.mats[i].base[3] = out; },
                Prop::MatEmitK(m) => if let Some(&i) = self.mat_ix.get(m) { self.mats[i].emit[3] = out; },
                Prop::MatBase(m, a) => if let Some(&i) = self.mat_ix.get(m) { self.mats[i].base[*a] = out; },
                Prop::Time | Prop::Frame | Prop::AudioLow | Prop::AudioMid | Prop::AudioHigh | Prop::AudioEnergy => {}
            }
        }
    }

    /// The scene in the state of the last applied frame (`frame`), for the exporters: visible objects with their
    /// local meshes (modifiers applied, skeletons in the frame pose) and world matrix, materials and warnings.
    /// Needs `load_opts(.., keep = true)`.
    pub fn export(&self, tq: f32) -> anyhow::Result<(crate::export::ExpScene, Vec<String>)> {
        use crate::export::{ExpMat, ExpObj, ExpScene, ImgSrc};
        let ex = self.exp.as_ref().ok_or_else(|| anyhow::anyhow!("export: world loaded without keep"))?;
        let mut warns: Vec<String> = Vec::new();
        // (object, the object's emission strength when it overrides it, as in the `Rend::Dyn` draw)
        let mut objs: Vec<(ExpObj, Option<f32>)> = Vec::new();
        for (i, o) in self.sc.objects.iter().enumerate() {
            let s = &self.st[i];
            if s.hide {
                continue;
            }
            let w = self.world[i];
            let skinned = self.skin_jobs.iter().any(|j| j.obj == i);
            let dyn_ek = matches!(self.rend[i], Rend::Dyn(_)) && !self.flame_obj[i] && s.emit_k >= 0.0;
            if self.flame_obj[i] {
                warns.push(format!("object \"{}\": flame (painted flame) is not exported", o.name));
            }
            let parts: Vec<(Rc<MeshData>, usize)>;
            let mut xf = vec![w];
            if let Some((p, places)) = &ex.inst[i] {
                // as in the draw: instance object matrix × position of each copy
                parts = p.clone();
                xf = places.iter().map(|m| w * *m).collect();
            } else if let Some(p) = ex.text[i].get(&s.body) {
                parts = vec![p.clone()];
            } else if let (Rend::Dyn(src), true) = (&self.rend[i], skinned) {
                let mut v = Vec::new();
                for j in self.skin_jobs.iter().filter(|j| j.obj == i) {
                    let Some(vs) = skin_of(s, j, tq, &self.world) else { continue };
                    let mat = s.mat_override.unwrap_or_else(|| src.iter().find(|x| x.mesh == j.mesh).map(|x| x.mat).unwrap_or(0));
                    v.push((Rc::new(MeshData { v: vs, i: j.glb.prims[j.prim].0.i.clone() }), mat));
                }
                parts = v;
            } else if let Some((_, _, mat, sim)) = self.fabrics.iter().find(|j| j.0==i) {
                parts = vec![(Rc::new(sim.mesh.clone()), s.mat_override.unwrap_or(*mat))];
            } else if let Some(cj) = self.curve_jobs.iter().find(|j| j.obj == i) {
                if s.trim[1] > s.trim[0] + 1e-6 {
                    if let Some(c) = self.curves[i].as_ref() {
                        let md = crate::geonodes::curve_to_mesh_opts(
                            c, cj.radius, cj.sides, cj.steps, cj.caps, cj.miter_scale, s.trim, &cj.widths,
                        ).to_meshdata();
                        let mat = s.mat_override.unwrap_or_else(|| match &self.rend[i] {
                            Rend::Dyn(src) => src.first().map(|x| x.mat).unwrap_or(0),
                            _ => 0,
                        });
                        parts = vec![(Rc::new(md), mat)];
                    } else {
                        parts = Vec::new();
                    }
                } else {
                    parts = Vec::new();
                }
            } else {
                parts = if let Some(mo) = s.mat_override {
                    ex.parts[i].iter().map(|(m, _)| (m.clone(), mo)).collect()
                } else {
                    ex.parts[i].clone()
                };
                if parts.is_empty() && matches!(o.kind, Kind::Rain { .. } | Kind::Precipitation(_) | Kind::Lightning { .. } | Kind::Fog { .. }) {
                    warns.push(format!("object \"{}\": rain and fog are not exported", o.name));
                }
            }
            let parts: Vec<_> = parts.into_iter().filter(|(m, _)| !m.i.is_empty()).collect();
            if !parts.is_empty() {
                objs.push((ExpObj { name: o.name.clone(), parts, xf }, dyn_ek.then_some(s.emit_k)));
            }
        }
        anyhow::ensure!(!objs.is_empty(), "export: nothing visible with a mesh in this frame");
        let mut imgs: Vec<ImgSrc> = Vec::new();
        let mut seen: HashMap<String, usize> = HashMap::new();
        let mut mats: Vec<ExpMat> = Vec::new();
        // scene material (index in `self.mats`) with the effective emission strength → exported material
        let mut made: HashMap<(usize, u32), usize> = HashMap::new();
        let mut warned = std::collections::HashSet::new();
        let mut out_objs = Vec::new();
        for (mut ob, ek) in objs {
            for part in ob.parts.iter_mut() {
                let k = part.1;
                let u = &self.mats[k];
                let strength = ek.unwrap_or(u.emit[3]);
                let key = (k, strength.to_bits());
                if let Some(&id) = made.get(&key) {
                    part.1 = id;
                    continue;
                }
                let name = self.mat_names[k].clone();
                if warned.insert(k) {
                    let mut why: Vec<&str> = Vec::new();
                    if u.x[0] > 0.0 { why.push("node graph (the fixed value is exported; use `lampiao bake` to bake it)"); }
                    if u.f[0] > 0.5 && u.f[1] < 0.5 { why.push("height bump_tex (glTF only has normal maps)"); }
                    if u.p1[2] > 0.5 { why.push("box_map"); }
                    if u.p1[3] > 0.5 { why.push("plaster"); }
                    if u.p1[1] > 0.0 { why.push("wet"); }
                    if (u.p0[3] - 1.0).abs() > 1e-6 && u.tint[3] > 0.5 { why.push("tex_scale"); }
                    if u.g[1] > 0.0 || u.g[2] > 0.5 { why.push("toon/unlit"); }
                    if u.g[3] > 0.0 { why.push("subsurface"); }
                    if !why.is_empty() {
                        warns.push(format!("material \"{name}\": {} not included in the export", why.join(", ")));
                    }
                }
                // each image only counts if the material uses it: color (tint.w), normal map (f.x and f.y),
                // metal/roughness (f.w), emission (f.z, and only with strength > 0)
                let on = [u.tint[3] > 0.5, u.f[0] > 0.5 && u.f[1] > 0.5, u.f[3] > 0.5, u.f[2] > 0.5 && strength > 0.0];
                let mut img = [None; 4];
                for slot in 0..4 {
                    let Some(src) = ex.img[k][slot].clone().filter(|_| on[slot]) else { continue };
                    let key = match &src {
                        ImgSrc::File(p) => format!("f:{p}"),
                        ImgSrc::Rgba { rgba, .. } => format!("r:{:p}", Rc::as_ptr(rgba)),
                    };
                    let n = imgs.len();
                    let id = *seen.entry(key).or_insert(n);
                    if id == n {
                        imgs.push(src);
                    }
                    img[slot] = Some(id);
                }
                // as in the shader: with an emission texture, emission = texture × strength (the `emit` color does not count)
                let emit = if img[3].is_some() { [strength; 3] } else { [u.emit[0] * strength, u.emit[1] * strength, u.emit[2] * strength] };
                let name = if made.keys().any(|(m, _)| *m == k) { format!("{name}@{strength}") } else { name };
                mats.push(ExpMat {
                    name,
                    base: if u.tint[3] > 0.5 { [u.tint[0], u.tint[1], u.tint[2], u.base[3]] } else { u.base },
                    rough: u.p0[0],
                    metal: u.p0[1],
                    emit,
                    transm: u.p0[2],
                    blend: self.gmats[k].blend,
                    mask: u.g[0] > 0.5,
                    nearest: self.gmats[k].nearest,
                    img,
                    pbr: crate::export::PbrExt {
                        ior: u.p2[0],
                        coat: u.p2[1],
                        coat_rough: u.p2[2],
                        sheen: u.p2[3],
                        sheen_tint: [u.p3[0], u.p3[1], u.p3[2]],
                        spec_tint: [u.p4[0], u.p4[1], u.p4[2]],
                        aniso: u.p3[3],
                        thin_film: u.p4[3],
                        dispersion: u.x[2],
                    },
                });
                made.insert(key, mats.len() - 1);
                part.1 = mats.len() - 1;
            }
            out_objs.push(ob);
        }
        Ok((ExpScene { objs: out_objs, mats, imgs }, warns))
    }

    /// Applies the frame's changes and, if `render`, returns the RGBA image (w, h, bytes).
    /// Visible objects in the current state (after applying the last frame).
    pub fn visible_count(&self) -> usize {
        self.st.iter().filter(|s| !s.hide).count()
    }

    /// Morph-target (shape key) names of object `i`, from every deformable part; `None` when it has none.
    pub fn morph_names(&self, i: usize) -> Option<std::collections::BTreeSet<String>> {
        let mut out = std::collections::BTreeSet::new();
        let mut any = false;
        for j in self.skin_jobs.iter().filter(|j| j.obj == i) {
            if let Some(p) = j.glb.rig.as_ref().and_then(|r| r.prims.get(j.prim)) {
                any |= !p.morph_pos.is_empty();
                out.extend(p.morph_names.iter().cloned());
            }
        }
        any.then_some(out)
    }

    /// Shape keys of object `i` whose offsets are all zero in every part that has them (created but never sculpted).
    pub fn empty_morphs(&self, i: usize) -> std::collections::BTreeSet<String> {
        let mut seen: std::collections::BTreeMap<String, bool> = Default::default();
        for j in self.skin_jobs.iter().filter(|j| j.obj == i) {
            if let Some(p) = j.glb.rig.as_ref().and_then(|r| r.prims.get(j.prim)) {
                for (k, name) in p.morph_names.iter().enumerate() {
                    let empty = p.morph_pos.get(k).is_none_or(|d| d.iter().all(|v| v.iter().all(|x| x.abs() < 1e-7)));
                    *seen.entry(name.clone()).or_insert(true) &= empty;
                }
            }
        }
        seen.into_iter().filter(|(_, e)| *e).map(|(n, _)| n).collect()
    }

    pub fn frame(&mut self, f: &Frame, render: bool) -> Option<(u32, u32, crate::gpu::Pix)> {
        let prev_cam = self.cam.clone();
        for &(i, _, own) in &self.reveal_at {
            self.st[i].hide = own;
        }
        self.apply(f);
        for r in &mut self.reveal_at {
            r.2 = self.st[r.0].hide;
            if f.f < r.1 {
                self.st[r.0].hide = true;
            }
        }
        if let Some(p) = self.sim.as_ref().and_then(|s| s.poses.get(&f.f)) {
            for &(i, l, r) in p {
                self.st[i].loc = l;
                self.st[i].rot = r;
            }
        }
        if !self.drivers.is_empty() {
            let tq = f.t.unwrap_or(f.f as f32 / self.sc.fps);
            self.eval_drivers(f.f, tq);
        }
        let mb = self.sc.post.motion_blur.clamp(0.0, 1.0);
        if mb > 0.0 {
            self.prev_world.clone_from(&self.world);
        }
        for k in 0..self.order.len() {
            let i = self.order[k];
            let l = local(&self.st[i]);
            let mut m = match self.sc.objects[i].parent { Some(p) => self.world[p] * l, None => l };
            if !self.sc.objects[i].constraints.is_empty() {
                m = crate::constraints::apply_constraints(m, &self.sc.objects[i].constraints, &self.world, &self.curves, self.st[i].path_offset);
            }
            self.world[i] = m;
        }
        // Integrate skipped frames too. A fresh World starts each shot at rest.
        for (i, mesh, _, sim) in &mut self.fabrics {
            sim.colliders(self.world[*i], &self.world);
            sim.advance(f.t.unwrap_or(f.f as f32 / self.sc.fps), self.world[*i]);
            if !render { continue; }
            let v = &sim.mesh.v;
            let m = &mut self.meshes[*mesh];
            let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for x in v {
                lo = lo.min(Vec3::from(x.pos));
                hi = hi.max(Vec3::from(x.pos));
            }
            m.lo = lo;
            m.hi = hi;
            m.center = (lo + hi) * 0.5;
            self.gpu.write_verts(m.base as u32, v);
            if !self.cpu_v.is_empty() {
                let a = m.base as usize;
                self.cpu_v[a..a+v.len()].copy_from_slice(v);
            }
            self.skin_ver += 1;
        }
        // visibility signature: a set change = a cut (no blur between shots)
        let mut sig: u64 = 1469598103934665603;
        for (i, s) in self.st.iter().enumerate() {
            if s.hide {
                sig = (sig ^ i as u64).wrapping_mul(1099511628211);
            }
        }
        let cut = !self.have_prev
            || sig != self.prev_sig
            || (self.path && (self.cam.projection != Proj::Persp || prev_cam.projection != Proj::Persp))
            || (Vec3::from(prev_cam.pos) - Vec3::from(self.cam.pos)).length() > 0.6
            || (Vec3::from(prev_cam.target) - Vec3::from(self.cam.target)).length() > 1.5
            || (prev_cam.lens - self.cam.lens).abs() > 1.0;
        self.prev_sig = sig;
        self.have_prev = true;
        // path: each sample has its instant in the shutter [f - mb, f]; here only the opening
        self.mb_open = None;
        if self.path && mb > 0.0 && !cut && self.prev_world.len() == self.world.len() {
            let u0 = 1.0 - mb;
            let open = self.prev_world.iter().zip(&self.world).map(|(a, b)| lerp_m(a, b, u0)).collect();
            let e0 = Vec3::from(prev_cam.pos).lerp(Vec3::from(self.cam.pos), u0);
            let g0 = Vec3::from(prev_cam.target).lerp(Vec3::from(self.cam.target), u0);
            self.mb_open = Some((open, e0, g0, mb / self.sc.fps));
        }
        self.prev_cam = prev_cam;
        if !render {
            return None;
        }
        // skeletons: frame pose (once per frame, even with motion blur)
        let tq = f.t.unwrap_or(f.f as f32 / self.sc.fps);
        for j in &self.skin_jobs {
            let s = &self.st[j.obj];
            if s.hide {
                continue;
            }
            if let Some(v) = skin_of(s, j, tq, &self.world) {
                // the draw's box becomes the pose's: it is what lets the character be culled from the
                // shadow layers that cannot see it (the file's box is the rest pose's)
                let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                for x in &v {
                    let p = Vec3::from(x.pos);
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
                if lo.x <= hi.x {
                    self.meshes[j.mesh].lo = lo;
                    self.meshes[j.mesh].hi = hi;
                }
                self.gpu.write_verts(j.first, &v);
                if !self.cpu_v.is_empty() {
                    let f0 = j.first as usize;
                    self.cpu_v[f0..f0 + v.len()].copy_from_slice(&v);
                    self.skin_ver += 1;
                }
            }
        }
        // animatable trimmed curves: rebuild fixed-topology vertices on GPU when `trim` changes
        for j in &mut self.curve_jobs {
            let s = &self.st[j.obj];
            if s.hide || s.trim == j.last_trim {
                continue;
            }
            if let Some(c) = self.curves[j.obj].as_ref() {
                let md = crate::geonodes::curve_to_meshdata_fixed(
                    c, j.radius, j.sides, j.steps, j.caps, j.miter_scale, s.trim, &j.widths,
                );
                let (lo, hi) = md.bounds();
                if lo.x <= hi.x {
                    self.meshes[j.mesh].lo = lo;
                    self.meshes[j.mesh].hi = hi;
                }
                self.gpu.write_verts(j.first, &md.v);
                if !self.cpu_v.is_empty() {
                    let f0 = j.first as usize;
                    self.cpu_v[f0..f0 + md.v.len()].copy_from_slice(&md.v);
                    self.skin_ver += 1;
                }
                j.last_trim = s.trim;
            }
        }
        let n = if mb > 0.0 && !cut && !self.path { self.sc.post.mb_samples.clamp(2, 32) } else { 1 };
        let t = f.t.unwrap_or(f.f as f32 / self.sc.fps);
        // px values written for the scene width; a frame with another width (cover, `look`) scales them
        let ref_w = self.sc.comp_ref_width.unwrap_or(self.sc.width).max(1);
        let frame_no = f.f;
        let apply_comp = move |res: Option<(u32, u32, crate::gpu::Pix)>, nodes: &[crate::compositor::CompNode]| {
            res.map(|(w, h, p)| (w, h, crate::compositor::apply_at(p, w, h, nodes, w as f32 / ref_w as f32, frame_no)))
        };
        if n == 1 {
            let (e, g) = (Vec3::from(self.cam.pos), Vec3::from(self.cam.target));
            let res = self.draw(f, e, g, t, (0, 1));
            return apply_comp(res, &self.sc.compositor);
        }
        let cur = self.world.clone();
        let (e0, g0) = (Vec3::from(self.prev_cam.pos), Vec3::from(self.prev_cam.target));
        let (e1, g1) = (Vec3::from(self.cam.pos), Vec3::from(self.cam.target));
        let mut res = None;
        for s in 0..n {
            // shutter ending at the frame: [f - mb, f]
            let u = 1.0 - mb * (1.0 - (s as f32 + 0.5) / n as f32);
            for i in 0..cur.len() {
                self.world[i] = lerp_m(&self.prev_world[i], &cur[i], u);
            }
            res = self.draw(f, e0.lerp(e1, u), g0.lerp(g1, u), t - (1.0 - u) / self.sc.fps, (s, n));
        }
        self.world = cur;
        apply_comp(res, &self.sc.compositor)
    }

    fn draw(&mut self, f: &Frame, eye: Vec3, tgt: Vec3, t: f32, sub: (u32, u32)) -> Option<(u32, u32, crate::gpu::Pix)> {
        // ---- unified procedural weather update (sky/clouds, exponential air, dynamic wetness)
        let wst = self.sc.world.weather.as_ref().map(|ws| ws.evaluate(t, eye));
        if let (Some(ws), Some(st)) = (self.sc.world.weather.as_ref(), wst.as_ref()) {
            for &(mi, base_rs, factor) in &self.weather_mat_wet {
                self.mats[mi].p5[0] = (base_rs + st.wetness * factor).clamp(0.0, 1.0);
            }
            if ws.drive_sky && self.sc.world.hdr.is_none() {
                let key = ((t * 24.0).round() as i32, (st.charge * 100.0).round() as i32, (st.clouds * 100.0).round() as i32);
                if self.weather_sky_key != Some(key) {
                    let mut sk = self.sc.world.sky.clone().unwrap_or_default();
                    sk.hour = Some(st.hour);
                    sk.day = st.day;
                    sk.latitude = ws.latitude;
                    sk.north = ws.north;
                    sk.clouds = Some(ws.to_sky_clouds(st));
                    if let Ok(env) = tex::load_env(&self.gpu.dev, &self.gpu.q, None, Some(&sk), self.sc.world.color.unwrap_or([0.02, 0.025, 0.035])) {
                        self.env_tex = env;
                        self.gpu.update_env(&self.env_tex);
                        if let Some(pt) = &mut self.pt {
                            pt.update_env_cdf(&self.gpu, &self.env_tex.cdf);
                        }
                        self.weather_sky_key = Some(key);
                    }
                }
            }
            self.cur_air = if let Some(ref explicit) = self.sc.world.air {
                crate::weather::pack_air(Some(explicit))
            } else if ws.drive_air {
                let a = ws.to_air(st);
                crate::weather::pack_air(Some(&a))
            } else {
                ([0.0; 4], [0.0; 4])
            };
        } else {
            self.cur_air = crate::weather::pack_air(self.sc.world.air.as_ref());
        }
        let sc = &self.sc;
        let (w, h) = (f.width.unwrap_or(sc.width), f.height.unwrap_or(sc.height));
        let ss = sc.ss.clamp(1, 2);
        // ---- camera (36 mm sensor on the longer side, like Blender in AUTO)
        let cam = &self.cam;
        if !self.path && cam.projection != Proj::Persp && !self.proj_warned {
            self.proj_warned = true;
            eprintln!("{{\"ev\":\"warn\",\"msg\":\"panoramic camera ({}) is only supported by the path engine; raster used perspective\",\"frame\":{}}}",
                match cam.projection { Proj::Equirect => "equirect", Proj::Fisheye => "fisheye", Proj::Persp => "persp" }, f.f);
        }
        let aspect = w as f32 / h as f32;
        let half = (18.0 / cam.lens).atan();
        let fovy = if w >= h { 2.0 * (half.tan() / aspect).atan() } else { 2.0 * half };
        let up = if (tgt - eye).normalize_or_zero().z.abs() > 0.999 { Vec3::Y } else { Vec3::Z };
        let view = Mat4::look_at_rh(eye, tgt, up);
        let proj = Mat4::perspective_infinite_reverse_rh(fovy, aspect, cam.clip[0].max(0.005));
        let vp = proj * view;
        let fwd = (tgt - eye).normalize_or_zero();

        // ---- instances and draws
        let mut inst: Vec<Instance> = Vec::new();
        let mut draws: Vec<Draw> = Vec::new();
        let ident = Mat4::IDENTITY.to_cols_array_2d();
        let mut transp: Vec<(f32, Draw)> = Vec::new();
        let push = |src: Src, obj: u32, m: Mat4, prm: [f32; 4], shadow: bool, cam: bool, inst: &mut Vec<Instance>, draws: &mut Vec<Draw>, transp: &mut Vec<(f32, Draw)>, meshes: &[MeshRange], gm: &[GpuMat]| {
            let mr = &meshes[src.mesh];
            let k = inst.len() as u32;
            inst.push(Instance { m: m.to_cols_array_2d(), prm });
            let (lo, hi) = box_in_world(mr.lo, mr.hi, &m);
            let d = Draw { first_index: mr.first, index_count: mr.count, base_vertex: mr.base, mat: src.mat, inst: k..k + 1, shadow, cam, lo, hi, obj };
            if gm[src.mat].blend {
                transp.push((m.transform_point3(mr.center).distance(eye), d));
            } else {
                draws.push(d);
            }
        };
        for b in &self.batches {
            if self.st[b.rep].hide {
                continue;
            }
            let vis = self.sc.objects[b.rep].vis.clone();
            let _ = ident;
            push(b.src, u32::MAX, Mat4::IDENTITY, [b.src.mat as f32, -1.0, 0.0, vis.bits()], vis.shadow, vis.cam, &mut inst, &mut draws, &mut transp, &self.meshes, &self.gmats);
        }
        for (i, r) in self.rend.iter().enumerate() {
            let s = &self.st[i];
            if s.hide {
                continue;
            }
            let vis = self.sc.objects[i].vis.clone();
            match r {
                Rend::Dyn(v) => {
                    if matches!(self.sc.objects[i].kind, Kind::Curve { .. }) && s.trim[1] <= s.trim[0] + 1e-6 {
                        continue;
                    }
                    let fl = if self.flame_obj[i] { s.emit_k } else { 0.0 };
                    let ek = if self.flame_obj[i] { -1.0 } else { s.emit_k };
                    let mut wm = self.world[i];
                    if let (Kind::Grass { .. }, Some(ref st)) = (&self.sc.objects[i].kind, &wst) {
                        let p0 = wm.transform_point3(Vec3::ZERO);
                        let bend = crate::weather::wind_bend(glam::Vec2::new(p0.x, p0.y), st);
                        let shear = Mat4::from_cols(
                            glam::Vec4::X,
                            glam::Vec4::Y,
                            glam::Vec4::new(bend.x, bend.y, 1.0, 0.0),
                            glam::Vec4::W,
                        );
                        wm = wm * shear;
                    }
                    for src in v {
                        let mat = s.mat_override.unwrap_or(src.mat);
                        push(Src { mesh: src.mesh, mat }, i as u32, wm, [mat as f32, ek, fl, vis.bits()], vis.shadow, vis.cam, &mut inst, &mut draws, &mut transp, &self.meshes, &self.gmats);
                    }
                }
                Rend::Text(vars) => {
                    if let Some(src) = vars.get(&s.body) {
                        push(*src, i as u32, self.world[i], [src.mat as f32, -1.0, 0.0, vis.bits()], vis.shadow, vis.cam, &mut inst, &mut draws, &mut transp, &self.meshes, &self.gmats);
                    }
                }
                Rend::Inst { parts, mats } => {
                    // one call per part, with all copies in a single instance range (real instancing)
                    for src in parts {
                        let mr = &self.meshes[src.mesh];
                        let k0 = inst.len() as u32;
                        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                        for m in mats {
                            let wm = self.world[i] * *m;
                            inst.push(Instance { m: wm.to_cols_array_2d(), prm: [src.mat as f32, -1.0, 0.0, vis.bits()] });
                            let (a, b) = box_in_world(mr.lo, mr.hi, &wm);
                            lo = lo.min(a);
                            hi = hi.max(b);
                        }
                        let k1 = inst.len() as u32;
                        let d = Draw { first_index: mr.first, index_count: mr.count, base_vertex: mr.base, mat: src.mat, inst: k0..k1, shadow: vis.shadow, cam: vis.cam, lo, hi, obj: i as u32 };
                        if self.gmats[src.mat].blend {
                            // glass/transparent: sort by the arrangement's center (the object origin)
                            transp.push((self.world[i].transform_point3(Vec3::ZERO).distance(eye), d));
                        } else {
                            draws.push(d);
                        }
                    }
                }
                Rend::Rain { src, drops } => {
                    let mr = &self.meshes[src.mesh];
                    let k0 = inst.len() as u32;
                    for d in drops {
                        let (x, y, z, hh, v) = (d[0], d[1], d[2], d[3].max(0.01), d[4]);
                        let zz = (z - v * t).rem_euclid(hh);
                        let m = self.world[i] * Mat4::from_translation(Vec3::new(x + 0.12 * (zz / hh), y, zz));
                        inst.push(Instance { m: m.to_cols_array_2d(), prm: [src.mat as f32, -1.0, 0.0, vis.bits()] });
                    }
                    let k1 = inst.len() as u32;
                    // a drop casts no shadow: the stored box is only the mesh's
                    draws.push(Draw { first_index: mr.first, index_count: mr.count, base_vertex: mr.base, mat: src.mat, inst: k0..k1, shadow: false, cam: vis.cam, lo: mr.lo, hi: mr.hi, obj: i as u32 });
                }
                Rend::Precipitation { rain, snow, splash, spec } => {
                    let bvh = self.col_bvh.as_ref();
                    let pf = crate::weather::eval_precipitation(spec, eye, t, |x, y, zt, zb| {
                        bvh.map(|b| b.query(x, y, eye.z, zt, zb)).unwrap_or((None, None))
                    });
                    for (src, list) in [(*rain, &pf.rain_mats), (*snow, &pf.snow_mats), (*splash, &pf.splash_mats)] {
                        if list.is_empty() { continue; }
                        let mr = &self.meshes[src.mesh];
                        let k0 = inst.len() as u32;
                        for wm in list {
                            inst.push(Instance { m: wm.to_cols_array_2d(), prm: [src.mat as f32, -1.0, 0.0, vis.bits()] });
                        }
                        let k1 = inst.len() as u32;
                        let d = Draw { first_index: mr.first, index_count: mr.count, base_vertex: mr.base, mat: src.mat, inst: k0..k1, shadow: false, cam: vis.cam, lo: eye - Vec3::splat(spec.radius), hi: eye + Vec3::splat(spec.radius), obj: i as u32 };
                        if self.gmats[src.mat].blend { transp.push((1.0, d)); } else { draws.push(d); }
                    }
                }
                Rend::Lightning { src, steps, time_start, strength, emit, strike_id, .. } => {
                    let (leader, bolt_k) = if let Some(ts) = time_start {
                        let env = crate::weather::stroke_at(t - *ts, *strength, *strike_id);
                        (env.leader, env.bolt)
                    } else {
                        (1.0, *strength)
                    };
                    if bolt_k > 1e-4 {
                        let idx_cnt = crate::weather::lightning_index_count(steps, leader);
                        if idx_cnt > 0 {
                            let mr = &self.meshes[src.mesh];
                            let k0 = inst.len() as u32;
                            inst.push(Instance { m: Mat4::IDENTITY.to_cols_array_2d(), prm: [src.mat as f32, emit * bolt_k, 0.0, vis.bits()] });
                            let k1 = inst.len() as u32;
                            draws.push(Draw { first_index: mr.first, index_count: idx_cnt.min(mr.count), base_vertex: mr.base, mat: src.mat, inst: k0..k1, shadow: false, cam: vis.cam, lo: mr.lo, hi: mr.hi, obj: i as u32 });
                        }
                    }
                }
                Rend::Particles { parts, cache } => {
                    if let Some(ps) = cache.frames.get(&f.f) {
                        if !ps.is_empty() {
                            for src in parts {
                                let mr = &self.meshes[src.mesh];
                                let k0 = inst.len() as u32;
                                let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                                for &p in ps {
                                    let wm = crate::particles::instance_mat(self.world[i], p);
                                    inst.push(Instance { m: wm.to_cols_array_2d(), prm: [src.mat as f32, -1.0, 0.0, vis.bits()] });
                                    let (a, b) = box_in_world(mr.lo, mr.hi, &wm);
                                    lo = lo.min(a);
                                    hi = hi.max(b);
                                }
                                let k1 = inst.len() as u32;
                                let d = Draw { first_index: mr.first, index_count: mr.count, base_vertex: mr.base, mat: src.mat, inst: k0..k1, shadow: vis.shadow, cam: vis.cam, lo, hi, obj: i as u32 };
                                if self.gmats[src.mat].blend {
                                    transp.push((self.world[i].transform_point3(Vec3::ZERO).distance(eye), d));
                                } else {
                                    draws.push(d);
                                }
                            }
                        }
                    }
                }
                Rend::None => {}
            }
        }
        transp.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        draws.extend(transp.into_iter().map(|x| x.1));

        // ---- unified weather auto-precipitation and auto-lightning draws
        let mut weather_flash_lights: Vec<(Vec3, Vec3, f32)> = Vec::new();
        if let (Some(ws), Some(st)) = (sc.world.weather.as_ref(), wst.as_ref()) {
            if let Some((rain_src, snow_src, splash_src)) = self.weather_precip {
                if st.rain > 0.005 || st.snow > 0.005 {
                    let pspec = ws.to_precip(st);
                    let bvh = self.col_bvh.as_ref();
                    let pf = crate::weather::eval_precipitation(&pspec, eye, t, |x, y, zt, zb| {
                        bvh.map(|b| b.query(x, y, eye.z, zt, zb)).unwrap_or((None, None))
                    });
                    for (src, list) in [(rain_src, &pf.rain_mats), (snow_src, &pf.snow_mats), (splash_src, &pf.splash_mats)] {
                        if list.is_empty() { continue; }
                        let mr = &self.meshes[src.mesh];
                        let k0 = inst.len() as u32;
                        for wm in list {
                            inst.push(Instance { m: wm.to_cols_array_2d(), prm: [src.mat as f32, -1.0, 0.0, 0.0] });
                        }
                        let k1 = inst.len() as u32;
                        draws.push(Draw { first_index: mr.first, index_count: mr.count, base_vertex: mr.base, mat: src.mat, inst: k0..k1, shadow: false, cam: true, lo: eye - Vec3::splat(pspec.radius), hi: eye + Vec3::splat(pspec.radius), obj: u32::MAX });
                    }
                }
            }
            if let Some((ev, env)) = st.strike {
                if env.bolt > 1e-4 {
                    if let Some(bolt) = self.weather_bolts.iter().find(|b| b.id == ev.id) {
                        let idx_cnt = crate::weather::lightning_index_count(&bolt.steps, env.leader);
                        if idx_cnt > 0 {
                            let mr = &self.meshes[bolt.src.mesh];
                            let k0 = inst.len() as u32;
                            inst.push(Instance { m: Mat4::IDENTITY.to_cols_array_2d(), prm: [bolt.src.mat as f32, 60.0 * env.bolt, 0.0, 0.0] });
                            let k1 = inst.len() as u32;
                            draws.push(Draw { first_index: mr.first, index_count: idx_cnt.min(mr.count), base_vertex: mr.base, mat: bolt.src.mat, inst: k0..k1, shadow: false, cam: true, lo: mr.lo, hi: mr.hi, obj: u32::MAX });
                        }
                        let flash_e = 8.0e5 * (env.return_stroke + 0.4 * env.afterglow);
                        if flash_e > 1.0 {
                            weather_flash_lights.push((bolt.mid, Vec3::new(0.68, 0.80, 1.0), flash_e));
                        }
                    }
                }
            }
        }
        // Collect optional point flash lights from explicit `Kind::Lightning` objects
        for (i, r) in self.rend.iter().enumerate() {
            if self.st[i].hide { continue; }
            if let Rend::Lightning { time_start, strength, color, light_energy, mid, strike_id, .. } = r {
                if *light_energy > 0.0 {
                    let factor = if let Some(ts) = time_start {
                        let env = crate::weather::stroke_at(t - *ts, *strength, *strike_id);
                        env.return_stroke + 0.4 * env.afterglow
                    } else {
                        *strength
                    };
                    if factor > 1e-4 {
                        weather_flash_lights.push((*mid, Vec3::from(*color), *light_energy * factor));
                    }
                }
            }
        }

        // ---- lights and shadows
        struct L {
            u: LightU,
            kind: u32,
            imp: f32,
            shadow: bool,
            pos: Vec3,
            dir: Vec3,
            spot: f32,
        }
        let mut ls: Vec<L> = Vec::new();
        let mut bounce = Vec3::ZERO;
        for (i, o) in sc.objects.iter().enumerate() {
            if let Kind::Light { ltype, color, size, size_y, shape, spread, visible, spot, blend, shadow, group, .. } = &o.kind {
                let l_grp = group.as_deref().and_then(|g| self.light_groups.get(g).copied()).unwrap_or(0);
                let s = &self.st[i];
                if s.hide || s.energy <= 0.0 {
                    continue;
                }
                let wm = self.world[i];
                let pos = wm.transform_point3(Vec3::ZERO);
                let dir = wm.transform_vector3(-Vec3::Z).normalize_or_zero();
                let c = Vec3::from(*color);
                let (kind, inten) = match ltype.as_str() {
                    "SUN" => (2u32, c * s.energy),
                    "SPOT" => (1, c * s.energy / (4.0 * std::f32::consts::PI)),
                    "AREA" => (3, c * s.energy / std::f32::consts::PI), // Lambertian emitter: I = P/π
                    _ => (0, c * s.energy / (4.0 * std::f32::consts::PI)),
                };
                let lum = inten.dot(Vec3::new(0.2126, 0.7152, 0.0722));
                let d2 = (pos - eye).length_squared();
                let imp = if kind == 2 { 1e9 * lum } else { lum / (d2 + 1.0) };
                let cos_half = (spot * 0.5).cos();
                if kind != 2 && d2 < 900.0 {
                    // fake indirect light: proportional to the power actually emitted (spot = only the cone fraction)
                    let frac = if kind == 1 { (1.0 - cos_half) * 0.5 } else if kind == 3 { 0.125 } else { 1.0 };
                    bounce += inten * frac / (d2 + 4.0);
                }
                let (spot0, spot1, u_axis, v_axis) = if kind == 3 && (shape.is_some() || size_y.is_some() || spread.is_some() || *visible) {
                    let sh = shape.as_deref().unwrap_or("square");
                    let is_disk = matches!(sh, "disk" | "ellipse");
                    let sy = size_y.unwrap_or(*size).max(1e-4);
                    let sx = size.max(1e-4);
                    let sp_cos = spread.map(|a| (a.clamp(0.02, std::f32::consts::PI) * 0.5).cos()).unwrap_or(0.0);
                    let flags = (if is_disk { 1.0 } else { 0.0 }) + (if *visible { 2.0 } else { 0.0 });
                    let ux = wm.transform_vector3(Vec3::X).normalize_or_zero();
                    let vy = wm.transform_vector3(Vec3::Y).normalize_or_zero();
                    (sp_cos, flags, [ux.x, ux.y, ux.z, sx], [vy.x, vy.y, vy.z, sy])
                } else {
                    (cos_half, (1.0 - cos_half) * blend, [0.0; 4], [0.0; 4])
                };
                ls.push(L {
                    u: LightU {
                        pos: [pos.x, pos.y, pos.z, kind as f32],
                        dir: [dir.x, dir.y, dir.z, *size],
                        col: [inten.x, inten.y, inten.z, -1.0],
                        spot: [spot0, spot1, 1.0 + l_grp as f32, self.gpu.shadow_res as f32],
                        u_axis,
                        v_axis,
                    },
                    kind,
                    imp,
                    shadow: *shadow,
                    pos,
                    dir,
                    spot: *spot,
                });
            }
        }
        for (pos, c, energy) in weather_flash_lights {
            let inten = c * energy / (4.0 * std::f32::consts::PI);
            let lum = inten.dot(Vec3::new(0.2126, 0.7152, 0.0722));
            let d2 = (pos - eye).length_squared();
            ls.push(L {
                u: LightU {
                    pos: [pos.x, pos.y, pos.z, 0.0],
                    dir: [0.0, 0.0, -1.0, 4.0],
                    col: [inten.x, inten.y, inten.z, -1.0],
                    spot: [-1.0, 0.0, 1.0, self.gpu.shadow_res as f32],
                    u_axis: [0.0; 4],
                    v_axis: [0.0; 4],
                },
                kind: 0,
                imp: lum / (d2 + 1.0),
                shadow: false,
                pos,
                dir: -Vec3::Z,
                spot: 0.0,
            });
        }
        ls.sort_by(|a, b| b.imp.partial_cmp(&a.imp).unwrap_or(std::cmp::Ordering::Equal));
        ls.truncate(MAX_LIGHTS);
        if self.path {
            // path tracer lights: col.w = 0 casts shadows, -2 does not
            let pl: Vec<LightU> = ls.iter().map(|l| { let mut u = l.u; u.col[3] = if l.shadow { 0.0 } else { -2.0 }; u }).collect();
            let img = self.draw_path(f, eye, tgt, w, h, &inst, &draws, &pl, true);
            return Some((w, h, img.unwrap_or(crate::gpu::Pix::U8(Vec::new()))));
        }
        let mut smats: Vec<Mat4> = Vec::new();
        for l in ls.iter_mut() {
            if !l.shadow || l.imp <= 0.0 {
                continue;
            }
            let need = if l.kind == 0 { 6 } else { 1 };
            if smats.len() + need > (sc.post.shadow_layers.min(SHADOW_LAYERS - sc.post.sky_probes.min(12))) as usize {
                continue;
            }
            l.u.col[3] = smats.len() as f32;
            let upv = |d: Vec3| if d.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
            match l.kind {
                0 => {
                    let p = Mat4::perspective_rh(95f32.to_radians(), 1.0, shadow_near(l.u.dir[3]), 120.0);
                    for (d, u) in [(Vec3::X, -Vec3::Z), (-Vec3::X, -Vec3::Z), (Vec3::Y, -Vec3::Z), (-Vec3::Y, -Vec3::Z), (Vec3::Z, Vec3::Y), (-Vec3::Z, Vec3::Y)] {
                        smats.push(p * Mat4::look_to_rh(l.pos, d, u));
                    }
                }
                1 | 3 => {
                    let fov = if l.kind == 1 { (l.spot + 0.15).min(2.7) } else { 2.7 };
                    smats.push(Mat4::perspective_rh(fov, 1.0, shadow_near(l.u.dir[3]), 150.0) * Mat4::look_to_rh(l.pos, l.dir, upv(l.dir)));
                }
                _ => {
                    let focus = eye + fwd * 18.0;
                    let r = 30.0;
                    smats.push(Mat4::orthographic_rh(-r, r, -r, r, 0.1, 300.0) * Mat4::look_to_rh(focus - l.dir * 150.0, l.dir, upv(l.dir)));
                }
            }
        }
        let mut lights: Vec<LightU> = ls.iter().map(|l| l.u).collect();
        // ---- sky occlusion: orthographic maps from sky directions (type 4, no light of their own)
        let np = sc.post.sky_probes.min(12) as usize;
        if self.env[0] > 0.0 && np > 0 {
            let focus = eye + fwd * 6.0;
            let r = 16.0;
            for k in 0..np {
                if smats.len() >= SHADOW_LAYERS as usize || lights.len() >= MAX_LIGHTS {
                    break;
                }
                let hi = k * 3 >= np * 2; // ~1/3 of the highest directions
                let (el, n_ring, j) = if hi { (68f32, np - np * 2 / 3, k - np * 2 / 3) } else { (32f32, np * 2 / 3, k) };
                let az = (j as f32 + if hi { 0.5 } else { 0.0 }) / n_ring.max(1) as f32 * std::f32::consts::TAU;
                let el = el.to_radians();
                let sky = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
                let d = -sky;
                let upv = if d.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
                lights.push(LightU { pos: [0.0, 0.0, 0.0, 4.0], dir: [d.x, d.y, d.z, 0.5], col: [0.0, 0.0, 0.0, smats.len() as f32], spot: [0.0, 0.0, 0.0, self.gpu.shadow_res as f32], u_axis: [0.0; 4], v_axis: [0.0; 4] });
                smats.push(Mat4::orthographic_rh(-r, r, -r, r, 0.1, 300.0) * Mat4::look_to_rh(focus - d * 150.0, d, upv));
            }
        }

        // ---- each shadow layer only redraws what its projection can see. With a point light
        // (6 faces) and `sky_probes` the whole scene is redrawn dozens of times per frame, and what is
        // outside the map would never show up in it anyway.
        let mut shadow_draws: Vec<Vec<Draw>> = Vec::with_capacity(smats.len());
        for m in &smats {
            let planes = clipping_planes(m);
            let mut list = Vec::new();
            for d in &draws {
                if d.shadow && !self.gmats[d.mat].blend && !box_outside(&planes, d.lo, d.hi) {
                    list.push(d.clone());
                }
            }
            shadow_draws.push(list);
        }

        // ---- fog: visible boxes (world AABB), densest first
        let (nf, fu) = self.collect_fogs();
        let dawn = sc.world.dawn_color.unwrap_or([0.55, 0.62, 0.72]);
        let b = bounce * sc.post.bounce;
        let fr = FrameU {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            cam_pos: [eye.x, eye.y, eye.z, t],
            env: self.env,
            dawn_col: [dawn[0], dawn[1], dawn[2], sc.post.bloom],
            res: [(w * ss) as f32, (h * ss) as f32, ss as f32, lights.len() as f32],
            misc: [nf as f32, sc.post.fog_steps as f32, sc.post.bloom_threshold, (self.frame_no % 64) as f32],
            bounce: [b.x, b.y, b.z, if sc.post.fog_border_dark { 1.0 } else { 0.0 }],
            cam_bg: self.cam_bg,
            air0: self.cur_air.0,
            air1: self.cur_air.1,
            flags: [if sc.post.transparent { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
            fogs: fu,
        };
        self.frame_no += 1;
        let expo = 2f32.powf(self.env[3]);
        let punchy = look_index(&sc.post.look);
        let lens = cam.lens;
        let near = cam.clip[0].max(0.005);
        let mut fxu = crate::gpu::FxU::default();
        fxu.prm = [1.0, near, sc.post.outline_px * ss as f32, sc.post.outline];
        let oc = sc.post.outline_color;
        fxu.ink = [oc[0], oc[1], oc[2], 1.0];
        let boil_hold = sc.post.outline_boil_hold.max(1) as i64;
        let boil_step = f.f.div_euclid(boil_hold) as f32;
        fxu.boil = [sc.post.outline_boil.max(0.0) * ss as f32, boil_step, 1.0 / (16.0 * ss as f32), 0.0];
        if let Some(n) = cam.fstop {
            let fl = lens / 1000.0;
            let zf = cam.focus.unwrap_or((tgt - eye).length()).max(fl * 1.5);
            let px_per_m = (w.max(h) * ss) as f32 / 0.036;
            let scale = (fl / n.max(0.1)) * fl / (zf - fl) * px_per_m;
            fxu.dof = [zf, scale, 24.0 * ss as f32, 1.0];
        }
        let gi_strength = if sc.post.gi_mode.eq_ignore_ascii_case("sdf") && sc.post.gi > 0.0 {
            // Approximate SDF/SHaRC multi-bounce mode: amplifies the diffuse indirect return while staying stable
            (sc.post.gi * 1.45).min(2.0)
        } else {
            sc.post.gi
        };
        let img = self.gpu.render(w, h, ss, &fr, &lights, &smats, &self.mats, &self.gmats, &inst, &draws, &shadow_draws, (sc.post.bloom, sc.post.bloom_threshold, expo, punchy), gi_strength, &fxu, sub);
        if sub.0 + 1 < sub.1 {
            return None;
        }
        if !self.aov.is_empty() && !self.skip_aov {
            // raster passes: same geometry as the last sub-frame, through the path tracer's BVH
            self.draw_path(f, eye, tgt, w, h, &inst, &draws, &[], false);
        }
        Some((w, h, img))
    }
}

impl World {
    /// "path" engine: gathers the frame's geometry (the same instances as raster), rebuilds the BVH only if something changed
    /// and traces `post.samples` paths per pixel.
    #[allow(clippy::too_many_arguments)]
    fn draw_path(&mut self, f: &Frame, eye: Vec3, tgt: Vec3, w: u32, h: u32, inst: &[Instance], draws: &[Draw], lights: &[LightU], beauty: bool) -> Option<crate::gpu::Pix> {
        if self.pt.is_none() {
            let has_rain_skin = self.sc.world.weather.is_some()
                || !self.weather_mat_wet.is_empty()
                || self.mats.iter().any(|m| m.p5[0] > 0.0)
                || self.sc.materials.values().any(|m| m.rain_skin > 0.0 || m.weather_wet > 0.0);
            match crate::pt::Pt::new(&self.gpu, &self.pt_imgs, &self.graph_wgsl, self.ngp.len(), &self.env_tex.cdf, has_rain_skin) {
                Ok(p) => self.pt = Some(p),
                Err(e) => {
                    eprintln!("{}", serde_json::json!({"ev": "error", "msg": format!("{e:#}")}));
                    std::process::exit(1);
                }
            }
        }
        let pieces: Vec<crate::pt::Piece> = draws
            .iter()
            .map(|d| {
                // shutter close → open matrix of the owner (only those that moved)
                let mot = self.mb_open.as_ref().zip(self.world.get(d.obj as usize)).and_then(|((open, ..), cur)| {
                    let m = open[d.obj as usize] * cur.inverse();
                    (m.is_finite() && !m.abs_diff_eq(Mat4::IDENTITY, 1e-6)).then_some(m)
                });
                let (holdout, shadow_catcher, light_group) = self.sc.objects.get(d.obj as usize).map(|o| {
                    let lg = o.light_group.as_deref().and_then(|g| self.light_groups.get(g).copied()).unwrap_or(0);
                    (o.vis.holdout, o.vis.shadow_catcher, lg)
                }).unwrap_or((false, false, 0));
                crate::pt::Piece { first_index: d.first_index, index_count: d.index_count, base_vertex: d.base_vertex, inst: d.inst.clone(), cam: d.cam, shadow: d.shadow, holdout, shadow_catcher, light_group, obj: d.obj, mot }
            })
            .collect();
        // geometry signature: instances (matrix + material/emission), ranges and skinning version
        let mut sig: u64 = 1469598103934665603;
        let mut mix = |b: &[u8]| {
            for &x in b {
                sig = (sig ^ x as u64).wrapping_mul(1099511628211);
            }
        };
        mix(bytemuck::cast_slice(inst));
        for p in &pieces {
            let pflags = p.cam as u32 | (p.shadow as u32) << 1 | (p.holdout as u32) << 2 | (p.shadow_catcher as u32) << 3;
            mix(bytemuck::cast_slice(&[p.first_index, p.index_count, p.base_vertex as u32, p.inst.start, p.inst.end, pflags, p.light_group, p.obj]));
        }
        mix(&self.skin_ver.to_le_bytes());
        for p in &pieces {
            if let Some(m) = p.mot {
                mix(bytemuck::cast_slice(&m.to_cols_array()));
            }
        }
        let (nf, fu) = self.collect_fogs();
        let pt = self.pt.as_mut().unwrap();
        let (cv, ci, to) = (&self.cpu_v, &self.cpu_i, &self.tri_obj);
        let (ntri, ms) = pt.set_geometry(&self.gpu, sig, &self.mats, || crate::pt::gather(cv, ci, to, inst, &pieces));
        if ms > 0.0 {
            eprintln!("{{\"ev\":\"bvh\",\"f\":{},\"triangles\":{ntri},\"ms\":{}}}", f.f, ms.round());
        }
        let sc = &self.sc;
        let dawn = sc.world.dawn_color.unwrap_or([0.55, 0.62, 0.72]);
        let (trace_w, trace_h) = if beauty && sc.post.upscale && w >= 64 && h >= 64 {
            ((w / 2).max(1), (h / 2).max(1))
        } else {
            (w, h)
        };
        let pf = crate::pt::PtFrame {
            w: trace_w,
            h: trace_h,
            eye,
            tgt,
            lens: self.cam.lens,
            fstop: self.cam.fstop,
            focus: self.cam.focus,
            // Raster uses a perspective fallback, including its BVH-based passes.
            proj: if beauty { self.cam.projection } else { Proj::Persp },
            fov: self.cam.fov,
            samples: sc.post.samples,
            max_bounces: if sc.post.caustics { sc.post.max_bounces.max(12) } else { sc.post.max_bounces },
            clamp: sc.post.clamp,
            seed: f.f as u32,
            env: [self.env[0], self.env[1], self.env[2], if self.env_tex.has_cdf && self.env[0] > 0.0 { 1.0 } else { 0.0 }],
            dawn,
            cam_bg: self.cam_bg,
            transparent: sc.post.transparent,
            denoise: sc.post.denoise || sc.post.reconstruct,
            denoise_passes: if sc.post.reconstruct { sc.post.denoise_passes.max(6) } else { sc.post.denoise_passes },
            noise_threshold: sc.post.noise_threshold,
            time_limit: sc.post.time_limit,
            time: f.t.unwrap_or(f.f as f32 / sc.fps),
            mb: self.mb_open.as_ref().map(|(_, e, g, d)| (*e, *g, *d)),
            ngp: &self.ngp,
            ink: [sc.post.outline_color[0], sc.post.outline_color[1], sc.post.outline_color[2], sc.post.outline],
            ink_px: sc.post.outline_px,
            ink_boil: sc.post.outline_boil.max(0.0),
            ink_boil_step: f.f.div_euclid(sc.post.outline_boil_hold.max(1) as i64) as f32,
            n_fogs: nf as u32,
            fogs: fu,
            air0: self.cur_air.0,
            air1: self.cur_air.1,
            lights,
            mats: &self.mats,
            env_view: &self.env_tex.radiance.view,
        };
        let post = (sc.post.bloom, sc.post.bloom_threshold, 2f32.powf(self.env[3]), look_index(&sc.post.look));
        let img = if beauty {
            self.frame_no += 1;
            let raw_img = pt.render(&mut self.gpu, &pf, post);
            if trace_w != w || trace_h != h {
                match raw_img {
                    crate::gpu::Pix::U8(buf) => {
                        if let Some(im) = image::RgbaImage::from_raw(trace_w, trace_h, buf) {
                            let up = image::imageops::resize(&im, w, h, image::imageops::FilterType::CatmullRom);
                            Some(crate::gpu::Pix::U8(up.into_raw()))
                        } else {
                            None
                        }
                    }
                    other => Some(other),
                }
            } else {
                Some(raw_img)
            }
        } else {
            None
        };
        self.aov_out.clear();
        if !self.aov.is_empty() && !self.skip_aov {
            // Upscaling only reduces beauty samples. IDs and depth need one ray per output pixel.
            let raw = pt.aov(&self.gpu, &crate::pt::PtFrame { w, h, ..pf });
            let obj_names: Vec<&str> = self.sc.objects.iter().map(|o| o.name.as_str()).collect();
            let mat_names: Vec<&str> = self.mat_names.iter().map(|s| s.as_str()).collect();
            self.aov_out = crate::pt::aov_images(&raw, w, h, &self.aov, self.sc.post.mist, &obj_names, &mat_names);
        }
        img
    }

    /// Visible fog/volume boxes (world AABB), sorted from densest to least dense.
    fn collect_fogs(&self) -> (usize, [FogU; MAX_FOGS]) {
        let mut fogs: Vec<(f32, FogU)> = Vec::new();
        for (i, o) in self.sc.objects.iter().enumerate() {
            if let Kind::Fog { size, dens, col, aniso, noise, emit } = &o.kind {
                let dmax = dens[0].max(dens[1]);
                let has_emit = emit[0] > 0.0 || emit[1] > 0.0 || emit[2] > 0.0;
                if self.st[i].hide || (dmax <= 0.0 && !has_emit) {
                    continue;
                }
                let h = Vec3::from(*size) * 0.5;
                let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                for sx in [-1.0, 1.0] {
                    for sy in [-1.0, 1.0] {
                        for sz in [-1.0, 1.0] {
                            let p = self.world[i].transform_point3(h * Vec3::new(sx, sy, sz));
                            lo = lo.min(p);
                            hi = hi.max(p);
                        }
                    }
                }
                fogs.push((
                    dmax,
                    FogU {
                        lo: [lo.x, lo.y, lo.z, dens[0]],
                        hi: [hi.x, hi.y, hi.z, dens[1]],
                        col: [col[0], col[1], col[2], *aniso],
                        p: [*noise, emit[0], emit[1], emit[2]],
                    },
                ));
            }
        }
        fogs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut fu = [FogU::default(); MAX_FOGS];
        let nf = fogs.len().min(MAX_FOGS);
        for k in 0..nf {
            fu[k] = fogs[k].1;
        }
        (nf, fu)
    }
}

/// shadow map near = light radius (min 4 mm, max 5 cm): what is inside the light's sphere casts no shadow,
/// as in Cycles, where a sphere of radius R "leaks" through thin shells (for example, the flame around a candle light).
pub fn shadow_near(r: f32) -> f32 {
    r.clamp(0.004, 0.05)
}

/// Index of the look in the AgX LUT (tools/gen_agx_lut.py: LOOKS).
pub fn look_index(l: &str) -> f32 {
    match l {
        "khronos_neutral" | "pbr_neutral" => -1.0,
        "agx" | "agx_base" => 0.0,
        "agx_medium_high_contrast" => 2.0,
        "agx_high_contrast" => 3.0,
        "agx_medium_low_contrast" => 4.0,
        "agx_low_contrast" => 5.0,
        "standard" => 6.0,
        _ => 1.0, // agx_punchy (default)
    }
}

/// Clip volume planes of a world→clip matrix, in the form `n·p + d >= 0` for what is inside.
/// Works for shadow maps and for the camera: Lampião uses 0..1 depth (reversed infinite for the
/// camera: near at z = w, far at z = 0), so `0 <= z <= w`.
fn clipping_planes(m: &Mat4) -> [glam::Vec4; 6] {
    let linha = |i: usize| glam::Vec4::new(m.col(0)[i], m.col(1)[i], m.col(2)[i], m.col(3)[i]);
    let (r0, r1, r2, r3) = (linha(0), linha(1), linha(2), linha(3));
    [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2]
}

/// `true` only when the box is entirely outside the volume — then none of it can show up.
fn box_outside(planes: &[glam::Vec4; 6], lo: Vec3, hi: Vec3) -> bool {
    for p in planes {
        // the corner furthest along the plane normal: if it is behind, the whole box is
        let q = Vec3::new(if p.x >= 0.0 { hi.x } else { lo.x }, if p.y >= 0.0 { hi.y } else { lo.y }, if p.z >= 0.0 { hi.z } else { lo.z });
        if p.x * q.x + p.y * q.y + p.z * q.z + p.w < -1e-6 {
            return true;
        }
    }
    false
}

/// Axis-aligned box of the mesh after the object matrix: 8 transformed corners, which stays
/// conservative under rotation (the box grows instead of clipping).
fn box_in_world(lo: Vec3, hi: Vec3, m: &Mat4) -> (Vec3, Vec3) {
    let (mut a, mut b) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for i in 0..8 {
        let p = Vec3::new(if i & 1 == 0 { lo.x } else { hi.x }, if i & 2 == 0 { lo.y } else { hi.y }, if i & 4 == 0 { lo.z } else { hi.z });
        let w = m.transform_point3(p);
        a = a.min(w);
        b = b.max(w);
    }
    (a, b)
}

/// Matrices of an instance's copies: a grid centered on the object origin, with deterministic offset and
/// rotation (same seed = same scene, like Blender's Randomize with a seed).
fn placements(grid: [u32; 3], spacing: [f32; 3], jitter: f32, spin: f32, seed: u32) -> Vec<Mat4> {
    let g = [grid[0].max(1), grid[1].max(1), grid[2].max(1)];
    let mut out = Vec::with_capacity((g[0] as usize) * (g[1] as usize) * (g[2] as usize));
    let rnd = |k: u32| -> f32 {
        let mut x = (seed ^ k.wrapping_mul(0x9E37_79B9)).wrapping_mul(0x85EB_CA6B);
        x ^= x >> 13;
        x = x.wrapping_mul(0xC2B2_AE35);
        x ^= x >> 16;
        (x & 0xFF_FFFF) as f32 / 16_777_216.0
    };
    for z in 0..g[2] {
        for y in 0..g[1] {
            for x in 0..g[0] {
                let i = x + g[0] * (y + g[1] * z);
                let c = Vec3::new(
                    (x as f32 - (g[0] - 1) as f32 * 0.5) * spacing[0],
                    (y as f32 - (g[1] - 1) as f32 * 0.5) * spacing[1],
                    (z as f32 - (g[2] - 1) as f32 * 0.5) * spacing[2],
                );
                let j = if jitter > 0.0 {
                    Vec3::new(rnd(i * 3) - 0.5, rnd(i * 3 + 1) - 0.5, rnd(i * 3 + 2) - 0.5) * (2.0 * jitter)
                } else {
                    Vec3::ZERO
                };
                let a = if spin > 0.0 { (rnd(i ^ 0x51ED_2701) - 0.5) * 2.0 * spin } else { 0.0 };
                out.push(Mat4::from_rotation_translation(Quat::from_rotation_z(a), c + j));
            }
        }
    }
    out
}

/// Objects shown only from an event on: a mesh with an `on_impact`/`on_break` smoke modifier, and the frame of its first
/// matching physics event (`i64::MAX` when none matches, so it stays hidden).
fn event_reveal_frames(sc: &Scene, sim: Option<&crate::physics::Sim>) -> Vec<(usize, i64)> {
    let mut out = Vec::new();
    for (i, o) in sc.objects.iter().enumerate() {
        let Kind::Mesh { modifiers, .. } = &o.kind else { continue };
        let first = modifiers
            .iter()
            .filter_map(|m| match m {
                crate::modifiers::Modifier::Smoke { on_impact, on_break, source_object, min_impulse, .. } if *on_impact || *on_break => Some(
                    sim.and_then(|s| {
                        s.events
                            .iter()
                            .filter(|ev| crate::particles::event_matches_filter(ev, *on_impact, *on_break, source_object.as_deref(), *min_impulse))
                            .map(|ev| ev.frame)
                            .min()
                    })
                    .unwrap_or(i64::MAX),
                ),
                _ => None,
            })
            .min();
        if let Some(f) = first {
            out.push((i, f));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Camera as in `draw`: reversed infinite, 50 mm.
    fn camera(eye: Vec3, tgt: Vec3) -> Mat4 {
        Mat4::perspective_infinite_reverse_rh(0.8, 1.5, 0.02) * Mat4::look_at_rh(eye, tgt, Vec3::Z)
    }

    const BALL_AND_DUST: &str = r#"{"width": 32, "height": 32, "fps": 24,
        "objects": [
          {"name": "floor", "kind": "mesh", "mesh": {"prim": "plane", "size": [10, 10]}, "rigid": {"type": "passive"}},
          {"name": "ball", "kind": "mesh", "mesh": {"prim": "sphere", "r": 0.2}, "loc": [0, 0, 1.5], "rigid": {"type": "active", "mass": 5.0}},
          {"name": "dust", "kind": "mesh", "mesh": {"prim": "box", "size": [1, 1, 1]}, "loc": [0, 0, 0.5],
           "modifiers": [{"type": "smoke", "size": [2, 2, 2], "res": 12, "steps": 20, "on_impact": true, "source_object": "ball"}]}
        ]}"#;

    #[test]
    fn event_smoke_is_revealed_at_the_first_matching_impact() {
        let sc: Scene = serde_json::from_str(BALL_AND_DUST).unwrap();
        let frames: Vec<Frame> = (0..=24).map(|f| Frame { f, ..Default::default() }).collect();
        let sim = crate::physics::simulate(&sc, &frames).unwrap();
        let first = sim.events.iter().filter(|e| e.kind == crate::physics::PhysicsEventKind::Impact).map(|e| e.frame).min();
        let first = first.expect("the falling ball hits the floor");
        assert!(first > 0, "the impact happens after the start: {first}");
        assert_eq!(event_reveal_frames(&sc, Some(&sim)), vec![(2, first)]);
        assert_eq!(event_reveal_frames(&sc, None), vec![(2, i64::MAX)], "no simulation: no event, stays hidden");
    }

    /// Needs a GPU: `cargo test --release -- --ignored`.
    #[test]
    #[ignore]
    fn event_triggered_smoke_stays_hidden_until_its_first_impact() {
        let sc: Scene = serde_json::from_str(BALL_AND_DUST).unwrap();
        let frames: Vec<Frame> = (0..=24).map(|f| Frame { f, ..Default::default() }).collect();
        let mut w = World::load_opts(sc, &frames, std::path::Path::new("."), true).unwrap();
        let first = w.sim.as_ref().unwrap().events.iter().filter(|e| e.kind == crate::physics::PhysicsEventKind::Impact).map(|e| e.frame).min();
        let first = first.expect("the falling ball hits the floor");
        assert!(first > 0, "the impact happens after the start: {first}");
        for f in &frames {
            w.frame(f, false);
            assert_eq!(w.st[2].hide, f.f < first, "frame {}: smoke hidden only before the impact at {first}", f.f);
        }
    }

    #[test]
    fn box_behind_the_camera_is_culled() {
        let planes = clipping_planes(&camera(Vec3::new(0.0, 0.0, 1.6), Vec3::new(0.0, 1.0, 1.6)));
        assert!(!box_outside(&planes, Vec3::new(-0.5, 3.0, 1.0), Vec3::new(0.5, 4.0, 2.2)), "in front must stay");
        assert!(box_outside(&planes, Vec3::new(-0.5, -3.0, 1.0), Vec3::new(0.5, -2.0, 2.2)), "behind must be culled");
        assert!(box_outside(&planes, Vec3::new(50.0, 3.0, 1.0), Vec3::new(51.0, 4.0, 2.2)), "to the side must be culled");
        assert!(!box_outside(&planes, Vec3::splat(-10.0), Vec3::splat(10.0)), "a box containing the camera stays");
    }

    #[test]
    fn orthographic_shadow_map_culls_what_is_outside() {
        // sun: ±30 box around the focus, eye 150 behind along the light direction
        let m = Mat4::orthographic_rh(-30.0, 30.0, -30.0, 30.0, 0.1, 300.0) * Mat4::look_to_rh(Vec3::new(0.0, 0.0, 150.0), -Vec3::Z, Vec3::Y);
        let planes = clipping_planes(&m);
        assert!(!box_outside(&planes, Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0)));
        assert!(box_outside(&planes, Vec3::new(100.0, -1.0, -1.0), Vec3::new(101.0, 1.0, 1.0)), "outside the frame");
        assert!(box_outside(&planes, Vec3::new(-1.0, -1.0, -400.0), Vec3::new(1.0, 1.0, -401.0)), "beyond the far plane");
    }

    #[test]
    fn box_in_world_covers_the_rotated_corners() {
        let (lo, hi) = (Vec3::new(-1.0, -2.0, -3.0), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(box_in_world(lo, hi, &Mat4::IDENTITY), (lo, hi));
        let t = Vec3::new(10.0, 0.0, 0.0);
        assert_eq!(box_in_world(lo, hi, &Mat4::from_translation(t)), (lo + t, hi + t));
        let m = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_4);
        let (a, b) = box_in_world(lo, hi, &m);
        for i in 0..8 {
            let p = Vec3::new(if i & 1 == 0 { lo.x } else { hi.x }, if i & 2 == 0 { lo.y } else { hi.y }, if i & 4 == 0 { lo.z } else { hi.z });
            let w = m.transform_point3(p);
            assert!(w.cmpge(a).all() && w.cmple(b).all(), "corner {i} ended up outside the box");
        }
    }

    #[test]
    fn instances_stay_centered_and_do_not_change_without_jitter() {
        let m = placements([3, 1, 1], [2.0, 1.0, 1.0], 0.0, 0.0, 7);
        assert_eq!(m.len(), 3);
        assert_eq!(m.iter().map(|m| m.w_axis.x).collect::<Vec<_>>(), vec![-2.0, 0.0, 2.0]);
        assert!(m.iter().all(|m| m.w_axis.y == 0.0 && m.w_axis.z == 0.0));
        let a = placements([2, 2, 1], [1.0; 3], 0.0, 0.0, 5);
        let b = placements([2, 2, 1], [1.0; 3], 0.0, 0.0, 6);
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.to_cols_array(), y.to_cols_array(), "without jitter the seed changes nothing");
        }
        let c = placements([2, 2, 1], [1.0; 3], 0.2, 0.0, 5);
        assert_ne!(a[0].to_cols_array(), c[0].to_cols_array(), "jitter moves the copies");
        let d = placements([1, 1, 1], [1.0; 3], 0.0, 0.5, 5);
        assert_eq!(d.len(), 1);
        assert_ne!(d[0].to_cols_array(), Mat4::IDENTITY.to_cols_array(), "spin rotates the single copy");
    }

    #[test]
    fn visibility_becomes_shader_bits() {
        let v = crate::scene::Vis { cam: true, shadow: false, diffuse: false, glossy: true, ..Default::default() };
        assert_eq!(v.bits(), 1.0);
        assert_eq!(crate::scene::Vis::default().bits(), 0.0);
        let g = crate::scene::Vis { glossy: false, ..crate::scene::Vis::default() };
        assert_eq!(g.bits(), 2.0);
    }
}

/// Mesh of a primitive (or raw mesh; a bad file becomes an empty mesh with a warning).
fn prim_mesh(mesh: &Prim, resolve: &dyn Fn(&str) -> String) -> MeshData {
    match mesh {
        Prim::Box { size } => geom::make_box(*size),
        Prim::Plane { size } => geom::make_plane(*size),
        Prim::Cyl { r, r2, h, v } => geom::make_cyl(*r, r2.unwrap_or(*r), *h, *v),
        Prim::Sphere { r, segs } => geom::make_sphere(*r, *segs),
        Prim::QuadSphere { r, segs } => geom::make_quad_sphere(*r, *segs),
        Prim::Rock { radius, seed, detail, fractures } => geom::make_rock(*radius, *seed, *detail, *fractures),
        Prim::Limb { points, k, res, smooth } => crate::mesh_ops::make_limb_mesh(points, *k, *res, *smooth).to_meshdata(),
        Prim::SdfBlend { items, k, res, max_tris, smooth } => crate::mesh_ops::make_sdf_blend_mesh(items, *k, *res, *max_tris, *smooth).to_meshdata(),
        Prim::Inline { mesh: m, .. } => m.to_meshdata(),
        Prim::Patch { curves, u, v } => crate::patch::make_patch(curves, *u, *v).unwrap_or_else(|e| {
            eprintln!("{}", serde_json::json!({"ev": "warn", "msg": format!("{e:#}")}));
            MeshData::default()
        }),
        Prim::Raw { path } => geom::load_raw(&resolve(path)).unwrap_or_else(|e| {
            eprintln!("{{\"ev\":\"warn\",\"msg\":\"mesh {path}: {e}\"}}");
            MeshData::default()
        }),
        // imported files go through the polygon mesh (`import.rs`), not through here
        Prim::Obj { .. } | Prim::Ply { .. } | Prim::Stl { .. } | Prim::Usda { .. } | Prim::Fbx { .. } | Prim::Glb { .. } | Prim::Geofunc { .. } => MeshData::default(),
    }
}

/// Vertices of part `j` in the frame pose (time `tq`), in object space.
fn skin_of(s: &ObjState, j: &SkinJob, tq: f32, world: &[Mat4]) -> Option<Vec<Vertex>> {
    let r = j.glb.rig.as_ref()?;
    let at = s.anim_t.unwrap_or(tq * j.speed + j.offset);
    let mut iks = Vec::with_capacity(j.ik.len());
    if !j.ik.is_empty() {
        let inv = world.get(j.obj).copied().unwrap_or(Mat4::IDENTITY).inverse();
        for spec in &j.ik {
            let target = if let Some(ti) = spec.target_obj.filter(|&k| k < world.len()) {
                inv.transform_point3(world[ti].w_axis.truncate())
            } else if let Some(t3) = spec.target {
                Vec3::from(t3)
            } else {
                continue;
            };
            let pole = if let Some(pi) = spec.pole_obj.filter(|&k| k < world.len()) {
                Some(inv.transform_point3(world[pi].w_axis.truncate()))
            } else {
                spec.pole.map(Vec3::from)
            };
            iks.push(crate::anim::IkSolved {
                bone: spec.bone.clone(),
                target,
                pole,
                chain_len: spec.chain_len,
                influence: spec.influence,
                stretch: spec.stretch,
            });
        }
    }
    let (mut g, w) = r.pose_full(j.anim, at, j.looped, &s.pose, &j.nla, &j.extra_anims, &iks);
    if let Some(rd) = &j.ragdoll {
        // the simulated frame nearest this time
        if let Some((_, m)) = rd.iter().min_by(|a, b| (a.0 - tq).abs().total_cmp(&(b.0 - tq).abs())) {
            r.override_globals(&mut g, m);
        }
    }
    Some(r.skin_mode(j.prim, &g, &w, &s.pose, j.cor))
}
