//! Geometry Script (carson-katri/geometry-script, a Blender 5.2+ extension that turns Python functions into Geometry
//! Nodes trees) both ways, through Blender only (no Geometry Script code is part of Lampião):
//!
//! - **In**: `{"prim": "geometry_script", "path": "tree.py", "tree": "Cube Tree", "params": {"size": [1, 2, 0.5]}}`.
//!   Blender (`BLENDER_BIN`, else `blender`) runs the program with the extension enabled, puts the tree (`tree`, else
//!   the last Geometry Nodes tree the program built) on an empty mesh object as a modifier, sets its inputs from
//!   `params` (matched by socket name, case and spaces ignored), applies it and exports a GLB, cached by program
//!   text, tree, params and Blender, like a GeoFunc program. The scene then reads an ordinary `glb` mesh.
//!   `LAMPIAO_GEOMETRY_SCRIPT` may name a folder holding the `geometry_script` package instead of the installed
//!   extension.
//! - **Out**: `lampiao export-geonodes scene.json --object NAME --out tree.py` writes a Lampião `nodes` modifier
//!   as a Geometry Script program, so the graph opens in Blender as real, editable nodes. Nodes without a Blender
//!   counterpart (Voronoi fracture, Lloyd relaxation) pass their input through, curves Lampião computes (catenary,
//!   fillet, Hobby) become poly curve objects read with *Object Info*, and approximations are listed as warnings.
//!   Node, socket and output names follow Geometry Script's rule (the Blender name in snake case, repeats numbered
//!   `_2`, `_3`) and were checked against Blender 5.3's nodes.

use anyhow::{bail, ensure, Context, Result};
use glam::{EulerRot, Mat4, Quat, Vec3};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

const RUNNER: &str = r#"# Lampião runner for Geometry Script programs (written by geometry_script.rs)
import bpy, sys, json, os, runpy, traceback

def say(d):
    print("LAMPIAO_GS " + json.dumps(d), flush=True)

argv = sys.argv[sys.argv.index("--") + 1:]
program, out, opts = argv[0], argv[1], json.loads(argv[2])
try:
    extra = os.environ.get("LAMPIAO_GEOMETRY_SCRIPT")
    if extra:
        sys.path.insert(0, extra)
    try:
        import geometry_script  # noqa: F401
    except ImportError:
        import addon_utils
        mod = next((m.__name__ for m in addon_utils.modules() if m.__name__.split(".")[-1] == "geometry_script"), None)
        if mod is None:
            raise RuntimeError("the Geometry Script extension is not installed in this Blender (or set LAMPIAO_GEOMETRY_SCRIPT)")
        addon_utils.enable(mod, default_set=False)
        sys.modules.setdefault("geometry_script", sys.modules[mod])
    before = {g.name: g for g in bpy.data.node_groups}
    runpy.run_path(program, run_name="__main__")
    geo = [g for g in bpy.data.node_groups if g.bl_idname == "GeometryNodeTree"]
    name = opts.get("tree")
    if name:
        tree = bpy.data.node_groups.get(name)
        if tree is None:
            raise RuntimeError("no Geometry Nodes tree named %r; the program built %s" % (name, [g.name for g in geo]))
    else:
        new = [g for g in geo if g.name not in before]
        if not new:
            raise RuntimeError("the program built no Geometry Nodes tree (decorate a function with @tree)")
        tree = new[-1]
    me = bpy.data.meshes.new("lampiao_gs")
    ob = bpy.data.objects.new("lampiao_gs", me)
    bpy.context.scene.collection.objects.link(ob)
    mod = ob.modifiers.new("lampiao_gs", "NODES")
    mod.node_group = tree
    norm = lambda s: s.lower().replace(" ", "_")
    inputs = [i for i in tree.interface.items_tree if i.item_type == "SOCKET" and i.in_out == "INPUT"]
    used = set()
    for key, val in (opts.get("params") or {}).items():
        item = next((i for i in inputs if norm(i.name) == norm(key)), None)
        if item is None:
            raise RuntimeError("tree %r has no input %r (inputs: %s)" % (tree.name, key, [i.name for i in inputs]))
        val = tuple(val) if isinstance(val, list) else val
        props = getattr(mod, "properties", None)
        if props is not None and hasattr(props, "inputs"):
            getattr(props.inputs, item.identifier).value = val  # Blender 5.3+
        else:
            mod[item.identifier] = val
        used.add(key)
    for o in bpy.context.scene.objects:
        o.select_set(o == ob)
    bpy.context.view_layer.objects.active = ob
    bpy.context.view_layer.update()
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m = ev.to_mesh()
    nv, nf = len(m.vertices), len(m.polygons)
    ev.to_mesh_clear()
    if nf == 0:
        raise RuntimeError("tree %r produced no faces (a curve or points need a mesh step, e.g. curve_to_mesh)" % tree.name)
    bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", use_selection=True, export_apply=True)
    say({"ok": True, "tree": tree.name, "inputs": [i.name for i in inputs], "n_verts": nv, "n_faces": nf})
except Exception as e:
    say({"ok": False, "error": "%s: %s" % (type(e).__name__, e), "trace": traceback.format_exc()[-800:]})
    sys.exit(1)
"#;

fn blender() -> String {
    std::env::var("BLENDER_BIN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "blender".into())
}

/// Builds (or reads from the cache) the GLB of a Geometry Script program.
pub fn build(py: &Path, tree: Option<&str>, params: &Map<String, Value>) -> Result<PathBuf> {
    let src = std::fs::read_to_string(py)
        .with_context(|| format!("geometry_script: reading {}", py.display()))?;
    ensure!(
        src.contains("geometry_script"),
        "geometry_script: {} does not import geometry_script",
        py.display()
    );
    let bin = blender();
    let opts = json!({"tree": tree, "params": params});
    let stem = py
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("tree")
        .to_string();
    let extra = std::env::var("LAMPIAO_GEOMETRY_SCRIPT").unwrap_or_default();
    let key = crate::sha256::hex(
        format!(
            "{src}\u{0}{opts}\u{0}{bin}\u{0}{extra}\u{0}{RUNNER}\u{0}{}",
            env!("CARGO_PKG_VERSION")
        )
        .as_bytes(),
    );
    let dir = std::env::temp_dir()
        .join("lampiao_geometry_script_cache")
        .join(format!("{stem}_{}", &key[..12]));
    let glb = dir.join(format!("{stem}.glb"));
    if glb.exists() {
        return Ok(glb);
    }
    if std::env::var_os("LAMPIAO_READ_ONLY").is_some_and(|v| v == "1") {
        bail!("geometry_script: building {} runs its Python in Blender, which a read-only server does not do (build it once outside, then it is read from the cache)", py.display());
    }
    let tmp = dir.with_extension("tmp");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let runner = tmp.join("lampiao_gs_runner.py");
    std::fs::write(&runner, RUNNER)?;
    let out = tmp.join(format!("{stem}.glb"));
    let abs = std::fs::canonicalize(py).unwrap_or_else(|_| py.to_path_buf());
    let res = Command::new(&bin)
        .args(["-b", "--python-exit-code", "1", "-P"])
        .arg(&runner)
        .arg("--")
        .arg(&abs)
        .arg(&out)
        .arg(opts.to_string())
        .output();
    let res = match res {
        Ok(r) => r,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp);
            bail!("geometry_script: cannot start \"{bin}\" ({e}). Install Blender 5.2+ with the Geometry Script extension, or set BLENDER_BIN")
        }
    };
    let stdout = String::from_utf8_lossy(&res.stdout);
    let status: Value = stdout
        .lines()
        .rev()
        .find_map(|l| {
            l.strip_prefix("LAMPIAO_GS ")
                .and_then(|j| serde_json::from_str(j).ok())
        })
        .unwrap_or(Value::Null);
    if status.get("ok").and_then(Value::as_bool) != Some(true) || !out.exists() {
        let _ = std::fs::remove_dir_all(&tmp);
        let why = status
            .get("error")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| {
                String::from_utf8_lossy(&res.stderr)
                    .lines()
                    .rev()
                    .take(6)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect::<Vec<_>>()
                    .join(" | ")
            });
        bail!(
            "geometry_script: {} did not build a mesh: {why}",
            py.display()
        );
    }
    std::fs::write(
        tmp.join("status.json"),
        serde_json::to_string_pretty(&status)?,
    )?;
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::rename(&tmp, &dir)?;
    eprintln!(
        "{}",
        json!({"ev": "geometry_script", "source": py, "tree": status["tree"], "inputs": status["inputs"], "n_faces": status["n_faces"], "cache": dir})
    );
    Ok(glb)
}

/// The fields of a `{"prim": "geometry_script", ...}` object, built into `{"prim": "glb", "path": ...}`.
pub fn resolve_obj(o: &Map<String, Value>, base: &Path) -> Result<Value> {
    for k in o.keys() {
        ensure!(
            matches!(k.as_str(), "prim" | "path" | "tree" | "params"),
            "prim geometry_script: unknown field \"{k}\" (path, tree, params)"
        );
    }
    let path = o
        .get("path")
        .and_then(Value::as_str)
        .context("prim geometry_script: missing \"path\" (the program, .py)")?;
    let tree = match o.get("tree") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(_) => bail!("prim geometry_script: \"tree\" must be the tree's name"),
    };
    let params = match o.get("params") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(_) => bail!("prim geometry_script: \"params\" must be an object of tree inputs"),
    };
    let glb = build(&base.join(path), tree, &params)?;
    Ok(json!({"prim": "glb", "path": glb.to_string_lossy()}))
}

// ------------------------------------------------------------------ Lampião nodes → Geometry Script

fn f(x: f32) -> String {
    let v = (x as f64 * 1e6).round() / 1e6;
    if v.fract() == 0.0 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}
fn v3(v: Vec3) -> String {
    format!("({}, {}, {})", f(v.x), f(v.y), f(v.z))
}
fn num(spec: &Value, k: &str, def: f32) -> f32 {
    spec.get(k)
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .unwrap_or(def)
}
fn int(spec: &Value, k: &str, def: u32) -> u32 {
    spec.get(k)
        .and_then(Value::as_u64)
        .map(|x| x as u32)
        .unwrap_or(def)
}
fn flag(spec: &Value, k: &str, def: bool) -> bool {
    spec.get(k).and_then(Value::as_bool).unwrap_or(def)
}
fn vec(spec: &Value, k: &str, def: [f32; 3]) -> Vec3 {
    spec.get(k)
        .and_then(Value::as_array)
        .filter(|a| a.len() >= 3)
        .map(|a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(def[0] as f64) as f32,
                a[1].as_f64().unwrap_or(def[1] as f64) as f32,
                a[2].as_f64().unwrap_or(def[2] as f64) as f32,
            )
        })
        .unwrap_or(Vec3::from(def))
}
fn ident(name: &str) -> String {
    let mut s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() || s.starts_with(|c: char| c.is_ascii_digit()) {
        s.insert(0, '_');
    }
    format!("n_{s}")
}
fn points_of(spec: &Value, name: &str) -> Result<Vec<Vec3>> {
    let arr = spec
        .get("points")
        .and_then(Value::as_array)
        .with_context(|| format!("node \"{name}\": missing \"points\""))?;
    arr.iter()
        .map(|p| {
            let a = p
                .as_array()
                .filter(|a| a.len() == 3)
                .with_context(|| format!("node \"{name}\": a point is [x, y, z]"))?;
            Ok(Vec3::new(
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
            ))
        })
        .collect()
}

struct Gen<'a> {
    nodes: &'a BTreeMap<String, Value>,
    emitted: BTreeMap<String, String>,
    used: HashSet<String>,
    visiting: HashSet<String>,
    body: String,
    curves: String,
    warns: Vec<String>,
}

impl Gen<'_> {
    fn link(&mut self, spec: &Value, key: &str, name: &str) -> Result<String> {
        let l = spec
            .get(key)
            .and_then(Value::as_str)
            .with_context(|| format!("node \"{name}\": missing input \"{key}\""))?;
        self.emit(l)
    }

    fn emit(&mut self, name: &str) -> Result<String> {
        if let Some(id) = self.emitted.get(name) {
            return Ok(id.clone());
        }
        ensure!(
            self.visiting.insert(name.to_string()),
            "geonodes: cycle involving node \"{name}\""
        );
        let spec = self
            .nodes
            .get(name)
            .with_context(|| format!("geonodes: node \"{name}\" not found"))?
            .clone();
        let ty = spec
            .get("type")
            .and_then(Value::as_str)
            .with_context(|| format!("geonodes: node \"{name}\" has no \"type\""))?
            .to_string();
        let w = |s: String| self_warn(name, s);
        // Distinct JSON keys can map to the same Python name, even after suffixing.
        let base = ident(name);
        let mut id = base.clone();
        let mut suffix = 2;
        while !self.used.insert(id.clone()) {
            id = format!("{base}_{suffix}");
            suffix += 1;
        }
        let e = match ty.as_str() {
            "input" => "geometry".to_string(),
            "cube" => format!("cube(size={}).mesh", v3(vec(&spec, "size", [1.0; 3]))),
            "grid" => format!(
                "grid(size_x={}, size_y={}, vertices_x={}, vertices_y={}).mesh",
                f(num(&spec, "size_x", 4.0)), f(num(&spec, "size_y", 4.0)), int(&spec, "vertices_x", 16), int(&spec, "vertices_y", 16)
            ),
            "cylinder" => {
                let r = num(&spec, "radius", 0.5);
                let rt = num(&spec, "radius_top", r);
                let (d, n) = (num(&spec, "depth", 1.0), int(&spec, "vertices", 16));
                if (rt - r).abs() > 1e-6 {
                    format!("cone(radius_top={}, radius_bottom={}, depth={}, vertices={n}).mesh", f(rt), f(r), f(d))
                } else {
                    format!("cylinder(radius={}, depth={}, vertices={n}).mesh", f(r), f(d))
                }
            }
            "uv_sphere" | "icosphere" => {
                let s = int(&spec, "segments", 16);
                format!("uv_sphere(radius={}, segments={s}, rings={}).mesh", f(num(&spec, "radius", 0.5)), (s / 2).max(3))
            }
            "rock" => {
                self.warns.push(w("rock has no Blender node: an ico sphere stands in".into()));
                format!("ico_sphere(radius={}, subdivisions=2).mesh", f(num(&spec, "radius", 0.6)))
            }
            "transform" => {
                let g = self.link(&spec, "geometry", name)?;
                format!(
                    "transform_geometry(geometry={g}, translation={}, rotation={}, scale={}).geometry",
                    v3(vec(&spec, "translation", [0.0; 3])), v3(vec(&spec, "rotation", [0.0; 3])), v3(vec(&spec, "scale", [1.0; 3]))
                )
            }
            "set_position" => {
                let g = self.link(&spec, "geometry", name)?;
                let off = vec(&spec, "offset", [0.0; 3]);
                let amp = num(&spec, "noise_strength", 0.0);
                if amp.abs() > 1e-6 {
                    self.warns.push(w("Blender's Noise Texture is not Lampião's fbm: same scale and strength, a different pattern".into()));
                    let axis = vec(&spec, "noise_axis", [0.0, 0.0, 1.0]);
                    format!(
                        "set_position(geometry={g}, offset=vector_math(operation='ADD', vector={}, vector_2=vector_math(operation='SCALE', vector={}, scale=math_(operation='MULTIPLY_ADD', value=noise_texture(vector=position().position, scale={}, detail={}).factor, value_2={}, value_3={}).value).vector).vector).geometry",
                        v3(off), v3(axis), f(num(&spec, "noise_scale", 1.0)), int(&spec, "noise_detail", 3), f(2.0 * amp), f(-amp)
                    )
                } else {
                    format!("set_position(geometry={g}, offset={}).geometry", v3(off))
                }
            }
            "join" => {
                let arr = spec.get("geometries").and_then(Value::as_array).with_context(|| format!("node \"{name}\": missing \"geometries\""))?.clone();
                let mut parts = Vec::new();
                for it in arr {
                    let l = it.as_str().with_context(|| format!("node \"{name}\": geometries items are node names"))?;
                    parts.push(self.emit(l)?);
                }
                format!("join_geometry(geometry=[{}]).geometry", parts.join(", "))
            }
            "subdivide" => {
                let g = self.link(&spec, "geometry", name)?;
                let l = int(&spec, "levels", 1);
                if flag(&spec, "simple", false) {
                    format!("subdivide_mesh(mesh={g}, level={l}).mesh")
                } else {
                    format!("subdivision_surface(mesh={g}, level={l}).mesh")
                }
            }
            "extrude" => {
                let g = self.link(&spec, "geometry", name)?;
                if (num(&spec, "scale", 1.0) - 1.0).abs() > 1e-6 {
                    self.warns.push(w("extrude scale is not part of Blender's Extrude Mesh: add Scale Elements on the top faces".into()));
                }
                format!("extrude_mesh(mesh={g}, offset_scale={}, individual=True).mesh", f(num(&spec, "offset", 0.2)))
            }
            "inset" => {
                let g = self.link(&spec, "geometry", name)?;
                self.warns.push(w("inset becomes Extrude Mesh by its depth; the inset thickness needs Scale Elements".into()));
                format!("extrude_mesh(mesh={g}, offset_scale={}, individual=True).mesh", f(num(&spec, "depth", 0.0)))
            }
            "delete" => {
                let g = self.link(&spec, "geometry", name)?;
                let z = "separate_xyz(vector=position().position).z";
                let mut sel = Vec::new();
                if let Some(a) = spec.get("above_z").and_then(Value::as_f64) {
                    sel.push(format!("compare(data_type='FLOAT', operation='GREATER_THAN', a={z}, b={}).result", f(a as f32)));
                }
                if let Some(b) = spec.get("below_z").and_then(Value::as_f64) {
                    sel.push(format!("compare(data_type='FLOAT', operation='LESS_THAN', a={z}, b={}).result", f(b as f32)));
                }
                match sel.len() {
                    0 => g,
                    1 => format!("delete_geometry(geometry={g}, selection={}, domain='FACE').geometry", sel[0]),
                    _ => format!("delete_geometry(geometry={g}, selection=boolean_math(operation='OR', boolean={}, boolean_2={}).boolean, domain='FACE').geometry", sel[0], sel[1]),
                }
            }
            "set_shade_smooth" => {
                let g = self.link(&spec, "geometry", name)?;
                format!("set_shade_smooth(mesh={g}, shade_smooth={}).mesh", if flag(&spec, "smooth", true) { "True" } else { "False" })
            }
            "boolean" => {
                let a = self.link(&spec, "a", name)?;
                let b = self.link(&spec, "b", name)?;
                match spec.get("op").and_then(Value::as_str).unwrap_or("difference") {
                    "union" => format!("mesh_boolean(operation='UNION', mesh_2=[{a}, {b}]).mesh"),
                    "intersect" => format!("mesh_boolean(operation='INTERSECT', mesh_2=[{a}, {b}]).mesh"),
                    _ => format!("mesh_boolean(operation='DIFFERENCE', mesh_1={a}, mesh_2=[{b}]).mesh"),
                }
            }
            "volume_remesh" => {
                let g = self.link(&spec, "geometry", name)?;
                let vs = f(num(&spec, "voxel_size", 0.12));
                if flag(&spec, "smooth", true) {
                    self.warns.push(w("volume_remesh's smoothing pass has no node here: add Mesh Smooth or a Subdivision Surface".into()));
                }
                format!("volume_to_mesh(volume=mesh_to_volume(mesh={g}, resolution_mode='Size', voxel_size={vs}).volume, resolution_mode='Size', voxel_size={vs}).mesh")
            }
            "store_named_attribute" => {
                let g = self.link(&spec, "geometry", name)?;
                let n = spec.get("name").and_then(Value::as_str).unwrap_or("attr");
                format!(
                    "store_named_attribute(geometry={g}, name={}, value=noise_texture(vector=position().position, scale={}, detail=2.0).factor).geometry",
                    serde_json::to_string(n)?, f(num(&spec, "noise_scale", 1.0))
                )
            }
            "distribute_points_on_faces" => {
                let m = self.link(&spec, "mesh", name)?;
                let (count, seed, md) = (int(&spec, "count", 32), int(&spec, "seed", 0), num(&spec, "min_dist", 0.0));
                self.warns.push(w(format!("Lampião scatters {count} points in all; Blender's density is per square metre: divide by the surface area")));
                if md > 0.0 {
                    format!("distribute_points_on_faces(mesh={m}, distribute_method='POISSON', distance_min={}, density_max={count}, seed={seed}).points", f(md))
                } else {
                    format!("distribute_points_on_faces(mesh={m}, density={count}, seed={seed}).points")
                }
            }
            "instance_on_points" => {
                let p = self.link(&spec, "points", name)?;
                let i = self.link(&spec, "instance", name)?;
                if num(&spec, "scale_rand", 0.0) > 0.0 || flag(&spec, "align_normal", true) {
                    self.warns.push(w("random scale, random spin and normal alignment are left to Blender (Random Value / Align Rotation to Vector)".into()));
                }
                format!("realize_instances(geometry=instance_on_points(points={p}, instance={i}, scale={}).instances).geometry", v3(vec(&spec, "scale", [1.0; 3])))
            }
            "curve_line" => format!("curve_line(start={}, end={}).curve", v3(vec(&spec, "start", [0.0; 3])), v3(vec(&spec, "end", [0.0, 0.0, 1.0]))),
            "curve_circle" => format!("curve_circle(radius={}, resolution={}).curve", f(num(&spec, "radius", 1.0)), int(&spec, "resolution", 16)),
            "curve_spiral" => format!(
                "spiral(resolution={}, rotations={}, start_radius={}, end_radius={}, height={}).curve",
                int(&spec, "resolution", 32), f(num(&spec, "turns", 2.0)), f(num(&spec, "start_radius", 0.5)), f(num(&spec, "end_radius", 0.2)), f(num(&spec, "height", 1.5))
            ),
            "curve_to_mesh" => {
                let c = self.link(&spec, "curve", name)?;
                format!(
                    "curve_to_mesh(curve={c}, profile_curve=curve_circle(radius={}, resolution={}).curve, fill_caps={}).mesh",
                    f(num(&spec, "radius", 0.08)), int(&spec, "sides", 12), if flag(&spec, "caps", true) { "True" } else { "False" }
                )
            }
            "repeat" => {
                let g = self.link(&spec, "geometry", name)?;
                let iters = int(&spec, "iterations", 3).clamp(1, 64);
                let (off, rot, sc) = (vec(&spec, "offset", [0.0, 0.0, 0.5]), vec(&spec, "rotation", [0.0; 3]), vec(&spec, "scale", [1.0; 3]));
                let step = Mat4::from_scale_rotation_translation(sc, Quat::from_euler(EulerRot::ZYX, rot.z, rot.y, rot.x), off);
                let mut cur = Mat4::IDENTITY;
                let mut parts = Vec::new();
                for _ in 0..iters {
                    let (s, q, t) = cur.to_scale_rotation_translation();
                    let (rz, ry, rx) = q.to_euler(EulerRot::ZYX);
                    parts.push(format!("transform_geometry(geometry={g}, translation={}, rotation={}, scale={}).geometry", v3(t), v3(Vec3::new(rx, ry, rz)), v3(s)));
                    cur *= step;
                }
                format!("join_geometry(geometry=[{}]).geometry", parts.join(", "))
            }
            "dual_mesh" => {
                let g = self.link(&spec, "geometry", name)?;
                format!("dual_mesh(mesh={g}).dual_mesh")
            }
            "wireframe" => {
                let g = self.link(&spec, "geometry", name)?;
                let r = num(&spec, "radius", 0.02);
                let struts = format!("curve_to_mesh(curve=mesh_to_curve(mesh={g}).curve, profile_curve=curve_circle(radius={}, resolution={}).curve, fill_caps=True).mesh", f(r), int(&spec, "sides", 6));
                if flag(&spec, "joints", true) {
                    format!(
                        "join_geometry(geometry=[{struts}, realize_instances(geometry=instance_on_points(points=mesh_to_points(mesh={g}).points, instance=uv_sphere(radius={}, segments=8, rings=4).mesh).instances).geometry]).geometry",
                        f(r * 1.25)
                    )
                } else {
                    struts
                }
            }
            "points_to_mesh" => {
                let p = self.link(&spec, "points", name)?;
                format!(
                    "realize_instances(geometry=instance_on_points(points={p}, instance=uv_sphere(radius={}, segments={}, rings=4).mesh).instances).geometry",
                    f(num(&spec, "radius", 0.03)), int(&spec, "segments", 8)
                )
            }
            "relax_points" => {
                self.warns.push(w("relax_points (Lloyd) has no Blender node: the points pass through unrelaxed".into()));
                self.link(&spec, "points", name)?
            }
            "voronoi_fracture" => {
                self.warns.push(w("voronoi_fracture has no Blender node: the geometry passes through whole".into()));
                self.link(&spec, "geometry", name)?
            }
            "curve_catenary" | "curve_fillet" | "curve_hobby" => {
                // Lampião computes the curve; Blender reads it from a poly curve object
                let pts: Vec<Vec3> = match ty.as_str() {
                    "curve_catenary" => {
                        let (a, b) = (vec(&spec, "start", [0.0, 0.0, 1.0]), vec(&spec, "end", [2.0, 0.0, 1.0]));
                        let len = spec.get("length").and_then(Value::as_f64).map(|l| l as f32).unwrap_or(a.distance(b) * num(&spec, "slack", 1.1));
                        crate::geonodes_extra::catenary(a, b, len, int(&spec, "resolution", 32))
                    }
                    _ => {
                        let raw = points_of(&spec, name)?;
                        let cyc = flag(&spec, "cyclic", false);
                        let cp = if ty == "curve_fillet" { crate::geonodes_extra::fillet(&raw, num(&spec, "radius", 0.2), cyc)? } else { crate::geonodes_extra::hobby(&raw, cyc)? };
                        let resolution = int(&spec, "resolution", 16).clamp(2, 256);
                        let pc = crate::pathcurve::PathCurve::from_input(&cp, cyc, resolution)?;
                        let n = (cp.len() as u32).saturating_mul(resolution).clamp(8, 4096);
                        // Blender closes cyclic splines itself. A repeated first point adds a zero-length edge.
                        (0..n + u32::from(!cyc)).map(|i| pc.sample_factor(i as f32 / n as f32).pos).collect()
                    }
                };
                let obj = format!("_curve_{id}");
                let list = pts.iter().map(|p| v3(*p)).collect::<Vec<_>>().join(", ");
                let cyclic = ty != "curve_catenary" && flag(&spec, "cyclic", false);
                let _ = writeln!(self.curves, "{obj} = _poly_curve({}, [{list}], {})", serde_json::to_string(&format!("lampiao_{name}"))?, if cyclic { "True" } else { "False" });
                format!("object_info(object={obj}).geometry")
            }
            other => bail!("export-geonodes: node \"{name}\": type \"{other}\" has no Geometry Script mapping"),
        };
        let _ = writeln!(self.body, "    {id} = {e}");
        self.visiting.remove(name);
        self.emitted.insert(name.to_string(), id.clone());
        Ok(id)
    }
}

fn self_warn(name: &str, s: String) -> String {
    format!("node \"{name}\": {s}")
}

/// A Geometry Script program for a Lampião `nodes` graph, plus warnings about approximations.
pub fn to_script(
    nodes: &BTreeMap<String, Value>,
    out: &str,
    tree: &str,
) -> Result<(String, Vec<String>)> {
    let mut g = Gen {
        nodes,
        emitted: BTreeMap::new(),
        used: HashSet::new(),
        visiting: HashSet::new(),
        body: String::new(),
        curves: String::new(),
        warns: Vec::new(),
    };
    let result = g.emit(out)?;
    let uses_input = g.emitted.keys().any(|name| nodes[name]["type"] == "input");
    let mut s = String::new();
    let _ = writeln!(s, "# Geometry Script program written by `lampiao export-geonodes` from a Lampião nodes modifier.");
    let _ = writeln!(
        s,
        "# Run it in Blender 5.2+ with the Geometry Script extension (Text Editor > Run Script, or"
    );
    let _ = writeln!(s, "# blender -b -P this.py); it builds the node tree {tree:?}. Add it with a Geometry Nodes modifier.");
    let _ = writeln!(s, "import bpy\nfrom geometry_script import *\n");
    if !g.curves.is_empty() {
        let _ = writeln!(
            s,
            "def _poly_curve(name, pts, cyclic):\n    \"\"\"A poly curve object (hidden from renders) holding points Lampião computed.\"\"\"\n    cu = bpy.data.curves.get(name) or bpy.data.curves.new(name, 'CURVE')\n    cu.dimensions = '3D'\n    cu.splines.clear()\n    sp = cu.splines.new('POLY')\n    sp.points.add(len(pts) - 1)\n    for p, q in zip(sp.points, pts):\n        p.co = (q[0], q[1], q[2], 1.0)\n    sp.use_cyclic_u = cyclic\n    ob = bpy.data.objects.get(name) or bpy.data.objects.new(name, cu)\n    ob.hide_render = True\n    return ob\n"
        );
        s.push_str(&g.curves);
        s.push('\n');
    }
    let _ = writeln!(s, "@tree({})", serde_json::to_string(tree)?);
    // The decorator preserves the display name. Prefix the function to avoid Python
    // keywords and imported Geometry Script functions such as cube and grid.
    let fname = format!("build_{}", &ident(tree)[2..]);
    let _ = writeln!(
        s,
        "def {fname}({}):",
        if uses_input { "geometry: Geometry" } else { "" }
    );
    s.push_str(&g.body);
    let _ = writeln!(s, "    return {result}");
    Ok((s, g.warns))
}

/// `lampiao export-geonodes scene.json --object NAME [--modifier K] [--tree "Name"] --out tree.py`.
pub fn run_export_cli(args: &[String]) -> Result<()> {
    let Some(scene) = args.get(2).filter(|x| !x.starts_with("--")) else {
        bail!("usage: lampiao export-geonodes <scene.json> --object NAME [--modifier K] [--tree \"Name\"] --out tree.py");
    };
    let object = crate::arg(args, "--object")
        .context("export-geonodes: --object NAME (the object with a nodes modifier)")?;
    let out = crate::arg(args, "--out").context("export-geonodes: --out tree.py")?;
    let mut doc: Value = serde_json::from_str(
        &std::fs::read_to_string(scene).with_context(|| format!("reading {scene}"))?,
    )
    .with_context(|| format!("{scene} is not JSON"))?;
    crate::params::apply(&mut doc)?;
    let objs = doc
        .get("objects")
        .and_then(Value::as_array)
        .context("the scene has no \"objects\"")?;
    let o = objs
        .iter()
        .find(|o| o.get("name").and_then(Value::as_str) == Some(object.as_str()))
        .with_context(|| format!("no object named \"{object}\""))?;
    let mods: Vec<&Value> = o
        .get("modifiers")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter(|m| m.get("type").and_then(Value::as_str) == Some("nodes"))
                .collect()
        })
        .unwrap_or_default();
    ensure!(
        !mods.is_empty(),
        "object \"{object}\" has no nodes modifier"
    );
    let k = crate::arg(args, "--modifier")
        .map(|s| {
            s.parse::<usize>()
                .with_context(|| format!("--modifier {s}"))
        })
        .transpose()?
        .unwrap_or(0);
    let m = mods.get(k).with_context(|| {
        format!(
            "--modifier {k}: the object has {} nodes modifier(s)",
            mods.len()
        )
    })?;
    let nodes: BTreeMap<String, Value> =
        serde_json::from_value(m.get("nodes").cloned().unwrap_or(Value::Null))
            .context("the modifier's \"nodes\" must be an object")?;
    let out_node = m
        .get("out")
        .and_then(Value::as_str)
        .context("the modifier has no \"out\"")?;
    let tree = crate::arg(args, "--tree").unwrap_or_else(|| format!("{object} nodes"));
    let (py, warns) = to_script(&nodes, out_node, &tree)?;
    std::fs::write(&out, py).with_context(|| format!("writing {out}"))?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"out": out, "tree": tree, "nodes": nodes.len(), "warnings": warns})
        )?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_names_are_unique_and_only_reachable_inputs_are_exported() {
        let nodes = serde_json::from_value(json!({
            "unused": {"type":"input"},
            "A-B": {"type":"cube"},
            "a b": {"type":"grid"},
            "a_b_2": {"type":"cube"},
            "result": {"type":"join", "geometries":["A-B", "a b", "a_b_2", "A-B"]}
        }))
        .unwrap();
        let (py, _) = to_script(&nodes, "result", "class").unwrap();
        assert!(py.contains("def build_class():"));
        assert!(py.contains("geometry=[n_a_b, n_a_b_2, n_a_b_2_2, n_a_b]"));
        assert_eq!(py.matches("n_a_b = ").count(), 1);
    }

    #[test]
    fn graph_becomes_a_geometry_script_program() {
        let nodes: BTreeMap<String, Value> = serde_json::from_str(
            r#"{
            "in": {"type": "input"},
            "g": {"type": "grid", "size_x": 2, "size_y": 2, "vertices_x": 4, "vertices_y": 4},
            "d": {"type": "delete", "geometry": "g", "above_z": 0.5},
            "c": {"type": "curve_circle", "radius": 1, "resolution": 12},
            "m": {"type": "curve_to_mesh", "curve": "c", "radius": 0.05, "sides": 6},
            "h": {"type": "curve_hobby", "points": [[0, 0, 0], [1, 1, 0], [2, 0, 0]]},
            "hm": {"type": "curve_to_mesh", "curve": "h"},
            "r": {"type": "repeat", "geometry": "m", "iterations": 2, "offset": [0, 0, 1]},
            "f": {"type": "voronoi_fracture", "geometry": "in"},
            "all": {"type": "join", "geometries": ["d", "r", "hm", "f"]}
        }"#,
        )
        .unwrap();
        let (py, warns) = to_script(&nodes, "all", "My Tree").unwrap();
        assert!(
            py.contains("@tree(\"My Tree\")\ndef build_my_tree(geometry: Geometry):"),
            "{py}"
        );
        assert!(
            py.contains("n_g = grid(size_x=2.0, size_y=2.0, vertices_x=4, vertices_y=4).mesh"),
            "{py}"
        );
        assert!(
            py.contains("delete_geometry(geometry=n_g, selection=compare("),
            "{py}"
        );
        assert!(py.contains("translation=(0.0, 0.0, 1.0)"), "{py}");
        assert!(py.contains("_poly_curve(\"lampiao_h\""), "{py}");
        assert!(py.contains("return n_all"), "{py}");
        assert!(warns.iter().any(|w| w.contains("voronoi_fracture")));
        // nodes come before their users
        assert!(py.find("n_c = ").unwrap() < py.find("n_m = ").unwrap());
        let bad: BTreeMap<String, Value> =
            serde_json::from_str(r#"{"a": {"type": "nope"}}"#).unwrap();
        assert!(to_script(&bad, "a", "t").is_err());
    }
}
