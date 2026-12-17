//! Editable scene document (`SceneDoc`): single source of truth in JSON, 1:1 with `scene.json` + `frames.jsonl`,
//! with an Undo/Redo stack via JSON Merge Patch (RFC 7396), validation against `crate::scene::Scene` and hot-reload.
use anyhow::Context;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const MAX_UNDO: usize = 64;

/// All 22 modifiers Lampião supports.
pub const ALL_MODIFIERS: &[&str] = &[
    "subdivision", "bevel", "mirror", "array", "solidify", "weld", "triangulate",
    "smooth_by_angle", "displace", "decimate", "boolean", "remesh", "screw",
    "shrinkwrap", "lattice", "curve", "skin", "uv_unwrap", "crease", "nodes",
    "cloth", "soft_body", "smoke", "liquid",
];

/// All 17 constraints Lampião supports.
pub const ALL_CONSTRAINTS: &[&str] = &[
    "copy_location", "copy_rotation", "copy_scale", "copy_transforms",
    "limit_location", "limit_rotation", "limit_scale", "limit_distance",
    "track_to", "damped_track", "locked_track", "follow_path", "child_of", "floor",
    "clamp_to", "stretch_to", "ik",
];

/// All compositor nodes Lampião supports.
pub const ALL_COMPOSITOR_NODES: &[&str] = &[
    "exposure", "color_balance", "hue_sat", "blur", "glare", "vignette",
    "lens_distortion", "sharpen", "mix_color", "film_grain", "halation",
];

/// All 13 AOV passes Lampião supports (kept in sync with `crate::pt::AOV_NAMES`).
pub const ALL_AOVS: &[&str] = &[
    "object", "depth", "normal", "albedo", "material", "emission",
    "environment", "ao", "shadow", "mist", "vector",
    "cryptomatte_object", "cryptomatte_material",
];

/// Applies a JSON Merge Patch (RFC 7396) recursively.
#[allow(dead_code)]
pub fn merge_patch(target: &mut Value, patch: &Value) {
    if let Value::Object(p) = patch {
        if !target.is_object() {
            *target = Value::Object(Map::new());
        }
        let t = target.as_object_mut().unwrap();
        for (k, v) in p {
            if v.is_null() {
                t.remove(k);
            } else {
                merge_patch(t.entry(k.clone()).or_insert(Value::Null), v);
            }
        }
    } else {
        *target = patch.clone();
    }
}

/// Editable document of the scene open in the GUI.
pub struct SceneDoc {
    pub root: Value,
    pub frames: Vec<Value>,
    pub path: Option<PathBuf>,
    pub base_dir: PathBuf,
    pub last_mtime: Option<SystemTime>,
    undo_stack: Vec<Value>,
    redo_stack: Vec<Value>,
    pub dirty: bool,
    /// Structural version (reloads `World::load` on the GPU).
    pub version: u64,
    /// Fast version for transforms/visibility/energy (updates through `frame.set` in ~1 ms without reloading `World`).
    pub transform_version: u64,
    pub last_error: Option<String>,
    pub logs: Vec<String>,
}

impl SceneDoc {
    /// Creates a clean dark-studio starting scene, ready for modeling.
    pub fn default_scene() -> Self {
        let root = json!({
            "version": 1,
            "width": 960,
            "height": 600,
            "ss": 1,
            "fps": 24.0,
            "format": "jpg",
            "world": {
                "color": [0.025, 0.028, 0.036],
                "sky": {
                    "type": "nishita",
                    "sun_elevation": 0.48,
                    "sun_rotation": 0.65,
                    "air_density": 1.0,
                    "dust_density": 1.0,
                    "ozone_density": 1.0
                }
            },
            "post": {
                "engine": "raster",
                "samples": 32,
                "max_bounces": 8,
                "clamp": 10.0,
                "denoise": true,
                "denoise_passes": 5,
                "look": "agx",
                "bloom": 0.04,
                "outline": 0.0,
                "aov": []
            },
            "materials": {
                "studio_clay": {
                    "base": [0.58, 0.56, 0.54],
                    "rough": 0.48,
                    "metal": 0.0
                },
                "studio_floor": {
                    "base": [0.16, 0.16, 0.18],
                    "rough": 0.65,
                    "metal": 0.0
                },
                "lampiao_amber": {
                    "base": [0.90, 0.55, 0.18],
                    "rough": 0.25,
                    "metal": 0.85
                }
            },
            "objects": [
                {
                    "name": "Floor",
                    "kind": "mesh",
                    "loc": [0.0, 0.0, 0.0],
                    "rot": [0.0, 0.0, 0.0],
                    "scale": [1.0, 1.0, 1.0],
                    "mesh": { "prim": "plane", "size": [12.0, 12.0] },
                    "mat": "studio_floor"
                },
                {
                    "name": "Cube",
                    "kind": "mesh",
                    "loc": [0.0, 0.0, 0.5],
                    "rot": [0.0, 0.0, 0.0],
                    "scale": [1.0, 1.0, 1.0],
                    "mesh": { "prim": "box", "size": [1.0, 1.0, 1.0] },
                    "mat": "studio_clay",
                    "modifiers": []
                },
                {
                    "name": "KeyLight",
                    "kind": "light",
                    "type": "AREA",
                    "loc": [3.5, -3.5, 4.5],
                    "rot": [0.85, 0.0, 0.78],
                    "scale": [1.0, 1.0, 1.0],
                    "color": [1.0, 0.96, 0.90],
                    "energy": 280.0,
                    "size": 2.0,
                    "shadow": true
                },
                {
                    "name": "RimLight",
                    "kind": "light",
                    "type": "POINT",
                    "loc": [-3.0, 3.0, 2.8],
                    "rot": [0.0, 0.0, 0.0],
                    "scale": [1.0, 1.0, 1.0],
                    "color": [0.55, 0.72, 1.0],
                    "energy": 90.0,
                    "size": 0.4,
                    "shadow": false
                }
            ],
            "anim": [],
            "drivers": [],
            "joints": [],
            "compositor": [],
            "audio": []
        });
        let base_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self {
            root,
            frames: vec![json!({"f": 0})],
            path: None,
            base_dir,
            last_mtime: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            dirty: false,
            version: 1,
            transform_version: 1,
            last_error: None,
            logs: vec!["Default scene created.".into()],
        }
    }

    pub fn load_file(path: &Path) -> anyhow::Result<Self> {
        let txt = std::fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()))?;
        let root: Value = serde_json::from_str(&txt)
            .with_context(|| format!("invalid JSON in {}", path.display()))?;
        let _: crate::scene::Scene = crate::scene::from_value(root.clone(), None)
            .with_context(|| format!("invalid schema in {}", path.display()))?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        let frames_path = base_dir.join("frames.jsonl");
        let frames = if frames_path.exists() {
            std::fs::read_to_string(&frames_path)
                .unwrap_or_default()
                .lines()
                .filter(|l| !l.trim().is_empty())
                .filter_map(|l| serde_json::from_str::<Value>(l).ok())
                .collect()
        } else {
            vec![json!({"f": 0})]
        };
        let last_mtime = std::fs::metadata(path).ok().and_then(|m| m.modified().ok());
        Ok(Self {
            root,
            frames,
            path: Some(path.to_path_buf()),
            base_dir,
            last_mtime,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            dirty: false,
            version: 1,
            transform_version: 1,
            last_error: None,
            logs: vec![format!("Scene loaded: {}", path.display())],
        })
    }

    pub fn save_file(&mut self, path: &Path) -> anyhow::Result<()> {
        let _: crate::scene::Scene = self.validate_scene()?;
        let pretty = serde_json::to_string_pretty(&self.root)?;
        std::fs::write(path, pretty)
            .with_context(|| format!("writing {}", path.display()))?;
        self.path = Some(path.to_path_buf());
        self.base_dir = path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        self.last_mtime = std::fs::metadata(path).ok().and_then(|m| m.modified().ok());
        self.dirty = false;
        self.log(format!("Saved to {}", path.display()));
        Ok(())
    }

    /// Hot-reload: if an agent or external editor writes `scene.json` to disk, reloads automatically.
    pub fn check_hot_reload(&mut self) -> bool {
        let Some(p) = self.path.clone() else { return false; };
        let Ok(meta) = std::fs::metadata(&p) else { return false; };
        let Ok(mt) = meta.modified() else { return false; };
        if self.last_mtime.map(|prev| mt > prev).unwrap_or(false) {
            if let Ok(txt) = std::fs::read_to_string(&p) {
                if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                    if crate::scene::from_value(val.clone(), None).is_ok() {
                        self.push_undo();
                        self.root = val;
                        self.last_mtime = Some(mt);
                        self.dirty = false;
                        self.version += 1;
                        self.log(format!("Hot-reload applied: {}", p.display()));
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn validate_scene(&self) -> anyhow::Result<crate::scene::Scene> {
        crate::scene::from_value(self.root.clone(), Some(&self.base_dir)).context("Scene validation")
    }

    pub fn log(&mut self, msg: impl Into<String>) {
        self.logs.push(msg.into());
        if self.logs.len() > 200 {
            self.logs.drain(0..self.logs.len() - 200);
        }
    }

    pub fn push_undo(&mut self) {
        self.undo_stack.push(self.root.clone());
        if self.undo_stack.len() > MAX_UNDO {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    pub fn mark_changed(&mut self) {
        self.dirty = true;
        self.version += 1;
        self.transform_version += 1;
    }

    pub fn mark_transform_changed(&mut self) {
        self.dirty = true;
        self.transform_version += 1;
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo(&mut self) -> bool {
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(self.root.clone());
            self.root = prev;
            self.mark_changed();
            self.log("Undo");
            true
        } else {
            false
        }
    }

    pub fn redo(&mut self) -> bool {
        if let Some(next) = self.redo_stack.pop() {
            self.undo_stack.push(self.root.clone());
            self.root = next;
            self.mark_changed();
            self.log("Redo");
            true
        } else {
            false
        }
    }

    /// Applies a validated RFC 7396 JSON Merge Patch with Undo support.
    #[allow(dead_code)]
    pub fn apply_patch(&mut self, patch: &Value) -> anyhow::Result<()> {
        let mut candidate = self.root.clone();
        merge_patch(&mut candidate, patch);
        let _: crate::scene::Scene = crate::scene::from_value(candidate.clone(), None)
            .context("patch produced an invalid scene.json")?;
        self.push_undo();
        self.root = candidate;
        self.mark_changed();
        Ok(())
    }

    pub fn objects(&self) -> &[Value] {
        self.root
            .get("objects")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[])
    }

    pub fn objects_mut(&mut self) -> &mut Vec<Value> {
        if !self.root.get("objects").map(|v| v.is_array()).unwrap_or(false) {
            self.root["objects"] = json!([]);
        }
        self.root["objects"].as_array_mut().unwrap()
    }

    pub fn object_loc(&self, idx: usize) -> glam::Vec3 {
        let Some(o) = self.objects().get(idx) else { return glam::Vec3::ZERO; };
        arr3(o.get("loc"), [0.0, 0.0, 0.0])
    }

    pub fn object_rot(&self, idx: usize) -> glam::Vec3 {
        let Some(o) = self.objects().get(idx) else { return glam::Vec3::ZERO; };
        arr3(o.get("rot"), [0.0, 0.0, 0.0])
    }

    pub fn object_scale(&self, idx: usize) -> glam::Vec3 {
        let Some(o) = self.objects().get(idx) else { return glam::Vec3::ONE; };
        arr3(o.get("scale"), [1.0, 1.0, 1.0])
    }

    pub fn set_object_transform(&mut self, idx: usize, loc: glam::Vec3, rot: glam::Vec3, scale: glam::Vec3) {
        if let Some(o) = self.objects_mut().get_mut(idx) {
            o["loc"] = json!([loc.x, loc.y, loc.z]);
            o["rot"] = json!([rot.x, rot.y, rot.z]);
            o["scale"] = json!([scale.x, scale.y, scale.z]);
            self.mark_transform_changed();
        }
    }

    /// Builds the `frame.set` map with transforms/visibility/energy of every object for ~1 ms updates.
    /// Evaluates `"params"` on a clone first so `=` expressions in `loc`/`rot`/`scale`/`energy` stay live.
    pub fn build_frame_set(&self) -> std::collections::HashMap<String, crate::scene::Delta> {
        let mut map = std::collections::HashMap::new();
        let evaluated_root;
        let objects: &[Value] = if self.root.get("params").is_some() {
            let mut tmp = self.root.clone();
            if crate::params::apply(&mut tmp).is_ok() {
                evaluated_root = tmp;
                evaluated_root
                    .get("objects")
                    .and_then(|v| v.as_array())
                    .map(|a| a.as_slice())
                    .unwrap_or(&[])
            } else {
                self.objects()
            }
        } else {
            self.objects()
        };
        for (i, o) in objects.iter().enumerate() {
            let loc = arr3(o.get("loc"), [0.0; 3]).to_array();
            let rot = arr3(o.get("rot"), [0.0; 3]).to_array();
            let scale = arr3(o.get("scale"), [1.0; 3]).to_array();
            let hide = o.get("hide").and_then(|v| v.as_bool()).unwrap_or(false);
            let energy = o.get("energy").and_then(|v| v.as_f64()).map(|v| v as f32);
            map.insert(
                i.to_string(),
                crate::scene::Delta {
                    loc: Some(loc),
                    rot: Some(rot),
                    scale: Some(scale),
                    hide: Some(hide),
                    energy,
                    ..Default::default()
                },
            );
        }
        map
    }

    /// Extracts editable and formula-computed `"params"` entries from the raw scene JSON.
    pub fn params_entries(&self) -> Vec<crate::params::ParamEntry> {
        crate::params::extract_params(&self.root)
    }

    /// Updates a numeric scalar parameter and marks the scene for live rebuild.
    pub fn set_param_scalar(&mut self, name: &str, value: f64, is_int: bool, push_undo: bool) -> bool {
        if push_undo {
            self.push_undo();
        }
        if crate::params::set_param_scalar(&mut self.root, name, value, is_int) {
            self.mark_changed();
            true
        } else {
            false
        }
    }

    /// Updates one component of a numeric vector parameter and marks the scene for live rebuild.
    pub fn set_param_vec_elem(&mut self, name: &str, idx: usize, value: f64, push_undo: bool) -> bool {
        if push_undo {
            self.push_undo();
        }
        if crate::params::set_param_vec_elem(&mut self.root, name, idx, value) {
            self.mark_changed();
            true
        } else {
            false
        }
    }

    /// Adds or overwrites a parameter in `root["params"]` with Undo support.
    pub fn add_param(&mut self, name: &str, value: Value) {
        let name = name.trim();
        if name.is_empty() {
            return;
        }
        self.push_undo();
        if !self.root.get("params").map(|v| v.is_object()).unwrap_or(false) {
            self.root["params"] = json!({});
        }
        if let Some(m) = self.root["params"].as_object_mut() {
            m.insert(name.to_string(), value);
        }
        self.mark_changed();
        self.log(format!("Parameter '{name}' updated"));
    }

    /// Removes a parameter from `root["params"]` with Undo support.
    pub fn remove_param(&mut self, name: &str) {
        if let Some(m) = self.root.get("params").and_then(|v| v.as_object()) {
            if !m.contains_key(name) {
                return;
            }
        } else {
            return;
        }
        self.push_undo();
        if let Some(m) = self.root.get_mut("params").and_then(|v| v.as_object_mut()) {
            m.remove(name);
        }
        self.mark_changed();
        self.log(format!("Parameter '{name}' removed"));
    }

    /// Creates a new object from a preset (covers all primitives, lights, curve, hair, particles, fog, text, etc.).
    pub fn add_object(&mut self, preset: &str) -> usize {
        self.push_undo();
        let n = self.objects().len();
        let default_mat = self
            .root
            .get("materials")
            .and_then(|m| m.as_object())
            .and_then(|m| m.keys().next().cloned())
            .unwrap_or_else(|| "studio_clay".into());
        let obj = match preset {
            "box" => json!({"name": format!("Box_{n}"), "kind": "mesh", "loc": [0.0, 0.0, 0.5], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "mesh": {"prim": "box", "size": [1.0, 1.0, 1.0]}, "mat": default_mat, "modifiers": []}),
            "plane" => json!({"name": format!("Plane_{n}"), "kind": "mesh", "loc": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "mesh": {"prim": "plane", "size": [2.0, 2.0]}, "mat": default_mat, "modifiers": []}),
            "sphere" => json!({"name": format!("Sphere_{n}"), "kind": "mesh", "loc": [0.0, 0.0, 0.5], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "mesh": {"prim": "sphere", "r": 0.5, "segs": 24}, "mat": default_mat, "modifiers": []}),
            "cyl" => json!({"name": format!("Cylinder_{n}"), "kind": "mesh", "loc": [0.0, 0.0, 0.5], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "mesh": {"prim": "cyl", "r": 0.4, "r2": 0.4, "h": 1.0, "v": 24}, "mat": default_mat, "modifiers": []}),
            "cone" => json!({"name": format!("Cone_{n}"), "kind": "mesh", "loc": [0.0, 0.0, 0.5], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "mesh": {"prim": "cyl", "r": 0.5, "r2": 0.0, "h": 1.0, "v": 24}, "mat": default_mat, "modifiers": []}),
            "light_point" => json!({"name": format!("Point_{n}"), "kind": "light", "type": "POINT", "loc": [2.0, -2.0, 3.0], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "color": [1.0, 0.95, 0.88], "energy": 120.0, "size": 0.25, "shadow": true}),
            "light_area" => json!({"name": format!("Area_{n}"), "kind": "light", "type": "AREA", "loc": [2.0, -2.0, 3.5], "rot": [0.7, 0.0, 0.6], "scale": [1.0, 1.0, 1.0], "color": [1.0, 0.98, 0.95], "energy": 200.0, "size": 1.5, "size_y": 1.5, "shape": "square", "shadow": true}),
            "light_spot" => json!({"name": format!("Spot_{n}"), "kind": "light", "type": "SPOT", "loc": [2.5, -2.5, 4.0], "rot": [0.8, 0.0, 0.7], "scale": [1.0, 1.0, 1.0], "color": [1.0, 0.95, 0.9], "energy": 250.0, "size": 0.2, "spot": 0.78, "blend": 0.25, "shadow": true}),
            "light_sun" => json!({"name": format!("Sun_{n}"), "kind": "light", "type": "SUN", "loc": [0.0, 0.0, 5.0], "rot": [0.8, 0.2, 0.5], "scale": [1.0, 1.0, 1.0], "color": [1.0, 0.96, 0.88], "energy": 4.0, "size": 0.02, "shadow": true}),
            "text" => json!({"name": format!("Text_{n}"), "kind": "text", "loc": [0.0, 0.0, 1.0], "rot": [1.5708, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "body": "LAMPIAO", "size": 0.4, "depth": 0.06, "mat": default_mat}),
            "curve" => json!({"name": format!("Curve_{n}"), "kind": "curve", "loc": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "cyclic": false, "resolution": 16, "points": [{"p": [-2.0, 0.0, 0.5]}, {"p": [0.0, 1.5, 0.8]}, {"p": [2.0, 0.0, 0.5]}]}),
            "fog" => json!({"name": format!("Fog_{n}"), "kind": "fog", "loc": [0.0, 0.0, 1.5], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "size": [4.0, 4.0, 3.0], "dens": [0.15, 0.05], "col": [0.8, 0.85, 0.9]}),
            "particles" => json!({"name": format!("Particles_{n}"), "kind": "particles", "loc": [0.0, 0.0, 0.2], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "count": 60, "start": 0, "end": 48, "lifetime": 36, "vel": [0.0, 0.0, 2.5], "vel_rand": 0.8, "size": 0.06, "mat": default_mat}),
            "hair" => json!({"name": format!("Hair_{n}"), "kind": "hair", "loc": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "size": [1.2, 1.2], "count": 120, "length": 0.35, "radius": 0.015, "segments": 5, "curl": 0.15, "droop": 0.2, "mat": default_mat}),
            "grass" => json!({"name": format!("Grass_{n}"), "kind": "grass", "loc": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "size": [3.0, 3.0], "count": 200, "height": 0.25, "mat": default_mat}),
            "empty" | _ => json!({"name": format!("Empty_{n}"), "kind": "empty", "loc": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]}),
        };
        self.objects_mut().push(obj);
        self.mark_changed();
        self.log(format!("Added object '{preset}' (#{n})"));
        n
    }

    /// Adds an imported object (GLB, OBJ, PLY, STL, USDA, FBX).
    pub fn add_imported_file(&mut self, file_path: &Path) -> usize {
        self.push_undo();
        let n = self.objects().len();
        let ext = file_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let stem = file_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Imported");
        let pstr = file_path.to_string_lossy().to_string();
        let default_mat = self
            .root
            .get("materials")
            .and_then(|m| m.as_object())
            .and_then(|m| m.keys().next().cloned())
            .unwrap_or_else(|| "studio_clay".into());
        let obj = if ext == "glb" || ext == "gltf" {
            json!({"name": stem, "kind": "glb", "path": pstr, "loc": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]})
        } else {
            let prim = match ext.as_str() {
                "obj" => "obj",
                "ply" => "ply",
                "stl" => "stl",
                "usda" | "usd" => "usda",
                "fbx" => "fbx",
                _ => "obj",
            };
            json!({"name": stem, "kind": "mesh", "loc": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "mesh": {"prim": prim, "path": pstr}, "mat": default_mat, "modifiers": []})
        };
        self.objects_mut().push(obj);
        self.mark_changed();
        self.log(format!("Imported {} (#{n})", file_path.display()));
        n
    }

    pub fn duplicate_object(&mut self, idx: usize) -> Option<usize> {
        let orig = self.objects().get(idx)?.clone();
        self.push_undo();
        let mut copy = orig;
        let n = self.objects().len();
        let name = copy.get("name").and_then(|v| v.as_str()).unwrap_or("Obj");
        copy["name"] = json!(format!("{name}_copy"));
        let loc = arr3(copy.get("loc"), [0.0, 0.0, 0.0]) + glam::Vec3::new(0.4, 0.0, 0.0);
        copy["loc"] = json!([loc.x, loc.y, loc.z]);
        self.objects_mut().push(copy);
        self.mark_changed();
        self.log(format!("Duplicated object #{idx} -> #{n}"));
        Some(n)
    }

    pub fn delete_object(&mut self, idx: usize) -> bool {
        if idx >= self.objects().len() {
            return false;
        }
        self.push_undo();
        self.objects_mut().remove(idx);
        self.mark_changed();
        self.log(format!("Removed object #{idx}"));
        true
    }

    /// Builds default JSON for any of Lampião's modifiers.
    pub fn default_modifier(kind: &str) -> Value {
        match kind {
            "subdivision" => json!({"type": "subdivision", "levels": 2}),
            "bevel" => json!({"type": "bevel", "width": 0.06, "segments": 2}),
            "mirror" => json!({"type": "mirror", "axis": [true, false, false], "merge": true}),
            "array" => json!({"type": "array", "count": 3, "offset": [1.2, 0.0, 0.0]}),
            "solidify" => json!({"type": "solidify", "thickness": 0.05}),
            "weld" => json!({"type": "weld", "distance": 0.001}),
            "triangulate" => json!({"type": "triangulate"}),
            "smooth_by_angle" => json!({"type": "smooth_by_angle", "angle": 0.5236}),
            "displace" => json!({"type": "displace", "material": "studio_clay", "strength": 0.15, "adaptive_levels": 0}),
            "decimate" => json!({"type": "decimate", "ratio": 0.5}),
            "boolean" => json!({"type": "boolean", "op": "difference", "mesh": {"prim": "sphere", "r": 0.45, "segs": 16}}),
            "remesh" => json!({"type": "remesh", "voxel_size": 0.08}),
            "screw" => json!({"type": "screw", "steps": 16, "angle": 6.2832, "screw": 0.0}),
            "shrinkwrap" => json!({"type": "shrinkwrap", "mesh": {"prim": "sphere", "r": 0.8, "segs": 16}, "offset": 0.0}),
            "lattice" => json!({"type": "lattice", "scale": [1.0, 1.0, 1.0]}),
            "curve" => json!({"type": "curve", "axis": "x"}),
            "skin" => json!({"type": "skin", "radius": 0.12}),
            "uv_unwrap" => json!({"type": "uv_unwrap", "angle_limit": 1.15, "margin": 0.02}),
            "crease" => json!({"type": "crease", "angle": 0.5236, "weight": 1.0}),
            "nodes" => json!({"type": "nodes", "nodes": {}, "out": ""}),
            "cloth" => json!({"type": "cloth", "steps": 30, "gravity": 1.0, "stiffness": 0.85}),
            "soft_body" => json!({"type": "soft_body", "steps": 30, "gravity": 1.0, "stiffness": 0.5}),
            "smoke" => json!({"type": "smoke", "size": [1.5, 1.5, 2.0], "res": 16, "steps": 30, "buoyancy": 2.5}),
            "liquid" => json!({"type": "liquid", "size": [1.5, 1.5, 1.5], "count": 80, "steps": 30, "res": 16}),
            _ => json!({"type": kind}),
        }
    }

    pub fn add_modifier(&mut self, obj_idx: usize, kind: &str) {
        self.push_undo();
        if let Some(o) = self.objects_mut().get_mut(obj_idx) {
            if !o.get("modifiers").map(|v| v.is_array()).unwrap_or(false) {
                o["modifiers"] = json!([]);
            }
            o["modifiers"].as_array_mut().unwrap().push(Self::default_modifier(kind));
            self.mark_changed();
            self.log(format!("Modifier '{kind}' added to object #{obj_idx}"));
        }
    }

    pub fn move_modifier(&mut self, obj_idx: usize, from: usize, to: usize) {
        self.push_undo();
        if let Some(arr) = self.objects_mut().get_mut(obj_idx).and_then(|o| o.get_mut("modifiers")).and_then(|m| m.as_array_mut()) {
            if from < arr.len() && to < arr.len() && from != to {
                let item = arr.remove(from);
                arr.insert(to, item);
                self.mark_changed();
            }
        }
    }

    pub fn remove_modifier(&mut self, obj_idx: usize, mod_idx: usize) {
        self.push_undo();
        if let Some(arr) = self.objects_mut().get_mut(obj_idx).and_then(|o| o.get_mut("modifiers")).and_then(|m| m.as_array_mut()) {
            if mod_idx < arr.len() {
                arr.remove(mod_idx);
                self.mark_changed();
            }
        }
    }

    pub fn add_constraint(&mut self, obj_idx: usize, ctype: &str) {
        self.push_undo();
        if let Some(o) = self.objects_mut().get_mut(obj_idx) {
            if !o.get("constraints").map(|v| v.is_array()).unwrap_or(false) {
                o["constraints"] = json!([]);
            }
            o["constraints"].as_array_mut().unwrap().push(json!({
                "type": ctype,
                "target": 0,
                "influence": 1.0
            }));
            self.mark_changed();
            self.log(format!("Constraint '{ctype}' added to object #{obj_idx}"));
        }
    }

    pub fn add_compositor_node(&mut self, kind: &str) {
        self.push_undo();
        if !self.root.get("compositor").map(|v| v.is_array()).unwrap_or(false) {
            self.root["compositor"] = json!([]);
        }
        let node = match kind {
            "exposure" => json!({"type": "exposure", "stops": 0.25}),
            "color_balance" => json!({"type": "color_balance", "lift": [1.0, 1.0, 1.0], "gamma": [1.0, 1.0, 1.0], "gain": [1.0, 1.0, 1.0]}),
            "hue_sat" => json!({"type": "hue_sat", "hue": 0.0, "sat": 1.1, "val": 1.0}),
            "blur" => json!({"type": "blur", "radius": 3.0}),
            "glare" => json!({"type": "glare", "threshold": 1.0, "strength": 0.25, "radius": 6.0}),
            "vignette" => json!({"type": "vignette", "strength": 0.35, "softness": 0.5}),
            "lens_distortion" => json!({"type": "lens_distortion", "distort": 0.02, "dispersion": 0.01}),
            "sharpen" => json!({"type": "sharpen", "amount": 0.35}),
            "mix_color" => json!({"type": "mix_color", "color": [1.0, 0.95, 0.9], "fac": 0.1}),
            "film_grain" => json!({"type": "film_grain", "amount": 0.04, "size": 1.0, "seed": 0}),
            "halation" => json!({"type": "halation", "threshold": 0.7, "strength": 0.25, "radius": 12.0}),
            _ => json!({"type": kind}),
        };
        self.root["compositor"].as_array_mut().unwrap().push(node);
        self.mark_changed();
    }

    /// Inserts a keyframe into the `anim` curve (e.g. `objects.1.loc` or `objects.1.rot`).
    pub fn insert_keyframe(&mut self, target: &str, frame: f32, val: Value) {
        self.push_undo();
        if !self.root.get("anim").map(|v| v.is_array()).unwrap_or(false) {
            self.root["anim"] = json!([]);
        }
        let anims = self.root["anim"].as_array_mut().unwrap();
        if let Some(curve) = anims.iter_mut().find(|c| c.get("path").and_then(|t| t.as_str()) == Some(target)) {
            let keys = curve["keys"].as_array_mut().unwrap();
            if let Some(existing) = keys.iter_mut().find(|k| (k.get("f").and_then(|v| v.as_f64()).unwrap_or(-1.0) as f32 - frame).abs() < 0.01) {
                existing["v"] = val;
            } else {
                keys.push(json!({"f": frame, "v": val, "interp": "bezier"}));
                keys.sort_by(|a, b| {
                    let fa = a.get("f").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let fb = b.get("f").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    fa.partial_cmp(&fb).unwrap_or(std::cmp::Ordering::Equal)
                });
            }
        } else {
            anims.push(json!({
                "path": target,
                "keys": [{"f": frame, "v": val, "interp": "bezier"}]
            }));
        }
        self.mark_changed();
        self.log(format!("Keyframe inserted at {target} @ f={frame:.0}"));
    }
}

pub fn arr3(v: Option<&Value>, def: [f32; 3]) -> glam::Vec3 {
    if let Some(a) = v.and_then(|x| x.as_array()) {
        if a.len() >= 3 {
            return glam::Vec3::new(
                a[0].as_f64().unwrap_or(def[0] as f64) as f32,
                a[1].as_f64().unwrap_or(def[1] as f64) as f32,
                a[2].as_f64().unwrap_or(def[2] as f64) as f32,
            );
        }
    }
    glam::Vec3::from(def)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_scene_validates_and_undo_redo_works() {
        let mut doc = SceneDoc::default_scene();
        assert!(doc.validate_scene().is_ok(), "the default scene must validate");
        let n0 = doc.objects().len();
        let idx = doc.add_object("sphere");
        assert_eq!(doc.objects().len(), n0 + 1);
        assert!(doc.validate_scene().is_ok());
        assert!(doc.undo());
        assert_eq!(doc.objects().len(), n0);
        assert!(doc.redo());
        assert_eq!(doc.objects().len(), n0 + 1);
        assert!(doc.delete_object(idx));
        assert_eq!(doc.objects().len(), n0);
    }

    #[test]
    fn patch_and_all_modifiers_and_keyframes() {
        let mut doc = SceneDoc::default_scene();
        doc.apply_patch(&json!({"post": {"samples": 48, "caustics": true}})).unwrap();
        assert_eq!(doc.root["post"]["samples"], 48);
        assert_eq!(doc.root["post"]["caustics"], true);
        for m in ALL_MODIFIERS {
            let v = SceneDoc::default_modifier(m);
            assert_eq!(v["type"].as_str(), Some(*m));
        }
        doc.insert_keyframe("objects.1.loc", 0.0, json!([0.0, 0.0, 0.5]));
        doc.insert_keyframe("objects.1.loc", 24.0, json!([2.0, 0.0, 0.5]));
        assert_eq!(doc.root["anim"][0]["keys"].as_array().unwrap().len(), 2);
        assert!(doc.validate_scene().is_ok());
    }

    #[test]
    fn every_compositor_default_parses() {
        let mut doc = SceneDoc::default_scene();
        for k in ALL_COMPOSITOR_NODES {
            doc.add_compositor_node(k);
        }
        for n in doc.root["compositor"].as_array().unwrap() {
            serde_json::from_value::<crate::compositor::CompNode>(n.clone())
                .unwrap_or_else(|e| panic!("default node {n} does not parse: {e}"));
        }
    }

    #[test]
    fn scene_doc_params_edit_reeval_and_frame_set() {
        let mut doc = SceneDoc::default_scene();
        doc.root["params"] = json!({
            "LEN": 2.0,
            "HALF": "=LEN * 0.5",
            "BOX": [1.0, 0.5, 0.5]
        });
        doc.objects_mut()[1]["loc"] = json!(["=HALF", 0.0, 0.5]);
        doc.objects_mut()[1]["mesh"]["size"] = json!("=BOX");
        assert!(doc.validate_scene().is_ok());

        let v0 = doc.version;
        let fs0 = doc.build_frame_set();
        assert!((fs0["1"].loc.unwrap()[0] - 1.0).abs() < 1e-5);

        assert!(doc.set_param_scalar("LEN", 4.0, false, true));
        assert_eq!(doc.version, v0 + 1);
        let entries = doc.params_entries();
        let half = entries.iter().find(|e| e.name == "HALF").unwrap();
        assert!(matches!(
            half.kind,
            crate::params::ParamKind::Formula { evaluated: Some(ref v), .. }
            if (v.as_f64().unwrap() - 2.0).abs() < 1e-9
        ));
        let fs1 = doc.build_frame_set();
        assert!((fs1["1"].loc.unwrap()[0] - 2.0).abs() < 1e-5);

        assert!(doc.set_param_vec_elem("BOX", 0, 2.5, true));
        assert!(doc.validate_scene().is_ok());
        assert!(doc.undo());
        assert!(doc.undo());
        let fs_undo = doc.build_frame_set();
        assert!((fs_undo["1"].loc.unwrap()[0] - 1.0).abs() < 1e-5);
    }
}
