//! Agent & CLI ergonomics (inspired by Sculta, BoneDry, Vork, Raea, and BlendRelay):
//! - `lampiao spec [--topic core|materials|modifiers|anim|physics|render|export|mcp|all]`
//! - Named render profiles (`--profile previs|balanced|final|path|path_fast|path_final`)
//! - Actionable error messages ("refusals name the fix")
//! - `lampiao doctor` (GPU, wgpu, ffmpeg, blender, gltf-validator diagnostics)
//! - `lampiao skills install [--dir <dir> | --stdout]` (installs the bundled SKILL.md)
//! - `lampiao init <dir> [--preset product|arch|anim]` (ready-to-render project scaffold)
//! - `lampiao watch <scene.json> [frames.jsonl] --out <img.jpg> [--profile previs]` (headless hot-reload)

use crate::{gpu, look, nodes, scene};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

// ============================================================================
// 1. PROGRESSIVE TOPIC-BASED SPEC (~900 tokens in core)
// ============================================================================

pub const SPEC_TOPICS: &[&str] = &[
    "core",
    "materials",
    "modifiers",
    "anim",
    "physics",
    "render",
    "export",
    "mcp",
    "plan",
    "all",
];

const SPEC_CORE: &str = r#"# Lampião Core Spec (~900 tok)
Units: meters (or `units`: "m"|"cm"|"mm"|"in"), Z-up, radians (Euler XYZ), lens in mm (36 mm sensor).
Input: `scene.json` (static scene) + `frames.jsonl` (1 JSON line per frame, only deltas; values persist).

## Minimal scene.json
{
  "width": 960, "height": 540, "ss": 1, "units": "m",
  "world": {"color": [0.05, 0.06, 0.08]},
  "materials": {
    "steel": "preset:brushed_steel",
    "clay": {"base": [0.8, 0.78, 0.74], "rough": 0.6}
  },
  "objects": [
    {"name": "floor", "kind": "mesh", "mesh": {"prim": "plane", "size": [12, 12]}, "mat": "clay"},
    {"name": "hero", "kind": "mesh", "mesh": {"prim": "box", "size": [1, 1, 1]}, "place": {"on": "floor", "align": {"x": "center", "y": "center"}}, "mat": "steel"},
    {"name": "sun", "kind": "light", "type": "SUN", "energy": 3.5, "rot": [0.8, 0.2, 0.5]}
  ]
}
## Minimal frames.jsonl
{"f": 1, "cam": {"pos": [3.5, -4.0, 2.5], "target": [0, 0, 0.5], "lens": 50}}

## Object Kinds
mesh (prim: box|plane|cyl|sphere|quadsphere|rock|limb|sdf_blend|patch|loft|sweep|raw|glb|geofunc, or file: .glb/.obj/.ply/.stl/.usda/.fbx),
light (POINT|SPOT|SUN|AREA), instance (grid/transforms), curve, hair, splat (.ply 3DGS), fog, empty.

## Fast Agent Loop
1. `lampiao init my_shot` or write `scene.json`
2. `lampiao check scene.json` (topology, contacts, coplanar faces that z-fight, stability, self-intersections, `--anim`)
3. `lampiao look scene.json --out sheet.jpg --profile previs --strict` (4-view + 9-invariant oracle)
4. `lampiao edit-scene scene.json --patch '{...}'` (RFC 7396 validated merge patch)
5. `lampiao render scene.json frames.jsonl --out out --profile final --video out.mp4 --strict`
6. `lampiao export scene.json --out asset.glb --quantize --validate`

More topics: `lampiao spec --topic materials|modifiers|anim|physics|render|export|mcp|all`
"#;

const SPEC_MATERIALS: &str = r#"# Lampião Topic: materials
- Direct preset: `"mat": "preset:brushed_steel"` (list all 32 with `lampiao presets`).
- Principled BSDF fields: `base` [r,g,b], `rough` (0..1), `metal` (0..1), `ior` (default 1.5),
  `transm` (0..1), `dispersion` (0..1, Cauchy spectral dispersion + KHR_materials_dispersion),
  `diffuse_rough` (0..1, energy-preserving Oren-Nayar), `coat`, `coat_rough`, `sheen`, `aniso`, `thin_film`, `sss`, `sss_radius`, `emit` [r,g,b], `emit_k`,
  `alpha`, `alpha_mode` ("opaque"|"mask"|"blend"), `toon`, `unlit`, `nearest` (pixel-art).
- Inline shader shorthand: `"shader": "g=noise(pos*6); rough=0.1+g*0.5; base=mix(base, rgb(0.1,0.3,0.8), g)"`.
- Full JSON node graph: `"nodes": {...}, "out": {"base": "n1.color", ...}` (35+ nodes, compiled to WGSL for raster & path).
- Standalone export: `lampiao export-shader scene.json --material <name> --out mat.html` (WebGPU/WGSL).
"#;

const SPEC_MODIFIERS: &str = r#"# Lampião Topic: modifiers
25 modifiers in `obj.modifiers`:
- `subdivision` (Catmull-Clark, `levels`, `creases`), `bevel` (`width`, `segments`, `selector`: top|bottom|sides|vertical|top_rim|bottom_rim|outer_rim),
- `crease` (`selector`, `weight`), `mirror`, `array`, `solidify`, `weld`, `triangulate`, `smooth_by_angle`,
- `displace` (height/node-graph + `adaptive_levels`), `decimate` (QEM `ratio`), `boolean` (f64 BSP CSG: `union|difference|intersect`),
- `remesh` (Surface Nets SDF; `target_faces` sizes it by a face count instead of `voxel_size`), `screw`, `shrinkwrap` (target: primitive or mesh file), `lattice` (FFD), `curve`, `skin`,
- `tube_graph` (fused watertight branching tubes from edges or inline `points`/`edges`, per-vertex `radii`, `blend`; `method: "rings"` for flow-aligned quad rings with `sides` and hull junctions),
- `uv_unwrap` (`method`: `planar` default | `lscm` angle-preserving charts),
- `nodes` (Geometry Nodes CPU DAG: `rock`, `limb`, `sdf_blend`, `set_position`, `extrude`, `inset`, `delete`, `subdivide`, `boolean`, `volume_remesh`, `distribute_points_on_faces`, `instance_on_points`, `curve_to_mesh`, `repeat`),
- `cloth`, `soft_body`, `smoke`, `liquid`.
Relational placement: `"place": {"on": "floor", "align": {"x": "center", "y": "min"}, "offset": [0,0,0]}`.
Parametric primitives: `{"prim": "loft", "sections": [...], "closed": false}` and `{"prim": "sweep", "profile": [...], "rail": [...]}`.
Organic SDF primitives: `{"prim": "limb", "points": [[x,y,z,r], ...], "k": 0.08, "res": 48}` (smooth tapered capsules via Surface Nets) and `{"prim": "sdf_blend", "items": [{"prim": "limb|sphere|box|cyl|capsule", "op": "union|cut|intersect", "mirror": "x", "loc": [0,0,0], ...}], "k": 0.08, "res": 48, "max_tris": 4000}`.
Patch retopology: `{"prim": "patch", "curves": [c0, c1, c2, c3], "u": 16, "v": 16}` (Coons quad patch from 4 boundary polylines going around a loop) + a `shrinkwrap` onto the reference mesh.
"#;

const SPEC_ANIM: &str = r#"# Lampião Topic: anim
- Keyframe F-Curves in `scene.anim`: targets on objects, bones, morphs, materials (`materials.<m>.nodes.<n>.<in>`), camera, world; bezier handles, easings, extrapolation, cycles/noise.
- USD characters: `kind: "glb"` with a `.usda`/`.usdc`/`.usdz` path loads UsdSkel skeletons, skin weights and `SkelAnimation`s like a GLB rig.
- 16 `constraints` (topological sort + cycle detection), 2-bone & FABRIK IK, Actions/NLA strips, skeleton `retarget` (Mixamo/VRM/Rigify; `from` a `.glb` or BVH mocap `.bvh`), `skinning: "cor"` (Le & Hodgins CoR).
- Sound effects: audio tracks take `{"sfx": "whoosh|swish|impact|thud|boom|pop|click|ding|riser|rumble|footstep|blip", "start": s, "seed": n, "pitch": p}`; `lampiao sfx <preset> --out x.wav` writes one alone.
- Lip sync: `lampiao lipsync voice.wav --object <idx|name> [--scene scene.json] --text "..." --out frames.jsonl [--lang auto|pt|en] [--start s] [--blink] [--perform] [--expr mouth_smile=0.4] [--into frames.jsonl]` writes `set.<obj>.morph` tracks (`jaw_open`, `viseme_aa|ih|ou|ee|oh`, `blink_l|r`, `brow_raise`; `--names vrm|jaw`, `--map`): speech islands from the audio, syllables from the English or Portuguese text; `--perform` adds head nods/sway (object `rot`, or `--head-bone`) and brow raises; warns when the GLB lacks those shape keys; `--spec lines.json` for dialogue.
- Camera moves: `lampiao shot shots.json --out frames.jsonl [--into frames.jsonl]` writes a cam track from `static`, `dolly`, `orbit`, `handheld` (seeded shake) and `dolly_zoom` shots; drivers also have `noise(x, seed)` for sway.
- In-betweens: write only key poses, then `lampiao tween keys.jsonl --out frames.jsonl [--ease monotone|catmull|linear|smooth] [--favor F] [--library clips.bvh,... [--model nearest|mlp]]` (library: bone in-betweens take the motion detail of the clips — nearest window, or a small neural network trained on them; keys exact).
- `drivers`: safe math expressions reading `t`, `f`, object/bone/morph/material props, AND audio FFT bands (`audio.low`, `audio.mid`, `audio.high`, `audio.energy`) + `spring(val, target, stiffness, damping)` + `inertialize(from, to, t, dur)`.
- Animation Lint: `lampiao check scene.json frames.jsonl --anim` (0-token when clean; checks `QUAT_FLIP`, `LOOP_CLOSURE`, `LOOP_SEAM_VEL`, `FOOT_SLIDE`, `SKIN_COLLAPSE`, swept inter-part collisions). Motion-craft notes come in `style` and never fail it: `DEAD_HOLD` (15+ still frames between moves), `ABRUPT_START`/`ABRUPT_STOP` (no ease), `LINEAR_MOTION` (8+ frames at one speed), `POP` (one-frame jump), `SYNCED_START` (3+ objects start together); stepped curves (`constant`, `steps`, `hold`) skip the hold/jump rules. Without frames.jsonl it lints every frame up to the last curve key. Camera inside a model: `lampiao clash scene.json frames.jsonl --camera [--every 12]` (the `--strict` oracle passes those frames).
- Motion direction in `anim`: `"interp": "spring"` (key `bounce` 0..0.95, lands exactly on the next key), `"steps"` (key `steps` n), curve `"hold": 2` (on twos), `"targets": ["a","b","c"]` + `"stagger": 3` frames + `"stagger_from": "first|last|center|edges|random"` on a path with `*` (`objects.*.loc`).
- Markers: `"markers": {"hit": 1.25}` (video seconds, frame 1 = 0 s) and `"markers_from": ["beats.json", "words.json"]`; any key frame takes `"@hit"`, `"@hit+3"`, `"@w4_hello-2"`. `lampiao beats music.wav --out beats.json` (onsets `o1..`, beats `b1..`, BPM) and `lampiao lipsync ... --markers words.json` (one marker per spoken word, `w<n>_<word>`) write them. Known word starts from a TTS engine go in with `lipsync ... --words starts.json` (one time per word).
- Kinetic type: a `text` object with `"split": {"preset": "pop|rise|drop|flip|type|none", "start": 1 | "@marker", "stagger": 2, "duration": 10, "from": "first"}` becomes one child object per letter (`<name>_g<k>`), entering one after another.
- Cartoon motion: object `"squash": {"axis": "z", "amount": 0.04, "impact": 0.06, "max": 1.6}` stretches with speed and squashes on a sudden stop (volume kept); compositor `{"type": "impact", "frames": [25], "hold": 2, "mode": "invert|ink|flash"}` and `{"type": "speed_lines", "from": 27, "to": 34, "count": 72, "every": 2}`.
- Write-on: `curve_to_mesh` tubes have UV v = 0..1 along their length; a material with `alpha_test` and `alpha` = `uv.y < b` (math `less_than`), with `materials.<m>.nodes.<node>.b` animated 0 → 1, draws the tube on.
- Review: `look --sheet 36` (36 frames spread over the take); `lampiao note scene.json --text ".." --frame N --object name` (or C in `lampiao ui`) pins a note to a moment in review.json; `lampiao edit edit.json --otio cut.otio` exports the cut as OpenTimelineIO.
"#;

const SPEC_PHYSICS: &str = r#"# Lampião Topic: physics
- Rigid bodies (`rapier3d`): `physics: {"body": "active"|"passive"|"kinematic", "shape": "box"|"sphere"|"capsule"|"convex_hull"|"convex_hulls"|"trimesh", "mass": 1.0, "friction": 0.5, "restitution": 0.2}`.
- `joints`: `fixed`, `revolute`, `spherical`, `prismatic`; `motor: {"target": 0.5 | [x,y,z] | [[t, v], ...], "stiffness": 1000, "damping": 10, "max_force": ..}` (force-based position motor, keyable target).
- Skeleton ragdoll: `kind: "glb"` + `ragdoll: {"radius": 0.04, "ground": 0, "limit": 0.8, "follow": {"strength": [[0, 1], [1, 0]]}}` (capsule per bone, spherical joints).
- Powered ragdoll: `rigid.follow: {"strength": 1 | [[t, s], ...], "halflife": 0.05}` pulls an active body towards its frames/anim pose; keying strength 1→0 hands it to physics.
- `particles` (GPU-instanced deterministic, cacheable with `lampiao bake-sim`).
- XPBD `cloth` & `soft_body`, Eulerian `smoke`, SPH + Surface Nets `liquid`.
"#;

const SPEC_RENDER: &str = r#"# Lampião Topic: render
- Engines: `post.engine`: `"raster"` (fast) or `"path"` (parallel BVH, bounces, caustics, denoiser, adaptive `noise_threshold`, `time_limit`, `vis.holdout`, `vis.shadow_catcher`, `light_group`).
- Profiles (`--profile`): `previs` (fastest), `balanced`, `final` (ss=2), `path_fast` (16 spp + reconstruct), `path` / `path_final` (64 spp).
- Tone mapping (`post.look`): `"agx_punchy"` (default), `"agx"`, `"khronos_neutral"` (PBR Neutral, preserves brand colors), `"filmic_simple"`.
- Diagnostic lenses (`look --lens`): `"pbr"` (default), `"clay"`, `"zebra"` (Nyquist reflection stripes), `"curvature"`.
- 9-invariant `--strict` oracle: exposure, contrast, edge energy, NaNs + spatial framing, camera clearance, wall clipping, hero occlusion (names exact occluder via `object`/`depth` AOVs), PT convergence.
- Video: `--video out.mp4` (H.264 via ffmpeg) | `out.avi` (MJPEG pure Rust) | `out.y4m`.
- Profiling: `--timings report.json` writes per-stage CPU + GPU `TIMESTAMP_QUERY` medians/p95 (`shadow`, `main`, `gi`, `scatter`, `fog`, `bloom_*`, `tone`, `pt_trace`, `pt_denoise`) and shadow layers reused/rendered; no cost when absent.
- Shadow layers with an unchanged light matrix and draw list are reused across frames (identical pixels; `LAMPIAO_SHADOW_CACHE=0` forces a full re-render).
- Panoramic cameras use `cam.projection` in frames.jsonl. Choose `"equirect"` for 360°×180° or `"fisheye"` for an equidistant lens with `fov` in degrees across the longer side (default 180). Use `render --profile path_fast` or `path`. Panoramas disable depth of field and motion blur. Raster and `look` use perspective.
- `aniso` (material) now also roughens glass/transmission in `path`; `prim: "quadsphere"` (all-quad sphere); `curve_to_mesh` gains `miter_scale`; `kind: "splat"` accepts `.spz` (v1–4).
- Named parameters: `"params": {"R": 0.05, "H": "=R*4"}` and any `"=expr"` string in that scene outside `props` (`"r": "=R"`, `"loc": ["=H/2", 0, 0]`); change one number, every size follows. Without a `params` block nothing is evaluated.
- `prim: "glb"` (a glTF/USD file as an editable mesh, modifiers apply) and `prim: "geofunc"` (a GeoFunc `.py` program built by the `geofunc` runtime into a cached GLB; `params` override its constants).
"#;

const SPEC_EXPORT: &str = r#"# Lampião Topic: export
Formats in `lampiao export scene.json --out <file>`:
- `.glb` (materials keep `coat`, `sheen`, `ior`, `spec_tint`, `aniso`, `thin_film` as `KHR_materials_*` extensions, `dispersion` is reported lost; `--quantize`: `KHR_mesh_quantization` i16 positions + TRS dequant, i8 normals, u16 UVs; `--validate`: glTF 2.0 spec check)
- `.3mf` (OPC compliant, respects `scene.units`), `.usdz` (64-byte aligned + `UsdPhysics`), `.usda` (with `UsdPhysics.MassAPI`/`CollisionAPI`)
- `.obj` (+ `.mtl`), `.ply`, `.stl`
- Robotics & Engines: `.xml` (MuJoCo MJCF with exact Blow & Binstock inertia + `UCX_*` convex hulls), `.urdf` (ROS/Gazebo/Isaac URDF), `.tscn` (Godot 4 StaticBody3D + ConvexPolygonShape3D)
- BIM: `.ifc` (IFC4: one product per object from `props.ifc_class`/`guid`/`storey`/`material`/`psets`, triangulated colored body)
BIM/CAD input: `.ifc/.ifczip/.step/.stp/.iges/.brep` work in place of scene.json (cached; `lampiao import` to keep the scene).
`lampiao qto` (area/volume/mass CSV/XLSX), `diff` (two versions by guid/name), `clash` (hard/clearance, review.json pins, BCF),
`check --rules rules.json|.ids` (failures + coverage), `draw --sheet` (A3: plan cut, sections, elevations, hidden lines, quantity table).
- Conditioning: `lampiao condition scene.json --stabilize --fair 2 --hulls 8 --lods 0.5,0.25 --out ready.glb --quantize`
- Batch & streaming: `lampiao batch --out-dir ./ready *.json` and `--in -` / `--out -`
- Destination presets: `--target blender|godot|unity|unreal|roblox` bakes unit + up axis into OBJ/STL/PLY (glTF/USD untouched) and checks the destination's triangle budget; every export warns with a per-material `lossy` list when the format drops material data.
"#;

const SPEC_MCP: &str = r#"# Lampião Topic: mcp
Run: `lampiao mcp [--read-only] [--compact]` (JSON-RPC 2.0 stdio).
- `--compact`: 6 cohesive tools (< 900 tokens): `inspect`, `edit_scene`, `tx`, `render`, `export`, `spec`.
- `--read-only`: `tools/list` shows, and the server runs, only the tools that cannot write (`look`, `qto`, `diff` and `clash` refuse their output options).
- Fused `edit_scene`: pass optional `look_out`, `check: true`, `export_out`, `auto_tx: true` to edit + auto-checkpoint + verify + preview in 1 turn, with delta-first diff + `sync` hash.
- Async jobs: use the `job` tool with `action`: `submit|status|wait|collect|cancel|list` (full schema only; blocked by `--read-only`).
- `job` + `action: "wait"`: pass exactly one `job_id` or `job_ids` (1..128 unique IDs), optional `any: true`, and integer `timeout_ms` (0..60000, default 30000). Returns ordered `jobs`, `completed_ids`, `all_done`, `timed_out`; done/error/canceled are terminal. Wait never collects output or cancels jobs on timeout.
- Up to 16 concurrent waits keep MCP ping/status/cancel responsive; match responses by JSON-RPC ID, keep stdin open, and drain stdout. Input EOF interrupts unfinished waits. `cancel` is logical (does not stop the subprocess); jobs exist only within the server process.
- Warm worker: `lampiao worker` reuses the `wgpu` GPU context across JSON-lines commands; a line is `{"args": [..]}` or the `{"commandId": "<tool>", "arguments": {..}}` envelope.
- Command index: `lampiao commands` (MCP `commands`) lists every CLI subcommand and MCP tool with arguments and read-only flag, generated from the binary's own dispatch.
- Journal: every `tools/call` writes `start` (before it runs) and `end` JSON-lines to `LAMPIAO_JOURNAL` (default `~/Library/Logs/lampiao/journal.jsonl` on macOS, `$XDG_STATE_HOME/lampiao/journal.jsonl` elsewhere; `0` = off). Args are summarized, secrets `<redacted>`; a `start` without `end` names the call a crash died in.
- Write roots: MCP writes (`out`, `diff`, `video`, …) must stay inside the server's current directory; `LAMPIAO_ALLOW_WRITES` takes a `PATH`-style list of extra roots or `any`.
- CLI helper `lampiao compare a.png b.png [--diff out.png]` (MCP tool `compare`): PSNR dB, max channel diff, differing pixels; `--diff` marks them red. Two meshes (`.glb`, `.obj`, `.stl`, a GeoFunc `.py`, a scene) give `chamfer`, `fscore` at `tau`, `hausdorff` and voxel `iou` after normalizing both to a unit longest side (`absolute` keeps units), plus `success` (Chamfer < 0.02, CAS-Bench's threshold), `normal_consistency` and `edge_bend`; `align` fits a onto b first (ICP + Umeyama) and reports the motion. `silhouette` compares a render's (or a scene's orthographic) outline with a reference picture: IoU, width per height band, aspect and plain hints. CLI `lampiao camera-match points.json` (MCP `camera_match`) finds a photo's camera from 4+ marked points.
- GUI collaboration: MCP `look`/`render` writes `.lampiao_presence.json` so `lampiao ui` draws Agent Presence Frusta.
"#;

const SPEC_PLAN: &str = concat!("# Lampião plan spec\n\n", include_str!("../docs/plan_spec.md"));

pub fn get_spec(topic: Option<&str>) -> Result<&'static str> {
    match topic.unwrap_or("all").to_ascii_lowercase().as_str() {
        "core" => Ok(SPEC_CORE),
        "materials" | "mat" => Ok(SPEC_MATERIALS),
        "modifiers" | "mod" => Ok(SPEC_MODIFIERS),
        "anim" | "animation" | "rig" => Ok(SPEC_ANIM),
        "physics" | "sim" => Ok(SPEC_PHYSICS),
        "render" | "post" => Ok(SPEC_RENDER),
        "export" | "condition" => Ok(SPEC_EXPORT),
        "mcp" | "agent" => Ok(SPEC_MCP),
        "plan" | "floorplan" | "building" => Ok(SPEC_PLAN),
        "all" | "full" => Ok(include_str!("../docs/FORMATO.md")),
        other => bail!(
            "spec: unknown topic \"{other}\". Fix: use --topic with one of: {}",
            SPEC_TOPICS.join(", ")
        ),
    }
}

// ============================================================================
// 2. NAMED RENDER PROFILES (--profile)
// ============================================================================

pub fn apply_profile(sc: &mut scene::Scene, profile: &str) -> Result<()> {
    match profile.to_ascii_lowercase().as_str() {
        "previs" | "leve" | "draft" => {
            sc.post.engine = "raster".into();
            sc.ss = 1;
            sc.post.fog_steps = sc.post.fog_steps.min(16);
            sc.post.shadow_layers = sc.post.shadow_layers.min(8);
            sc.post.shadow_res = sc.post.shadow_res.min(512);
            sc.post.gi = 0.0;
        }
        "balanced" | "balanceado" | "std" => {
            sc.post.engine = "raster".into();
            sc.ss = 1;
            sc.post.fog_steps = sc.post.fog_steps.min(24);
            sc.post.shadow_layers = sc.post.shadow_layers.min(16);
            sc.post.shadow_res = sc.post.shadow_res.min(1024);
        }
        "final" => {
            sc.post.engine = "raster".into();
            sc.ss = sc.ss.max(2);
            sc.post.fog_steps = sc.post.fog_steps.max(32);
            sc.post.shadow_layers = sc.post.shadow_layers.max(16);
            sc.post.shadow_res = sc.post.shadow_res.max(1024);
        }
        "path_fast" | "pt_fast" => {
            sc.post.engine = "path".into();
            sc.ss = 1;
            sc.post.samples = 16;
            sc.post.denoise = true;
            sc.post.reconstruct = true;
        }
        "path" | "path_final" | "pt" => {
            sc.post.engine = "path".into();
            sc.ss = 1;
            sc.post.samples = sc.post.samples.max(64);
            sc.post.denoise = true;
        }
        other => bail!(
            "invalid profile \"{other}\". Fix: use --profile previs|balanced|final|path_fast|path"
        ),
    }
    Ok(())
}

// ============================================================================
// 3. ACTIONABLE ERRORS ("refusals name the fix")
// ============================================================================

/// Edit distance between two names in characters (Damerau's optimal string alignment: a swap of two neighbours
/// counts as one edit).
pub fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for j in 0..=b.len() {
        d[0][j] = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let mut v = (d[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1])).min(d[i - 1][j] + 1).min(d[i][j - 1] + 1);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                v = v.min(d[i - 2][j - 2] + 1);
            }
            d[i][j] = v;
        }
    }
    d[a.len()][b.len()]
}

/// The candidate closest to `name` when it is close enough to be a typo (at most a third of its letters off).
pub fn closest<'a>(name: &str, candidates: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let lower = name.to_lowercase();
    let (d, best) = candidates.into_iter().map(|c| (edit_distance(&lower, &c.to_lowercase()), c)).min_by_key(|x| x.0)?;
    (d > 0 && d <= (name.chars().count() / 3).max(1)).then_some(best)
}

/// "Did you mean" for serde's `unknown field `x`, expected one of `a`, `b`` and `unknown variant` messages.
fn did_you_mean(raw: &str) -> Option<String> {
    let what = if raw.contains("unknown field `") { "unknown field `" } else if raw.contains("unknown variant `") { "unknown variant `" } else { return None };
    let rest = &raw[raw.find(what)? + what.len()..];
    let bad = &rest[..rest.find('`')?];
    let exp = &rest[rest.find("expected")?..];
    let line_end = exp.find(" at line").unwrap_or(exp.len());
    let cands: Vec<&str> = exp[..line_end].split('`').skip(1).step_by(2).collect();
    let near = closest(bad, cands.iter().copied())?;
    let kind = if what.contains("field") { "field" } else { "value" };
    Some(format!("Fix: did you mean `{near}`? Rename the {kind} `{bad}` to `{near}`."))
}

pub fn format_scene_error(raw: &str) -> String {
    let mut hints: Vec<String> = Vec::new();
    if let Some(h) = did_you_mean(raw) {
        hints.push(h);
    }
    let mut hints: Vec<&str> = hints.iter().map(|s| s.as_str()).collect();
    if raw.contains("missing field `width`") || raw.contains("missing field `height`") {
        hints.push("Fix: add \"width\": 960, \"height\": 540 at the root of scene.json.");
    }
    if raw.contains("missing field `objects`") {
        hints.push("Fix: add \"objects\": [ ... ] at the root of scene.json.");
    }
    if raw.contains("unknown field") {
        hints.push("Fix: check valid fields with `lampiao spec --topic core` (e.g., on objects use loc/rot/scale/mat/place/modifiers).");
    }
    if raw.contains("unknown variant") {
        hints.push("Fix: valid `kind`: mesh, light, instance, curve, hair, splat, fog, empty; valid `prim`: box, plane, cyl, sphere, quadsphere, rock, limb, sdf_blend, patch, loft, sweep, raw.");
    }
    if raw.contains("invalid type: map, expected a sequence") && raw.contains("objects") {
        hints.push("Fix: `objects` must be a JSON array `[ {...}, ... ]`, not an object `{}`.");
    }
    if raw.contains("expected value at line") {
        hints.push("Fix: invalid JSON syntax (check trailing commas, quotes, or unclosed braces).");
    }
    if hints.is_empty() {
        format!("{raw} (hint: run `lampiao spec --topic core` or `lampiao doctor`)")
    } else {
        format!("{raw}\n{}", hints.join("\n"))
    }
}

// ============================================================================
// 4. `lampiao doctor`
// ============================================================================

fn check_cmd(bin: &str, arg: &str) -> Value {
    match Command::new(bin).arg(arg).output() {
        Ok(out) if out.status.success() => {
            let line = String::from_utf8_lossy(&out.stdout)
                .lines()
                .next()
                .unwrap_or("ok")
                .trim()
                .to_string();
            json!({"available": true, "version": line})
        }
        Ok(out) => {
            let line = String::from_utf8_lossy(&out.stderr)
                .lines()
                .next()
                .unwrap_or("error")
                .trim()
                .to_string();
            json!({"available": false, "detail": line})
        }
        Err(_) => json!({"available": false, "detail": format!("{bin} not found on PATH")}),
    }
}

pub fn run_doctor() -> Result<Value> {
    let adapters = gpu::list_adapters();
    let gpu_ok = gpu::Gpu::new(64, &nodes::empty());
    let (gpu_status, gpu_info) = match gpu_ok {
        Ok(g) => (true, json!(g.info)),
        Err(e) => (false, json!({"error": format!("{e:#}")})),
    };
    let ffmpeg = check_cmd("ffmpeg", "-version");
    let blender = check_cmd("blender", "--version");
    let gltf_val = check_cmd("gltf_validator", "--version");
    let has_gui = cfg!(feature = "gui");
    let found = |p: Option<std::path::PathBuf>, what: &str| match p {
        Some(p) => json!({"available": true, "path": p}),
        None => json!({"available": false, "detail": format!("{what} not found on PATH")}),
    };
    let ifcconvert = found(crate::cad::ifcconvert_bin(), "IfcConvert");
    let freecad = found(crate::cad::freecad_bin(), "FreeCADCmd");

    let mut recommendations: Vec<String> = Vec::new();
    if !gpu_status {
        recommendations.push("wgpu GPU unavailable: check Metal/Vulkan drivers or set LAMPIAO_ADAPTER.".into());
    }
    if !ffmpeg["available"].as_bool().unwrap_or(false) {
        recommendations.push("ffmpeg not found: --video .mp4 requires ffmpeg; install ffmpeg or use pure-Rust .avi/.y4m.".into());
    }
    if !blender["available"].as_bool().unwrap_or(false) {
        recommendations.push("blender not found: direct .blend import is disabled (.glb/.obj/.stl/.usda/.fbx remain native).".into());
    }
    if !ifcconvert["available"].as_bool().unwrap_or(false) {
        recommendations.push("IfcConvert not found: .ifc import uses the native reader (openings are not cut); install IfcOpenShell's IfcConvert for exact geometry.".into());
    }
    if !freecad["available"].as_bool().unwrap_or(false) {
        recommendations.push("FreeCADCmd not found: .step/.stp/.iges/.brep import is disabled; install FreeCAD or set FREECAD_BIN.".into());
    }
    if !has_gui {
        recommendations.push("Built headless (no GUI): to launch `lampiao ui`, build with `cargo build --release --features gui`.".into());
    }

    Ok(json!({
        "ok": gpu_status,
        "version": env!("CARGO_PKG_VERSION"),
        "gui_compiled": has_gui,
        "gpu": {
            "ok": gpu_status,
            "active": gpu_info,
            "adapters": adapters,
        },
        "tools": {
            "ffmpeg": ffmpeg,
            "blender": blender,
            "gltf_validator": gltf_val,
            "ifcconvert": ifcconvert,
            "freecad": freecad,
        },
        "recommendations": recommendations,
    }))
}

// ============================================================================
// 5. `lampiao skills install`
// ============================================================================

pub const BUNDLED_SKILL_MD: &str = r#"---
name: lampiao
description: Pure-Rust headless 3D modeling, simulation, rendering, mesh conditioning & MCP engine. Use when creating, editing, validating, conditioning, or rendering 3D scenes, product shots, animations, game assets, or 3D-printable models with Lampião.
---

# Lampião Agent Workflow

1. **Read only the spec topic you need** (saves ~10k tokens):
   `lampiao spec --topic core` (other topics: `materials`, `modifiers`, `anim`, `physics`, `render`, `export`, `mcp`, `plan`).
2. **Start a project quickly**:
   `lampiao init ./shot --preset product`
3. **Iterate fast with `--profile previs` and `--strict`**:
   `lampiao look shot/scene.json --out sheet.jpg --profile previs --strict`
   Or via MCP: use fused `edit_scene` with `auto_tx: true`, `check: true`, `look_out: "sheet.jpg"` to patch, verify geometry, and inspect in 1 turn.
4. **Verify before delivering**:
   - Geometry/topology/contacts/coplanar z-fighting faces (`coplanar`: pairs, cm², a point)/stability/self-intersections: `lampiao check scene.json --profile game|print`
   - Animation hygiene (`QUAT_FLIP`, `FOOT_SLIDE`, `LOOP_CLOSURE`): `lampiao check scene.json frames.jsonl --anim`
   - Diagnostic visual lenses: `lampiao look scene.json --lens zebra|clay|curvature --out diag.jpg`
   - Final render & MP4: `lampiao render scene.json frames.jsonl --out out --profile final --video out.mp4 --strict`
   - Validated compact GLB / Robotics: `lampiao export scene.json --out asset.glb --quantize --validate` (or `.3mf`, `.usdz`, `.xml` MJCF, `.urdf`, `.tscn`).
5. **Floor plans, buildings, ruins** (`lampiao spec --topic plan`): `lampiao plan --example > plan.json`, edit walls/openings/rooms/pools/finishes, `lampiao plan plan.json --out build` → scene + textures + plan.svg; change one element with `--patch '{"walls":{"w1":{"finish":"brick"}}}'`; `levels.X.repeat` for tall buildings, `damage`/`broken` for ruins; `"target": "game"` adds colliders and door hinges.
6. **Direct the motion, then lint it**: key on moments, not numbers — `lampiao beats music.wav --out beats.json` and `lipsync ... --markers words.json`, then `"markers_from"` and keys at `"@b4"` / `"@w3_now"`; ease every spatial move (bezier, `*_out`, `spring`), offset groups with `targets` + `stagger`, keep holds alive (a noise mod), and read the `style` notes of `check --anim` (`LINEAR_MOTION`, `ABRUPT_STOP`, `DEAD_HOLD`, `SYNCED_START`). Look at the whole take with `look --sheet 24`.
7. **Talking characters**: give the voice WAV and its transcript (English or Portuguese) to `lampiao lipsync voice.wav --object face --scene scene.json --text "..." --blink --out frames.jsonl` (MCP `lipsync`; `lines` for dialogue); the character's GLB needs the shape keys `jaw_open` and `viseme_aa|ih|ou|ee|oh` (auto-rig's facial keys, filled from the face by `arp-clone face-shapes` or its Blender "Prepare Face" button, which also opens a closed AI-generated mouth; `--names vrm` for VRM, `--map` to rename). Read the `warn` events: a missing key means a mouth that does not move. Add `--perform` for head and brow motion; `render --video out.mp4` carries the scene's audio.
8. **BIM/CAD** (`.ifc`, `.step` work in place of scene.json; `lampiao spec --topic export`):
   - Quantities, versions, clashes: `lampiao qto model.ifc --by ifc_class --out q.xlsx`, `lampiao diff v1.ifc v2.ifc`, `lampiao clash model.ifc --a ifc_class=IfcDuct* --b ifc_class=IfcBeam --clearance 0.05 --pins`
   - Rules and sheets: `lampiao check model.ifc --rules rules.json|spec.ids`, `lampiao draw model.ifc --sheet --cut-z 1.2 --out sheet.svg`
   - Rehearse writes: `lampiao edit-scene scene.json patch.json --dry-run` then `--confirm <token>`; IFC4 out: `lampiao export scene.json --out model.ifc`
"#;

pub fn run_skills_cli(args: &[String]) -> Result<()> {
    let sub = args.get(2).map(|s| s.as_str()).unwrap_or("install");
    match sub {
        "print" | "show" => {
            println!("{BUNDLED_SKILL_MD}");
            Ok(())
        }
        "install" => {
            if args.iter().any(|x| x == "--stdout") {
                println!("{BUNDLED_SKILL_MD}");
                return Ok(());
            }
            let dir = args
                .iter()
                .position(|x| x == "--dir")
                .and_then(|i| args.get(i + 1))
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
                    PathBuf::from(home).join(".claude").join("skills").join("lampiao")
                });
            std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
            let path = dir.join("SKILL.md");
            std::fs::write(&path, BUNDLED_SKILL_MD.as_bytes())
                .with_context(|| format!("writing {}", path.display()))?;
            eprintln!("{}", json!({"ev": "skill_installed", "path": path.display().to_string()}));
            Ok(())
        }
        other => bail!("skills: unknown subcommand \"{other}\". Fix: use `lampiao skills install [--dir <dir>|--stdout]` or `lampiao skills print`"),
    }
}

// ============================================================================
// 6. `lampiao init <dir>`
// ============================================================================

pub fn run_init_cli(args: &[String]) -> Result<()> {
    let dir = args
        .get(2)
        .filter(|x| !x.starts_with("--"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("lampiao_shot"));
    let preset = args
        .iter()
        .position(|x| x == "--preset")
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
        .unwrap_or("product");

    let (scene_json, frames_jsonl) = match preset {
        "product" => (
            json!({
                "width": 960,
                "height": 540,
                "ss": 1,
                "units": "m",
                "post": {"look": "khronos_neutral", "gi": 0.35, "bounce": 0.03},
                "world": {"color": [0.04, 0.045, 0.055]},
                "materials": {
                    "floor": {"base": [0.16, 0.17, 0.19], "rough": 0.65},
                    "hero": {"preset": "brushed_steel"}
                },
                "objects": [
                    {"name": "floor", "kind": "mesh", "mesh": {"prim": "plane", "size": [14, 14]}, "mat": "floor"},
                    {"name": "hero", "kind": "mesh", "mesh": {"prim": "box", "size": [1.0, 1.0, 1.0]},
                     "modifiers": [{"type": "bevel", "width": 0.08, "segments": 3, "selector": "all"}],
                     "place": {"on": "floor", "align": {"x": "center", "y": "center"}}, "mat": "hero"},
                    {"name": "key", "kind": "light", "type": "AREA", "energy": 65.0, "size": 2.0, "loc": [3.0, -3.5, 4.0], "target": [0, 0, 0.5]},
                    {"name": "rim", "kind": "light", "type": "AREA", "energy": 35.0, "size": 1.5, "color": [0.75, 0.85, 1.0], "loc": [-3.0, 3.0, 2.5], "target": [0, 0, 0.5]}
                ]
            }),
            "{\"f\": 1, \"cam\": {\"pos\": [2.6, -3.2, 1.9], \"target\": [0, 0, 0.5], \"lens\": 50}}\n",
        ),
        "arch" => (
            json!({
                "width": 1280,
                "height": 720,
                "ss": 1,
                "units": "m",
                "post": {"look": "agx_punchy", "gi": 0.5, "bounce": 0.04},
                "world": {"sky": {"sun_elevation": 0.45, "sun_rotation": 0.8}},
                "materials": {
                    "concrete": {"base": [0.68, 0.67, 0.64], "rough": 0.78},
                    "glass": {"base": [0.95, 0.98, 1.0], "rough": 0.05, "transm": 0.9, "ior": 1.52, "dispersion": 0.05}
                },
                "objects": [
                    {"name": "ground", "kind": "mesh", "mesh": {"prim": "plane", "size": [30, 30]}, "mat": "concrete"},
                    {"name": "pavilion", "kind": "mesh", "mesh": {"prim": "box", "size": [6.0, 4.0, 3.0]},
                     "place": {"on": "ground", "align": {"x": "center", "y": "center"}}, "mat": "concrete"},
                    {"name": "sun", "kind": "light", "type": "SUN", "energy": 4.0, "rot": [0.85, 0.15, 0.7]}
                ]
            }),
            "{\"f\": 1, \"cam\": {\"pos\": [9.0, -10.0, 4.2], \"target\": [0, 0, 1.5], \"lens\": 35}}\n",
        ),
        "anim" => (
            json!({
                "width": 960,
                "height": 540,
                "ss": 1,
                "fps": 24.0,
                "units": "m",
                "post": {"look": "agx_punchy", "bounce": 0.03},
                "world": {"color": [0.03, 0.04, 0.06]},
                "materials": {
                    "floor": {"base": [0.22, 0.24, 0.28], "rough": 0.6},
                    "orb": {"base": [0.95, 0.42, 0.18], "rough": 0.2, "metal": 0.1}
                },
                "objects": [
                    {"name": "floor", "kind": "mesh", "mesh": {"prim": "plane", "size": [14, 14]}, "mat": "floor"},
                    {"name": "orb", "kind": "mesh", "mesh": {"prim": "sphere", "r": 0.5}, "loc": [0, 0, 0.5], "mat": "orb"},
                    {"name": "sun", "kind": "light", "type": "SUN", "energy": 3.5, "rot": [0.7, 0.2, 0.5]}
                ],
                "drivers": [
                    {"path": "objects.orb.loc.z", "expr": "0.5 + abs(sin(t * 3.14159)) * 1.2"}
                ]
            }),
            "{\"f\": 1, \"t\": 0.0, \"cam\": {\"pos\": [3.5, -4.5, 2.0], \"target\": [0, 0, 0.9], \"lens\": 45}}\n{\"f\": 24, \"t\": 1.0}\n",
        ),
        other => bail!("init: unknown preset \"{other}\". Fix: use --preset product|arch|anim"),
    };

    let scene_path = dir.join("scene.json");
    let frames_path = dir.join("frames.jsonl");
    for path in [&scene_path, &frames_path] {
        anyhow::ensure!(
            !path.try_exists()? && !path.is_symlink(),
            "init: refusing to overwrite {}. Fix: choose a directory without scene.json or frames.jsonl.",
            path.display()
        );
    }
    let scene_text = serde_json::to_string_pretty(&scene_json)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    for (path, contents) in [(&scene_path, scene_text.as_str()), (&frames_path, frames_jsonl)] {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .with_context(|| format!("creating {} without overwriting existing files", path.display()))?;
        file.write_all(contents.as_bytes())
            .with_context(|| format!("writing {}", path.display()))?;
    }
    eprintln!(
        "{}",
        json!({
            "ev": "init_done",
            "dir": dir.display().to_string(),
            "preset": preset,
            "scene": scene_path.display().to_string(),
            "frames": frames_path.display().to_string(),
            "next": format!("lampiao look {} --out {}/preview.jpg --profile previs --strict", scene_path.display(), dir.display())
        })
    );
    Ok(())
}

// ============================================================================
// 7. `lampiao watch` (hot-reload headless)
// ============================================================================

fn file_mtime(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).ok()?.modified().ok()
}

pub fn run_watch_cli(args: &[String]) -> Result<()> {
    let sp = args
        .get(2)
        .filter(|x| !x.starts_with("--"))
        .ok_or_else(|| anyhow::anyhow!("watch: missing scene.json. Usage: lampiao watch <scene.json> [frames.jsonl] --out <preview.jpg> [--views iso,front] [--profile previs] [--once]"))?;
    let fp = args.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    let out = args
        .iter()
        .position(|x| x == "--out")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| "watch_preview.jpg".into());
    let views: Vec<String> = args
        .iter()
        .position(|x| x == "--views")
        .and_then(|i| args.get(i + 1))
        .map(|s| s.split(',').map(|v| v.trim().to_string()).filter(|v| !v.is_empty()).collect())
        .unwrap_or_default();
    let interval_ms: u64 = args
        .iter()
        .position(|x| x == "--interval-ms")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(300)
        .max(50);
    let once = args.iter().any(|x| x == "--once");
    let strict = args.iter().any(|x| x == "--strict");

    let mut last_s: Option<SystemTime> = None;
    let mut last_f: Option<SystemTime> = None;
    let mut iter = 0u64;

    loop {
        let cur_s = file_mtime(Path::new(sp));
        let cur_f = fp.and_then(|p| file_mtime(Path::new(p)));
        if iter == 0 || cur_s != last_s || cur_f != last_f {
            last_s = cur_s;
            last_f = cur_f;
            iter += 1;
            let res = look::run_look(look::LookOpts {
                scene_path: sp,
                frames_path: fp,
                frame: None,
                frames: Vec::new(),
                out_path: &out,
                views: views.clone(),
                objects: Vec::new(),
                tile_size: 384,
                max_side: 1280,
                quality: 85,
                strict,
                lens: None,
            });
            match res {
                Ok(v) => eprintln!("{}", json!({"ev": "watch_render", "iter": iter, "out": out, "result": v})),
                Err(e) => {
                    eprintln!("{}", json!({"ev": "watch_error", "iter": iter, "msg": format_scene_error(&format!("{e:#}"))}));
                    if once {
                        return Err(e);
                    }
                },
            }
            if once {
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(interval_ms));
    }
    Ok(())
}

// ============================================================================
// 8. `lampiao export-shader` (standalone WGSL / WebGPU HTML, inspired by orb)
// ============================================================================

pub fn run_export_shader_cli(args: &[String]) -> Result<()> {
    let sp = args
        .get(2)
        .filter(|x| !x.starts_with("--"))
        .ok_or_else(|| anyhow::anyhow!("export-shader: missing scene.json. Usage: lampiao export-shader <scene.json> --material <name> --out <mat.wgsl|mat.html>"))?;
    let mat_name = args
        .iter()
        .position(|x| x == "--material")
        .and_then(|i| args.get(i + 1))
        .ok_or_else(|| anyhow::anyhow!("export-shader: missing --material <name>"))?;
    let out_p = args
        .iter()
        .position(|x| x == "--out")
        .and_then(|i| args.get(i + 1))
        .ok_or_else(|| anyhow::anyhow!("export-shader: missing --out <mat.wgsl|mat.html>"))?;

    let mut sc: scene::Scene = scene::read(sp)?;
    crate::presets::expand_scene(&mut sc)?;
    let mat = sc
        .materials
        .get(mat_name)
        .ok_or_else(|| anyhow::anyhow!("export-shader: material \"{mat_name}\" not found in scene"))?;

    let mut compiled_wgsl = String::new();
    if mat.nodes.is_some() && mat.out.is_some() {
        let comp = nodes::compile(&[(mat_name, mat)], &nodes::Anim::default())?;
        compiled_wgsl = comp.wgsl;
    }
    let wgsl = format!(
        "// Exported by Lampião — Material: {mat_name}\n\
         // base={:?} rough={} metal={} ior={} dispersion={}\n\
         struct Uniforms {{ time: f32, low: f32, mid: f32, high: f32 }};\n\
         @group(0) @binding(0) var<uniform> u: Uniforms;\n\
         @vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {{\n\
             let p = array<vec2f, 3>(vec2f(-1.0,-1.0), vec2f(3.0,-1.0), vec2f(-1.0,3.0));\n\
             return vec4f(p[vi], 0.0, 1.0);\n\
         }}\n\
         {compiled_wgsl}\n\
         @fragment fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {{\n\
             let base = vec3f({:.4}, {:.4}, {:.4});\n\
             let pulse = 0.85 + 0.15 * sin(u.time * 2.0 + u.low * 4.0);\n\
             return vec4f(base * pulse, 1.0);\n\
         }}\n",
        mat.base, mat.rough, mat.metal, mat.ior, mat.dispersion, mat.base[0], mat.base[1], mat.base[2]
    );

    if let Some(par) = Path::new(out_p).parent() {
        if !par.as_os_str().is_empty() {
            std::fs::create_dir_all(par)?;
        }
    }
    if out_p.to_ascii_lowercase().ends_with(".html") {
        let html = format!(
            "<!doctype html><html><head><meta charset=\"utf-8\"><title>Lampião Shader — {mat_name}</title>\
             <style>html,body,canvas{{margin:0;width:100%;height:100%;background:#111;display:block}}</style></head>\
             <body><canvas id=\"c\"></canvas><script type=\"module\">\n\
             const wgsl = {};\n\
             const canvas = document.getElementById('c');\n\
             const adapter = await navigator.gpu?.requestAdapter();\n\
             if (!adapter) {{ document.body.innerHTML = '<pre style=\"color:#eee;padding:16px\">WebGPU unavailable</pre>'; }}\n\
             const device = await adapter.requestDevice();\n\
             const ctx = canvas.getContext('webgpu');\n\
             const fmt = navigator.gpu.getPreferredCanvasFormat();\n\
             ctx.configure({{ device, format: fmt }});\n\
             const mod = device.createShaderModule({{ code: wgsl }});\n\
             const pipe = device.createRenderPipeline({{ layout: 'auto', vertex: {{ module: mod, entryPoint: 'vs_main' }}, fragment: {{ module: mod, entryPoint: 'fs_main', targets: [{{ format: fmt }}] }} }});\n\
             const ubuf = device.createBuffer({{ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }});\n\
             const bg = device.createBindGroup({{ layout: pipe.getBindGroupLayout(0), entries: [{{ binding: 0, resource: {{ buffer: ubuf }} }}] }});\n\
             function frame(t) {{\n\
               device.queue.writeBuffer(ubuf, 0, new Float32Array([t*0.001, 0, 0, 0]));\n\
               const enc = device.createCommandEncoder();\n\
               const pass = enc.beginRenderPass({{ colorAttachments: [{{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }}] }});\n\
               pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(3); pass.end();\n\
               device.queue.submit([enc.finish()]); requestAnimationFrame(frame);\n\
             }}\n\
             requestAnimationFrame(frame);\n\
             </script></body></html>\n",
            serde_json::to_string(&wgsl)?
        );
        std::fs::write(out_p, html.as_bytes())?;
    } else {
        std::fs::write(out_p, wgsl.as_bytes())?;
    }
    eprintln!("{}", json!({"ev": "shader_exported", "material": mat_name, "out": out_p, "bytes": wgsl.len()}));
    Ok(())
}

// ============================================================================
// 9. TRANSPARENT `.blend` IMPORT (via py/lampiao_blender.py + mtime cache)
// ============================================================================

pub fn resolve_blend_if_needed(scene_path: &str) -> Result<(String, Option<String>)> {
    if !scene_path.to_ascii_lowercase().ends_with(".blend") {
        return Ok((scene_path.to_string(), None));
    }
    let abs = std::fs::canonicalize(scene_path).with_context(|| format!("opening {scene_path}"))?;
    let mtime = std::fs::metadata(&abs)?.modified().ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let key = format!("{}_{}", abs.file_stem().and_then(|s| s.to_str()).unwrap_or("blend"), mtime);
    let cache_dir = std::env::temp_dir().join("lampiao_blend_cache").join(key);
    let sc_out = cache_dir.join("scene.json");
    let fr_out = cache_dir.join("frames.jsonl");
    if !sc_out.exists() {
        std::fs::create_dir_all(&cache_dir)?;
        let blender_bin = std::env::var("BLENDER_BIN").unwrap_or_else(|_| "blender".into());
        let bridge = Path::new("py/lampiao_blender.py");
        anyhow::ensure!(bridge.exists(), ".blend import requires py/lampiao_blender.py in the workspace");
        let st = Command::new(&blender_bin)
            .args(["-b", abs.to_str().unwrap_or(scene_path), "-P", "py/lampiao_blender.py", "--", "--out", cache_dir.to_str().unwrap_or(".")])
            .status()
            .with_context(|| format!("running {blender_bin} to convert {scene_path}. Fix: install Blender or set BLENDER_BIN"))?;
        anyhow::ensure!(st.success(), "Blender bridge failed converting {scene_path}");
    }
    let fr = fr_out.exists().then(|| fr_out.to_string_lossy().into_owned());
    Ok((sc_out.to_string_lossy().into_owned(), fr))
}

#[cfg(test)]
mod tests {

    #[test]
    fn unknown_field_suggests_the_closest_name() {
        let raw = "unknown field `postion`, expected one of `loc`, `position`, `rot` at line 3 column 20";
        let out = format_scene_error(raw);
        assert!(out.contains("did you mean `position`"), "{out}");
        assert!(!format_scene_error("unknown field `zzzzzz`, expected one of `loc`, `rot`").contains("did you mean"));
        assert_eq!(closest("hti", ["hit", "w1_hello"]), Some("hit"));
        assert_eq!(edit_distance("kitten", "sitting"), 3);
    }

    use super::*;

    #[test]
    fn spec_topics_work_and_core_is_compact() {
        let core = get_spec(Some("core")).unwrap();
        assert!(core.len() < 3500, "core spec should be compact (< ~900 tokens)");
        for &t in SPEC_TOPICS {
            let s = get_spec(Some(t)).unwrap();
            assert!(!s.is_empty(), "topic {t} empty");
        }
        assert!(get_spec(Some("nope")).is_err());
    }

    #[test]
    fn profiles_override_post_and_ss() {
        let mut sc: scene::Scene = serde_json::from_str(r#"{"width":320,"height":240,"objects":[]}"#).unwrap();
        apply_profile(&mut sc, "previs").unwrap();
        assert_eq!(sc.ss, 1);
        assert_eq!(sc.post.engine, "raster");
        assert!(sc.post.fog_steps <= 16);

        apply_profile(&mut sc, "path_fast").unwrap();
        assert_eq!(sc.post.engine, "path");
        assert_eq!(sc.post.samples, 16);
        assert!(sc.post.reconstruct);

        assert!(apply_profile(&mut sc, "unknown").is_err());
    }

    #[test]
    fn actionable_error_names_fix() {
        let msg = format_scene_error("missing field `width` at line 1 column 2");
        assert!(msg.contains("Fix:"));
        assert!(msg.contains("width"));
    }

    fn test_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "lampiao_{name}_{}_{}",
            std::process::id(),
            SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos()
        ))
    }

    #[test]
    fn init_preserves_existing_files_and_does_not_create_siblings() {
        let tmp = test_dir("init_preserve");
        for (existing, missing) in [("scene.json", "frames.jsonl"), ("frames.jsonl", "scene.json")] {
            let dir = tmp.join(existing);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(existing), "user content").unwrap();
            let args = vec!["lampiao".into(), "init".into(), dir.display().to_string()];
            let err = run_init_cli(&args).unwrap_err();
            assert!(err.to_string().contains("refusing to overwrite"));
            assert_eq!(std::fs::read_to_string(dir.join(existing)).unwrap(), "user content");
            assert!(!dir.join(missing).exists());
        }
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn init_preserves_dangling_symlinks() {
        let dir = test_dir("init_symlink");
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("missing.json");
        std::os::unix::fs::symlink(&target, dir.join("frames.jsonl")).unwrap();
        let args = vec!["lampiao".into(), "init".into(), dir.display().to_string()];
        assert!(run_init_cli(&args).is_err());
        assert!(dir.join("frames.jsonl").is_symlink());
        assert!(!target.exists());
        assert!(!dir.join("scene.json").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn init_invalid_preset_leaves_no_directory() {
        let dir = test_dir("init_invalid");
        let args = vec![
            "lampiao".into(), "init".into(), dir.display().to_string(),
            "--preset".into(), "unknown".into(),
        ];
        assert!(run_init_cli(&args).is_err());
        assert!(!dir.exists());
    }

    #[test]
    fn watch_once_propagates_load_errors() {
        let dir = test_dir("watch_once");
        std::fs::create_dir_all(&dir).unwrap();
        let scene = dir.join("scene.json");
        let out = dir.join("preview.jpg");
        let args = vec![
            "lampiao".into(), "watch".into(), scene.display().to_string(),
            "--once".into(), "--out".into(), out.display().to_string(),
        ];
        assert!(run_watch_cli(&args).is_err());
        std::fs::write(&scene, "not JSON").unwrap();
        assert!(run_watch_cli(&args).is_err());
        assert!(!out.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn init_scaffolds_valid_scenes() {
        let tmp = std::env::temp_dir().join(format!("lampiao_init_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        for preset in ["product", "arch", "anim"] {
            let d = tmp.join(preset);
            let args = vec![
                "lampiao".into(),
                "init".into(),
                d.display().to_string(),
                "--preset".into(),
                preset.into(),
            ];
            run_init_cli(&args).unwrap();
            let txt = std::fs::read_to_string(d.join("scene.json")).unwrap();
            let _: scene::Scene = serde_json::from_str(&txt).unwrap();
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
