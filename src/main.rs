//! Lampião — headless 3D renderer for agents (no graphical interface).
//! Input: scene.json + frames.jsonl. Output: JPEGs + JSON events (one line per event) on stderr.
#![recursion_limit = "256"]
mod agent_ux;
mod anim;
mod astro;
mod bevel;
mod color;
mod compositor;
mod condition;
mod constraints;
mod coplanar;
mod curves;
mod draw;
mod drivers;
mod level;
mod oracle;
mod pathcurve;
mod physics;
mod place;
mod presets;
mod rules;
mod qto;
mod rehearse;
mod profiling;
mod budgets;
mod cad;
mod bvh;
mod compare;
mod geofunc;
mod mesh_compare;
mod params;
mod commands;
mod clash;
mod journal;
mod splat;
mod nodes;
mod parity;
mod pt;
mod geom;
mod groom;
mod fabric;
mod geonodes;
mod mesh;
mod mesh_analysis;
mod mesh_ops;
mod modifiers;
mod particles;
mod patch;
mod sequencer;
mod sha256;
mod sim;
mod subdiv;
mod heighteval;
mod import;
mod ifc;
mod ifc_export;
mod sheet;
mod plan;
mod plan_tex;
mod step21;
mod inspect;
mod look;
mod export;
mod export_target;
mod fracture;
mod mcp;
mod gpu;
mod scene;
mod tex;
mod motion_match;
mod neural_tween;
mod tube;
mod sfx;
mod weather;
mod weather_audio;
mod lipsync;
mod beats;
mod textfx;
mod otio;
mod review;
mod shot;
mod tween;
mod usd;
mod uv_bake;
mod video;
mod voxel;
mod world;
mod align;
mod camera_match;
mod geometry_script;
mod geonodes_extra;
mod silhouette;
#[cfg(feature = "gui")]
mod ui;

use anyhow::Context;
use std::io::Write;
use std::sync::{mpsc, Arc, Mutex};

type JpegJob = (String, u32, u32, OutImg);

/// Formats accepted in scene.json `"format"`.
pub const FORMATS: [&str; 5] = ["jpg", "png", "png16", "exr", "exr32"];

/// An image ready to write: the final pixels and, for EXR, the passes that go in as layers of the same file.
struct OutImg {
    pix: gpu::Pix,
    aov: Vec<pt::AovImg>,
    /// EXR in 32-bit float (otherwise half precision, Blender's default)
    full_float: bool,
}

impl From<Vec<u8>> for OutImg {
    fn from(v: Vec<u8>) -> Self {
        OutImg { pix: gpu::Pix::U8(v), aov: Vec::new(), full_float: false }
    }
}
type JpegWorker = std::thread::JoinHandle<anyhow::Result<usize>>;

const USAGE: &str = "lampiao — headless 3D renderer (wgpu: Metal/Vulkan) for agents

usage:
  lampiao render <scene.json> <frames.jsonl> --out <folder> [--only A-B] [--every N] [--skip-existing] [--threads N] [--video out.mp4|out.avi|out.y4m] [--strict] [--hash] [--out-force] [--timings report.json]
                      writes fNNNN.jpg, or .png/.exr according to \"format\" in scene.json (jpg, png, png16, exr, exr32)
  lampiao edit <edit.json> --out <folder> [--otio cut.otio]
                      assembles clips, transitions, SRT subtitles, WAV audio and video without ffmpeg
  lampiao edit-scene <scene.json> --patch <patch.json|JSON> [--out <out.json>] [--dry-run] [--confirm <token>] [--identity <JSON|file>]
                      applies an RFC 7396 JSON Merge Patch (file or inline JSON), validates it and shows the diff;
                      --dry-run rehearses (no write) and returns a token, --confirm <token> writes only if nothing changed
                      since and reads the result back, --identity refuses the edit if a named object is not the expected one
  lampiao look <scene.json> [frames.jsonl] --out <sheet.jpg> [--views iso,front,right,top] [--frames 1,8,16 | --sheet 36] [--objects a,b] [--size 384] [--max-side 1280] [--frame N] [--strict]
                      renders several views or temporal frames with labels into a JPEG contact sheet (no ffmpeg)
  lampiao draw <scene.json> [frames.jsonl] --out <blueprint.svg> [--objects a,b] [--frame N]
              [--sheet [--views plan,section:y=V,section:x=V,front,back,left,right,top] [--cut-z H] [--by ifc_class|material|object]
               [--title T] [--no-hidden]]   A3 sheet at a standard scale: plan cut at H, sections, elevations, hidden lines dashed, quantity table
                      builds a dimensioned SVG technical blueprint in 4 orthographic views (TOP/FRONT/RIGHT/ISO)
  lampiao trace <img.png> --out <curve.json> [--threshold 0.5] [--simplify 1.2] [--scale 1.0]
                      traces a PNG image into 2D curves (kind: curve) in pure Rust
  lampiao condition <scene.json> [--out <x.glb|x.3mf|x.usdz|x.obj>] [--weld 0.001] [--lods 0.5,0.25] [--hulls 8] [--quantize]
                      conditions meshes (weld, exact inertia, stability, QEM LODs and CoACD convex hulls)
  lampiao check-level <scene.json> [--voxel 0.25] [--player-height 1.8] [--seed x,y,z] [--reach a:b]
                      checks leaks (flood fill), voxel navmesh, A* and line of sight (LOS)
  lampiao presets     lists the 32 calibrated PBR materials (preset:<name>)
  lampiao worker      persistent JSON-lines worker over stdin/stdout (reuses the process between calls);
                      a line is {\"args\": [..]} or the {\"commandId\", \"arguments\"} envelope of `lampiao commands`
  lampiao check <scene.json> [frames.jsonl] [--profile general|game|print] [--target game|unity|mobile|print] [--max-tris N] [--objects a,b] [--frame N] [--rules rules.json|rules.ids]
                      geometry audit (non-manifold, normals, watertight, UVs, triangle budget, coplanar faces);
                      --target adds per-target budgets (triangles per object and maximum texture side);
                      --rules checks IDS-style rules (class, material, props, size, headroom) with failures and coverage
  lampiao compare <a.png|jpg> <b.png|jpg> [--diff out.png]
  lampiao compare <ref.png> <render.png|scene.json> --silhouette [--registered] [--bands 10] [--mask-a m.png] [--mask-b f0001.object.png]
                  [--m-per-px S --ground-row R [--axis-col C] [--view front|back|right|left|deg] [--objects a,b] [--frames f.jsonl] [--frame N]] [--diff out.png]
                      outline match against a reference: IoU, width per height band, aspect, edge offsets, plain hints
                      compares two images pixel by pixel: PSNR, maximum difference and differing pixels (--diff writes
                      an image marking the differing ones in red); two meshes (.glb/.obj/.ply/.stl/.usd, a GeoFunc .py
                      or a scene) give Chamfer, F-score@tau, Hausdorff and voxel IoU after normalizing both to a unit
                      longest side ([--samples 8192] [--tau 0.02] [--res 64, 0 = no IoU] [--absolute] [--seed 0]), plus
                      normal_consistency and edge_bend; --align first fits a onto b (ICP + Umeyama: turn, offset, scale)
  lampiao measure <scene.json> [frames.jsonl] --action bounds|distance|overlaps [--objects a,b] [--frame N]
                      measures bounding boxes, distances between surfaces and overlaps in world space
  lampiao import <file.ifc|.ifczip|.step|.stp|.iges|.igs|.brep> --out <folder> [--engine auto|native|ifcconvert] [--spaces]
                      converts a BIM/CAD file into scene.json + frames.jsonl + meshes, one object per product with
                      props (ifc_class, guid, storey, material, type, psets); IFC geometry is native Rust or
                      IfcConvert (IfcOpenShell) when installed, STEP/IGES go through FreeCAD. Every command also
                      opens these files directly (cached conversion)
  lampiao plan <plan.json> [--out <folder>] [--patch <JSON|file>] [--level L] [--no-svg] [--strict] | lampiao plan --example
                      floor plan → 3D: walls (mitred, with doors/windows), rooms (floor/ceiling finishes), slabs, pools,
                      stairs, typical floors (levels.X.repeat) and ruins (damage + rubble), finishes with seamless
                      textures (concrete, wood, paint, tile, glass, water, brick, stone…); writes scene.json, frames.jsonl,
                      meshes, textures and plan.svg, with BIM props and game hints; --patch merge-patches plan.json first
  lampiao qto <scene.json> [frames.jsonl] [--by object|material|ifc_class|storey|<prop>] [--density mat=kg/m3,..] [--out x.csv|x.xlsx|x.json] [--frame N]
                      quantity take-off in metric units: area, closed volume, mass and triangles per group (CSV/XLSX/JSON)
  lampiao clash <scene.json> [frames.jsonl] [--a <selector>] [--b <selector>] [--clearance M] [--tolerance M] [--group-by ifc_class|material|<prop>] [--pins] [--review review.json] [--bcf x.bcfzip] [--out clash.json] [--frame N]
                      clash detection: hard (crossing or contained) and clearance clashes between two groups (name
                      patterns or prop=value), grouped by class; writes review.json pins and BCF 2.1 topics
  lampiao clash <scene.json> <frames.jsonl> --camera [--every N] [--out camera.json]
                      frames where the camera sits inside a closed object (a room or dome that also holds the target
                      does not count); posed objects every N frames (default 12) and the last
  lampiao diff <a.json> <b.json> [--out diff.json] [--no-measure]
                      compares two scene versions by a stable key per object (props.guid, else name): added, removed,
                      changed fields and area/volume/position deltas
  lampiao inspect <scene.json> [frames.jsonl] [--object <name>] [--frame N]
                      compact scene summary or one object's details without dumping the whole JSON
  lampiao stage <scene.json> [--out <out.json>] [--frames-out <frames.jsonl>] [--view iso|front|...] [--preset studio|dark|bright] [--objects a,b]
                      sets up camera, 3-point lighting, floor and world scaled to the subject
  lampiao voxel <init|info|equip|add-cube|add-accessory|paint|export|import-bbmodel> ...
                      modular voxel/pixel-art modeler in Blockbench style (swappable accessories, .bbmodel, .glb, --studio)
  lampiao export <scene.json> [frames.jsonl] --out <x.glb|x.obj|x.ply|x.stl|x.3mf|x.usda|x.usdz|x.xml|x.urdf|x.tscn|x.ifc|-> [--frame N] [--quantize] [--validate] [--target blender|godot|unity|unreal|roblox]
                      exports the scene evaluated at frame N (default: the first) with modifiers applied;
                      warns with a lossy list per material when the format drops material data; --target bakes the
                      destination's unit and up axis into OBJ/STL/PLY and checks its triangle budget; .ifc writes IFC4
                      (one product per object: props.ifc_class/guid/storey/material/psets, triangulated body, colors)
  lampiao bake <scene.json> --object <name|idx> --pass <albedo|normal|ao|rough|emit|orm|curv|cavity|edges> [--size N] --out <img.png>
                      bakes a UV-space pass of the object into a PNG texture
  lampiao bake-sim <scene.json> <frames.jsonl> --out <folder>
                      pre-simulates particles into binary cache files (.lptc)
  lampiao assemble <plan.json> <output.mp4> [--threads N]
      final assembly without ffmpeg (macOS only): clips → Lanczos scale + CAS, subtitle layer,
      voice + SFX + room tone + music with sidechain, -14 LUFS, H.264 (VideoToolbox) + AAC (AudioToolbox)
  lampiao doctor      environment diagnostics: GPU adapters, ffmpeg, blender, gltf_validator (JSON)
  lampiao init [dir] [--preset product]
                      scaffolds a starter scene.json + frames.jsonl in <dir> (default lampiao_shot)
  lampiao skills [install|print] [--stdout]
                      installs (or prints) the bundled SKILL.md for agents
  lampiao watch <scene.json> [frames.jsonl] --out <preview.jpg> [--views iso,front] [--profile previs] [--once]
                      headless hot-reload: re-renders a contact sheet whenever the scene changes on disk
  lampiao export-shader <scene.json> --material <name> --out <mat.wgsl|mat.html>
                      exports one material as a standalone WGSL shader or a WebGPU HTML preview
  lampiao export-geonodes <scene.json> --object NAME [--modifier K] [--tree \"Name\"] --out tree.py
                      writes an object's nodes modifier as a Geometry Script program (Blender 5.2+ extension) that
                      builds the same graph as real Blender nodes; warnings name the approximations
  lampiao batch <a.json> [b.json ...] [--out-dir batch_out] [--out-fmt glb] [--jobs 4] [--quantize]
                      exports many scenes in parallel (multi-core)
  lampiao sfx <whoosh|swish|impact|thud|boom|pop|click|ding|riser|rumble|footstep|blip|list> --out <x.wav> [--seed N] [--pitch P] [--volume V]
                      synthesized sound effect as a 48 kHz WAV (no sample files; same inputs, same samples);
                      audio tracks also take sfx (a preset name), seed and pitch
  lampiao lipsync [voice.wav] --object <index|name> --out <frames.jsonl> [--text <transcript>|--text-file t.txt] [--lang auto|pt|en] [--scene scene.json] [--start S] [--fps F] [--names autorig|vrm|jaw] [--map aa=Mouth_A,jaw=-] [--blink] [--seed N] [--perform [--head-bone B]] [--expr mouth_smile=0.4] [--into frames.jsonl] [--timeline t.json] [--markers words.json] [--words starts.json]
                      mouth shape keys from a voice WAV and its text (English or Portuguese) as set.<obj>.morph tracks:
                      speech islands from the audio, syllables from the text, blinks and a held expression; --perform adds
                      head nods/sway (object rot or --head-bone), brow_raise and blinks in pauses; warns about shape keys
                      the scene's GLB lacks; --spec lines.json (or --spec-json '<json>') takes several lines or characters
  lampiao beats <audio.wav> --out <beats.json> [--fps F] [--start S] [--min-gap 0.1] [--sensitivity 1]
                      onsets (spectral flux), tempo and beat grid of a soundtrack as markers b1.., o1.. in video
                      seconds; a scene reads them with \"markers_from\" and keys on them (\"@b4\", \"@o12-2\")
  lampiao camera-match <points.json> [--image photo.jpg] [--lens mm] [--out cam.jsonl] [--frame 1]
                      the camera of a photo from 4+ marked points with known world positions (pose and lens, no
                      roll): cam pos/target/lens, per-point reprojection error and hints; --out writes a frames line
  lampiao note <scene.json> --text \"..\" [--frame N] [--object name] [--at x,y,z] [--image path.png] [--bbox x0,y0,x1,y1] [--strokes json]
                      pins a note or visual markup to a moment and an object in review.json (lampiao ui shows it; in the UI, select
                      an object and press C, or toggle Markup Mode with M)
  lampiao shot <shots.json> --out <frames.jsonl> [--into frames.jsonl]
                      camera moves as a camera track: static, dolly, orbit, handheld (seeded shake) and dolly_zoom
                      (lens follows the distance, the subject keeps its size); --into merges the cam into existing frames
  lampiao tween <frames.jsonl> --out <dense.jsonl> [--ease monotone|catmull|linear|smooth] [--favor F] [--step N]
                      in-betweens from key poses: fills every frame between the keys of each numeric value
  lampiao commands [--name X] [--text]
                      generated index of every CLI subcommand and MCP tool, with the {commandId, arguments} envelope
  lampiao version     version, commit and bridge contract (JSON)
  lampiao spec        prints the input format (for the agent to read)
  lampiao probe       shows the GPU found (JSON)
  lampiao mcp [--read-only] [--compact]
                      MCP server over stdio (tools, prompts, resources, tx snapshots and inline image results)
  lampiao ui [scene.json]
                      opens the minimalist dark-theme GUI (build with --features gui)

render rewrites the selected frames by default. --skip-existing is an explicit resume:
use it only after checking that the scene, frames and render parameters did not change.
Output .jpg = JPEG; .png = PNG with alpha (post.transparent, like Cycles' Film > Transparent);
format png16 = 16-bit PNG; exr/exr32 = scene-linear EXR with the passes (post.aov) as layers.

events on stderr (one JSON per line): load, frame (every 25), warn, done, error";

/// Subcommands the `worker` runs in-process (kept equal to its dispatch by a test in `commands`).
const WORKER_COMMANDS: &[&str] = &[
    "render", "look", "export", "check", "measure", "plan", "qto", "diff", "clash", "inspect", "stage", "draw", "trace", "condition", "check-level", "edit-scene", "doctor", "commands",
];

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = match a.get(1).map(|s| s.as_str()) {
        Some("render") => render(&a),
        Some("export") => export(&a),
        Some("bake") => bake_cli(&a),
        Some("bake-sim") => bake_sim_cli(&a),
        Some("edit") => edit_cli(&a),
        Some("edit-scene") => edit_scene_cli(&a),
        // `montar` is the original (Portuguese) name, kept so existing scripts still run
        Some("assemble") | Some("montar") => montar_cli(&a),
        Some("commands") => commands::run_cli(&a, USAGE, WORKER_COMMANDS),
        Some("tween") => tween::run_cli(&a),
        Some("shot") => shot::run_cli(&a),
        Some("sfx") => sfx::run_cli(&a),
        Some("lipsync") => lipsync::run_cli(&a),
        Some("beats") => beats::run_cli(&a),
        Some("camera-match") => camera_match::run_cli(&a),
        Some("export-geonodes") => geometry_script::run_export_cli(&a),
        Some("note") => review::run_note_cli(&a),
        Some("version") | Some("--version") => {
            // BRIDGE: version of the bridge ↔ binary contract (segments, --hash receipt, bridge particles, LAMPIAO_POST/COMPOSITOR)
            println!("{}", serde_json::json!({"version": env!("CARGO_PKG_VERSION"), "git": env!("LAMPIAO_GIT"), "bridge": 4}));
            Ok(())
        }
        Some("look") => look_cli(&a),
        Some("check") => check_cli(&a),
        Some("compare") => compare::run_cli(&a),
        Some("measure") => measure_cli(&a),
        Some("import") => cad::run_import_cli(&a),
        Some("qto") => qto::run_qto_cli(&a),
        Some("plan") => plan::run_cli(&a),
        Some("clash") => clash::run_cli(&a),
        Some("diff") => qto::run_diff_cli(&a),
        Some("inspect") => inspect_cli(&a),
        Some("stage") => stage_cli(&a),
        Some("draw") => draw_cli(&a),
        Some("trace") => draw::run_trace_cli(&a),
        Some("condition") => condition::run_condition_cli(&a),
        Some("batch") => condition::run_batch_cli(&a),
        Some("check-level") => level::run_check_level_cli(&a),
        Some("presets") => {
            println!("{}", serde_json::to_string_pretty(&presets::list_presets_json()).unwrap());
            Ok(())
        }
        Some("doctor") => agent_ux::run_doctor().map(|rep| {
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }),
        Some("skills") => agent_ux::run_skills_cli(&a),
        Some("init") => agent_ux::run_init_cli(&a),
        Some("watch") => agent_ux::run_watch_cli(&a),
        Some("export-shader") => agent_ux::run_export_shader_cli(&a),
        Some("worker") => worker_cli(),
        Some("voxel") => voxel::cli(&a),
        Some("spec") => {
            let topic = arg(&a, "--topic");
            agent_ux::get_spec(topic.as_deref()).map(|s| println!("{s}"))
        }
        Some("probe") => gpu::Gpu::new(256, &nodes::empty()).map(|g| {
            let adapters = gpu::list_adapters();
            println!("{}", serde_json::json!({"gpu": g.info, "adapters": adapters}));
        }),
        Some("mcp") => mcp::run_opts(a.iter().any(|x| x == "--read-only"), a.iter().any(|x| x == "--compact")),
        Some("ui") => {
            #[cfg(feature = "gui")]
            {
                let p = a.get(2).map(std::path::PathBuf::from);
                ui::run(p)
            }
            #[cfg(not(feature = "gui"))]
            {
                Err(anyhow::anyhow!(
                    "this binary was built without the GUI. Build with: cargo run --release --features gui -- ui [scene.json]"
                ))
            }
        }
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2)
        }
    };
    if let Err(e) = r {
        eprintln!("{}", serde_json::json!({"ev": "error", "msg": format!("{e:#}")}));
        std::process::exit(1);
    }
}

#[cfg(target_os = "macos")]
fn montar_cli(a: &[String]) -> anyhow::Result<()> {
    let threads = arg(a, "--threads").map(|t| t.parse()).transpose()?.unwrap_or(2usize);
    let pos: Vec<&String> = a.iter().skip(2).enumerate()
        .filter(|(i, x)| !x.starts_with("--") && (*i == 0 || a[i + 1] != "--threads"))
        .map(|(_, x)| x).collect();
    anyhow::ensure!(pos.len() == 2, "usage: lampiao assemble <plan.json> <output.mp4> [--threads N]");
    let plan: lampiao_montador::Plan = serde_json::from_str(&std::fs::read_to_string(pos[0])?)
        .map_err(|e| anyhow::anyhow!("{}: {e}", pos[0]))?;
    let rel = lampiao_montador::montar(&plan, pos[1], threads)?;
    eprintln!("{}", serde_json::json!({"ev": "done", "out": pos[1], "relatorio": rel}));
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn montar_cli(_: &[String]) -> anyhow::Result<()> {
    anyhow::bail!("lampiao assemble only exists on macOS (VideoToolbox/AudioToolbox)")
}

fn bake_cli(args: &[String]) -> anyhow::Result<()> {
    anyhow::ensure!(args.len() >= 3, "usage: lampiao bake <scene.json> --object <name|idx> --pass <albedo|normal|ao|rough|emit|orm|curv|cavity|edges> [--size N] --out <img.png>");
    let scene_path = &args[2];
    let mut obj = String::new();
    let mut pass = "albedo".to_string();
    let mut size = 512u32;
    let mut out = String::new();
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--object" if i + 1 < args.len() => { obj = args[i + 1].clone(); i += 2; }
            "--pass" if i + 1 < args.len() => { pass = args[i + 1].clone(); i += 2; }
            "--size" if i + 1 < args.len() => { size = args[i + 1].parse().context("--size")?; i += 2; }
            "--out" if i + 1 < args.len() => { out = args[i + 1].clone(); i += 2; }
            other => anyhow::bail!("bake: unknown argument {other}"),
        }
    }
    anyhow::ensure!(!obj.is_empty(), "bake: missing --object");
    anyhow::ensure!(!out.is_empty(), "bake: missing --out");
    uv_bake::run_bake(scene_path, &obj, &pass, size, &out)
}

fn bake_sim_cli(args: &[String]) -> anyhow::Result<()> {
    anyhow::ensure!(args.len() >= 4, "usage: lampiao bake-sim <scene.json> <frames.jsonl> --out <folder>");
    let (sc, fr) = (&args[2], &args[3]);
    let mut out = String::new();
    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => { out = args[i + 1].clone(); i += 2; }
            other => anyhow::bail!("bake-sim: unknown argument {other}"),
        }
    }
    anyhow::ensure!(!out.is_empty(), "bake-sim: missing --out");
    particles::run_bake_sim(sc, fr, &out)
}

fn edit_cli(args: &[String]) -> anyhow::Result<()> {
    anyhow::ensure!(args.len() >= 3, "usage: lampiao edit <edit.json> --out <folder> [--otio cut.otio]");
    let spec = &args[2];
    let otio_out = arg(args, "--otio");
    if let Some(o) = &otio_out {
        let v = otio::write(spec, o)?;
        let tracks = v["tracks"]["children"].as_array().map_or(0, Vec::len);
        eprintln!("{}", serde_json::json!({"ev": "otio", "out": o, "tracks": tracks}));
        if arg(args, "--out").is_none() {
            return Ok(()); // timeline only
        }
    }
    let out = arg(args, "--out").unwrap_or_else(|| "edit_out".into());
    sequencer::run_edit(spec, &out)
}

pub(crate) fn json_merge_patch(target: &mut serde_json::Value, patch: &serde_json::Value) {
    if let serde_json::Value::Object(pm) = patch {
        if !target.is_object() {
            *target = serde_json::Value::Object(serde_json::Map::new());
        }
        let tm = target.as_object_mut().unwrap();
        for (k, v) in pm {
            if v.is_null() {
                tm.remove(k);
            } else if let Some(existing) = tm.get_mut(k) {
                json_merge_patch(existing, v);
            } else {
                let mut empty = serde_json::Value::Null;
                json_merge_patch(&mut empty, v);
                tm.insert(k.clone(), empty);
            }
        }
    } else {
        *target = patch.clone();
    }
}

fn edit_scene_cli(args: &[String]) -> anyhow::Result<()> {
    anyhow::ensure!(args.len() >= 3, "usage: lampiao edit-scene <scene.json> --patch <patch.json|JSON> [--out <out.json>] [--dry-run] [--confirm <token>] [--identity <JSON|file>]");
    let sp = &args[2];
    let patch_arg = arg(args, "--patch").ok_or_else(|| anyhow::anyhow!("edit-scene: missing --patch <patch.json|JSON>"))?;
    let out_p = arg(args, "--out").unwrap_or_else(|| sp.clone());
    let dry_run = args.iter().any(|x| x == "--dry-run");
    let confirm = arg(args, "--confirm");
    let before_txt = std::fs::read_to_string(sp)?;
    let before: serde_json::Value = serde_json::from_str(&before_txt)?;
    if let Some(id) = arg(args, "--identity") {
        let id_txt = if id.trim_start().starts_with('{') { id } else { std::fs::read_to_string(&id).with_context(|| format!("reading {id}"))? };
        let idv: serde_json::Value = serde_json::from_str(&id_txt).context("edit-scene: invalid --identity JSON")?;
        rehearse::check_identity(&before, &idv)?;
    }
    let mut base = before.clone();
    let patch_str = if patch_arg.trim_start().starts_with('{') {
        patch_arg
    } else {
        std::fs::read_to_string(&patch_arg).with_context(|| format!("reading patch {patch_arg}"))?
    };
    let patch: serde_json::Value = serde_json::from_str(&patch_str).context("edit-scene: invalid patch JSON")?;
    json_merge_patch(&mut base, &patch);
    // validate the resulting JSON against Scene before writing
    let _: scene::Scene = scene::from_value(base.clone(), None).map_err(|e| anyhow::anyhow!("edit-scene: invalid resulting scene: {e:#}"))?;
    let diff = inspect::diff_scene_json(&before, &base);
    let tok = rehearse::token(&before_txt, &patch, &out_p);
    if dry_run {
        let identity = rehearse::touched_identity(&before, &diff);
        eprintln!(
            "{}",
            serde_json::json!({"ev": "rehearsed", "out": out_p, "diff": diff, "token": tok, "identity": identity, "wrote": false,
                               "next": "repeat the same call with --confirm <token> to write"})
        );
        return Ok(());
    }
    match &confirm {
        Some(t) if *t != tok => anyhow::bail!(
            "{}",
            serde_json::json!({"ev": "stale_rehearsal", "wrote": false, "expected_token": t, "actual_token": tok,
                               "fix": "The scene, the patch or --out changed since the dry run: rehearse again with --dry-run."})
        ),
        None if rehearse::rehearsal_required() => anyhow::bail!(
            "edit-scene: LAMPIAO_REQUIRE_REHEARSAL is set; run with --dry-run first, then --confirm <token>"
        ),
        _ => {}
    }
    let txt = serde_json::to_string_pretty(&base)?;
    atomic_write(&out_p, "edit-scene", |w| Ok(w.write_all(txt.as_bytes())?))?;
    let readback = rehearse::read_back(&out_p, &base)?;
    eprintln!(
        "{}",
        serde_json::json!({"ev": "edited_scene", "out": out_p, "diff": diff, "confirmed": confirm.is_some(), "readback": readback})
    );
    Ok(())
}

fn parse_csv_arg(a: &[String], flag: &str) -> Vec<String> {
    arg(a, flag)
        .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
        .unwrap_or_default()
}

fn check_cli(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("check: missing scene.json"))?;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    let frame = arg(a, "--frame").map(|s| s.parse::<i64>().context("--frame")).transpose()?;
    let profile = arg(a, "--profile").unwrap_or_else(|| "general".into());
    let max_tris = arg(a, "--max-tris").map(|s| s.parse::<usize>().context("--max-tris")).transpose()?;
    let objects = parse_csv_arg(a, "--objects");
    let target = arg(a, "--target");
    if a.iter().any(|x| x == "--anim") {
        let sc: scene::Scene = scene::read(sp)?;
        let mut frames = match fp {
            Some(f) => scene::load_frames(f)?,
            None => {
                // no frames.jsonl: every frame up to the scene's last curve key
                let last = curves::build(&sc)?.iter().map(|c| c.span().1).fold(1.0f32, f32::max).ceil() as i64;
                (1..=last).map(|f| serde_json::from_str::<scene::Frame>(&format!(r#"{{"f": {f}}}"#))).collect::<Result<_, _>>()?
            }
        };
        curves::apply(&sc, &mut frames)?;
        let base = std::path::Path::new(sp).parent();
        let res = anim::lint_animation_with_base(&sc, &frames, base);
        println!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }
    if let Some(rp) = arg(a, "--rules") {
        let res = rules::run_rules(sp, fp, frame, &rp)?;
        println!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }
    let res = inspect::run_check(sp, fp, frame, &profile, max_tris, &objects, target.as_deref())?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}

fn measure_cli(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("measure: missing scene.json"))?;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    let frame = arg(a, "--frame").map(|s| s.parse::<i64>().context("--frame")).transpose()?;
    let action = arg(a, "--action").unwrap_or_else(|| "bounds".into());
    let objects = parse_csv_arg(a, "--objects");
    let res = inspect::run_measure(sp, fp, frame, &action, &objects)?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}

fn inspect_cli(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("inspect: missing scene.json"))?;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    let frame = arg(a, "--frame").map(|s| s.parse::<i64>().context("--frame")).transpose()?;
    let object = arg(a, "--object");
    let res = inspect::run_inspect(sp, fp, frame, object.as_deref())?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}

fn stage_cli(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("stage: missing scene.json"))?;
    let out = arg(a, "--out");
    let frames_out = arg(a, "--frames-out");
    let view = arg(a, "--view").unwrap_or_else(|| "iso".into());
    let preset = arg(a, "--preset").unwrap_or_else(|| "studio".into());
    let objects = parse_csv_arg(a, "--objects");
    let res = inspect::run_stage(sp, out.as_deref(), frames_out.as_deref(), &view, &preset, &objects)?;
    eprintln!("{}", res);
    Ok(())
}

/// `n` frames spread evenly over the whole take (frames.jsonl numbers, else 1 to the last curve key), for
/// `look --sheet N`: one still per moment, the film at a glance.
fn sheet_frames(sp: &str, fp: Option<&str>, n: usize) -> anyhow::Result<Vec<i64>> {
    // the frames that exist: frames.jsonl's own numbers (gaps and all), else 1..the last curve key
    let all: Vec<i64> = match fp {
        Some(f) => {
            let mut v: Vec<i64> = scene::load_frames(f)?.iter().map(|x| x.f).collect();
            v.sort_unstable();
            v.dedup();
            v
        }
        None => {
            let sc = scene::read(sp)?;
            (1..=curves::build(&sc)?.iter().map(|c| c.span().1).fold(1.0f32, f32::max).ceil() as i64).collect()
        }
    };
    anyhow::ensure!(!all.is_empty(), "look --sheet: no frames");
    let last = all.len() - 1;
    let mut out: Vec<i64> = (0..n)
        .map(|k| all[if n == 1 { 0 } else { (last as f64 * k as f64 / (n - 1) as f64).round() as usize }])
        .collect();
    out.dedup();
    Ok(out)
}

fn look_cli(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("look: missing scene.json"))?;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    let out = arg(a, "--out").ok_or_else(|| anyhow::anyhow!("look: missing --out <sheet.jpg>"))?;
    let frame = arg(a, "--frame").map(|s| s.parse::<i64>().context("--frame")).transpose()?;
    let mut frames: Vec<i64> = parse_csv_arg(a, "--frames")
        .into_iter()
        .filter_map(|s| s.parse::<i64>().ok())
        .collect();
    if let Some(n) = arg(a, "--sheet") {
        let n: usize = n.parse().context("--sheet")?;
        anyhow::ensure!(n >= 1, "--sheet: at least 1 frame");
        anyhow::ensure!(frames.is_empty(), "look: use --frames or --sheet, not both");
        frames = sheet_frames(sp, fp, n)?;
    }
    let views = parse_csv_arg(a, "--views");
    let objects = parse_csv_arg(a, "--objects");
    let tile_size = arg(a, "--size").and_then(|s| s.parse().ok()).unwrap_or(384u32);
    let max_side = arg(a, "--max-side").and_then(|s| s.parse().ok()).unwrap_or(1280u32);
    let quality = arg(a, "--quality").and_then(|s| s.parse().ok()).unwrap_or(85u8);
    let strict = a.iter().any(|x| x == "--strict");
    let lens = arg(a, "--lens");
    let res = look::run_look(look::LookOpts {
        scene_path: sp,
        frames_path: fp,
        frame,
        frames,
        out_path: &out,
        views,
        objects,
        tile_size,
        max_side,
        quality,
        strict,
        lens,
    })?;
    eprintln!("{}", res);
    Ok(())
}

fn draw_cli(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("draw: missing scene.json"))?;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    let out = arg(a, "--out").ok_or_else(|| anyhow::anyhow!("draw: missing --out <blueprint.svg>"))?;
    let frame = arg(a, "--frame").map(|s| s.parse::<i64>().context("--frame")).transpose()?;
    let objects = parse_csv_arg(a, "--objects");
    let sheet_views = parse_csv_arg(a, "--views");
    if a.iter().any(|x| x == "--sheet") || !sheet_views.is_empty() || arg(a, "--cut-z").is_some() {
        let views = if sheet_views.is_empty() { vec!["plan".into(), "section:y".into(), "front".into(), "right".into()] } else { sheet_views };
        let plan_z = arg(a, "--cut-z").map(|s| s.parse::<f32>().context("--cut-z")).transpose()?;
        let opts = sheet::SheetOpts {
            views,
            plan_z,
            by: arg(a, "--by"),
            title: arg(a, "--title"),
            objects: &objects,
            hidden: !a.iter().any(|x| x == "--no-hidden"),
        };
        let res = sheet::run_sheet(sp, fp, frame, &out, &opts)?;
        eprintln!("{}", res);
        return Ok(());
    }
    let res = draw::run_draw(sp, fp, frame, &out, &objects)?;
    eprintln!("{}", res);
    Ok(())
}

/// Persistent JSON-lines worker via stdin/stdout: keeps the process and GPU context warm across calls.
fn worker_cli() -> anyhow::Result<()> {
    use std::io::BufRead;
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    // Pre-warm the GPU device (if available) to eliminate cold-start latency on subsequent calls
    let warm_gpu = gpu::Gpu::new(64, &nodes::empty()).ok();
    let gpu_name = warm_gpu.as_ref().map(|g| g.info.clone());
    writeln!(stdout, "{}", serde_json::json!({"ev": "worker_ready", "warm_gpu": gpu_name.is_some(), "gpu": gpu_name}))?;
    stdout.flush()?;
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: serde_json::Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                writeln!(stdout, "{}", serde_json::json!({"ok": false, "error": format!("invalid JSON: {e}")}))?;
                stdout.flush()?;
                continue;
            }
        };
        if req.get("op").and_then(|v| v.as_str()) == Some("ping") {
            writeln!(stdout, "{}", serde_json::json!({"ok": true, "warm_gpu": gpu_name.is_some()}))?;
            stdout.flush()?;
            continue;
        }
        let mut argv = vec!["lampiao".to_string()];
        if let Some(env) = commands::envelope_argv(&req) {
            match env {
                Ok(v) => argv.extend(v),
                Err(e) => {
                    writeln!(stdout, "{}", serde_json::json!({"ok": false, "error": e}))?;
                    stdout.flush()?;
                    continue;
                }
            }
        } else if let Some(arr) = req.get("args").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    argv.push(s.to_string());
                }
            }
        }
        let t0 = std::time::Instant::now();
        let res = match argv.get(1).map(|s| s.as_str()) {
            Some("render") => render(&argv),
            Some("look") => look_cli(&argv),
            Some("export") => export(&argv),
            Some("check") => check_cli(&argv),
            Some("measure") => measure_cli(&argv),
            Some("qto") => qto::run_qto_cli(&argv),
            Some("plan") => plan::run_cli(&argv),
            Some("clash") => clash::run_cli(&argv),
            Some("diff") => qto::run_diff_cli(&argv),
            Some("inspect") => inspect_cli(&argv),
            Some("stage") => stage_cli(&argv),
            Some("draw") => draw_cli(&argv),
            Some("trace") => draw::run_trace_cli(&argv),
            Some("condition") => condition::run_condition_cli(&argv),
            Some("check-level") => level::run_check_level_cli(&argv),
            Some("edit-scene") => edit_scene_cli(&argv),
            Some("doctor") => agent_ux::run_doctor().map(|r| println!("{}", serde_json::to_string(&r).unwrap())),
            Some("commands") => commands::run_cli(&argv, USAGE, WORKER_COMMANDS),
            Some(other) => Err(anyhow::anyhow!("worker: unsupported command '{other}'")),
            None => Err(anyhow::anyhow!("worker: missing args")),
        };
        let ms = t0.elapsed().as_millis() as u64;
        match res {
            Ok(()) => writeln!(stdout, "{}", serde_json::json!({"ok": true, "ms": ms}))?,
            Err(e) => writeln!(stdout, "{}", serde_json::json!({"ok": false, "ms": ms, "error": format!("{e:#}")}))?,
        }
        stdout.flush()?;
    }
    drop(warm_gpu);
    Ok(())
}

fn write_jpeg(path: &str, w: u32, h: u32, rgba: &[u8], quality: u8) -> anyhow::Result<()> {
    // Workers that get the same destination cannot share the temporary file.
    static NEXT_TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = format!("{path}.{}.{id}.tmp", std::process::id());
    let mut created = false;
    let result = (|| -> anyhow::Result<()> {
        anyhow::ensure!(
            (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(4)) == Some(rgba.len()),
            "invalid RGBA size for {w}x{h}"
        );
        let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        if let Some(d) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(d).context("create output folder")?;
        }
        let f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)
            .context("create temporary JPEG")?;
        created = true;
        let mut bw = std::io::BufWriter::new(f);
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bw, quality)
            .encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
            .context("codificar JPEG")?;
        bw.flush().context("write temporary JPEG")?;
        drop(bw);
        std::fs::rename(&tmp, path).context("rename temporary JPEG")?;
        Ok(())
    })();
    if created && result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result.with_context(|| format!("JPEG {path}"))
}

/// PNG with alpha (Cycles' transparent film only shows in it, not in JPEG).
fn write_png(path: &str, w: u32, h: u32, rgba: &[u8]) -> anyhow::Result<()> {
    static NEXT_TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = format!("{path}.{}.{id}.tmp", std::process::id());
    let mut created = false;
    let result = (|| -> anyhow::Result<()> {
        anyhow::ensure!(
            (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(4)) == Some(rgba.len()),
            "invalid RGBA size for {w}x{h}"
        );
        if let Some(d) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(d).context("create output folder")?;
        }
        let f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)
            .context("create temporary PNG")?;
        created = true;
        let mut bw = std::io::BufWriter::new(f);
        image::write_buffer_with_format(&mut bw, rgba, w, h, image::ExtendedColorType::Rgba8, image::ImageFormat::Png)
            .context("codificar PNG")?;
        bw.flush().context("write temporary PNG")?;
        drop(bw);
        std::fs::rename(&tmp, path).context("rename temporary PNG")?;
        Ok(())
    })();
    if created && result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result.with_context(|| format!("PNG {path}"))
}

/// Morph names that frames.jsonl sets but the object's GLB does not have (they would silently do nothing).
/// Numeric names (target indices) are not checked.
fn missing_morphs(w: &world::World, frames: &[scene::Frame], names: &[String]) -> Vec<String> {
    let mut used: std::collections::BTreeMap<usize, std::collections::BTreeSet<String>> = Default::default();
    for f in frames {
        for (k, d) in &f.set {
            if let (Ok(i), Some(m)) = (k.parse::<usize>(), &d.morph) {
                used.entry(i).or_default().extend(m.keys().filter(|n| n.parse::<usize>().is_err()).cloned());
            }
        }
    }
    let mut out = Vec::new();
    for (i, keys) in used {
        if keys.is_empty() {
            continue;
        }
        let label = match names.get(i).filter(|n| !n.is_empty()) {
            Some(n) => format!("object \"{n}\" ({i})"),
            None => format!("object {i}"),
        };
        match w.morph_names(i) {
            None => out.push(format!(
                "{label} has no shape keys (morph targets), so frames.jsonl morph changes on it do nothing; \
                 give its GLB shape keys (auto-rig `arp-clone face-shapes` or the Blender \"Prepare Face\" button fill jaw_open/viseme_*)"
            )),
            Some(have) => {
                let miss: Vec<String> = keys.difference(&have).cloned().collect();
                if !miss.is_empty() {
                    let list: Vec<String> = have.iter().cloned().collect();
                    out.push(format!(
                        "{label} has no shape key named {} (it has: {}); rename them with lipsync --names/--map",
                        miss.join(", "),
                        if list.is_empty() { "only unnamed targets".to_string() } else { list.join(", ") }
                    ));
                }
                let empty: Vec<String> = keys.intersection(&w.empty_morphs(i)).cloned().collect();
                if !empty.is_empty() {
                    out.push(format!(
                        "{label}: shape key{} {} {} empty (all offsets zero), so driving {} does nothing; sculpt {} \
                         (auto-rig \"Prepare Face\" fills the mouth and brows, not blinks or eye looks)",
                        if empty.len() > 1 { "s" } else { "" },
                        empty.join(", "),
                        if empty.len() > 1 { "are" } else { "is" },
                        if empty.len() > 1 { "them" } else { "it" },
                        if empty.len() > 1 { "them" } else { "it" }
                    ));
                }
            }
        }
    }
    out
}

/// `folder/f0001.jpg` + `depth` → `folder/f0001.depth.png`
fn aov_path(frame: &str, name: &str) -> String {
    let p = std::path::Path::new(frame);
    let stem = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "frame".into());
    p.with_file_name(format!("{stem}.{name}.png")).to_string_lossy().to_string()
}

/// Pass (AOV) as PNG: 16-bit gray (depth in cm, ids) or 8-bit RGB (normal, albedo).
fn write_aov(path: &str, a: &pt::AovImg) -> anyhow::Result<()> {
    if let Some(d) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = format!("{path}.{}.tmp.png", std::process::id());
    if let Some(v) = &a.l16 {
        image::ImageBuffer::<image::Luma<u16>, _>::from_raw(a.w, a.h, v.clone()).ok_or_else(|| anyhow::anyhow!("passe {}", a.name))?.save(&tmp)?;
    } else if let Some(v) = &a.rgb8 {
        image::ImageBuffer::<image::Rgb<u8>, _>::from_raw(a.w, a.h, v.clone()).ok_or_else(|| anyhow::anyhow!("passe {}", a.name))?.save(&tmp)?;
    }
    std::fs::rename(&tmp, path).with_context(|| format!("passe {path}"))
}

/// Writes by swapping at the end (temporary + rename), so a half-written file never lands at the destination.
fn atomic_write(path: &str, what: &str, body: impl FnOnce(&mut std::io::BufWriter<std::fs::File>) -> anyhow::Result<()>) -> anyhow::Result<()> {
    static NEXT_TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = format!("{path}.{}.{id}.tmp", std::process::id());
    let mut created = false;
    let result = (|| -> anyhow::Result<()> {
        if let Some(d) = std::path::Path::new(path).parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(d).context("create output folder")?;
        }
        let f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp).with_context(|| format!("create temporary {what}"))?;
        created = true;
        let mut bw = std::io::BufWriter::new(f);
        body(&mut bw)?;
        bw.flush().with_context(|| format!("write temporary {what}"))?;
        drop(bw);
        std::fs::rename(&tmp, path).with_context(|| format!("rename temporary {what}"))?;
        Ok(())
    })();
    if created && result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result.with_context(|| format!("{what} {path}"))
}

/// 16-bit RGBA PNG (display values, like Blender's 16-bit PNG).
fn write_png16(path: &str, w: u32, h: u32, rgba: &[u16]) -> anyhow::Result<()> {
    anyhow::ensure!((w as usize) * (h as usize) * 4 == rgba.len(), "invalid RGBA16 size for {w}x{h}");
    atomic_write(path, "PNG16", |bw| {
        let bytes: &[u8] = bytemuck::cast_slice(rgba);
        image::write_buffer_with_format(bw, bytes, w, h, image::ExtendedColorType::Rgba16, image::ImageFormat::Png).context("codificar PNG16")
    })
}

/// Scene-linear EXR: RGBA + one channel per component of each pass (`Depth.Z`, `Normal.X`, …), in a single part
/// (the "multilayer" that Blender, Nuke and the like read). ZIP compression; half precision unless `full`.
fn write_exr(path: &str, w: u32, h: u32, rgba: &[f32], aov: &[pt::AovImg], full: bool) -> anyhow::Result<()> {
    use exr::prelude::*;
    let n = (w as usize) * (h as usize);
    anyhow::ensure!(n * 4 == rgba.len(), "invalid RGBA float size for {w}x{h}");
    let samples = |v: Vec<f32>, full: bool| if full { FlatSamples::F32(v) } else { FlatSamples::F16(v.into_iter().map(f16::from_f32).collect()) };
    let mut chans: Vec<AnyChannel<FlatSamples>> = Vec::new();
    for (c, name) in ["R", "G", "B", "A"].iter().enumerate() {
        chans.push(AnyChannel::new(*name, samples((0..n).map(|k| rgba[k * 4 + c]).collect(), full)));
    }
    for a in aov {
        anyhow::ensure!(a.w == w && a.h == h && a.f.len() == n * a.ch.len(), "pass {} has the wrong size", a.name);
        for (c, name) in a.ch.iter().enumerate() {
            // data passes always in 32-bit float, like Blender; only color passes follow `full`
            let exact = full || !matches!(a.name, "albedo" | "emission" | "environment");
            let v: Vec<f32> = (0..n).map(|k| a.f[k * a.ch.len() + c]).collect();
            chans.push(AnyChannel::new(*name, samples(v, exact)));
        }
    }
    let layer = Layer::new((w as usize, h as usize), LayerAttributes::default(), Encoding::SMALL_LOSSLESS, AnyChannels::sort(SmallVec::from_vec(chans)));
    atomic_write(path, "EXR", |bw| Image::from_layer(layer).write().to_buffered(bw).map_err(|e| anyhow::anyhow!("codificar EXR: {e}")))
}

/// Writes in the pixel format; the path extension must match (.exr for float, .png for 16 bits).
fn write_out(path: &str, w: u32, h: u32, img: &OutImg, quality: u8) -> anyhow::Result<()> {
    let ext = std::path::Path::new(path).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    match &img.pix {
        gpu::Pix::F32(v) => {
            anyhow::ensure!(ext == "exr", "{path}: format exr writes .exr");
            write_exr(path, w, h, v, &img.aov, img.full_float)
        }
        gpu::Pix::U16(v) => {
            anyhow::ensure!(ext == "png", "{path}: format png16 writes .png");
            write_png16(path, w, h, v)
        }
        gpu::Pix::U8(v) => {
            anyhow::ensure!(ext != "exr", "{path}: for .exr use \"format\": \"exr\" in scene.json");
            write_image(path, w, h, v, quality)
        }
    }
}

fn write_image(path: &str, w: u32, h: u32, rgba: &[u8], quality: u8) -> anyhow::Result<()> {
    if path.to_ascii_lowercase().ends_with(".png") {
        write_png(path, w, h, rgba)
    } else {
        write_jpeg(path, w, h, rgba, quality)
    }
}

#[cfg(test)]
fn jpeg_workers(threads: usize, quality: u8, hash: bool) -> (mpsc::SyncSender<JpegJob>, Vec<JpegWorker>) {
    jpeg_workers_profile(threads, quality, hash, None)
}

fn jpeg_workers_profile(threads: usize, quality: u8, hash: bool, report: Option<Arc<Mutex<profiling::Report>>>) -> (mpsc::SyncSender<JpegJob>, Vec<JpegWorker>) {
    let (tx, rx) = mpsc::sync_channel::<JpegJob>(threads * 2);
    let rx = Arc::new(Mutex::new(rx));
    let mut workers = Vec::with_capacity(threads);
    for _ in 0..threads {
        let rx = rx.clone();
        let report = report.clone();
        workers.push(std::thread::spawn(move || {
            let mut completed = 0;
            loop {
                let job = rx.lock().unwrap().recv();
                let Ok((path, w, h, img)) = job else { break };
                let started = profiling::start(report.is_some());
                write_out(&path, w, h, &img, quality)?;
                if let Some(report) = &report { report.lock().unwrap().record("encode_write", profiling::elapsed(started)); }
                if hash {
                    // receipt of the real file (the caller does not need to reread the frames to redo hashes)
                    let sha = sha256::file_hex(&path)?;
                    eprintln!("{}", serde_json::json!({"ev": "frame_out", "path": path, "sha256": sha}));
                }
                completed += 1;
            }
            Ok(completed)
        }));
    }
    // Do not keep a receiver outside the workers: send must fail if they all die.
    (tx, workers)
}

fn join_jpeg_workers(workers: Vec<JpegWorker>) -> anyhow::Result<usize> {
    let mut completed = 0;
    let mut error = None;
    for worker in workers {
        let result = match worker.join() {
            Ok(result) => result,
            Err(payload) => {
                let msg = payload.downcast_ref::<String>().map(String::as_str)
                    .or_else(|| payload.downcast_ref::<&str>().copied()).unwrap_or("no message");
                Err(anyhow::anyhow!("worker JPEG panicked: {msg}"))
            }
        };
        match result {
            Ok(count) => completed += count,
            Err(e) => { if error.is_none() { error = Some(e); } }
        }
    }
    // Even on error, wait for all workers before ending the process.
    match error {
        Some(e) => Err(e),
        None => Ok(completed),
    }
}

/// `lampiao export scene.json [frames.jsonl] --out x.glb [--frame N]`: applies the frames up to N (positions, curves,
/// physics, poses) and writes the scene in that state.
fn export(a: &[String]) -> anyhow::Result<()> {
    let sp_raw = a.get(2).filter(|x| !x.starts_with("--") || x.as_str() == "-").ok_or_else(|| anyhow::anyhow!("missing scene.json (or - for stdin)"))?;
    let (sp_owned, auto_fp) = if sp_raw == "-" { (sp_raw.clone(), None) } else { cad::resolve(sp_raw)? };
    let sp = &sp_owned;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).or(auto_fp.as_ref());
    let out = arg(a, "--out").ok_or_else(|| anyhow::anyhow!("missing --out <file.glb|.obj|.ply|.stl|.3mf|.usda|.usdz|.xml|.urdf|.tscn|.ifc|->"))?;
    let out_fmt = arg(a, "--out-fmt").unwrap_or_else(|| "glb".into());
    let want = arg(a, "--frame").map(|s| s.parse::<i64>().map_err(|_| anyhow::anyhow!("--frame {s}: invalid integer"))).transpose()?;
    let scene_txt = if sp == "-" {
        let mut s = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut s)?;
        s
    } else {
        std::fs::read_to_string(sp)?
    };
    let base = if sp == "-" { std::path::Path::new(".") } else { std::path::Path::new(sp).parent().unwrap_or(std::path::Path::new(".")) };
    let sc: scene::Scene = scene::from_text(&scene_txt, Some(base)).map_err(|e| anyhow::anyhow!("{sp}: {e:#}"))?;
    let unit_s = sc.unit_scale();
    let props_by_name: std::collections::HashMap<String, serde_json::Value> =
        sc.objects.iter().filter_map(|o| o.props.clone().map(|p| (o.name.clone(), p))).collect();
    let mut frames = match fp {
        Some(fp) => scene::load_frames(fp)?,
        None => vec![serde_json::from_str::<scene::Frame>(r#"{"f": 1}"#)?],
    };
    anyhow::ensure!(!frames.is_empty(), "frames.jsonl has no frames");
    curves::apply(&sc, &mut frames)?;
    let fps = sc.fps;
    let n = match want {
        Some(w) => frames.iter().position(|f| f.f == w).ok_or_else(|| anyhow::anyhow!("--frame {w}: frame does not exist in frames.jsonl"))?,
        None => 0,
    };
    let base = if sp == "-" {
        std::path::PathBuf::from(".")
    } else {
        std::path::Path::new(sp).parent().unwrap_or(std::path::Path::new(".")).to_path_buf()
    };
    let t0 = std::time::Instant::now();
    let mut w = world::World::load_opts(sc, &frames[..=n], &base, true)?;
    for f in &frames[..=n] {
        w.frame(f, false);
    }
    let f = &frames[n];
    let (mut es, warns) = w.export(f.t.unwrap_or(f.f as f32 / fps))?;
    if (unit_s - 1.0).abs() > 1e-6 {
        let sm = glam::Mat4::from_scale(glam::Vec3::splat(unit_s));
        for o in &mut es.objs {
            for x in &mut o.xf {
                *x = sm * *x;
            }
        }
    }
    for m in warns {
        eprintln!("{}", serde_json::json!({"ev": "warn", "msg": m}));
    }
    let quantize = a.iter().any(|x| x == "--quantize");
    let validate = a.iter().any(|x| x == "--validate");
    let target_name = if out == "-" { format!("stdout.{out_fmt}") } else { out.clone() };
    let ext = export_target::ext_of(&target_name);
    let dest = arg(a, "--target").map(|t| export_target::find(&t).map_err(|e| anyhow::anyhow!(e))).transpose()?;
    if let Some(t) = dest {
        let fix = export_target::world_fix(t, &ext);
        if fix != glam::Mat4::IDENTITY {
            for o in &mut es.objs {
                for x in &mut o.xf {
                    *x = fix * *x;
                }
            }
        }
        let tris: Vec<(String, usize)> =
            es.objs.iter().map(|o| (o.name.clone(), o.parts.iter().map(|(m, _)| m.i.len() / 3).sum())).collect();
        for m in export_target::check(t, &tris) {
            eprintln!("{}", serde_json::json!({"ev": "warn", "msg": m}));
        }
        eprintln!("{}", serde_json::json!({"ev": "target", "target": export_target::json_of(t, &ext)}));
    }
    let lost = export::lossy(&ext, &es);
    if !lost.is_empty() {
        eprintln!("{}", serde_json::json!({"ev": "warn", "msg": format!(".{ext} drops material data (see lossy)"), "lossy": lost}));
    }
    let (files, st) = if ext == "ifc" {
        let title = std::path::Path::new(sp).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "lampiao".into());
        let (b, st) = ifc_export::write(&es, &props_by_name, &title)?;
        (vec![(target_name.clone(), b)], st)
    } else {
        export::write_opts(&target_name, &es, quantize)?
    };
    if validate && target_name.to_ascii_lowercase().ends_with(".glb") {
        let rep = export::validate_glb(&files[0].1)?;
        eprintln!("{}", serde_json::json!({"ev": "gltf_validate", "report": rep}));
        anyhow::ensure!(rep["ok"] == true, "export --validate failed: {}", rep["errors"]);
    }
    let mut bytes = 0;
    if out == "-" {
        let mut stdout = std::io::stdout().lock();
        stdout.write_all(&files[0].1)?;
        stdout.flush()?;
        bytes = files[0].1.len();
    } else {
        for (p, b) in &files {
            bytes += b.len();
            atomic_write(p, "export", |w| Ok(w.write_all(b)?))?;
        }
    }
    eprintln!(
        "{}",
        serde_json::json!({"ev": "done", "frame": f.f, "files": files.iter().map(|x| &x.0).collect::<Vec<_>>(), "objects": st.objects,
            "triangles": st.triangles, "vertices": st.vertices, "bytes": bytes, "ms": t0.elapsed().as_millis() as u64})
    );
    Ok(())
}

fn render(a: &[String]) -> anyhow::Result<()> {
    let timing_out = arg(a, "--timings");
    anyhow::ensure!(!a.iter().any(|x| x == "--timings") || timing_out.as_ref().is_some_and(|p| !p.starts_with("--")), "--timings requires a JSON output path");
    let timing = timing_out.is_some();
    profiling::enable(timing);
    let cpu_report = timing.then(|| Arc::new(Mutex::new(profiling::Report::default())));
    let mut gpu_report = profiling::Report::default();
    let mut shadow_layers = (0u64, 0u64);
    let load_started = profiling::start(timing);
    let sp_raw = a.get(2).ok_or_else(|| anyhow::anyhow!("missing scene.json (or .blend)"))?;
    let (sp_resolved, blend_fp) = cad::resolve(sp_raw)?;
    let sp = sp_resolved.as_str();
    let fp_owned = a.get(3).filter(|x| !x.starts_with("--")).cloned().or(blend_fp)
        .ok_or_else(|| anyhow::anyhow!("missing frames.jsonl"))?;
    let fp = fp_owned.as_str();
    let out = arg(a, "--out").unwrap_or_else(|| "out".into());
    std::fs::create_dir_all(&out)?;
    let only = arg(a, "--only").map(|s| {
        let mut it = s.split('-').map(|x| x.parse::<i64>().unwrap_or(0));
        let lo = it.next().unwrap_or(0);
        (lo, it.next().unwrap_or(lo))
    });
    let every = arg(a, "--every").and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).max(1);
    let skip = a.iter().any(|x| x == "--skip-existing");
    let threads = arg(a, "--threads").and_then(|s| s.parse().ok()).unwrap_or(4usize).max(1);
    let video_out = arg(a, "--video");
    let profile = arg(a, "--profile");
    let hash = a.iter().any(|x| x == "--hash");
    // --out-force: each frame's "out" becomes just the file name inside --out (a test render does not
    // overwrite the production frames pointed to by absolute paths in frames.jsonl)
    let out_force = a.iter().any(|x| x == "--out-force");

    let mut sc: scene::Scene = scene::read(sp)?;
    if let Some(ref prof) = profile {
        agent_ux::apply_profile(&mut sc, prof)?;
    }
    let fps_sc = sc.fps;
    let audio_tracks = sc.audio.clone();
    let mut frames = scene::load_frames(fp)?;
    curves::apply(&sc, &mut frames)?;
    let base = std::path::Path::new(sp).parent().unwrap_or(std::path::Path::new(".")).to_path_buf();
    let quality = sc.quality;
    let ext = match sc.format.as_str() {
        "exr" | "exr32" => "exr",
        "png" | "png16" => "png",
        _ => "jpg",
    };
    let full_float = sc.format == "exr32";
    // a frame `out` whose extension does not match the format: error right at load, not in the middle of the render
    for f in &frames {
        if let Some(o) = &f.out {
            let e = std::path::Path::new(o).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            let ok = match ext { "jpg" => e != "exr", x => e == x };
            anyhow::ensure!(ok, "frame {}: out \"{o}\" does not match \"format\": \"{}\" (use .{ext})", f.f, sc.format);
        }
    }
    let aov_ids = sc.post.aov.iter().any(|a| a == "object" || a == "material");
    let obj_names: Vec<String> = sc.objects.iter().map(|o| o.name.clone()).collect();
    let obj_props: Vec<serde_json::Value> = sc.objects.iter().map(|o| o.props.clone().unwrap_or(serde_json::Value::Null)).collect();
    let engine = sc.post.engine.clone();
    let mut w = world::World::load(sc, &frames, &base)?;
    if let Some(report) = &cpu_report { report.lock().unwrap().record("load", profiling::elapsed(load_started)); }
    let missing = missing_morphs(&w, &frames, &obj_names);
    for m in &missing {
        eprintln!("{}", serde_json::json!({"ev": "warn", "msg": m}));
    }
    anyhow::ensure!(missing.is_empty() || !a.iter().any(|x| x == "--strict"), "render --strict: {}", missing.join("; "));
    if aov_ids {
        // id table of the object/material passes (value in the PNG = index + 1; 0 = background)
        let mut ids = serde_json::json!({"objects": obj_names, "materials": w.mat_names});
        if obj_props.iter().any(|p| !p.is_null()) {
            // per-object metadata (IFC class, GUID, storey...) by the same index as `objects`
            ids["props"] = serde_json::Value::Array(obj_props);
        }
        std::fs::write(format!("{out}/aov_ids.json"), serde_json::to_string_pretty(&ids)?)?;
    }

    // parallel JPEG encoding (the GPU keeps rendering), with a bounded queue
    let (tx, workers) = jpeg_workers_profile(threads, quality, hash, cpu_report.clone());
    let mut vw: Option<video::VideoWriter> = None;
    let t0 = std::time::Instant::now();
    let strict = a.iter().any(|x| x == "--strict");
    let rendering = (|| -> anyhow::Result<()> {
        let mut queued = 0usize;
        let mut warned_empty = false;
        for (k, f) in frames.iter().enumerate() {
            let path = match (&f.out, out_force) {
                (Some(o), true) => {
                    let name = std::path::Path::new(o).file_name().map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| format!("f{:04}.{ext}", f.f));
                    format!("{out}/{name}")
                }
                (Some(o), false) => o.clone(),
                (None, _) => format!("{out}/f{:04}.{ext}", f.f),
            };
            let want = !f.skip && only.map_or(true, |(lo, hi)| f.f >= lo && f.f <= hi) && k % every == 0 && !(skip && std::path::Path::new(&path).exists());
            let frame_started = profiling::start(timing);
            let image = w.frame(f, want);
            if let Some(report) = &cpu_report { report.lock().unwrap().record(if want { "frame_evaluate_render_readback" } else { "frame_evaluate_only" }, profiling::elapsed(frame_started)); }
            if let Some(timer) = &w.gpu.timer {
                for (label, ms) in timer.take_frame() { gpu_report.record(&label, Some(ms)); }
            }
            if timing { shadow_layers = (shadow_layers.0 + w.gpu.last_shadow_reused as u64, shadow_layers.1 + w.gpu.last_shadow_rendered as u64); }
            if let Some((fw, fh, img)) = image {
                if w.visible_count() == 0 && !warned_empty {
                    warned_empty = true;
                    eprintln!("{}", serde_json::json!({"ev": "warn", "f": f.f, "msg": "frame with no visible object: frames.jsonl frames are cumulative (each line only carries what changed); to isolate a frame use the whole file with --only N-N"}));
                }
                if strict {
                    let mut rep = match &img {
                        gpu::Pix::U8(raw) => oracle::eval_u8(fw, fh, raw, 4),
                        gpu::Pix::U16(raw) => {
                            let u8s: Vec<u8> = raw.iter().map(|&v| (v >> 8) as u8).collect();
                            oracle::eval_u8(fw, fh, &u8s, 4)
                        }
                        gpu::Pix::F32(raw) => oracle::eval_f32(fw, fh, raw),
                    };
                    let depth_aov = w.aov_out.iter().find(|a| a.name == "depth").and_then(|a| a.l16.as_deref());
                    let obj_aov = w.aov_out.iter().find(|a| a.name == "object").and_then(|a| a.l16.as_deref());
                    if depth_aov.is_some() || obj_aov.is_some() {
                        oracle::eval_spatial(&mut rep, depth_aov, obj_aov, &obj_names, None);
                    }
                    eprintln!("{}", serde_json::json!({"ev": "oracle", "f": f.f, "report": rep.to_json()}));
                    anyhow::ensure!(rep.ok(), "render --strict failed at frame {}: {:?}", f.f, rep.violations);
                }
                if let Some(vp) = &video_out {
                    if let gpu::Pix::U8(raw) = &img {
                        let writer = match &mut vw {
                            Some(w) => w,
                            None => {
                                vw = Some(video::VideoWriter::create(vp, fw, fh, fps_sc, quality)?);
                                vw.as_mut().unwrap()
                            }
                        };
                        writer.push_rgba(raw)?;
                    }
                }
                let mut aov = std::mem::take(&mut w.aov_out);
                if !matches!(img, gpu::Pix::F32(_)) {
                    // outside EXR, each pass becomes a PNG next to the frame
                    for a in aov.drain(..) {
                        write_aov(&aov_path(&path, a.name), &a)?;
                    }
                }
                let queue_started = profiling::start(timing);
                tx.send((path, fw, fh, OutImg { pix: img, aov, full_float })).map_err(|_| anyhow::anyhow!("JPEG workers exited before the send finished"))?;
                if let Some(report) = &cpu_report { report.lock().unwrap().record("output_queue_wait", profiling::elapsed(queue_started)); }
                queued += 1;
                if queued % 25 == 0 {
                    let el = t0.elapsed().as_secs_f64();
                    eprintln!("{{\"ev\":\"frame\",\"f\":{},\"queued\":{queued},\"ms_per_frame\":{:.1}}}", f.f, el * 1000.0 / queued as f64);
                }
            }
        }
        Ok(())
    })();
    if let Some(writer) = vw {
        writer.finish()?;
    }
    let weather_audio_spec = w.sc.world.weather.clone().filter(|ws| ws.auto_audio);
    if !audio_tracks.is_empty() || weather_audio_spec.is_some() {
        let dur = frames.last().map(|f| f.t.unwrap_or(f.f as f32 / fps_sc)).unwrap_or(1.0) + 1.0 / fps_sc;
        let wav = std::path::Path::new(&out).join("audio.wav");
        if let Some(ws) = weather_audio_spec {
            let cam_pos = frames.first().and_then(|f| f.cam.as_ref()).map(|c| glam::Vec3::from(c.pos)).unwrap_or(glam::Vec3::new(0.0, -5.0, 1.6));
            let cam_tgt = frames.first().and_then(|f| f.cam.as_ref()).map(|c| glam::Vec3::from(c.target)).unwrap_or(glam::Vec3::ZERO);
            let fwd = (cam_tgt - cam_pos).normalize_or_zero();
            let right = fwd.cross(glam::Vec3::Z).normalize_or_zero();
            let right = if right.length_squared() < 1e-4 { glam::Vec3::X } else { right };
            let strikes = ws.collect_thunder_strikes(dur, cam_pos, right);
            let stereo = weather_audio::render_timeline(dur, ws.seed, &strikes, |ts| {
                let st = ws.evaluate(ts, cam_pos);
                ws.to_audio_state(&st, right)
            });
            let weather_wav = std::path::Path::new(&out).join(".weather_audio_tmp.wav");
            let scaled: Vec<[f32; 2]> = stereo.into_iter().map(|s| [s[0] * ws.audio_volume, s[1] * ws.audio_volume]).collect();
            if audio_tracks.is_empty() {
                video::write_wav_stereo(&wav, weather_audio::SAMPLE_RATE, &scaled)?;
            } else {
                video::write_wav_stereo(&weather_wav, weather_audio::SAMPLE_RATE, &scaled)?;
                let weather_wav_abs = std::fs::canonicalize(&weather_wav).unwrap_or_else(|_| weather_wav.clone());
                let mut all_tracks = audio_tracks.clone();
                all_tracks.push(serde_json::from_value(serde_json::json!({
                    "path": weather_wav_abs.to_string_lossy(),
                    "volume": 1.0
                }))?);
                video::mix_audio(&all_tracks, dur, &base, &wav)?;
                let _ = std::fs::remove_file(&weather_wav);
            }
        } else {
            video::mix_audio(&audio_tracks, dur, &base, &wav)?;
        }
        if let Some(vp) = &video_out {
            if video::mux_audio_mp4(vp, &wav)? {
                eprintln!("{}", serde_json::json!({"ev": "audio", "video": vp, "wav": wav}));
            }
        }
    }
    drop(tx);
    let done = join_jpeg_workers(workers)?;
    rendering?;
    if let (Some(path), Some(report)) = (&timing_out, &cpu_report) {
        let data = serde_json::json!({
            "version": 1, "device": w.gpu.info, "engine": engine, "frames": done,
            "wall_ms": t0.elapsed().as_secs_f64() * 1000.0,
            "cpu": report.lock().unwrap().json(),
            "gpu": {"available": w.gpu.timer.is_some(), "reason": if w.gpu.timer.is_some() { None } else { Some("adapter does not support TIMESTAMP_QUERY") },
                "semantics": "pass spans, summed per label per output frame; overlapping spans must not be summed across labels", "passes": gpu_report.json(),
                "dropped_passes": w.gpu.timer.as_ref().map(|t| t.dropped.get()).unwrap_or(0),
                "dropped_by_label": w.gpu.timer.as_ref().map(|t| t.dropped_labels()).unwrap_or_else(|| serde_json::json!({}))},
            "shadow_layers": {"reused": shadow_layers.0, "rendered": shadow_layers.1},
            "notes": "Includes cold frames; CPU frame includes evaluation, GPU waits and readback. Encoding overlaps rendering. Profiling synchronizes timestamp readback and can affect throughput. A stage is dropped (never averaged as zero) when the query pool is full or the driver reports a non-monotonic pair."
        });
        atomic_write(path, "timings", |out| Ok(serde_json::to_writer_pretty(out, &data)?))?;
        eprintln!("{}", serde_json::json!({"ev":"timings", "path":path}));
    }
    let el = t0.elapsed().as_secs_f64();
    eprintln!("{{\"ev\":\"done\",\"frames\":{done},\"s\":{el:.2},\"ms_per_frame\":{:.1}}}", if done > 0 { el * 1000.0 / done as f64 } else { 0.0 });
    Ok(())
}

#[cfg(test)]
mod jpeg_tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "lampiao-jpeg-test-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn file(&self, name: &str) -> String {
            self.0.join(name).to_str().unwrap().to_owned()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn assert_no_temps(dir: &Path) {
        for entry in std::fs::read_dir(dir).unwrap() {
            assert_ne!(entry.unwrap().path().extension().and_then(|s| s.to_str()), Some("tmp"));
        }
    }

    #[test]
    fn exr_has_rgba_and_passes_as_channels() {
        use exr::prelude::*;
        let dir = TempDir::new();
        let (w, h) = (3u32, 2u32);
        let rgba: Vec<f32> = (0..24).map(|i| i as f32 * 0.37).collect();
        let depth = pt::AovImg { name: "depth", w, h, l16: None, rgb8: None, f: vec![1.25, 1e10, 3.0, 4.5, 123.456, 0.01], ch: &["Depth.Z"] };
        let nrm = pt::AovImg { name: "normal", w, h, l16: None, rgb8: None, f: (0..18).map(|i| i as f32 / 9.0 - 1.0).collect(), ch: &["Normal.X", "Normal.Y", "Normal.Z"] };
        for full in [false, true] {
            let path = dir.file(&format!("a{full}.exr"));
            write_exr(&path, w, h, &rgba, &[depth.clone(), nrm.clone()], full).unwrap();
            let img = read_all_flat_layers_from_file(&path).unwrap();
            let l = &img.layer_data[0];
            assert_eq!((l.size.0, l.size.1), (3, 2));
            let names: Vec<String> = l.channel_data.list.iter().map(|c| c.name.to_string()).collect();
            assert_eq!(names, ["A", "B", "Depth.Z", "G", "Normal.X", "Normal.Y", "Normal.Z", "R"]);
            let get = |n: &str| -> (Vec<f32>, bool) {
                let c = l.channel_data.list.iter().find(|c| c.name.to_string() == n).unwrap();
                (c.sample_data.values_as_f32().collect(), matches!(c.sample_data, FlatSamples::F32(_)))
            };
            let (r, r32) = get("R");
            assert_eq!(r32, full);
            for k in 0..6 {
                let want = rgba[k * 4];
                assert!((r[k] - want).abs() <= want.abs() * 1e-3, "{} {want}", r[k]);
            }
            let (z, z32) = get("Depth.Z");
            assert!(z32, "depth is always float 32");
            assert_eq!(z, depth.f);
            assert_eq!(get("Normal.Y").0[1], nrm.f[4]);
        }
    }

    #[test]
    fn png16_keeps_16_bits() {
        let dir = TempDir::new();
        let path = dir.file("x.png");
        let v: Vec<u16> = vec![0, 1, 65535, 32768, 12345, 54321, 7, 65534];
        write_png16(&path, 2, 1, &v).unwrap();
        let im = image::open(&path).unwrap().to_rgba16();
        assert_eq!(im.as_raw(), &v);
        assert!(write_out(&dir.file("y.jpg"), 2, 1, &OutImg { pix: gpu::Pix::U16(v), aov: vec![], full_float: false }, 93).is_err());
    }

    #[test]
    fn writes_valid_jpeg_and_replaces_existing() {
        let dir = TempDir::new();
        let path = dir.file("nested/frame.jpg");
        write_jpeg(&path, 1, 1, &[0, 0, 0, 255], 93).unwrap();
        write_jpeg(&path, 2, 2, &[255; 16], 93).unwrap();
        let image = image::open(&path).unwrap().to_rgb8();
        assert_eq!(image.dimensions(), (2, 2));
        assert!(image.get_pixel(0, 0).0.iter().all(|v| *v > 240));
        assert_no_temps(Path::new(&path).parent().unwrap());
    }

    #[test]
    fn drains_workers_and_counts_completed_files() {
        let dir = TempDir::new();
        let (tx, workers) = jpeg_workers(3, 93, false);
        for n in 0..17 {
            tx.send((dir.file(&format!("{n}.jpg")), 2, 2, vec![128; 16].into())).unwrap();
        }
        drop(tx);
        assert_eq!(join_jpeg_workers(workers).unwrap(), 17);
        for n in 0..17 {
            assert_eq!(image::open(dir.file(&format!("{n}.jpg"))).unwrap().width(), 2);
        }
        assert_no_temps(&dir.0);
    }

    #[test]
    fn writes_valid_png_with_alpha_and_replaces_existing() {
        let dir = TempDir::new();
        let path = dir.file("nested/frame.png");
        write_image(&path, 2, 2, &[255; 16], 93).unwrap();
        let image = image::open(&path).unwrap().to_rgba8();
        assert_eq!(image.dimensions(), (2, 2));
        assert_eq!(image.get_pixel(0, 0).0, [255; 4]);
        write_image(&path, 1, 1, &[0, 0, 0, 0], 93).unwrap();
        let image = image::open(&path).unwrap().to_rgba8();
        assert_eq!(image.get_pixel(0, 0).0, [0, 0, 0, 0]);
        assert_no_temps(Path::new(&path).parent().unwrap());
    }

    #[test]
    fn empty_queue_completes_zero_frames() {
        let (tx, workers) = jpeg_workers(2, 93, false);
        drop(tx);
        assert_eq!(join_jpeg_workers(workers).unwrap(), 0);
    }

    #[test]
    fn rename_failure_reaches_join_and_keeps_destination() {
        let dir = TempDir::new();
        let path = dir.file("directory.jpg");
        std::fs::create_dir(&path).unwrap();
        let sentinel = Path::new(&path).join("keep");
        std::fs::write(&sentinel, b"existing").unwrap();
        let (tx, workers) = jpeg_workers(1, 93, false);
        tx.send((path.clone(), 1, 1, vec![255; 4].into())).unwrap();
        drop(tx);
        let error = format!("{:#}", join_jpeg_workers(workers).unwrap_err());
        assert!(error.contains(&path), "{error}");
        assert!(error.contains("rename temporary JPEG"), "{error}");
        assert_eq!(std::fs::read(sentinel).unwrap(), b"existing");
        assert_no_temps(&dir.0);
    }

    #[test]
    fn encoding_failure_reaches_join_and_preserves_existing_jpeg() {
        let dir = TempDir::new();
        let path = dir.file("frame.jpg");
        write_jpeg(&path, 1, 1, &[128; 4], 93).unwrap();
        let original = std::fs::read(&path).unwrap();
        let (tx, workers) = jpeg_workers(1, 93, false);
        // JPEG only accepts dimensions up to u16::MAX; the RGBA is valid, the encoder fails.
        let width = u16::MAX as u32 + 1;
        tx.send((path.clone(), width, 1, vec![0; width as usize * 4].into())).unwrap();
        drop(tx);
        let error = format!("{:#}", join_jpeg_workers(workers).unwrap_err());
        assert!(error.contains("codificar JPEG"), "{error}");
        assert!(error.contains(&path), "{error}");
        assert_eq!(std::fs::read(&path).unwrap(), original);
        assert_no_temps(&dir.0);
    }

    #[test]
    fn failed_workers_disconnect_sender() {
        let dir = TempDir::new();
        let path = dir.file("directory.jpg");
        std::fs::create_dir(&path).unwrap();
        let (tx, workers) = jpeg_workers(2, 93, false);
        for _ in 0..2 {
            tx.send((path.clone(), 1, 1, vec![255; 4].into())).unwrap();
        }
        // Both fail, even with tx alive; no orphan receiver may hold the queue.
        assert!(join_jpeg_workers(workers).is_err());
        assert!(matches!(tx.try_send((path, 1, 1, vec![255; 4].into())), Err(mpsc::TrySendError::Disconnected(_))));
        assert_no_temps(&dir.0);
    }

    #[test]
    fn worker_panic_reaches_join() {
        let worker = std::thread::spawn(|| -> anyhow::Result<usize> {
            panic!("worker test failure");
        });
        let error = join_jpeg_workers(vec![worker]).unwrap_err().to_string();
        assert!(error.contains("worker JPEG panicked"), "{error}");
        assert!(error.contains("worker test failure"), "{error}");
    }

    #[test]
    fn parallel_writes_to_same_path_use_separate_temps() {
        let dir = TempDir::new();
        let path = dir.file("shared.jpg");
        let (tx, workers) = jpeg_workers(4, 93, false);
        for _ in 0..12 {
            tx.send((path.clone(), 32, 32, vec![128; 32 * 32 * 4].into())).unwrap();
        }
        drop(tx);
        assert_eq!(join_jpeg_workers(workers).unwrap(), 12);
        assert_eq!(image::open(path).unwrap().to_rgb8().dimensions(), (32, 32));
        assert_no_temps(&dir.0);
    }
}
