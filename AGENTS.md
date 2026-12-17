# For agents

Lampião is headless-first by default: everything is input file → command → output files + JSON on stderr (an optional
minimalist dark-theme 3D GUI is available via `--features gui` with `lampiao ui [scene.json]` and hot-reloads changes on disk).

1. `lampiao spec [--topic core|materials|modifiers|anim|physics|render|export|mcp|plan|all]` prints the format (use `--topic core` for ~900 tokens). Use `lampiao doctor` to check GPU/tools, `lampiao init <dir>` to scaffold, `lampiao skills install` to install the bundled `SKILL.md`, and `lampiao watch` for headless hot-reload.
2. Build `scene.json` (full scene; supports `units`: `m|cm|mm|in|ft`, `post.look`: `agx_punchy|agx|khronos_neutral`, material `dispersion`, audio-reactive drivers `audio.low/mid/high/energy`, `inertialize(...)`) and `frames.jsonl` (one line per frame, only what changes; changes persist). Typed SDKs in `sdk/python/lampiao.py` and `sdk/ts/lampiao.ts`.
   Name the numbers a shape depends on in `"params": {"R": 0.05, "H": "=R*4"}` and write `"=expr"` anywhere a number goes (`"r": "=R"`; only in a scene with a `params` block, never inside `props`): change one, the shape follows.
   GeoFunc programs (Code-Any-Shape's `gf.*` language) load as `{"prim": "geofunc", "path": "part.py", "params": {"RADIUS": 0.08}}` (needs `pip install geofunc` + Blender 5.0.1 on Linux, cached), Geometry Script programs as `{"prim": "geometry_script", "path": "tree.py", "params": {..}}` (Blender 5.2+ with that extension, cached; `lampiao export-geonodes` writes a `nodes` modifier back out as one) and any glTF as an editable `{"prim": "glb", "path": ..}`.
   Write only key poses and let `lampiao tween keys.jsonl --out frames.jsonl` fill the in-betweens (`--library walk.bvh` layers captured motion detail on bone in-betweens: the best-matching clip window, or with `--model mlp` a small neural network trained on the clips). `lampiao commands` lists every subcommand and MCP tool (JSON).
   USD (`.usda`/`.usdc`/`.usdz`) loads as a mesh prim or, with UsdSkel rigs and animations, as `kind: "glb"`; GLB characters take a bone `ragdoll`.
   For a Blender scene: pass `.blend` directly to `lampiao render file.blend` (cached via `py/lampiao_blender.py`) or run `blender -b -P py/lampiao_blender.py -- <script.py> --out <folder> -- <script args>`.
   Materials can have `preset` (32 calibrated PBR presets, or direct `"mat": "preset:brushed_steel"` — list with
   `lampiao presets`), inline `shader` shorthand (`"g=noise(pos*6); rough=0.1+g*0.5"`), full `nodes` + `out` JSON
   graphs in both engines (`raster` and `path`), or be exported standalone via `lampiao export-shader`. Objects support relational `place` (`{"on": "floor", "align": {"x": "center"}}`)
   and semantic edge `selector` (`top`, `bottom`, `sides`, `vertical`, `top_rim`, `bottom_rim`, `outer_rim`) in `bevel`/`crease`. See `docs/FORMATO.md`.
3. Run `lampiao render scene.json frames.jsonl --out <folder> [--profile previs|balanced|final|path_fast|path] [--video out.mp4|out.avi|out.y4m] [--strict] [--timings report.json]` and read stderr line by line:
   `{"ev":"load"}` → `{"ev":"frame"}`… → `{"ev":"done","ms_per_frame":..}`; `{"ev":"error","msg":..}` with non-zero exit code.
   `--strict` evaluates the 9-invariant mathematical & spatial render oracle (exposure, contrast, edge energy, NaNs, camera clearance, wall clipping, framing, hero occlusion via `depth`/`object` AOVs).
   `--timings report.json` writes per-stage medians/p95 (CPU: load, frame, encode, queue; GPU `TIMESTAMP_QUERY`: shadow, main, gi, scatter, fog, fx, bloom, tone, pt_trace/denoise, plus shadow layers reused/rendered); without it nothing is measured.
   In `load`, `ms` includes node graph compilation + GPU shader compile (notice scenes with many graph materials).
4. Need the scene as a model file (another tool, Blender, a 3D printer, QuickLook, MuJoCo/ROS/Godot)? `lampiao export scene.json frames.jsonl
   --frame N --out x.glb|x.obj|x.ply|x.stl|x.3mf|x.usda|x.usdz|x.xml|x.urdf|x.tscn|- [--quantize] [--validate] [--target blender|godot|unity|unreal|roblox]` writes it as evaluated at frame N and warns per material what the format loses (`lossy`); `--target` bakes the destination's unit/up axis into OBJ/STL/PLY and checks its triangle budget (`--quantize`
   enables full `KHR_mesh_quantization` i16/i8/u16 in `.glb`; `--validate` runs glTF 2.0 spec validation); use `lampiao condition` for weld/LODs/CoACD convex hulls/`--stabilize`/`--fair`/`--section`/self-intersections/wall thickness, `lampiao batch` for multi-core batch export,
   `lampiao draw` for 4-view dimensioned SVG blueprints, `lampiao trace` for PNG→Bezier 2D curves, `lampiao check --anim` for animation lint, and `lampiao check-level`
   for voxel leak/navmesh/A*/LOS checks.
5. Check results by images (`lampiao look --views iso,front,right,top [--lens pbr|clay|zebra|curvature]` or temporal `--frames 1,8,16 --strict`), not just by exit code. `look` also writes `.lampiao_presence.json` so `lampiao ui` displays Agent Presence Frusta (alongside `review.json` 3D pins and `.lampiao_selection.json`).
6. Floor plans: `lampiao plan plan.json --out build` (MCP `plan`; `--example` prints one; `lampiao spec --topic plan`) builds walls
   with doors/windows, rooms, slabs, pools and stairs from an id-keyed plan, with seamless textured finishes (concrete, wood,
   paint:<color>, tile, glass, water, brick, stone…), typical floors (`levels.X.repeat`) and ruins (`damage`, `broken`, rubble);
   writes scene.json + plan.svg with BIM props (qto/draw/.ifc) and, with `"target": "game"`, colliders and door hinges. `--patch` edits one element.
7. BIM/CAD: `.ifc`/`.ifczip`/`.step`/`.stp`/`.iges`/`.brep` go wherever a scene goes (converted and cached; native IFC reader, or
   IfcConvert / FreeCAD when installed; `lampiao import` keeps the scene), each object carrying `props` (`ifc_class`, `guid`, `storey`,
   `material`, `psets`). Then `lampiao qto` (quantities CSV/XLSX), `diff` (two versions by stable key), `clash` (hard/clearance,
   `review.json` pins, BCF), `check --rules rules.json|.ids` (failures + coverage), `draw --sheet` (A3 plan/section/elevations, hidden
   lines, quantity table), `export --out x.ifc` (IFC4), and `edit-scene --dry-run` → `--confirm <token>` for rehearsed writes.
8. Compare two images numerically (`lampiao compare a.png b.png [--diff out.png]`: PSNR dB, max channel diff, differing pixels; `--diff` marks the differing pixels in red over a dimmed copy of `a`) instead of eyeballing, e.g. render vs reference.
   Against concept art or a matte, `--silhouette` compares outlines (IoU, width per height band, aspect, plain hints such as "band 2 of 10: the model is 8% of the height too wide"; `--registered` or a scene with `--m-per-px`/`--ground-row` measures in place, in metres). To put a model into a photo, `lampiao camera-match points.json` finds the camera (pos/target/lens) from 4+ marked points.
   Two meshes or scenes (`lampiao compare a.glb ref.glb [--absolute] [--align]`) give `chamfer`, `fscore` at `--tau` 0.02, `hausdorff`, voxel `iou`, `normal_consistency`, `edge_bend` and `success` (CAS-Bench metrics, both normalized to a unit longest side; `--align` first fits a turned or rescaled copy by ICP): check an export round trip, a `condition` LOD, an IFC conversion or a GeoFunc program against a reference. `check` also takes `--target game|unity|mobile|print` (budgets: triangles per object, texture max side, suggested LOD levels — planning defaults, each row states its source).

As an MCP server: `lampiao mcp [--read-only] [--compact]` (stdio) exposes `spec` (with `topic`), `probe`, `doctor`, `presets`, `inspect`, `check`
(with `--anim`, pairwise contact graph, coplanar same-facing faces that z-fight, Euler genus, exact Blow & Binstock inertia, and stability), `measure`, `look` (returns a
labeled multi-angle or temporal JPEG contact sheet inline (`frames_list`, or `sheet` N spread over the take) + diagnostic `lens` + render oracle), `stage`, `render` (`--profile`, `--video`, `--strict`),
`export` (`.glb`/`.3mf`/`.usdz`/`.obj`/`.ply`/`.stl`/`.xml`/`.urdf`/`.tscn` + `--quantize` + `--validate`), `bake` (`albedo|normal|ao|rough|emit|orm`),
`bake_sim`, `condition`, `draw`, `trace`, `check_level`, `commands` (command index), `tween` (in-betweens), `shot` (camera moves: dolly/orbit/handheld/dolly_zoom → cam track), `sfx` (synthesized whoosh/impact/riser/… WAV; audio tracks take `sfx` too), `lipsync` (voice WAV + English/Portuguese transcript → `jaw_open`/viseme/blink morph tracks in frames.jsonl, `perform` for head/brow motion, warns about missing shape keys; `lines` for dialogue; `markers` for one marker per word), `beats` (soundtrack onsets, tempo and beat grid → markers), `compare` (two images → PSNR/max diff/differing pixels, optional diff image; `silhouette` outline match; meshes with `align`), `camera_match` (photo camera from marked points), `export_geonodes` (nodes modifier → Geometry Script program),
`edit` (`otio` for an OpenTimelineIO timeline), fused `edit_scene` (with `auto_tx`, `expected_sync` staleness guard, inline `check`/`look_out`/`export_out` + `sync` hash), `tx` (O(1) in-memory transactional snapshots:
`save|rollback|diff|list`), `job` (async queue: `submit|status|wait|collect|cancel|list`; `wait` accepts one `job_id` or 1–128 unique `job_ids`, optional `any`, and `timeout_ms` 0–60000, default 30000; at most 16 outstanding waits; timeout does not cancel jobs; cancellation is logical, not subprocess termination), `plan` (floor plan → model), `import` (IFC/STEP/IGES/BREP → scene), `qto` (quantity take-off), `diff` (two scene versions),
`clash` (clash detection), `note` (review note or markup into `review.json`), and the voxel/Blockbench tools (`voxel_init`, `voxel_info`,
`voxel_equip`, `voxel_add_cube`, `voxel_add_accessory`, `voxel_paint`, `voxel_export`, `voxel_import_bbmodel`); `--read-only` lists only
the tools that cannot write; `--compact` exposes a 6-tool schema (< 900 tokens). Use
`lampiao worker` for warm-GPU persistent JSON-lines execution. Plus MCP prompts (`product_render`, `game_asset`, `print_ready`,
`review_scene`, `voxel_character`) and resources (`lampiao://spec`, `lampiao://probe`); use absolute paths.
MCP safety and trails: every `tools/call` is journaled (`src/journal.rs`) — a `start` line written to disk *before* the call runs
and an `end` line after, so a crash still names the call that was running; args are summarized, never copied (secret-looking
keys become `<redacted>`). The file is `LAMPIAO_JOURNAL` (or `0` to disable), else `~/Library/Logs/lampiao/journal.jsonl`
(macOS) / `$XDG_STATE_HOME/lampiao/journal.jsonl`; it rotates past 16 MB to `journal.1.jsonl`. Writes are confined to the
current directory by default: an `out`/`diff`/`video`/… outside it is refused; `LAMPIAO_ALLOW_WRITES` takes a `PATH`-style
list of extra roots, or `any` to disable the confinement.

Animation: besides per-frame values in frames.jsonl, `scene.json` can carry `"anim"` keyframe curves (bezier, easings,
extrapolation) on objects, bones, shape keys, materials (including node-graph inputs:
`materials.<m>.nodes.<node>.<input>`), camera and world — fewer frame lines to write.
Direct motion on moments: `"markers"` / `"markers_from"` (from `lampiao beats music.wav` or `lipsync --markers`) and key
frames like `"@hit+3"`; `"spring"` and `"steps"` interpolation, curve `hold: 2` (on twos), `targets` + `stagger` on a
`*` path; object `squash`, text `split` (per-letter entrances), compositor `impact` / `speed_lines`. `check --anim`
adds `style` notes (`LINEAR_MOTION`, `ABRUPT_STOP`, `DEAD_HOLD`, `SYNCED_START`, …); `look --sheet 24` shows the
whole take; `lampiao note` (or C in `ui`) pins a note to a frame and object; `edit --otio` exports the cut.

Everything is written in English (code, comments, messages, docs, names, PR titles). CI's `english` job fails a PR
that adds Portuguese lines: run `python3 tools/check_english.py` (added lines vs `origin/main`) before pushing; a
line that must keep Portuguese (a compatibility alias, test data) carries `pt-ok`.

Before merging anything that changes rendering: `cargo test --release --test golden -- --ignored` (golden images). CI additionally builds the base and head revisions and compares every unchanged fixture byte-for-byte on the same software driver (lavapipe): `python3 tools/ci_visual.py --base-root <worktree> --head-root . --base-bin <old> --head-bin <new> --artifacts <dir>` (it refuses to compare fixtures whose tracked inputs differ, never regenerates a baseline from the code under test, and reports a fixture that fails in both binaries as driver-unsupported rather than as a pass, and one that fails only in the base as `fixed`; raster and path fixtures both render on lavapipe). When the head changes a `Cargo.toml`, the base builds with the head lock reduced to its own graph, and the job fails if that reduction adds or changes any package.

Tips:
- Quick test: `--qa` on bridge (3 frames per chapter) or `--only A-B` / `--every N` on render.
- Faster: `post.fog_steps` 24–32, `post.shadow_layers` 8–16, `ss` 1.
- Real bounced light (interiors, glass, reflections of what's outside the frame): `post.engine: "path"` with
  `samples` 32–64 (denoiser on). Much slower than raster; test with `--only` before batch and read the
  `{"ev":"warn"}` on load.
- Check without looking at pixels: `post.aov: ["object", "depth"]` writes `fNNNN.object.png` (object id + 1 per pixel,
  16-bit) and `fNNNN.depth.png` (cm); id table in `aov_ids.json`. Works in both engines.
- Objects that don't change in any frame are merged by material (cheap draw); any position/energy/emission change
  in a frame makes the object dynamic.
- Shadow layers whose light matrix and draw list are byte-identical to the previous frame are reused (big win for
  point lights and long takes); `LAMPIAO_SHADOW_CACHE=0` forces a full re-render per frame for A/B checks. Pixels are
  identical either way — if they aren't, that is a bug worth a golden fixture.
- Need light values (compositing, exposure checks, comparing with Cycles)? `"format": "exr"` writes scene-linear EXR
  with the `post.aov` passes as layers in the same file.
- Panoramic cameras: `camera.projection: "equirect"` (360°×180°) or `"fisheye"` (equidistant; `fov` in degrees, 180
  default) — `path` engine only (the raster warns once and renders perspective; no DoF/motion blur in panoramic, as
  in EEVEE's). One equirect frame is a full 360° review. Also from Blender 5.3: `prim: "quadsphere"` (all-quad
  sphere), `curve_to_mesh` `miter_scale` (constant tube width at bends), material `aniso` also on glass/transmission
  (`path`), and `kind: "splat"` accepts `.spz` (v1–4; band-1 SH decoded, not yet rendered).
- Relative paths in `scene.json` are relative to its folder.
- Never write outputs inside production folders another process is using; use your own `--out`.
