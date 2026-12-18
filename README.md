# lampião

[![M8ven Score](https://m8ven.ai/badge/mcp/cassiomc1-lampiao-73fq3s?v=f2d3cbceec4684d5d73b293690c046fc)](https://m8ven.ai/mcp/cassiomc1-lampiao-73fq3s?s=readme)

**Pure-Rust 3D modeling, simulation & rendering engine (`wgpu`: Metal on macOS, Vulkan on Linux/Windows)** — headless-first for **agents** and batch pipelines, with an optional minimalist dark-theme **3D studio GUI** (`--features gui`).

Every scene is a deterministic JSON file (`scene.json` + `frames.jsonl`): the same input produces the same image, and edits made by agents on disk hot-reload live in the GUI (and vice versa).

![Lampião: pure-Rust 3D modeling, simulation & rendering engine](docs/hero.gif)

## Quick Start

```bash
# Build, check the GPU and render a first frame from the repository root
cargo build --release --locked
./target/release/lampiao doctor
./target/release/lampiao init my_shot --preset product
./target/release/lampiao render my_shot/scene.json my_shot/frames.jsonl --out my_shot/frames --profile previs
```

Open `my_shot/frames/f0001.jpg` to see the result. Edit `my_shot/scene.json` and rerun the last command to try a different material or light.

### Command examples

The following commands are independent examples. Replace the input and output paths with your own.

```bash
./target/release/lampiao skills install
./target/release/lampiao render scene.json frames.jsonl --out frames --profile final --video out.mp4 --strict
./target/release/lampiao render scene.json frames.jsonl --out frames --timings timings.json
./target/release/lampiao look scene.json --out sheet.jpg --lens zebra --strict
./target/release/lampiao compare frames/f0001.jpg ref/f0001.jpg --diff diff.png
./target/release/lampiao check scene.json --target game --max-tris 100000
./target/release/lampiao watch scene.json --out preview.jpg --profile previs
# 360° review in one frame (path engine; fisheye also available)
./target/release/lampiao render scene.json frames.jsonl --out pano --profile path_fast  # set cam.projection to "equirect" in frames.jsonl
./target/release/lampiao edit edit.json --out edit_out
./target/release/lampiao shot shots.json --out frames.jsonl   # dolly, orbit, handheld, dolly_zoom → camera track
./target/release/lampiao sfx whoosh --out whoosh.wav       # synthesized SFX (also as audio tracks: {"sfx": "impact"})
./target/release/lampiao lipsync voice.wav --object face --scene scene.json --text "Hello there." --blink --out frames.jsonl  # mouth shape keys from speech (en/pt)
./target/release/lampiao beats music.wav --out beats.json  # onsets, tempo and beat grid as markers: keys land on "@b4", "@o12"
./target/release/lampiao look scene.json frames.jsonl --views camera --sheet 24 --out take.jpg  # the whole take on one page
./target/release/lampiao edit-scene scene.json --patch patch.json --out scene_v2.json
./target/release/lampiao voxel init hero.voxel.json --name hero
./target/release/lampiao voxel equip hero.voxel.json --slot hair --item spiky_hair
./target/release/lampiao voxel export hero.voxel.json --out studio_out --studio
./target/release/lampiao export scene.json frames.jsonl --frame 24 --out scene.glb --quantize --validate
./target/release/lampiao export scene.json frames.jsonl --frame 24 --out scene.3mf
./target/release/lampiao export scene.json frames.jsonl --frame 24 --out scene.usdz
./target/release/lampiao export scene.json --out robot.xml   # MuJoCo MJCF (also .urdf, .tscn)
./target/release/lampiao export-shader scene.json --material hero --out hero.html
./target/release/lampiao condition scene.json --stabilize --fair 2 --hulls 8 --lods 0.5,0.25 --out conditioned.glb --quantize
./target/release/lampiao batch --out-dir ./ready --out-fmt glb --quantize scenes/*.json
./target/release/lampiao check scene.json frames.jsonl --anim
./target/release/lampiao draw scene.json --out blueprint.svg
./target/release/lampiao trace logo.png --out curve.json
./target/release/lampiao check-level scene.json --reach spawn_a:spawn_b
./target/release/lampiao presets
./target/release/lampiao bake scene.json --object Cube --pass orm --size 1024 --out orm.png
./target/release/lampiao bake-sim scene.json frames.jsonl --out sim_cache
./target/release/lampiao spec --topic core
./target/release/lampiao probe
./target/release/lampiao commands --text   # every subcommand and MCP tool
./target/release/lampiao version           # version, commit and bridge contract (JSON)
./target/release/lampiao assemble plan.json final.mp4   # macOS: final assembly (scale, subtitles, mix, -14 LUFS, H.264 + AAC) without ffmpeg

# Optional minimalist dark-theme 3D GUI (mouse + keyboard modeling)
cargo run --release --features gui -- ui
cargo run --release --features gui -- ui tests/golden/basic/scene.json
```

`lampiao init <dir> --preset product|arch|anim` creates `scene.json` and `frames.jsonl` without overwriting either existing path (including symlinks). Choose another directory if either already exists; unrelated files are left untouched. Invalid preset names fail before creating the directory.

`lampiao watch scene.json --out preview.jpg --once` renders once and exits nonzero on load or render errors, including strict-oracle failures with `--strict`. Without `--once`, errors emit a `watch_error` JSON event and the watcher continues waiting for scene/frame file changes.

- **3D Studio GUI Guide:** [`docs/GUI.md`](docs/GUI.md) — Blender-style shortcuts (`G`/`R`/`S`, `Tab` mesh editing, pixel-exact picking with amber outline, 3D navigation cube, visual Shader & Geometry Node editor, Timeline, Sequencer, Undo/Redo, and explicit `Light`/`Balanced`/`Final` preview profiles).

## Minimalist Dark-Theme 3D GUI (`--features gui`)

An optional pure-Rust 3D studio (`winit` + `egui` + `egui-wgpu` on `wgpu 23`) with native Retina/HiDPI support, interactive modeling via mouse & keyboard, pixel-accurate GPU picking with amber selection outlines, 3D navigation cube, floating toolbars, visual node editor, and live hot-reload of `scene.json`:

![Lampião 3D Studio GUI](docs/gui.png)

## Example

`scene.json` (full scene; relative paths resolve against its folder):

```json
{
  "width": 960, "height": 540, "ss": 2,
  "post": {"gi": 0.4, "bounce": 0.02},
  "world": {"color": [0.02, 0.03, 0.05]},
  "materials": {
    "floor": {"base": [0.82, 0.82, 0.82], "rough": 0.6},
    "wall": {"base": [0.12, 0.65, 0.2], "rough": 0.6},
    "skin": {"base": [1.0, 0.74, 0.62], "rough": 0.45, "sss": 0.6, "sss_radius": 0.012}
  },
  "objects": [
    {"name": "floor", "kind": "mesh", "mesh": {"prim": "plane", "size": [16, 16]}, "mat": "floor"},
    {"name": "wall", "kind": "mesh", "mesh": {"prim": "box", "size": [10, 0.2, 4]}, "loc": [0, 3.5, 2], "mat": "wall"},
    {"name": "sun", "kind": "light", "type": "SUN", "energy": 4, "size": 0.08, "rot": [0.9, 0.2, 0.5]},
    {"name": "sphere", "kind": "mesh", "mesh": {"prim": "sphere", "r": 0.5}, "loc": [0, 0, 0.5], "mat": "skin"},
    {"name": "trunk", "kind": "mesh", "mesh": {"prim": "cyl", "r": 0.07, "h": 1.8}, "loc": [0, 0, 0.9], "hide": true},
    {"name": "trees", "kind": "instance", "of": 4, "grid": [4, 3, 1], "spacing": [1.2, 1.2, 0],
     "jitter": 0.3, "spin": 3.14, "seed": 7, "loc": [-3.4, 1.8, 0]}
  ]
}
```

`frames.jsonl` (only what changes, one line per frame):

```jsonl
{"f": 1, "cam": {"pos": [-5, -6, 2.5], "target": [0, 0, 0.9], "lens": 42}}
{"f": 2, "cam": {"pos": [0, -7, 2.5], "target": [0, 0, 0.9], "lens": 42}, "env": {"dawn": 0.3}}
```

## Capabilities

| domain | what's included |
|---|---|
| **Geometry & I/O** | Primitives (`box`, `plane`, `cyl`, `sphere`, procedural SDF fractured `rock`, `raw`), **3DGS Gaussian Splats** (`kind: "splat"`, `.ply` + painterly `brush` mode), **GLB/glTF** (textures, normal/MR maps, LBS & **CoR** skinning, shape keys), **OBJ+MTL**, **PLY**, **STL**, **USD** (USDA, USDC, USDZ), **FBX** (ASCII), 3D TTF text, Bezier curves (`kind: "curve"` + pure-Rust PNG→Bezier `lampiao trace`), grass, rain, tapered hair ribbons (`kind: "hair"`), GPU instances (`kind: "instance"`), relational placement (`place.on`/`align`), and export to `.glb` (`--quantize` `KHR_mesh_quantization`), `.3mf`, `.usdz` (64-byte aligned), `.usda`, `.obj` (+`.mtl`), `.ply`, `.stl`, and dimensioned 4-view SVG blueprints (`lampiao draw`) |
| **Modifiers (24)** | `subdivision` (Catmull-Clark with creases & limit surface), `bevel` (superellipse, multi-segment, clamp overlap, semantic `selector`), `mirror`, `array`, `solidify`, `weld`, `triangulate`, `smooth_by_angle`, `displace` (GPU node-graph height + `adaptive_levels`), `crease` (semantic `selector`), `decimate` (QEM), `boolean` (f64 BSP CSG), `remesh` (Surface Nets SDF), `screw`, `shrinkwrap`, `lattice` (FFD), `curve`, `skin`, `uv_unwrap`, `nodes` (Geometry Nodes incl. `rock`), `cloth`, `soft_body`, `smoke`, `liquid` |
| **Geometry Nodes** | Procedural CPU DAG (`Modifier::Nodes`): primitives (incl. `rock`), 3D fbm `set_position`, `extrude`, `inset`, `delete`, `subdivide`, `boolean`, `volume_remesh`, `distribute_points_on_faces`, `instance_on_points`, `curve_*` + `curve_to_mesh`, `repeat`, named attributes |
| **Materials & Shader Nodes** | Full Principled BSDF (GGX, IOR, clearcoat, sheen, anisotropy, thin film, transmission, SSS, emission, toon, unlit), **32 calibrated PBR presets** (`preset:<name>` / `lampiao presets`), inline `shader` shorthand (`"g=noise(pos*6); rough=0.1+g*0.5"`), and JSON node graph (`nodes` + `out` with 35+ nodes) in both engines |
| **Agent Verification & Conditioning** | Mathematical render oracle (`--strict`), pairwise contact graph (`INTERSECTING`/`CONTACT`/`NEAR_GAP`), coplanar faces that z-fight, Euler genus, exact Blow & Binstock polyhedral inertia, `Make-It-Stand` stability, `lampiao condition` (weld + auto-LODs + CoACD convex hulls), `lampiao check-level` (voxel leak flood-fill, navmesh + A\*, LOS), temporal `look --frames`, `lampiao worker`, and `lampiao mcp --compact` with `tx` O(1) transactional snapshots |
| **Lights & Sky** | Point, spot, sun and area (`square`/`rect`/`disk`/`ellipse`, `spread`, `visible`) lights, emissive mesh NEE + MIS in `path`, Nishita physical sky (`world.sky`), HDRI with 2D CDF MIS, dawn mix, camera-only background, volumetric fog boxes (ray-march in raster, delta/ratio tracking with NEE in path) |
| **Path Tracing & AOVs** | `post.engine: "path"`: parallel BVH, real bounces, glass refraction, caustics (`post.caustics`), configurable à-trous denoiser (`denoise_passes`), adaptive sampling (`noise_threshold`), `time_limit`, `vis.holdout`, `vis.shadow_catcher`, `light_group` light linking, `LAMPIAO_ADAPTER` selection, and 15 AOV passes (`depth`, `normal`, `albedo`, `object`, `material`, `diffuse`, `glossy`, `shadow`, `ao`, `emit`, `env`, `mist`, `vector`, `crypto_object`, `crypto_material`) |
| **Animation & Rigging** | `anim` Bezier F-Curves (Blender handles, easings, extrapolation, `cycles`/`noise`), 16 `constraints` with topological sort & cycle detection, `drivers` (safe math expressions on objects/bones/morphs/materials), 2-bone & FABRIK **IK**, **Actions/NLA** strips, skeleton **retarget** (Mixamo/VRM/Rigify), and per-frame GLB bone poses & shape keys |
| **Physics & Simulations** | Rigid bodies (`active`/`passive`/`kinematic` via `rapier3d`) + `joints` (`fixed`/`revolute`/`spherical`/`prismatic`), GPU-instanced deterministic `particles` + `.lptc` cache (`bake-sim`), XPBD `cloth` & `soft_body`, 3D Eulerian `smoke`/fire, and SPH + Surface Nets `liquid` |
| **Compositor, Video & Audio** | Float RGBA `compositor` (`exposure`, `color_balance`, `hue_sat`, `blur`, `glare`, `vignette`, `lens_distortion`, `sharpen`, `mix_color`, `film_grain`, `halation`), pure-Rust `.avi` (MJPEG) & `.y4m` video (`--video`), non-linear sequencer (`lampiao edit`) with fades/wipes/burned-in `.srt` subtitles, and 48 kHz stereo WAV `audio` mixdown |
| **Voxel / Blockbench Studio** | Modular Minecraft-style character builder (`lampiao voxel` + 8 MCP tools): cuboids with Box-UV & Per-Face UV, pixel-art atlas painter, swappable accessory slots (`hair`, `outfit`, `backpack`, `accessory`), `nearest`-neighbor GPU/glTF sampling, `.bbmodel` (Blockbench 4.x) import/export, modular `.glb`, and `--studio` turnaround scenes |
| **UV Baking & CLI Patching** | `lampiao bake` (UV-space `albedo`/`normal`/`ao`/`rough`/`emit` with 4 px dilation) and `lampiao edit-scene` (RFC 7396 JSON Merge Patch with schema validation) |
| **Optional Dark-Theme GUI** | `lampiao ui [scene.json]` (`--features gui`): pure-Rust `winit` + `egui` + `egui-wgpu` minimalist dark studio with orbital viewport, gizmos, `G`/`R`/`S` modal transforms, `Tab` mesh edit mode, Outliner, 5-tab Inspector, visual Shader/Geometry Node editor, Timeline, Sequencer, and hot-reload |

## MCP Server

`lampiao mcp` speaks MCP (JSON-RPC 2.0 over stdio) exposing `spec`, `probe`, `render` (including `--video`), `export`, `bake`, `bake_sim`, `edit`, `edit_scene`, and modular voxel/Blockbench tools (`voxel_init`, `voxel_info`, `voxel_equip`, `voxel_add_cube`, `voxel_add_accessory`, `voxel_paint`, `voxel_export`, `voxel_import_bbmodel`). Prefer absolute paths.

```bash
claude mcp add lampiao -- /path/to/lampiao/target/release/lampiao mcp
```

### Background jobs without polling

The full MCP tool list includes `job` with `submit`, `status`, `wait`, `collect`, `cancel`, and `list` actions. Submit expensive exports, renders, conditioning, or simulations, then wait for one job or a group instead of repeatedly requesting status. This workflow is inspired by [FormFrame](https://github.com/sungkue/FormFrame); the implementation uses Rust's standard library and adds no dependencies.

Example `tools/call` parameters (replace the paths and use IDs returned by `submit`):

```json
{"name":"job","arguments":{"action":"submit","tool":"export","args":{"scene":"/absolute/scene.json","out":"/absolute/asset.glb"}}}
{"name":"job","arguments":{"action":"wait","job_id":"j1","timeout_ms":30000}}
{"name":"job","arguments":{"action":"wait","job_ids":["j1","j2"],"any":true,"timeout_ms":30000}}
{"name":"job","arguments":{"action":"collect","job_id":"j1"}}
```

- Use exactly one of `job_id` or `job_ids` (1–128 distinct, nonempty IDs). Unknown or already-collected IDs fail validation.
- The default waits for **all** targets; `any: true` returns when at least one is terminal. `done`, `error`, and `canceled` are terminal—not necessarily successful.
- `timeout_ms` is an integer from 0 to 60,000, defaulting to 30,000. Zero returns immediately. A timeout never cancels the jobs.
- The `job_wait` JSON payload contains ordered `jobs` status snapshots, `completed_ids`, `all_done`, and `timed_out`. Inspect each job's `ok`; timeout or job failure does not itself make the wait call a tool error. Use `collect` for output and to remove a terminal job from the registry.
- Up to 16 waits can be outstanding on one connection. Waits release the registry lock and do not block subsequent ping/status/cancel requests. Responses can arrive out of order; match JSON-RPC IDs. Accepted waits retain their snapshots even if another request collects a target.
- Keep stdin open and drain stdout while waiting. Input EOF interrupts unfinished waits with a tool error, without canceling jobs; ready/zero-timeout waits still return snapshots. Timeouts bound condition-variable waiting, not blocked transport writes.
- Jobs are process-local and disappear when the server exits. `cancel` remains **logical cancellation**: it marks a running job canceled and discards its eventual result, but does not terminate its subprocess or undo files it writes. Completed success/failure results cannot be changed by cancellation.
- `job` is not advertised in the six-tool `--compact` schema and remains blocked by `--read-only`. The CLI/SDK worker interface is separate from this MCP queue.

## Blender Migration Bridge & Coverage (optional)

If you already have a Blender Python scene script, the bridge evaluates it in headless Blender (`blender -b`) and exports `scene.json` + `frames.jsonl` (using [`py/lampiao_translate.py`](py/lampiao_translate.py)):

```bash
blender -b -P py/lampiao_blender.py -- <script.py> --out <folder> [--no-lugar] -- <script args>
python3 py/lampiao_coverage.py <folder_or_script>
```

## Speed (measured on Apple M2 integrated GPU)

| scene | lampião |
|---|---|
| exterior 1280×720, fog + headlights + rain (raster) | **0.15 s/frame** |
| exterior 720×1280, same scene (raster) | **0.21 s/frame** |
| path tracer 640×480, 32 spp + denoiser | **~2 s/frame** |
| raster 640×360, 39 shadow layers (sun + 5 point lights), 140 boxes, 8 frames, unchanged layers cached | **38.6 → 26.9 ms/frame** (animated), **38.4 → 22.7 ms/frame** (static camera) |

Shadow layers are cached per layer only when the shadow inputs are byte-identical (instance/material buffers, light matrix, draw list), so cached and uncached runs produce the same pixels; `LAMPIAO_SHADOW_CACHE=0` disables the cache for A/B runs. Where the frame time goes, per stage:

```bash
./target/release/lampiao render scene.json frames.jsonl --out frames --timings timings.json
```

`timings.json` reports CPU stages (load, frame evaluate + readback, encode/write, output queue wait) as `count`/`median_ms`/`p95_ms`/`mean_ms` plus GPU pass spans from `TIMESTAMP_QUERY` (`shadow`, `main`, `gi`, `scatter`, `fog`, `motion_blur`, `fx`, `bloom_down`, `bloom_up`, `tone`; `pt_trace`, `pt_aov`, `pt_denoise`/`pt_resolve` in the path engine), the shadow layers `reused`/`rendered`, and `dropped_passes`/`dropped_by_label` (a stage is reported as dropped, never averaged as zero, when the query pool is full or the driver returned a non-monotonic pair). Without `--timings` nothing is timed and the render path is unchanged; adapters without timestamp support report `"available": false`.

## Panoramic cameras in the SDKs

The [Python](sdk/python/lampiao.py) and [TypeScript](sdk/ts/lampiao.ts) builders store the projection on
the frame camera. Use the path engine to render these frames. The second frame uses a 120° fisheye lens.

```python
scene.add_frame(1, [0, 0, 1], [0, 1, 1], projection="equirect")
scene.add_frame(2, [0, 0, 1], [0, 1, 1], projection="fisheye", fov=120)
```

```ts
scene.frame(1, [0, 0, 1], [0, 1, 1], 50, { projection: "equirect" });
scene.frame(2, [0, 0, 1], [0, 1, 1], 50, { projection: "fisheye", fov: 120 });
```

## Comparing results and matching references

| Goal | Command | What to check |
| --- | --- | --- |
| Compare pixels | `lampiao compare a.png b.png --diff diff.png` | The images must have the same dimensions. Changed pixels appear in red. Identical images have zero differing pixels and a null PSNR. |
| Compare shapes | `lampiao compare candidate.glb reference.glb --align` | Each mesh is normalized to a unit longest side. Optional ICP alignment fits rotation, translation and uniform scale. The report includes the transform in input units. |
| Check an export or LOD | `lampiao compare source.obj export.glb --absolute` | Distances use the original units. Add `--align` for a rigid fit that preserves scale. |
| Compare outlines | `lampiao compare ref.png render.png --silhouette --mask-b f0001.object.png` | By default the boxes are aligned. Use `--registered` for same-size images to measure shifts in pixels, and add `--m-per-px` for metres. Use `--objects` to select named objects from an ID pass. |
| Match a photo | `lampiao camera-match points.json --image photo.jpg --out cam.jsonl` | Mark at least four distinct, non-collinear points. Inspect reprojection errors in pixels before using the camera. See the [input example](docs/FORMATO.md#matching-a-photo). |

Mesh reports include Chamfer and Hausdorff distances, precision, recall and F-score at `--tau` (default 0.02),
voxel IoU at `--res` (default 64), normal consistency and edge bend. The CAS-Bench `success` flag requires a
normalized Chamfer distance below 0.02. Use `--seed` to reproduce surface sampling. The MCP tool `compare` accepts
the same seed.

`lampiao export-geonodes scene.json --object NAME --out tree.py` writes a `nodes` modifier as a
[Geometry Script](https://github.com/carson-katri/geometry-script) program. Load trusted scripts through Blender
with `{"prim": "geometry_script", "path": "tree.py"}`.

`lampiao check --target game|unity|mobile|print` checks triangle, texture and LOD budgets by object.
`--profile print` also reports overhang area excluding the build plate, the steepest face and a suggested
axis-aligned print direction to reduce supports.

## Analysis Modules

Lampião includes pure-Rust implementations of advanced analysis algorithms:

- **Astronomical calculations** (`src/astro.rs`): VSOP87 planetary theory and ELP lunar theory for realistic sun/moon/planet positioning. Computes Julian Day, Greenwich Mean Sidereal Time, ecliptic-to-equatorial conversions, and topocentric azimuth/elevation for any observer location.

- **Color science** (`src/color.rs`): CIE 1931 2-degree standard observer color matching functions, spectral wavelength to XYZ/RGB conversions, color temperature (Kelvin) to RGB via Planckian locus approximation, and sRGB gamma encoding/decoding.

- **Mesh analysis** (`src/mesh_analysis.rs`): Dihedral angle calculation, automatic crease detection using histogram valley analysis, mesh orientation (winding order) detection via divergence theorem, multi-scale cavity/concavity detection for ambient occlusion approximation, and spatial hashing for nearest neighbor queries.

## MCP logging and output paths

The MCP server journals every `tools/call`: a `start` line hits disk *before* the call runs and an `end` line follows it, so a crash still names the call that was running (`src/journal.rs`; `LAMPIAO_JOURNAL` picks the file, `0` disables; `~/Library/Logs/lampiao/journal.jsonl` / `$XDG_STATE_HOME/lampiao/journal.jsonl` by default; rotates past 16 MB). Arguments are summarized, never copied, and secret-looking keys are `<redacted>`. MCP writes (`out`, `diff`, `video`, …) are confined to the server's current directory; `LAMPIAO_ALLOW_WRITES` accepts a `PATH`-style list of extra roots or `any`.

## Current Limits

- FBX import requires ASCII. Convert binary FBX to ASCII FBX, glTF or OBJ first. USD import supports `.usda`, `.usdc` and `.usdz`.
- Subsurface scattering in `path` uses diffuse transmission rather than random-walk SSS.
- In `raster`, `post.gi` is single-bounce screen-space GI and `vis.holdout` / `vis.shadow_catcher` / `light_group` apply to `path` only (see the engine parity table in [`docs/FORMATO.md`](docs/FORMATO.md)).
- GPU golden references are recorded on Apple M2; on other GPUs pass `LAMPIAO_GOLDEN_PSNR=40`.

## Tests

```bash
# Headless unit tests
cargo test --release

# Unit tests including GUI modules
cargo test --release --features gui

# GPU reference images, panoramic camera checks and polygon mesh round trip
cargo test --release --test golden --test panorama -- --ignored
LAMPIAO_MESH_ROUNDTRIP=1 cargo test --release --test golden -- --ignored
```

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the unit suites on Linux and macOS (headless and `gui`), an `english` job ([`tools/check_english.py`](tools/check_english.py): lines added by a PR, and its title, must not be Portuguese; a line that must keep Portuguese for compatibility carries `pt-ok`), then a `visual` job that builds the base and head revisions side by side and compares them **on the same software driver** (lavapipe/Vulkan, forced by `VK_ICD_FILENAMES`, which the job resolves from the installed Mesa instead of hardcoding the filename, and on the same dependency graph: the head `Cargo.lock` is reused for the base build whenever no manifest differs between the revisions): [`tools/ci_visual.py`](tools/ci_visual.py) renders every fixture whose tracked inputs (`scene.json`, `frames.jsonl`, meshes, textures) are byte-identical between the two revisions and fails on any output difference, then re-renders a static multi-frame raster fixture with the shadow cache off and on and requires identical pixels. Fixtures added, removed, or edited between base and head are excluded and reported (a fixture only renamed is paired with its base by content and still compared), the driver string of both binaries must match, and a fixture that fails in **both** binaries is reported as unsupported by that driver instead of passing or being called a regression (raster and `path` fixtures both render on lavapipe). `visual-artifacts/` (report, logs, outputs) is uploaded even when the job fails — a baseline is never regenerated from the code under test.
