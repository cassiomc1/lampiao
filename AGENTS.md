# For agents

Lampião is headless-first by default: everything is input file → command → output files + JSON on stderr (an optional
minimalist dark-theme 3D GUI is available via `--features gui` with `lampiao ui [scene.json]` and hot-reloads changes on disk).

1. `lampiao spec` prints the full format (`docs/FORMATO.md`), including the material node table.
2. Build `scene.json` (full scene) and `frames.jsonl` (one line per frame, only what changes; changes persist).
   For a Blender scene script: `blender -b -P py/lampiao_blender.py -- <script.py> --out <folder> -- <script args>`
   (point the script's own outputs to a scratch folder: it receives provisional 1×1 JPEGs).
   Materials can have `preset` (32 calibrated PBR presets, or direct `"mat": "preset:brushed_steel"` — list with
   `lampiao presets`), inline `shader` shorthand (`"g=noise(pos*6); rough=0.1+g*0.5"`), or full `nodes` + `out` JSON
   graphs in both engines (`raster` and `path`). Objects support relational `place` (`{"on": "floor", "align": {"x": "center"}}`)
   and semantic edge `selector` (`top`, `bottom`, `sides`, `vertical`, `top_rim`, `bottom_rim`, `outer_rim`) in `bevel`/`crease`. See `docs/FORMATO.md`.
3. Run `lampiao render scene.json frames.jsonl --out <folder> [--strict]` and read stderr line by line:
   `{"ev":"load"}` → `{"ev":"frame"}`… → `{"ev":"done","ms_per_frame":..}`; `{"ev":"error","msg":..}` with non-zero exit code.
   `--strict` evaluates mathematical render oracle invariants (exposure, contrast, edge energy, NaNs).
   In `load`, `ms` includes node graph compilation + GPU shader compile (notice scenes with many graph materials).
4. Need the scene as a model file (another tool, Blender, a 3D printer, QuickLook)? `lampiao export scene.json frames.jsonl
   --frame N --out x.glb|x.obj|x.ply|x.stl|x.3mf|x.usda|x.usdz [--quantize]` writes it as evaluated at frame N (`--quantize`
   enables `KHR_mesh_quantization` in `.glb`); use `lampiao condition` for weld/LODs/CoACD convex hulls/inertia/stability,
   `lampiao draw` for 4-view dimensioned SVG blueprints, `lampiao trace` for PNG→Bezier 2D curves, and `lampiao check-level`
   for voxel leak/navmesh/A*/LOS checks.
5. Check results by images (`lampiao look --views iso,front,right,top` or temporal `--frames 1,8,16 --strict`), not just by exit code.

As an MCP server: `lampiao mcp [--read-only] [--compact]` (stdio) exposes `spec`, `probe`, `presets`, `inspect`, `check`
(with pairwise contact graph, Euler genus, exact Blow & Binstock inertia, and stability), `measure`, `look` (returns a
labeled multi-angle or temporal JPEG contact sheet inline + render oracle), `stage`, `render` (`--video`, `--strict`),
`snapshot`, `export` (`.glb`/`.3mf`/`.usdz`/`.obj`/`.ply`/`.stl` + `--quantize`), `bake` (`albedo|normal|ao|rough|emit|orm`),
`bake_sim`, `condition`, `draw`, `trace`, `check_level`, `edit`, `edit_scene`, `tx` (O(1) in-memory transactional snapshots:
`save|rollback|diff|list`), and modular voxel/Blockbench tools; `--compact` exposes a 6-tool schema (< 900 tokens). Use
`lampiao worker` for persistent JSON-lines execution. Plus MCP prompts (`product_render`, `game_asset`, `print_ready`,
`review_scene`, `voxel_character`) and resources (`lampiao://spec`, `lampiao://probe`); use absolute paths.

Animation: besides per-frame values in frames.jsonl, `scene.json` can carry `"anim"` keyframe curves (bezier, easings,
extrapolation) on objects, bones, shape keys, materials (including node-graph inputs:
`materials.<m>.nodes.<node>.<input>`), camera and world — fewer frame lines to write.

Before merging anything that changes rendering: `cargo test --release --test golden -- --ignored` (golden images).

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
- Need light values (compositing, exposure checks, comparing with Cycles)? `"format": "exr"` writes scene-linear EXR
  with the `post.aov` passes as layers in the same file.
- Relative paths in `scene.json` are relative to its folder.
- Never write outputs inside production folders another process is using; use your own `--out`.
