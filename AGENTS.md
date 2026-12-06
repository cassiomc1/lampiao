# For agents

Lampião is headless-first by default: everything is input file → command → output files + JSON on stderr (an optional
minimalist dark-theme 3D GUI is available via `--features gui` with `lampiao ui [scene.json]` and hot-reloads changes on disk).

1. `lampiao spec` prints the full format (`docs/FORMATO.md`), including the material node table.
2. Build `scene.json` (full scene) and `frames.jsonl` (one line per frame, only what changes; changes persist).
   For a Blender scene script: `blender -b -P py/lampiao_blender.py -- <script.py> --out <folder> -- <script args>`
   (point the script's own outputs to a scratch folder: it receives provisional 1×1 JPEGs).
   Materials can have `nodes` + `out` (JSON node graph: coord, time, noise, voronoi, wave, ramp, math, mix, etc.) which
   replace fixed outputs (`base`, `rough`, `height`, …) in both engines (`raster` and `path`). See `docs/FORMATO.md`.
3. Run `lampiao render scene.json frames.jsonl --out <folder>` and read stderr line by line:
   `{"ev":"load"}` → `{"ev":"frame"}`… → `{"ev":"done","ms_per_frame":..}`; `{"ev":"error","msg":..}` with non-zero exit code.
   In `load`, `ms` includes node graph compilation + GPU shader compile (notice scenes with many graph materials).
4. Need the scene as a model file (another tool, Blender, a 3D printer)? `lampiao export scene.json frames.jsonl
   --frame N --out x.glb|x.obj|x.ply|x.stl` writes it as evaluated at frame N (modifiers, poses); read the `warn`s.
5. Check results by images (contact sheet with ffmpeg `tile`), not just by exit code.

As an MCP server: `lampiao mcp [--read-only]` (stdio) exposes `spec`, `probe`, `inspect`, `check`, `measure`, `look`
(returns a labeled multi-angle JPEG contact sheet inline as an MCP image), `stage` (3-point lighting + ground + framed
camera), `render` (including `--video`), `snapshot` (inline image), `export`, `bake`, `bake_sim`, `edit`, `edit_scene`
(accepts inline JSON Merge Patch and returns a compact scene diff), and modular voxel/Blockbench tools (`voxel_init`,
`voxel_info`, `voxel_equip`, `voxel_add_cube`, `voxel_add_accessory`, `voxel_paint`, `voxel_export`,
`voxel_import_bbmodel`), plus MCP prompts (`product_render`, `game_asset`, `print_ready`, `review_scene`,
`voxel_character`) and resources (`lampiao://spec`, `lampiao://probe`); use absolute paths.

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
