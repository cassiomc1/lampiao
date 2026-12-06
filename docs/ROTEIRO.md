# Roadmap: everything Blender and Cycles do, in Rust, no interface, for agents

Principle: no window, no `.blend`, no external program. Every feature goes into the format (`scene.json` +
`frames.jsonl`), runs with `lampiao <command>` and responds with files + JSON on stderr. Deterministic: the same
file gives the same image. The current raster engine remains the default (published videos depend on it); the new
one enters by option.

## Render (the Cycles side)

| item | status |
|---|---|
| path tracing with real bounces, glass, metal, soft shadows, thin-lens DoF | **done** (`post.engine: "path"`) |
| denoiser guided by normal/albedo/depth | **done** (à-trous; swapping for a trained denoiser stays for later) |
| AOV passes to file: depth, normal, albedo, object/material id (both engines) | **done** (`post.aov`) |
| relief (height by UV/box, plaster) and normal map in `path` | **done** |
| fog, shadow, direct/indirect light passes, motion vector; EXR with float | **partial** (scene-linear half/float multi-layer EXR, PNG16, `emission`, `environment`, `ao`, `shadow`, `mist`, `vector`, `cryptomatte_object`/`material` done; per-lobe diffuse/glossy/transmission splits to do) |
| textures with mipmaps in `path` (no 1024² cap) | **done** (full mip chains + ray cones, size classes up to device limit) |
| fog/volumes in `path` (scattering, absorption, emission), volumetric smoke and fire | **partial** (homogeneous and fbm fog boxes with scattering, absorption, HG anisotropy, emission and NEE done; mesh volumes and 3D smoke/fire grids to do) |
| motion blur in `path` (time per sample) | **partial** (moving/spinning objects, camera pan, `time` node; deformation blur and moving lights to do) |
| rectangle/disc/ellipse area lights visible, portals, IES, emissive mesh light with NEE + MIS | **partial** (`rect`/`disk`/`ellipse` area lights with `spread` & `visible`, plus emissive mesh NEE + MIS done; portals and IES to do) |
| HDRI importance sampling and physical sky (Nishita) | **done** (2D CDF + MIS in `path`; `world.sky` Nishita in both engines) |
| full Principled BSDF: clearcoat, sheen, anisotropy, IOR, thin film, SSS random walk | **partial** (`ior`, `coat`/`coat_rough`, `sheen`/`sheen_tint`, `spec_tint`, `aniso`, `thin_film` done; random-walk SSS to do) |
| caustics (MNEE / bidirectional path), real displacement, hair/curves | to do |
| cel/toon, outline (Freestyle/line art) and cartoon in `path` | **partial** (toon direct bands and ink outline done; antialiased ink and Freestyle/line art to do) |
| tiled/progressive render, multi-GPU, CPU fallback | to do |
| multi-layer EXR, direct video (embedded ffmpeg or Rust encoder) | **partial** (multi-layer EXR with AOVs done; direct video to do) |

## Scene and modeling (the Blender side)

| item | status |
|---|---|
| primitives, GLB/glTF, raw mesh, text, instances, grass, rain | done |
| skeleton, shape keys, node animation, rigid body physics | done |
| material nodes as JSON graph (noise, Voronoi, wave, ramp, mix, math) | **done** |
| modifiers: bevel, subdivision, solidify, array, mirror, boolean, displace, decimate | **partial** (`mirror`, `array`, `solidify`, `weld`, `triangulate`, `smooth_by_angle`, `subdivision`, `displace`, `crease` done; `bevel`, `boolean`, `decimate` to do) |
| geometry nodes in JSON (scatter, instantiate, curves, mesh ops) | to do |
| F-Curves with interpolation/easing, constraints (track-to, follow path, child-of), drivers | **partial** (Blender-matching F-Curves with handles/easings/cycles/noise and animated node inputs done; constraints and drivers to do) |
| IK, retarget, action blending (NLA) | to do |
| physics: cloth, soft body, particles, fluids and smoke | to do |
| import/export OBJ, FBX, USD, PLY, STL; auto UV unwrap; texture bake | **partial** (OBJ+MTL, PLY, STL import and GLB/OBJ+MTL/PLY/STL export done; FBX, USD, auto UV unwrap and bake to do) |
| compositor (post nodes): masks, blur, color correction, pass mixing | to do |
| video editor: cuts, tracks, audio, subtitles | to do |
| Blender bridge retired (`py/lampiao_blender.py`) when format covers existing scenes | to do |

## Proposed order

The detailed implementation plan (format, approach, size and milestones for every row above) is in
[`PLANO.md`](PLANO.md).

1. ~~AOVs to file + relief/normal map in `path`~~ (done).
2. ~~Material node graph in JSON (unlocks procedural textures that today become average color in the bridge).~~ (done).
3. Basic modifiers (~~array, mirror, solidify, subdivision, displace~~; bevel and boolean to do).
4. ~~Volumes in `path` (boxes), motion blur, mipmaps, toon/outline, HDRI importance, Nishita sky, area shapes and emissive NEE + MIS~~ (done).
5. Constraints/drivers (~~F-Curves with easing~~ done); IK.
6. Physics beyond rigid body; geometry nodes; compositor; video editor.
