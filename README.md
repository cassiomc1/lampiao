# lampião

**Status: Beta** — core rendering works (raster + path tracing, material node graphs, AOVs, MCP server).  
Some Blender/Cycles features are still being implemented (see [`docs/ROTEIRO.md`](docs/ROTEIRO.md)).

Headless 3D renderer in Rust (wgpu: Metal on Mac, Vulkan on Linux/Colab) for **agents**: the scene is a file,
the command is another, and the result are images + JSON events on stderr. No graphical interface, no `.blend` and no
windowed program — replaces Blender/Cycles where there is no human hand in the loop (frames, videos, variations and batch
checks), with its own deterministic format: the same file gives the same image.

![lampião hero render](docs/hero.png)

- **Input:** `scene.json` (full scene) + `frames.jsonl` (one line per frame, only what changes; changes persist).
  Full format in [`docs/FORMATO.md`](docs/FORMATO.md) or `lampiao spec` — meters, Z up, radians, lens in mm.
- **Meshes:** GLB/glTF (texture, normal map, metal/roughness, skeleton, shape keys), primitives (box, plane,
  cone/cylinder, sphere), OBJ+MTL, PLY and STL files, raw mesh (`prim: "raw"`), TTF text, grass, rain and instances (`kind: "instance"`).
- **Output:** `<folder>/fNNNN.jpg` (JPEG), `.png` (8 or 16-bit with alpha) or `.exr` (scene-linear float, passes as
  layers), set by `"format"`, plus JSON events on stderr.
- **Export:** `lampiao export scene.json [frames.jsonl] --frame N --out scene.glb` writes the scene as evaluated at
  frame N (modifiers applied, transforms, curves, physics and skeleton poses) to `.glb`, `.obj` (+`.mtl`), `.ply` or `.stl`.
- **Snapshot:** `lampiao snapshot snapshot.json --out frame.png` renders a `RemoteSceneSnapshot` from DuMalEngine
  (Three.js, Y up) or any JSON in the same format; accepts `-` to read from stdin.

```bash
cargo build --release
./target/release/lampiao render scene.json frames.jsonl --out frames
./target/release/lampiao snapshot snapshot.json --out frame.png
./target/release/lampiao export scene.json frames.jsonl --frame 24 --out scene.glb
./target/release/lampiao spec
```

## Example

`scene.json` (full scene; relative paths to its folder):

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

The tree (`of: 4`) is just a prototype `hide`: the mesh is one and the 12 copies are GPU matrices at the prototype position
(`loc`), with deterministic displacement and spin (`jitter`, `spin`, `seed`). `"vis": {"cam": false}` makes an object
invisible to camera but still casts shadow (shadow catcher). With `post.transparent`, save `.png` (put `out` ending in `.png`
per frame) for the 0 alpha of the background to appear — `.jpg` has no alpha.

## What it does

| resource | how |
|---|---|
| GLB with texture, normal map and metal/roughness | `gltf`, Y-up → Z-up |
| primitives | box, plane, cone/cylinder, sphere, raw mesh (`prim: "raw"`) |
| OBJ+MTL, PLY, STL | `prim: "obj"/"ply"/"stl"`, own parsers, quads and n-gons kept for modifiers, materials and axes as Blender's importers |
| modifiers | `mirror`, `array`, `solidify`, `weld`, `triangulate`, `smooth_by_angle`, `subdivision` (Catmull-Clark with creases and limit surface, matches Blender), `bevel` (superellipse profile, multi-segment, clamp overlap), `displace` (by a material's node-graph height, evaluated on the GPU), `crease` (stack per mesh, Blender defaults) |
| materials | Principled PBR (GGX, IOR, clearcoat, sheen, anisotropy, thin film), texture + relief (UV or triplanar), procedural plaster, wet ground, glass/blurry, emission, painted flame,
  subsurface (`sss`, `sss_radius`) |
| lights | point, spot, sun and area (`square`/`rect`/`disk`/`ellipse`, `spread`, `visible` in `path`) in watts, emissive mesh NEE + MIS in `path`, shadows (cube for point lights, PCF) and alpha-cut shadow |
| sky | equirectangular HDRI + diffuse irradiance, Nishita physical sky (`world.sky`), 2D CDF importance sampling with MIS in `path`, dawn mix, rotation and camera-only background color |
| volumetric fog | ray-march with Henyey-Greenstein scattering, absorption, emission and shadows in raster; delta/ratio tracking with multiple scattering and NEE in path |
| rain, grass and instances | `kind: "rain"`, `"grass"` and `"instance"`: mesh is one, copies are GPU matrices |
| 3D text | rasterized letters (TTF) on a plane |
| camera | depth of field (f/, focus at target), motion blur (sub-frames in raster, per-sample shutter time in path) |
| style | cel/toon per material, ink outline on silhouettes (both engines) |
| characters | skeleton/skin glTF, node animation, shape keys (morph targets) and per-frame bone pose |
| keyframes | `anim` curves on objects, bones, shape keys, materials (including node-graph inputs), camera and world: Blender-matching bezier handles, linear, constant, easings (sine…elastic), extrapolation, `cycles` and `noise` modifiers |
| physics | pre-calculated rigid body simulation (rapier3d): falls, kicks, ramps, adjustable gravity |
| light | sky occlusion (dark interiors), spherical light with radius, screen-space indirect (`gi`, one bounce) |
| path tracing | `post.engine: "path"`: real bounces, glass with refraction, soft shadows, thin-lens DoF, mipmapped textures (no 1024² cap), relief and normal map, volumetric fog, motion blur, cel/toon and ink outline, denoiser; deterministic |
| AOV passes | `post.aov`: depth (cm/m), normal, albedo, object/material id, emission, environment, ao, shadow, mist, motion vector, cryptomatte (object/material) as PNG or EXR channels, both engines |
| ray visibility | `vis` per object (camera, shadow, diffuse, glossy) |
| post | mipmap bloom chain, exposure, AgX (3D LUT), 2× supersampling, film transparent (PNG with alpha) |
| material node graph | JSON node graph per material (`nodes` + `out` in `materials.*`): coord, time, noise, voronoi, wave, checker,
  gradient, brick, image, ramp, math, vmath, mix, hsv, invert, bright_contrast, gamma, rgb_to_bw, separate, combine, mapping,
  map_range, clamp, fresnel, layer_weight, object_info, geometry, light_path, magic, normal_map, ao; outputs `base`/`alpha`/`rough`/`metal`/`emit`/`height`/`transm`/`normal`;
  `height` enters as relief in raster (screen-space derivatives) and in path (finite differences); node inputs are animatable via `frames.jsonl` or `anim` curves; see full table in
  `docs/FORMATO.md` |
| output | JPEG, PNG, PNG16, EXR (half/float, multi-layer with the AOV passes) in parallel, `--skip-existing`, `--only A-B`, `--every N`, `--threads N`, per-frame resolution |

## Speed (measured)

| scene | lampião (Apple M2 integrated) | reference ray tracer (32 spp + denoise, NVIDIA L4) |
|---|---|---|
| exterior 1280×720, fog + headlights + rain | **0.15 s/frame** | ~5 s/frame |
| exterior 720×1280, same scene | **0.21 s/frame** | ~3–5 s/frame |
| exterior 1280×720 with motion blur (5 sub-frames) | ~1 s/frame | — |
| scene with node graphs, load (raster, M2 integrated) | ~0.97 s (with graphs) vs ~0.05 s (without) — WGSL compile + GPU shader | — |

(com sky occlusion and soft shadows on; motion blur multiplies cost by sub-frame count; no denoiser — render is deterministic,
no denoiser needed. `gi` costs a half-res pass and HDR sum, only when enabled.)

## Limits

- in raster, screen-space global illumination (`post.gi`): only sees what's in the frame — ceilings, closed interiors get darker;
  use `post.engine: "path"` when indirect light matters (slower — see `docs/FORMATO.md` for engine parity);
- approximated subsurface (diffusion via wrap and translucency, not a "random walk");
- passes only depth, normal, albedo and ids (no fog, shadow or motion vector; area light shapes: rectangle/disc, volumetric
  absorption, displacement and light portals);
- `instance`: copy takes prototype position on load (an animated skeleton pose does not come along);
- modifiers are static (no animated parameters) and limited to the ones above; boolean and decimate are not in yet;
- alpha-cut shadow is binary (alpha < 0.5): glass casts opaque shadow; in raster a node graph's `alpha` does not cut shadows;
- calibrated against reference ray tracer: point, large sphere, area and sun match within ±2 8-bit levels; spot cone edge
  ~10 levels lighter;
- light inside a thin shell (e.g., flame tip): reference light "leaks" through the shell. Here the shadow map ignores what's
  inside the light radius, and soft shadows (PCSS) apply to any ray.

## MCP server

`lampiao mcp` speaks MCP (JSON-RPC 2.0 over stdio) with tools `spec`, `probe`, `render` (same options as the CLI:
`only`, `every`, `skip_existing`, `threads`), `snapshot` and `export` (`scene`, `frames`, `out`, `frame`). `render` returns the JSON events; failures come back as tool
errors with the exit code. Relative paths resolve against the server's working directory, so prefer absolute paths.

```bash
claude mcp add lampiao -- /path/to/lampiao/target/release/lampiao mcp
```

## Roadmap to Blender + Cycles

The plan to cover what Blender and Cycles do, without interface and without external program, is in
[`docs/ROTEIRO.md`](docs/ROTEIRO.md); the phased implementation plan is in [`docs/PLANO.md`](docs/PLANO.md).

## From a Blender scene (optional)

If the scene already exists as a Blender script, the bridge runs the script **in the installed Blender** (headless, `blender -b`),
evaluates each frame and writes `scene.json` + `frames.jsonl` (transforms, camera, lights, materials, world, bones and shape keys);
the lampião then renders on its own. It is the only project point that uses another program: it serves to migrate ready-made scenes —
a new scene goes straight into `scene.json`, without Blender.

```bash
blender -b -P py/lampiao_blender.py -- <script.py> --out <folder> [--frames-dir <folder> | --no-lugar] [--so-exportar] -- <script args>
```

`bpy.ops.render.render` becomes an exporter of the evaluated frame state: transforms (F-Curves, constraints, drivers, parents),
visibility, camera (lens, DOF), lights, materials (Principled/Emission/cel; textures), world (HDRI, Light Path "Is Camera Ray"), AgX look,
bone pose of any armature (including code-built ones) and shape key weights. Common meshes become `prim: raw`; armatures (with
child meshes) and meshes with shape keys become rest-pose GLB + `bones`/`morph` per frame. `add_ink` outline shells become post outline
(`post.outline`). The path requested by the script gets a temporary 1×1 JPEG (the script can check the file); `--no-lugar` makes
lampião write real frames there.
Limits: animated modifiers other than armature/shape keys come out frozen; unsupported shader nodes fall back to average color; 3D text that
changes per frame is not tracked.

## Tests

`cargo test --release` — 104 tests (+2 GPU tests and a curve load timing with `-- --ignored`): WGSL validation of all shaders, material struct size in every shader, material node
compiler, keyframe curves (against 210 F-Curves sampled from Blender), polygon mesh core (round trip, topology, normals), modifiers and subdivision (against Blender numbers), OBJ/MTL/PLY/STL import (against Blender), GLB/OBJ/PLY/STL export (glTF validation, re-import), EXR and PNG16 writers, engine parity table, MCP protocol, frame uniform field order, instances, ray visibility, PNG with
alpha, BVH, path tracer shader, pass encoding and screen-space derivatives before any output in fragment shaders.

Golden images (needs a GPU): `cargo test --release --test golden -- --ignored` renders every scene in `tests/golden/`
and compares with `ref/` (bytes equal; `LAMPIAO_GOLDEN_PSNR=40` accepts small differences on another GPU,
`LAMPIAO_GOLDEN_UPDATE=1` rewrites the references after you check the images, `LAMPIAO_GOLDEN_ONLY=name` filters).
References were recorded on an Apple M2. Run it before every merge that touches rendering.

## Colab / Linux

Need Vulkan: on Colab L4 install `libnvidia-gl-<driver version>` and `vulkan-tools`/`libvulkan1`.
`colab/setup.sh` does everything (Vulkan driver, Rust, build, `lampiao probe`) from `/content/lp.tgz`.
**Still not tested on L4.**
