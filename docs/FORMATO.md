# Lampião input format

Two files: `scene.json` (the whole scene, initial state) and `frames.jsonl` (one line per frame, only what changes).

Units and axes: meters, **Z up**, angles in **radians** (Euler XYZ), lens in mm with a 36 mm sensor on the longer side of the image.

```
lampiao render scene.json frames.jsonl --out <folder> [--only A-B] [--every N] [--skip-existing] [--threads N]
lampiao probe          # show GPU found
lampiao spec           # this text
```

The program writes `<folder>/fNNNN.jpg` (or the frame's `out`) and JSON events on stderr, one per line:
`{"ev":"load",...}`, `{"ev":"frame","f":..,"ms_per_frame":..}` (every 25 frames), `{"ev":"done",...}`, `{"ev":"error","msg":..}`.
The file type follows `format` in scene.json (below); with the default `jpg`, a frame `out` ending in `.png` still
writes PNG with alpha (for `post.transparent`).
Exit code 0 = ok.

## scene.json

```json
{
  "width": 1280, "height": 720, "ss": 2, "fps": 20, "quality": 93, "format": "jpg",
  "world": {"hdr": "/path/sky.hdr", "sky": {"sun_elevation": 0.26, "sun_rotation": 0.0, "sun_size": 0.0095, "sun_intensity": 1.0, "sun_disc": true, "altitude": 0.0, "air": 1.0, "dust": 1.0, "ozone": 1.0}, "color": [0.02,0.03,0.05], "dawn_color": [0.55,0.62,0.72], "cam_color": [0.01,0.02,0.05]},
  "post": {"bloom": 0.06, "bloom_threshold": 1.0, "look": "agx_punchy", "bounce": 0.02, "gi": 0.0,
           "transparent": false,
           "fog_steps": 48, "shadow_res": 1024, "shadow_layers": 32, "sky_probes": 8,
           "motion_blur": 0, "mb_samples": 6, "outline": 0, "outline_px": 1.5, "outline_color": [0,0,0],
           "gravity": 1.0, "fog_border_dark": false},
  "materials": { "<name>": { ...material... } },
  "objects": [ { ...object... } ]
}
```

- `format`: output file type.
  | value | file | content |
  |---|---|---|
  | `jpg` (default) | `fNNNN.jpg` | 8-bit display (after AgX), `quality` 1–100 |
  | `png` | `fNNNN.png` | 8-bit display with alpha |
  | `png16` | `fNNNN.png` | 16-bit display with alpha; real precision is about 11 bits, the half-float AgX LUT (still ~8× finer than 8-bit in the highlights, so no banding in gradients/fog) |
  | `exr` | `fNNNN.exr` | **scene-linear** float (half), before the view transform, like Blender's EXR: exposure and bloom applied, AgX/`look` not; alpha included. `post.aov` passes go **inside** the same file as channels (`Depth.Z`, `Normal.X/Y/Z`, `Albedo.R/G/B`, `IndexOB.X`, `IndexMA.X`, `Emit.R/G/B`, `Env.R/G/B`, `AO.X`, `Shadow.X`, `Mist.X`, `Vector.X/Y`, `CryptoObject00.R/G`, `CryptoMaterial00.R/G`) instead of separate PNGs |
  | `exr32` | `fNNNN.exr` | same as `exr` in full float 32 |

  In EXR, RGB is premultiplied by alpha (EXR convention). Data passes (depth, normal, ids) are always float 32, as in
  Blender; depth is in **meters** (sky = 1e10). ZIP compression, one part with `pass.channel` names (the multilayer
  layout Blender writes). ffmpeg cannot decode a file that mixes half and float channels: to look at an `exr` with
  passes through ffmpeg, use `exr32` (ffmpeg reads the beauty; it does not read single-channel passes).
- `engine`: `"raster"` (default, fast, the usual one) or `"path"` (path tracing, like Cycles; see below).
- `ss`: supersampling (1 or 2). 2 = render at double resolution and downscale (anti-aliasing). Ignored in `path`.
- `look`: `agx_punchy` (default), `agx`, `agx_medium_high_contrast`, `agx_high_contrast`, `agx_medium_low_contrast`,
  `agx_low_contrast` or `standard` — 3D AgX LUT generated from open OCIO (`tools/gen_agx_lut.py`).
- `world.sky`: Nishita-style physical sky (single-scattering Rayleigh + Mie + ozone + anti-aliased solar disc, generated as a 512×256 HDR equirectangular map when `hdr` is not set). Works in both engines; in `path`, both `hdr` and `sky` build a 2D importance-sampling CDF with MIS against the BSDF.
- `world.cam_color`: background seen only by the camera; HDRI/`sky`/`color` still light the scene.
- `post.mist`: `[start, depth]` in meters for the `mist` pass (default `[5, 25]`).
- `bounce`: approximate ambient light (constant, added to what `gi` brings).
- `gi`: screen-space indirect light (SSGI, one bounce): the already-lit color of what is
  around becomes light on the object, with wall/floor color leaking (0 = off; 0.3–0.6 is natural). Costs a half-res pass
  and an HDR sum; cannot see outside the frame.
- `transparent`: film transparent: background (sky and `cam_color`) comes out with alpha 0. Only
  appears on `.png` output (JPEG has no alpha).
- `shadow_layers`: shadow map budget per frame (point light 6, spot/area/sun 1). Less is faster.
- `sky_probes`: sky occlusion (shadow maps from N sky directions): interiors stop receiving sky light. 0 disables.
- `motion_blur`: fraction of frame with shutter open (0 = off; 0.5 = half frame). Renders `mb_samples`
  sub-frames interpolating position/rotation/camera between previous and current frame; cuts (visibility swap or camera
  jump) come out without blur. Cost ≈ `mb_samples`×. In `path` the blur is continuous instead: each sample gets its own
  instant in the shutter (`mb_samples` is ignored, no extra cost besides a looser BVH), with the same shutter
  `[f - motion_blur, f]`, camera and object interpolation; the `time` node follows the sample's instant. Not blurred in
  `path`: lights (taken at the frame), skinned/shape-key deformation (as in raster: only the object moves) and the
  `post.aov` passes (frame instant).
- `outline`: ink outline on silhouettes (relative depth threshold, ~0.05–0.1; 0 disables). In `path` it is drawn from
  the depth of one ray through each pixel's centre (same rule as raster, after the denoiser); edges are not
  antialiased there. Optional organic 2D line-boil: `outline_boil` (jitter amplitude in pixels, default `0` = disabled)
  and `outline_boil_hold` (frame hold cadence, default `2` = "on twos"), applying a deterministic smooth hash offset
  quantized to `floor(frame / hold)` in both `raster` and `path`.
- `gravity`: gravity in multiples of 9.81 (0.5 half, 0.38 Mars, 0.165 Moon).
- `fog_border_dark`: surfaces exactly on a fog box face receive no direct light (fog border artifact; on by default to
  match already-made videos).

### motor `path` (path tracing)

```json
"post": {"engine": "path", "samples": 64, "max_bounces": 8, "clamp": 10, "denoise": true}
```

Traces real light paths (BVH on CPU, traversal in compute shader; Metal and Vulkan, no ray query):
global illumination with as many bounces as you want (interiors, ceilings and corners lit by bounced light,
color bleeding), light and reflections from outside the frame, glass with refraction (IOR 1.45, rough = blurry),
metal/mirror, soft shadows from light size (point/spot = sphere, area = square, sun = angular disk), colored and
attenuated shadow through glass, alpha cutout, thin-lens DoF, and emission that lights the scene, height relief
from height texture (UV or box), procedural plaster, and GLB normal maps. Same light/sky/material/post calibration
(AgX, bloom, exposure) as raster (measured: direct light only, point/sphere/area/sun match raster within ±1 8-bit level on average).

- `samples`: samples per pixel (32–128 with denoiser on); `max_bounces`: indirect light bounces
  (0 = direct light only; default 8); `caustics`: raises bounce budget for refractive caustics (default `false`);
- `clamp`: indirect brightness clamp (anti-firefly, like Cycles "Clamp Indirect"; 0 disables).
- `denoise`: à-trous filter guided by normal, albedo, and first-surface depth (on by default); `denoise_passes`:
  à-trous filter passes (1–5, default 5). Blurs sharp reflections and what you see through glass; for those shots,
  turn it off and raise `samples`.
- `noise_threshold`: adaptive sampling stop threshold per pixel (relative standard error after ≥8 samples; 0 disables).
- `time_limit`: stop tracing additional passes after N seconds (0 disables).
- `LAMPIAO_ADAPTER`: environment variable to pick a specific GPU adapter by index or substring (list with `lampiao probe`).
- Visibility & light linking (path): `vis.holdout` cuts the object to alpha 0; `vis.shadow_catcher` outputs shadow alpha
  only; `light.group` + `object.light_group` restrict direct light to matching group names.
- Scene features the `path` engine still ignores produce `{"ev":"warn","what":[...]}` on load.
- Textures keep their size up to 8192² (one array per size class: 1024, 2048, 4096, 8192; smaller images are
  stretched to 1024², larger ones reduced to 8192²; non-square images are resampled to a square). Mip levels
  are picked by ray cones, except on cutout materials and node-graph `image` nodes (level 0). Past 3 GiB of
  texture memory (with mips) the largest images drop one class at a time, with a `{"ev":"warn"}`. Building the
  mips happens on the CPU at the first path frame (~1 s for an 8192² image on an M2).
- Deterministic: the seed is the frame number (`--only`/`--every` produce the same image).
- BVH is rebuilt only when frame geometry changes (event `{"ev":"bvh",...}` on stderr).
- What each engine does is in the parity table below (generated from `src/parity.rs`); `cam.fstop` ≤ 0 = no depth
  of field. Cost: ~2 s for a 640×480 32-sample frame and ~11 s for a 1024×1280 48-sample frame with 450k triangles (M2).

### engine parity

<!-- parity:begin -->
| feature | raster | path |
|---|---|---|
| PBR materials (base, rough, metal, emission, alpha) | yes | yes |
| material node graphs (`nodes` + `out`) | yes | yes |
| node-graph `alpha` cutting shadows | **no** (warn) | yes |
| textures, box mapping, normal map, height bump, plaster, wet floor | yes | yes |
| glass (`transm`) | approx. (alpha blend with Fresnel, no refraction) | yes |
| subsurface (`sss`) | approx. (wrap lighting + back light) | approx. (diffuse transmission, not random walk) |
| cel/toon (`toon`) | yes | yes |
| emission only (`unlit`) | yes | yes |
| point, spot, sun, area lights with soft shadows | approx. (shadow maps + PCSS) | yes |
| bounced (indirect) light | approx. (`post.gi`: one screen-space bounce) | yes |
| `post.gi` | yes | **no** (warn) |
| HDRI, dawn mix, camera-only background | yes | yes |
| volumetric fog box (`kind: fog`) | yes | yes |
| motion blur (`post.motion_blur`) | yes | yes |
| ink outline (`post.outline`) | yes | yes |
| depth of field (`fstop`) | approx. (post blur by depth) | yes |
| panoramic cameras (`cam.projection` in frames.jsonl, "equirect" or "fisheye" with `fov`) | **no** (warn) | yes |
| roughness anisotropy (`aniso`) — specular | **no** (warn) | yes |
| roughness anisotropy — glass/transmission (Blender 5.3) | **no** (warn) | yes |
| `vis.cam`, `vis.shadow`, `vis.holdout`, `vis.shadow_catcher`, `light_group` | approx. (`cam`/`shadow` only) | yes |
| `vis.diffuse`, `vis.glossy` | yes | **no** (warn) |
| primitives, GLB (skin, shape keys), OBJ/PLY/STL/USDA/FBX, raw, text, grass, hair, rain, particles, simulations, instances | yes | yes |
| AOV passes (`post.aov`) | yes | yes |
| bloom, exposure, AgX looks, transparent film, float compositor | yes | yes |
<!-- parity:end -->

"no (warn)" means the scene loads and the feature is skipped with `{"ev":"warn","msg":…,"what":[…]}` on stderr.

### triangle budget (raster)

The raster engine is not limited by Blender/EEVEE's practical ceiling (~250k triangles per shot). Measured on an
Apple M2 (8 GB), `ss: 2`, one shadowed sun, camera orbiting, 24 frames (`lampiao render`, `ms_per_frame`):

| visible triangles | 1280×720 | 1920×1080 |
|---|---|---|
| 250k | 34 ms | 46 ms |
| 1M | 108 ms | 170 ms |
| 3M | 213 ms | 339 ms |

Recommended per-shot budgets for QA gates (`lampiao check --max-tris N`, `QA_MAX_TRIS` in the Blender bridge):
**1.5M at 720p drafts and 1080p finals** (≈ 0.25 s/frame on M2, ~1 h for a 5 min video at 24 fps) and **3M as a hard
ceiling** (memory on 8 GB machines, not speed, becomes the limit). Vertical 1080×1920 costs the same as 1920×1080.
`--profile game` keeps its own 100k default. `path` (path tracing) cost grows with samples, not triangles (BVH).

Per-destination budgets (`lampiao check --target game|unity|mobile|print`) layer on top of the profile: triangles per
object, texture max side and a suggested LOD level count (`src/budgets.rs`). Every target states its `source` in the
output — engine limits are only ever cited from a page; without one, a number is a planning default of this project.

### shadow reuse (raster)

Each shadow-casting light renders its layers only when its inputs actually changed: the layer is reused when the
light matrix and the shadow draw list are byte-identical to the previous frame and the instance/material buffers are
untouched. Camera-only frames therefore pay nothing for shadows, and a moving light, an edited mesh (`upload`,
`write_verts`) or a rebound material (`mat_bind`) invalidates the whole cache. Output is identical either way;
`LAMPIAO_SHADOW_CACHE=0` disables reuse (`1`/unset enables it) for A/B runs. Where the time goes per stage:
`lampiao render scene.json frames.jsonl --out f --timings timings.json` writes CPU/GPU stage medians and p95, the
shadow layers reused vs rendered, and the adapter string (GPU stages need `TIMESTAMP_QUERY`; unsupported adapters
report `"available": false`).

### passes (AOV), both engines

```json
"post": {"aov": ["depth", "normal", "albedo", "object", "material"]}
```
writes next to each frame (`f0001.jpg` → `f0001.depth.png`, `f0001.normal.png`, ...), one ray at the center of each pixel,
no depth of field:

| pass | PNG | value |
|---|---|---|
| `depth` | gray 16-bit | distance to camera plane in **centimeters** (65535 = sky) |
| `normal` | RGB 8-bit | world normal (with relief), `(n + 1) / 2` |
| `albedo` | RGB 8-bit | surface color (sRGB), no light; sky = black |
| `object` | gray 16-bit | object index in `objects` + 1 (0 = background); same id as `frames.jsonl` |
| `material` | gray 16-bit | material index + 1; names in `<folder>/aov_ids.json` |

With `"format": "exr"`/`"exr32"` the passes go into the frame's EXR instead (see `format`), as float values.
With `object` or `material`, `<folder>/aov_ids.json` contains `{"objects": [...], "materials": [...]}` in id order.
Passes use the path tracer BVH (built only when geometry changes); in raster, the image does not change.
Useful for checking framing and occlusion by number: "how many pixels does object 7 occupy?", "what is in front?".

### material

| field | default | what it is |
|---|---|---|
| `base` | [0.8,0.8,0.8] | base color (linear) |
| `rough`, `metal` | 0.5, 0 | roughness, metal |
| `emit`, `emit_k` | [0,0,0], 0 | emission color and strength (strength 1 = value 1 in image) |
| `alpha`, `transm` | 1, 0 | transparency; `transm > 0` = glass (gets more opaque when rougher: blurry) |
| `albedo_tex`, `bump_tex`, `emit_tex` | — | image paths (relative to scene.json or absolute) |
| `tex_scale` | 1 | texture repetition |
| `box` | false | box (triplanar) projection in object coordinates instead of UV |
| `tint` | [1,1,1] | multiplies texture color |
| `bump` | 0.6 | relief strength |
| `wet` | 0 | wet ground: smooth dark puddles (0..1) |
| `plaster` | — | procedural plaster with patches in this color |
| `alpha_test` | false | alpha cutout from texture (2D cards, letters); **shadow is also cut out** (leaky shadow) |
| `nearest` | false | nearest-neighbor texture sampling (crisp pixel-art / Minecraft-style textures without bilinear blur; also preserved in GLB `GL_NEAREST` samplers) |
| `toon` | 0 | cel/toon: number of light bands (2–4); 0 = normal shading. In `path` the bands apply to direct light (light × shadow, like raster); bounced light stays smooth, so bands look softer where indirect light is strong |
| `unlit` | false | emission only: no light or reflection |
| `sss`, `sss_radius` | 0, 0.01 | subsurface: `sss` = weight 0..1 (light entering skin/wax and coming out mottled), `sss_radius` = diffusion radius in meters (skin ~0.01, wax ~0.02) |
| `ior`, `spec_tint` | 1.45, `[1,1,1]` | dielectric index of refraction (glass refraction + specular `f0`) and specular tint |
| `coat`, `coat_rough` | 0, 0.03 | layered clearcoat weight (0..1) and roughness (car paint, lacquer) |
| `diffuse_rough` | 0 | diffuse roughness 0..1: energy-preserving Oren-Nayar (Fujii base + multiple-scattering lobe, the EON model behind Cycles/OpenPBR/EEVEE 5.4 Diffuse Roughness) — flatter, moon-like falloff, brighter towards the light; 0 is exactly Lambert. Both engines (raster: direct lights; ambient stays Lambert) |
| `sheen`, `sheen_tint` | 0, `[1,1,1]` | grazing microfibre sheen weight (0..1) and tint (velvet, cloth) |
| `aniso` | 0 | anisotropic GGX specular and glass/transmission (0..0.99, brushed metal; `path`) |
| `thin_film` | 0 | thin-film interference thickness in nm (0 = off, iridescent soap/oil; `path`) |
| `nodes` | — | material node graph: name → `{"type":…, inputs:…}` (see table below) |
| `out` | — | graph outputs: `base`/`alpha`/`rough`/`metal`/`emit`/`height`/`transm`/`normal` → `"node.output"` or literal number/color |
| `bump_dist` | 0.01 | meters of displacement per height unit from the graph's `height` output |

### Material node graph

A material with `nodes` + `out` replaces fixed outputs (`base`, `rough`, etc.) with a WGSL function generated from the graph.
Each graph node has a `type` (see below), inputs (name → `"other_node.output"` or literal value), and, when the type
accepts, parameters (`"stops"`, `"interp"`, `"wave"`, `"direction"`, `"profile"`, `"metric"`, `"feature"`, `"kind"`, `"op"`,
`"mode"`, `"clamp"`).

The graph works in both engines (`raster` and `path`). A graph that links `alpha` or `transm` makes the material
transparent (blended), unless `alpha_test` is on. With `alpha_test`, `alpha` < 0.5 cuts the surface; without it, the
path engine lets the ray pass with probability 1 − `alpha`. In raster, graph `alpha` **does not cut shadows** (the
shadow pass only sees the albedo texture's alpha); in path it does, on every ray.

With a graph, the material's textures (`albedo_tex`, `bump_tex`, `emit_tex`) are no longer applied automatically: read them
with the `image` node. A graph that links `emit` with `emit_k` 0 (the default) gets strength 1; `emit_k` set in a frame
still scales (or turns off) the emission. `height` bumps the normal by `bump_dist` meters per height unit.

| type | inputs | outputs | parameters | what it does |
|---|---|---|---|---|
| `coord` | — | `generated` `object` `uv` `position` `normal` `incoming` `reflection` (vector) | — | shaded point coordinates |
| `time` | — | `value` (number) | — | frame time in seconds (the only per-frame animated value) |
| `value` | `value` (number, 0.5) | `value` | — | constant number |
| `rgb` | `color` (color, [0.8,0.8,0.8]) | `color` | — | constant color |
| `noise` | `vector` (vector), `scale` (5), `detail` (2), `roughness` (0.5), `distortion` (0), `lacunarity` (2) | `fac` (number), `color` (color) | — | Perlin-like noise |
| `white_noise` | `vector` (vector) | `value` (number), `color` (color) | — | white noise per grid cell |
| `voronoi` | `vector` (vector), `scale` (5), `randomness` (1) | `distance` (number), `color` (color), `position` (vector) | `metric` (euclidean/manhattan/chebyshev), `feature` (f1/f2/distance_to_edge, alias edge) | Voronoi cell |
| `wave` | `vector` (vector), `scale` (5), `distortion` (0), `detail` (2), `detail_scale` (1), `detail_roughness` (0.5), `phase` (0) | `color` (color), `fac` (number) | `wave` (bands/rings), `direction` (x/y/z/diagonal; spherical = diagonal; default x for bands, spherical for rings), `profile` (sin/saw/tri) | wave pattern |
| `checker` | `vector` (vector), `color1` ([0.8,0.8,0.8]), `color2` ([0.2,0.2,0.2]), `scale` (5) | `color` (color), `fac` (number) | — | checkerboard |
| `gradient` | `vector` (vector) | `color` (color), `fac` (number) | `kind` (linear/quadratic/easing/diagonal/spherical/quadratic_sphere/radial) | gradient |
| `brick` | `vector` (vector), `color1`, `color2`, `mortar`, `scale` (5), `mortar_size` (0.02), `mortar_smooth` (0.1), `bias` (0), `brick_width` (0.5), `row_height` (0.25), `offset` (0.5), `offset_frequency` (2), `squash` (1), `squash_frequency` (2) | `color` (color), `fac` (number) | — | brick wall |
| `image` | `vector` (vector, default UV) | `color` (color), `alpha` (number) | `tex` (albedo/emit/bump; the material must have that `*_tex`) | samples a material texture (linear color; a linked `vector` samples without mip filtering) |
| `ramp` | `fac` (number, 0.5) | `color` (color), `alpha` (number) | `stops` (list [[pos,color],...]), `interp` (linear/constant/ease) | color ramp (stop colors may be `[r,g,b]` or `[r,g,b,a]`) |
| `math` | `a` (0.5), `b` (0.5), `c` (0.5) | `value` (number) | `op` (Blender Math names: add, subtract, multiply, divide, multiply_add, power, logarithm, sqrt, inverse_sqrt, absolute, exponent, minimum, maximum, less_than, greater_than, sign, compare, smooth_min, smooth_max, round, floor, ceil, truncate, fraction, modulo, floored_modulo, wrap, snap, pingpong, sine, cosine, tangent, arcsine, arccosine, arctangent, arctan2, sinh, cosh, tanh, radians, degrees; short aliases + - * / sub mul div pow log abs exp min max lt gt mod fract sin cos tan asin acos atan), `clamp` (true/false, 0..1) | numeric operation |
| `vmath` | `a` `b` `c` (vector, 0), `scale` (1) | `vector` (vector), `value` (number) | `op` (add, subtract, multiply, divide, multiply_add, cross_product, project, reflect, dot_product, distance, length, scale, normalize, absolute, minimum, maximum, floor, ceil, fraction, modulo, wrap, snap, sine, cosine, tangent; aliases cross, dot, abs, min, max, fract, mod, sin, cos, tan) | vector operation (`value` holds dot/distance/length) |
| `mix` | `fac` (0.5), `a` (color, 0.5), `b` (color, 0.5) | `color` (color) | `mode` (mix, add, multiply, screen, overlay, subtract, divide, difference, darken, lighten, dodge, burn, soft_light, linear_light, exclusion), `clamp` | mixes two colors (fac clamped to 0..1) |
| `hsv` | `hue` (0.5), `saturation` (1), `value` (1), `fac` (1), `color` ([0.8,0.8,0.8]) | `color` (color) | — | HSV adjustment |
| `invert` | `fac` (1), `color` ([0,0,0]) | `color` (color) | — | inverts color (fac controls how much) |
| `bright_contrast` | `color` ([1,1,1]), `bright` (0), `contrast` (0) | `color` (color) | — | brightness/contrast |
| `gamma` | `color` ([1,1,1]), `gamma` (1) | `color` (color) | — | gamma correction |
| `rgb_to_bw` | `color` ([0.5,0.5,0.5]) | `value` (number) | — | luminance (gray) |
| `separate` | `vector` (vector, 0) | `x`/`y`/`z` (= `r`/`g`/`b`) (numbers) | — | separates components |
| `combine` | `x`/`y`/`z` (numbers, 0; aliases `r`/`g`/`b`) | `vector` (vector), `color` (color) | — | combines components |
| `mapping` | `vector` (vector), `location` (vector, 0), `rotation` (vector, 0), `scale` (vector, 1) | `vector` (vector) | `kind` (point/texture/vector/normal) | transforms coordinates (Euler XYZ, radians) |
| `map_range` | `value` (1), `from_min` (0), `from_max` (1), `to_min` (0), `to_max` (1), `steps` (4) | `result` (number) | `interp` (linear/stepped/smoothstep/smootherstep), `clamp` (default true) | remaps range |
| `clamp` | `value` (1), `min` (0), `max` (1) | `result` (number) | `kind` (minmax/range) | clamps a number (`range` accepts min > max) |
| `fresnel` | `ior` (1.45) | `fac` (number) | — | Fresnel reflection by view angle |
| `layer_weight` | `blend` (0.5) | `fresnel` (number), `facing` (number) | — | layer weight / incidence angle |
| `object_info` | — | `location` (vector), `object_index` (number), `material_index` (number), `random` (number) | — | object world location, indices and deterministic 0..1 random per object |
| `geometry` | — | `position`, `normal`, `true_normal`, `incoming` (vectors), `backfacing` (number), `parametric` (vector) | — | surface geometry info |
| `light_path` | — | `is_camera_ray`, `is_shadow_ray`, `is_diffuse_ray`, `is_glossy_ray`, `is_singular_ray`, `ray_length`, `ray_depth` (numbers) | — | ray type and depth (`path` exact; `raster` camera ray only) |
| `magic` | `vector` (generated), `scale` (5), `distortion` (1) | `color` (color), `fac` (number) | `depth` (0–10, default 2) | trigonometric turbulence texture |
| `normal_map` | `strength` (1), `color` ([0.5,0.5,1]) | `normal` (vector) | — | tangent-space normal map (link to `out.normal`) |
| `ao` | `color` ([1,1,1]), `distance` (1) | `color` (color), `ao` (number) | — | ambient occlusion (4-ray BVH in `path`; hemisphere approx. in `raster`) |
| `quantize` | `color` ([0.5,0.5,0.5]), `steps` (4) | `color` (color) | — | posterize: `steps` levels per channel, 0 and 1 kept (cel looks on textures) |
| `tilesheet` | `vector` (UV), `columns` (4), `rows` (4), `fps` (12), `start` (0), `count` (0 = all), `frame` (0, offset) | `vector` (UV of the current tile), `index` (number) | `mode` (loop/once/pingpong) | flipbook: link `vector` into an `image` node; the tile changes in whole frames (`time` × `fps` + `frame`), read row by row from the top-left; `fps` 0 + an animated `frame` steps it by hand |
| `float_curve` | `fac` (1), `value` (0.5) | `value` (number) | `points` ([[x,y],…]), `interp` (smooth/linear) | remaps a number through a curve; smooth is monotone cubic (no overshoot), flat beyond the end points |
| `rgb_curves` | `fac` (1), `color` ([0.5,0.5,0.5]) | `color` (color) | `c`, `r`, `g`, `b` (each [[x,y],…], at least one), `interp` | per-channel curves; `c` applies to all channels first, then `r`/`g`/`b` (Blender's order) |
| `vector_rotate` | `vector` (generated), `center` (0), `axis` ([0,0,1]), `angle` (0), `rotation` (0, Euler XYZ) | `vector` (vector) | `kind` (axis_angle/x/y/z/euler_xyz), `invert` | rotates a vector or coordinate around `center` (radians) |
| `gabor` | `vector` (generated), `scale` (5), `frequency` (2), `anisotropy` (1), `orientation` (0.785, 2D angle), `direction` ([0.707,0.707,0], 3D) | `value`, `phase`, `intensity` (numbers) | `dims` (2d/3d) | sparse Gabor noise: brushed metal, wood grain, fabric; `anisotropy` 0 gives random directions |
| `curvature` | `radius` (0.05 m) | `fac` (0.5 flat, toward 1 convex, 0 concave), `convex`, `concave` (0..1), `curvature` (1/m) | — | edge wear / cavity dirt from how the smooth normal turns (saturates at 1/`radius`); flat-shaded faces read 0 (use `smooth` or a bevel); per pixel in `raster`, per triangle in `path` |

Types convert automatically: a number into a vector/color repeats it in all three components; a vector into a number is
the average of its components; a color into a number is its luminance; vector and color convert freely. A literal input is
a number or `[x, y, z]` (a 4th item is ignored). Links use `"node.output"`; omitting the output uses the node's first
output. Unknown types, fields, outputs, enum values and cycles are load errors naming the material and node.

Node inputs can be animated per frame (`mat.<m>.nodes.<node>.<input>`) or with `anim` curves (`materials.<m>.nodes.<node>.<input>`), or driven through the `time` node (seconds). Graph `out` also accepts `normal` (world-space shading normal, e.g. from `normal_map`).

Example — rusty metal:

```json
"ferrugem": {
  "nodes": {
    "n": {"type": "noise", "scale": 6, "detail": 5},
    "m": {"type": "map_range", "value": "n", "from_min": 0.45, "from_max": 0.6},
    "c": {"type": "mix", "fac": "m", "a": [0.6, 0.6, 0.62], "b": [0.35, 0.12, 0.04]},
    "r": {"type": "math", "op": "multiply_add", "a": "m", "b": 0.6, "c": 0.25},
    "k": {"type": "math", "op": "subtract", "a": 1, "b": "m"}
  },
  "out": {"base": "c", "metal": "k", "rough": "r", "height": "n"},
  "bump_dist": 0.004
}
```

**Animated inputs.** Any node input given as a number or `[x, y, z]` (or left at its numeric default) can change
over time: per frame with `"mat": {"<material>": {"nodes": {"<node>": {"<input>": value}}}}` in frames.jsonl (persists
like every frame change), or with an `anim` curve on `materials.<material>.nodes.<node>.<input>` (the curve wins over
frame lines for the same input). Animated inputs are read from a parameter buffer instead of being compiled in as
constants, so the graph isn't recompiled per frame; everything else stays constant. Linked inputs (`"node.out"`) and
inputs whose default comes from the surface (`vector` of noise, voronoi…) can't be animated — give them a value (or
animate the node they come from). `displace` evaluates its height once at load, with the scene's values.

### Time

In `frames.jsonl`, field `t` is frame time in **seconds**; when absent it equals `f / fps`. It drives rain, GLB
animation (unless the object sets `anim_t`) and the `time` node of material graphs.

### anim (keyframe curves)

`"anim"` in scene.json animates values with keyframes, like Blender's F-Curves. Before rendering, each curve is
evaluated at every frame (at `t × fps`) and written into that frame, as if it were in frames.jsonl — so moving objects,
motion blur and physics treat it the same. For the same field, **the curve wins** over frames.jsonl.

```json
"anim": [
  {"path": "objects.box.loc", "keys": [[1, [-2, 0, 0.4]], [12, [0, 1, 0.4]], [24, [2, 0, 0.4]]]},
  {"path": "objects.ball.loc", "keys": [[1, [1.5, 0, 2.5]], [24, [1.5, 0, 0.4]]], "interp": "bounce_out"},
  {"path": "objects.sun.energy", "keys": [[1, 1], [8, 4, "constant"], [24, 2]], "extrap": "linear"},
  {"path": "objects.bola.rot", "keys": [{"f": 1, "v": [0, 0, 0], "handles": "free", "right": [6, [0, 0, 2]]}, [24, [0, 0, 6.28]]]},
  {"path": "env.exposure", "keys": [[1, 0]], "mods": [{"type": "noise", "scale": 6, "strength": 0.4}]},
  {"path": "camera.lens", "keys": [[1, 28], [24, 40]], "interp": "sine"}
]
```

- `path`: `objects.<name or index>.{loc,rot,scale,energy,emit_k,anim_t,hide,path_offset,trim,trim_start,trim_end,variation,morph.<key>,bones.<bone>.rot,bones.<bone>.loc}`,
  `materials.<name>.{base,rough,alpha,emit_k,nodes.<node>.<input>}`, `camera.{pos,target,lens,fstop,focus}`,
  `env.{world,exposure,dawn,env_rot,cam_color}`. Vectors take `[x, y, z]`; `trim` takes `[start, end]` in `[0, 1]`;
  `variation` takes variant names (or indices, `constant` by default); `hide` takes true/false (or ≥ 0.5).
  Object names may contain dots; an unknown target is a load error.
- `keys`: `[frame, value]`, `[frame, value, "interp"]` or an object
  `{"f": frame, "v": value, "interp", "handles", "left", "right", "back", "amplitude", "period", "bounce", "steps", "ramp"}`
  (unknown fields are an error); frames may be fractional numbers, markers (`"@name"`, `"@name+6"`), or relative timeline
  expressions (`"+=12"`, `"-=6"`, `"<"` previous curve start, `">"` previous curve end, `"<+6"`, `">-3"`). Optional `"at"`
  on the curve shifts its start to a frame, marker, or relative expression; the key's interpolation lasts until the next key.
- `interp` (default for keys without their own): `bezier` (default), `linear`, `constant`, `spring`, `steps`, `ramp`
  (trapezoidal velocity profile: smooth accelerate → constant cruise velocity → smooth decelerate; optional `ramp`
  fraction `r` in `(0, 0.5]`, default `0.14`, per key or curve), or an easing `sine`,
  `quad`, `cubic`, `quart`, `quint`, `expo`, `circ`, `back`, `bounce`, `elastic` with `_in`, `_out` or `_in_out`
  (no suffix: Blender's automatic easing, `_out` for back/bounce/elastic and `_in` for the others). Easing parameters
  per key, Blender's defaults: `back` 1.70158 (overshoot), `amplitude` 0.8 and `period` 4.1 (frames) for elastic.
- `handles` (curve default `auto_clamped`, or per key, one type or `[left, right]`): `auto_clamped` (no overshoot:
  flat at local peaks, never past a neighbour's value), `auto`, `vector` (points at the neighbour), `aligned`, `free`.
  Free/aligned take `"left": [frame, value]` / `"right": [frame, value]` (value `[x, y, z]` for vectors; left before
  the key, right after); an aligned handle is turned onto the line of the other one, keeping its length.
- `smoothing`: how automatic handles are placed — `cont_accel` (default, Blender 5's "Continuous Acceleration": the
  curve's acceleration is continuous across keys), `none` (Blender's classic per-key handles) or `legacy` (lampião's
  previous Hermite curves and easing defaults, for scenes made before; automatic handles only).
- `extrap`: before the first and after the last key — `constant` (default), `linear` (continues the end handle's slope,
  or the end segment for non-bezier keys) or `cycle` (same as a default `cycles` modifier).
- `mods`: modifiers in order, as in Blender:
  - `{"type": "cycles", "before": "repeat", "after": "repeat", "count_before": 0, "count_after": 0}` repeats the key
    range; modes `none`, `repeat`, `repeat_offset` (each repetition continues from where the last ended), `mirror`;
    count 0 = forever, past the count the curve's own extrapolation applies. A first `cycles` that repeats forever
    also makes automatic handles cyclic (the seam is smooth).
  - `{"type": "noise", "scale": 1, "strength": 1, "phase": 1, "offset": 0, "depth": 0, "blend": "replace"}` adds smooth
    noise over time (frames / `scale`; `phase` picks another noise; `depth` adds finer octaves); `blend` `replace`
    adds (noise − 0.5) × strength, `add`/`subtract` ± noise × strength, `multiply` value × noise × strength. Its own
    noise function: same parameters as Blender's, not the same values.
- Bezier, handles, easings, extrapolation and `cycles` match Blender 5.3 (210 sampled F-Curves in
  `tests/curves/blender.json`, from `tools/gen_blender_curves.py`, to within 0.0001).
- The camera keeps its last value between frames: a curve on `camera.lens` changes only the lens of the camera set
  in frames.jsonl (or the default camera).

#### Motion direction: spring, steps, on twos, stagger, markers

```json
"markers": {"hit": 1.25, "drop": 3.0},
"markers_from": ["beats.json", "words.json"],
"anim": [
  {"path": "objects.ball.loc", "keys": [[1, [0, 0, 2.5], "quad_in"], ["@hit", [0, 0, 0.35], "spring"], ["@hit+12", [0, 0, 1]]]},
  {"path": "objects.*.scale", "targets": ["card1", "card2", "card3"], "stagger": 3, "stagger_from": "center",
   "keys": [[1, [0, 0, 0]], [10, [1, 1, 1], "back_out"]]},
  {"path": "objects.hero.rot", "hold": 2, "keys": [[1, [0, 0, 0]], [24, [0, 0, 3.14]]]},
  {"path": "objects.clock.rot", "keys": [{"f": 1, "v": [0, 0, 0], "interp": "steps", "steps": 12}, [48, [0, 0, 6.28]]]}
]
```

- `"spring"`: a damped spring from this key to the next; `bounce` per key (0 = critically damped, no overshoot; up to
  0.95, default 0.3) sets how much it overshoots and rings. It always lands exactly on the next key (the last 15 % of
  the segment eases onto it), so it can be keyed like any other easing.
- `"steps"`: `steps` equal jumps between this key and the next (default 4) — a ticking clock, a typed counter.
- `hold` on a curve: the value is sampled every `hold` frames and held in between (`2` = animating "on twos", the
  stepped look of drawn animation); it counts from the first key.
- `targets` + a path with one `*`: the same curve on each target, each one `stagger` frames (fractional allowed) after
  the one before. `stagger_from`: `start`/`first` (default, list order), `end`/`last`, `center`, `edges`, `random`
  (`seed`). Optional `stagger_grid: [nx, ny]` computes 2D Euclidean radial stagger distances across a grid.
  `stagger` without `targets`, or a `*` without them, is a load error.
- Markers name moments in **video seconds** (frame 1 = 0 s, as audio `start` and `lipsync --start`). A key's frame may
  be `"@name"`, `"@name+6"` or `"@name-2.5"` (offset in frames). `markers_from` reads JSON files relative to the scene
  (`{"markers": {...}}` or a flat map; the scene's own names win): `lampiao beats` writes beats and onsets,
  `lampiao lipsync --markers` one marker per spoken word. An unknown marker is an error that lists the known ones.
  Marker names use letters, digits and `_` (a `+` or `-` after the name is the offset, so a name with one is refused).
- `"squash"` on an object: `{"axis": "z", "amount": 0.04, "impact": 0.06, "max": 1.6}` stretches it along its speed
  (`amount` per m/s) and squashes it on a sudden stop (`impact` per m/s of speed lost in one frame, decaying over a few
  frames), keeping its volume (the other two axes scale by 1/√s), never past `max`. It reads the object's own `loc`
  each frame (frames.jsonl or curves) and writes its `scale`.
- Write-on: a `curve_to_mesh` tube's UV v runs 0 → 1 along its length (the end cap last). A graph material with
  `"alpha_test": true` and `alpha` = `uv.y < b` draws it on as `b` goes 0 → 1:
  `"nodes": {"c": {"type": "coord"}, "u": {"type": "separate", "vector": "c.uv"}, "cut": {"type": "math", "op": "less_than", "a": "u.y", "b": 0}}, "out": {"alpha": "cut", ...}`
  with `{"path": "materials.<m>.nodes.cut.b", "keys": [[1, 0], [40, 1.02]], "interp": "linear"}`. In the raster engine
  graph alpha does not cut shadows: the hidden part still casts one (use `path`, or a light without shadows).
- Kinetic text: a `text` object with `"split": {"preset": "pop", "start": "@hit", "stagger": 2, "duration": 10,
  "from": "first", "seed": 0}` becomes an empty that parents one centered single-letter text object per visible
  character (`<name>_g0`, `<name>_g1`, …; spaces skipped), placed where that letter sits in the whole line. Each letter
  is hidden until its start and then enters: `pop` (scale 0 → 1, `back_out`), `rise` (from below, `cubic_out`), `drop`
  (from above, `bounce_out`), `flip` (rotates up from flat), `type` (appears, no motion) or `none` (just the split,
  for your own curves on `objects.<name>_g*`). Same look as the unsplit text when still (PSNR ≈ 49 dB at 480 px).
- Motion lint: `lampiao check scene.json [frames.jsonl] --anim` checks hard kinematic defects in `"issues"` (`ok: false`):
  `QUAT_FLIP`, `SWEPT_COLLISION`, `LOOP_CLOSURE`, `FOOT_SLIDING` (horizontal displacement of low/planted foot bones
  during stance), `JOINT_FLIP` (elbow/knee bend inversion relative to rest/expected bend direction), `IK_OVERREACH`
  (IK target distance exceeding bone chain length), and `EXTREMITY_JUMP` (sudden non-cut frame jump of hand/foot/object);
  and adds `"style"` notes, which never make `ok` false:
  `DEAD_HOLD` (15+ still frames with motion on both sides), `ABRUPT_START` / `ABRUPT_STOP` (rest ↔ full speed in one
  frame), `LINEAR_MOTION` (8+ frames at one constant velocity), `POP` (a one-frame jump over 5 cm and 4× its
  neighbours), `SYNCED_START` (3+ objects start on the same frame); each note carries a `hint`. Objects animated with
  `constant`, `steps` or `hold` skip the hold, pop and abrupt rules. Without frames.jsonl it checks frames 1 to the last
  curve key.
- `lampiao beats <music.wav> --out beats.json [--fps 24] [--start 0] [--min-gap 0.1] [--sensitivity 1]` (MCP `beats`):
  spectral-flux onsets (`o1`, `o2`, … with `strength`), a tempo between 60 and 200 BPM and a beat grid fitted to them
  (`b1`, `b2`, …), all as markers in video seconds (`--start` = the audio track's `start`), plus `beat_frames` with `--fps`.

### drivers

`"drivers"` in `scene.json` evaluates safe mathematical expressions per frame (no I/O) after frame deltas and physics,
and before constraints:

```json
"drivers": [
  {"path": "objects.orb.loc.z", "expr": "0.35 + max(0, x) * 0.5", "vars": {"x": "objects.ctrl.loc.x"}},
  {"path": "objects.face.morph.smile", "expr": "clamp(sin(t * pi), 0, 1)"},
  {"path": "materials.orb.emit_k", "expr": "z > 0.5 ? 3.0 : 0.0", "vars": {"z": "objects.orb.loc.z"}}
]
```

- `path`: `objects.<name|idx>.{loc,rot,scale}.{x,y,z}`, `objects.<name|idx>.{energy,emit_k,path_offset,hide}`,
  `objects.<name|idx>.morph.<key>` (shape-key drivers), `objects.<name|idx>.bones.<bone>.{rot,loc}.{x,y,z}`,
  `materials.<name>.{rough,alpha,emit_k}`, `materials.<name>.base.{r,g,b}`.
- `vars`: map of identifier → readable property path (same paths plus `t`/`time` and `f`/`frame`).
- `expr`: arithmetic (`+ - * / % ^`), comparisons (`< <= > >= == !=`), ternary (`c ? a : b`), constants (`pi`, `tau`, `e`, `t`, `frame`),
  and functions (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `abs`, `sqrt`, `pow`, `exp`, `log`, `floor`, `ceil`,
  `round`, `fract`, `sign`, `min`, `max`, `clamp`, `mix`/`lerp`, `step`, `smoothstep`, `rad`, `deg`, `noise`).
  `noise(x)` / `noise(x, seed)` is smooth 1D gradient noise in [-1, 1] (0 at integer `x`, deterministic): `noise(t * 1.5, 3) * 0.02`
  sways a camera or a lamp without a visible period.

### params (named parameters)

Change one number and every size that depends on it follows. `params` holds names; any string in the scene that
starts with `=` is an expression, replaced by its value when the scene is read (before anything else sees it).
Expressions are active only in a scene that has a `params` block (even `{}`), and never inside `props`; a scene without
one reads exactly as before:

```json
{"params": {"R": 0.054, "LEN": 1.02, "W": "=LEN * 0.36", "SIZE": [1, 0.6, 0.1], "N": 48},
 "objects": [{"name": "wheel", "kind": "mesh", "mesh": {"prim": "cyl", "r": "=R", "h": "=R * 0.9", "v": "=N"},
              "loc": ["=LEN * 0.34", "=W * 0.55", "=R"], "rot": ["=rad(90)", 0, 0], "mat": "rubber"},
             {"name": "deck", "kind": "mesh", "mesh": {"prim": "box", "size": "=SIZE"}, "mat": "wood"}]}
```

- A parameter is a number, an expression (`"=..."`) over the other parameters in any order, or any other JSON
  value (an array, a plain string), which only `"=NAME"` takes whole.
- Expressions use the driver syntax and functions (`drivers` above; `pi`, `tau`, `e`); a whole result is written as
  an integer, so counts (`v`, `segs`, `count`) take expressions too.
- An unknown name or function, a cycle, or a non-numeric parameter inside arithmetic is an error naming the place
  (`objects[0].loc[1]: "=R": unknown parameter R`). Strings that do not start with `=` are never touched.
- Only `scene.json` is read this way (not `frames.jsonl`). The file keeps its `"=expr"` strings: `edit-scene` and
  `stage` write them back as they are, and the evaluated numbers exist only while a command runs.

### Matching a photo

`lampiao camera-match points.json --out cam.jsonl` fits a perspective camera without roll and writes one
frame ready for `lampiao render scene.json cam.jsonl --out preview`. In `points.json`, measure `px` from the
top-left corner of the image, with x increasing right and y down. Use world coordinates for `world`.
Pass `--image photo.jpg` to take the dimensions from the photo.

```json
{
  "width": 1280, "height": 720,
  "points": [
    {"px": [320, 600], "world": [-1, 0, 0.25]},
    {"px": [960, 600], "world": [1, 0, 0.25]},
    {"px": [320, 120], "world": [-1, 0, 1.75]},
    {"px": [960, 120], "world": [1, 0, 1.75]},
    {"px": [384, 552], "world": [-1, 1, 0.25]},
    {"px": [896, 168], "world": [1, 1, 1.75]}
  ]
}
```

This example gives a 36 mm lens and a camera at `[0, -4, 1]` facing +Y. Use at least four distinct points
spread across the subject. A single line cannot constrain the pose. For an unknown focal length, prefer six or
more marks at different depths. If known, pass `--lens 36` in millimetres for a 36 mm sensor along the longer
image side. The report lists the error for each point. Points behind the camera have no projection and are
excluded from `rms_px` and `max_px`. Both fields are null if no points project.

### shot (camera moves)

`lampiao shot shots.json --out frames.jsonl [--into frames.jsonl]` (MCP `shot`) writes a camera track from named moves,
one `{"f", "cam"}` line per frame; `--into` puts the `cam` into an existing file's frames (others added, sorted by `f`).

```json
{"fps": 24, "start": 1, "shots": [
  {"kind": "dolly", "frames": 48, "from": [0, -6, 1.6], "to": [0, -3, 1.4], "target": [0, 0, 1.2], "lens": 35},
  {"kind": "orbit", "frames": 96, "center": [0, 0, 1.2], "radius": 4, "height": 0.4, "start_deg": -90, "sweep_deg": 120},
  {"kind": "handheld", "frames": 48, "pos": [2, -3, 1.6], "target": [0, 0, 1.3], "shake": {"amp": 0.03, "seed": 7}},
  {"kind": "dolly_zoom", "frames": 72, "from": [0, -8, 1.5], "to": [0, -2.5, 1.5], "target": [0, 0, 1.5], "lens": 24}
]}
```

- `static` (`pos`, `target`); `dolly` (`from` → `to`, aim at `target`, `target_to` to move the aim); `orbit` (`center`,
  `radius`, `height` above the center, `start_deg`, `sweep_deg` counter-clockwise from above, default 90; `from` gives
  radius/angle/height when they are omitted); `handheld` (`pos`/`target`, or `from`/`to` for a walking handheld, with a
  default shake of 2 cm at 0.8 Hz); `dolly_zoom` (dolly while the lens follows the distance to `target`, so the subject
  keeps its size: dolly in = zoom out).
- Every shot: `frames`, `lens` (50) and `lens_to` (a zoom; not with `dolly_zoom`), `ease` (`linear`, `in`, `out`,
  `in_out` default, `smooth`, `elastic_in`, `elastic_out`, `elastic_in_out`, `back_in`, `back_out`, `back_in_out`,
  `ramp` with optional `ramp` fraction `r` default `0.14`), `fstop`/`focus`, `shake` (`amp` m, `freq` Hz, `rot` m of aim drift = 2 × amp, `seed`).
  Shots follow each other from `start`; the same file always gives the same frames.

### object

Common fields: `name`, `kind`, `parent` (index of another object), `loc`, `rot`, `scale`, `hide`, `variations` (map of named `VariationSpec` states overriding `loc`, `rot`, `scale`, `mat`, `hide`, `body`, `emit_k`, `morph`, `bones`), `variation` (initial active variation name; switchable per frame via `Delta.variation` or `anim` `objects.<name>.variation`; `""` resets to base), `constraints` (list of constraints evaluated after parenting in topological order: `copy_location`, `copy_rotation`, `copy_scale`, `copy_transforms`, `limit_location`, `limit_rotation`, `limit_scale`, `limit_distance`, `track_to`, `damped_track`, `locked_track` (`track_axis` default `+y`, `lock_axis` default `+z`: turns only around the locked local axis), `follow_path`, `child_of` (optional `inverse`: 16 floats, column-major — Blender's "Set Inverse" matrix; world = target · inverse · local), `floor`, `clamp_to`, `stretch_to`).
The object's index in the list is the id used in `frames.jsonl`.

| `kind` | fields |
|---|---|
| `empty` | — (group / pivot) |
| `mesh` | `mesh`: `{"prim":"box","size":[x,y,z]}` · `{"prim":"plane","size":[x,y]}` · `{"prim":"cyl","r":..,"r2":..,"h":..,"v":12}` · `{"prim":"sphere","r":..,"segs":24}` · `{"prim":"quadsphere","r":..,"segs":8}` (Blender 5.3's Quad Sphere: a cube projected onto the sphere, all quads, no pole fans) · `{"prim":"raw","path":"meshes/x.bin"}` (raw mesh: u32 nv, u32 ni, nv×(pos3,nrm3,uv2) f32, ni×u32, little-endian; UV origin top); `{"prim":"obj","path":"chair.obj"}` · `{"prim":"ply","path":..}` · `{"prim":"stl","path":..}` (files, below); `mat`; `modifiers` (below) |
| `glb` | `path` (`.glb`/`.gltf`, or a USD stage `.usda`/`.usdc`/`.usdz`: its `Skeleton`s become the rig, meshes bound to them are skinned by `primvars:skel:jointIndices`/`jointWeights`, and each `SkelAnimation` reached through `skel:animationSource` is an animation named after its prim, time codes ÷ `timeCodesPerSecond`); `anim` (name or index of file animation: skeleton/skin and node animation), `anim_speed` (1), `anim_offset` (s), `anim_loop` (true); `nla` (list of NLA strips `{"action", "start", "end", "speed", "repeat", "blend_in", "blend_out", "influence", "blend": "replace"|"add"}`; `start`/`end` accept seconds or relative timeline expressions `"+=0.5"`, `"-=0.2"`, `"<"`, `">"`, `"<+0.5"`, `">-0.2"`); `ik` (list of IK chains `{"bone", "target"|[x,y,z], "target_obj"|idx, "pole"|[x,y,z], "pole_obj"|idx, "chain_len": 2, "influence": 1, "stretch": false}`: 2-bone analytic for `chain_len == 2`, FABRIK for `>= 3`); `retarget` (`{"from": "other.glb" | "mocap.bvh", "anim": .., "preset": "auto"|"mixamo"|"vrm", "map": {"dst": "src"}}` with rest-pose compensation; a BVH is Y-up, Euler channels in their listed order, its root resting at the first frame's position, and root motion scaled by the ratio of skeleton sizes, so centimeter mocap drives a meter rig); `flame`: `[bright0, bright1, height0, height1]` makes the light-and-high part of the texture become emission (painted flame) with strength `emit_k`; `ragdoll` (`{"bones": [..] (default: every skinned joint), "radius": 0.04, "mass": 1 (kg per bone), "friction": 0.8, "limit": rad, "ground": z, "self_collide": false, "follow": {"strength": 1 | [[t, s], ...], "halflife": 0.05}}`: each bone becomes a capsule from its head to its children's heads, joined to its nearest simulated ancestor by a spherical joint (`limit` ± about each axis), colliding with `passive` rigid bodies and the `ground` plane; `follow` pulls the bones towards the animated pose, so keying `strength` 1→0 lets an animated character collapse; without `follow` the skeleton is limp from the first frame; the bones live in world space while the object — its parents, constraints, frames.jsonl changes and rigid simulation included, drivers not — moves: a followed ragdoll is carried along, a limp one stays where it fell). Materials: base color/normal/metal-roughness textures, the occlusion texture on the first UV set (raster: it darkens the sky and bounce light, never direct light; path traces real occlusion and ignores it; separate maps are packed into the R channel of the metal-roughness map), emission (with `KHR_materials_emissive_strength`), `BLEND`, and `MASK` as alpha test with a fixed 0.5 cutoff (`alphaCutoff` is not read) |
| `light` | `type` POINT/SPOT/SUN/AREA, `energy` (W), `color`, `size`, `size_y` (AREA rect/ellipse), `shape` (`square`/`rect`/`disk`/`ellipse`, AREA), `spread` (beam angle in rad, AREA), `visible` (AREA visible to camera and reflections in `path`), `spot` (total angle, rad), `blend`, `shadow` — calibrated against reference (1/(d²+r²) falloff, area = lambertian emitter P/π); emissive meshes are also importance-sampled with NEE + MIS in `path` |
| `fog` | volumetric fog box: `size`, `dens` [min, max] (extinction; homogeneous when equal, 3D fbm noise when different), `col` (scattering albedo; absorption is `(1 − col) · d`), `aniso` (Henyey-Greenstein g), `noise` (fbm scale), `emit` (optional volumetric emission `[r, g, b]` per meter); works in both `raster` (ray-march) and `path` (delta/ratio tracking, multiple scattering, NEE through volumes) |
| `text` | `body`, `size` (height in m), `font` (.ttf), `align_x` LEFT/CENTER/RIGHT, `align_y`, `mat` — plane with the letters, facing +Z |
| `grass` | grass blades in a rectangle: `size` [x,y], `count`, `length`, `radius`, `mat`, `seed` |
| `rain` | rain: `drops` = list of `[x, y, z0, height, speed]`; each drop falls over frame time; `mat` |
| `instance` | copy of another object (instance): `of` (index of a previous object), `grid` (`[nx,ny,nz]`), `spacing` (m between copies, centered on object origin), `jitter` (m), `spin` (rad), `seed` — mesh is one, copies are GPU matrices at prototype position (`loc/rot/scale` and parents, on load); origin may have `hide: true` and serve only as prototype |
| `curve` | 3D Bezier/polyline path: `points` (list of `[x, y, z]` or `{"co": [x,y,z], "left": .., "right": .., "tilt": 0, "radius": 1}`), `cyclic` (false), `resolution` (24), optional `trim` (`[start, end]` in `[0, 1]`, default `[0, 1]`, animatable per frame via `Delta.trim` or `anim` `trim`/`trim_start`/`trim_end` for GPU write-on strokes), optional `widths` (`[[t_0_to_1, radius_scale], ...]` smoothly interpolated along arc length), and optional tube rendering fields `radius` (m; when `radius`, `mat`, `widths`, or `trim` is set, swept directly on GPU), `sides` (12), `steps`, `caps` (true), `miter_scale`, `mat` — also arc-length parametrised target for `follow_path` / `clamp_to` |
| `particles` | deterministic CPU particle system rendered via GPU instancing: `count`, `start`, `end`, `lifetime`, `emit_size`, `vel`, `vel_rand`, `gravity`, `wind`, `turbulence`, `vortex`, `drag`, `floor_z`, `bounce`, `size`, `of` (optional prototype object index), `mat`, `seed`, `cache` (`.lptc` from `lampiao bake-sim`) |
| `hair` | guided locks (below), or multi-segment tapered hair/fur ribbons: `size` [x,y], `count`, `length`, `radius`, `segments` (5), `curl`, `droop`, `mat`, `seed` |

**Guided hair.** A nonempty `guides` array switches a hair object to closed volumetric locks. Each control point is `[x,y,z,half_width]` in local units. Parent the object to the head and place its origin at the root for secondary rotation. For example, a single tapered lock can use

```json
{"name":"fringe","kind":"hair","loc":[0,0,0.4],"mat":"brown",
 "guides":[[[0,0,0,0.03],[0.04,-0.17,-0.02,0.07],[0.11,-0.27,-0.18,0.003]]],
 "flatness":0.42,"twist":0.28,"guide_normal":[0,-1,1],"segments":18}
```

`guide_normal` orients the thin axis at the root. The frame follows the tangent and `twist` rotates it along the curve in radians. Thickness is half-width times `flatness` (0.04–1). The tessellator samples 3–48 segments per guide (default 5), up to 1,024 guides with 128 control points each. Consecutive duplicates and invalid widths are skipped. At least one guide needs two distinct valid points. Omit `guides` for the scattered ribbon mode.

Modifiers (`mesh` objects): `"modifiers": [ {...}, ... ]`, applied in list order at load, in the object's local space,
like Blender's modifier stack. Parameters and defaults are Blender's; angles in radians.

| `type` | fields (defaults) |
|---|---|
| `mirror` | `axis` ([true,false,false]: X, then Y, then Z), `merge` (true), `merge_dist` (0.001 m) — welds what lies on the mirror plane |
| `array` | `count` (2), `relative` ([1,0,0], × size of the mesh's bounding box), `constant` ([0,0,0] m), `merge` (false), `merge_dist` (0.01) — merge welds across the whole result (not only between neighbouring copies) and keeps one of each pair of walls that end up on the same vertices |
| `solidify` | `thickness` (0.01 m), `offset` (-1 = inward, against the normals; 0 centered; 1 outward), `even` (false: keep thickness at corners), `rim` (true: close open borders) |
| `weld` | `distance` (0.001 m) — merge by distance; closes the seams and poles of `sphere`/`cyl` |
| `triangulate` | `min_vertices` (4) |
| `smooth_by_angle` | `angle` (0.5236 = 30°) — smooth shading, with sharp edges where faces meet at more than `angle` |
| `subdivision` | `levels` (1; up to 8; result capped at 16M faces), `simple` (false: Catmull-Clark; true: only splits faces), `limit` (true: vertices on the limit surface), `use_creases` (true), `boundary_smooth` (`"all"` or `"preserve_corners"`), `uv_smooth` (`"preserve_boundaries"`: smooth inside UV islands, linear on their borders; `"none"`: linear), `quality` (3, 1–10) |
| `displace` | `material` (required: a material whose node graph links `out.height`), `strength` (1), `midlevel` (0.5), `direction` (`"normal"`, `"x"`, `"y"`, `"z"`), `adaptive_levels` (0; >0 subdivides via Catmull-Clark before displacing — true displacement) — moves each vertex by (height − midlevel) × strength |
| `crease` | `weight` (1), `angle` (0.5236) — lampião extension: sets the edge crease (0..1, Blender's edge crease) on edges where faces meet at more than `angle`, for a later `subdivision` |
| `bevel` | `width` (0.1 m), `segments` (1), `profile` (0.5: 0.25 flat, 0.5 circular, <0.25 concave), `angle` (0.5236 rad / 30°; 0 = all manifold edges), `clamp_overlap` (true), `smooth` (default true if `segments > 1`) — edge bevel with superellipse profile and manifold corner fill |
| `decimate` | `ratio` (0.5, 0.01..1) — Garland-Heckbert QEM edge-collapse decimation preserving open boundaries |
| `boolean` | `op` (`"difference"`, `"union"`, `"intersect"`), `mesh` (primitive), `loc`, `rot`, `scale` — f64 BSP CSG |
| `screw` | `angle` (2π), `steps` (16), `screw_offset` (0), `axis` (`"x"`/`"y"`/`"z"`) — lathe / helical revolution |
| `remesh` | `voxel_size` (0.1 m), `smooth` (true), `target_faces` (optional: about this many faces; the voxel size comes from the surface area, then one pass corrects it — within ~10 % from 1000 faces, coarser grids step in ~20 % jumps; the grid stops at 64 cells per axis) — Surface Nets voxel remesh over signed distance field |
| `shrinkwrap` | `mesh` (primitive), `loc`, `rot`, `scale`, `offset` (0) — project vertices onto closest target surface |
| `lattice` | `res` (`[2,2,2]`), `offsets` (list of `[dx,dy,dz]` control displacements) — trilinear FFD deformation |
| `curve` | `points` (Bezier/polyline points), `cyclic` (false), `axis` (`"x"`/`"y"`/`"z"`) — deform mesh along curve |
| `skin` | `radius` (0.05 m) — wrap mesh edges into square tubes |
| `tube_graph` | `radius` (0.05 m), `radii` (per vertex), `blend` (0.02 m), `voxel_size` (0.02 m), `smooth` (true), `points` + `edges` (inline graph replacing the mesh) — the edges become one watertight, branching quad surface: a smooth union of round cones (radius from `radii[a]` to `radii[b]`), fused at junctions by `blend`, polygonized with Surface Nets (≤160 cells per axis) ; `method: "rings"` builds it explicitly instead — `sides` (12, even) quads around each chain of edges, frames parallel-transported along it (no twist), rounded quad caps on free ends, and at each branch point the convex hull of the incoming rings (all on one sphere; nearly flat triangle pairs become quads); tubes narrow into a junction whose branches are too close in angle for their radius (warned)|
| `uv_unwrap` | `angle` (1.1519 rad = 66°), `margin` (0.02), `method` (`"planar"` default, `"lscm"`) — Smart UV Project chart segmentation (respecting seams) + shelf packing in `[0,1]²`; `lscm` flattens each chart with a Least Squares Conformal Map (angle-preserving, scaled to the chart's 3D area, never mirrored) instead of projecting it |
| `nodes` | `nodes` (map of node name → `{"type": ...}`), `out` (output node name) — CPU Geometry Nodes graph supporting `input`, `cube`, `grid`, `cylinder`, `uv_sphere`, `icosphere`, `transform`, `set_position` (with 3D fbm noise), `join`, `subdivide`, `extrude`, `inset`, `delete`, `set_shade_smooth`, `boolean`, `volume_remesh`, `store_named_attribute`, `distribute_points_on_faces` (Poisson-disc `min_dist`), `instance_on_points`, `curve_line`, `curve_circle`, `curve_spiral`, `curve_to_mesh` (with optional `trim`: `[start, end]` in `[0, 1]`, `widths`: `[[t_0_to_1, radius_scale], ...]` smooth variable radius profile, and `miter_scale`: the Blender 5.3 miter — at bends the section stretches along the bisector by `min(√(2/(1+cos turn)), limit)` to keep tube width visually constant; omitted = old behavior), `repeat`, and (ideas from Sverchok, own code) `voronoi_fracture` (`geometry`, `cells` 8, `seed`, `gap` m, `explode` fraction, `inner_mat` slot of the cut faces; closed input), `relax_points` (`points`, `mesh`, `iterations` 4: Lloyd relaxation, evenly spread points that stay on the surface), `points_to_mesh` (`points`, `radius`, `segments`), `curve_catenary` (`start`, `end`, `length` or `slack` 1.1 × the distance, `resolution`: a cable hanging under gravity), `curve_fillet` (`points`, `radius`, `cyclic`: a polyline with rounded corners), `curve_hobby` (`points`, `cyclic`: John Hobby's smooth curve through the points, solved in their best-fit plane), `dual_mesh` (`geometry`: a vertex per face, a face per inner vertex) and `wireframe` (`geometry`, `radius` 0.02, `sides` 6, `joints` true: a printable lattice of struts) |
| `cloth` | `steps` (30), `dt`, `gravity` (1), `wind`, `stiffness` (0.85), `pin_y_above`, `pin_z_above`, `floor_z`, `collider_sphere` (`[cx,cy,cz,r]`) — deterministic XPBD cloth simulation |
| `soft_body` | `steps` (30), `dt`, `gravity` (1), `stiffness` (0.5), `floor_z` (0) — deterministic XPBD shape-matching soft body |
| `smoke` | `size`, `res` (16), `steps` (30), `buoyancy` (2.5), `threshold` (0.2) — 3D Eulerian smoke/fire grid extracted as isosurface |
| `liquid` | `size`, `count` (80), `steps` (30), `res` (16) — deterministic SPH liquid particles reconstructed via Surface Nets |

```json
{"name": "stairs", "kind": "mesh", "mesh": {"prim": "box", "size": [0.5, 1.2, 0.25]}, "mat": "red",
 "modifiers": [{"type": "array", "count": 5, "constant": [0, 0, 0.25]}]}
```
Before the stack the mesh is welded at 0.00001 m, so `sphere` and `cyl` are closed like Blender's primitives (an
object without modifiers is not touched). Primitives are centered on the origin, so `mirror` alone overlaps them:
combine with `array` or use a `raw` mesh. Vertex counts, face counts and bounds match Blender 5 for the cases in the
unit test `matches_blender`. Generated texture coordinates follow the source vertex (copies repeat the texture
space of the original). Modifiers are static (evaluated once at load) and do not change the physics collider.
Unknown fields in a modifier are an error.

`subdivision` follows the OpenSubdiv rules Blender uses: crease weight `c` becomes sharpness 10·c² (1 = never
smoothed), sharpness drops by one per level, borders and non-manifold edges stay sharp, and loose vertices are kept.
With `limit` the result is what Blender evaluates at `quality` (isolation level): crease sharpness left after that
level is dropped and a border vertex with a single face stops at its `quality`-level position. Vertex counts, face
counts, bounds and mean radius match Blender 5 for 21 cases (levels 1–4, simple, creases, plane borders, cylinder),
every vertex of an L-shaped grid and the UVs of a grid in both `uv_smooth` modes (unit tests in `src/subdiv.rs`).
Extra levels up to `quality` are computed only when they change the result (leftover semi-sharp creases or a
single-face border corner), and count towards the size limit. Shading follows the faces: a `box` has flat
faces, so add `smooth_by_angle` after `subdivision` for a smooth result. Sharp/seam flags and bevel weights pass to
the split edges; vertex groups and generated coordinates are interpolated linearly. Not in yet: vertex creases,
`uv_smooth` modes other than the two above, adaptive (per-camera) subdivision.

`displace` evaluates the material's `height` graph once per vertex on the GPU, with the same generated WGSL the
two engines use, so it agrees with that material's relief. The graph sees object space: `coord.generated`,
`coord.object` and `coord.position` (both the vertex position in the object), `coord.uv` (the vertex's first
corner), `coord.normal` and `coord.incoming` (the angle-weighted vertex normal), `time` 0; `image` nodes sample the
material's textures at full resolution. One value per welded vertex, so UV seams and flat faces do not crack. The
displacement material does not need to be the object's own (a separate material avoids doubling the relief); use
`subdivision` first for enough vertices. Geometry math (vertex normals, midlevel, strength, direction) matches
Blender 5's Displace modifier with no texture (height 1); graph values match the GPU only, so displaced geometry may
differ in the last bits across GPUs. A missing material or one without `out.height` is an error.

```json
{"name": "pebble", "kind": "mesh", "mesh": {"prim": "box", "size": [1, 1, 0.6]}, "mat": "stone",
 "modifiers": [{"type": "crease", "weight": 0.5}, {"type": "subdivision", "levels": 2}, {"type": "smooth_by_angle"}]}
```

Imported files (`prim` `obj`, `ply`, `stl`, `usda`, `fbx`; optional `up`: `"y"` or `"z"`, default `"y"` for OBJ/USDA/FBX and `"z"` for PLY/STL).
`prim: "glb"` (`{"prim": "glb", "path": "part.glb"}`, also `.gltf`/USD) takes every mesh of a glTF as one editable
mesh (Z up like `kind: "glb"`, the file's materials unless the object sets `mat`; modifiers apply; skins and
animations are left out — use `kind: "glb"` for those).

**GeoFunc programs** (`prim: "geofunc"`): `{"prim": "geofunc", "path": "skateboard.py", "params": {"RADIUS": 0.08}}`
runs a [GeoFunc](https://github.com/dyfcalid/code-any-shape) program (the `gf.*` geometry language that
Code-Any-Shape writes from one image) through the `geofunc` runtime (`pip install geofunc`; Blender 5.0.1, Linux
x86-64; `LAMPIAO_GEOFUNC` names another command) and uses the GLB it builds, like `prim: "glb"`. `params` replaces the
program's module-level constants (`RADIUS = .054` → `RADIUS = 0.08`; arrays become tuples; values may be `"=expr"`
over the scene's `params`) — only constants assigned on one line, else an error says which. The GLB is cached in
`<tmp>/lampiao_geofunc_cache/` by program text, so the runtime runs once per version; a `{"ev":"geofunc"}` line
reports each build. Without the runtime the error says how to install it, or to build the GLB elsewhere (`geofunc run
x.py -o x.glb`, the Code-Any-Shape demo) and use `prim: "glb"`. `lampiao compare part.py ref.glb` scores a program
against a mesh.
**Geometry Script programs** (`prim: "geometry_script"`): `{"prim": "geometry_script", "path": "tree.py", "tree":
"Cube Tree", "params": {"size": [1, 2, 0.5]}}` runs a [Geometry Script](https://github.com/carson-katri/geometry-script)
program (Python functions decorated with `@tree` that become Geometry Nodes trees) in Blender 5.2+ with that extension
installed (`BLENDER_BIN`, else `blender`; `LAMPIAO_GEOMETRY_SCRIPT` may name a folder holding the `geometry_script`
package instead). The tree (`tree`, else the last one the program built) goes on an empty mesh as a modifier, its inputs
are set from `params` by socket name (case and spaces ignored; an unknown name is an error listing the inputs), and the
applied result is exported to a GLB cached in `<tmp>/lampiao_geometry_script_cache/` by program text, tree, params and
Blender; a `{"ev":"geometry_script"}` line reports each build. The other way, `lampiao export-geonodes scene.json
--object NAME --out tree.py` (MCP `export_geonodes`) writes an object's `nodes` modifier as a Geometry Script program, so
the graph opens in Blender as editable nodes; its JSON lists `warnings` for each approximation (Blender's noise is not
Lampião's, scatter density is per m², nodes without a Blender counterpart pass their input through, and computed curves
become poly curve objects read with *Object Info*). The program is ordinary Python running with Blender's full access
(not sandboxed, not confined to the write roots): load only programs you trust. A `lampiao mcp --read-only` server
refuses to build one (a build already in the cache is still read).
USD (`prim: "usda"`, a `.usda` layer or a `.usdz` package) is composed before reading: `subLayers` (earlier =
stronger), `references`/`payload` (`@file.usda@</Prim>`, `@file.usda@` = its `defaultPrim`, internal `</Prim>`;
paths inside are remapped under the referencing prim), `inherits`/`specializes`, and the selected `variants` of each
`variantSet`, strongest first (local, inherits, variants, references). `over` only adds opinions, `class` prims are
skipped, as are `active = false` and `visibility = "invisible"`. Every `Mesh` is read in world space from its
`xformOpOrder` (translate, scale, rotateX/Y/Z and the Euler orders, orient, transform, `!invert!`,
`!resetXformStack!`), with `primvars:st` (vertex/face-varying, indexed), `normals`, `orientation`, and
`material:binding` to a `UsdPreviewSurface` (diffuseColor — or a `UsdUVTexture` file —, roughness, metallic,
emissiveColor, opacity). A time-sampled attribute takes its first sample. When the root layer declares `upAxis`
(and `metersPerUnit`), those win over `up`. Binary crate files (`.usdc`, also inside `.usdz`, any layer of the
stack) read into the same model as text (crate 0.4–0.10: LZ4, compressed integer/float arrays, list ops, time
samples). Not read:
UsdSkel skinning/animation on a mesh prim (it stays in bind pose, with a warning: load the file as `kind: "glb"` to
skin and animate it) and gprims other than `Mesh` (warned).
`GeomSubset` children (`elementType = "face"`, family `materialBind`) bind their `indices` faces to their own
material; a reference to a prim that exists only through its ancestors' arcs is found by expanding them first.
Patch retopology: `{"prim": "patch", "curves": [c0, c1, c2, c3], "u": 16, "v": 16}` builds a `u`×`v` quad grid (a
Coons patch) from four boundary polylines that go around a loop (`c0` corner 00→10, `c1` 10→11, `c2` 11→01, `c3`
01→00; resampled by arc length; corners must meet). Add `{"type": "shrinkwrap", "mesh": {"prim": "obj", "path":
"scan.obj"}}` to land the patch on a dense reference surface — `shrinkwrap` and `boolean` take a mesh file
(`obj`/`ply`/`stl`/`usda`/`fbx`/`raw`, path relative to the scene) as well as a primitive.
CLI baking: `lampiao bake <scene.json> --object <name|idx> --pass <albedo|normal|ao|rough|emit> [--size N] --out <img.png>` bakes the evaluated mesh into UV space with 4px island margin dilation.
does. OBJ: Y-up is turned into Z-up in the mesh (Blender does it in the object rotation); vertices follow the file's
indexing; with any `vn` in the file the file normals are used (sharp where they differ; a corner without `vn` takes
the face normal), otherwise `s` groups choose smooth/flat;
`usemtl` sets the face material. Without the object's `mat` the MTL materials are used (`Kd` base, 0.8 if absent;
roughness `Pr`, else 1 − √(Ns/1000), and without `Ns` 0 for `illum 2` and 1 otherwise; metallic `Pm`, else 1 for
`illum` 3–8; alpha `d`; emission `Ke`; `map_Kd` as base color, `map_Bump`/`bump`/`norm` as a normal map, like Blender,
at strength 1 (`-bm` is ignored); texture paths are relative to the MTL, `\` works as a separator, PNG and JPEG only);
`mtllib` takes the whole line as one name (spaces allowed), else each word. Faces with no `usemtl` take the scene's
default material; a `usemtl` name missing from the MTL gets Blender's default (0.8 gray, roughness 1). With `mat` set, it covers the whole
mesh. PLY (ascii, binary little/big endian): vertices as in the file (not welded), `nx ny nz` give smooth shading
with those normals, otherwise flat; UV from `s t`, `u v` or `texture_u texture_v`. STL (ascii or binary): vertices
welded by exact position, flat faces, no UV. Vertex counts, face sizes, positions, UVs, normals and MTL values match
Blender 5.3's importers (unit tests in `src/import.rs`). A missing or broken mesh file is a load error (with the line
for OBJ); a missing MTL or texture, unsupported maps (`map_Ks`, `map_Ns`, `map_d`, …) and PLY vertex colors are
`warn` events. Not in yet: vertex colors, texture options (`-s`, `-o`), separate objects per OBJ `o`, physics
colliders from the file mesh (use `rigid.size`/`radius`).

```json
{"name": "chair", "kind": "mesh", "mesh": {"prim": "obj", "path": "models/chair.obj"},
 "modifiers": [{"type": "subdivision", "levels": 1}]}
```

Ray visibility, common to any object:
`"vis": {"cam": true, "shadow": true, "diffuse": true, "glossy": true}` — `cam: false` hides from camera (object
still casts shadow), `shadow: false` casts no shadow, `diffuse`/`glossy: false` = object receives no diffuse/specular
light (sky and emission only).

Physics: any parentless object can have `"rigid": {"type": "active"|"passive"|"kinematic", "size": [x,y,z] | "radius": r,
"center": [..], "bounce": 0.35, "friction": 0.5, "mass": 1, "vel": [..], "spin": [..]}`. Without `size`/`radius` uses the
mesh primitive (box, plane, sphere, cylinder). `kinematic` bodies follow their `frames.jsonl`/`anim` transform and push
active bodies. Top-level `"joints": [{"type": "fixed"|"revolute"|"spherical"|"prismatic", "a": i, "b": j, "anchor_a": [..],
"anchor_b": [..], "axis": [0,0,1], "limits": [min,max], "motor": {..}}]` links pairs of rigid bodies (with self-collision disabled between
the pair). `motor` is a force-based position motor: `{"target": 0.5 | [x,y,z] | [[t, v], ...] | [[t, x, y, z], ...],
"stiffness": 1000 (N·m/rad, N/m on prismatic), "damping": 10, "max_force": ..}` — a revolute angle (rad), a prismatic
offset (m) or a spherical joint's three angles, with the target keyed in seconds (linear between keys).
Powered ragdolls: `"rigid": {"type": "active", "follow": {"strength": 1 | [[t, s], ...], "halflife": 0.05}}` pulls the
body towards its `frames.jsonl`/`anim` pose every substep (velocity blend; the pose error halves every `halflife` s,
the animation's own velocity is fed forward), still colliding: `strength` 1 tracks the animation, 0 is a limp body,
and keying it 1→0 hands an animated body over to physics. Simulation (rapier3d) is pre-calculated on load for all `frames.jsonl` frames, so `--only`/`--every` give the
same result. Active bodies ignore `loc`/`rot` from frames (unless `follow` uses them as targets).

GLB: Y-up is converted to Z-up; to "rest on the floor at height H", use a parent `empty` with `scale` and `loc`.

### Weather, Sky Ephemeris & Clouds, Rain-Skin, Lightning, Precipitation & Weather Audio

All weather systems are 100% procedural, deterministic by `seed`, and require zero external assets (adapted to Lampião's +Z-up convention from AllWeatherJS, MIT):

* **Solar ephemeris & procedural sky clouds (`world.sky`)**:
  * Optional `hour` (0..24 local solar time), `day` (1..365, default 225), `latitude` (-90..90°, default 39), and `north` (degrees clockwise, default 0) compute physical sun direction automatically (overriding `sun_elevation`/`sun_rotation`).
  * Optional `clouds`: `{"coverage": 0.65, "seed": 1, "flow": [0,0,0], "base_height": 380, "depth": 478, "rainfall": 0, "snowfall": 0, "rainbow": 0, "cirrus": 0.35, "steps": 20, "flash_pos": [x,y,z], "flash_charge": 0, "flash_return": 0, "flash_afterglow": 0}` composites Nubis-style volumetric clouds, 3-lobe scattering, high cirrus ice veil, lunar disc, primary rainbow (~42° antisolar), and internal cloud lightning glow directly into the HDR sky map (works in both `raster` and `path` via IBL and 2D CDF).
* **Analytic exponential aerial perspective (`world.air`)**:
  * `{"base": 0, "aerosol": 0.00018, "low": 0.004, "low_height": 38, "aerosol_height": 1350, "horizon": [0.42, 0.56, 0.78], "wet_ext": 0}` applies closed-form O(1) exponential distance/altitude haze in both `raster` (`fog.wgsl`) and `path` (`pt.wgsl`), complementing local volumetric `kind: "fog"` boxes.
* **Dielectric wet film & capillary microdroplets (`Material.rain_skin`)**:
  * `rain_skin` (0..1) darkens porous surfaces, adds a smooth dielectric water coat, and renders anti-aliased procedural microdroplets with curved bead normals and distance LOD in both engines. `rain_skin_scale` (default 1.0) sets metres per UV unit; `weather_wet` (0..1) lets `world.weather` moisture modulate `rain_skin` dynamically; `frames.jsonl` `mat.<name>.rain_skin` animates it per frame.
* **Procedural branching lightning (`kind: "lightning"`)**:
  * `{"kind": "lightning", "from": [x,y,z], "to": [x,y,z], "height": 60, "seed": 1, "strike_id": 0, "radius": 0.08, "time_start": 0.1, "strength": 1.0, "color": [0.72, 0.84, 1.0], "emit": 45, "light_energy": 60000, "max_segments": 600}`. Generates a 4-level midpoint-displacement branching channel with stepped-leader progression (`0.116 s`), multi-return-stroke flicker, cloud afterglow, and optional dynamic flash point light.
* **Precipitation v2 (`kind: "precipitation"`)**:
  * `{"kind": "precipitation", "rain": 0.8, "snow": 0.0, "wind": [3.0, -1.0], "gust": 1.0, "seed": 1, "quality": "low"|"medium"|"high", "radius": 14, "above": 10, "below": 6, "exposure": 0.015, "drop_diameters": [0.001, 0.0035], "wetness": 0.8, "collide": true, "splashes": true}`. Camera-anchored toroidal volume with Atlas et al. fall speeds, shutter-aligned streaks, fluttering snowflakes, and XY-BVH collision against scene roofs and ground (hides drops under roofs and spawns ground splash rings).
* **Unified weather & storm front (`world.weather`)**:
  * `{"preset": "clear"|"fair"|"cloudy"|"drizzle"|"rain"|"storm"|"snow", "seed": 1, "hour": 17.67, "day": 225, "latitude": 39, "north": 0, "season": 0..3, "direction": 249, "time_scale": 0, "clouds": .., "wind_speed": .., "rain": .., "snow": .., "fog": .., "storm": .., "rainbow": .., "drive_sky": true, "drive_air": true, "auto_precip": true, "auto_lightning": true, "auto_audio": false, "audio_shelter": 0, "audio_volume": 0.85, "storm_front": {"duration": 30, "direction": 217, "seed": 1, "origin": [0, 0], "span": 3300, "start": 0, "flashes": true}}`.
  * Synchronizes sky/clouds, aerial perspective, `weather_wet` materials, `kind: "grass"` wind sway, precipitation, lightning flashes, and optional 48 kHz stereo weather+thunder audio from a single seed.
* **Procedural stereo weather & thunder audio (`lampiao sfx` & `audio` tracks)**:
  * New stereo SFX presets: `rain`, `rain_roof`, `wind`, `snow`, `storm`, `thunder`, `thunder_near`, `thunder_far` (`lampiao sfx thunder --duration 5 --out thunder.wav`).
  * `audio` tracks accept `"weather": {"preset": "storm", "rain": 0.9, "wind": 0.7, "shelter": 0.5, "drips": null, "gutter": null, "season": 2, "wind_pan": -0.3, "gust": 0.6, "thunder": [{"at": 0.5, "distance": 686, "pan": -0.4, "strength": 0.95}]}` with physical speed-of-sound delay (`distance / 343`), distance air absorption, 8 stereo valley reflections, and automatic weather-bed ducking.

## frames.jsonl

One line per frame. Everything that changes **persists** in following frames.

Key poses only: `lampiao tween keys.jsonl --out frames.jsonl [--ease monotone|catmull|linear|smooth|elastic_in|elastic_out|elastic_in_out|back_in|back_out|back_in_out|ramp] [--ramp 0.14] [--favor F]
[--step N]` fills every frame between the first and last key of each numeric value (any number or numeric array:
`set.<obj>.loc`, `bones`, `cam`, `mat`, `t`). `monotone` (default) is a cubic through the keys that never overshoots
them (a repeated key holds); `catmull` is Catmull–Rom (may overshoot); `smooth` eases in and out of every key;
`--favor` (−1..1) leans each segment's timing towards its next key. Strings, booleans and the per-frame `width`,
`height`, `skip`, `out` stay in their own lines;
Euler angles are interpolated per component; `t` is always linear.
`--library walk.bvh,jump.glb [--fps 24] [--max-angle 30]` makes the bone in-betweens example-based: for each gap
between a character's key poses, the window of a library clip (any `.bvh`, `.glb`/`.gltf` or USD animation;
start frame and a 0.6–1.6× time warp searched) whose start pose and change of pose per bone best match the two
keys lends its detail — its motion minus its own straight path between the window's ends — on top of the spline,
so keys stay exact and the arcs, overlap and anticipation come from the capture. It is nearest-neighbour motion
matching over those clips, not a trained network; bones match by name (case, `prefix:` and punctuation ignored)
and compare as rotations from each skeleton's rest, so clips of the same skeleton transfer best. The `done` event
lists per gap the clip, window and mean error; a gap whose best match is off by more than `--max-angle` degrees
keeps its spline. `--model mlp [--epochs 30]` learns instead: a small neural network (two hidden tanh layers of 64,
Adam, seeded and deterministic) is trained on windows cut from the library clips to predict the detail from the
start pose, the change of pose and the phase, then predicts it for each gap; its output is scaled by sin(πu), so
the keys stay exact. It interpolates between the examples (a gap need not appear in any clip), but knows only the
motion in the clips given — there is no pretrained model. The `done` event reports its training samples and fit
(`train_rms_deg`).

```json
{"f": 120, "t": 6.0,
 "cam": {"pos": [x,y,z], "target": [x,y,z], "lens": 35, "fstop": 2.8, "focus": 4.0, "projection": "equirect"|"fisheye" (path engine), "fov": 180 (fisheye, degrees)},
 "env": {"world": 0.08, "exposure": 1.0, "dawn": 0.0, "env_rot": 2.09},
 "set": {"17": {"loc": [..], "rot": [..], "hide": false, "energy": 40, "emit_k": 28, "body": "obri", "anim_t": 1.5, "trim": [0.0, 0.75], "variation": "lit"},
         "30": {"bones": {"Arm.L": {"rot": [0.8, 0, 0.3], "loc": [0, 0, 0], "scale": [1, 1, 1]}}, "morph": {"Smile": 0.7}}},
 "mat": {"m_slit": {"emit_k": 4.2, "rough": 0.3}, "m_water": {"nodes": {"waves": {"scale": 8}}}},
 "width": 1080, "height": 1920, "out": "/path/cover.jpg", "skip": false}
```

- Set `cam.projection` in a frame to `"equirect"` for a 360° × 180° view (use a 2:1 image) or
  `"fisheye"` for an equidistant lens. The fisheye `fov` spans the longer image side in degrees
  (default 180, maximum 360). Both require the path engine. Panoramic depth measures distance
  along the ray, including behind the camera. Motion blur and depth of field are disabled.
  Raster falls back to perspective for the image and its passes. With `post.upscale`, the
  path engine still samples depth and object IDs at the full output resolution.
- `t`: time in seconds (rain, GLB animation, `time` node); default `f / fps`.
- `env.world`: sky strength; `dawn`: blend with `dawn_color`; `env_rot`: HDRI rotation (rad); `exposure`: stops.
- Frames are **cumulative**: a line only carries what changed. To isolate one frame keep the whole file and use
  `--only N-N`; a frame where nothing is visible renders the background and emits `{"ev":"warn","f":N,"msg":…}`.
- `out` (absolute path) wins over `--out`. With `render --out-force` only its file name is kept, inside `--out`
  (test renders never overwrite production frames).
- `render --hash` emits `{"ev":"frame_out","path":…,"sha256":…}` on stderr for every file written, so callers can
  rebuild receipts without re-reading the frames.

### compositor, video & audio

- `"compositor"`: list of post-processing nodes applied in float RGBA after each frame in both engines (`exposure`, `color_balance` lift/gamma/gain, `hue_sat`, `blur` (`radius` px, σ = radius/2: exact separable Gaussian up to 32 px, progressive downsampled above — no radius cap, ~17 ms for radius 200 at 1080p; `glare` uses the same; pixel radii are written for the scene `width` and scale with the rendered width, so `lampiao look` tiles and per-frame `width` covers match the full render), `glare`, `vignette`, `lens_distortion` with chromatic `dispersion`, `sharpen`, `mix_color`, `film_grain` (`amount` ≈ standard deviation in display values, default 0.04, `size` px, `seed`; monochrome, strongest in the mid-tones, a new pattern every frame and the same pattern for the same frame), `halation` (`threshold` 0.7, `strength` 0.25, `radius` 12 px, `tint` [1, 0.28, 0.08]: the red-orange glow film shows around highlights), `impact` (`frames` [n, …], `hold` 2, `mode` `invert` | `ink` (black frame, bright shapes white) | `flash` (`color`): the one- or two-frame graphic flash of a hit), `speed_lines` (`from`/`to` frames, `center` [0.5, 0.5] in image fractions, `count` 72, `inner` 0.45 (clear radius, fraction of the half-diagonal), `width` 5 px, `color`, `opacity` 0.85, `every` 2 (a new seeded pattern every n frames), `seed`: tapered radial lines towards the center)).
- Review: `lampiao look scene.json [frames.jsonl] --sheet 36 --out take.jpg` spreads 36 frames evenly over the whole take
  (frames.jsonl numbers, else 1 to the last curve key, which the curves fill in) — the film on one page; with `--views camera` they are the shot's
  frames. `lampiao note scene.json --text "slower here" [--frame 42] [--object ball] [--at x,y,z]` pins a note to that
  moment and object in `review.json` next to the scene (`{"pos", "text", "frame", "object", "source": "note", "status": "open"}`;
  at the object's scene `loc` by default); in `lampiao ui`, select an object and press C at the frame you mean.
- `--video <out.mp4|out.avi|out.y4m>` on `lampiao render`: writes pure-Rust MJPEG `.avi` or YUV4MPEG2 `.y4m` video without ffmpeg, or H.264 `.mp4` through ffmpeg. With `"audio"` tracks, the mix is also put into the `.mp4` (AAC, same length as the frames); `.avi`/`.y4m` stay video-only, with `audio.wav` next to the frames. `lampiao edit` does the same for its `video`.
- `"audio"`: list of audio tracks (`path` WAV PCM 16-bit, `tone_hz`, or `sfx`; `start`, `duration`, `volume`, `pan`, `fade_in`, `fade_out`) mixed to 48 kHz stereo `audio.wav`.
- `sfx`: a synthesized sound effect, no sample file — `whoosh`, `swish`, `impact`, `thud`, `boom`, `pop`, `click`, `ding`, `riser`,
  `rumble`, `footstep`, `blip` — with `seed` (another noise pattern) and `pitch` (0.25..4, scales the frequencies and the
  length inversely): `{"sfx": "whoosh", "start": 2.0, "volume": 0.7}`. Each preset is normalized to its own peak; the
  same inputs give the same samples. `lampiao sfx <preset> --out x.wav` (MCP `sfx`) writes one alone; `lampiao sfx list`
  names them with their use.
- `lampiao lipsync <voice.wav> --object <index|name> --out <frames.jsonl>` (MCP `lipsync`): a spoken line as shape-key
  tracks (`set.<obj>.morph`), English or Portuguese. The audio is measured every 10 ms (loudness, zero-crossing rate,
  low vs mid band): an adaptive noise floor with hysteresis finds the speech islands (gaps under 120 ms are bridged),
  so the mouth shuts only in real pauses; hissing consonants narrow it. `--text` (or `--text-file`) turns the
  transcript into clauses of syllables with one or two of the five vowel shapes and an onset (lips close on m/b/p,
  half close on f/v, round on w); Portuguese follows Brazilian vowels (final unstressed e → i, o → u, nasal a-o → a+u, final l → u),
  English uses spelling rules (silent e, digraphs, r-colored vowels) and a short word list. `--lang auto|pt|en`
  (auto from accents and common short words; pin it for lines of a few words, or with `"lang"` for a whole spec). When the text has as many clauses as the audio has islands, clause k fills
  island k; when the counts differ, neighbouring islands (a pause inside a sentence) or clauses (two said in one breath)
  are grouped so each clause still gets its own stretch of speech, cutting at the longest pauses (`"alignment": "grouped"`);
  only if no grouping fits within 3x of the expected speaking time are the syllables spread over the voiced time (`"voiced"`). Neighbouring syllables cross-fade; each frame averages
  three samples. Without text, the shapes come from the spectrum; without audio, the text is timed at ~5.5 (pt) or
  ~4.5 (en) syllables/s. Keys (`--names`): `autorig` (default: `jaw_open`, `viseme_aa|ih|ou|ee|oh`, `blink_l|r`, the
  keys auto-rig's facial rig creates), `vrm` (`aa ih ou ee oh`, `blinkLeft|Right`, no jaw) or `jaw`; `--map aa=Mouth_A,jaw=-`
  renames or drops keys (`jaw aa ih ou ee oh blink_l blink_r brow`). `--blink [--seed N]` adds natural blinks (every 2–5.5 s, some doubled), `--expr
  mouth_smile=0.4,brow_raise=0.2` holds an expression eased in and out over the line. `--object` takes an index, or a
  name with `--scene` (which also gives `fps`; else `--fps`, 24). Frame `--first` (1) is video time 0, so `--start S`
  matches an `audio` track with `start` S. Every frame of the line gets a line (render draws only listed frames), carrying only the keys that change; `--into frames.jsonl` merges the morph
  keys into an existing file (other keys kept). `--timeline t.json` writes the islands and timed syllables.
  `--perform` (seeded by `--seed`) adds the rest of a speaking face: a slow head sway with a small nod on the loudest
  point of each stretch of speech, written as the object's `rot` (its numeric scene `rot` plus at most a few degrees; the
  object turns about its origin, so use it for a head-only model) or, with `--head-bone B`, as `bones.B.rot`; a
  `brow_raise` on the same stressed moments; and, with `--blink`, blinks moved into the pauses. `--into` refuses to
  overwrite a `rot` or bone the existing frames already animate.
  With `--scene`, the result warns (`{"ev": "warn"}` and `"warnings"` in the done event) when the object's GLB lacks a
  key it writes, has no shape keys at all, or has the key but empty (all offsets zero), since the face would silently not
  move; `blink_*` exist as names on auto-rig faces but stay empty until they are sculpted (Prepare Face fills the mouth
  and brows only). `lampiao render` warns the same way for any `morph` name in frames.jsonl the object lacks or has
  empty, and `--strict` makes it an error.
  `--markers words.json` writes one marker per spoken word (`w1_hello`, `w2_world`, … numbered across all lines in time
  order, at the word's first syllable) for `markers_from`, so keys can land on words: `"@w2_world"`.
  `--words starts.json` (a JSON array inline or in a file: seconds, or objects with `t`; the `--markers` output also
  works) gives the known start of every word of the line, e.g. the word boundaries a TTS engine reports, and replaces
  the estimate from the speech islands (`"alignment": "words"`). One time per word of the text, digits spelled out.
  A word lasts until the next one starts, the end of its speech island, or 0.35 s per syllable + 0.1 s. For a voice
  decoded from MP3 add the decoder delay (about 70 ms for the Edge read-aloud voices). In `--spec`, each line takes
  `"words": [..]`. On three Edge voices against a phonetic reference, P/B/M releases within 50 ms went from 83 to 92
  of 117.
  `--spec lines.json` (or `--spec-json '<json>'`) takes several lines: `{"fps": 24, "scene": "scene.json", "blink":
  true, "perform": true, "head_bone": null, "lines": [{"object": "lia", "audio": "l1.wav", "text": "...", "lang": "pt", "start": 0.5, "expr": {"mouth_smile": 0.3}}]}`.
- `lampiao edit <edit.json> --out <dir>`: non-linear sequencer with `color`, `image`, `sequence` and `text` clips, `fade_in`/`fade_out`/`wipe` transitions, burned-in `.srt` subtitles, audio mixdown and optional `.avi`/`.y4m`/`.mp4` output (the `.mp4` with the sound).
  `--otio cut.otio` (with or without `--out`) writes the same cut as an OpenTimelineIO timeline, the interchange format
  editors import directly or through OTIO adapters: overlapping video clips stacked on V1, V2, … in list order (a later clip goes above the
  earlier ones it overlaps) with gaps,
  `sequence` clips as image sequences, `image` as files, `color` as SolidColor generators, `text` as missing media with
  the text in `metadata.lampiao` (as are fades, wipes and opacity), audio tracks A1, …, and subtitles as markers on V1.
  Checked with the OpenTimelineIO bundled in Blender 5.3 (read, write round trip, image-sequence URLs).
- `lampiao edit-scene <scene.json> --patch <patch.json> --out <out.json>`: applies an RFC 7396 JSON Merge Patch to `scene.json` and validates the result against the scene schema.
- `width`/`height`/`out`: only for this frame (covers). With `format` `jpg`, `out` ending in `.png` writes PNG with alpha;
  with the other formats `out` must end in the format's extension (`.png` for png16, `.exr` for exr).
- `cam.fstop` enables depth of field (f/, focus at target); `cam.focus` = focus distance in m
  (default: distance to `target`, focus on target).
- `anim_t`: GLB animation time (s), instead of `t × anim_speed + anim_offset`.
- `bones` (GLB): pose by bone/node, by name — `rot` (Euler XYZ, rad) and `loc` in the bone's own space, added to rest
  (or animation, if present); `scale` multiplies. Persists until changed.
- `morph` (GLB): shape key weights by name (`extras.targetNames`) or index.
- `env.cam_color`: swaps the camera-only background this frame.

## Export

`lampiao export scene.json [frames.jsonl] --out <file> [--frame N]` loads the scene, applies the frames up to N (default:
the first; without `frames.jsonl`, the scene as written) — positions, `anim` curves, physics, `hide`, text `body`, skeleton
poses — and writes what is visible then. The format comes from the extension:

| ext | what |
|---|---|
| `.glb` | glTF 2.0 binary: one node per object (per copy for `instance`) with its world matrix under a root that turns Z-up into Y-up; objects sharing a mesh share it; materials as PBR (base color factor/texture, roughness, metallic, normal map, metal/roughness texture, emission, `MASK`/`BLEND`), emission above 1 and `transm` as `KHR_materials_emissive_strength` / `KHR_materials_transmission`; the Principled layers as `KHR_materials_ior` (`ior` other than 1.45, or any `ior` on glass or with `spec_tint`), `KHR_materials_clearcoat` (`coat`, `coat_rough`), `KHR_materials_sheen` (color `sheen × sheen_tint`, roughness 0.5), `KHR_materials_specular` (`spec_tint`), `KHR_materials_anisotropy` (`aniso`), `KHR_materials_iridescence` (`thin_film` as one thickness on a film of IOR 1.38) (all listed in `extensionsUsed` only, each only when the material uses it; `obj`/`ifc` report them in `lost`); `dispersion` is not written (glTF applies it only to a `KHR_materials_volume` with a thickness) and is reported in `lost`; textures embedded (PNG/JPEG files as they are, decoded images as PNG) |
| `.obj` | OBJ in world space, Y-up like Blender's exporter, one `o` per object, positions welded per part; `.mtl` next to it with `Kd`, `Ns`, `Pr`, `Pm`, `Ke`, `d`, `illum` and `map_Kd`/`map_Bump`/`map_Ke` (textures written as `<name>_<k>.png/.jpg`) |
| `.ply` | binary little-endian, world space, Z-up, `x y z nx ny nz s t` per vertex |
| `.stl` | binary, world space, Z-up, one face normal per triangle |
| `.3mf`, `.usda`, `.usdz`, `.xml`, `.urdf`, `.tscn` | geometry only (see Agent Extensions) |

`--target blender|godot|unity|unreal|roblox` adapts the file to a destination: in OBJ/STL/PLY (formats with no unit
or axis) it bakes the destination's unit (Unreal: centimeters) and up axis (Unity, Godot, Roblox: Y; Blender,
Unreal: Z); glTF (meters, Y-up by spec) and USD (`metersPerUnit`/`upAxis` metadata) are never altered. It warns when
an object exceeds the destination's triangle budget (Roblox: 20,000 per mesh, from its mesh specifications). An
`{"ev":"target"}` event states the preset, the source of each value (the ones not checked against the destination's
own documentation say so) and `format_expected` (whether the format is one the destination usually reads).
Every export also warns `{"ev":"warn","lossy":[{"material","lost":[..]}]}` listing, per used material, what the
format drops (glTF keeps everything the exporter knows; MTL loses `transmission`, `alpha_mask`, `nearest_sampling` and
the metal/roughness map; the other formats write no material at all).

Meshes are the evaluated ones: modifiers applied, imported files, GLB skinned/morphed to the frame's pose (baked to a
static mesh, no skeleton or animation), grass, text (the frame's `body`) and instance copies. Lights, cameras, fog and
rain are not exported, nor `flame` (warned). An object's own `emit_k` (animated GLB) becomes a copy of the material
with that emission strength. Exporting needs a GPU (the scene loads as for rendering, displace included); with nothing
visible it is an error. Negative scale flips the triangle order in the baked formats. Not exported (a `warn` names the
material): node graphs (the fixed values go out; bake them first with `lampiao bake`), height `bump_tex` (glTF only has normal maps),
`box_map`, `tex_scale`, plaster, wet, toon/unlit, subsurface. Re-imported in Blender 5.3 the four formats give the
same bounds and material values; re-rendered in lampião (`kind: "glb"`) the exported GLB matches the original scene
in both engines (identical JPEG in raster, ≥ 85 dB in path; test scenes with modifiers, parents, negative scale,
instances with their own transform, OBJ+MTL texture, GLB with normal/metal-roughness textures, blend and emission,
a skinned character under a scaled parent and text). GLB textures from GLB/MTL sources are re-encoded as PNG, so the
file can be larger than the source. Events: `load`, `warn`, `target`, `done` (`files`, `objects`, `triangles`, `vertices`, `bytes`).

Command index: `lampiao commands` prints JSON with every CLI subcommand (synopsis, summary, the MCP tools that run it,
whether the `worker` runs it) and every MCP tool (`commandId`, arguments, required, read-only). It is generated
from the binary's own usage text and tool list, and a test fails when a dispatched subcommand is not documented.
The same `{"commandId": "<tool>", "arguments": {..}}` envelope works as a `lampiao worker` line and as an MCP call.

## Floor plans → 3D (`lampiao plan`)

`lampiao plan plan.json [--out dir] [--patch JSON|file] [--level L] [--no-svg] [--strict]` (MCP tool `plan`) turns a
declarative floor plan into a ready scene: `scene.json`, `frames.jsonl` (iso camera), `meshes/*.raw`,
`textures/*.png` (seamless, generated) and `plan.svg` (A3 plan: walls, door swings, windows, room names and areas,
dimensions, scale bar, north). `lampiao plan --example` prints a complete pool house. Every element sits in a map
keyed by id, so `--patch '{"walls":{"w2":{"finish":"brick"}}}'` (JSON merge patch; `null` removes an element)
changes one thing, rewrites plan.json and rebuilds. The report (stdout) lists room areas, counts and `issues`
(an opening that does not fit its wall is reported, not built; `--strict` fails on errors).

```json
{
  "name": "Pool house", "target": "arch",
  "levels": {"L0": {"z": 0, "height": 2.8}, "T": {"z": 2.8, "height": 3.0, "repeat": 6}},
  "defaults": {"wall_thickness": 0.15, "wall": "paint:white", "floor": "polished_concrete"},
  "walls": {"outer": {"path": [[0,0],[10,0],[10,7],[0,7]], "closed": true, "outer": "concrete", "inner": "paint:sage"}},
  "openings": {"front": {"wall": "outer", "seg": 0, "at": 2, "width": 0.9, "kind": "door", "hinge": "start", "open": 30}},
  "rooms": {"living": {"name": "Living", "poly": [[0,0],[10,0],[10,7],[0,7]], "floor": "wood:oak", "ceiling": "plaster"}},
  "slabs": {"roof": {"poly": [[-0.3,-0.3],[10.3,-0.3],[10.3,7.3],[-0.3,7.3]], "top": 2.8, "kind": "roof"}},
  "pools": {"pool": {"poly": [[13,1],[21,1],[21,5],[13,5]], "depth": 1.4}},
  "stairs": {"s1": {"start": [1,5], "dir": 0, "width": 1.0}},
  "ground": {"finish": "grass", "margin": 4}
}
```

- **Walls**: `path` (2D points, m), `closed`, `thickness`, `height`, `level`, `finish` (both faces) or `left`/`right`
  (relative to the path direction) or `inner`/`outer` (closed paths). A face finish different from the body becomes
  a 1 cm closed cladding layer (`IfcCovering`). Corners are mitred; separate walls meeting end to end are trimmed.
- **Openings**: `wall`, `seg` (segment index), `at` (m from the segment start to the near edge), `width`, `height`,
  `sill`, `kind` `door|window|sliding_door|opening`, `finish`, `frame`, `glass`, `hinge` `start|end`, `swing`
  `left|right`, `open` (degrees), `broken` (frame only: no leaf, no glass).
- **Rooms** (`floor`/`ceiling` finishes, `"none"` skips), **slabs** (`holes`, `top`, `thickness`, `kind` `floor|roof`),
  **pools** (tiled cup basin, coping, water surface), **stairs** (`rise` defaults to the level height; Blondel
  2h+g warnings), **ground** (`false` = none; pools are cut out).
- **Buildings**: `levels.X.repeat: n` copies everything on level X n times (`X.2`, `X.3`, … stacked by `height`,
  ids become `<id>@X.k`). A `kind: "roof"` slab on that level goes on the top copy only.
- **Ruins**: `damage: {amount 0–1, seed, holes, rubble}` on a wall gives a ragged top (kept above opening heads),
  irregular holes and closed rubble chunks at its foot; on a slab, collapse holes with rubble below. Same seed,
  same ruin.
- **Finishes**: `concrete`, `polished_concrete`, `wood[:oak|walnut|pine|teak|ipe|#hex]`, `wood_solid`,
  `paint[:color|#hex]`, `plaster`, `tile[:color[:size_m]]`, `pool_tile[:color]`, `brick`, `stone`, `marble`, `grass`,
  `gravel`, `sand`, `glass`, `frosted_glass`, `water[:color]`, `steel`, `aluminum`, `metal[:color]`, `ceramic`,
  `preset:<name>` (any `lampiao presets` name), or `image:<file>[@tile_m]` for your own texture (a photo, or one made
  by an image model; path relative to plan.json, repeated every `tile_m` meters, default 1; its luminance becomes the
  height map). Colors take names (`white`, `offwhite`, `charcoal`, `graphite`, `sage`, `navy`, …) or `#rrggbb`. Textures are plain PNG `albedo_tex` + `bump_tex`, so they survive
  GLB export.
- **Sun and extras**: `objects` and `materials` are copied into the scene as they are (trees, furniture, lights); an
  object named `Sun` replaces the default sun, and `scene` overrides top-level scene keys (`width`, `post`, `world`).
- **Arch vs game** (`target`): every object carries `props` (`ifc_class`, `guid` stable from its id, `storey`,
  `material`, `density`, base quantities), so `qto`, `draw --sheet` and `export --out x.ifc` work on the
  result. With `"target": "game"` objects also get `game.collider`
  (`box|mesh|convex`), doors `interactive: "door"` + `hinge_axis`, water a `trigger`; pivots sit at the bottom
  centre (doors at the hinge). These hints live in `scene.json` `props`; a `.glb` export carries the geometry,
  pivots, materials and textures, not the props. Every generated object is a closed solid;
  `export --out x.glb --validate` and `check --target game` run clean.

## BIM and CAD (IFC, STEP)

`.ifc`, `.ifczip`, `.step`/`.stp`, `.iges`/`.igs` and `.brep` files work wherever a `scene.json` does (`render`, `look`,
`inspect`, `check`, `qto`, `clash`, `diff`, `draw`, `export`): they are converted once and cached in
`$TMPDIR/lampiao_cad_cache/<name>_<sha>` (like `.blend`). `lampiao import <file> --out <folder>` writes the converted
scene where you want it.
- IFC: geometry is read by a native Rust reader (extrusions, revolutions, swept disks, B-reps, face sets, mapped
  items, CSG primitives; boolean differences such as openings are not cut and are counted in `openings_not_cut`), or
  by IfcOpenShell's `IfcConvert` when it is on `PATH` (or `IFCCONVERT_BIN`), which cuts openings exactly.
  `--engine native|ifcconvert` or `LAMPIAO_IFC_ENGINE` forces one. `IfcSpace` is skipped unless `--spaces`.
- STEP/IGES/BREP go through FreeCAD (`FreeCADCmd` on `PATH` or `FREECAD_BIN`) with `py/lampiao_freecad.py`: one
  object per solid, colors when FreeCAD keeps them.
- Every product becomes one object (extra representation items: `name.partN` with `props.part_of`) with
  `props`: `ifc_class`, `guid`, `ifc_id`, `name`, `storey`, `storey_elevation`, `building`, `material`, `type`,
  `predefined_type`, `object_type`, `tag`, `psets` (instance and type property sets, quantities in meters).
  `props` is free JSON on any object; `inspect` shows it, `aov_ids.json` lists it per object id, rules and clash
  selectors read it.

Quantities: `lampiao qto scene [--by object|material|ifc_class|storey|<prop>] [--density concrete=2400,..] [--out x.csv|x.xlsx|x.json]`
gives area, closed volume, mass and triangles per group in metric units. Density: `props.density`, then
`--density`, then a guess from the material name (concrete, steel, wood, glass, …; 0 when unknown).

Versions: `lampiao diff a b [--out diff.json] [--no-measure]` pairs objects by `props.guid` (else name; when only
one side has a GUID, objects with the same name pair up; a GUID match under a new name carries `renamed_from`) and lists added, removed and changed objects with
the changed fields and area/volume/position deltas.

Clashes: `lampiao clash scene [--a <sel>] [--b <sel>] [--clearance 0.05] [--tolerance 0.001] [--group-by ifc_class] [--pins] [--bcf x.bcfzip]`.
A selector is name patterns (`Duct*,Pipe*`) or `prop=value` (`ifc_class=IfcBeam`). Hard clashes are surfaces that
cross or one object inside another; clearance clashes are closer than `--clearance`. Results are grouped by pair of
groups; `--pins` merges pins into `review.json` (`source: "clash"`, shown by `lampiao ui`), `--bcf` writes BCF 2.1
topics with viewpoints. Parts with the same `props.guid` never clash with each other.

Camera inside an object: `lampiao clash scene frames.jsonl --camera [--every 12] [--out camera.json]` poses the
take every N frames (and the last one) and reports, as `inside: [{object, first, last}]`, the frames where the
camera sits inside a closed object (majority of three ray-parity tests). From inside, the depth AOV only sees the
inner walls at an ordinary distance, so `render --strict` passes such frames. An object that also holds the camera
target and is at least 1.5 m across in every direction (a room, a sky dome) is the set and is not reported.

Rules: `lampiao check scene --rules rules.json|rules.ids` checks each object against rules instead of the geometry
audit and returns `errors`, `warnings` and `coverage` (share of objects some rule applied to). A rule:
`{"id": "R1", "applies": {"ifc_class": "IfcDoor"}, "require": {"size.z": {">=": 2.1}, "props.psets.Pset_DoorCommon.FireRating": {"exists": true}}, "severity": "error"}`.
Facts: `name`, `kind`, `mat`, `props.*`, `min|max|size|center.x|y|z`, `height`, `headroom` (free height above the
object), `area`, `volume`, `closed`, `tris`. Operators: `exists`, `==`, `!=`, `>=`, `<=`, `>`, `<`, `in`, `match`
(glob); a bare value is a glob or equality. `"min_count": N` checks that at least N objects match `applies`. buildingSMART
IDS files (entity, attribute, property, material facets with simple values, enumerations and bounds) are translated
to these rules.

Sheets: `lampiao draw scene --sheet [--views plan,section:y=V,front,right] [--cut-z 1.2] [--by ifc_class] --out sheet.svg`
draws an A3 sheet at the smallest standard scale (1:1 … 1:5000) that fits: the plan cut at `--cut-z`, sections at
`x=`/`y=`, elevations (`front`, `back`, `left`, `right`, `top`), visible lines solid, hidden lines dashed
(`--no-hidden` drops them), cut solids filled, overall dimensions in mm, a quantity table and a title block.

IFC output: `lampiao export scene --out model.ifc` writes IFC4 (Reference View): one product per object of the class in
`props.ifc_class` (`IfcBuildingElementProxy` otherwise), with its `props.guid` when valid, storeys from `props.storey`,
`props.material` as `IfcMaterial`, `props.psets` as property sets (`Qto_*` as quantities), other simple props in
`Lampiao_Props`, measured area and volume in `Qto_LampiaoBaseQuantities`, and the body as colored
`IfcTriangulatedFaceSet`s in meters. It is geometry and data, not a parametric model (no wall axes or openings).

Rehearsed edits: `lampiao edit-scene scene.json patch.json --dry-run` prints `{"ev":"rehearsed","token",..,"identity",..}`
without writing; `--confirm <token>` writes only if scene and patch are unchanged since the rehearsal, and
`--identity '<json>'` refuses when the touched objects changed (fingerprint or `props.guid`). After writing, the file is
read back and checked (`readback`). `LAMPIAO_REQUIRE_REHEARSAL=1` refuses writes without a token. The MCP `edit_scene`
takes `dry_run`, `confirm` and `identity`.

## From a Blender scene (optional)

Run the script in an installed Blender (`blender -b`), evaluate each frame and write `scene.json` + `frames.jsonl`; it is the only
project point that uses another program — a new scene goes straight into `scene.json`, without Blender.

`blender -b -P py/lampiao_blender.py -- <script.py> --out <folder> [--frames-dir <folder> | --no-lugar] [--so-exportar] -- <script args>`

`bpy.ops.render.render` becomes an exporter of the evaluated frame state: transforms (F-Curves, constraints, parenting), visibility, camera (lens, DOF), lights, materials (Principled/Emission/cel; textures), world (HDRI, Light Path "Is Camera Ray"), AgX look, bone pose of any armature (including code-built ones) and shape key weights. Common meshes become `prim: raw`; armatures (with child meshes) and meshes with shape keys become rest-pose GLB + `bones`/`morph` per frame. `add_ink` outline shells become post outline (`post.outline`). The path requested by the script gets a temporary 1×1 JPEG (the script can check the file); `--no-lugar` makes lampião write real frames there.
Limits: animated modifiers other than armature/shape keys come out frozen; arbitrary material nodes (noise, procedural wood) become average color; per-frame 3D text change is not tracked.

- **Several scenes per process:** when the script resets Blender (`wm.read_factory_settings` / `read_homefile` /
  `open_mainfile`) the bridge closes a segment: `scene-NN.json` + `frames-NN.jsonl` (index in `segmentos.json`), all
  rendered at the end. If the script fails, the complete segments are rendered and the interrupted one is dropped.
- **Receipt:** real frame hashes go to `recibo.json` (`{path: sha256}`, from `render --hash`).
- **Particles:** an EMPTY with a custom property `lampiao_particles` (JSON of a `particles` object; `mat` = Blender
  material name) becomes a GPU-instanced emitter centred on the EMPTY (snow, rain, dust). Negative `start` prewarms.
- **Look:** view transform `Khronos PBR Neutral` maps to `khronos_neutral` (keeps saturated emission hue);
  env `LAMPIAO_LOOK` overrides it.
- **Post and compositor overrides:** env `LAMPIAO_POST` (a JSON object, e.g. `{"bloom": 0.04, "sky_probes": 8}` or
  `{"engine": "path", "samples": 128}`) is merged over the `post` the bridge builds, in every segment; env
  `LAMPIAO_COMPOSITOR` (a JSON list of compositor nodes, e.g. `[{"type": "film_grain", "amount": 0.03}]`) becomes the
  scene `compositor`. Lets a pipeline give each channel its own grade without touching the Blender scene.
- Procedural textures with an unlinked Vector use `generated` coordinates, as in Blender.

## Agent Extensions (Presets, Shader Shorthand, Placement, Conditioning & Verification)

- **Calibrated PBR Presets (`preset:<name>`):** Any object can set `"mat": "preset:brushed_steel"` directly, or a material can inherit from `"preset": "ceramic_glazed"` and override fields. Run `lampiao presets` to list all 32 built-in materials.
- **Inline Shader Shorthand (`Material.shader`):** Compact expressions compiled automatically to `nodes` + `out` (works in both `raster` and `path`), e.g.:
  `"shader": "g=noise(pos*6, detail=4); base=mix(base, rgb(0.1,0.3,0.8), g); rough=clamp(0.1+g*0.5, 0.05, 0.95)"`.
- **Relational Placement (`Object.place`):** `"place": {"on": "floor", "align": {"x": "center", "y": "min"}, "gap": 0.0, "offset": [0,0,0]}` (also supports `"under"` and `"target"`). Resolved topologically before rendering/export.
- **Semantic Selectors (`bevel` / `crease`):** Optional `"selector"` (`all`, `top`, `bottom`, `sides`, `vertical`, `top_rim`, `bottom_rim`, `outer_rim`) selects edges geometrically without fragile vertex indices.
- **Procedural SDF Rock (`prim: "rock"` / Geometry Node `rock`):** `{"prim": "rock", "radius": 0.6, "seed": 7, "detail": 2, "fractures": 3}`.
- **3D Gaussian Splatting (`kind: "splat"`):** `{"kind": "splat", "path": "scene.ply", "style": "gaussian"|"brush", "scale_mult": 1.0, "max_splats": 10000}` (or inline `splats`). `path` accepts `.ply` 3DGS or `.spz` (Niantic v1–4, gzip legacy and zstd multi-stream; imported by Blender 5.3). SPZ coordinates are converted from RUB to the PLY/RDF convention; band-0 (DC) color decodes like PLY, and band-1+ spherical-harmonics coefficients are decoded but not yet rendered (the generated disc geometry has no per-vertex color channel — Blender evaluates SH per pixel).
- **CoR Skinning & CoACD Colliders:** Set `"skinning": "cor"` on `kind: "glb"` for Center-of-Rotation skinning (avoids LBS candy-wrapper collapse), and `"shape": "convex_hulls", "max_hulls": 8` on `rigid` for CoACD-style compound colliders.
- **Upgraded Deformables (`cloth` & `soft_body`):** `cloth` supports opt-in `bending` (0..1), `self_collision` (deterministic 3D spatial hash vertex–triangle repulsion with smooth C² contact), `thickness` (m), C¹ IPC tangential `friction`, and panel `stitches` (`[[v0, v1], ...]`, `stitch_stiffness`). `soft_body` supports opt-in `polar: true` (Müller polar rotation extraction), `volume_preserve` (0..1), and C¹ `friction`.
- **Post-Processing Extensions:** `post.gi_mode: "ssgi"|"sdf"`, `post.reconstruct: true` (low-spp guided denoising), `post.upscale: true` (2× spatial upscaling in `path`).
- **Shape comparison (`lampiao compare a b`, MCP `compare`):** two meshes (`.glb`/`.gltf`/USD, `.obj`, `.ply`, `.stl`, `.fbx`, a GeoFunc `.py`, or a scene/`.ifc`/`.step`/`.blend`, all objects at its first frame) are normalized the same way (centered on the box midpoint, longest side 1, no alignment; `--absolute` keeps units) and scored like Code-Any-Shape's CAS-Bench: `chamfer` (mean of the two directional mean distances from `--samples` 8192 area-weighted samples to the other surface — exact point-to-triangle, where CAS-Bench approximates it with denser samples), `precision`/`recall`/`fscore` at `--tau` 0.02 (`b` is the reference), `hausdorff`, voxel `iou` of the filled solids on a `--res` 64 grid (0 skips it), and `success` (Chamfer < 0.02; `null` with `--absolute`). Sampling is seeded (`--seed`), so the same files give the same numbers. Use it for export round trips (`--absolute`), LOD/weld/hull error from `condition`, IFC/STEP conversions against a reference, or a GeoFunc program against a scan. Images (`.png`/`.jpg`) keep the pixel comparison.
- **CLI & MCP Tools:** `render --strict` / `look --frames 1,8,16 --strict` (mathematical render oracle), `export --quantize` (`KHR_mesh_quantization` `.glb`, `.3mf`, `.usda`, 64-byte aligned `.usdz`), `bake --pass orm`, `condition` (weld + LODs + CoACD hulls + Blow & Binstock inertia + stability), `draw` (4-view dimensioned SVG), `trace` (PNG→Bezier 2D curves), `check-level` (voxel leak flood-fill, navmesh + A\*, LOS), `worker` (persistent JSON-lines), and `mcp --compact` (6-tool schema < 900 tokens + O(1) `tx` snapshots).
- **MCP Background Job Waits (full schema):** Call `job` with `action: "wait"`, exactly one `job_id` or `job_ids` (1–128 distinct IDs), optional `any: true` (default: wait for all), and integer `timeout_ms` (0–60000, default 30000; zero is an immediate snapshot). The `job_wait` payload contains ordered `jobs` snapshots (`job_id`, `tool`, `status`, `ok`), `completed_ids`, `all_done`, and `timed_out`. Completion includes `done`, `error`, and `canceled`; inspect `ok` and use `collect` for output. Timeout does not cancel jobs. At most 16 waits run concurrently without blocking ping/status/cancel; responses may arrive out of order. Keep stdin open and drain stdout; input EOF interrupts unfinished waits. `cancel` marks running jobs canceled but does not stop subprocesses or undo output files. Jobs are process-local; all `job` actions remain blocked by `--read-only`. See the README's background-job workflow for lifecycle and transport limits.

### Garment simulation

Set `fabric` on a single, non-instanced `mesh` object with 3–4096 vertices and at most 49152 triangle indices. For example, a pinned collar can use the following settings.

```json
{
  "fabric": {
    "pin_z": 1.24,
    "pins": [0, 1],
    "bending": 0.35,
    "travel": 0.12,
    "wind": [1.2, -0.6, 0.0],
    "rounded_box": [0, 0, 0.89, 0.25, 0.19, 0.32, 0.08],
    "ellipsoids": [[0, 0, 0.65, 0.24, 0.17, 0.28]],
    "trace": true
  }
}
```

Positions are local metres with Z up. Vertices at or above `pin_z` and any zero-based indices in `pins` stay attached. For explicit anchors only, set the threshold above the mesh. Coincident vertices are welded during simulation to keep UV seams closed. At least one anchor is required. The required bending coefficient ranges from 0 to 1 and the travel bound from 0.001 to 2 metres before contact projection.

Optional wind is world acceleration in m/s². Local collision proxies use centre XYZ followed by half extents and radius for a rounded box, or centre XYZ followed by three radii for up to eight ellipsoids. They move with the garment support. Use optional `separation` (0–0.08 local metres) to repel non-neighbouring particles within a garment. The same gap controls vertex–triangle and edge–edge contact within the welded surface. The solver uses swept bounds and previous-side tests, skipping adjacent geometry and existing rest contacts. Fast tangential crossings can still be missed. Separate garments do not interact. Set `friction` (0–1) for bounded tangential drag during contact. Both default to zero. Optional `capsules` accepts up to twelve moving limb proxies such as `[{"object":5,"a":[0,0,0],"b":[0,0,-0.3],"radius":0.04}]`. The zero-based object index points at the moving transform. The endpoints and radius use that object’s coordinates with uniform scale. The travel limit and torso take priority when limb constraints conflict. No direct contact with skinned triangles is computed. The solver integrates gravity, parent acceleration, edge and bend constraints with substeps of at most 10 ms. Starting a new scene, rewinding or jumping ahead by more than 1.01 s resets the simulation. Set `trace` to emit per-frame movement, pin drift, penetration relative edge stretch and counts of vertex–face and edge–edge corrections to stderr.
