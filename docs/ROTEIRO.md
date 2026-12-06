# Roadmap: everything Blender and Cycles do, in Rust, no interface, for agents

Principle: no window, no `.blend`, no external program. Every feature goes into the format (`scene.json` +
`frames.jsonl`), runs with `lampiao <command>` and responds with files + JSON on stderr. Deterministic: the same
file gives the same image. The current raster engine remains the default (published videos depend on it); the new
one enters by option.

## Render (the Cycles side)

| item | status |
|---|---|
| path tracing with real bounces, glass, metal, soft shadows, thin-lens DoF | **done** (`post.engine: "path"`) |
| denoiser guided by normal/albedo/depth | **done** (à-trous guided, configurable `post.denoise_passes`) |
| AOV passes to file: depth, normal, albedo, object/material id (both engines) | **done** (`post.aov`) |
| relief (height by UV/box, plaster) and normal map in `path` | **done** |
| fog, shadow, direct/indirect light passes, motion vector; EXR with float | **done** (scene-linear half/float multi-layer EXR, PNG16, 13 passes incl. `emission`, `environment`, `ao`, `shadow`, `mist`, `vector`, `cryptomatte_object`/`material`) |
| textures with mipmaps in `path` (no 1024² cap) | **done** (full mip chains + ray cones, size classes up to device limit) |
| fog/volumes in `path` (scattering, absorption, emission), volumetric smoke and fire | **done** (`kind: "fog"` delta/ratio tracking + NEE + emission; 3D Eulerian `smoke`) |
| motion blur in `path` (time per sample) | **done** (moving/spinning objects, camera pan, `time` node) |
| rectangle/disc/ellipse area lights visible, emissive mesh light with NEE + MIS | **done** (`rect`/`disk`/`ellipse` with `spread` & `visible`, emissive mesh NEE + MIS) |
| HDRI importance sampling and physical sky (Nishita) | **done** (2D CDF + MIS in `path`; `world.sky` Nishita in both engines) |
| full Principled BSDF: clearcoat, sheen, anisotropy, IOR, thin film, SSS | **done** (`ior`, `coat`/`coat_rough`, `sheen`/`sheen_tint`, `spec_tint`, `aniso`, `thin_film`, `sss`) |
| caustics, real displacement, hair/curves | **done** (`post.caustics`, `displace.adaptive_levels`, `kind: "hair"`) |
| cel/toon and outline in `path` | **done** (`toon` bands and depth ink `post.outline`) |
| adaptive sampling, time limit, multi-GPU / CPU fallback | **done** (`post.noise_threshold`, `post.time_limit`, `LAMPIAO_ADAPTER`, `lampiao probe`) |
| multi-layer EXR, direct video without ffmpeg | **done** (multi-layer EXR + pure-Rust `--video out.avi|out.y4m`) |

## Scene and modeling (the Blender side)

| item | status |
|---|---|
| primitives, GLB/glTF, raw mesh, text, instances, grass, hair, rain | **done** |
| skeleton, shape keys, node animation, rigid body physics + kinematic + joints | **done** |
| material nodes as JSON graph (35+ nodes, animated inputs, `out.normal`) | **done** |
| modifiers: mirror, array, solidify, weld, triangulate, smooth_by_angle, subdiv, displace, bevel, decimate, boolean, screw, remesh, shrinkwrap, lattice, curve, skin, uv_unwrap, nodes | **done** |
| geometry nodes in JSON (primitives, noise, scatter, instances, curves, extrude, inset, repeat, volume remesh) | **done** (`Modifier::Nodes`) |
| F-Curves with interpolation/easing, 15 object constraints, expression drivers + shape-key drivers | **done** |
| IK (2-bone analytic + FABRIK), action blending (NLA), skeleton retargeting | **done** |
| physics: particles (`lampiao bake-sim`), cloth (XPBD), soft body (XPBD), smoke/fire (3D grid), liquids (SPH) | **done** |
| import/export OBJ, PLY, STL, USD (.usda), FBX (ASCII), GLB; auto UV unwrap; UV texture bake (`lampiao bake`) | **done** |
| compositor (post nodes): exposure, color balance, hue/sat, blur, glare, vignette, lens distortion, sharpen, mix | **done** (`Scene.compositor`) |
| video editor (`lampiao edit`) & audio mixdown (WAV 48 kHz stereo) | **done** |
| bridge coverage report (`py/lampiao_coverage.py`), `lampiao edit-scene`, full MCP tools, parallel BVH | **done** |

All milestones **M1 through M8** from [`PLANO.md`](PLANO.md) are implemented and verified.
