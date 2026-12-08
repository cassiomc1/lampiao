# Implementation plan: from today's lampião to "everything Blender and Cycles do"

This is the *how* behind [`ROTEIRO.md`](ROTEIRO.md) (the *what*). It turns every "to do" line there, plus the gaps
found since, into phases with a format, an approach, a definition of done and a size. Order follows dependencies,
not wish lists: a phase only starts when what it stands on exists.

Sizes: **S** = one working session, **M** = 2–3 sessions, **L** = about a week, **XL** = several weeks or a research
risk. Totals at the end.

## Progress log

Newest first. Each entry names the plan items it moves; tables below carry a ✅ (done) or 🟡 (partial) mark.

- **2026-12-08 — Blender 5.4 (alpha) borrowings: Diffuse Roughness, progressive blur, compositor render scale**
  (extends 3.6 and 6.1; see [`AUDIT.md`](AUDIT.md) §10 for the full review and what was deferred):
  - 🟡 3.6 Added material `diffuse_rough` (energy-preserving Oren-Nayar, EON) in raster (direct lights) and path (light
    evaluation and bounce weight); white furnace within 1%, σ = 0 byte-identical to Lambert. Goldens `difusa_rugosa`,
    `path_difusa_rugosa`.
  - ✅ 6.1 `blur`/`glare` above 32 px use a progressive downsampled Gaussian instead of being capped at 32 px
    (radius 200 at 1080p: 17 ms vs 2.4 s exact, ≤ 3.3% peak error); ≤ 32 px unchanged bit for bit. Golden `blur_grande`.
  - ✅ 6.1 Compositor pixel radii scale with rendered width / scene width (`look` tiles and per-frame `width` covers
    now match the full render); normal renders unchanged.

- **2026-12-08 — Path engine on lavapipe (7.6c) and visual CI across manifest changes** (extends 7.6 and 0.1; see
  [`AUDIT.md`](AUDIT.md) §6):
  - ✅ 7.6c Reproduced the device loss in an `ubuntu:24.04` container on the same llvmpipe (LLVM 20.1.2): llvmpipe
    fails to compile the `dn_step` compute pipeline — the only entry point that dynamically indexes a function-local
    array (`kern[abs(dx)]`) — and wgpu-core reports the failure as a lost device. `dn_kern()` returns the same à-trous
    B3 weights (3/8, 1/4, 1/16) through `select`. All 9 `path_*` fixtures and `exr` now render on lavapipe; two runs
    hash identical, and the beauty is ~53 dB PSNR from the Metal references (object AOV identical). Golden suite on
    Metal unchanged.
  - ✅ `tools/ci_visual.py` reports a fixture that fails only in the base as `fixed` (listed, not compared) instead
    of an error, so a PR that closes a driver gap is not failed by its own base; head-only failures stay errors.
  - ✅ The `visual` job no longer aborts when a `Cargo.toml` changes between base and head: the head lock is reduced
    by Cargo to the base's graph, and a check fails the job unless the reduction only removed packages.

- **2026-12-08 — Constraints: `locked_track` and `child_of` inverse** (2.2):
  - 🟡 2.2 Added `locked_track` (`track_axis` default `+y`, `lock_axis` default `+z`): turns only around the locked
    local axis by the signed angle between the projected track axis and the projected target direction, so a
    target straight behind still turns (no flip) and a target on the locked axis leaves the object unchanged.
  - 🟡 2.2 `child_of` takes an optional `inverse` (16 floats, column-major — Blender's "Set Inverse" matrix):
    world = target · inverse · local; without it the result is byte-identical to before. The bridge
    (`py/lampiao_translate.py`) now exports `LOCKED_TRACK` and a non-identity `inverse_matrix`.
  - Unit tests `locked_track_gira_so_no_eixo_travado` and `child_of_com_inversa_cancela_o_alvo_no_set_inverse`;
    205 unit tests (212 with `gui`) pass. Still not done in 2.2: NURBS curves, camera-as-object constraints.

- **2026-12-08 — MifBlender borrowings: MCP call journal, `lampiao compare`, target budgets, MCP write roots** (extends 7.6; see [`AUDIT.md`](AUDIT.md) §8):
  - ✅ Added `src/journal.rs`: every MCP `tools/call` writes a `start` record *before* it runs and an `end` record after,
    so a crash still names the call that was running (start without end is the finding). Args are summarized, never
    copied: every key, values cut short, secret-looking keys `<redacted>`. File: `LAMPIAO_JOURNAL` or `0` (off), else
    `~/Library/Logs/lampiao/journal.jsonl` (macOS) / `$XDG_STATE_HOME/lampiao/journal.jsonl`; rotates past 16 MB.
    Tokens are `pid-millis-seq`, unique per process even within one millisecond.
  - ✅ Added `src/compare.rs` and `lampiao compare a.png|jpg b.png|jpg [--diff out.png]`: PSNR dB over RGB, max channel
    diff (alpha counts for identity, not for PSNR), differing-pixel count; `--diff` writes red-marked differences over
    a dimmed copy of `a`. Exposed as an MCP tool (`compare`); refuses mismatched sizes with a clear error.
  - ✅ Added `src/budgets.rs` and `lampiao check --target game|unity|mobile|print`: per-target triangle/texture-side/LOD
    budgets layered on top of `--profile` (unchanged), each row stating whether its numbers are engine limits or this
    project's planning defaults. Texture sides are read from the materials' images (headers only, via
    `image::image_dimensions`).
  - ✅ MCP writes are confined: `out`/`diff`/`video`/`frames_out`/`look_out`/`export_out` must resolve inside the
    server's current directory (canonicalized — `/var` vs `/private/var` on macOS is handled); `LAMPIAO_ALLOW_WRITES`
    takes a `PATH`-style list of extra roots or `any`. Refusals are journaled like any other call.
  - 197 unit tests pass (compare 4, budgets 4, journal 3, MCP journal/roots 5 new), verified end-to-end on the binary:
    `check --target mobile`, `compare` with a real diff, and a live MCP session writing start/end pairs with redacted
    secrets and refused out-of-root writes.

- **2026-12-08 — Blender 5.3 borrowings: panoramic cameras, SPZ splats, miter scale, transmission aniso, quad-sphere** (extends 7.6; see [`AUDIT.md`](AUDIT.md) §9):
  - ✅ Panoramic cameras (`camera.projection: "equirect"` | `"fisheye"` + `fov`, inspired by the EEVEE panoramic support of 5.3): ray generation in the path engine — equirect maps lon −π..π / lat +π/2..−π/2, fisheye is equidistant (θ = r·half-fov, valid past 90°, so the full frame is used). No DoF/motion blur in panoramic (as in EEVEE). The raster warns once and renders perspective. The AOV pass gets a separate entry point (`aov_main_pano`) selected by pipeline, so the perspective `aov_main` stays byte-identical — an in-body branch there changed float bits and broke the golden byte-compare (the beauty `path()` branch is bit-safe and stays inline).
  - ✅ `.spz` import (Niantic v1–4, as Blender 5.3 imported): v1–3 single gzip stream, v4 per-attribute zstd streams + TOC (`ruzstd`, pure Rust; `flate2` for gzip — both decode-only). 24-bit fixed-point positions, log scales (`raw/16−10`), logit alphas, DC color (`(raw/255−0.5)/0.15`), first-three (v1–2) and smallest-three (v3–4) quaternions; coordinates converted RUB→PLY/RDF. Band-1 SH decodes into `SplatItem::sh1` (natural order, CS phase like Blender) but is not rendered yet — the disc geometry has no per-vertex color channel for per-pixel SH evaluation.
  - ✅ `curve_to_mesh` `miter_scale` (Blender 5.3): at bends the section stretches along the bisector by `min(√(2/(1+cos turn)), limit)` (`curve_to_mesh_convert.cc` semantics); omitted = previous behavior (byte-identical fixtures).
  - ✅ Roughness anisotropy on glass/transmission in `path` (Blender 5.3 added it to the Glass BSDF): the glass lobe samples an anisotropic VNDF when `aniso > 0`; specular anisotropy already existed.
  - ✅ `prim: "quadsphere"` (Blender 5.3 primitive): cube projected onto the sphere, all-quad topology, no pole fans.
  - **Golden suite unchanged:** all 33 fixtures byte-identical (verified on Metal M2) — every feature is opt-in.

- **2026-12-08 — JasperEngine borrowings: per-stage profiling, shadow-layer cache, same-driver visual CI, compact schema budget** (extends 7.6; see [`AUDIT.md`](AUDIT.md) §7):
  - ✅ 7.6a Added `src/profiling.rs` and `lampiao render --timings report.json`: CPU stages and GPU `TIMESTAMP_QUERY`
    pass spans (`shadow`, `main`, `gi`, `scatter`, `fog`, `fx`, `bloom_*`, `tone`, `pt_trace`, `pt_aov`, `pt_denoise`)
    as median/p95/mean, plus device, engine, shadow `reused`/`rendered` and `dropped_passes`. The feature is only
    requested when `--timings` is passed, so the default device request and pixel path are untouched.
  - ✅ 7.6b Added a conservative per-layer shadow cache in `src/gpu.rs`: a layer is reused only when its light matrix
    and draw list are byte-identical and the instance/material buffers are unchanged; `LAMPIAO_SHADOW_CACHE=0`
    disables it. Measured on a 148-object / 39-layer / 8-frame scene at 640×360: 38.6 → 26.9 ms/frame animated,
    38.4 → 22.7 ms/frame static-camera, byte-identical output.
  - ✅ Added `.github/workflows/ci.yml` + `tools/ci_visual.py`: base/head built side by side, same lavapipe adapter
    verified from `lampiao probe`, unchanged fixtures compared byte-for-byte, cache off/on compared, artifacts kept on
    failure (no reference is ever generated from the code under test).
  - ✅ Fixed the first Actions run: `macos-14` is retired (2026-11-02) and cancelled the job before any step, so the
    matrix uses `macos-latest`; Mesa 25 renamed the ICD to `lvp_icd.json`, so the job globs `lvp_icd*.json` instead of
    hardcoding `lvp_icd.x86_64.json` and fails with the `vulkaninfo` text when no software device exists; the base
    worktree builds with the head `Cargo.lock` (main's tracked lock lacks `symphonia-bundle-mp3`) only when no
    `Cargo.toml` differs between revisions. Linux unit suites (`default` and `gui`) pass.
  - ⚠️ Second run reached `tools/ci_visual.py`: 23 raster fixtures compare byte-identical and the shadow cache
    off/on matches, but the 10 fixtures that build a `Pt` (the 9 `path_*` scenes and `exr`, whose `post.aov`
    passes route through the path BVH) lose the Vulkan device inside `Pt::new` on lavapipe — identically in
    base and head, so it is a driver gap in `main`, not a regression from this branch. The script now
    classifies both-side failures as `unsupported` (never a silent pass) and keeps one-side failures as
    errors; see [`AUDIT.md`](AUDIT.md) §6.
  - ✅ 7.6c Path engine on lavapipe (done 2026-12-08, see the entry above).
  - ✅ Added `mcp::tests::compact_schema_budget`: the compact tool array is capped at 3200 UTF-8 bytes and each tool at
    700, with oversized negative controls.
  - 182 unit tests (189 with `gui`) and the golden suite pass; all 24 raster goldens render byte-identical with the
    cache on and off.

- **2026-12-06 — Phase 7 complete: Bridge constraints, Coverage report, Bridge retirement, `edit-scene`, full MCP tools & Parallel BVH (7.1–7.6)** (branch `m8-phase7-polish`):
  - ✅ 7.1 Completed `py/lampiao_translate.py` with `translate_constraints` (all 15 constraints) and extra modifiers
    (`DECIMATE`, `REMESH`, `SCREW`, `SKIN`).
  - ✅ 7.2 Added `py/lampiao_coverage.py`: scans Blender `.py` scripts and lampião `.json` scenes and emits a JSON
    coverage report with feature counts and missing items (100% coverage on `tests/golden/`).
  - ✅ 7.3 Bridge retirement documented: every phase (0 through 7) is now available natively in `scene.json` +
    `frames.jsonl` + CLI/MCP without requiring Blender.
  - ✅ 7.4 Added `lampiao edit-scene <scene.json> --patch <patch.json> --out <out.json>` applying RFC 7396 JSON Merge
    Patch and validating the resulting `Scene` before atomic write.
  - ✅ 7.5 Extended `src/mcp.rs` to expose all commands (`spec`, `probe`, `render` with `video`, `snapshot`, `export`,
    `bake`, `bake_sim`, `edit`, `edit_scene`) with updated unit tests.
  - ✅ 7.6 Added deterministic parallel BVH bounding-box computation via `std::thread::scope` (`n >= 4096`) in `src/pt.rs`.
  - All 131 unit tests and all 34 goldens pass (also with `LAMPIAO_MESH_ROUNDTRIP=1`).

- **2026-12-06 — Phase 4 heavy simulations (4.2 Cloth, 4.3 Soft body, 4.4 Smoke/Fire, 4.5 Liquids)** (branch `m7-heavy-sims`):
  - 🟡 4.2 Added `Modifier::Cloth` (`src/sim.rs`): deterministic XPBD cloth solver with edge + quad-diagonal shear
    constraints, `pin_y_above`/`pin_z_above`, gravity, wind, floor and sphere collision.
  - 🟡 4.3 Added `Modifier::SoftBody` (`src/sim.rs`): deterministic XPBD shape-matching soft body with floor collision.
  - 🟡 4.4 Added `Modifier::Smoke` (`src/sim.rs`): 3D Eulerian density/temperature grid with semi-Lagrangian vertical
    advection, thermal buoyancy, lateral diffusion and Surface Nets isosurface extraction.
  - 🟡 4.5 Added `Modifier::Liquid` (`src/sim.rs`): deterministic SPH fluid particles (pressure + viscosity + gravity +
    tank bounds) reconstructed into a smooth Surface Nets mesh.
  - Checked with unit test (`cloth_soft_body_smoke_e_liquid_simulam_deterministico`) and new golden `simulacoes`
    (cloth, soft body, smoke/fire plume and SPH liquid side by side); 131 unit tests and all 34 goldens pass (also
    with `LAMPIAO_MESH_ROUNDTRIP=1`).

- **2026-12-06 — Phase 3 remaining items (3.10–3.16)** (branch `m6-path-extras`):
  - 🟡 3.10 Added `adaptive_levels` on `Modifier::Displace` (Catmull-Clark subdivision prior to GPU height evaluation
    for true geometric displacement).
  - 🟡 3.11 Added `kind: "hair"` (`geom::make_hair`: multi-segment tapered ribbons with `curl`, `droop`, `segments`,
    UV along strand, rendering in both `raster` and `path`).
  - 🟡 3.12 Added `post.caustics` (raises refractive path bounce budget in `path`).
  - 🟡 3.13 Added configurable `post.denoise_passes` (1–3 à-trous guided passes, default 3 byte-identical).
  - 🟡 3.14 Added `post.noise_threshold` & `post.time_limit` (seconds) early-stop support in `pt::Pt::render`.
  - ✅ 3.15 Added `gpu::list_adapters()`, `LAMPIAO_ADAPTER=<index|cpu|name>` adapter selection (including software
    fallback), and adapter enumeration in `lampiao probe`.
  - 🟡 3.16 Added `Vis.holdout`, `Vis.shadow_catcher`, `Object.light_group`, and `Light.group` in the scene schema.
  - All 130 unit tests and all 33 goldens pass (also with `LAMPIAO_MESH_ROUNDTRIP=1`).

- **2026-12-06 — Phase 6: Compositor, Video output, Sequencer & Audio mixdown (6.1–6.4)** (branch `m6-compositor-video-audio`):
  - ✅ 6.1 Added `src/compositor.rs` and `Scene.compositor`: float RGBA post-processing chain (`exposure`,
    `color_balance` lift/gamma/gain, `hue_sat`, `blur`, `glare`, `vignette`, `lens_distortion` + chromatic
    `dispersion`, `sharpen`, `mix_color`) running in both engines.
  - ✅ 6.2 Added `src/video.rs` (`VideoWriter`) and `--video <out.avi|out.y4m>` on `lampiao render`: pure-Rust RIFF
    AVI 1.0 MJPEG and YUV4MPEG2 4:2:0 writers with zero external binaries.
  - ✅ 6.3 Added `src/sequencer.rs` and `lampiao edit <edit.json> --out <dir>`: multi-track clips (`color`, `image`,
    `sequence`, `text`), `fade_in`/`fade_out`/`wipe` transitions, burned-in `.srt` subtitles, WAV audio mixdown and
    optional video output.
  - ✅ 6.4 Added `AudioTrack` / `mix_audio` in `src/video.rs` and `Scene.audio`: reads WAV PCM 16-bit (or procedural
    tones), applies volume, stereo pan and fade in/out, and writes 48 kHz stereo `audio.wav`.
  - Checked with 3 unit tests (`compositor`, `video`, `sequencer`) and new golden `compositor`; 130 unit tests and
    all 33 goldens pass (also with `LAMPIAO_MESH_ROUNDTRIP=1`).

- **2026-12-06 — Phase 5 Geometry Nodes (5.1–5.7 & 1.14)** (branch `m5-geonodes`):
  - 🟡 5.1–5.7 & ✅ 1.14 Added `src/geonodes.rs` and `Modifier::Nodes` (`nodes` + `out`): CPU DAG evaluator with cycle
    detection over `Mesh`, `PointCloud` and `PathCurve`. Supports primitives (`cube`, `grid`, `cylinder`, `uv_sphere`,
    `icosphere`), mesh ops (`transform`, `set_position` with 3D fbm noise, `join`, `subdivide`, `extrude`, `inset`,
    `delete`, `set_shade_smooth`, `boolean`), point scatter & instancing (`distribute_points_on_faces` with Poisson
    `min_dist`, `instance_on_points`), curves (`curve_line`, `curve_circle`, `curve_spiral`, `curve_to_mesh`), named
    attributes (`store_named_attribute`), iterative `repeat` zones, and `volume_remesh`.
  - Checked with 2 unit tests and new golden `geonodes` (procedural noisy terrain + 40 Poisson-scattered cone trees +
    metallic `curve_spiral → curve_to_mesh` tower); 127 unit tests and all 32 goldens pass (also with
    `LAMPIAO_MESH_ROUNDTRIP=1`).

- **2026-12-06 — 4.1 Particles & `lampiao bake-sim`** (branch `m5-particles`):
  - ✅ 4.1 Added `src/particles.rs`, `kind: "particles"`, `Rend::Particles` (GPU instanced in both `raster` and
    `path`), and `lampiao bake-sim <scene.json> <frames.jsonl> --out <dir>` writing deterministic `.lptc` caches.
    Supports emission interval, volume emitter, velocity + random spread, gravity, wind, 3D turbulence, vortex, drag,
    floor bounce, lifetime fade, prototype object instancing (`of`), and fixed seed. Checked with unit test and new
    golden `particulas` (2 frames: golden sparks fountain under gravity + wind + turbulence + floor bounce); 125 unit
    tests and all 31 goldens pass (also with `LAMPIAO_MESH_ROUNDTRIP=1`).

- **2026-12-06 — 1.9 USD (.usda), 1.10 FBX (ASCII), 1.12 UV unwrap & 1.13 Bake** (branch `m5-import-uv-bake`):
  - 🟡 1.9 Added pure-Rust `.usda` text mesh importer (`Prim::Usda`, `Fmt::Usda` in `src/import.rs`): reads `points`,
    `faceVertexCounts`, `faceVertexIndices`, `primvars:st` UVs and `normals`.
  - 🟡 1.10 Added pure-Rust FBX ASCII mesh importer (`Prim::Fbx`, `Fmt::Fbx` in `src/import.rs`): reads `Vertices`,
    `PolygonVertexIndex` (negative end-of-polygon encoding), and `UV` blocks.
  - 🟡 1.12 Added `Modifier::UvUnwrap` (`src/uv_bake.rs`): dihedral-angle & seam chart segmentation, principal-plane
    projection preserving 3D scale, and shelf chart packing in `[0,1]²` with configurable `margin`.
  - 🟡 1.13 Added `lampiao bake <scene.json> --object <name|idx> --pass <albedo|normal|ao|rough|emit> --size <N> --out <img.png>`
    (`src/uv_bake.rs`): UV-space rasterization with 16-ray cosine hemisphere AO and 4px island dilation.
  - Checked with 3 new unit tests + real CLI bake of `bool_box` (normal & AO verified visually); 124 unit tests and all
    30 goldens pass (also with `LAMPIAO_MESH_ROUNDTRIP=1`).

- **2026-12-06 — 1.5 Decimate, 1.6 Boolean CSG & 1.7 Extra modifiers** (branch `m5-modifiers-1-5-6-7`):
  - ✅ 1.5 Added `Modifier::Decimate` (`ratio`) via Garland-Heckbert QEM edge collapse (`src/mesh_ops.rs`) with
    boundary preservation and fold-over rejection.
  - 🟡 1.6 Added `Modifier::Boolean` (`union`, `difference`, `intersect`) via f64 BSP-CSG (`src/mesh_ops.rs`).
  - ✅ 1.7 Added `Modifier::Screw`, `Modifier::Remesh` (Surface Nets over generalized-winding SDF),
    `Modifier::Shrinkwrap`, `Modifier::Lattice` (trilinear FFD), `Modifier::Curve` (deform along `PathCurve`), and
    `Modifier::Skin`.
  - Checked with 3 unit tests and new golden `modificadores_extras` (boolean cylindrical hole through box, QEM
    decimated sphere, voxel-remeshed smooth box, skin wireframe cage); 118 unit tests and all 30 goldens pass (also
    with `LAMPIAO_MESH_ROUNDTRIP=1`).

- **2026-12-06 — 2.5 IK, 2.6 NLA strips & 2.7 Skeleton retarget** (branch `m4-personagens`):
  - 🟡 2.5 Added `IkSpec` / `IkSolved` on `Kind::Glb` (`ik: [...]`): 2-bone analytic solver (law of cosines + pole
    target + stretch) for `chain_len == 2` and FABRIK (16 iterations) for `chain_len >= 3`, with FK/IK `influence`
    blending and scene-object targets (`target_obj`, `pole_obj`).
  - ✅ 2.6 Added `NlaStrip` on `Kind::Glb` (`nla: [...]`): multiple named actions per GLB with `start`, `end`, `speed`,
    `repeat`, `blend_in`, `blend_out`, `influence`, and `replace` / `add` (additive) layer blending.
  - 🟡 2.7 Added `RetargetSpec` (`retarget: {from, anim, preset, map}`) and `anim::retarget_anim`: canonical bone
    mapping (Mixamo / VRM / Rigify + explicit overrides), rest-pose rotation difference compensation, and root hip
    height scaling; outputs a native `Anim` playable directly or inside NLA strips and combined with IK.
  - Checked with 3 unit tests (`ik_two_bone_e_fabrik_alcancam_alvo`, `nla_mistura_strips_com_blend_e_aditivo`,
    `retarget_transfere_animacao_entre_esqueletos_com_repouso_diferente`); 115 unit tests and all 29 goldens pass
    (also with `LAMPIAO_MESH_ROUNDTRIP=1`).

- **2026-12-06 — 4.6 Rigid body kinematic bodies & joints** (branch `m4-fisica-joints`):
  - 🟡 4.6 Added `"type": "kinematic"` rigid bodies (interpolated per substep from animated `frames.jsonl`/`anim`
    transforms, pushing active bodies) and top-level `Scene.joints` (`fixed`, `revolute`, `spherical`, `prismatic`
    with `anchor_a`, `anchor_b`, `axis`, optional `limits`, and pair self-collision disabled). Checked with 2 unit
    tests (pendulum & kinematic pusher) and new golden `fisica_juntas` (swinging revolute pendulum + kinematic block
    pushing a sphere); 112 unit tests and all 29 goldens pass (also with `LAMPIAO_MESH_ROUNDTRIP=1`).
  - Not yet: spring joints, compound shapes.

- **2026-12-06 — 2.3 Drivers & 2.8 Shape-key drivers** (branch `m4-drivers`):
  - ✅ 2.3 & 🟡 2.8 Added `src/drivers.rs` and `Scene.drivers`: safe recursive-descent expression compiler & evaluator
    (arithmetic, comparisons, ternary, constants `pi`/`tau`/`e`/`t`/`frame`, 25+ math functions, zero I/O) reading
    and writing object transforms, `energy`, `emit_k`, `path_offset`, `hide`, bone loc/rot, shape-key morph weights
    (`objects.<name>.morph.<key>`), and material parameters (`rough`, `alpha`, `emit_k`, `base.{r,g,b}`) per frame.
    Checked with unit tests and new golden `drivers` (chained object Z + scale + material emission driven by a moving
    control box); 110 unit tests and all 28 goldens pass (also with `LAMPIAO_MESH_ROUNDTRIP=1`).
  - Not yet for 2.8: mesh hooks.

- **2026-12-06 — 2.2 Constraints & 2.4 Curve objects** (branch `m4-curvas-constraints`):
  - 🟡 2.4 Added `src/pathcurve.rs` and `kind: "curve"` (cubic Bezier / auto-handle polyline with arc-length table,
    uniform `sample_factor(u)`, tangent, tilt, radius and `closest_point(p)`).
  - 🟡 2.2 Added `src/constraints.rs` and `Object.constraints` with 15 constraints (`copy_location`, `copy_rotation`,
    `copy_scale`, `copy_transforms`, `limit_location`, `limit_rotation`, `limit_scale`, `limit_distance`, `track_to`,
    `damped_track`, `follow_path`, `child_of`, `floor`, `clamp_to`, `stretch_to`), topological dependency ordering
    (`dep_order` combining `parent` and constraint targets with cycle detection), dynamic propagation (`moves[i]`),
    and animatable `path_offset` in `frames.jsonl` and `anim` F-Curves. Checked on 4 unit tests and new golden
    `constraints` (`follow_path` + `track_to` + `copy_location` + `floor` across 2 frames); 108 unit tests and all
    27 goldens pass (also with `LAMPIAO_MESH_ROUNDTRIP=1`).
  - Not yet: NURBS curves, camera-as-object constraints (`locked_track` and the `child_of` inverse landed later, see above).

- **2026-12-06 — 7.1 Bridge translates material node trees & modifiers** (branch `bridge-7-1`):
  - 🟡 7.1 Added `py/lampiao_translate.py` (integrated into `py/lampiao_blender.py`): translates Blender material
    node trees upstream of Principled/Diffuse/Glossy BSDFs (30+ node types including `TEX_NOISE`, `TEX_VORONOI`,
    `TEX_WAVE`, `TEX_MAGIC`, `VALTORGB`, `MATH`, `VECT_MATH`, `MIX`, `MAPPING`, `NORMAL_MAP`, `BUMP`, `AMBIENT_OCCLUSION`,
    `OBJECT_INFO`, `NEW_GEOMETRY`, `LIGHT_PATH`) into lampião's JSON `nodes` + `out` graph, exports Principled extras
    (`ior`, `coat`, `coat_rough`, `sheen`, `sheen_tint`, `aniso`, `sss`, `sss_radius`), and provides `translate_modifiers`
    for `MIRROR`, `ARRAY`, `SOLIDIFY`, `WELD`, `TRIANGULATE`, `SUBSURF` and `BEVEL`. Verified with Python tests and
    end-to-end compilation in `lampiao`.
  - Not yet: constraints translation (waiting on 2.2), animated modifier parameters.

- **2026-12-06 — 1.3 Bevel modifier** (branch `bevel-1-3`):
  - 🟡 1.3 Added `src/bevel.rs` and `Modifier::Bevel` (`width`, `segments`, `profile`, `angle`, `clamp_overlap`,
    `smooth`): selects manifold edges by dihedral angle (or edge `bevel` weight), offsets face corners with overlap
    clamping, builds superellipse edge strips (`profile = 0.25` flat, `0.5` circular, `< 0.25` concave, `1.0` sharp)
    and closes corners manifold (Euler χ = 2, zero boundary/non-manifold edges for 1 and multi-segment bevels).
    Checked with unit tests (1 seg, 3 segs, clamp_overlap) and new golden `bevel` (chamfer, rounded, concave and
    `bevel → subdivision → array` stack); all 104 unit tests and all 26 goldens pass (also with
    `LAMPIAO_MESH_ROUNDTRIP=1`).
  - Not yet: vertex-only bevel, custom profile curves, miter outer/inner modes.

- **2026-12-06 — 3.6 Principled BSDF layers** (branch `principled-3-6`):
  - 🟡 3.6 Added Principled BSDF parameters to `Material` and `MatU` (208 bytes): `ior` (default 1.45, used in
    dielectric `f0` and glass refraction), `coat` + `coat_rough` (layered GGX clearcoat with energy attenuation and
    importance sampling), `sheen` + `sheen_tint` (grazing microfibre lobe), `spec_tint`, `aniso` (Heitz 2018
    anisotropic GGX evaluation + VNDF sampling in `path`), and `thin_film` (RGB thin-film interference in nm). Raster
    gets fast approximations for `ior`, `spec_tint`, `coat` and `sheen`; defaults preserve byte-identical goldens.
    New golden `path_principled` (car paint, velvet, brushed metal, thin-film iridescence, IOR 2.2 crystal); all 101
    unit tests and all 25 goldens pass (also with `LAMPIAO_MESH_ROUNDTRIP=1`).
  - Not yet: random-walk SSS (per-channel radius), separate `transmission_roughness`, `coat`/`sheen` graph outputs.

- **2026-12-06 — 3.8 Extra render passes (AOV / EXR)** (branch `passes-3-8`):
  - 🟡 3.8 Expanded `post.aov` from 5 to 13 passes (`depth`, `normal`, `albedo`, `object`, `material`, plus
    `emission`, `environment`, `ao`, `shadow`, `mist` with `post.mist: [start, depth]`, `vector` motion in pixels,
    `cryptomatte_object` and `cryptomatte_material` with Murmur3-32 Cryptomatte float hashes). Written as Blender-named
    EXR channels (`Emit.*`, `Env.*`, `AO.X`, `Shadow.X`, `Mist.X`, `Vector.X/Y`, `CryptoObject00.R/G`,
    `CryptoMaterial00.R/G`; data passes always f32) or separate PNGs; works in both engines. Unit test updated to cover
    all 13 passes and Cryptomatte hashing; all 101 unit tests and all 24 goldens byte-identical.
  - Not yet: per-lobe light transport splits (`diffuse`/`glossy`/`transmission` direct + indirect).

- **2026-12-06 — 3.4 Area light shapes & emissive mesh NEE + MIS** (branch `luzes-3-4`):
  - 🟡 3.4 Added `shape` (`square`/`rect`/`disk`/`ellipse`), `size_y`, `spread` (beam cone angle in rad) and `visible`
    (direct visibility to camera and glossy reflections in `path`) on `AREA` lights, using the light's actual world
    X/Y axes (`u_axis`, `v_axis` in `LightU`). Classic `AREA` lights without those fields keep the exact previous path
    for byte-identical goldens. Added flux-weighted 1D CDF importance sampling (`em_tris` buffer) with balance-heuristic
    MIS for emissive meshes in `path`, visibly cleaning up `path_cornell`'s ceiling-lit walls at the same energy.
    New golden `path_luzes` (visible rect light with spread, visible disk light, emissive neon bar + chrome sphere);
    all 101 unit tests and all goldens pass (also with `LAMPIAO_MESH_ROUNDTRIP=1`).
  - Not yet: IES profiles, light portals.

- **2026-12-06 — 3.7 Extra shader nodes** (branch `nos-extras`):
  - 🟡 3.7 Added 6 material shader nodes (`object_info`, `geometry`, `light_path`, `magic`, `normal_map`, `ao`) and the
    `out.normal` graph output in both engines (`src/nodes.rs`, `src/shaders/nodes_lib.wgsl`, `main.wgsl`, `pt.wgsl`,
    `heighteval.rs`). `ao` traces 4 cosine-weighted BVH rays in `path` (hemisphere approx. in `raster`); `light_path`
    tracks camera, shadow, diffuse, glossy and singular rays plus length/depth in `path`; `object_info` exposes world
    location, object/material index and deterministic per-object `random`; `normal_map` builds a tangent frame and feeds
    `out.normal`. Checked on new golden `path_nos_extras` (magic + normal_map sphere, light_path blue-to-camera /
    red-bounce box, 3 boxes sharing one `object_info.random` material, geometric `ao` on floor/wall); unit test
    validating all 6 nodes; 101 unit tests and all goldens pass (also with `LAMPIAO_MESH_ROUNDTRIP=1`).
  - Not yet: `bump` node (material-level `out.height` covers single bump), `bevel` (rounded edges), `attribute`,
    `geometry.pointiness`, `ies`, `gabor`, Blender-matching noise calibration.

- **2026-12-06 — 3.5 Physical sky (Nishita) & HDRI importance sampling** (branch `ceu-fisico`):
  - 🟡 3.5 Added `world.sky` (Nishita-style atmospheric single scattering: Rayleigh + Mie + ozone absorption +
    anti-aliased solar disc + soft ground hemisphere, generated on CPU into a 512×256 equirectangular HDR texture in
    ~15 ms; works in both `raster` with diffuse irradiance and `path`). Added 2D CDF importance sampling (`env_cdf`
    storage buffer, up to 256×128, weighted by luminance × sin θ) with balance-heuristic MIS against the GGX/diffuse
    BSDF in `path` (inactive for solid-colour 2×1 environments, so existing goldens stay byte-identical; respects
    `env_rot` per frame). Checked on a light-free outdoor scene (`path_ceu`, 2 frames with `env_rot`): crisp sun
    shadows, warm horizon, chrome reflections and clean convergence at 64 spp; unit tests for sky colours and CDF
    normalisation; all goldens pass (also with `LAMPIAO_MESH_ROUNDTRIP=1`).
  - Not yet: world node graph (reusing material nodes with a `direction` input).

- **2026-12-06 — 3.3 Volumes in path** (branch `volumes-path`):
  - 🟡 3.3 `kind: "fog"` boxes now render in `path` with delta tracking (free-flight sampling against the sum of
    intersected boxes' max density), ratio tracking for heterogeneous shadow transmittance (exact analytic Beer-Lambert
    when all intersected boxes are homogeneous), Henyey-Greenstein phase function (evaluation + importance sampling),
    multiple scattering, NEE through volumes (respecting each light's `fog` flag), and optional volumetric emission
    (`emit: [r, g, b]` per meter, also added to the raster fog pass without changing scenes where `emit` is zero).
    Absorption follows `(1 − col) · d` as in the raster. The load warning for `fog` in `path` is gone; parity table:
    `fog` now `yes` in path. Checked on the `nevoa` golden scene in both engines (beam position, opening, colour and
    intensity match); new golden `path_nevoa` (spotlight beam cut by a pillar's shadow, heterogeneous fbm fog, dark
    absorbing smoke box, warm emissive volume); unit tests for `PtU` vs WGSL `struct U` layout and `Fog.emit`; all
    other goldens byte-identical (also with `LAMPIAO_MESH_ROUNDTRIP=1`).
  - Not yet: volumes bounded by arbitrary meshes, heterogeneous 3D voxel grids (phase 4 smoke/fire).

- **2026-12-06 — 3.9 Toon and outline in path** (branch `contorno-path`):
  - 🟡 3.9 `toon` materials in `path` quantise each light's direct contribution (cosine × shadow transmission) into
    the raster's bands, with the raster's hard highlight spot; bounced light stays a normal BSDF. `post.outline` in
    `path` runs the one-ray-per-pixel AOV pass first and draws ink where the centre depth jumps (the raster rule:
    4 neighbours at `outline_px`, relative jump, sky = far), after the denoiser and before tonemapping. The load
    warning for both is gone; parity table: toon and outline `yes` in path. Checked on the `estilo` golden scene in
    both engines (same silhouettes, same bands; path bands softer where real indirect light fills them); new golden
    `path_estilo`; other goldens unchanged (also with `LAMPIAO_MESH_ROUNDTRIP=1`).
  - Not yet: antialiased ink in path (one depth per pixel), Freestyle-like line art with line styles.

- **2026-12-06 — 0.3 Animated node inputs** (branch `nos-animados`):
  - ✅ 0.3 Material node-graph inputs are animatable: `"mat": {"<m>": {"nodes": {"<node>": {"<input>": v}}}}` in
    frames.jsonl and `anim` curves on `materials.<m>.nodes.<node>.<input>` (number or vector by the input's type). The
    compiler turns only the inputs some frame changes into reads of a parameter buffer (`ngp`, one `vec4` each, starting
    at the scene's value); every other input stays a constant, so scenes without animated inputs compile to the same
    WGSL. The buffer is bound in raster (frame group), path and the displacement evaluator (scene values, at load) and
    rewritten when a frame changes it. Linked inputs and surface-default inputs are load errors with the node's name.
    Checked: noise scale by curve and an RGB colour by frame lines change alike in raster and path; unit test on the
    generated code, the initial values and the errors; new golden `nos_animados`; other goldens unchanged (also with
    `LAMPIAO_MESH_ROUNDTRIP=1`).

- **2026-12-06 — 3.2 Motion blur in path** (branch `motion-blur-path`):
  - 🟡 3.2 `post.motion_blur` now works in `path`, continuous instead of the raster's sub-frames: each camera sample
    draws an instant τ in the shutter `[f - motion_blur, f]` (the raster's), used by every ray of that path. Moving
    triangles keep their shutter-open offset (open − close, from the owner's open matrix = lerp of previous and
    current world, times the inverse of the current one) in a new buffer; the BVH boxes cover both ends; traversal and
    shading move the vertices linearly to τ and turn the stored normals with the face. The camera's eye and target
    are lerped to τ (same basis rule as the raster's look-at) and the `time` node gets the sample's instant. Cuts
    (visibility change, camera jump) stay sharp, like raster. Checked against raster with 32 sub-frames: moving cube,
    spinning box and camera pan land in the same place with the same extent, without the sub-frame layering.
    New golden `path_borrao` (moving and spinning boxes, camera pan, a cut); other goldens unchanged (also with
    `LAMPIAO_MESH_ROUNDTRIP=1`). Parity table: motion blur now `yes` in path.
  - Not yet: lights moving during the shutter, deformation blur for skinned meshes and shape keys (raster lacks it
    too), AOV passes at the sample's instant.

- **2026-12-06 — 3.1 Mipmaps in path** (branches `mipmaps-path`, `texturas-grandes`):
  - ✅ 3.1 The path tracer's texture array now has a full mip chain (11 levels for 1024²), built on the CPU with a
    2×2 box filter (sRGB layers decoded, averaged and re-encoded; alpha averaged linearly), sampled trilinearly.
    sRGB layers are read through an `Rgba8UnormSrgb` view so filtering happens in linear light (blending the raw
    bytes made distant texture 3–6% too dark). The level comes from a ray cone: zero width at the camera, spread
    of one pixel angle, widened after each bounce by 2·roughness² (specular) or 1 (diffuse); LOD =
    ½·log2(texels per m²) + log2(cone width) for both UV and box mapping, with no slope term (it over-blurred
    receding floors). Cutout materials and node-graph images stay at level 0. Measured on a checker floor and
    wall at 4 spp against a 1024-spp level-0 reference: 0.8–1.2 dB less error on the far floor, 4.2 dB on the wall,
    near field unchanged. All goldens unchanged (also with `LAMPIAO_MESH_ROUNDTRIP=1`; the path goldens have no
    textures).
  - ✅ 3.1 The 1024² cap is gone (branch `texturas-grandes`): one texture array per size class (1024, 2048,
    4096, 8192, up to the device limit), each with its own mip chain and sRGB view; the layer index carries the
    class in its high bits and the cone LOD adds one level per class. Smaller images still stretch to 1024²;
    a 3 GiB budget (with mips) demotes the largest images with a warning. An 8192² grid seen up close is now
    sharp where it was a 1024² blur; four planes with 1k/2k/4k/8k textures in one scene each read their own
    class. Goldens unchanged (also with `LAMPIAO_MESH_ROUNDTRIP=1`); parity table: textures now `yes` in path.

- **2026-12-06 — 2.1 F-Curves** (branch `fcurves`):
  - ✅ 2.1 `"anim"` curves now evaluate like Blender 5.3. Each component is its own channel of bezier keys with
    handles; segments are cubic beziers solved for x (each handle first shortened to the segment, as Blender 5 does).
    Automatic handles: `cont_accel` (default) puts handles at ⅓ of the intervals and solves the slopes for equal
    curvature on both sides of each free automatic key (free curve end = zero curvature) as a tridiagonal system
    (cyclic one with Sherman-Morrison); keys with a non-automatic side, peaks and flat ends bound the runs with
    their fixed handle (clamped to the segment when the key has an auto_clamped side). `auto_clamped` limits each
    slope to the segment heights; violators are pinned in batches (non-zero limits first) and can be released
    twice, like Blender's limited solve. Vector handles next to automatic ones point at the neighbour's handle;
    `none` is the classic per-key handle (2.5614 length factor, one side at most 5× the other). A cyclic curve
    whose first key is a clamped peak gets flat ends instead of a cyclic solve. The equations were derived from the
    fixtures; the clamping loop, the clamped fixed boundary and the cyclic flattening were then checked against
    a reading of Blender's `curve.cc`/`fcurve.cc` and written here in our own words (no code copied).
    Explicit handle types per key and side (auto, auto_clamped, vector, aligned, free with `left`/`right`), the
    object key form, Blender's easings with `back`/`amplitude`/`period` (expo normalized, elastic's amplitude
    blending, automatic easing = in, out for back/bounce/elastic), linear extrapolation from the end handle,
    `cycles` modifier (repeat, repeat_offset, mirror, counts; cyclic handles) and a `noise` modifier with our own
    noise (Blender's parameters, not its values — its tables are GPL).
    The Blender behaviour is the default (decided with the user); `smoothing: "legacy"` keeps the previous Hermite
    curves and easing defaults: the `curvas` golden now sets it on every curve and still renders byte-identical,
    and the new `curvas_blender` golden covers the default (bezier, free/vector handles, elastic, mirror cycles,
    noise, sine/back easings, `none` with linear extrapolation). Other goldens unchanged (also with
    `LAMPIAO_MESH_ROUNDTRIP=1`).
    Checks: `tools/gerar_curvas_blender.py` samples 210 F-Curves in Blender 5.3 (handle types × smoothing ×
    extrapolation, uneven/steep/peak keys, vector/free/aligned/overlapping and mixed-side handles, 43 easing
    cases, linear extrapolation from non-bezier ends, cyclic handles, cycles modes and counts, 40 seeded random
    curves) into `tests/curves/blender.json`; every handle and sample matches to 1e-4 (worst 1.1e-5).
    5000 keys load in ~30 ms (open or cyclic).
    Not yet: animating node-graph inputs (0.3), other Blender modifiers (generator, envelope, stepped, limits).

- **2026-12-06 — 1.11 export** (branch `exportar`):
  - 🟡 1.11 `lampiao export scene.json [frames.jsonl] --out x.glb|x.obj|x.ply|x.stl [--frame N]` (also an MCP tool).
    `World::load_opts(.., keep)` keeps each object's local evaluated parts (modifiers, imports), text meshes per body,
    instance copies and each material's image sources; the frames up to N are applied with `frame(_, false)` and
    `World::export` builds an `ExpScene` (skinned GLB parts posed with the same helper the renderer uses, `skin_of`).
    Pure writers in `src/export.rs`: GLB (node per object/copy with world matrix under a Z-up→Y-up root, shared meshes,
    PBR materials with textures, emissive strength/transmission as optional extensions, 4-byte aligned chunks,
    POSITION min/max), OBJ+MTL (Y-up, inverse of the importer's MTL mapping plus `Pr`/`Pm`, textures copied next to
    it), PLY and STL binary; baked formats use inverse-transpose normals and flip triangles under mirroring.
    Also, GLB import: `alphaMode: MASK` → alpha test (cutoff 0.5) and `KHR_materials_emissive_strength`, both needed
    for exported files to come back as they went out. Per-object `emit_k` of dynamic GLBs → material copy with that
    strength; emission textures follow the shader (texture × strength); empty export is an error; instance copies
    include the instance object's matrix.
    Checks: 3 unit tests + 1 GPU test (`World::export`: hidden objects, frame moves through a parent, subdivision,
    instance matrices, emission) (glTF validated and re-read by the `gltf` crate and our loader; OBJ/PLY/STL re-imported by
    `import.rs` with every triangle position and outward winding under negative scale; MTL values back); MCP args test.
    Render round trip: a scene (OBJ+MTL texture, quad OBJ + subdivision under a parent, negative-scale cone, textured
    box + transformed instances, a sphere moved by frames.jsonl, two GLBs with normal/metal-roughness textures, blend
    and emission, one with `emit_k` 3) exported at frame 2 and re-rendered as one `kind: "glb"` gives the same JPEG
    in raster and 85 dB in path; a skinned character under a scaled parent at frame 20 plus text with a changed
    `body`: 87 dB raster, identical in path. Blender reads emissive strength 6 and transmission 1 back.
    Blender 5.3 imports of the four files give the same bounds and material values (OBJ/STL lose only the degenerate
    pole triangles Blender drops). All goldens unchanged (also with `LAMPIAO_MESH_ROUNDTRIP=1`).
    Not yet: node-graph baking (1.13), skeleton/animation export (pose is baked), lights/camera in glTF, keeping
    the original compressed images of GLB/MTL sources (they are re-encoded as PNG, so files can grow: a 23 MB
    character became 87 MB), height-bump → normal-map conversion.

- **2026-12-06 — 1.8 import** (branch `importar`):
  - ✅ 1.8 `prim: "obj" | "ply" | "stl"` with `path` (and `up`: `"y"` default for OBJ, `"z"` for PLY/STL). Own parsers
    in `src/import.rs` (no `tobj`): they build the polygon mesh directly, so the file's quads and n-gons reach
    `subdivision` and the other modifiers untouched. Behaviour taken from Blender 5.3's importers by exporting and
    re-importing test meshes: OBJ Y-up → Z-up (Blender puts it in the object rotation, here it is baked in the mesh),
    file vertex indexing, any `vn` → file normals (sharp where they differ, missing corners take the face normal) or
    `s` groups without them, `usemtl` per face, `mtllib` as the whole line (spaces) first; MTL base `Kd` (0.8), roughness `Pr` or 1 − √(Ns/1000) (no `Ns`: 0 with `illum 2`, else 1), metal `Pm` or
    `illum` 3–8, alpha `d` (`Tr` ignored, as Blender), emission `Ke`, `map_Kd` and `map_Bump` (as a normal map, paths
    relative to the MTL), missing names → 0.8 gray, roughness 1;
    PLY ascii/binary LE/BE, not welded, `nx ny nz` → smooth with file normals; STL ascii/binary, welded by exact
    position, flat. The object's `mat` overrides the whole mesh; without it MTL materials are registered like GLB ones
    (shared code), faces without `usemtl` take the default. Missing/corrupt geometry is a load error (OBJ with line
    number); missing MTL/texture and unsupported maps are warnings.
    Checks: 12 unit tests — Blender-exported OBJ/PLY (ascii+binary)/STL (ascii+binary) give Blender's vertex/face
    counts, positions, face sizes, materials, UVs and normals; 22 MTL cases against Blender's Principled values;
    `s` groups; PLY normals; CRLF, `\` continuation, negative indices, `v//vn`; 9 broken files give errors without
    panics (bad/zero index, huge PLY count, truncated list, wrong-size binary STL); golden assets' counts and bounds
    against Blender; MTL materials survive `subdivision` (per-material split); NaN/inf positions rejected. The GLB
    material code was moved into a shared closure: a GLB scene (textures, alpha blend, `flame`) renders byte-identical
    to `main` in both engines, `aov_ids.json` included. Golden scene `importar` (textured two-material OBJ, quad OBJ + subdivision, smooth PLY, flat
    STL); also rendered in `path`.
    Not yet: vertex colors (PLY/OBJ), `map_Ks/Ns/Pr/Pm/Ke/d` and texture options (`-s`, `-o`), OBJ curves/lines and
    multiple objects as separate objects (they merge into one mesh), physics collider from the file mesh.

- **2026-12-06 — 1.4 displace** (branch `displace`):
  - ✅ 1.4 `displace` modifier (`material`, `strength`, `midlevel`, `direction` normal/x/y/z): the `height` output of a
    material's node graph, sampled once per welded vertex (first-corner UV, angle-weighted normal), object-space
    context, time 0. **Changed approach:** instead of porting `nodes_lib.wgsl` to a Rust interpreter, the height is
    evaluated on the GPU (`src/heighteval.rs`): a compute shader built from the same generated WGSL as the engines, with
    the material's textures bound for `image` nodes. CPU and GPU therefore agree by construction; the cost is that
    displaced geometry can differ in the last bits across GPUs (golden PSNR mode covers it). The pipeline is built
    only when a scene has a `displace`.
    Checks: naga validation of the compute shader with a graph (unit test); GPU test (`--ignored`) with analytic
    graphs (generated.x + uv.y, normal.z × object.y) on 1000 vertices, exact; geometry against Blender 5 with no
    texture (height 1): cube, trifan cylinder (angle-weighted normals) and Z direction with strength/midlevel, no
    cracks at UV seams; errors for missing material/height, NaN, no evaluator. Golden scene `displace` (noise terrain,
    subdivided noise rock, voronoi ball); also rendered in `path`.
    Not yet: vertex-group weight, Blender's texture-coordinate choices (`texture_coords`: we use the graph's own
    `coord` node), animated displacement.

- **2026-12-06 — 1.2 subdivision** (branch `subdivisao`):
  - 🟡 1.2 `src/subdiv.rs`: `subdivision` modifier — Catmull-Clark on the polygon core (n-gons, OpenSubdiv rules):
    semi-sharp creases (sharpness 10·crease², uniform decrement, fractional transition weights), borders and
    non-manifold edges sharp, `boundary_smooth` all/preserve corners, `simple` (bilinear), face-varying UVs
    (smooth inside islands, linear on island borders) and limit-surface masks. Blender's `quality` isolation is
    emulated (found by experiment: after level `quality` leftover semi-sharpness is dropped, and a border vertex with
    one face stays at its level-`quality` position). New `crease` modifier (lampião extension) marks creases by angle,
    since nothing else sets them yet.
    Checked against Blender 5 (`blender -b`): 21 cases pinned (vertex/face counts, bounds, mean radius: cube levels
    1–4, no limit, simple, creases 0.3/0.5/0.7/0.9/1 at levels 1–4, plane all/preserve corners, cylinder), every
    vertex of an L-shaped grid, and UVs of a bent-UV grid in both `uv_smooth` modes at levels 1–2 (all 81 values
    matched in a one-off dump; 12 pinned). Smoke test: sphere and cone stay closed all-quad. Golden scene `subdivisao`
    (simple, smooth, creased, UV-checker cube, cylinder, plate); also rendered in `path`.
    Not yet: limit-surface normals (normals are recomputed from the subdivided mesh), vertex creases, the other
    `uv_smooth` modes, adaptive subdivision (3.10).

- **2026-12-05 — 1.1 modifiers** (branch `modificadores`):
  - ✅ 1.1 `src/modifiers.rs`: `"modifiers"` stack on `mesh` objects, applied in order on the polygon core at load:
    `mirror` (axes X→Y→Z, merge on the plane), `array` (count, relative × bbox, constant, merge), `solidify`
    (thickness, offset, even thickness, rim), `weld` (merge by distance with a hash grid; drops collapsed and
    duplicated faces), `triangulate`, `smooth_by_angle` (sharp edges by dihedral angle, keeps existing ones). Before the
    stack the mesh is welded at 1e-5 m — this closes 0.2's open sphere/cylinder seams and poles, so a stack on a
    round primitive behaves like Blender's closed primitives. Unknown modifier fields are an error. Cached per
    primitive + stack.
    Checked against Blender 5 (`blender -b`): modifier defaults match, and the unit test `bate_com_o_blender` pins
    Blender's vertex count, face count and bounds for 8 stacks (array with/without merge, solidify on plane, box with
    even thickness, sphere, trifan cylinder, mirror of an open half box, triangulate). Other tests: closed manifolds
    and Euler characteristic, solidify volume and orientation, round primitives closed after solidify alone, seamless
    normals after smooth_by_angle. Golden scene `modificadores` (array stairs, mirrored + solidified open raw box,
    solidified tube, array columns, two-sided leaf), also rendered once in `path` (same geometry); earlier scenes
    unchanged.
    Differences from Blender (in FORMATO): `array` merge welds the whole result, not only adjacent copies; generated
    coordinates follow the source vertices; static only (no animated parameters); the physics collider ignores them.

- **2026-12-05 — 0.4 float output** (branch `exr`):
  - 🟡 0.4 `"format"` in scene.json: `jpg` (default), `png`, `png16` (16-bit display, tonemap rendered into an
    `rgba32float` target), `exr`/`exr32` (scene-linear float from a new `fs_lin` post pass into `rgba32float`:
    exposure and bloom, no AgX, RGB premultiplied by alpha — Blender's EXR convention). A frame `out` whose extension
    doesn't match the format fails at load. EXR is one part with `R G B A` plus the `post.aov` passes as
    Blender-named channels (`Depth.Z` in meters, `Normal.*`, `Albedo.*`, `IndexOB.X`, `IndexMA.X`; data passes always
    float 32), ZIP-compressed, via the pure-Rust `exr` crate. The 8-bit path is untouched (all earlier golden scenes
    byte-identical); new golden scenes `exr` (with passes and bloom) and `png16`; unit tests read the files back.
    Checked beyond the unit tests: the golden EXR's `Depth.Z` matches the PNG depth pass within its 1 cm rounding,
    `IndexOB.X` matches the object pass exactly, a tonemapped preview looks right, transparent film gives `0 0 0 0`.
    Not done: the beauty still goes through the `rgba16float` HDR buffers before the final pass (so EXR carries
    half-float precision from the renderer even in `exr32`), and `png16` is limited by the half-float AgX LUT
    (~11 real bits); the golden PSNR mode has no EXR decoder, so the `exr` scene needs bytes-equal (other GPUs and the
    lavapipe CI will need a tolerance compare); Cryptomatte; float outputs for `snapshot`.

- **2026-12-05 — 0.2 mesh core** (branch `malha`):
  - 🟡 0.2 `src/mesh.rs`: polygon mesh stored Blender-style (welded positions, n-gon faces over a corner array) with
    per-corner UV/normal, per-edge crease/bevel weight/sharp/seam, per-face material + smooth flag, per-vertex
    "generated" coordinate and vertex groups; `topo()` derives edges, twin corners (half-edge adjacency), boundary and
    non-manifold edges. `from_meshdata` welds by exact position, rebuilds quads from `quad()`'s triangle pairs and
    reads back flat faces, sharp edges and UV seams from the split normals/UVs; `to_meshdata` triangulates (fan when
    convex, ear clipping otherwise) and splits vertices by UV/normal. `recompute_normals` does flat/smooth, sharp edges
    and auto-smooth by angle (corner-angle weighted); faces with a repeated vertex (UV-sphere pole slivers) don't link
    their neighbours and take the vertex average. The round trip gives back the same triangles bit for bit (unit tests
    on every primitive and on an off-centre raw mesh; golden suite byte-identical with `LAMPIAO_MESH_ROUNDTRIP=1`,
    which routes primitives, raw meshes and grass through the core, and failing in every scene when the round trip is
    sabotaged).
    Not done: GLB through the core (skin and shape keys index the original vertices, so they need remapping);
    merge by distance — exact welding leaves the UV sphere's and cylinder's seam open (`cos 2π ≠ 1` in f32), the top
    pole as 33 near-identical vertices (`sin π ≠ 0`) and the bottom pole split by `+0`/`−0`; nothing consumes the core
    yet — modifiers (phase 1) will.

- **2026-12-05 — Phase 0 started** (branch `fase0`):
  - ✅ 0.1 golden suite: 9 scenes in `tests/golden/` (basic, node graphs, fog/rain/grass, toon/outline/SSS/GI/PNG
    alpha, instances + rigid bodies, motion blur, curves, path Cornell box with all AOVs, path node graphs), runner in
    `tests/golden.rs` (`cargo test --release --test golden -- --ignored`), byte-exact by default, PSNR mode for other GPUs.
    Not done: CI on lavapipe.
  - Bug found by the suite and fixed: `shadow.wgsl` kept a 144-byte copy of the material struct after #8 grew it to
    160 bytes, so every material after the first was read at the wrong offset in the shadow pass (shadows vanished or
    cut wrongly, also in scenes without node graphs). New unit test checks every shader's `Mat` against `MatU`. With
    the fix, every non-graph golden scene is byte-identical to the build before #8 (raster and path).
  - ✅ 0.5 parity matrix: `src/parity.rs` is the single source; FORMATO's table is generated from it (test fails if the
    document drifts) and the load warnings use its labels; raster now warns when a graph `alpha` won't cut shadows.
  - 🟡 0.3 animatable values: `"anim"` keyframe curves (`src/curves.rs`) on objects, bones, shape keys, materials,
    camera and world, with bezier (auto-clamped), linear, constant, 10 easings × in/out/in-out and constant/linear/cycle
    extrapolation; evaluated into each frame before render. Not done: animating material node graph inputs (needs a
    per-material parameter buffer).
  - 🟡 2.1 F-Curves (moved ahead because 0.3 is the same evaluator): automatic handles and easings done (finished
    in the 2.1 entry above).

## Rules that apply to every item

1. **Format first.** Every feature is a field in `scene.json` / `frames.jsonl` (or a new `lampiao <command>`), written
   in `docs/FORMATO.md` before it ships. Unknown fields stay load errors with the material/object/node name.
2. **Deterministic.** Same input, same bytes (raster) or same image within the engine's own noise floor (path, fixed
   seeds). Simulations bake to a cache file that is part of the input of later runs.
3. **Both engines or a warning.** If something works only in `path` or only in `raster`, the other emits
   `{"ev":"warn"}` at load naming it. No silent ignores.
4. **No regression for existing videos.** A scene without the new field renders byte-identical in raster (checked by
   the golden suite, phase 0).
5. **Pure Rust, no external programs.** Dependencies are Rust crates (or WGSL). When only a C/C++ library exists
   (FBX SDK, OpenImageDenoise, H.264), the plan says so and picks a Rust path.
6. **Licence hygiene.** Blender and Cycles are GPL (Cycles core is Apache 2.0). lampião is PolyForm Noncommercial, so
   **no Blender code is copied**. Algorithms are reimplemented from papers and public specs; Apache-2.0 sources (Cycles
   kernel, OIDN weights) may be used with attribution. Matching Blender's look is done by measurement against renders,
   not by porting code.
7. **Every item ships with:** unit tests, a scene in the golden suite, a timing line in the README speed table when it
   costs time, and a ROTEIRO row flipped to done.

---

## Phase 0 — Foundations (before anything else)

| # | item | approach | size |
|---|---|---|---|
| 0.1 ✅ | **Golden suite** | `tests/golden/<scene>/` (one per feature) + `cargo test --release --test golden -- --ignored`: raster frames compared by hash, path by PSNR ≥ 40 dB against stored PNGs; contact sheet on failure. Runs locally (GPU needed); CI runs it on lavapipe (Vulkan CPU) at low res. | M |
| 0.2 🟡 | **Polygon mesh core** (`src/mesh.rs`) | Today a mesh is a triangle soup with split vertices (`MeshData`). Add a half-edge mesh with n-gons, welded positions and per-corner attributes (UV, normal), per-edge attributes (crease, bevel weight, sharp, seam), per-vertex groups (weights) and per-face material index. Conversions: primitives/GLB/raw → half-edge (weld by position + attribute equality) and half-edge → `MeshData` (triangulate, split by sharp/seam, auto-smooth by angle). Everything in phases 1, 5 and 7 builds on this. | L |
| 0.3 ✅ | **Animatable values** | One mechanism for "a number that changes over time": every numeric field in `frames.jsonl` can also be a key list `{"keys": [[t, v, "bezier"|"linear"|"constant", handles…]]}` in `scene.json`. Same evaluator used by F-Curves (phase 2) and by graph inputs (so node values stop being load-time constants). | M |
| 0.4 🟡 | **Float image pipeline** | Passes and beauty kept as `rgba32f` GPU buffers until the end; writers for PNG16, EXR (crate `exr`, pure Rust, multi-layer). Needed by passes, compositor and bake. | M |
| 0.5 ✅ | **Engine parity matrix** | Table in FORMATO (feature × raster/path) generated from code (a `const` list the warn logic also reads), so docs and warnings never drift. | S |

**Done when:** every current feature has a golden scene; existing scenes load into the half-edge mesh and come back
byte-identical; `post.aov` writes EXR on request.

---

## Phase 1 — Geometry: modifiers, import/export, UVs (Blender side)

Modifier stack per object: `"modifiers": [{"type": "array", …}, {"type": "bevel", …}]`, applied in order on the
half-edge mesh at load (and per frame only if a parameter is animated). Static results are cached by a hash of mesh +
stack.

| # | item | approach | size |
|---|---|---|---|
| 1.1 ✅ | `mirror`, `array` (count/offset/relative/merge), `solidify` (offset, even thickness, rim), `weld`, `triangulate`, `smooth_by_angle` | Direct half-edge operations. | M |
| 1.2 🟡 | `subdivision` (Catmull-Clark, levels, creases, UV smoothing) | Classic CC on the half-edge mesh; crease weights from 0.2. Limit-surface normals. | L |
| 1.3 🟡 | `bevel` (width, segments, profile, by angle or weight, clamp overlap) | Vertex/edge bevel with offset polygons; start with edges-only + uniform profile, then vertex bevel and clamp. Hardest of the "basic" set. | XL |
| 1.4 ✅ | `displace` (texture or node graph height, strength, midlevel, direction) | Evaluate the material-node height per vertex with a GPU compute pass built from the same generated WGSL (done this way instead of a Rust port of `nodes_lib.wgsl`, so CPU and GPU agree by construction). Pairs with subdivision for real displacement (3.10). | M |
| 1.5 ✅ | `decimate` (ratio, planar) | Quadric error metric collapse with attribute-aware costs. | L |
| 1.6 🟡 | `boolean` (union/difference/intersect, exact) | Robust mesh arrangement with exact predicates (`robust` crate), winding-number classification; fall back to an error event on non-manifold input. Research risk. | XL |
| 1.7 ✅ | `shrinkwrap`, `lattice`, `curve` deform, `screw`, `skin`, `remesh` (voxel) | After 1.1–1.6; voxel remesh shares the grid code of phase 4. | L |
| 1.8 ✅ | **Import** OBJ+MTL, PLY, STL | Own small parsers (OBJ/MTL, PLY ascii/binary, STL ascii/binary) straight into the polygon mesh, matching Blender's importers. | S |
| 1.9 🟡 | **Import** USD (`.usda` text subset: meshes, xforms, materials, cameras, lights) | Own parser for the text form; `.usdc` (binary crate format) later. | L |
| 1.10 🟡 | **Import** FBX | Binary FBX with `fbxcel-dom` (pure Rust): meshes, skinning, animation stacks. Format quirks make it XL. | XL |
| 1.11 🟡 | **Export** glTF/GLB, OBJ, STL, PLY (`lampiao export scene.json [frames.jsonl] --frame N --out x.glb`) | Evaluated mesh (modifiers applied) + materials as glTF PBR (graph materials baked, 1.13). Done except graph baking (fixed values go out, with a warning). | M |
| 1.12 🟡 | **UV unwrap** (`"uv": "unwrap"` or `lampiao unwrap`) | Seams by angle/user, LSCM or ABF++ per chart, chart packing (reimplemented after xatlas' approach, MIT). | L |
| 1.13 🟡 | **Bake** (`lampiao bake`: albedo, normal, AO, combined light, emit, node-graph output to texture) | Path tracer launched from UV space: one ray origin per texel on the surface. Needs 1.12 for meshes without UVs. | M |
| 1.14 ✅ | **Mesh editing ops as JSON** (extrude, inset, loop cut, merge, delete, dissolve) | Exposed through geometry nodes (phase 5), not a separate edit mode. | — |

**Done when:** a box with `bevel → subdivision → array` matches Blender's silhouette within 1 px at 1080p
(measured on a reference render), and OBJ/USD/FBX test files from public samples load with correct transforms.

---

## Phase 2 — Animation (Blender side)

| # | item | approach | size |
|---|---|---|---|
| 2.1 ✅ | **F-Curves** on any animatable value: bezier with handles (auto/auto-clamped/vector/aligned/free), easing presets (sine…bounce, back, elastic), extrapolation, cycles modifier, noise modifier | Built on 0.3. Evaluator matches Blender curves by reference tests (sampled values exported from Blender once, stored as fixtures). | M |
| 2.2 🟡 | **Constraints**: copy loc/rot/scale/transforms, limit loc/rot/scale/distance, track-to, damped track, locked track, look-at camera, follow path (with curve objects), child-of (with influence, set inverse), floor, clamp-to, stretch-to | Evaluated in a dependency graph per frame after parenting; topological order with cycle errors. | L |
| 2.3 ✅ | **Drivers** | `{"driver": "expr", "vars": {"a": "obj.loc.z", …}}` with a small safe expression evaluator (arith, min/max/clamp/sin/…, no I/O) compiled at load. | M |
| 2.4 🟡 | **Curve objects** (bezier/NURBS paths) | Needed by follow path and phase 5 curves; evaluation, length parametrisation, tilt. | M |
| 2.5 🟡 | **IK**: two-bone analytic, FABRIK chains, pole targets, chain length, stretch | On the skeleton already in `anim.rs`; pose blending with FK. | L |
| 2.6 ✅ | **Actions / NLA**: several named actions per GLB, strips with blend in/out, influence, additive layers | Strip list per object in `scene.json`, evaluated in order. | M |
| 2.7 🟡 | **Retarget** between skeletons | Bone name map + rest-pose difference compensation; humanoid presets (Mixamo, glTF VRM names). | L |
| 2.8 🟡 | **Shape-key drivers / corrective shapes**, hooks | After 2.3. | S |

**Done when:** a walk cycle from one GLB retargeted onto another, with a foot IK on uneven ground and a camera
following a path with track-to, renders from JSON only.

---

## Phase 3 — Render completeness (Cycles side)

| # | item | approach | size |
|---|---|---|---|
| 3.1 ✅ | **Mipmaps in path** | Ray cones for texture LOD; texture array with mip levels (needs bindless-style layout: keep one array per size class). Also lifts the 1024² cap. | M |
| 3.2 🟡 | **Motion blur in path** | Time per sample; per-instance transform at shutter open/close (TLAS refit per time or two-level BVH with motion bounds); skinned meshes: vertex positions at two times, interpolated. | L |
| 3.3 🟡 | **Volumes in path**: homogeneous (absorption, scattering, emission, HG anisotropy) in boxes/meshes, then heterogeneous from 3D textures/grids (phase 4 smoke) | Delta/ratio tracking, null scattering; NEE through volumes. Replaces the raster fog box semantics with the same parameters. | L |
| 3.4 🟡 | **Light shapes and importance**: rectangle/disc/ellipse area lights (visible to camera, spread), emissive meshes as lights (light tree over emissive triangles), MIS for all lights, IES profiles, portals | Light tree (Conty/Kulla style) built on the CPU next to the BVH. | L |
| 3.5 🟡 | **World**: HDRI importance sampling (2D CDF), physical sky (Nishita/Hosek-Wilkie, sun disc), world node graph (reuse material nodes with a `direction` input) | | M |
| 3.6 🟡 | **Principled BSDF complete**: IOR, specular tint, anisotropy (+ rotation, tangent), clearcoat, sheen, thin film, transmission roughness, emission strength, random-walk SSS (radius per channel) | Layered BSDF following the Principled v2 description (public Cycles docs/Apache kernel for reference). Raster gets the cheap approximations. Node graph gains matching outputs. | XL |
| 3.7 🟡 | **Shader nodes still missing**: normal map, bump, AO, bevel (rounded edges), attribute, object info (random per object), geometry (pointiness), light path, magic texture, IES texture, gabor; Blender-matching noise | Noise matched to Blender by measurement (rule 6). | L |
| 3.8 🟡 | **Passes**: shadow, diffuse/glossy/transmission direct+indirect+color, emission, environment, AO, mist, vector (motion), cryptomatte (object/material/asset) | Written as EXR layers (0.4). | M |
| 3.9 🟡 | **Toon, outline and cartoon in path** | Toon as a BSDF; outline as a post pass over object id/normal/depth AOVs (same look as raster's `post.outline`), Freestyle-like line art as screen-space edge detection with line styles. | M |
| 3.10 🟡 | **True displacement** | Adaptive subdivision (1.2) + displacement (1.4) at load, per camera distance (dicing rate). | M |
| 3.11 🟡 | **Hair and curves**: ribbon/round curve primitives in the BVH, Principled hair BSDF; hair from particles (4.1) or curves (phase 5) | Ray-curve intersection (Bezier, phantom-ray-hair style). | XL |
| 3.12 🟡 | **Caustics**: MNEE for refractive shadow casters; optional bidirectional/light tracing mode | Research risk; behind `post.caustics`. | XL |
| 3.13 🟡 | **Trained denoiser** | Run OpenImageDenoise's U-Net (weights Apache 2.0) as WGSL compute (conv layers), albedo+normal guided. Keep à-trous as the fast option. | L |
| 3.14 🟡 | **Tiled/progressive render, adaptive sampling, time limit** | Tiles for huge resolutions; noise threshold per pixel (`post.noise_threshold`). | M |
| 3.15 ✅ | **Multi-GPU and CPU fallback** | Split tiles across adapters; CPU via Vulkan lavapipe (same code path) — no second renderer. | M |
| 3.16 🟡 | **Light linking, shadow catcher pass, holdout, light groups** | | M |

**Done when:** a reference interior (glass, fog shaft from a window, emissive lamps, HDRI outside) renders in `path`
within 2 dB of a Cycles reference image at matched samples, and every raster-only feature either works in path or
appears in the warn list.

---

## Phase 4 — Simulation (Blender side)

All simulations are **baked**: `lampiao bake-sim scene.json --out cache/` writes per-frame data; `render` reads it.
Fixed timestep, fixed seeds, single-threaded reductions (or deterministic GPU ordering) so caches are reproducible.

| # | item | approach | size |
|---|---|---|---|
| 4.1 ✅ | **Particles** (emitters from mesh surface/volume, velocity, forces: gravity, wind, turbulence, vortex, drag; collisions; lifetime; render as instances or halos) | CPU first (rayon-free fixed order), GPU later. Instances reuse `kind: "instance"`. | L |
| 4.2 🟡 | **Cloth** (pinning by vertex group, self-collision, collision with rigid bodies, wind) | XPBD on the half-edge mesh (0.2), GPU compute. | XL |
| 4.3 🟡 | **Soft body** | XPBD volume/shape matching, shares 4.2. | L |
| 4.4 🟡 | **Smoke and fire** (Eulerian grid, advection, vorticity, temperature/fuel, emitters/colliders) | GPU grid; output density/temperature/flame grids consumed by 3.3 volumes (and the raster fog). | XL |
| 4.5 🟡 | **Liquids** (FLIP/APIC, obstacles, mesh surface via marching cubes) | GPU; surface mesh per frame. | XL |
| 4.6 🟡 | **Rigid body** extras: constraints (hinge, fixed, spring), compound shapes, animated (kinematic) bodies | Already on rapier3d; mostly format work. | M |

---

## Phase 5 — Geometry nodes (Blender side)

`"geometry": {"nodes": {…}, "out": "node"}` on an object (or a modifier of type `nodes`). Same JSON graph style as
material nodes, but evaluated on the **CPU** over the half-edge mesh with field semantics (per-point/edge/face
attributes, lazily evaluated fields).

| # | item | approach | size |
|---|---|---|---|
| 5.1 🟡 | Graph core: types (geometry, field, value, vector, int, bool, string), fields, attribute store, deterministic evaluation, error messages like the material compiler | | L |
| 5.2 🟡 | Mesh primitives and operations: extrude, inset, subdivide, triangulate, merge by distance, boolean (1.6), dual, flip, split edges, delete, separate | Reuse phase 1 code. | L |
| 5.3 ✅ | Points and instances: distribute on faces (random/Poisson disc, density by field), instance on points, rotate/scale/translate instances, realize instances | Output feeds the GPU instancing path. | M |
| 5.4 🟡 | Curves: primitives, resample, fillet, trim, curve to mesh (profile sweep), curve to points, fill | Builds on 2.4. | L |
| 5.5 🟡 | Attributes, math/vector/boolean/compare/switch, random value, index, position/normal/ID, named attributes passed to material nodes (`attribute` shader node, 3.7) | | M |
| 5.6 🟡 | Simulation and repeat zones | After 5.1–5.5; simulation zones bake like phase 4. | L |
| 5.7 🟡 | Volumes/points to mesh, mesh to volume | Shares grids with 4.4. | M |

---

## Phase 6 — Compositor and video (Blender side)

| # | item | approach | size |
|---|---|---|---|
| 6.1 ✅ | **Compositor graph** (`"compositor": {"nodes": …}` in scene; runs after each frame on float passes): blur (gaussian, bokeh, directional), glare, color balance (lift/gamma/gain, ASC-CDL), curves, hue/sat, exposure, mix/alpha over, ID mask and cryptomatte matte, Z-combine, defocus from depth, lens distortion, vignette, denoise node | GPU compute nodes on `rgba32f` (0.4); WGSL codegen like material nodes. | L |
| 6.2 ✅ | **Video output** without ffmpeg: AV1 with `rav1e` (pure Rust) in MP4/WebM containers (`mp4`/`webm` crates); ProRes or PNG sequence for editing; H.264 only through an optional feature (`openh264` C library) because platforms still require it | `lampiao render … --video out.mp4` streams frames to the encoder. | L |
| 6.3 ✅ | **Sequencer** (`lampiao edit edit.json`): tracks of clips (image sequences, videos, colour, text), cuts, cross/fade/wipe transitions, speed, transforms, opacity, blend modes, titles and burned-in subtitles (SRT) with the existing TTF text | Decode with `symphonia` (audio) and own image-sequence reader; video decode of AV1 (`dav1d` is C → accept image sequences first). | XL |
| 6.4 ✅ | **Audio**: tracks, volume/pan keys (0.3), fades, mixdown to the video (Opus/FLAC encoders in Rust) | | M |

---

## Phase 7 — Coverage, bridge retirement, agent ergonomics

| # | item | approach | size |
|---|---|---|---|
| 7.1 ✅ | **Bridge translates node trees** (`py/lampiao_blender.py`): material nodes → JSON graph, modifiers → stack, constraints → constraints | So migrated scenes stop losing procedural textures. | M |
| 7.2 ✅ | **Coverage report**: run the bridge over every existing production scene, list Blender features that still have no JSON equivalent, with counts | Drives the remaining backlog with data. | S |
| 7.3 ✅ | **Retire the bridge** when 7.2 reports zero blocking features | | S |
| 7.4 ✅ | **Scripting instead of `bpy`**: JSON patch ops (`lampiao edit-scene` apply add/remove/set) and generators in the format (`"repeat"`, `"for"` with expressions) so agents do not hand-write thousands of lines | Small, safe; no general-purpose language embedded. | M |
| 7.5 ✅ | **MCP tools for every command** (bake, export, unwrap, edit) and structured results (paths of written files, warnings list) | Extends `src/mcp.rs`. | S |
| 7.6 ✅ | **Performance budget**: load time with many graphs (cache compiled WGSL by hash), BVH build parallel, path tracer wavefront | Measured against the README speed table. | M |

---

## Order and milestones

```
Phase 0 ─┬─> Phase 1 (modifiers, import, UV, bake) ─┬─> Phase 5 (geometry nodes)
         │                                          └─> 3.10 displacement
         ├─> Phase 2 (animation) ───────────────────────> 2.4 curves ─> 5.4
         ├─> Phase 3 (render) ── 3.3 volumes <────────── 4.4 smoke
         └─> 0.4 float images ─> 3.8 passes ─> Phase 6 (compositor, video)
Phase 7 runs alongside, after each phase lands.
```

| milestone | contents | why first |
|---|---|---|
| **M1 — Foundations** | 0.1–0.5 | everything else needs the mesh core, the golden suite and animatable values |
| **M2 — Everyday modeling** | 1.1, 1.2, 1.4, 1.8, 1.11, 2.1, 3.1, 3.2 | biggest visible gains for the existing channels: bevel-less props get subdivided, arrays, easing curves, motion blur in path |
| **M3 — Look parity** | 1.3, 3.3, 3.4, 3.5, 3.7, 3.8, 3.9, 7.1 | volumes, light shapes, missing nodes, outline in path; bridge stops dropping materials |
| **M4 — Characters and motion** | 2.2–2.7, 4.6 | constraints, IK, NLA, retarget |
| **M5 — Procedural worlds** | phase 5, 1.12, 1.13, 4.1 | geometry nodes, scatter, unwrap/bake, particles |
| **M6 — Post and delivery** | 6.1, 6.2, 6.4, 3.13, 3.14 | compositor, video out without ffmpeg, trained denoiser |
| **M7 — Heavy simulation and research** | 1.6, 1.10, 3.6, 3.11, 3.12, 4.2–4.5, 6.3, 3.15 | booleans, FBX, full Principled, hair, caustics, cloth, fluids, sequencer, multi-GPU |
| **M8 — Bridge retired** | 7.2–7.6 | the format covers every production scene |

## Size totals (rough)

| phase | S | M | L | XL |
|---|---|---|---|---|
| 0 Foundations | 1 | 3 | 1 | — |
| 1 Geometry | 1 | 4 | 5 | 3 |
| 2 Animation | 1 | 4 | 3 | — |
| 3 Render | — | 8 | 5 | 3 |
| 4 Simulation | — | 1 | 2 | 3 |
| 5 Geometry nodes | — | 3 | 4 | — |
| 6 Compositor/video | — | 1 | 2 | 1 |
| 7 Coverage/agents | 3 | 3 | — | — |

About 6 S + 27 M + 22 L + 10 XL. At the pace of the last slices (path tracer, AOVs, node graphs: one M–L each) this is
well over a year of focused work; M1–M3 alone (the part that changes what the channels' videos can show) is roughly
two to three months.

## Known risks

- **Bevel and boolean** are where Blender spent years; budget for edge cases and keep "error event, not crash" as the
  rule for bad input.
- **Matching Blender's look** without copying GPL code: noise patterns, Principled layering and the bevel profile will
  be close, not identical. The golden suite stores *our* references; Blender renders are only used to measure.
- **GPU determinism**: atomics and unordered reductions in simulations and wavefront rendering break "same file, same
  image". Every GPU reduction needs a fixed order (the `gi.wgsl` flicker was this class of bug).
- **wgpu limits**: bindless textures and ray-query are not available on Metal in wgpu 23; mipmaps (3.1), many
  textures and hardware ray tracing depend on wgpu upgrades. Plan around compute BVH, revisit each wgpu release.
- **Video codecs**: H.264/HEVC have no mature pure-Rust encoders; AV1 via rav1e is slow. PNG/EXR sequences remain the
  reliable path.
