# Lampião Engineering Audit

Structured audit inspired by formal verification and systems audit lenses (`deep-audit-lenses`), covering critical invariants of the 3D engine and MCP server.

## 1. Determinism & Reproducibility
- **Scenes & Seeds:** All procedural generators (`make_grass`, `make_hair`, `make_rock`, `particles`, `pt`) use deterministic PRNGs seeded from an explicit `seed` or frame index (`f.f`).
- **Relational Placement (`src/place.rs`):** Resolution of `Object.place` uses deterministic topological sorting with explicit cycle detection and immediate errors for missing references.
- **Golden Parity:** `post.gi_mode` defaults to `"ssgi"` and `post.upscale` / `post.reconstruct` default to `false`, guaranteeing zero regression across all 33 GPU golden tests.

## 2. Parser Safety, Validation & MCP
- **MCP `--read-only`:** Blocks all mutating tools (including `tx rollback`, `edit_scene`, `render`, `export`, `condition`, `draw`, `trace`, `job submit`).
- **MCP `--compact`:** Reduces the tool schema budget from 25+ tools to 6 cohesive tools (< 900 tokens) while keeping full compatibility with the default mode. The size is an enforced invariant, not a comment: `mcp::tests::compact_schema_budget` fails above 3200 UTF-8 bytes for the array or 700 for any single tool (today: 1920 bytes, largest tool `render` at 427), with oversized negative controls.
- **Transactional Snapshots (`tx`):** `save`/`rollback`/`diff`/`list` operations isolated per scene path in memory behind a `Mutex`, with optional `auto_tx` and `expected_sync` staleness guards on fused `edit_scene`.
- **JSON Merge Patch (`edit-scene`):** Every resulting scene is deserialized and validated against `scene::Scene` with actionable fix hints before atomic disk write.

- **Scaffold Safety (`init`):** Checks both output paths before writing and uses exclusive creation to avoid overwriting existing files, including symlinks. Invalid presets create no directory. The two-file scaffold is not transactional: an I/O failure or concurrent writer can leave a partial scaffold, but existing files are not overwritten.
- **One-Shot Watch (`watch --once`):** Propagates load/render errors to the CLI's nonzero exit status; continuous watch logs errors and remains available for subsequent file changes. Regression tests cover missing and malformed scene inputs without requiring a GPU.

## 3. Geometric, Animation & Physics Integrity
- **Topological Analysis (`src/inspect.rs`):** `check` reports boundary edges, non-manifold edges, inverted faces, Euler genus `g`, exact polyhedral inertia (Blow & Binstock), `Make-It-Stand` stability margin, and pairwise contact graphs (`INTERSECTING`, `CONTACT`, `NEAR_GAP`).
- **Compound Colliders (`src/physics.rs` + `src/condition.rs`):** `shape: "convex_hulls"` decomposes concave geometry into CoACD-style convex hulls for `rapier3d`.
- **CoR Skinning (`src/anim.rs`):** `skinning: "cor"` uses antipodally aligned quaternions around weighted centers of rotation, preventing candy-wrapper volume collapse under severe twist.
- **Animation Lint & Procedural Motion:** `check --anim` emits clean zero-noise output when valid and flags `QUAT_FLIP`, `LOOP_CLOSURE`, and `SWEPT_COLLISION`; includes Holden critically damped springs ($\mathbb{R}^3$/$\mathbb{SO}(3)$) and Bollo non-overshooting quintic inertialization (`inertialize(...)`).
- **Advanced Mesh Conditioning (`src/condition.rs`):** Active `stabilize` (*Make-It-Stand* shear), volume-preserving `fair`, `self_intersections`, 2D `section_z`, `wall_thickness_stats`, parametric `loft`/`sweep`, and multi-core `batch`.

## 4. Export & Format Conformance
- **GLB (`KHR_mesh_quantization`):** Normalized `i16` positions (`byteStride: 8` + TRS dequantization in node matrix), normalized `i8` normals (`byteStride: 4`), and normalized `u16` UVs when `--quantize` is enabled; `extensionsUsed`/`extensionsRequired` declared and verified by `export::validate_glb` (`--validate`).
- **Robotics & Game Engines:** Native export to MuJoCo MJCF (`.xml`), ROS/Isaac URDF (`.urdf`), Godot 4 (`.tscn` with `ConvexPolygonShape3D`), and OpenUSD `UsdPhysics` (`PhysicsMassAPI`/`PhysicsCollisionAPI` in `.usda`/`.usdz`).
- **3MF:** Units normalized to millimeters (`unit="millimeter"`), valid OPC relationships (`_rels/.rels` and `[Content_Types].xml`).
- **USDZ:** Uncompressed ZIP (STORE) with mandatory **64-byte alignment** at the start of `scene.usda` data (required by QuickLook / OpenUSD).
- **9-Invariant Render Oracle & Radiometry:** `oracle.rs` verifies exposure, contrast, edge energy, NaNs, and spatial invariants (`camera_clearance_m`, `wall_clip_pct`, `framing_ok`, `hero_occluded_by` via `depth`/`object` AOVs). `pt.rs` includes radiometry truth tests (White-Furnace, Helmholtz reciprocity, Veach MIS) plus `dispersion` and `khronos_neutral`.

## 5. FormFrame Review (2026-12-07)

Reviewed [FormFrame](https://github.com/sungkue/FormFrame) at commit `478b4e4689b24925679ed3606f26456fee313fc8`, including its feature overview, job registry, server transport, and job-wait tests. Its [job implementation](https://github.com/sungkue/FormFrame/blob/478b4e4689b24925679ed3606f26456fee313fc8/src/jobs.rs) provides condition-variable waits rather than client-side polling.

- **Adopted:** Event-driven wait-one, wait-all, and wait-any semantics for Lampião's existing MCP queue. Implemented independently with the Rust standard library; no upstream source or dependencies were imported.
- **Adapted for stdio:** Wait requests run outside the sequential request loop, with serialized JSON-RPC responses, a 16-wait connection limit, 128 unique target IDs, and a maximum 60-second wait (default 30 seconds). Completion/cancellation and predicate checks share the registry mutex to avoid lost wakeups. Accepted waits hold references to target state across concurrent collection. Terminal success/failure results cannot be overwritten by later cancellation.
- **Lifecycle limits:** Input EOF wakes unfinished waits with an interruption error, without canceling jobs. Ready waits still return snapshots. Clients must drain stdout: timeouts do not bound blocked writes, and worker write errors are surfaced when the request loop next reaps workers or closes. Existing cancellation remains logical, not subprocess termination; process-local job history is not durable. Read-only policy is unchanged.
- **Deferred:** FormFrame's CPU-only renderer, multi-view silhouette motion capture, and cached DAG orchestration are larger architectural additions. Lampião already has material/render presets, contact sheets, animation QA, and batch export; duplicating those interfaces would offer less immediate value than improving its existing asynchronous workflow. This review does not claim renderer or motion-capture parity.
- **Regression coverage:** Input validation, zero/bounded timeouts, wait-any/all, failed jobs, multiple waiters, collection races, terminal-state preservation, transport responsiveness, saturation, EOF interruption, read-only restrictions, and notification handling.

## 6. Continuous Verification
- Headless unit tests: `cargo test --release`
- GUI unit tests: `cargo test --release --features gui`
- GPU visual regression (33 scenes): `cargo test --release --test golden -- --ignored`
- Agent benchmark: `python3 tools/bench_agents.py`
- CI (`.github/workflows/ci.yml`): unit suites on `ubuntu-24.04`/`macos-latest` for `default` and `gui`, plus a `visual` job that builds base and head binaries and compares them through `tools/ci_visual.py`. Base and head share the head `Cargo.lock` when no manifest differs between them, so a byte difference can only come from code.
- `tools/ci_visual.py`: both binaries must probe the *same* lavapipe Vulkan adapter (`VK_ICD_FILENAMES` resolved by globbing `/usr/share/vulkan/icd.d/lvp_icd*.json` — Mesa 25 dropped the architecture suffix — and `LAMPIAO_ADAPTER=cpu`); only fixtures whose full tracked input set (`scene.json`, `frames.jsonl`, meshes, textures — everything tracked outside `ref/`) hashes identically between base and head are compared, byte-for-byte; changed/added/removed fixtures are reported and excluded; the run fails if no fixture remains, if no comparison actually ran, if an artifact set is empty, or if any byte differs. A fixture that fails in *both* binaries is reported as `unsupported` for that driver, never as a pass and never as a regression; failing on one side only is always an error. A static multi-frame raster fixture is additionally rendered with `LAMPIAO_SHADOW_CACHE=0` and `=1` and must match. Outputs, probes and `report.json` are uploaded even when the job fails, and no reference is ever generated from the code under test.
- **Known driver gap (found by the first CI run, 2026-12-08):** on lavapipe, `lampiao probe` reports `llvmpipe (LLVM 20.1.2, 256 bits) (Vulkan, Cpu)` and raster fixtures render fine, but the 10 fixtures that build a `Pt` — the 9 `path_*` scenes and `exr` (`post.aov`, whose passes go through the path BVH) — lose the Vulkan device inside `Pt::new` (`wgpu error: Validation Error / In Device::create_compute_pipeline, label = 'dn_step' / Parent device is lost`) in *both* the base and the head binary. Present in `main` independently of this PR; Metal is unaffected. Tracked as `PLANO.md` item 7.6c.

## 7. JasperEngine Review (2026-12-08)

Reviewed [JasperEngine](https://github.com/Arakuma-Studio/JasperEngine) at commit `0784cd54c79a1811a217f34b9631d3d2215bb14d`: its GPU pass timers, "no silent green" verification policy (same-driver baselines, ledgers, tests that fail rather than skip), conservative caching of unchanged shadow work, and per-tool character budgets in its MCP surface. No upstream source, dependency or asset was imported; every item below is an independent implementation against Lampião's own `wgpu`/WGSL stack, and none of it touches the Blender/Cycles parity work tracked in [`PLANO.md`](PLANO.md).

- **Adopted — per-stage render profiling:** `lampiao render ... --timings report.json` (`src/profiling.rs`). CPU stages (`load`, `frame_evaluate_render_readback`, `frame_evaluate_only`, `encode_write`, `output_queue_wait`) and GPU pass spans (`shadow`, `main`, `gi`, `gi_add`, `scatter`, `fog`, `motion_blur`, `fx`, `bloom_down`, `bloom_up`, `tone`; `pt_trace`, `pt_aov`, `pt_denoise`, `pt_resolve` in the path engine) are reported as `count`/`median_ms`/`p95_ms`/`mean_ms`, alongside the device string, engine, shadow-layer `reused`/`rendered` counts, and `dropped_passes`.
- **Adopted — conservative shadow-layer cache:** in `raster`, a shadow layer is re-rendered only when its light matrix and its draw command list are byte-identical to what was last rendered for that layer index, and the whole cache is dropped whenever the instance buffer, the material buffer or the scene generation changes (`upload`, `write_verts`, `mat_bind`). Camera-only changes therefore reuse every layer. `LAMPIAO_SHADOW_CACHE=0` disables reuse for A/B runs; `reuse(...)` takes the enable flag as an argument so a disabled cache cannot silently report a hit.
- **Adopted — reproducible visual CI:** GitHub Actions with the base/head same-driver comparison described in section 6, chosen because `tests/golden/*/ref` is gitignored: the invariant being enforced is "the old binary and the new binary draw the same pixels", not "the pixels match a file on this machine".
- **Adopted — bounded MCP schema:** `check_compact_budget` in `src/mcp.rs` rejects a compact tool array over 3200 UTF-8 bytes or any single tool over 700, with oversized negative controls so the assertion itself is proven to fire.
- **Adapted for headless use:** timestamps are opt-in — `TIMESTAMP_QUERY` is only requested from the adapter when `--timings` is present, so the default device request and the default render path are untouched; adapters without the feature keep rendering and report `{"available": false, "reason": ...}` instead of failing. `QUERIES = 1024` bounds the pool, and overflow, a failed readback, or a non-monotonic pair increments `dropped_passes` with the reason grouped per stage in `dropped_by_label`, instead of being averaged as zero (on Metal one shadow layer pair per run can come back non-monotonic; it is reported, not hidden). Because Metal restarts its counter sample buffer per command buffer, every `resolve` is recorded in the same encoder as the passes it measures (one submission per path-tracing pass).
- **Deferred:** JasperEngine's Lua scripting bridge, in-editor scene/UI tooling, and its 340-tool MCP surface have no equivalent value here, where the interface is files plus ~35 tools. Also deferred: per-object dirty ranges inside the instance buffer (a single moved object still invalidates the whole cache), timestamp capture in the GUI/`look` paths, and byte budgets over the full non-compact tool schema. No claim is made about matching Cycles or a game engine's shadow pipeline; the cache only removes provably identical work.
- **Regression coverage:** `gpu::shadow_cache_tests` (matrix exactness including −0.0/NaN bit patterns, global input and generation invalidation, draw-command invalidation that ignores camera metadata, removed-layer/disabled/missing-matrix cases), `profiling::tests` (median/nearest-rank p95, disabled report allocates nothing), `mcp::tests::compact_schema_budget`, plus the existing golden suite: all 24 raster goldens and a 148-object/39-layer scene with moving lights, a rotating sun, changing energy and moving objects render byte-identical with the cache on and off.

## 8. MifBlender Review (2026-12-08)

Reviewed [MifBlender](https://github.com/mifsopo1/MifBlender) (add-on `MifBlender` + server, README and `journal.py`/`budgets.py`/`framing.py`/`write_roots.py` read at the time of review): its call journal with write-before-run, numeric image comparison (`bl_compare_to_reference`), per-target budgets (`budgets.py`), and MCP write roots (`write_roots.py`). It is a different architecture — a TCP add-on driving a *running* Blender with 737 typed tools — so most of it (bpy tool surface, Roblox/UEFN/Unreal hand-off packs, Houdini/Unity backends, generative providers, the session ring backed by Blender preferences) has no counterpart here, where the interface is files plus ~35 tools. License note: the add-on is MIT, the MCP server is source-available and forbids modified redistribution, so everything below is an independent implementation against Lampião's own format — no code was imported.

- **Adopted — MCP call journal:** `src/journal.rs`. The one property borrowed from MifBlender's journal (and its Unreal twin, `PM-013`): the `start` record is written to disk *before* the call runs, so a crash still names the call that was running; a `start` with no `end` is the finding. Records carry the tool, a unique per-process token (`pid-millis-seq` — two calls in one millisecond must not pair), the JSON-RPC id, and summarized arguments: every key, strings cut at 60 chars, arrays counted, secret-looking keys `<redacted>`. Write-before-fsync is *not* borrowed: no per-record fsync, because a render crash loses nothing the run's stderr does not already say, and the disk write is unbuffered append. Rotation at 16 MB to `journal.1.jsonl`. `LAMPIAO_JOURNAL` relocates or disables (`0`).
- **Adopted — numeric image comparison:** `lampiao compare` / MCP `compare` (`src/compare.rs`), the headless counterpart of `bl_compare_to_reference`: PSNR over RGB, max channel diff (alpha counts for identity, not for PSNR), differing-pixel count, optional diff image that marks differing pixels in red over a dimmed copy of `a`. Chosen because `AGENTS.md` already says "check results by images, not just by exit code" — this turns that check into a number a driver can act on.
- **Adopted — target budgets:** `src/budgets.rs` + `lampiao check --target`. MifBlender's `budgets.py` separates engine *limits* (cited to Epic/Roblox pages, owned where they are read) from *defaults* the caller may change; Lampião keeps that framing (each target row states its `source`) but cites no engine numbers: without a page to read, every number is a planning default, so none is labeled a limit. Layered on `--profile`, which stays a geometry-check profile.
- **Adopted — MCP write roots:** `write_path_allowed` in `src/mcp.rs`. Default root is the server's current directory; both sides are canonicalized (MifBlender's measurement lesson generalized: on macOS `/var` is a symlink to `/private/var`, and a non-canonical root would refuse the user's own temp files). `LAMPIAO_ALLOW_WRITES` takes a `PATH`-style list or `any`; refusals are journaled.
- **Deferred:** the 737-tool typed surface and its lean/`find_tools` discovery model (Lampião is deliberately ~35 tools over files); run-in-Bridge undo coupling (Lampião is stateless per command; `tx` covers snapshots); the crash `error_report` bundle (a CLI's stderr + this journal covers it); generative `bl_gen_*` providers.
- **Regression coverage:** `compare::tests` (identity, single-channel PSNR math, alpha-only difference, diff image), `budgets::tests` (unknown target error lists valid names, strict-at-limit triangle check, longest-edge texture check), `journal::tests` (redaction, sorted keys, env disable), `mcp::tests` (`raizes_de_escrita_confinam_o_out` — including the symlink/canonicalization case, `enforcement_recusa_somente_as_chaves_que_gravam`, `compare_e_target_aparecem_no_schema`, `chamada_de_compare_despacha_o_subcomando`); all verified end-to-end on the binary (see `PLANO.md`).



## 9. Blender 5.3 Review (2026-12-08)

Reviewed the [Blender 5.3 release notes](https://developer.blender.org/docs/release_notes/5.3/) (5.3.1 is a corrective release) against Lampião's current feature set. Everything adopted below is an independent implementation against Lampião's own WGSL/scene format — no GPL code was read or imported; the only Blender sources consulted were the `curve_to_mesh_convert.cc` miter math and the `draw_gsplat`/`spherical_harmonics` shader libraries, read for *semantics* (the miter factor and the SH band-1 basis with Condon–Shortley phase), reimplemented from those formulas.

- **Adopted — panoramic cameras** (`camera.projection`: `"equirect"` 360°×180°, `"fisheye"` equidistant with `fov`, Blender 5.3 brought panoramic support to EEVEE): ray generation in the path engine. EEVEE's stated limitations are matched: no DoF, no motion blur in panoramic. The raster warns once and renders perspective. The AOV pass gets a separate entry point (`aov_main_pano`) selected by pipeline, because an in-body projection branch there perturbed float codegen and broke the byte-for-byte golden compare (found by the exr fixture, 2×10⁻⁵ deltas in ~17 depth/normal samples); the perspective `aov_main` stays byte-identical to `main`. The beauty `path()` branch is bit-safe and stays inline (verified: all `path_*` fixtures byte-identical).
- **Adopted — `.spz` splat import** (Niantic v1–4, imported by Blender 5.3): v1–3 single gzip stream, v4 per-attribute zstd streams + TOC. Two decode-only pure-Rust dependencies (`flate2`, `ruzstd`) — justified by the format, no C. Decodes 24-bit fixed-point positions, log scales, logit alphas, DC color, first-three (v1–2) and smallest-three (v3+) quaternions; converts coordinates RUB→PLY/RDF. Band-1 SH decodes into `SplatItem::sh1` (natural order, CS phase — read from Blender's `gpu_shader_math_spherical_harmonics.bsl.hh`: −0.4886·y·Mn1 + 0.4886·z·M0 − 0.4886·x·Mp1) but is **not rendered yet**: the generated disc geometry has no per-vertex color channel, and Blender evaluates SH per pixel. Same constraint Blender itself notes as "rudimentary relighting".
- **Adopted — `curve_to_mesh` miter scale** (Blender 5.3 input): at bends the section stretches along the bisector by `min(√(2/(1+cos turn)), limit)`, from `curve_to_mesh_convert.cc`; omitted = previous behavior, so existing fixtures stay byte-identical (Blender's UI exposes it as a bool + limit angle; Lampião takes the limit directly).
- **Adopted — roughness anisotropy on glass/transmission** (Blender 5.3 added it to the Glass BSDF and the Principled transmission panel): the glass lobe in `path` samples an anisotropic VNDF when `aniso > 0`; specular anisotropy already existed (presets like `brushed_steel`).
- **Adopted — Quad-Sphere primitive** (`prim: "quadsphere"`, Blender 5.3): cube projected onto the sphere; all-quad topology, no pole fans, subdivision-friendly.
- **Deferred:** volume grids and the Poisson solver (a whole fluid subsystem), compositor effects stack + playback caching (interactive-GUI problems), KTX2/Basis textures, Alembic subdivision/point-clouds, USD collection importers and glTF animation pointers (`.blend`-metadata flows), DLSS denoising (vendor NVIDIA; Lampião has its own), Workbench hardware ray-traced shadows (Lampião's raster is its own "workbench"), OpenColorIO per-project configs (Lampião ships a fixed AgX LUT), and Shader Nodes' string/index-switch nodes (the inline `shader` shorthand covers authoring differently).
- **Regression coverage:** `geom::tests::quad_sphere_tem_topologia_quadrada_e_raio_constante`, `geonodes::curve_to_mesh_miter_estica_a_secao_na_dobra`, `splat::tests::spz_*` (legacy v3 end-to-end with gzip, v4 header rejection, unknown magic, quaternion smallest-three roundtrip), plus the full golden suite byte-identical (33 fixtures, Metal M2) and end-to-end renders of equirect/fisheye/SPZ scenes.

## 10. Blender 5.4 Review (2026-12-08)

Reviewed the [Blender 5.4 release notes](https://developer.blender.org/docs/release_notes/5.4/) — **5.4 is still in alpha
(until 2027-02-03)**, so the list can still change — area by area (Animation & Rigging, Compositor, Core, Cycles, EEVEE,
Geometry Nodes, Grease Pencil, Modeling, Physics, Pipeline & I/O, Rendering, Sculpt, Sequencer). As before, no GPL code was
read or imported: the adopted items are independent implementations of published algorithms against Lampião's own format.

- **Adopted — progressive Gaussian blur (Compositor, "Fast Gaussian" rewrite):** `blur` was an exact separable kernel whose
  radius was *silently capped at 32 px*. Up to 32 px it is unchanged bit for bit; above, the image is halved (2×2 mean) until
  the radius fits, blurred there with the residual σ (the variance added by the 2×2 means and the bilinear upsamples is
  subtracted), and upsampled back. Radius 200 at 1080p: 17 ms instead of 2.4 s for the exact kernel; max error ≤ 3.3% of
  the peak against the exact Gaussian, energy within 2%. `glare` uses the same path. Golden `blur_grande`.
- **Adopted — Diffuse Roughness (EEVEE "Oren-Nayar added to Diffuse/Principled", matching Cycles):** material
  `diffuse_rough` (0..1) in both engines: Fujii's improved Oren-Nayar plus the multiple-scattering lobe of the
  energy-preserving "EON" model (the one OpenPBR and Cycles use). Its σ-independent angular term
  g(μ) = (1/π)∫(s/t)μᵢdωᵢ was integrated numerically here and fitted as a cubic in 1−μ (error < 0.0012); its mean is
  0.072495. White furnace within 1% for σ ∈ {0, 0.3, 0.7, 1} (`pt::eon_tests`); σ = 0 is exactly Lambert, so existing
  scenes are byte-identical. Raster applies it to direct lights (ambient stays Lambert); path to light evaluation and to
  the cosine-sampled bounce weight. Goldens `difusa_rugosa` (raster) and `path_difusa_rugosa`.
- **Adopted — Adapt To Render Scale (Compositor):** compositor pixel radii are now scaled by rendered width / scene width.
  It was a real bug here: `lampiao look` renders 64–1024 px tiles, so a `blur` written for 1920 px looked ~4× stronger in
  the preview than in the render. A normal render has scale exactly 1 (byte-identical goldens; `ss: 2` stays within 58 dB
  of `ss: 1`).
- **Not applicable:** Cycles' volume-bounce default 0 → 4 (Lampião's path volumes already share `max_bounces`); compositor
  repeat zones and closures (Lampião's compositor is a linear node list, not a graph); Proxy Preview Scale (no interactive
  compositor preview); faster white/Perlin noise (Blender-internal; Lampião's noise is WGSL and not measured slower);
  soft-body multithreading (the XPBD solvers are single-threaded on purpose, for reproducible caches); hardware video
  encoding and per-codec quality (Lampião encodes AV1 with rav1e, no ffmpeg); animfilter, NLA sound strips, the Python
  API, sculpt/paint brush and Grease Pencil edit-mode items (no counterpart in a file-driven engine).
- **Deferred, worth doing next:**
  - *Microfiber Sheen BSDF* (EEVEE/Principled now match Cycles): Lampião's `sheen` is still a Schlick-style grazing
    lobe in both engines; the microfiber model needs an LTC fit table. Plan item 3.6.
  - *OpenPBR Surface node* (spec v1.1.2): most OpenPBR parameters already exist as Principled fields; a
    `"model": "openpbr"` name mapping (and `fuzz`, `specular_weight`, `coat_darkening`) would make OpenPBR material
    files load directly. Plan item 3.6.
  - *Delaunay Triangulation geometry node* (points/curves, with constrained edges, inside/holes modes, even-odd and
    non-zero fill rules): would give `lampiao trace` curves a robust fill and the geometry-node `fill` a real
    triangulator. Plan items 5.2/5.4.
  - *glTF `KHR_node_visibility`* (import/export): Lampião omits hidden objects from the `.glb`; exporting them with
    visibility off would keep animated visibility. *glTF Gaussian Splat export:* waits for splats to render (5.3 review).
  - *FBX importer: animated object visibility, camera fov/clip/shift/ortho size, light color/power/spot size* and
    custom properties. Plan item 1.10.
  - *PLY:* custom attributes keep their native PLY types instead of float; *USD:* `UsdLuxShapingAPI` spread for area
    lights and the Simple subdivision scheme. Plan items 1.9/1.11.

