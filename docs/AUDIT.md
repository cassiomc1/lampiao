# Lampião Engineering Audit

Structured audit inspired by formal verification and systems audit lenses (`deep-audit-lenses`), covering critical invariants of the 3D engine and MCP server.

## 1. Determinism & Reproducibility
- **Scenes & Seeds:** All procedural generators (`make_grass`, `make_hair`, `make_rock`, `particles`, `pt`) use deterministic PRNGs seeded from an explicit `seed` or frame index (`f.f`).
- **Relational Placement (`src/place.rs`):** Resolution of `Object.place` uses deterministic topological sorting with explicit cycle detection and immediate errors for missing references.
- **Golden Parity:** `post.gi_mode` defaults to `"ssgi"` and `post.upscale` / `post.reconstruct` default to `false`, guaranteeing zero regression across all 33 GPU golden tests.

## 2. Parser Safety, Validation & MCP
- **MCP `--read-only`:** Blocks all mutating tools (including `tx rollback`, `edit_scene`, `render`, `export`, `condition`, `draw`, `trace`, `job submit`).
- **MCP `--compact`:** Reduces the tool schema budget from 25+ tools to 6 cohesive tools (< 900 tokens) while keeping full compatibility with the default mode.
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

## 5. Continuous Verification
- Headless unit tests: `cargo test --release`
- GUI unit tests: `cargo test --release --features gui`
- GPU visual regression (33 scenes): `cargo test --release --test golden -- --ignored`
- Agent benchmark: `python3 tools/bench_agents.py`
