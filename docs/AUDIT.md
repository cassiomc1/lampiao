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
