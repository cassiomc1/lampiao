# Lampião's Minimalist GUI (`lampiao ui`)

Lampião offers an optional GUI in **pure Rust** (`winit 0.30` + `egui 0.30` + `egui-wgpu 0.30` + `rfd 0.15` on the same `wgpu 23` as the engine), with a minimalist dark theme (**Lampião Dark**), native **Retina / HiDPI** support, a maximized window and 1:1 interoperability with `scene.json` + `frames.jsonl` (including automatic hot-reload when an agent edits the scene on disk).

![Lampião — 3D Studio](gui.png)

## Building and opening

```bash
# Default dark studio scene:
cargo run --release --features gui -- ui

# Open an existing scene:
cargo run --release --features gui -- ui docs/hero/scene.json
```

> The default build (`cargo build --release` without `--features gui`) stays 100% headless and light for agents and CI.

## Viewport preview quality (without changing `scene.json`)

The top bar (right corner) and the bottom status bar have an explicit preview profile selector:
- **`Preview: Light`**: shadows up to 512 px (4 layers), 16 fog steps, 1× scale (4 spp in Path) — maximum smoothness even when the Mac is busy with other renders.
- **`Preview: Balanced`** *(default)*: shadows up to 1024 px (8 layers), 24 fog steps, native Retina when idle (8 spp in Path).
- **`Preview: Final (Scene)`**: uses exactly the `scene.json` parameters at native Retina.

During interactive drags (gizmo, `G`/`R`/`S` or orbit), the viewport skips the `object` AOV pass and renders at 1× scale to stay responsive without queueing; when the mouse is released it automatically refines to native resolution with the amber outline.

## Keyboard and mouse shortcuts

### 3D navigation
- **Orbit**: `Middle button` (or `Alt + Left button` on a trackpad)
- **Pan**: `Shift + Middle button` (or `Alt + Shift + Left button`)
- **Zoom**: `Scroll`
- **Views**: `1` Front · `3` Side · `7` Top · `5` Perspective/Orthographic · `F` Frame selection · or click the `+X/-X/+Y/-Y/+Z/-Z` axes of the **Navigation Cube** in the top-right corner.

### Object Mode
- **Exact per-pixel selection**: click any object (uses the GPU `object` pass) for the **amber** selection outline; `Shift+Click` for multiple selection.
- **Modal transform**: `G` Move · `R` Rotate · `S` Scale (or drag the axes of the 3D gizmo / floating side toolbar)
  - `X` / `Y` / `Z` locks an axis; `Shift+X/Y/Z` locks a plane
  - Type a number (e.g. `G`, `Z`, `1.5`, `Enter`) for exact values; `Esc` or right click cancels
- **Create & edit**: `Shift+A` Add object · `Cmd/Ctrl+K` Command Palette · `Shift+D` Duplicate · `X`/`Del` Remove · `I` Insert keyframe · `Cmd/Ctrl+Z` / `Cmd/Ctrl+Shift+Z` Undo/Redo · `Cmd/Ctrl+S` Save
- **Layout & preferences**: `T` Outliner · `N` Inspector · `` ` `` Bottom dock · `Cmd/Ctrl+Space` Full-screen viewport. The panel layout, the 3D grid, the UI scale (`90%–130%`) and the preview profile are saved automatically to `~/.config/lampiao/ui_prefs.json`.

### Mesh Edit Mode (`Tab`)
- **Sub-selection**: `1` Vertices · `2` Edges · `3` Faces · `A` Select all/none
- **Operators**: `E` Extrude · `I` Inset · `Cmd/Ctrl+B` Bevel · `Cmd/Ctrl+R` Subdivide · `M` Weld · `U` UV Unwrap · `X`/`Del` Delete faces · `Cmd/Ctrl+Z` Mesh undo · `↑`/`↓` move the selection in Z
- On leaving with `Tab`, the edited mesh is saved to `meshes/edit_obj_N.bin` (`prim: "raw"`) and updated on the GPU.

## Panels and features
- **Top bar**: File (New/Open/Save/Import GLB/OBJ/PLY/STL/USDA/FBX/Export), Modes (`Object`/`Edit`/`Pose`), Shading (`Wire`/`Raster`/`Path`/`AOV`), `Render / Video`, `Bake UV`, Undo/Redo, `Grid`, `Preview` and the UI scale (`90%–130%`).
- **Floating toolbar & Navigation Cube**: quick tools on the left of the viewport and a clickable axis cube in the top-right corner.
- **Outliner (`T`)**: object tree, filter, visibility toggle and context menu.
- **Inspector (`N`)**: 5 compact tabs with collapsible sections, aligned grids and units (`m`, `°`, `W`) covering 100% of the engine (`Obj`, `Mods` with 24 modifiers, `Mat` Principled BSDF, `Rig` 16 constraints + live-validated drivers, `World` engine/AgX/bloom/outline/caustics/denoiser/AOV/compositor).
- **Bottom dock (`` ` ``)**: `Timeline & Curves`, `Nodes (Shader / Geo)` (pan/zoom visual editor with Bézier wires), `Sequencer & Audio` and `JSON & Console`.
- **Status bar (bottom)**: selected object, quick shortcuts, preview profile, active GPU, physical resolution/DPI and FPS.
