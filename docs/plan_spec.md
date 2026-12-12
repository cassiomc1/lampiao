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
