/** Lampião TypeScript SDK — typed zero-dependency scene builder & CLI runner. */

import { execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export type Vec3 = [number, number, number];

export interface MaterialSpec {
  preset?: string;
  base?: Vec3;
  rough?: number;
  metal?: number;
  ior?: number;
  transm?: number;
  dispersion?: number;
  /** energy-preserving Oren-Nayar diffuse roughness, 0..1 (0 = Lambert) */
  diffuse_rough?: number;
  shader?: string;
  [k: string]: unknown;
}

export interface SceneSpec {
  width: number;
  height: number;
  ss?: number;
  fps?: number;
  units?: "m" | "cm" | "mm" | "in" | "ft";
  world?: Record<string, unknown>;
  post?: Record<string, unknown>;
  materials: Record<string, MaterialSpec | string>;
  objects: Record<string, unknown>[];
  anim?: CurveSpec[];
  drivers?: Record<string, unknown>[];
  /** named parameters (`{"R": 0.05, "H": "=R*4"}`); with this block, any `"=expr"` string in the scene reads them */
  params?: Record<string, unknown>;
  /** named moments in video seconds (`{"hit": 1.25}`); key frames take `"@hit"`, `"@hit+3"` */
  markers?: Record<string, number>;
  /** JSON marker files (`lampiao beats`, `lipsync --markers`), relative to the scene */
  markers_from?: string[];
  /** compositor nodes (`impact`, `speed_lines`, `film_grain`, ...) */
  compositor?: Record<string, unknown>[];
}

/** One `anim` curve; `keys` frames may be numbers or marker references (`"@hit+3"`). */
export interface CurveSpec {
  path: string;
  keys: unknown[];
  interp?: string;
  extrap?: "constant" | "linear" | "cycle";
  /** sample every n frames and hold ("on twos" = 2) */
  hold?: number;
  /** the same curve on each target (path with one `*`), offset by `stagger` frames */
  targets?: string[];
  stagger?: number;
  stagger_from?: "first" | "last" | "center" | "edges" | "random";
  seed?: number;
  [k: string]: unknown;
}

/** Bones simulated as capsules joined by spherical joints (see `lampiao spec --topic physics`). */
export interface RagdollSpec {
  bones?: string[];
  radius?: number;
  mass?: number;
  friction?: number;
  limit?: number;
  ground?: number;
  self_collide?: boolean;
  follow?: { strength?: number | [number, number][]; halflife?: number };
}

export interface TubeGraphOpts {
  radius?: number;
  radii?: number[];
  method?: "sdf" | "rings";
  sides?: number;
  blend?: number;
  voxel_size?: number;
  smooth?: boolean;
}

export class SceneBuilder {
  public spec: SceneSpec;
  public frames: Record<string, unknown>[] = [];

  constructor(width = 960, height = 540, units: SceneSpec["units"] = "m") {
    this.spec = {
      width,
      height,
      ss: 1,
      fps: 24,
      units,
      world: { color: [0.04, 0.05, 0.07] },
      post: { look: "agx_punchy", bounce: 0.03 },
      materials: {},
      objects: [],
    };
  }

  material(name: string, m: MaterialSpec | string): this {
    this.spec.materials[name] = m;
    return this;
  }

  box(name: string, size: Vec3, opts: Record<string, unknown> = {}): this {
    this.spec.objects.push({ name, kind: "mesh", mesh: { prim: "box", size }, ...opts });
    return this;
  }

  plane(name: string, size: [number, number], opts: Record<string, unknown> = {}): this {
    this.spec.objects.push({ name, kind: "mesh", mesh: { prim: "plane", size }, ...opts });
    return this;
  }

  /** A GeoFunc program (`.py`) as a mesh; `params` override its module-level constants (needs `pip install geofunc`). */
  geofunc(name: string, path: string, params: Record<string, unknown> = {}, opts: Record<string, unknown> = {}): this {
    const mesh: Record<string, unknown> = { prim: "geofunc", path };
    if (Object.keys(params).length) mesh.params = params;
    this.spec.objects.push({ name, kind: "mesh", mesh, ...opts });
    return this;
  }

  /** A character or model: `.glb`/`.gltf`, or a USD stage (`.usda`/`.usdc`/`.usdz`, UsdSkel rigs included). */
  glb(name: string, path: string, opts: { ragdoll?: RagdollSpec; [k: string]: unknown } = {}): this {
    this.spec.objects.push({ name, kind: "glb", path, ...opts });
    return this;
  }

  /** Watertight branching tubes from a graph of points and edges (`method: "rings"` for flow-aligned quads). */
  tubeGraph(name: string, points: Vec3[], edges: [number, number][], opts: TubeGraphOpts = {}, objOpts: Record<string, unknown> = {}): this {
    this.spec.objects.push({
      name,
      kind: "mesh",
      mesh: { prim: "box", size: [0.01, 0.01, 0.01] },
      modifiers: [{ type: "tube_graph", points, edges, ...opts }],
      ...objOpts,
    });
    return this;
  }

  sun(name: string, energy = 3.5, rot: Vec3 = [0.8, 0.2, 0.5]): this {
    this.spec.objects.push({ name, kind: "light", type: "SUN", energy, rot });
    return this;
  }

  frame(f: number, camPos: Vec3, camTarget: Vec3, lens = 50,
        options: { projection?: "persp" | "equirect" | "fisheye"; fov?: number } = {}): this {
    this.frames.push({ f, cam: { pos: camPos, target: camTarget, lens, ...options } });
    return this;
  }

  save(dir: string): { scenePath: string; framesPath: string } {
    mkdirSync(dir, { recursive: true });
    const scenePath = join(dir, "scene.json");
    const framesPath = join(dir, "frames.jsonl");
    writeFileSync(scenePath, JSON.stringify(this.spec, null, 2), "utf8");
    const fr = this.frames.length
      ? this.frames
      : [{ f: 1, cam: { pos: [3, -4, 2], target: [0, 0, 0.5], lens: 50 } }];
    writeFileSync(framesPath, fr.map((x) => JSON.stringify(x)).join("\n") + "\n", "utf8");
    return { scenePath, framesPath };
  }
}

export class LampiaoClient {
  public binary: string;

  constructor(binary = "lampiao") {
    this.binary = binary;
  }

  exec(args: string[]): string {
    return execFileSync(this.binary, args, { encoding: "utf8" });
  }

  check(scenePath: string, anim = false): Record<string, unknown> {
    const args = ["check", scenePath];
    if (anim) args.push("--anim");
    return JSON.parse(this.exec(args));
  }

  /** `target`: blender|godot|unity|unreal|roblox (unit/up axis baked into OBJ/STL/PLY + triangle budget). */
  export(scenePath: string, outPath: string, quantize = true, validate = true, target?: string): string {
    const args = ["export", scenePath, "--out", outPath];
    if (quantize) args.push("--quantize");
    if (validate) args.push("--validate");
    if (target) args.push("--target", target);
    return this.exec(args);
  }

  /** In-betweens from key poses: writes every frame between the keys of each numeric value. */
  tween(framesPath: string, outPath: string, ease = "monotone", favor = 0, step = 1, library: string[] = [], fps = 24, maxAngle = 30, model: "nearest" | "mlp" = "nearest", epochs = 30): string {
    const args = ["tween", framesPath, "--out", outPath, "--ease", ease, "--favor", String(favor), "--step", String(step)];
    if (library.length) args.push("--library", library.join(","), "--fps", String(fps), "--max-angle", String(maxAngle), "--model", model, "--epochs", String(epochs));
    return this.exec(args);
  }

  /** Onsets, tempo and beat grid of a WAV as markers (video seconds) for `markers_from`. */
  beats(audioPath: string, outPath: string, fps?: number, start = 0, minGap = 0.1, sensitivity = 1): string {
    const args = ["beats", audioPath, "--out", outPath, "--start", String(start), "--min-gap", String(minGap), "--sensitivity", String(sensitivity)];
    if (fps) args.push("--fps", String(fps));
    return this.exec(args);
  }

  /** A photo's camera (pos, target, lens) from 4+ marked points; `out` writes it as a frames.jsonl line. */
  cameraMatch(pointsPath: string, image?: string, lens?: number, out?: string, frame = 1): string {
    const args = ["camera-match", pointsPath];
    if (image) args.push("--image", image);
    if (lens !== undefined) args.push("--lens", String(lens));
    if (out) args.push("--out", out, "--frame", String(frame));
    return this.exec(args);
  }

  /** Writes an object's nodes modifier as a Geometry Script program (JSON with the warnings). */
  exportGeonodes(scenePath: string, object: string, out: string, modifier = 0, tree?: string): string {
    const args = ["export-geonodes", scenePath, "--object", object, "--out", out, "--modifier", String(modifier)];
    if (tree) args.push("--tree", tree);
    return this.exec(args);
  }

  /** Pins a review note to a moment and an object in review.json next to the scene. */
  note(scenePath: string, text: string, frame?: number, object?: string): string {
    const args = ["note", scenePath, "--text", text];
    if (frame !== undefined) args.push("--frame", String(frame));
    if (object) args.push("--object", object);
    return this.exec(args);
  }

  /** Temporal contact sheet: `sheet` frames spread evenly over the whole take. */
  lookSheet(scenePath: string, outPath: string, sheet: number, framesPath?: string, views = "camera"): string {
    const args = ["look", scenePath, ...(framesPath ? [framesPath] : []), "--out", outPath, "--sheet", String(sheet), "--views", views];
    return this.exec(args);
  }

  /** Sequencer: renders the cut into `outDir` and/or writes it as an OpenTimelineIO timeline. */
  edit(specPath: string, outDir?: string, otioPath?: string): string {
    const args = ["edit", specPath, ...(outDir ? ["--out", outDir] : []), ...(otioPath ? ["--otio", otioPath] : [])];
    return this.exec(args);
  }

  /** Generated index of every CLI subcommand and MCP tool. */
  commands(): Record<string, unknown> {
    return JSON.parse(this.exec(["commands"]));
  }
}
