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
  anim?: Record<string, unknown>[];
  drivers?: Record<string, unknown>[];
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

  sun(name: string, energy = 3.5, rot: Vec3 = [0.8, 0.2, 0.5]): this {
    this.spec.objects.push({ name, kind: "light", type: "SUN", energy, rot });
    return this;
  }

  frame(f: number, camPos: Vec3, camTarget: Vec3, lens = 50): this {
    this.frames.push({ f, cam: { pos: camPos, target: camTarget, lens } });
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
  constructor(public binary = "lampiao") {}

  exec(args: string[]): string {
    return execFileSync(this.binary, args, { encoding: "utf8" });
  }

  check(scenePath: string, anim = false): Record<string, unknown> {
    const args = ["check", scenePath];
    if (anim) args.push("--anim");
    return JSON.parse(this.exec(args));
  }

  export(scenePath: string, outPath: string, quantize = true, validate = true): string {
    const args = ["export", scenePath, "--out", outPath];
    if (quantize) args.push("--quantize");
    if (validate) args.push("--validate");
    return this.exec(args);
  }
}
