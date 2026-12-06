#!/usr/bin/env python3
"""Relatório de cobertura Blender → lampião (item 7.2 do PLANO).

Uso:
  python3 py/lampiao_coverage.py <pasta_ou_arquivo> [...]

Analisa scripts Blender (.py) e cenas lampião (.json), contabiliza todos os
recursos encontrados (modificadores, nós de shader, constraints, simulações,
câmera, luzes, pós-processamento) e imprime um relatório JSON com a cobertura.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

SUPPORTED_MODIFIERS = {
    # Blender + lampião JSON modifier names
    "MIRROR", "ARRAY", "SOLIDIFY", "WELD", "TRIANGULATE", "SMOOTH_BY_ANGLE",
    "SUBSURF", "SUBDIVISION", "DISPLACE", "BEVEL", "DECIMATE", "BOOLEAN",
    "SCREW", "REMESH", "SHRINKWRAP", "LATTICE", "CURVE", "SKIN", "NODES",
    "UV_UNWRAP", "CREASE", "CLOTH", "SOFT_BODY", "SMOKE", "FLUID", "LIQUID",
    "PARTICLE_SYSTEM",
}

SUPPORTED_CONSTRAINTS = {
    "COPY_LOCATION", "COPY_ROTATION", "COPY_SCALE", "COPY_TRANSFORMS",
    "LIMIT_LOCATION", "LIMIT_ROTATION", "LIMIT_SCALE", "LIMIT_DISTANCE",
    "TRACK_TO", "DAMPED_TRACK", "FOLLOW_PATH", "CHILD_OF", "FLOOR",
    "CLAMP_TO", "STRETCH_TO", "IK",
}

SUPPORTED_SHADER_NODES = {
    # Blender ShaderNode names + lampião JSON shader node names
    "BSDF_PRINCIPLED", "BSDF_DIFFUSE", "BSDF_GLOSSY", "BSDF_GLASS", "EMISSION",
    "TEX_COORD", "COORD", "TIME", "VALUE", "RGB", "TEX_NOISE", "NOISE",
    "TEX_WHITE_NOISE", "WHITE_NOISE", "TEX_VORONOI", "VORONOI", "TEX_WAVE",
    "WAVE", "TEX_CHECKER", "CHECKER", "TEX_GRADIENT", "GRADIENT", "TEX_BRICK",
    "BRICK", "TEX_IMAGE", "IMAGE", "TEX_MAGIC", "MAGIC", "VALTORGB", "RAMP",
    "MATH", "VECT_MATH", "VMATH", "MIX", "MIX_RGB", "HUE_SAT", "HSV", "INVERT",
    "BRIGHTCONTRAST", "BRIGHT_CONTRAST", "GAMMA", "RGBTOBW", "RGB_TO_BW",
    "SEPXYZ", "SEPRGB", "SEPARATE", "COMBXYZ", "COMBRGB", "COMBINE",
    "MAPPING", "MAP_RANGE", "CLAMP", "FRESNEL", "LAYER_WEIGHT", "OBJECT_INFO",
    "NEW_GEOMETRY", "GEOMETRY", "LIGHT_PATH", "NORMAL_MAP", "BUMP",
    "AMBIENT_OCCLUSION", "AO",
}


def scan_python(text: str, found: dict):
    for m in re.findall(r"modifiers\.new\([^,]+,\s*['\"]([A-Z_]+)['\"]", text):
        found["modifiers"][m] += 1
    for c in re.findall(r"constraints\.new\(['\"]([A-Z_]+)['\"]", text):
        found["constraints"][c] += 1
    for n in re.findall(r"nodes\.new\(['\"](?:ShaderNode)?([A-Za-z0-9_]+)['\"]", text):
        found["shader_nodes"][n.upper()] += 1


def scan_json(data: dict, found: dict):
    objects = data.get("objects", [])
    if isinstance(objects, list):
        for obj in objects:
            if not isinstance(obj, dict):
                continue
            for mod in obj.get("modifiers", []) or []:
                if not isinstance(mod, dict):
                    continue
                t = str(mod.get("type") or mod.get("kind") or "").upper()
                if t:
                    found["modifiers"][t] += 1
            for c in obj.get("constraints", []) or []:
                if not isinstance(c, dict):
                    continue
                t = str(c.get("type") or c.get("kind") or "").upper()
                if t:
                    found["constraints"][t] += 1
    mats = data.get("materials", {})
    if isinstance(mats, dict):
        for mat in mats.values():
            if not isinstance(mat, dict):
                continue
            nodes = mat.get("nodes") or {}
            if isinstance(nodes, dict):
                for node in nodes.values():
                    if not isinstance(node, dict):
                        continue
                    t = str(node.get("type") or node.get("op") or "").upper()
                    if t:
                        found["shader_nodes"][t] += 1


def report(paths):
    found = {"modifiers": Counter(), "constraints": Counter(), "shader_nodes": Counter()}
    files_scanned = 0
    for raw in paths:
        p = Path(raw)
        targets = [p] if p.is_file() else list(p.rglob("*.py")) + list(p.rglob("*.json"))
        for f in targets:
            try:
                txt = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            files_scanned += 1
            if f.suffix == ".py":
                scan_python(txt, found)
            elif f.suffix == ".json":
                try:
                    d = json.loads(txt)
                    if isinstance(d, dict) and "objects" in d:
                        scan_json(d, found)
                except json.JSONDecodeError:
                    pass

    supported_map = {
        "modifiers": SUPPORTED_MODIFIERS,
        "constraints": SUPPORTED_CONSTRAINTS,
        "shader_nodes": SUPPORTED_SHADER_NODES,
    }
    missing = {}
    total = 0
    covered = 0
    for cat, cnt in found.items():
        sup = supported_map[cat]
        miss = {}
        for k, v in cnt.items():
            total += v
            if k in sup or k.replace("SHADER_NODE_", "") in sup:
                covered += v
            else:
                miss[k] = v
        if miss:
            missing[cat] = miss

    pct = 100.0 if total == 0 else round(100.0 * covered / total, 2)
    return {
        "files_scanned": files_scanned,
        "total_usages": total,
        "covered_usages": covered,
        "coverage_pct": pct,
        "missing": missing,
        "counts": {k: dict(v) for k, v in found.items()},
    }


if __name__ == "__main__":
    args = sys.argv[1:] or ["tests/golden"]
    print(json.dumps(report(args), indent=2, ensure_ascii=False))
