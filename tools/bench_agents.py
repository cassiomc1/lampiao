#!/usr/bin/env python3
"""
Benchmark orientado a agentes para o Lampião (inspirado nos benchmarks de forma / bonedry / hullyeah).
Mede:
  1. Economia de tokens/caracteres em cenas escritas com:
     - Presets PBR calibrados (`preset:*`)
     - Shader inline (`Material.shader`) vs grafo JSON verboso
     - Posicionamento relacional (`Object.place`)
  2. Economia de tokens do schema MCP (`lampiao mcp` vs `lampiao mcp --compact`)
  3. Latência cold-start de `check`, `draw`, `condition` e `export` (.glb quantizado, .3mf, .usdz)
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BIN = Path(__file__).resolve().parent.parent / "target" / "release" / "lampiao"


def approx_tokens(text: str) -> int:
    # Aproximação conservadora (~4 chars/token) quando tiktoken não está instalado
    return max(1, (len(text) + 3) // 4)


def run_cmd(args: list[str], stdin_text: str | None = None) -> tuple[float, int, str, str]:
    t0 = time.perf_counter()
    p = subprocess.run(
        [str(BIN)] + args,
        input=stdin_text,
        text=True,
        capture_output=True,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    return ms, p.returncode, p.stdout, p.stderr


def main() -> int:
    if not BIN.exists():
        print(f"Binário não encontrado em {BIN}. Compile com: cargo build --release", file=sys.stderr)
        return 1

    # 1. Comparação de tokens: cena verbosa vs cena compacta com presets + shader inline + place
    verbose_scene = {
        "width": 512, "height": 512, "ss": 1,
        "materials": {
            "steel": {"base": [0.62, 0.64, 0.67], "rough": 0.28, "metal": 1.0, "ior": 2.5, "aniso": 0.55},
            "ceramic": {
                "base": [0.9, 0.89, 0.86], "rough": 0.14, "coat": 0.85, "coat_rough": 0.04,
                "nodes": {
                    "c": {"type": "coord"},
                    "s": {"type": "vmath", "op": "scale", "a": "c.position", "scale": 6.0},
                    "n": {"type": "noise", "vector": "s.vector", "scale": 1.0, "detail": 4.0},
                    "m": {"type": "mix", "a": [0.9, 0.89, 0.86], "b": [0.1, 0.3, 0.8], "fac": "n.fac"},
                    "rm": {"type": "math", "op": "multiply", "a": "n.fac", "b": 0.5},
                    "ra": {"type": "math", "op": "add", "a": 0.1, "b": "rm.value"},
                    "cl": {"type": "clamp", "value": "ra.value", "min": 0.05, "max": 0.95},
                },
                "out": {"base": "m.color", "rough": "cl.result"},
            },
        },
        "objects": [
            {"name": "floor", "kind": "mesh", "mesh": {"prim": "box", "size": [6, 6, 0.2]}, "loc": [0, 0, -0.1], "mat": "steel"},
            {"name": "pedestal", "kind": "mesh", "mesh": {"prim": "box", "size": [1.0, 1.0, 0.8]}, "loc": [0, 0, 0.4], "mat": "steel"},
            {"name": "orb", "kind": "mesh", "mesh": {"prim": "sphere", "r": 0.3}, "loc": [0, 0, 1.1], "mat": "ceramic"},
        ],
    }
    compact_scene = {
        "width": 512, "height": 512, "ss": 1,
        "materials": {
            "ceramic": {
                "preset": "ceramic_glazed",
                "shader": "g=noise(pos*6,detail=4); base=mix(base,rgb(0.1,0.3,0.8),g); rough=clamp(0.1+g*0.5,0.05,0.95)",
            }
        },
        "objects": [
            {"name": "floor", "kind": "mesh", "mesh": {"prim": "box", "size": [6, 6, 0.2]}, "loc": [0, 0, -0.1], "mat": "preset:brushed_steel"},
            {"name": "pedestal", "kind": "mesh", "mesh": {"prim": "box", "size": [1.0, 1.0, 0.8]}, "place": {"on": "floor", "align": {"x": "center", "y": "center"}}, "mat": "preset:brushed_steel"},
            {"name": "orb", "kind": "mesh", "mesh": {"prim": "sphere", "r": 0.3}, "place": {"on": "pedestal", "align": {"x": "center", "y": "center"}}, "mat": "ceramic"},
        ],
    }

    tok_v = approx_tokens(json.dumps(verbose_scene))
    tok_c = approx_tokens(json.dumps(compact_scene))

    # 2. Schema MCP: full vs --compact
    req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n"
    _, _, out_full, _ = run_cmd(["mcp"], stdin_text=req)
    _, _, out_comp, _ = run_cmd(["mcp", "--compact"], stdin_text=req)
    mcp_full_tok = approx_tokens(out_full)
    mcp_comp_tok = approx_tokens(out_comp)

    # 3. Latência cold-start real em pasta temporária
    with tempfile.TemporaryDirectory(prefix="lampiao_bench_") as td:
        sc_path = os.path.join(td, "scene.json")
        with open(sc_path, "w") as f:
            json.dump(compact_scene, f)

        ms_check, rc_check, _, _ = run_cmd(["check", sc_path])
        ms_draw, rc_draw, _, _ = run_cmd(["draw", sc_path, "--out", os.path.join(td, "bp.svg")])
        ms_cond, rc_cond, _, _ = run_cmd(["condition", sc_path, "--hulls", "4", "--out", os.path.join(td, "out.glb"), "--quantize"])
        ms_3mf, rc_3mf, _, _ = run_cmd(["export", sc_path, "--out", os.path.join(td, "out.3mf")])
        ms_usdz, rc_usdz, _, _ = run_cmd(["export", sc_path, "--out", os.path.join(td, "out.usdz")])

        glb_sz = os.path.getsize(os.path.join(td, "out.glb")) if rc_cond == 0 else 0
        mf3_sz = os.path.getsize(os.path.join(td, "out.3mf")) if rc_3mf == 0 else 0
        usdz_sz = os.path.getsize(os.path.join(td, "out.usdz")) if rc_usdz == 0 else 0

    report = {
        "scene_tokens": {"verbose": tok_v, "compact": tok_c, "reduction_x": round(tok_v / tok_c, 2)},
        "mcp_schema_tokens": {"full": mcp_full_tok, "compact": mcp_comp_tok, "reduction_x": round(mcp_full_tok / mcp_comp_tok, 2)},
        "cold_start_ms": {
            "check_with_contacts": round(ms_check, 1),
            "draw_svg_blueprint": round(ms_draw, 1),
            "condition_hulls_qglb": round(ms_cond, 1),
            "export_3mf": round(ms_3mf, 1),
            "export_usdz": round(ms_usdz, 1),
        },
        "export_bytes": {"glb_quantized": glb_sz, "3mf": mf3_sz, "usdz": usdz_sz},
        "all_ok": all(rc == 0 for rc in [rc_check, rc_draw, rc_cond, rc_3mf, rc_usdz]),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
