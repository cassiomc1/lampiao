#!/usr/bin/env python3
"""Same-driver base/head goldens, without reading or updating production refs.

Exact bytes are intentional: both binaries run on the same lavapipe installation.
No Apple M2 references, PSNR allowance, or update-then-test shortcut is used.
Changed/new/deleted fixtures are reported and excluded; at least one must remain. A fixture renamed
without changing any tracked file is paired with its base by content and still compared.
A fixture that fails identically in base and head is reported as unsupported by this
driver (never as a pass); a failure in the head only is always an error (regression). A
failure in the base only is reported as `fixed` (the head makes the fixture render where the
base could not): listed, never counted as a comparison, since there is nothing to compare.
Outputs and a hash diff are retained even on failure. Python standard library only.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


SUFFIXES = {".png", ".jpg", ".jpeg", ".json", ".exr"}
IMAGES = SUFFIXES - {".json"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures(root):
    # Every tracked file of the fixture is an input, not just the comparable outputs:
    # a changed .obj/.ply/.stl/.bin between base and head invalidates the comparison,
    # and the temporary copy must be complete for the render to mean anything.
    raw = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-z", "--", "tests/golden"]
    )
    result = {}
    for item in raw.decode().split("\0"):
        if not item:
            continue
        parts = Path(item).parts
        if len(parts) < 4 or "ref" in parts[3:]:
            continue
        result.setdefault(parts[2], {})[str(Path(*parts[3:]))] = digest(root / item)
    return result


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from strings(child)


def inputs(src):
    scene = json.loads((src / "scene.json").read_text())
    frames = [json.loads(line) for line in (src / "frames.jsonl").read_text().splitlines() if line.strip()]
    if not frames:
        raise ValueError("empty frames.jsonl")
    # Only self-contained fixtures: external dependencies are not covered by the
    # per-fixture tracked-file hash. Never silently compare different assets.
    for value in strings([scene, frames]):
        if value.startswith(("/", "~", "file:", "http:", "https:")) or ".." in Path(value).parts:
            raise ValueError(f"unsupported external dependency/path: {value}")
    return scene, frames


def inventory(folder):
    return {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.suffix.lower() in SUFFIXES}


def compare(label, left, right, report):
    a, b = inventory(left), inventory(right)
    differences = {name: {"left": a.get(name), "right": b.get(name)}
                   for name in sorted(a.keys() | b.keys()) if a.get(name) != b.get(name)}
    report["comparisons"].append({"label": label, "files": len(a), "diff": differences})
    if not a or not b:
        raise ValueError(f"{label}: no comparable artifact")
    if differences:
        raise ValueError(f"{label}: {len(differences)} differing file(s); see report.json and outputs")


def run(binary, src, out, cache, min_images=1):
    # Rewrite from scratch: the compared inventory must come from this run only, never from
    # leftovers of a previous run in the same artifacts folder.
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    env = dict(os.environ, LAMPIAO_SHADOW_CACHE=str(cache))
    # Base always gets 0, even if its older code ignores the new switch. Never
    # assume an old baseline supports cache-on merely because an env var is set.
    with (out / "stdout.log").open("wb") as stdout, (out / "stderr.log").open("wb") as stderr:
        result = subprocess.run(
            [str(binary), "render", str(src / "scene.json"), str(src / "frames.jsonl"),
             "--out", str(out), "--out-force"], cwd=out, env=env,
            stdout=stdout, stderr=stderr, timeout=900,
        )
    if result.returncode:
        raise ValueError(f"render failed ({result.returncode}): {out}")
    images = [p for p in out.rglob("*") if p.is_file() and p.suffix.lower() in IMAGES]
    if len(images) < min_images or any(p.stat().st_size == 0 for p in images):
        raise ValueError(f"empty/incomplete output: {out} ({len(images)} images)")


class DriverLimitation(Exception):
    """Both binaries fail the same way on this driver: missing support, not a regression."""


def signature(message, out):
    # The last useful stderr line of the render: wgpu's panic reason says more than the
    # exit code, and the backtrace hint is never the cause (it is always the last line).
    try:
        lines = [x.strip() for x in (out / "stderr.log").read_text(errors="replace").splitlines() if x.strip()]
    except OSError:
        lines = []
    lines = [x for x in lines if not x.startswith(("note: run with", "Caused by:"))]
    return f"{message} | {lines[-1] if lines else 'no stderr'}"


def classify(base_error, head_error):
    """Decision table for the pair of runs: what is a driver limitation and what is code."""
    if base_error and head_error:
        return "unsupported"
    if base_error:
        return "base-only"
    if head_error:
        return "head-only"
    return "compare"


def executed(binary, src, out, cache, min_images=1):
    # The reason instead of raising: "broke only in the head" (regression) must be told apart
    # from "broke in both" (the driver cannot render this scene at all).
    try:
        run(binary, src, out, cache, min_images)
        return None
    except (ValueError, subprocess.TimeoutExpired) as error:
        return signature(str(error), out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-root", "head-root", "base-bin", "head-bin", "artifacts"):
        parser.add_argument("--" + name, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    report = {"excluded": {}, "unsupported": {}, "fixed": {}, "selected": [], "comparisons": [], "errors": []}

    def attempt(label, operation):
        try:
            operation()
        except DriverLimitation as error:
            report["unsupported"][label] = str(error)
            print(f"UNSUPPORTED {label}: {error}", flush=True)
        except Exception as error:
            message = f"{label}: {error}"
            report["errors"].append(message)
            print(message, flush=True)

    try:
        # Confirm the actual backend, not just WGPU_BACKEND (the engine constructs
        # its Instance explicitly). The ICD env confines Vulkan to lavapipe.
        adapters = []
        for label, binary in (("base", args.base_bin), ("head", args.head_bin)):
            probe = subprocess.run([str(binary), "probe"], capture_output=True, text=True,
                                   timeout=120, env=dict(os.environ, LAMPIAO_SHADOW_CACHE="0"))
            (args.artifacts / f"probe-{label}.log").write_text(probe.stdout + probe.stderr)
            probe.check_returncode()
            gpu = json.loads(probe.stdout)["gpu"]
            if "Vulkan" not in gpu or not any(x in gpu.lower() for x in ("llvmpipe", "lavapipe")):
                raise ValueError(f"{label}: expected lavapipe Vulkan, got {gpu}")
            adapters.append(gpu)
        if adapters[0] != adapters[1]:
            raise ValueError(f"different drivers: {adapters}")

        base, head = fixtures(args.base_root), fixtures(args.head_root)
        # A fixture renamed without touching any tracked file is still the same input: pair it with
        # the base fixture whose {file: digest} map is identical (only when that match is unique).
        by_content = {}
        for name, files in base.items():
            if name not in head:
                by_content.setdefault(frozenset(files.items()), []).append(name)
        renamed = {}
        for name, files in head.items():
            if name not in base:
                match = by_content.get(frozenset(files.items()), [])
                if len(match) == 1:
                    renamed[name] = match[0]
        report["renamed"] = {name: old for name, old in sorted(renamed.items())}
        paired_old = set(renamed.values())
        for name in sorted((base.keys() | head.keys()) - paired_old):
            if name in renamed:
                print(f"RENAMED {renamed[name]} -> {name}", flush=True)
            elif name not in base or name not in head or base[name] != head[name]:
                report["excluded"][name] = "fixture added/removed/changed between base and head"
                continue
            try:
                inputs(args.head_root / "tests/golden" / name)
            except (ValueError, OSError) as error:
                report["excluded"][name] = str(error)
                continue
            report["selected"].append(name)
        for name, reason in report["excluded"].items():
            print(f"EXCLUDED {name}: {reason}", flush=True)
        if not report["selected"]:
            raise ValueError("no eligible unchanged common fixture")

        with tempfile.TemporaryDirectory(prefix="lampiao-visual-") as temporary:
            work = Path(temporary)
            for name in report["selected"]:
                src = work / name
                src.mkdir()
                # Copy tracked fixture inputs only, never local refs or ignored assets.
                for relative in head[name]:
                    destination = src / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(args.head_root / "tests/golden" / name / relative, destination)
                outputs = args.artifacts / "golden" / name

                def golden():
                    base_error = executed(args.base_bin, src, outputs / "base-off", 0)
                    head_error = executed(args.head_bin, src, outputs / "head-off", 0)
                    verdict = classify(base_error, head_error)
                    if verdict == "unsupported":
                        raise DriverLimitation(f"render fails in both binaries on this driver — {base_error}")
                    if verdict == "base-only":
                        # the head fixes the fixture on this driver: nothing to compare, but it is recorded
                        report["fixed"][name] = base_error
                        print(f"FIXED {name}: only the base failed — {base_error}", flush=True)
                        return
                    if verdict == "head-only":
                        raise ValueError(f"REGRESSION: only the HEAD failed: {head_error}")
                    compare(name, outputs / "base-off", outputs / "head-off", report)

                attempt(name, golden)

            # Static raster multi-frame probe deliberately holds all frame values
            # constant: later frames can reuse shadows, unlike a one-frame test.
            # `post.aov` is excluded too: it routes through the path tracer's BVH, so it
            # is not a raster-only probe of the shadow cache.
            def raster_only(path):
                post = inputs(path)[0].get("post", {})
                return post.get("engine", "raster") != "path" and not post.get("aov")
            raster = [name for name in report["selected"] if raster_only(work / name)]
            if not raster:
                raise ValueError("no raster fixture to test the cache")
            source = work / ("basic" if "basic" in raster else raster[0])
            scene, _ = inputs(source)
            scene.pop("anim", None)
            (source / "scene.json").write_text(json.dumps(scene))
            (source / "frames.jsonl").write_text('{"f":1}\n{"f":2}\n{"f":3}\n')
            cache_out = args.artifacts / "cache"
            shutil.copytree(source, cache_out / "inputs", dirs_exist_ok=True)

            def cache_test():
                # Fail rather than claiming cache coverage on a head without the switch.
                if not any("LAMPIAO_SHADOW_CACHE" in p.read_text() for p in (args.head_root / "src").rglob("*.rs")):
                    raise ValueError("head does not implement LAMPIAO_SHADOW_CACHE")
                off = executed(args.head_bin, source, cache_out / "off", 0, min_images=3)
                on = executed(args.head_bin, source, cache_out / "on", 1, min_images=3)
                verdict = classify(off, on)
                if verdict == "unsupported":
                    raise DriverLimitation(f"cache off/on does not render on this driver — {off}")
                if verdict != "compare":
                    raise ValueError(f"cache off/on diverged while rendering: {off or on}")
                compare("head cache off/on (3 frames)", cache_out / "off", cache_out / "on", report)

            attempt("cache", cache_test)
            if not report["comparisons"]:
                raise ValueError("no effective comparison: everything was excluded or is unsupported on the driver")
    except Exception as error:
        report["errors"].append(str(error))
        print(f"ERROR: {error}", flush=True)
    finally:
        (args.artifacts / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(report['selected'])} fixtures selected; {len(report['comparisons'])} comparisons; "
          f"{len(report['unsupported'])} unsupported on the driver; {len(report['fixed'])} fixed; "
          f"{len(report['errors'])} errors", flush=True)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
