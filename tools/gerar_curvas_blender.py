"""Generates tests/curves/blender.json: F-Curve cases evaluated by Blender, used by the tests in src/curves.rs.

    blender -b --factory-startup -P tools/gerar_curvas_blender.py -- tests/curves/blender.json

Each case records Blender's version, the curve settings, the handles Blender computed and `fc.evaluate()` samples.
"""
import bpy
import json
import sys

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
ob = bpy.data.objects.new("e", None)
bpy.context.collection.objects.link(ob)

EASES = ["SINE", "QUAD", "CUBIC", "QUART", "QUINT", "EXPO", "CIRC", "BACK", "BOUNCE", "ELASTIC"]


def make(keys, smoothing="CONT_ACCEL", extrap="CONSTANT", handle="AUTO_CLAMPED", interp="BEZIER"):
    ob.animation_data_clear()
    for k in keys:
        ob.location.x = k[1]
        ob.keyframe_insert("location", index=0, frame=k[0])
    a = ob.animation_data.action
    fc = a.layers[0].strips[0].channelbag(a.slots[0]).fcurves[0]
    fc.auto_smoothing = smoothing
    fc.extrapolation = extrap
    for kp in fc.keyframe_points:
        kp.handle_left_type = handle
        kp.handle_right_type = handle
        kp.interpolation = interp
    fc.update()
    return fc


def record(name, fc, step=0.25, extra=None):
    ks = fc.keyframe_points
    x0, x1 = ks[0].co[0], ks[-1].co[0]
    span = max(x1 - x0, 1.0)
    lo, hi = x0 - 0.6 * span, x1 + 0.6 * span
    n = int(round((hi - lo) / step))
    ts = [lo + i * step for i in range(n + 1)]
    case = {
        "name": name,
        "smoothing": fc.auto_smoothing.lower(),
        "extrap": fc.extrapolation.lower(),
        "keys": [
            {
                "co": list(k.co),
                "left": list(k.handle_left),
                "right": list(k.handle_right),
                "left_type": k.handle_left_type.lower(),
                "right_type": k.handle_right_type.lower(),
                "interp": k.interpolation.lower(),
                "easing": k.easing.lower(),
                "back": k.back,
                "amplitude": k.amplitude,
                "period": k.period,
            }
            for k in ks
        ],
        "mods": [
            {
                "type": m.type.lower(),
                "before": m.mode_before.lower(),
                "after": m.mode_after.lower(),
                "cycles_before": m.cycles_before,
                "cycles_after": m.cycles_after,
            }
            for m in fc.modifiers
            if m.type == "CYCLES"
        ],
        "t": ts,
        "v": [fc.evaluate(t) for t in ts],
    }
    if extra:
        case.update(extra)
    cases.append(case)


cases = []
MONO = [(1, 0), (10, 5), (20, 7)]
UNEVEN = [(0, 0), (3, 2), (20, 3), (22, 10)]
JUMP = [(0, 0), (10, 1), (12, 10), (30, 11)]
PEAK = [(1, 0), (10, 5), (20, 2), (30, 8)]
LONG = [(0, 0), (4, 1), (9, 3), (11, 6), (20, 6.5), (24, 12), (30, 13)]
TWO = [(0, 0), (10, 5)]

for sm in ["CONT_ACCEL", "NONE"]:
    for nm, ks in [("mono", MONO), ("uneven", UNEVEN), ("jump", JUMP), ("peak", PEAK), ("long", LONG), ("two", TWO)]:
        for ex in ["CONSTANT", "LINEAR"]:
            for h in ["AUTO_CLAMPED", "AUTO"]:
                record(f"{nm}_{sm}_{ex}_{h}".lower(), make(ks, sm, ex, h))

# a vector key in the middle, and a free key with moved handles
for sm in ["CONT_ACCEL", "NONE"]:
    fc = make(LONG, sm)
    fc.keyframe_points[3].handle_left_type = "VECTOR"
    fc.keyframe_points[3].handle_right_type = "VECTOR"
    fc.update()
    record(f"vector_{sm}".lower(), fc)

    fc = make(LONG, sm)
    k = fc.keyframe_points[2]
    k.handle_left_type = "FREE"
    k.handle_right_type = "FREE"
    k.handle_left = (2.0, 5.0)
    k.handle_right = (14.0, -1.0)
    fc.update()
    record(f"free_{sm}".lower(), fc)

    fc = make(LONG, sm)
    k = fc.keyframe_points[2]
    k.handle_left_type = "ALIGNED"
    k.handle_right_type = "ALIGNED"
    k.handle_left = (7.0, 0.5)
    fc.update()
    record(f"aligned_{sm}".lower(), fc)

# long free handles that overlap the neighbour (Blender corrects them before evaluating)
fc = make(TWO)
for k in fc.keyframe_points:
    k.handle_left_type = "FREE"
    k.handle_right_type = "FREE"
fc.keyframe_points[0].handle_right = (14.0, 9.0)
fc.keyframe_points[1].handle_left = (-6.0, -4.0)
fc.update()
record("overlap", fc)

# easings: each type in each direction, two durations, a negative change
for e in EASES:
    for d in ["EASE_IN", "EASE_OUT", "EASE_IN_OUT", "AUTO"]:
        for nm, ks in [("a", [(0, 2), (10, -3)]), ("b", [(0, 0), (37, 4)])]:
            fc = make(ks, interp=e)
            for kp in fc.keyframe_points:
                kp.easing = d
            fc.update()
            record(f"ease_{e}_{d}_{nm}".lower(), fc, step=0.5)
for e, attr, val in [("BACK", "back", 3.0), ("ELASTIC", "amplitude", 2.0), ("ELASTIC", "period", 10.0), ("ELASTIC", "amplitude", 0.5), ("ELASTIC", "amplitude", 8.0)]:
    for d in ["EASE_IN", "EASE_OUT", "EASE_IN_OUT"]:
        fc = make([(0, 0), (20, 5)], interp=e)
        for kp in fc.keyframe_points:
            kp.easing = d
            setattr(kp, attr, val)
        fc.update()
        record(f"ease_{e}_{d}_{attr}{val}".lower(), fc, step=0.5)

# mixed interpolations along one curve
fc = make(LONG)
for i, it in [(1, "LINEAR"), (2, "CONSTANT"), (4, "SINE")]:
    fc.keyframe_points[i].interpolation = it
fc.update()
record("mixed", fc)

# cycles modifier (Make Cyclic), which also makes auto handles cyclic, and its modes and counts
for nm, ks in [("peak", PEAK), ("mono", MONO)]:
    for h in ["AUTO_CLAMPED", "AUTO"]:
        fc = make(ks, handle=h)
        fc.modifiers.new("CYCLES")
        fc.update()
        record(f"cyclic_{nm}_{h}".lower(), fc, step=0.5)
for before, after, cb, ca in [
    ("REPEAT_OFFSET", "REPEAT_OFFSET", 0, 0),
    ("MIRROR", "MIRROR", 0, 0),
    ("NONE", "REPEAT", 0, 2),
    ("REPEAT", "REPEAT_OFFSET", 1, 1),
    ("MIRROR", "REPEAT", 2, 0),
]:
    fc = make(MONO)
    m = fc.modifiers.new("CYCLES")
    m.mode_before, m.mode_after, m.cycles_before, m.cycles_after = before, after, cb, ca
    fc.update()
    lo, hi = -60.0, 80.0
    record(f"cycles_{before}_{after}_{cb}_{ca}".lower(), fc, step=0.5)
    # also sample far out, where the counts run out
    cases[-1]["t"] = [lo + i * 0.5 for i in range(int((hi - lo) / 0.5) + 1)]
    cases[-1]["v"] = [fc.evaluate(t) for t in cases[-1]["t"]]


# linear extrapolation with non-bezier end keys
for it in ["LINEAR", "SINE", "CONSTANT", "BACK"]:
    fc = make(LONG, extrap="LINEAR")
    fc.keyframe_points[0].interpolation = it
    fc.keyframe_points[-1].interpolation = it
    fc.keyframe_points[-2].interpolation = it
    fc.update()
    record(f"linex_{it}".lower(), fc)

# mixed handle types on one key, a vector next to a free key, cyclic with smoothing none
for sm in ["CONT_ACCEL", "NONE"]:
    fc = make(LONG, sm)
    k = fc.keyframe_points[2]
    k.handle_left_type = "FREE"
    k.handle_left = (7.5, 0.2)
    fc.update()
    record(f"mixed_types_{sm}".lower(), fc)

    fc = make(LONG, sm)
    k = fc.keyframe_points[2]
    k.handle_left_type = "FREE"
    k.handle_right_type = "FREE"
    k.handle_left = (8.0, 2.0)
    k.handle_right = (10.0, 3.5)
    fc.keyframe_points[3].handle_left_type = "VECTOR"
    fc.keyframe_points[3].handle_right_type = "VECTOR"
    fc.update()
    record(f"vector_free_{sm}".lower(), fc)

    fc = make(PEAK, sm)
    fc.modifiers.new("CYCLES")
    fc.update()
    record(f"cyclic_peak_{sm}".lower(), fc, step=0.5)

# seeded random curves: the clamped solve with many keys
import random
rng = random.Random(7)
for i in range(40):
    n = rng.randint(6, 12)
    x, ks = 0.0, []
    for _ in range(n):
        ks.append((round(x, 2), round(rng.uniform(-5, 5) if rng.random() < 0.5 else (ks[-1][1] if ks else 0) + rng.uniform(-1, 6), 3)))
        x += rng.choice([0.5, 1, 2, 3, 5, 8, 13])
    sm = "CONT_ACCEL" if i < 30 else "NONE"
    ex = "LINEAR" if i % 2 else "CONSTANT"
    h = "AUTO" if i % 5 == 4 else "AUTO_CLAMPED"
    fc = make(ks, sm, ex, h)
    if i % 3 == 0:
        k = fc.keyframe_points[n // 2]
        t = rng.choice(["FREE", "VECTOR"])
        k.handle_left_type = t
        k.handle_right_type = t
        if t == "FREE":
            k.handle_left = (k.co[0] - 0.4, k.co[1] - 1.0)
            k.handle_right = (k.co[0] + 0.4, k.co[1] + 1.0)
        fc.update()
    if i % 7 == 3:
        fc.modifiers.new("CYCLES")
        fc.update()
    record(f"random_{i}", fc, step=0.5)

json.dump({"blender": bpy.app.version_string, "cases": cases}, open(out, "w"), indent=None, separators=(",", ":"))
print("wrote", len(cases), "cases to", out)
