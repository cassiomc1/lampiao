"""FreeCAD bridge for `lampiao import` (STEP / IGES / BREP -> tessellated parts).

Run by lampiao as `FreeCADCmd py/lampiao_freecad.py` with two environment variables:
  LAMPIAO_IN   absolute path of the .step/.stp/.iges/.igs/.brep file
  LAMPIAO_OUT  folder that receives parts.json and one <n>.tri per solid

A .tri file is: u32 vertex count, u32 triangle count, vertices as 3 x f32 (millimeters, FreeCAD's unit),
triangles as 3 x u32 (little-endian). parts.json lists {"name", "label", "file", "color", "volume_m3"}.
"""
import json
import os
import struct
import sys

import FreeCAD  # noqa: F401  (provided by FreeCADCmd)
import Part

SRC = os.environ.get("LAMPIAO_IN", "")
OUT = os.environ.get("LAMPIAO_OUT", "")
TOL = float(os.environ.get("LAMPIAO_TESS_TOL", "0.1"))  # mm of chordal deviation


def color_of(obj):
    # FreeCAD >= 1.0 keeps the appearance in App; older versions only in the GUI (not available here)
    for attr in ("ShapeAppearance",):
        try:
            mats = getattr(obj, attr)
            if mats:
                c = mats[0].DiffuseColor
                return [round(c[0], 4), round(c[1], 4), round(c[2], 4)]
        except Exception:
            pass
    return None


def solids_of(doc_objects):
    """Leaf geometry only (objects that reference no other object), in global coordinates.

    Containers (App::Part, groups) and compounds that list other features would repeat their children's solids;
    children of an App::Part store local placements, so each shape gets its object's global placement.
    """
    leaves = []
    for obj in doc_objects:
        shape = getattr(obj, "Shape", None)
        if shape is None or shape.isNull() or obj.TypeId.startswith("App::"):
            continue
        if any(getattr(o, "Shape", None) is not None and not o.TypeId.startswith("App::") for o in getattr(obj, "OutList", [])):
            continue
        leaves.append(obj)
    for obj in leaves:
        shape = obj.Shape.copy()
        try:
            shape.Placement = obj.getGlobalPlacement()
        except Exception:
            pass
        yield obj, shape


def main():
    if not SRC or not OUT:
        sys.stderr.write("lampiao_freecad: LAMPIAO_IN and LAMPIAO_OUT are required\n")
        sys.exit(2)
    os.makedirs(OUT, exist_ok=True)
    ext = os.path.splitext(SRC)[1].lower()
    doc = FreeCAD.newDocument("lampiao")
    if ext == ".brep":
        shape = Part.read(SRC)
        Part.show(shape, "part")
    else:
        import Import

        Import.insert(SRC, doc.Name)
    doc.recompute()
    parts = []
    for n, (obj, shape) in enumerate(solids_of(doc.Objects)):
        solids = shape.Solids or [shape]
        for k, solid in enumerate(solids):
            try:
                verts, tris = solid.tessellate(TOL)
            except Exception as exc:  # pragma: no cover - depends on the model
                sys.stderr.write("lampiao_freecad: %s: %s\n" % (obj.Label, exc))
                continue
            if not tris:
                continue
            fname = "%d_%d.tri" % (n, k)
            with open(os.path.join(OUT, fname), "wb") as fh:
                fh.write(struct.pack("<II", len(verts), len(tris)))
                for v in verts:
                    fh.write(struct.pack("<fff", v.x, v.y, v.z))
                for t in tris:
                    fh.write(struct.pack("<III", t[0], t[1], t[2]))
            name = obj.Label if len(solids) == 1 else "%s.%d" % (obj.Label, k + 1)
            try:
                vol = solid.Volume * 1e-9
            except Exception:
                vol = None
            parts.append({"name": name, "label": obj.Label, "file": fname, "color": color_of(obj), "volume_m3": vol})
    with open(os.path.join(OUT, "parts.json"), "w") as fh:
        json.dump({"source": SRC, "parts": parts}, fh)


main()
