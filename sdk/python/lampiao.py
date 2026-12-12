"""Lampião Python SDK — typed zero-dependency scene builder & CLI runner."""

from __future__ import annotations
from dataclasses import dataclass, field
import json
import pathlib
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class Scene:
    width: int = 960
    height: int = 540
    ss: int = 1
    fps: float = 24.0
    units: str = "m"
    world: Dict[str, Any] = field(default_factory=lambda: {"color": [0.04, 0.05, 0.07]})
    post: Dict[str, Any] = field(default_factory=lambda: {"look": "agx_punchy", "bounce": 0.03})
    materials: Dict[str, Any] = field(default_factory=dict)
    objects: List[Dict[str, Any]] = field(default_factory=list)
    anim: List[Dict[str, Any]] = field(default_factory=list)
    drivers: List[Dict[str, Any]] = field(default_factory=list)
    frames: List[Dict[str, Any]] = field(default_factory=list)
    # named parameters: {"R": 0.05, "H": "=R*4"}; with at least one, any "=expr" string in the scene reads them
    params: Dict[str, Any] = field(default_factory=dict)
    # named moments in video seconds ({"hit": 1.25}); keys take "@hit", "@hit+3"
    markers: Dict[str, float] = field(default_factory=dict)
    # JSON files of markers (lampiao beats / lipsync --markers), relative to the scene
    markers_from: List[str] = field(default_factory=list)
    # compositor nodes (impact, speed_lines, film_grain, ...)
    compositor: List[Dict[str, Any]] = field(default_factory=list)

    def add_material(self, name: str, **props: Any) -> "Scene":
        self.materials[name] = props
        return self

    def add_preset_material(self, name: str, preset: str) -> "Scene":
        self.materials[name] = {"preset": preset}
        return self

    def add_mesh(
        self,
        name: str,
        prim: str = "box",
        size: Sequence[float] = (1.0, 1.0, 1.0),
        mat: Optional[str] = None,
        loc: Optional[Sequence[float]] = None,
        rot: Optional[Sequence[float]] = None,
        place: Optional[Dict[str, Any]] = None,
        modifiers: Optional[List[Dict[str, Any]]] = None,
        **extra: Any,
    ) -> "Scene":
        mesh_spec: Dict[str, Any] = {"prim": prim}
        if prim in ("box", "plane"):
            mesh_spec["size"] = list(size)
        elif prim == "sphere":
            mesh_spec["r"] = float(size[0])
        elif prim == "cyl":
            mesh_spec["r"] = float(size[0])
            mesh_spec["h"] = float(size[1] if len(size) > 1 else 1.0)
        obj: Dict[str, Any] = {"name": name, "kind": "mesh", "mesh": mesh_spec}
        if mat:
            obj["mat"] = mat
        if loc is not None:
            obj["loc"] = list(loc)
        if rot is not None:
            obj["rot"] = list(rot)
        if place is not None:
            obj["place"] = place
        if modifiers:
            obj["modifiers"] = modifiers
        obj.update(extra)
        self.objects.append(obj)
        return self

    def add_geofunc(self, name: str, path: str, params: Optional[Dict[str, Any]] = None, mat: Optional[str] = None, **extra: Any) -> "Scene":
        """A GeoFunc program (.py) as a mesh; params override its module-level constants (needs `pip install geofunc`)."""
        mesh: Dict[str, Any] = {"prim": "geofunc", "path": path}
        if params:
            mesh["params"] = params
        obj: Dict[str, Any] = {"name": name, "kind": "mesh", "mesh": mesh}
        if mat:
            obj["mat"] = mat
        obj.update(extra)
        self.objects.append(obj)
        return self

    def add_glb(self, name: str, path: str, ragdoll: Optional[Dict[str, Any]] = None, **extra: Any) -> "Scene":
        """A character or model: .glb/.gltf, or a USD stage (.usda/.usdc/.usdz, UsdSkel rigs included).

        ragdoll: {"bones", "radius", "mass", "friction", "limit", "ground", "self_collide",
        "follow": {"strength": 1 | [[t, s], ...], "halflife"}}.
        """
        obj: Dict[str, Any] = {"name": name, "kind": "glb", "path": path}
        if ragdoll is not None:
            obj["ragdoll"] = ragdoll
        obj.update(extra)
        self.objects.append(obj)
        return self

    def add_tube_graph(
        self,
        name: str,
        points: Sequence[Sequence[float]],
        edges: Sequence[Sequence[int]],
        radius: float = 0.05,
        radii: Optional[Sequence[float]] = None,
        method: str = "sdf",
        sides: int = 12,
        mat: Optional[str] = None,
        **extra: Any,
    ) -> "Scene":
        """Watertight branching tubes from a graph; method "rings" gives flow-aligned quads."""
        mod: Dict[str, Any] = {"type": "tube_graph", "points": [list(p) for p in points], "edges": [list(e) for e in edges],
                               "radius": radius, "method": method, "sides": sides}
        if radii is not None:
            mod["radii"] = list(radii)
        return self.add_mesh(name, prim="box", size=(0.01, 0.01, 0.01), mat=mat, modifiers=[mod], **extra)

    def add_light(
        self,
        name: str,
        light_type: str = "SUN",
        energy: float = 3.5,
        loc: Optional[Sequence[float]] = None,
        rot: Optional[Sequence[float]] = None,
        **extra: Any,
    ) -> "Scene":
        obj: Dict[str, Any] = {"name": name, "kind": "light", "type": light_type, "energy": energy}
        if loc is not None:
            obj["loc"] = list(loc)
        if rot is not None:
            obj["rot"] = list(rot)
        obj.update(extra)
        self.objects.append(obj)
        return self

    def add_frame(
        self,
        f: int,
        cam_pos: Optional[Sequence[float]] = None,
        cam_target: Optional[Sequence[float]] = None,
        lens: float = 50.0,
        *,
        projection: Optional[str] = None,
        fov: Optional[float] = None,
        **extra: Any,
    ) -> "Scene":
        fr: Dict[str, Any] = {"f": f}
        if cam_pos is not None and cam_target is not None:
            fr["cam"] = {"pos": list(cam_pos), "target": list(cam_target), "lens": lens}
            if projection is not None:
                fr["cam"]["projection"] = projection
            if fov is not None:
                fr["cam"]["fov"] = fov
        elif projection is not None or fov is not None:
            raise ValueError("projection and fov require cam_pos and cam_target")
        fr.update(extra)
        self.frames.append(fr)
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "ss": self.ss,
            "fps": self.fps,
            "units": self.units,
            "world": self.world,
            "post": self.post,
            "materials": self.materials,
            "objects": self.objects,
            "anim": self.anim,
            "drivers": self.drivers,
            **({"params": self.params} if self.params else {}),
            **({"markers": self.markers} if self.markers else {}),
            **({"markers_from": self.markers_from} if self.markers_from else {}),
            **({"compositor": self.compositor} if self.compositor else {}),
        }

    def save(self, directory: str | pathlib.Path) -> Tuple[pathlib.Path, pathlib.Path]:
        d = pathlib.Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        sc_path = d / "scene.json"
        fr_path = d / "frames.jsonl"
        sc_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        frames = self.frames or [{"f": 1, "cam": {"pos": [3.0, -4.0, 2.0], "target": [0, 0, 0.5], "lens": 50}}]
        fr_path.write_text("\n".join(json.dumps(fr) for fr in frames) + "\n", encoding="utf-8")
        return sc_path, fr_path


class Lampiao:
    def __init__(self, binary: str = "lampiao") -> None:
        self.binary = binary

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([self.binary, *args], check=True, text=True, capture_output=True)

    def look(self, scene: str, out: str, views: str = "iso,front,right,top", lens: Optional[str] = None, strict: bool = True,
             frames: Optional[str] = None, sheet: Optional[int] = None) -> str:
        """`frames`: path of frames.jsonl (optional). `sheet`: N frames spread evenly over the whole take
        (frames.jsonl, else the anim curves)."""
        cmd = ["look", scene] + ([frames] if frames else []) + ["--out", out, "--views", views]
        if sheet:
            cmd += ["--sheet", str(sheet)]
        if lens:
            cmd += ["--lens", lens]
        if strict:
            cmd.append("--strict")
        return self._run(*cmd).stderr

    def render(self, scene: str, frames: str, out: str, profile: str = "final", video: Optional[str] = None, strict: bool = False) -> str:
        cmd = ["render", scene, frames, "--out", out, "--profile", profile]
        if video:
            cmd += ["--video", video]
        if strict:
            cmd.append("--strict")
        return self._run(*cmd).stderr

    def export(self, scene: str, out: str, quantize: bool = True, validate: bool = True, target: Optional[str] = None) -> str:
        """`target`: blender|godot|unity|unreal|roblox (unit/up axis baked into OBJ/STL/PLY + triangle budget)."""
        cmd = ["export", scene, "--out", out]
        if quantize:
            cmd.append("--quantize")
        if validate:
            cmd.append("--validate")
        if target:
            cmd += ["--target", target]
        return self._run(*cmd).stderr

    def tween(self, frames: str, out: str, ease: str = "monotone", favor: float = 0.0, step: int = 1,
              library: Optional[Sequence[str]] = None, fps: float = 24.0, max_angle: float = 30.0,
              model: str = "nearest", epochs: int = 30) -> str:
        """In-betweens from key poses: writes every frame between the keys of each numeric value.

        library: .bvh/.glb/.usd clips; bone in-betweens take the motion detail of the best-matching window
        (model "nearest") or of a small neural network trained on the clips (model "mlp").
        """
        args = ["tween", frames, "--out", out, "--ease", ease, "--favor", str(favor), "--step", str(step)]
        if library:
            args += ["--library", ",".join(library), "--fps", str(fps), "--max-angle", str(max_angle),
                     "--model", model, "--epochs", str(epochs)]
        return self._run(*args).stderr

    def beats(self, audio: str, out: str, fps: Optional[float] = None, start: float = 0.0,
              min_gap: float = 0.1, sensitivity: float = 1.0) -> Dict[str, Any]:
        """Onsets, tempo and beat grid of a WAV as markers (video seconds) for `markers_from`; returns the report."""
        cmd = ["beats", audio, "--out", out, "--start", str(start), "--min-gap", str(min_gap), "--sensitivity", str(sensitivity)]
        if fps:
            cmd += ["--fps", str(fps)]
        self._run(*cmd)
        return json.loads(pathlib.Path(out).read_text(encoding="utf-8"))

    def camera_match(self, points: str, image: Optional[str] = None, lens: Optional[float] = None,
                     out: Optional[str] = None, frame: int = 1) -> Dict[str, Any]:
        """A photo's camera (pos, target, lens) from 4+ marked points; `out` writes it as a frames.jsonl line."""
        cmd = ["camera-match", points] + (["--image", image] if image else [])
        if lens is not None:
            cmd += ["--lens", str(lens)]
        if out:
            cmd += ["--out", out, "--frame", str(frame)]
        return json.loads(self._run(*cmd).stdout)

    def export_geonodes(self, scene: str, obj: str, out: str, modifier: int = 0,
                        tree: Optional[str] = None) -> Dict[str, Any]:
        """Writes an object's nodes modifier as a Geometry Script program; returns the warnings."""
        cmd = ["export-geonodes", scene, "--object", obj, "--out", out, "--modifier", str(modifier)]
        if tree:
            cmd += ["--tree", tree]
        return json.loads(self._run(*cmd).stdout)

    def note(self, scene: str, text: str, frame: Optional[int] = None, obj: Optional[str] = None,
             at: Optional[Sequence[float]] = None) -> str:
        """Pins a review note to a moment and an object in review.json next to the scene."""
        cmd = ["note", scene, "--text", text]
        if frame is not None:
            cmd += ["--frame", str(frame)]
        if obj:
            cmd += ["--object", obj]
        if at:
            cmd += ["--at", ",".join(str(v) for v in at)]
        return self._run(*cmd).stderr

    def edit(self, spec: str, out: Optional[str] = None, otio: Optional[str] = None) -> str:
        """Sequencer: renders the cut into `out` and/or writes it as an OpenTimelineIO timeline (`otio`)."""
        cmd = ["edit", spec] + (["--out", out] if out else []) + (["--otio", otio] if otio else [])
        return self._run(*cmd).stderr

    def commands(self) -> Dict[str, Any]:
        """Generated index of every CLI subcommand and MCP tool."""
        return json.loads(self._run("commands").stdout)

    def check(self, scene: str, anim: bool = False, frames: Optional[str] = None) -> Dict[str, Any]:
        cmd = ["check", scene]
        if frames:
            cmd.append(frames)
        if anim:
            cmd.append("--anim")
        return json.loads(self._run(*cmd).stdout)
