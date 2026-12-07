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
        **extra: Any,
    ) -> "Scene":
        fr: Dict[str, Any] = {"f": f}
        if cam_pos is not None and cam_target is not None:
            fr["cam"] = {"pos": list(cam_pos), "target": list(cam_target), "lens": lens}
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

    def look(self, scene: str, out: str, views: str = "iso,front,right,top", lens: Optional[str] = None, strict: bool = True) -> str:
        cmd = ["look", scene, "--out", out, "--views", views]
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

    def export(self, scene: str, out: str, quantize: bool = True, validate: bool = True) -> str:
        cmd = ["export", scene, "--out", out]
        if quantize:
            cmd.append("--quantize")
        if validate:
            cmd.append("--validate")
        return self._run(*cmd).stderr

    def check(self, scene: str, anim: bool = False, frames: Optional[str] = None) -> Dict[str, Any]:
        cmd = ["check", scene]
        if frames:
            cmd.append(frames)
        if anim:
            cmd.append("--anim")
        return json.loads(self._run(*cmd).stdout)
