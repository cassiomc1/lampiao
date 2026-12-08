//! DuMalEngine bridge: converts the `RemoteSceneSnapshot` (Three.js, Y up) into Lampião's `Scene` + `Frame`
//! (Z up), replacing the colab-renderer's `blender_cycles` backend (which launched Blender for every frame).
//! Axes: Three (x, y, z) → Lampião (x, -z, y), the same map the Blender script used.
//! Covers everything the Blender backend did (camera, ground plane, one shape per object) and also what it
//! ignored: color/roughness/metal/emission, lights, flashlight, sun, gradient sky and atmospheric fog.
use crate::scene::{Frame, Scene};
use glam::{EulerRot, Mat3, Quat, Vec3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;

#[derive(Deserialize, Clone, Copy, Debug)]
#[serde(default)]
pub struct V3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}
impl Default for V3 {
    fn default() -> Self {
        V3 { x: 0.0, y: 0.0, z: 0.0 }
    }
}
impl V3 {
    fn three(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }
}

fn ones() -> V3 {
    V3 { x: 1.0, y: 1.0, z: 1.0 }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Camera {
    pub position: V3,
    pub target: V3,
    pub fov: f32,
    pub near: f32,
    pub far: f32,
}
impl Default for Camera {
    fn default() -> Self {
        Camera { position: V3 { x: 12.0, y: 6.5, z: 16.0 }, target: V3 { x: 0.5, y: 2.2, z: -1.5 }, fov: 60.0, near: 0.1, far: 450.0 }
    }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Atmosphere {
    #[serde(rename = "sunElevation")]
    pub sun_elevation: f32,
    #[serde(rename = "sunAzimuth")]
    pub sun_azimuth: f32,
    #[serde(rename = "zenithColor")]
    pub zenith: String,
    #[serde(rename = "horizonColor")]
    pub horizon: String,
    #[serde(rename = "groundColor")]
    pub ground: String,
    #[serde(rename = "fogColor")]
    pub fog: String,
    #[serde(rename = "fogDensity")]
    pub fog_density: f32,
    #[serde(rename = "sunColor")]
    pub sun: String,
    #[serde(rename = "sunIntensity")]
    pub sun_intensity: f32,
    pub exposure: f32,
}
impl Default for Atmosphere {
    fn default() -> Self {
        Atmosphere {
            sun_elevation: 6.0,
            sun_azimuth: 225.0,
            zenith: "#0b162a".into(),
            horizon: "#364d68".into(),
            ground: "#0c131d".into(),
            fog: "#1b2b3d".into(),
            fog_density: 0.018,
            sun: "#ffaa6b".into(),
            sun_intensity: 1.65,
            exposure: 1.12,
        }
    }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Flashlight {
    pub enabled: bool,
    pub boosted: bool,
    pub position: V3,
    pub direction: V3,
    pub intensity: f32,
    pub angle: f32,
}
impl Default for Flashlight {
    fn default() -> Self {
        Flashlight {
            enabled: true,
            boosted: false,
            position: V3 { x: 12.0, y: 6.3, z: 16.0 },
            direction: V3 { x: -0.5, y: -0.2, z: -0.8 },
            intensity: 42.0,
            angle: 0.58,
        }
    }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Obj {
    pub name: String,
    pub kind: String,
    pub position: V3,
    pub rotation: V3,
    pub scale: V3,
    #[serde(rename = "boundsMin")]
    pub bounds_min: Option<V3>,
    #[serde(rename = "boundsMax")]
    pub bounds_max: Option<V3>,
    pub color: String,
    pub emissive: String,
    #[serde(rename = "emissiveIntensity")]
    pub emissive_intensity: f32,
    pub roughness: f32,
    pub metalness: f32,
    pub visible: bool,
}
impl Default for Obj {
    fn default() -> Self {
        Obj {
            name: String::new(),
            kind: "box".into(),
            position: V3::default(),
            rotation: V3::default(),
            scale: ones(),
            bounds_min: None,
            bounds_max: None,
            color: "#cbd5e1".into(),
            emissive: "#000000".into(),
            emissive_intensity: 0.0,
            roughness: 0.7,
            metalness: 0.1,
            visible: true,
        }
    }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Lamp {
    pub name: String,
    pub kind: String,
    pub position: V3,
    pub direction: Option<V3>,
    pub color: String,
    pub intensity: f32,
    pub angle: f32,
}
impl Default for Lamp {
    fn default() -> Self {
        Lamp { name: String::new(), kind: "point".into(), position: V3::default(), direction: None, color: "#ffd580".into(), intensity: 15.0, angle: 0.6 }
    }
}

#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Snapshot {
    pub camera: Camera,
    pub atmosphere: Atmosphere,
    pub flashlight: Flashlight,
    pub objects: Vec<Obj>,
    pub lights: Vec<Lamp>,
}

/// Output settings (the colab-renderer `RenderSettings` that still make sense without path tracing).
#[derive(Clone, Debug)]
pub struct Opts {
    pub width: u32,
    pub height: u32,
    /// Cycles used samples per pixel; here it only decides supersampling (≥2 → renders at 2× and downscales)
    pub samples: u32,
    pub quality: u8,
}
impl Default for Opts {
    fn default() -> Self {
        Opts { width: 960, height: 540, samples: 4, quality: 88 }
    }
}

/// Beyond this the sky/ground are no longer just a visible edge: the horizon fades into the fog.
const GROUND_SIZE: f32 = 2000.0;
/// DuMalEngine terrain ground (same color the CUDA backend uses).
const GROUND_COLOR: [f32; 3] = [0.04, 0.075, 0.05];
/// Flashlight color (the CUDA backend's).
const FLASHLIGHT_COLOR: [f32; 3] = [1.0, 0.93, 0.78];

/// Three (x, y, z) → lampião/Blender (x, -z, y).
fn conv(v: Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}

fn arr(v: Vec3) -> [f32; 3] {
    [v.x, v.y, v.z]
}

fn srgb_lin(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// "#rgb" / "#rrggbb" (sRGB) → linear; unreadable becomes gray as in the CUDA backend.
pub fn hex_linear(s: &str) -> [f32; 3] {
    let h = s.trim().trim_start_matches('#');
    let full: String = if h.len() == 3 { h.chars().flat_map(|c| [c, c]).collect() } else { h.to_string() };
    if full.len() != 6 || !full.is_ascii() {
        return [0.8; 3];
    }
    let ch = |i: usize| u8::from_str_radix(&full[i..i + 2], 16).map(|v| srgb_lin(v as f32 / 255.0));
    match (ch(0), ch(2), ch(4)) {
        (Ok(r), Ok(g), Ok(b)) => [r, g, b],
        _ => [0.8; 3],
    }
}

/// Three's XYZ Euler (matrix Rx·Ry·Rz, Y-up axes) → Blender's XYZ Euler (Rz·Ry·Rx, Z up).
pub fn rot_three_to_lampiao(r: Vec3) -> [f32; 3] {
    let rt = Mat3::from_rotation_x(r.x) * Mat3::from_rotation_y(r.y) * Mat3::from_rotation_z(r.z);
    let c = Mat3::from_cols(Vec3::X, Vec3::Z, -Vec3::Y);
    euler_zyx(Quat::from_mat3(&(c * rt * c.transpose())))
}

fn euler_zyx(q: Quat) -> [f32; 3] {
    let (z, y, x) = q.normalize().to_euler(EulerRot::ZYX);
    [x, y, z]
}

/// Rotation of an object whose local -Z points at `d` (Blender's light convention).
fn aim(d: Vec3) -> [f32; 3] {
    euler_zyx(Quat::from_rotation_arc(-Vec3::Z, d.normalize_or_zero().try_normalize().unwrap_or(-Vec3::Z)))
}

/// Lens (mm, 36 mm sensor on the long side) giving Three's vertical FOV for this aspect ratio.
pub fn lens_mm(fov_v_graus: f32, w: u32, h: u32) -> f32 {
    let tv = (fov_v_graus.clamp(1.0, 175.0).to_radians() * 0.5).tan();
    let aspect = w as f32 / h as f32;
    if w >= h { 18.0 / (aspect * tv) } else { 18.0 / tv }
}

/// DuMalEngine sky (horizon/zenith/ground gradient + sun glow), the same as the CUDA backend's.
pub struct Sky {
    zenith: Vec3,
    horizon: Vec3,
    ground: Vec3,
    sun: Vec3,
    /// sun direction (Lampião space)
    sun_dir: Vec3,
}

impl Sky {
    pub fn new(a: &Atmosphere) -> Sky {
        let v = |s: &str| Vec3::from(hex_linear(s));
        let phi = (90.0 - a.sun_elevation).to_radians();
        let th = a.sun_azimuth.to_radians();
        let sun3 = Vec3::new(phi.sin() * th.sin(), phi.cos(), phi.sin() * th.cos());
        Sky { zenith: v(&a.zenith), horizon: v(&a.horizon), ground: v(&a.ground), sun: v(&a.sun), sun_dir: conv(sun3.normalize_or_zero()) }
    }

    /// Radiance in a direction of Lampião space (Z up).
    pub fn radiance(&self, d: Vec3) -> Vec3 {
        let y = d.z;
        let mut s = self.horizon.lerp(self.zenith, y.max(0.0).sqrt());
        if y < 0.0 {
            s = self.horizon.lerp(self.ground, (-y * 3.0).clamp(0.0, 1.0));
        }
        let sd = d.dot(self.sun_dir).max(0.0);
        s + self.sun * (sd.powf(12.0) * 0.45 + sd.powf(220.0) * 1.4)
    }

    /// Mean radiance the fog receives from the sky: (E(+Z) + E(-Z)) / 2π, the same math as the fog shader.
    fn ambient(&self) -> Vec3 {
        let (n_u, n_v) = (64u32, 32u32);
        let (mut up, mut down) = (Vec3::ZERO, Vec3::ZERO);
        for j in 0..n_v {
            let th = ((j as f32 + 0.5) / n_v as f32 - 0.5) * std::f32::consts::PI;
            let dw = (std::f32::consts::TAU / n_u as f32) * (std::f32::consts::PI / n_v as f32) * th.cos();
            for i in 0..n_u {
                let ph = (i as f32 + 0.5) / n_u as f32 * std::f32::consts::TAU;
                let d = Vec3::new(th.cos() * ph.cos(), th.cos() * ph.sin(), th.sin());
                let l = self.radiance(d) * dw * d.z.abs();
                if d.z > 0.0 { up += l } else { down += l }
            }
        }
        (up + down) / std::f32::consts::TAU
    }

    /// Equirectangular map (Lampião convention, `tex::load_env`) in RGB f32, row 0 = zenith.
    pub fn env_map(&self, w: u32, h: u32) -> Vec<image::Rgb<f32>> {
        let mut px = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            let th = (1.0 - (y as f32 + 0.5) / h as f32 - 0.5) * std::f32::consts::PI;
            for x in 0..w {
                let ph = -((x as f32 + 0.5) / w as f32 - 0.5) * std::f32::consts::TAU;
                let l = self.radiance(Vec3::new(th.cos() * ph.cos(), th.cos() * ph.sin(), th.sin()));
                px.push(image::Rgb([l.x, l.y, l.z]));
            }
        }
        px
    }
}

/// Writes the sky as an HDRI (.hdr) for the scene's `world.hdr`.
pub fn write_sky(path: &str, snap: &Snapshot) -> anyhow::Result<()> {
    let (w, h) = (512u32, 256u32);
    let px = Sky::new(&snap.atmosphere).env_map(w, h);
    let f = std::io::BufWriter::new(std::fs::File::create(path)?);
    image::codecs::hdr::HdrEncoder::new(f).encode(&px, w as usize, h as usize)?;
    Ok(())
}

/// Object box in Three space: (center, extent, Three Euler rotation).
/// With `bounds` (world box) the rotation is already inside it; without, position + scale + rotation apply.
fn box_of(o: &Obj) -> (Vec3, Vec3, Vec3) {
    if let (Some(lo), Some(hi)) = (o.bounds_min, o.bounds_max) {
        let (lo, hi) = (lo.three(), hi.three());
        let ext = (hi - lo).abs();
        if ext.max_element() > 1e-6 && ext.is_finite() {
            return ((lo + hi) * 0.5, ext, Vec3::ZERO);
        }
    }
    (o.position.three(), o.scale.three().abs(), o.rotation.three())
}

/// Builds Lampião's scene and frame. `hdr` is the path of the sky written by `write_sky`.
pub fn convert(snap: &Snapshot, o: &Opts, hdr: &str) -> anyhow::Result<(Scene, Frame)> {
    let (w, h) = (o.width.max(16), o.height.max(16));
    let a = &snap.atmosphere;
    let sky = Sky::new(a);
    let mut materials = serde_json::Map::new();
    let mut ids: HashMap<String, String> = HashMap::new();
    let mut objs: Vec<Value> = Vec::new();

    let mut material = |m: Value| -> String {
        let k = m.to_string();
        let n = ids.len();
        ids.entry(k).or_insert_with(|| {
            let id = format!("m{n}");
            materials.insert(id.clone(), m);
            id
        })
        .clone()
    };

    // ground (the Blender backend also placed a plane at the origin)
    let ground = material(json!({"base": GROUND_COLOR, "rough": 0.9}));
    objs.push(json!({"name": "ground", "kind": "mesh", "mesh": {"prim": "plane", "size": [GROUND_SIZE, GROUND_SIZE]}, "mat": ground}));

    for ob in snap.objects.iter().filter(|x| x.visible) {
        let (c3, e3, r3) = box_of(ob);
        let ext = e3.max(Vec3::splat(0.01));
        let mat = material(json!({
            "base": hex_linear(&ob.color),
            "rough": ob.roughness.clamp(0.0, 1.0),
            "metal": ob.metalness.clamp(0.0, 1.0),
            "emit": hex_linear(&ob.emissive),
            "emit_k": ob.emissive_intensity.max(0.0),
        }));
        // Lampião axes: x = x, y = Three's z, z = Three's y
        let (mesh, rot) = match ob.kind.as_str() {
            "sphere" => (json!({"prim": "sphere", "r": ext.max_element() * 0.5, "segs": 32}), Vec3::ZERO),
            "cylinder" => (json!({"prim": "cyl", "r": ext.x.max(ext.z) * 0.5, "h": ext.y, "v": 24}), r3),
            "cone" => (json!({"prim": "cyl", "r": ext.x.max(ext.z) * 0.5, "r2": 0.0, "h": ext.y, "v": 24}), r3),
            _ => (json!({"prim": "box", "size": [ext.x, ext.z, ext.y]}), r3),
        };
        objs.push(json!({
            "name": ob.name, "kind": "mesh", "mesh": mesh, "mat": mat,
            "loc": arr(conv(c3)), "rot": rot_three_to_lampiao(rot),
        }));
    }

    // sun (the Moon at night: the CUDA backend raises the direction below 0.18 so the ground is not black)
    let mut sun3 = Vec3::new(sky.sun_dir.x, sky.sun_dir.z, -sky.sun_dir.y); // lampião → Three
    if sun3.y < 0.18 {
        sun3.y = 0.28;
        sun3 = sun3.normalize();
    }
    objs.push(json!({
        "name": "sun", "kind": "light", "type": "SUN", "energy": a.sun_intensity.max(0.0),
        "color": hex_linear(&a.sun), "size": 0.0, "rot": aim(-conv(sun3)),
    }));
    let mut sun_fog = sky.sun * a.sun_intensity.max(0.0) / (4.0 * std::f32::consts::PI);

    let down = Vec3::new(0.0, -1.0, 0.0);
    for l in snap.lights.iter().take(48) {
        let color = hex_linear(&l.color);
        let dir = conv(l.direction.map(|d| d.three()).filter(|d| d.length_squared() > 0.0).unwrap_or(down));
        let (tipo, energy, spot) = match l.kind.as_str() {
            "spot" => ("SPOT", l.intensity * 4.0 * std::f32::consts::PI, l.angle * 2.0),
            "directional" => ("SUN", l.intensity, 0.0),
            _ => ("POINT", l.intensity * 4.0 * std::f32::consts::PI, 0.0),
        };
        if energy <= 0.0 {
            continue;
        }
        objs.push(json!({
            "name": l.name, "kind": "light", "type": tipo, "energy": energy, "color": color, "size": 0.05,
            "spot": spot.max(0.05), "blend": 0.3, "loc": arr(conv(l.position.three())), "rot": aim(dir),
        }));
    }

    let f = &snap.flashlight;
    if f.enabled && f.intensity > 0.0 {
        // soft edge as in the CUDA backend: full up to 55% of the angle, fades out at the full angle
        let (co, ci) = (f.angle.cos(), (f.angle * 0.55).cos());
        let blend = ((ci - co) / (1.0 - co).max(1e-4)).clamp(0.01, 1.0);
        let k = f.intensity * if f.boosted { 2.1 } else { 1.0 };
        objs.push(json!({
            "name": "flashlight", "kind": "light", "type": "SPOT", "energy": k * 4.0 * std::f32::consts::PI,
            "color": FLASHLIGHT_COLOR, "size": 0.03, "spot": (f.angle * 2.0).max(0.05), "blend": blend,
            "loc": arr(conv(f.position.three())), "rot": aim(conv(f.direction.three())),
        }));
    }

    // Three's exponential fog → a volumetric box around the camera. The scattering color is normalized by the
    // light the fog receives without shadow (sky + sun), so it stays at `fogColor` and still shows beams and shadows.
    let cam3 = snap.camera.position.three();
    if a.fog_density > 0.0 {
        let amb = sky.ambient() + sun_fog;
        sun_fog = Vec3::from(hex_linear(&a.fog)) / amb.max(Vec3::splat(1e-3));
        let far = snap.camera.far.max(50.0);
        let c = conv(cam3);
        // Three's FogExp2: T = exp(-(ρd)²); the volume is linear (T = exp(-kd)). k = ρ/2 makes them equal at d = 0.5/ρ:
        // close up it is a bit denser than Three's, far away a bit thinner, without the veil of k = ρ.
        let k = a.fog_density * 0.5;
        objs.push(json!({
            "name": "fog", "kind": "fog", "size": [far * 2.0, far * 2.0, far], "dens": [k, k],
            "col": arr(sun_fog.min(Vec3::splat(50.0))), "aniso": 0.0, "noise": 0.0, "loc": [c.x, c.y, far * 0.4],
        }));
    }

    let ss = if o.samples >= 2 { 2 } else { 1 };
    let scene: Scene = serde_json::from_value(json!({
        "width": w, "height": h, "ss": ss, "quality": o.quality.clamp(20, 100),
        "world": {"hdr": hdr},
        "post": {"bloom": 0.0, "bounce": 0.0, "look": "agx", "fog_steps": 64},
        "materials": materials,
        "objects": objs,
    }))?;

    let lens = lens_mm(snap.camera.fov, w, h);
    let frame: Frame = serde_json::from_value(json!({
        "f": 0, "t": 0.0,
        "cam": {
            "pos": arr(conv(cam3)), "target": arr(conv(snap.camera.target.three())), "lens": lens,
            "clip": [snap.camera.near.max(0.005), snap.camera.far.max(1.0)],
        },
        "env": {"world": 1.0, "exposure": a.exposure.max(1e-3).log2(), "dawn": 0.0, "env_rot": 0.0},
    }))?;
    Ok((scene, frame))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Kind, Prim};

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn hex_color_becomes_linear() {
        assert_eq!(hex_linear("#000000"), [0.0; 3]);
        assert!(hex_linear("#ffffff").iter().all(|v| approx(*v, 1.0)));
        assert!(hex_linear("#fff").iter().all(|v| approx(*v, 1.0)));
        assert!(approx(hex_linear("#808080")[0], 0.2158605));
        assert_eq!(hex_linear("lixo"), [0.8; 3]);
        assert_eq!(hex_linear("#ééé"), [0.8; 3]); // pt-ok: non-ASCII
    }

    #[test]
    fn lens_round_trips_to_the_three_fov() {
        // 16:9, 60° vertical FOV → lens for a 36 mm sensor on the long side; reconstructing the FOV must give 60°
        for (w, h) in [(1280u32, 720u32), (720, 1280), (800, 800)] {
            let lens = lens_mm(60.0, w, h);
            let half = (18.0 / lens).atan();
            let aspect = w as f32 / h as f32;
            let fovy = if w >= h { 2.0 * (half.tan() / aspect).atan() } else { 2.0 * half };
            assert!(approx(fovy.to_degrees(), 60.0), "{w}x{h}: {}", fovy.to_degrees());
        }
    }

    #[test]
    fn three_rotation_turns_the_same_vector_in_lampiao() {
        let r = Vec3::new(0.3, 0.5, -0.2);
        let v = Vec3::new(0.4, -1.0, 2.0);
        let rt = Mat3::from_rotation_x(r.x) * Mat3::from_rotation_y(r.y) * Mat3::from_rotation_z(r.z);
        let expected = conv(rt * v);
        let e = rot_three_to_lampiao(r);
        // same math as `world::local`: Blender XYZ Euler = Rz·Ry·Rx
        let q = Quat::from_euler(EulerRot::ZYX, e[2], e[1], e[0]);
        let got = q * conv(v);
        assert!((got - expected).length() < 1e-4, "{got:?} vs {expected:?}");
    }

    #[test]
    fn light_looks_in_the_requested_direction() {
        let d = Vec3::new(0.3, -0.5, -0.8).normalize();
        let e = aim(d);
        let q = Quat::from_euler(EulerRot::ZYX, e[2], e[1], e[0]);
        assert!((q * -Vec3::Z - d).length() < 1e-4);
    }

    #[test]
    fn sky_has_zenith_horizon_and_ground() {
        let c = Sky::new(&Atmosphere { sun_elevation: -30.0, ..Default::default() });
        let (z, hz, ch) = (c.radiance(Vec3::Z), c.radiance(Vec3::X), c.radiance(-Vec3::Z));
        assert!((z - Vec3::from(hex_linear("#0b162a"))).length() < 0.02);
        assert!((hz - Vec3::from(hex_linear("#364d68"))).length() < 0.02);
        assert!((ch - Vec3::from(hex_linear("#0c131d"))).length() < 0.02);
        // a sun near the horizon brightens its direction
        let s = Sky::new(&Atmosphere { sun_elevation: 6.0, sun_azimuth: 0.0, ..Default::default() });
        assert!(s.radiance(conv(Vec3::new(0.0, 0.1, 1.0).normalize())).x > hz.x * 2.0);
    }

    #[test]
    fn snapshot_becomes_a_lampiao_scene() {
        let snap: Snapshot = serde_json::from_str(
            r##"{
              "camera": {"position": {"x": 1, "y": 2, "z": 3}, "target": {"x": 0, "y": 2, "z": 0}, "fov": 50},
              "objects": [
                {"id": "1", "name": "box", "kind": "box", "boundsMin": {"x": 0, "y": 0, "z": 0}, "boundsMax": {"x": 2, "y": 4, "z": 6}, "color": "#ff0000"},
                {"id": "2", "name": "ball", "kind": "sphere", "position": {"x": 1, "y": 1, "z": 1}, "scale": {"x": 2, "y": 2, "z": 2}},
                {"id": "3", "name": "hidden", "visible": false}
              ],
              "lights": [{"name": "lamp_post", "kind": "point", "position": {"x": 0, "y": 3, "z": 0}, "intensity": 10}]
            }"##,
        )
        .unwrap();
        let (sc, f) = convert(&snap, &Opts { width: 640, height: 360, samples: 1, quality: 90 }, "sky.hdr").unwrap();
        assert_eq!((sc.width, sc.height, sc.ss, sc.quality), (640, 360, 1, 90));
        let cam = f.cam.unwrap();
        assert_eq!(cam.pos, [1.0, -3.0, 2.0]); // Three (1,2,3) → (x, -z, y)
        assert_eq!(cam.target, [0.0, 0.0, 2.0]);
        let names: Vec<&str> = sc.objects.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names[..3], ["ground", "box", "ball"]);
        assert!(!names.contains(&"oculto"));
        assert!(names.contains(&"sun") && names.contains(&"lamp_post") && names.contains(&"flashlight") && names.contains(&"fog"));
        // box from bounds: center (1,2,3)→(1,-3,2), extent (2,4,6)→(2,6,4)
        let box_of = &sc.objects[1];
        assert_eq!(box_of.loc, [1.0, -3.0, 2.0]);
        match &box_of.kind {
            Kind::Mesh { mesh: Prim::Box { size }, .. } => assert_eq!(*size, [2.0, 6.0, 4.0]),
            k => panic!("expected a box, got {k:?}"),
        }
        match &sc.objects[2].kind {
            Kind::Mesh { mesh: Prim::Sphere { r, .. }, .. } => assert!(approx(*r, 1.0)),
            k => panic!("expected a sphere, got {k:?}"),
        }
        // sRGB red #ff0000 → linear (1,0,0) in the box material
        let Kind::Mesh { mat: Some(m), .. } = &box_of.kind else { panic!() };
        let base = sc.materials[m].base;
        assert!(approx(base[0], 1.0) && approx(base[1], 0.0) && approx(base[2], 0.0), "{base:?}");
    }

    #[test]
    fn no_flashlight_or_fog_creates_neither_object() {
        let snap: Snapshot = serde_json::from_str(r#"{"flashlight": {"enabled": false}, "atmosphere": {"fogDensity": 0}}"#).unwrap();
        let (sc, _) = convert(&snap, &Opts::default(), "sky.hdr").unwrap();
        let names: Vec<&str> = sc.objects.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names, ["ground", "sun"]);
    }

    #[test]
    fn sky_written_and_read_back() {
        let snap = Snapshot::default();
        let p = std::env::temp_dir().join(format!("lampiao-sky-test-{}.hdr", std::process::id()));
        write_sky(p.to_str().unwrap(), &snap).unwrap();
        let img = image::open(&p).unwrap().to_rgb32f();
        let _ = std::fs::remove_file(&p);
        assert_eq!(img.dimensions(), (512, 256));
        // top row = zenith
        let top = img.get_pixel(0, 0).0;
        let z = Sky::new(&snap.atmosphere).radiance(Vec3::Z);
        assert!((top[2] - z.z).abs() < 0.01 + z.z * 0.05, "{top:?} vs {z:?}");
    }
}
