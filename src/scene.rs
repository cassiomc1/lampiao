//! Input format (designed for agents): `scene.json` (static) + `frames.jsonl` (one frame per line, only what changes).
//! Units and axes same as Blender: meters, Z up, angles in radians (Euler XYZ), lens in mm (36 mm sensor).
use serde::Deserialize;
use std::collections::HashMap;

fn one() -> f32 { 1.0 }
fn ones3() -> [f32; 3] { [1.0, 1.0, 1.0] }
fn u_one3() -> [u32; 3] { [1, 1, 1] }
fn white() -> [f32; 3] { [0.8, 0.8, 0.8] }
fn d_rough() -> f32 { 0.5 }
fn d_ss() -> u32 { 2 }
fn d_quality() -> u8 { 93 }
fn d_format() -> String { "jpg".into() }
fn d_units() -> String { "m".into() }
fn d_fps() -> f32 { 24.0 }
fn d_bump() -> f32 { 0.6 }
fn d_spot() -> f32 { 0.785 }
fn d_blend() -> f32 { 0.15 }
fn d_size() -> f32 { 0.1 }
fn d_v() -> u32 { 12 }
fn d_segs() -> u32 { 24 }
fn d_noise() -> f32 { 0.08 }
fn d_len() -> f32 { 0.3 }
fn d_rad() -> f32 { 0.012 }
fn d_sss_radius() -> f32 { 0.01 }

#[derive(Deserialize, Clone, Debug)]
pub struct Scene {
    #[allow(dead_code)]
    #[serde(default)]
    pub version: u32,
    /// width the compositor px values were written for, when the render uses
    /// another one (`look` replaces `width` with the tile size); `None` = `width`. Not read from JSON.
    #[serde(skip)]
    pub comp_ref_width: Option<u32>,
    pub width: u32,
    pub height: u32,
    /// supersampling (1 or 2): renders at ss× and downsamples — antialiasing
    #[serde(default = "d_ss")]
    pub ss: u32,
    #[serde(default = "d_fps")]
    pub fps: f32,
    #[serde(default = "d_quality")]
    pub quality: u8,
    /// frame format: "jpg" (default), "png" (8 bits with alpha), "png16" (16-bit display),
    /// "exr" (scene-linear float, half precision, with the `post.aov` passes as layers) or "exr32" (32-bit float)
    #[serde(default = "d_format")]
    pub format: String,
    /// model unit: "m" (default), "cm", "mm", "in", "ft" (used in .3mf/.glb/.svg export)
    #[serde(default = "d_units")]
    pub units: String,
    #[serde(default)]
    pub world: World,
    #[serde(default)]
    pub materials: HashMap<String, Material>,
    pub objects: Vec<Object>,
    #[serde(default)]
    pub post: Post,
    /// animation curves (F-Curves): target + keys over time, evaluated before rendering (src/curves.rs)
    #[serde(default)]
    pub anim: Vec<crate::curves::CurveSpec>,
    /// named moments in video seconds (frame 1 = 0 s); `anim` keys take `"@name"` / `"@name+6"` as their frame
    #[serde(default)]
    pub markers: HashMap<String, f32>,
    /// marker files merged into `markers` (from `lampiao beats` or `lampiao lipsync --markers`), relative to the scene
    #[serde(default)]
    pub markers_from: Vec<String>,
    /// drivers: math expressions evaluated per frame (src/drivers.rs)
    #[serde(default)]
    pub drivers: Vec<crate::drivers::DriverSpec>,
    /// rigid body joints (fixed, revolute, spherical, prismatic)
    #[serde(default)]
    pub joints: Vec<JointSpec>,
    /// post-render compositor: node chain applied in float RGBA after each frame
    #[serde(default)]
    pub compositor: Vec<crate::compositor::CompNode>,
    /// audio tracks mixed into `audio.wav`
    #[serde(default)]
    pub audio: Vec<crate::video::AudioTrack>,
}

impl Scene {
    /// Scale factor to convert scene units to meters (e.g. "mm" -> 0.001).
    pub fn unit_scale(&self) -> f32 {
        match self.units.to_ascii_lowercase().as_str() {
            "mm" => 0.001,
            "cm" => 0.01,
            "in" | "inch" => 0.0254,
            "ft" | "foot" => 0.3048,
            _ => 1.0,
        }
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct Sky {
    /// sun elevation in radians (0 = horizon, π/2 = zenith; default 15°)
    #[serde(default = "d_sun_elev")]
    pub sun_elevation: f32,
    /// sun azimuth in radians around +Z (default 0)
    #[serde(default)]
    pub sun_rotation: f32,
    /// optional local solar hour in [0, 24); overrides `sun_elevation`/`sun_rotation` via solar ephemeris
    #[serde(default)]
    pub hour: Option<f32>,
    /// day of year [1, 365] when `hour` is set (default 225)
    #[serde(default = "d_sky_day")]
    pub day: f32,
    /// observer latitude in degrees [-90, 90] when `hour` is set (default 39)
    #[serde(default = "d_sky_lat")]
    pub latitude: f32,
    /// clockwise north yaw in degrees when `hour` is set (default 0)
    #[serde(default)]
    pub north: f32,
    /// angular diameter of the sun disc in radians (default 0.545°)
    #[serde(default = "d_sun_size")]
    pub sun_size: f32,
    /// sun disc multiplier (default 1)
    #[serde(default = "one")]
    pub sun_intensity: f32,
    /// draws the sun disc (default true)
    #[serde(default = "yes")]
    pub sun_disc: bool,
    /// observer altitude in meters (default 0)
    #[serde(default)]
    pub altitude: f32,
    /// air density / Rayleigh (default 1)
    #[serde(default = "one")]
    pub air: f32,
    /// dust density / Mie (default 1)
    #[serde(default = "one")]
    pub dust: f32,
    /// ozone density (default 1)
    #[serde(default = "one")]
    pub ozone: f32,
    /// optional procedural volumetric cloud deck + cirrus + moon + rainbow + lightning glow
    #[serde(default)]
    pub clouds: Option<crate::weather::SkyClouds>,
}
fn d_sun_elev() -> f32 { 0.2617994 } // 15°
fn d_sun_size() -> f32 { 0.0095120 } // 0.545°
fn d_sky_day() -> f32 { 225.0 }
fn d_sky_lat() -> f32 { 39.0 }

impl Default for Sky {
    fn default() -> Self {
        Self {
            sun_elevation: d_sun_elev(),
            sun_rotation: 0.0,
            hour: None,
            day: d_sky_day(),
            latitude: d_sky_lat(),
            north: 0.0,
            sun_size: d_sun_size(),
            sun_intensity: 1.0,
            sun_disc: true,
            altitude: 0.0,
            air: 1.0,
            dust: 1.0,
            ozone: 1.0,
            clouds: None,
        }
    }
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct World {
    /// equirectangular HDRI (.hdr); without it the sky is `sky` (Nishita physical) or `color`
    pub hdr: Option<String>,
    /// physical sky (Nishita: Rayleigh + Mie + ozone + sun disc, plus optional ephemeris & clouds)
    #[serde(default)]
    pub sky: Option<Sky>,
    #[serde(default)]
    pub color: Option<[f32; 3]>,
    /// "dawn" color mixed into the HDRI by the frame's `dawn` parameter
    #[serde(default)]
    pub dawn_color: Option<[f32; 3]>,
    /// background color seen only by the camera (Blender's Light Path "Is Camera Ray"); the HDRI still lights the scene
    #[serde(default)]
    pub cam_color: Option<[f32; 3]>,
    /// analytic exponential atmospheric haze / valley mist (O(1), complements `kind: "fog"` boxes)
    #[serde(default)]
    pub air: Option<crate::weather::AirSpec>,
    /// unified procedural weather and storm-front controller (sky, clouds, air, rain/snow, lightning, audio)
    #[serde(default)]
    pub weather: Option<crate::weather::WeatherSpec>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Post {
    #[serde(default = "d_bloom")]
    pub bloom: f32,
    #[serde(default = "d_bloom_th")]
    pub bloom_threshold: f32,
    /// "agx_punchy" | "agx" | "filmic_simple"
    #[serde(default = "d_look")]
    pub look: String,
    /// approximate indirect light (replaces Cycles' bounces): fraction of the mean direct light scattered as ambient
    #[serde(default = "d_bounce")]
    pub bounce: f32,
    /// one-bounce screen-space global illumination (SSGI, like Cycles' "bounce"): strength 0..1 (0 = off)
    #[serde(default)]
    pub gi: f32,
    /// raster GI mode: "ssgi" (default) or "sdf" (approximate multi-bounce SDF/SHaRC)
    #[serde(default = "d_gi_mode")]
    pub gi_mode: String,
    /// path: fast edge-preserving reconstruction for few samples (1–8 spp)
    #[serde(default)]
    pub reconstruct: bool,
    /// path: edge-guided 2x spatial upscaling
    #[serde(default)]
    pub upscale: bool,
    /// transparent film (Cycles: Film > Transparent): the PNG background comes out with alpha 0
    #[serde(default)]
    pub transparent: bool,
    #[serde(default = "d_fog_steps")]
    pub fog_steps: u32,
    #[serde(default = "d_shadow_res")]
    pub shadow_res: u32,
    /// shadow layers per frame (point light uses 6, spot/area/sun 1) — fewer = faster
    #[serde(default = "d_shadow_layers")]
    pub shadow_layers: u32,
    /// mimics Cycles: a surface exactly on the face of a fog box gets no direct light (a Cycles artifact)
    #[serde(default)]
    pub fog_border_dark: bool,
    /// sky occlusion: number of directional shadow maps from the sky (0 = off; interiors stop getting sky light)
    #[serde(default = "d_sky_probes")]
    pub sky_probes: u32,
    /// motion blur: fraction of the frame with the shutter open (0 = off; Blender default 0.5) and number of sub-frames
    #[serde(default)]
    pub motion_blur: f32,
    #[serde(default = "d_mb_samples")]
    pub mb_samples: u32,
    /// ink outline (depth silhouettes): relative threshold (0 = off, ~0.08), width in px, color
    #[serde(default)]
    pub outline: f32,
    #[serde(default = "d_outline_px")]
    pub outline_px: f32,
    /// organic 2D line-boil jitter amplitude on `post.outline` in pixels (0 = disabled)
    #[serde(default)]
    pub outline_boil: f32,
    /// line-boil cadence in frames (default 2 = "on twos" hand-drawn jitter)
    #[serde(default = "d_outline_boil_hold")]
    pub outline_boil_hold: u32,
    /// physics gravity in multiples of 9.81 m/s² (0.5 = half, 0.165 = Moon)
    #[serde(default = "d_one")]
    pub gravity: f32,
    #[serde(default)]
    pub outline_color: [f32; 3],
    /// engine: "raster" (default, fast) or "path" (path tracing, like Cycles)
    #[serde(default = "d_engine")]
    pub engine: String,
    /// path: samples per pixel, max bounces and indirect brightness clamp (0 = no clamp)
    #[serde(default = "d_samples")]
    pub samples: u32,
    #[serde(default = "d_max_bounces")]
    pub max_bounces: u32,
    #[serde(default = "d_clamp")]
    pub clamp: f32,
    /// path: denoiser (à-trous guided by normal/albedo/depth)
    #[serde(default = "d_true")]
    pub denoise: bool,
    /// passes written next to each frame (`<frame>.<pass>.png` or EXR channels): depth, normal, albedo, object, material, emission, environment, ao, shadow, mist, vector, cryptomatte_object, cryptomatte_material
    #[serde(default)]
    pub aov: Vec<String>,
    /// range of the `mist` pass: [start, depth] in meters (default [5, 25])
    #[serde(default = "d_mist")]
    pub mist: [f32; 2],
    /// path: refractive caustics, denoiser passes (default 3), adaptive threshold and time limit in s
    #[serde(default)]
    pub caustics: bool,
    #[serde(default = "d_dn_passes")]
    pub denoise_passes: u32,
    #[serde(default)]
    pub noise_threshold: f32,
    #[serde(default)]
    pub time_limit: f32,
}
fn d_dn_passes() -> u32 { 5 }
fn d_engine() -> String { "raster".into() }
fn d_samples() -> u32 { 64 }
fn d_max_bounces() -> u32 { 8 }
fn d_clamp() -> f32 { 10.0 }
fn d_mb_samples() -> u32 { 6 }
fn d_outline_px() -> f32 { 1.5 }
fn d_outline_boil_hold() -> u32 { 2 }
fn d_sky_probes() -> u32 { 8 }
fn d_shadow_layers() -> u32 { 32 }
fn d_bloom() -> f32 { 0.06 }
fn d_bloom_th() -> f32 { 1.0 }
fn d_look() -> String { "agx_punchy".into() }
fn d_bounce() -> f32 { 0.02 }
fn d_fog_steps() -> u32 { 48 }
fn d_shadow_res() -> u32 { 1024 }
fn d_mist() -> [f32; 2] { [5.0, 25.0] }
fn d_gi_mode() -> String { "ssgi".into() }
impl Default for Post {
    fn default() -> Self {
        Post { bloom: d_bloom(), bloom_threshold: d_bloom_th(), look: d_look(), bounce: d_bounce(), gi: 0.0, gi_mode: d_gi_mode(), reconstruct: false, upscale: false, transparent: false, fog_steps: d_fog_steps(), shadow_res: d_shadow_res(), shadow_layers: d_shadow_layers(), fog_border_dark: false, sky_probes: d_sky_probes(), motion_blur: 0.0, mb_samples: d_mb_samples(), outline: 0.0, outline_px: d_outline_px(), outline_boil: 0.0, outline_boil_hold: d_outline_boil_hold(), gravity: 1.0, outline_color: [0.0; 3], engine: d_engine(), samples: d_samples(), max_bounces: d_max_bounces(), clamp: d_clamp(), denoise: true, aov: Vec::new(), mist: d_mist(), caustics: false, denoise_passes: d_dn_passes(), noise_threshold: 0.0, time_limit: 0.0 }
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct Material {
    #[serde(default = "white")]
    pub base: [f32; 3],
    #[serde(default = "d_rough")]
    pub rough: f32,
    #[serde(default)]
    pub metal: f32,
    #[serde(default)]
    pub emit: [f32; 3],
    #[serde(default)]
    pub emit_k: f32,
    #[serde(default = "one")]
    pub alpha: f32,
    #[serde(default)]
    pub transm: f32,
    /// color texture (sRGB) and bump texture (height, linear)
    pub albedo_tex: Option<String>,
    pub bump_tex: Option<String>,
    /// texture that becomes emission (e.g. a phone screen)
    pub emit_tex: Option<String>,
    #[serde(default = "one")]
    pub tex_scale: f32,
    /// box (triplanar) projection in object coordinates, instead of UV
    #[serde(default, rename = "box")]
    pub box_map: bool,
    #[serde(default = "ones3")]
    pub tint: [f32; 3],
    #[serde(default = "d_bump")]
    pub bump: f32,
    /// wet floor (noisy puddles): 0..1
    #[serde(default)]
    pub wet: f32,
    /// dielectric wet water film + procedural capillary microdroplets (`rain-skin`): 0..1
    #[serde(default)]
    pub rain_skin: f32,
    /// metric UV scale for `rain_skin` microdroplets (default 1.0 = 1 m per UV unit)
    #[serde(default = "one")]
    pub rain_skin_scale: f32,
    /// how strongly `world.weather` moisture drives `rain_skin` on this material: 0..1
    #[serde(default)]
    pub weather_wet: f32,
    /// procedural plaster (stains) with this color
    pub plaster: Option<[f32; 3]>,
    #[serde(default)]
    pub alpha_test: bool,
    /// nearest-neighbor sampling (pixel art / blocky style without blur)
    #[serde(default)]
    pub nearest: bool,
    /// cel/toon: number of light bands (0 = normal shading)
    #[serde(default)]
    pub toon: u32,
    /// emission only (like a material with only Emission in Blender): no lighting, no reflection
    #[serde(default)]
    pub unlit: bool,
    /// subsurface (Cycles: Subsurface Weight): light that enters skin/wax and exits blurred — 0..1
    #[serde(default)]
    pub sss: f32,
    /// subsurface diffusion radius in meters (Cycles: Subsurface Radius × Scale; skin ~0.01, wax ~0.02)
    #[serde(default = "d_sss_radius")]
    pub sss_radius: f32,
    /// material node graph (noise, Voronoi, ramp, mix, math…): name → {"type": …, inputs}
    pub nodes: Option<std::collections::BTreeMap<String, serde_json::Value>>,
    /// graph outputs: base, alpha, rough, metal, emit, height, transm → "node.output" or a value
    pub out: Option<std::collections::BTreeMap<String, serde_json::Value>>,
    /// graph bump (height output): meters of displacement per unit of height
    #[serde(default = "d_bump_dist")]
    pub bump_dist: f32,
    /// Principled BSDF: index of refraction (default 1.45), coat (coat + coat_rough), sheen (sheen + sheen_tint),
    /// specular tint (spec_tint), anisotropy (0..1) and thin-film interference (thin_film in nm, 0 = off)
    #[serde(default = "d_ior")]
    pub ior: f32,
    #[serde(default)]
    pub coat: f32,
    #[serde(default = "d_coat_rough")]
    pub coat_rough: f32,
    #[serde(default)]
    pub sheen: f32,
    #[serde(default = "ones3")]
    pub sheen_tint: [f32; 3],
    #[serde(default = "ones3")]
    pub spec_tint: [f32; 3],
    #[serde(default)]
    pub aniso: f32,
    #[serde(default)]
    pub thin_film: f32,
    /// Cauchy spectral dispersion for glass/transmission (`KHR_materials_dispersion`, 0 = disabled)
    #[serde(default)]
    pub dispersion: f32,
    /// diffuse roughness (energy-conserving Oren-Nayar, like the Diffuse Roughness of Cycles/EEVEE
    /// 5.4 and OpenPBR), 0..1; 0 = Lambert, bit for bit the previous result
    #[serde(default)]
    pub diffuse_rough: f32,
    /// calibrated PBR preset (e.g. "brushed_steel", "oak_wood", "glass_clear") — `lampiao presets` lists them all
    #[serde(default)]
    pub preset: Option<String>,
    /// compact inline shader expression (e.g. "g=noise(pos*6); rough=0.1+g*0.5") compiled to `nodes` + `out`
    #[serde(default)]
    pub shader: Option<String>,
}
fn d_bump_dist() -> f32 { 0.01 }
fn d_ior() -> f32 { 1.45 }
fn d_coat_rough() -> f32 { 0.03 }

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Kind {
    Empty,
    Mesh {
        mesh: Prim,
        mat: Option<String>,
        /// modifier stack (mirror, array, solidify, weld, triangulate, smooth_by_angle), in order
        #[serde(default)]
        modifiers: Vec<crate::modifiers::Modifier>,
    },
    Light {
        #[serde(rename = "type")]
        ltype: String,
        energy: f32,
        #[serde(default = "ones3")]
        color: [f32; 3],
        #[serde(default = "d_size")]
        size: f32,
        /// second side of the AREA light ("rect"/"ellipse"); default = size
        #[serde(default)]
        size_y: Option<f32>,
        /// AREA light shape: "square" (default), "rect", "disk", "ellipse"
        #[serde(default)]
        shape: Option<String>,
        /// AREA light beam spread in radians (default π = 180°)
        #[serde(default)]
        spread: Option<f32>,
        /// AREA light directly visible to the camera and reflections in `path` (default false)
        #[serde(default)]
        visible: bool,
        #[serde(default = "d_spot")]
        spot: f32,
        #[serde(default = "d_blend")]
        blend: f32,
        #[serde(default = "yes")]
        shadow: bool,
        /// light linking group
        #[serde(default)]
        group: Option<String>,
    },
    Fog {
        size: [f32; 3],
        dens: [f32; 2],
        #[serde(default = "white")]
        col: [f32; 3],
        #[serde(default)]
        aniso: f32,
        #[serde(default = "d_noise")]
        noise: f32,
        #[serde(default)]
        emit: [f32; 3],
    },
    Glb {
        path: String,
        /// a flame painted on the texture becomes emission (brightness mask × height) — e.g. a lit candle or match
        #[serde(default)]
        flame: Option<[f32; 4]>,
        #[serde(default)]
        emit_k: f32,
        /// GLB animation (name or index): plays at frame time × anim_speed + anim_offset, looped
        #[serde(default)]
        anim: Option<String>,
        #[serde(default = "d_one")]
        anim_speed: f32,
        #[serde(default)]
        anim_offset: f32,
        #[serde(default = "d_true")]
        anim_loop: bool,
        /// NLA strips (several actions with blend in/out, influence, repeat and additive mode)
        #[serde(default)]
        nla: Vec<crate::anim::NlaStrip>,
        /// IK chains (analytic 2-bone or FABRIK) by effector bone name
        #[serde(default)]
        ik: Vec<crate::anim::IkSpec>,
        /// retarget: transfers an animation from another GLB to this skeleton
        #[serde(default)]
        retarget: Option<crate::anim::RetargetSpec>,
        /// skinning mode: "lbs" (default) or "cor" (Center-of-Rotation, avoids candy-wrapper collapse)
        #[serde(default = "d_skinning")]
        skinning: String,
        /// physics on the skeleton: one capsule body per bone, spherical joints, pose following
        #[serde(default)]
        ragdoll: Option<Ragdoll>,
    },
    Text {
        body: String,
        #[serde(default = "d_tsize")]
        size: f32,
        font: Option<String>,
        #[serde(default = "center")]
        align_x: String,
        #[serde(default = "baseline")]
        align_y: String,
        mat: Option<String>,
    },
    Grass {
        size: [f32; 2],
        count: u32,
        #[serde(default = "d_len")]
        length: f32,
        #[serde(default = "d_rad")]
        radius: f32,
        mat: Option<String>,
        #[serde(default)]
        seed: u32,
    },
    Rain {
        /// [x, y, z0, height, speed] per drop, in object coordinates
        drops: Vec<[f32; 5]>,
        #[serde(default = "d_rain_r")]
        radius: f32,
        #[serde(default = "d_rain_len")]
        len: f32,
        mat: Option<String>,
    },
    /// procedural camera-anchored rain/snow with wind advection, Atlas fall speeds, and BVH roof/ground impacts
    Precipitation(crate::weather::PrecipSpec),
    /// procedural 4-level branching lightning bolt with leader/return-stroke envelope and optional flash light
    Lightning {
        /// cloud origin point in world coordinates (default: `[loc.x, loc.y, loc.z + height]`)
        #[serde(default)]
        from: Option<[f32; 3]>,
        /// ground contact point in world coordinates (default: object `loc`)
        #[serde(default)]
        to: Option<[f32; 3]>,
        /// channel height in metres when `from` is omitted (default 60 m)
        #[serde(default = "d_lightning_h")]
        height: f32,
        #[serde(default = "d_seed_one_u32")]
        seed: u32,
        #[serde(default)]
        strike_id: u32,
        /// trunk radius in metres (default 0.08 m)
        #[serde(default = "d_lightning_r")]
        radius: f32,
        /// optional strike contact time in seconds (enables leader/return-stroke/afterglow animation; None = always full)
        #[serde(default)]
        time_start: Option<f32>,
        /// discharge strength multiplier (default 1.0)
        #[serde(default = "one")]
        strength: f32,
        /// core emission color (default blue-white `[0.72, 0.84, 1.0]`)
        #[serde(default = "d_lightning_col")]
        color: [f32; 3],
        /// peak emissive brightness (default 45.0)
        #[serde(default = "d_lightning_emit")]
        emit: f32,
        /// optional dynamic point light intensity at channel midpoint (0 = disabled, default 0)
        #[serde(default)]
        light_energy: f32,
        /// max branching segments (default 600)
        #[serde(default = "d_lightning_segs")]
        max_segments: u32,
        #[serde(default)]
        mat: Option<String>,
    },
    /// instance of another object, like Blender's Alt+D / instanced collection: the mesh is shared and the copies
    /// are matrices on the GPU (forests, crowds, grids)
    Instance {
        /// source object: index of an earlier object in the list (no skeletal animation)
        of: usize,
        /// grid of copies [nx, ny, nz], centered on this object's origin
        #[serde(default = "u_one3")]
        grid: [u32; 3],
        /// distance between copies (m)
        #[serde(default = "ones3")]
        spacing: [f32; 3],
        /// random offset of each copy (m), like Blender's Randomize
        #[serde(default)]
        jitter: f32,
        /// random rotation of each copy around Z (rad)
        #[serde(default)]
        spin: f32,
        #[serde(default)]
        seed: u32,
    },
    /// 3D curve (cubic Bézier / polyline): target of `follow_path` / `clamp_to`, or renderable stroke when
    /// `radius`, `mat`, `widths`, or `trim` is set
    Curve {
        points: Vec<crate::pathcurve::CurvePtIn>,
        #[serde(default)]
        cyclic: bool,
        #[serde(default = "d_curve_res")]
        resolution: u32,
        /// normalized arc-length trim `[start, end]` in `[0, 1]` (default `[0.0, 1.0]`)
        #[serde(default = "d_trim")]
        trim: [f32; 2],
        /// smooth variable width points `[t_0_to_1, radius_scale]` interpolated along curve arc length
        #[serde(default)]
        widths: Vec<[f32; 2]>,
        /// tube radius in meters for direct GPU stroke rendering (default None = path-only unless mat/trim/widths is set)
        #[serde(default)]
        radius: Option<f32>,
        /// cross-section sides when rendered as a tube (default 12)
        #[serde(default = "d_curve_sides")]
        sides: u32,
        /// sweep steps along the curve (default auto from points * resolution)
        #[serde(default)]
        steps: Option<u32>,
        /// cap open ends when rendered as a tube (default true)
        #[serde(default = "d_true")]
        caps: bool,
        /// optional miter scale limit at bends
        #[serde(default)]
        miter_scale: Option<f32>,
        /// material name when rendered as a tube
        #[serde(default)]
        mat: Option<String>,
    },
    /// deterministic particle system
    Particles(crate::particles::ParticleSpec),
    /// multi-segment hair / fur strands
    Hair {
        #[serde(default)]
        guides: Vec<Vec<[f32;4]>>,
        #[serde(default = "d_one")]
        flatness: f32,
        #[serde(default)]
        twist: f32,
        #[serde(default)]
        guide_normal: [f32;3],
        #[serde(default)]
        size: [f32; 2],
        #[serde(default)]
        count: u32,
        #[serde(default = "d_len")]
        length: f32,
        #[serde(default = "d_rad")]
        radius: f32,
        #[serde(default = "d_hair_segs")]
        segments: u32,
        #[serde(default)]
        curl: f32,
        #[serde(default)]
        droop: f32,
        mat: Option<String>,
        #[serde(default)]
        seed: u32,
    },
    /// 3D Gaussian Splatting (3DGS .ply or inline splats; "gaussian" style or painterly "brush")
    Splat {
        #[serde(default)]
        path: Option<String>,
        #[serde(default)]
        splats: Vec<crate::splat::SplatItem>,
        #[serde(default = "d_splat_style")]
        style: String,
        #[serde(default = "d_one")]
        scale_mult: f32,
        #[serde(default = "d_max_splats")]
        max_splats: usize,
        mat: Option<String>,
    },
}
fn d_skinning() -> String { "lbs".into() }
fn d_splat_style() -> String { "gaussian".into() }
fn d_max_splats() -> usize { 10_000 }
fn d_hair_segs() -> u32 { 5 }
fn yes() -> bool { true }
fn d_curve_res() -> u32 { 24 }
fn d_curve_sides() -> u32 { 12 }
fn d_trim() -> [f32; 2] { [0.0, 1.0] }
fn d_tsize() -> f32 { 0.2 }
fn center() -> String { "CENTER".into() }
fn baseline() -> String { "BOTTOM_BASELINE".into() }
fn d_rain_r() -> f32 { 0.003 }
fn d_rain_len() -> f32 { 0.11 }
fn d_lightning_h() -> f32 { 60.0 }
fn d_lightning_r() -> f32 { 0.08 }
fn d_lightning_col() -> [f32; 3] { [0.72, 0.84, 1.0] }
fn d_lightning_emit() -> f32 { 45.0 }
fn d_lightning_segs() -> u32 { 600 }
fn d_seed_one_u32() -> u32 { 1 }

#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "prim", rename_all = "lowercase")]
pub enum Prim {
    Box { size: [f32; 3] },
    Plane { size: [f32; 2] },
    Cyl {
        r: f32,
        #[serde(default)]
        r2: Option<f32>,
        h: f32,
        #[serde(default = "d_v")]
        v: u32,
    },
    Sphere {
        r: f32,
        #[serde(default = "d_segs")]
        segs: u32,
    },
    /// sphere with square topology (cube projected onto the sphere; Blender 5.3's Quad-Sphere primitive):
    /// all quads, no pole fans, a base for subdivision modeling
    QuadSphere {
        r: f32,
        #[serde(default = "d_segs")]
        segs: u32,
    },
    /// quad patch spanned by 4 boundary curves going around a loop (Coons patch; see `patch.rs`); add a
    /// `shrinkwrap` modifier to land it on a reference surface (patch retopology)
    Patch {
        curves: Vec<Vec<[f32; 3]>>,
        #[serde(default = "d_patch_n")]
        u: u32,
        #[serde(default = "d_patch_n")]
        v: u32,
    },
    /// procedural SDF rock with a fracture network (joint-set fracture, inspired by loverocks)
    Rock {
        #[serde(default = "d_rock_r")]
        radius: f32,
        #[serde(default)]
        seed: u32,
        #[serde(default = "d_rock_detail")]
        detail: u32,
        #[serde(default = "d_rock_frac")]
        fractures: u32,
    },
    /// organic smooth-blended chain of tapered capsules extracted via Surface Nets SDF
    Limb {
        /// control points `[x, y, z, radius]`
        points: Vec<[f32; 4]>,
        /// smooth-min fillet radius (m, default 0.08)
        #[serde(default = "d_sdf_k")]
        k: f32,
        /// voxel grid resolution along the longest axis (default 48)
        #[serde(default = "d_sdf_res")]
        res: u32,
        #[serde(default = "d_true")]
        smooth: bool,
    },
    /// organic smooth-CSG blend of SDF shapes (`limb`, `sphere`, `box`, `cyl`, `capsule`)
    #[serde(rename = "sdf_blend")]
    SdfBlend {
        items: Vec<SdfItem>,
        /// default polynomial smooth-min fillet radius (m, default 0.08)
        #[serde(default = "d_sdf_k")]
        k: f32,
        /// voxel grid resolution along the longest axis (default 48)
        #[serde(default = "d_sdf_res")]
        res: u32,
        /// optional triangle budget (decimates with QEM if exceeded)
        #[serde(default)]
        max_tris: Option<usize>,
        #[serde(default = "d_true")]
        smooth: bool,
    },
    /// raw mesh (Blender bridge): u32 nv, u32 ni, nv×(pos3, nrm3, uv2) f32, ni×u32 — little-endian
    Raw { path: String },
    /// OBJ (+MTL): Y up in the file, like Blender's importer
    Obj {
        path: String,
        #[serde(default = "d_up_y")]
        up: crate::import::Up,
    },
    Ply {
        path: String,
        #[serde(default)]
        up: crate::import::Up,
    },
    Stl {
        path: String,
        #[serde(default)]
        up: crate::import::Up,
    },
    /// USD text layer (.usda) or package (.usdz), composed (sublayers, references, variants); see `usd.rs`
    Usda {
        path: String,
        #[serde(default = "d_up_y")]
        up: crate::import::Up,
    },
    /// FBX ASCII (.fbx)
    Fbx {
        path: String,
        #[serde(default = "d_up_y")]
        up: crate::import::Up,
    },
    /// glTF/GLB (or USD) as an editable mesh: every mesh of the file merged, Z up, its materials kept (the object's
    /// `mat` overrides them); modifiers apply. `kind: "glb"` keeps skins and animations instead.
    Glb { path: String },
    /// GeoFunc program (`.py`, `geofunc.rs`): built by the geofunc runtime into a cached GLB when the scene is read,
    /// with `params` overriding its module-level constants. Reaches the world only as `Glb`.
    Geofunc {
        path: String,
        #[serde(default)]
        params: serde_json::Map<String, serde_json::Value>,
    },
    /// In-memory generated polygon mesh (e.g. Voronoi fracture shards); never deserialized directly from JSON.
    /// `inner_mat`, when set, is the material of the faces in material slot 1 (fracture cut faces).
    #[serde(skip)]
    Inline { mesh: Box<crate::mesh::Mesh>, inner_mat: Option<String> },
}

fn d_patch_n() -> u32 { 16 }
fn d_up_y() -> crate::import::Up { crate::import::Up::Y }
fn d_rock_r() -> f32 { 0.6 }
fn d_rock_detail() -> u32 { 2 }
fn d_rock_frac() -> u32 { 3 }
fn d_sdf_k() -> f32 { 0.08 }
fn d_sdf_res() -> u32 { 48 }
fn d_sdf_sphere() -> String { "sphere".into() }
fn d_sdf_union() -> String { "union".into() }

/// One SDF primitive inside `Prim::SdfBlend`.
#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct SdfItem {
    /// "limb" | "sphere" | "box" | "cyl" | "capsule"
    #[serde(alias = "type", alias = "shape", default = "d_sdf_sphere")]
    pub prim: String,
    /// "union" | "cut" | "sub" | "difference" | "intersect"
    #[serde(default = "d_sdf_union")]
    pub op: String,
    /// optional per-item smooth blend radius (overrides parent `k` when set)
    #[serde(default)]
    pub k: Option<f32>,
    /// optional mirror axis or axes: "x" | "y" | "z" (e.g. "x", "xy")
    #[serde(default)]
    pub mirror: Option<String>,
    #[serde(default)]
    pub loc: [f32; 3],
    #[serde(default)]
    pub rot: [f32; 3],
    #[serde(default = "ones3")]
    pub scale: [f32; 3],
    /// control points `[x, y, z, radius]` for `limb`
    #[serde(default)]
    pub points: Vec<[f32; 4]>,
    /// radius for `sphere`, `cyl`, `capsule`
    #[serde(default)]
    pub r: Option<f32>,
    /// optional top radius for tapered `cyl` or `capsule`
    #[serde(default)]
    pub r2: Option<f32>,
    /// height along local Z for `cyl` or `capsule`
    #[serde(default)]
    pub h: Option<f32>,
    /// full size `[sx, sy, sz]` for `box`
    #[serde(default)]
    pub size: Option<[f32; 3]>,
    /// optional start/end points for `capsule`
    #[serde(default)]
    pub a: Option<[f32; 3]>,
    #[serde(default)]
    pub b: Option<[f32; 3]>,
}

impl Prim {
    /// Imported file (path, format, up axis).
    pub fn file(&self) -> Option<(&str, crate::import::Fmt, crate::import::Up)> {
        use crate::import::Fmt;
        match self {
            Prim::Obj { path, up } => Some((path, Fmt::Obj, *up)),
            Prim::Ply { path, up } => Some((path, Fmt::Ply, *up)),
            Prim::Stl { path, up } => Some((path, Fmt::Stl, *up)),
            Prim::Usda { path, up } => Some((path, Fmt::Usda, *up)),
            Prim::Fbx { path, up } => Some((path, Fmt::Fbx, *up)),
            Prim::Glb { path } => Some((path, Fmt::Glb, crate::import::Up::Z)),
            _ => None,
        }
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct Object {
    pub name: String,
    #[serde(default)]
    pub parent: Option<usize>,
    #[serde(default)]
    pub loc: [f32; 3],
    #[serde(default)]
    pub rot: [f32; 3],
    #[serde(default = "ones3")]
    pub scale: [f32; 3],
    #[serde(default)]
    pub hide: bool,
    /// rigid body (precomputed physics); only objects without a parent
    #[serde(default)]
    pub rigid: Option<Body>,
    #[serde(default)]
    pub fabric: Option<crate::fabric::Fabric>,
    /// ray visibility (Cycles: Object > Visibility), both ways: camera/shadow and what the object receives
    #[serde(default)]
    pub vis: Vis,
    /// light linking group
    #[serde(default)]
    pub light_group: Option<String>,
    /// constraints evaluated after parenting in topological order
    #[serde(default)]
    pub constraints: Vec<crate::constraints::Constraint>,
    /// relational placement (e.g. {"on": "floor", "align": {"x": "center"}})
    #[serde(default)]
    pub place: Option<crate::place::PlaceSpec>,
    /// free metadata carried through untouched (BIM: `ifc_class`, `guid`, `storey`, `psets`, ...): shown by
    /// `inspect`, written to `aov_ids.json`, matched by `check --rules`, grouped by `qto` and kept by the IFC export
    #[serde(default)]
    pub props: Option<serde_json::Value>,
    /// squash and stretch from the object's own motion (`anim` curves and frames.jsonl, not physics)
    #[serde(default)]
    pub squash: Option<crate::curves::SquashSpec>,
    /// text only: one object per letter (children of this one), with an optional staggered entrance
    #[serde(default)]
    pub split: Option<crate::textfx::SplitSpec>,
    /// Voronoi fracture into watertight rigid shards + optional breakable fixed joints
    #[serde(default)]
    pub fracture: Option<crate::fracture::FractureSpec>,
    /// named object variations (switchable via `variation`, `frames.jsonl` `Delta.variation`, or `anim`)
    #[serde(default)]
    pub variations: std::collections::BTreeMap<String, VariationSpec>,
    /// initial active variation name from `variations`
    #[serde(default)]
    pub variation: Option<String>,
    #[serde(flatten)]
    pub kind: Kind,
}

/// Named variant overrides for an object (`Object.variations`): switches transform, material, visibility,
/// text body, emission, morph weights, or bone poses as one named state.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(deny_unknown_fields)]
pub struct VariationSpec {
    #[serde(default)]
    pub loc: Option<[f32; 3]>,
    #[serde(default)]
    pub rot: Option<[f32; 3]>,
    #[serde(default)]
    pub scale: Option<[f32; 3]>,
    #[serde(default)]
    pub mat: Option<String>,
    #[serde(default)]
    pub hide: Option<bool>,
    #[serde(default)]
    pub body: Option<String>,
    #[serde(default)]
    pub emit_k: Option<f32>,
    #[serde(default)]
    pub morph: Option<std::collections::HashMap<String, f32>>,
    #[serde(default)]
    pub bones: Option<std::collections::HashMap<String, BonePose>>,
}

/// Ray visibility (Cycles: Object Properties > Visibility).
/// `cam` off = the object does not show in the camera (but still casts shadows); `shadow` off = casts no shadow;
/// `diffuse`/`glossy` off = the object receives no diffuse/specular light (only sky and emission, as in Cycles).
#[derive(Deserialize, Clone, Debug)]
pub struct Vis {
    #[serde(default = "d_true")]
    pub cam: bool,
    #[serde(default = "d_true")]
    pub shadow: bool,
    #[serde(default = "d_true")]
    pub diffuse: bool,
    #[serde(default = "d_true")]
    pub glossy: bool,
    /// holdout (cuts the object out as alpha 0 in the render)
    #[serde(default)]
    pub holdout: bool,
    /// shadow catcher
    #[serde(default)]
    pub shadow_catcher: bool,
}
impl Default for Vis {
    fn default() -> Self {
        Vis { cam: true, shadow: true, diffuse: true, glossy: true, holdout: false, shadow_catcher: false }
    }
}
impl Vis {
    /// bits sent to the GPU in the instance's `prm.w`: 1 = no diffuse, 2 = no glossy
    pub fn bits(&self) -> f32 {
        (if self.diffuse { 0.0 } else { 1.0 }) + (if self.glossy { 0.0 } else { 2.0 })
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct Body {
    /// "active" (falls/bounces), "passive" (fixed: floor, table) or "kinematic" (animated, pushes active bodies)
    #[serde(rename = "type", default = "d_active")]
    pub kind: String,
    /// shape: box (full size) or sphere; without it the mesh primitive is used
    #[serde(default)]
    pub size: Option<[f32; 3]>,
    #[serde(default)]
    pub radius: Option<f32>,
    /// shape center in object space (e.g. [0,0,h/2] for models resting on their base)
    #[serde(default)]
    pub center: Option<[f32; 3]>,
    #[serde(default = "d_bounce_b")]
    pub bounce: f32,
    #[serde(default = "d_friction")]
    pub friction: f32,
    #[serde(default = "d_one_b")]
    pub mass: f32,
    #[serde(default)]
    pub vel: [f32; 3],
    #[serde(default)]
    pub spin: [f32; 3],
    /// advanced collider shape: "convex_hulls" (CoACD-style convex decomposition) or default
    #[serde(default)]
    pub shape: Option<String>,
    #[serde(default = "d_max_hulls")]
    pub max_hulls: usize,
    /// powered ragdoll: an active body pulled towards its animated pose (`frames.jsonl`/`anim` loc/rot)
    #[serde(default)]
    pub follow: Option<Follow>,
}
fn d_max_hulls() -> usize { 8 }

/// A value that is constant or keyed over time: `0.5`, `[x, y, z]`, or `[[t, v], ...]` / `[[t, x, y, z], ...]`
/// (seconds, linear between keys, held outside them).
#[derive(Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum Keyed {
    Num(f32),
    Vec([f32; 3]),
    Keys(Vec<Vec<f32>>),
}

impl Keyed {
    /// Value at time `t` (a scalar fills x, y and z).
    pub fn at(&self, t: f32) -> [f32; 3] {
        let row = |k: &[f32]| -> [f32; 3] {
            match k.len() {
                0 | 1 => [0.0; 3],
                2 => [k[1]; 3],
                _ => [k[1], *k.get(2).unwrap_or(&0.0), *k.get(3).unwrap_or(&0.0)],
            }
        };
        match self {
            Keyed::Num(v) => [*v; 3],
            Keyed::Vec(v) => *v,
            Keyed::Keys(k) if k.is_empty() => [0.0; 3],
            Keyed::Keys(k) => {
                if t <= k[0][0] {
                    return row(&k[0]);
                }
                let last = &k[k.len() - 1];
                if t >= last[0] {
                    return row(last);
                }
                let i = k.partition_point(|r| r[0] <= t).saturating_sub(1);
                let (a, b) = (row(&k[i]), row(&k[i + 1]));
                let span = k[i + 1][0] - k[i][0];
                let u = if span > 0.0 { (t - k[i][0]) / span } else { 0.0 };
                std::array::from_fn(|j| a[j] + (b[j] - a[j]) * u)
            }
        }
    }
}

/// Pose matching for an active body: `strength` 1 follows the animation (still colliding), 0 is a limp ragdoll.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Follow {
    #[serde(default = "d_keyed_one")]
    pub strength: Keyed,
    /// seconds to halve the pose error at full strength (smaller = stiffer)
    #[serde(default = "d_follow_halflife")]
    pub halflife: f32,
}
fn d_keyed_one() -> Keyed { Keyed::Num(1.0) }
fn d_follow_halflife() -> f32 { 0.05 }

/// Ragdoll on a GLB skeleton: each bone in `bones` (default: every skinned joint) becomes a capsule from its head
/// to its children's heads, linked to its nearest simulated ancestor by a spherical joint (`limit`: ± angle about
/// each axis, rad). Bodies collide with `passive` rigid bodies and the `ground` plane (z, m), not with each other
/// unless `self_collide`. `follow` pulls every bone towards the animated pose (as on objects); without it the
/// skeleton is limp from the first frame.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Ragdoll {
    #[serde(default)]
    pub bones: Vec<String>,
    #[serde(default = "d_rag_radius")]
    pub radius: f32,
    /// kg per bone
    #[serde(default = "d_one")]
    pub mass: f32,
    #[serde(default = "d_rag_friction")]
    pub friction: f32,
    #[serde(default)]
    pub limit: Option<f32>,
    #[serde(default)]
    pub ground: Option<f32>,
    #[serde(default)]
    pub self_collide: bool,
    #[serde(default)]
    pub follow: Option<Follow>,
}
fn d_rag_radius() -> f32 { 0.04 }
fn d_rag_friction() -> f32 { 0.8 }

/// Joint motor (rapier position motor): drives a revolute angle (rad), a prismatic offset (m) or a spherical
/// joint's three angles towards `target`.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Motor {
    #[serde(default = "d_keyed_zero")]
    pub target: Keyed,
    #[serde(default = "d_motor_stiff")]
    pub stiffness: f32,
    #[serde(default = "d_motor_damp")]
    pub damping: f32,
    #[serde(default)]
    pub max_force: Option<f32>,
}
fn d_keyed_zero() -> Keyed { Keyed::Num(0.0) }
fn d_motor_stiff() -> f32 { 1000.0 }
fn d_motor_damp() -> f32 { 10.0 }
fn d_active() -> String { "active".into() }
fn d_bounce_b() -> f32 { 0.35 }
fn d_friction() -> f32 { 0.5 }
fn d_one_b() -> f32 { 1.0 }
fn d_axis_z() -> [f32; 3] { [0.0, 0.0, 1.0] }

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct JointSpec {
    /// "fixed" | "revolute" | "spherical" | "prismatic"
    #[serde(rename = "type")]
    pub kind: String,
    pub a: usize,
    pub b: usize,
    #[serde(default)]
    pub anchor_a: [f32; 3],
    #[serde(default)]
    pub anchor_b: [f32; 3],
    #[serde(default = "d_axis_z")]
    pub axis: [f32; 3],
    #[serde(default)]
    pub limits: Option<[f32; 2]>,
    /// position motor (revolute, prismatic, spherical)
    #[serde(default)]
    pub motor: Option<Motor>,
    /// break threshold in impulse units (N·s) for breakable fixed joints
    #[serde(default)]
    pub break_impulse: Option<f32>,
    /// break threshold in force units (N) for breakable fixed joints
    #[serde(default)]
    pub break_force: Option<f32>,
}

// ------------------------------------------------------------------ frames
#[derive(Deserialize, Clone, Debug, Default)]
pub struct Frame {
    /// frame number (file name fNNNN.jpg)
    pub f: i64,
    /// explicit output path (optional)
    pub out: Option<String>,
    /// time in seconds (rain, flicker); default f/fps
    pub t: Option<f32>,
    pub cam: Option<Cam>,
    pub env: Option<Env>,
    /// per-object changes (index → fields); persist into the following frames
    #[serde(default)]
    pub set: HashMap<String, Delta>,
    /// per-material changes (name → fields); persist
    #[serde(default)]
    pub mat: HashMap<String, MatDelta>,
    /// overrides the resolution of this frame only (cover)
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[serde(default)]
    pub skip: bool,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Cam {
    pub pos: [f32; 3],
    pub target: [f32; 3],
    #[serde(default = "d_lens")]
    pub lens: f32,
    #[serde(default = "d_clip")]
    pub clip: [f32; 2],
    /// depth of field: aperture f/ (absent = off) and focus distance in m (default: to the target)
    #[serde(default)]
    pub fstop: Option<f32>,
    #[serde(default)]
    pub focus: Option<f32>,
    /// projection: `persp` (default), `equirect` (360°×180°) or `fisheye` (equidistant; `fov` in degrees, default 180).
    /// Panoramic ones run on the path engine (raster warns and uses perspective); no depth of field.
    #[serde(default)]
    pub projection: Proj,
    /// total fisheye field of view, in degrees (only with `projection: "fisheye"`; default 180)
    #[serde(default)]
    pub fov: Option<f32>,
}
fn d_lens() -> f32 { 50.0 }
fn d_clip() -> [f32; 2] { [0.02, 400.0] }

/// Camera projection (panoramic ones inspired by Blender 5.3's, which EEVEE gained in that version).
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Proj {
    #[default]
    Persp,
    Equirect,
    Fisheye,
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct Env {
    pub world: Option<f32>,
    pub exposure: Option<f32>,
    pub dawn: Option<f32>,
    pub env_rot: Option<f32>,
    /// changes the camera-only background color in this frame
    pub cam_color: Option<[f32; 3]>,
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct Delta {
    pub loc: Option<[f32; 3]>,
    pub rot: Option<[f32; 3]>,
    pub scale: Option<[f32; 3]>,
    pub hide: Option<bool>,
    pub energy: Option<f32>,
    pub emit_k: Option<f32>,
    pub body: Option<String>,
    /// GLB animation time (s), instead of the automatic one
    pub anim_t: Option<f32>,
    /// GLB bone/node pose by name: rotation (Euler XYZ, rad) and offset added to the rest pose, like Pose Mode
    pub bones: Option<std::collections::HashMap<String, BonePose>>,
    /// shape key (morph target) weights by name or index
    pub morph: Option<std::collections::HashMap<String, f32>>,
    /// position along the curve (0..1) for the `follow_path` constraint
    pub path_offset: Option<f32>,
    /// arc-length trim `[start, end]` in `[0, 1]` for `kind: "curve"`
    pub trim: Option<[f32; 2]>,
    /// active variation name from `Object.variations` (empty string `""` resets to base state)
    pub variation: Option<String>,
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct BonePose {
    #[serde(default)]
    pub rot: [f32; 3],
    #[serde(default)]
    pub loc: [f32; 3],
    pub scale: Option<[f32; 3]>,
}

fn d_one() -> f32 { 1.0 }
fn d_true() -> bool { true }

#[derive(Deserialize, Clone, Debug, Default)]
pub struct MatDelta {
    pub emit_k: Option<f32>,
    pub rough: Option<f32>,
    pub alpha: Option<f32>,
    pub base: Option<[f32; 3]>,
    pub rain_skin: Option<f32>,
    /// graph node inputs: {"node": {"input": number or [x, y, z]}}
    #[serde(default)]
    pub nodes: std::collections::BTreeMap<String, std::collections::BTreeMap<String, NVal>>,
}

/// Node input value at a frame: number or vector/color.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum NVal {
    N(f32),
    V([f32; 3]),
}

pub fn load_frames(path: &str) -> anyhow::Result<Vec<Frame>> {
    let txt = std::fs::read_to_string(path)?;
    let mut v = Vec::new();
    for (i, l) in txt.lines().enumerate() {
        let l = l.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        v.push(serde_json::from_str::<Frame>(l).map_err(|e| anyhow::anyhow!("frames linha {}: {}", i + 1, e))?);
    }
    Ok(v)
}


/// Reads `scene.json`: its `params` expressions evaluated and its GeoFunc primitives built (`params.rs`), then
/// deserialized. Every command that evaluates a scene reads it through here.
pub fn read(path: &str) -> anyhow::Result<Scene> {
    let txt = std::fs::read_to_string(path).map_err(|e| anyhow::anyhow!("reading {path}: {e}"))?;
    let base = std::path::Path::new(path).parent().unwrap_or(std::path::Path::new("."));
    from_text(&txt, Some(base)).map_err(|e| anyhow::anyhow!("{path}: {e:#}"))
}

/// A scene from its text; `base` is its folder (GeoFunc programs are built only with one).
pub fn from_text(txt: &str, base: Option<&std::path::Path>) -> anyhow::Result<Scene> {
    if !crate::params::needed(txt) {
        // the direct path keeps serde's line and column in errors
        let mut sc: Scene = serde_json::from_str(txt).map_err(|e| anyhow::anyhow!("{}", crate::agent_ux::format_scene_error(&e.to_string())))?;
        finish(&mut sc, base)?;
        return Ok(sc);
    }
    let v: serde_json::Value = serde_json::from_str(txt).map_err(|e| anyhow::anyhow!("{}", crate::agent_ux::format_scene_error(&e.to_string())))?;
    from_value(v, base)
}

/// A scene from a JSON document (see `read`).
pub fn from_value(mut v: serde_json::Value, base: Option<&std::path::Path>) -> anyhow::Result<Scene> {
    crate::params::prepare(&mut v, base)?;
    let mut sc: Scene = serde_json::from_value(v).map_err(|e| anyhow::anyhow!("{}", crate::agent_ux::format_scene_error(&e.to_string())))?;
    finish(&mut sc, base)?;
    Ok(sc)
}

/// What every read scene gets after parsing: marker files merged and split text expanded into letters.
pub fn finish(sc: &mut Scene, base: Option<&std::path::Path>) -> anyhow::Result<()> {
    load_markers(sc, base)?;
    // "@name+6" / "@name-2" read the first + or - as the offset, so a name cannot hold one
    if let Some(k) = sc.markers.keys().find(|k| k.is_empty() || k.contains(['+', '-', '@'])) {
        anyhow::bail!("marker \"{k}\": use letters, digits and _ (a + or - after the name is a frame offset)");
    }
    for o in &sc.objects {
        if let Some(v) = o.variation.as_deref().filter(|v| !v.is_empty()) {
            if !o.variations.contains_key(v) {
                let known: Vec<&str> = o.variations.keys().map(|s| s.as_str()).collect();
                anyhow::bail!("object \"{}\": unknown variation \"{v}\" (known: {:?})", o.name, known);
            }
        }
    }
    crate::textfx::expand_split(sc, base)
}

/// Merges `markers_from` files into `markers` (names already in the scene win). A file is `{"markers": {..}}` (what
/// `lampiao beats` and `lampiao lipsync --markers` write) or a flat `{"name": seconds}` object.
pub fn load_markers(sc: &mut Scene, base: Option<&std::path::Path>) -> anyhow::Result<()> {
    for f in std::mem::take(&mut sc.markers_from) {
        let p = std::path::Path::new(&f);
        let p = match base {
            Some(b) if p.is_relative() => b.join(p),
            _ => p.to_path_buf(),
        };
        let txt = std::fs::read_to_string(&p).map_err(|e| anyhow::anyhow!("markers_from \"{f}\": {e}"))?;
        let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| anyhow::anyhow!("markers_from \"{f}\": {e}"))?;
        let m = v.get("markers").unwrap_or(&v);
        let m = m.as_object().ok_or_else(|| anyhow::anyhow!("markers_from \"{f}\": expected {{\"markers\": {{\"name\": seconds}}}}"))?;
        for (k, s) in m {
            let s = s.as_f64().filter(|s| s.is_finite()).ok_or_else(|| anyhow::anyhow!("markers_from \"{f}\": marker \"{k}\" must be seconds"))?;
            sc.markers.entry(k.clone()).or_insert(s as f32);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subsurface_visibility_and_instances_are_read() {
        let s: Scene = serde_json::from_str(
            r#"{"width": 64, "height": 64, "objects": [{"name": "a", "kind": "mesh", "mesh": {"prim": "box", "size": [1, 1, 1]}}]}"#,
        )
        .unwrap();
        assert_eq!(s.post.gi, 0.0);
        assert!(!s.post.transparent);
        assert_eq!(s.objects[0].vis.bits(), 0.0);
        assert!(s.objects[0].vis.cam && s.objects[0].vis.shadow && s.objects[0].vis.diffuse && s.objects[0].vis.glossy);
        let m: Material = serde_json::from_str("{}").unwrap();
        assert_eq!(m.sss, 0.0);
        assert_eq!(m.sss_radius, 0.01);

        let s: Scene = serde_json::from_str(
            r#"{"width": 64, "height": 64,
                "post": {"gi": 0.4, "transparent": true},
                "materials": {"pele": {"base": [1, 0.8, 0.7], "sss": 0.6, "sss_radius": 0.02}},
                "objects": [
                    {"name": "a", "kind": "mesh", "mesh": {"prim": "sphere", "r": 1}, "mat": "pele"},
                    {"name": "b", "kind": "instance", "of": 0, "grid": [2, 2, 1], "spacing": [1.5, 1.5, 0],
                     "jitter": 0.1, "spin": 0.3, "seed": 4, "vis": {"shadow": false, "diffuse": false}}
                ]}"#,
        )
        .unwrap();
        assert_eq!(s.post.gi, 0.4);
        assert!(s.post.transparent);
        assert_eq!(s.materials["pele"].sss, 0.6);
        assert_eq!(s.materials["pele"].sss_radius, 0.02);
        assert!(!s.objects[1].vis.shadow);
        assert_eq!(s.objects[1].vis.bits(), 1.0);
        match &s.objects[1].kind {
            Kind::Instance { of, grid, spacing, jitter, spin, seed } => {
                assert_eq!((*of, *grid, *spacing, *jitter, *spin, *seed), (0, [2, 2, 1], [1.5, 1.5, 0.0], 0.1, 0.3, 4));
            }
            _ => panic!("kind instance"),
        }
    }

    #[test]
    fn outline_boil_curve_trim_widths_and_variations_are_read_and_validated() {
        let s = from_text(
            r#"{
                "width": 64, "height": 64,
                "post": {"outline": 0.08, "outline_boil": 2.0, "outline_boil_hold": 3},
                "materials": {"ink": {"base": [0.1, 0.1, 0.1]}, "gold": {"base": [1.0, 0.8, 0.2]}},
                "objects": [
                    {"name": "stroke", "kind": "curve", "points": [[0,0,0], [1,0,0]],
                     "radius": 0.03, "trim": [0.1, 0.8], "widths": [[0, 0.2], [0.5, 1.5], [1, 0.2]], "mat": "ink"},
                    {"name": "prop", "kind": "mesh", "mesh": {"prim": "box", "size": [1,1,1]}, "mat": "ink",
                     "variation": "lit",
                     "variations": {
                         "lit": {"mat": "gold", "scale": [1.2, 1.2, 1.2], "emit_k": 2.0},
                         "hidden": {"hide": true}
                     }}
                ]
            }"#,
            None,
        )
        .unwrap();
        assert_eq!(s.post.outline_boil, 2.0);
        assert_eq!(s.post.outline_boil_hold, 3);
        match &s.objects[0].kind {
            Kind::Curve { trim, widths, radius, mat, .. } => {
                assert_eq!(*trim, [0.1, 0.8]);
                assert_eq!(widths.len(), 3);
                assert_eq!(*radius, Some(0.03));
                assert_eq!(mat.as_deref(), Some("ink"));
            }
            _ => panic!("expected curve"),
        }
        assert_eq!(s.objects[1].variation.as_deref(), Some("lit"));
        assert_eq!(s.objects[1].variations["lit"].mat.as_deref(), Some("gold"));
        assert_eq!(s.objects[1].variations["hidden"].hide, Some(true));

        // Unknown initial variation is a load error
        let bad = from_text(
            r#"{"width": 64, "height": 64, "objects": [{"name": "p", "kind": "empty", "variation": "missing", "variations": {"a": {}}}]}"#,
            None,
        );
        assert!(bad.unwrap_err().to_string().contains("unknown variation"));

        // Delta parses trim and variation
        let f: Frame = serde_json::from_str(r#"{"f": 5, "set": {"0": {"trim": [0.0, 0.5]}, "1": {"variation": "hidden"}}}"#).unwrap();
        assert_eq!(f.set["0"].trim, Some([0.0, 0.5]));
        assert_eq!(f.set["1"].variation.as_deref(), Some("hidden"));
    }
}
