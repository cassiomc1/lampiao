//! Unified procedural weather simulation, solar/lunar ephemeris, branching lightning,
//! precipitation v2 with BVH impacts, analytic exponential aerial perspective, and
//! Nubis-inspired volumetric sky clouds.
//!
//! Algorithms ported and adapted to Lampião's +Z-up (+X east, +Y north, +Z up) coordinate
//! convention from AllWeatherJS (MIT). Pure Rust, deterministic by seed, zero external assets.

use crate::geom::{MeshData, Vertex};
use crate::weather_audio::{ThunderStrike, WeatherAudioState};
use glam::{Mat4, Vec2, Vec3};
use serde::Deserialize;
use std::f32::consts::{PI, TAU};

#[inline]
fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn ramp(a: f32, b: f32, t: f32) -> f32 {
    smoothstep(a, b, t)
}

#[inline]
fn band(a: f32, b: f32, c: f32, d: f32, t: f32) -> f32 {
    ramp(a, b, t) - ramp(c, d, t)
}

/// Integral of smoothstep(a, b, t) from 0 to t for analytic cloud advection.
#[inline]
fn smooth_area(a: f32, b: f32, t: f32) -> f32 {
    let u = ((t - a) / (b - a)).clamp(0.0, 1.0);
    (b - a) * u * u * u * (1.0 - 0.5 * u) + (t - b).max(0.0)
}

#[inline]
fn hash_u32(mut x: u32) -> f32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    ((x ^ (x >> 16)) as f64 / 4_294_967_296.0) as f32
}

#[inline]
fn wrap_pos(x: f32, period: f32) -> f32 {
    x - (x / period).floor() * period
}

// ============================================================================
// 1. SOLAR & LUNAR EPHEMERIS + DIRECT BEAM CHROMATICITY (solar.js / solar-air.js)
// ============================================================================

/// Compute sun direction unit vector in Lampião's +Z up, +X east, +Y north coordinates.
/// `hour`: local solar time in [0, 24). `day`: day of year [1, 365]. `latitude`: degrees [-90, 90].
/// `north`: clockwise yaw of north in degrees.
pub fn sun_direction(hour: f32, day: f32, latitude: f32, north: f32) -> Vec3 {
    let deg = PI / 180.0;
    let dec = 23.44 * deg * (TAU * (day - 81.0) / 365.0).sin();
    let lat = latitude.clamp(-90.0, 90.0) * deg;
    let h = (hour - 12.0) * PI / 12.0;
    let yaw = north * deg;
    let east = -dec.cos() * h.sin();
    let north_v = dec.sin() * lat.cos() - dec.cos() * lat.sin() * h.cos();
    let up = dec.sin() * lat.sin() + dec.cos() * lat.cos() * h.cos();
    let x = yaw.cos() * east + yaw.sin() * north_v;
    let y = yaw.cos() * north_v - yaw.sin() * east;
    Vec3::new(x, y, up).normalize_or_zero()
}

/// Convert a direction vector (+Z up) to `(sun_elevation, sun_rotation)` radians for Nishita sky.
#[allow(dead_code)]
pub fn dir_to_elev_az(dir: Vec3) -> (f32, f32) {
    let d = dir.normalize_or_zero();
    (d.z.clamp(-1.0, 1.0).asin(), d.y.atan2(d.x))
}

/// Transmission of a parallel solar beam through Earth's atmosphere (Hillaire 2020 coefficients).
pub fn solar_beam(height_km: f32, mu: f32, steps: usize) -> [f32; 3] {
    const RADIUS: f32 = 6360.0;
    const OUTER: f32 = 6460.0;
    const RAYLEIGH: [f32; 3] = [0.005802, 0.013558, 0.03310];
    const OZONE: [f32; 3] = [0.000650, 0.001881, 0.000085];
    const EXTINCTION: f32 = 0.00444;

    let r = RADIUS + height_km.max(0.0);
    let tang = (1.0 - (RADIUS / r).powi(2)).max(0.0).sqrt();
    if mu < -tang {
        return [0.0; 3];
    }
    let k = OUTER * OUTER - r * r;
    let b = r * mu;
    let distance = (b * b + k).max(0.0).sqrt() - b;
    let minimum = (-mu * r).max(0.0);

    let (mut ray, mut haze, mut oz) = (0.0f32, 0.0f32, 0.0f32);
    let mut integrate = |span: f32, sign: f32| {
        if span <= 0.0 || distance <= 1e-6 {
            return;
        }
        let count = ((steps as f32) * span / distance).ceil().max(1.0) as usize;
        for i in 0..count {
            let fi = i as f32;
            let fc = count as f32;
            let dt = span * (2.0 * fi + 1.0) / (fc * fc);
            let t = minimum + sign * (span * (fi / fc).powi(2) + dt * 0.5);
            let alt = ((r * r + t * (t + 2.0 * r * mu)).max(0.0).sqrt() - RADIUS).max(0.0);
            ray += (-alt / 8.0).exp() * dt;
            haze += (-alt / 1.2).exp() * dt;
            oz += (1.0 - (alt - 25.0).abs() / 15.0).max(0.0) * dt;
        }
    };
    integrate(minimum, -1.0);
    integrate(distance - minimum, 1.0);
    [
        (-ray * RAYLEIGH[0] - haze * EXTINCTION - oz * OZONE[0]).exp(),
        (-ray * RAYLEIGH[1] - haze * EXTINCTION - oz * OZONE[1]).exp(),
        (-ray * RAYLEIGH[2] - haze * EXTINCTION - oz * OZONE[2]).exp(),
    ]
}

/// Normalized direct sunlight tint `[1.0, g/r, b/r]` as a function of `sin(elevation)`.
pub fn direct_tint(sin_elev: f32) -> [f32; 3] {
    let s = sin_elev.clamp(0.0, 1.0);
    let [r, g, b] = solar_beam(0.42, s, 48);
    if r <= 1e-6 {
        [1.0, 0.35, 0.08]
    } else {
        [1.0, (g / r).clamp(0.0, 1.2), (b / r).clamp(0.0, 1.2)]
    }
}

// ============================================================================
// 2. ANALYTIC EXPONENTIAL AERIAL PERSPECTIVE (air.js)
// ============================================================================

/// Exponential atmospheric haze/fog parameters for `world.air` (evaluated analytically in O(1)).
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct AirSpec {
    /// Reference ground elevation (m, Z-up).
    #[serde(default)]
    pub base: f32,
    /// Tall aerosol extinction per metre (distant mountains/horizon).
    #[serde(default = "d_air_aerosol")]
    pub aerosol: f32,
    /// Low valley mist extinction per metre.
    #[serde(default)]
    pub low: f32,
    /// Scale height of the low valley mist layer (m).
    #[serde(default = "d_air_low_h")]
    pub low_height: f32,
    /// Scale height of the upper aerosol layer (m).
    #[serde(default = "d_air_high_h")]
    pub aerosol_height: f32,
    /// Horizon inscattering color (linear RGB).
    #[serde(default = "d_air_horizon")]
    pub horizon: [f32; 3],
    /// Extra optical density from suspended rain/snow droplets.
    #[serde(default)]
    pub wet_ext: f32,
}

fn d_air_aerosol() -> f32 { 0.00018 }
fn d_air_low_h() -> f32 { 38.0 }
fn d_air_high_h() -> f32 { 1350.0 }
fn d_air_horizon() -> [f32; 3] { [0.42, 0.56, 0.78] }

impl Default for AirSpec {
    fn default() -> Self {
        Self {
            base: 0.0,
            aerosol: 0.0,
            low: 0.0,
            low_height: d_air_low_h(),
            aerosol_height: d_air_high_h(),
            horizon: d_air_horizon(),
            wet_ext: 0.0,
        }
    }
}

/// Integrate an exponential height profile along a straight segment of length `distance`
/// between altitudes `z0` and `z1`. Stable for horizontal and downward rays.
#[allow(dead_code)]
pub fn layer_path(distance: f32, z0: f32, z1: f32, base: f32, height: f32) -> f32 {
    if distance <= 0.0 || height <= 1e-4 {
        return 0.0;
    }
    let span = (z1 - z0).abs() / height;
    let density = ((base - z0.min(z1)) / height).min(5.0).exp();
    let factor = if span > 1e-5 { -(-span).exp_m1() / span } else { 1.0 - 0.5 * span };
    distance * density * factor
}

/// Pack `AirSpec` into the two `vec4f` uniforms shared by `fog.wgsl` and `pt.wgsl`:
/// `air0 = [base_z, aerosol_ext, low_ext, low_scale_h]`,
/// `air1 = [horizon_r, horizon_g, horizon_b, aerosol_scale_h]`.
pub fn pack_air(air: Option<&AirSpec>) -> ([f32; 4], [f32; 4]) {
    let Some(a) = air else {
        return ([0.0; 4], [0.0; 4]);
    };
    let aero = (a.aerosol.max(0.0) + a.wet_ext.max(0.0)).max(0.0);
    let low = a.low.max(0.0);
    if aero <= 0.0 && low <= 0.0 {
        return ([0.0; 4], [0.0; 4]);
    }
    (
        [a.base, aero, low, a.low_height.max(1.0)],
        [a.horizon[0].max(0.0), a.horizon[1].max(0.0), a.horizon[2].max(0.0), a.aerosol_height.max(10.0)],
    )
}

// ============================================================================
// 3. PROCEDURAL VOLUMETRIC SKY CLOUDS (clouds/density.js + light.js + march.js)
// ============================================================================

/// Procedural cloud layer configuration on `world.sky`.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct SkyClouds {
    /// Cloud coverage in [0, 1] (0 = clear sky, 0.5 = partly cloudy, 0.95 = overcast).
    #[serde(default = "d_cloud_cov")]
    pub coverage: f32,
    /// Deterministic seed offsetting the cloud field.
    #[serde(default)]
    pub seed: u32,
    /// Wind advection offset in metres `[x, y, z]` (Z-up).
    #[serde(default)]
    pub flow: [f32; 3],
    /// Cloud base height above ground in metres.
    #[serde(default = "d_cloud_base")]
    pub base_height: f32,
    /// Cloud layer depth in metres.
    #[serde(default = "d_cloud_depth")]
    pub depth: f32,
    /// Rainfall darkening/curtain strength in [0, 1].
    #[serde(default)]
    pub rainfall: f32,
    /// Snowfall softening in [0, 1].
    #[serde(default)]
    pub snowfall: f32,
    /// Primary rainbow strength in [0, 1] (visible around 42 deg from antisolar point).
    #[serde(default)]
    pub rainbow: f32,
    /// High cirrus ice veil strength in [0, 1].
    #[serde(default = "d_cirrus")]
    pub cirrus: f32,
    /// Raymarch step count along the cloud shell (default 20).
    #[serde(default = "d_cloud_steps")]
    pub steps: u32,
    /// Optional lightning flash world position `[x, y, z]` illuminating the cloud deck.
    #[serde(default)]
    pub flash_pos: Option<[f32; 3]>,
    /// Lightning cloud charge [0, 1].
    #[serde(default)]
    pub flash_charge: f32,
    /// Lightning return-stroke spike [0, 1].
    #[serde(default)]
    pub flash_return: f32,
    /// Lightning afterglow [0, 1].
    #[serde(default)]
    pub flash_afterglow: f32,
    /// Optional moon direction override (unit vector, Z-up) for night clouds & lunar disc.
    #[serde(default)]
    pub moon_dir: Option<[f32; 3]>,
}

fn d_cloud_cov() -> f32 { 0.45 }
fn d_cloud_base() -> f32 { 380.0 }
fn d_cloud_depth() -> f32 { 478.0 }
fn d_cirrus() -> f32 { 0.35 }
fn d_cloud_steps() -> u32 { 20 }

impl Default for SkyClouds {
    fn default() -> Self {
        Self {
            coverage: d_cloud_cov(),
            seed: 0,
            flow: [0.0; 3],
            base_height: d_cloud_base(),
            depth: d_cloud_depth(),
            rainfall: 0.0,
            snowfall: 0.0,
            rainbow: 0.0,
            cirrus: d_cirrus(),
            steps: d_cloud_steps(),
            flash_pos: None,
            flash_charge: 0.0,
            flash_return: 0.0,
            flash_afterglow: 0.0,
            moon_dir: None,
        }
    }
}

#[inline]
fn hash3_f(ix: i32, iy: i32, iz: i32) -> f32 {
    let h = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        .wrapping_add((iz as u32).wrapping_mul(2_147_483_647));
    hash_u32(h)
}

/// Fast smooth 3D value noise in [0, 1].
fn vnoise3(p: Vec3) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let (ix, iy, iz) = (i.x as i32, i.y as i32, i.z as i32);
    let c000 = hash3_f(ix, iy, iz);
    let c100 = hash3_f(ix + 1, iy, iz);
    let c010 = hash3_f(ix, iy + 1, iz);
    let c110 = hash3_f(ix + 1, iy + 1, iz);
    let c001 = hash3_f(ix, iy, iz + 1);
    let c101 = hash3_f(ix + 1, iy, iz + 1);
    let c011 = hash3_f(ix, iy + 1, iz + 1);
    let c111 = hash3_f(ix + 1, iy + 1, iz + 1);
    let x00 = c000 + (c100 - c000) * u.x;
    let x10 = c010 + (c110 - c010) * u.x;
    let x01 = c001 + (c101 - c001) * u.x;
    let x11 = c011 + (c111 - c011) * u.x;
    let y0 = x00 + (x10 - x00) * u.y;
    let y1 = x01 + (x11 - x01) * u.y;
    y0 + (y1 - y0) * u.z
}

fn cloud_fbm(p: Vec3, octaves: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut q = p;
    for _ in 0..octaves {
        sum += amp * vnoise3(q);
        norm += amp;
        amp *= 0.5;
        q = q * 2.03 + Vec3::new(13.7, 29.1, 7.3);
    }
    sum / norm
}

/// Evaluate volumetric cloud density at world position `p` (+Z up) and normalized shell height `h` in [0, 1].
fn cloud_density(p: Vec3, h: f32, cov: f32, flow: Vec3, snowfall: f32, fine: bool) -> f32 {
    if !(0.0..=1.0).contains(&h) || cov <= 0.005 {
        return 0.0;
    }
    let adv = p + flow;
    // Macro weather coverage field (two sheared low-frequency layers).
    let weather_raw = 0.62 * cloud_fbm(Vec3::new(adv.x * 0.00024, adv.y * 0.00024, 0.37), 3)
        + 0.38 * vnoise3(Vec3::new(adv.x * 0.00058 + 3.1, adv.y * 0.00058 - 1.7, 1.9));
    // Vertical anvil/cumulus height profile: flat condensation base, rounded convective top.
    let base_prof = smoothstep(0.0, 0.16, h);
    let top_prof = 1.0 - smoothstep(0.55 + 0.32 * weather_raw, 1.0, h);
    let shape = base_prof * top_prof;
    let front = smoothstep(0.42, 0.95, cov);
    let thresh = (1.0 - cov * 0.92).clamp(0.06, 0.95);
    let base_mass = smoothstep(thresh - 0.18, thresh + 0.24, weather_raw) * shape;
    if base_mass <= 0.002 {
        return 0.0;
    }
    // Wind-sheared billow erosion (Nubis-style).
    let shear = Vec3::new(-95.0, 55.0, 12.0) * (h * h);
    let billow = cloud_fbm((adv + shear) * 0.00085, if fine { 3 } else { 2 });
    let erode = if fine {
        let wisps = vnoise3((adv + shear * 1.4) * 0.0028);
        0.58 * billow + 0.42 * wisps
    } else {
        billow
    };
    let heat = 1.0 - 0.55 * snowfall;
    let d = (base_mass - (1.0 - erode) * (0.46 - 0.18 * front) * (0.65 + 0.35 * heat)).max(0.0);
    (d * (1.85 + 0.65 * front)).min(1.5)
}

/// Ray-sphere intersection for the local curved cloud shell (Z-up, observer at `height_asl`).
fn shell_roots(air_radius: f32, alt: f32, cos_z: f32, shell_h: f32) -> Option<(f32, f32)> {
    let b = cos_z * (air_radius + alt);
    let k = (alt - shell_h) * (2.0 * air_radius + alt + shell_h);
    let det = b * b - k;
    if det < 0.0 {
        return None;
    }
    let root = det.sqrt();
    Some((-b - root, -b + root))
}

/// Composite procedural clouds, high cirrus ice veil, moon disc, lightning internal cloud flash,
/// and primary rainbow over a clear-sky radiance sample `clear_sky` for direction `ray` (+Z up).
pub fn shade_sky_clouds(
    clear_sky: [f32; 3],
    ray: Vec3,
    sun_dir: Vec3,
    clouds: &SkyClouds,
    altitude: f32,
) -> [f32; 3] {
    let h = ray.z;
    let sun_z = sun_dir.z;
    let sun_cos = ray.dot(sun_dir);
    let night = 1.0 - smoothstep(-0.19, 0.051, sun_z);
    let sunset = (1.0 - smoothstep(0.055, 0.52, sun_z)) * smoothstep(-0.175, 0.017, sun_z);
    let day = smoothstep(-0.053, 0.104, sun_z);
    let cov = clouds.coverage.clamp(0.0, 1.0);
    let rain = clouds.rainfall.clamp(0.0, 1.0);
    let snow = clouds.snowfall.clamp(0.0, 1.0);
    let front = smoothstep(0.43, 0.93, cov);
    let seed_off = Vec3::new(
        hash_u32(clouds.seed.wrapping_mul(0x9e37_79b1)) * 12672.0,
        hash_u32(clouds.seed.wrapping_mul(587).wrapping_add(17)) * 12672.0,
        0.0,
    );
    let flow = Vec3::from(clouds.flow) + seed_off;

    let mut sky = Vec3::from(clear_sky);

    // Subtle overcast desaturation + moon disc at night.
    let beam = Vec3::from(direct_tint(sun_z));
    let moon_dir = clouds.moon_dir.map(Vec3::from).unwrap_or_else(|| {
        Vec3::new(-sun_dir.x, -sun_dir.y, (-sun_dir.z).max(0.18)).normalize()
    });
    let moonlight = smoothstep(-0.01, 0.22, moon_dir.z) * night;
    if h > 0.0 && night > 0.01 {
        let lunar = ray.dot(moon_dir);
        let halo_moon = 0.22 * lunar.max(0.0).powf(148.0) + 0.082 * lunar.max(0.0).powf(21.0);
        let disc = smoothstep((0.021 + 0.008f32).cos(), (0.021 - 0.004f32).cos(), lunar);
        let mare = if disc > 0.0 {
            let m = vnoise3(ray * 14.0);
            0.62 + 0.58 * smoothstep(0.25, 0.72, m)
        } else {
            0.0
        };
        sky += Vec3::new(0.54, 0.69, 0.97) * halo_moon * moonlight * 0.5
            + Vec3::new(1.0, 0.964, 0.86) * disc * mare * moonlight * 1.4;
    }

    // High cirrus ice veil.
    if h > 0.02 && clouds.cirrus > 0.001 {
        let air_r = 42_000.0f32;
        if let Some((_, t_ice)) = shell_roots(air_r, altitude, h, 1550.0) {
            if t_ice > 0.0 {
                let w = ray * t_ice + flow * 1.8;
                let p = w * 0.00024;
                let bend = vnoise3(p * 0.48);
                let u = Vec3::new(0.69 * p.x + 0.58 * p.y, p.y - 0.37 * p.x + bend * 0.05, 0.38 * p.z + bend * 0.04);
                let threads = vnoise3(u * Vec3::new(0.87, 4.7, 2.8));
                let folds = 0.48 * bend + 0.52 * threads;
                let wisps = smoothstep(0.50, 0.76, folds) * smoothstep(0.02, 0.40, h);
                let shine = Vec3::new(1.41, 1.30, 1.27)
                    .lerp(Vec3::new(2.12, 0.85, 0.53), sunset)
                    .lerp(Vec3::new(0.024, 0.039, 0.079), night);
                let str_c = clouds.cirrus * (0.04 + 0.14 * smoothstep(0.15, 0.65, cov)) * (1.0 - 0.85 * rain);
                sky = sky.lerp(shine, (wisps * str_c).clamp(0.0, 0.85));
            }
        }
    }

    // Volumetric cloud shell march.
    let air_r = 42_000.0f32;
    let base_h = clouds.base_height.max(60.0);
    let depth = clouds.depth.max(60.0);
    let top_h = base_h + depth;
    let steps = clouds.steps.clamp(8, 48);

    let mut col = Vec3::ZERO;
    let mut trans = 1.0f32;

    if h > -0.02 && cov > 0.005 {
        if let Some((o0, o1)) = shell_roots(air_r, altitude, h, top_h) {
            let mut t_start = o0.max(0.0);
            let mut t_end = o1.min(18_000.0);
            if let Some((i0, i1)) = shell_roots(air_r, altitude, h, base_h) {
                if i0 > t_start {
                    t_end = t_end.min(i0);
                } else if i1 > t_start {
                    t_start = i1;
                }
            }
            let span = t_end - t_start;
            if span > 1.0 {
                let ds = span / steps as f32;
                let absorb = 0.045 * (1.0 + 0.21 * front);
                let sun_gain = (1.0 - 0.63 * front) * (0.92 + 0.18 * sun_z.max(0.0)) * day;
                let light_dir = if night > 0.5 { moon_dir } else { sun_dir };
                let mu = ray.dot(light_dir);
                let facing = mu.max(0.0);
                let rim = facing.powf(11.0) * 0.455 + facing.powf(132.0) * 1.52 + facing.powf(690.0) * 1.67;
                let lobe = 0.74 + 0.135 * mu * mu + rim;
                let glow = beam * Vec3::ONE.lerp(Vec3::new(1.13, 0.683, 0.31), sunset);
                let lead_dim = 1.0 - 0.43 * smoothstep(0.57, 0.97, cov);
                let rain_tint = Vec3::ONE.lerp(Vec3::new(0.49, 0.64, 0.823), rain);
                let horizon_col = Vec3::new(
                    0.02 + (1.0 - night) * (0.28 + 0.30 * sunset) * (1.0 - 0.45 * rain),
                    0.03 + (1.0 - night) * (0.38) * (1.0 - 0.42 * rain),
                    0.05 + (1.0 - night) * (0.58 - 0.22 * sunset) * (1.0 - 0.35 * rain),
                );

                for s in 0..steps {
                    if trans < 0.015 {
                        break;
                    }
                    let dist = t_start + (s as f32 + 0.5) * ds;
                    let r_obs = air_r + altitude;
                    let y_arc = dist * (dist + 2.0 * r_obs * h);
                    let rise = y_arc / ((r_obs * r_obs + y_arc).max(0.0).sqrt() + r_obs);
                    let level = (altitude + rise - base_h) / depth;
                    let p = ray * dist + Vec3::new(0.0, 0.0, altitude);
                    let rho = cloud_density(p, level, cov, flow, snow, true);
                    if rho > 0.003 {
                        let mass = 1.0 - (-rho * ds * absorb).exp();
                        // 3-step light march toward sun/moon for self-shadowing.
                        let mut tau = 1.27 * rho;
                        let mut ld = 14.0f32;
                        for _ in 0..3 {
                            let ly = level + ld * light_dir.z / depth;
                            if !(0.0..1.0).contains(&ly) {
                                break;
                            }
                            let lm = cloud_density(p + light_dir * ld, ly, cov, flow, snow, false);
                            tau += lm * (ld * 0.835 + 6.0);
                            ld = 1.9 * ld + 8.0;
                        }
                        let light_depth = 0.060 * tau;
                        let pen = Vec3::new(
                            (-light_depth * 1.06).exp(),
                            (-light_depth * 0.376).exp(),
                            (-light_depth * 0.098).exp(),
                        );
                        let scatter = pen.x * (2.1 * lobe) + pen.y * (0.59 + 0.224 * rim) + pen.z * 0.095;
                        let softened = 0.78 + 0.22 * smoothstep(0.0, 0.48, rho);
                        let mut ambient = Vec3::new(0.061, 0.08, 0.157)
                            .lerp(Vec3::new(0.276, 0.305, 0.525), smoothstep(0.026, 0.68, level));
                        ambient += 0.467 * beam * (-0.302 * light_depth).exp() * sun_gain * rho;
                        ambient = ambient.lerp(ambient * Vec3::new(0.846, 0.965, 1.061), sunset);
                        let day_rad = (ambient * (1.0 - front * 0.24) + glow * scatter * sun_gain * softened)
                            * lead_dim
                            * rain_tint;
                        let lunar_rad = Vec3::new(0.008, 0.015, 0.037).lerp(
                            Vec3::new(0.057, 0.082, 0.149),
                            moonlight * (pen.y * 0.72 + 0.22 * level + rim * 0.09 * pen.y),
                        );
                        let mut rad = day_rad.lerp(lunar_rad, night);

                        // Internal cloud lightning flash illumination (Schneider GDC 2022 / AllWeatherJS).
                        if clouds.flash_charge > 0.001 {
                            if let Some(fp) = clouds.flash_pos {
                                let delta = p - Vec3::from(fp);
                                let q = Vec3::new(delta.x * 0.003, delta.y * 0.003, delta.z * 0.004);
                                let nearby = q.length_squared();
                                if nearby <= 11.0 {
                                    let wisp = vnoise3(delta * 0.0024 + Vec3::splat(0.53));
                                    let depth_m = 0.17 + 0.83 * smoothstep(0.16, 0.71, wisp);
                                    let arc = (-nearby * 5.7).exp();
                                    let spread = (-nearby * 1.5).exp();
                                    let scattered = (0.088 + 0.91 * rho) * depth_m;
                                    let energy = clouds.flash_charge * (0.023 + 1.16 * spread + 3.89 * arc)
                                        + clouds.flash_return * (0.38 + 6.6 * arc) * spread;
                                    let ag = Vec3::new(0.318, 0.346, 1.0) * clouds.flash_afterglow * (1.37 * spread);
                                    rad += (Vec3::new(0.474, 0.564, 1.0) * energy + ag) * scattered * (1.0 + 0.32 * level);
                                } else {
                                    rad += Vec3::new(0.016, 0.022, 0.035) * clouds.flash_charge;
                                }
                            }
                        }

                        let air = (-dist * (0.000059 + 0.000086 * front + 0.000056 * (1.0 - smoothstep(0.023, 0.16, h)))).exp();
                        rad = horizon_col.lerp(rad, air);
                        col += trans * mass * rad;
                        trans *= 1.0 - mass;
                    }
                }
            }
        }
    }

    let mut out = col + sky * trans;

    // Lightning corona through wet air.
    if clouds.flash_charge > 0.001 {
        if let Some(fp) = clouds.flash_pos {
            let chan = (Vec3::from(fp) - Vec3::new(0.0, 0.0, altitude)).normalize_or_zero();
            let align = ray.dot(chan).max(0.0);
            let corona = align.powf(83.0) + 0.32 * align.powf(19.0);
            out += Vec3::new(0.37, 0.47, 1.0)
                * corona
                * (0.27 * clouds.flash_charge + 0.15 * clouds.flash_afterglow)
                * (0.71 + 0.29 * rain);
        }
    }

    // Primary rainbow (~42 degrees around the antisolar point).
    if clouds.rainbow > 0.001 && sun_cos < -0.69 && h > 0.0 {
        let ang = (-sun_cos).clamp(0.0, 1.0).acos();
        let ch = Vec3::new(0.736 - ang, 0.719 - ang, 0.701 - ang) * 69.0;
        let spectrum = Vec3::new((-ch.x * ch.x).exp(), (-ch.y * ch.y).exp(), (-ch.z * ch.z).exp());
        let visible = smoothstep(0.0, 0.072, h) * clouds.rainbow.clamp(0.0, 1.0);
        let inner = 1.0 - smoothstep(0.684, 0.734, ang);
        out += visible * (spectrum * Vec3::new(0.24, 0.182, 0.194) + Vec3::new(0.035, 0.035, 0.038) * inner);
    }

    [out.x.max(0.0), out.y.max(0.0), out.z.max(0.0)]
}

// ============================================================================
// 4. PROCEDURAL BRANCHING LIGHTNING (weather/channel.js + weather/lightning.js)
// ============================================================================

pub const LEADER_TIME: f32 = 0.116;

/// Instantaneous temporal envelope of a lightning discharge (t = 0 is first ground contact).
#[derive(Clone, Copy, Debug, Default)]
pub struct StrokeEnvelope {
    pub age: f32,
    pub leader: f32,
    pub return_stroke: f32,
    pub impact: f32,
    pub afterglow: f32,
    pub bolt: f32,
    pub charge: f32,
}

#[inline]
fn exp_decay(t: f32, tau: f32) -> f32 {
    if t < 0.0 { 0.0 } else { (-t / tau).exp() }
}

/// Evaluate leader, return strokes, impact flash, and slower cloud afterglow for `age` (seconds from contact).
pub fn stroke_at(age: f32, strength: f32, index: u32) -> StrokeEnvelope {
    let mut out = StrokeEnvelope { age: 2.4, ..Default::default() };
    if age < -LEADER_TIME || age >= 2.4 || strength <= 0.0 {
        return out;
    }
    out.age = age;
    let late = (index & 1) == 1;
    let lead = clamp01((age + LEADER_TIME) / LEADER_TIME);
    out.leader = lead * (0.91 + 0.09 * lead);
    if age < 0.0 {
        out.bolt = strength * (0.008 + 0.041 * lead) * lead;
        out.charge = strength * 0.066 * lead * lead;
        return out;
    }
    let second = age - if late { 0.143 } else { 0.154 };
    let last = age - if late { 0.379 } else { 0.307 };
    let flare = exp_decay(age, 0.052) * 1.41
        + exp_decay(second, 0.042) * if late { 1.06 } else { 0.86 }
        + exp_decay(last, 0.064) * if late { 0.73 } else { 0.32 };
    let tail = exp_decay(age, 0.269) + 0.42 * exp_decay(second, 0.19) + 0.53 * exp_decay(last, 0.31);
    out.return_stroke = clamp01(flare) * strength;
    out.bolt = strength * clamp01(flare + 0.117 * tail) * clamp01((0.96 - age) * 4.0);
    out.impact = strength
        * clamp01(
            1.38 * exp_decay(age, 0.081)
                + 0.84 * exp_decay(second, 0.068)
                + if late { 0.67 } else { 0.29 } * exp_decay(last, 0.108),
        );
    out.afterglow = strength
        * clamp01(
            (1.0 - (-age * 39.0).exp()) * 0.82 * exp_decay(age, 0.47)
                + 0.19 * exp_decay(second, 0.31)
                + 0.17 * exp_decay(last, 0.41),
        )
        * clamp01((2.4 - age) * 1.8);
    out.charge = clamp01(0.71 * out.return_stroke + 0.66 * out.afterglow + 0.12 * out.impact);
    out
}

/// One segment of a 3D branching lightning channel (+Z up).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct ChannelSeg {
    pub a: Vec3,
    pub b: Vec3,
    pub level: u8,
    pub power: f32,
    pub t0: f32,
    pub t1: f32,
}

struct Mulberry32(u32);
impl Mulberry32 {
    fn new(seed: u32, id: u32) -> Self {
        Self(seed ^ id.wrapping_add(1).wrapping_mul(0x9e37_79b1))
    }
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut r = (self.0 ^ (self.0 >> 15)).wrapping_mul(1 | self.0);
        r ^= r.wrapping_add((r ^ (r >> 7)).wrapping_mul(61 | r));
        ((r ^ (r >> 14)) as f64 / 4_294_967_296.0) as f32
    }
}

fn subdivide_channel(pts: &mut [Vec3], i: usize, j: usize, amp: f32, vert: f32, floor_z: f32, rng: &mut Mulberry32) {
    if j - i < 2 {
        return;
    }
    let k = (i + j) >> 1;
    let a = pts[i];
    let b = pts[j];
    let u = (k - i) as f32 / (j - i) as f32 + 0.19 * (rng.next() - 0.5);
    pts[k] = Vec3::new(
        a.x + (b.x - a.x) * u + (rng.next() - 0.5) * amp,
        a.y + (b.y - a.y) * u + (rng.next() - 0.5) * amp,
        (a.z + (b.z - a.z) * u + (rng.next() - 0.5) * amp * vert).max(floor_z),
    );
    subdivide_channel(pts, i, k, amp * 0.505, vert, floor_z, rng);
    subdivide_channel(pts, k, j, amp * 0.505, vert, floor_z, rng);
}

/// Build a deterministic 4-level branching lightning channel from `cloud` down to `ground` (+Z up).
pub fn build_lightning_channel(cloud: Vec3, ground: Vec3, seed: u32, strike_id: u32, max_segments: usize) -> Vec<ChannelSeg> {
    let max_segs = max_segments.clamp(32, 1500);
    let height = (cloud.z - ground.z).max(1.0);
    let floor_z = ground.z;
    let mut rng = Mulberry32::new(seed, strike_id);
    let mut output: Vec<ChannelSeg> = Vec::new();
    struct PathRec {
        pts: Vec<Vec3>,
        times: Vec<f32>,
        power: f32,
        span: f32,
        heading: f32,
    }
    let mut paths: [Vec<PathRec>; 3] = [Vec::new(), Vec::new(), Vec::new()];

    let make_path = |a: Vec3, b: Vec3, n: usize, level: u8, power: f32, t0: f32, t1: f32, rng: &mut Mulberry32, output: &mut Vec<ChannelSeg>, paths: &mut [Vec<PathRec>; 3]| -> PathRec {
        let n = n.max(2);
        let mut pts = vec![Vec3::ZERO; n + 1];
        pts[0] = a;
        pts[n] = b;
        let span = a.distance(b).max(1e-3);
        subdivide_channel(&mut pts, 0, n, span * if level > 0 { 0.32 } else { 0.38 }, if level > 0 { 0.48 } else { 0.29 }, floor_z, rng);
        if level == 0 {
            let mut reach = 1e-5f32;
            for p in &pts {
                let u = (p.z - floor_z) / height;
                let dx = p.x - ground.x - (cloud.x - ground.x) * u;
                let dy = p.y - ground.y - (cloud.y - ground.y) * u;
                reach = reach.max(dx.hypot(dy));
            }
            let scale = height * (0.123 + 0.066 * rng.next()) / reach;
            for p in &mut pts[1..n] {
                let u = (p.z - floor_z) / height;
                let dx = p.x - ground.x - (cloud.x - ground.x) * u;
                let dy = p.y - ground.y - (cloud.y - ground.y) * u;
                p.x += dx * (scale - 1.0);
                p.y += dy * (scale - 1.0);
            }
        }
        let mut arc = Vec::with_capacity(n + 1);
        arc.push(0.0f32);
        for i in 1..=n {
            arc.push(arc[i - 1] + pts[i - 1].distance(pts[i]));
        }
        let total_arc = arc[n].max(1e-5);
        let mut times: Vec<f32> = arc.iter().map(|&s| t0 + (t1 - t0) * s / total_arc).collect();
        times[n] = t1;
        for i in 0..n {
            if output.len() >= max_segs {
                break;
            }
            let taper = if level > 0 { (-((i as f32 / n as f32).powi(2)) * 2.35).exp() } else { 1.0 };
            output.push(ChannelSeg { a: pts[i], b: pts[i + 1], level, power: power * taper, t0: times[i], t1: times[i + 1] });
        }
        let rec = PathRec {
            heading: (b.y - a.y).atan2(b.x - a.x),
            pts,
            times,
            power,
            span,
        };
        if (level as usize) < paths.len() {
            paths[level as usize].push(PathRec {
                pts: rec.pts.clone(),
                times: rec.times.clone(),
                power: rec.power,
                span: rec.span,
                heading: rec.heading,
            });
        }
        rec
    };

    let trunk_n = 72 + (rng.next() * 36.0) as usize;
    let trunk = make_path(cloud, ground, trunk_n, 0, 1.0, 0.0, 1.0, &mut rng, &mut output, &mut paths);

    let fork = |parent: &PathRec, u: f32, level: u8, heading: f32, reach: f32, drop: f32, power: f32, rng: &mut Mulberry32, output: &mut Vec<ChannelSeg>, paths: &mut [Vec<PathRec>; 3]| {
        let j = ((u * (parent.pts.len() - 1) as f32).round() as usize).min(parent.pts.len() - 1);
        let p = parent.pts[j];
        let t = parent.times[j];
        let b = Vec3::new(
            p.x + reach * heading.cos(),
            p.y + reach * heading.sin(),
            (p.z - drop).max(floor_z + 0.04 * (p.z - floor_z)),
        );
        let span = p.distance(b) / height;
        let end = t + (1.0 - t) * (span * (0.88 + 0.67 * rng.next())).min(0.94);
        let segs = ((3.0 + span * (48.0 + 24.0 * rng.next())).ceil() as usize).min(48);
        let _ = make_path(p, b, segs, level, power, t, end, rng, output, paths);
    };

    let axis = if (cloud.x - ground.x).abs() < 1e-4 && (cloud.y - ground.y).abs() < 1e-4 {
        TAU * rng.next()
    } else {
        trunk.heading
    };
    let side = if rng.next() < 0.5 { 1.0 } else { -1.0 };
    for i in 0..4 {
        let u = 0.082 + 0.145 * i as f32 + 0.103 * rng.next();
        let heading = axis + if i % 2 == 0 { 0.0 } else { PI } + side * (rng.next() - 0.5) * 1.48;
        let reach = height * if i < 2 { 0.36 + 0.32 * rng.next() } else { 0.115 + 0.21 * rng.next() };
        let drop = height * (1.0 - u) * if i == 0 { 0.12 + 0.18 * rng.next() } else { 0.29 + 0.48 * rng.next() };
        fork(&trunk, u, 1, heading, reach, drop, 0.77 + 0.23 * rng.next(), &mut rng, &mut output, &mut paths);
    }
    for _ in 0..7 {
        let u = 0.096 + 0.84 * rng.next();
        fork(
            &trunk,
            u,
            1,
            rng.next() * TAU,
            height * (0.028 + 0.128 * rng.next()),
            height * (1.0 - u) * (0.064 + 0.186 * rng.next()),
            0.36 + 0.44 * rng.next(),
            &mut rng,
            &mut output,
            &mut paths,
        );
    }
    for level in 2u8..=3u8 {
        let parents: Vec<(Vec<Vec3>, Vec<f32>, f32, f32, f32)> = paths[(level - 1) as usize]
            .iter()
            .map(|p| (p.pts.clone(), p.times.clone(), p.power, p.span, p.heading))
            .collect();
        for (pts, times, pwr, span, hd) in parents {
            let pr = PathRec { pts, times, power: pwr, span, heading: hd };
            let n = (pr.span / height * if level == 2 { 4.0 } else { 2.5 } + rng.next()) as usize;
            for _ in 0..n {
                if output.len() >= max_segs {
                    break;
                }
                let heading = pr.heading + (if rng.next() < 0.5 { -1.0 } else { 1.0 }) * (0.46 + rng.next() * 1.14);
                fork(
                    &pr,
                    0.1 + rng.next() * 0.64,
                    level,
                    heading,
                    pr.span * (0.068 + 0.26 * rng.next()),
                    pr.span * (0.08 + 0.28 * rng.next()),
                    pr.power * (0.5 + 0.32 * rng.next()),
                    &mut rng,
                    &mut output,
                    &mut paths,
                );
            }
        }
    }
    output
}

/// Build a deterministic `MeshData` for a full lightning bolt with segments sorted by leader arrival time `t0`,
/// plus a table of `(t0, cumulative_index_count)` so the advancing stepped leader can be drawn by slicing
/// `index_count` without re-uploading vertices.
pub fn lightning_mesh_timed(segs: &[ChannelSeg], base_radius: f32) -> (MeshData, Vec<(f32, u32)>) {
    let mut sorted = segs.to_vec();
    sorted.sort_by(|a, b| a.t0.partial_cmp(&b.t0).unwrap_or(std::cmp::Ordering::Equal));
    let mut v = Vec::new();
    let mut idx = Vec::new();
    let mut steps = Vec::with_capacity(sorted.len());
    let sides = 4usize;
    let r0 = base_radius.max(0.005);
    for seg in &sorted {
        let d = seg.b - seg.a;
        let len = d.length();
        if len < 1e-5 {
            continue;
        }
        let dir = d / len;
        let ref_v = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let u_ax = dir.cross(ref_v).normalize();
        let v_ax = dir.cross(u_ax);
        let level_scale = match seg.level {
            0 => 1.0,
            1 => 0.55,
            2 => 0.32,
            _ => 0.20,
        };
        let rad = r0 * level_scale * (0.45 + 0.55 * seg.power.clamp(0.0, 1.0));
        let base_v = v.len() as u32;
        for end_i in 0..2 {
            let c = if end_i == 0 { seg.a } else { seg.b };
            let r = if end_i == 0 { rad } else { rad * 0.85 };
            for s in 0..sides {
                let ang = TAU * s as f32 / sides as f32;
                let n = u_ax * ang.cos() + v_ax * ang.sin();
                let pos = c + n * r;
                v.push(Vertex {
                    pos: pos.to_array(),
                    nrm: n.to_array(),
                    uv: [s as f32 / sides as f32, end_i as f32],
                    gen: [0.0; 3],
                    opos: pos.to_array(),
                });
            }
        }
        for s in 0..sides {
            let s1 = (s + 1) % sides;
            let a0 = base_v + s as u32;
            let a1 = base_v + s1 as u32;
            let b0 = base_v + sides as u32 + s as u32;
            let b1 = base_v + sides as u32 + s1 as u32;
            idx.extend_from_slice(&[a0, a1, b1, a0, b1, b0]);
        }
        steps.push((seg.t0, idx.len() as u32));
    }
    (MeshData { v, i: idx }, steps)
}

/// Number of indices to draw for a timed lightning mesh at `leader_progress` in [0, 1].
pub fn lightning_index_count(steps: &[(f32, u32)], leader_progress: f32) -> u32 {
    if steps.is_empty() || leader_progress <= 0.0 {
        return 0;
    }
    if leader_progress >= 1.0 {
        return steps.last().map(|x| x.1).unwrap_or(0);
    }
    let pos = steps.partition_point(|&(t0, _)| t0 <= leader_progress);
    if pos == 0 { 0 } else { steps[pos - 1].1 }
}

// ============================================================================
// 4b. FAST 2D XY BVH FOR VERTICAL PRECIPITATION COLUMN QUERIES
// ============================================================================

struct ColNode {
    lo: [f32; 2],
    hi: [f32; 2],
    /// If `count > 0`, leaf starting at `left`; otherwise internal with children `left` and `left + 1`.
    left: u32,
    count: u32,
}

/// Lightweight XY bounding-volume hierarchy over world-space scene triangles for fast roof/ground queries.
pub struct ColumnBvh {
    nodes: Vec<ColNode>,
    tris: Vec<[Vec3; 3]>,
}

impl ColumnBvh {
    pub fn build(mut tris: Vec<[Vec3; 3]>) -> Self {
        let mut nodes = Vec::new();
        if tris.is_empty() {
            return Self { nodes, tris };
        }
        nodes.push(ColNode { lo: [0.0; 2], hi: [0.0; 2], left: 0, count: 0 });
        let n = tris.len();
        Self::build_node(&mut nodes, &mut tris, 0, 0, n);
        Self { nodes, tris }
    }

    fn tri_bounds(t: &[Vec3; 3]) -> ([f32; 2], [f32; 2]) {
        let lo = [t[0].x.min(t[1].x).min(t[2].x), t[0].y.min(t[1].y).min(t[2].y)];
        let hi = [t[0].x.max(t[1].x).max(t[2].x), t[0].y.max(t[1].y).max(t[2].y)];
        (lo, hi)
    }

    fn build_node(nodes: &mut Vec<ColNode>, tris: &mut [[Vec3; 3]], idx: usize, start: usize, end: usize) {
        let mut lo = [f32::MAX; 2];
        let mut hi = [f32::MIN; 2];
        for t in &tris[start..end] {
            let (a, b) = Self::tri_bounds(t);
            lo[0] = lo[0].min(a[0]);
            lo[1] = lo[1].min(a[1]);
            hi[0] = hi[0].max(b[0]);
            hi[1] = hi[1].max(b[1]);
        }
        let count = end - start;
        if count <= 8 {
            nodes[idx] = ColNode { lo, hi, left: start as u32, count: count as u32 };
            return;
        }
        let axis = if (hi[0] - lo[0]) >= (hi[1] - lo[1]) { 0 } else { 1 };
        let mid = start + count / 2;
        tris[start..end].select_nth_unstable_by(mid - start, |a, b| {
            let ca = if axis == 0 { a[0].x + a[1].x + a[2].x } else { a[0].y + a[1].y + a[2].y };
            let cb = if axis == 0 { b[0].x + b[1].x + b[2].x } else { b[0].y + b[1].y + b[2].y };
            ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
        });
        let left_idx = nodes.len();
        nodes.push(ColNode { lo: [0.0; 2], hi: [0.0; 2], left: 0, count: 0 });
        nodes.push(ColNode { lo: [0.0; 2], hi: [0.0; 2], left: 0, count: 0 });
        nodes[idx] = ColNode { lo, hi, left: left_idx as u32, count: 0 };
        Self::build_node(nodes, tris, left_idx, start, mid);
        Self::build_node(nodes, tris, left_idx + 1, mid, end);
    }

    /// Query highest roof (`> eye_z + 0.5`) and highest ground (`<= eye_z + 0.5`) along `(x, y)` within `[z_bot, z_top]`.
    pub fn query(&self, x: f32, y: f32, eye_z: f32, z_top: f32, z_bot: f32) -> (Option<f32>, Option<f32>) {
        if self.nodes.is_empty() {
            return (None, None);
        }
        let mut roof: Option<f32> = None;
        let mut ground: Option<f32> = None;
        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let n = &self.nodes[stack[sp]];
            if x < n.lo[0] || x > n.hi[0] || y < n.lo[1] || y > n.hi[1] {
                continue;
            }
            if n.count > 0 {
                let s = n.left as usize;
                let e = s + n.count as usize;
                for t in &self.tris[s..e] {
                    let (p0, p1, p2) = (t[0], t[1], t[2]);
                    let e1x = p1.x - p0.x;
                    let e1y = p1.y - p0.y;
                    let e2x = p2.x - p0.x;
                    let e2y = p2.y - p0.y;
                    let det = e1x * e2y - e1y * e2x;
                    if det.abs() < 1e-10 {
                        continue;
                    }
                    let inv = 1.0 / det;
                    let dx = x - p0.x;
                    let dy = y - p0.y;
                    let u = (dx * e2y - dy * e2x) * inv;
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let v = (e1x * dy - e1y * dx) * inv;
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let z = p0.z + u * (p1.z - p0.z) + v * (p2.z - p0.z);
                    if z < z_bot || z > z_top {
                        continue;
                    }
                    if z > eye_z + 0.5 {
                        roof = Some(roof.map_or(z, |r| r.max(z)));
                    } else {
                        ground = Some(ground.map_or(z, |g| g.max(z)));
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = n.left as usize;
                stack[sp + 1] = n.left as usize + 1;
                sp += 2;
            }
        }
        (roof, ground)
    }
}

/// Triangulate a branching lightning channel into a 3D prism-tube `MeshData` visible from any angle.
/// `leader_progress` in `(0, 1]` clips the advancing stepped leader; `base_radius` is trunk radius in metres.
#[allow(dead_code)]
pub fn lightning_mesh(segs: &[ChannelSeg], leader_progress: f32, base_radius: f32) -> MeshData {
    let mut v = Vec::new();
    let mut idx = Vec::new();
    let sides = 4usize;
    let r0 = base_radius.max(0.005);
    for seg in segs {
        if seg.t0 > leader_progress {
            continue;
        }
        let b = if seg.t1 > leader_progress && seg.t1 > seg.t0 + 1e-5 {
            let f = ((leader_progress - seg.t0) / (seg.t1 - seg.t0)).clamp(0.0, 1.0);
            seg.a.lerp(seg.b, f)
        } else {
            seg.b
        };
        let d = b - seg.a;
        let len = d.length();
        if len < 1e-5 {
            continue;
        }
        let dir = d / len;
        let ref_v = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let u_ax = dir.cross(ref_v).normalize();
        let v_ax = dir.cross(u_ax);
        let level_scale = match seg.level {
            0 => 1.0,
            1 => 0.55,
            2 => 0.32,
            _ => 0.20,
        };
        let rad = r0 * level_scale * (0.45 + 0.55 * seg.power.clamp(0.0, 1.0));
        let base_v = v.len() as u32;
        for end_i in 0..2 {
            let c = if end_i == 0 { seg.a } else { b };
            let r = if end_i == 0 { rad } else { rad * 0.85 };
            for s in 0..sides {
                let ang = TAU * s as f32 / sides as f32;
                let n = u_ax * ang.cos() + v_ax * ang.sin();
                let pos = c + n * r;
                v.push(Vertex {
                    pos: pos.to_array(),
                    nrm: n.to_array(),
                    uv: [s as f32 / sides as f32, end_i as f32],
                    gen: [0.0; 3],
                    opos: pos.to_array(),
                });
            }
        }
        for s in 0..sides {
            let s1 = (s + 1) % sides;
            let a0 = base_v + s as u32;
            let a1 = base_v + s1 as u32;
            let b0 = base_v + sides as u32 + s as u32;
            let b1 = base_v + sides as u32 + s1 as u32;
            idx.extend_from_slice(&[a0, a1, b1, a0, b1, b0]);
        }
    }
    MeshData { v, i: idx }
}

// ============================================================================
// 5. PRECIPITATION V2 (precipitation-core.js + BVH ground/roof impacts)
// ============================================================================

/// Procedural precipitation configuration (rain and/or snow, wind advection, BVH impacts).
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct PrecipSpec {
    /// Rain intensity in [0, 1].
    #[serde(default)]
    pub rain: f32,
    /// Snow intensity in [0, 1].
    #[serde(default)]
    pub snow: f32,
    /// Horizontal wind velocity `[vx, vy]` in m/s (+X east, +Y north).
    #[serde(default)]
    pub wind: [f32; 2],
    /// Gust factor in [0, 2].
    #[serde(default = "d_gust_one")]
    pub gust: f32,
    /// Deterministic seed.
    #[serde(default = "d_seed_one")]
    pub seed: u32,
    /// Particle budget preset: "low" | "medium" | "high" (or override `count`).
    #[serde(default = "d_precip_quality")]
    pub quality: String,
    /// Optional explicit rain + snow particle count override.
    #[serde(default)]
    pub count: Option<u32>,
    /// Horizontal half-width of camera-anchored volume (m).
    #[serde(default = "d_precip_radius")]
    pub radius: f32,
    /// Distance above camera eye (m).
    #[serde(default = "d_precip_above")]
    pub above: f32,
    /// Distance below camera eye (m).
    #[serde(default = "d_precip_below")]
    pub below: f32,
    /// Shutter exposure duration in seconds controlling rain streak length (default 0.015).
    #[serde(default = "d_precip_exposure")]
    pub exposure: f32,
    /// Optional `[min, max]` drop diameters in metres (within 0.0002..0.006 m); uses Atlas et al. fall speed.
    #[serde(default)]
    pub drop_diameters: Option<[f32; 2]>,
    /// Surface wetness in [0, 1] (wet ground gets impact rings + jets; dry gets jets only).
    #[serde(default = "d_gust_one")]
    pub wetness: f32,
    /// Enable BVH collision with scene geometry (occludes under roofs and places splashes on surfaces).
    #[serde(default = "d_true")]
    pub collide: bool,
    /// Enable ground impact splash rings / snow puffs when colliding.
    #[serde(default = "d_true")]
    pub splashes: bool,
    /// Material name for rain streaks (optional; default translucent wet glass-like).
    #[serde(default)]
    pub mat: Option<String>,
    /// Material name for snowflakes (optional; default bright matte white).
    #[serde(default)]
    pub snow_mat: Option<String>,
}

fn d_gust_one() -> f32 { 1.0 }
fn d_seed_one() -> u32 { 1 }
fn d_precip_quality() -> String { "medium".into() }
fn d_precip_radius() -> f32 { 14.0 }
fn d_precip_above() -> f32 { 10.0 }
fn d_precip_below() -> f32 { 6.0 }
fn d_precip_exposure() -> f32 { 0.015 }
fn d_true() -> bool { true }

impl Default for PrecipSpec {
    fn default() -> Self {
        Self {
            rain: 0.7,
            snow: 0.0,
            wind: [0.0, 0.0],
            gust: 1.0,
            seed: 1,
            quality: d_precip_quality(),
            count: None,
            radius: d_precip_radius(),
            above: d_precip_above(),
            below: d_precip_below(),
            exposure: d_precip_exposure(),
            drop_diameters: None,
            wetness: 0.8,
            collide: true,
            splashes: true,
            mat: None,
            snow_mat: None,
        }
    }
}

/// Output transform matrices for one frame of procedural precipitation.
pub struct PrecipFrame {
    pub rain_mats: Vec<Mat4>,
    pub snow_mats: Vec<Mat4>,
    pub splash_mats: Vec<Mat4>,
}

/// Atlas et al. (1973) terminal fall velocity in m/s for drop diameter in metres.
#[inline]
pub fn atlas_fall_speed(diameter_m: f32) -> f32 {
    (9.65 - 10.3 * (-600.0 * diameter_m.clamp(0.0002, 0.006)).exp()).max(0.5)
}

/// Evaluate deterministic rain, snow, and impact splashes at time `t` around `eye` (+Z up).
/// `roof_and_ground(x, y, z_top, z_bot)` returns `(roof_z_opt, ground_z_opt)` from the scene BVH.
pub fn eval_precipitation<F>(
    spec: &PrecipSpec,
    eye: Vec3,
    t: f32,
    mut query_column: F,
) -> PrecipFrame
where
    F: FnMut(f32, f32, f32, f32) -> (Option<f32>, Option<f32>),
{
    let (base_rain, base_snow) = match spec.quality.as_str() {
        "low" => (480usize, 360usize),
        "high" => (2200usize, 1600usize),
        _ => (1200usize, 900usize),
    };
    let n_rain_max = spec.count.map(|c| c as usize).unwrap_or(base_rain);
    let n_snow_max = spec.count.map(|c| c as usize).unwrap_or(base_snow);
    let rain_amt = spec.rain.clamp(0.0, 1.0);
    let snow_amt = spec.snow.clamp(0.0, 1.0);
    let n_rain = (n_rain_max as f32 * rain_amt).round() as usize;
    let n_snow = (n_snow_max as f32 * snow_amt).round() as usize;

    let radius = spec.radius.max(1.0);
    let width = radius * 2.0;
    let above = spec.above.max(0.5);
    let below = spec.below.max(0.5);
    let height = above + below;
    let exposure = spec.exposure.clamp(0.001, 0.1);
    let gust = spec.gust.clamp(0.0, 2.0);
    let wx = spec.wind[0] * (0.65 + 0.35 * gust);
    let wy = spec.wind[1] * (0.65 + 0.35 * gust);

    let mut rain_mats = Vec::with_capacity(n_rain);
    let mut snow_mats = Vec::with_capacity(n_snow);
    let mut splash_mats = Vec::new();

    // Rain streaks
    for i in 0..n_rain {
        let key = spec.seed ^ (i as u32 + 1).wrapping_mul(0x9e37_79b1);
        let mass = hash_u32(key);
        let (diam, speed) = if let Some([d0, d1]) = spec.drop_diameters {
            let d = d0.clamp(0.0002, 0.006) + (d1.clamp(0.0002, 0.006) - d0.clamp(0.0002, 0.006)).max(0.0) * mass;
            (d, atlas_fall_speed(d))
        } else {
            (0.0016 + 0.0022 * mass, 10.8 + 8.2 * mass)
        };
        let drag = 0.49 + 0.26 * (1.0 - mass);
        let vx = wx * drag;
        let vy = wy * drag;
        let x0 = hash_u32(key.wrapping_add(3)) * width;
        let y0 = hash_u32(key.wrapping_add(7)) * width;
        let z0 = hash_u32(key.wrapping_add(11)) * height;

        let px = eye.x - radius + wrap_pos(x0 + vx * t - (eye.x - radius), width);
        let py = eye.y - radius + wrap_pos(y0 + vy * t - (eye.y - radius), width);
        let pz = eye.z - below + wrap_pos(z0 - speed * t - (eye.z - below), height);

        let mut occluded = false;
        if spec.collide {
            let (roof_z, ground_z) = query_column(px, py, eye.z + above + 20.0, eye.z - below);
            // If a roof sits above this drop (and below sky), drop is sheltered and hidden.
            if let Some(rz) = roof_z {
                if pz < rz {
                    occluded = true;
                }
            }
            if let Some(gz) = ground_z {
                if pz < gz {
                    occluded = true;
                }
                // Deterministic splash ring/jet near impact phase on exposed ground.
                if spec.splashes && roof_z.map_or(true, |rz| (rz - gz).abs() < 0.05) && splash_mats.len() < 160 {
                    let dist_to_ground = pz - gz;
                    if dist_to_ground >= 0.0 && dist_to_ground < speed * 0.055 {
                        let age = 1.0 - dist_to_ground / (speed * 0.055);
                        let ring_r = (0.015 + 0.065 * age) * (0.6 + 0.6 * spec.wetness.clamp(0.0, 1.0));
                        let ring_h = 0.003 + 0.018 * (1.0 - age) * (1.0 - 0.5 * spec.wetness.clamp(0.0, 1.0));
                        splash_mats.push(
                            Mat4::from_translation(Vec3::new(px, py, gz + ring_h * 0.5))
                                * Mat4::from_scale(Vec3::new(ring_r, ring_r, ring_h)),
                        );
                    }
                }
            }
        }
        if occluded {
            continue;
        }
        let vel = Vec3::new(vx, vy, -speed);
        let streak_len = (vel.length() * exposure).clamp(0.03, 0.45);
        let dir = vel.normalize_or_zero();
        // Align unit cylinder (+Z axis) with the velocity vector.
        let rot = glam::Quat::from_rotation_arc(Vec3::Z, -dir);
        let r = (diam * 0.85).clamp(0.0012, 0.006);
        rain_mats.push(Mat4::from_scale_rotation_translation(
            Vec3::new(r, r, streak_len),
            rot,
            Vec3::new(px, py, pz),
        ));
    }

    // Snowflakes
    for i in 0..n_snow {
        let key = spec.seed.wrapping_add(0x55AA_3311) ^ (i as u32 + 1).wrapping_mul(0x9e37_79b1);
        let mass = hash_u32(key);
        let phase = TAU * hash_u32(key.wrapping_add(1));
        let size = 0.009 + 0.018 * mass;
        let speed = 0.68 + 0.97 * mass;
        let drag = 0.77 + 0.22 * hash_u32(key.wrapping_add(2));
        let flutter = 0.35 + 0.25 * mass;
        let vx = wx * drag + (t * 1.7 + phase).sin() * flutter;
        let vy = wy * drag + (t * 1.3 + phase * 1.7).cos() * flutter;
        let x0 = hash_u32(key.wrapping_add(3)) * width;
        let y0 = hash_u32(key.wrapping_add(7)) * width;
        let z0 = hash_u32(key.wrapping_add(11)) * height;

        let px = eye.x - radius + wrap_pos(x0 + wx * drag * t + (t * 1.7 + phase).sin() * 0.28 - (eye.x - radius), width);
        let py = eye.y - radius + wrap_pos(y0 + wy * drag * t + (t * 1.3 + phase * 1.7).cos() * 0.28 - (eye.y - radius), width);
        let pz = eye.z - below + wrap_pos(z0 - speed * t - (eye.z - below), height);
        let _ = (vx, vy);

        if spec.collide {
            let (roof_z, ground_z) = query_column(px, py, eye.z + above + 20.0, eye.z - below);
            if roof_z.is_some_and(|rz| pz < rz) || ground_z.is_some_and(|gz| pz < gz) {
                continue;
            }
        }
        let tumble = glam::Quat::from_euler(glam::EulerRot::XYZ, t * 1.1 + phase, t * 0.8 + phase * 0.7, phase);
        snow_mats.push(Mat4::from_scale_rotation_translation(
            Vec3::new(size, size, size * 0.35),
            tumble,
            Vec3::new(px, py, pz),
        ));
    }

    PrecipFrame { rain_mats, snow_mats, splash_mats }
}

// ============================================================================
// 6. STORM FRONT & UNIFIED WEATHER CONTROLLER (weather.js + storm-front.js)
// ============================================================================

/// Passing storm front configuration (analytic travelling rain band + gust + 2 seeded lightning strikes).
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct StormFrontSpec {
    /// Total passage duration in seconds (8..3600, default 30).
    #[serde(default = "d_sf_dur")]
    pub duration: f32,
    /// Direction of travel in degrees clockwise from +Y north (default 217).
    #[serde(default = "d_sf_dir")]
    pub direction: f32,
    /// Deterministic seed controlling band wave and lightning strike coordinates.
    #[serde(default = "d_seed_one")]
    pub seed: u32,
    /// World XY origin of the storm front (m).
    #[serde(default)]
    pub origin: [f32; 2],
    /// Travel span in metres during the passage (default 3300, min 30).
    #[serde(default = "d_sf_span")]
    pub span: f32,
    /// Simulation time in seconds when the front starts (default 0).
    #[serde(default)]
    pub start: f32,
    /// Enable lightning bolts and cloud flashes during the passage (default true).
    #[serde(default = "d_true")]
    pub flashes: bool,
}

fn d_sf_dur() -> f32 { 30.0 }
fn d_sf_dir() -> f32 { 217.0 }
fn d_sf_span() -> f32 { 3300.0 }

impl Default for StormFrontSpec {
    fn default() -> Self {
        Self {
            duration: d_sf_dur(),
            direction: d_sf_dir(),
            seed: 1,
            origin: [0.0, 0.0],
            span: d_sf_span(),
            start: 0.0,
            flashes: true,
        }
    }
}

/// One scheduled lightning strike event in world space (+Z up).
#[derive(Clone, Copy, Debug)]
pub struct LightningEvent {
    pub id: u32,
    pub time: f32,
    pub ground: Vec3,
    pub cloud: Vec3,
    pub strength: f32,
}

/// Sampled storm-front passage state at `(t, x, y)`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PassageSample {
    pub phase: f32,
    pub progress: f32,
    pub weight: f32,
    pub axis: Vec2,
    pub origin: Vec2,
    pub twist: f32,
    pub scale: f32,
    pub local: f32,
    pub gust: f32,
    pub speed: f32,
    pub wind: Vec2,
    pub band: f32,
    pub rain: f32,
    pub spray: f32,
    pub storm: f32,
    pub clouds: f32,
    pub fog: f32,
    pub travel: f32,
    pub covered_time: f32,
    pub strike: Option<(LightningEvent, StrokeEnvelope)>,
}

impl StormFrontSpec {
    pub fn axis(&self) -> Vec2 {
        let dir = self.direction.rem_euclid(360.0) * PI / 180.0;
        // Clockwise from +Y north: 0 deg = +Y, 90 deg = +X.
        Vec2::new(dir.sin(), dir.cos())
    }

    pub fn twist(&self) -> f32 {
        ((self.seed.wrapping_mul(0x9e37_79b9)) as f64 / 4_294_967_296.0) as f32 * TAU
    }

    pub fn events(&self) -> [LightningEvent; 2] {
        let axis = self.axis();
        let twist = self.twist();
        let dur = self.duration.clamp(8.0, 3600.0);
        let mk = |id: u32, phase: f32, along: f32, cross: f32, height: f32, strength: f32, lean: f32| {
            let gx = self.origin[0] + along * axis.x + cross * axis.y;
            let gy = self.origin[1] + along * axis.y - cross * axis.x;
            // Upper charge pocket leans sideways relative to ground contact.
            let cx = gx - axis.y * lean;
            let cy = gy + axis.x * lean;
            LightningEvent {
                id,
                time: self.start + phase * dur / 30.0,
                ground: Vec3::new(gx, gy, 0.0),
                cloud: Vec3::new(cx, cy, height),
                strength,
            }
        };
        [
            mk(1, 9.56 + 0.31 * twist.sin(), -775.0, 887.0 + 135.0 * twist.cos(), 394.0, 0.97, -87.0),
            mk(2, 16.81 + 0.42 * twist.cos(), -244.0, 614.0 + 82.0 * twist.sin(), 369.0, 1.0, 204.0),
        ]
    }

    pub fn sample(&self, sim_time: f32, x: f32, y: f32) -> PassageSample {
        let dur = self.duration.clamp(8.0, 3600.0);
        let seconds = sim_time - self.start;
        let progress = clamp01(seconds / dur);
        let phase = 30.0 * progress;
        let axis = self.axis();
        let twist = self.twist();
        let scale = 30.0 / self.span.max(30.0);
        let dx = x - self.origin[0];
        let dy = y - self.origin[1];
        let cross = (axis.y * dx - axis.x * dy) * scale;
        let along = (axis.x * dx + axis.y * dy) * scale;
        let local = phase - along + 0.61 * (cross * 0.68 + twist).sin() + 0.24 * (cross * 2.08 - twist).sin();
        let weight = band(0.0, 3.0, 26.0, 30.0, phase);
        let curtain = band(1.0, 3.8, 24.0, 28.0, phase);
        let rain = curtain * band(9.0, 11.8, 18.1, 22.4, local);
        let squall = band(8.35, 10.7, 19.5, 23.0, local);
        let eddy = (local * 2.38 + cross * 1.41 + twist).sin() + 0.46 * (local * 4.8 - cross * 3.1).sin();
        let gust = weight * clamp01(0.8 * band(3.1, 5.0, 5.6, 7.45, local) + squall * (0.7 + 0.23 * eddy));
        let turn = 0.32 * gust * (local * 1.51 - cross * 2.2 + twist).sin();
        let speed = 6.2 + 10.0 * squall + 15.2 * gust - 4.5 * band(6.7, 7.5, 8.0, 8.9, local);
        let cloud = band(2.0, 9.75, 18.8, 24.3, phase);
        let wind = Vec2::new(
            0.45 * speed * (axis.x * turn.cos() - axis.y * turn.sin()),
            0.45 * speed * (axis.y * turn.cos() + axis.x * turn.sin()),
        );
        let travel = (7.0 * (smooth_area(0.0, 3.0, phase) - smooth_area(26.0, 30.0, phase))
            + 14.0 * (smooth_area(4.0, 10.0, phase) - smooth_area(19.0, 25.0, phase)))
            * dur
            / 30.0;
        let covered_time = (smooth_area(0.0, 3.0, phase) - smooth_area(26.0, 30.0, phase)) * dur / 30.0;

        let strike = if self.flashes {
            let evs = self.events();
            let mut active = None;
            for ev in evs {
                let age = sim_time - ev.time;
                if (-LEADER_TIME..2.4).contains(&age) {
                    active = Some((ev, stroke_at(age, ev.strength, ev.id)));
                }
            }
            active
        } else {
            None
        };

        PassageSample {
            phase,
            progress,
            weight,
            axis,
            origin: Vec2::from(self.origin),
            twist,
            scale,
            local,
            gust,
            speed,
            wind,
            band: curtain,
            rain,
            spray: rain * (0.38 + 0.62 * gust),
            storm: band(4.0, 9.4, 18.0, 23.0, phase),
            clouds: 0.42 + 0.45 * cloud - 0.074 * band(21.0, 24.0, 26.0, 30.0, phase),
            fog: 0.012 + 0.028 * cloud + 0.085 * rain + 0.056 * band(19.0, 22.0, 23.0, 27.0, local),
            travel,
            covered_time,
            strike,
        }
    }
}

/// Analytic horizontal wind bend vector `[dx, dy]` for foliage/grass driven by a passing storm front or steady wind.
pub fn wind_bend(pos_xy: Vec2, state: &WeatherState) -> Vec2 {
    if let Some(p) = state.passage {
        if p.weight > 0.001 {
            let rel = (pos_xy - p.origin) * p.scale;
            let side = rel.dot(Vec2::new(p.axis.y, -p.axis.x));
            let local = p.phase - rel.dot(p.axis)
                + 0.61 * (side * 0.68 + p.twist).sin()
                + 0.24 * (side * 2.08 - p.twist).sin();
            let squall = band(8.35, 10.7, 19.5, 23.0, local);
            let eddy = (local * 2.38 + side * 1.41 + p.twist).sin() + 0.46 * (local * 4.8 - side * 3.1).sin();
            let gust = p.weight * clamp01(0.8 * band(3.1, 5.0, 5.6, 7.45, local) + squall * (0.7 + 0.23 * eddy));
            let sway = gust * (0.14 + 0.08 * (state.time * 2.8 + pos_xy.x * 0.7 + pos_xy.y * 0.5).sin());
            return p.axis * sway;
        }
    }
    let spd = state.wind.length();
    if spd < 1e-4 {
        return Vec2::ZERO;
    }
    let dir = state.wind / spd;
    let osc = 0.65 + 0.35 * (state.time * (1.4 + 0.25 * spd) + pos_xy.x * 0.6 + pos_xy.y * 0.45).sin();
    dir * (spd * 0.018 * osc).min(0.45)
}

/// Unified declarative weather block on `world.weather` in `scene.json`.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct WeatherSpec {
    /// Preset: "clear" | "fair" | "cloudy" | "drizzle" | "rain" | "storm" | "snow".
    #[serde(default = "d_weather_preset")]
    pub preset: String,
    /// Deterministic seed driving clouds, precipitation, lightning, and audio.
    #[serde(default = "d_seed_one")]
    pub seed: u32,
    /// Local solar starting hour [0, 24) (default 17.67 = late afternoon).
    #[serde(default = "d_weather_hour")]
    pub hour: f32,
    /// Day of year [1, 365] (default 225).
    #[serde(default = "d_weather_day")]
    pub day: f32,
    /// Latitude in degrees [-90, 90] (default 39).
    #[serde(default = "d_weather_lat")]
    pub latitude: f32,
    /// Clockwise north rotation in degrees (default 0).
    #[serde(default)]
    pub north: f32,
    /// Season: 0 summer, 1 spring, 2 autumn, 3 winter.
    #[serde(default)]
    pub season: u8,
    /// Wind direction in degrees clockwise from +Y north (default 249).
    #[serde(default = "d_weather_dir")]
    pub direction: f32,
    /// Simulation hours elapsed per real second (0 = fixed sun clock, default 0).
    #[serde(default)]
    pub time_scale: f32,
    /// Optional explicit overrides over the preset.
    #[serde(default)]
    pub clouds: Option<f32>,
    #[serde(default)]
    pub wind_speed: Option<f32>,
    #[serde(default)]
    pub rain: Option<f32>,
    #[serde(default)]
    pub snow: Option<f32>,
    #[serde(default)]
    pub fog: Option<f32>,
    #[serde(default)]
    pub storm: Option<f32>,
    #[serde(default)]
    pub rainbow: Option<f32>,
    /// Optional travelling storm front passage.
    #[serde(default)]
    pub storm_front: Option<StormFrontSpec>,
    /// Ground elevation for analytic exponential aerial fog (m, Z-up).
    #[serde(default)]
    pub ground_z: f32,
    /// Automatically drive `world.sky` clouds + solar/lunar position (default true).
    #[serde(default = "d_true")]
    pub drive_sky: bool,
    /// Automatically drive analytic exponential aerial perspective (default true).
    #[serde(default = "d_true")]
    pub drive_air: bool,
    /// Automatically spawn camera-anchored precipitation when rain/snow > 0 (default true).
    #[serde(default = "d_true")]
    pub auto_precip: bool,
    /// Automatically spawn procedural lightning bolts + flash light during storms (default true).
    #[serde(default = "d_true")]
    pub auto_lightning: bool,
    /// Automatically synthesize synced stereo 48 kHz weather + thunder audio during render (default false).
    #[serde(default)]
    pub auto_audio: bool,
    /// Listener roof shelter [0, 1] for auto-generated weather audio.
    #[serde(default)]
    pub audio_shelter: f32,
    /// Volume multiplier for auto-generated weather audio (default 0.85).
    #[serde(default = "d_audio_vol")]
    pub audio_volume: f32,
}

fn d_weather_preset() -> String { "fair".into() }
fn d_weather_hour() -> f32 { 17.0 + 40.0 / 60.0 }
fn d_weather_day() -> f32 { 225.0 }
fn d_weather_lat() -> f32 { 39.0 }
fn d_weather_dir() -> f32 { 249.0 }
fn d_audio_vol() -> f32 { 0.85 }

impl Default for WeatherSpec {
    fn default() -> Self {
        Self {
            preset: d_weather_preset(),
            seed: 1,
            hour: d_weather_hour(),
            day: d_weather_day(),
            latitude: d_weather_lat(),
            north: 0.0,
            season: 0,
            direction: d_weather_dir(),
            time_scale: 0.0,
            clouds: None,
            wind_speed: None,
            rain: None,
            snow: None,
            fog: None,
            storm: None,
            rainbow: None,
            storm_front: None,
            ground_z: 0.0,
            drive_sky: true,
            drive_air: true,
            auto_precip: true,
            auto_lightning: true,
            auto_audio: false,
            audio_shelter: 0.0,
            audio_volume: d_audio_vol(),
        }
    }
}

/// Evaluated deterministic weather state at time `t` and observer position.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct WeatherState {
    pub time: f32,
    pub hour: f32,
    pub day: f32,
    pub season: u8,
    pub clouds: f32,
    pub speed: f32,
    pub wind_norm: f32,
    pub wind: Vec2,
    pub rain: f32,
    pub snow: f32,
    pub fog: f32,
    pub storm: f32,
    pub rainbow: f32,
    pub wetness: f32,
    pub leaf_water: f32,
    pub fabric: f32,
    pub snow_cover: f32,
    pub flow: Vec3,
    pub sun_dir: Vec3,
    pub moon_dir: Vec3,
    pub tint: [f32; 3],
    pub horizon: [f32; 3],
    pub sunlight: f32,
    pub ambient: f32,
    pub night: f32,
    pub sunset: f32,
    pub daylight: f32,
    pub moonlight: f32,
    pub passage: Option<PassageSample>,
    pub strike: Option<(LightningEvent, StrokeEnvelope)>,
    pub charge: f32,
}

fn preset_values(name: &str) -> (f32, f32, f32, f32, f32, f32) {
    // (clouds, wind_speed_ms, rain, fog, snow, storm)
    match name {
        "clear" => (0.04, 3.0, 0.0, 0.0, 0.0, 0.0),
        "cloudy" => (0.76, 6.0, 0.0, 0.08, 0.0, 0.0),
        "drizzle" => (0.88, 5.0, 0.28, 0.22, 0.0, 0.0),
        "rain" => (0.92, 9.0, 0.78, 0.16, 0.0, 0.12),
        "storm" => (0.98, 16.0, 0.95, 0.24, 0.0, 0.92),
        "snow" => (0.86, 5.5, 0.0, 0.20, 0.85, 0.0),
        _ => (0.42, 4.5, 0.0, 0.02, 0.0, 0.0), // "fair"
    }
}

/// Generate deterministic ordinary-storm lightning events within `[0, max_time]` (when no storm_front is active).
pub fn ordinary_storm_events(seed: u32, storm: f32, observer: Vec3, max_time: f32) -> Vec<LightningEvent> {
    if storm < 0.15 || max_time < 0.0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut index = 0u32;
    let mut due = 1.8 + hash_u32(seed.wrapping_add(7)) * 2.7;
    while due <= max_time + LEADER_TIME && index < 64 {
        let k = seed.wrapping_add(11u32.wrapping_mul(index));
        let a = TAU * hash_u32(k.wrapping_add(1));
        let radius = 120.0 + 680.0 * hash_u32(k.wrapping_add(2));
        let gx = observer.x + radius * a.sin();
        let gy = observer.y + radius * a.cos();
        let h = 385.0 + hash_u32(k.wrapping_add(3)) * 197.0;
        let strength = storm * (0.62 + 0.38 * hash_u32(k.wrapping_add(4)));
        let bearing = TAU * hash_u32(k.wrapping_add(5));
        let cx = gx + h * 0.36 * bearing.sin();
        let cy = gy + h * 0.36 * bearing.cos();
        out.push(LightningEvent {
            id: index + 1,
            time: due,
            ground: Vec3::new(gx, gy, 0.0),
            cloud: Vec3::new(cx, cy, h),
            strength,
        });
        index += 1;
        due += 7.0 + hash_u32(seed.wrapping_add(11u32.wrapping_mul(index)).wrapping_add(7)) * 14.0;
    }
    out
}

impl WeatherSpec {
    /// Evaluate deterministic weather state at time `t` (seconds) and `observer` world coordinates (+Z up).
    pub fn evaluate(&self, t: f32, observer: Vec3) -> WeatherState {
        let t = t.max(0.0);
        let (p_clouds, p_speed, p_rain, p_fog, p_snow, p_storm) = preset_values(&self.preset);
        let mut clouds = self.clouds.unwrap_or(p_clouds).clamp(0.0, 1.0);
        let mut speed = self.wind_speed.unwrap_or(p_speed).clamp(0.0, 45.0);
        let mut rain = self.rain.unwrap_or(p_rain).clamp(0.0, 1.0);
        let mut fog = self.fog.unwrap_or(p_fog).clamp(0.0, 1.0);
        let mut snow = self.snow.unwrap_or(p_snow).clamp(0.0, 1.0);
        let mut storm = self.storm.unwrap_or(p_storm).clamp(0.0, 1.0);
        let rainbow = self.rainbow.unwrap_or(0.0).clamp(0.0, 1.0);

        let bearing = self.direction.rem_euclid(360.0) * PI / 180.0;
        let dir_vec = Vec2::new(bearing.sin(), bearing.cos());
        let mut wind = dir_vec * (0.45 * speed);
        let mut flow = Vec3::new(-dir_vec.x * speed * t * 1.531, -dir_vec.y * speed * t * 1.531, -0.038 * speed * t * 0.306);

        let mut passage = None;
        let mut strike: Option<(LightningEvent, StrokeEnvelope)> = None;

        if let Some(ref sf) = self.storm_front {
            let p = sf.sample(t, observer.x, observer.y);
            let w = p.weight;
            speed = speed + (p.speed - speed) * w;
            wind = wind.lerp(p.wind, w);
            rain = rain + (p.rain - rain) * w;
            storm = storm + (p.storm - storm) * w;
            snow *= 1.0 - w;
            clouds = clouds + (p.clouds - clouds) * w;
            fog = fog + (p.fog - fog) * w;
            flow.x -= 1.531 * p.travel * p.axis.x;
            flow.y -= 1.531 * p.travel * p.axis.y;
            strike = p.strike;
            passage = Some(p);
        } else if self.auto_lightning && storm >= 0.15 {
            for ev in ordinary_storm_events(self.seed, storm, observer, t) {
                let age = t - ev.time;
                if (-LEADER_TIME..2.4).contains(&age) {
                    strike = Some((ev, stroke_at(age, ev.strength, ev.id)));
                }
            }
        }

        let charge = strike.map(|(_, s)| s.charge).unwrap_or(0.0);
        let wind_norm = (speed / 7.5).clamp(0.0, 2.0);
        let hour = wrap_pos(self.hour + t * self.time_scale, 24.0);
        let day = 1.0 + wrap_pos(self.day - 1.0 + (self.hour + t * self.time_scale) / 24.0, 365.0);

        let sun_dir = sun_direction(hour, day, self.latitude, self.north);
        let moon_dir = sun_direction(hour + 11.47, day + 172.0, self.latitude, self.north);
        let night = 1.0 - smoothstep(-0.19, 0.051, sun_dir.z);
        let sunset = (1.0 - smoothstep(0.055, 0.52, sun_dir.z)) * smoothstep(-0.175, 0.017, sun_dir.z);
        let daylight = smoothstep(-0.053, 0.104, sun_dir.z);
        let moonlight = smoothstep(-0.01, 0.22, moon_dir.z) * night;
        let overcast = smoothstep(0.52, 0.98, clouds);
        let tint = direct_tint(sun_dir.z);

        let haze = 1.0 - (1.0 - overcast * 0.63) * (1.0 - fog) * (1.0 - 0.59 * rain) * (1.0 - 0.42 * snow);
        let reflect = (1.0 - 0.46 * rain - 0.23 * storm + 0.23 * snow).clamp(0.1, 1.4);
        let light = (1.0 - night) * reflect;
        let tone = light * (0.6 - 0.15 * overcast);
        let horizon = [
            0.009 + light * (0.232 + 0.331 * sunset) * (1.0 - haze) + tone * haze * 0.934,
            0.015 + light * (0.356 + 0.001 * sunset) * (1.0 - haze) + tone * haze,
            0.037 + light * (0.631 - 0.247 * sunset) * (1.0 - haze) + tone * haze * 1.091,
        ];
        let sunlight = daylight * (1.0 - 0.82 * overcast) * (1.0 - 0.88 * rain) * (1.0 - 0.77 * snow) * (1.0 - 0.92 * fog);
        let ambient = 0.065 + 0.51 * (1.0 - night) * (0.82 + 0.18 * daylight) * reflect;

        // Integrated moisture response (wetting faster than drying).
        let wet_ramp = 1.0 - (-t / 6.0).exp();
        let wetness = (p_rain + (rain - p_rain) * wet_ramp).clamp(0.0, 1.0);
        let leaf_water = (wetness * 1.1).clamp(0.0, 1.0);
        let fabric = (wetness * 0.85).clamp(0.0, 1.0);
        let snow_cover = (p_snow + (snow - p_snow) * wet_ramp).clamp(0.0, 1.0);

        WeatherState {
            time: t,
            hour,
            day,
            season: self.season.min(3),
            clouds,
            speed,
            wind_norm,
            wind,
            rain,
            snow,
            fog,
            storm,
            rainbow,
            wetness,
            leaf_water,
            fabric,
            snow_cover,
            flow,
            sun_dir,
            moon_dir,
            tint,
            horizon,
            sunlight,
            ambient,
            night,
            sunset,
            daylight,
            moonlight,
            passage,
            strike,
            charge,
        }
    }

    /// Derive an `AirSpec` from the evaluated weather state (analytic exponential haze).
    pub fn to_air(&self, st: &WeatherState) -> AirSpec {
        AirSpec {
            base: self.ground_z,
            aerosol: 0.000118 + 0.000043 * st.clouds + 0.0006 * st.fog,
            low: 0.00025 * st.clouds + 0.012 * st.fog + 0.0032 * st.rain + 0.0045 * st.snow,
            low_height: 36.0 + 48.0 * st.rain,
            aerosol_height: 1350.0,
            horizon: st.horizon,
            wet_ext: 0.0014 * st.rain + 0.0022 * st.snow,
        }
    }

    /// Derive a `SkyClouds` layer from the evaluated weather state.
    pub fn to_sky_clouds(&self, st: &WeatherState) -> SkyClouds {
        let (flash_pos, flash_return, flash_afterglow) = match st.strike {
            Some((ev, env)) => (Some(ev.cloud.to_array()), env.return_stroke, env.afterglow),
            None => (None, 0.0, 0.0),
        };
        SkyClouds {
            coverage: st.clouds,
            seed: self.seed,
            flow: st.flow.to_array(),
            base_height: 380.0,
            depth: 478.0,
            rainfall: st.rain,
            snowfall: st.snow,
            rainbow: st.rainbow,
            cirrus: 0.35 * (1.0 - 0.5 * st.storm),
            steps: 20,
            flash_pos,
            flash_charge: st.charge,
            flash_return,
            flash_afterglow,
            moon_dir: Some(st.moon_dir.to_array()),
        }
    }

    /// Derive a `PrecipSpec` from the evaluated weather state.
    pub fn to_precip(&self, st: &WeatherState) -> PrecipSpec {
        PrecipSpec {
            rain: st.rain,
            snow: st.snow,
            wind: st.wind.to_array(),
            gust: st.passage.map(|p| 0.5 + 1.5 * p.gust).unwrap_or(st.wind_norm),
            seed: self.seed,
            wetness: st.wetness,
            ..Default::default()
        }
    }

    /// Derive instantaneous `WeatherAudioState` for the procedural stereo audio mixer.
    pub fn to_audio_state(&self, st: &WeatherState, cam_right: Vec3) -> WeatherAudioState {
        let (gust, wind_pan) = if let Some(p) = st.passage {
            let pan = (p.axis.x * cam_right.x + p.axis.y * cam_right.y).clamp(-1.0, 1.0);
            (p.gust, pan)
        } else {
            let spd = st.wind.length();
            let pan = if spd > 1e-4 {
                ((st.wind.x * cam_right.x + st.wind.y * cam_right.y) / spd).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            ((st.wind_norm * 0.35).clamp(0.0, 1.0), pan)
        };
        WeatherAudioState {
            rain: st.rain,
            wind: (st.wind_norm * 0.5).clamp(0.0, 1.0),
            storm: st.storm,
            snow: st.snow,
            shelter: self.audio_shelter.clamp(0.0, 1.0),
            drips: None,
            gutter: None,
            season: st.season,
            wind_pan,
            gust,
        }
    }

    /// Collect all thunder strike events over `[0, duration_sec]` relative to `listener` and `right`.
    pub fn collect_thunder_strikes(&self, duration_sec: f32, listener: Vec3, right: Vec3) -> Vec<ThunderStrike> {
        let events: Vec<LightningEvent> = if let Some(ref sf) = self.storm_front {
            if sf.flashes { sf.events().to_vec() } else { Vec::new() }
        } else if self.auto_lightning {
            let st0 = self.evaluate(0.0, listener);
            ordinary_storm_events(self.seed, st0.storm, listener, duration_sec)
        } else {
            Vec::new()
        };
        events
            .into_iter()
            .filter(|ev| ev.time >= 0.0 && ev.time <= duration_sec)
            .map(|ev| {
                // Place acoustic crack at listener height along the strike's vertical axis.
                let z_src = listener.z.clamp(ev.ground.z, ev.cloud.z);
                ThunderStrike::from_world(
                    ev.time,
                    [ev.ground.x, ev.ground.y, z_src],
                    listener.to_array(),
                    right.to_array(),
                    ev.strength,
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solar_noon_is_high_and_morning_is_east() {
        let noon = sun_direction(12.0, 172.0, 39.0, 0.0);
        assert!(noon.z > 0.9, "summer noon should be high: {noon:?}");
        assert!(noon.y < 0.0, "northern hemisphere noon sun is south (-Y): {noon:?}");
        let morning = sun_direction(7.0, 172.0, 39.0, 0.0);
        assert!(morning.x > 0.5, "morning sun should be east (+X): {morning:?}");
        assert!(morning.z > 0.0);
        let midnight = sun_direction(0.0, 172.0, 39.0, 0.0);
        assert!(midnight.z < 0.0, "midnight sun should be below horizon: {midnight:?}");
    }

    #[test]
    fn layer_path_is_continuous_at_horizontal() {
        let horiz = layer_path(1000.0, 10.0, 10.0, 0.0, 100.0);
        let slight_up = layer_path(1000.0, 10.0, 10.0001, 0.0, 100.0);
        let slight_dn = layer_path(1000.0, 10.0, 9.9999, 0.0, 100.0);
        assert!((horiz - slight_up).abs() < 1e-2);
        assert!((horiz - slight_dn).abs() < 1e-2);
        assert!(horiz.is_finite() && horiz > 0.0);
    }

    #[test]
    fn lightning_channel_and_mesh_are_deterministic() {
        let segs = build_lightning_channel(Vec3::new(0.0, 0.0, 120.0), Vec3::new(0.0, 0.0, 0.0), 42, 1, 800);
        let segs2 = build_lightning_channel(Vec3::new(0.0, 0.0, 120.0), Vec3::new(0.0, 0.0, 0.0), 42, 1, 800);
        assert_eq!(segs.len(), segs2.len());
        assert!(segs.len() > 100, "expected trunk + branches, got {}", segs.len());
        assert!(segs.iter().any(|s| s.level == 0) && segs.iter().any(|s| s.level >= 2));
        let half = lightning_mesh(&segs, 0.5, 0.15);
        let full = lightning_mesh(&segs, 1.0, 0.15);
        assert!(full.i.len() > half.i.len() && !half.i.is_empty());
        let env_pre = stroke_at(-0.05, 1.0, 0);
        let env_hit = stroke_at(0.01, 1.0, 0);
        assert!(env_pre.leader > 0.0 && env_pre.return_stroke == 0.0);
        assert!(env_hit.return_stroke > 0.5 && env_hit.charge > 0.5);
    }

    #[test]
    fn precipitation_atlas_speed_and_roof_occlusion() {
        assert!(atlas_fall_speed(0.004) > atlas_fall_speed(0.001));
        let spec = PrecipSpec { rain: 1.0, snow: 0.5, quality: "low".into(), collide: true, ..Default::default() };
        let open = eval_precipitation(&spec, Vec3::new(0.0, 0.0, 2.0), 1.0, |_, _, _, _| (None, Some(0.0)));
        let sheltered = eval_precipitation(&spec, Vec3::new(0.0, 0.0, 2.0), 1.0, |_, _, _, _| (Some(50.0), Some(0.0)));
        assert!(!open.rain_mats.is_empty() && !open.snow_mats.is_empty());
        assert!(sheltered.rain_mats.is_empty() && sheltered.snow_mats.is_empty(), "roof above volume must occlude drops");
    }

    #[test]
    fn storm_front_builds_rain_and_fires_two_strikes() {
        let sf = StormFrontSpec { duration: 30.0, seed: 7, ..Default::default() };
        let evs = sf.events();
        assert!(evs[0].time > 0.0 && evs[1].time > evs[0].time && evs[1].time < 30.0);
        let early = sf.sample(2.0, 0.0, 0.0);
        let mid = sf.sample(14.0, 0.0, 0.0);
        assert!(mid.rain > early.rain, "rain should peak mid-front: mid={} early={}", mid.rain, early.rain);
        let hit = sf.sample(evs[0].time + 0.01, 0.0, 0.0);
        assert!(hit.strike.is_some(), "first lightning strike should be active at event time");
    }

    #[test]
    fn clouds_modify_sky_and_stay_finite() {
        let clear = [0.15, 0.35, 0.75];
        let clouds = SkyClouds { coverage: 0.85, rainbow: 0.8, ..Default::default() };
        let sun = Vec3::new(0.6, 0.0, 0.4).normalize();
        let shaded = shade_sky_clouds(clear, Vec3::new(-0.5, 0.2, 0.5).normalize(), sun, &clouds, 10.0);
        assert!(shaded.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert_ne!(shaded, clear);
    }
}
