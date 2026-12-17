// ---------------------------------------------------------------- common: frame, lights, shadows, sky, noise
struct Fog {
    lo: vec4f,    // xyz minimum corner (world), w minimum density
    hi: vec4f,    // xyz maximum corner, w maximum density
    col: vec4f,   // scattering color, w anisotropy
    p: vec4f,     // x noise scale
};
struct Frame {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    cam_pos: vec4f,   // xyz, w time
    env: vec4f,       // world strength, dawn, HDRI rotation, exposure (stops)
    dawn_col: vec4f,  // dawn color, w bloom
    res: vec4f,       // width, height (internal), ss, light count
    misc: vec4f,      // fog count, fog steps, bloom threshold, frame index
    bounce: vec4f,    // approximate indirect irradiance (rgb)
    cam_bg: vec4f,    // camera-only background (rgb), w enables it
    air0: vec4f,      // analytic exponential air: base_z, aerosol_ext, low_ext, low_scale_h
    air1: vec4f,      // analytic exponential air: horizon_rgb, aerosol_scale_h
    flags: vec4f,     // x transparent film (Cycles: Film > Transparent)
    fogs: array<Fog, 4>,
};
struct Light {
    pos: vec4f,   // xyz, w type (0 point, 1 spot, 2 sun, 3 area)
    dir: vec4f,   // xyz direction (where it points), w radius/size
    col: vec4f,   // rgb intensity, w 1st shadow layer (-1 no shadow)
    spot: vec4f,  // cos(half angle), blend width (or shape/visible for area), used in fog (1/0), shadow resolution
    u_axis: vec4f, // area light X axis + size_x (w = 0: classic mode)
    v_axis: vec4f, // area light Y axis + size_y
};
struct Mat {
    base: vec4f,
    emit: vec4f,
    p0: vec4f,    // roughness, metal, transmission, texture scale
    p1: vec4f,    // bump, wet, box(0/1), plaster(0/1)
    tint: vec4f,  // rgb, w has albedo
    plaster: vec4f,
    f: vec4f,     // has bump, bump is a normal map, has emission tex., has metal/roughness
    flame: vec4f, // flame mask: brightness 0..1, height 0..1
    g: vec4f,     // x alpha test
    x: vec4f,     // x node graph id + 1, y graph bump (m)
    p2: vec4f,    // Principled: ior, coat, coat_rough, sheen
    p3: vec4f,    // Principled: sheen_tint.rgb, aniso
    p4: vec4f,    // Principled: spec_tint.rgb, thin_film (nm)
    p5: vec4f,    // Weather film: rain_skin (0..1), rain_skin_scale (m/uv), 0, 0
};

@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read> lights: array<Light>;
@group(0) @binding(2) var<storage, read> smats: array<mat4x4f>;
@group(0) @binding(3) var shadow_tex: texture_depth_2d_array;
@group(0) @binding(4) var shadow_cmp: sampler_comparison;
@group(0) @binding(5) var env_tex: texture_2d<f32>;
@group(0) @binding(6) var irr_tex: texture_2d<f32>;
@group(0) @binding(7) var lin: sampler;
@group(0) @binding(8) var<storage, read> mats: array<Mat>;
@group(0) @binding(9) var<storage, read> ngp: array<vec4f>;   // animated inputs of the node graphs

const PI: f32 = 3.14159265;

// Rough diffuse (Oren-Nayar "EON": Fujii base + a multiple-scattering lobe that returns the lost energy),
// the Diffuse Roughness model of Cycles/OpenPBR. Returns π·f for albedo `rho`; with sg = 0 it is exactly rho.
// eon_g(μ) = (1/π)∫(s/t)μᵢdωᵢ, least-squares fit in (1-μ) (error < 0.0012); 0.072495 is its mean 2∫g μ dμ.
fn eon_g(mu: f32) -> f32 {
    let u = 1.0 - clamp(mu, 0.0, 1.0);
    return u * (0.070154 + u * (0.414197 - 0.197232 * u));
}
fn eon(rho: vec3f, sg: f32, n: vec3f, v: vec3f, l: vec3f) -> vec3f {
    let mi = clamp(dot(n, l), 0.0, 1.0);
    let mo = clamp(dot(n, v), 0.0, 1.0);
    let s = dot(l, v) - mi * mo;
    let t = select(1.0, max(max(mi, mo), 1e-4), s > 0.0);
    let a = 1.0 / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * sg);
    let b = sg * a;
    let e_avg = a + b * 0.072495;
    let e_o = a + b * eon_g(mo);
    let e_i = a + b * eon_g(mi);
    let rho_ms = rho * rho * e_avg / (vec3f(1.0) - rho * (1.0 - e_avg));
    return rho * max(a + b * s / t, 0.0) + rho_ms * (1.0 - e_o) * (1.0 - e_i) / max(1.0 - e_avg, 1e-4);
}

fn rotz(d: vec3f, a: f32) -> vec3f {
    let c = cos(a); let s = sin(a);
    return vec3f(c * d.x - s * d.y, s * d.x + c * d.y, d.z);
}
fn equirect(d: vec3f) -> vec2f {
    let u = -atan2(d.y, d.x) / (2.0 * PI) + 0.5;
    let v = atan2(d.z, length(d.xy)) / PI + 0.5;
    return vec2f(u, 1.0 - v);
}
// sky radiance in a direction (HDRI × strength, mixed with dawn)
fn sky(d: vec3f) -> vec3f {
    let e = textureSampleLevel(env_tex, lin, equirect(rotz(d, -fr.env.z)), 0.0).rgb;
    return mix(e, fr.dawn_col.rgb, fr.env.y) * fr.env.x;
}
// diffuse sky irradiance at normal n
fn sky_irr(n: vec3f) -> vec3f {
    let e = textureSampleLevel(irr_tex, lin, equirect(rotz(n, -fr.env.z)), 0.0).rgb;
    return mix(e, fr.dawn_col.rgb * PI, fr.env.y) * fr.env.x;
}

// 3D gradient noise + fbm (approximates Blender's Noise Texture: output ~0..1 centered at 0.5)
fn hash3(p: vec3f) -> vec3f {
    var q = vec3f(dot(p, vec3f(127.1, 311.7, 74.7)), dot(p, vec3f(269.5, 183.3, 246.1)), dot(p, vec3f(113.5, 271.9, 124.6)));
    return -1.0 + 2.0 * fract(sin(q) * 43758.5453123);
}
fn gnoise(p: vec3f) -> f32 {
    let i = floor(p); let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = dot(hash3(i + vec3f(0., 0., 0.)), f - vec3f(0., 0., 0.));
    let n100 = dot(hash3(i + vec3f(1., 0., 0.)), f - vec3f(1., 0., 0.));
    let n010 = dot(hash3(i + vec3f(0., 1., 0.)), f - vec3f(0., 1., 0.));
    let n110 = dot(hash3(i + vec3f(1., 1., 0.)), f - vec3f(1., 1., 0.));
    let n001 = dot(hash3(i + vec3f(0., 0., 1.)), f - vec3f(0., 0., 1.));
    let n101 = dot(hash3(i + vec3f(1., 0., 1.)), f - vec3f(1., 0., 1.));
    let n011 = dot(hash3(i + vec3f(0., 1., 1.)), f - vec3f(0., 1., 1.));
    let n111 = dot(hash3(i + vec3f(1., 1., 1.)), f - vec3f(1., 1., 1.));
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y), mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}
fn fbm(p: vec3f, detail: i32) -> f32 {
    var s = 0.0; var a = 1.0; var tot = 0.0; var q = p;
    for (var k = 0; k <= detail; k++) {
        s += a * gnoise(q); tot += a; a *= 0.5; q *= 2.0;
    }
    return clamp(0.5 + 0.75 * s / tot, 0.0, 1.0);
}

// ---------------------------------------------------------------- shadows
fn shadow_layer(l: Light, p: vec3f) -> i32 {
    let base = i32(l.col.w);
    if (base < 0) { return -1; }
    if (u32(l.pos.w) == 0u) {     // point: picks the cube face (+X -X +Y -Y +Z -Z)
        let d = p - l.pos.xyz; let a = abs(d);
        if (a.x >= a.y && a.x >= a.z) { return base + select(1, 0, d.x > 0.0); }
        if (a.y >= a.z) { return base + select(3, 2, d.y > 0.0); }
        return base + select(5, 4, d.z > 0.0);
    }
    return base;
}
fn shadow(l: Light, p: vec3f, n: vec3f) -> f32 {
    let layer = shadow_layer(l, p);
    if (layer < 0) { return 1.0; }
    let lt = u32(l.pos.w);
    let texel = 1.0 / max(l.spot.w, 1.0);
    let dist = length(p - l.pos.xyz);
    var nb = 0.02 + dist * 0.004;
    if (lt == 2u || lt == 4u) { nb = 0.06; }
    let m = smats[layer];
    let c = m * vec4f(p + n * nb, 1.0);
    if (c.w <= 0.0) { return 1.0; }
    let ndc = c.xyz / c.w;
    if (any(abs(ndc.xy) > vec2f(1.0)) || ndc.z > 1.0 || ndc.z < 0.0) { return 1.0; }
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let R = l.dir.w;
    if (lt == 2u || lt == 4u || R < 0.002) {
        let r = clamp(R * 6.0, 1.0, 3.0) * texel;
        var s = 0.0;
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                s += textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2f(f32(x), f32(y)) * r, layer, ndc.z - 0.0004);
            }
        }
        return s / 9.0;
    }
    // PCSS: penumbra from the light size (radius R), like Cycles' soft lights
    let tanhf = 1.0 / max(length(vec3f(m[0].x, m[1].x, m[2].x)), 1e-4);
    let near = clamp(R, 0.004, 0.05);   // = shadow_near() in world.rs
    var far = 150.0;
    if (lt == 0u) { far = 120.0; }
    let zr = c.w;
    let k = R / (2.0 * tanhf);                       // light radius in uv at 1 m
    let rs = clamp(k / max(zr, 0.05), texel, 60.0 * texel);
    let rot = fract(52.9829189 * fract(dot(uv * 4096.0, vec2f(0.06711056, 0.00583715)))) * 6.2831853;
    let cr = cos(rot); let sr = sin(rot);
    var zb = 0.0; var nbk = 0.0;
    for (var i = 0; i < 12; i++) {
        let a = f32(i) * 2.39996323; let rr = sqrt((f32(i) + 0.5) / 12.0);
        let o = vec2f(cos(a), sin(a)) * rr;
        let q = uv + vec2f(o.x * cr - o.y * sr, o.x * sr + o.y * cr) * rs;
        let d = textureLoad(shadow_tex, vec2i(clamp(q, vec2f(0.0), vec2f(0.9999)) * l.spot.w), layer, 0);
        if (d < ndc.z - 0.0004) {
            zb += near / max(1.0 - d * (far - near) / far, 1e-5);
            nbk += 1.0;
        }
    }
    if (nbk < 0.5) { return 1.0; }
    zb /= nbk;
    let rf = clamp(k * max(zr - zb, 0.0) / max(zb * zr, 1e-4), texel, 60.0 * texel);
    var s = 0.0;
    for (var i = 0; i < 20; i++) {
        let a = f32(i) * 2.39996323 + 1.0; let rr = sqrt((f32(i) + 0.5) / 20.0);
        let o = vec2f(cos(a), sin(a)) * rr;
        let q = uv + vec2f(o.x * cr - o.y * sr, o.x * sr + o.y * cr) * rf;
        s += textureSampleCompareLevel(shadow_tex, shadow_cmp, q, layer, ndc.z - 0.0004);
    }
    return s / 20.0;
}
// irradiance light `l` delivers at point p (without the N·L term); returns the direction to the light in ld
fn light_irr(l: Light, p: vec3f, ld: ptr<function, vec3f>) -> vec3f {
    let t = u32(l.pos.w);
    if (t == 4u) { *ld = vec3f(0.0, 0.0, 1.0); return vec3f(0.0); }
    if (t == 2u) { *ld = -l.dir.xyz; return l.col.rgb; }
    let d = l.pos.xyz - p;
    let d2 = max(dot(d, d), 1e-4);
    let L = d * inverseSqrt(d2);
    *ld = L;
    // Blender 4+ "soft falloff": 1/(d²+r²) (sphere/disc of radius r); area = disc of the same area
    var rr = l.dir.w * l.dir.w;
    if (t == 3u) { rr = rr / 3.14159265; }
    var k = 1.0 / (d2 + rr);
    if (t == 1u) {
        let ca = dot(-L, l.dir.xyz);
        k *= smoothstep(0.0, 1.0, (ca - l.spot.x) / max(l.spot.y, 1e-4));
    } else if (t == 3u) {
        k *= max(dot(-L, l.dir.xyz), 0.0);
    }
    return l.col.rgb * k;
}

// single-sample shadow (fog: the raymarch already smooths it)
fn shadow1(l: Light, p: vec3f) -> f32 {
    let layer = shadow_layer(l, p);
    if (layer < 0) { return 1.0; }
    let c = smats[layer] * vec4f(p, 1.0);
    if (c.w <= 0.0) { return 1.0; }
    let ndc = c.xyz / c.w;
    if (any(abs(ndc.xy) > vec2f(1.0)) || ndc.z > 1.0 || ndc.z < 0.0) { return 1.0; }
    return textureSampleCompareLevel(shadow_tex, shadow_cmp, vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5), layer, ndc.z - 0.001);
}

// point on a face of some fog box (up to 4 mm), inside the face rectangle
fn on_fog_border(p: vec3f) -> bool {
    let e = 0.004;
    for (var k = 0u; k < u32(fr.misc.x); k++) {
        let lo = fr.fogs[k].lo.xyz; let hi = fr.fogs[k].hi.xyz;
        if (any(p < lo - vec3f(e)) || any(p > hi + vec3f(e))) { continue; }
        let d = min(abs(p - lo), abs(hi - p));
        if (min(d.x, min(d.y, d.z)) < e) { return true; }
    }
    return false;
}

// sky visibility (0..1) from the occlusion maps (type-4 lights), weighted by the normal
fn sky_vis(p: vec3f, n: vec3f) -> f32 {
    var sw = 0.0; var sv = 0.0;
    for (var k = 0u; k < u32(fr.res.w); k++) {
        let l = lights[k];
        if (u32(l.pos.w) != 4u) { continue; }
        let w = max(dot(n, -l.dir.xyz), 0.0) + 0.15;
        sv += w * shadow(l, p, n); sw += w;
    }
    if (sw <= 0.0) { return 1.0; }
    return sv / sw;
}

// Analytic exponential aerial perspective over a straight segment (AllWeatherJS air.js, Z-up).
fn air_layer_path(dist: f32, z0: f32, z1: f32, base: f32, height: f32) -> f32 {
    if (dist <= 0.0 || height <= 1e-4) { return 0.0; }
    let span = abs(z1 - z0) / height;
    let dens = exp(min((base - min(z0, z1)) / height, 5.0));
    let fac = select(1.0 - 0.5 * span, (1.0 - exp(-span)) / span, span > 1e-5);
    return dist * dens * fac;
}

fn apply_air(col: vec3f, ro: vec3f, p: vec3f) -> vec3f {
    if (fr.air0.y <= 0.0 && fr.air0.z <= 0.0) { return col; }
    let dist = length(p - ro);
    let tau = fr.air0.y * air_layer_path(dist, ro.z, p.z, fr.air0.x, max(fr.air1.w, 10.0))
            + fr.air0.z * air_layer_path(dist, ro.z, p.z, fr.air0.x, max(fr.air0.w, 1.0));
    let tr = exp(-tau);
    return mix(fr.air1.rgb, col, tr);
}

// Dielectric water film and seeded capillary microdroplets (AllWeatherJS rain-skin.js).
fn aw_fresnel(cosine: f32) -> f32 {
    let s = 1.0 - clamp(cosine, 0.0, 1.0);
    return 0.0204 + 0.9796 * s * s * s * s * s;
}
fn aw_cell(p: vec2f) -> vec3f {
    var a = fract(vec3f(p.x, p.y, p.x) * vec3f(0.1031, 0.103, 0.0973));
    a += vec3f(dot(a, a.yxz + vec3f(33.33)));
    return fract((a.xxy + a.yzz) * a.zyx);
}
fn aw_cap(coord: vec2f, width: f32, water: f32) -> vec3f {
    let seed = aw_cell(floor(coord));
    var p = fract(coord) - vec2f(0.5) - (seed.xy - vec2f(0.5)) * (0.76 - 0.38 * seed.z);
    let size = (0.051 + 0.194 * seed.z * seed.z * seed.z) * (0.43 + 0.57 * sqrt(water));
    p.x += 0.097 * p.y * (seed.y - 0.5);
    p.y *= 0.87 + 0.28 * seed.x;
    let disc = p / size;
    let d = length(disc);
    let aa = clamp(0.54 * width / size, 0.009, 0.87);
    let cov = fract(5.41 * seed.z + seed.x * 1.711);
    var mask = (1.0 - smoothstep(1.0 - aa, 1.0 + aa, d)) * smoothstep(0.0, 0.146, water - 1.42 * cov);
    mask *= 1.0 - smoothstep(0.86, 2.1, width / size);
    return vec3f(disc, mask);
}
fn aw_bead_light(base: vec3f, n: vec3f, view: vec3f, up: vec3f, light_dir: vec3f, sun_col: vec3f, sky_col: vec3f) -> vec3f {
    let facing = clamp(dot(n, view), 0.0, 1.0);
    let r = reflect(-view, n);
    let zenith = dot(r, up);
    let from_sun = clamp(dot(r, light_dir), 0.0, 1.0);
    let fresnel = aw_fresnel(facing);
    let bright = smoothstep(0.04, 0.69, zenith);
    let highlight = pow(from_sun, 148.0);
    let arch = pow(max(0.0, zenith), 7.0);
    let focus = pow(max(0.0, -zenith), 7.0) * (1.0 - fresnel);
    let interior = base * (0.26 + 0.73 * facing + 1.94 * focus) + sky_col * (0.119 * focus);
    let mirror = sky_col * (0.058 + bright * 1.04 + arch * 3.1);
    return mix(interior, mirror, fresnel) + sky_col * (0.38 * arch) + sun_col * (1.71 * highlight + 0.054 * bright * from_sun);
}
