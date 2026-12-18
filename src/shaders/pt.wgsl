// ---------------------------------------------------------------- path tracer ("path" engine, like Cycles)
// BVH built on the CPU, one ray per pixel per sample, bounces up to `max_bounces`, lights by direct sampling
// (NEE) and sky/emission through the BSDF. Deterministic: the generator is a hash of (pixel, sample, frame).
struct Fog {
    lo: vec4f,    // xyz minimum corner (world), w minimum density
    hi: vec4f,    // xyz maximum corner, w maximum density
    col: vec4f,   // scattering color (albedo), w HG anisotropy
    p: vec4f,     // x noise scale, yzw volumetric emission
};
struct U {
    cam_to_world: mat4x4f,
    cam: vec4f,     // tan(half fov x), tan(half fov y), lens radius (m), focus distance (m)
    res: vec4f,     // width, height, total sample count, light count
    env: vec4f,     // world strength, dawn, HDRI rotation, w = 1 if there is a 2D environment CDF
    dawn: vec4f,    // dawn color, w number of fog/volume boxes
    cam_bg: vec4f,  // camera-only background (rgb), w enables it
    prm: vec4f,     // max bounces, transparent film, seed (frame), indirect brightness clamp (0 = none)
    prm2: vec4f,    // BVH node count, triangle count, time (s), outline width (px)
    mb0: vec4f,     // motion blur: eye at shutter open, w = 1 enables it
    mb1: vec4f,     // target at shutter open, w = shutter duration (s)
    mb2: vec4f,     // eye at shutter close
    mb3: vec4f,     // target at shutter close
    ink: vec4f,     // ink outline: color, w = threshold (0 = no outline)
    fogs: array<Fog, 4>,
    proj: vec4f,    // camera: x = 0 pinhole, 1 equirectangular, 2 equidistant fisheye; y = fisheye half fov (rad); z = outline boil (px), w = boil step
    air0: vec4f,    // analytic exponential air: base_z, aerosol_ext, low_ext, low_scale_h
    air1: vec4f,    // analytic exponential air: horizon_rgb, aerosol_scale_h
};
struct Pass { base: u32, count: u32, _a: u32, _b: u32 };
struct Node { lo: vec3f, a: u32, hi: vec3f, b: u32 };   // b > 0: leaf (a = 1st triangle, b = count); else a = left child
struct Att {
    n0: vec4f, n1: vec4f, n2: vec4f,   // normal (world) + u
    v: vec4f,                          // v0 v1 v2, material
    o0: vec4f, o1: vec4f, o2: vec4f,   // object-space position + (flags, object emission, -)
    on: vec4f,                         // geometric normal in object space
    x: vec4f,                          // object index (AOV), -, -, -
    g0: vec4f, g1: vec4f, g2: vec4f,   // "generated" coordinate of each vertex (material nodes)
};
struct Lay { l: vec4i, s: vec4i };   // l: color layer, extra (emission or metal/rough), bump; s: sRGB of each
struct Light { pos: vec4f, dir: vec4f, col: vec4f, spot: vec4f, u_axis: vec4f, v_axis: vec4f };
struct Mat {
    base: vec4f, emit: vec4f, p0: vec4f, p1: vec4f, tint: vec4f, plaster: vec4f, f: vec4f, flame: vec4f, g: vec4f, x: vec4f,
    p2: vec4f, p3: vec4f, p4: vec4f, p5: vec4f,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> tpos: array<vec4f>;
@group(0) @binding(3) var<storage, read> tatt: array<Att>;
@group(0) @binding(21) var<storage, read> tdel: array<vec4f>;
@group(0) @binding(22) var<storage, read> ngp: array<vec4f>;    // animated inputs of the node graphs
@group(0) @binding(23) var<storage, read> env_cdf: array<f32>;  // 2D CDF of the HDRI/sky for importance sampling
@group(0) @binding(24) var<storage, read> em_tris: array<vec4f>; // emissive triangles: [0]=(n, tot_flux), [1..]=(tri, area, cdf, flux)
@group(0) @binding(4) var<storage, read> mats: array<Mat>;
@group(0) @binding(5) var<storage, read> lights: array<Light>;
@group(0) @binding(6) var<storage, read_write> accum: array<vec4f>;
@group(0) @binding(7) var env_tex: texture_2d<f32>;
@group(0) @binding(8) var lin: sampler;
// one array per size class (1024 << c); tex_sN are the same layers read as sRGB (decoded before
// filtering). The layer index is (class << 16) | layer
@group(0) @binding(9) var tex_0: texture_2d_array<f32>;
@group(0) @binding(15) var tex_1: texture_2d_array<f32>;
@group(0) @binding(16) var tex_2: texture_2d_array<f32>;
@group(0) @binding(17) var tex_3: texture_2d_array<f32>;
@group(0) @binding(14) var tex_s0: texture_2d_array<f32>;
@group(0) @binding(18) var tex_s1: texture_2d_array<f32>;
@group(0) @binding(19) var tex_s2: texture_2d_array<f32>;
@group(0) @binding(20) var tex_s3: texture_2d_array<f32>;
@group(0) @binding(10) var<storage, read> layers: array<Lay>;   // per material; -1 = none
@group(0) @binding(11) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var<storage, read_write> aux: array<vec4f>;    // 3 per pixel: albedo+depth, normal, (lum, lum²)
@group(0) @binding(13) var<storage, read_write> aovb: array<vec4f>;   // 6 per pixel: (z, obj+1, mat+1, alpha), (n, ao), (alb, shadow), emit, env, (vx, vy)
@group(1) @binding(0) var<uniform> ps: Pass;
@group(2) @binding(0) var<storage, read> dn_src: array<vec4f>;        // denoiser: color (demodulated) + variance
@group(2) @binding(1) var<storage, read_write> dn_dst: array<vec4f>;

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
const F_CAM: u32 = 1u;
const F_SHADOW: u32 = 2u;
const F_HOLDOUT: u32 = 4u;
const F_SHADOW_CATCHER: u32 = 8u;
const BIG: f32 = 1e30;
const TEX_SIDE: u32 = 1024u;

// ---------------------------------------------------------------- random (PCG)
var<private> rng: u32;
// sample instant in the shutter: 0 = open, 1 = close (the frame)
var<private> r_tau: f32 = 1.0;
// current ray state for the `light_path` node (bits: 1 cam, 2 shadow, 4 diffuse, 8 glossy, 16 singular)
var<private> r_flags: u32 = 1u;
var<private> r_depth: f32 = 0.0;
// vertices of triangle k at the sample instant (q1w = w of the 2nd vertex: 1 = moving)
fn tri_at(k: u32, q0: vec3f, q1: vec4f) -> array<vec3f, 3> {
    var p = array<vec3f, 3>(q0, q1.xyz, tpos[k * 3u + 2u].xyz);
    if (q1.w != 0.0) {
        let s = 1.0 - r_tau;
        p[0] += tdel[k * 3u].xyz * s; p[1] += tdel[k * 3u + 1u].xyz * s; p[2] += tdel[k * 3u + 2u].xyz * s;
    }
    return p;
}
// rotates v by the minimal rotation taking direction a to b (normals of objects rotating during the shutter)
fn rot_to(a: vec3f, b: vec3f, v: vec3f) -> vec3f {
    let c = dot(a, b);
    if (c < -0.999) { return -v; }
    let k = cross(a, b);
    return v * c + cross(k, v) + k * (dot(k, v) / (1.0 + c));
}
fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
fn rnd() -> f32 {
    rng = pcg(rng);
    return f32(rng >> 8u) / 16777216.0;
}

// ---------------------------------------------------------------- sky (same as raster)
fn rotz(d: vec3f, a: f32) -> vec3f {
    let c = cos(a); let s = sin(a);
    return vec3f(c * d.x - s * d.y, s * d.x + c * d.y, d.z);
}
fn equirect(d: vec3f) -> vec2f {
    let uu = -atan2(d.y, d.x) / (2.0 * PI) + 0.5;
    let vv = atan2(d.z, length(d.xy)) / PI + 0.5;
    return vec2f(uu, 1.0 - vv);
}
fn sky(d: vec3f) -> vec3f {
    let e = textureSampleLevel(env_tex, lin, equirect(rotz(d, -u.env.z)), 0.0).rgb;
    return mix(e, u.dawn.rgb, u.env.y) * u.env.x;
}

// Analytic exponential aerial perspective (AllWeatherJS air.js, Z-up).
fn air_layer_path(dist: f32, z0: f32, z1: f32, base: f32, height: f32) -> f32 {
    if (dist <= 0.0 || height <= 1e-4) { return 0.0; }
    let span = abs(z1 - z0) / height;
    let dens = exp(min((base - min(z0, z1)) / height, 5.0));
    let fac = select(1.0 - 0.5 * span, (1.0 - exp(-span)) / span, span > 1e-5);
    return dist * dens * fac;
}

fn apply_pt_air(g: vec2u, col: vec3f, ix: u32) -> vec3f {
    if (u.air0.y <= 0.0 && u.air0.z <= 0.0) { return col; }
    let n = max(aux[ix * 3u + 1u].w, 1.0);
    let dep = aux[ix * 3u].w / n;
    if (dep <= 0.0) { return col; }
    let ndc = vec2f((f32(g.x) + 0.5) / u.res.x * 2.0 - 1.0, 1.0 - (f32(g.y) + 0.5) / u.res.y * 2.0);
    let dc = normalize(vec3f(ndc.x * u.cam.x, ndc.y * u.cam.y, -1.0));
    let ro = (u.cam_to_world * vec4f(0.0, 0.0, 0.0, 1.0)).xyz;
    let rd = normalize((u.cam_to_world * vec4f(dc, 0.0)).xyz);
    let z1 = ro.z + rd.z * dep;
    let tau = u.air0.y * air_layer_path(dep, ro.z, z1, u.air0.x, max(u.air1.w, 10.0))
            + u.air0.z * air_layer_path(dep, ro.z, z1, u.air0.x, max(u.air0.w, 1.0));
    return mix(u.air1.rgb, col, exp(-tau));
}

// Seeded capillary microdroplets (AllWeatherJS rain-skin.js).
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

// ---------------------------------------------------------------- noise (plaster / wet floor), same as raster
fn hash3(p: vec3f) -> vec3f {
    let q = vec3f(dot(p, vec3f(127.1, 311.7, 74.7)), dot(p, vec3f(269.5, 183.3, 246.1)), dot(p, vec3f(113.5, 271.9, 124.6)));
    return -1.0 + 2.0 * fract(sin(q) * 43758.5453123);
}
fn gnoise(p: vec3f) -> f32 {
    let i = floor(p); let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let n000 = dot(hash3(i + vec3f(0., 0., 0.)), f - vec3f(0., 0., 0.));
    let n100 = dot(hash3(i + vec3f(1., 0., 0.)), f - vec3f(1., 0., 0.));
    let n010 = dot(hash3(i + vec3f(0., 1., 0.)), f - vec3f(0., 1., 0.));
    let n110 = dot(hash3(i + vec3f(1., 1., 0.)), f - vec3f(1., 1., 0.));
    let n001 = dot(hash3(i + vec3f(0., 0., 1.)), f - vec3f(0., 0., 1.));
    let n101 = dot(hash3(i + vec3f(1., 0., 1.)), f - vec3f(1., 0., 1.));
    let n011 = dot(hash3(i + vec3f(0., 1., 1.)), f - vec3f(0., 1., 1.));
    let n111 = dot(hash3(i + vec3f(1., 1., 1.)), f - vec3f(1., 1., 1.));
    return mix(mix(mix(n000, n100, w.x), mix(n010, n110, w.x), w.y), mix(mix(n001, n101, w.x), mix(n011, n111, w.x), w.y), w.z);
}
fn fbm(p: vec3f, detail: i32) -> f32 {
    var s = 0.0; var a = 1.0; var tot = 0.0; var q = p;
    for (var k = 0; k <= detail; k++) {
        s += a * gnoise(q); tot += a; a *= 0.5; q *= 2.0;
    }
    return clamp(0.5 + 0.75 * s / tot, 0.0, 1.0);
}

// ---------------------------------------------------------------- BVH traversal
struct Hit { t: f32, tri: u32, b1: f32, b2: f32 };

fn box_t(lo: vec3f, hi: vec3f, ro: vec3f, inv: vec3f, tmax: f32) -> f32 {
    let t0 = (lo - ro) * inv; let t1 = (hi - ro) * inv;
    let tn = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let tf = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    if (tf >= max(tn, 0.0) && tn < tmax) { return max(tn, 0.0); }
    return BIG;
}

// closest (any = false) or any (any = true) with flag `mask`, between tmin and tmax
fn trace(ro: vec3f, rd: vec3f, tmin: f32, tmax: f32, mask: u32, any_hit: bool) -> Hit {
    var h = Hit(tmax, 0xffffffffu, 0.0, 0.0);
    if (u.prm2.x < 1.0) { return h; }
    let inv = 1.0 / select(rd, vec3f(1e-12), abs(rd) < vec3f(1e-12));
    var stack: array<u32, 40>;
    var sp = 0u;
    var ni = 0u;
    if (box_t(nodes[0].lo, nodes[0].hi, ro, inv, h.t) >= BIG) { return h; }
    loop {
        let nd = nodes[ni];
        if (nd.b > 0u) {
            for (var k = nd.a; k < nd.a + nd.b; k++) {
                let q0 = tpos[k * 3u];
                if ((u32(q0.w) & mask) != mask) { continue; }
                let tp = tri_at(k, q0.xyz, tpos[k * 3u + 1u]);
                let p0 = tp[0];
                let e1 = tp[1] - p0; let e2 = tp[2] - p0;
                let pv = cross(rd, e2);
                let det = dot(e1, pv);
                if (abs(det) < 1e-12) { continue; }
                let id = 1.0 / det;
                let tv = ro - p0;
                let b1 = dot(tv, pv) * id;
                if (b1 < 0.0 || b1 > 1.0) { continue; }
                let qv = cross(tv, e1);
                let b2 = dot(rd, qv) * id;
                if (b2 < 0.0 || b1 + b2 > 1.0) { continue; }
                let t = dot(e2, qv) * id;
                if (t > tmin && t < h.t) {
                    h = Hit(t, k, b1, b2);
                    if (any_hit) { return h; }
                }
            }
        } else {
            let l = nd.a; let r = nd.a + 1u;
            let tl = box_t(nodes[l].lo, nodes[l].hi, ro, inv, h.t);
            let tr = box_t(nodes[r].lo, nodes[r].hi, ro, inv, h.t);
            if (tl < BIG && tr < BIG) {
                let near = select(r, l, tl <= tr);
                let far = select(l, r, tl <= tr);
                if (sp < 40u) { stack[sp] = far; sp++; }
                ni = near;
                continue;
            } else if (tl < BIG) {
                ni = l; continue;
            } else if (tr < BIG) {
                ni = r; continue;
            }
        }
        // pop (discard what is already behind the closest hit)
        var found = false;
        while (sp > 0u) {
            sp--;
            let c = stack[sp];
            if (box_t(nodes[c].lo, nodes[c].hi, ro, inv, h.t) < BIG) { ni = c; found = true; break; }
        }
        if (!found) { break; }
    }
    return h;
}

// ---------------------------------------------------------------- surface
struct Surf {
    p: vec3f, n: vec3f, ng: vec3f,
    albedo: vec3f, alpha: f32, rough: f32, metal: f32, transm: f32, sss: f32, dif_rough: f32,
    emission: vec3f, unlit: bool, cut: bool, front: bool, mat: u32, obj: f32,
    ior: f32, coat: f32, coat_rough: f32, sheen: f32, sheen_tint: vec3f, spec_tint: vec3f, aniso: f32, thin_film: f32, dispersion: f32,
    t_dir: vec3f, b_dir: vec3f,
};

// height (0..1) at barycentric coordinate (b1, b2) of the triangle: UV texture, box projection or plaster
fn height_at(a: Att, m: Mat, ly: Lay, b1: f32, b2: f32, kind: u32) -> f32 {
    let b0 = 1.0 - b1 - b2;
    let sc = m.p0.w;
    if (kind == 0u) {
        let uv = (vec2f(a.n0.w, a.v.x) * b0 + vec2f(a.n1.w, a.v.y) * b1 + vec2f(a.n2.w, a.v.z) * b2) * sc;
        return tex(ly.l.z, uv).r;
    }
    let op = a.o0.xyz * b0 + a.o1.xyz * b1 + a.o2.xyz * b2;
    if (kind == 1u) { return box_uv(op * sc, normalize(a.on.xyz), ly.l.z, 0).r; }
    return fbm(op * 60.0, 2);
}

// bump: derives the height along the triangle's two edges (finite difference ~1 texel), solves the gradient
// in the plane and tilts the normal (same strength as raster: height × bump × 0.5 mm / texture scale)
fn bump_normal(n: vec3f, h: Hit, a: Att, m: Mat, ly: Lay, kind: u32, hk: f32, e1: vec3f, e2: vec3f) -> vec3f {
    var s1 = 0.0; var s2 = 0.0;
    let sc = m.p0.w;
    if (kind == 0u) {
        let duv1 = (vec2f(a.n1.w, a.v.y) - vec2f(a.n0.w, a.v.x)) * sc;
        let duv2 = (vec2f(a.n2.w, a.v.z) - vec2f(a.n0.w, a.v.x)) * sc;
        s1 = (1.0 / 1024.0) / max(length(duv1), 1e-6);
        s2 = (1.0 / 1024.0) / max(length(duv2), 1e-6);
    } else {
        let st = select(0.004, 0.0005, kind == 1u) / max(sc, 1e-3);
        s1 = st / max(length(a.o1.xyz - a.o0.xyz), 1e-6);
        s2 = st / max(length(a.o2.xyz - a.o0.xyz), 1e-6);
    }
    s1 = clamp(s1, 1e-5, 0.25); s2 = clamp(s2, 1e-5, 0.25);
    let h0 = height_at(a, m, ly, h.b1, h.b2, kind);
    let g1 = (height_at(a, m, ly, h.b1 + s1, h.b2, kind) - h0) / s1 * hk;   // ∇D · e1
    let g2 = (height_at(a, m, ly, h.b1, h.b2 + s2, kind) - h0) / s2 * hk;   // ∇D · e2
    let a11 = dot(e1, e1); let a12 = dot(e1, e2); let a22 = dot(e2, e2);
    let det = a11 * a22 - a12 * a12;
    if (abs(det) < 1e-20) { return n; }
    let ca = (g1 * a22 - g2 * a12) / det;
    let cb = (g2 * a11 - g1 * a12) / det;
    var gr = ca * e1 + cb * e2;
    gr -= n * dot(gr, n);
    let nn = normalize(n - gr);
    return select(n, nn, all(nn == nn));
}

fn srgb_lin(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}
// color layers store the sRGB bytes (so dark tones survive in 8 bits) and decode after filtering
// mip level of the current surface's texture samples (ray cone; 0 = sharp)
var<private> t_lod: f32;
// ray cone: width at the origin (m) and spread angle (rad), to pick the mip (ray cones)
var<private> cone_w: f32;
var<private> cone_sp: f32;
// t_lod is the level for class 0 (1024²) without clamping; each class above adds one level
fn samp(layer: i32, uv: vec2f, srgb: bool) -> vec4f {
    let c = layer >> 16;
    let k = layer & 0xffff;
    let lod = clamp(t_lod + f32(c), 0.0, 10.0 + f32(c));
    let p = fract(uv);
    if (srgb) {
        switch c {
            case 1: { return textureSampleLevel(tex_s1, lin, p, k, lod); }
            case 2: { return textureSampleLevel(tex_s2, lin, p, k, lod); }
            case 3: { return textureSampleLevel(tex_s3, lin, p, k, lod); }
            default: { return textureSampleLevel(tex_s0, lin, p, k, lod); }
        }
    }
    switch c {
        case 1: { return textureSampleLevel(tex_1, lin, p, k, lod); }
        case 2: { return textureSampleLevel(tex_2, lin, p, k, lod); }
        case 3: { return textureSampleLevel(tex_3, lin, p, k, lod); }
        default: { return textureSampleLevel(tex_0, lin, p, k, lod); }
    }
}
fn tex(layer: i32, uv: vec2f) -> vec4f {
    return samp(layer, uv, false);
}
// mip by cone: texels per meter at the point (from the triangle's UV/world area ratio) × cone width. Without the
// inclination term (minor axis of the footprint): receding floors get a little noise instead of blur
fn cone_lod(w: f32, texel_per_m2: f32) -> f32 {
    if (!(w > 0.0) || !(texel_per_m2 > 0.0)) { return -100.0; }
    let l = 0.5 * log2(texel_per_m2) + log2(w);
    return select(-100.0, clamp(l, -100.0, 20.0), l == l);
}
// color: sRGB layers through the sRGB view, which decodes each texel before filtering (filtering the sRGB bytes darkens
// the blends, especially between mip levels)
fn tex_c(layer: i32, uv: vec2f, srgb: i32) -> vec4f {
    return samp(layer, uv, srgb != 0);
}
fn box_uv(op: vec3f, on: vec3f, layer: i32, srgb: i32) -> vec4f {
    var w = pow(abs(on), vec3f(4.0));
    w = w / max(w.x + w.y + w.z, 1e-4);
    let s = vec3f(select(1.0, -1.0, on.x < 0.0), select(1.0, -1.0, on.y > 0.0), select(1.0, -1.0, on.z > 0.0));
    return tex_c(layer, vec2f(s.x * op.y, -op.z), srgb) * w.x + tex_c(layer, vec2f(s.y * op.x, -op.z), srgb) * w.y + tex_c(layer, vec2f(s.z * op.y, -op.x), srgb) * w.z;
}

// material texture for the `image` node (0 color, 1 emission/extra, 2 bump), already linear
fn n_img(slot: u32, uv: vec2f, lk: u32, c: NCtx) -> vec4f {
    let ly = layers[c.mi];
    var l = ly.l.x; var sr = ly.s.x;
    if (slot == 1u) { l = ly.l.y; sr = ly.s.y; }
    if (slot == 2u) { l = ly.l.z; sr = ly.s.z; }
    if (l < 0) { return vec4f(1.0); }
    // UVs transformed by the graph: no scale estimate, stays at level 0
    let keep = t_lod;
    t_lod = -100.0;
    let r = tex_c(l, uv, sr);
    t_lod = keep;
    return r;
}
// real geometric AO (4 cosine-weighted rays up to `dist` in the BVH)
fn n_ao(c: NCtx, dist: f32) -> f32 {
    let orig = c.wpos + c.ng * 1e-3 * max(1.0, length(c.wpos) * 1e-3);
    var lit = 0.0;
    for (var i = 0; i < 4; i++) {
        let d = cos_dir(c.n);
        let h = trace(orig, d, 1e-4, dist, F_SHADOW, true);
        if (h.tri == 0xffffffffu) { lit += 1.0; }
    }
    return lit * 0.25;
}
// node context at barycentric point (b1, b2) of the triangle
fn nctx(a: Att, b1: f32, b2: f32, p: vec3f, n: vec3f, ng: vec3f, v: vec3f, mi: u32, bf: f32, rlen: f32, td: vec3f, bd: vec3f) -> NCtx {
    let b0 = 1.0 - b1 - b2;
    var c: NCtx;
    c.gen = a.g0.xyz * b0 + a.g1.xyz * b1 + a.g2.xyz * b2;
    c.obj = a.o0.xyz * b0 + a.o1.xyz * b1 + a.o2.xyz * b2;
    c.uv = vec2f(a.n0.w, a.v.x) * b0 + vec2f(a.n1.w, a.v.y) * b1 + vec2f(a.n2.w, a.v.z) * b2;
    c.wpos = p; c.n = n; c.ng = ng; c.v = v; c.t = u.prm2.z - (1.0 - r_tau) * u.mb1.w; c.mi = mi;
    c.duvx = vec2f(0.0); c.duvy = vec2f(0.0);
    c.obj_loc = a.x.yzw; c.obj_id = a.x.x; c.backfacing = bf;
    c.ray_flags = r_flags; c.ray_len = rlen; c.ray_depth = r_depth;
    c.t_dir = td; c.b_dir = bd;
    return c;
}
// bump from the graph's `height` output: 0.5 mm finite differences along the edges, like bump_normal
fn graph_bump(n: vec3f, h: Hit, a: Att, c0: NCtx, gid: u32, hk: f32, e1: vec3f, e2: vec3f) -> vec3f {
    let s1 = clamp(0.0005 / max(length(e1), 1e-6), 1e-5, 0.25);
    let s2 = clamp(0.0005 / max(length(e2), 1e-6), 1e-5, 0.25);
    let h0 = node_height(gid, c0);
    var c1 = nctx(a, h.b1 + s1, h.b2, c0.wpos + e1 * s1, c0.n, c0.ng, c0.v, c0.mi, c0.backfacing, c0.ray_len, c0.t_dir, c0.b_dir);
    var c2 = nctx(a, h.b1, h.b2 + s2, c0.wpos + e2 * s2, c0.n, c0.ng, c0.v, c0.mi, c0.backfacing, c0.ray_len, c0.t_dir, c0.b_dir);
    c1.curv = c0.curv; c2.curv = c0.curv;
    let g1 = (node_height(gid, c1) - h0) / s1 * hk;
    let g2 = (node_height(gid, c2) - h0) / s2 * hk;
    let a11 = dot(e1, e1); let a12 = dot(e1, e2); let a22 = dot(e2, e2);
    let det = a11 * a22 - a12 * a12;
    if (abs(det) < 1e-20) { return n; }
    let ca = (g1 * a22 - g2 * a12) / det;
    let cb = (g2 * a11 - g1 * a12) / det;
    var gr = ca * e1 + cb * e2;
    gr -= n * dot(gr, n);
    let nn = normalize(n - gr);
    return select(n, nn, all(nn == nn));
}

// shade = false: only what shadow rays use (cutout, transmission, color), no bump
fn surface(h: Hit, ro: vec3f, rd: vec3f, shade: bool) -> Surf {
    let k = h.tri;
    let a = tatt[k];
    let b0 = 1.0 - h.b1 - h.b2;
    var s: Surf;
    let q1 = tpos[k * 3u + 1u];
    let tp = tri_at(k, tpos[k * 3u].xyz, q1);
    let p0 = tp[0]; let p1 = tp[1]; let p2 = tp[2];
    s.p = ro + rd * h.t;
    var ng = normalize(cross(p1 - p0, p2 - p0));
    var n = normalize(a.n0.xyz * b0 + a.n1.xyz * h.b1 + a.n2.xyz * h.b2);
    if (q1.w != 0.0) {   // normals stored at shutter close: they follow the face at the sample's instant
        let c0 = tpos[k * 3u].xyz;
        let nc = normalize(cross(q1.xyz - c0, tpos[k * 3u + 2u].xyz - c0));
        n = normalize(rot_to(nc, ng, n));
    }
    if (!(all(n == n))) { n = ng; }
    s.front = dot(ng, rd) < 0.0;
    if (!s.front) { ng = -ng; }
    if (dot(n, ng) < 0.0) { n = -n; }
    s.ng = ng;
    let mi = u32(a.v.w);
    let m = mats[mi];
    let ly = layers[mi];
    s.mat = mi;
    s.obj = a.x.x;
    let sc = m.p0.w;
    let uv = (vec2f(a.n0.w, a.v.x) * b0 + vec2f(a.n1.w, a.v.y) * h.b1 + vec2f(a.n2.w, a.v.z) * h.b2) * sc;
    let op = (a.o0.xyz * b0 + a.o1.xyz * h.b1 + a.o2.xyz * h.b2);
    // mip: cutouts (alpha test) stay at level 0 so thin shapes are not erased
    t_lod = -100.0;
    if (m.g.x <= 0.5) {
        let pa = length(cross(p1 - p0, p2 - p0));
        let cw = cone_w + cone_sp * h.t;
        if (m.p1.z > 0.5) {   // box: object scale from the world/object area ratio
            let po = length(cross(a.o1.xyz - a.o0.xyz, a.o2.xyz - a.o0.xyz));
            let k = sc * f32(TEX_SIDE);
            t_lod = cone_lod(cw, k * k * po / max(pa, 1e-20));
        } else {
            let d1 = (vec2f(a.n1.w, a.v.y) - vec2f(a.n0.w, a.v.x)) * sc;
            let d2 = (vec2f(a.n2.w, a.v.z) - vec2f(a.n0.w, a.v.x)) * sc;
            let ta = abs(d1.x * d2.y - d1.y * d2.x) * f32(TEX_SIDE * TEX_SIDE);
            t_lod = cone_lod(cw, ta / max(pa, 1e-20));
        }
    }
    s.albedo = m.base.rgb;
    s.alpha = m.base.a;
    s.rough = m.p0.x;
    s.metal = m.p0.y;
    s.transm = m.p0.z;
    s.sss = m.g.w;
    s.unlit = m.g.z > 0.5;
    s.ior = m.p2.x;
    s.coat = m.p2.y;
    s.coat_rough = m.p2.z;
    s.sheen = m.p2.w;
    s.sheen_tint = m.p3.xyz;
    s.aniso = m.p3.w;
    s.spec_tint = m.p4.xyz;
    s.thin_film = m.p4.w;
    s.dispersion = m.x.z;
    s.dif_rough = m.x.w;
    let fr_an = frame_of(n);
    s.t_dir = fr_an[0]; s.b_dir = fr_an[1];
    var texc = vec3f(1.0);
    if (m.tint.w > 0.5 && ly.l.x >= 0) {
        var t: vec4f;
        if (m.p1.z > 0.5) { t = box_uv(op * sc, normalize(a.on.xyz), ly.l.x, ly.s.x); } else { t = tex_c(ly.l.x, uv, ly.s.x); }
        texc = t.rgb;
        s.albedo = t.rgb * m.tint.rgb;
        s.alpha *= t.a;
    } else if (m.tint.w > 0.5) {
        s.albedo = m.tint.rgb;
    }
    // material nodes (JSON graph): override the outputs the graph links
    let gid = u32(m.x.x + 0.5);
    var gf = 0u; var gemit = vec3f(0.0);
    var cx: NCtx;
    if (gid > 0u) {
        let e1 = p1 - p0; let e2 = p2 - p0;
        let du1 = vec2f(a.n1.w - a.n0.w, a.v.y - a.v.x);
        let du2 = vec2f(a.n2.w - a.n0.w, a.v.z - a.v.x);
        let det = du1.x * du2.y - du2.x * du1.y;
        var td: vec3f; var bd: vec3f;
        if (abs(det) > 1e-10) {
            let id = 1.0 / det;
            let tr = (e1 * du2.y - e2 * du1.y) * id;
            let br = (e2 * du1.x - e1 * du2.x) * id;
            td = normalize(tr - n * dot(tr, n));
            bd = normalize(br - n * dot(br, n));
        } else {
            let fr_t = frame_of(n);
            td = fr_t[0]; bd = fr_t[1];
        }
        cx = nctx(a, h.b1, h.b2, s.p, n, ng, -rd, mi, select(1.0, 0.0, s.front), h.t, td, bd);
        // curvature from how the vertex normals turn along the triangle's edges (sign from the side seen)
        let kf = select(-1.0, 1.0, s.front);
        cx.curv = kf * 0.5 * (dot(a.n1.xyz - a.n0.xyz, e1) / max(dot(e1, e1), 1e-20) + dot(a.n2.xyz - a.n0.xyz, e2) / max(dot(e2, e2), 1e-20));
        let go = node_graph(gid, cx, NOut(s.albedo, s.alpha, s.rough, s.metal, vec3f(0.0), 0.0, s.transm, n, 0u));
        s.albedo = go.base; s.alpha = go.alpha; s.rough = go.rough; s.metal = go.metal; s.transm = go.transm;
        gf = go.flags; gemit = go.emit;
        if ((gf & NF_NORMAL) != 0u) {
            let nn = normalize(go.normal);
            if (all(nn == nn)) { n = nn; }
        }
    }
    s.cut = false;
    if (m.g.x > 0.5) {
        s.cut = s.alpha < 0.5;
    } else if (s.transm <= 0.0 && s.alpha < 1.0) {
        s.cut = rnd() >= s.alpha;   // partial transparency: the ray passes through with probability 1 - alpha
    }
    if (m.p1.w > 0.5) {   // procedural plaster
        let nz = fbm(op * 3.0, 6);
        let c = m.plaster.rgb;
        s.albedo = mix(c * 0.62, c, smoothstep(0.35, 0.7, nz));
    }
    if (m.p1.y > 0.0) {   // wet floor
        let wn = fbm(op * 0.35, 6);
        let w = clamp((wn - (0.5 - m.p1.y * 0.2)) / max(0.56 - (0.5 - m.p1.y * 0.2), 1e-3), 0.0, 1.0);
        s.rough = mix(0.04, s.rough, w);
        s.albedo = mix(s.albedo, vec3f(0.02), (1.0 - w) * 0.55);
    }
    if (PT_RAIN_SKIN && m.p5.x > 0.0001) {   // rain-skin: dielectric wet film + capillary microdroplets
        let rs_water = clamp(m.p5.x, 0.0, 1.0);
        s.albedo = mix(s.albedo, s.albedo * vec3f(0.72, 0.79, 0.78), rs_water);
        s.rough = mix(s.rough, min(s.rough, 0.08), rs_water * 0.72);
        s.coat = max(s.coat, rs_water * 0.85);
        s.coat_rough = mix(s.coat_rough, 0.02, rs_water);
        if (shade) {
            let rs_scale = max(m.p5.y, 1e-4);
            let uv_raw = vec2f(a.n0.w, a.v.x) * b0 + vec2f(a.n1.w, a.v.y) * h.b1 + vec2f(a.n2.w, a.v.z) * h.b2;
            let chart = uv_raw * rs_scale;
            let width = max(cone_w + cone_sp * h.t, 1e-5) * rs_scale;
            if (width < 0.0034) {
                var cap = aw_cap(chart * 119.0, width * 119.0, rs_water);
                if (width < 0.00127) {
                    let fine = aw_cap(chart * 338.0 + vec2f(0.73, 0.27), width * 338.0, rs_water * 0.7);
                    if (fine.z > cap.z) { cap = fine; }
                }
                if (cap.z > 0.0001) {
                    let duv1 = (vec2f(a.n1.w, a.v.y) - vec2f(a.n0.w, a.v.x)) * rs_scale;
                    let duv2 = (vec2f(a.n2.w, a.v.z) - vec2f(a.n0.w, a.v.x)) * rs_scale;
                    let dd = duv1.x * duv2.y - duv1.y * duv2.x;
                    if (abs(dd) > 1e-12) {
                        let inv_d = 1.0 / dd;
                        let e1_r = p1 - p0; let e2_r = p2 - p0;
                        var tt = (e1_r * duv2.y - e2_r * duv1.y) * inv_d;
                        var bb = (e2_r * duv1.x - e1_r * duv2.x) * inv_d;
                        tt = tt - n * dot(n, tt); bb = bb - n * dot(n, bb);
                        if (dot(tt, tt) > 1e-20 && dot(bb, bb) > 1e-20) {
                            let hh = cap.xy * 0.959;
                            let curved = normalize(n * sqrt(max(0.01, 1.0 - dot(hh, hh))) + normalize(tt) * hh.x + normalize(bb) * hh.y);
                            if (all(curved == curved)) {
                                n = normalize(mix(n, curved, cap.z));
                                s.rough = mix(s.rough, 0.025, cap.z);
                                s.coat = max(s.coat, cap.z);
                            }
                        }
                    }
                }
            }
        }
    }
    if (m.f.w > 0.5 && ly.l.y >= 0) {   // GLB metal/roughness (G, B)
        let mr = tex(ly.l.y, uv);
        s.rough *= mr.g; s.metal *= mr.b;
    }
    s.rough = clamp(s.rough, 0.02, 1.0);
    var ek = m.emit.w;
    if (a.o1.w >= 0.0) { ek = a.o1.w; }
    s.emission = m.emit.rgb * ek;
    if (m.f.z > 0.5 && ly.l.y >= 0) {
        s.emission = tex_c(ly.l.y, uv, ly.s.y).rgb * ek;
    }
    if ((gf & NF_EMIT) != 0u) { s.emission = gemit * ek; }
    if (m.flame.y > 0.0 && a.o2.w > 0.0) {   // painted flame (strength on the object)
        let lum = dot(texc, vec3f(0.2126, 0.7152, 0.0722));
        let zg = a.on.w;
        let mk = clamp((lum - m.flame.x) / (m.flame.y - m.flame.x), 0.0, 1.0) * clamp((zg - m.flame.z) / (m.flame.w - m.flame.z), 0.0, 1.0);
        s.emission += texc * mk * a.o2.w;
    }
    // bump: GLB normal map, height texture (UV or box), procedural plaster or the graph's height output
    if (!shade) { s.n = n; return s; }
    let e1 = p1 - p0; let e2 = p2 - p0;
    if (m.f.x > 0.5 && ly.l.z >= 0 && m.f.y > 0.5) {
        let duv1 = (vec2f(a.n1.w, a.v.y) - vec2f(a.n0.w, a.v.x)) * sc;
        let duv2 = (vec2f(a.n2.w, a.v.z) - vec2f(a.n0.w, a.v.x)) * sc;
        let dd = duv1.x * duv2.y - duv1.y * duv2.x;
        if (abs(dd) > 1e-12) {
            let r = 1.0 / dd;
            var tt = (e1 * duv2.y - e2 * duv1.y) * r;
            var bb = (e2 * duv1.x - e1 * duv2.x) * r;
            tt = tt - n * dot(n, tt); bb = bb - n * dot(n, bb);
            if (dot(tt, tt) > 1e-20 && dot(bb, bb) > 1e-20) {
                let tn = tex(ly.l.z, uv).xyz * 2.0 - 1.0;
                let nn = normalize(normalize(tt) * tn.x * m.p1.x - normalize(bb) * tn.y * m.p1.x + n * max(tn.z, 0.05));
                if (all(nn == nn)) { n = nn; }
            }
        }
    } else if (m.f.x > 0.5 && ly.l.z >= 0) {
        n = bump_normal(n, h, a, m, ly, select(0u, 1u, m.p1.z > 0.5), m.p1.x * 0.0005 / max(sc, 0.1), e1, e2);
    } else if (m.p1.w > 0.5) {
        n = bump_normal(n, h, a, m, ly, 2u, 0.0006, e1, e2);
    }
    if ((gf & NF_HEIGHT) != 0u) {
        n = graph_bump(n, h, a, cx, gid, m.x.y, e1, e2);
    }
    // the tilted normal cannot cross to the other side of the face
    let ddn = dot(n, ng);
    if (ddn < 0.05) { n = normalize(n + ng * (0.05 - ddn)); }
    s.n = n;
    return s;
}

// ---------------------------------------------------------------- BSDF
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn schlick(f0: vec3f, c: f32) -> vec3f { return f0 + (1.0 - f0) * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }
fn frame_of(n: vec3f) -> mat3x3f {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}
fn cos_dir(n: vec3f) -> vec3f {
    let r1 = rnd(); let r2 = rnd();
    let ph = 2.0 * PI * r1; let r = sqrt(r2);
    return normalize(frame_of(n) * vec3f(r * cos(ph), r * sin(ph), sqrt(max(1.0 - r2, 0.0))));
}
fn ggx_d(nh: f32, a2: f32) -> f32 {
    let d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}
fn smith_g1(nx: f32, a2: f32) -> f32 {
    return 2.0 * nx / (nx + sqrt(a2 + (1.0 - a2) * nx * nx));
}
// GGX visible normals (Heitz 2018), in local space (z = normal)
fn vndf(vl: vec3f, a: f32) -> vec3f {
    let vh = normalize(vec3f(a * vl.x, a * vl.y, vl.z));
    let l2 = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3f(1.0, 0.0, 0.0), vec3f(-vh.y, vh.x, 0.0) * inverseSqrt(l2), l2 > 0.0);
    let t2 = cross(vh, t1);
    let r = sqrt(rnd()); let ph = 2.0 * PI * rnd();
    let q1 = r * cos(ph);
    var q2 = r * sin(ph);
    let sh = 0.5 * (1.0 + vh.z);
    q2 = (1.0 - sh) * sqrt(max(1.0 - q1 * q1, 0.0)) + sh * q2;
    let nh = q1 * t1 + q2 * t2 + sqrt(max(0.0, 1.0 - q1 * q1 - q2 * q2)) * vh;
    return normalize(vec3f(a * nh.x, a * nh.y, max(1e-6, nh.z)));
}

// thin-film interference (RGB Airy at 650/550/450 nm)
fn thin_film_fresnel(cos_t: f32, f0: vec3f, thick_nm: f32) -> vec3f {
    let base_f = schlick(f0, cos_t);
    if (thick_nm <= 0.0) { return base_f; }
    let n_film = 1.38;
    let sin2_t = max(1.0 - cos_t * cos_t, 0.0) / (n_film * n_film);
    let cos_f = sqrt(max(1.0 - sin2_t, 0.0));
    let opd = 2.0 * n_film * thick_nm * cos_f;
    let phase = (2.0 * PI * opd) / vec3f(650.0, 550.0, 450.0) + PI;
    let irid = 0.5 + 0.5 * cos(phase);
    return mix(base_f, clamp(base_f + irid * 0.45 * (1.0 - base_f), vec3f(0.0), vec3f(1.0)), 0.75);
}
fn surf_f0(s: Surf) -> vec3f {
    if (abs(s.ior - 1.45) > 1e-4 || any(s.spec_tint != vec3f(1.0))) {
        let r0 = (s.ior - 1.0) / max(s.ior + 1.0, 1e-4);
        return mix(vec3f(r0 * r0) * s.spec_tint, s.albedo, s.metal);
    }
    return mix(vec3f(0.04), s.albedo, s.metal);
}
fn ggx_d_aniso(hl: vec3f, ax: f32, ay: f32) -> f32 {
    let x = hl.x / ax; let y = hl.y / ay;
    let d = x * x + y * y + hl.z * hl.z;
    return 1.0 / max(PI * ax * ay * d * d, 1e-8);
}
fn smith_g1_aniso(vl: vec3f, ax: f32, ay: f32) -> f32 {
    let l2 = (ax * vl.x) * (ax * vl.x) + (ay * vl.y) * (ay * vl.y);
    return 2.0 * vl.z / (vl.z + sqrt(l2 + vl.z * vl.z));
}
fn vndf_aniso(vl: vec3f, ax: f32, ay: f32) -> vec3f {
    let vh = normalize(vec3f(ax * vl.x, ay * vl.y, vl.z));
    let l2 = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3f(1.0, 0.0, 0.0), vec3f(-vh.y, vh.x, 0.0) * inverseSqrt(l2), l2 > 0.0);
    let t2 = cross(vh, t1);
    let r = sqrt(rnd()); let ph = 2.0 * PI * rnd();
    let q1 = r * cos(ph);
    var q2 = r * sin(ph);
    let sh = 0.5 * (1.0 + vh.z);
    q2 = (1.0 - sh) * sqrt(max(1.0 - q1 * q1, 0.0)) + sh * q2;
    let nh = q1 * t1 + q2 * t2 + sqrt(max(0.0, 1.0 - q1 * q1 - q2 * q2)) * vh;
    return normalize(vec3f(ax * nh.x, ay * nh.y, max(1e-6, nh.z)));
}

// evaluation for direct light: Principled (diffuse + sheen + GGX/aniso specular + clearcoat + thin film)
fn bsdf_eval(s: Surf, v: vec3f, l: vec3f) -> vec3f {
    let nl = dot(s.n, l);
    let nv = max(dot(s.n, v), 1e-4);
    let tw = s.transm * (1.0 - s.metal);
    var f = vec3f(0.0);
    if (nl > 0.0) {
        let a = s.rough * s.rough; let a2 = max(a * a, 1e-6);
        let hh = normalize(v + l);
        let f0 = surf_f0(s);
        let hv = dot(hh, v);
        var F = schlick(f0, hv);
        if (s.thin_film > 0.0) { F = thin_film_fresnel(hv, f0, s.thin_film); }
        var spec: vec3f;
        if (s.aniso > 1e-4) {
            let asp = sqrt(1.0 - 0.9 * s.aniso);
            let ax = max(a / asp, 1e-3); let ay = max(a * asp, 1e-3);
            let fr = mat3x3f(s.t_dir, s.b_dir, s.n);
            let hl = transpose(fr) * hh; let vl = transpose(fr) * v; let ll = transpose(fr) * l;
            let D = ggx_d_aniso(hl, ax, ay);
            let G = smith_g1_aniso(vl, ax, ay) * smith_g1_aniso(ll, ax, ay);
            spec = D * G * F / (4.0 * nv * nl);
        } else {
            let D = ggx_d(max(dot(s.n, hh), 0.0), a2);
            let G = smith_g1(nv, a2) * smith_g1(nl, a2);
            spec = D * G * F / (4.0 * nv * nl);
        }
        var dif = s.albedo * (1.0 - s.metal) * (1.0 - tw) * (1.0 - s.sss * 0.5) / PI;
        if (s.dif_rough > 0.0) { dif = eon(s.albedo, s.dif_rough, s.n, v, l) * (1.0 - s.metal) * (1.0 - tw) * (1.0 - s.sss * 0.5) / PI; }
        if (s.sheen > 0.0) {
            let sh = pow(1.0 - clamp(dot(hh, l), 0.0, 1.0), 5.0);
            dif += s.sheen * s.sheen_tint * sh * (1.0 - s.metal) * (1.0 - tw) / PI;
        }
        var base_f = dif + spec;
        if (s.coat > 0.0) {
            let ca = max(s.coat_rough * s.coat_rough, 0.002);
            let ca2 = ca * ca;
            let Fc = schlick(vec3f(0.04), hv);
            let Dc = ggx_d(max(dot(s.n, hh), 0.0), ca2);
            let Gc = smith_g1(nv, ca2) * smith_g1(nl, ca2);
            let coat_spec = s.coat * Dc * Gc * Fc / (4.0 * nv * nl);
            let att = 1.0 - s.coat * schlick(vec3f(0.04), nv).x;
            base_f = base_f * att + coat_spec;
        }
        f = base_f * nl;
    } else if (s.sss > 0.0) {   // subsurface: part of the light passes through and exits diffuse on the other side
        f = s.albedo * (1.0 - s.metal) * s.sss * 0.5 / PI * (-nl);
    }
    return f;
}

fn bsdf_pdf(s: Surf, v: vec3f, l: vec3f) -> f32 {
    let tw = s.transm * (1.0 - s.metal);
    let nl = dot(s.n, l);
    let nv = max(dot(s.n, v), 1e-4);
    let f0 = surf_f0(s);
    let Fv = schlick(f0, nv);
    let psp = clamp(mix(lum(Fv) * 2.0, 1.0, s.metal), 0.08, 0.95);
    var pdf_spec = 0.0;
    var pdf_dif = 0.0;
    if (nl > 0.0) {
        let a = max(s.rough * s.rough, 1e-3);
        let a2 = a * a;
        let hh = normalize(v + l);
        let nh = max(dot(s.n, hh), 0.0);
        pdf_spec = ggx_d(nh, a2) * smith_g1(nv, a2) / max(4.0 * nv, 1e-6);
        pdf_dif = nl / PI * (1.0 - s.sss * 0.5);
    } else if (s.sss > 0.0) {
        pdf_dif = (-nl) / PI * (s.sss * 0.5);
    }
    var p_base = (1.0 - tw) * (psp * pdf_spec + (1.0 - psp) * pdf_dif);
    if (s.coat > 0.0 && nl > 0.0) {
        let pc = clamp(s.coat * schlick(vec3f(0.04), nv).x * 2.5, 0.05, 0.75);
        let ca = max(s.coat_rough * s.coat_rough, 0.002);
        let ca2 = ca * ca;
        let hh = normalize(v + l);
        let pdf_c = ggx_d(max(dot(s.n, hh), 0.0), ca2) * smith_g1(nv, ca2) / max(4.0 * nv, 1e-6);
        p_base = pc * pdf_c + (1.0 - pc) * p_base;
    }
    return p_base;
}

struct Smp { d: vec3f, w: vec3f, pdf: f32, spec: bool, ok: bool };
fn bsdf_sample(s: Surf, v: vec3f) -> Smp {
    var o: Smp;
    o.ok = true;
    o.pdf = 0.0;
    let n = s.n;
    var fr = frame_of(n);
    if (s.aniso > 1e-4) { fr = mat3x3f(s.t_dir, s.b_dir, n); }
    let vl = transpose(fr) * v;
    let a = max(s.rough * s.rough, 1e-3);
    let a2 = a * a;
    var coat_att = 1.0;
    if (s.coat > 0.0) {
        let nv = max(dot(n, v), 1e-4);
        let pc = clamp(s.coat * schlick(vec3f(0.04), nv).x * 2.5, 0.05, 0.75);
        if (rnd() < pc) {
            let ca = max(s.coat_rough * s.coat_rough, 0.002);
            let hl = vndf(vl, ca);
            let ll = reflect(-vl, hl);
            if (ll.z <= 0.0) { o.ok = false; return o; }
            let Fc = schlick(vec3f(0.04), dot(vl, hl));
            o.d = normalize(fr * ll);
            o.w = s.coat * Fc * smith_g1(ll.z, ca * ca) / pc;
            o.pdf = bsdf_pdf(s, v, o.d);
            o.spec = true;
            return o;
        }
        coat_att = (1.0 - s.coat * schlick(vec3f(0.04), nv).x) / (1.0 - pc);
    }
    let tw = s.transm * (1.0 - s.metal);
    if (tw > 0.0 && rnd() < tw) {   // glass (dielectric Fresnel, real IOR + optional Cauchy spectral dispersion)
        // anisotropic roughness on glass (Blender 5.3): same distribution as the specular
        var hl = vndf(vl, a);
        if (s.aniso > 1e-4) {
            let asp = sqrt(1.0 - 0.9 * s.aniso);
            hl = vndf_aniso(vl, max(a / asp, 1e-3), max(a * asp, 1e-3));
        }
        let h = fr * hl;
        var eff_ior = s.ior;
        var spec_w = vec3f(1.0);
        if (s.dispersion > 1e-4) {
            let u_wl = rnd();
            if (u_wl < 0.3333333) {
                eff_ior = max(1.01, s.ior - 0.05 * s.dispersion);
                spec_w = vec3f(3.0, 0.0, 0.0);
            } else if (u_wl < 0.6666667) {
                spec_w = vec3f(0.0, 3.0, 0.0);
            } else {
                eff_ior = max(1.01, s.ior + 0.06 * s.dispersion);
                spec_w = vec3f(0.0, 0.0, 3.0);
            }
        }
        var eta = 1.0 / eff_ior;
        if (!s.front) { eta = eff_ior; }
        let c = dot(v, h);
        let k = 1.0 - eta * eta * (1.0 - c * c);
        var F = 1.0;
        if (k > 0.0) {
            let ct = sqrt(k);
            let rs = (eta * c - ct) / (eta * c + ct);
            let rp = (c - eta * ct) / (c + eta * ct);
            F = 0.5 * (rs * rs + rp * rp);
        }
        if (rnd() < F) {
            o.d = reflect(-v, h);
            o.w = spec_w;
        } else {
            o.d = normalize(eta * -v + (eta * c - sqrt(max(k, 0.0))) * h);
            o.w = s.albedo * spec_w;
        }
        if (s.coat > 0.0) { o.w *= coat_att; }
        o.spec = true;
        return o;
    }
    let f0 = surf_f0(s);
    let Fv = schlick(f0, max(dot(n, v), 0.0));
    let psp = clamp(mix(lum(Fv) * 2.0, 1.0, s.metal), 0.08, 0.95);
    if (rnd() < psp) {
        if (s.aniso > 1e-4) {
            let asp = sqrt(1.0 - 0.9 * s.aniso);
            let ax = max(a / asp, 1e-3); let ay = max(a * asp, 1e-3);
            let hl = vndf_aniso(vl, ax, ay);
            let ll = reflect(-vl, hl);
            if (ll.z <= 0.0) { o.ok = false; return o; }
            let g1_l = smith_g1_aniso(ll, ax, ay);
            let hv = dot(vl, hl);
            var F = schlick(f0, hv);
            if (s.thin_film > 0.0) { F = thin_film_fresnel(hv, f0, s.thin_film); }
            o.d = normalize(fr * ll);
            o.w = F * g1_l / psp;
            if (s.coat > 0.0) { o.w *= coat_att; }
            o.pdf = bsdf_pdf(s, v, o.d);
            o.spec = true;
            return o;
        }
        let hl = vndf(vl, a);
        let ll = reflect(-vl, hl);
        if (ll.z <= 0.0) { o.ok = false; return o; }
        let hv = dot(vl, hl);
        var F = schlick(f0, hv);
        if (s.thin_film > 0.0) { F = thin_film_fresnel(hv, f0, s.thin_film); }
        o.d = normalize(fr * ll);
        o.w = F * smith_g1(ll.z, a2) / psp;   // the non-glass branch was already picked with prob. 1 - tw
        if (s.coat > 0.0) { o.w *= coat_att; }
        o.pdf = bsdf_pdf(s, v, o.d);
        o.spec = true;
        return o;
    }
    var dif = s.albedo * (1.0 - s.metal) / (1.0 - psp);
    if (s.sheen > 0.0) {
        let sh = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 4.0);
        dif += s.sheen * s.sheen_tint * sh * (1.0 - s.metal) / (1.0 - psp);
    }
    if (s.sss > 0.0 && rnd() < s.sss * 0.5) {
        o.d = cos_dir(-s.ng);   // translucency: goes through the shell
    } else {
        o.d = cos_dir(n);
        // cosine sampling: the weight is π·f·cos/pdf·... = eon(albedo) instead of the albedo
        if (s.dif_rough > 0.0) { dif += (eon(s.albedo, s.dif_rough, n, v, o.d) - s.albedo) * (1.0 - s.metal) / (1.0 - psp); }
    }
    o.w = dif;
    if (s.coat > 0.0) { o.w *= coat_att; }
    o.pdf = bsdf_pdf(s, v, o.d);
    o.spec = false;
    return o;
}

// ---------------------------------------------------------------- environment importance sampling (2D CDF + MIS)
fn env_cdf_find(base: u32, n: u32, x: f32) -> u32 {
    var lo = 0u;
    var hi = n - 1u;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (env_cdf[base + mid] < x) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}
fn env_pdf(d: vec3f) -> f32 {
    let cw = u32(env_cdf[0]);
    let ch = u32(env_cdf[1]);
    if (cw == 0u || ch == 0u) { return 0.0; }
    let uv = equirect(rotz(d, -u.env.z));
    let x = min(u32(fract(uv.x) * f32(cw)), cw - 1u);
    let y = min(u32(clamp(uv.y, 0.0, 0.999999) * f32(ch)), ch - 1u);
    let pdf_off = 4u + ch + ch * cw;
    let p_cell = env_cdf[pdf_off + y * cw + x];
    let th = (1.0 - (f32(y) + 0.5) / f32(ch) - 0.5) * PI;
    let sin_polar = max(cos(th), 1e-4);
    return p_cell * f32(cw * ch) / (2.0 * PI * PI * sin_polar);
}
fn direct_env(s: Surf, v: vec3f) -> vec3f {
    let cw = u32(env_cdf[0]);
    let ch = u32(env_cdf[1]);
    if (cw == 0u || ch == 0u) { return vec3f(0.0); }
    let y = env_cdf_find(4u, ch, rnd());
    let cond_off = 4u + ch + y * cw;
    let x = env_cdf_find(cond_off, cw, rnd());
    let uu = (f32(x) + rnd()) / f32(cw);
    let vv = 1.0 - (f32(y) + rnd()) / f32(ch);
    let phi = -(uu - 0.5) * 2.0 * PI;
    let th = (vv - 0.5) * PI;
    let ct = cos(th);
    let d_loc = vec3f(ct * cos(phi), ct * sin(phi), sin(th));
    let ld = rotz(d_loc, u.env.z);
    let pdf_off = 4u + ch + ch * cw;
    let p_cell = env_cdf[pdf_off + y * cw + x];
    let pe = p_cell * f32(cw * ch) / (2.0 * PI * PI * max(ct, 1e-4));
    if (pe <= 1e-8) { return vec3f(0.0); }
    let f = bsdf_eval(s, v, ld);
    if (dot(f, f) <= 0.0) { return vec3f(0.0); }
    let pb = bsdf_pdf(s, v, ld);
    let mis = pe / max(pe + pb, 1e-8);
    var sp = s.p + s.ng * 1e-3 * max(1.0, length(s.p) * 1e-3);
    if (dot(ld, s.ng) < 0.0) { sp = s.p - s.ng * 1e-3 * max(1.0, length(s.p) * 1e-3); }
    let tr = shadow_tr(sp, ld, BIG);
    if (dot(tr, tr) <= 0.0) { return vec3f(0.0); }
    return f * sky(ld) * tr * (mis / pe);
}

// ---------------------------------------------------------------- volumes (fog boxes: delta/ratio tracking + HG)
struct Vol {
    sig_s: vec3f,
    sig_t: f32,
    emit: vec3f,
    g: f32,
};
fn hg(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}
fn sample_hg(rd: vec3f, g: f32) -> vec3f {
    var ct: f32;
    if (abs(g) < 1e-3) {
        ct = 1.0 - 2.0 * rnd();
    } else {
        let sq = (1.0 - g * g) / max(1.0 - g + 2.0 * g * rnd(), 1e-5);
        ct = clamp((1.0 + g * g - sq * sq) / (2.0 * g), -1.0, 1.0);
    }
    let st = sqrt(max(1.0 - ct * ct, 0.0));
    let ph = 2.0 * PI * rnd();
    return normalize(frame_of(rd) * vec3f(st * cos(ph), st * sin(ph), ct));
}
// interval [t0, t1], majorant σ_maj and noise flag (> 0.5 if some intersected box is heterogeneous)
fn fog_span_maj(ro: vec3f, rd: vec3f, tmax: f32) -> vec4f {
    let nf = u32(u.dawn.w);
    let inv = 1.0 / select(rd, vec3f(1e-12), abs(rd) < vec3f(1e-12));
    var t0 = BIG; var t1 = 0.0; var maj = 0.0; var het = 0.0;
    for (var k = 0u; k < nf; k++) {
        let f = u.fogs[k];
        let a0 = (f.lo.xyz - ro) * inv;
        let a1 = (f.hi.xyz - ro) * inv;
        let mn = min(a0, a1); let mx = max(a0, a1);
        let tn = max(max(mn.x, mn.y), mn.z);
        let tf = min(min(mx.x, mx.y), mx.z);
        if (tf > max(tn, 0.0) && tn < tmax) {
            t0 = min(t0, max(tn, 0.0));
            t1 = max(t1, min(tf, tmax));
            maj += max(f.lo.w, f.hi.w);
            if (abs(f.hi.w - f.lo.w) > 1e-6) { het = 1.0; }
        }
    }
    return vec4f(t0, t1, maj, het);
}
fn fog_at(p: vec3f) -> Vol {
    let nf = u32(u.dawn.w);
    var sig_s = vec3f(0.0);
    var sig_t = 0.0;
    var emit = vec3f(0.0);
    var g_sum = 0.0;
    for (var k = 0u; k < nf; k++) {
        let f = u.fogs[k];
        if (all(p >= f.lo.xyz) && all(p <= f.hi.xyz)) {
            var d = f.lo.w;
            if (abs(f.hi.w - f.lo.w) > 1e-6) {
                let q = (p - f.lo.xyz) / max(f.hi.xyz - f.lo.xyz, vec3f(1e-4));
                d = mix(f.lo.w, f.hi.w, fbm(q * f.p.x, 2));
            }
            if (d > 0.0) {
                sig_s += f.col.rgb * d;
                sig_t += d;
                g_sum += f.col.w * d;
            }
            emit += f.p.yzw;
        }
    }
    let g = select(0.0, g_sum / sig_t, sig_t > 0.0);
    return Vol(sig_s, sig_t, emit, g);
}
fn vol_tr(ro: vec3f, rd: vec3f, tmax: f32) -> f32 {
    if (u.dawn.w < 0.5) { return 1.0; }
    let sp = fog_span_maj(ro, rd, tmax);
    if (sp.y <= sp.x || sp.z <= 1e-7) { return 1.0; }
    if (sp.w < 0.5) {   // homogeneous: exact analytic transmittance (zero noise)
        let nf = u32(u.dawn.w);
        let inv = 1.0 / select(rd, vec3f(1e-12), abs(rd) < vec3f(1e-12));
        var tau = 0.0;
        for (var k = 0u; k < nf; k++) {
            let f = u.fogs[k];
            let a0 = (f.lo.xyz - ro) * inv;
            let a1 = (f.hi.xyz - ro) * inv;
            let mn = min(a0, a1); let mx = max(a0, a1);
            let tn = max(max(max(mn.x, mn.y), mn.z), 0.0);
            let tf = min(min(min(mx.x, mx.y), mx.z), tmax);
            if (tf > tn) { tau += f.lo.w * (tf - tn); }
        }
        return exp(-tau);
    }
    // heterogeneous (fbm): unbiased ratio tracking
    var tr = 1.0;
    var t = sp.x;
    for (var s = 0; s < 128; s++) {
        t -= log(max(1.0 - rnd(), 1e-7)) / sp.z;
        if (t >= sp.y) { break; }
        let vf = fog_at(ro + rd * t);
        tr *= max(1.0 - vf.sig_t / sp.z, 0.0);
        if (tr < 1e-3) { return 0.0; }
    }
    return tr;
}

// ---------------------------------------------------------------- lights (same calibration as raster)
// shadow transmittance: passes through cutouts, glass (which tints and attenuates) and volumes, up to 8 surfaces
fn shadow_tr(p: vec3f, d: vec3f, dist: f32) -> vec3f {
    let keep_f = r_flags;
    r_flags = 2u;
    var ro = p;
    var left = dist;
    var tr = vec3f(1.0);
    for (var k = 0; k < 8; k++) {
        let h = trace(ro, d, 1e-4, left, F_SHADOW, true);
        if (h.tri == 0xffffffffu) { break; }
        let s = surface(h, ro, d, false);
        if (s.cut) {
        } else if (s.transm > 0.0) {
            tr *= mix(vec3f(1.0), s.albedo * 0.9, s.transm * (1.0 - s.metal)) * s.transm * (1.0 - s.metal);
            if (lum(tr) < 1e-3) { r_flags = keep_f; return vec3f(0.0); }
        } else {
            r_flags = keep_f;
            return vec3f(0.0);
        }
        ro = s.p + d * 1e-4;
        left -= h.t + 1e-4;
        if (left <= 0.0) { break; }
    }
    r_flags = keep_f;
    if (u.dawn.w > 0.5) { tr *= vol_tr(p, d, dist); }
    return tr;
}

// ray intersection with AREA lights marked `visible: true` (spot.y >= 2.0)
// returns vec4f(radiance.rgb, hit_t) with hit_t = BIG if nothing was hit
fn intersect_area_lights(ro: vec3f, rd: vec3f, tmax: f32) -> vec4f {
    let nl = u32(u.res.w);
    var best_t = tmax;
    var rad = vec3f(0.0);
    for (var k = 0u; k < nl; k++) {
        let l = lights[k];
        if (u32(l.pos.w) != 3u || l.u_axis.w <= 0.0 || l.spot.y < 1.5) { continue; }
        let denom = dot(rd, l.dir.xyz);
        if (denom >= -1e-5) { continue; }   // back side or parallel
        let t = dot(l.pos.xyz - ro, l.dir.xyz) / denom;
        if (t <= 1e-4 || t >= best_t) { continue; }
        let hit = ro + rd * t - l.pos.xyz;
        let sx = l.u_axis.w; let sy = l.v_axis.w;
        let pu = dot(hit, l.u_axis.xyz) / (sx * 0.5);
        let pv = dot(hit, l.v_axis.xyz) / (sy * 0.5);
        let is_disk = (u32(l.spot.y) & 1u) != 0u;
        let inside = select(abs(pu) <= 1.0 && abs(pv) <= 1.0, pu * pu + pv * pv <= 1.0, is_disk);
        if (!inside) { continue; }
        let area = select(sx * sy, 0.25 * PI * sx * sy, is_disk);
        var sp_w = 1.0;
        if (l.spot.x > 1e-4) {
            let ca = -denom;
            if (ca < l.spot.x) { continue; }
            sp_w = smoothstep(0.0, 1.0, (ca - l.spot.x) / max(1.0 - l.spot.x, 1e-4)) / max(1.0 - l.spot.x, 0.1);
        }
        best_t = t;
        rad = l.col.rgb / max(area, 1e-5) * sp_w;
    }
    return vec4f(rad, select(best_t, BIG, best_t >= tmax));
}

// NEE + MIS for emissive meshes (flux sampling via a 1D CDF)
fn em_cdf_find(n: u32, x: f32) -> u32 {
    var lo = 0u; var hi = n - 1u;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (em_tris[1u + mid].z < x) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}
fn direct_emissive(s: Surf, v: vec3f) -> vec3f {
    let ne = u32(u.mb2.w);
    if (ne == 0u) { return vec3f(0.0); }
    let tot_flux = em_tris[0].y;
    if (tot_flux <= 1e-12) { return vec3f(0.0); }
    let idx = em_cdf_find(ne, rnd());
    let et = em_tris[1u + idx];
    let tk = u32(et.x);
    let area = et.y;
    let p_tri = et.w / tot_flux;
    let q0 = tpos[tk * 3u].xyz;
    let q1 = tpos[tk * 3u + 1u];
    let tp = tri_at(tk, q0, q1);
    let u1 = sqrt(rnd());
    let b1 = 1.0 - u1;
    let b2 = rnd() * u1;
    let lp = tp[0] * (1.0 - b1 - b2) + tp[1] * b1 + tp[2] * b2;
    let po = s.p + s.ng * 1e-3 * max(1.0, length(s.p) * 1e-3);
    let dv = lp - po;
    let dist = length(dv);
    if (dist < 1e-3) { return vec3f(0.0); }
    let ld = dv / dist;
    let ln = normalize(cross(tp[1] - tp[0], tp[2] - tp[0]));
    let cos_l = abs(dot(ln, -ld));
    if (cos_l < 1e-5) { return vec3f(0.0); }
    let pdf_em = p_tri * (dist * dist) / max(area * cos_l, 1e-8);
    if (pdf_em <= 1e-8) { return vec3f(0.0); }
    let f = bsdf_eval(s, v, ld);
    if (dot(f, f) <= 0.0) { return vec3f(0.0); }
    let pb = bsdf_pdf(s, v, ld);
    let mis = pdf_em / max(pdf_em + pb, 1e-8);
    var sp = po;
    if (dot(ld, s.ng) < 0.0) { sp = s.p - s.ng * 1e-3 * max(1.0, length(s.p) * 1e-3); }
    let tr = shadow_tr(sp, ld, max(dist - 2e-3, 1e-4));
    if (dot(tr, tr) <= 0.0) { return vec3f(0.0); }
    let ea = tatt[tk];
    let em_m = mats[u32(ea.v.w)];
    let ek = select(em_m.emit.w, ea.o1.w, ea.o1.w >= 0.0);
    let emit = em_m.emit.rgb * ek;
    return f * emit * tr * (mis / pdf_em);
}

fn direct_vol(p: vec3f, rd: vec3f, g: f32) -> vec3f {
    let nl = u32(u.res.w);
    if (nl == 0u) { return vec3f(0.0); }
    var k0 = 0u; var k1 = nl; var wgt = 1.0;
    if (nl > 8u) { k0 = min(u32(rnd() * f32(nl)), nl - 1u); k1 = k0 + 1u; wgt = f32(nl); }
    var acc = vec3f(0.0);
    for (var k = k0; k < k1; k++) {
        let l = lights[k];
        if (l.spot.z < 0.5) { continue; }
        let t = u32(l.pos.w);
        if (t == 4u) { continue; }
        var ld: vec3f; var e: vec3f; var dist = BIG;
        if (t == 2u) {
            let fr = frame_of(-l.dir.xyz);
            let ca = cos(min(l.dir.w, 1.0) * 0.5);
            let z = 1.0 - rnd() * (1.0 - ca);
            let ph = 2.0 * PI * rnd();
            let r = sqrt(max(1.0 - z * z, 0.0));
            ld = normalize(fr * vec3f(r * cos(ph), r * sin(ph), z));
            e = l.col.rgb;
        } else {
            var lp = l.pos.xyz;
            var rr = l.dir.w * l.dir.w;
            if (t == 3u) {
                if (l.u_axis.w > 0.0) {
                    let sx = l.u_axis.w; let sy = l.v_axis.w;
                    let is_disk = (u32(l.spot.y) & 1u) != 0u;
                    if (is_disk) {
                        let r = sqrt(rnd()) * 0.5; let ph = 2.0 * PI * rnd();
                        lp += l.u_axis.xyz * (r * cos(ph) * sx) + l.v_axis.xyz * (r * sin(ph) * sy);
                        rr = 0.25 * sx * sy;
                    } else {
                        lp += l.u_axis.xyz * ((rnd() - 0.5) * sx) + l.v_axis.xyz * ((rnd() - 0.5) * sy);
                        rr = sx * sy / PI;
                    }
                } else {
                    let fr = frame_of(l.dir.xyz);
                    lp += fr * vec3f((rnd() - 0.5) * l.dir.w, (rnd() - 0.5) * l.dir.w, 0.0);
                    rr = rr / PI;
                }
            } else if (l.dir.w > 0.0) {
                let z = 1.0 - 2.0 * rnd(); let ph = 2.0 * PI * rnd(); let r = sqrt(max(1.0 - z * z, 0.0));
                lp += vec3f(r * cos(ph), r * sin(ph), z) * l.dir.w;
            }
            let dc = l.pos.xyz - p;
            let d2c = max(dot(dc, dc), 1e-4);
            let dv = lp - p;
            dist = length(dv);
            ld = dv / max(dist, 1e-6);
            var kk = 1.0 / (d2c + rr);
            if (t == 1u) {
                let ca = dot(-normalize(dc), l.dir.xyz);
                kk *= smoothstep(0.0, 1.0, (ca - l.spot.x) / max(l.spot.y, 1e-4));
            } else if (t == 3u) {
                let ca = max(dot(-ld, l.dir.xyz), 0.0);
                kk *= ca;
                if (l.u_axis.w > 0.0 && l.spot.x > 1e-4) {
                    kk *= smoothstep(0.0, 1.0, (ca - l.spot.x) / max(1.0 - l.spot.x, 1e-4)) / max(1.0 - l.spot.x, 0.1);
                }
            }
            e = l.col.rgb * kk;
        }
        if (dot(e, e) < 1e-12) { continue; }
        let ph = hg(dot(rd, ld), g);
        var tr = vec3f(1.0);
        if (l.col.w > -1.5) { tr = shadow_tr(p, ld, dist); } else if (u.dawn.w > 0.5) { tr = vec3f(vol_tr(p, ld, dist)); }
        acc += e * ph * tr;
    }
    return acc * wgt;
}

fn direct(s: Surf, v: vec3f, o_grp: u32) -> vec3f {
    let nl = u32(u.res.w);
    if (nl == 0u) { return vec3f(0.0); }
    // up to 8 lights: all of them; more: one picked at random (weight = light count)
    var k0 = 0u; var k1 = nl; var wgt = 1.0;
    if (nl > 8u) { k0 = min(u32(rnd() * f32(nl)), nl - 1u); k1 = k0 + 1u; wgt = f32(nl); }
    var acc = vec3f(0.0);
    let po = s.p + s.ng * 1e-3 * max(1.0, length(s.p) * 1e-3);
    for (var k = k0; k < k1; k++) {
        let l = lights[k];
        let t = u32(l.pos.w);
        if (t == 4u) { continue; }
        let l_grp = u32(max(l.spot.z - 1.0, 0.0) + 0.5);
        if (l_grp != o_grp) { continue; }
        var ld: vec3f; var e: vec3f; var dist = BIG;
        if (t == 2u) {   // sun: direction spread over the angular disc (`size` = angle, rad)
            let fr = frame_of(-l.dir.xyz);
            let ca = cos(min(l.dir.w, 1.0) * 0.5);
            let z = 1.0 - rnd() * (1.0 - ca);
            let ph = 2.0 * PI * rnd();
            let r = sqrt(max(1.0 - z * z, 0.0));
            ld = normalize(fr * vec3f(r * cos(ph), r * sin(ph), z));
            e = l.col.rgb;
        } else {
            var lp = l.pos.xyz;
            var rr = l.dir.w * l.dir.w;
            if (t == 3u) {   // square/rectangular/disc/ellipse area, facing `dir`
                if (l.u_axis.w > 0.0) {
                    let sx = l.u_axis.w; let sy = l.v_axis.w;
                    let is_disk = (u32(l.spot.y) & 1u) != 0u;
                    if (is_disk) {
                        let r = sqrt(rnd()) * 0.5; let ph = 2.0 * PI * rnd();
                        lp += l.u_axis.xyz * (r * cos(ph) * sx) + l.v_axis.xyz * (r * sin(ph) * sy);
                        rr = 0.25 * sx * sy;
                    } else {
                        lp += l.u_axis.xyz * ((rnd() - 0.5) * sx) + l.v_axis.xyz * ((rnd() - 0.5) * sy);
                        rr = sx * sy / PI;
                    }
                } else {
                    let fr = frame_of(l.dir.xyz);
                    lp += fr * vec3f((rnd() - 0.5) * l.dir.w, (rnd() - 0.5) * l.dir.w, 0.0);
                    rr = rr / PI;
                }
            } else if (l.dir.w > 0.0) {   // sphere of radius `size`
                let z = 1.0 - 2.0 * rnd(); let ph = 2.0 * PI * rnd(); let r = sqrt(max(1.0 - z * z, 0.0));
                lp += vec3f(r * cos(ph), r * sin(ph), z) * l.dir.w;
            }
            let dc = l.pos.xyz - s.p;
            let d2c = max(dot(dc, dc), 1e-4);
            let dv = lp - po;
            dist = length(dv);
            ld = dv / max(dist, 1e-6);
            var kk = 1.0 / (d2c + rr);
            if (t == 1u) {
                let ca = dot(-normalize(dc), l.dir.xyz);
                kk *= smoothstep(0.0, 1.0, (ca - l.spot.x) / max(l.spot.y, 1e-4));
            } else if (t == 3u) {
                let ca = max(dot(-ld, l.dir.xyz), 0.0);
                kk *= ca;
                if (l.u_axis.w > 0.0 && l.spot.x > 1e-4) {
                    kk *= smoothstep(0.0, 1.0, (ca - l.spot.x) / max(1.0 - l.spot.x, 1e-4)) / max(1.0 - l.spot.x, 0.1);
                }
            }
            e = l.col.rgb * kk;
        }
        if (dot(e, e) < 1e-12) { continue; }
        var sp = po;
        if (dot(ld, s.ng) < 0.0) { sp = s.p - s.ng * 1e-3 * max(1.0, length(s.p) * 1e-3); }
        let nb = mats[s.mat].g.y;
        if (nb > 0.5) {   // cel/toon (as in raster): light × shadow in bands, blob highlight
            let ndl = dot(s.n, ld);
            if (ndl <= 0.0) { continue; }
            var vis = 1.0;
            if (l.col.w > -1.5) { let tv = shadow_tr(sp, ld, dist); vis = (tv.x + tv.y + tv.z) / 3.0; }
            let lq = min(floor(ndl * vis * nb + 0.5) / nb + 0.0001, 1.0);
            let dif = s.albedo * (1.0 - s.metal) * (1.0 - s.transm);
            let sg = toon_ggx(s.n, v, ld, clamp(s.rough, 0.03, 1.0), mix(vec3f(0.04), s.albedo, s.metal));
            acc += (dif / PI * lq + vec3f(step(0.5, length(sg)) * 0.05 * vis)) * e;
            continue;
        }
        let f = bsdf_eval(s, v, ld);
        if (dot(f, f) <= 0.0) { continue; }
        var tr = vec3f(1.0);
        if (l.col.w > -1.5) { tr = shadow_tr(sp, ld, dist); }
        acc += f * e * tr;
    }
    return acc * wgt;
}

// raster GGX (main.wgsl), for the toon highlight blob
fn toon_ggx(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: vec3f) -> vec3f {
    let h = normalize(v + l);
    let a = max(rough * rough, 0.002);
    let a2 = a * a;
    let nh = max(dot(n, h), 0.0); let nv = max(dot(n, v), 1e-4); let nl = max(dot(n, l), 1e-4);
    let dd = nh * nh * (a2 - 1.0) + 1.0;
    let k = a * 0.5;
    let g = (nv / (nv * (1.0 - k) + k)) * (nl / (nl * (1.0 - k) + k));
    return a2 / (PI * dd * dd) * g * schlick(f0, dot(h, v)) / (4.0 * nv * nl);
}

fn clampc(c: vec3f, m: f32) -> vec3f {
    if (m <= 0.0) { return c; }
    let l = max(c.r, max(c.g, c.b));
    return select(c, c * (m / l), l > m);
}

// ---------------------------------------------------------------- one path
var<private> a_alb: vec3f;
var<private> a_nrm: vec3f;
var<private> a_dep: f32;
var<private> a_dif: f32;   // 1 = rough diffuse surface, 0 = glass/metal/polished (guides the denoiser)
// Primary camera-space direction for the panoramic projections (Blender 5.3, path engine side):
// equirectangular (`proj.x < 1.5`: lon −PI..PI increasing to the right, lat +PI/2..−PI/2 with top = +Y) or
// equidistant fisheye (θ = r · half-fov from the axis). The perspective path does NOT go through here —
// it stays inline in the callers, byte for byte as before, so the visual CI compares identical pixels.
fn cam_dir_panoramic(px: vec2f, jx: f32, jy: f32) -> vec3f {
    let w = u.res.x; let h = u.res.y;
    if (u.proj.x < 1.5) {
        let lon = ((px.x + jx) / w) * 2.0 * PI - PI;
        let lat = (0.5 - (px.y + jy) / h) * PI;
        return normalize(vec3f(cos(lat) * sin(lon), sin(lat), -cos(lat) * cos(lon)));
    }
    // Equal angles occupy equal pixel distances on both axes, even on a non-square sensor.
    let offset = vec2f(px.x + jx - 0.5 * w, 0.5 * h - px.y - jy);
    let radius = length(offset);
    if (radius == 0.0) { return vec3f(0.0, 0.0, -1.0); }
    let th = radius * (2.0 * u.proj.y / max(w, h));
    return vec3f(offset * (sin(th) / radius), -cos(th));
}
// Approximate angular spread of a pixel (feeds the mip/bump cone) in the panoramic projections.
fn cam_cone_panoramic() -> f32 {
    if (u.proj.x < 1.5) { return max(2.0 * PI / u.res.x, PI / u.res.y); }
    return 2.0 * u.proj.y / max(u.res.x, u.res.y);
}
fn path(px: vec2f) -> vec4f {
    let w = u.res.x; let h = u.res.y;
    let jx = rnd(); let jy = rnd();
    let ndc = vec2f((px.x + jx) / w * 2.0 - 1.0, 1.0 - (px.y + jy) / h * 2.0);
    var dc = normalize(vec3f(ndc.x * u.cam.x, ndc.y * u.cam.y, -1.0));
    if (u.proj.x > 0.5) { dc = cam_dir_panoramic(px, jx, jy); }
    var oc = vec3f(0.0);
    if (u.proj.x < 0.5 && u.cam.z > 0.0) {   // thin lens: depth of field (pinhole only, like panoramic EEVEE)
        let fp = dc * (u.cam.w / -dc.z);
        let r = sqrt(rnd()) * u.cam.z; let ph = 2.0 * PI * rnd();
        oc = vec3f(r * cos(ph), r * sin(ph), 0.0);
        dc = normalize(fp - oc);
    }
    var ro = (u.cam_to_world * vec4f(oc, 1.0)).xyz;
    var rd = normalize((u.cam_to_world * vec4f(dc, 0.0)).xyz);
    r_tau = 1.0;
    if (u.mb0.w > 0.0 && u.proj.x < 0.5) {   // motion blur: sample instant and the camera at it (linear eye and target)
        r_tau = rnd();
        let e = mix(u.mb0.xyz, u.mb2.xyz, r_tau);
        let f = normalize(mix(u.mb1.xyz, u.mb3.xyz, r_tau) - e);
        let up = select(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), abs(f.z) > 0.999);
        let sx = normalize(cross(f, up));
        let sy = cross(sx, f);
        ro = e + sx * oc.x + sy * oc.y - f * oc.z;
        rd = normalize(sx * dc.x + sy * dc.y - f * dc.z);
    }
    cone_w = 0.0;
    cone_sp = 2.0 * u.cam.y / u.res.y;
    if (u.proj.x > 0.5) { cone_sp = cam_cone_panoramic(); }
    var thr = vec3f(1.0);
    var col = vec3f(0.0);
    var alpha = 1.0;
    let maxb = u32(u.prm.x);
    var bounce = 0u;
    var skips = 0u;
    var spec_prev = true;
    var prev_pdf = 0.0;
    r_flags = 1u;
    r_depth = 0.0;
    loop {
        var mask = 0u;
        if (bounce == 0u) { mask = F_CAM; }
        let hh = trace(ro, rd, 1e-5, BIG, mask, false);
        if (u.dawn.w > 0.5) {
            let tmax = select(hh.t, BIG, hh.tri == 0xffffffffu);
            let sp = fog_span_maj(ro, rd, tmax);
            if (sp.y > sp.x) {
                var vol_scat = false;
                var vol_end = false;
                if (sp.z <= 1e-7) {   // emission only, no extinction
                    let nf = u32(u.dawn.w);
                    let inv = 1.0 / select(rd, vec3f(1e-12), abs(rd) < vec3f(1e-12));
                    var em = vec3f(0.0);
                    for (var k = 0u; k < nf; k++) {
                        let f = u.fogs[k];
                        let a0 = (f.lo.xyz - ro) * inv;
                        let a1 = (f.hi.xyz - ro) * inv;
                        let mn = min(a0, a1); let mx = max(a0, a1);
                        let tn = max(max(max(mn.x, mn.y), mn.z), 0.0);
                        let tf = min(min(min(mx.x, mx.y), mx.z), tmax);
                        if (tf > tn) { em += f.p.yzw * (tf - tn); }
                    }
                    if (bounce == 0u) { col += thr * em; } else { col += clampc(thr * em, u.prm.w); }
                } else {
                    var t = sp.x;
                    for (var s = 0; s < 256; s++) {
                        t -= log(max(1.0 - rnd(), 1e-7)) / sp.z;
                        if (t >= sp.y) { break; }
                        let vp = ro + rd * t;
                        let vf = fog_at(vp);
                        if (dot(vf.emit, vf.emit) > 0.0) {
                            let em = thr * vf.emit / sp.z;
                            if (bounce == 0u) { col += em; } else { col += clampc(em, u.prm.w); }
                        }
                        if (rnd() * sp.z < vf.sig_t) {
                            let alb = vf.sig_s / max(vf.sig_t, 1e-7);
                            if (bounce == 0u) {
                                a_alb = max(alb, vec3f(0.1)); a_nrm = -rd; a_dep = t; a_dif = 1.0;
                            }
                            let dl = thr * alb * direct_vol(vp, rd, vf.g);
                            if (bounce == 0u) { col += dl; } else { col += clampc(dl, u.prm.w); }
                            if (bounce >= maxb) { vol_end = true; break; }
                            thr *= alb;
                            if (bounce >= 3u) {
                                let q = clamp(max(thr.r, max(thr.g, thr.b)), 0.05, 0.95);
                                if (rnd() > q) { vol_end = true; break; }
                                thr /= q;
                            }
                            if (max(thr.r, max(thr.g, thr.b)) <= 0.0) { vol_end = true; break; }
                            ro = vp;
                            rd = sample_hg(rd, vf.g);
                            cone_w += cone_sp * t;
                            cone_sp += 1.0;
                            spec_prev = false;
                            prev_pdf = 0.0;
                            r_flags = 4u;
                            bounce++;
                            r_depth = f32(bounce);
                            vol_scat = true;
                            break;
                        }
                    }
                }
                if (vol_end) { break; }
                if (vol_scat) { continue; }
            }
        }
        if (hh.tri == 0xffffffffu) {
            let al = intersect_area_lights(ro, rd, BIG);
            if (al.w < BIG) {
                if (bounce == 0u) {
                    a_alb = vec3f(1.0); a_nrm = -rd; a_dep = al.w; a_dif = 0.0;
                    col += al.rgb;
                } else if (spec_prev) {
                    col += clampc(thr * al.rgb, u.prm.w);
                }
                break;
            }
            if (bounce == 0u) {
                a_alb = vec3f(1.0); a_nrm = -rd; a_dep = 0.0; a_dif = 0.0;
                if (u.prm.y > 0.5) { alpha = 0.0; }
                if (u.cam_bg.w > 0.5) { col += u.cam_bg.rgb; } else { col += sky(rd); }
            } else {
                var mis = 1.0;
                if (u.env.w > 0.5 && prev_pdf > 0.0) {
                    let pe = env_pdf(rd);
                    mis = prev_pdf / max(prev_pdf + pe, 1e-8);
                }
                col += clampc(thr * sky(rd) * mis, u.prm.w);
            }
            break;
        }
        let al_hit = intersect_area_lights(ro, rd, hh.t);
        if (al_hit.w < hh.t) {
            if (bounce == 0u) {
                a_alb = vec3f(1.0); a_nrm = -rd; a_dep = al_hit.w; a_dif = 0.0;
                col += al_hit.rgb;
            } else if (spec_prev) {
                col += clampc(thr * al_hit.rgb, u.prm.w);
            }
            break;
        }
        let s = surface(hh, ro, rd, true);
        cone_w += cone_sp * hh.t;
        if (s.cut) {   // cutout/transparency: continue straight without counting a bounce
            ro = s.p + rd * 1e-4;
            skips++;
            if (skips > 32u) { break; }
            continue;
        }
        let t_flags = u32(tatt[hh.tri].o0.w);
        let o_grp = u32(tatt[hh.tri].g0.w + 0.5);
        if ((t_flags & F_HOLDOUT) != 0u) {
            if (bounce == 0u) {
                col = vec3f(0.0); alpha = 0.0;
                a_alb = vec3f(1.0); a_nrm = s.n; a_dep = hh.t; a_dif = 0.0;
            }
            break;
        }
        if ((t_flags & F_SHADOW_CATCHER) != 0u && bounce == 0u) {
            var lit = 0.0; var tot = 0.0;
            let po_sc = s.p + s.ng * 1e-3 * max(1.0, length(s.p) * 1e-3);
            let nl_sc = u32(u.res.w);
            for (var k = 0u; k < nl_sc; k++) {
                let l = lights[k];
                let lt = u32(l.pos.w);
                if (lt == 4u) { continue; }
                let l_grp = u32(max(l.spot.z - 1.0, 0.0) + 0.5);
                if (l_grp != o_grp) { continue; }
                var ld: vec3f; var dist = BIG;
                if (lt == 2u) { ld = normalize(-l.dir.xyz); }
                else { let dv = l.pos.xyz - s.p; dist = length(dv); ld = dv / max(dist, 1e-6); }
                let ndl = max(dot(s.n, ld), 0.0);
                if (ndl <= 0.0) { continue; }
                let wl = lum(l.col.rgb) * ndl;
                tot += wl;
                let tr = select(vec3f(1.0), shadow_tr(po_sc, ld, dist), l.col.w > -1.5);
                lit += wl * lum(tr);
            }
            col = vec3f(0.0);
            alpha = select(0.0, clamp(1.0 - lit / max(tot, 1e-6), 0.0, 1.0), tot > 1e-6);
            a_alb = vec3f(1.0); a_nrm = s.n; a_dep = hh.t; a_dif = 0.0;
            break;
        }
        let v = -rd;
        if (bounce == 0u) {
            a_alb = select(s.albedo, vec3f(1.0), s.transm > 0.5 || s.unlit);
            a_nrm = s.n; a_dep = hh.t;
            a_dif = (1.0 - s.metal) * (1.0 - s.transm) * smoothstep(0.25, 0.6, s.rough);
        }
        if (bounce == 0u) {
            col += s.emission;
        } else if (dot(s.emission, s.emission) > 0.0) {
            var em_mis = 1.0;
            if (u.mb2.w > 0.5 && prev_pdf > 0.0) {
                let em_m = mats[s.mat];
                if (em_m.f.z < 0.5 && em_m.flame.y <= 0.0 && em_m.x.x < 0.5) {
                    let tk = hh.tri;
                    let tp = tri_at(tk, tpos[tk * 3u].xyz, tpos[tk * 3u + 1u]);
                    let area = 0.5 * length(cross(tp[1] - tp[0], tp[2] - tp[0]));
                    let tot_flux = em_tris[0].y;
                    let cos_l = max(abs(dot(s.ng, -rd)), 1e-5);
                    if (tot_flux > 1e-12 && area > 1e-10) {
                        let p_tri = (area * lum(s.emission)) / tot_flux;
                        let pdf_em = p_tri * (hh.t * hh.t) / max(area * cos_l, 1e-8);
                        em_mis = prev_pdf / max(prev_pdf + pdf_em, 1e-8);
                    }
                }
            }
            col += clampc(thr * s.emission * em_mis, u.prm.w);
        }
        if (s.unlit) { break; }
        let dl = thr * direct(s, v, o_grp);
        if (bounce == 0u) { col += dl; } else { col += clampc(dl, u.prm.w); }
        let use_mis = mats[s.mat].g.y <= 0.5 && s.transm * (1.0 - s.metal) <= 0.5;
        if (use_mis && u.env.w > 0.5) {
            let de = thr * direct_env(s, v);
            if (bounce == 0u) { col += de; } else { col += clampc(de, u.prm.w); }
        }
        if (use_mis && u.mb2.w > 0.5) {
            let dm = thr * direct_emissive(s, v);
            if (bounce == 0u) { col += dm; } else { col += clampc(dm, u.prm.w); }
        }
        if (bounce >= maxb) { break; }
        let sm = bsdf_sample(s, v);
        if (!sm.ok) { break; }
        thr *= sm.w;
        // the cone opens with the lobe: little for smooth specular, a lot for diffuse
        cone_sp += select(1.0, 2.0 * s.rough * s.rough, sm.spec);
        if (bounce >= 3u) {   // Russian roulette
            let q = clamp(max(thr.r, max(thr.g, thr.b)), 0.05, 0.95);
            if (rnd() > q) { break; }
            thr /= q;
        }
        if (max(thr.r, max(thr.g, thr.b)) <= 0.0) { break; }
        let off = s.ng * 1e-3 * max(1.0, length(s.p) * 1e-3);
        ro = s.p + select(-off, off, dot(sm.d, s.ng) > 0.0);
        rd = sm.d;
        spec_prev = sm.spec;
        prev_pdf = select(0.0, sm.pdf, use_mis);
        r_flags = select(4u, 8u | select(0u, 16u, s.rough < 0.05), sm.spec);
        bounce++;
        r_depth = f32(bounce);
    }
    return vec4f(col, alpha);
}

@compute @workgroup_size(8, 8)
fn trace_main(@builtin(global_invocation_id) gid: vec3u) {
    let w = u32(u.res.x); let h = u32(u.res.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let ix = gid.y * w + gid.x;
    var acc = vec4f(0.0);
    var x0 = vec4f(0.0); var x1 = vec4f(0.0); var x2 = vec4f(0.0);
    if (ps.base > 0u) { acc = accum[ix]; x0 = aux[ix * 3u]; x1 = aux[ix * 3u + 1u]; x2 = aux[ix * 3u + 2u]; }
    if (ps.base >= 8u && u.mb3.w > 0.0 && x1.w >= 8.0) {
        let n_prev = x1.w;
        let mean = x2.x / n_prev;
        let var_ = max(x2.y / n_prev - mean * mean, 0.0);
        let se = sqrt(var_ / n_prev) / max(mean, 0.05);
        if (se < u.mb3.w) { return; }
    }
    for (var k = 0u; k < ps.count; k++) {
        let si = ps.base + k;
        rng = pcg(gid.x + pcg(gid.y + pcg(si + pcg(u32(u.prm.z)))));
        let c = path(vec2f(f32(gid.x), f32(gid.y)));
        if (all(c == c)) {
            acc += c;
            x0 += vec4f(a_alb, a_dep); x1 += vec4f(a_nrm, 1.0);
            let l = lum(c.rgb / max(a_alb, vec3f(0.02)));
            x2 += vec4f(l, l * l, a_dif, 0.0);
        }
    }
    accum[ix] = acc;
    aux[ix * 3u] = x0; aux[ix * 3u + 1u] = x1; aux[ix * 3u + 2u] = x2;
}

// ---------------------------------------------------------------- denoiser (à-trous guided by normal, albedo and depth)
fn alb_of(ix: u32) -> vec3f {
    let x = aux[ix * 3u]; let n = max(aux[ix * 3u + 1u].w, 1.0);
    return max(x.rgb / n, vec3f(0.02));
}
// mean color demodulated by albedo + variance of the mean (from lum and lum²)
@compute @workgroup_size(8, 8)
fn dn_init(@builtin(global_invocation_id) gid: vec3u) {
    let w = u32(u.res.x); let h = u32(u.res.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let ix = gid.y * w + gid.x;
    let n = max(aux[ix * 3u + 1u].w, 1.0);
    let c = accum[ix].rgb / n;
    // variance of the mean, 3×3 prefiltered (one estimate per pixel is too noisy)
    var var_ = 0.0; var k = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = vec2i(gid.xy) + vec2i(dx, dy);
            if (q.x < 0 || q.y < 0 || q.x >= i32(w) || q.y >= i32(h)) { continue; }
            let jx = u32(q.y) * w + u32(q.x);
            let nj = max(aux[jx * 3u + 1u].w, 1.0);
            let m = aux[jx * 3u + 2u] / nj;
            var_ += max(m.y - m.x * m.x, 0.0) / nj; k += 1.0;
        }
    }
    dn_dst[ix] = vec4f(c / alb_of(ix), var_ / k);
}
// B3 à-trous weight (3/8, 1/4, 1/16) without a dynamically indexed array: llvmpipe
// (lavapipe) loses the device when compiling dynamic access to a local array
fn dn_kern(d: i32) -> f32 {
    let a = abs(d);
    return select(select(0.0625, 0.25, a == 1), 0.375, a == 0);
}
@compute @workgroup_size(8, 8)
fn dn_step(@builtin(global_invocation_id) gid: vec3u) {
    let w = i32(u.res.x); let h = i32(u.res.y);
    let p = vec2i(gid.xy);
    if (p.x >= w || p.y >= h) { return; }
    let ix = u32(p.y * w + p.x);
    let st = i32(1u << ps.base);
    let c0 = dn_src[ix];
    let n0 = aux[ix * 3u + 1u]; let nn0 = normalize(n0.xyz + vec3f(1e-6));
    let a0 = aux[ix * 3u]; let cnt0 = max(n0.w, 1.0);
    let alb0 = a0.rgb / cnt0; let z0 = a0.w / cnt0;
    let l0 = lum(c0.rgb);
    let sig = 6.0 * sqrt(max(c0.w, 1e-8)) + 1e-3;
    // normal cutoff: strong on diffuse (does not erase bumps), weak on glass/metal (smooth curved surfaces)
    let nexp = mix(64.0, 1024.0, aux[ix * 3u + 2u].z / cnt0);
    var sum = vec3f(0.0); var wsum = 0.0; var vsum = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let q = p + vec2i(dx, dy) * st;
            if (q.x < 0 || q.y < 0 || q.x >= w || q.y >= h) { continue; }
            let jx = u32(q.y * w + q.x);
            let c = dn_src[jx];
            let n1 = aux[jx * 3u + 1u]; let cnt = max(n1.w, 1.0);
            let a1 = aux[jx * 3u];
            let wn = pow(max(dot(nn0, normalize(n1.xyz + vec3f(1e-6))), 0.0), nexp);
            let da = alb0 - a1.rgb / cnt;
            let wa = exp(-dot(da, da) / 0.01);
            let z1 = a1.w / cnt;
            let wz = exp(-abs(z0 - z1) / (0.02 * max(z0, 0.05) * f32(st) + 1e-4));
            let wl = exp(-abs(l0 - lum(c.rgb)) / sig);
            let wgt = dn_kern(dx) * dn_kern(dy) * wn * wa * wz * wl;
            sum += c.rgb * wgt; vsum += c.w * wgt * wgt; wsum += wgt;
        }
    }
    dn_dst[ix] = vec4f(sum / max(wsum, 1e-8), vsum / max(wsum * wsum, 1e-8));
}
// remodulate by albedo and write the HDR output
@compute @workgroup_size(8, 8)
fn dn_out(@builtin(global_invocation_id) gid: vec3u) {
    let w = u32(u.res.x); let h = u32(u.res.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let ix = gid.y * w + gid.x;
    let n_s = select(max(u.res.z, 1.0), max(aux[ix * 3u + 1u].w, 1.0), u.mb3.w > 0.0);
    let a = accum[ix].a / n_s;
    textureStore(out_tex, vec2i(gid.xy), vec4f(ink(gid.xy, apply_pt_air(gid.xy, dn_src[ix].rgb * alb_of(ix), ix)), a));
}

// ---------------------------------------------------------------- passes (AOV): one ray at the pixel center
@compute @workgroup_size(8, 8)
fn aov_main(@builtin(global_invocation_id) gid: vec3u) {
    let w = u32(u.res.x); let h = u32(u.res.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let ix = gid.y * w + gid.x;
    rng = pcg(gid.x + pcg(gid.y + pcg(u32(u.prm.z))));
    r_tau = 1.0;
    r_flags = 1u;
    r_depth = 0.0;
    let ndc = vec2f((f32(gid.x) + 0.5) / u.res.x * 2.0 - 1.0, 1.0 - (f32(gid.y) + 0.5) / u.res.y * 2.0);
    let dc = normalize(vec3f(ndc.x * u.cam.x, ndc.y * u.cam.y, -1.0));
    var ro = (u.cam_to_world * vec4f(0.0, 0.0, 0.0, 1.0)).xyz;
    let rd = normalize((u.cam_to_world * vec4f(dc, 0.0)).xyz);
    cone_w = 0.0;
    cone_sp = 2.0 * u.cam.y / u.res.y;
    var dist = 0.0;
    var o0 = vec4f(-1.0, 0.0, 0.0, 0.0); var o1 = vec4f(0.0); var o2 = vec4f(0.0);
    var o3 = vec4f(0.0); var o4 = vec4f(0.0); var o5 = vec4f(0.0);
    var hit_any = false;
    for (var k = 0; k < 32; k++) {
        let hh = trace(ro, rd, 1e-5, BIG, F_CAM, false);
        if (hh.tri == 0xffffffffu) { break; }
        let s = surface(hh, ro, rd, true);
        cone_w += cone_sp * hh.t;
        dist += hh.t;
        if (s.cut) { ro = s.p + rd * 1e-4; dist += 1e-4; continue; }
        hit_any = true;
        // AO (4 cosine-weighted rays up to 1 m)
        let orig = s.p + s.ng * 1e-3 * max(1.0, length(s.p) * 1e-3);
        var ao_v = 0.0;
        for (var ai = 0; ai < 4; ai++) {
            let ad = cos_dir(s.n);
            if (trace(orig, ad, 1e-4, 1.0, F_SHADOW, true).tri == 0xffffffffu) { ao_v += 1.0; }
        }
        ao_v *= 0.25;
        // Shadow pass (mean direct visibility of the lights)
        let nl = u32(u.res.w);
        var sh_sum = 0.0; var sh_cnt = 0.0;
        for (var li = 0u; li < min(nl, 8u); li++) {
            let l = lights[li];
            let lt = u32(l.pos.w);
            if (lt == 4u) { continue; }
            var ld = -l.dir.xyz; var ldist = BIG;
            if (lt != 2u) {
                let dv = l.pos.xyz - orig;
                ldist = length(dv);
                ld = dv / max(ldist, 1e-6);
            }
            if (dot(s.n, ld) > 0.0) {
                var vis = 1.0;
                if (l.col.w > -1.5) { let tv = shadow_tr(orig, ld, ldist); vis = (tv.x + tv.y + tv.z) / 3.0; }
                sh_sum += vis; sh_cnt += 1.0;
            }
        }
        let sh_v = select(1.0, sh_sum / sh_cnt, sh_cnt > 0.0);
        // Motion vector (pixels: projected position at shutter open − close)
        var mv = vec2f(0.0);
        let q1 = tpos[hh.tri * 3u + 1u];
        if (u.mb0.w > 0.0 || q1.w != 0.0) {
            var p_open = s.p;
            if (q1.w != 0.0) {
                let b0 = 1.0 - hh.b1 - hh.b2;
                p_open += tdel[hh.tri * 3u].xyz * b0 + tdel[hh.tri * 3u + 1u].xyz * hh.b1 + tdel[hh.tri * 3u + 2u].xyz * hh.b2;
            }
            var e0 = (u.cam_to_world * vec4f(0.0, 0.0, 0.0, 1.0)).xyz;
            var f0 = normalize((u.cam_to_world * vec4f(0.0, 0.0, -1.0, 0.0)).xyz);
            if (u.mb0.w > 0.0) {
                e0 = u.mb0.xyz;
                f0 = normalize(u.mb1.xyz - e0);
            }
            let up0 = select(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), abs(f0.z) > 0.999);
            let sx0 = normalize(cross(f0, up0));
            let sy0 = cross(sx0, f0);
            let rel = p_open - e0;
            let cz = dot(rel, f0);
            if (cz > 1e-4) {
                let ndc_o = vec2f(dot(rel, sx0) / (cz * u.cam.x), dot(rel, sy0) / (cz * u.cam.y));
                let px_o = vec2f((ndc_o.x * 0.5 + 0.5) * u.res.x, (0.5 - ndc_o.y * 0.5) * u.res.y);
                mv = px_o - vec2f(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
            }
        }
        o0 = vec4f(dist * -dc.z, s.obj + 1.0, f32(s.mat) + 1.0, 1.0);
        o1 = vec4f(s.n, ao_v);
        o2 = vec4f(s.albedo, sh_v);
        o3 = vec4f(s.emission, 0.0);
        o5 = vec4f(mv, 0.0, 0.0);
        break;
    }
    if (!hit_any) {
        o4 = vec4f(sky(rd), 0.0);
    }
    let b6 = ix * 6u;
    aovb[b6] = o0; aovb[b6 + 1u] = o1; aovb[b6 + 2u] = o2;
    aovb[b6 + 3u] = o3; aovb[b6 + 4u] = o4; aovb[b6 + 5u] = o5;
}

// Panoramic pixel-center passes have no shutter motion.
@compute @workgroup_size(8, 8)
fn aov_main_pano(@builtin(global_invocation_id) gid: vec3u) {
    let w = u32(u.res.x); let h = u32(u.res.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let ix = gid.y * w + gid.x;
    rng = pcg(gid.x + pcg(gid.y + pcg(u32(u.prm.z))));
    r_tau = 1.0;
    r_flags = 1u;
    r_depth = 0.0;
    let dc = cam_dir_panoramic(vec2f(f32(gid.x) + 0.5, f32(gid.y) + 0.5), 0.0, 0.0);
    var ro = (u.cam_to_world * vec4f(0.0, 0.0, 0.0, 1.0)).xyz;
    let rd = normalize((u.cam_to_world * vec4f(dc, 0.0)).xyz);
    cone_w = 0.0;
    cone_sp = cam_cone_panoramic();
    var dist = 0.0;
    var o0 = vec4f(-1.0, 0.0, 0.0, 0.0); var o1 = vec4f(0.0); var o2 = vec4f(0.0);
    var o3 = vec4f(0.0); var o4 = vec4f(0.0); let o5 = vec4f(0.0);
    var hit_any = false;
    for (var k = 0; k < 32; k++) {
        let hh = trace(ro, rd, 1e-5, BIG, F_CAM, false);
        if (hh.tri == 0xffffffffu) { break; }
        let s = surface(hh, ro, rd, true);
        cone_w += cone_sp * hh.t;
        dist += hh.t;
        if (s.cut) { ro = s.p + rd * 1e-4; dist += 1e-4; continue; }
        hit_any = true;
        // AO (4 cosine-weighted rays up to 1 m)
        let orig = s.p + s.ng * 1e-3 * max(1.0, length(s.p) * 1e-3);
        var ao_v = 0.0;
        for (var ai = 0; ai < 4; ai++) {
            let ad = cos_dir(s.n);
            if (trace(orig, ad, 1e-4, 1.0, F_SHADOW, true).tri == 0xffffffffu) { ao_v += 1.0; }
        }
        ao_v *= 0.25;
        // Shadow pass (mean direct visibility of the lights)
        let nl = u32(u.res.w);
        var sh_sum = 0.0; var sh_cnt = 0.0;
        for (var li = 0u; li < min(nl, 8u); li++) {
            let l = lights[li];
            let lt = u32(l.pos.w);
            if (lt == 4u) { continue; }
            var ld = -l.dir.xyz; var ldist = BIG;
            if (lt != 2u) {
                let dv = l.pos.xyz - orig;
                ldist = length(dv);
                ld = dv / max(ldist, 1e-6);
            }
            if (dot(s.n, ld) > 0.0) {
                var vis = 1.0;
                if (l.col.w > -1.5) { let tv = shadow_tr(orig, ld, ldist); vis = (tv.x + tv.y + tv.z) / 3.0; }
                sh_sum += vis; sh_cnt += 1.0;
            }
        }
        let sh_v = select(1.0, sh_sum / sh_cnt, sh_cnt > 0.0);
        // Panoramic depth is radial. Camera-space Z would discard the rear hemisphere.
        o0 = vec4f(dist, s.obj + 1.0, f32(s.mat) + 1.0, 1.0);
        o1 = vec4f(s.n, ao_v);
        o2 = vec4f(s.albedo, sh_v);
        o3 = vec4f(s.emission, 0.0);
        break;
    }
    if (!hit_any) {
        o4 = vec4f(sky(rd), 0.0);
    }
    let b6 = ix * 6u;
    aovb[b6] = o0; aovb[b6 + 1u] = o1; aovb[b6 + 2u] = o2;
    aovb[b6 + 3u] = o3; aovb[b6 + 4u] = o4; aovb[b6 + 5u] = o5;
}

// ink outline (like raster's `post.outline`): depth discontinuity at the pixel center (pass
// aov_main run before), 4 neighbours at `prm2.w` px; the sky counts as very far
fn boil_hash(c: vec2f, step: f32) -> vec2f {
    let p = vec3f(c.x, c.y, step);
    let h1 = fract(sin(dot(p, vec3f(127.1, 311.7, 74.7))) * 43758.5453);
    let h2 = fract(sin(dot(p, vec3f(269.5, 183.3, 246.1))) * 43758.5453);
    return vec2f(h1, h2) * 2.0 - vec2f(1.0);
}
fn boil_noise(p: vec2f, step: f32) -> vec2f {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2f(3.0) - 2.0 * f);
    let a = boil_hash(i, step);
    let b = boil_hash(i + vec2f(1.0, 0.0), step);
    let c = boil_hash(i + vec2f(0.0, 1.0), step);
    let d = boil_hash(i + vec2f(1.0, 1.0), step);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn ink_z(p: vec2i) -> f32 {
    let q = clamp(p, vec2i(0), vec2i(i32(u.res.x) - 1, i32(u.res.y) - 1));
    let z = aovb[(u32(q.y) * u32(u.res.x) + u32(q.x)) * 6u].x;
    return select(z, 1e6, z <= 0.0);
}
fn ink(g: vec2u, c: vec3f) -> vec3f {
    if (u.ink.w <= 0.0) { return c; }
    var pc = vec2i(g);
    if (u.proj.z > 0.0) {
        pc = pc + vec2i(round(boil_noise(vec2f(pc) * (1.0 / 16.0), u.proj.w) * u.proj.z));
    }
    let o = i32(max(u.prm2.w, 1.0));
    let zc = ink_z(pc);
    var e = 0.0;
    for (var k = 0; k < 4; k++) {
        let d = array<vec2i, 4>(vec2i(o, 0), vec2i(-o, 0), vec2i(0, o), vec2i(0, -o))[k];
        let zn = ink_z(pc + d);
        e = max(e, (zn - zc) / min(zn, zc));
    }
    return mix(c, u.ink.rgb, smoothstep(u.ink.w, u.ink.w * 1.6, e));
}

@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) gid: vec3u) {
    let w = u32(u.res.x); let h = u32(u.res.y);
    if (gid.x >= w || gid.y >= h) { return; }
    let ix = gid.y * w + gid.x;
    let n_s = select(max(u.res.z, 1.0), max(aux[ix * 3u + 1u].w, 1.0), u.mb3.w > 0.0);
    let a = accum[ix] / n_s;
    textureStore(out_tex, vec2i(gid.xy), vec4f(ink(gid.xy, apply_pt_air(gid.xy, a.rgb, ix)), a.a));
}
