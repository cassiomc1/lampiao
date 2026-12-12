// ---------------------------------------------------------------- material nodes (library shared by raster and path)
// No screen derivatives or implicit sampling: it also runs in the path tracer's compute. Each graph's code is generated
// in src/nodes.rs and calls these functions; each engine provides n_img (samples a material texture).
struct NCtx {
    gen: vec3f,    // "generated" coordinate (object box 0..1)
    obj: vec3f,    // position in the object
    uv: vec2f,
    wpos: vec3f,   // position in the world
    n: vec3f,      // shading normal (world, facing the camera)
    ng: vec3f,     // geometric normal (true normal)
    v: vec3f,      // direction to the viewer
    t: f32,        // time (s)
    mi: u32,       // material index
    duvx: vec2f,   // screen derivatives of the UV (raster only; 0 in path)
    duvy: vec2f,
    obj_loc: vec3f, // object position in the world
    obj_id: f32,    // object index
    backfacing: f32, // 0 front, 1 back
    ray_flags: u32,  // bits: 1 cam, 2 shadow, 4 diffuse, 8 glossy, 16 singular
    ray_len: f32,    // distance traveled by the ray
    ray_depth: f32,  // bounce depth
    t_dir: vec3f,    // surface tangent (world space)
    b_dir: vec3f,    // surface bitangent (world space)
    curv: f32,       // mean normal curvature across the surface (1/m, + convex; 0 on flat-shaded faces)
};
struct NR { a: vec4f, b: vec4f };
struct NOut {
    base: vec3f, alpha: f32, rough: f32, metal: f32, emit: vec3f, height: f32, transm: f32, normal: vec3f, flags: u32,
};
const NF_BASE: u32 = 1u;
const NF_ALPHA: u32 = 2u;
const NF_ROUGH: u32 = 4u;
const NF_METAL: u32 = 8u;
const NF_EMIT: u32 = 16u;
const NF_HEIGHT: u32 = 32u;
const NF_TRANSM: u32 = 64u;
const NF_NORMAL: u32 = 128u;

fn nr1(x: f32) -> NR { return NR(vec4f(0.0, 0.0, 0.0, x), vec4f(0.0)); }
fn nr3(c: vec3f, x: f32) -> NR { return NR(vec4f(c, x), vec4f(0.0)); }
fn nl_lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn nl_avg(v: vec3f) -> f32 { return (v.x + v.y + v.z) / 3.0; }

// integer hash (pcg3d, Jarzynski & Olano): stable at large coordinates, the same on any GPU
fn nl_pcg3(v0: vec3u) -> vec3u {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3u(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
fn nl_cell(p: vec3f) -> vec3u { return bitcast<vec3u>(vec3i(floor(p))); }
fn nl_h01(c: vec3u) -> vec3f { return vec3f(nl_pcg3(c) >> vec3u(8u)) / 16777216.0; }
fn nl_hf(f: vec3f) -> vec3f { return nl_h01(bitcast<vec3u>(f)); }   // hash of any vector (white noise)

// 3D gradient noise (Perlin), output ~[-1, 1]
fn nl_grad(c: vec3u, f: vec3f) -> f32 {
    let g = nl_h01(c) * 2.0 - 1.0;
    return dot(normalize(g + vec3f(1e-6)), f);
}
fn nl_perlin(p: vec3f) -> f32 {
    let i = nl_cell(p); let f = p - floor(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let o = vec3u(1u, 0u, 0u);
    let n000 = nl_grad(i, f);
    let n100 = nl_grad(i + o.xyy, f - vec3f(1., 0., 0.));
    let n010 = nl_grad(i + o.yxy, f - vec3f(0., 1., 0.));
    let n110 = nl_grad(i + o.xxy, f - vec3f(1., 1., 0.));
    let n001 = nl_grad(i + o.yyx, f - vec3f(0., 0., 1.));
    let n101 = nl_grad(i + o.xyx, f - vec3f(1., 0., 1.));
    let n011 = nl_grad(i + o.yxx, f - vec3f(0., 1., 1.));
    let n111 = nl_grad(i + o.xxx, f - vec3f(1., 1., 1.));
    return 1.4 * mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y), mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}
// fbm like Blender's Noise Texture: fractional detail, roughness = gain per octave; output ~0..1 centered at 0.5
fn nl_fbm(p: vec3f, detail: f32, rough: f32, lac: f32) -> f32 {
    let d = clamp(detail, 0.0, 15.0);
    let n = i32(floor(d));
    var s = 0.0; var a = 1.0; var tot = 0.0; var q = p;
    for (var k = 0; k <= n; k++) {
        s += a * nl_perlin(q); tot += a; a *= clamp(rough, 0.0, 1.0); q *= lac;
    }
    let r = d - floor(d);
    var v = s / tot;
    if (r > 0.0) {
        let s2 = s + a * nl_perlin(q);
        v = mix(v, s2 / (tot + a), r);
    }
    return 0.5 + 0.5 * v;
}
fn nl_noise(p0: vec3f, scale: f32, detail: f32, rough: f32, distortion: f32, lac: f32) -> NR {
    var p = p0 * scale;
    if (distortion != 0.0) {
        p += vec3f(nl_perlin(p + vec3f(13.5, 1.7, 7.3)), nl_perlin(p + vec3f(3.1, 17.9, 5.3)), nl_perlin(p + vec3f(11.2, 4.7, 19.1))) * distortion;
    }
    let f = nl_fbm(p, detail, rough, lac);
    let c = vec3f(f, nl_fbm(p + vec3f(97.3, 31.7, 53.9), detail, rough, lac), nl_fbm(p + vec3f(41.1, 83.3, 27.7), detail, rough, lac));
    return nr3(c, f);
}
fn nl_white(p: vec3f) -> NR {
    let h = nl_hf(p);
    return nr3(h, h.x);
}

// Voronoi (F1, F2, distance to edge); metric 0 euclidean, 1 manhattan, 2 chebyshev
fn nl_vdist(d: vec3f, metric: u32) -> f32 {
    if (metric == 1u) { return abs(d.x) + abs(d.y) + abs(d.z); }
    if (metric == 2u) { return max(abs(d.x), max(abs(d.y), abs(d.z))); }
    return length(d);
}
fn nl_voronoi(p0: vec3f, scale: f32, rnd: f32, metric: u32, feature: u32) -> NR {
    let p = p0 * scale;
    let cell = floor(p); let f = p - cell;
    let ci = vec3i(cell);
    var d1 = 1e9; var d2 = 1e9;
    var c1 = vec3i(0); var c2 = vec3i(0);
    var o1 = vec3f(0.0); var o2 = vec3f(0.0);
    for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
        let o = vec3i(x, y, z);
        let pt = vec3f(o) + nl_h01(bitcast<vec3u>(ci + o)) * clamp(rnd, 0.0, 1.0);
        let d = nl_vdist(pt - f, metric);
        if (d < d1) { d2 = d1; c2 = c1; o2 = o1; d1 = d; c1 = o; o1 = pt; }
        else if (d < d2) { d2 = d; c2 = o; o2 = pt; }
    } } }
    if (feature == 2u) {   // distance to edge (Blender: Distance to Edge)
        var md = 1e9;
        for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
            let o = vec3i(x, y, z);
            if (all(o == c1)) { continue; }
            let pt = vec3f(o) + nl_h01(bitcast<vec3u>(ci + o)) * clamp(rnd, 0.0, 1.0);
            let pd = pt - o1;
            let l = length(pd);
            if (l < 1e-6) { continue; }
            md = min(md, dot((o1 + pt) * 0.5 - f, pd / l));
        } } }
        return NR(vec4f(0.0, 0.0, 0.0, md), vec4f(0.0));
    }
    if (feature == 1u) {
        return NR(vec4f(nl_h01(bitcast<vec3u>(ci + c2)), d2), vec4f((cell + o2) / scale, 0.0));
    }
    return NR(vec4f(nl_h01(bitcast<vec3u>(ci + c1)), d1), vec4f((cell + o1) / scale, 0.0));
}

// Wave: type 0 bands, 1 rings; direction 0 x, 1 y, 2 z, 3 diagonal/spherical; profile 0 sine, 1 saw, 2 triangle
fn nl_wave(p0: vec3f, scale: f32, distortion: f32, detail: f32, dscale: f32, drough: f32, phase: f32, kind: u32, dir: u32, profile: u32) -> NR {
    let p = (p0 * scale + 0.000001) * 0.999999;
    var n = 0.0;
    if (kind == 0u) {
        if (dir == 0u) { n = p.x * 20.0; } else if (dir == 1u) { n = p.y * 20.0; } else if (dir == 2u) { n = p.z * 20.0; } else { n = (p.x + p.y + p.z) * 10.0; }
    } else {
        var rp = p;
        if (dir == 0u) { rp.x = 0.0; } else if (dir == 1u) { rp.y = 0.0; } else if (dir == 2u) { rp.z = 0.0; }
        n = length(rp) * 20.0;
    }
    n += phase;
    if (distortion != 0.0) { n += distortion * (nl_fbm(p * dscale, detail, drough, 2.0) * 2.0 - 1.0); }
    var v = 0.0;
    if (profile == 1u) { let q = n / (2.0 * PI); v = q - floor(q); }
    else if (profile == 2u) { let q = n / (2.0 * PI); v = abs(q - floor(q + 0.5)) * 2.0; }
    else { v = 0.5 + 0.5 * sin(n - PI * 0.5); }
    return nr3(vec3f(v), v);
}

fn nl_checker(p0: vec3f, c1: vec3f, c2: vec3f, scale: f32) -> NR {
    let p = (p0 * scale + 0.000001) * 0.999999;
    let i = vec3i(floor(p));
    let par = ((i.x & 1) ^ (i.y & 1) ^ (i.z & 1)) != 0;
    if (par) { return nr3(c1, 1.0); }
    return nr3(c2, 0.0);
}

// Gradient: 0 linear, 1 quadratic, 2 smooth (easing), 3 diagonal, 4 spherical, 5 quadratic sphere, 6 radial
fn nl_gradient(p: vec3f, kind: u32) -> NR {
    var f = 0.0;
    switch kind {
        case 1u: { f = max(p.x, 0.0) * max(p.x, 0.0); }
        case 2u: { let r = clamp(p.x, 0.0, 1.0); f = r * r * (3.0 - 2.0 * r); }
        case 3u: { f = (p.x + p.y) * 0.5; }
        case 4u: { f = max(1.0 - length(p), 0.0); }
        case 5u: { let r = max(1.0 - length(p), 0.0); f = r * r; }
        case 6u: { f = atan2(p.y, p.x) / (2.0 * PI) + 0.5; }
        default: { f = p.x; }
    }
    f = clamp(f, 0.0, 1.0);
    return nr3(vec3f(f), f);
}

// Brick (Blender): alternating bricks with mortar
fn nl_brick(p0: vec3f, c1: vec3f, c2: vec3f, mortar: vec3f, scale: f32, msize: f32, msmooth: f32, bias: f32,
            bw0: f32, rh: f32, offset: f32, offq: f32, squash: f32, sqq: f32) -> NR {
    let p = p0 * scale;
    let row = i32(floor(p.y / max(rh, 1e-5)));
    var bw = max(bw0, 1e-5);
    var off = 0.0;
    let oq = max(i32(offq), 1); let sq = max(i32(sqq), 1);
    if ((row % sq + sq) % sq == 0) { bw *= squash; }
    if ((row % oq + oq) % oq == 0) { off = bw * offset; }
    let bn = i32(floor((p.x + off) / bw));
    let x = (p.x + off) - bw * f32(bn);
    let y = p.y - rh * f32(row);
    let tint = clamp(nl_h01(bitcast<vec3u>(vec3i(bn, row, 7))).x * 2.0 - 1.0 + bias, 0.0, 1.0);
    let md = min(min(x, y), min(bw - x, rh - y));
    var m = 0.0;
    if (md < msize) {
        if (msmooth <= 0.0) { m = 1.0; } else { m = smoothstep(0.0, msmooth, 1.0 - md / max(msize, 1e-6)); }
    }
    let c = mix(mix(c1, c2, tint), mortar, m);
    return nr3(c, select(tint, 1.0, m >= 1.0));
}

// ---------------------------------------------------------------- conversores
fn nl_math(op: u32, a: f32, b: f32, c: f32) -> f32 {
    switch op {
        case 0u: { return a + b; }
        case 1u: { return a - b; }
        case 2u: { return a * b; }
        case 3u: { return select(0.0, a / b, b != 0.0); }
        case 4u: { return a * b + c; }
        case 5u: { if (a >= 0.0 || b == floor(b)) { return pow(abs(a), b) * select(1.0, -1.0, a < 0.0 && (i32(b) & 1) == 1); } return 0.0; }
        case 6u: { if (a > 0.0 && b > 0.0 && b != 1.0) { return log(a) / log(b); } return 0.0; }
        case 7u: { return select(0.0, sqrt(a), a > 0.0); }
        case 8u: { return select(0.0, inverseSqrt(a), a > 0.0); }
        case 9u: { return abs(a); }
        case 10u: { return exp(a); }
        case 11u: { return min(a, b); }
        case 12u: { return max(a, b); }
        case 13u: { return select(0.0, 1.0, a < b); }
        case 14u: { return select(0.0, 1.0, a > b); }
        case 15u: { return sign(a); }
        case 16u: { return select(0.0, 1.0, abs(a - b) <= max(c, 1e-5)); }
        case 17u: { let h = max(c - abs(a - b), 0.0) / max(c, 1e-6); return min(a, b) - h * h * h * c / 6.0; }
        case 18u: { let h = max(c - abs(a - b), 0.0) / max(c, 1e-6); return max(a, b) + h * h * h * c / 6.0; }
        case 19u: { return floor(a + 0.5); }
        case 20u: { return floor(a); }
        case 21u: { return ceil(a); }
        case 22u: { return trunc(a); }
        case 23u: { return a - floor(a); }
        case 24u: { return select(0.0, a - b * trunc(a / b), b != 0.0); }
        case 25u: { return select(0.0, a - b * floor(a / b), b != 0.0); }
        case 26u: { let r = b - c; return select(b, a - r * floor((a - c) / r), r != 0.0); }
        case 27u: { return select(0.0, floor(a / b) * b, b != 0.0); }
        case 28u: { if (b == 0.0) { return 0.0; } let q = (a - b) / (2.0 * b); return abs((q - floor(q)) * 2.0 * b - b); }
        case 29u: { return sin(a); }
        case 30u: { return cos(a); }
        case 31u: { return tan(a); }
        case 32u: { return asin(clamp(a, -1.0, 1.0)); }
        case 33u: { return acos(clamp(a, -1.0, 1.0)); }
        case 34u: { return atan(a); }
        case 35u: { return atan2(a, b); }
        case 36u: { return sinh(a); }
        case 37u: { return cosh(a); }
        case 38u: { return tanh(a); }
        case 39u: { return a * PI / 180.0; }
        case 40u: { return a * 180.0 / PI; }
        default: { return a; }
    }
}
fn nl_vmath(op: u32, a: vec3f, b: vec3f, c: vec3f, s: f32) -> NR {
    var v = vec3f(0.0); var f = 0.0;
    switch op {
        case 0u: { v = a + b; }
        case 1u: { v = a - b; }
        case 2u: { v = a * b; }
        case 3u: { v = select(vec3f(0.0), a / b, b != vec3f(0.0)); }
        case 4u: { v = a * b + c; }
        case 5u: { v = cross(a, b); }
        case 6u: { let bb = dot(b, b); v = select(vec3f(0.0), b * dot(a, b) / bb, bb > 0.0); }
        case 7u: { let nb = normalize(b + vec3f(0.0, 0.0, 1e-12)); v = a - 2.0 * dot(a, nb) * nb; }
        case 8u: { f = dot(a, b); }
        case 9u: { f = distance(a, b); }
        case 10u: { f = length(a); }
        case 11u: { v = a * s; }
        case 12u: { let l = length(a); v = select(vec3f(0.0), a / l, l > 0.0); }
        case 13u: { v = abs(a); }
        case 14u: { v = min(a, b); }
        case 15u: { v = max(a, b); }
        case 16u: { v = floor(a); }
        case 17u: { v = ceil(a); }
        case 18u: { v = a - floor(a); }
        case 19u: { v = select(vec3f(0.0), a - b * trunc(a / b), b != vec3f(0.0)); }
        case 20u: { let r = b - c; v = select(b, a - r * floor((a - c) / r), r != vec3f(0.0)); }
        case 21u: { v = select(vec3f(0.0), floor(a / b) * b, b != vec3f(0.0)); }
        case 22u: { v = sin(a); }
        case 23u: { v = cos(a); }
        case 24u: { v = tan(a); }
        default: { v = a; }
    }
    return NR(vec4f(v, f), vec4f(0.0));
}
// MixRGB: 0 mix, 1 add, 2 multiply, 3 screen, 4 overlay, 5 subtract, 6 divide, 7 difference, 8 darken, 9 lighten,
// 10 dodge, 11 burn, 12 soft light, 13 linear light, 14 exclusion
fn nl_mix(mode: u32, t0: f32, a: vec3f, b: vec3f) -> vec3f {
    let t = clamp(t0, 0.0, 1.0);
    switch mode {
        case 1u: { return a + t * b; }
        case 2u: { return mix(a, a * b, t); }
        case 3u: { return 1.0 - (1.0 - t + t * (1.0 - b)) * (1.0 - a); }
        case 4u: {
            let lo = a * (1.0 - t + 2.0 * t * b);
            let hi = 1.0 - (1.0 - t + 2.0 * t * (1.0 - b)) * (1.0 - a);
            return select(hi, lo, a < vec3f(0.5));
        }
        case 5u: { return a - t * b; }
        case 6u: { return mix(a, select(vec3f(0.0), a / b, b != vec3f(0.0)), t); }
        case 7u: { return mix(a, abs(a - b), t); }
        case 8u: { return mix(a, min(a, b), t); }
        case 9u: { return mix(a, max(a, b), t); }
        case 10u: { let tm = 1.0 - t * b; return select(select(min(a / max(tm, vec3f(1e-6)), vec3f(1.0)), vec3f(1.0), tm <= vec3f(0.0)), vec3f(0.0), a == vec3f(0.0)); }
        case 11u: { let tm = 1.0 - t + t * b; return select(vec3f(0.0), clamp(1.0 - (1.0 - a) / max(tm, vec3f(1e-6)), vec3f(0.0), vec3f(1.0)), tm > vec3f(0.0)); }
        case 12u: { let scr = 1.0 - (1.0 - b) * (1.0 - a); return (1.0 - t) * a + t * ((1.0 - a) * b * a + a * scr); }
        case 13u: { return a + t * (2.0 * b - 1.0); }
        case 14u: { return mix(a, a + b - 2.0 * a * b, t); }
        default: { return mix(a, b, t); }
    }
}
fn nl_rgb2hsv(c: vec3f) -> vec3f {
    let mx = max(c.r, max(c.g, c.b)); let mn = min(c.r, min(c.g, c.b));
    let d = mx - mn;
    var h = 0.0;
    if (d > 0.0) {
        if (mx == c.r) { h = (c.g - c.b) / d; } else if (mx == c.g) { h = 2.0 + (c.b - c.r) / d; } else { h = 4.0 + (c.r - c.g) / d; }
        h = h / 6.0; if (h < 0.0) { h += 1.0; }
    }
    return vec3f(h, select(0.0, d / mx, mx > 0.0), mx);
}
fn nl_hsv2rgb(c: vec3f) -> vec3f {
    let k = vec3f(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(c.xxx + k) * 6.0 - 3.0);
    return c.z * mix(vec3f(1.0), clamp(p - 1.0, vec3f(0.0), vec3f(1.0)), c.y);
}
fn nl_hsv(hue: f32, sat: f32, val: f32, fac: f32, col: vec3f) -> vec3f {
    var h = nl_rgb2hsv(col);
    h.x = fract(h.x + hue + 0.5);
    h.y = clamp(h.y * sat, 0.0, 1.0);
    h.z = h.z * val;
    return mix(col, max(nl_hsv2rgb(h), vec3f(0.0)), fac);
}
fn nl_mapping(v: vec3f, loc: vec3f, rot: vec3f, scl: vec3f, kind: u32) -> vec3f {
    let cx = cos(rot.x); let sx = sin(rot.x);
    let cy = cos(rot.y); let sy = sin(rot.y);
    let cz = cos(rot.z); let sz = sin(rot.z);
    let rx = mat3x3f(1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx);
    let ry = mat3x3f(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy);
    let rz = mat3x3f(cz, sz, 0.0, -sz, cz, 0.0, 0.0, 0.0, 1.0);
    let r = rz * ry * rx;   // Blender's XYZ Euler
    switch kind {
        case 1u: { return (transpose(r) * (v - loc)) / select(scl, vec3f(1e-6), scl == vec3f(0.0)); }   // texture (inverse)
        case 2u: { return r * (v * scl); }                                                                    // vector
        case 3u: { return normalize(r * (v / select(scl, vec3f(1e-6), scl == vec3f(0.0)))); }               // normal
        default: { return r * (v * scl) + loc; }                                                              // point
    }
}
// Map Range: 0 linear, 1 stepped, 2 smoothstep, 3 smootherstep
fn nl_map_range(x: f32, fmin: f32, fmax: f32, tmin: f32, tmax: f32, steps: f32, kind: u32, clampit: bool) -> f32 {
    let d = fmax - fmin;
    if (d == 0.0) { return tmin; }
    var f = (x - fmin) / d;
    if (kind == 1u) { f = select(0.0, floor(f * steps) / steps, steps > 0.0); }
    else if (kind == 2u) { f = clamp(f, 0.0, 1.0); f = f * f * (3.0 - 2.0 * f); }
    else if (kind == 3u) { f = clamp(f, 0.0, 1.0); f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); }
    var r = tmin + f * (tmax - tmin);
    if (clampit && kind <= 1u) { r = clamp(r, min(tmin, tmax), max(tmin, tmax)); }
    return r;
}
fn nl_fresnel_d(cosi: f32, eta: f32) -> f32 {
    let c = abs(cosi);
    var g = eta * eta - 1.0 + c * c;
    if (g <= 0.0) { return 1.0; }
    g = sqrt(g);
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}
fn nl_fresnel(ior: f32, c: NCtx) -> f32 {
    return nl_fresnel_d(dot(c.v, c.n), max(ior, 1e-5));
}
fn nl_layer_weight(blend0: f32, c: NCtx) -> NR {
    let eta = max(1.0 - blend0, 1e-5);
    let fr = nl_fresnel_d(dot(c.v, c.n), 1.0 / eta);
    var fc = abs(dot(c.v, c.n));
    if (blend0 != 0.5) {
        let b = clamp(blend0, 0.0, 1.0 - 1e-5);
        fc = pow(fc, select(0.5 / (1.0 - b), 2.0 * b, b < 0.5));
    }
    return NR(vec4f(fr, 1.0 - fc, 0.0, 0.0), vec4f(0.0));
}

// deterministic 0..1 hash per object index (Object Info -> Random)
fn nl_obj_rand(id: f32) -> f32 {
    let h = nl_pcg3(vec3u(u32(max(id, 0.0)) + 1u, 17u, 131u));
    return f32(h.x >> 8u) / 16777216.0;
}

// Magic Texture (layered trigonometric turbulence)
fn nl_magic(p0: vec3f, scale: f32, dist: f32, depth: i32) -> NR {
    let p = p0 * scale;
    var x = sin((p.x + p.y + p.z) * 5.0);
    var y = cos((-p.x + p.y - p.z) * 5.0);
    var z = -cos((-p.x - p.y + p.z) * 5.0);
    if (depth > 0) {
        x *= dist; y *= dist; z *= dist;
        y = -cos(x - y + z); y *= dist;
        if (depth > 1) {
            x = cos(x - y - z); x *= dist;
            if (depth > 2) {
                z = sin(-x - y - z); z *= dist;
                if (depth > 3) {
                    x = -cos(-x + y - z); x *= dist;
                    if (depth > 4) {
                        y = -sin(-x + y + z); y *= dist;
                        if (depth > 5) {
                            y = -cos(-x + y + z); y *= dist;
                            if (depth > 6) {
                                x = cos(x + y + z); x *= dist;
                                if (depth > 7) {
                                    z = sin(x + y - z); z *= dist;
                                    if (depth > 8) {
                                        x = -cos(-x - y + z); x *= dist;
                                        if (depth > 9) {
                                            y = -sin(x - y + z); y *= dist;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    var c = vec3f(0.5);
    if (abs(dist) > 1e-6) {
        let d2 = dist * 2.0;
        c = vec3f(0.5 - x / d2, 0.5 - y / d2, 0.5 - z / d2);
    }
    return nr3(c, nl_avg(c));
}

// Tangent-space Normal Map (rgb 0..1 → world normal)
fn nl_normal_map(strength: f32, col: vec3f, c: NCtx) -> vec3f {
    let s = max(strength, 0.0);
    if (s <= 0.0) { return c.n; }
    let tn = col * 2.0 - 1.0;
    let m = mat3x3f(c.t_dir, c.b_dir, c.n);
    let mapped = normalize(m * vec3f(tn.xy * s, max(tn.z, 0.05)));
    if (all(mapped == mapped)) { return mapped; }
    return c.n;
}

// Ambient Occlusion (calls the engine's n_ao: geometric in path, approximate in raster)
fn nl_ao(col: vec3f, dist: f32, c: NCtx) -> NR {
    let a = n_ao(c, max(dist, 1e-4));
    return nr3(col * a, a);
}

// ---- cartoon / painting nodes (ideas from ArmorPaint's node set; own code)
// Quantize (posterize): `steps` levels per channel, 0 and 1 kept
fn nl_quantize(c: vec3f, steps: f32) -> vec3f {
    let s = max(floor(steps), 2.0) - 1.0;
    return floor(c * s + 0.5) / s;
}
// Tilesheet (flipbook): the UV of the tile shown at time t; tiles read row by row from the top-left, in whole frames.
// mode 0 loop, 1 once (holds the last tile), 2 pingpong. a.xyz = UV, a.w = tile index.
fn nl_tilesheet(uv: vec3f, cols: f32, rows: f32, fps: f32, start: f32, count: f32, frame: f32, mode: u32, t: f32) -> NR {
    let cx = max(floor(cols), 1.0);
    let ry = max(floor(rows), 1.0);
    let total = cx * ry;
    let n = select(total, clamp(floor(count), 1.0, total), count >= 1.0);
    var k = floor(t * fps + frame + 1e-4);
    if (mode == 1u) {
        k = clamp(k, 0.0, n - 1.0);
    } else if (mode == 2u) {
        let p = max(2.0 * n - 2.0, 1.0);
        k = k - p * floor(k / p);
        k = select(k, p - k, k >= n);
    } else {
        k = k - n * floor(k / n);
    }
    var idx = clamp(floor(start), 0.0, total - 1.0) + k;
    idx = idx - total * floor(idx / total);
    let col = idx - cx * floor(idx / cx);
    let row = floor(idx / cx);
    let f = fract(uv.xy);
    return NR(vec4f((f.x + col) / cx, (f.y + row) / ry, 0.0, idx), vec4f(0.0));
}
// Rodrigues rotation of v about a unit axis
fn nl_axis_rot(v: vec3f, axis: vec3f, a: f32) -> vec3f {
    let k = normalize(axis + vec3f(0.0, 0.0, 1e-12));
    let c = cos(a); let s = sin(a);
    return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
}
// Vector Rotate like Blender's: kind 0 axis_angle, 1 x, 2 y, 3 z, 4 euler_xyz
fn nl_vrotate(v: vec3f, center: vec3f, axis: vec3f, angle: f32, rot: vec3f, kind: u32, inv: bool) -> vec3f {
    let p = v - center;
    let sg = select(1.0, -1.0, inv);
    switch kind {
        case 1u: { return nl_axis_rot(p, vec3f(1.0, 0.0, 0.0), angle * sg) + center; }
        case 2u: { return nl_axis_rot(p, vec3f(0.0, 1.0, 0.0), angle * sg) + center; }
        case 3u: { return nl_axis_rot(p, vec3f(0.0, 0.0, 1.0), angle * sg) + center; }
        case 4u: {
            let cx = cos(rot.x); let sx = sin(rot.x);
            let cy = cos(rot.y); let sy = sin(rot.y);
            let cz = cos(rot.z); let sz = sin(rot.z);
            let rx = mat3x3f(1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx);
            let ry = mat3x3f(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy);
            let rz = mat3x3f(cz, sz, 0.0, -sz, cz, 0.0, 0.0, 0.0, 1.0);
            let r = rz * ry * rx;
            if (inv) { return transpose(r) * p + center; }
            return r * p + center;
        }
        default: {
            if (dot(axis, axis) < 1e-12) { return v; }
            return nl_axis_rot(p, axis, angle * sg) + center;
        }
    }
}
// Sparse Gabor noise: random impulses per cell, each a Gaussian (Hann-windowed, radius 1) times a complex sinusoid of
// `freq` along `dir`; `aniso` 1 keeps every impulse on `dir`, 0 gives each a random direction.
// a.x value (0.5 centred), a.y phase (0..1), a.z intensity (0..1).
fn nl_gabor(p0: vec3f, scale: f32, freq: f32, aniso: f32, angle: f32, dir3: vec3f, three: bool) -> NR {
    var p = p0 * scale;
    var dir = vec3f(cos(angle), sin(angle), 0.0);
    if (three) { dir = normalize(dir3 + vec3f(1e-9, 0.0, 0.0)); } else { p.z = 0.0; }
    let an = clamp(aniso, 0.0, 1.0);
    let base = nl_cell(p);
    var sum = vec2f(0.0);
    let zr = select(0, 1, three);
    let imp = select(8u, 4u, three);
    for (var dz = -zr; dz <= zr; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let cell = base + bitcast<vec3u>(vec3i(dx, dy, dz));
                let corner = floor(p) + vec3f(f32(dx), f32(dy), f32(dz));
                for (var i = 0u; i < imp; i++) {
                    let h = nl_h01(cell + vec3u(i * 7919u, i * 104729u + 17u, i * 1299709u + 31u));
                    let h2 = nl_h01(cell + vec3u(i * 15485863u + 7u, i * 32452843u + 3u, i * 49979687u + 11u));
                    var q = corner + h;
                    if (!three) { q.z = 0.0; }
                    let d = p - q;
                    let r2 = dot(d, d);
                    if (r2 >= 1.0) { continue; }
                    var rd = vec3f(cos(h2.y * 6.2831853), sin(h2.y * 6.2831853), 0.0);
                    if (three) {
                        let z = h2.z * 2.0 - 1.0;
                        let s = sqrt(max(1.0 - z * z, 0.0));
                        rd = vec3f(rd.xy * s, z);
                    }
                    let kd = normalize(mix(rd, dir, an) + vec3f(1e-9, 0.0, 0.0));
                    let g = exp(-3.14159265 * r2) * (0.5 + 0.5 * cos(3.14159265 * r2));
                    let ph = 6.2831853 * freq * dot(d, kd);
                    let w = select(-1.0, 1.0, h2.x >= 0.5);
                    sum += w * g * vec2f(cos(ph), sin(ph));
                }
            }
        }
    }
    let sigma = select(1.294, 0.717, three);
    let v = clamp(0.5 + sum.y / (6.0 * sigma), 0.0, 1.0);
    let ph = (atan2(sum.y, sum.x) + 3.14159265) / 6.2831853;
    let it = clamp(length(sum) / (3.0 * sigma), 0.0, 1.0);
    return NR(vec4f(v, ph, it, 0.0), vec4f(0.0));
}
// Curvature at the shaded point (c.curv, 1/m, + convex): fac 0.5 on flat surfaces, saturating at 1/radius
fn nl_curvature(radius: f32, c: NCtx) -> NR {
    let s = c.curv * max(radius, 1e-6);
    return NR(vec4f(clamp(0.5 + 0.5 * s, 0.0, 1.0), clamp(s, 0.0, 1.0), clamp(-s, 0.0, 1.0), c.curv), vec4f(0.0));
}
