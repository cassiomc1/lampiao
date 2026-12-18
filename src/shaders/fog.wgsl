// ---------------------------------------------------------------- sky + volumetric fog (raymarch with lights and shadows)
@group(1) @binding(0) var t_color: texture_2d<f32>;
@group(1) @binding(1) var t_depth: texture_depth_2d;
@group(1) @binding(2) var t_fog: texture_2d<f32>;
@group(1) @binding(3) var screen_smp: sampler;

struct FsOut { @builtin(position) p: vec4f, @location(0) uv: vec2f };
@vertex
fn vs(@builtin(vertex_index) i: u32) -> FsOut {
    let x = f32((i << 1u) & 2u); let y = f32(i & 2u);
    var o: FsOut;
    o.p = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2f(x, y);
    return o;
}

fn ign(p: vec2f) -> f32 {   // interleaved gradient noise (step jitter)
    return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715))));
}
fn hg(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}
fn box_t(ro: vec3f, rd: vec3f, lo: vec3f, hi: vec3f) -> vec2f {
    let inv = 1.0 / rd;
    let t0 = (lo - ro) * inv; let t1 = (hi - ro) * inv;
    let a = min(t0, t1); let b = max(t0, t1);
    return vec2f(max(max(a.x, a.y), a.z), min(min(b.x, b.y), b.z));
}
fn density(p: vec3f, nf: u32) -> vec4f {    // rgb scattering·density, w extinction
    var acc = vec4f(0.0);
    for (var k = 0u; k < nf; k++) {
        let f = fr.fogs[k];
        if (all(p >= f.lo.xyz) && all(p <= f.hi.xyz)) {
            let g = (p - f.lo.xyz) / max(f.hi.xyz - f.lo.xyz, vec3f(1e-4));
            let d = mix(f.lo.w, f.hi.w, fbm(g * f.p.x, 2));
            acc += vec4f(f.col.rgb * d, d);
        }
    }
    return acc;
}

// rebuilds the pixel ray (uv 0..1) from depth (reversed Z)
struct Ray { ro: vec3f, rd: vec3f, tmax: f32, sky: bool };
fn ray_at(uv: vec2f, d: f32) -> Ray {
    let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, max(d, 1e-7), 1.0);
    let wp4 = fr.inv_view_proj * ndc;
    let wp = wp4.xyz / wp4.w;
    let ro = fr.cam_pos.xyz;
    var rd = wp - ro;
    var tmax = length(rd);
    rd = rd / tmax;
    if (d <= 0.0) { tmax = 400.0; }
    return Ray(ro, rd, tmax, d <= 0.0);
}

// pass 1 (reduced resolution): accumulated scattering (rgb) + transmittance (a)
@fragment
fn fs_scatter(i: FsOut) -> @location(0) vec4f {
    let dims = vec2i(textureDimensions(t_depth));
    let pc = clamp(vec2i(i.uv * vec2f(dims)), vec2i(0), dims - 1);
    let d = textureLoad(t_depth, pc, 0);
    let r = ray_at(i.uv, d);
    let ro = r.ro; let rd = r.rd; let tmax = r.tmax;
    let nf = u32(fr.misc.x);
    if (nf == 0u) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    var t0 = 1e9; var t1 = 0.0;
    for (var k = 0u; k < nf; k++) {
        let f = fr.fogs[k];
        let tt = box_t(ro, rd, f.lo.xyz, f.hi.xyz);
        if (tt.y > max(tt.x, 0.0)) { t0 = min(t0, max(tt.x, 0.0)); t1 = max(t1, tt.y); }
    }
    t1 = min(t1, tmax);
    if (t1 <= t0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    let steps = max(u32(fr.misc.y), 4u);
    let dt = (t1 - t0) / f32(steps);
    let j = ign(i.p.xy);   // fixed pattern: does not flicker between frames
    var T = 1.0;
    var S = vec3f(0.0);
    let nl_ = u32(fr.res.w);
    let amb = (sky_irr(vec3f(0.0, 0.0, 1.0)) + sky_irr(vec3f(0.0, 0.0, -1.0))) / (2.0 * PI) + fr.bounce.rgb / PI;
    for (var s = 0u; s < steps; s++) {
        let t = t0 + (f32(s) + j) * dt;
        let p = ro + rd * t;
        let dn = density(p, nf);
        var em = vec3f(0.0);
        for (var q = 0u; q < nf; q++) {
            let f = fr.fogs[q];
            if (all(p >= f.lo.xyz) && all(p <= f.hi.xyz)) { em += f.p.yzw; }
        }
        let has_em = dot(em, em) > 0.0;
        if (dn.w <= 0.0 && !has_em) { continue; }
        if (dn.w <= 0.0) {
            S += T * em * dt;
            continue;
        }
        var g = 0.0;
        for (var q = 0u; q < nf; q++) {
            let f = fr.fogs[q];
            if (all(p >= f.lo.xyz) && all(p <= f.hi.xyz)) { g = f.col.w; break; }
        }
        var li = amb;
        for (var k = 0u; k < nl_; k++) {
            let l = lights[k];
            if (l.spot.z < 0.5) { continue; }
            var ld: vec3f;
            let e = light_irr(l, p, &ld);
            if (dot(e, e) < 1e-10) { continue; }
            li += e * hg(dot(rd, ld), g) * shadow1(l, p);
        }
        let ext = dn.w;
        let tr = exp(-ext * dt);
        S += T * (dn.rgb * li + em) * (1.0 - tr) / max(ext, 1e-6);
        T *= tr;
        if (T < 0.003) { break; }
    }
    return vec4f(S, T);
}

// pass 2 (internal resolution): sky + fog compositing
@fragment
fn fs(i: FsOut) -> @location(0) vec4f {
    let dims = vec2i(textureDimensions(t_depth));
    let pc = clamp(vec2i(i.uv * vec2f(dims)), vec2i(0), dims - 1);
    let d = textureLoad(t_depth, pc, 0);
    var col: vec3f;
    if (d <= 0.0) {
        col = select(sky(ray_at(i.uv, d).rd), fr.cam_bg.rgb, fr.cam_bg.w > 0.5);
    } else {
        col = textureLoad(t_color, pc, 0).rgb;
        if (fr.air0.y > 0.0 || fr.air0.z > 0.0) {
            let r = ray_at(i.uv, d);
            col = apply_air(col, r.ro, r.ro + r.rd * r.tmax);
        }
    }
    let fg = textureSampleLevel(t_fog, screen_smp, i.uv, 0.0);
    // transparent film: the background goes out with alpha 0 (the PNG can be composited on top)
    let a = select(1.0, 0.0, d <= 0.0 && fr.flags.x > 0.5);
    return vec4f(col * fg.a + fg.rgb, a);
}
