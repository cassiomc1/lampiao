// ---------------------------------------------------------------- indirect light: one screen-space bounce (SSGI)
// Reads the already lit color of the surrounding geometry and returns the irradiance reaching the point (half resolution).
@group(1) @binding(0) var t_color: texture_2d<f32>;
@group(1) @binding(1) var t_depth: texture_depth_2d;
@group(1) @binding(2) var smp: sampler;

struct GsOut { @builtin(position) p: vec4f, @location(0) uv: vec2f };
@vertex
fn vs(@builtin(vertex_index) i: u32) -> GsOut {
    let x = f32((i << 1u) & 2u); let y = f32(i & 2u);
    var o: GsOut;
    o.p = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2f(x, y);
    return o;
}

// world position of a depth texel (reversed Z, like the fog and the DOF)
fn wp_at(uv: vec2f, d: f32) -> vec3f {
    let c = fr.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, max(d, 1e-7), 1.0);
    return c.xyz / c.w;
}

@fragment
fn fs(i: GsOut) -> @location(0) vec4f {
    let dims = vec2i(textureDimensions(t_depth));
    let pc = clamp(vec2i(i.uv * vec2f(dims)), vec2i(0), dims - 1);
    let d = textureLoad(t_depth, pc, 0);
    let ro = fr.cam_pos.xyz;
    let wp = wp_at(i.uv, d);
    // derivatives before any early exit: inside a branch they use neighbours that already exited the shader
    // (undefined on the GPU, and the image changed from one run to the next)
    let nn = cross(dpdx(wp), dpdy(wp));
    if (d <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    if (distance(wp, ro) > 45.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    if (dot(nn, nn) < 1e-14) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    var n = normalize(nn);
    if (dot(n, ro - wp) < 0.0) { n = -n; }
    // orthonormal basis around the normal
    let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.9);
    let tx = normalize(cross(up, n));
    let ty = cross(n, tx);
    // fixed per-pixel rotation: the sample pattern does not flicker between frames
    let ang = fract(52.9829189 * fract(dot(i.p.xy, vec2f(0.06711056, 0.00583715)))) * 6.2831853;
    var acc = vec3f(0.0);
    let nr = 8u;
    for (var k = 0u; k < nr; k++) {
        let a = f32(k) * 2.39996323 + ang;
        let r = sqrt((f32(k) + 0.5) / f32(nr));
        let z = sqrt(max(1.0 - r * r, 0.0));
        let rd = normalize(tx * (r * cos(a)) + ty * (r * sin(a)) + n * z);
        var t0 = 0.02;
        for (var s = 0u; s < 10u; s++) {
            t0 *= 1.6;
            let p = wp + n * 0.015 + rd * t0;
            let zp = distance(p, ro);
            let c = fr.view_proj * vec4f(p, 1.0);
            if (c.w <= 0.0) { break; }
            let nd = c.xyz / c.w;
            let uvr = vec2f(nd.x * 0.5 + 0.5, 0.5 - nd.y * 0.5);
            if (any(abs(nd.xy) > vec2f(1.0)) || nd.z <= 0.0) { break; }
            let ds = textureLoad(t_depth, clamp(vec2i(uvr * vec2f(dims)), vec2i(0), dims - 1), 0);
            if (ds <= 0.0) { continue; }
            let zs = distance(wp_at(uvr, ds), ro);
            // the sampled surface is in front of the ray: the ray hit it (compares camera distance)
            if (zs < zp - (0.02 + zp * 0.03)) {
                acc += min(textureSampleLevel(t_color, smp, uvr, 0.0).rgb, vec3f(8.0));
                break;
            }
        }
    }
    // mean diffusion of what arrives (≈ albedo/π): the light hitting around becomes light reflected here
    return vec4f(min(acc / f32(nr), vec3f(6.0)) * 0.25, 1.0);
}
