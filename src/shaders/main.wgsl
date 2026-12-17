// ---------------------------------------------------------------- main pass: PBR materials + lights with shadows
@group(1) @binding(0) var t_albedo: texture_2d<f32>;
@group(1) @binding(1) var t_bump: texture_2d<f32>;
@group(1) @binding(2) var t_extra: texture_2d<f32>;
@group(1) @binding(3) var s_rep: sampler;

struct VIn {
    @location(0) pos: vec3f,
    @location(1) nrm: vec3f,
    @location(2) uv: vec2f,
    @location(3) gen: vec3f,
    @location(4) opos: vec3f,
    @location(5) m0: vec4f,
    @location(6) m1: vec4f,
    @location(7) m2: vec4f,
    @location(8) m3: vec4f,
    @location(9) prm: vec4f,   // material id, emission (strength; <0 = from the material), flame, -
};
struct VOut {
    @builtin(position) clip: vec4f,
    @location(0) wpos: vec3f,
    @location(1) nrm: vec3f,
    @location(2) uv: vec2f,
    @location(3) gen: vec3f,
    @location(4) opos: vec3f,
    @location(5) onrm: vec3f,
    @location(6) @interpolate(flat) prm: vec4f,
    @location(7) @interpolate(flat) oloc: vec4f,
};

@vertex
fn vs(v: VIn, @builtin(instance_index) iid: u32) -> VOut {
    let m = mat4x4f(v.m0, v.m1, v.m2, v.m3);
    let w = m * vec4f(v.pos, 1.0);
    let a = m[0].xyz; let b = m[1].xyz; let c = m[2].xyz;
    let cof = mat3x3f(cross(b, c), cross(c, a), cross(a, b));   // inverse transpose (up to scale)
    var o: VOut;
    o.clip = fr.view_proj * w;
    o.wpos = w.xyz;
    o.nrm = normalize(cof * v.nrm);
    o.uv = v.uv; o.gen = v.gen; o.opos = v.opos; o.onrm = v.nrm;
    o.prm = v.prm;
    o.oloc = vec4f(v.m3.xyz, f32(iid));
    return o;
}

fn ggx(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: vec3f) -> vec3f {
    let h = normalize(v + l);
    let a = max(rough * rough, 0.002);
    let a2 = a * a;
    let nh = max(dot(n, h), 0.0); let nv = max(dot(n, v), 1e-4); let nl = max(dot(n, l), 1e-4);
    let dd = nh * nh * (a2 - 1.0) + 1.0;
    let D = a2 / (PI * dd * dd);
    let k = a * 0.5;
    let G = (nv / (nv * (1.0 - k) + k)) * (nl / (nl * (1.0 - k) + k));
    let F = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    return D * G * F / (4.0 * nv * nl);
}

struct Tri { w: vec3f, uvx: vec2f, uvy: vec2f, uvz: vec2f };
fn tri(p: vec3f, n: vec3f) -> Tri {
    var w = pow(abs(n), vec3f(4.0));
    w = w / max(w.x + w.y + w.z, 1e-4);
    let sg = bsign(n);
    return Tri(w, bx(p, sg), by(p, sg), bz(p, sg));
}
// Blender's BOX projection: X→(y,z), Y→(x,z), Z→(y,x), mirrored by the normal's side; image v points up
fn bsign(n: vec3f) -> vec3f {
    return vec3f(select(1.0, -1.0, n.x < 0.0), select(1.0, -1.0, n.y > 0.0), select(1.0, -1.0, n.z > 0.0));
}
fn bx(p: vec3f, s: vec3f) -> vec2f { return vec2f(s.x * p.y, -p.z); }
fn by(p: vec3f, s: vec3f) -> vec2f { return vec2f(s.y * p.x, -p.z); }
fn bz(p: vec3f, s: vec3f) -> vec2f { return vec2f(s.z * p.y, -p.x); }

struct FOut { @location(0) c: vec4f };

// material texture for the `image` node (0 color, 1 emission/extra, 2 bump); an unlinked UV uses the UV derivatives
fn n_img(slot: u32, uv: vec2f, lk: u32, c: NCtx) -> vec4f {
    if (lk == 0u) {
        if (slot == 1u) { return textureSampleGrad(t_extra, s_rep, uv, c.duvx, c.duvy); }
        if (slot == 2u) { return textureSampleGrad(t_bump, s_rep, uv, c.duvx, c.duvy); }
        return textureSampleGrad(t_albedo, s_rep, uv, c.duvx, c.duvy);
    }
    if (slot == 1u) { return textureSampleLevel(t_extra, s_rep, uv, 0.0); }
    if (slot == 2u) { return textureSampleLevel(t_bump, s_rep, uv, 0.0); }
    return textureSampleLevel(t_albedo, s_rep, uv, 0.0);
}
// approximate AO in raster (upward-facing hemisphere); in path it is geometric (BVH)
fn n_ao(c: NCtx, dist: f32) -> f32 {
    return clamp(0.5 + 0.5 * c.n.z, 0.15, 1.0);
}

@fragment
fn fs(i: VOut, @builtin(front_facing) ff: bool) -> FOut {
    let m = mats[u32(i.prm.x)];
    let sc = m.p0.w;
    // derivatives computed here (uniform control flow) to sample inside the branches
    let uv = i.uv * sc;
    let duvx = dpdx(uv); let duvy = dpdy(uv);
    let op = i.opos * sc;
    let dopx = dpdx(op); let dopy = dpdy(op);
    let dpx = dpdx(i.wpos); let dpy = dpdy(i.wpos);
    let ruvx = dpdx(i.uv); let ruvy = dpdy(i.uv);
    let gen_z = i.gen.z;

    var n = normalize(i.nrm);
    if (!ff) { n = -n; }
    let v = normalize(fr.cam_pos.xyz - i.wpos);
    // curvature from how the normal turns across the pixel (uniform control flow, used by the curvature node)
    let dnx = dpdx(n); let dny = dpdy(n);
    let curv = 0.5 * (dot(dnx, dpx) / max(dot(dpx, dpx), 1e-20) + dot(dny, dpy) / max(dot(dpy, dpy), 1e-20));

    var albedo = m.base.rgb;
    var alpha = m.base.a;
    var rough = m.p0.x;
    var metal = m.p0.y;
    var texc = vec3f(1.0);
    var height = 0.0;
    var has_h = false;
    let box = m.p1.z > 0.5;
    let tw = tri(op, normalize(i.onrm));
    let bs = bsign(normalize(i.onrm));
    let gxx = bx(dopx, bs); let gxy = bx(dopy, bs);
    let gyx = by(dopx, bs); let gyy = by(dopy, bs);
    let gzx = bz(dopx, bs); let gzy = bz(dopy, bs);
    if (m.tint.w > 0.5) {
        var t: vec4f;
        if (box) {
            t = textureSampleGrad(t_albedo, s_rep, tw.uvx, gxx, gxy) * tw.w.x
              + textureSampleGrad(t_albedo, s_rep, tw.uvy, gyx, gyy) * tw.w.y
              + textureSampleGrad(t_albedo, s_rep, tw.uvz, gzx, gzy) * tw.w.z;
        } else {
            t = textureSampleGrad(t_albedo, s_rep, uv, duvx, duvy);
        }
        texc = t.rgb;
        albedo = t.rgb * m.tint.rgb;
        alpha *= t.a;
    }
    // material nodes (JSON graph): override the outputs the graph links
    let gid = u32(m.x.x + 0.5);
    var gf = 0u; var gemit = vec3f(0.0); var gh = 0.0;
    var transm = m.p0.z;
    if (gid > 0u) {
        var cx: NCtx;
        cx.gen = i.gen; cx.obj = i.opos; cx.uv = i.uv; cx.wpos = i.wpos; cx.n = n; cx.v = v; cx.t = fr.cam_pos.w;
        let ng_raw = cross(dpx, dpy);
        cx.ng = select(n, normalize(ng_raw) * select(-1.0, 1.0, dot(ng_raw, n) >= 0.0), dot(ng_raw, ng_raw) > 1e-12);
        cx.mi = u32(i.prm.x); cx.duvx = ruvx; cx.duvy = ruvy;
        cx.obj_loc = i.oloc.xyz; cx.obj_id = i.oloc.w;
        cx.backfacing = select(1.0, 0.0, ff);
        cx.ray_flags = 1u;
        cx.ray_len = length(fr.cam_pos.xyz - i.wpos);
        cx.ray_depth = 0.0;
        let dp2p = cross(dpy, n); let dp1p = cross(n, dpx);
        let t_raw = dp2p * ruvx.x + dp1p * ruvy.x;
        let b_raw = dp2p * ruvx.y + dp1p * ruvy.y;
        let tb_inv = inverseSqrt(max(max(dot(t_raw, t_raw), dot(b_raw, b_raw)), 1e-12));
        cx.t_dir = t_raw * tb_inv;
        cx.b_dir = -b_raw * tb_inv;
        cx.curv = curv;
        let go = node_graph(gid, cx, NOut(albedo, alpha, rough, metal, vec3f(0.0), 0.0, transm, n, 0u));
        albedo = go.base; alpha = go.alpha; rough = go.rough; metal = go.metal; transm = go.transm;
        gf = go.flags; gemit = go.emit; gh = go.height;
        if ((gf & NF_NORMAL) != 0u) {
            let nn = normalize(go.normal);
            if (all(nn == nn)) { n = nn; }
        }
    }
    if (m.g.x > 0.5 && alpha < 0.5) { discard; }
    // bump from a height texture (or the GLB normal map)
    if (m.f.x > 0.5) {
        if (m.f.y > 0.5) {
            let tn = textureSampleGrad(t_bump, s_rep, uv, duvx, duvy).xyz * 2.0 - 1.0;
            let dp1 = dpx; let dp2 = dpy; let du1 = duvx; let du2 = duvy;
            let dp2perp = cross(dp2, n); let dp1perp = cross(n, dp1);
            let T = dp2perp * du1.x + dp1perp * du2.x;
            let B = dp2perp * du1.y + dp1perp * du2.y;
            let inv = inverseSqrt(max(max(dot(T, T), dot(B, B)), 1e-12));
            let nn = normalize(mat3x3f(T * inv, -B * inv, n) * vec3f(tn.xy * m.p1.x, max(tn.z, 0.05)));
            if (all(nn == nn)) { n = nn; }
        } else {
            if (box) {
                height = textureSampleGrad(t_bump, s_rep, tw.uvx, gxx, gxy).r * tw.w.x
                       + textureSampleGrad(t_bump, s_rep, tw.uvy, gyx, gyy).r * tw.w.y
                       + textureSampleGrad(t_bump, s_rep, tw.uvz, gzx, gzy).r * tw.w.z;
            } else {
                height = textureSampleGrad(t_bump, s_rep, uv, duvx, duvy).r;
            }
            has_h = true;
        }
    }
    // procedural plaster: stains + fine bump
    var hk = m.p1.x * 0.0005 / max(sc, 0.1);   // bump in meters (calibrated against Cycles)
    if (m.p1.w > 0.5) {
        let nz = fbm(i.opos * 3.0, 6);
        let c = m.plaster.rgb;
        albedo = mix(c * 0.62, c, smoothstep(0.35, 0.7, nz));
        height = fbm(i.opos * 60.0, 2);
        has_h = true; hk = 0.0006;
    }
    // wet floor: smooth, dark puddles
    if (m.p1.y > 0.0) {
        let wn = fbm(i.opos * 0.35, 6);
        let w = clamp((wn - (0.5 - m.p1.y * 0.2)) / max(0.56 - (0.5 - m.p1.y * 0.2), 1e-3), 0.0, 1.0);
        rough = mix(0.04, rough, w);
        albedo = mix(albedo, vec3f(0.02), (1.0 - w) * 0.55);
    }
    var occ = 1.0;   // glTF occlusion (R of an ORM texture): indirect light only
    if (m.f.w > 0.5) {
        let mr = textureSampleGrad(t_extra, s_rep, uv, duvx, duvy);
        rough *= mr.g; metal *= mr.b;
        if (m.f.w > 1.0) { occ = mix(1.0, mr.r, m.f.w - 1.0); }
    }
    if ((gf & NF_HEIGHT) != 0u) { height = gh; has_h = true; hk = m.x.y; }
    let dhx = dpdx(height); let dhy = dpdy(height);   // uniform flow
    if (has_h) {   // Mikkelsen bump from screen derivatives
        let dbx = dhx * hk; let dby = dhy * hk;
        let r1 = cross(dpy, n); let r2 = cross(n, dpx);
        let det = dot(dpx, r1);
        let grad = sign(det) * (dbx * r1 + dby * r2);
        let nn = normalize(abs(det) * n - grad);
        if (all(nn == nn)) { n = nn; }
    }
    rough = clamp(rough, 0.03, 1.0);

    // emission
    var ek = m.emit.w;
    if (i.prm.y >= 0.0) { ek = i.prm.y; }
    var emission = m.emit.rgb * ek;
    if (m.f.z > 0.5) {
        emission = textureSampleGrad(t_extra, s_rep, uv, duvx, duvy).rgb * ek;
    }
    if ((gf & NF_EMIT) != 0u) { emission = gemit * ek; }
    if (m.flame.y > 0.0 && i.prm.z > 0.0) {   // painted flame: high brightness × close to the top of the model
        let lum = dot(texc, vec3f(0.2126, 0.7152, 0.0722));
        let mk = clamp((lum - m.flame.x) / (m.flame.y - m.flame.x), 0.0, 1.0) * clamp((gen_z - m.flame.z) / (m.flame.w - m.flame.z), 0.0, 1.0);
        emission += texc * mk * i.prm.z;
    }

    if (m.g.z > 0.5) {   // emission only
        var fo: FOut;
        fo.c = vec4f(emission, alpha);
        return fo;
    }
    // subsurface (Cycles: Subsurface Weight/Radius): light passes through skin/wax and exits blurred on the other side
    let sss = m.g.w;
    let wrap = sss * clamp(m.plaster.w * 25.0, 0.0, 0.9);
    // per-object ray visibility (Cycles: Object > Visibility): diffuse/glossy off
    let vb = u32(i.prm.w + 0.5);
    let vdf = select(1.0, 0.0, (vb & 1u) != 0u);
    let vgl = select(1.0, 0.0, (vb & 2u) != 0u);
    var f0 = mix(vec3f(0.04), albedo, metal);
    if (abs(m.p2.x - 1.45) > 1e-4 || any(m.p4.xyz != vec3f(1.0))) {
        let r0 = (m.p2.x - 1.0) / max(m.p2.x + 1.0, 1e-4);
        f0 = mix(vec3f(r0 * r0) * m.p4.xyz, albedo, metal);
    }
    var coat = m.p2.y;
    var coat_r = max(m.p2.z, 0.03);
    // Rain-skin: dielectric wet film + capillary microdroplets (AllWeatherJS rain-skin.js).
    var rs_bead_mask = 0.0;
    var rs_bead_n = n;
    let rs_water = clamp(m.p5.x, 0.0, 1.0);
    if (rs_water > 0.0001) {
        let rs_scale = max(m.p5.y, 1e-4);
        let chart = i.uv * rs_scale;
        let su = ruvx * rs_scale;
        let sv = ruvy * rs_scale;
        let width = sqrt(max(dot(su, su), dot(sv, sv)));
        // Wet dielectric film darkening + smooth water clearcoat.
        albedo = mix(albedo, albedo * vec3f(0.72, 0.79, 0.78), rs_water);
        rough = mix(rough, min(rough, 0.08), rs_water * 0.72);
        coat = max(coat, rs_water * 0.85);
        coat_r = mix(coat_r, 0.025, rs_water);
        if (width < 0.0034) {
            let det = su.x * sv.y - su.y * sv.x;
            if (abs(det) >= 1e-16) {
                var cap = aw_cap(chart * 119.0, width * 119.0, rs_water);
                if (width < 0.00127) {
                    let fine = aw_cap(chart * 338.0 + vec2f(0.73, 0.27), width * 338.0, rs_water * 0.7);
                    if (fine.z > cap.z) { cap = fine; }
                }
                if (cap.z > 0.0001) {
                    var ax = (dpx * sv.y - dpy * su.y) * sign(det);
                    let ay = (dpy * su.x - dpx * sv.x) * sign(det);
                    ax -= n * dot(ax, n);
                    let len2 = dot(ax, ax);
                    if (len2 > 1e-24) {
                        let t_ax = ax * inverseSqrt(len2);
                        let b_ax = cross(n, t_ax) * sign(dot(ay, cross(n, t_ax)));
                        let hh = cap.xy * 0.959;
                        let curved = normalize(n * sqrt(max(0.01, 1.0 - dot(hh, hh))) + t_ax * hh.x + b_ax * hh.y);
                        if (all(curved == curved)) {
                            rs_bead_mask = cap.z * smoothstep(0.03, 0.24, max(dot(v, n), 0.0));
                            rs_bead_n = curved;
                            n = normalize(mix(n, curved, rs_bead_mask));
                            rough = mix(rough, 0.03, rs_bead_mask);
                            coat = max(coat, rs_bead_mask);
                        }
                    }
                }
            }
        }
    }
    let sheen = m.p2.w;
    let sheen_t = m.p3.xyz;
    let dif = albedo * (1.0 - metal) * (1.0 - transm);
    var col = vec3f(0.0);
    var nl_ = u32(fr.res.w);
    var bnc = fr.bounce.rgb;
    if (fr.bounce.w > 0.5 && on_fog_border(i.wpos)) { nl_ = 0u; bnc = vec3f(0.0); }
    for (var k = 0u; k < nl_; k++) {
        let l = lights[k];
        var ld: vec3f;
        let e = light_irr(l, i.wpos, &ld);
        var ndl = dot(n, ld);
        let lt = u32(l.pos.w);
        if ((lt <= 1u || lt == 3u) && l.dir.w > 0.0) {   // sphere / area light (Blender size): lights past the horizon
            var rl = l.dir.w;
            if (lt == 3u) { rl = rl * 0.5642; }   // area: disc of the same area (side/√π)
            let sa = min(rl / max(length(l.pos.xyz - i.wpos), 1e-4), 1.0);
            if (ndl < sa) { ndl = max(ndl + sa, 0.0) * max(ndl + sa, 0.0) / (4.0 * sa); }
        }
        if (ndl <= 0.0 && wrap <= 0.0) { continue; }
        if (dot(e, e) < 1e-10) { continue; }
        var nd = ndl;
        if (sss > 0.0) { nd = clamp((ndl + wrap) / (1.0 + wrap), 0.0, 1.0); }
        let sh = shadow(l, i.wpos, n);
        let lit = nd * sh;
        let spec = select(vec3f(0.0), ggx(n, v, ld, rough, f0), ndl > 0.0);
        if (m.g.y > 0.5) {   // cel/toon: banded light, blob highlight
            let nb = m.g.y;
            let lq = min(floor(lit * nb + 0.5) / nb + 0.0001, 1.0);
            col += dif * vdf / PI * e * lq + step(0.5, length(spec)) * e * 0.05 * sh * vgl;
            continue;
        }
        var dif_l = dif;
        if (m.x.w > 0.0) { dif_l = eon(albedo, m.x.w, n, v, ld) * (1.0 - metal) * (1.0 - transm); }
        col += (dif_l * vdf / PI + spec * vgl) * e * lit;
        if (coat > 0.0 && ndl > 0.0) {
            col += coat * ggx(n, v, ld, coat_r, vec3f(0.04)) * vgl * e * lit;
        }
        if (sheen > 0.0 && ndl > 0.0) {
            col += sheen * sheen_t * pow(1.0 - max(dot(n, v), 0.0), 4.0) * (1.0 - metal) * (1.0 - transm) * vdf / PI * e * lit;
        }
        if (sss > 0.0) {   // subsurface: part of the light exits from the back (approximation of Cycles' SSS)
            let back = pow(clamp(dot(-ld, v), 0.0, 1.0), mix(8.0, 2.0, sss));
            col += dif * vdf / PI * e * sh * back * sss * 0.5;
        }
    }
    // sky + approximate indirect
    // glTF occlusion scales the sky and bounce light; select keeps every other material's arithmetic unchanged
    let svis = select(sky_vis(i.wpos, n) * occ, sky_vis(i.wpos, n), occ >= 1.0);
    let bnc_o = select(bnc * occ, bnc, occ >= 1.0);
    col += dif * vdf / PI * (sky_irr(n) * svis + bnc_o);
    let r = reflect(-v, n);
    let fres = f0 + (1.0 - f0) * pow(1.0 - max(dot(n, v), 0.0), 5.0);
    let spec_env = mix(sky(r), sky_irr(r) / PI, clamp(rough * 1.3, 0.0, 1.0));
    col += spec_env * fres * (1.0 - rough * 0.7) * svis * vgl;
    if (rs_bead_mask > 0.0001) {
        var sun_d = vec3f(0.0, 0.0, 1.0);
        var sun_c = vec3f(0.0);
        for (var k = 0u; k < nl_; k++) {
            let l = lights[k];
            if (u32(l.pos.w) == 2u) {
                sun_d = -l.dir.xyz;
                sun_c = l.col.rgb;
                break;
            }
        }
        let sky_ref = sky_irr(vec3f(0.0, 0.0, 1.0)) / PI;
        let bead = aw_bead_light(col, rs_bead_n, v, vec3f(0.0, 0.0, 1.0), sun_d, sun_c, sky_ref * svis);
        col = mix(col, bead, rs_bead_mask);
    }
    col += emission;

    if (transm > 0.0) {      // glass: transparent, more opaque when rough (frosted) and at grazing angles (Fresnel)
        let fr1 = pow(1.0 - max(dot(n, v), 0.0), 5.0);
        alpha = clamp(mix(0.06 + rough * 1.15, 1.0, fr1) * alpha, 0.0, 1.0);
        col += m.base.rgb * rough * (sky_irr(n) + fr.bounce.rgb) * 0.3 * vdf;
    }
    var o: FOut;
    o.c = vec4f(col, alpha);
    return o;
}
