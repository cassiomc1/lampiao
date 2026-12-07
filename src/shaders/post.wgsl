// ---------------------------------------------------------------- pós: bloom (cadeia de mips) + exposição + AgX
struct P { texel: vec4f, prm: vec4f };   // texel da fonte (xy), prm: x modo(0 pré-filtro,1 reduz,2 amplia), y limiar, z intensidade, w exposição
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<uniform> pp: P;
@group(0) @binding(3) var bloom: texture_2d<f32>;
@group(0) @binding(4) var lut: texture_3d<f32>;   // AgX do OCIO do Blender: N×N×(K·N), uma fatia por look

struct FsOut { @builtin(position) p: vec4f, @location(0) uv: vec2f };
@vertex
fn vs(@builtin(vertex_index) i: u32) -> FsOut {
    let x = f32((i << 1u) & 2u); let y = f32(i & 2u);
    var o: FsOut;
    o.p = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2f(x, y);
    return o;
}

fn down13(uv: vec2f) -> vec3f {
    let t = pp.texel.xy;
    let a = textureSampleLevel(src, smp, uv + t * vec2f(-2., -2.), 0.).rgb;
    let b = textureSampleLevel(src, smp, uv + t * vec2f(0., -2.), 0.).rgb;
    let c = textureSampleLevel(src, smp, uv + t * vec2f(2., -2.), 0.).rgb;
    let d = textureSampleLevel(src, smp, uv + t * vec2f(-2., 0.), 0.).rgb;
    let e = textureSampleLevel(src, smp, uv, 0.).rgb;
    let f = textureSampleLevel(src, smp, uv + t * vec2f(2., 0.), 0.).rgb;
    let g = textureSampleLevel(src, smp, uv + t * vec2f(-2., 2.), 0.).rgb;
    let h = textureSampleLevel(src, smp, uv + t * vec2f(0., 2.), 0.).rgb;
    let ii = textureSampleLevel(src, smp, uv + t * vec2f(2., 2.), 0.).rgb;
    let j = textureSampleLevel(src, smp, uv + t * vec2f(-1., -1.), 0.).rgb;
    let k = textureSampleLevel(src, smp, uv + t * vec2f(1., -1.), 0.).rgb;
    let l = textureSampleLevel(src, smp, uv + t * vec2f(-1., 1.), 0.).rgb;
    let m = textureSampleLevel(src, smp, uv + t * vec2f(1., 1.), 0.).rgb;
    return e * 0.125 + (a + c + g + ii) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
}

@fragment
fn fs_bloom(i: FsOut) -> @location(0) vec4f {
    let mode = u32(pp.prm.x);
    if (mode == 2u) {    // ampliação (tenda 3×3), somada por blending
        let t = pp.texel.xy;
        var s = textureSampleLevel(src, smp, i.uv, 0.).rgb * 4.0;
        s += (textureSampleLevel(src, smp, i.uv + vec2f(-t.x, 0.), 0.).rgb + textureSampleLevel(src, smp, i.uv + vec2f(t.x, 0.), 0.).rgb
            + textureSampleLevel(src, smp, i.uv + vec2f(0., -t.y), 0.).rgb + textureSampleLevel(src, smp, i.uv + vec2f(0., t.y), 0.).rgb) * 2.0;
        s += textureSampleLevel(src, smp, i.uv + vec2f(-t.x, -t.y), 0.).rgb + textureSampleLevel(src, smp, i.uv + vec2f(t.x, -t.y), 0.).rgb
           + textureSampleLevel(src, smp, i.uv + vec2f(-t.x, t.y), 0.).rgb + textureSampleLevel(src, smp, i.uv + vec2f(t.x, t.y), 0.).rgb;
        return vec4f(s / 16.0, 1.0);
    }
    var c = down13(i.uv);
    if (mode == 0u) {    // pré-filtro: só o que passa do limiar (joelho suave), já com a exposição
        c = c * pp.prm.w;
        let br = max(c.r, max(c.g, c.b));
        let th = pp.prm.y; let kn = th * 0.5;
        var rq = clamp(br - th + kn, 0.0, 2.0 * kn);
        rq = rq * rq / (4.0 * kn + 1e-4);
        c = c * max(rq, br - th) / max(br, 1e-4);
        c = min(c, vec3f(60.0));
    }
    return vec4f(c, 1.0);
}

// ---- AgX (base + look "Punchy"), como no Blender 4+
fn agx_contrast(x: vec3f) -> vec3f {
    let x2 = x * x; let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
fn agx(c: vec3f, punchy: bool) -> vec3f {
    let m = mat3x3f(vec3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
                    vec3f(0.0784335999999992, 0.878468636469772, 0.0784336),
                    vec3f(0.0792237451477643, 0.0791661274605434, 0.879142973793104));
    let mi = mat3x3f(vec3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
                     vec3f(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
                     vec3f(-0.0990297440797205, -0.0989611768448433, 1.15107367264116));
    let lo = -12.47393; let hi = 4.026069;
    var v = m * max(c, vec3f(1e-10));
    v = clamp(log2(v), vec3f(lo), vec3f(hi));
    v = (v - lo) / (hi - lo);
    v = agx_contrast(v);
    if (punchy) {
        v = pow(max(v, vec3f(0.0)), vec3f(1.35));
        let l = dot(v, vec3f(0.2126, 0.7152, 0.0722));
        v = l + 1.4 * (v - l);
    }
    v = mi * v;
    return clamp(v, vec3f(0.0), vec3f(1.0));   // já em espaço de exibição (≈ sRGB)
}

// Saída linear de cena (EXR): exposição e bloom, sem a transformação de exibição (como o EXR do Blender);
// cor pré-multiplicada pelo alfa, a convenção do EXR (fundo transparente = 0 0 0 0).
@fragment
fn fs_lin(i: FsOut) -> @location(0) vec4f {
    let s = textureSampleLevel(src, smp, i.uv, 0.);
    var c = s.rgb * pp.prm.w;
    if (pp.prm.z != 0.0) {
        c += textureSampleLevel(bloom, smp, i.uv, 0.).rgb * pp.prm.z;
    }
    return vec4f(c * s.a, s.a);
}

// ---- Khronos PBR Neutral tone mapper (preserves brand/e-commerce colors without hue shift)
fn khronos_pbr_neutral(color_in: vec3f) -> vec3f {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    var color = max(color_in, vec3f(0.0));
    let x = min(color.r, min(color.g, color.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    color -= vec3f(offset);
    let peak = max(color.r, max(color.g, color.b));
    if (peak >= start_compression) {
        let d = 1.0 - start_compression;
        let new_peak = 1.0 - d * d / (peak + d - start_compression);
        color *= new_peak / peak;
        let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
        color = mix(color, vec3f(new_peak), g);
    }
    // linear -> sRGB display
    let lo = color * 12.92;
    let hi = 1.055 * pow(max(color, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055;
    return clamp(select(hi, lo, color <= vec3f(0.0031308)), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_tone(i: FsOut) -> @location(0) vec4f {
    let s = textureSampleLevel(src, smp, i.uv, 0.);
    var c = s.rgb * pp.prm.w;
    if (pp.prm.z != 0.0) {
        c += textureSampleLevel(bloom, smp, i.uv, 0.).rgb * pp.prm.z;
    }
    if (pp.prm.y < -0.5) {
        return vec4f(khronos_pbr_neutral(c), s.a);
    }
    // LUT 3D exata do Blender (shaper log2 em [-12.47393, 6.5]); a fórmula agx() fica como referência
    let n = f32(textureDimensions(lut).x);
    let u = clamp((log2(max(c, vec3f(1e-10))) + 12.47393) / (6.5 + 12.47393), vec3f(0.0), vec3f(1.0));
    let tc = (u * (n - 1.0) + 0.5) / n;
    let nz = f32(textureDimensions(lut).z);
    let o = textureSampleLevel(lut, smp, vec3f(tc.xy, (tc.z * n + pp.prm.y * n) / nz), 0.0).rgb;
    return vec4f(o, s.a);
}
