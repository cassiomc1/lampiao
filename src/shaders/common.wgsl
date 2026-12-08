// ---------------------------------------------------------------- comum: quadro, luzes, sombras, céu, ruído
struct Fog {
    lo: vec4f,    // xyz canto mínimo (mundo), w densidade mínima
    hi: vec4f,    // xyz canto máximo, w densidade máxima
    col: vec4f,   // cor de espalhamento, w anisotropia
    p: vec4f,     // x escala do ruído
};
struct Frame {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    cam_pos: vec4f,   // xyz, w tempo
    env: vec4f,       // força do mundo, amanhecer, rotação do HDRI, exposição (stops)
    dawn_col: vec4f,  // cor do amanhecer, w bloom
    res: vec4f,       // largura, altura (interna), ss, nº de luzes
    misc: vec4f,      // nº de névoas, passos da névoa, limiar do bloom, índice do quadro
    bounce: vec4f,    // irradiância indireta aproximada (rgb)
    cam_bg: vec4f,    // fundo só-câmera (rgb), w liga
    flags: vec4f,     // x film transparente (Cycles: Film > Transparent)
    fogs: array<Fog, 4>,
};
struct Light {
    pos: vec4f,   // xyz, w tipo (0 ponto, 1 spot, 2 sol, 3 área)
    dir: vec4f,   // xyz direção (para onde aponta), w raio/tamanho
    col: vec4f,   // rgb intensidade, w 1ª camada de sombra (-1 sem sombra)
    spot: vec4f,  // cos(meio ângulo), largura do blend (ou shape/visible em área), usa na névoa (1/0), resolução da sombra
    u_axis: vec4f, // eixo X da luz área + size_x (w = 0: modo clássico)
    v_axis: vec4f, // eixo Y da luz área + size_y
};
struct Mat {
    base: vec4f,
    emit: vec4f,
    p0: vec4f,    // rugosidade, metal, transmissão, escala da textura
    p1: vec4f,    // relevo, molhado, caixa(0/1), reboco(0/1)
    tint: vec4f,  // rgb, w tem albedo
    plaster: vec4f,
    f: vec4f,     // tem relevo, relevo é normal map, tem tex. de emissão, tem metal/rugosidade
    flame: vec4f, // máscara da chama: brilho 0..1, altura 0..1
    g: vec4f,     // x alpha test
    x: vec4f,     // x id do grafo de nós + 1, y relevo do grafo (m)
    p2: vec4f,    // Principled: ior, coat, coat_rough, sheen
    p3: vec4f,    // Principled: sheen_tint.rgb, aniso
    p4: vec4f,    // Principled: spec_tint.rgb, thin_film (nm)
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
@group(0) @binding(9) var<storage, read> ngp: array<vec4f>;   // entradas animadas dos grafos de nós

const PI: f32 = 3.14159265;

// Difusa rugosa (Oren-Nayar "EON": base de Fujii + lóbulo de multi-espalhamento que devolve a energia perdida),
// o modelo do Diffuse Roughness do Cycles/OpenPBR. Devolve π·f para o albedo `rho`; com sg = 0 é exatamente rho.
// eon_g(μ) = (1/π)∫(s/t)μᵢdωᵢ, ajustado por mínimos quadrados em (1-μ) (erro < 0.0012); 0.072495 é sua média 2∫g μ dμ.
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
// radiância do céu numa direção (HDRI × força, misturado com o amanhecer)
fn sky(d: vec3f) -> vec3f {
    let e = textureSampleLevel(env_tex, lin, equirect(rotz(d, -fr.env.z)), 0.0).rgb;
    return mix(e, fr.dawn_col.rgb, fr.env.y) * fr.env.x;
}
// irradiância difusa do céu na normal n
fn sky_irr(n: vec3f) -> vec3f {
    let e = textureSampleLevel(irr_tex, lin, equirect(rotz(n, -fr.env.z)), 0.0).rgb;
    return mix(e, fr.dawn_col.rgb * PI, fr.env.y) * fr.env.x;
}

// ruído de gradiente 3D + fbm (aproxima o Noise Texture do Blender: saída ~0..1 centrada em 0.5)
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

// ---------------------------------------------------------------- sombras
fn shadow_layer(l: Light, p: vec3f) -> i32 {
    let base = i32(l.col.w);
    if (base < 0) { return -1; }
    if (u32(l.pos.w) == 0u) {     // ponto: escolhe a face do cubo (+X -X +Y -Y +Z -Z)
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
    // PCSS: penumbra pelo tamanho da luz (raio R), como as luzes macias do Cycles
    let tanhf = 1.0 / max(length(vec3f(m[0].x, m[1].x, m[2].x)), 1e-4);
    let near = clamp(R, 0.004, 0.05);   // = shadow_near() do world.rs
    var far = 150.0;
    if (lt == 0u) { far = 120.0; }
    let zr = c.w;
    let k = R / (2.0 * tanhf);                       // raio da luz em uv a 1 m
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
// irradiância que a luz `l` entrega no ponto p (sem o termo N·L); devolve direção para a luz em ld
fn light_irr(l: Light, p: vec3f, ld: ptr<function, vec3f>) -> vec3f {
    let t = u32(l.pos.w);
    if (t == 4u) { *ld = vec3f(0.0, 0.0, 1.0); return vec3f(0.0); }
    if (t == 2u) { *ld = -l.dir.xyz; return l.col.rgb; }
    let d = l.pos.xyz - p;
    let d2 = max(dot(d, d), 1e-4);
    let L = d * inverseSqrt(d2);
    *ld = L;
    // queda "soft falloff" do Blender 4+: 1/(d²+r²) (esfera/disco de raio r); área = disco de mesma área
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

// sombra com 1 amostra (névoa: o raymarch já suaviza)
fn shadow1(l: Light, p: vec3f) -> f32 {
    let layer = shadow_layer(l, p);
    if (layer < 0) { return 1.0; }
    let c = smats[layer] * vec4f(p, 1.0);
    if (c.w <= 0.0) { return 1.0; }
    let ndc = c.xyz / c.w;
    if (any(abs(ndc.xy) > vec2f(1.0)) || ndc.z > 1.0 || ndc.z < 0.0) { return 1.0; }
    return textureSampleCompareLevel(shadow_tex, shadow_cmp, vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5), layer, ndc.z - 0.001);
}

// ponto sobre uma face de alguma caixa de névoa (até 4 mm), dentro do retângulo da face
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

// visibilidade do céu (0..1) pelos mapas de oclusão (luzes tipo 4), ponderada pela normal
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
