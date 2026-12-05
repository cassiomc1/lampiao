// ---------------------------------------------------------------- efeitos de câmera: acúmulo (borrão de movimento), profundidade de campo, contorno
struct Fx {
    prm: vec4f,   // x peso do acúmulo, y near da câmera, z largura do contorno (px), w limiar do contorno (0 = sem contorno)
    dof: vec4f,   // x distância de foco, y escala do CoC (px·m), z CoC máximo (px), w liga (1/0)
    ink: vec4f,   // cor do contorno
    res: vec4f,   // largura, altura, 1/largura, 1/altura
};
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dep: texture_depth_2d;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var<uniform> fx: Fx;

struct FsOut { @builtin(position) p: vec4f, @location(0) uv: vec2f };
@vertex
fn vs(@builtin(vertex_index) i: u32) -> FsOut {
    let x = f32((i << 1u) & 2u); let y = f32(i & 2u);
    var o: FsOut;
    o.p = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2f(x, y);
    return o;
}

@fragment
fn fs_acc(i: FsOut) -> @location(0) vec4f {
    return vec4f(textureSampleLevel(src, smp, i.uv, 0.0).rgb * fx.prm.x, 1.0);
}

// profundidade linear (m) a partir do Z invertido infinito
fn zlin(pc: vec2i) -> f32 {
    let dims = vec2i(textureDimensions(dep));
    let d = textureLoad(dep, clamp(pc, vec2i(0), dims - 1), 0);
    if (d <= 0.0) { return 1e6; }
    return fx.prm.y / d;
}
fn coc(z: f32) -> f32 {
    return min(fx.dof.y * abs(z - fx.dof.x) / max(z, 1e-3), fx.dof.z);
}

@fragment
fn fs_fx(i: FsOut) -> @location(0) vec4f {
    let pc = vec2i(i.p.xy);
    let sp = textureLoad(src, pc, 0);
    var col = sp.rgb;
    let alpha = sp.a;
    let zc = zlin(pc);
    if (fx.dof.w > 0.5) {
        let cc = coc(zc);
        if (cc > 0.6) {
            var acc = col; var wsum = 1.0;
            let n = 48;
            let ga = 2.39996323;
            for (var k = 1; k <= n; k++) {
                let r = sqrt(f32(k) / f32(n)) * cc * 0.5;
                let a = f32(k) * ga;
                let q = pc + vec2i(round(vec2f(cos(a), sin(a)) * r));
                let zs = zlin(q);
                var cs = coc(zs);
                if (zs > zc) { cs = min(cs, cc); }   // fundo não vaza sobre a frente
                let w = clamp(cs * 0.5 - r + 1.0, 0.0, 1.0);
                acc += textureLoad(src, clamp(q, vec2i(0), vec2i(fx.res.xy) - 1), 0).rgb * w;
                wsum += w;
            }
            col = acc / wsum;
        }
    }
    if (fx.prm.w > 0.0) {   // contorno de tinta: descontinuidade de profundidade
        let o = i32(max(fx.prm.z, 1.0));
        var e = 0.0;
        for (var k = 0; k < 4; k++) {
            let d = array<vec2i, 4>(vec2i(o, 0), vec2i(-o, 0), vec2i(0, o), vec2i(0, -o))[k];
            let zn = zlin(pc + d);
            e = max(e, (zn - zc) / min(zn, zc));
        }
        col = mix(col, fx.ink.rgb, smoothstep(fx.prm.w, fx.prm.w * 1.6, e));
    }
    return vec4f(col, alpha);
}
