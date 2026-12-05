// ---------------------------------------------------------------- luz indireta: um rebatimento por tela (SSGI)
// Lê a cor já iluminada da geometria em volta e devolve a irradiância que chega no ponto (meia resolução).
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

// mundo de um texel de profundidade (Z invertido, como a névoa e o DOF)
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
    // derivadas antes de qualquer saída: dentro de um desvio elas usam vizinhos que já saíram do shader
    // (valor indefinido na GPU, e a imagem mudava de uma execução para outra)
    let nn = cross(dpdx(wp), dpdy(wp));
    if (d <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    if (distance(wp, ro) > 45.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    if (dot(nn, nn) < 1e-14) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    var n = normalize(nn);
    if (dot(n, ro - wp) < 0.0) { n = -n; }
    // base ortonormal em volta da normal
    let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.9);
    let tx = normalize(cross(up, n));
    let ty = cross(n, tx);
    // giro fixo por pixel: o padrão das amostras não cintila entre quadros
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
            // a superfície amostrada está à frente do raio: o raio bateu nela (compara distância de câmera)
            if (zs < zp - (0.02 + zp * 0.03)) {
                acc += min(textureSampleLevel(t_color, smp, uvr, 0.0).rgb, vec3f(8.0));
                break;
            }
        }
    }
    // difusão média do que chega (≈ albedo/π): a luz que bate em volta vira luz refletida aqui
    return vec4f(min(acc / f32(nr), vec3f(6.0)) * 0.25, 1.0);
}
