// ---------------------------------------------------------------- adds indirect light to the HDR (alpha untouched)
@group(0) @binding(0) var t_gi: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<uniform> str: vec4f;   // x = post.gi strength

struct GsOut { @builtin(position) p: vec4f, @location(0) uv: vec2f };
@vertex
fn vs(@builtin(vertex_index) i: u32) -> GsOut {
    let x = f32((i << 1u) & 2u); let y = f32(i & 2u);
    var o: GsOut;
    o.p = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2f(x, y);
    return o;
}

@fragment
fn fs_add(i: GsOut) -> @location(0) vec4f {
    return vec4f(textureSampleLevel(t_gi, smp, i.uv, 0.0).rgb * str.x, 1.0);
}
