// ---------------------------------------------------------------- mapa de sombra (profundidade + recorte pelo alfa)
// Folhas, grades e cartões recortam a sombra pelo alfa da textura, como as sombras "Alpha" do Cycles.
struct Mat {
    base: vec4f,
    emit: vec4f,
    p0: vec4f,    // rugosidade, metal, transmissão, escala da textura
    p1: vec4f,
    tint: vec4f,
    plaster: vec4f,
    f: vec4f,
    flame: vec4f,
    g: vec4f,     // x: recorte pelo alfa (alpha test)
    x: vec4f,     // grafo de nós (não usado aqui; mantém o passo igual ao MatU)
    p2: vec4f,
    p3: vec4f,
    p4: vec4f,
};
@group(0) @binding(0) var<uniform> lvp: mat4x4f;
@group(0) @binding(1) var<storage, read> mats: array<Mat>;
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
    @location(9) prm: vec4f,
};
struct VOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) prm: vec4f,
};
@vertex
fn vs(v: VIn) -> VOut {
    let m = mat4x4f(v.m0, v.m1, v.m2, v.m3);
    var o: VOut;
    o.clip = lvp * (m * vec4f(v.pos, 1.0));
    o.uv = v.uv;
    o.prm = v.prm;
    return o;
}
@fragment
fn fs(i: VOut) {
    let m = mats[u32(i.prm.x)];
    if (m.g.x < 0.5) { return; }   // material sem recorte: a malha inteira faz sombra
    let a = m.base.a * textureSampleLevel(t_albedo, s_rep, i.uv * m.p0.w, 0.0).a;
    if (a < 0.5) { discard; }
}
