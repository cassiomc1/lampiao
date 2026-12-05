// ---------------------------------------------------------------- mapa de sombra (só profundidade)
@group(0) @binding(0) var<uniform> lvp: mat4x4f;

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
@vertex
fn vs(v: VIn) -> @builtin(position) vec4f {
    let m = mat4x4f(v.m0, v.m1, v.m2, v.m3);
    return lvp * (m * vec4f(v.pos, 1.0));
}
