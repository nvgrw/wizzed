// Fullscreen-triangle Dual-Filter Kawase Pyramid Downsample (`fs_down`)
// and Tent Upsample + Level Accumulation (`fs_up`) — zero compute shaders, 100% WebGL2 & WebGPU safe.

struct KawaseUniform {
    // xy = half-texel step (0.5/src_w, 0.5/src_h), z = filter radius scale, w = add-base weight
    step_params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_kawase: KawaseUniform;

@group(1) @binding(0)
var t_src: texture_2d<f32>;

@group(1) @binding(1)
var s_lin: sampler;

@group(1) @binding(2)
var t_add: texture_2d<f32>;

@group(1) @binding(3)
var s_add: sampler;

struct FullOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> FullOut {
    var out: FullOut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_down(in: FullOut) -> @location(0) vec4<f32> {
    let hp = u_kawase.step_params.xy * u_kawase.step_params.z;
    let c0 = textureSample(t_src, s_lin, in.uv).rgb * 4.0;
    let c1 = textureSample(t_src, s_lin, in.uv + vec2<f32>(-hp.x, -hp.y)).rgb;
    let c2 = textureSample(t_src, s_lin, in.uv + vec2<f32>( hp.x, -hp.y)).rgb;
    let c3 = textureSample(t_src, s_lin, in.uv + vec2<f32>(-hp.x,  hp.y)).rgb;
    let c4 = textureSample(t_src, s_lin, in.uv + vec2<f32>( hp.x,  hp.y)).rgb;
    return vec4<f32>((c0 + c1 + c2 + c3 + c4) * 0.125, 1.0);
}

@fragment
fn fs_up(in: FullOut) -> @location(0) vec4<f32> {
    let hp = u_kawase.step_params.xy * u_kawase.step_params.z;
    // 8-tap Dual-Filter Kawase tent upsample
    let s0 = textureSample(t_src, s_lin, in.uv + vec2<f32>(-hp.x * 2.0, 0.0)).rgb;
    let s1 = textureSample(t_src, s_lin, in.uv + vec2<f32>(-hp.x,  hp.y)).rgb * 2.0;
    let s2 = textureSample(t_src, s_lin, in.uv + vec2<f32>(0.0,  hp.y * 2.0)).rgb;
    let s3 = textureSample(t_src, s_lin, in.uv + vec2<f32>( hp.x,  hp.y)).rgb * 2.0;
    let s4 = textureSample(t_src, s_lin, in.uv + vec2<f32>( hp.x * 2.0, 0.0)).rgb;
    let s5 = textureSample(t_src, s_lin, in.uv + vec2<f32>( hp.x, -hp.y)).rgb * 2.0;
    let s6 = textureSample(t_src, s_lin, in.uv + vec2<f32>(0.0, -hp.y * 2.0)).rgb;
    let s7 = textureSample(t_src, s_lin, in.uv + vec2<f32>(-hp.x, -hp.y)).rgb * 2.0;
    let up = (s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7) / 12.0;
    let add_w = u_kawase.step_params.w;
    if (add_w > 0.001) {
        let base = textureSample(t_add, s_add, in.uv).rgb;
        return vec4<f32>(base * add_w + up * 0.78, 1.0);
    }
    return vec4<f32>(up * 0.78, 1.0);
}
