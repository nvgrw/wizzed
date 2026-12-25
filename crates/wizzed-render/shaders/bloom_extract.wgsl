// Fullscreen-triangle HDR Bright-Pass + Kawase Downsample (`fs_extract`)
// and Full-Color Kawase Blur (`fs_dof_blur`) for subtle tilt-shift DOF.

struct PostUniform {
    // xy = source texel size (1/w, 1/h), z = hdr_scale, w = inv_hdr_scale
    texel_hdr: vec4<f32>,
    // x = bloom threshold (~1.0), y = soft knee (~0.35), z = scatter/radius scale, w = unused
    params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_post: PostUniform;

@group(1) @binding(0)
var t_src: texture_2d<f32>;

@group(1) @binding(1)
var s_lin: sampler;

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

fn sample_prefilter_9(uv: vec2<f32>, offset: vec2<f32>) -> vec3<f32> {
    let c0 = textureSample(t_src, s_lin, uv).rgb * 4.0;
    let c1 = textureSample(t_src, s_lin, uv + vec2<f32>(-offset.x, -offset.y)).rgb * 2.0;
    let c2 = textureSample(t_src, s_lin, uv + vec2<f32>( offset.x, -offset.y)).rgb * 2.0;
    let c3 = textureSample(t_src, s_lin, uv + vec2<f32>(-offset.x,  offset.y)).rgb * 2.0;
    let c4 = textureSample(t_src, s_lin, uv + vec2<f32>( offset.x,  offset.y)).rgb * 2.0;
    let c5 = textureSample(t_src, s_lin, uv + vec2<f32>(-offset.x * 2.0, 0.0)).rgb;
    let c6 = textureSample(t_src, s_lin, uv + vec2<f32>( offset.x * 2.0, 0.0)).rgb;
    let c7 = textureSample(t_src, s_lin, uv + vec2<f32>(0.0, -offset.y * 2.0)).rgb;
    let c8 = textureSample(t_src, s_lin, uv + vec2<f32>(0.0,  offset.y * 2.0)).rgb;
    return (c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8) / 16.0;
}

@fragment
fn fs_extract(in: FullOut) -> @location(0) vec4<f32> {
    let hp = u_post.texel_hdr.xy * max(u_post.params.z, 0.5);
    let hdr = sample_prefilter_9(in.uv, hp) * u_post.texel_hdr.w;

    let threshold = u_post.params.x;
    let knee = max(u_post.params.y, 0.001);
    let br = max(hdr.r, max(hdr.g, hdr.b));
    let soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    let soft_contrib = (soft * soft) / (4.0 * knee);
    let contrib = max(soft_contrib, br - threshold) / max(br, 0.0001);
    let bright = min(hdr * max(contrib, 0.0), vec3<f32>(6.0));
    return vec4<f32>(bright * u_post.texel_hdr.z, 1.0);
}

@fragment
fn fs_dof_blur(in: FullOut) -> @location(0) vec4<f32> {
    // 9-tap smooth bokeh-like Kawase blur of full-range HDR scene color (preserves hdr_scale encoding!)
    let t = u_post.texel_hdr.xy * max(u_post.params.z, 1.0);
    let c0 = textureSample(t_src, s_lin, in.uv).rgb * 4.0;
    let c1 = textureSample(t_src, s_lin, in.uv + vec2<f32>(-t.x, -t.y)).rgb * 2.0;
    let c2 = textureSample(t_src, s_lin, in.uv + vec2<f32>( t.x, -t.y)).rgb * 2.0;
    let c3 = textureSample(t_src, s_lin, in.uv + vec2<f32>(-t.x,  t.y)).rgb * 2.0;
    let c4 = textureSample(t_src, s_lin, in.uv + vec2<f32>( t.x,  t.y)).rgb * 2.0;
    let c5 = textureSample(t_src, s_lin, in.uv + vec2<f32>(-t.x * 2.0, 0.0)).rgb;
    let c6 = textureSample(t_src, s_lin, in.uv + vec2<f32>( t.x * 2.0, 0.0)).rgb;
    let c7 = textureSample(t_src, s_lin, in.uv + vec2<f32>(0.0, -t.y * 2.0)).rgb;
    let c8 = textureSample(t_src, s_lin, in.uv + vec2<f32>(0.0,  t.y * 2.0)).rgb;
    let blur = (c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8) / 16.0;
    return vec4<f32>(blur, 1.0);
}
