// Crisp native-resolution unlit 2D screen-space pixel-art HUD & fog-of-war minimap shader
// (runs AFTER composite/upscale so text, pips, reticles & minimap stay razor-sharp; ZERO CRT scanlines).

struct HudUniform {
    // xy = virtual HUD width/height, z = surface_is_srgb (>0.5), w = unused
    screen_srgb: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_hud: HudUniform;

@group(1) @binding(0)
var t_atlas: texture_2d<f32>;

@group(1) @binding(1)
var s_atlas: sampler;

struct HudIn {
    @location(0) corner: vec2<f32>,
    @location(1) pos_size: vec4<f32>,
    @location(2) uv_rect: vec4<f32>,
    @location(3) tint: vec4<f32>,
};

struct HudOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) tint: vec4<f32>,
};

@vertex
fn vs_main(in: HudIn) -> HudOut {
    var out: HudOut;
    let px = in.pos_size.xy + in.corner * in.pos_size.zw;
    let ndc_x = (px.x / max(u_hud.screen_srgb.x, 1.0)) * 2.0 - 1.0;
    let ndc_y = 1.0 - (px.y / max(u_hud.screen_srgb.y, 1.0)) * 2.0;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = vec2<f32>(
        mix(in.uv_rect.x, in.uv_rect.z, in.corner.x),
        mix(in.uv_rect.y, in.uv_rect.w, in.corner.y)
    );
    out.tint = vec4<f32>(srgb_to_linear(in.tint.rgb), in.tint.a);
    return out;
}

@fragment
fn fs_main(in: HudOut) -> @location(0) vec4<f32> {
    // `t_atlas` is `Rgba8UnormSrgb` (hardware linear) and `in.tint.rgb` is linear from VS
    let tex = textureSample(t_atlas, s_atlas, in.uv);
    let alpha = tex.a * in.tint.a;
    if (alpha < 0.04) {
        discard;
    }
    var rgb = tex.rgb * in.tint.rgb;
    if (u_hud.screen_srgb.z < 0.5) {
        rgb = linear_to_srgb(rgb);
    }
    return vec4<f32>(rgb, alpha);
}
