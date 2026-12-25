// Native-Resolution Final HD-2D Composite Pass:
// - Smooth t3ssel8r sub-pixel stabilized crisp pixel-art upscale (ZERO shimmer, ZERO staircasing)
// - Toggleable subtle tilt-shift DOF reading opaque linear depth from `hdr.a`
// - Additive Dual-Filter Kawase HDR bloom
// - Khronos PBR Neutral Tonemap (preserving rich Midnight Crypt jewel tones!)
// - Clean sRGB / non-sRGB swapchain output (STRICTLY ZERO CRT scanlines).

struct CompositeUniform {
    // xy = subpixel_uv_offset (in UV units), zw = hdr_size (w, h)
    subpixel_hdr_size: vec4<f32>,
    // x = inv_hdr_scale, y = bloom_intensity, z = focus_depth (0..1), w = dof_enabled (>0.5)
    hdr_bloom_dof: vec4<f32>,
    // x = surface_is_srgb (>0.5), y = dof_strength, z = sharp_band, w = native_1to1 (>0.5)
    surface_params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_comp: CompositeUniform;

@group(1) @binding(0)
var t_hdr: texture_2d<f32>;

@group(1) @binding(1)
var s_lin: sampler;

@group(1) @binding(2)
var t_bloom: texture_2d<f32>;

@group(1) @binding(3)
var t_dof: texture_2d<f32>;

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

/// Official Khronos PBR Neutral Tone Mapping (preserves saturated jewel tones cleanly!)
fn pbr_neutral_tonemap(color_in: vec3<f32>) -> vec3<f32> {
    var color = max(color_in, vec3<f32>(0.0));
    let start_compression = 0.76;
    let desaturation = 0.15;

    let x = min(color.r, min(color.g, color.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    color = color - vec3<f32>(offset);

    let peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) {
        return color;
    }

    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color = color * (new_peak / peak);

    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(color, vec3<f32>(new_peak), g);
}

/// Properly texel-center-aligned crisp sub-pixel sampling (IQ / t3ssel8r):
/// shifts by `-0.5` before floor and restores `+0.5` so texel interiors land on exact texel centers
/// (never 50/50 bilinear boundaries) when upscaling from a capped HDR buffer.
fn sample_crisp_subpixel(uv: vec2<f32>, tex_size: vec2<f32>) -> vec4<f32> {
    let p = uv * tex_size - vec2<f32>(0.5);
    let i = floor(p);
    let f = p - i;
    let fw = max(fwidth(p), vec2<f32>(0.001));
    let smooth_f = clamp((f - vec2<f32>(0.5)) / fw + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let final_uv = (i + vec2<f32>(0.5) + smooth_f) / tex_size;
    return textureSample(t_hdr, s_lin, final_uv);
}

@fragment
fn fs_main(in: FullOut) -> @location(0) vec4<f32> {
    let hdr_size = max(u_comp.subpixel_hdr_size.zw, vec2<f32>(1.0, 1.0));
    let half_tx = vec2<f32>(0.5, 0.5) / hdr_size;
    let native_1to1 = u_comp.surface_params.w > 0.5;
    let sample_uv = select(
        clamp(in.uv + u_comp.subpixel_hdr_size.xy, half_tx, vec2<f32>(1.0, 1.0) - half_tx),
        in.uv,
        native_1to1,
    );

    let inv_hdr = u_comp.hdr_bloom_dof.x;
    var hdr_raw: vec4<f32>;
    if (native_1to1) {
        // Uniform branch: SHARP native 1:1 mode skips fwidth & crisp-subpixel coordinate work completely!
        hdr_raw = textureSample(t_hdr, s_lin, in.uv);
    } else {
        hdr_raw = sample_crisp_subpixel(sample_uv, hdr_size);
    }
    let bloom_hdr = textureSample(t_bloom, s_lin, sample_uv).rgb * inv_hdr;
    let dof_hdr = textureSample(t_dof, s_lin, sample_uv).rgb * inv_hdr;

    var col = hdr_raw.rgb * inv_hdr;

    // Subtle toggleable Tilt-Shift DOF: keeps the center ~60% of the screen 100% tack-sharp
    if (u_comp.hdr_bloom_dof.w > 0.5) {
        let lin_depth = hdr_raw.a;
        let focus_depth = u_comp.hdr_bloom_dof.z;
        let sharp_band = u_comp.surface_params.z;
        let depth_coc = smoothstep(sharp_band, sharp_band + 0.18, abs(lin_depth - focus_depth));
        let edge_guard = smoothstep(0.30, 0.49, abs(in.uv.y - 0.5));
        let coc = depth_coc * edge_guard * u_comp.surface_params.y;
        col = mix(col, dof_hdr, coc);
    }

    // Tasteful luminous Kawase HDR bloom (additive in linear space before tonemapping)
    col = col + bloom_hdr * u_comp.hdr_bloom_dof.y;

    // Khronos PBR Neutral Tonemap (ZERO CRT scanlines!)
    var mapped = pbr_neutral_tonemap(col);
    if (u_comp.surface_params.x < 0.5) {
        mapped = linear_to_srgb(mapped);
    }
    return vec4<f32>(mapped, 1.0);
}
