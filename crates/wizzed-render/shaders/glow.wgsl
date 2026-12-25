// Analytic Additive Linear HDR Volumetric Light Halos & Ground Bloom Pools.

struct GlowIn {
    @location(0) corner: vec2<f32>,
    // xyz = 3D world center, w = mode (0 = camera-facing halo, 1 = flat XZ ground glow, 2 = flickering torch aura)
    @location(1) pos_mode: vec4<f32>,
    // xy = width/height in tiles, z = hot-core boost (0..1), w = ring/ray accent (0..1)
    @location(2) size_core: vec4<f32>,
    // rgb = sRGB jewel light color, a = alpha intensity
    @location(3) color_alpha: vec4<f32>,
};

struct GlowOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) @interpolate(flat) color_alpha: vec4<f32>,
    @location(3) @interpolate(flat) params: vec4<f32>,
};

@vertex
fn vs_main(in: GlowIn) -> GlowOut {
    var out: GlowOut;
    let centered = (in.corner - vec2<f32>(0.5, 0.5)) * 2.0;
    let half_sz = in.size_core.xy * 0.5;
    let center = in.pos_mode.xyz;
    let mode = in.pos_mode.w;
    var world_p: vec3<f32>;

    if (mode > 0.5 && mode < 1.5) {
        world_p = vec3<f32>(
            center.x + centered.x * half_sz.x,
            center.y,
            center.z + centered.y * half_sz.y
        );
    } else {
        let to_cam = safe_normalize3(u_scene.camera_pos_time.xyz - center, vec3<f32>(0.0, 0.7, 0.7));
        let right = safe_normalize3(cross(vec3<f32>(0.0, 1.0, 0.0), to_cam), vec3<f32>(1.0, 0.0, 0.0));
        let up = cross(to_cam, right);
        world_p = center
            + right * (centered.x * half_sz.x)
            + up * (-centered.y * half_sz.y)
            + to_cam * 0.14;
    }

    out.world_pos = world_p;
    out.clip_pos = u_scene.view_proj * vec4<f32>(world_p, 1.0);
    out.local_uv = centered;
    out.color_alpha = vec4<f32>(srgb_to_linear(in.color_alpha.rgb), in.color_alpha.a);
    out.params = vec4<f32>(in.size_core.z, in.size_core.w, mode, 0.0);
    return out;
}

@fragment
fn fs_main(in: GlowOut) -> @location(0) vec4<f32> {
    if (u_scene.counts_flags.w > 0.5 && in.world_pos.y < -0.14) {
        discard;
    }
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 >= 1.0) {
        discard;
    }

    let r = sqrt(max(r2, 0.0001));
    let t = u_scene.camera_pos_time.w;
    let core_boost = in.params.x;
    let ring_accent = in.params.y;
    let mode = in.params.z;

    let outer = pow(clamp(1.0 - r, 0.0, 1.0), 2.35);
    let inner = exp(-r2 * 9.0) * (0.45 + 0.55 * core_boost);

    var ray_mod = 1.0;
    if (mode > 1.5) {
        let ang = atan2(in.local_uv.y, in.local_uv.x);
        ray_mod = 0.90 + 0.10 * sin(ang * 6.0 + t * 5.0) * (1.0 - r);
    } else if (ring_accent > 0.05) {
        let ring = exp(-pow((r - 0.62) * 7.5, 2.0)) * ring_accent * 0.45;
        ray_mod = 1.0 + ring;
    }

    let falloff = (outer * 0.62 + inner) * ray_mod;
    let alpha = clamp(falloff * in.color_alpha.a, 0.0, 1.0);
    if (alpha < 0.004) {
        discard;
    }

    // Incandescent linear HDR core (peaks > 1.5 so torch & spell halos bloom naturally!)
    let hdr_boost = 1.0 + inner * (0.95 + core_boost * 0.85);
    var rgb = mix(in.color_alpha.rgb, vec3<f32>(1.0, 0.94, 0.78), clamp(inner * 0.52, 0.0, 0.72));
    rgb = clamp(rgb * hdr_boost * u_scene.ambient_hdr.w, vec3<f32>(0.0), vec3<f32>(64.0));
    return vec4<f32>(rgb, alpha);
}
