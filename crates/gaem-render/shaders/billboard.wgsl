// Linear HDR upright & flat XZ pixel-art billboards (projectiles, props, torch flames,
// raised 3D spell beams, 3D particles & unlit pure dark contact shadows).

@group(1) @binding(0)
var t_atlas: texture_2d<f32>;

@group(1) @binding(1)
var s_atlas: sampler;

struct BillboardIn {
    @location(0) corner: vec2<f32>,
    // xyz = world anchor (bottom-center for upright sprites, center for flat XZ quads), w = rot radians
    @location(1) pos_rot: vec4<f32>,
    // xy = width/height in world tiles, z = flip_x (>0.5), w = flags bitmask
    @location(2) size_flip: vec4<f32>,
    @location(3) uv_rect: vec4<f32>,
    @location(4) tint: vec4<f32>,
    // x = hit flash amount (0..1), y = alpha cutoff (0.04 translucent, 0.25 cutout), zw = reserved
    @location(5) fx_params: vec4<f32>,
};

struct BillboardOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) tint: vec4<f32>,
    @location(3) @interpolate(flat) fx_params: vec4<f32>,
    @location(4) @interpolate(flat) flags_f: f32,
};

@vertex
fn vs_main(in: BillboardIn) -> BillboardOut {
    var out: BillboardOut;
    let flags = u32(in.size_flip.w + 0.5);
    let flat_xz = (flags & FLAG_FLAT_XZ) != 0u;
    var world_p: vec3<f32>;

    if (flat_xz) {
        let local = (in.corner - vec2<f32>(0.5, 0.5)) * in.size_flip.xy;
        var rx = local.x;
        var rz = local.y;
        if (abs(in.pos_rot.w) > 0.0001) {
            let c = cos(in.pos_rot.w);
            let s = sin(in.pos_rot.w);
            rx = local.x * c - local.y * s;
            rz = local.x * s + local.y * c;
        }
        world_p = vec3<f32>(in.pos_rot.x + rx, in.pos_rot.y, in.pos_rot.z + rz);
    } else {
        let lx0 = (in.corner.x - 0.5) * in.size_flip.x;
        let ly0 = (1.0 - in.corner.y) * in.size_flip.y;
        var lx = lx0;
        var ly = ly0;
        if (abs(in.pos_rot.w) > 0.0001) {
            let c = cos(in.pos_rot.w);
            let s = sin(in.pos_rot.w);
            lx = lx0 * c - ly0 * s;
            ly = lx0 * s + ly0 * c;
        }
        world_p = vec3<f32>(
            in.pos_rot.x + lx,
            in.pos_rot.y + ly * 0.96,
            in.pos_rot.z - ly * 0.28
        );
    }

    out.world_pos = world_p;
    out.clip_pos = u_scene.view_proj * vec4<f32>(world_p, 1.0);

    let u_t = select(in.corner.x, 1.0 - in.corner.x, in.size_flip.z > 0.5);
    out.uv = vec2<f32>(
        mix(in.uv_rect.x, in.uv_rect.z, u_t),
        mix(in.uv_rect.y, in.uv_rect.w, in.corner.y)
    );
    out.tint = vec4<f32>(srgb_to_linear(in.tint.rgb), in.tint.a);
    out.fx_params = in.fx_params;
    out.flags_f = in.size_flip.w;
    return out;
}

fn shade_billboard(in: BillboardOut, tex: vec4<f32>) -> vec4<f32> {
    let flags = u32(in.flags_f + 0.5);

    // Pure unlit deep contact shadow: NEVER washed out by nearby torches or staff light!
    if ((flags & FLAG_SHADOW) != 0u) {
        let sh_rgb = vec3<f32>(0.0018, 0.0012, 0.0045) * u_scene.ambient_hdr.w;
        return vec4<f32>(sh_rgb, clamp(tex.a * in.tint.a, 0.0, 0.92));
    }

    var rgb = tex.rgb * in.tint.rgb;
    let flash = clamp(in.fx_params.x, 0.0, 1.0);
    if (flash > 0.005) {
        rgb = mix(rgb, vec3<f32>(1.35, 1.30, 1.18), flash);
    }

    let is_emissive = (flags & FLAG_EMISSIVE) != 0u;
    let is_unlit = (flags & FLAG_UNLIT) != 0u;

    if (!is_unlit) {
        let flat_xz = (flags & FLAG_FLAT_XZ) != 0u;
        let accum = eval_billboard_light(in.world_pos, flat_xz);
        if (is_emissive) {
            rgb = max(rgb * accum, rgb * 1.65);
        } else {
            rgb = rgb * max(accum, vec3<f32>(0.06));
        }
    } else if (is_emissive) {
        // Flames, raised beams, spells & sparks radiate linear HDR > 1.0 for lush bloom!
        rgb = rgb * 2.05;
    }

    let hit_flash = u_scene.counts_flags.z;
    rgb = rgb + vec3<f32>(0.14, 0.12, 0.18) * clamp(hit_flash, 0.0, 0.5);
    rgb = clamp(rgb * u_scene.ambient_hdr.w, vec3<f32>(0.0), vec3<f32>(64.0));
    return vec4<f32>(rgb, tex.a * in.tint.a);
}

@fragment
fn fs_cutout(in: BillboardOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_atlas, s_atlas, in.uv);
    if (u_scene.counts_flags.w > 0.5 && in.world_pos.y < -0.14) {
        discard;
    }
    let cutoff = max(in.fx_params.y, 0.04);
    if (tex.a < cutoff) {
        discard;
    }
    let shaded = shade_billboard(in, tex);
    let view_z = dot(in.world_pos - u_scene.camera_pos_time.xyz, u_scene.cam_fwd_inv_hdr.xyz);
    let lin_depth = clamp(view_z / 42.0, 0.0, 1.0);
    let out_a = select(lin_depth, 1.0, u_scene.counts_flags.w > 0.5);
    return vec4<f32>(shaded.rgb, out_a);
}

@fragment
fn fs_blend(in: BillboardOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_atlas, s_atlas, in.uv);
    if (u_scene.counts_flags.w > 0.5 && in.world_pos.y < -0.14) {
        discard;
    }
    let cutoff = max(in.fx_params.y, 0.04);
    if (tex.a < cutoff) {
        discard;
    }
    return shade_billboard(in, tex);
}
