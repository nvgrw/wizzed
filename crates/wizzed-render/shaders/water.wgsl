// 3D Planar Water Reflection & Elemental Alchemy Surface Shader in linear HDR.
// Samples hardware-linear atlas tile + Pass-1 linear HDR planar reflection texture (`t_refl`),
// evaluates cel water sparkle, frozen crystal sheen, oil iridescence, and electric crackle.

@group(1) @binding(0)
var t_atlas: texture_2d<f32>;

@group(1) @binding(1)
var s_atlas: sampler;

@group(1) @binding(2)
var t_refl: texture_2d<f32>;

@group(1) @binding(3)
var s_refl: sampler;

struct WaterIn {
    @location(0) corner: vec2<f32>,
    // x = tile_x, y = water_y, z = tile_z, w = tile_size (1.0)
    @location(1) pos_y_size: vec4<f32>,
    @location(2) uv_rect: vec4<f32>,
    // x = mode (0 = water, 1 = oil, 2 = frozen ice), y = electrified, z = oil_gloss, w = refl_strength
    @location(3) state: vec4<f32>,
};

struct WaterOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) atlas_uv: vec2<f32>,
    @location(2) proj_pos: vec4<f32>,
    @location(3) @interpolate(flat) state: vec4<f32>,
};

fn hash_u32(x: u32) -> f32 {
    var h = x;
    h = ((h >> 16u) ^ h) * 0x45d9f3bu;
    h = ((h >> 16u) ^ h) * 0x45d9f3bu;
    h = (h >> 16u) ^ h;
    return f32(h & 0x00ffffffu) / 16777216.0;
}

@vertex
fn vs_main(in: WaterIn) -> WaterOut {
    var out: WaterOut;
    let wx = in.pos_y_size.x + in.corner.x * in.pos_y_size.w;
    let wy = in.pos_y_size.y;
    let wz = in.pos_y_size.z + in.corner.y * in.pos_y_size.w;
    let wp = vec3<f32>(wx, wy, wz);
    let cp = u_scene.view_proj * vec4<f32>(wp, 1.0);
    out.clip_pos = cp;
    out.proj_pos = cp;
    out.world_pos = wp;
    out.atlas_uv = vec2<f32>(
        mix(in.uv_rect.x, in.uv_rect.z, in.corner.x),
        mix(in.uv_rect.y, in.uv_rect.w, in.corner.y)
    );
    out.state = in.state;
    return out;
}

@fragment
fn fs_main(in: WaterOut) -> @location(0) vec4<f32> {
    let t = u_scene.camera_pos_time.w;
    let mode = in.state.x;
    let electrified = in.state.y;
    let oil_gloss = in.state.z;
    let refl_strength = in.state.w;

    let px = floor(in.world_pos.x * 16.0);
    let pz = floor(in.world_pos.z * 16.0);
    var ripple = 0.0;
    var wave_slope = 0.0;
    if (mode <= 1.5) {
        let w1 = sin(in.world_pos.z * 4.2 + t * 3.1 + sin(in.world_pos.x * 2.3 - t * 1.4));
        let w2 = cos(in.world_pos.x * 3.6 - in.world_pos.z * 2.1 + t * 2.4);
        let wave_raw = w1 * 0.65 + w2 * 0.35;
        ripple = wave_raw * 0.0042;
        wave_slope = wave_raw * 0.075;
    }

    let ndc = in.proj_pos.xy / max(in.proj_pos.w, 0.0001);
    let screen_uv = vec2<f32>(
        clamp(ndc.x * 0.5 + 0.5 + ripple, 0.002, 0.998),
        clamp(0.5 - ndc.y * 0.5, 0.002, 0.998)
    );

    // Sample BOTH textures in uniform control flow before any discard!
    let base = textureSample(t_atlas, s_atlas, in.atlas_uv);
    let refl_raw = textureSample(t_refl, s_refl, screen_uv);
    if (base.a < 0.04) {
        discard;
    }
    let refl_hdr = refl_raw.rgb * u_scene.cam_fwd_inv_hdr.w;

    let v_dir = safe_normalize3(u_scene.camera_pos_time.xyz - in.world_pos, vec3<f32>(0.0, 1.0, 0.0));
    let n_water = safe_normalize3(vec3<f32>(wave_slope * 0.5, 1.0, wave_slope), vec3<f32>(0.0, 1.0, 0.0));
    let light_count = u32(u_scene.counts_flags.x + 0.5);
    var accum = u_scene.ambient_hdr.rgb;
    var spec_accum = vec3<f32>(0.0);
    let spec_thresh = select(0.84, 0.89, mode > 1.5);

    // Directional sun/moon reflection & crisp water sparkles in outdoor biomes!
    let sun_strength = u_scene.sun_dir_strength.w;
    if (sun_strength > 0.01) {
        let sun_dir = safe_normalize3(u_scene.sun_dir_strength.xyz, vec3<f32>(0.0, 1.0, 0.0));
        let sun_col = u_scene.sun_color_mist.rgb * sun_strength;
        accum = accum + sun_col * (max(dot(n_water, sun_dir), 0.35) * 0.72);
        let h_sun = safe_normalize3(sun_dir + v_dir, n_water);
        let sp_sun = smoothstep(0.955, 0.985, max(dot(n_water, h_sun), 0.0));
        spec_accum = spec_accum + sun_col * (sp_sun * 0.36);
    }

    for (var i: u32 = 0u; i < MAX_LIGHTS; i = i + 1u) {
        if (i >= light_count) {
            break;
        }
        let light = u_scene.lights[i];
        let to_l = light.pos_radius.xyz - in.world_pos;
        let d2 = dot(to_l, to_l);
        let r = light.pos_radius.w;
        if (d2 < r * r) {
            let d = sqrt(max(d2, 0.0001));
            let nd = clamp(1.0 - d / max(r, 0.1), 0.0, 1.0);
            let atten = nd * nd;
            let ldir = to_l / d;
            accum = accum + light.color_kind.rgb * (atten * 0.82);
            let h_vec = safe_normalize3(ldir + v_dir, n_water);
            let ndoth = max(dot(n_water, h_vec), 0.0);
            let sp = smoothstep(spec_thresh, spec_thresh + 0.05, ndoth);
            spec_accum = spec_accum + light.color_kind.rgb * (sp * atten * 0.95);
        }
    }

    var col = base.rgb * max(accum, vec3<f32>(0.05));

    if (mode < 0.5) {
        let caustic = step(0.84, sin(px * 0.35 + pz * 0.25 + t * 2.6) * 0.5 + 0.5);
        col = col + vec3<f32>(0.008, 0.032, 0.052) * caustic;
        let refl_tint = refl_hdr * vec3<f32>(0.78, 0.98, 1.16);
        col = mix(col, refl_tint, clamp(refl_raw.a * refl_strength * 0.78, 0.0, 0.86));
        col = col + spec_accum;
    } else if (mode > 1.5) {
        let diag = (px + pz) - floor((px + pz) / 10.0) * 10.0;
        let glint = step(8.5, diag) * 0.09;
        let ice_refl = mix(refl_hdr, vec3<f32>(0.36, 0.82, 0.98), 0.28);
        col = mix(col, ice_refl, clamp(refl_raw.a * refl_strength * 0.58, 0.0, 0.72));
        col = col + vec3<f32>(0.018, 0.072, 0.11) + vec3<f32>(glint) + spec_accum * 0.90;
    } else {
        let irid = vec3<f32>(
            0.05 + 0.10 * (0.5 + 0.5 * sin(px * 0.22 + t * 1.4)),
            0.03 + 0.07 * (0.3 + 0.4 * sin(pz * 0.26 + t * 1.8 + 2.0)),
            0.09 + 0.12 * (0.7 + 0.3 * sin((px + pz) * 0.18 + t * 1.2 + 4.0))
        );
        let gloss_refl = refl_hdr * mix(vec3<f32>(0.55, 0.45, 0.78), vec3<f32>(0.85, 0.75, 1.0), oil_gloss * 0.4);
        col = mix(col, gloss_refl, clamp(refl_raw.a * refl_strength * 0.55, 0.0, 0.74));
        col = col + irid * oil_gloss + spec_accum * 0.65;
    }

    if (electrified > 0.05) {
        let ix = bitcast<u32>(i32(px));
        let iz = bitcast<u32>(i32(pz));
        let it = u32(max(floor(t * 16.0), 0.0));
        let spark_hash = hash_u32((ix * 73856093u) ^ (iz * 19349663u) ^ (it * 83492791u));
        let bolt_line = step(0.84, spark_hash);
        let pulse = 0.55 + 0.45 * sin(t * 22.0 + pz * 0.5);
        // Electrified arcs radiate HDR > 1.0 so zapped puddles bloom vividly!
        let elec_col = mix(vec3<f32>(0.18, 1.15, 1.45), vec3<f32>(2.1, 1.85, 0.32), bolt_line);
        col = mix(col, elec_col, electrified * (0.28 * pulse + 0.68 * bolt_line));
    }

    col = clamp(col * u_scene.ambient_hdr.w, vec3<f32>(0.0), vec3<f32>(64.0));
    return vec4<f32>(col, base.a);
}
