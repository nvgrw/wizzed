// Static 3D dungeon geometry (`vs_static`) + Instanced 3D props/characters (`vs_prop`)
// in linear HDR with 3-band stepped cel lighting, non-overloaded signed `color_ao.a`,
// single Fresnel rim band, 2D XZ cast shadows, and linear camera depth packed in `.a`.

@group(1) @binding(0)
var t_atlas: texture_2d<f32>;

@group(1) @binding(1)
var s_atlas: sampler;

@group(1) @binding(2)
var t_fow: texture_2d<f32>;

@group(1) @binding(3)
var s_fow: sampler;

struct StaticVertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    // rgb = sRGB baked vertex AO / tint, a = signed material (<0 shiny, 0 matte, >0 emissive)
    @location(3) color_ao: vec4<f32>,
};

struct PropVertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color_ao: vec4<f32>,
    // Instance attributes
    @location(4) inst_pos_scale: vec4<f32>,
    @location(5) inst_rot_emissive: vec4<f32>,
    @location(6) inst_tint: vec4<f32>,
    @location(7) inst_scale_xyz: vec4<f32>,
};

struct WorldOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    // rgb = linear vertex tint, a = signed material scalar
    @location(3) color_ao: vec4<f32>,
    @location(4) @interpolate(flat) tint: vec4<f32>,
    @location(5) @interpolate(flat) hit_flash: f32,
    @location(6) fow_xz: vec2<f32>,
};

fn rotate_euler_yxz(v: vec3<f32>, rot: vec3<f32>) -> vec3<f32> {
    var p = v;
    if (abs(rot.z) > 0.0001) {
        let cz = cos(rot.z);
        let sz = sin(rot.z);
        p = vec3<f32>(p.x * cz - p.y * sz, p.x * sz + p.y * cz, p.z);
    }
    if (abs(rot.x) > 0.0001) {
        let cx = cos(rot.x);
        let sx = sin(rot.x);
        p = vec3<f32>(p.x, p.y * cx - p.z * sx, p.y * sx + p.z * cx);
    }
    if (abs(rot.y) > 0.0001) {
        let cy = cos(rot.y);
        let sy = sin(rot.y);
        p = vec3<f32>(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);
    }
    return p;
}

@vertex
fn vs_static(in: StaticVertexIn) -> WorldOut {
    var out: WorldOut;
    out.world_pos = in.pos;
    out.normal = in.normal;
    out.uv = in.uv;
    out.color_ao = vec4<f32>(srgb_to_linear(in.color_ao.rgb), in.color_ao.a);
    out.tint = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    out.hit_flash = 0.0;
    out.fow_xz = in.pos.xz;
    out.clip_pos = u_scene.view_proj * vec4<f32>(in.pos, 1.0);
    return out;
}

@vertex
fn vs_prop(in: PropVertexIn) -> WorldOut {
    var out: WorldOut;
    let scaled = in.pos * (in.inst_scale_xyz.xyz * in.inst_pos_scale.w);
    let rotated = rotate_euler_yxz(scaled, in.inst_rot_emissive.xyz);
    let world_p = rotated + in.inst_pos_scale.xyz;
    let rot_norm = normalize(rotate_euler_yxz(in.normal, in.inst_rot_emissive.xyz));

    // Signed material channel: positive instance emissive overrides into emissive mode cleanly
    let mat_a = select(
        in.color_ao.a,
        max(max(in.color_ao.a, 0.0), in.inst_rot_emissive.w),
        in.inst_rot_emissive.w > 0.001
    );

    out.world_pos = world_p;
    out.normal = rot_norm;
    out.uv = in.uv;
    out.color_ao = vec4<f32>(srgb_to_linear(in.color_ao.rgb), mat_a);
    out.tint = vec4<f32>(srgb_to_linear(in.inst_tint.rgb), in.inst_tint.a);
    out.hit_flash = clamp(in.inst_scale_xyz.w, 0.0, 1.0);
    out.fow_xz = in.inst_pos_scale.xz;
    out.clip_pos = u_scene.view_proj * vec4<f32>(world_p, 1.0);
    return out;
}

fn shade_world_linear(in: WorldOut, tex: vec4<f32>, fow_vis: f32) -> vec3<f32> {
    // `tex.rgb` is hardware-decoded linear from `Rgba8UnormSrgb`; `color_ao.rgb` & `tint.rgb` are linear from VS
    let base = tex.rgb * in.color_ao.rgb * in.tint.rgb;
    let to_cam = u_scene.camera_pos_time.xyz - in.world_pos;
    let cam_dist = length(to_cam);
    let v_dir = to_cam / max(cam_dist, 0.0001);
    let n = safe_normalize3(in.normal, vec3<f32>(0.0, 1.0, 0.0));

    // Strictly non-overloaded material channels: emissives NEVER receive Blinn-Phong specular!
    let mat_a = in.color_ao.a;
    let emissive = max(mat_a, 0.0);
    let shiny = select(clamp(-mat_a, 0.0, 1.0), 0.0, emissive > 0.01);

    var lit: vec3<f32>;
    if (emissive >= 0.85) {
        // Fast-path for pure emissive flames/crystals/eyes: skip 12-light + 96-occluder loop!
        let em_hdr = mix(0.85, 1.45 + emissive * 1.40, smoothstep(0.05, 0.95, emissive));
        lit = base * em_hdr;
    } else {
        let light_res = eval_lighting_3d(in.world_pos, n, v_dir, shiny);

        // Biome-aware shadow band: cooler purple-indigo in crypts, airy teal/violet outdoors!
        let direct_luma = dot(light_res.diffuse, vec3<f32>(0.299, 0.587, 0.114));
        let shadow_t = 1.0 - smoothstep(0.05, 0.36, direct_luma);
        let is_outdoor = u_scene.sun_color_mist.w > 0.5;
        let shadow_tint = select(vec3<f32>(0.82, 0.76, 1.26), vec3<f32>(0.86, 0.92, 1.14), is_outdoor);
        let cool_ambient = u_scene.ambient_hdr.rgb * mix(
            vec3<f32>(1.0, 1.0, 1.0),
            shadow_tint,
            shadow_t
        );

        lit = base * (cool_ambient + light_res.diffuse);

        // Crisp cel specular dot (non-emissive shiny materials only)
        if (shiny > 0.01) {
            lit = lit + light_res.specular * mix(vec3<f32>(0.86, 0.90, 1.0), base + vec3<f32>(0.22), 0.36);
        }

        // Single crisp Fresnel rim band on vertical 3D silhouettes & shiny edges (never on pure emissives)
        let fresnel = clamp(1.0 - max(dot(n, v_dir), 0.0), 0.0, 1.0);
        let rim_band = smoothstep(0.62, 0.72, fresnel);
        let non_floor = 1.0 - smoothstep(0.84, 0.96, n.y);
        let non_emissive = 1.0 - smoothstep(0.05, 0.20, emissive);
        let base_rim = select(vec3<f32>(0.042, 0.060, 0.18), u_scene.sun_color_mist.rgb * 0.22, is_outdoor);
        let rim_col = base_rim + min(light_res.diffuse, vec3<f32>(1.0)) * 0.24;
        lit = lit + rim_col * (rim_band * non_emissive * (0.28 * non_floor + 0.36 * shiny));

        // Pure linear HDR emissive radiance (>1.0 naturally crosses bloom threshold while stone stays <1.0!)
        if (emissive > 0.01) {
            let em_hdr = mix(0.85, 1.45 + emissive * 1.40, smoothstep(0.05, 0.95, emissive));
            lit = max(lit, base * em_hdr);
        }
    }

    // Biome atmospheric depth fog
    let mist_base = u_scene.mist_color_params.rgb;
    let fog_t = clamp((cam_dist - 19.0) / 28.0, 0.0, 0.58);
    lit = mix(lit, mist_base, fog_t);

    // Subtle impact flash on heavy hit-stop + crisp white entity hit_flash (`inst_scale_xyz.w`)
    let hit_flash = u_scene.counts_flags.z;
    lit = lit + vec3<f32>(0.14, 0.12, 0.18) * clamp(hit_flash, 0.0, 0.5);
    if (in.hit_flash > 0.005) {
        lit = mix(lit, vec3<f32>(1.35, 1.30, 1.18), in.hit_flash * 0.85);
    }

    // In-world anti-peek Fog-of-War rolling wispy mist shroud over undiscovered rooms!
    // Breaks apart into curling wisps as `fow_vis` smoothly dissolves from 0.0 -> 1.0!
    if (u_scene.mist_color_params.w > 0.5 && fow_vis < 0.995) {
        let t = u_scene.camera_pos_time.w;
        let w1 = sin(in.world_pos.x * 0.48 + t * 0.65) * cos(in.world_pos.z * 0.44 - t * 0.50);
        let w2 = sin((in.world_pos.x - in.world_pos.z) * 0.31 + t * 0.42);
        let w3 = cos((in.world_pos.x + in.world_pos.z) * 0.58 - t * 0.72);
        let swirl = 0.5 + 0.5 * (w1 * 0.52 + w2 * 0.28 + w3 * 0.20);
        // Wispy noise-eroded threshold: strictly 1.0 when fow_vis==0, strictly 0.0 when fow_vis==1!
        let wispy_vis = clamp(fow_vis * 1.38 - (1.0 - swirl) * 0.38 * (1.0 - fow_vis), 0.0, 1.0);
        let mist_factor = 1.0 - smoothstep(0.06, 0.94, wispy_vis);
        if (mist_factor > 0.002) {
            let edge_wisp = mist_factor * (1.0 - mist_factor) * 4.0;
            let shroud = mist_base * (0.86 + 0.48 * swirl)
                + u_scene.sun_color_mist.rgb * (0.024 * swirl + 0.045 * edge_wisp * swirl);
            lit = mix(lit, shroud, mist_factor);
        }
    }

    return clamp(lit * u_scene.ambient_hdr.w, vec3<f32>(0.0), vec3<f32>(64.0));
}

@fragment
fn fs_opaque(in: WorldOut) -> @location(0) vec4<f32> {
    // Sample BOTH textures in uniform control flow before any discard!
    let tex = textureSample(t_atlas, s_atlas, in.uv);
    let fow_uv = clamp(in.fow_xz * u_scene.map_inv_size.xy, vec2<f32>(0.0), vec2<f32>(1.0));
    let fow_vis = textureSample(t_fow, s_fow, fow_uv).r;
    if (u_scene.counts_flags.w > 0.5 && in.world_pos.y < 0.02) {
        discard;
    }
    let lit = shade_world_linear(in, tex, fow_vis);
    // Main pass packs normalized linear camera depth in `.a` for DOF; reflection pass stores coverage `1.0`!
    let view_z = dot(in.world_pos - u_scene.camera_pos_time.xyz, u_scene.cam_fwd_inv_hdr.xyz);
    let lin_depth = clamp(view_z / 42.0, 0.0, 1.0);
    let out_a = select(lin_depth, 1.0, u_scene.counts_flags.w > 0.5);
    return vec4<f32>(lit, out_a);
}

/// Clean opaque studio preview fragment shader for the offscreen 3D Wizard Loadout thumbnail
/// (`Rgba8UnormSrgb` target, always writes alpha `1.0`, never clipped by reflection or FoW).
@fragment
fn fs_preview(in: WorldOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_atlas, s_atlas, in.uv);
    let _fow = textureSample(t_fow, s_fow, vec2<f32>(0.5, 0.5)).r;
    let lit = shade_world_linear(in, tex, 1.0);
    return vec4<f32>(lit, 1.0);
}

/// Fast shadow-free 4-light shading for translucent 3D volumes (`SteamPuff`, `ShieldDome`, `IceCube`, `Prism`)
/// — cuts mobile GPU fill cost dramatically while keeping crisp Fresnel glass/vapor sheen!
fn shade_alpha_linear(in: WorldOut, tex: vec4<f32>, fow_vis: f32) -> vec3<f32> {
    let base = tex.rgb * in.color_ao.rgb * in.tint.rgb;
    let to_cam = u_scene.camera_pos_time.xyz - in.world_pos;
    let cam_dist = length(to_cam);
    let v_dir = to_cam / max(cam_dist, 0.0001);
    let n = safe_normalize3(in.normal, vec3<f32>(0.0, 1.0, 0.0));

    let emissive = max(in.color_ao.a, 0.0);
    var accum = u_scene.ambient_hdr.rgb;
    let sun_strength = u_scene.sun_dir_strength.w;
    if (sun_strength > 0.01) {
        let sun_dir = safe_normalize3(u_scene.sun_dir_strength.xyz, vec3<f32>(0.0, 1.0, 0.0));
        let ndotl = max(dot(n, sun_dir), 0.22);
        accum = accum + u_scene.sun_color_mist.rgb * (sun_strength * ndotl * 0.88);
    }

    let light_count = min(u32(u_scene.counts_flags.x + 0.5), 4u);
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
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
            accum = accum + light.color_kind.rgb * (nd * nd * 0.85);
        }
    }

    var lit = base * accum;
    let fresnel = clamp(1.0 - max(dot(n, v_dir), 0.0), 0.0, 1.0);
    lit = lit + (base + vec3<f32>(0.25)) * (fresnel * fresnel * 0.32);
    if (emissive > 0.01) {
        let em_hdr = mix(0.85, 1.45 + emissive * 1.40, smoothstep(0.05, 0.95, emissive));
        lit = max(lit, base * em_hdr);
    }
    if (u_scene.mist_color_params.w > 0.5 && fow_vis < 0.995) {
        let t = u_scene.camera_pos_time.w;
        let swirl = 0.5 + 0.5 * sin((in.world_pos.x - in.world_pos.z) * 0.45 + t * 0.55);
        let wispy_vis = clamp(fow_vis * 1.38 - (1.0 - swirl) * 0.38 * (1.0 - fow_vis), 0.0, 1.0);
        let mist_factor = 1.0 - smoothstep(0.06, 0.94, wispy_vis);
        lit = mix(lit, u_scene.mist_color_params.rgb, mist_factor);
    }
    return clamp(lit * u_scene.ambient_hdr.w, vec3<f32>(0.0), vec3<f32>(64.0));
}

@fragment
fn fs_alpha(in: WorldOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_atlas, s_atlas, in.uv);
    let fow_uv = clamp(in.fow_xz * u_scene.map_inv_size.xy, vec2<f32>(0.0), vec2<f32>(1.0));
    let fow_vis = textureSample(t_fow, s_fow, fow_uv).r;
    if (u_scene.counts_flags.w > 0.5 && in.world_pos.y < 0.02) {
        discard;
    }
    let alpha = tex.a * in.tint.a;
    if (alpha < 0.04) {
        discard;
    }
    let lit = shade_alpha_linear(in, tex, fow_vis);
    return vec4<f32>(lit, alpha);
}
