// Shared sRGB/linear conversion helpers & 3D scene uniform/lighting prelude.
// Tokens `__MAX_LIGHTS__`, `__MAX_OCCLUDERS__`, and `__FLAG_*__` are substituted from
// Rust constants in `crates/wizzed-render/src/shaders.rs` (zero WGSL `override` array sizes).

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let clamped = max(c, vec3<f32>(0.0));
    let lo = clamped / 12.92;
    let hi = pow((clamped + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(lo, hi, clamped > vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = clamped * 12.92;
    let hi = 1.055 * pow(max(clamped, vec3<f32>(0.0001)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(lo, hi, clamped > vec3<f32>(0.0031308));
}

// __SCENE3D_PRELUDE__

const MAX_LIGHTS: u32 = __MAX_LIGHTS__u;
const MAX_OCCLUDERS: u32 = __MAX_OCCLUDERS__u;
const FLAG_EMISSIVE: u32 = __FLAG_EMISSIVE__u;
const FLAG_FLAT_XZ: u32 = __FLAG_FLAT_XZ__u;
const FLAG_UNLIT: u32 = __FLAG_UNLIT__u;
const FLAG_SHADOW: u32 = __FLAG_SHADOW__u;

struct Light3D {
    // xyz = 3D world position, w = radius in world tiles
    pos_radius: vec4<f32>,
    // rgb = linear jewel light color * intensity (smoothly faded near cap), w = casts_shadows (>0.5)
    color_kind: vec4<f32>,
};

struct Scene3DUniform {
    view_proj: mat4x4<f32>,
    // xyz = camera world position, w = wrapped local time
    camera_pos_time: vec4<f32>,
    // rgb = linear ambient color, w = hdr_scale (1.0 on Rgba16Float, 0.25 on Rgba8UnormSrgb)
    ambient_hdr: vec4<f32>,
    // xyz = unit camera forward vector, w = inv_hdr_scale (1.0 on Rgba16Float, 4.0 on Rgba8UnormSrgb)
    cam_fwd_inv_hdr: vec4<f32>,
    // x = light_count (<=MAX_LIGHTS), y = occluder_count (<=MAX_OCCLUDERS), z = hitstop_flash, w = is_reflection_pass (>0.5)
    counts_flags: vec4<f32>,
    // xyz = unit directional sun/moon light vector (pointing toward sky light), w = directional strength
    sun_dir_strength: vec4<f32>,
    // rgb = linear directional sun/moon color, w = outdoor_flag (>0.5 for outdoor biomes)
    sun_color_mist: vec4<f32>,
    // rgb = linear biome atmospheric mist/clear color, w = fow_mist_enabled (>0.5)
    mist_color_params: vec4<f32>,
    // xy = 1.0 / map_size, zw = map_size (for per-tile Fog-of-War discovery mask UV)
    map_inv_size: vec4<f32>,
    lights: array<Light3D, __MAX_LIGHTS__>,
    // 2D XZ occluder segments (ax, az, bx, bz) in world tiles
    occluders: array<vec4<f32>, __MAX_OCCLUDERS__>,
};

@group(0) @binding(0)
var<uniform> u_scene: Scene3DUniform;

struct LightingResult {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
};

fn seg_intersects(p: vec2<f32>, r: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> bool {
    let s = b - a;
    let denom = r.x * s.y - r.y * s.x;
    if (abs(denom) < 0.0001) {
        return false;
    }
    let inv_denom = 1.0 / denom;
    let ap = a - p;
    let t = (ap.x * s.y - ap.y * s.x) * inv_denom;
    let u = (ap.x * r.y - ap.y * r.x) * inv_denom;
    return (t > 0.03) && (t < 0.97) && (u >= 0.0) && (u <= 1.0);
}

fn eval_shadow_vis(lpos_xz: vec2<f32>, sp_xz: vec2<f32>, occ_count: u32, dark_vis: f32) -> f32 {
    let ray = sp_xz - lpos_xz;
    let min_x = min(lpos_xz.x, sp_xz.x);
    let max_x = max(lpos_xz.x, sp_xz.x);
    let min_z = min(lpos_xz.y, sp_xz.y);
    let max_z = max(lpos_xz.y, sp_xz.y);
    for (var j: u32 = 0u; j < MAX_OCCLUDERS; j = j + 1u) {
        if (j >= occ_count) {
            break;
        }
        let seg = u_scene.occluders[j];
        if (max(seg.x, seg.z) < min_x || min(seg.x, seg.z) > max_x || max(seg.y, seg.w) < min_z || min(seg.y, seg.w) > max_z) {
            continue;
        }
        if (seg_intersects(lpos_xz, ray, seg.xy, seg.zw)) {
            return dark_vis;
        }
    }
    return 1.0;
}

/// Guarded unit-vector normalization preventing `0 / 0` NaNs from poisoning HDR Kawase bloom!
fn safe_normalize3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

/// 3-band stepped cel lighting + crisp cel specular dot (non-emissive shiny surfaces only)
/// unified across BOTH 3D dungeon geometry & sculpted 3D character/mob models!
fn eval_lighting_3d(world_pos: vec3<f32>, normal: vec3<f32>, v_dir: vec3<f32>, shiny: f32) -> LightingResult {
    let light_count = u32(u_scene.counts_flags.x + 0.5);
    let occ_count = u32(u_scene.counts_flags.y + 0.5);
    let n = safe_normalize3(normal, vec3<f32>(0.0, 1.0, 0.0));
    // Texel-snapped world lighting position (16-px tile grid) unifying 3D cel lighting & shadows with pixel tiles!
    let lp = (floor(world_pos * 16.0) + vec3<f32>(0.5)) / 16.0;
    // Push shadow sample slightly off wall faces along XZ normal so lit faces don't self-shadow
    let sp_xz = lp.xz + n.xz * 0.06;

    var diff_accum = vec3<f32>(0.0);
    var spec_accum = vec3<f32>(0.0);
    let spec_thresh = 0.88 - shiny * 0.14;
    let spec_gain = 0.45 + 0.95 * shiny;

    // Directional outdoor sun/moon (or faint vault rim) 3-band cel light
    let sun_strength = u_scene.sun_dir_strength.w;
    if (sun_strength > 0.01) {
        let sun_dir = safe_normalize3(u_scene.sun_dir_strength.xyz, vec3<f32>(0.0, 1.0, 0.0));
        let sun_raw = clamp(dot(n, sun_dir), 0.0, 1.0);
        let sun_mid = smoothstep(0.16, 0.25, sun_raw);
        let sun_hi = smoothstep(0.58, 0.68, sun_raw);
        let sun_cel = 0.14 + sun_mid * 0.46 + sun_hi * 0.42;
        let sun_col = u_scene.sun_color_mist.rgb * sun_strength;
        diff_accum = diff_accum + sun_col * sun_cel;
        if (shiny > 0.01) {
            let h_sun = safe_normalize3(sun_dir + v_dir, n);
            let sun_ndoth = max(dot(n, h_sun), 0.0);
            let sun_spec = smoothstep(spec_thresh, spec_thresh + 0.05, sun_ndoth) * spec_gain;
            spec_accum = spec_accum + sun_col * (sun_spec * 0.85);
        }
    }

    for (var i: u32 = 0u; i < MAX_LIGHTS; i = i + 1u) {
        if (i >= light_count) {
            break;
        }
        let light = u_scene.lights[i];
        let lpos = light.pos_radius.xyz;
        let radius = light.pos_radius.w;

        let to_light = lpos - lp;
        let dist_sq = dot(to_light, to_light);
        if (dist_sq >= radius * radius) {
            continue;
        }

        let dist = sqrt(max(dist_sq, 0.0001));
        let norm_d = clamp(1.0 - dist / max(radius, 0.1), 0.0, 1.0);
        let atten = norm_d * norm_d;
        let ldir = to_light / dist;

        let raw_ndotl = clamp(dot(n, ldir), 0.0, 1.0);
        let band_mid = smoothstep(0.18, 0.26, raw_ndotl);
        let band_hi = smoothstep(0.60, 0.68, raw_ndotl);
        let cel_ndotl = 0.16 + band_mid * 0.46 + band_hi * 0.44;

        var vis = 1.0;
        if (light.color_kind.w > 0.01 && dist > 0.25) {
            let raw_vis = eval_shadow_vis(lpos.xz, sp_xz, occ_count, 0.08);
            vis = mix(1.0, raw_vis, clamp(light.color_kind.w, 0.0, 1.0));
        }

        let core_hot = norm_d * norm_d * norm_d * 0.28;
        let ramped_col = light.color_kind.rgb + vec3<f32>(0.90, 0.80, 0.62) * core_hot;
        diff_accum = diff_accum + ramped_col * (atten * cel_ndotl * vis);

        if (shiny > 0.01) {
            let h_vec = safe_normalize3(ldir + v_dir, n);
            let ndoth = max(dot(n, h_vec), 0.0);
            let spec_dot = smoothstep(spec_thresh, spec_thresh + 0.05, ndoth) * spec_gain;
            spec_accum = spec_accum + ramped_col * (spec_dot * atten * vis);
        }
    }

    var res: LightingResult;
    res.diffuse = diff_accum;
    res.specular = spec_accum;
    return res;
}

fn eval_billboard_light(world_pos: vec3<f32>, flat_xz: bool) -> vec3<f32> {
    let light_count = u32(u_scene.counts_flags.x + 0.5);
    let occ_count = u32(u_scene.counts_flags.y + 0.5);
    let n = select(vec3<f32>(0.0, 0.55, 0.835), vec3<f32>(0.0, 1.0, 0.0), flat_xz);

    var accum = u_scene.ambient_hdr.rgb;
    let sun_strength = u_scene.sun_dir_strength.w;
    if (sun_strength > 0.01) {
        let sun_ndotl = max(dot(n, safe_normalize3(u_scene.sun_dir_strength.xyz, vec3<f32>(0.0, 1.0, 0.0))), 0.36);
        accum = accum + u_scene.sun_color_mist.rgb * (sun_strength * sun_ndotl * 0.85);
    }
    for (var i: u32 = 0u; i < MAX_LIGHTS; i = i + 1u) {
        if (i >= light_count) {
            break;
        }
        let light = u_scene.lights[i];
        let lpos = light.pos_radius.xyz;
        let radius = light.pos_radius.w;

        let to_light = lpos - world_pos;
        let dist_sq = dot(to_light, to_light);
        if (dist_sq >= radius * radius) {
            continue;
        }
        let dist = sqrt(max(dist_sq, 0.0001));
        let norm_d = clamp(1.0 - dist / max(radius, 0.1), 0.0, 1.0);
        let atten = norm_d * norm_d;
        let ndotl = max(dot(n, to_light / dist), 0.34);

        var vis = 1.0;
        if (light.color_kind.w > 0.01 && dist > 0.25) {
            let raw_vis = eval_shadow_vis(lpos.xz, world_pos.xz, occ_count, 0.10);
            vis = mix(1.0, raw_vis, clamp(light.color_kind.w, 0.0, 1.0));
        }
        let core_hot = norm_d * norm_d * norm_d * 0.22;
        let ramped_col = light.color_kind.rgb + vec3<f32>(0.88, 0.80, 0.64) * core_hot;
        accum = accum + ramped_col * (atten * ndotl * vis);
    }
    return accum;
}
