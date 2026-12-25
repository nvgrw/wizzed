//! WebGPU (MSL) + WebGL2 (GLSL ES 3.00) + Native compatible WGSL shaders
//! for the True 3D HD-2D Midnight Crypt renderer (Batch C Linear HDR + Cel + Kawase Bloom + DOF):
//! 1. `WORLD_3D_WGSL`: Static 3D dungeon geometry (`vs_static`) + Instanced 3D props/models (`vs_prop`)
//!    with linear lighting, 3-band stepped cel shading, non-overloaded signed `color_ao.a`
//!    (shiny metallic specular dot vs pure HDR emissive radiance), single Fresnel rim band,
//!    2D XZ cast shadows, and linear camera depth packed in `.a` for DOF.
//! 2. `BILLBOARD_3D_WGSL`: Linear HDR upright/flat XZ pixel-art billboards (projectiles, props,
//!    flames, raised 3D beams, 3D particles & unlit pure dark contact shadows).
//! 3. `WATER_3D_WGSL`: Recessed 3D planar water reflections in linear HDR with pixel-stepped wave
//!    ripples, cel water sparkle, frozen crystal sheen, oil iridescence & electric crackle.
//! 4. `GLOW_3D_WGSL`: Analytic additive linear HDR volumetric light halos & ground bloom pools.
//! 5. `BLOOM_EXTRACT_WGSL`: Fullscreen-triangle soft-knee HDR bright-pass + Kawase 5-tap downsample
//!    (and full-color Kawase blur entry point for subtle tilt-shift DOF).
//! 6. `KAWASE_WGSL`: Fullscreen-triangle Dual-Filter Kawase downsample (`fs_down`) & tent upsample
//!    with pyramid accumulation (`fs_up`) across the 4-level bloom pyramid.
//! 7. `COMPOSITE_WGSL`: Native-resolution t3ssel8r sub-pixel stabilized crisp upscale + toggleable
//!    subtle tilt-shift DOF + additive Kawase bloom + Khronos PBR Neutral tonemap + exact sRGB
//!    encoding (ZERO CRT scanlines).
//! 8. `HUD_2D_WGSL`: Crisp native-resolution unlit 2D pixel-art HUD, text & fog-of-war minimap.

/// Static 3D dungeon geometry + instanced 3D prop & character/mob meshes in linear HDR with
/// 3-band stepped cel lighting, cool purple-shifted deep shadows, crisp cel specular dot on
/// non-emissive shiny surfaces (`color_ao.a < 0`), pure HDR emissive radiance (`color_ao.a > 0`),
/// single Fresnel rim band, 2D XZ cast shadows, and linear camera depth in `.a`.
pub const WORLD_3D_WGSL: &str = r#"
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
    // rgb = linear Midnight Crypt ambient color, w = hdr_scale (1.0 on Rgba16Float, 0.25 on Rgba8UnormSrgb)
    ambient_hdr: vec4<f32>,
    // xyz = unit camera forward vector, w = inv_hdr_scale (1.0 on Rgba16Float, 4.0 on Rgba8UnormSrgb)
    cam_fwd_inv_hdr: vec4<f32>,
    // x = light_count (<=12), y = occluder_count (<=24), z = hitstop_flash, w = is_reflection_pass (>0.5)
    counts_flags: vec4<f32>,
    lights: array<Light3D, 12>,
    // 2D XZ occluder segments (ax, az, bx, bz) in world tiles
    occluders: array<vec4<f32>, 24>,
};

@group(0) @binding(0)
var<uniform> u_scene: Scene3DUniform;

@group(1) @binding(0)
var t_atlas: texture_2d<f32>;

@group(1) @binding(1)
var s_atlas: sampler;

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
};

struct LightingResult {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
};

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let clamped = max(c, vec3<f32>(0.0));
    let lo = clamped / 12.92;
    let hi = pow((clamped + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(lo, hi, clamped > vec3<f32>(0.04045));
}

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

fn eval_lighting_3d(world_pos: vec3<f32>, normal: vec3<f32>, v_dir: vec3<f32>, shiny: f32) -> LightingResult {
    let light_count = u32(u_scene.counts_flags.x + 0.5);
    let occ_count = u32(u_scene.counts_flags.y + 0.5);
    let n = normalize(normal);
    // Push shadow sample slightly off wall faces along XZ normal so lit faces don't self-shadow
    let sp_xz = world_pos.xz + n.xz * 0.06;

    var diff_accum = vec3<f32>(0.0);
    var spec_accum = vec3<f32>(0.0);
    let spec_thresh = 0.88 - shiny * 0.14;
    let spec_gain = 0.45 + 0.95 * shiny;

    for (var i: u32 = 0u; i < 12u; i = i + 1u) {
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
        let ldir = to_light / dist;

        // 3-band stepped cel lighting unified across BOTH 3D dungeon geometry & 3D character/mob models!
        let raw_ndotl = clamp(dot(n, ldir), 0.0, 1.0);
        let band_mid = smoothstep(0.18, 0.26, raw_ndotl);
        let band_hi = smoothstep(0.60, 0.68, raw_ndotl);
        let cel_ndotl = 0.16 + band_mid * 0.46 + band_hi * 0.44;

        var vis = 1.0;
        if (light.color_kind.w > 0.5 && dist > 0.25) {
            let ray = sp_xz - lpos.xz;
            let min_x = min(lpos.x, sp_xz.x);
            let max_x = max(lpos.x, sp_xz.x);
            let min_z = min(lpos.z, sp_xz.y);
            let max_z = max(lpos.z, sp_xz.y);
            for (var j: u32 = 0u; j < 24u; j = j + 1u) {
                if (j >= occ_count) {
                    break;
                }
                let seg = u_scene.occluders[j];
                if (max(seg.x, seg.z) < min_x || min(seg.x, seg.z) > max_x || max(seg.y, seg.w) < min_z || min(seg.y, seg.w) > max_z) {
                    continue;
                }
                if (seg_intersects(lpos.xz, ray, seg.xy, seg.zw)) {
                    vis = 0.08;
                    break;
                }
            }
        }

        // Hot-core-to-rich-edge linear color ramp
        let core_hot = norm_d * norm_d * norm_d * 0.28;
        let ramped_col = light.color_kind.rgb + vec3<f32>(0.90, 0.80, 0.62) * core_hot;
        diff_accum = diff_accum + ramped_col * (atten * cel_ndotl * vis);

        // Crisp cel specular dot on non-emissive shiny surfaces ONLY (steel, gold, crystal, iron)!
        if (shiny > 0.01) {
            let h_vec = normalize(ldir + v_dir);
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
    out.clip_pos = u_scene.view_proj * vec4<f32>(world_p, 1.0);
    return out;
}

fn shade_world_linear(in: WorldOut, tex: vec4<f32>) -> vec3<f32> {
    // `tex.rgb` is hardware-decoded linear from `Rgba8UnormSrgb`; `color_ao.rgb` & `tint.rgb` are linear from VS
    let base = tex.rgb * in.color_ao.rgb * in.tint.rgb;
    let to_cam = u_scene.camera_pos_time.xyz - in.world_pos;
    let cam_dist = length(to_cam);
    let v_dir = to_cam / max(cam_dist, 0.0001);
    let n = normalize(in.normal);

    // Strictly non-overloaded material channels: emissives NEVER receive Blinn-Phong specular!
    let mat_a = in.color_ao.a;
    let emissive = max(mat_a, 0.0);
    let shiny = select(clamp(-mat_a, 0.0, 1.0), 0.0, emissive > 0.01);

    let light_res = eval_lighting_3d(in.world_pos, n, v_dir, shiny);

    // Cool purple-shifted deep shadow band for cohesive Midnight Crypt cel shading!
    let direct_luma = dot(light_res.diffuse, vec3<f32>(0.299, 0.587, 0.114));
    let shadow_t = 1.0 - smoothstep(0.05, 0.36, direct_luma);
    let cool_ambient = u_scene.ambient_hdr.rgb * mix(
        vec3<f32>(1.0, 1.0, 1.0),
        vec3<f32>(0.82, 0.76, 1.26),
        shadow_t
    );

    var lit = base * (cool_ambient + light_res.diffuse);

    // Crisp cel specular dot (non-emissive shiny materials only)
    if (shiny > 0.01) {
        lit = lit + light_res.specular * mix(vec3<f32>(0.86, 0.90, 1.0), base + vec3<f32>(0.22), 0.36);
    }

    // Single crisp Fresnel rim band on vertical 3D silhouettes & shiny edges (never on pure emissives)
    let fresnel = clamp(1.0 - max(dot(n, v_dir), 0.0), 0.0, 1.0);
    let rim_band = smoothstep(0.62, 0.72, fresnel);
    let non_floor = 1.0 - smoothstep(0.84, 0.96, n.y);
    let non_emissive = 1.0 - smoothstep(0.05, 0.20, emissive);
    let rim_col = vec3<f32>(0.042, 0.060, 0.18) + min(light_res.diffuse, vec3<f32>(1.0)) * 0.24;
    lit = lit + rim_col * (rim_band * non_emissive * (0.28 * non_floor + 0.36 * shiny));

    // Pure linear HDR emissive radiance (>1.0 naturally crosses bloom threshold while stone stays <1.0!)
    if (emissive > 0.01) {
        let em_hdr = mix(0.85, 1.45 + emissive * 1.40, smoothstep(0.05, 0.95, emissive));
        lit = max(lit, base * em_hdr);
    }

    // Midnight Crypt linear atmospheric depth fog
    let fog_t = clamp((cam_dist - 19.0) / 28.0, 0.0, 0.58);
    lit = mix(lit, vec3<f32>(0.0032, 0.0022, 0.0082), fog_t);

    // Subtle impact flash on heavy hit-stop + crisp white entity hit_flash (`inst_scale_xyz.w`)
    let hit_flash = u_scene.counts_flags.z;
    lit = lit + vec3<f32>(0.14, 0.12, 0.18) * clamp(hit_flash, 0.0, 0.5);
    if (in.hit_flash > 0.005) {
        lit = mix(lit, vec3<f32>(1.35, 1.30, 1.18), in.hit_flash * 0.85);
    }

    return clamp(lit * u_scene.ambient_hdr.w, vec3<f32>(0.0), vec3<f32>(64.0));
}

@fragment
fn fs_opaque(in: WorldOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_atlas, s_atlas, in.uv);
    if (u_scene.counts_flags.w > 0.5 && in.world_pos.y < -0.14) {
        discard;
    }
    let lit = shade_world_linear(in, tex);
    // Main pass packs normalized linear camera depth in `.a` for DOF; reflection pass stores coverage `1.0`!
    let view_z = dot(in.world_pos - u_scene.camera_pos_time.xyz, u_scene.cam_fwd_inv_hdr.xyz);
    let lin_depth = clamp(view_z / 42.0, 0.0, 1.0);
    let out_a = select(lin_depth, 1.0, u_scene.counts_flags.w > 0.5);
    return vec4<f32>(lit, out_a);
}

@fragment
fn fs_alpha(in: WorldOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_atlas, s_atlas, in.uv);
    if (u_scene.counts_flags.w > 0.5 && in.world_pos.y < -0.14) {
        discard;
    }
    let alpha = tex.a * in.tint.a;
    if (alpha < 0.04) {
        discard;
    }
    let lit = shade_world_linear(in, tex);
    return vec4<f32>(lit, alpha);
}
"#;

/// Linear HDR upright & flat XZ pixel-art billboards (projectiles, props, torch flames,
/// raised 3D spell beams, 3D particles & unlit pure dark contact shadows).
pub const BILLBOARD_3D_WGSL: &str = r#"
struct Light3D {
    pos_radius: vec4<f32>,
    color_kind: vec4<f32>,
};

struct Scene3DUniform {
    view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    ambient_hdr: vec4<f32>,
    cam_fwd_inv_hdr: vec4<f32>,
    counts_flags: vec4<f32>,
    lights: array<Light3D, 12>,
    occluders: array<vec4<f32>, 24>,
};

@group(0) @binding(0)
var<uniform> u_scene: Scene3DUniform;

@group(1) @binding(0)
var t_atlas: texture_2d<f32>;

@group(1) @binding(1)
var s_atlas: sampler;

struct BillboardIn {
    @location(0) corner: vec2<f32>,
    // xyz = world anchor (bottom-center for upright sprites, center for flat XZ quads), w = rot radians
    @location(1) pos_rot: vec4<f32>,
    // xy = width/height in world tiles, z = flip_x (>0.5),
    // w = flags bitmask (2 = emissive HDR, 4 = flat XZ quad, 8 = unlit, 16 = pure dark shadow)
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

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let clamped = max(c, vec3<f32>(0.0));
    let lo = clamped / 12.92;
    let hi = pow((clamped + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(lo, hi, clamped > vec3<f32>(0.04045));
}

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

fn eval_billboard_light(world_pos: vec3<f32>, flat_xz: bool) -> vec3<f32> {
    let light_count = u32(u_scene.counts_flags.x + 0.5);
    let occ_count = u32(u_scene.counts_flags.y + 0.5);
    let n = select(vec3<f32>(0.0, 0.55, 0.835), vec3<f32>(0.0, 1.0, 0.0), flat_xz);

    var accum = u_scene.ambient_hdr.rgb;
    for (var i: u32 = 0u; i < 12u; i = i + 1u) {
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
        if (light.color_kind.w > 0.5 && dist > 0.25) {
            let ray = world_pos.xz - lpos.xz;
            let min_x = min(lpos.x, world_pos.x);
            let max_x = max(lpos.x, world_pos.x);
            let min_z = min(lpos.z, world_pos.z);
            let max_z = max(lpos.z, world_pos.z);
            for (var j: u32 = 0u; j < 24u; j = j + 1u) {
                if (j >= occ_count) {
                    break;
                }
                let seg = u_scene.occluders[j];
                if (max(seg.x, seg.z) < min_x || min(seg.x, seg.z) > max_x || max(seg.y, seg.w) < min_z || min(seg.y, seg.w) > max_z) {
                    continue;
                }
                if (seg_intersects(lpos.xz, ray, seg.xy, seg.zw)) {
                    vis = 0.10;
                    break;
                }
            }
        }
        let core_hot = norm_d * norm_d * norm_d * 0.22;
        let ramped_col = light.color_kind.rgb + vec3<f32>(0.88, 0.80, 0.64) * core_hot;
        accum = accum + ramped_col * (atten * ndotl * vis);
    }
    return accum;
}

@vertex
fn vs_main(in: BillboardIn) -> BillboardOut {
    var out: BillboardOut;
    let flags = u32(in.size_flip.w + 0.5);
    let flat_xz = (flags & 4u) != 0u;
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
    if ((flags & 16u) != 0u) {
        let sh_rgb = vec3<f32>(0.0018, 0.0012, 0.0045) * u_scene.ambient_hdr.w;
        return vec4<f32>(sh_rgb, clamp(tex.a * in.tint.a, 0.0, 0.92));
    }

    var rgb = tex.rgb * in.tint.rgb;
    let flash = clamp(in.fx_params.x, 0.0, 1.0);
    if (flash > 0.005) {
        rgb = mix(rgb, vec3<f32>(1.35, 1.30, 1.18), flash);
    }

    let is_emissive = (flags & 2u) != 0u;
    let is_unlit = (flags & 8u) != 0u;

    if (!is_unlit) {
        let flat_xz = (flags & 4u) != 0u;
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
"#;

/// 3D Planar Water Reflection & Elemental Alchemy Surface Shader in linear HDR.
/// Samples hardware-linear atlas tile + Pass-1 linear HDR planar reflection texture (`t_refl`),
/// evaluates cel water sparkle, frozen crystal sheen, oil iridescence, and electric crackle.
pub const WATER_3D_WGSL: &str = r#"
struct Light3D {
    pos_radius: vec4<f32>,
    color_kind: vec4<f32>,
};

struct Scene3DUniform {
    view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    ambient_hdr: vec4<f32>,
    cam_fwd_inv_hdr: vec4<f32>,
    counts_flags: vec4<f32>,
    lights: array<Light3D, 12>,
    occluders: array<vec4<f32>, 24>,
};

@group(0) @binding(0)
var<uniform> u_scene: Scene3DUniform;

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
        let wave_raw = sin(pz * 0.58 + t * 4.2 + floor(px * 0.125) * 0.9);
        ripple = floor(wave_raw * 1.4 + 0.5) * 0.0034;
        wave_slope = wave_raw * 0.16;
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

    let v_dir = normalize(u_scene.camera_pos_time.xyz - in.world_pos);
    let n_water = normalize(vec3<f32>(wave_slope * 0.5, 1.0, wave_slope));
    let light_count = u32(u_scene.counts_flags.x + 0.5);
    var accum = u_scene.ambient_hdr.rgb;
    var spec_accum = vec3<f32>(0.0);
    let spec_thresh = select(0.84, 0.89, mode > 1.5);

    for (var i: u32 = 0u; i < 12u; i = i + 1u) {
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
            let h_vec = normalize(ldir + v_dir);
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
"#;

/// Analytic Additive Linear HDR Volumetric Light Halos & Ground Bloom Pools.
pub const GLOW_3D_WGSL: &str = r#"
struct Light3D {
    pos_radius: vec4<f32>,
    color_kind: vec4<f32>,
};

struct Scene3DUniform {
    view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    ambient_hdr: vec4<f32>,
    cam_fwd_inv_hdr: vec4<f32>,
    counts_flags: vec4<f32>,
    lights: array<Light3D, 12>,
    occluders: array<vec4<f32>, 24>,
};

@group(0) @binding(0)
var<uniform> u_scene: Scene3DUniform;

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

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let clamped = max(c, vec3<f32>(0.0));
    let lo = clamped / 12.92;
    let hi = pow((clamped + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(lo, hi, clamped > vec3<f32>(0.04045));
}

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
        let to_cam = normalize(u_scene.camera_pos_time.xyz - center);
        let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), to_cam));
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
"#;

/// Fullscreen-triangle HDR Bright-Pass + Kawase Downsample (`fs_extract`)
/// and Full-Color Kawase Blur (`fs_dof_blur`) for subtle tilt-shift DOF.
pub const BLOOM_EXTRACT_WGSL: &str = r#"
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

fn sample_kawase_5(uv: vec2<f32>, offset: vec2<f32>) -> vec3<f32> {
    let c0 = textureSample(t_src, s_lin, uv).rgb * 4.0;
    let c1 = textureSample(t_src, s_lin, uv + vec2<f32>(-offset.x, -offset.y)).rgb;
    let c2 = textureSample(t_src, s_lin, uv + vec2<f32>( offset.x, -offset.y)).rgb;
    let c3 = textureSample(t_src, s_lin, uv + vec2<f32>(-offset.x,  offset.y)).rgb;
    let c4 = textureSample(t_src, s_lin, uv + vec2<f32>( offset.x,  offset.y)).rgb;
    return (c0 + c1 + c2 + c3 + c4) * 0.125;
}

@fragment
fn fs_extract(in: FullOut) -> @location(0) vec4<f32> {
    let hp = u_post.texel_hdr.xy * max(u_post.params.z, 0.5);
    let hdr = sample_kawase_5(in.uv, hp) * u_post.texel_hdr.w;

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
"#;

/// Fullscreen-triangle Dual-Filter Kawase Pyramid Downsample (`fs_down`)
/// and Tent Upsample + Level Accumulation (`fs_up`) — zero compute shaders, 100% WebGL2 & WebGPU safe.
pub const KAWASE_WGSL: &str = r#"
struct KawaseUniform {
    // xy = half-texel step (0.5/src_w, 0.5/src_h), z = filter radius scale, w = upsample add weight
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
    let base = textureSample(t_add, s_add, in.uv).rgb;
    return vec4<f32>(base * u_kawase.step_params.w + up * 0.78, 1.0);
}
"#;

/// Native-Resolution Final HD-2D Composite Pass:
/// - Smooth t3ssel8r sub-pixel stabilized crisp pixel-art upscale (ZERO shimmer, ZERO staircasing)
/// - Toggleable subtle tilt-shift DOF reading opaque linear depth from `hdr.a`
/// - Additive Dual-Filter Kawase HDR bloom
/// - Khronos PBR Neutral Tonemap (preserving rich Midnight Crypt jewel tones!)
/// - Clean sRGB / non-sRGB swapchain output (STRICTLY ZERO CRT scanlines).
pub const COMPOSITE_WGSL: &str = r#"
struct CompositeUniform {
    // xy = subpixel_uv_offset (in UV units), zw = hdr_size (w, h)
    subpixel_hdr_size: vec4<f32>,
    // x = inv_hdr_scale, y = bloom_intensity, z = focus_depth (0..1), w = dof_enabled (>0.5)
    hdr_bloom_dof: vec4<f32>,
    // x = surface_is_srgb (>0.5), y = dof_strength, z = sharp_band, w = unused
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

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = clamped * 12.92;
    let hi = 1.055 * pow(max(clamped, vec3<f32>(0.0001)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(lo, hi, clamped > vec3<f32>(0.0031308));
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

/// Crisp pixel-art anti-aliased sub-pixel sampling (t3ssel8r / IQ):
/// keeps low-res texel interiors 100% sharp while anti-aliasing only across ~1 native screen pixel
/// at texel boundaries so sub-pixel camera scrolling glides smoothly with zero staircasing.
fn sample_crisp_subpixel(uv: vec2<f32>, tex_size: vec2<f32>) -> vec4<f32> {
    let p = uv * tex_size;
    let i = floor(p);
    let f = p - i;
    let fw = max(fwidth(p), vec2<f32>(0.001));
    let smooth_f = clamp((f - vec2<f32>(0.5)) / fw + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let final_uv = (i + smooth_f) / tex_size;
    return textureSample(t_hdr, s_lin, final_uv);
}

@fragment
fn fs_main(in: FullOut) -> @location(0) vec4<f32> {
    let hdr_size = max(u_comp.subpixel_hdr_size.zw, vec2<f32>(1.0, 1.0));
    let half_tx = vec2<f32>(0.5, 0.5) / hdr_size;
    let sample_uv = clamp(in.uv + u_comp.subpixel_hdr_size.xy, half_tx, vec2<f32>(1.0, 1.0) - half_tx);

    let inv_hdr = u_comp.hdr_bloom_dof.x;
    let hdr_raw = sample_crisp_subpixel(sample_uv, hdr_size);
    let bloom_hdr = textureSample(t_bloom, s_lin, sample_uv).rgb * inv_hdr;
    let dof_hdr = textureSample(t_dof, s_lin, sample_uv).rgb * inv_hdr;

    var col = hdr_raw.rgb * inv_hdr;

    // Subtle toggleable Tilt-Shift DOF: generous sharp center band keeps combat & telegraphs 100% crisp
    if (u_comp.hdr_bloom_dof.w > 0.5) {
        let lin_depth = hdr_raw.a;
        let focus_depth = u_comp.hdr_bloom_dof.z;
        let sharp_band = u_comp.surface_params.z;
        let depth_coc = smoothstep(sharp_band, sharp_band + 0.16, abs(lin_depth - focus_depth));
        let edge_guard = smoothstep(0.18, 0.44, abs(in.uv.y - 0.5));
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
"#;

/// Crisp native-resolution unlit 2D screen-space pixel-art HUD & fog-of-war minimap shader
/// (runs AFTER composite/upscale so text, pips, reticles & minimap stay razor-sharp; ZERO CRT scanlines).
pub const HUD_2D_WGSL: &str = r#"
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
"#;
