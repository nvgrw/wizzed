//! WebGPU (MSL) + WebGL2 (GLSL ES 3.00) + Native compatible WGSL shaders
//! for the True 3D HD-2D Midnight Crypt renderer:
//! 1. `WORLD_3D_WGSL`: Static 3D dungeon geometry (`vs_static`) + Instanced 3D props (`vs_prop`)
//!    with normal-lit 3D point lights, hot-core torch color ramp, 3D Blinn-Phong specular &
//!    sculptural rim lighting, crisp 2D XZ cast shadows, Midnight Crypt depth fog & sRGB.
//! 2. `BILLBOARD_3D_WGSL`: Upright HD-2D pixel-art billboards (3-tone robe swap, hit-flash),
//!    flat XZ ground decals, contact shadows, 3D raised beams & 3D pixel particles.
//! 3. `WATER_3D_WGSL`: Recessed 3D planar water reflections with pixel-stepped wave ripples,
//!    per-light Blinn-Phong water sparkle, frozen frost sheen, oil iridescence, mobile-safe
//!    integer spark hash & vivid reflected flames/spells.
//! 4. `GLOW_3D_WGSL`: Analytic additive volumetric light halos & ground bloom pools around
//!    torches, queued-element wizard staves, fireballs, beams, prisms & summon circles
//!    (zero extra texture bandwidth!).
//! 5. `HUD_2D_WGSL`: Crisp unlit screen-space pixel-art HUD & corner minimap (ZERO CRT scanlines).

/// Static 3D dungeon geometry + instanced 3D prop meshes with real 3D normal lighting,
/// hot-core light ramp, Blinn-Phong specular + Fresnel rim lighting, up to 12 dynamic 3D
/// point lights (max 4 shadow casters x 24 occluders with fast AABB reject), planar reflection
/// Y-clipping, Midnight Crypt fog, and piecewise-accurate sRGB output.
pub const WORLD_3D_WGSL: &str = r#"
struct Light3D {
    // xyz = 3D world position, w = radius in world tiles
    pos_radius: vec4<f32>,
    // rgb = jewel light color * intensity, w = casts_shadows (>0.5)
    color_kind: vec4<f32>,
};

struct Scene3DUniform {
    view_proj: mat4x4<f32>,
    // xyz = camera world position, w = wrapped local time
    camera_pos_time: vec4<f32>,
    // rgb = Midnight Crypt ambient color, w = surface_is_srgb (>0.5)
    ambient_srgb: vec4<f32>,
    // x = light_count (<=12), y = occluder_count (<=24), z = hitstop_flash, w = clip_below_water (>0.5)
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

    var diff_accum = u_scene.ambient_srgb.rgb;
    var spec_accum = vec3<f32>(0.0);

    let spec_exp = mix(14.0, 34.0, shiny);
    let spec_strength = mix(0.24, 0.72, shiny);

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
        let ndotl = max(dot(n, ldir), 0.16);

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
                    vis = 0.07;
                    break;
                }
            }
        }

        // Hot-core-to-rich-edge color ramp: near-source lifts toward luminous incandescent gold-white
        let core_hot = norm_d * norm_d * norm_d * 0.36;
        let ramped_col = light.color_kind.rgb + vec3<f32>(0.95, 0.90, 0.80) * core_hot;
        diff_accum = diff_accum + ramped_col * (atten * ndotl * vis);

        // 3D Blinn-Phong specular highlight on stone bevels, iron braziers, boulders & crystal prisms
        let h_vec = normalize(ldir + v_dir);
        let ndoth = max(dot(n, h_vec), 0.0);
        let spec_term = pow(max(ndoth, 0.0001), spec_exp) * step(0.01, ndoth);
        spec_accum = spec_accum + ramped_col * (spec_term * atten * vis * spec_strength);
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
    out.color_ao = in.color_ao;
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

    out.world_pos = world_p;
    out.normal = rot_norm;
    out.uv = in.uv;
    out.color_ao = vec4<f32>(in.color_ao.rgb, max(in.color_ao.a, in.inst_rot_emissive.w));
    out.tint = in.inst_tint;
    out.hit_flash = clamp(in.inst_scale_xyz.w, 0.0, 1.0);
    out.clip_pos = u_scene.view_proj * vec4<f32>(world_p, 1.0);
    return out;
}

fn shade_world(in: WorldOut, tex: vec4<f32>) -> vec4<f32> {
    let base = tex.rgb * in.color_ao.rgb * in.tint.rgb;
    let to_cam = u_scene.camera_pos_time.xyz - in.world_pos;
    let cam_dist = length(to_cam);
    let v_dir = to_cam / max(cam_dist, 0.0001);
    let n = normalize(in.normal);

    // Crystal prisms, translucent domes, ice walls & glowing ruins shine more crisply than rough stone
    let shiny = clamp(in.color_ao.a * 1.4 + (1.0 - in.tint.a) * 0.9, 0.0, 1.0);
    let light_res = eval_lighting_3d(in.world_pos, n, v_dir, shiny);

    let max_ch = max(base.r, max(base.g, base.b));
    let min_ch = min(base.r, min(base.g, base.b));
    let chroma = max_ch - min_ch;
    let emissive_lift = max(
        in.color_ao.a * 0.95,
        smoothstep(0.66, 0.96, max_ch) * (0.32 + 0.45 * chroma)
    );

    let effective = max(light_res.diffuse, vec3<f32>(emissive_lift + 0.14));
    var lit = base * effective;

    // 3D Blinn-Phong specular glint + jewel highlight bloom where dynamic light overflows > 1.02
    lit = lit + light_res.specular * mix(vec3<f32>(0.85, 0.88, 1.0), base + vec3<f32>(0.35), 0.45);
    let over = max(light_res.diffuse - vec3<f32>(1.02), vec3<f32>(0.0));
    lit = lit + over * 0.18;

    // Subtle sculptural Fresnel rim lighting on vertical 3D silhouettes (boulders, walls, prisms, braziers)
    let fresnel = pow(clamp(1.0 - max(dot(n, v_dir), 0.0), 0.0, 1.0), 3.0);
    let non_floor = 1.0 - smoothstep(0.85, 0.98, n.y);
    let rim_col = vec3<f32>(0.16, 0.20, 0.42) + min(light_res.diffuse, vec3<f32>(1.4)) * 0.24;
    lit = lit + rim_col * (fresnel * (0.30 * non_floor + 0.42 * shiny));

    // Midnight Crypt atmospheric depth fog
    let fog_t = clamp((cam_dist - 19.0) / 28.0, 0.0, 0.58);
    lit = mix(lit, vec3<f32>(0.036, 0.028, 0.072), fog_t);

    // Subtle impact flash on heavy hit-stop + crisp white entity hit_flash (`inst_scale_xyz.w`)!
    let hit_flash = u_scene.counts_flags.z;
    lit = mix(lit, lit + vec3<f32>(0.18, 0.16, 0.22), clamp(hit_flash, 0.0, 0.5));
    if (in.hit_flash > 0.005) {
        lit = mix(lit, vec3<f32>(1.0, 0.98, 0.92), in.hit_flash * 0.85);
    }

    lit = clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0));
    if (u_scene.ambient_srgb.w > 0.5) {
        lit = srgb_to_linear(lit);
    }
    return vec4<f32>(lit, tex.a * in.tint.a);
}

@fragment
fn fs_opaque(in: WorldOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_atlas, s_atlas, in.uv);
    if (u_scene.counts_flags.w > 0.5 && in.world_pos.y < -0.14) {
        discard;
    }
    return shade_world(in, tex);
}

@fragment
fn fs_alpha(in: WorldOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_atlas, s_atlas, in.uv);
    if (u_scene.counts_flags.w > 0.5 && in.world_pos.y < -0.14) {
        discard;
    }
    if (tex.a * in.tint.a < 0.04) {
        discard;
    }
    return shade_world(in, tex);
}
"#;

/// Upright HD-2D pixel-art billboards (3-tone robe swap, hit-flash, 3D lighting + shadows),
/// flat XZ ground decals / contact shadows / raised beams, and 3D pixel particles.
pub const BILLBOARD_3D_WGSL: &str = r#"
struct Light3D {
    pos_radius: vec4<f32>,
    color_kind: vec4<f32>,
};

struct Scene3DUniform {
    view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    ambient_srgb: vec4<f32>,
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
    // xyz = world anchor (bottom-center for upright sprites, center for flat XZ quads), w = yaw radians
    @location(1) pos_rot: vec4<f32>,
    // xy = width/height in world tiles, z = flip_x (>0.5),
    // w = flags bitmask (1 = robe swap, 2 = emissive, 4 = flat XZ quad, 8 = unlit, 16 = pure dark shadow)
    @location(2) size_flip: vec4<f32>,
    @location(3) uv_rect: vec4<f32>,
    @location(4) tint: vec4<f32>,
    // rgb = primary robe color, w = hit flash amount (0..1)
    @location(5) robe_primary: vec4<f32>,
    // rgb = shadow robe color, w = alpha cutoff (0.04 translucent, 0.25 opaque cutout)
    @location(6) robe_shadow: vec4<f32>,
};

struct BillboardOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) tint: vec4<f32>,
    @location(3) @interpolate(flat) robe_primary: vec4<f32>,
    @location(4) @interpolate(flat) robe_shadow: vec4<f32>,
    @location(5) @interpolate(flat) flags_f: f32,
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

    var accum = u_scene.ambient_srgb.rgb;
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
        let ndotl = max(dot(n, to_light / dist), 0.36);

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
        let core_hot = norm_d * norm_d * norm_d * 0.28;
        let ramped_col = light.color_kind.rgb + vec3<f32>(0.90, 0.86, 0.78) * core_hot;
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
        // HD-2D upright pixel-art sprite anchored at bottom-center `(pos.x, pos.y, pos.z)`.
        // Supports jaunty Z-lean / waddle tilt (`in.pos_rot.w`) around the planted boot pivot `(0, 0)`
        // + slight 16 deg backward tilt for crisp readability under our Magicka camera pitch!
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
    out.tint = in.tint;
    out.robe_primary = in.robe_primary;
    out.robe_shadow = in.robe_shadow;
    out.flags_f = in.size_flip.w;
    return out;
}

@fragment
fn fs_main(in: BillboardOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_atlas, s_atlas, in.uv);
    if (u_scene.counts_flags.w > 0.5 && in.world_pos.y < -0.14) {
        discard;
    }
    let cutoff = max(in.robe_shadow.w, 0.04);
    if (tex.a < cutoff) {
        discard;
    }

    let flags = u32(in.flags_f + 0.5);

    // Pure unlit deep contact shadow: NEVER washed out by nearby torches or staff light!
    if ((flags & 16u) != 0u) {
        var sh_rgb = vec3<f32>(0.02, 0.01, 0.05);
        if (u_scene.ambient_srgb.w > 0.5) {
            sh_rgb = srgb_to_linear(sh_rgb);
        }
        return vec4<f32>(sh_rgb, clamp(tex.a * in.tint.a, 0.0, 0.92));
    }

    var rgb = tex.rgb;

    // 3-tone sentinel palette swap for wizard robes & hoods
    if ((flags & 1u) != 0u) {
        let is_g_zero = 1.0 - step(0.03, tex.g);
        let is_r_hi = step(0.96, tex.r);
        let is_b_hi = step(0.96, tex.b);
        let is_r_mid = step(0.46, tex.r) * (1.0 - step(0.55, tex.r));
        let is_b_mid = step(0.46, tex.b) * (1.0 - step(0.55, tex.b));

        let mask_pri = is_r_hi * is_g_zero * is_b_hi;
        let mask_shd = is_r_mid * is_g_zero * is_b_mid;
        let mask_hi  = is_r_hi * is_g_zero * is_b_mid;

        let robe_hi = min(in.robe_primary.rgb * 1.32 + vec3<f32>(0.08, 0.08, 0.10), vec3<f32>(1.0));
        rgb = mix(rgb, in.robe_primary.rgb, mask_pri);
        rgb = mix(rgb, in.robe_shadow.rgb, mask_shd);
        rgb = mix(rgb, robe_hi, mask_hi);
    }

    rgb = rgb * in.tint.rgb;

    // White hit-flash override
    let flash = clamp(in.robe_primary.w, 0.0, 1.0);
    rgb = mix(rgb, vec3<f32>(1.0, 0.98, 0.92), flash);

    let is_emissive = (flags & 2u) != 0u;
    let is_unlit = (flags & 8u) != 0u;

    if (!is_unlit) {
        let flat_xz = (flags & 4u) != 0u;
        let accum = eval_billboard_light(in.world_pos, flat_xz);
        let max_ch = max(rgb.r, max(rgb.g, rgb.b));
        let min_ch = min(rgb.r, min(rgb.g, rgb.b));
        let chroma = max_ch - min_ch;
        let em_lift = select(
            smoothstep(0.66, 0.96, max_ch) * (0.35 + 0.45 * chroma),
            0.94,
            is_emissive
        );
        let effective = max(accum, vec3<f32>(em_lift + 0.24));
        rgb = rgb * effective;
        let over = max(accum - vec3<f32>(1.02), vec3<f32>(0.0));
        rgb = rgb + over * 0.16;
    } else if (is_emissive) {
        rgb = min(rgb * 1.18, vec3<f32>(1.0));
    }

    let hit_flash = u_scene.counts_flags.z;
    rgb = mix(rgb, rgb + vec3<f32>(0.18, 0.16, 0.22), clamp(hit_flash, 0.0, 0.5));
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));

    if (u_scene.ambient_srgb.w > 0.5) {
        rgb = srgb_to_linear(rgb);
    }
    return vec4<f32>(rgb, tex.a * in.tint.a);
}
"#;

/// 3D Planar Water Reflection & Elemental Alchemy Surface Shader.
/// Samples base atlas tile + Pass-1 half-res 3D planar reflection texture (`t_refl`)
/// by screen-space clip UV with pixel-stepped horizontal wave ripples, Blinn-Phong water
/// sparkle from all nearby 3D point lights, frozen crystal sheen, iridescent oil gloss,
/// and mobile-safe integer electric crackle.
pub const WATER_3D_WGSL: &str = r#"
struct Light3D {
    pos_radius: vec4<f32>,
    color_kind: vec4<f32>,
};

struct Scene3DUniform {
    view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    ambient_srgb: vec4<f32>,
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

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let clamped = max(c, vec3<f32>(0.0));
    let lo = clamped / 12.92;
    let hi = pow((clamped + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(lo, hi, clamped > vec3<f32>(0.04045));
}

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
    let refl = textureSample(t_refl, s_refl, screen_uv);
    if (base.a < 0.04) {
        discard;
    }

    // Evaluate 3D point lighting + shimmering Blinn-Phong water specular glints!
    let v_dir = normalize(u_scene.camera_pos_time.xyz - in.world_pos);
    let n_water = normalize(vec3<f32>(wave_slope * 0.5, 1.0, wave_slope));
    let light_count = u32(u_scene.counts_flags.x + 0.5);
    var accum = u_scene.ambient_srgb.rgb;
    var spec_accum = vec3<f32>(0.0);
    let spec_pow = select(22.0, 38.0, mode > 1.5);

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
            accum = accum + light.color_kind.rgb * (atten * 0.88);
            let h_vec = normalize(ldir + v_dir);
            let ndoth = max(dot(n_water, h_vec), 0.0);
            let sp = pow(max(ndoth, 0.0001), spec_pow) * step(0.01, ndoth);
            spec_accum = spec_accum + light.color_kind.rgb * (sp * atten * 0.85);
        }
    }

    var col = base.rgb * max(accum, vec3<f32>(0.20));

    if (mode < 0.5) {
        let caustic = step(0.84, sin(px * 0.35 + pz * 0.25 + t * 2.6) * 0.5 + 0.5);
        col = col + vec3<f32>(0.05, 0.13, 0.18) * caustic;
        // Vivid luminous reflections of torches, walls, wizards & additive spell halos
        let refl_tint = min(refl.rgb * vec3<f32>(0.86, 1.02, 1.18) * 1.18, vec3<f32>(1.35));
        col = mix(col, refl_tint, clamp(refl.a * refl_strength * 0.80, 0.0, 0.88));
        col = col + spec_accum;
    } else if (mode > 1.5) {
        let diag = (px + pz) - floor((px + pz) / 10.0) * 10.0;
        let glint = step(8.5, diag) * 0.18;
        let ice_refl = mix(refl.rgb * 1.12, vec3<f32>(0.70, 0.96, 1.0), 0.32);
        col = mix(col, ice_refl, clamp(refl.a * refl_strength * 0.62, 0.0, 0.78));
        col = min(col + vec3<f32>(0.10, 0.24, 0.30) + vec3<f32>(glint) + spec_accum * 0.95, vec3<f32>(1.0));
    } else {
        let irid = vec3<f32>(
            0.5 + 0.5 * sin(px * 0.22 + t * 1.4),
            0.3 + 0.4 * sin(pz * 0.26 + t * 1.8 + 2.0),
            0.7 + 0.3 * sin((px + pz) * 0.18 + t * 1.2 + 4.0)
        );
        let gloss_refl = refl.rgb * mix(vec3<f32>(0.72, 0.62, 0.88), irid, oil_gloss * 0.38);
        col = mix(col, gloss_refl, clamp(refl.a * refl_strength * 0.60, 0.0, 0.78));
        col = col + irid * oil_gloss * 0.10 + spec_accum * 0.70;
    }

    if (electrified > 0.05) {
        let ix = bitcast<u32>(i32(px));
        let iz = bitcast<u32>(i32(pz));
        let it = u32(max(floor(t * 16.0), 0.0));
        let spark_hash = hash_u32((ix * 73856093u) ^ (iz * 19349663u) ^ (it * 83492791u));
        let bolt_line = step(0.84, spark_hash);
        let pulse = 0.55 + 0.45 * sin(t * 22.0 + pz * 0.5);
        let elec_col = mix(vec3<f32>(0.38, 0.92, 1.0), vec3<f32>(1.0, 0.94, 0.32), bolt_line);
        col = mix(col, elec_col, electrified * (0.24 * pulse + 0.58 * bolt_line));
    }

    col = clamp(col, vec3<f32>(0.0), vec3<f32>(1.0));
    if (u_scene.ambient_srgb.w > 0.5) {
        col = srgb_to_linear(col);
    }
    return vec4<f32>(col, base.a);
}
"#;

/// Analytic Additive Volumetric Light Halos & Ground Bloom Pools (ZERO extra texture fetch!).
/// Draws camera-facing volumetric spherical auras (`mode == 0`), flat XZ glowing floor pools
/// (`mode == 1`), and gently shimmering torch flame halos (`mode == 2`) with additive blending.
pub const GLOW_3D_WGSL: &str = r#"
struct Light3D {
    pos_radius: vec4<f32>,
    color_kind: vec4<f32>,
};

struct Scene3DUniform {
    view_proj: mat4x4<f32>,
    camera_pos_time: vec4<f32>,
    ambient_srgb: vec4<f32>,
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
    // rgb = jewel light color, a = alpha intensity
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
        // Flat XZ floor light pool
        world_p = vec3<f32>(
            center.x + centered.x * half_sz.x,
            center.y,
            center.z + centered.y * half_sz.y
        );
    } else {
        // True camera-facing 3D volumetric billboard pulled slightly toward camera to prevent clipping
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
    out.color_alpha = in.color_alpha;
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

    // Smooth dual-lobe volumetric falloff: bright pinpoint core + lush outer atmospheric haze
    let outer = pow(clamp(1.0 - r, 0.0, 1.0), 2.25);
    let inner = exp(-r2 * 8.5) * (0.45 + 0.55 * core_boost);

    // Optional subtle magical shimmer rays for torches / prisms / summon circles
    var ray_mod = 1.0;
    if (mode > 1.5) {
        let ang = atan2(in.local_uv.y, in.local_uv.x);
        ray_mod = 0.90 + 0.10 * sin(ang * 6.0 + t * 5.0) * (1.0 - r);
    } else if (ring_accent > 0.05) {
        let ring = exp(-pow((r - 0.62) * 7.5, 2.0)) * ring_accent * 0.45;
        ray_mod = 1.0 + ring;
    }

    let falloff = (outer * 0.72 + inner) * ray_mod;
    let alpha = clamp(falloff * in.color_alpha.a, 0.0, 1.0);
    if (alpha < 0.004) {
        discard;
    }

    // Incandescent hot white-gold center blending into saturated jewel-tone halo edge
    var rgb = mix(in.color_alpha.rgb, vec3<f32>(1.0, 0.97, 0.88), clamp(inner * 0.55, 0.0, 0.75));
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (u_scene.ambient_srgb.w > 0.5) {
        rgb = srgb_to_linear(rgb);
    }
    return vec4<f32>(rgb, alpha);
}
"#;

/// Crisp unlit 2D screen-space pixel-art HUD & corner minimap shader (no depth test, ZERO CRT scanlines).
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
    out.tint = in.tint;
    return out;
}

@fragment
fn fs_main(in: HudOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_atlas, s_atlas, in.uv);
    let alpha = tex.a * in.tint.a;
    if (alpha < 0.04) {
        discard;
    }
    var rgb = tex.rgb * in.tint.rgb;
    if (u_hud.screen_srgb.z > 0.5) {
        rgb = srgb_to_linear(rgb);
    }
    return vec4<f32>(rgb, alpha);
}
"#;
