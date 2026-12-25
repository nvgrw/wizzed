//! Dynamic 3D point light gathering, smooth 12-light cap fade-in, 2D XZ shadow occluder
//! extraction, sRGB→linear color conversion, and per-chamber Midnight Crypt ambient moods.

use crate::pipelines::{GpuLight3D, Scene3DUniform};
use crate::shaders::{MAX_LIGHTS, MAX_OCCLUDERS, MAX_SHADOW_LIGHTS};
use gaem_proto::{
    BiomeKind, ChannelKind, Element, EnemyKind, GamePhase, ProjectileKind, PropKind, RoomKind,
    TileKind, TileOverlayKind, WorldSnapshot,
};
use glam::{Mat4, Vec2, Vec3};
use std::collections::VecDeque;

/// Fast per-tile Fog-of-War visibility check against the CPU `fow_mask` (`> 0` = visible).
/// Treats an empty `fow_mask` as all-visible so simple headless unit tests work seamlessly.
#[inline]
pub fn fow_visible(fow_mask: &[u8], map_w: u16, map_h: u16, tx: i32, ty: i32) -> bool {
    if fow_mask.is_empty() {
        return true;
    }
    if tx < 0 || ty < 0 || tx >= map_w as i32 || ty >= map_h as i32 {
        return false;
    }
    let idx = (ty as usize) * (map_w as usize) + (tx as usize);
    fow_mask.get(idx).copied().unwrap_or(0) > 0
}

/// Resolve the active room's biome theme (falling back to `snap.map.biome` if no active room exists).
#[inline]
pub fn active_room_biome(snap: &WorldSnapshot) -> BiomeKind {
    snap.map
        .rooms
        .iter()
        .find(|r| r.id == snap.map.active_room_id)
        .map(|r| r.biome)
        .unwrap_or(snap.map.biome)
}

/// Resolve the biome theme at world position `(x, y)` using per-room `RoomInfo::biome`.
/// Tiles inside a room take that room's biome directly; perimeter walls, outdoor trees, and
/// connecting corridors inherit the nearest room's biome (splitting cleanly at corridor midpoints).
#[inline]
pub fn biome_at_pos(snap: &WorldSnapshot, x: f32, y: f32) -> BiomeKind {
    if snap.map.rooms.is_empty() {
        return snap.map.biome;
    }
    let mut best_biome = snap.map.biome;
    let mut best_d2 = f32::MAX;
    for r in &snap.map.rooms {
        let x0 = r.x as f32;
        let y0 = r.y as f32;
        let x1 = (r.x + r.w) as f32;
        let y1 = (r.y + r.h) as f32;
        let dx = if x < x0 {
            x0 - x
        } else if x > x1 {
            x - x1
        } else {
            0.0
        };
        let dy = if y < y0 {
            y0 - y
        } else if y > y1 {
            y - y1
        } else {
            0.0
        };
        let d2 = dx * dx + dy * dy;
        if d2 == 0.0 {
            return r.biome;
        }
        if d2 < best_d2 {
            best_d2 = d2;
            best_biome = r.biome;
        }
    }
    best_biome
}

/// Data-driven visual atmosphere profile for each procedural biome (linear colors + sun/moon light).
#[derive(Debug, Clone, Copy)]
pub struct BiomeVisualProfile {
    pub sun_dir: [f32; 3],
    pub sun_strength: f32,
    pub sun_color_linear: [f32; 3],
    pub mist_color_linear: [f32; 3],
    pub ambient_base_srgb: Vec3,
    pub ambient_blend: f32,
    pub is_outdoor: bool,
}

/// Deterministic subtle per-floor warmth/hue shift from `biome_seed` (`-1.0..=1.0`).
#[inline]
fn seed_jitter(seed: u32, salt: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9) ^ salt.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    ((x & 0xFFFF) as f32 / 32767.5) - 1.0
}

/// Compute the directional sun/moon light, linear sky/mist clear color, and ambient base
/// for `(biome, biome_seed)`.
pub fn biome_visual_profile(biome: BiomeKind, biome_seed: u32) -> BiomeVisualProfile {
    let warm = seed_jitter(biome_seed, 1) * 0.045;
    let cool = seed_jitter(biome_seed, 2) * 0.035;
    let clamp_rgb = |r: f32, g: f32, b: f32| -> [f32; 3] {
        [r.clamp(0.02, 1.0), g.clamp(0.02, 1.0), b.clamp(0.02, 1.0)]
    };

    match biome {
        BiomeKind::HighlandRuins => {
            // "Sunlit Meadow": balanced, natural painterly daylight — crisp sky mist without neon clipping!
            let dir = Vec3::new(-0.42 + warm * 0.6, 0.80, 0.44 + cool * 0.5).normalize();
            let sun_srgb = clamp_rgb(0.98, 0.94 + warm * 0.25, 0.84 + cool * 0.25);
            let mist_srgb = clamp_rgb(0.42 + warm * 0.10, 0.62 + cool * 0.08, 0.78);
            BiomeVisualProfile {
                sun_dir: dir.to_array(),
                sun_strength: 0.78,
                sun_color_linear: srgb_to_linear_rgb(sun_srgb),
                mist_color_linear: srgb_to_linear_rgb(mist_srgb),
                ambient_base_srgb: Vec3::new(
                    (0.34 + warm * 0.25).clamp(0.24, 0.52),
                    (0.39 + cool * 0.25).clamp(0.28, 0.56),
                    0.42,
                ),
                ambient_blend: 0.86,
                is_outdoor: true,
            }
        }
        BiomeKind::AutumnSanctuary => {
            // "Autumn Glade": calm golden-hour afternoon daylight, warm autumn-ochre mist!
            let dir = Vec3::new(0.54 + warm * 0.5, 0.72, 0.46 - cool * 0.4).normalize();
            let sun_srgb = clamp_rgb(0.98, 0.86 + warm * 0.25, 0.66 + cool * 0.25);
            let mist_srgb = clamp_rgb(0.54 + warm * 0.08, 0.38 + cool * 0.06, 0.28);
            BiomeVisualProfile {
                sun_dir: dir.to_array(),
                sun_strength: 0.78,
                sun_color_linear: srgb_to_linear_rgb(sun_srgb),
                mist_color_linear: srgb_to_linear_rgb(mist_srgb),
                ambient_base_srgb: Vec3::new(
                    (0.36 + warm * 0.20).clamp(0.26, 0.50),
                    (0.32 + cool * 0.18).clamp(0.24, 0.46),
                    0.28,
                ),
                ambient_blend: 0.86,
                is_outdoor: true,
            }
        }
        BiomeKind::DesertOasis => {
            // "Sunlit Oasis": balanced desert daylight, warm turquoise-sand sky mist!
            let dir = Vec3::new(0.44 + warm * 0.5, 0.78, 0.42 + cool * 0.4).normalize();
            let sun_srgb = clamp_rgb(0.98, 0.92 + warm * 0.20, 0.78 + cool * 0.20);
            let mist_srgb = clamp_rgb(0.56 + warm * 0.08, 0.52 + cool * 0.06, 0.44);
            BiomeVisualProfile {
                sun_dir: dir.to_array(),
                sun_strength: 0.80,
                sun_color_linear: srgb_to_linear_rgb(sun_srgb),
                mist_color_linear: srgb_to_linear_rgb(mist_srgb),
                ambient_base_srgb: Vec3::new(
                    (0.40 + warm * 0.18).clamp(0.30, 0.54),
                    (0.36 + cool * 0.18).clamp(0.26, 0.50),
                    0.32,
                ),
                ambient_blend: 0.86,
                is_outdoor: true,
            }
        }
        BiomeKind::FrostTundra => {
            // "Glacial Tundra": crisp alpine winter daylight, clear glacial-blue mist!
            let dir = Vec3::new(-0.48 + warm * 0.4, 0.76, 0.44 + cool * 0.4).normalize();
            let sun_srgb = clamp_rgb(0.94 + warm * 0.2, 0.98, 1.0);
            let mist_srgb = clamp_rgb(0.54 + warm * 0.08, 0.68 + cool * 0.08, 0.82);
            BiomeVisualProfile {
                sun_dir: dir.to_array(),
                sun_strength: 0.78,
                sun_color_linear: srgb_to_linear_rgb(sun_srgb),
                mist_color_linear: srgb_to_linear_rgb(mist_srgb),
                ambient_base_srgb: Vec3::new(
                    (0.38 + warm * 0.2).clamp(0.28, 0.54),
                    (0.45 + cool * 0.2).clamp(0.34, 0.60),
                    0.54,
                ),
                ambient_blend: 0.86,
                is_outdoor: true,
            }
        }
        BiomeKind::MidnightCrypt => {
            let dir = Vec3::new(-0.30, 0.88, 0.36).normalize();
            let sun_srgb = clamp_rgb(0.48, 0.52, 0.88);
            BiomeVisualProfile {
                sun_dir: dir.to_array(),
                sun_strength: 0.14,
                sun_color_linear: srgb_to_linear_rgb(sun_srgb),
                mist_color_linear: [0.0032, 0.0022, 0.0082],
                ambient_base_srgb: Vec3::new(0.19, 0.16, 0.32),
                ambient_blend: 0.0,
                is_outdoor: false,
            }
        }
        BiomeKind::ObsidianCitadel => {
            let dir = Vec3::new(0.35 + warm * 0.4, 0.82, -0.45).normalize();
            let sun_srgb = clamp_rgb(1.0, 0.46 + warm * 0.5, 0.34);
            let mist_srgb = clamp_rgb(0.15 + warm * 0.08, 0.048, 0.078 + cool * 0.06);
            BiomeVisualProfile {
                sun_dir: dir.to_array(),
                sun_strength: 0.24,
                sun_color_linear: srgb_to_linear_rgb(sun_srgb),
                mist_color_linear: srgb_to_linear_rgb(mist_srgb),
                ambient_base_srgb: Vec3::new(
                    (0.27 + warm * 0.4).clamp(0.16, 0.42),
                    0.13,
                    (0.22 + cool * 0.3).clamp(0.12, 0.36),
                ),
                ambient_blend: 0.65,
                is_outdoor: false,
            }
        }
    }
}

/// Compact cache key detecting when the per-tile Fog-of-War discovery texture needs re-upload.
pub fn fow_discovery_signature(snap: &WorldSnapshot) -> (u16, u16, u32, u64) {
    let mut mask = 0u64;
    for (i, r) in snap.map.rooms.iter().enumerate() {
        if r.discovered {
            mask ^= 1u64.wrapping_shl((i as u32) & 63);
            mask = mask.rotate_left(3) ^ (r.id as u64).wrapping_mul(0x9E37_79B9);
        }
    }
    (snap.map.width, snap.map.height, snap.map.tiles_rev, mask)
}

/// Build the per-tile `R8Unorm` Fog-of-War discovery mask (`255` = clear, `0` = shrouded in
/// rolling biome mist) purely on CPU so it is headless-testable and uploaded ONLY on change!
///
/// Rules:
/// - Discovered rooms (`r.discovered == true`) + their 1-tile perimeter walls are `255`.
/// - Connecting trails/corridors outside undiscovered rooms that touch a discovered room are
///   revealed up to the threshold of any undiscovered room (never leaking inside `!r.discovered`).
/// - Undiscovered rooms remain strictly `0` in their interior with a soft 1-pass border feather
///   so rolling mist dissolves smoothly as the player crosses a doorway!
pub fn build_fow_mask(snap: &WorldSnapshot, out: &mut Vec<u8>) {
    let w = snap.map.width as usize;
    let h = snap.map.height as usize;
    let total = w.saturating_mul(h);
    out.clear();
    out.resize(total, 0);
    if total == 0 {
        return;
    }
    let all_clear_hub =
        matches!(snap.phase, GamePhase::Hub) && snap.map.rooms.iter().all(|r| r.discovered);
    if snap.map.rooms.is_empty() || all_clear_hub {
        out.fill(255);
        return;
    }

    // Tag every tile inside an explicitly undiscovered room (when present, e.g. headless tests)
    let mut in_undiscovered = vec![false; total];
    for r in &snap.map.rooms {
        if !r.discovered {
            let x0 = (r.x as usize).min(w);
            let y0 = (r.y as usize).min(h);
            let x1 = ((r.x + r.w) as usize).min(w);
            let y1 = ((r.y + r.h) as usize).min(h);
            for ty in y0..y1 {
                for tx in x0..x1 {
                    in_undiscovered[ty * w + tx] = true;
                }
            }
        }
    }

    let mut raw = vec![0u8; total];
    let mut queue: VecDeque<(usize, usize, u8)> = VecDeque::new();

    // 1. Reveal every discovered room + its 1-tile surrounding border walls
    for r in &snap.map.rooms {
        if !r.discovered {
            continue;
        }
        let x0 = (r.x as usize).saturating_sub(1).min(w);
        let y0 = (r.y as usize).saturating_sub(1).min(h);
        let x1 = ((r.x + r.w) as usize + 1).min(w);
        let y1 = ((r.y + r.h) as usize + 1).min(h);
        for ty in y0..y1 {
            for tx in x0..x1 {
                let idx = ty * w + tx;
                if !in_undiscovered[idx] {
                    raw[idx] = 255;
                }
            }
        }
        // Seed corridor BFS from room border walkable/doorway tiles
        let rx0 = (r.x as usize).min(w);
        let ry0 = (r.y as usize).min(h);
        let rx1 = ((r.x + r.w) as usize).min(w);
        let ry1 = ((r.y + r.h) as usize).min(h);
        for ty in ry0..ry1 {
            for tx in rx0..rx1 {
                if tx == rx0 || tx + 1 == rx1 || ty == ry0 || ty + 1 == ry1 {
                    queue.push_back((tx, ty, 0));
                }
            }
        }
    }

    // 2. Flood-fill connecting trails/corridors outside undiscovered rooms (capped at 6 tiles so
    //    even with server-culled undiscovered rooms, corridor fill stops cleanly at the doorway!)
    const MAX_CORRIDOR_DEPTH: u8 = 6;
    let has_tiles = snap.map.tiles.len() == total;
    let mut visited_corridor = vec![false; total];
    while let Some((cx, cy, depth)) = queue.pop_front() {
        if depth >= MAX_CORRIDOR_DEPTH {
            continue;
        }
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let ux = nx as usize;
            let uy = ny as usize;
            let idx = uy * w + ux;
            if visited_corridor[idx] || in_undiscovered[idx] {
                continue;
            }
            let tile = if has_tiles {
                snap.map.tiles[idx]
            } else {
                TileKind::Void
            };
            if matches!(
                tile,
                TileKind::Floor
                    | TileKind::Water
                    | TileKind::DoorOpen
                    | TileKind::PortcullisOpen
                    | TileKind::PortcullisClosed
                    | TileKind::PressurePlate
            ) {
                visited_corridor[idx] = true;
                raw[idx] = 255;
                queue.push_back((ux, uy, depth + 1));
                // Reveal 1-tile corridor wall edges (never piercing into undiscovered rooms!)
                for oy in -1isize..=1 {
                    for ox in -1isize..=1 {
                        let wx = ux as isize + ox;
                        let wy = uy as isize + oy;
                        if wx >= 0 && wy >= 0 && wx < w as isize && wy < h as isize {
                            let widx = wy as usize * w + wx as usize;
                            if !in_undiscovered[widx] {
                                raw[widx] = 255;
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Soft 3x3 feather along the boundary (discovered interior stays crisp 255; undiscovered interior stays 0!)
    for ty in 0..h {
        for tx in 0..w {
            let idx = ty * w + tx;
            if raw[idx] == 255 {
                out[idx] = 255;
                continue;
            }
            if in_undiscovered[idx] {
                // Keep deep interior of undiscovered rooms strictly 0 (zero peeking!)
                let mut adj_vis = 0u32;
                for oy in -1isize..=1 {
                    for ox in -1isize..=1 {
                        let nx = (tx as isize + ox).clamp(0, w as isize - 1) as usize;
                        let ny = (ty as isize + oy).clamp(0, h as isize - 1) as usize;
                        if raw[ny * w + nx] == 255 {
                            adj_vis += 1;
                        }
                    }
                }
                // Only a faint mist feather right on the 1-tile threshold wall
                out[idx] = ((adj_vis * 18).min(72)) as u8;
            } else {
                let mut sum = 0u32;
                for oy in -1isize..=1 {
                    for ox in -1isize..=1 {
                        let nx = (tx as isize + ox).clamp(0, w as isize - 1) as usize;
                        let ny = (ty as isize + oy).clamp(0, h as isize - 1) as usize;
                        sum += raw[ny * w + nx] as u32;
                    }
                }
                out[idx] = (sum / 9) as u8;
            }
        }
    }
}

/// Persistent CPU staging & ambient smoothing state for 3D scene lighting (zero wgpu dependency).
pub struct LightingState {
    pub current_ambient: Vec3,
    pub profile_initialized: bool,
    pub cur_sun_dir: Vec3,
    pub cur_sun_strength: f32,
    pub cur_sun_color: Vec3,
    pub cur_mist_color: Vec3,
    pub cur_outdoor_mix: f32,
    pub light_candidates: Vec<(f32, GpuLight3D)>,
    pub occ_candidates: Vec<(f32, [f32; 4])>,
    pub cached_wall_occluders: Vec<[f32; 4]>,
}

impl Default for LightingState {
    fn default() -> Self {
        Self::new()
    }
}

impl LightingState {
    pub fn new() -> Self {
        Self {
            current_ambient: Vec3::new(0.20, 0.17, 0.33),
            profile_initialized: false,
            cur_sun_dir: Vec3::new(-0.42, 0.80, 0.44).normalize(),
            cur_sun_strength: 0.78,
            cur_sun_color: Vec3::ONE,
            cur_mist_color: Vec3::new(0.15, 0.34, 0.56),
            cur_outdoor_mix: 1.0,
            light_candidates: Vec::with_capacity(48),
            occ_candidates: Vec::with_capacity(96),
            cached_wall_occluders: Vec::with_capacity(128),
        }
    }

    /// Extract merged 2D XZ wall shadow occluders in world-tile units whenever `tiles_rev` changes.
    pub fn rebuild_wall_occluders(&mut self, snap: &WorldSnapshot) {
        self.cached_wall_occluders.clear();
        let map_w = snap.map.width as i32;
        let map_h = snap.map.height as i32;
        if map_w <= 0 || map_h <= 0 || snap.map.tiles.len() != (map_w * map_h) as usize {
            return;
        }

        let blocks = |x: i32, y: i32| -> bool {
            if x < 0 || y < 0 || x >= map_w || y >= map_h {
                return false;
            }
            snap.map.tiles[(y * map_w + x) as usize].blocks_light()
        };

        // Horizontal (south & north) wall faces: tight 0.06 inset + 0.04 corner overlap seals corner pinholes!
        for ty in 0..map_h {
            for (dy_check, z_off) in [(1i32, 0.94f32), (-1i32, 0.06f32)] {
                let mut run_start: Option<i32> = None;
                for tx in 0..=map_w {
                    let is_edge = tx < map_w && blocks(tx, ty) && !blocks(tx, ty + dy_check);
                    match (run_start, is_edge) {
                        (None, true) => run_start = Some(tx),
                        (Some(sx), false) => {
                            let ax = sx as f32 - 0.04;
                            let bx = tx as f32 + 0.04;
                            let ez = ty as f32 + z_off;
                            if bx > ax {
                                self.cached_wall_occluders.push([ax, ez, bx, ez]);
                            }
                            run_start = None;
                        }
                        _ => {}
                    }
                }
            }
        }

        // Vertical (east & west) wall faces: tight 0.06 inset + 0.04 corner overlap
        for tx in 0..map_w {
            for (dx_check, x_off) in [(1i32, 0.94f32), (-1i32, 0.06f32)] {
                let mut run_start: Option<i32> = None;
                for ty in 0..=map_h {
                    let is_edge = ty < map_h && blocks(tx, ty) && !blocks(tx + dx_check, ty);
                    match (run_start, is_edge) {
                        (None, true) => run_start = Some(ty),
                        (Some(sy), false) => {
                            let ex = tx as f32 + x_off;
                            let az = sy as f32 - 0.04;
                            let bz = ty as f32 + 0.04;
                            if bz > az {
                                self.cached_wall_occluders.push([ex, az, ex, bz]);
                            }
                            run_start = None;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    /// Collect up to 12 dynamic 3D point lights (linear RGB + smooth cap fade-in, max 4 shadow-casting)
    /// & 24 XZ occluders for both main HDR and planar-reflection `Scene3DUniform`s, smoothly blending
    /// per-chamber atmospheric mood.
    #[allow(clippy::too_many_arguments)]
    pub fn build_scene_uniforms(
        &mut self,
        snap: &WorldSnapshot,
        fow_mask: &[u8],
        cam_pos: Vec3,
        cam_fwd: Vec3,
        focus_xz: Vec2,
        main_vp: Mat4,
        refl_vp: Mat4,
        impact_flash: f32,
        hdr_scale: f32,
        inv_hdr_scale: f32,
        t: f32,
        dt: f32,
    ) -> (Scene3DUniform, Scene3DUniform) {
        self.light_candidates.clear();
        let light_candidates = &mut self.light_candidates;
        let map_w_u16 = snap.map.width;
        let map_h_u16 = snap.map.height;

        let mut push_light = |x: f32,
                              y: f32,
                              z: f32,
                              radius: f32,
                              intensity: f32,
                              color_srgb: [f32; 3],
                              casts_shadows: bool,
                              priority_bias: f32| {
            let d = Vec2::new(x, z).distance(focus_xz);
            let max_d = radius + 16.0;
            if d >= max_d {
                return;
            }
            // Smooth continuous distance fade near culling boundary (prevents pop-in on camera pan)
            let edge_t = ((max_d - d) / 3.5).clamp(0.0, 1.0);
            let dist_fade = edge_t * edge_t * (3.0 - 2.0 * edge_t);
            // Convert sRGB jewel light color to linear radiance (calibrated for Khronos PBR Neutral)
            let lin = srgb_to_linear_rgb(color_srgb);
            let lin_gain = intensity * 1.65 * dist_fade;
            light_candidates.push((
                d + priority_bias,
                GpuLight3D {
                    pos_radius: [x, y, z, radius],
                    color_kind: [
                        lin[0] * lin_gain,
                        lin[1] * lin_gain,
                        lin[2] * lin_gain,
                        if casts_shadows { 1.0 } else { 0.0 },
                    ],
                },
            ));
        };

        for p in &snap.players {
            if !p.alive {
                continue;
            }
            let (col, rad, inten) =
                if let Some((mcol, boost)) = wizard_magic_glow(&p.queue, p.channeling) {
                    let hum = 1.0 + 0.05 * (t * 9.0 + p.id as f32).sin();
                    (mcol, (7.6 + boost * 0.85) * hum, (1.35 + boost * 0.24) * hum)
                } else {
                    ([0.96, 0.84, 0.66], 6.8, 1.10)
                };
            push_light(p.x, 1.18, p.y, rad, inten, col, true, -20.0);
            // Brief emerald restorative light burst when Mend / CastHeal fires
            if p.heal_max_cd > 0.1 && p.heal_cd > 0.0 {
                let since_heal = p.heal_max_cd - p.heal_cd;
                if (0.0..0.65).contains(&since_heal) {
                    let frac = 1.0 - (since_heal / 0.65);
                    push_light(
                        p.x,
                        0.95,
                        p.y,
                        5.6,
                        1.30 * frac,
                        [0.24, 1.0, 0.58],
                        false,
                        -12.0,
                    );
                }
            }
        }

        for prop in &snap.props {
            if !fow_visible(fow_mask, map_w_u16, map_h_u16, prop.x.floor() as i32, prop.y.floor() as i32) {
                continue;
            }
            match prop.kind {
                PropKind::Brazier => {
                    let flick = torch_flicker(t, prop.id);
                    let r_mod = 1.0 + 0.11 * flick;
                    let i_mod = 1.0 + 0.15 * flick;
                    push_light(
                        prop.x,
                        1.18,
                        prop.y,
                        8.9 * r_mod,
                        1.58 * i_mod,
                        [1.0, 0.62, 0.22],
                        true,
                        -12.0,
                    );
                }
                PropKind::Campfire => {
                    // Only lit Campfires (`heat > 0.1`) emit warm firelight; doused hearths dim to coals!
                    if prop.heat > 0.1 {
                        let flick = torch_flicker(t, prop.id);
                        let r_mod = 1.0 + 0.11 * flick;
                        let i_mod = 1.0 + 0.15 * flick;
                        push_light(
                            prop.x,
                            0.78,
                            prop.y,
                            8.8 * r_mod,
                            1.60 * i_mod,
                            [1.0, 0.65, 0.25],
                            true,
                            -12.0,
                        );
                    }
                }
                PropKind::LanternPost => {
                    let flick = torch_flicker(t, prop.id);
                    push_light(
                        prop.x,
                        1.16,
                        prop.y,
                        8.2 * (1.0 + 0.06 * flick),
                        1.48 * (1.0 + 0.08 * flick),
                        [1.0, 0.74, 0.34],
                        true,
                        -10.0,
                    );
                }
                PropKind::ConduitGrate => {}
                PropKind::MoltenBell => {
                    let pulse = 1.0 + 0.15 * (t * 11.0).sin();
                    push_light(
                        prop.x,
                        1.15,
                        prop.y,
                        9.6 * pulse,
                        1.72,
                        [1.0, 0.48, 0.14],
                        true,
                        -15.0,
                    );
                }
                PropKind::GlassPrism => {
                    let boost = 0.86 + prop.charge.clamp(0.0, 1.5) * 0.78;
                    push_light(
                        prop.x,
                        0.88,
                        prop.y,
                        5.6 + prop.charge * 2.6,
                        boost,
                        [0.42, 0.94, 1.0],
                        false,
                        -4.0,
                    );
                }
                PropKind::ShieldDome => {
                    if prop.charge > 0.5 {
                        push_light(prop.x, 1.05, prop.y, 7.6, 1.42, [0.42, 0.94, 1.0], false, -8.0);
                    } else {
                        push_light(prop.x, 0.95, prop.y, 6.5, 1.15, [0.76, 0.40, 1.0], false, -5.0);
                    }
                }
                PropKind::ShieldMonolith => {
                    push_light(prop.x, 0.95, prop.y, 4.4, 0.72, [0.76, 0.44, 1.0], false, -2.0);
                }
                PropKind::MagmaMine => {
                    let pulse = 0.9 + 0.15 * (t * 10.0 + prop.id as f32).sin();
                    push_light(
                        prop.x,
                        0.65,
                        prop.y,
                        5.8 * pulse,
                        1.38,
                        [1.0, 0.42, 0.12],
                        false,
                        -7.0,
                    );
                }
                PropKind::TeslaTurret => {
                    let pulse = 0.92 + 0.12 * (t * 14.0 + prop.id as f32).sin();
                    push_light(
                        prop.x,
                        1.05,
                        prop.y,
                        7.4 * pulse,
                        1.42,
                        [0.44, 0.94, 1.0],
                        false,
                        -8.0,
                    );
                }
                PropKind::RelicPickup => {
                    push_light(prop.x, 0.85, prop.y, 5.8, 1.24, [1.0, 0.84, 0.34], false, -6.0);
                }
                PropKind::StoneBoulder
                | PropKind::OilCask
                | PropKind::BonePile
                | PropKind::IceWall => {}
                PropKind::CursedAltarProp => {
                    push_light(
                        prop.x,
                        1.15,
                        prop.y,
                        4.8,
                        1.55 + 0.22 * (t * 4.5 + prop.id as f32).sin(),
                        [1.0, 0.24, 0.36],
                        false,
                        4.0,
                    );
                }
            }
        }

        for proj in &snap.projectiles {
            match proj.kind {
                ProjectileKind::MeteorShadow => {
                    let meteor_y = (proj.ttl / 0.85).clamp(0.0, 1.25) * 11.5;
                    push_light(
                        proj.x,
                        (meteor_y + 0.8).min(5.0),
                        proj.y,
                        9.5,
                        1.75,
                        [1.0, 0.48, 0.14],
                        true,
                        -16.0,
                    );
                }
                ProjectileKind::Fireball => {
                    push_light(proj.x, 0.75, proj.y, 6.4, 1.35, [1.0, 0.50, 0.16], true, -8.0);
                }
                ProjectileKind::StormShard => {
                    push_light(proj.x, 0.75, proj.y, 5.0, 1.10, [1.0, 0.94, 0.38], false, -6.0);
                }
                ProjectileKind::Icicle => {
                    push_light(proj.x, 0.75, proj.y, 4.0, 0.78, [0.42, 0.90, 1.0], false, 0.0);
                }
                ProjectileKind::LichOrb => {
                    push_light(proj.x, 0.80, proj.y, 5.4, 1.10, [0.44, 0.96, 0.62], false, -7.0);
                }
                _ => {}
            }
        }

        for beam in &snap.beams {
            let mx = (beam.x1 + beam.x2) * 0.5;
            let mz = (beam.y1 + beam.y2) * 0.5;
            let (col, rad) = match beam.kind {
                ChannelKind::ShockBeam => ([1.0, 0.94, 0.42], 7.4),
                ChannelKind::CryoBeam => ([0.44, 0.92, 1.0], 6.6),
                ChannelKind::Flamethrower => ([1.0, 0.54, 0.18], 7.8),
            };
            push_light(mx, 0.85, mz, rad, 1.25, col, false, -10.0);
        }

        for sing in &snap.singularities {
            push_light(sing.x, 0.75, sing.y, 6.6, 1.15, [0.72, 0.34, 1.0], false, -9.0);
        }

        // Arcane summoning portal lights for incoming encounter-on-entry spawn telegraphs!
        for tg in &snap.spawn_telegraphs {
            let prog = tg.progress.clamp(0.0, 1.0);
            let (col, rad, inten, bias) = if tg.is_boss {
                ([1.0, 0.36, 0.22], 7.5 + prog * 3.0, 0.85 + prog * 1.35, -15.0)
            } else {
                ([0.88, 0.32, 1.0], 5.2 + prog * 2.4, 0.55 + prog * 1.05, -9.0)
            };
            push_light(tg.x, 0.95 + prog * 0.5, tg.y, rad, inten, col, false, bias);
        }

        for e in &snap.enemies {
            if e.hp <= 0.0 {
                continue;
            }
            if !fow_visible(fow_mask, map_w_u16, map_h_u16, e.x.floor() as i32, e.y.floor() as i32) {
                continue;
            }
            if e.kind == EnemyKind::ReliquaryLich {
                push_light(e.x, 1.25, e.y, 8.6, 1.22, [0.58, 0.92, 0.76], true, -14.0);
            } else if e.kind == EnemyKind::FriendlySkull {
                push_light(e.x, 0.85, e.y, 4.2, 0.88, [1.0, 0.62, 0.24], false, -1.0);
            }
        }

        // Tile-overlay dynamic lights (Fire & Electrified puddles), STRICTLY gated on `fow_mask > 0`!
        let mw = map_w_u16 as i32;
        let mh = map_h_u16 as i32;
        if mw > 0 && mh > 0 && snap.map.overlays.len() == (mw * mh) as usize {
            let min_tx = ((focus_xz.x - 14.0).floor() as i32).max(0);
            let max_tx = ((focus_xz.x + 14.0).ceil() as i32).min(mw - 1);
            let min_ty = ((focus_xz.y - 14.0).floor() as i32).max(0);
            let max_ty = ((focus_xz.y + 14.0).ceil() as i32).min(mh - 1);
            let mut overlay_lights = 0usize;
            for ty in min_ty..=max_ty {
                for tx in min_tx..=max_tx {
                    if overlay_lights >= 4 {
                        break;
                    }
                    if !fow_visible(fow_mask, map_w_u16, map_h_u16, tx, ty) {
                        continue;
                    }
                    let ov = snap.map.overlays[(ty * mw + tx) as usize];
                    match ov {
                        TileOverlayKind::Fire if ((tx + ty) & 1) == 0 => {
                            let flk = 0.90 + 0.14 * torch_flicker(t, (ty * mw + tx) as u32);
                            push_light(
                                tx as f32 + 0.5,
                                0.55,
                                ty as f32 + 0.5,
                                4.6 * flk,
                                0.92 * flk,
                                [1.0, 0.48, 0.14],
                                false,
                                1.5,
                            );
                            overlay_lights += 1;
                        }
                        TileOverlayKind::Electrified if ((tx + ty) & 1) == 0 => {
                            push_light(
                                tx as f32 + 0.5,
                                0.35,
                                ty as f32 + 0.5,
                                4.2,
                                0.82,
                                [0.44, 0.94, 1.0],
                                false,
                                2.0,
                            );
                            overlay_lights += 1;
                        }
                        _ => {}
                    }
                }
            }
        }

        self.light_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut lights = [GpuLight3D {
            pos_radius: [0.0; 4],
            color_kind: [0.0; 4],
        }; MAX_LIGHTS];
        let light_count = self.light_candidates.len().min(MAX_LIGHTS);
        // Smooth fade-in/out near BOTH the 12-light cap and the 4-shadow-caster cap (ZERO shadow popping!)
        let cutoff_score = self.light_candidates.get(MAX_LIGHTS).map(|c| c.0);
        let shadow_cutoff = self
            .light_candidates
            .iter()
            .filter(|(_, l)| l.color_kind[3] > 0.5)
            .nth(MAX_SHADOW_LIGHTS)
            .map(|c| c.0);
        let mut shadow_casters = 0usize;
        for (i, &(score, mut l)) in self.light_candidates.iter().take(light_count).enumerate() {
            let cap_fade = compute_light_cap_fade(score, cutoff_score);
            l.color_kind[0] *= cap_fade;
            l.color_kind[1] *= cap_fade;
            l.color_kind[2] *= cap_fade;
            if l.color_kind[3] > 0.5 {
                if shadow_casters < MAX_SHADOW_LIGHTS {
                    shadow_casters += 1;
                    l.color_kind[3] = compute_light_cap_fade(score, shadow_cutoff);
                } else {
                    l.color_kind[3] = 0.0;
                }
            }
            lights[i] = l;
        }

        // Gather up to 24 nearest XZ shadow occluders:
        // Cap dynamic prop occluders (`MAX_PROP_OCCLUDERS = 8` segments) so ShieldMonolith/IceWall
        // spam NEVER evicts room walls, and rank walls by true point-to-segment distance!
        const MAX_PROP_OCCLUDERS: usize = 8;
        self.occ_candidates.clear();
        let occ_rad = 15.0_f32;
        for prop in &snap.props {
            if !matches!(
                prop.kind,
                PropKind::StoneBoulder
                    | PropKind::GlassPrism
                    | PropKind::ShieldMonolith
                    | PropKind::IceWall
            ) {
                continue;
            }
            let d = Vec2::new(prop.x, prop.y).distance(focus_xz);
            if d > occ_rad {
                continue;
            }
            let half = (prop.radius * 0.80).clamp(0.28, 0.45);
            self.occ_candidates
                .push((d, [prop.x - half, prop.y, prop.x + half, prop.y]));
            self.occ_candidates
                .push((d + 0.01, [prop.x, prop.y - half, prop.x, prop.y + half]));
        }
        self.occ_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.occ_candidates.truncate(MAX_PROP_OCCLUDERS);

        let prop_occ_count = self.occ_candidates.len();
        for &seg in &self.cached_wall_occluders {
            let d = point_to_seg_dist(focus_xz, seg);
            if d > occ_rad + 6.0 {
                continue;
            }
            self.occ_candidates.push((d, seg));
        }
        self.occ_candidates[prop_occ_count..].sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut occluders = [[0.0f32; 4]; MAX_OCCLUDERS];
        let occ_count = self.occ_candidates.len().min(MAX_OCCLUDERS);
        for (i, &(_, seg)) in self.occ_candidates.iter().take(occ_count).enumerate() {
            occluders[i] = seg;
        }

        // Smooth per-room biome + chamber atmospheric cross-fade (silky transitions between biome rooms!)
        let active_biome = active_room_biome(snap);
        let profile = biome_visual_profile(active_biome, snap.map.biome_seed);
        let room_mood = room_ambient_mood(snap);
        let target_ambient = room_mood.lerp(profile.ambient_base_srgb, profile.ambient_blend);
        let target_sun_dir = Vec3::from_array(profile.sun_dir).normalize_or_zero();
        let target_sun_color = Vec3::from_array(profile.sun_color_linear);
        let target_mist_color = Vec3::from_array(profile.mist_color_linear);
        let target_outdoor_mix = if profile.is_outdoor { 1.0 } else { 0.0 };

        if !self.profile_initialized {
            self.profile_initialized = true;
            self.current_ambient = target_ambient;
            self.cur_sun_dir = target_sun_dir;
            self.cur_sun_strength = profile.sun_strength;
            self.cur_sun_color = target_sun_color;
            self.cur_mist_color = target_mist_color;
            self.cur_outdoor_mix = target_outdoor_mix;
        } else {
            let amb_alpha = 1.0 - (-3.0 * dt).exp();
            let env_alpha = 1.0 - (-2.8 * dt).exp();
            self.current_ambient = self.current_ambient.lerp(target_ambient, amb_alpha);
            self.cur_sun_dir = self
                .cur_sun_dir
                .lerp(target_sun_dir, env_alpha)
                .normalize_or_zero();
            self.cur_sun_strength += (profile.sun_strength - self.cur_sun_strength) * env_alpha;
            self.cur_sun_color = self.cur_sun_color.lerp(target_sun_color, env_alpha);
            self.cur_mist_color = self.cur_mist_color.lerp(target_mist_color, env_alpha);
            self.cur_outdoor_mix += (target_outdoor_mix - self.cur_outdoor_mix) * env_alpha;
        }

        let amb_lin = srgb_to_linear_rgb([
            self.current_ambient.x,
            self.current_ambient.y,
            self.current_ambient.z,
        ]);
        let outdoor_amb = [
            amb_lin[0] * 0.95 + 0.085,
            amb_lin[1] * 0.95 + 0.095,
            amb_lin[2] * 0.95 + 0.115,
        ];
        let indoor_amb = [
            amb_lin[0] * 3.8 + 0.045,
            amb_lin[1] * 3.8 + 0.040,
            amb_lin[2] * 3.8 + 0.065,
        ];
        let om = self.cur_outdoor_mix.clamp(0.0, 1.0);
        let ambient_hdr = [
            indoor_amb[0] + (outdoor_amb[0] - indoor_amb[0]) * om,
            indoor_amb[1] + (outdoor_amb[1] - indoor_amb[1]) * om,
            indoor_amb[2] + (outdoor_amb[2] - indoor_amb[2]) * om,
            hdr_scale,
        ];

        let map_w = (snap.map.width.max(1)) as f32;
        let map_h = (snap.map.height.max(1)) as f32;
        let all_clear_hub =
            matches!(snap.phase, GamePhase::Hub) && snap.map.rooms.iter().all(|r| r.discovered);
        let has_undiscovered = !all_clear_hub && !snap.map.rooms.is_empty();

        let main_uni = Scene3DUniform {
            view_proj: main_vp.to_cols_array_2d(),
            camera_pos_time: [cam_pos.x, cam_pos.y, cam_pos.z, t],
            ambient_hdr,
            cam_fwd_inv_hdr: [cam_fwd.x, cam_fwd.y, cam_fwd.z, inv_hdr_scale],
            counts_flags: [light_count as f32, occ_count as f32, impact_flash, 0.0],
            sun_dir_strength: [
                self.cur_sun_dir.x,
                self.cur_sun_dir.y,
                self.cur_sun_dir.z,
                self.cur_sun_strength,
            ],
            sun_color_mist: [
                self.cur_sun_color.x,
                self.cur_sun_color.y,
                self.cur_sun_color.z,
                om,
            ],
            mist_color_params: [
                self.cur_mist_color.x,
                self.cur_mist_color.y,
                self.cur_mist_color.z,
                if has_undiscovered { 1.0 } else { 0.0 },
            ],
            map_inv_size: [1.0 / map_w, 1.0 / map_h, map_w, map_h],
            lights,
            occluders,
        };

        let mut refl_uni = main_uni;
        refl_uni.view_proj = refl_vp.to_cols_array_2d();
        refl_uni.counts_flags[3] = 1.0; // clip geometry below water surface & output coverage in `.a`

        (main_uni, refl_uni)
    }
}

/// True Euclidean distance from point `p` to 2D XZ segment `(ax, az) -> (bx, bz)`.
#[inline]
pub fn point_to_seg_dist(p: Vec2, seg: [f32; 4]) -> f32 {
    let a = Vec2::new(seg[0], seg[1]);
    let b = Vec2::new(seg[2], seg[3]);
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-6 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Piecewise-accurate sRGB -> linear decode for CPU-side light & ambient colors.
#[inline]
pub fn srgb_to_linear_ch(c: f32) -> f32 {
    let clamped = c.max(0.0);
    if clamped <= 0.04045 {
        clamped / 12.92
    } else {
        ((clamped + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn srgb_to_linear_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear_ch(rgb[0]),
        srgb_to_linear_ch(rgb[1]),
        srgb_to_linear_ch(rgb[2]),
    ]
}

/// Continuous smoothstep weight fading lights smoothly toward `0.0` as their priority score
/// approaches the first excluded light (`cutoff_score`), eliminating 12-light cap popping.
#[inline]
pub fn compute_light_cap_fade(score: f32, cutoff_score: Option<f32>) -> f32 {
    if score < -18.0 {
        return 1.0; // Wizard's own personal/spell light never dims
    }
    match cutoff_score {
        Some(cut) => {
            let t = ((cut - score) / 2.4).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        None => 1.0,
    }
}

/// Zero-allocation ASCII case-insensitive substring match for per-frame room mood lookup.
#[inline]
fn contains_ascii_ci(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return n.is_empty();
    }
    h.windows(n.len())
        .any(|w| w.iter().zip(n.iter()).all(|(a, b)| a.to_ascii_lowercase() == *b))
}

/// Per-chamber atmospheric Midnight Crypt ambient color mood for procedural rooms & puzzles.
pub fn room_mood_for(kind: RoomKind, label: &str, id: u8) -> Vec3 {
    let has = |needle: &str| contains_ascii_ci(label, needle);
    match kind {
        RoomKind::BossSanctum => Vec3::new(0.24, 0.12, 0.22), // Crimson-obsidian cathedral
        RoomKind::SecretRoom => Vec3::new(0.16, 0.25, 0.21),  // Eerie emerald-gold secret vault
        RoomKind::RelicSide => Vec3::new(0.25, 0.20, 0.31),   // Warm mystical gold-purple reliquary
        RoomKind::Puzzle => {
            if has("volt")
                || has("sluice")
                || has("conduit")
                || has("shock")
                || has("tesla")
            {
                Vec3::new(0.12, 0.26, 0.35) // Volt Sluice: crisp arcane electric-teal
            } else if has("frost")
                || has("ice")
                || has("glacial")
                || has("boulder")
            {
                Vec3::new(0.15, 0.24, 0.38) // Frostweight Gate: glacial blue
            } else {
                Vec3::new(0.19, 0.17, 0.39) // Prism Cloister: sapphire-violet
            }
        }
        RoomKind::Combat => {
            if has("boss") || has("sanctum") {
                Vec3::new(0.24, 0.12, 0.22)
            } else if has("secret") {
                Vec3::new(0.16, 0.25, 0.21)
            } else if has("relic") || has("altar") {
                Vec3::new(0.25, 0.20, 0.31)
            } else if has("volt") || has("sluice") {
                Vec3::new(0.12, 0.26, 0.35)
            } else if has("frost") || has("ice") || has("rink") {
                Vec3::new(0.15, 0.24, 0.37) // Frost Rink / glacial combat chamber
            } else if has("cistern")
                || has("flood")
                || has("basin")
                || has("bridge")
                || has("aqueduct")
            {
                Vec3::new(0.14, 0.22, 0.33) // Flooded Cistern: cool deep teal-slate
            } else if has("oil")
                || has("brazier")
                || has("pyre")
                || has("ember")
                || has("forge")
            {
                Vec3::new(0.24, 0.16, 0.24) // Brazier / Oil hall: warm ember-plum
            } else if has("chasm") || has("pit") || has("abyss") {
                Vec3::new(0.15, 0.16, 0.31) // Chasm pit-ring: deep abyssal indigo
            } else {
                match id % 3 {
                    1 => Vec3::new(0.14, 0.22, 0.33), // Cool teal-slate catacomb
                    2 => Vec3::new(0.18, 0.16, 0.31), // Deep indigo nave
                    _ => Vec3::new(0.16, 0.19, 0.28), // Moody violet-emerald charnel nave
                }
            }
        }
        RoomKind::Hub => {
            if has("boss") {
                Vec3::new(0.24, 0.12, 0.22)
            } else if has("relic") || has("altar") {
                Vec3::new(0.25, 0.20, 0.31)
            } else if has("secret") {
                Vec3::new(0.16, 0.25, 0.21)
            } else {
                Vec3::new(0.20, 0.17, 0.33) // Hub / Start Vestibule: warm torchlit crypt violet
            }
        }
    }
}

/// Per-chamber atmospheric Midnight Crypt ambient color mood for the active room.
#[inline]
pub fn room_ambient_mood(snap: &WorldSnapshot) -> Vec3 {
    let active = snap
        .map
        .rooms
        .iter()
        .find(|r| r.id == snap.map.active_room_id);
    match active {
        Some(r) => room_mood_for(r.kind, &r.label, r.id),
        None => Vec3::new(0.18, 0.16, 0.32),
    }
}

#[inline]
pub fn torch_flicker(t: f32, id: u32) -> f32 {
    let seed = id as f32 * 2.37;
    0.55 * (t * 11.3 + seed).sin()
        + 0.30 * (t * 23.7 + seed * 1.9).cos()
        + 0.15 * (t * 39.1 + seed * 0.7).sin()
}

/// Blend all queued wizard elements (or active channel) into a vivid dynamic 3D magic light color
/// + intensity boost `(0.4..1.5)` so loading Fire / Ice / Shock / Shield lights up the dungeon live!
#[inline]
pub fn wizard_magic_glow(queue: &[Element], channeling: Option<ChannelKind>) -> Option<([f32; 3], f32)> {
    if let Some(ch) = channeling {
        let col = match ch {
            ChannelKind::Flamethrower => [1.0, 0.50, 0.16],
            ChannelKind::CryoBeam => [0.34, 0.92, 1.0],
            ChannelKind::ShockBeam => [1.0, 0.95, 0.36],
        };
        return Some((col, 1.45));
    }
    if queue.is_empty() {
        return None;
    }
    let mut r = 0.0_f32;
    let mut g = 0.0_f32;
    let mut b = 0.0_f32;
    let n = queue.len().min(3);
    for &el in queue.iter().take(n) {
        let c = match el {
            Element::Fire => [1.0, 0.46, 0.14],
            Element::Ice => [0.32, 0.92, 1.0],
            Element::Shock => [1.0, 0.95, 0.34],
            Element::Shield => [0.78, 0.38, 1.0],
        };
        r += c[0];
        g += c[1];
        b += c[2];
    }
    let inv = 1.0 / n as f32;
    r *= inv;
    g *= inv;
    b *= inv;
    let max_c = r.max(g).max(b).max(0.01);
    let lift = (1.0 / max_c).min(1.25);
    Some((
        [(r * lift).min(1.0), (g * lift).min(1.0), (b * lift).min(1.0)],
        0.35 + n as f32 * 0.34,
    ))
}
