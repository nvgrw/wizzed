//! Dynamic 3D point light gathering, smooth 12-light cap fade-in, 2D XZ shadow occluder
//! extraction, sRGB→linear color conversion, and per-chamber Midnight Crypt ambient moods.

use crate::pipelines::{GpuLight3D, Scene3DUniform};
use crate::shaders::{MAX_LIGHTS, MAX_OCCLUDERS, MAX_SHADOW_LIGHTS};
use gaem_proto::{
    ChannelKind, Element, EnemyKind, ProjectileKind, PropKind, RoomKind, WorldSnapshot,
};
use glam::{Mat4, Vec2, Vec3};

/// Persistent CPU staging & ambient smoothing state for 3D scene lighting (zero wgpu dependency).
pub struct LightingState {
    pub current_ambient: Vec3,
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

        // Horizontal (south & north) wall faces, inset slightly inside wall block so front brick faces stay lit
        for ty in 0..map_h {
            for (dy_check, z_off) in [(1i32, 0.88f32), (-1i32, 0.12f32)] {
                let mut run_start: Option<i32> = None;
                for tx in 0..=map_w {
                    let is_edge = tx < map_w && blocks(tx, ty) && !blocks(tx, ty + dy_check);
                    match (run_start, is_edge) {
                        (None, true) => run_start = Some(tx),
                        (Some(sx), false) => {
                            let ax = sx as f32 + 0.08;
                            let bx = tx as f32 - 0.08;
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

        // Vertical (east & west) wall faces
        for tx in 0..map_w {
            for (dx_check, x_off) in [(1i32, 0.88f32), (-1i32, 0.12f32)] {
                let mut run_start: Option<i32> = None;
                for ty in 0..=map_h {
                    let is_edge = ty < map_h && blocks(tx, ty) && !blocks(tx + dx_check, ty);
                    match (run_start, is_edge) {
                        (None, true) => run_start = Some(ty),
                        (Some(sy), false) => {
                            let ex = tx as f32 + x_off;
                            let az = sy as f32 + 0.08;
                            let bz = ty as f32 - 0.08;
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
            match prop.kind {
                PropKind::Torch => {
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
                | PropKind::IceWall
                | PropKind::CursedAltarProp => {}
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

        for e in &snap.enemies {
            if e.hp <= 0.0 {
                continue;
            }
            if e.kind == EnemyKind::ReliquaryLich {
                push_light(e.x, 1.25, e.y, 8.6, 1.22, [0.58, 0.92, 0.76], true, -14.0);
            } else if e.kind == EnemyKind::FriendlySkull {
                push_light(e.x, 0.85, e.y, 4.2, 0.88, [1.0, 0.62, 0.24], false, -1.0);
            }
        }

        self.light_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut lights = [GpuLight3D {
            pos_radius: [0.0; 4],
            color_kind: [0.0; 4],
        }; MAX_LIGHTS];
        let light_count = self.light_candidates.len().min(MAX_LIGHTS);
        // Smooth fade-in/out near the 12-light cutoff so torches & spells NEVER abruptly pop!
        let cutoff_score = self.light_candidates.get(MAX_LIGHTS).map(|c| c.0);
        let mut shadow_casters = 0usize;
        for (i, &(score, mut l)) in self.light_candidates.iter().take(light_count).enumerate() {
            let cap_fade = compute_light_cap_fade(score, cutoff_score);
            l.color_kind[0] *= cap_fade;
            l.color_kind[1] *= cap_fade;
            l.color_kind[2] *= cap_fade;
            if l.color_kind[3] > 0.5 {
                if shadow_casters < MAX_SHADOW_LIGHTS {
                    shadow_casters += 1;
                } else {
                    l.color_kind[3] = 0.0;
                }
            }
            lights[i] = l;
        }

        // Gather up to 24 nearest XZ shadow occluders (dynamic boulders/pillars + cached walls)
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
                .push((d - 12.0, [prop.x - half, prop.y, prop.x + half, prop.y]));
            self.occ_candidates
                .push((d - 11.9, [prop.x, prop.y - half, prop.x, prop.y + half]));
        }

        for &seg in &self.cached_wall_occluders {
            let mid = Vec2::new((seg[0] + seg[2]) * 0.5, (seg[1] + seg[3]) * 0.5);
            let d = mid.distance(focus_xz);
            if d > occ_rad + 6.0 {
                continue;
            }
            self.occ_candidates.push((d, seg));
        }

        self.occ_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut occluders = [[0.0f32; 4]; MAX_OCCLUDERS];
        let occ_count = self.occ_candidates.len().min(MAX_OCCLUDERS);
        for (i, &(_, seg)) in self.occ_candidates.iter().take(occ_count).enumerate() {
            occluders[i] = seg;
        }

        // Smooth per-chamber atmospheric color mood (converted to calibrated linear ambient!)
        let target_ambient = room_ambient_mood(snap);
        let amb_alpha = 1.0 - (-3.0 * dt).exp();
        self.current_ambient = self.current_ambient.lerp(target_ambient, amb_alpha);
        let amb_lin = srgb_to_linear_rgb([
            self.current_ambient.x,
            self.current_ambient.y,
            self.current_ambient.z,
        ]);
        let ambient_hdr = [
            amb_lin[0] * 3.8 + 0.045,
            amb_lin[1] * 3.8 + 0.040,
            amb_lin[2] * 3.8 + 0.065,
            hdr_scale,
        ];

        let main_uni = Scene3DUniform {
            view_proj: main_vp.to_cols_array_2d(),
            camera_pos_time: [cam_pos.x, cam_pos.y, cam_pos.z, t],
            ambient_hdr,
            cam_fwd_inv_hdr: [cam_fwd.x, cam_fwd.y, cam_fwd.z, inv_hdr_scale],
            counts_flags: [light_count as f32, occ_count as f32, impact_flash, 0.0],
            lights,
            occluders,
        };

        let mut refl_uni = main_uni;
        refl_uni.view_proj = refl_vp.to_cols_array_2d();
        refl_uni.counts_flags[3] = 1.0; // clip geometry below water surface & output coverage in `.a`

        (main_uni, refl_uni)
    }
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

/// Per-chamber atmospheric Midnight Crypt ambient color mood for procedural rooms & puzzles.
pub fn room_mood_for(kind: RoomKind, label: &str, id: u8) -> Vec3 {
    let lower = label.to_ascii_lowercase();
    match kind {
        RoomKind::BossSanctum => Vec3::new(0.24, 0.12, 0.22), // Crimson-obsidian cathedral
        RoomKind::SecretRoom => Vec3::new(0.16, 0.25, 0.21),  // Eerie emerald-gold secret vault
        RoomKind::RelicSide => Vec3::new(0.25, 0.20, 0.31),   // Warm mystical gold-purple reliquary
        RoomKind::Puzzle => {
            if lower.contains("volt")
                || lower.contains("sluice")
                || lower.contains("conduit")
                || lower.contains("shock")
                || lower.contains("tesla")
            {
                Vec3::new(0.12, 0.26, 0.35) // Volt Sluice: crisp arcane electric-teal
            } else if lower.contains("frost")
                || lower.contains("ice")
                || lower.contains("glacial")
                || lower.contains("boulder")
            {
                Vec3::new(0.15, 0.24, 0.38) // Frostweight Gate: glacial blue
            } else {
                Vec3::new(0.19, 0.17, 0.39) // Prism Cloister: sapphire-violet
            }
        }
        RoomKind::Combat => {
            if lower.contains("boss") || lower.contains("sanctum") {
                Vec3::new(0.24, 0.12, 0.22)
            } else if lower.contains("secret") {
                Vec3::new(0.16, 0.25, 0.21)
            } else if lower.contains("relic") || lower.contains("altar") {
                Vec3::new(0.25, 0.20, 0.31)
            } else if lower.contains("volt") || lower.contains("sluice") {
                Vec3::new(0.12, 0.26, 0.35)
            } else if lower.contains("frost") || lower.contains("ice") || lower.contains("rink") {
                Vec3::new(0.15, 0.24, 0.37) // Frost Rink / glacial combat chamber
            } else if lower.contains("cistern")
                || lower.contains("flood")
                || lower.contains("basin")
                || lower.contains("bridge")
                || lower.contains("aqueduct")
            {
                Vec3::new(0.14, 0.22, 0.33) // Flooded Cistern: cool deep teal-slate
            } else if lower.contains("oil")
                || lower.contains("brazier")
                || lower.contains("pyre")
                || lower.contains("ember")
                || lower.contains("forge")
            {
                Vec3::new(0.24, 0.16, 0.24) // Brazier / Oil hall: warm ember-plum
            } else if lower.contains("chasm") || lower.contains("pit") || lower.contains("abyss") {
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
            if lower.contains("boss") {
                Vec3::new(0.24, 0.12, 0.22)
            } else if lower.contains("relic") || lower.contains("altar") {
                Vec3::new(0.25, 0.20, 0.31)
            } else if lower.contains("secret") {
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
