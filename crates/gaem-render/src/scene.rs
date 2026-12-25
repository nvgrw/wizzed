//! Pure CPU 3D scene builder (`FrameLists`) — 100% headless-testable without `wgpu`!
//!
//! Converts a `WorldSnapshot` + `ParticleSystem` into sorted GPU-ready instance lists
//! (3D props, articulated 3D wizards/hats/boots/staves, 3D mobs/Lich/legs, planar water tiles,
//! cutout & translucent billboards, raised 3D beams, and additive volumetric glow halos).

use crate::atlas::SpriteId;
use crate::lighting::{biome_at_pos, fow_visible, torch_flicker, wizard_magic_glow};
use crate::mesh::{ground_height, WATER_FLOOR_Y, WATER_Y};
use crate::particles::{ParticleShape, ParticleSystem};
use crate::pipelines::{
    BillboardInstance, CharModel, GlowInstance, PropInstance, Water3DInstance, CHAR_MODEL_COUNT,
};
use crate::shaders::{FLAG_EMISSIVE, FLAG_FLAT_XZ, FLAG_SHADOW, FLAG_UNLIT};
use gaem_proto::{
    BeamSegment, BiomeKind, ChannelKind, EnemyKind, EnemySnapshot, PlayerSnapshot, ProjectileKind,
    PropKind, PropSnapshot, TileKind, TileOverlayKind, WizardHat, WorldSnapshot,
};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

/// Reusable per-frame CPU instance lists & persistent animation state (zero per-frame heap churn!).
pub struct FrameLists {
    pub boulder_insts: Vec<PropInstance>,
    pub cask_insts: Vec<PropInstance>,
    pub brazier_insts: Vec<PropInstance>,
    pub pillar_opaque_insts: Vec<PropInstance>,
    pub pillar_alpha_insts: Vec<PropInstance>,
    pub prism_insts: Vec<PropInstance>,
    pub dome_insts: Vec<PropInstance>,
    pub ice_cube_insts: Vec<PropInstance>,
    pub steam_puff_insts: Vec<PropInstance>,
    pub char_insts: [Vec<PropInstance>; CHAR_MODEL_COUNT],
    pub water_tiles: Vec<Water3DInstance>,
    pub has_visible_water: bool,
    pub bb_cutout: Vec<BillboardInstance>,
    pub bb_blend: Vec<BillboardInstance>,
    pub glow_insts: Vec<GlowInstance>,
    pub tethers: Vec<(Vec3, Vec3)>,

    // Persistent 3D animation state keyed by entity ID
    pub boulder_rot: HashMap<u32, Vec3>,
    pub player_yaw: HashMap<u32, f32>,
    pub player_leg_yaw: HashMap<u32, f32>,
    pub player_heal_fx: HashMap<u32, (f32, f32)>,
    pub enemy_yaw: HashMap<u32, f32>,
}

impl Default for FrameLists {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameLists {
    pub fn new() -> Self {
        let char_caps: [usize; CHAR_MODEL_COUNT] = [
            8, 8, 8, 8, 8, 8, 8, 32, 24, 16, 16, 16, 4, 8, 16, 16, 8, 96, 24, 16, 64, 48, 32, 8,
            24, 96, 16, 48, 32, 48, 16, 48, 96, 64,
        ];
        let char_insts = std::array::from_fn(|i| Vec::with_capacity(char_caps[i]));
        Self {
            boulder_insts: Vec::with_capacity(32),
            cask_insts: Vec::with_capacity(32),
            brazier_insts: Vec::with_capacity(64),
            pillar_opaque_insts: Vec::with_capacity(32),
            pillar_alpha_insts: Vec::with_capacity(32),
            prism_insts: Vec::with_capacity(32),
            dome_insts: Vec::with_capacity(16),
            ice_cube_insts: Vec::with_capacity(16),
            steam_puff_insts: Vec::with_capacity(96),
            char_insts,
            water_tiles: Vec::with_capacity(256),
            has_visible_water: false,
            bb_cutout: Vec::with_capacity(512),
            bb_blend: Vec::with_capacity(2048),
            glow_insts: Vec::with_capacity(256),
            tethers: Vec::with_capacity(8),
            boulder_rot: HashMap::with_capacity(32),
            player_yaw: HashMap::with_capacity(8),
            player_leg_yaw: HashMap::with_capacity(8),
            player_heal_fx: HashMap::with_capacity(8),
            enemy_yaw: HashMap::with_capacity(64),
        }
    }

    pub fn clear(&mut self) {
        self.boulder_insts.clear();
        self.cask_insts.clear();
        self.brazier_insts.clear();
        self.pillar_opaque_insts.clear();
        self.pillar_alpha_insts.clear();
        self.prism_insts.clear();
        self.dome_insts.clear();
        self.ice_cube_insts.clear();
        self.steam_puff_insts.clear();
        for insts in &mut self.char_insts {
            insts.clear();
        }
        self.water_tiles.clear();
        self.has_visible_water = false;
        self.bb_cutout.clear();
        self.bb_blend.clear();
        self.glow_insts.clear();
        self.tethers.clear();
    }

    /// Physically roll 3D boulders based on linear velocity `(vx, vy)`.
    pub fn update_boulder_spins(&mut self, snap: &WorldSnapshot, dt: f32) {
        if self.boulder_rot.len() > 64 {
            self.boulder_rot.retain(|id, _| {
                snap.props
                    .iter()
                    .any(|p| p.id == *id && p.kind == PropKind::StoneBoulder)
            });
        }
        for prop in &snap.props {
            if prop.kind == PropKind::StoneBoulder {
                let entry = self.boulder_rot.entry(prop.id).or_insert_with(|| {
                    Vec3::new(
                        (prop.id as f32 * 1.3).rem_euclid(std::f32::consts::TAU),
                        (prop.id as f32 * 2.1).rem_euclid(std::f32::consts::TAU),
                        0.0,
                    )
                });
                entry.x = (entry.x + prop.vy * dt / 0.45).rem_euclid(std::f32::consts::TAU);
                entry.z = (entry.z - prop.vx * dt / 0.45).rem_euclid(std::f32::consts::TAU);
            }
        }
    }

    /// Build all 3D scene instances from `snap` and `particles`, gate reflection strength on
    /// visible `TileKind::Water`, and sort translucent props & billboards back-to-front!
    #[allow(clippy::too_many_arguments)]
    pub fn build_scene_3d(
        &mut self,
        snap: &WorldSnapshot,
        particles: &ParticleSystem,
        fow_mask: &[u8],
        cam_pos: Vec3,
        cam_fwd: Vec3,
        focus_xz: Vec2,
        t: f32,
        dt: f32,
    ) {
        self.clear();

        let map_w = snap.map.width as i32;
        let map_h = snap.map.height as i32;
        let map_w_u16 = snap.map.width;
        let map_h_u16 = snap.map.height;
        let cull_r = 17.0_f32;
        let min_tx = ((focus_xz.x - cull_r).floor() as i32).max(0);
        let max_tx = ((focus_xz.x + cull_r).ceil() as i32).min(map_w - 1);
        let min_ty = ((focus_xz.y - cull_r).floor() as i32).max(0);
        let max_ty = ((focus_xz.y + cull_r).ceil() as i32).min(map_h - 1);

        let anim_fast = ((t * 7.0) as u32) & 1;

        let is_plate_pressed = |tx: i32, ty: i32| -> bool {
            let cx = tx as f32 + 0.5;
            let cy = ty as f32 + 0.5;
            snap.players
                .iter()
                .any(|p| p.alive && (p.x - cx).abs() < 0.58 && (p.y - cy).abs() < 0.58)
                || snap.props.iter().any(|pr| {
                    matches!(pr.kind, PropKind::StoneBoulder | PropKind::OilCask)
                        && (pr.x - cx).abs() < 0.62
                        && (pr.y - cy).abs() < 0.62
                })
                || snap
                    .enemies
                    .iter()
                    .any(|e| e.hp > 0.0 && (e.x - cx).abs() < 0.58 && (e.y - cy).abs() < 0.58)
        };

        // 1. Dynamic tiles: Water planar reflection quads, PressurePlate caps, SummonCircle rings & floor alchemy overlays
        if map_w > 0 && map_h > 0 && snap.map.tiles.len() == (map_w * map_h) as usize {
            for ty in min_ty..=max_ty {
                for tx in min_tx..=max_tx {
                    let idx = (ty * map_w + tx) as usize;
                    let tile = snap.map.tiles[idx];
                    if tile == TileKind::Void {
                        continue;
                    }
                    // Airtight Fog-of-War culling: NEVER emit water, ice, oil, fire, steam, or ground
                    // decals on undiscovered tiles (`fow_mask[idx] == 0`)!
                    if !fow_visible(fow_mask, map_w_u16, map_h_u16, tx, ty) {
                        continue;
                    }
                    let overlay = snap
                        .map
                        .overlays
                        .get(idx)
                        .copied()
                        .unwrap_or(TileOverlayKind::None);
                    let fx = tx as f32;
                    let fz = ty as f32;
                    let cx = fx + 0.5;
                    let cz = fz + 0.5;

                    if tile == TileKind::Water {
                        self.has_visible_water = true;
                        let (mode, elec, oil, refl_str) = match overlay {
                            TileOverlayKind::Ice => (2.0, 0.0, 0.0, 0.85),
                            TileOverlayKind::Electrified => (0.0, 1.0, 0.0, 0.90),
                            TileOverlayKind::Oil => (1.0, 0.0, 1.0, 0.85),
                            _ => (0.0, 0.0, 0.0, 0.92),
                        };
                        self.water_tiles.push(Water3DInstance {
                            pos_y_size: [fx, WATER_Y, fz, 1.0],
                            uv_rect: SpriteId::Water.uv_rect(),
                            state: [mode, elec, oil, refl_str],
                        });
                        self.push_tile_overlay_3d(cx, cz, WATER_Y + 0.02, tx, ty, overlay, biome_at_pos(snap, cx, cz), anim_fast, t, true);
                        continue;
                    }

                    if tile == TileKind::PressurePlate {
                        let pressed = is_plate_pressed(tx, ty);
                        let sp = if pressed {
                            SpriteId::PressurePlateDown
                        } else {
                            SpriteId::PressurePlateUp
                        };
                        self.bb_blend.push(make_flat_xz(
                            cx,
                            if pressed { 0.015 } else { 0.045 },
                            cz,
                            1.0,
                            1.0,
                            0.0,
                            sp,
                            [1.0; 4],
                            false,
                        ));
                    } else if tile == TileKind::SummonCircle {
                        let pulse = 0.55 + 0.45 * (t * 4.5).sin();
                        let glow_a = (0.28 + snap.summon_progress * 0.55 + pulse * 0.15).min(0.95);
                        self.bb_blend.push(make_flat_xz(
                            cx,
                            0.032,
                            cz,
                            1.25,
                            1.25,
                            t * 0.4,
                            SpriteId::RingCircle,
                            [0.78, 0.44, 1.0, glow_a],
                            true,
                        ));
                        self.glow_insts.push(make_glow_pool(
                            cx,
                            0.038,
                            cz,
                            2.5 + snap.summon_progress * 0.9,
                            [0.76, 0.42, 1.0, 0.24 + snap.summon_progress * 0.34 + pulse * 0.08],
                            0.85,
                        ));
                        self.glow_insts.push(make_glow_halo(
                            cx,
                            0.48,
                            cz,
                            1.65,
                            [0.92, 0.72, 1.0, 0.16 + snap.summon_progress * 0.24],
                            0.35,
                            0.0,
                        ));
                    }

                    let gh = if tile == TileKind::Floor {
                        // Use max of all 4 tile corners + center so flat Ice/Oil/Electrified quads
                        // NEVER clip through sloped outdoor ground undulations!
                        let h00 = ground_height(snap, fx, fz);
                        let h10 = ground_height(snap, fx + 1.0, fz);
                        let h01 = ground_height(snap, fx, fz + 1.0);
                        let h11 = ground_height(snap, fx + 1.0, fz + 1.0);
                        let hc = ground_height(snap, cx, cz);
                        h00.max(h10).max(h01).max(h11).max(hc)
                    } else {
                        0.0
                    };
                    let tile_biome = biome_at_pos(snap, cx, cz);

                    match overlay {
                        TileOverlayKind::Ice => {
                            self.water_tiles.push(Water3DInstance {
                                pos_y_size: [fx, 0.016 + gh, fz, 1.0],
                                uv_rect: SpriteId::OverlayIce.uv_rect(),
                                state: [2.0, 0.0, 0.0, 0.62],
                            });
                        }
                        TileOverlayKind::Oil => {
                            self.water_tiles.push(Water3DInstance {
                                pos_y_size: [fx, 0.016 + gh, fz, 1.0],
                                uv_rect: SpriteId::OverlayOil.uv_rect(),
                                state: [1.0, 0.0, 1.0, 0.56],
                            });
                        }
                        TileOverlayKind::Electrified => {
                            self.water_tiles.push(Water3DInstance {
                                pos_y_size: [fx, 0.016 + gh, fz, 1.0],
                                uv_rect: SpriteId::Floor0.uv_rect(),
                                state: [1.0, 1.0, 0.0, 0.48],
                            });
                            self.push_tile_overlay_3d(cx, cz, 0.028 + gh, tx, ty, overlay, tile_biome, anim_fast, t, false);
                        }
                        _ => {
                            self.push_tile_overlay_3d(cx, cz, 0.025 + gh, tx, ty, overlay, tile_biome, anim_fast, t, false);
                        }
                    }
                }
            }
        }

        // 1b. Sculpted 3D Outdoor Scenery (trees, oasis palms, ice spires & standing stones strictly in outdoor FoW-visible rooms!)
        if snap.map.biome.is_outdoor() || snap.map.rooms.iter().any(|r| r.biome.is_outdoor()) {
            self.emit_outdoor_scenery(snap, fow_mask, focus_xz, t);
        }

        // 1c. Interior 3D Trees, Multi-Tile Immovable Rock Outcrops, Decorative Vines & Crypt Spiderwebs!
        self.emit_interior_features(snap, fow_mask, focus_xz, t);

        // 2. 3D Props & interactive relics/altars (belt-and-suspenders FoW gate, themed per room biome!)
        for prop in &snap.props {
            if !fow_visible(fow_mask, map_w_u16, map_h_u16, prop.x.floor() as i32, prop.y.floor() as i32) {
                continue;
            }
            let prop_biome = biome_at_pos(snap, prop.x, prop.y);
            let gy = ground_height(snap, prop.x, prop.y);
            self.push_prop_3d(prop, prop_biome, gy, focus_xz, t);
        }

        // 3. True 3D Wizards + All 5 3D Hats + Articulated Boots/Staff + Self-Frozen 3D Ice Cubes
        if self.player_yaw.len() > 32 {
            self.player_yaw.retain(|id, _| snap.players.iter().any(|p| p.id == *id));
        }
        for player in &snap.players {
            let (gy, wading) = entity_surface_y(snap, player.x, player.y);
            self.push_player_3d(player, gy, wading, focus_xz, t, dt);
        }

        // 4. True 3D Mobs + Articulated Legs + Colossal 3D Reliquary Lich Boss
        if self.enemy_yaw.len() > 128 {
            self.enemy_yaw.retain(|id, _| snap.enemies.iter().any(|e| e.id == *id));
        }
        for enemy in &snap.enemies {
            let is_floater = matches!(
                enemy.kind,
                EnemyKind::FrostWraith | EnemyKind::FriendlySkull | EnemyKind::ReliquaryLich
            );
            let (gy, wading) = if is_floater {
                (ground_height(snap, enemy.x, enemy.y), false)
            } else {
                entity_surface_y(snap, enemy.x, enemy.y)
            };
            if wading && enemy.hp > 0.0 {
                let speed = (enemy.vx * enemy.vx + enemy.vy * enemy.vy).sqrt();
                let r_phase = (t * (1.2 + speed * 0.35) + enemy.id as f32 * 0.43).fract();
                let ring_d = 0.52 + r_phase * (0.48 + speed.min(3.0) * 0.10);
                self.bb_blend.push(make_flat_xz(
                    enemy.x,
                    WATER_Y + 0.018,
                    enemy.y,
                    ring_d,
                    ring_d,
                    0.0,
                    SpriteId::RingCircle,
                    [0.74, 0.92, 1.0, (1.0 - r_phase) * 0.45],
                    false,
                ));
            }
            self.push_enemy_3d(enemy, snap, gy, focus_xz, t, dt);
        }

        // 5. Necromancer dark-emerald 3D raise tethers
        for i in 0..self.tethers.len() {
            let (p1, p2) = self.tethers[i];
            push_beam_segment_3d(&mut self.bb_blend, p1, p2, 0.13, [0.32, 0.96, 0.54, 0.85]);
        }

        // 6. Rift Singularities
        for sing in &snap.singularities {
            if (sing.x - focus_xz.x).abs() > 18.0 || (sing.y - focus_xz.y).abs() > 18.0 {
                continue;
            }
            let r = sing.radius.max(0.85);
            let pulse = 1.0 + 0.08 * (t * 9.0).sin();
            self.bb_blend.push(make_flat_xz(
                sing.x,
                0.05,
                sing.y,
                r * 2.0 * pulse,
                r * 2.0 * pulse,
                t * 1.4,
                SpriteId::RingCircle,
                [0.72, 0.34, 1.0, 0.78],
                true,
            ));
            self.bb_blend.push(make_flat_xz(
                sing.x,
                0.08,
                sing.y,
                r * 1.5,
                r * 1.5,
                -t * 1.8,
                SpriteId::SoftGlow,
                [0.58, 0.20, 0.96, 0.85],
                true,
            ));
            let core_d = (r * 0.72).max(0.60);
            self.bb_blend.push(make_upright(
                sing.x,
                0.18,
                sing.y,
                core_d,
                core_d,
                SpriteId::SoftCircle,
                [0.03, 0.02, 0.06, 0.98],
                false,
                true,
                0.04,
            ));
            for k in 0..4 {
                let ang = t * 4.2 + k as f32 * std::f32::consts::FRAC_PI_2;
                let orbit = r * 0.64;
                let sx = sing.x + ang.cos() * orbit;
                let sz = sing.y + ang.sin() * orbit;
                let sy = 0.35 + 0.16 * (t * 6.0 + k as f32).sin();
                self.bb_blend.push(make_upright(
                    sx,
                    sy,
                    sz,
                    0.34,
                    0.34,
                    SpriteId::SparkStar,
                    [0.92, 0.75, 1.0, 0.95],
                    true,
                    true,
                    0.04,
                ));
            }
            self.glow_insts.push(make_glow_halo(
                sing.x,
                0.52,
                sing.y,
                r * 2.5,
                [0.72, 0.32, 1.0, 0.44],
                0.25,
                0.9,
            ));
        }

        // 6b. Arcane Encounter-on-Entry Spawn Telegraph Portals (`snap.spawn_telegraphs`)!
        for tg in &snap.spawn_telegraphs {
            if (tg.x - focus_xz.x).abs() > 21.0 || (tg.y - focus_xz.y).abs() > 21.0 {
                continue;
            }
            let prog = tg.progress.clamp(0.0, 1.0);
            let pulse = 0.80 + 0.20 * (t * (14.0 + prog * 18.0)).sin();
            let (ring_col, core_col, base_d, pillar_h) = if tg.is_boss {
                ([1.0, 0.26, 0.20], [1.0, 0.88, 0.34], 2.85_f32, 2.8 + prog * 4.4)
            } else {
                ([0.86, 0.28, 1.0], [1.0, 0.64, 1.0], 1.65_f32, 1.6 + prog * 2.5)
            };

            // Outer expanding rune ring
            let outer_d = base_d * (0.45 + 0.68 * prog);
            self.bb_blend.push(make_flat_xz(
                tg.x,
                0.044,
                tg.y,
                outer_d,
                outer_d,
                t * 2.6,
                SpriteId::RingCircle,
                [ring_col[0], ring_col[1], ring_col[2], (0.48 + 0.50 * prog) * pulse],
                true,
            ));
            // Inner converging counter-rotating rune ring (snaps tight as enemy materializes!)
            let inner_d = (base_d * (1.22 - 0.82 * prog)).max(0.32);
            self.bb_blend.push(make_flat_xz(
                tg.x,
                0.048,
                tg.y,
                inner_d,
                inner_d,
                -t * 4.2,
                SpriteId::RingCircle,
                [core_col[0], core_col[1], core_col[2], (0.42 + 0.56 * prog) * pulse],
                true,
            ));
            // Rising vertical summoning portal pillar
            let beam_w = base_d * (0.18 + 0.28 * prog);
            self.bb_blend.push(make_upright(
                tg.x,
                0.06,
                tg.y,
                beam_w,
                pillar_h,
                SpriteId::SoftCircle,
                [core_col[0], core_col[1], core_col[2], (0.28 + 0.54 * prog) * pulse],
                true,
                true,
                0.04,
            ));
            self.glow_insts.push(make_glow_pool(
                tg.x,
                0.042,
                tg.y,
                base_d * (1.15 + 0.55 * prog),
                [ring_col[0], ring_col[1], ring_col[2], (0.26 + 0.40 * prog) * pulse],
                0.85,
            ));
            self.glow_insts.push(make_glow_halo(
                tg.x,
                0.42 + prog * (if tg.is_boss { 1.8 } else { 1.1 }),
                tg.y,
                base_d * (0.95 + 0.55 * prog),
                [core_col[0], core_col[1], core_col[2], (0.34 + 0.52 * prog) * pulse],
                0.86,
                0.45,
            ));
        }

        // 7. Raised 3D Channeled Beams (`Y = 0.56`)
        for beam in &snap.beams {
            self.push_beam_3d(beam, focus_xz, t);
        }

        // 8. 3D Projectiles & Meteor Shadows
        for proj in &snap.projectiles {
            if (proj.x - focus_xz.x).abs() > 18.0 || (proj.y - focus_xz.y).abs() > 18.0 {
                continue;
            }
            let vel = Vec2::new(proj.vx, proj.vy);
            let rot = if vel.length_squared() > 0.01 {
                vel.y.atan2(vel.x)
            } else {
                0.0
            };

            match proj.kind {
                ProjectileKind::MeteorShadow => {
                    let d = (proj.radius * 2.0).max(1.8);
                    let fall_frac = (proj.ttl / 0.85).clamp(0.0, 1.25);
                    let progress = (1.0 - (proj.ttl / 0.85).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let pulse = 0.75 + 0.25 * (t * 18.0).sin();

                    let sh_d = d * (0.45 + 0.55 * progress);
                    self.bb_blend.push(make_shadow(proj.x, proj.y, sh_d, sh_d * 0.82, 0.78));
                    self.bb_blend.push(make_flat_xz(
                        proj.x,
                        0.036,
                        proj.y,
                        d,
                        d,
                        t * 2.4,
                        SpriteId::RingCircle,
                        [1.0, 0.34, 0.14, 0.92 * pulse],
                        true,
                    ));
                    let inner_d = (d * (1.0 - progress * 0.72)).max(0.45);
                    self.bb_blend.push(make_flat_xz(
                        proj.x,
                        0.042,
                        proj.y,
                        inner_d,
                        inner_d,
                        -t * 3.6,
                        SpriteId::RingCircle,
                        [1.0, 0.88, 0.32, 0.95],
                        true,
                    ));
                    self.glow_insts.push(make_glow_pool(
                        proj.x,
                        0.04,
                        proj.y,
                        d * 1.4,
                        [1.0, 0.38, 0.12, 0.34 + 0.36 * progress],
                        0.85,
                    ));

                    let meteor_y = fall_frac * 11.5;
                    self.boulder_insts.push(PropInstance {
                        pos_scale: [proj.x, meteor_y + 0.68, proj.y, 1.65],
                        rot_emissive: [t * 7.2, t * 5.4, t * 4.1, 0.94],
                        tint: [1.0, 0.44, 0.16, 1.0],
                        scale_xyz: [1.0, 1.0, 1.0, 0.0],
                    });
                    self.glow_insts.push(make_glow_torch(
                        proj.x,
                        meteor_y + 0.70,
                        proj.y,
                        3.8,
                        [1.0, 0.56, 0.16, 0.88],
                    ));
                    self.glow_insts.push(make_glow_torch(
                        proj.x,
                        meteor_y + 1.85,
                        proj.y,
                        2.6,
                        [1.0, 0.38, 0.12, 0.56],
                    ));
                }
                ProjectileKind::Icicle | ProjectileKind::StormShard | ProjectileKind::GlassShard => {
                    let (sp, size) = match proj.kind {
                        ProjectileKind::Icicle => (SpriteId::ProjIcicle, 0.92),
                        ProjectileKind::StormShard => (SpriteId::ProjStormShard, 0.94),
                        ProjectileKind::GlassShard => (SpriteId::ProjGlassShard, 0.76),
                        _ => unreachable!(),
                    };
                    self.bb_blend.push(make_flat_xz(
                        proj.x,
                        0.52,
                        proj.y,
                        size,
                        size,
                        rot,
                        sp,
                        [1.0; 4],
                        true,
                    ));
                    if proj.kind == ProjectileKind::StormShard {
                        let tail = Vec3::new(proj.x - proj.vx * 0.11, 0.52, proj.y - proj.vy * 0.11);
                        let head = Vec3::new(proj.x, 0.52, proj.y);
                        push_beam_segment_3d(&mut self.bb_blend, tail, head, 0.22, [0.42, 0.94, 1.0, 0.72]);
                        push_beam_segment_3d(&mut self.bb_blend, tail, head, 0.09, [1.0, 0.96, 0.48, 0.95]);
                        self.glow_insts.push(make_glow_halo(
                            proj.x,
                            0.55,
                            proj.y,
                            1.75,
                            [1.0, 0.94, 0.38, 0.58],
                            0.85,
                            0.3,
                        ));
                    } else if proj.kind == ProjectileKind::Icicle {
                        let tail = Vec3::new(proj.x - proj.vx * 0.08, 0.52, proj.y - proj.vy * 0.08);
                        let head = Vec3::new(proj.x, 0.52, proj.y);
                        push_beam_segment_3d(&mut self.bb_blend, tail, head, 0.16, [0.52, 0.96, 1.0, 0.58]);
                        self.glow_insts.push(make_glow_halo(
                            proj.x,
                            0.55,
                            proj.y,
                            1.30,
                            [0.42, 0.94, 1.0, 0.42],
                            0.65,
                            0.1,
                        ));
                    }
                }
                ProjectileKind::SteamOrb => {
                    let puff_s = (proj.radius * 2.3).max(1.05);
                    let sp0 = if ((t * 6.0) as u32) & 1 == 0 {
                        SpriteId::OverlaySteam0
                    } else {
                        SpriteId::OverlaySteam1
                    };
                    self.bb_blend.push(make_upright(
                        proj.x,
                        0.12,
                        proj.y,
                        puff_s,
                        puff_s,
                        sp0,
                        [0.92, 0.98, 1.0, 0.86],
                        false,
                        false,
                        0.06,
                    ));
                    self.bb_blend.push(make_upright(
                        proj.x - proj.vx * 0.06,
                        0.22,
                        proj.y - proj.vy * 0.06,
                        puff_s * 0.82,
                        puff_s * 0.82,
                        SpriteId::SoftCircle,
                        [0.84, 0.95, 1.0, 0.58],
                        true,
                        true,
                        0.04,
                    ));
                    self.glow_insts.push(make_glow_halo(
                        proj.x,
                        0.58,
                        proj.y,
                        1.85,
                        [0.72, 0.94, 1.0, 0.34],
                        0.35,
                        0.0,
                    ));
                }
                _ => {
                    let (sp, size) = match proj.kind {
                        ProjectileKind::Fireball => {
                            (SpriteId::ProjFireball, (proj.radius * 2.1).clamp(0.84, 1.35))
                        }
                        ProjectileKind::OilPot => (SpriteId::ProjOilPot, 0.72),
                        ProjectileKind::LichOrb => (SpriteId::ProjLichOrb, 0.94),
                        _ => unreachable!(),
                    };
                    self.bb_cutout.push(make_upright(
                        proj.x,
                        0.22,
                        proj.y,
                        size,
                        size,
                        sp,
                        [1.0; 4],
                        true,
                        false,
                        0.20,
                    ));
                    match proj.kind {
                        ProjectileKind::Fireball => {
                            let wake = Vec3::new(proj.x - proj.vx * 0.07, 0.56, proj.y - proj.vy * 0.07);
                            self.bb_blend.push(make_upright(
                                wake.x,
                                0.24,
                                wake.z,
                                size * 0.88,
                                size * 0.88,
                                SpriteId::OverlayFire0,
                                [1.0, 0.78, 0.30, 0.78],
                                true,
                                true,
                                0.06,
                            ));
                            self.glow_insts.push(make_glow_torch(
                                proj.x,
                                0.62,
                                proj.y,
                                2.25 * (size / 0.86),
                                [1.0, 0.50, 0.14, 0.68],
                            ));
                        }
                        ProjectileKind::LichOrb => {
                            self.glow_insts.push(make_glow_halo(
                                proj.x,
                                0.65,
                                proj.y,
                                1.95,
                                [0.36, 0.98, 0.62, 0.58],
                                0.75,
                                0.45,
                            ));
                        }
                        _ => {}
                    }
                }
            }
        }

        // 8b. Expanding 3D Shockwave Rings & Sky-Light Pillars (from SimEvents!)
        for sw in &particles.shockwaves {
            if (sw.x - focus_xz.x).abs() > 20.0 || (sw.z - focus_xz.y).abs() > 20.0 {
                continue;
            }
            let frac = (sw.age / sw.lifetime).clamp(0.0, 1.0);
            let ease = 1.0 - (1.0 - frac).powi(3);
            let r = (sw.max_radius * ease).max(0.25);
            let alpha = (1.0 - frac).powi(2);
            self.bb_blend.push(make_flat_xz(
                sw.x,
                0.046,
                sw.z,
                r * 2.0,
                r * 2.0,
                frac * 1.6,
                SpriteId::RingCircle,
                [sw.color[0], sw.color[1], sw.color[2], alpha * 0.95],
                true,
            ));
            self.glow_insts.push(make_glow_pool(
                sw.x,
                0.042,
                sw.z,
                r * 2.5,
                [sw.color[0], sw.color[1], sw.color[2], alpha * 0.48],
                0.92,
            ));
        }

        for pil in &particles.pillars {
            if (pil.x - focus_xz.x).abs() > 20.0 || (pil.z - focus_xz.y).abs() > 20.0 {
                continue;
            }
            let frac = (pil.age / pil.lifetime).clamp(0.0, 1.0);
            let alpha = (1.0 - frac).powf(1.35);
            let w = pil.radius * (1.18 - 0.52 * frac);
            self.bb_blend.push(make_upright(
                pil.x,
                0.0,
                pil.z,
                w * 1.4,
                pil.height,
                SpriteId::WhitePixel,
                [pil.color[0], pil.color[1], pil.color[2], alpha * 0.46],
                true,
                true,
                0.02,
            ));
            self.bb_blend.push(make_upright(
                pil.x,
                0.0,
                pil.z + 0.02,
                w * 0.52,
                pil.height,
                SpriteId::WhitePixel,
                [
                    (pil.color[0] * 0.4 + 0.6).min(1.0),
                    (pil.color[1] * 0.4 + 0.6).min(1.0),
                    (pil.color[2] * 0.4 + 0.6).min(1.0),
                    alpha * 0.88,
                ],
                true,
                true,
                0.02,
            ));
            self.glow_insts.push(make_glow_pool(
                pil.x,
                0.045,
                pil.z,
                w * 3.4,
                [pil.color[0], pil.color[1], pil.color[2], alpha * 0.65],
                0.75,
            ));
            for &hy in &[0.7_f32, 2.5, 4.8] {
                self.glow_insts.push(make_glow_halo(
                    pil.x,
                    hy,
                    pil.z,
                    w * 2.4,
                    [pil.color[0], pil.color[1], pil.color[2], alpha * 0.50],
                    0.80,
                    0.0,
                ));
            }
        }

        // 9. True 3D Pixel Particles
        for p in &particles.particles {
            if (p.pos.x - focus_xz.x).abs() > 17.0 || (p.pos.z - focus_xz.y).abs() > 17.0 {
                continue;
            }
            let frac = (p.age / p.lifetime).clamp(0.0, 1.0);
            let r = p.color[0] + (p.end_color[0] - p.color[0]) * frac;
            let g = p.color[1] + (p.end_color[1] - p.color[1]) * frac;
            let b = p.color[2] + (p.end_color[2] - p.color[2]) * frac;
            let a = (1.0 - frac * frac).clamp(0.0, 1.0);
            let sp = match p.shape {
                ParticleShape::Pixel => SpriteId::WhitePixel,
                ParticleShape::Spark => SpriteId::SparkStar,
                ParticleShape::Circle => SpriteId::SoftCircle,
            };
            self.bb_blend.push(make_upright(
                p.pos.x,
                (p.pos.y - p.size * 0.5).max(0.02),
                p.pos.z,
                p.size,
                p.size,
                sp,
                [r, g, b, a],
                p.emissive,
                p.emissive,
                0.04,
            ));
        }

        // Gate Pass-1 reflection strictly on at least one `TileKind::Water` tile in visible frustum!
        if !self.has_visible_water {
            for wt in &mut self.water_tiles {
                wt.state[3] = 0.0;
            }
        }

        // Sort translucent props & layered translucent billboards back-to-front by camera depth!
        self.sort_translucents(cam_pos, cam_fwd);
    }

    pub fn sort_translucents(&mut self, cam_pos: Vec3, cam_fwd: Vec3) {
        let depth_of = |p: [f32; 3]| -> f32 {
            (p[0] - cam_pos.x) * cam_fwd.x
                + (p[1] - cam_pos.y) * cam_fwd.y
                + (p[2] - cam_pos.z) * cam_fwd.z
        };
        let sort_props_b2f = |list: &mut Vec<PropInstance>| {
            if list.len() > 1 {
                list.sort_unstable_by(|a, b| {
                    let da = depth_of([a.pos_scale[0], a.pos_scale[1], a.pos_scale[2]]);
                    let db = depth_of([b.pos_scale[0], b.pos_scale[1], b.pos_scale[2]]);
                    db.total_cmp(&da)
                });
            }
        };
        sort_props_b2f(&mut self.prism_insts);
        sort_props_b2f(&mut self.pillar_alpha_insts);
        sort_props_b2f(&mut self.ice_cube_insts);
        sort_props_b2f(&mut self.dome_insts);
        sort_props_b2f(&mut self.steam_puff_insts);
        if self.bb_blend.len() > 1 {
            let bb_layer = |b: &BillboardInstance| -> u8 {
                let flags = (b.size_flip[3] + 0.5) as u32;
                if (flags & 16) != 0 {
                    0 // ground contact shadows first
                } else if (flags & 4) != 0 && b.pos_rot[1] <= 0.08 {
                    1 // flat ground decals & rings second
                } else {
                    2 // upright flames, raised 3D beams & 3D particles sorted back-to-front
                }
            };
            self.bb_blend.sort_unstable_by(|a, b| {
                let la = bb_layer(a);
                let lb = bb_layer(b);
                la.cmp(&lb).then_with(|| {
                    let da = depth_of([a.pos_rot[0], a.pos_rot[1], a.pos_rot[2]]);
                    let db = depth_of([b.pos_rot[0], b.pos_rot[1], b.pos_rot[2]]);
                    db.total_cmp(&da)
                })
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_tile_overlay_3d(
        &mut self,
        cx: f32,
        cz: f32,
        y: f32,
        tx: i32,
        ty: i32,
        overlay: TileOverlayKind,
        biome: BiomeKind,
        anim_fast: u32,
        t: f32,
        on_water: bool,
    ) {
        match overlay {
            TileOverlayKind::Ice => {
                if on_water {
                    self.bb_blend.push(make_flat_xz(
                        cx,
                        y,
                        cz,
                        1.0,
                        1.0,
                        0.0,
                        SpriteId::OverlayIce,
                        [1.0, 1.0, 1.0, 0.65],
                        false,
                    ));
                }
            }
            TileOverlayKind::Oil => {
                if on_water {
                    self.bb_blend.push(make_flat_xz(
                        cx,
                        y,
                        cz,
                        1.0,
                        1.0,
                        0.0,
                        SpriteId::OverlayOil,
                        [1.0, 1.0, 1.0, 0.78],
                        false,
                    ));
                }
            }
            TileOverlayKind::Electrified => {
                let esp = if anim_fast == 0 {
                    SpriteId::OverlayElectric0
                } else {
                    SpriteId::OverlayElectric1
                };
                self.bb_blend.push(make_flat_xz(
                    cx,
                    y,
                    cz,
                    1.0,
                    1.0,
                    0.0,
                    esp,
                    [1.0, 1.0, 1.0, 0.92],
                    true,
                ));
            }
            TileOverlayKind::Fire => {
                // Cap active 3D flame plumes per frame to protect mobile GPU fill in massive firestorms
                if self.char_insts[CharModel::FlamePlume as usize].len() >= 48 {
                    return;
                }
                // Dark charred-scorch ground decal beneath fire so flames read sharply even on bright outdoor biomes!
                self.bb_blend.push(make_shadow(cx, cz, 0.96, 0.96, 0.76));
                // Sculpted 3D twisting Flame Plumes (moderate instance emissive so crimson/orange hue stays rich!)
                let seed = ((tx.wrapping_mul(73) ^ ty.wrapping_mul(137)) & 255) as f32;
                let flick = (t * 11.5 + seed * 0.37).sin();
                let twist = t * 2.6 + seed * 0.13;
                let sy = 0.92 + 0.24 * flick;
                let sxz = 1.06 - 0.09 * flick;
                self.char_insts[CharModel::FlamePlume as usize].push(PropInstance {
                    pos_scale: [cx, y, cz, 0.98],
                    rot_emissive: [0.06 * flick, twist, -0.05 * flick, 0.56],
                    tint: [1.0, 0.84, 0.62, 1.0],
                    scale_xyz: [sxz, sy, sxz, 0.0],
                });
                // Secondary smaller deep-crimson corner flame tongue for lush roaring tile fire
                let ox = (seed * 0.71).cos() * 0.22;
                let oz = (seed * 0.71).sin() * 0.22;
                let flick2 = (t * 14.2 + seed * 0.83).cos();
                self.char_insts[CharModel::FlamePlume as usize].push(PropInstance {
                    pos_scale: [cx + ox, y, cz + oz, 0.66],
                    rot_emissive: [-0.06 * flick2, -twist * 1.3, 0.05 * flick2, 0.52],
                    tint: [1.0, 0.54, 0.22, 1.0],
                    scale_xyz: [0.94, 0.88 + 0.22 * flick2, 0.94, 0.0],
                });
                self.glow_insts.push(make_glow_pool(
                    cx,
                    y + 0.015,
                    cz,
                    1.65,
                    [1.0, 0.32, 0.06, 0.24 + 0.06 * flick],
                    0.0,
                ));
            }
            TileOverlayKind::Steam => {
                // Cap translucent 3D steam puffs per frame to prevent mobile TBDR overdraw spikes
                if self.steam_puff_insts.len() >= 28 {
                    return;
                }
                // Sculpted multi-lobe translucent 3D billowing Steam Puff (sorted back-to-front!)
                let seed = ((tx.wrapping_mul(53) ^ ty.wrapping_mul(97)) & 255) as f32;
                let billow = 0.5 + 0.5 * (t * 2.4 + seed * 0.19).sin();
                let bob = 0.08 + billow * 0.24;
                let s = 0.84 + billow * 0.28;
                self.steam_puff_insts.push(PropInstance {
                    pos_scale: [cx, y + bob, cz, s],
                    rot_emissive: [0.08 * (t + seed).sin(), t * 0.65 + seed, 0.0, 0.12],
                    tint: [0.92, 0.96, 1.0, 0.58 + 0.10 * (1.0 - billow)],
                    scale_xyz: [1.12, 0.92 + 0.16 * billow, 1.12, 0.0],
                });
            }
            TileOverlayKind::GlassShards => {
                self.bb_blend.push(make_flat_xz(
                    cx,
                    y,
                    cz,
                    1.0,
                    1.0,
                    0.0,
                    SpriteId::OverlayGlassShards,
                    [1.0, 1.0, 1.0, 0.92],
                    true,
                ));
            }
            TileOverlayKind::Vines => {
                // Lush sculpted 3D briar vine thicket (grounded contact shadow + rich arching foliage!)
                let h = (tx.wrapping_mul(73) ^ ty.wrapping_mul(151)) as u32;
                let yaw = ((h & 255) as f32 / 255.0) * std::f32::consts::TAU;
                let rustle = (t * 1.9 + cx * 0.8 + cz * 0.6).sin() * 0.025;
                let tint = match biome {
                    BiomeKind::AutumnSanctuary => [1.08, 0.56, 0.34, 1.0],
                    BiomeKind::DesertOasis => [0.92, 0.86, 0.46, 1.0],
                    BiomeKind::FrostTundra => [0.68, 0.90, 0.92, 1.0],
                    _ => [0.88, 1.06, 0.78, 1.0],
                };
                self.bb_blend.push(make_shadow_y(cx, (y - 0.01).max(0.015), cz, 1.08, 0.96, 0.66));
                self.char_insts[CharModel::VineCoil as usize].push(PropInstance {
                    pos_scale: [cx, (y - 0.02).max(0.0), cz, 1.16],
                    rot_emissive: [rustle, yaw, -rustle * 0.6, 0.04],
                    tint,
                    scale_xyz: [1.08, 1.15, 1.08, 0.0],
                });
            }
            TileOverlayKind::Web => {
                // Sculpted 3D Crypt & Citadel sticky silk spiderweb (burns away in a quick flame flash!)
                let h = (tx.wrapping_mul(97) ^ ty.wrapping_mul(53)) as u32;
                let yaw = ((h & 255) as f32 / 255.0) * std::f32::consts::TAU;
                self.char_insts[CharModel::SpiderWeb as usize].push(PropInstance {
                    pos_scale: [cx, (y - 0.015).max(0.0), cz, 1.02],
                    rot_emissive: [0.0, yaw, 0.0, 0.08],
                    tint: [0.92, 0.95, 1.0, 1.0],
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
            }
            TileOverlayKind::None => {}
        }
    }

    /// Emit sculpted 3D interior room features strictly inside FoW-visible zones:
    /// - `TileKind::InteriorTree`: biome-matched interior pines/autumn trees/oasis palms/ice spires
    /// - `TileKind::RockOutcrop`: grouped multi-tile (`2×2` / `2×1` / `1×2`) sculpted megalith outcrops
    /// - Decorative hanging wall vines (Meadow/Glade) and corner cobwebs (Crypt/Citadel)
    fn emit_interior_features(&mut self, snap: &WorldSnapshot, fow_mask: &[u8], focus_xz: Vec2, t: f32) {
        let map_w = snap.map.width as i32;
        let map_h = snap.map.height as i32;
        let map_w_u16 = snap.map.width;
        let map_h_u16 = snap.map.height;
        if map_w <= 0 || map_h <= 0 || snap.map.tiles.len() != (map_w * map_h) as usize {
            return;
        }
        let tile_at = |tx: i32, ty: i32| -> TileKind {
            if tx < 0 || ty < 0 || tx >= map_w || ty >= map_h {
                TileKind::Void
            } else {
                snap.map.tiles[(ty * map_w + tx) as usize]
            }
        };
        let cull_r = 18.0_f32;
        let min_tx = ((focus_xz.x - cull_r).floor() as i32).max(0);
        let max_tx = ((focus_xz.x + cull_r).ceil() as i32).min(map_w - 1);
        let min_ty = ((focus_xz.y - cull_r).floor() as i32).max(0);
        let max_ty = ((focus_xz.y + cull_r).ceil() as i32).min(map_h - 1);
        let seed = snap.map.biome_seed;

        for ty in min_ty..=max_ty {
            for tx in min_tx..=max_tx {
                if !fow_visible(fow_mask, map_w_u16, map_h_u16, tx, ty) {
                    continue;
                }
                let tile = tile_at(tx, ty);
                let fx = tx as f32 + 0.5;
                let fz = ty as f32 + 0.5;
                let biome = biome_at_pos(snap, fx, fz);
                let h = ((tx.wrapping_mul(374_761_393)
                    ^ ty.wrapping_mul(668_265_263)
                    ^ (seed as i32).wrapping_mul(1_274_126_177)) as u32)
                    .wrapping_mul(2_246_822_519);
                let yaw = ((h & 0xFF) as f32 / 255.0) * std::f32::consts::TAU;

                match tile {
                    TileKind::InteriorTree => {
                        let sway = (t * 1.45 + fx * 0.7 + fz * 0.5).sin() * 0.025;
                        self.bb_blend.push(make_shadow(fx, fz, 1.15, 0.95, 0.72));
                        match biome {
                            BiomeKind::DesertOasis => {
                                self.char_insts[CharModel::DesertPalm as usize].push(PropInstance {
                                    pos_scale: [fx, 0.0, fz, 0.92],
                                    rot_emissive: [sway * 1.1, yaw, sway * 0.6, 0.0],
                                    tint: [1.0, 0.99, 0.96, 1.0],
                                    scale_xyz: [0.92, 1.06, 0.92, 0.0],
                                });
                            }
                            BiomeKind::FrostTundra => {
                                self.char_insts[CharModel::IceSpire as usize].push(PropInstance {
                                    pos_scale: [fx, 0.0, fz, 0.94],
                                    rot_emissive: [0.0, yaw, 0.0, 0.05],
                                    tint: [0.94, 0.99, 1.0, 1.0],
                                    scale_xyz: [0.92, 1.02, 0.92, 0.0],
                                });
                            }
                            BiomeKind::AutumnSanctuary => {
                                let tint = match (h >> 24) % 3 {
                                    0 => [1.0, 0.60, 0.18, 1.0],
                                    1 => [0.96, 0.34, 0.18, 1.0],
                                    _ => [1.0, 0.80, 0.28, 1.0],
                                };
                                self.char_insts[CharModel::OutdoorTree as usize].push(PropInstance {
                                    pos_scale: [fx, 0.0, fz, 0.90],
                                    rot_emissive: [sway, yaw, sway * 0.5, 0.0],
                                    tint,
                                    scale_xyz: [0.88, 1.12, 0.88, 0.0],
                                });
                            }
                            _ => {
                                let tint = match (h >> 24) % 3 {
                                    0 => [0.34, 0.88, 0.44, 1.0],
                                    1 => [0.24, 0.78, 0.48, 1.0],
                                    _ => [0.46, 0.92, 0.42, 1.0],
                                };
                                self.char_insts[CharModel::OutdoorTree as usize].push(PropInstance {
                                    pos_scale: [fx, 0.0, fz, 0.90],
                                    rot_emissive: [sway, yaw, sway * 0.5, 0.0],
                                    tint,
                                    scale_xyz: [0.88, 1.12, 0.88, 0.0],
                                });
                            }
                        }
                    }
                    TileKind::RockOutcrop => {
                        // Emit ONCE per connected cluster at its top-left anchor cell (no left/up neighbor)!
                        if tile_at(tx - 1, ty) == TileKind::RockOutcrop
                            || tile_at(tx, ty - 1) == TileKind::RockOutcrop
                        {
                            continue;
                        }
                        let right = tile_at(tx + 1, ty) == TileKind::RockOutcrop;
                        let down = tile_at(tx, ty + 1) == TileKind::RockOutcrop;
                        let diag = right && down && tile_at(tx + 1, ty + 1) == TileKind::RockOutcrop;
                        let (cx, cz, sx, sy, sz, sh_w, sh_h) = if diag {
                            (fx + 0.5, fz + 0.5, 1.18, 1.14, 1.18, 2.25, 2.05)
                        } else if right {
                            (fx + 0.5, fz, 1.16, 0.94, 0.66, 2.15, 1.20)
                        } else if down {
                            (fx, fz + 0.5, 0.66, 0.94, 1.16, 1.20, 2.15)
                        } else {
                            (fx, fz, 0.66, 0.84, 0.66, 1.25, 1.12)
                        };
                        let rock_tint = match biome {
                            BiomeKind::HighlandRuins => [0.78, 0.94, 0.78, 1.0],
                            BiomeKind::AutumnSanctuary => [1.02, 0.84, 0.66, 1.0],
                            BiomeKind::DesertOasis => [1.14, 0.86, 0.58, 1.0],
                            BiomeKind::FrostTundra => [0.84, 0.96, 1.12, 1.0],
                            BiomeKind::MidnightCrypt => [0.58, 0.56, 0.70, 1.0],
                            BiomeKind::ObsidianCitadel => [0.46, 0.38, 0.50, 1.0],
                        };
                        self.bb_blend.push(make_shadow(cx, cz, sh_w, sh_h, 0.84));
                        // Keep 2×1 / 1×2 outcrops axis-aligned so silhouette matches footprint tightly!
                        let outcrop_yaw = if diag || (!right && !down) { yaw } else { 0.0 };
                        self.char_insts[CharModel::RockOutcrop as usize].push(PropInstance {
                            pos_scale: [cx, 0.0, cz, 1.0],
                            rot_emissive: [0.0, outcrop_yaw, 0.0, 0.0],
                            tint: rock_tint,
                            scale_xyz: [sx, sy, sz, 0.0],
                        });
                    }
                    TileKind::Wall => {
                        // Sparse decorative hanging vines on Meadow/Glade north walls facing open floor
                        if matches!(biome, BiomeKind::HighlandRuins | BiomeKind::AutumnSanctuary)
                            && tile_at(tx, ty + 1) == TileKind::Floor
                            && (h % 11 == 0)
                        {
                            let vtint = if biome == BiomeKind::AutumnSanctuary {
                                [1.05, 0.52, 0.30, 1.0]
                            } else {
                                [0.76, 1.04, 0.68, 1.0]
                            };
                            self.char_insts[CharModel::VineCoil as usize].push(PropInstance {
                                pos_scale: [fx, 0.54, ty as f32 + 1.05, 1.08],
                                rot_emissive: [std::f32::consts::FRAC_PI_2, 0.0, 0.12, 0.03],
                                tint: vtint,
                                scale_xyz: [1.08, 1.05, 0.96, 0.0],
                            });
                        }
                        // Sparse decorative corner cobwebs tucked into Crypt/Citadel interior corners
                        if matches!(biome, BiomeKind::MidnightCrypt | BiomeKind::ObsidianCitadel)
                            && tile_at(tx, ty + 1) == TileKind::Floor
                            && (tile_at(tx - 1, ty + 1) == TileKind::Wall || tile_at(tx + 1, ty + 1) == TileKind::Wall)
                            && (h % 3 == 0)
                        {
                            let ox = if tile_at(tx - 1, ty + 1) == TileKind::Wall { -0.26 } else { 0.26 };
                            self.char_insts[CharModel::SpiderWeb as usize].push(PropInstance {
                                pos_scale: [fx + ox, 1.08, ty as f32 + 1.18, 0.86],
                                rot_emissive: [0.72, if ox < 0.0 { 0.5 } else { -0.5 }, 0.0, 0.08],
                                tint: [0.88, 0.92, 1.0, 1.0],
                                scale_xyz: [1.0, 1.0, 1.0, 0.0],
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Deterministically populate sculpted 3D outdoor scenery (`OutdoorTree`, `DesertPalm`,
    /// `IceSpire`, `StandingStone`) along perimeter walls strictly inside FoW-visible zones.
    fn emit_outdoor_scenery(&mut self, snap: &WorldSnapshot, fow_mask: &[u8], focus_xz: Vec2, t: f32) {
        let map_w = snap.map.width as i32;
        let map_h = snap.map.height as i32;
        let map_w_u16 = snap.map.width;
        let map_h_u16 = snap.map.height;
        if map_w <= 0 || map_h <= 0 || snap.map.tiles.len() != (map_w * map_h) as usize {
            return;
        }
        let tile_at = |tx: i32, ty: i32| -> TileKind {
            if tx < 0 || ty < 0 || tx >= map_w || ty >= map_h {
                TileKind::Void
            } else {
                snap.map.tiles[(ty * map_w + tx) as usize]
            }
        };
        let is_door_or_open = |k: TileKind| -> bool {
            matches!(k, TileKind::DoorOpen | TileKind::PortcullisOpen | TileKind::PortcullisClosed)
        };
        let is_open_ground = |k: TileKind| -> bool {
            !matches!(
                k,
                TileKind::Wall | TileKind::CrackedWall | TileKind::PortcullisClosed | TileKind::Void
            )
        };

        let cull_r = 18.0_f32;
        let min_tx = ((focus_xz.x - cull_r).floor() as i32).max(0);
        let max_tx = ((focus_xz.x + cull_r).ceil() as i32).min(map_w - 1);
        let min_ty = ((focus_xz.y - cull_r).floor() as i32).max(0);
        let max_ty = ((focus_xz.y + cull_r).ceil() as i32).min(map_h - 1);
        let seed = snap.map.biome_seed;

        for ty in min_ty..=max_ty {
            for tx in min_tx..=max_tx {
                if tile_at(tx, ty) != TileKind::Wall {
                    continue;
                }
                // Strictly gated on per-tile Fog-of-War mask so zero scenery leaks from undiscovered rooms!
                if !fow_visible(fow_mask, map_w_u16, map_h_u16, tx, ty) {
                    continue;
                }
                let fx = tx as f32 + 0.5;
                let fz = ty as f32 + 0.5;
                let biome = biome_at_pos(snap, fx, fz);
                if !biome.is_outdoor() {
                    continue;
                }
                if is_door_or_open(tile_at(tx - 1, ty))
                    || is_door_or_open(tile_at(tx + 1, ty))
                    || is_door_or_open(tile_at(tx, ty - 1))
                    || is_door_or_open(tile_at(tx, ty + 1))
                {
                    continue;
                }
                let open_n = is_open_ground(tile_at(tx, ty - 1));
                let open_s = is_open_ground(tile_at(tx, ty + 1));
                let open_w = is_open_ground(tile_at(tx - 1, ty));
                let open_e = is_open_ground(tile_at(tx + 1, ty));
                let open_count = (open_n as u8) + (open_s as u8) + (open_w as u8) + (open_e as u8);
                if open_count >= 3 {
                    continue;
                }
                if open_n && !open_s && !open_w && !open_e {
                    continue;
                }

                let h = ((tx.wrapping_mul(374_761_393)
                    ^ ty.wrapping_mul(668_265_263)
                    ^ (seed as i32).wrapping_mul(1_274_126_177)) as u32)
                    .wrapping_mul(2_246_822_519);
                let bucket = (h >> 16) % 19;
                let yaw = ((h & 0xFF) as f32 / 255.0) * std::f32::consts::TAU;

                if bucket < 7 {
                    let ox = if open_e { -0.14 } else if open_w { 0.14 } else { 0.0 };
                    let oz = if open_s { -0.14 } else { 0.0 };
                    let s = 0.92 + (((h >> 8) & 0xFF) as f32 / 255.0) * 0.45;
                    let sway = (t * 1.45 + fx * 0.7 + fz * 0.5).sin() * 0.028;
                    match biome {
                        BiomeKind::DesertOasis => {
                            // Sculpted 3D Oasis Palm Trees swaying gently in the desert breeze!
                            self.char_insts[CharModel::DesertPalm as usize].push(PropInstance {
                                pos_scale: [fx + ox, 0.46, fz + oz, s],
                                rot_emissive: [sway * 1.1, yaw, sway * 0.7, 0.0],
                                tint: [1.0, 0.99, 0.96, 1.0],
                                scale_xyz: [1.0, 1.05, 1.0, 0.0],
                            });
                        }
                        BiomeKind::FrostTundra => {
                            if (h >> 24) % 2 == 0 {
                                // Snow-frosted 3D alpine evergreen pine
                                self.char_insts[CharModel::OutdoorTree as usize].push(PropInstance {
                                    pos_scale: [fx + ox, 0.42, fz + oz, s],
                                    rot_emissive: [sway * 0.6, yaw, sway * 0.4, 0.0],
                                    tint: [0.76, 0.92, 1.0, 1.0],
                                    scale_xyz: [1.0, 1.08, 1.0, 0.0],
                                });
                            } else {
                                // Sculpted faceted 3D Glacial Ice Spire cluster!
                                self.char_insts[CharModel::IceSpire as usize].push(PropInstance {
                                    pos_scale: [fx + ox, 0.44, fz + oz, s * 0.92],
                                    rot_emissive: [0.0, yaw, 0.0, 0.04],
                                    tint: [0.96, 0.99, 1.0, 1.0],
                                    scale_xyz: [1.0, 1.04, 1.0, 0.0],
                                });
                            }
                        }
                        BiomeKind::AutumnSanctuary => {
                            let tint = match (h >> 24) % 3 {
                                0 => [1.0, 0.62, 0.20, 1.0],
                                1 => [0.96, 0.34, 0.18, 1.0],
                                _ => [1.0, 0.80, 0.28, 1.0],
                            };
                            self.char_insts[CharModel::OutdoorTree as usize].push(PropInstance {
                                pos_scale: [fx + ox, 0.42, fz + oz, s],
                                rot_emissive: [sway, yaw, sway * 0.6, 0.0],
                                tint,
                                scale_xyz: [1.0, 1.08, 1.0, 0.0],
                            });
                        }
                        _ => {
                            // Sunlit Meadow: lush bright emerald-pine evergreens
                            let tint = match (h >> 24) % 3 {
                                0 => [0.34, 0.88, 0.44, 1.0],
                                1 => [0.24, 0.78, 0.48, 1.0],
                                _ => [0.46, 0.92, 0.42, 1.0],
                            };
                            self.char_insts[CharModel::OutdoorTree as usize].push(PropInstance {
                                pos_scale: [fx + ox, 0.42, fz + oz, s],
                                rot_emissive: [sway, yaw, sway * 0.6, 0.0],
                                tint,
                                scale_xyz: [1.0, 1.08, 1.0, 0.0],
                            });
                        }
                    }
                } else if bucket == 11 && open_count > 0 {
                    let s = 0.84 + (((h >> 8) & 0xFF) as f32 / 255.0) * 0.30;
                    if biome == BiomeKind::FrostTundra {
                        self.char_insts[CharModel::IceSpire as usize].push(PropInstance {
                            pos_scale: [fx, 0.50, fz, s * 0.85],
                            rot_emissive: [0.0, yaw, 0.0, 0.05],
                            tint: [0.92, 0.98, 1.0, 1.0],
                            scale_xyz: [1.0, 1.0, 1.0, 0.0],
                        });
                    } else {
                        let tint = match biome {
                            BiomeKind::AutumnSanctuary => [1.06, 0.88, 0.68, 1.0],
                            BiomeKind::DesertOasis => [1.14, 0.96, 0.70, 1.0],
                            _ => [0.88, 0.98, 0.90, 1.0],
                        };
                        self.char_insts[CharModel::StandingStone as usize].push(PropInstance {
                            pos_scale: [fx, 0.48, fz, s],
                            rot_emissive: [0.0, yaw, 0.0, 0.0],
                            tint,
                            scale_xyz: [1.0, 1.0, 1.0, 0.0],
                        });
                    }
                }
            }
        }
    }

    fn push_prop_3d(&mut self, prop: &PropSnapshot, biome: BiomeKind, gy: f32, focus_xz: Vec2, t: f32) {
        let cull = 18.0 + prop.radius;
        if (prop.x - focus_xz.x).abs() > cull || (prop.y - focus_xz.y).abs() > cull {
            return;
        }

        // Interactive Vine-Bound Props: render TWO criss-crossing 3D briar wraps + thick taut tether rope!
        if prop.vine_bound {
            let vtint = match biome {
                BiomeKind::AutumnSanctuary => [1.08, 0.58, 0.34, 1.0],
                _ => [0.86, 1.08, 0.76, 1.0],
            };
            let wrap_s = (prop.radius / 0.42).clamp(1.0, 1.38);
            self.char_insts[CharModel::VineCoil as usize].push(PropInstance {
                pos_scale: [prop.x, gy + 0.26, prop.y, wrap_s],
                rot_emissive: [0.34, prop.id as f32 * 0.7, -0.22, 0.08],
                tint: vtint,
                scale_xyz: [1.18, 1.40, 1.18, 0.0],
            });
            self.char_insts[CharModel::VineCoil as usize].push(PropInstance {
                pos_scale: [prop.x, gy + 0.54, prop.y, wrap_s * 0.92],
                rot_emissive: [-0.28, prop.id as f32 * 0.7 + 1.57, 0.24, 0.08],
                tint: vtint,
                scale_xyz: [1.12, 1.25, 1.12, 0.0],
            });
            if prop.anchor_x.abs() > 0.1 || prop.anchor_y.abs() > 0.1 {
                let p0 = Vec2::new(prop.x, prop.y);
                let p1 = Vec2::new(prop.anchor_x, prop.anchor_y);
                let delta = p1 - p0;
                let dist = delta.length();
                if dist > 0.25 && dist < 8.0 {
                    let yaw = (-delta.y).atan2(delta.x);
                    let segs = ((dist / 0.68).ceil() as usize).clamp(1, 8);
                    for s in 0..segs {
                        let frac = (s as f32 + 0.5) / segs as f32;
                        let pt = p0.lerp(p1, frac);
                        let sag = (frac * std::f32::consts::PI).sin() * 0.07;
                        self.char_insts[CharModel::VineCoil as usize].push(PropInstance {
                            pos_scale: [pt.x, gy + 0.30 - sag, pt.y, 1.08],
                            rot_emissive: [0.0, yaw, 0.0, 0.06],
                            tint: vtint,
                            scale_xyz: [1.12, 1.02, 0.68, 0.0],
                        });
                    }
                }
            }
        }

        match prop.kind {
            PropKind::StoneBoulder => {
                let rot = self.boulder_rot.get(&prop.id).copied().unwrap_or(Vec3::ZERO);
                let rad_scale = (prop.radius / 0.45).clamp(0.75, 1.5);
                let boulder_tint = match biome {
                    BiomeKind::HighlandRuins => [0.82, 1.08, 0.84, 1.0],
                    BiomeKind::AutumnSanctuary | BiomeKind::DesertOasis => [1.24, 1.04, 0.72, 1.0],
                    BiomeKind::FrostTundra => [0.92, 1.08, 1.24, 1.0],
                    BiomeKind::MidnightCrypt => [0.76, 0.74, 0.86, 1.0],
                    BiomeKind::ObsidianCitadel => [0.66, 0.60, 0.68, 1.0],
                };
                self.bb_blend.push(make_shadow_y(
                    prop.x,
                    gy + 0.015,
                    prop.y,
                    1.08 * rad_scale,
                    0.96 * rad_scale,
                    0.82,
                ));
                self.boulder_insts.push(PropInstance {
                    pos_scale: [prop.x, gy + 0.45 * rad_scale, prop.y, rad_scale],
                    rot_emissive: [rot.x, rot.y, rot.z, 0.0],
                    tint: boulder_tint,
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
            }
            PropKind::OilCask => {
                let cask_tint = match biome {
                    BiomeKind::HighlandRuins | BiomeKind::AutumnSanctuary => [1.08, 0.92, 0.72, 1.0],
                    BiomeKind::DesertOasis => [1.26, 0.78, 0.54, 1.0],
                    BiomeKind::FrostTundra => [0.78, 0.92, 1.12, 1.0],
                    BiomeKind::MidnightCrypt | BiomeKind::ObsidianCitadel => [0.84, 0.82, 0.90, 1.0],
                };
                self.bb_blend.push(make_shadow_y(prop.x, gy + 0.015, prop.y, 0.88, 0.78, 0.78));
                self.cask_insts.push(PropInstance {
                    pos_scale: [prop.x, gy, prop.y, 1.0],
                    rot_emissive: [0.0, (prop.id as f32) * 0.7, 0.0, 0.0],
                    tint: cask_tint,
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
            }
            PropKind::GlassPrism => {
                let bob = (t * 3.2 + prop.id as f32).sin() * 0.08;
                let spin = t * 1.35 + prop.id as f32 * 0.9;
                let glow = if prop.charge > 0.1 {
                    0.72 + 0.25 * (t * 10.0).sin()
                } else {
                    0.35
                };
                let (prism_tint, halo_rgb) = match biome {
                    BiomeKind::HighlandRuins => ([0.76, 1.04, 0.92, 0.84], [0.40, 0.96, 0.84]),
                    BiomeKind::AutumnSanctuary => ([1.04, 0.94, 0.74, 0.84], [0.96, 0.84, 0.44]),
                    BiomeKind::DesertOasis => ([1.02, 0.98, 0.78, 0.84], [0.94, 0.90, 0.48]),
                    BiomeKind::FrostTundra => ([0.76, 0.96, 1.12, 0.84], [0.46, 0.92, 1.0]),
                    BiomeKind::MidnightCrypt | BiomeKind::ObsidianCitadel => {
                        ([0.82, 0.98, 1.0, 0.84], [0.42, 0.94, 1.0])
                    }
                };
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.72, 0.62, 0.62));
                self.prism_insts.push(PropInstance {
                    pos_scale: [prop.x, 0.62 + bob, prop.y, 1.05],
                    rot_emissive: [0.14, spin, 0.0, glow],
                    tint: prism_tint,
                    scale_xyz: [1.0, 1.15, 1.0, 0.0],
                });
                self.glow_insts.push(make_glow_halo(
                    prop.x,
                    0.66 + bob,
                    prop.y,
                    1.65 + prop.charge.clamp(0.0, 1.5) * 0.75,
                    [
                        halo_rgb[0],
                        halo_rgb[1],
                        halo_rgb[2],
                        0.28 + prop.charge.clamp(0.0, 1.5) * 0.26,
                    ],
                    0.60,
                    0.45,
                ));
            }
            PropKind::ShieldMonolith => {
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.94, 0.84, 0.80));
                self.pillar_opaque_insts.push(PropInstance {
                    pos_scale: [prop.x, 0.0, prop.y, 1.0],
                    rot_emissive: [0.0, (prop.id as f32) * 0.5, 0.0, 0.45],
                    tint: [0.76, 0.46, 1.0, 1.0],
                    scale_xyz: [1.0, 1.05, 1.0, 0.0],
                });
                self.glow_insts.push(make_glow_halo(
                    prop.x,
                    0.95,
                    prop.y,
                    1.65,
                    [0.78, 0.42, 1.0, 0.28],
                    0.45,
                    0.3,
                ));
            }
            PropKind::MagmaMine => {
                let pulse = 0.82 + 0.18 * (t * 10.0 + prop.id as f32).sin();
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.92, 0.78, 0.84));
                self.bb_blend.push(make_flat_xz(
                    prop.x,
                    0.036,
                    prop.y,
                    2.35,
                    2.35,
                    t * 1.8,
                    SpriteId::RingCircle,
                    [1.0, 0.36, 0.12, 0.78 * pulse],
                    true,
                ));
                self.char_insts[CharModel::MagmaMine as usize].push(PropInstance {
                    pos_scale: [prop.x, 0.0, prop.y, 1.0],
                    rot_emissive: [0.0, (prop.id as f32) * 0.7 + t * 0.9, 0.0, 0.86],
                    tint: [1.0, 0.96, 0.92, 1.0],
                    scale_xyz: [1.04 * (0.96 + 0.06 * pulse), 1.0 + 0.10 * pulse, 1.04 * (0.96 + 0.06 * pulse), 0.0],
                });
                self.glow_insts.push(make_glow_torch(
                    prop.x,
                    0.42,
                    prop.y,
                    2.15 * pulse,
                    [1.0, 0.44, 0.12, 0.64 * pulse],
                ));
                self.glow_insts.push(make_glow_pool(
                    prop.x,
                    0.038,
                    prop.y,
                    2.65,
                    [1.0, 0.36, 0.10, 0.34 * pulse],
                    0.8,
                ));
            }
            PropKind::TeslaTurret => {
                let bob = 0.04 + 0.04 * (t * 5.2 + prop.id as f32).sin();
                let pulse = 0.84 + 0.16 * (t * 14.0 + prop.id as f32).sin();
                let yaw = if prop.angle.abs() > 1e-4 {
                    prop.angle
                } else {
                    t * 2.8 + prop.id as f32
                };
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.88, 0.74, 0.78));
                self.bb_blend.push(make_flat_xz(
                    prop.x,
                    0.038,
                    prop.y,
                    1.85,
                    1.85,
                    -t * 2.4,
                    SpriteId::RingCircle,
                    [0.44, 0.94, 1.0, 0.84 * pulse],
                    true,
                ));
                self.char_insts[CharModel::TeslaTurret as usize].push(PropInstance {
                    pos_scale: [prop.x, bob, prop.y, 1.0],
                    rot_emissive: [0.0, yaw, 0.0, 0.88],
                    tint: [0.96, 0.99, 1.0, 1.0],
                    scale_xyz: [1.0, 1.02 + 0.04 * pulse, 1.0, 0.0],
                });
                self.bb_blend.push(make_upright(
                    prop.x,
                    bob + 1.02,
                    prop.y,
                    0.66 * pulse,
                    0.66 * pulse,
                    SpriteId::SparkStar,
                    [1.0, 0.96, 0.42, 0.96],
                    true,
                    true,
                    0.04,
                ));
                self.glow_insts.push(make_glow_halo(
                    prop.x,
                    bob + 0.96,
                    prop.y,
                    2.45,
                    [0.44, 0.94, 1.0, 0.62 * pulse],
                    0.88,
                    0.56,
                ));
                self.glow_insts.push(make_glow_pool(
                    prop.x,
                    0.036,
                    prop.y,
                    2.4,
                    [0.36, 0.88, 1.0, 0.28 * pulse],
                    0.7,
                ));
            }
            PropKind::IceWall => {
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.94, 0.82, 0.68));
                self.pillar_alpha_insts.push(PropInstance {
                    pos_scale: [prop.x, 0.0, prop.y, 1.0],
                    rot_emissive: [0.0, (prop.id as f32) * 0.8, 0.0, 0.35],
                    tint: [0.58, 0.94, 1.0, 0.76],
                    scale_xyz: [1.05, 0.95, 1.05, 0.0],
                });
            }
            PropKind::Brazier => {
                // Honest Iron / Sandstone Fire-Bowl Brazier + crackling 3D FlamePlume!
                let flicker = torch_flicker(t, prop.id);
                let pulse = 0.92 + 0.14 * flicker;
                let (tint, scale) = if biome == BiomeKind::DesertOasis {
                    ([1.25, 0.96, 0.56, 1.0], 1.04)
                } else {
                    ([1.0, 1.0, 1.0, 1.0], 1.0)
                };
                self.bb_blend.push(make_shadow_y(prop.x, gy + 0.015, prop.y, 0.70, 0.60, 0.76));
                self.brazier_insts.push(PropInstance {
                    pos_scale: [prop.x, gy, prop.y, scale],
                    rot_emissive: [0.0, (prop.id as f32) * 0.6, 0.0, 0.15],
                    tint,
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
                self.char_insts[CharModel::FlamePlume as usize].push(PropInstance {
                    pos_scale: [prop.x, gy + 0.55, prop.y, 0.74 * pulse],
                    rot_emissive: [0.05 * flicker, t * 3.2 + prop.id as f32, 0.0, 0.98],
                    tint: [1.0, 0.94, 0.82, 1.0],
                    scale_xyz: [0.96, 1.08 + 0.18 * flicker, 0.96, 0.0],
                });
                self.glow_insts.push(make_glow_torch(
                    prop.x,
                    gy + 0.92,
                    prop.y,
                    2.18 * (0.94 + 0.08 * flicker),
                    [1.0, 0.58, 0.16, 0.46 + 0.08 * flicker],
                ));
                self.glow_insts.push(make_glow_pool(
                    prop.x,
                    gy + 0.028,
                    prop.y,
                    3.6 * (0.95 + 0.06 * flicker),
                    [1.0, 0.48, 0.14, 0.22 + 0.04 * flicker],
                    0.0,
                ));
            }
            PropKind::Campfire => {
                // Honest Stone-Ringed Wood Campfire Hearth (dousable by Ice -> smoking coals; relit by Fire!)
                let is_lit = prop.heat > 0.1;
                let flicker = torch_flicker(t, prop.id);
                let pulse = 0.92 + 0.14 * flicker;
                let stone_tint = if !is_lit {
                    [0.54, 0.58, 0.62, 1.0]
                } else if biome == BiomeKind::FrostTundra {
                    [0.88, 0.96, 1.06, 1.0]
                } else {
                    [0.94, 1.02, 0.90, 1.0]
                };
                self.bb_blend.push(make_shadow_y(prop.x, gy + 0.015, prop.y, 1.02, 0.88, 0.72));
                self.char_insts[CharModel::Campfire as usize].push(PropInstance {
                    pos_scale: [prop.x, gy, prop.y, 1.05],
                    rot_emissive: [0.0, (prop.id as f32) * 0.91, 0.0, if is_lit { 0.08 } else { 0.0 }],
                    tint: stone_tint,
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
                if is_lit {
                    self.char_insts[CharModel::FlamePlume as usize].push(PropInstance {
                        pos_scale: [prop.x, gy + 0.20, prop.y, 0.88 * pulse],
                        rot_emissive: [0.06 * flicker, t * 3.1 + prop.id as f32, -0.04 * flicker, 0.98],
                        tint: [1.0, 0.94, 0.82, 1.0],
                        scale_xyz: [1.02, 1.12 + 0.20 * flicker, 1.02, 0.0],
                    });
                    self.glow_insts.push(make_glow_torch(
                        prop.x,
                        gy + 0.62,
                        prop.y,
                        2.30 * (0.94 + 0.08 * flicker),
                        [1.0, 0.62, 0.20, 0.50 + 0.08 * flicker],
                    ));
                    self.glow_insts.push(make_glow_pool(
                        prop.x,
                        gy + 0.028,
                        prop.y,
                        3.9 * (0.95 + 0.06 * flicker),
                        [1.0, 0.52, 0.16, 0.25 + 0.04 * flicker],
                        0.0,
                    ));
                }
            }
            PropKind::LanternPost => {
                // Honest Carved Stone Pagoda Lantern Post (warm golden glow, never a bonfire!)
                let flicker = torch_flicker(t, prop.id);
                let lantern_tint = if biome == BiomeKind::AutumnSanctuary {
                    [1.08, 0.90, 0.72, 1.0]
                } else {
                    [0.94, 0.98, 0.94, 1.0]
                };
                self.bb_blend.push(make_shadow_y(prop.x, gy + 0.015, prop.y, 0.68, 0.58, 0.76));
                self.char_insts[CharModel::StoneLantern as usize].push(PropInstance {
                    pos_scale: [prop.x, gy, prop.y, 1.0],
                    rot_emissive: [0.0, (prop.id as f32) * 0.785, 0.0, 0.0],
                    tint: lantern_tint,
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
                self.glow_insts.push(make_glow_torch(
                    prop.x,
                    gy + 0.92,
                    prop.y,
                    2.15 * (0.94 + 0.08 * flicker),
                    [1.0, 0.70, 0.26, 0.48 + 0.06 * flicker],
                ));
                self.glow_insts.push(make_glow_pool(
                    prop.x,
                    gy + 0.028,
                    prop.y,
                    3.6 * (0.95 + 0.06 * flicker),
                    [1.0, 0.60, 0.20, 0.22 + 0.04 * flicker],
                    0.0,
                ));
            }
            PropKind::ConduitGrate => {
                // Honest Iron-and-Stone Storm-Grate Bollard (zero flame — Steam & Shock pass right through!)
                self.bb_blend.push(make_shadow_y(prop.x, gy + 0.015, prop.y, 0.86, 0.76, 0.80));
                self.char_insts[CharModel::ConduitGrate as usize].push(PropInstance {
                    pos_scale: [prop.x, gy, prop.y, 1.0],
                    rot_emissive: [0.0, 0.0, 0.0, 0.0],
                    tint: [1.0, 1.0, 1.0, 1.0],
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
            }
            PropKind::ShieldDome => {
                let r = prop.radius.max(1.0);
                let pulse = 0.88 + 0.12 * (t * 6.0).sin();
                let is_tesla = prop.charge > 0.5;
                let ring_col = if is_tesla {
                    [0.44, 0.94, 1.0, 0.94 * pulse]
                } else {
                    [0.86, 0.56, 1.0, 0.90 * pulse]
                };
                self.bb_blend.push(make_flat_xz(
                    prop.x,
                    0.035,
                    prop.y,
                    r * 2.04,
                    r * 2.04,
                    t * if is_tesla { 2.0 } else { 0.6 },
                    SpriteId::RingCircle,
                    ring_col,
                    true,
                ));
                self.dome_insts.push(PropInstance {
                    pos_scale: [prop.x, 0.0, prop.y, 1.0],
                    rot_emissive: [
                        0.0,
                        t * if is_tesla { 1.6 } else { 0.4 },
                        0.0,
                        if is_tesla { 0.95 } else { 0.85 },
                    ],
                    tint: if is_tesla {
                        [0.42, 0.92, 1.0, 0.34 * pulse]
                    } else {
                        [0.72, 0.36, 1.0, 0.34 * pulse]
                    },
                    scale_xyz: [r, r * 0.78, r, 0.0],
                });
                if is_tesla {
                    let bob = 0.65 + 0.12 * (t * 5.0 + prop.id as f32).sin();
                    self.prism_insts.push(PropInstance {
                        pos_scale: [prop.x, bob, prop.y, 1.15],
                        rot_emissive: [0.18, t * 4.2, 0.0, 0.98],
                        tint: [1.0, 0.96, 0.42, 0.92],
                        scale_xyz: [1.0, 1.35, 1.0, 0.0],
                    });
                    self.glow_insts.push(make_glow_halo(
                        prop.x,
                        bob,
                        prop.y,
                        2.5,
                        [0.44, 0.94, 1.0, 0.62 * pulse],
                        0.88,
                        0.60,
                    ));
                }
                self.glow_insts.push(make_glow_pool(
                    prop.x,
                    0.038,
                    prop.y,
                    r * 2.6,
                    if is_tesla {
                        [0.42, 0.94, 1.0, 0.34 * pulse]
                    } else {
                        [0.76, 0.38, 1.0, 0.26 * pulse]
                    },
                    0.75,
                ));
            }
            PropKind::MoltenBell => {
                let r = prop.radius.max(1.0);
                let heat = prop.heat.clamp(0.2, 1.5);
                let pulse = 0.84 + 0.16 * (t * (8.0 + heat * 6.0)).sin();
                self.bb_blend.push(make_flat_xz(
                    prop.x,
                    0.035,
                    prop.y,
                    r * 2.05,
                    r * 2.05,
                    -t * 0.8,
                    SpriteId::RingCircle,
                    [1.0, 0.78, 0.24, 0.92 * pulse],
                    true,
                ));
                self.dome_insts.push(PropInstance {
                    pos_scale: [prop.x, 0.0, prop.y, 1.0],
                    rot_emissive: [0.0, -t * 0.5, 0.0, 0.95],
                    tint: [1.0, 0.48, 0.14, 0.42 * pulse],
                    scale_xyz: [r, r * 0.86, r, 0.0],
                });
                self.bb_cutout.push(make_upright(
                    prop.x,
                    0.0,
                    prop.y,
                    1.05,
                    1.05,
                    SpriteId::PropMoltenBell,
                    [1.0, 0.96, 0.88, 1.0],
                    true,
                    false,
                    0.25,
                ));
                self.glow_insts.push(make_glow_torch(
                    prop.x,
                    0.75,
                    prop.y,
                    r * 2.5,
                    [1.0, 0.50, 0.14, 0.52 * pulse],
                ));
                self.glow_insts.push(make_glow_pool(
                    prop.x,
                    0.038,
                    prop.y,
                    r * 3.1,
                    [1.0, 0.44, 0.10, 0.30 * pulse],
                    0.45,
                ));
            }
            PropKind::BonePile => {
                // Sculpted low-poly 3D skull + crossed femurs (replaces flat 2D PropBonePile!)
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.78, 0.64, 0.72));
                self.char_insts[CharModel::BonePile as usize].push(PropInstance {
                    pos_scale: [prop.x, 0.0, prop.y, 1.05],
                    rot_emissive: [0.0, (prop.id as f32) * 1.13, 0.0, 0.0],
                    tint: [1.0, 1.0, 1.0, 1.0],
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
            }
            PropKind::RelicPickup => {
                // Sculpted spinning 3D gilded RelicOrb crystal (replaces flat 2D PropRelicPickup!)
                let bob = 0.24 + (t * 4.0 + prop.id as f32).sin() * 0.10;
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.70, 0.56, 0.65));
                self.bb_blend.push(make_flat_xz(
                    prop.x,
                    0.03,
                    prop.y,
                    1.15,
                    1.15,
                    t * 1.2,
                    SpriteId::SoftGlow,
                    [1.0, 0.84, 0.36, 0.45],
                    true,
                ));
                self.char_insts[CharModel::RelicOrb as usize].push(PropInstance {
                    pos_scale: [prop.x, bob, prop.y, 1.08],
                    rot_emissive: [0.0, t * 2.2 + prop.id as f32, 0.0, 0.35],
                    tint: [1.0, 0.98, 0.92, 1.0],
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
                self.glow_insts.push(make_glow_halo(
                    prop.x,
                    bob + 0.45,
                    prop.y,
                    1.75,
                    [1.0, 0.84, 0.34, 0.42],
                    0.65,
                    0.45,
                ));
            }
            PropKind::CursedAltarProp => {
                // Sculpted 3D Relic Altar pedestal with hovering blood-ruby crystal, biome-harmonized stone!
                let altar_tint = match biome {
                    BiomeKind::HighlandRuins => [0.92, 1.04, 0.92, 1.0],
                    BiomeKind::AutumnSanctuary => [1.08, 0.96, 0.86, 1.0],
                    BiomeKind::DesertOasis => [1.16, 0.98, 0.80, 1.0],
                    BiomeKind::FrostTundra => [0.88, 0.98, 1.12, 1.0],
                    BiomeKind::MidnightCrypt | BiomeKind::ObsidianCitadel => [1.0, 1.0, 1.0, 1.0],
                };
                self.bb_blend.push(make_shadow(prop.x, prop.y, 1.15, 0.96, 0.82));
                let pulse = 0.78 + 0.22 * (t * 4.2 + prop.id as f32).sin();
                self.char_insts[CharModel::CursedAltar as usize].push(PropInstance {
                    pos_scale: [prop.x, 0.0, prop.y, 1.0],
                    rot_emissive: [0.0, t * 0.45 + prop.id as f32, 0.0, 0.12 * pulse],
                    tint: altar_tint,
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
                self.glow_insts.push(make_glow_halo(
                    prop.x,
                    1.18,
                    prop.y,
                    1.85,
                    [1.0, 0.24, 0.38, 0.52 * pulse],
                    0.82,
                    0.50,
                ));
                self.glow_insts.push(make_glow_pool(
                    prop.x,
                    0.04,
                    prop.y,
                    2.1,
                    [0.95, 0.16, 0.32, 0.34 * pulse],
                    0.70,
                ));
            }
        }
    }

    fn push_player_3d(
        &mut self,
        p: &PlayerSnapshot,
        gy: f32,
        wading: bool,
        focus_xz: Vec2,
        t: f32,
        dt: f32,
    ) {
        if (p.x - focus_xz.x).abs() > 19.0 || (p.y - focus_xz.y).abs() > 19.0 {
            return;
        }

        let aim_len_sq = p.aim_x * p.aim_x + p.aim_y * p.aim_y;
        let vel_len_sq = p.vx * p.vx + p.vy * p.vy;
        let speed = vel_len_sq.sqrt();
        let target_upper_yaw = if aim_len_sq > 0.02 {
            p.aim_x.atan2(p.aim_y)
        } else if vel_len_sq > 0.04 {
            p.vx.atan2(p.vy)
        } else if p.facing_left {
            -std::f32::consts::FRAC_PI_2
        } else {
            std::f32::consts::FRAC_PI_2
        };
        let yaw_alpha = 1.0 - (-20.0 * dt).exp();
        let upper_yaw = match self.player_yaw.get_mut(&p.id) {
            Some(cur) => {
                *cur = lerp_angle(*cur, target_upper_yaw, yaw_alpha);
                *cur
            }
            None => {
                self.player_yaw.insert(p.id, target_upper_yaw);
                target_upper_yaw
            }
        };

        // Decoupled lower-body stride orientation (clamped ±100° from upper torso; backpedals cleanly!)
        const MAX_TORSO_TWIST: f32 = 100.0_f32 * (std::f32::consts::PI / 180.0);
        let (target_leg_yaw, stride_dir) = if p.alive && p.self_frozen <= 0.05 && speed > 0.35 {
            let walk_yaw = p.vx.atan2(p.vy);
            let raw_delta = angle_diff(upper_yaw, walk_yaw);
            if raw_delta.abs() > MAX_TORSO_TWIST {
                // Walking nearly opposite aim: pivot legs into aim hemisphere & backpedal!
                let flipped_delta = angle_diff(upper_yaw, walk_yaw + std::f32::consts::PI)
                    .clamp(-MAX_TORSO_TWIST, MAX_TORSO_TWIST);
                (upper_yaw + flipped_delta, -1.0_f32)
            } else {
                (walk_yaw, 1.0_f32)
            }
        } else {
            (upper_yaw, 1.0_f32)
        };
        let leg_alpha = 1.0 - (-16.0 * dt).exp();
        let leg_yaw = match self.player_leg_yaw.get_mut(&p.id) {
            Some(cur) => {
                let next = lerp_angle(*cur, target_leg_yaw, leg_alpha);
                let clamped =
                    upper_yaw + angle_diff(upper_yaw, next).clamp(-MAX_TORSO_TWIST, MAX_TORSO_TWIST);
                *cur = clamped;
                clamped
            }
            None => {
                self.player_leg_yaw.insert(p.id, target_leg_yaw);
                target_leg_yaw
            }
        };

        // Detect CastHeal cooldown jump for soft emerald healing pulse ring + HDR glow
        let heal_pulse_timer = {
            let entry = self.player_heal_fx.entry(p.id).or_insert((p.heal_cd, 0.0));
            if p.heal_cd > entry.0 + 0.5 {
                entry.1 = 0.65;
            } else {
                entry.1 = (entry.1 - dt.max(0.0)).max(0.0);
            }
            entry.0 = p.heal_cd;
            entry.1
        };

        let (pri_u8, _) = p.robe.palette();
        let mut status_mul = [1.0_f32, 1.0, 1.0];
        if p.status_frozen > 0.05 {
            status_mul = [0.68, 0.94, 1.0];
        } else if p.status_burn > 0.05 {
            status_mul = [1.0, 0.74, 0.54];
        } else if p.status_wet > 0.05 {
            status_mul = [0.78, 0.90, 1.0];
        }
        let robe_tint = [
            (pri_u8[0] as f32 / 255.0) * status_mul[0],
            (pri_u8[1] as f32 / 255.0) * status_mul[1],
            (pri_u8[2] as f32 / 255.0) * status_mul[2],
            1.0,
        ];
        let detail_tint = [status_mul[0], status_mul[1], status_mul[2], 1.0];
        let hit_flash = p.hit_flash.clamp(0.0, 1.0);
        let invuln_blink = if p.alive && p.invuln_timer > 0.01 {
            0.5 + 0.5 * (t * 34.0 + p.id as f32).sin()
        } else {
            0.0
        };
        let effective_flash = hit_flash.max(invuln_blink * 0.68);
        let invuln_emissive = invuln_blink * 0.42;

        let moving = p.alive && p.self_frozen <= 0.05 && vel_len_sq > 0.06;
        let stride_phase = t * 11.0 + p.id as f32 * 1.7;
        let stride_s = if moving { stride_phase.sin() * stride_dir } else { 0.0 };
        let stride_bob = if moving {
            (2.0 * stride_phase).sin().abs() * 0.042
        } else {
            0.0
        };
        let pitch_x = if !p.alive {
            std::f32::consts::FRAC_PI_2
        } else if hit_flash > 0.05 {
            -0.14 * hit_flash
        } else if p.channeling.is_some() {
            0.08
        } else if moving {
            0.10 * stride_dir
        } else {
            0.0
        };
        let base_y = gy + if !p.alive { 0.16 } else { stride_bob };

        let leg_fwd_x = leg_yaw.sin();
        let leg_fwd_z = leg_yaw.cos();
        let leg_left_x = leg_yaw.cos();
        let leg_left_z = -leg_yaw.sin();

        self.bb_blend.push(make_shadow_y(
            p.x,
            gy + 0.015,
            p.y,
            if p.alive { 0.80 } else { 1.05 },
            if p.alive { 0.62 } else { 0.85 },
            if wading { 0.42 } else { 0.88 },
        ));

        // Subtle expanding water ripples around wading wizard boots on unfrozen shallow water
        if wading && p.self_frozen <= 0.05 {
            let ripple_rate = 1.15 + speed.min(5.0) * 0.35;
            for k in 0..2 {
                let phase = (t * ripple_rate + p.id as f32 * 0.37 + k as f32 * 0.5).fract();
                let ring_d = 0.58 + phase * (0.62 + speed.min(4.0) * 0.10);
                let alpha = (1.0 - phase) * (0.42 + speed.min(4.0) * 0.07);
                self.bb_blend.push(make_flat_xz(
                    p.x,
                    WATER_Y + 0.018 + k as f32 * 0.002,
                    p.y,
                    ring_d,
                    ring_d,
                    0.0,
                    SpriteId::RingCircle,
                    [0.78, 0.94, 1.0, alpha],
                    false,
                ));
            }
        }

        // Crisp post-hit invulnerability protective shimmer ring
        if invuln_blink > 0.01 {
            self.bb_blend.push(make_flat_xz(
                p.x,
                0.044,
                p.y,
                1.24 + 0.14 * invuln_blink,
                1.24 + 0.14 * invuln_blink,
                -t * 5.0,
                SpriteId::RingCircle,
                [0.86, 0.96, 1.0, 0.58 * invuln_blink],
                true,
            ));
        }

        // Brief soft emerald healing pulse ring + HDR glow around the wizard on Mend
        if heal_pulse_timer > 0.001 {
            let hfrac = (heal_pulse_timer / 0.65).clamp(0.0, 1.0);
            let expand = 1.0 - hfrac;
            let ring_d = 1.15 + expand * 2.35;
            self.bb_blend.push(make_flat_xz(
                p.x,
                0.046,
                p.y,
                ring_d,
                ring_d,
                t * 2.6,
                SpriteId::RingCircle,
                [0.24, 1.0, 0.58, 0.88 * hfrac],
                true,
            ));
            self.glow_insts.push(make_glow_halo(
                p.x,
                0.78 + expand * 0.35,
                p.y,
                2.15 + expand * 0.9,
                [0.24, 1.0, 0.58, 0.60 * hfrac],
                0.78,
                0.42,
            ));
            self.glow_insts.push(make_glow_pool(
                p.x,
                0.042,
                p.y,
                2.8 + expand * 1.4,
                [0.22, 1.0, 0.54, 0.36 * hfrac],
                0.65,
            ));
        }

        if let Some(ward_el) = p.ward_element {
            let [wr, wg, wb] = ward_el.rgb();
            let pulse = 0.75 + 0.25 * (t * 8.0).sin();
            self.bb_blend.push(make_flat_xz(
                p.x,
                0.04,
                p.y,
                1.35,
                1.35,
                t * 1.4,
                SpriteId::RingCircle,
                [
                    wr as f32 / 255.0,
                    wg as f32 / 255.0,
                    wb as f32 / 255.0,
                    0.78 * pulse,
                ],
                true,
            ));
        }

        let (hat_model, hat_uses_robe, hat_emissive) = match p.hat {
            WizardHat::PointedHood => (CharModel::HatPointedHood, true, 0.0),
            WizardHat::TinBucket => (CharModel::HatTinBucket, false, 0.0),
            WizardHat::SparkCrown => (CharModel::HatSparkCrown, false, 0.45),
            WizardHat::PlagueBeak => (CharModel::HatPlagueBeak, false, 0.0),
            WizardHat::JesterCowl => (CharModel::HatJesterCowl, true, 0.0),
        };
        let wiz_scale = if p.self_frozen > 0.05 { 0.90 } else { 1.02 };

        self.char_insts[CharModel::WizardRobe as usize].push(PropInstance {
            pos_scale: [p.x, base_y, p.y, wiz_scale],
            rot_emissive: [pitch_x, upper_yaw, 0.0, invuln_emissive],
            tint: robe_tint,
            scale_xyz: [1.0, 1.0, 1.0, effective_flash],
        });
        self.char_insts[CharModel::WizardDetails as usize].push(PropInstance {
            pos_scale: [p.x, base_y, p.y, wiz_scale],
            rot_emissive: [pitch_x, upper_yaw, 0.0, invuln_emissive],
            tint: detail_tint,
            scale_xyz: [1.0, 1.0, 1.0, effective_flash],
        });
        self.char_insts[hat_model as usize].push(PropInstance {
            pos_scale: [p.x, base_y, p.y, wiz_scale],
            rot_emissive: [pitch_x, upper_yaw, 0.0, (hat_emissive + invuln_emissive).min(1.0)],
            tint: if hat_uses_robe { robe_tint } else { detail_tint },
            scale_xyz: [1.0, 1.0, 1.0, effective_flash],
        });

        // Articulated Left & Right 3D Boots striding along `leg_yaw` (decoupled from upper aim!)
        if p.alive {
            let side_off = 0.13 * wiz_scale;
            let stride_len = 0.19 * wiz_scale;
            let idle_fwd = 0.04 * wiz_scale;
            for &(side_sign, s_val) in &[(1.0_f32, stride_s), (-1.0_f32, -stride_s)] {
                let fwd_disp = if moving { stride_len * s_val } else { idle_fwd };
                let bx = p.x + leg_left_x * (side_sign * side_off) + leg_fwd_x * fwd_disp;
                let bz = p.y + leg_left_z * (side_sign * side_off) + leg_fwd_z * fwd_disp;
                let by = gy + if moving {
                    0.095 * s_val.max(0.0) + 0.045 * (-s_val).max(0.0)
                } else {
                    0.0
                };
                let bpitch = if moving { -0.36 * s_val } else { 0.0 };
                self.char_insts[CharModel::WizardBoot as usize].push(PropInstance {
                    pos_scale: [bx, by, bz, wiz_scale],
                    rot_emissive: [bpitch, leg_yaw, 0.0, invuln_emissive],
                    tint: detail_tint,
                    scale_xyz: [1.0, 1.0, 1.0, effective_flash],
                });
            }
        }

        // Articulated Counter-Swinging 3D Oak Staff pivoted at the wizard's right hand (`-0.31, 0.50, 0.22`) along `upper_yaw`!
        let staff_pitch = if !p.alive {
            std::f32::consts::FRAC_PI_2
        } else if p.channeling.is_some() {
            0.46
        } else if moving {
            0.24 * stride_s + 0.14
        } else {
            0.08
        };
        let (hx_off, hz_off) = rotate_xz_yaw(-0.31 * wiz_scale, 0.22 * wiz_scale, upper_yaw);
        let hand_x = p.x + hx_off;
        let hand_y = if !p.alive {
            0.14
        } else {
            base_y + 0.50 * wiz_scale
        };
        let hand_z = p.y + hz_off;
        self.char_insts[CharModel::WizardStaff as usize].push(PropInstance {
            pos_scale: [hand_x, hand_y, hand_z, wiz_scale],
            rot_emissive: [staff_pitch, upper_yaw, 0.0, invuln_emissive],
            tint: detail_tint,
            scale_xyz: [1.0, 1.0, 1.0, effective_flash],
        });

        if p.self_frozen > 0.05 {
            self.ice_cube_insts.push(PropInstance {
                pos_scale: [p.x, 0.0, p.y, 1.04],
                rot_emissive: [0.0, upper_yaw, 0.0, 0.45],
                tint: [0.74, 0.96, 1.0, 0.56],
                scale_xyz: [1.0, 1.15, 1.0, 0.0],
            });
        } else if p.alive {
            let tip_ly = 0.55 * wiz_scale;
            let tip_lz = 0.12 * wiz_scale;
            let tip_y1 = tip_ly * staff_pitch.cos() - tip_lz * staff_pitch.sin();
            let tip_z1 = tip_ly * staff_pitch.sin() + tip_lz * staff_pitch.cos();
            let (tx_off, tz_off) = rotate_xz_yaw(0.0, tip_z1, upper_yaw);
            let staff_x = hand_x + tx_off;
            let staff_y = hand_y + tip_y1;
            let staff_z = hand_z + tz_off;
            let pulse = 0.92 + 0.08 * (t * 8.5 + p.id as f32).sin();
            if let Some((col, boost)) = wizard_magic_glow(&p.queue, p.channeling) {
                let q_sz = 0.68 + boost * 0.28;
                self.glow_insts.push(make_glow_halo(
                    staff_x,
                    staff_y,
                    staff_z,
                    q_sz * pulse,
                    [col[0], col[1], col[2], (0.24 + boost * 0.10) * pulse],
                    0.65,
                    0.18,
                ));
                self.glow_insts.push(make_glow_pool(
                    p.x,
                    0.032,
                    p.y,
                    1.75 + boost * 0.40,
                    [col[0], col[1], col[2], (0.12 + boost * 0.05) * pulse],
                    0.0,
                ));
            } else {
                self.glow_insts.push(make_glow_halo(
                    staff_x,
                    staff_y,
                    staff_z,
                    0.62,
                    [0.72, 0.94, 1.0, 0.16 * pulse],
                    0.45,
                    0.0,
                ));
            }
        }
    }

    fn push_enemy_3d(
        &mut self,
        e: &EnemySnapshot,
        snap: &WorldSnapshot,
        gy: f32,
        focus_xz: Vec2,
        t: f32,
        dt: f32,
    ) {
        if e.hp <= 0.0 && e.kind != EnemyKind::TrainingDummy {
            return;
        }
        if (e.x - focus_xz.x).abs() > 19.0 || (e.y - focus_xz.y).abs() > 19.0 {
            return;
        }

        let vel_len_sq = e.vx * e.vx + e.vy * e.vy;
        let face_len_sq = e.facing_x * e.facing_x + e.facing_y * e.facing_y;
        let target_yaw = if e.kind == EnemyKind::TrainingDummy {
            0.18
        } else if face_len_sq > 0.02 {
            e.facing_x.atan2(e.facing_y)
        } else if vel_len_sq > 0.04 {
            e.vx.atan2(e.vy)
        } else {
            0.0
        };
        let yaw_alpha = 1.0 - (-14.0 * dt).exp();
        let yaw = match self.enemy_yaw.get_mut(&e.id) {
            Some(cur) => {
                *cur = lerp_angle(*cur, target_yaw, yaw_alpha);
                *cur
            }
            None => {
                self.enemy_yaw.insert(e.id, target_yaw);
                target_yaw
            }
        };

        let moving = vel_len_sq > 0.08;
        let phase_seed = e.id as f32 * 1.73;
        let is_boss = e.kind == EnemyKind::ReliquaryLich;
        let hit_flash = e.hit_flash.clamp(0.0, 1.0);

        let (model, scale, y_lift, pitch_x, sh_w, sh_h, stride_hz) = match e.kind {
            EnemyKind::Skeleton => {
                let ph = t * 10.5 + phase_seed;
                let step = if moving { (2.0 * ph).sin().abs() * 0.035 } else { 0.0 };
                let p_x = if hit_flash > 0.05 { -0.15 * hit_flash } else if moving { 0.08 } else { 0.0 };
                (CharModel::Skeleton, 1.04, step, p_x, 0.80, 0.60, 10.5_f32)
            }
            EnemyKind::OilGoblin => {
                let ph = t * 13.0 + phase_seed;
                let step = if moving { (2.0 * ph).sin().abs() * 0.04 } else { 0.0 };
                let p_x = if hit_flash > 0.05 { -0.15 * hit_flash } else if moving { 0.10 } else { 0.0 };
                (CharModel::OilGoblin, 0.96, step, p_x, 0.76, 0.58, 13.0_f32)
            }
            EnemyKind::DreadKnight => {
                let ph = t * 6.5 + phase_seed;
                let step = if moving { (2.0 * ph).sin().abs() * 0.03 } else { 0.0 };
                let p_x = if hit_flash > 0.05 { -0.10 * hit_flash } else if moving { 0.07 } else { 0.0 };
                (CharModel::DreadKnight, 1.18, step, p_x, 1.06, 0.80, 6.5_f32)
            }
            EnemyKind::Necromancer => {
                let hover = 0.06 + 0.045 * (t * 2.8 + phase_seed).sin();
                let p_x = if hit_flash > 0.05 {
                    -0.12 * hit_flash
                } else if e.channeling_raise.is_some() {
                    0.08
                } else {
                    0.0
                };
                (CharModel::Necromancer, 1.06, hover, p_x, 0.82, 0.62, 0.0)
            }
            EnemyKind::FrostWraith => {
                let hover = 0.22 + 0.08 * (t * 3.5 + phase_seed).sin();
                let p_x = if hit_flash > 0.05 { -0.12 * hit_flash } else if moving { 0.10 } else { 0.0 };
                (CharModel::FrostWraith, 1.08, hover, p_x, 0.74, 0.56, 0.0)
            }
            EnemyKind::ReliquaryLich => {
                let hover = 0.20 + 0.08 * (t * 2.4).sin();
                let p_x = if hit_flash > 0.05 { -0.12 * hit_flash } else { 0.0 };
                (CharModel::ReliquaryLich, 1.68, hover, p_x, 1.48, 1.12, 0.0)
            }
            EnemyKind::TrainingDummy => {
                let wobble = if hit_flash > 0.01 { -(t * 36.0).sin() * 0.22 * hit_flash } else { 0.0 };
                (CharModel::TrainingDummy, 1.02, 0.0, wobble, 0.78, 0.60, 0.0)
            }
            EnemyKind::FriendlySkull => {
                let hover = 0.36 + 0.08 * (t * 5.0 + phase_seed).sin();
                (CharModel::FriendlySkull, 0.92, hover, 0.0, 0.56, 0.44, 0.0)
            }
        };

        self.bb_blend.push(make_shadow_y(e.x, gy + 0.015, e.y, sh_w, sh_h, 0.88));
        let y_lift = y_lift + gy;

        if e.kind == EnemyKind::Necromancer {
            let (ox, oz) = rotate_xz_yaw(-0.33 * scale, 0.25 * scale, yaw);
            let pulse = 0.82 + 0.18 * (t * 7.5 + phase_seed).sin();
            self.glow_insts.push(make_glow_halo(
                e.x + ox,
                y_lift + 1.34 * scale,
                e.y + oz,
                if e.channeling_raise.is_some() { 1.85 } else { 1.15 },
                [
                    0.82,
                    0.40,
                    1.0,
                    (if e.channeling_raise.is_some() { 0.68 } else { 0.38 }) * pulse,
                ],
                0.80,
                0.25,
            ));
            if e.channeling_raise.is_some() {
                self.bb_blend.push(make_flat_xz(
                    e.x,
                    0.036,
                    e.y,
                    1.45,
                    1.45,
                    t * 2.2,
                    SpriteId::RingCircle,
                    [0.34, 0.98, 0.58, 0.85 * pulse],
                    true,
                ));
                self.glow_insts.push(make_glow_pool(
                    e.x,
                    0.038,
                    e.y,
                    2.0,
                    [0.32, 0.96, 0.56, 0.28 * pulse],
                    0.65,
                ));
            }
        }

        if e.kind == EnemyKind::OilGoblin {
            let (jx, jz) = rotate_xz_yaw(0.0, 0.29 * scale, yaw);
            let fsp = if (((t * 10.0) as u32) ^ e.id) & 1 == 0 {
                SpriteId::OverlayFire0
            } else {
                SpriteId::OverlayFire1
            };
            self.bb_blend.push(make_upright(
                e.x + jx,
                y_lift + 0.64 * scale,
                e.y + jz,
                0.34,
                0.38,
                fsp,
                [1.0, 0.86, 0.44, 0.95],
                true,
                true,
                0.08,
            ));
            self.glow_insts.push(make_glow_torch(
                e.x + jx,
                y_lift + 0.78 * scale,
                e.y + jz,
                1.15,
                [1.0, 0.56, 0.16, 0.44],
            ));
        }

        if e.kind == EnemyKind::FriendlySkull {
            let fsp = if (((t * 12.0) as u32) ^ e.id) & 1 == 0 {
                SpriteId::OverlayFire0
            } else {
                SpriteId::OverlayFire1
            };
            self.bb_blend.push(make_upright(
                e.x,
                y_lift + 0.22,
                e.y - 0.04,
                0.56,
                0.62,
                fsp,
                [1.0, 0.80, 0.36, 0.82],
                true,
                true,
                0.08,
            ));
            self.glow_insts.push(make_glow_torch(
                e.x,
                y_lift + 0.36,
                e.y,
                1.35,
                [1.0, 0.62, 0.20, 0.42],
            ));
        }

        if e.ward_active {
            let pulse = 0.78 + 0.22 * (t * 7.5).sin();
            self.bb_blend.push(make_flat_xz(
                e.x,
                0.04,
                e.y,
                scale * 1.45,
                scale * 1.45,
                t * 1.2,
                SpriteId::RingCircle,
                [0.72, 0.36, 1.0, 0.88 * pulse],
                true,
            ));

            if is_boss {
                for k in 0..3 {
                    let ang = t * 1.85 + k as f32 * (std::f32::consts::TAU / 3.0);
                    let orbit_r = 1.18;
                    let px = e.x + ang.cos() * orbit_r;
                    let pz = e.y + ang.sin() * orbit_r;
                    let py = 1.42 + (t * 3.6 + k as f32 * 2.1).sin() * 0.14;
                    self.prism_insts.push(PropInstance {
                        pos_scale: [px, py, pz, 0.68],
                        rot_emissive: [0.20, -ang * 2.0, 0.0, 0.96],
                        tint: [0.46, 1.0, 0.74, 0.90],
                        scale_xyz: [1.0, 1.35, 1.0, 0.0],
                    });
                    self.glow_insts.push(make_glow_halo(
                        px,
                        py,
                        pz,
                        1.25,
                        [0.42, 0.98, 0.72, 0.52 * pulse],
                        0.82,
                        0.30,
                    ));
                }
            }
        }

        if let Some(bone_id) = e.channeling_raise {
            if let Some(bone) = snap.props.iter().find(|pr| pr.id == bone_id) {
                self.tethers.push((
                    Vec3::new(e.x, 0.95, e.y),
                    Vec3::new(bone.x, 0.18, bone.y),
                ));
            }
        }

        let mut tint = [1.0f32; 4];
        if e.status_frozen > 0.05 {
            tint = [0.64, 0.92, 1.0, 1.0];
        } else if e.status_burn > 0.05 {
            tint = [1.0, 0.72, 0.52, 1.0];
        } else if e.status_wet > 0.05 {
            tint = [0.76, 0.88, 1.0, 1.0];
        }

        let mut extra_emissive = match e.kind {
            EnemyKind::FrostWraith => 0.16,
            EnemyKind::FriendlySkull => 0.22,
            EnemyKind::ReliquaryLich => 0.10,
            _ => 0.0,
        };

        // Crisp unmistakable telegraphed melee windup (0.0 -> 1.0): anticipation rear-up, swell & pulsing amber-crimson glow!
        let windup = e.melee_windup.clamp(0.0, 1.0);
        let mut final_y_lift = y_lift;
        let mut final_pitch = pitch_x;
        let mut body_scale_xyz = [1.0_f32, 1.0, 1.0, hit_flash];
        if windup > 0.01 {
            let wpulse = 0.72 + 0.28 * (t * 28.0 + phase_seed).sin();
            let blend = (windup * 0.78 * wpulse).clamp(0.0, 0.88);
            tint[0] = tint[0] + (1.0 - tint[0]) * blend;
            tint[1] = tint[1] + (0.28 - tint[1]) * blend;
            tint[2] = tint[2] + (0.10 - tint[2]) * blend;
            extra_emissive = (extra_emissive + 0.68 * windup * wpulse).min(0.98);
            // Slight rear-back + height lift + scale swell peaking right before strike
            final_y_lift += 0.09 * windup;
            final_pitch += -0.26 * windup;
            let swell = 1.0 + 0.14 * windup;
            body_scale_xyz[0] = swell;
            body_scale_xyz[1] = 1.0 + 0.12 * windup;
            body_scale_xyz[2] = swell;

            let strike_fx = e.x + yaw.sin() * (0.42 * scale);
            let strike_fz = e.y + yaw.cos() * (0.42 * scale);
            let tele_d = scale * (1.18 + 0.36 * windup);
            self.bb_blend.push(make_flat_xz(
                strike_fx,
                0.044,
                strike_fz,
                tele_d,
                tele_d,
                t * 4.5,
                SpriteId::RingCircle,
                [1.0, 0.28, 0.12, (0.38 + 0.56 * windup) * wpulse],
                true,
            ));
            self.glow_insts.push(make_glow_halo(
                strike_fx,
                final_y_lift + 0.85 * scale,
                strike_fz,
                1.45 * scale * (0.7 + 0.5 * windup),
                [1.0, 0.34, 0.12, 0.54 * windup * wpulse],
                0.82,
                0.35,
            ));
        }

        self.char_insts[model as usize].push(PropInstance {
            pos_scale: [e.x, final_y_lift, e.y, scale],
            rot_emissive: [final_pitch, yaw, 0.0, extra_emissive],
            tint,
            scale_xyz: body_scale_xyz,
        });

        // Articulated hip-pivoted 3D striding legs for walking mobs (Skeleton, OilGoblin, DreadKnight)!
        if let Some((hip_y, hip_sep, leg_scale_xz, leg_scale_y, leg_col)) = match e.kind {
            EnemyKind::Skeleton => Some((0.36, 0.10, 0.72, 1.0, [0.92, 0.89, 0.82])),
            EnemyKind::OilGoblin => Some((0.28, 0.11, 0.92, 0.78, [0.38, 0.62, 0.24])),
            EnemyKind::DreadKnight => Some((0.38, 0.14, 1.24, 1.06, [0.38, 0.42, 0.54])),
            _ => None,
        } {
            let leg_s = if moving { (t * stride_hz + phase_seed).sin() } else { 0.0 };
            let leg_tint = [
                leg_col[0] * tint[0],
                leg_col[1] * tint[1],
                leg_col[2] * tint[2],
                1.0,
            ];
            let left_x = yaw.cos();
            let left_z = -yaw.sin();
            for &(side_sign, swing) in &[(1.0_f32, -0.58 * leg_s), (-1.0_f32, 0.58 * leg_s)] {
                let lx = e.x + left_x * (side_sign * hip_sep * scale);
                let lz = e.y + left_z * (side_sign * hip_sep * scale);
                self.char_insts[CharModel::MobLeg as usize].push(PropInstance {
                    pos_scale: [lx, final_y_lift + hip_y * scale, lz, scale],
                    rot_emissive: [swing, yaw, 0.0, extra_emissive * 0.5],
                    tint: leg_tint,
                    scale_xyz: [leg_scale_xz, leg_scale_y, leg_scale_xz, hit_flash],
                });
            }
        }

        if is_boss {
            let pulse = 0.88 + 0.12 * (t * 5.0).sin();
            self.glow_insts.push(make_glow_halo(
                e.x,
                1.35 + y_lift,
                e.y,
                3.2,
                [0.42, 0.96, 0.72, 0.36 * pulse],
                0.45,
                0.55,
            ));
        }
    }

    fn push_beam_3d(&mut self, beam: &BeamSegment, focus_xz: Vec2, t: f32) {
        if (beam.x1 - focus_xz.x).abs() > 22.0
            && (beam.x2 - focus_xz.x).abs() > 22.0
            && (beam.y1 - focus_xz.y).abs() > 22.0
            && (beam.y2 - focus_xz.y).abs() > 22.0
        {
            return;
        }
        let p1 = Vec3::new(beam.x1, 0.56, beam.y1);
        let p2 = Vec3::new(beam.x2, 0.56, beam.y2);
        let delta = p2 - p1;
        let len = delta.length();
        if len < 0.08 {
            return;
        }
        let dir = delta / len;
        let perp = Vec3::new(-dir.z, 0.0, dir.x);
        let base_w = beam.width.clamp(0.18, 0.65);

        match beam.kind {
            ChannelKind::ShockBeam => {
                let segs = ((len / 0.55).ceil() as usize).clamp(4, 20);
                let step_seed = (t * 24.0).floor();
                let mut prev = p1;
                let mut prev_fork = p1;
                for i in 1..=segs {
                    let frac = i as f32 / segs as f32;
                    let base_pt = p1.lerp(p2, frac);
                    let mut pt = base_pt;
                    let mut fork_pt = base_pt;
                    if i < segs {
                        let jitter = ((i as f32 * 19.7 + step_seed * 7.3).sin()) * 0.34;
                        let jitter2 = ((i as f32 * 31.3 + step_seed * 11.1).cos()) * 0.46;
                        pt += perp * jitter;
                        fork_pt += perp * jitter2;
                    }
                    push_beam_segment_3d(&mut self.bb_blend, prev, pt, base_w * 1.45, [0.38, 0.90, 1.0, 0.62]);
                    push_beam_segment_3d(&mut self.bb_blend, prev, pt, base_w * 0.72, [1.0, 0.94, 0.34, 0.96]);
                    push_beam_segment_3d(&mut self.bb_blend, prev, pt, 0.11, [1.0, 1.0, 0.98, 1.0]);
                    push_beam_segment_3d(&mut self.bb_blend, prev_fork, fork_pt, base_w * 0.42, [0.56, 0.96, 1.0, 0.78]);
                    push_beam_segment_3d(&mut self.bb_blend, prev_fork, fork_pt, 0.06, [1.0, 1.0, 0.95, 0.92]);
                    prev = pt;
                    prev_fork = fork_pt;
                }
                for pt in [p1, p2] {
                    self.bb_blend.push(make_upright(
                        pt.x,
                        pt.y - 0.38,
                        pt.z,
                        0.78,
                        0.78,
                        SpriteId::SparkStar,
                        [1.0, 0.96, 0.45, 0.98],
                        true,
                        true,
                        0.04,
                    ));
                    self.glow_insts.push(make_glow_halo(
                        pt.x,
                        pt.y,
                        pt.z,
                        2.15,
                        [1.0, 0.95, 0.38, 0.64],
                        0.90,
                        0.38,
                    ));
                }
                let mid = (p1 + p2) * 0.5;
                self.glow_insts.push(make_glow_pool(
                    mid.x,
                    0.04,
                    mid.z,
                    3.0,
                    [0.48, 0.92, 1.0, 0.28],
                    0.0,
                ));
            }
            ChannelKind::CryoBeam => {
                push_beam_segment_3d(&mut self.bb_blend, p1, p2, base_w * 1.65, [0.30, 0.84, 1.0, 0.52]);
                push_beam_segment_3d(&mut self.bb_blend, p1, p2, base_w * 0.80, [0.74, 0.97, 1.0, 0.94]);
                push_beam_segment_3d(&mut self.bb_blend, p1, p2, 0.12, [0.98, 1.0, 1.0, 1.0]);
                let segs = ((len / 0.75).ceil() as usize).clamp(3, 14);
                let step_seed = (t * 24.0).floor();
                let mut prev = p1;
                for i in 1..=segs {
                    let frac = i as f32 / segs as f32;
                    let mut pt = p1.lerp(p2, frac);
                    if i < segs {
                        pt += perp * ((i as f32 * 13.1 + step_seed * 4.7).sin() * 0.18);
                    }
                    push_beam_segment_3d(&mut self.bb_blend, prev, pt, 0.08, [0.90, 0.99, 1.0, 0.85]);
                    prev = pt;
                }
                for pt in [p1, (p1 + p2) * 0.5, p2] {
                    self.glow_insts.push(make_glow_halo(
                        pt.x,
                        pt.y,
                        pt.z,
                        1.75,
                        [0.42, 0.94, 1.0, 0.48],
                        0.76,
                        0.25,
                    ));
                }
                let glints = ((len / 0.95) as usize).clamp(2, 12);
                for i in 0..glints {
                    let frac = ((i as f32 / glints as f32) + (t * 2.2).fract()).fract();
                    let pt = p1.lerp(p2, frac);
                    self.bb_blend.push(make_upright(
                        pt.x,
                        pt.y - 0.24,
                        pt.z,
                        0.50,
                        0.50,
                        SpriteId::SparkStar,
                        [0.88, 0.99, 1.0, 0.95],
                        true,
                        true,
                        0.04,
                    ));
                }
            }
            ChannelKind::Flamethrower => {
                push_beam_segment_3d(&mut self.bb_blend, p1, p1.lerp(p2, 0.65), 0.24, [1.0, 0.96, 0.56, 0.82]);
                push_beam_segment_3d(&mut self.bb_blend, p1, p2, 0.52, [1.0, 0.54, 0.14, 0.42]);

                let puffs = ((len / 0.38).ceil() as usize).clamp(6, 20);
                for i in 0..puffs {
                    let frac = i as f32 / puffs.max(1) as f32;
                    let cone_w = 0.12 + frac * 0.85;
                    let wave = (t * 20.0 + i as f32 * 1.9).sin() * cone_w * 0.55;
                    let pt = p1.lerp(p2, frac) + perp * wave;
                    let d = 0.48 + frac * 1.38;
                    let col = if frac < 0.30 {
                        [1.0, 0.96, 0.48, 0.95]
                    } else if frac < 0.68 {
                        [1.0, 0.58, 0.16, 0.88]
                    } else {
                        [0.92, 0.24, 0.10, 0.72]
                    };
                    let sp = if (i + ((t * 14.0) as usize)) & 1 == 0 {
                        SpriteId::OverlayFire0
                    } else {
                        SpriteId::SoftCircle
                    };
                    self.bb_blend.push(make_upright(
                        pt.x,
                        (pt.y - d * 0.38).max(0.05),
                        pt.z,
                        d,
                        d,
                        sp,
                        col,
                        true,
                        true,
                        0.04,
                    ));
                }

                for k in 0..6 {
                    let frac = (k as f32 + 0.35) / 6.0;
                    let pt = p1.lerp(p2, frac);
                    let halo_sz = 1.05 + frac * 2.15;
                    let col = if frac < 0.4 {
                        [1.0, 0.72, 0.22, 0.56]
                    } else {
                        [1.0, 0.42, 0.12, 0.48]
                    };
                    self.glow_insts.push(make_glow_torch(pt.x, 0.56 + frac * 0.18, pt.z, halo_sz, col));
                }
                let mid = p1.lerp(p2, 0.55);
                self.glow_insts.push(make_glow_pool(
                    mid.x,
                    0.04,
                    mid.z,
                    3.6,
                    [1.0, 0.46, 0.12, 0.34],
                    0.0,
                ));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn make_upright(
    x: f32,
    y_base: f32,
    z: f32,
    w: f32,
    h: f32,
    sprite: SpriteId,
    tint: [f32; 4],
    emissive: bool,
    unlit: bool,
    cutoff: f32,
) -> BillboardInstance {
    let mut flags = 0.0;
    if emissive {
        flags += FLAG_EMISSIVE;
    }
    if unlit {
        flags += FLAG_UNLIT;
    }
    BillboardInstance {
        pos_rot: [x, y_base, z, 0.0],
        size_flip: [w, h, 0.0, flags],
        uv_rect: sprite.uv_rect(),
        tint,
        fx_params: [0.0, cutoff, 0.0, 0.0],
    }
}

/// Returns `(surface_y, is_wading_in_water)` for grounded entities:
/// - Unfrozen `TileKind::Water`: drops boots onto the recessed basin floor (`WATER_FLOOR_Y = -0.24`)
///   so wizards/mobs wade ankle-deep in water with ripples instead of floating on top.
/// - Frozen `TileKind::Water` (`TileOverlayKind::Ice`): stands cleanly atop the ice sheet (`WATER_Y + 0.015`).
/// - All other tiles: tracks outdoor ground height smoothly.
#[inline]
fn entity_surface_y(snap: &WorldSnapshot, x: f32, z: f32) -> (f32, bool) {
    let w = snap.map.width as i32;
    let h = snap.map.height as i32;
    let tx = x.floor() as i32;
    let ty = z.floor() as i32;
    if tx >= 0 && ty >= 0 && tx < w && ty < h {
        let idx = (ty * w + tx) as usize;
        if snap.map.tiles.get(idx).copied() == Some(TileKind::Water) {
            let frozen = snap.map.overlays.get(idx).copied() == Some(TileOverlayKind::Ice);
            return if frozen {
                (WATER_Y + 0.015, false)
            } else {
                (WATER_FLOOR_Y, true)
            };
        }
    }
    (ground_height(snap, x, z), false)
}

#[inline]
pub fn make_shadow(x: f32, z: f32, w: f32, h: f32, alpha: f32) -> BillboardInstance {
    make_shadow_y(x, 0.015, z, w, h, alpha)
}

#[inline]
pub fn make_shadow_y(x: f32, y: f32, z: f32, w: f32, h: f32, alpha: f32) -> BillboardInstance {
    BillboardInstance {
        pos_rot: [x, y, z, 0.0],
        size_flip: [w, h, 0.0, FLAG_FLAT_XZ + FLAG_SHADOW],
        uv_rect: SpriteId::ShadowOval.uv_rect(),
        tint: [1.0, 1.0, 1.0, alpha],
        fx_params: [0.0, 0.04, 0.0, 0.0],
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn make_flat_xz(
    x: f32,
    y: f32,
    z: f32,
    w: f32,
    h: f32,
    yaw: f32,
    sprite: SpriteId,
    tint: [f32; 4],
    emissive: bool,
) -> BillboardInstance {
    // Emissive flat XZ decals/rings skip the 12-light + 96-occluder billboard lighting loop!
    let flags = FLAG_FLAT_XZ + if emissive { FLAG_EMISSIVE + FLAG_UNLIT } else { 0.0 };
    BillboardInstance {
        pos_rot: [x, y, z, yaw],
        size_flip: [w, h, 0.0, flags],
        uv_rect: sprite.uv_rect(),
        tint,
        fx_params: [0.0, 0.04, 0.0, 0.0],
    }
}

pub fn push_beam_segment_3d(
    out: &mut Vec<BillboardInstance>,
    p1: Vec3,
    p2: Vec3,
    width: f32,
    color: [f32; 4],
) {
    let dx = p2.x - p1.x;
    let dz = p2.z - p1.z;
    let len = (dx * dx + dz * dz).sqrt();
    if len < 0.04 {
        return;
    }
    let mid = (p1 + p2) * 0.5;
    let rot = dz.atan2(dx);
    out.push(BillboardInstance {
        pos_rot: [mid.x, mid.y, mid.z, rot],
        size_flip: [len, width, 0.0, FLAG_FLAT_XZ + FLAG_EMISSIVE + FLAG_UNLIT],
        uv_rect: SpriteId::WhitePixel.uv_rect(),
        tint: color,
        fx_params: [0.0, 0.04, 0.0, 0.0],
    });
}

#[inline]
pub fn make_glow_halo(
    x: f32,
    y: f32,
    z: f32,
    size: f32,
    color_alpha: [f32; 4],
    core: f32,
    ring: f32,
) -> GlowInstance {
    GlowInstance {
        pos_mode: [x, y, z, 0.0],
        size_core: [size, size, core, ring],
        color_alpha,
    }
}

#[inline]
pub fn make_glow_pool(
    x: f32,
    y: f32,
    z: f32,
    size: f32,
    color_alpha: [f32; 4],
    ring: f32,
) -> GlowInstance {
    GlowInstance {
        pos_mode: [x, y, z, 1.0],
        size_core: [size, size, 0.25, ring],
        color_alpha,
    }
}

#[inline]
pub fn make_glow_torch(x: f32, y: f32, z: f32, size: f32, color_alpha: [f32; 4]) -> GlowInstance {
    GlowInstance {
        pos_mode: [x, y, z, 2.0],
        size_core: [size, size, 0.72, 0.0],
        color_alpha,
    }
}

/// Shortest signed angular delta `(to - from)` in `(-PI, PI]`.
#[inline]
fn angle_diff(from: f32, to: f32) -> f32 {
    let mut diff = (to - from).rem_euclid(std::f32::consts::TAU);
    if diff > std::f32::consts::PI {
        diff -= std::f32::consts::TAU;
    }
    diff
}

/// Shortest-arc angular interpolation for silky 360-degree 3D character/mob turning.
#[inline]
fn lerp_angle(cur: f32, target: f32, alpha: f32) -> f32 {
    cur + angle_diff(cur, target) * alpha
}

/// Rotate local `(lx, lz)` around `+Y` by `yaw` matching `world.wgsl::rotate_euler_yxz`.
#[inline]
fn rotate_xz_yaw(lx: f32, lz: f32, yaw: f32) -> (f32, f32) {
    let cy = yaw.cos();
    let sy = yaw.sin();
    (lx * cy + lz * sy, -lx * sy + lz * cy)
}
