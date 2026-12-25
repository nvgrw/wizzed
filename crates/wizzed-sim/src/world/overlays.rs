use std::collections::VecDeque;

use wizzed_proto::{
    Element, EnemyKind, PlayerId, PropKind, RelicKind, SimEvent, TileKind, TileOverlayKind,
};
use glam::Vec2;

use crate::dungeon::PuzzleTriggerKind;

use super::combat::{AoeBurstSpec, DamageSpec};
use super::tables::{
    OVERLAY_FIRE_ENEMY_DPS, OVERLAY_FIRE_PLAYER_DPS, OVERLAY_GLASS_ENEMY_DPS,
    OVERLAY_SHOCK_ENEMY_DPS, OVERLAY_SHOCK_PLAYER_DPS,
};
use super::{DamageKind, World, STEAM_DETONATOR_COOLDOWN};

impl World {
    // -------------------------------------------------------------------------
    // Elemental Tile Alchemy & Overlays
    // -------------------------------------------------------------------------
    pub(super) fn paint_overlay_circle(
        &mut self,
        center: Vec2,
        radius: f32,
        kind: TileOverlayKind,
        ttl: f32,
        owner: Option<PlayerId>,
    ) {
        if kind == TileOverlayKind::Steam {
            // Steam gas flows around open conduit corners (e.g. Volt Sluice) while NEVER leaking through solid walls!
            let sx = center.x.floor() as i32;
            let sy = center.y.floor() as i32;
            if !self.map.in_bounds(sx, sy) {
                return;
            }
            let mut q = VecDeque::with_capacity(48);
            let mut visited: Vec<(u16, u16)> = Vec::with_capacity(48);
            let mut seed_tiles = Vec::new();
            let base0 = self.map.tile(sx, sy);
            if !base0.is_solid() && base0 != TileKind::Pit {
                seed_tiles.push((sx as u16, sy as u16));
            } else {
                for (dx, dy) in [(1i32, 0), (-1, 0), (0, 1), (0, -1)] {
                    let nx = sx + dx;
                    let ny = sy + dy;
                    if self.map.in_bounds(nx, ny) {
                        let t = self.map.tile(nx, ny);
                        if !t.is_solid() && t != TileKind::Pit {
                            seed_tiles.push((nx as u16, ny as u16));
                        }
                    }
                }
            }
            for st in seed_tiles {
                if !visited.contains(&st) {
                    visited.push(st);
                    q.push_back(st);
                }
            }
            while let Some((cx, cy)) = q.pop_front() {
                let p = Vec2::new(cx as f32 + 0.5, cy as f32 + 0.5);
                if p.distance(center) > radius + 0.35 {
                    continue;
                }
                self.paint_tile_overlay(cx, cy, kind, ttl, owner);
                for (dx, dy) in [(1i32, 0), (-1, 0), (0, 1), (0, -1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if !self.map.in_bounds(nx, ny) {
                        continue;
                    }
                    let nt = self.map.tile(nx, ny);
                    if nt.is_solid() || nt == TileKind::Pit {
                        continue;
                    }
                    let nc = (nx as u16, ny as u16);
                    if !visited.contains(&nc) {
                        visited.push(nc);
                        q.push_back(nc);
                    }
                }
            }
            return;
        }

        let min_x = (center.x - radius).floor().max(1.0) as u16;
        let max_x = (center.x + radius).ceil().min((self.map.width - 2) as f32) as u16;
        let min_y = (center.y - radius).floor().max(1.0) as u16;
        let max_y = (center.y + radius).ceil().min((self.map.height - 2) as f32) as u16;
        for ty in min_y..=max_y {
            for tx in min_x..=max_x {
                let p = Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5);
                if p.distance(center) <= radius && self.aoe_reaches(center, p) {
                    self.paint_tile_overlay(tx, ty, kind, ttl, owner);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn paint_overlay_circle_outside(
        &mut self,
        center: Vec2,
        radius: f32,
        exclude_center: Vec2,
        exclude_radius: f32,
        kind: TileOverlayKind,
        ttl: f32,
        owner: Option<PlayerId>,
    ) {
        let min_x = (center.x - radius).floor().max(1.0) as u16;
        let max_x = (center.x + radius).ceil().min((self.map.width - 2) as f32) as u16;
        let min_y = (center.y - radius).floor().max(1.0) as u16;
        let max_y = (center.y + radius).ceil().min((self.map.height - 2) as f32) as u16;
        for ty in min_y..=max_y {
            for tx in min_x..=max_x {
                let p = Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5);
                if p.distance(center) <= radius
                    && p.distance(exclude_center) >= exclude_radius
                    && self.aoe_reaches(center, p)
                {
                    self.paint_tile_overlay(tx, ty, kind, ttl, owner);
                }
            }
        }
    }

    pub(super) fn paint_tile_overlay(
        &mut self,
        tx: u16,
        ty: u16,
        kind: TileOverlayKind,
        ttl: f32,
        owner: Option<PlayerId>,
    ) {
        let base = self.map.tile(tx as i32, ty as i32);
        if base.is_solid() || base == TileKind::Pit {
            return;
        }
        let existing = self.map.overlay(tx as i32, ty as i32);
        let tile_pos = Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5);

        match (existing, kind) {
            // Fire + Ice -> Steam (and throttled SteamDetonator explosion!)
            (TileOverlayKind::Ice, TileOverlayKind::Fire)
            | (TileOverlayKind::Fire, TileOverlayKind::Ice) => {
                self.map.set_overlay(tx, ty, TileOverlayKind::Steam, 6.5);
                let trigger_detonator = if let Some(oid) = owner {
                    if let Some(p) = self.players.iter_mut().find(|p| p.id == oid) {
                        if p.has_relic(RelicKind::SteamDetonator) && p.steam_detonator_cd <= 0.0 {
                            p.steam_detonator_cd = STEAM_DETONATOR_COOLDOWN;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if trigger_detonator {
                    self.apply_aoe_burst(AoeBurstSpec {
                        center: tile_pos,
                        radius: 2.5,
                        damage: 28.0,
                        kind: DamageKind::Steam,
                        owner,
                        knockback: 5.0,
                        ignores_armor: false,
                        breaks_boss_ward: false,
                    });
                    self.pending_events.push(SimEvent::Explosion {
                        x: tile_pos.x,
                        y: tile_pos.y,
                        radius: 2.5,
                        element: Element::Ice,
                    });
                    self.spawn_floating_text(tile_pos, "STEAM BLAST!", [180, 240, 255], 1.0);
                }
            }
            // Fire onto Vines -> Ignite into Fire fuse & free nearby vine-bound props!
            (TileOverlayKind::Vines, TileOverlayKind::Fire) => {
                self.map.set_overlay(tx, ty, TileOverlayKind::Fire, 4.5);
                self.burn_vines_near(tile_pos, 1.5, owner);
            }
            // Fire onto Web -> Instant chain-burn flash across connected Crypt/Citadel spiderwebs!
            (TileOverlayKind::Web, TileOverlayKind::Fire) => {
                self.chain_burn_webs_from(tx, ty);
            }
            // Fire onto Water -> Steam
            (_, TileOverlayKind::Fire) if base == TileKind::Water => {
                self.map.set_overlay(tx, ty, TileOverlayKind::Steam, 5.5);
            }
            // Shock onto Water/Steam/Electrified -> Electrify connected conductive channel
            (_, TileOverlayKind::Electrified)
                if base == TileKind::Water
                    || existing == TileOverlayKind::Steam
                    || existing == TileOverlayKind::Electrified =>
            {
                self.electrify_water_from(tx, ty);
            }
            _ => {
                self.map.set_overlay(tx, ty, kind, ttl);
            }
        }
    }

    pub(super) fn electrify_water_from(&mut self, start_x: u16, start_y: u16) {
        // Fast short-circuit before allocating VecDeque!
        let start_base = self.map.tile(start_x as i32, start_y as i32);
        let start_ov = self.map.overlay(start_x as i32, start_y as i32);
        if start_base != TileKind::Water
            && start_ov != TileOverlayKind::Steam
            && start_ov != TileOverlayKind::Electrified
        {
            return;
        }
        let mut q = VecDeque::with_capacity(48);
        let mut visited: Vec<(u16, u16)> = Vec::with_capacity(40);
        let mut conductive_sensors: Vec<(u16, u16)> = Vec::new();
        q.push_back((start_x, start_y));
        visited.push((start_x, start_y));
        let mut count = 0usize;
        while let Some((cx, cy)) = q.pop_front() {
            if count >= 36 {
                break;
            }
            let base = self.map.tile(cx as i32, cy as i32);
            let ov = self.map.overlay(cx as i32, cy as i32);
            if base == TileKind::Water
                || ov == TileOverlayKind::Steam
                || ov == TileOverlayKind::Electrified
            {
                self.map.set_overlay(cx, cy, TileOverlayKind::Electrified, 1.2);
                count += 1;
                for (dx, dy) in [(1i32, 0), (-1, 0), (0, 1), (0, -1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if !self.map.in_bounds(nx, ny) {
                        continue;
                    }
                    let ncoord = (nx as u16, ny as u16);
                    let nbase = self.map.tile(nx, ny);
                    if nbase == TileKind::BeamSensor {
                        if !conductive_sensors.contains(&ncoord) {
                            conductive_sensors.push(ncoord);
                        }
                        continue;
                    }
                    let nov = self.map.overlay(nx, ny);
                    if (nbase == TileKind::Water
                        || nov == TileOverlayKind::Steam
                        || nov == TileOverlayKind::Electrified)
                        && !visited.contains(&ncoord)
                    {
                        visited.push(ncoord);
                        q.push_back(ncoord);
                    }
                }
            }
        }
        for sensor_tile in conductive_sensors {
            self.trigger_puzzle_tile(PuzzleTriggerKind::ConductiveChannel, sensor_tile);
        }
    }

    pub(super) fn step_overlays(&mut self, dt: f32) {
        let w = self.map.width as usize;
        let h = self.map.height as usize;

        // Fire propagation through adjacent Oil & creeping Vines fuse tiles (sparse O(active_overlays)!)
        self.fire_spread_timer -= dt;
        if self.fire_spread_timer <= 0.0 {
            self.fire_spread_timer = 0.12;
            if !self.map.active_overlays.is_empty() {
                let mut ignite_oil = Vec::new();
                let mut ignite_vines = Vec::new();
                let mut burn_webs = Vec::new();
                for &idx in &self.map.active_overlays {
                    if self.map.overlays[idx] != TileOverlayKind::Fire {
                        continue;
                    }
                    let x = idx % w;
                    let y = idx / w;
                    if x == 0 || y == 0 || x + 1 >= w || y + 1 >= h {
                        continue;
                    }
                    for (dx, dy) in [(1isize, 0), (-1, 0), (0, 1), (0, -1)] {
                        let nx = (x as isize + dx) as usize;
                        let ny = (y as isize + dy) as usize;
                        let nidx = ny * w + nx;
                        match self.map.overlays[nidx] {
                            TileOverlayKind::Oil => ignite_oil.push((nx as u16, ny as u16)),
                            TileOverlayKind::Vines => ignite_vines.push((nx as u16, ny as u16)),
                            TileOverlayKind::Web => burn_webs.push((nx as u16, ny as u16)),
                            _ => {}
                        }
                    }
                }
                for (ix, iy) in ignite_oil {
                    self.map.set_overlay(ix, iy, TileOverlayKind::Fire, 5.5);
                }
                for (ix, iy) in ignite_vines {
                    self.map.set_overlay(ix, iy, TileOverlayKind::Fire, 4.5);
                    let pos = Vec2::new(ix as f32 + 0.5, iy as f32 + 0.5);
                    self.burn_vines_near(pos, 1.45, None);
                    // Also ignite any OilCask resting on or directly adjacent to the burning vine fuse!
                    let casks: Vec<usize> = self
                        .props
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| {
                            p.active
                                && p.kind == PropKind::OilCask
                                && p.pos.distance(pos) <= 1.25
                        })
                        .map(|(i, _)| i)
                        .collect();
                    for cidx in casks {
                        self.ignite_oil_cask(cidx, None, true);
                    }
                }
                for (wx, wy) in burn_webs {
                    self.chain_burn_webs_from(wx, wy);
                }
            }
        }

        // Decay overlay timers sparsely in O(active_overlays) with zero duplicate entries
        let mut idx_pos = 0;
        while idx_pos < self.map.active_overlays.len() {
            let i = self.map.active_overlays[idx_pos];
            if self.map.overlays[i] == TileOverlayKind::None {
                self.map.overlay_timers[i] = 0.0;
                self.map.overlay_queued[i] = false;
                self.map.active_overlays.swap_remove(idx_pos);
                continue;
            }
            if self.map.overlay_timers[i] >= 90_000.0 {
                // Permanent biome hazard dressing persists until overwritten or ignited
                idx_pos += 1;
                continue;
            }
            self.map.overlay_timers[i] -= dt;
            if self.map.overlay_timers[i] <= 0.0 {
                self.map.overlays[i] = TileOverlayKind::None;
                self.map.overlay_timers[i] = 0.0;
                self.map.overlay_queued[i] = false;
                self.map.active_overlays.swap_remove(idx_pos);
            } else {
                idx_pos += 1;
            }
        }

        // Apply overlay hazards to enemies
        let enemy_count = self.enemies.len();
        for eidx in 0..enemy_count {
            if self.enemies[eidx].hp <= 0.0 || self.enemies[eidx].kind == EnemyKind::FriendlySkull {
                continue;
            }
            let pos = self.enemies[eidx].pos;
            let tx = pos.x.floor() as i32;
            let ty = pos.y.floor() as i32;
            let base = self.map.tile(tx, ty);
            let ov = self.map.overlay(tx, ty);
            if base == TileKind::Water && ov != TileOverlayKind::Ice {
                self.enemies[eidx].status_wet = self.enemies[eidx].status_wet.max(2.5);
            }
            match ov {
                TileOverlayKind::Fire => {
                    self.enemies[eidx].status_burn = self.enemies[eidx].status_burn.max(2.0);
                    self.damage_enemy(
                        eidx,
                        DamageSpec {
                            amount: OVERLAY_FIRE_ENEMY_DPS * dt,
                            kind: DamageKind::Fire,
                            source_pos: pos,
                            attacker: None,
                            ignores_armor: false,
                            breaks_boss_ward: false,
                            heavy: false,
                            is_dot: true,
                        },
                    );
                }
                TileOverlayKind::Steam => {
                    self.enemies[eidx].status_wet = self.enemies[eidx].status_wet.max(5.0);
                }
                TileOverlayKind::Electrified => {
                    self.damage_enemy(
                        eidx,
                        DamageSpec {
                            amount: OVERLAY_SHOCK_ENEMY_DPS * dt,
                            kind: DamageKind::Shock,
                            source_pos: pos,
                            attacker: None,
                            ignores_armor: false,
                            breaks_boss_ward: false,
                            heavy: false,
                            is_dot: true,
                        },
                    );
                }
                TileOverlayKind::GlassShards => {
                    if self.enemies[eidx].kind != EnemyKind::FrostWraith
                        && self.enemies[eidx].vel.length() > 0.4
                    {
                        self.damage_enemy(
                            eidx,
                            DamageSpec {
                                amount: OVERLAY_GLASS_ENEMY_DPS * dt,
                                kind: DamageKind::Physical,
                                source_pos: pos,
                                attacker: None,
                                ignores_armor: false,
                                breaks_boss_ward: false,
                                heavy: false,
                                is_dot: true,
                            },
                        );
                    }
                }
                _ => {}
            }
        }

        // Apply overlay effects to players
        let pids: Vec<PlayerId> = self.players.iter().filter(|p| p.alive).map(|p| p.id).collect();
        for pid in pids {
            let Some(pidx) = self.players.iter().position(|p| p.id == pid) else {
                continue;
            };
            let pos = self.players[pidx].pos;
            let tx = pos.x.floor() as i32;
            let ty = pos.y.floor() as i32;
            let base = self.map.tile(tx, ty);
            let ov = self.map.overlay(tx, ty);
            if base == TileKind::Water && ov != TileOverlayKind::Ice {
                self.players[pidx].status_wet = self.players[pidx].status_wet.max(2.5);
            }
            match ov {
                TileOverlayKind::Fire => {
                    if self.players[pidx].self_frozen <= 0.0
                        && self.players[pidx].flame_grace_timer <= 0.0
                    {
                        self.players[pidx].status_burn = self.players[pidx].status_burn.max(0.6);
                        self.damage_player(pid, OVERLAY_FIRE_PLAYER_DPS * dt, DamageKind::Fire, None, true);
                    }
                }
                TileOverlayKind::Steam => {
                    self.players[pidx].status_wet = self.players[pidx].status_wet.max(4.5);
                }
                TileOverlayKind::Electrified => {
                    self.damage_player(pid, OVERLAY_SHOCK_PLAYER_DPS * dt, DamageKind::Shock, None, true);
                }
                _ => {}
            }
        }
    }

    /// Instantly chain-burns a connected cluster of Crypt/Citadel spiderwebs (`TileOverlayKind::Web`)
    /// into a brief 0.85s flame flash!
    pub(super) fn chain_burn_webs_from(&mut self, start_x: u16, start_y: u16) {
        if self.map.overlay(start_x as i32, start_y as i32) != TileOverlayKind::Web {
            return;
        }
        let mut q = VecDeque::with_capacity(24);
        let mut visited: Vec<(u16, u16)> = Vec::with_capacity(24);
        q.push_back((start_x, start_y));
        visited.push((start_x, start_y));
        let mut burned = 0usize;
        while let Some((cx, cy)) = q.pop_front() {
            if burned >= 24 {
                break;
            }
            if self.map.overlay(cx as i32, cy as i32) == TileOverlayKind::Web {
                self.map.set_overlay(cx, cy, TileOverlayKind::Fire, 0.85);
                burned += 1;
                for (dx, dy) in [(1i32, 0), (-1, 0), (0, 1), (0, -1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if !self.map.in_bounds(nx, ny) {
                        continue;
                    }
                    let nc = (nx as u16, ny as u16);
                    if self.map.overlay(nx, ny) == TileOverlayKind::Web && !visited.contains(&nc) {
                        visited.push(nc);
                        q.push_back(nc);
                    }
                }
            }
        }
        if burned > 0 {
            let pos = Vec2::new(start_x as f32 + 0.5, start_y as f32 + 0.5);
            self.spawn_floating_text(pos, "WEB BURNED!", [255, 168, 72], 0.95);
        }
    }
}
