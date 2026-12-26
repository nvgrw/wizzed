use wizzed_proto::{
    EnemyKind, EntityId, GamePhase, PlayerId, ProjectileKind, PropKind, RelicKind, RoomKind,
    SimEvent, TileKind, TileOverlayKind,
};
use glam::Vec2;
use rand::Rng;

use super::physics::exp_lerp_factor;
use super::tables::enemy_stats;
use super::{
    ActiveSpawnTelegraph, PendingEnemySpawn, Player, Projectile, World, MAX_LICH_BONE_PILES,
};

const SPAWN_TELEGRAPH_SECS: f32 = 0.90;
const SPAWN_MIN_PLAYER_DIST: f32 = 2.80;

impl World {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_reliquary_lich(
        &mut self,
        i: usize,
        pos: Vec2,
        dir: Vec2,
        dist: f32,
        speed_mult: f32,
        dt: f32,
        consumed_bones: &mut Vec<EntityId>,
        spawned_skeletons: &mut Vec<(Vec2, u8)>,
        spawned_bones: &mut Vec<Vec2>,
    ) {
        // Multi-phase boss state machine!
        // Defer phase-threshold ward reform until any active 8s vulnerable window finishes
        // so breaking the ward never cancels the player's DPS window in 0ms!
        let hp_frac = self.enemies[i].hp / self.enemies[i].max_hp;
        let target_phase = if hp_frac <= 0.33 {
            3
        } else if hp_frac <= 0.66 {
            2
        } else {
            1
        };
        let phase_advanced = target_phase > self.enemies[i].boss_phase;
        if phase_advanced {
            self.enemies[i].boss_phase = target_phase;
            if self.enemies[i].ward_active || self.enemies[i].ward_vulnerable_timer <= 0.0 {
                self.enemies[i].ward_active = true;
                self.enemies[i].ward_hp = 100.0;
                self.enemies[i].ward_vulnerable_timer = 0.0;
                self.spawn_floating_text(
                    pos,
                    format!("PHASE {} WARD!", target_phase),
                    [200, 110, 255],
                    1.4,
                );
            } else {
                self.spawn_floating_text(
                    pos,
                    format!("PHASE {}!", target_phase),
                    [255, 180, 96],
                    1.35,
                );
            }
        }

        // Manage 8s vulnerable window
        if !self.enemies[i].ward_active {
            self.enemies[i].ward_vulnerable_timer -= dt;
            if self.enemies[i].ward_vulnerable_timer <= 0.0 {
                self.enemies[i].ward_active = true;
                self.enemies[i].ward_hp = 100.0;
                self.spawn_floating_text(pos, "WARD REFORMED!", [200, 110, 255], 1.2);
            }
        }

        // Hover & kite in sanctum
        let orbit = Vec2::new(-dir.y, dir.x) * 1.4;
        let desired = if dist < 5.5 {
            (-dir * 1.6 + orbit) * speed_mult
        } else if dist > 10.0 {
            (dir * 1.8 + orbit) * speed_mult
        } else {
            orbit * speed_mult
        };
        self.enemies[i].vel = self.enemies[i]
            .vel
            .lerp(desired, exp_lerp_factor(4.0, dt));

        // Attack cadence scales by phase
        if self.enemies[i].attack_cd <= 0.0 {
            let phase = self.enemies[i].boss_phase;
            self.enemies[i].attack_cd = match phase {
                1 => 2.2,
                2 => 1.75,
                _ => 1.35,
            };
            let orb_count: i32 = match phase {
                1 => 3,
                2 => 5,
                _ => 7,
            };
            let base_ang = dir.y.atan2(dir.x);
            let spread = 0.24;
            let half = orb_count / 2;
            for k in -half..=half {
                let a = base_ang + (k as f32) * spread;
                let odir = Vec2::new(a.cos(), a.sin());
                let oid = self.alloc_entity_id();
                self.projectiles.push(Projectile {
                    id: oid,
                    kind: ProjectileKind::LichOrb,
                    pos: pos + odir * 0.9,
                    vel: odir * (6.2 + phase as f32 * 0.7),
                    radius: 0.30,
                    ttl: 3.2,
                    damage: 15.0 + phase as f32 * 3.0,
                    power: phase,
                    owner: None,
                    from_enemy: true,
                    brazier_boosted: false,
                });
            }
            let active_bones = self
                .props
                .iter()
                .filter(|p| p.active && p.kind == PropKind::BonePile)
                .count()
                + spawned_bones.len();
            if active_bones < MAX_LICH_BONE_PILES && self.rng.gen_bool(0.35) {
                spawned_bones.push(
                    pos + Vec2::new(
                        self.rng.gen_range(-2.0..2.0),
                        self.rng.gen_range(-2.0..2.0),
                    ),
                );
            }
        }

        // Reliquary Lich raises its own BonePiles (2.4s channel, 6.5s cd, <5 skeletons)
        // and inherits Ritual Sabotage if players cremate the targeted bone pile mid-chant!
        if let Some(bone_id) = self.enemies[i].channeling_raise {
            let valid_bpos = self
                .props
                .iter()
                .find(|p| p.active && p.id == bone_id && p.kind == PropKind::BonePile)
                .map(|p| p.pos)
                .filter(|&bpos| self.has_line_of_sight(pos, bpos));
            if let Some(bpos) = valid_bpos {
                self.enemies[i].vel *= (-3.5 * dt).exp();
                self.enemies[i].raise_timer += dt;
                if self.enemies[i].raise_timer >= 2.4 {
                    self.enemies[i].channeling_raise = None;
                    self.enemies[i].raise_timer = 0.0;
                    self.enemies[i].raise_cd = 6.5;
                    consumed_bones.push(bone_id);
                    spawned_skeletons.push((bpos, self.enemies[i].room_id));
                }
            } else {
                self.enemies[i].channeling_raise = None;
                self.enemies[i].raise_timer = 0.0;
            }
        } else if self.enemies[i].raise_cd <= 0.0 {
            let lich_room = self.enemies[i].room_id;
            let skels_in_sanctum = self
                .enemies
                .iter()
                .filter(|e| {
                    e.hp > 0.0
                        && e.kind == EnemyKind::Skeleton
                        && e.room_id == lich_room
                })
                .count()
                + spawned_skeletons.len();
            if skels_in_sanctum < 5 {
                let near_bone = self
                    .props
                    .iter()
                    .filter(|p| {
                        p.active
                            && p.kind == PropKind::BonePile
                            && p.pos.distance(pos) <= 9.0
                            && self.has_line_of_sight(pos, p.pos)
                    })
                    .min_by(|a, b| {
                        a.pos
                            .distance_squared(pos)
                            .partial_cmp(&b.pos.distance_squared(pos))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|p| p.id);
                if let Some(bid) = near_bone {
                    self.enemies[i].channeling_raise = Some(bid);
                    self.enemies[i].raise_timer = 0.0;
                }
            }
        }
    }

    pub(super) fn cleanup_dead_enemies(&mut self) {
        let mut drops: Vec<(EnemyKind, Vec2, Option<PlayerId>, bool)> = Vec::new();
        let mut lich_defeated = false;

        for e in &self.enemies {
            if e.hp <= 0.0 && e.kind != EnemyKind::TrainingDummy {
                drops.push((e.kind, e.pos, e.last_attacker, e.fell_in_pit));
                if e.kind == EnemyKind::ReliquaryLich {
                    lich_defeated = true;
                }
            }
        }
        self.enemies.retain(|e| e.hp > 0.0 || e.kind == EnemyKind::TrainingDummy);

        for (kind, pos, attacker, fell_in_pit) in drops {
            if kind == EnemyKind::FriendlySkull {
                continue;
            }
            if let Some(pid) = attacker {
                if let Some(acc) = self.players.iter().find(|p| p.id == pid).map(|p| p.account_id.clone()) {
                    self.record_stat_delta(acc, |d| d.kills += 1);
                }
            }
            if fell_in_pit {
                // Enemy plummeted into a chasm pit — no bone pile or oil puddle left behind!
                continue;
            }
            match kind {
                EnemyKind::Skeleton => {
                    let bid = self.alloc_entity_id();
                    self.props.push(Self::make_prop(bid, PropKind::BonePile, pos, None, None, None));
                }
                EnemyKind::OilGoblin => {
                    self.paint_overlay_circle(pos, 1.8, TileOverlayKind::Oil, 22.0, None);
                }
                _ => {}
            }
        }

        if lich_defeated {
            // Reopen boss sanctum gate
            for &(gx, gy) in &self.map.boss_gate_tiles.clone() {
                self.map.set_tile(gx, gy, TileKind::PortcullisOpen);
            }
            self.flow_timer = 0.0;
            let clear_secs = self.run_elapsed_secs;
            let floor = self.current_floor;
            let seed = self.current_seed;
            self.phase = GamePhase::Victory {
                floor,
                clear_secs,
                seed,
            };
            self.pending_events.push(SimEvent::RunVictory { floor, clear_secs });
            let accounts: Vec<String> = self.players.iter().map(|p| p.account_id.clone()).collect();
            for acc in accounts {
                self.record_stat_delta(acc, |d| {
                    d.run_won = true;
                    d.best_floor = d.best_floor.max(floor as u32);
                    d.lich_clear_secs = Some(match d.lich_clear_secs {
                        Some(prev) => prev.min(clear_secs),
                        None => clear_secs,
                    });
                });
            }
        }
    }

    // -------------------------------------------------------------------------
    // Encounter-on-Entry Spawn Telegraphs
    // -------------------------------------------------------------------------
    pub(super) fn trigger_room_encounter(&mut self, room_id: u8) {
        let mut to_spawn: Vec<PendingEnemySpawn> = Vec::new();
        let mut idx = 0;
        while idx < self.pending_room_spawns.len() {
            if self.pending_room_spawns[idx].room_id == room_id {
                to_spawn.push(self.pending_room_spawns.swap_remove(idx));
            } else {
                idx += 1;
            }
        }
        if to_spawn.is_empty() {
            return;
        }

        let room_rect = self
            .map
            .rooms
            .iter()
            .find(|r| r.id == room_id)
            .map(|r| (r.x, r.y, r.w, r.h));
        let alive_players: Vec<Vec2> = self
            .players
            .iter()
            .filter(|p| p.alive)
            .map(|p| p.pos)
            .collect();
        let mut placed: Vec<Vec2> = self
            .active_telegraphs
            .iter()
            .filter(|t| t.room_id == room_id)
            .map(|t| t.pos)
            .collect();

        for pending in to_spawn {
            let is_boss = pending.kind == EnemyKind::ReliquaryLich;
            let radius = enemy_stats(pending.kind).radius;
            let avoid_pits = !matches!(
                pending.kind,
                EnemyKind::FrostWraith | EnemyKind::ReliquaryLich
            );
            let chosen = self.pick_safe_encounter_spawn_pos(
                pending.pos,
                room_rect,
                radius,
                avoid_pits,
                &alive_players,
                &placed,
            );
            placed.push(chosen);
            self.active_telegraphs.push(ActiveSpawnTelegraph {
                kind: pending.kind,
                pos: chosen,
                room_id,
                elapsed: 0.0,
                duration: SPAWN_TELEGRAPH_SECS,
                is_boss,
            });
        }
    }

    fn pick_safe_encounter_spawn_pos(
        &self,
        desired: Vec2,
        room_rect: Option<(u16, u16, u16, u16)>,
        radius: f32,
        avoid_pits: bool,
        players: &[Vec2],
        placed: &[Vec2],
    ) -> Vec2 {
        let is_valid = |cand: Vec2, min_p_dist: f32, allow_water: bool, allow_hazards: bool| -> bool {
            let tx = cand.x.floor() as i32;
            let ty = cand.y.floor() as i32;
            let tile = self.map.tile(tx, ty);
            if tile.is_solid() || (avoid_pits && tile == TileKind::Pit) {
                return false;
            }
            if !allow_water && tile == TileKind::Water {
                return false;
            }
            if !allow_hazards {
                let ov = self.map.overlay(tx, ty);
                if matches!(ov, TileOverlayKind::Fire | TileOverlayKind::Electrified) {
                    return false;
                }
            }
            if self.collides_solid_tile(cand, radius, avoid_pits)
                || self.collides_solid_prop(cand, radius + 0.1)
            {
                return false;
            }
            if players.iter().any(|p| p.distance(cand) < min_p_dist) {
                return false;
            }
            if placed.iter().any(|p| p.distance(cand) < 1.25) {
                return false;
            }
            true
        };

        if is_valid(desired, SPAWN_MIN_PLAYER_DIST, false, false) {
            return desired;
        }

        if let Some((rx, ry, rw, rh)) = room_rect {
            let room_center = Vec2::new(rx as f32 + rw as f32 * 0.5, ry as f32 + rh as f32 * 0.5);
            let mean_player = if players.is_empty() {
                room_center
            } else {
                players.iter().copied().sum::<Vec2>() / (players.len() as f32)
            };
            let flank_dir = (room_center - mean_player).normalize_or_zero();

            for &(min_p_dist, allow_water, allow_hazards) in &[
                (SPAWN_MIN_PLAYER_DIST, false, false),
                (SPAWN_MIN_PLAYER_DIST, true, false),
                (2.2, true, true),
                (1.2, true, true),
                (0.0, true, true),
            ] {
                let mut best: Option<(f32, Vec2)> = None;
                for ly in 1..rh.saturating_sub(1) {
                    for lx in 1..rw.saturating_sub(1) {
                        let cand = Vec2::new((rx + lx) as f32 + 0.5, (ry + ly) as f32 + 0.5);
                        if !is_valid(cand, min_p_dist, allow_water, allow_hazards) {
                            continue;
                        }
                        // Prefer spots close to the room's planned spawn while flanking away from the entry doorway
                        let dist_desired = cand.distance(desired);
                        let flank_bonus = (cand - room_center).dot(flank_dir) * 0.35;
                        let score = dist_desired - flank_bonus;
                        if best.map_or(true, |(b_score, _)| score < b_score) {
                            best = Some((score, cand));
                        }
                    }
                }
                if let Some((_, pos)) = best {
                    return pos;
                }
            }
            return room_center;
        }

        desired
    }

    pub(super) fn step_spawn_telegraphs(&mut self, dt: f32) {
        if self.active_telegraphs.is_empty() {
            return;
        }
        let mut ready: Vec<ActiveSpawnTelegraph> = Vec::new();
        let mut idx = 0;
        while idx < self.active_telegraphs.len() {
            self.active_telegraphs[idx].elapsed += dt;
            if self.active_telegraphs[idx].elapsed >= self.active_telegraphs[idx].duration {
                ready.push(self.active_telegraphs.swap_remove(idx));
            } else {
                idx += 1;
            }
        }
        if ready.is_empty() {
            return;
        }
        let party_size = self.players.len().max(1);
        for tg in ready {
            let id = self.alloc_entity_id();
            let mut enemy = Self::make_enemy(
                id,
                tg.kind,
                tg.pos,
                tg.room_id,
                self.current_floor,
                party_size,
            );
            enemy.activated = true;
            self.enemies.push(enemy);
        }
    }

    // -------------------------------------------------------------------------
    // Room Discovery, Combat Clears, Relic Draft, Boss Seal & Hub Summon Circle
    // -------------------------------------------------------------------------
    pub(super) fn step_rooms_and_phase(&mut self, dt: f32) {
        // Hub summon circle logic
        if matches!(self.phase, GamePhase::Hub) {
            let alive_count = self.players.iter().filter(|p| p.alive).count();
            let on_circle = self
                .players
                .iter()
                .filter(|p| {
                    p.alive
                        && self.map.tile(p.pos.x.floor() as i32, p.pos.y.floor() as i32)
                            == TileKind::SummonCircle
                })
                .count();
            self.players_on_summon = on_circle as u8;
            if alive_count > 0 && on_circle > 0 {
                let rate = if on_circle == alive_count { 1.0 / 1.4 } else { 0.35 };
                self.summon_progress = (self.summon_progress + dt * rate).min(1.0);
                if self.players.iter().any(|p| p.alive && p.did_interact_this_tick) {
                    self.summon_progress = (self.summon_progress + 0.5).min(1.0);
                }
                if self.summon_progress >= 1.0 {
                    let seed = self.rng.gen::<u64>();
                    self.start_floor(seed, 1, false);
                }
            } else {
                self.summon_progress = (self.summon_progress - dt * 1.5).max(0.0);
            }
            return;
        }

        if !matches!(self.phase, GamePhase::ActiveRun { .. }) {
            return;
        }

        // Check total party wipe -> GameOver
        if !self.players.is_empty() && !self.players.iter().any(|p| p.alive) {
            self.phase = GamePhase::GameOver {
                floor: self.current_floor,
                rooms_cleared: self.rooms_cleared,
                seed: self.current_seed,
            };
            return;
        }

        // Discover rooms players enter (or cross the corridor midpoint toward via an open passage)
        // and trigger encounter-on-entry spawn portals strictly upon stepping inside the room!
        let player_positions: Vec<Vec2> = self.players.iter().filter(|p| p.alive).map(|p| p.pos).collect();
        let mut entered_non_boss_rooms: Vec<u8> = Vec::new();
        for pos in &player_positions {
            if let Some(rid) = self.map.room_at(pos.x, pos.y) {
                self.active_room_id = rid;
                if let Some(room) = self.map.rooms.iter_mut().find(|r| r.id == rid) {
                    room.discovered = true;
                    let rbiome = room.biome;
                    if room.kind != RoomKind::BossSanctum && !entered_non_boss_rooms.contains(&rid) {
                        entered_non_boss_rooms.push(rid);
                    }
                    self.map.biome = rbiome;
                }
            } else {
                // Stepping past the midpoint of an open 6-tile corridor (within 3.2 tiles of the
                // neighbor room's entrance with clear walkable LOS) discovers that room cleanly
                // right as its half of the corridor emerges from Fog of War — zero biome popping!
                let mut discover_ids: Vec<u8> = Vec::new();
                for room in &self.map.rooms {
                    if room.discovered {
                        continue;
                    }
                    let x0 = room.x as f32;
                    let y0 = room.y as f32;
                    let x1 = (room.x + room.w) as f32;
                    let y1 = (room.y + room.h) as f32;
                    let cx = pos.x.clamp(x0 + 0.5, x1 - 0.5);
                    let cy = pos.y.clamp(y0 + 0.5, y1 - 0.5);
                    let nearest = Vec2::new(cx, cy);
                    if pos.distance(nearest) <= 3.2 && self.has_line_of_sight(*pos, nearest) {
                        discover_ids.push(room.id);
                    }
                }
                for rid in discover_ids {
                    if let Some(room) = self.map.rooms.iter_mut().find(|r| r.id == rid) {
                        room.discovered = true;
                    }
                }
            }
        }
        for rid in entered_non_boss_rooms {
            self.trigger_room_encounter(rid);
        }

        // Check Boss Sanctum entry -> pull stragglers, seal entrance & summon Reliquary Lich!
        if let Some(boss_id) = self.map.boss_room_id {
            if !self.boss_sealed {
                let someone_in_boss = player_positions
                    .iter()
                    .any(|pos| self.map.room_at(pos.x, pos.y) == Some(boss_id));
                if someone_in_boss {
                    self.boss_sealed = true;
                    let pull = Vec2::new(self.map.boss_entry_pull.0, self.map.boss_entry_pull.1);
                    let gate_tiles = self.map.boss_gate_tiles.clone();
                    for p in &mut self.players {
                        if !p.alive {
                            continue;
                        }
                        let outside_boss = self.map.room_at(p.pos.x, p.pos.y) != Some(boss_id);
                        let near_gate = gate_tiles.iter().any(|&(gx, gy)| {
                            let gc = Vec2::new(gx as f32 + 0.5, gy as f32 + 0.5);
                            p.pos.distance_squared(gc) <= 1.45 * 1.45
                        });
                        if outside_boss || near_gate {
                            p.pos = pull;
                            p.vel = Vec2::ZERO;
                        }
                    }
                    for &(gx, gy) in &gate_tiles {
                        self.map.set_tile(gx, gy, TileKind::PortcullisClosed);
                    }
                    self.flow_timer = 0.0;
                    self.trigger_room_encounter(boss_id);
                    self.spawn_floating_text(pull, "THE LICH AWAKENS!", [210, 110, 255], 1.35);
                }
            }
        }

        // Check Combat Room clears (must wait for both pending spawns & active summon telegraphs!)
        let mut newly_cleared_rooms: Vec<(f32, f32, String)> = Vec::new();
        for room in &mut self.map.rooms {
            if room.kind == RoomKind::Combat && room.discovered && !room.cleared {
                let remaining_enemies = self
                    .enemies
                    .iter()
                    .any(|e| e.hp > 0.0 && e.room_id == room.id && e.kind != EnemyKind::FriendlySkull);
                let remaining_pending = self
                    .pending_room_spawns
                    .iter()
                    .any(|s| s.room_id == room.id);
                let remaining_telegraphs = self
                    .active_telegraphs
                    .iter()
                    .any(|t| t.room_id == room.id);
                if !remaining_enemies && !remaining_pending && !remaining_telegraphs {
                    room.cleared = true;
                    let cx = room.x as f32 + room.w as f32 * 0.5;
                    let cy = room.y as f32 + room.h as f32 * 0.5;
                    newly_cleared_rooms.push((cx, cy, room.label.clone()));
                }
            }
        }
        if !newly_cleared_rooms.is_empty() {
            self.rooms_cleared = self.rooms_cleared.saturating_add(newly_cleared_rooms.len() as u8);
            if let GamePhase::ActiveRun { rooms_cleared, .. } = &mut self.phase {
                *rooms_cleared = self.rooms_cleared;
            }
            let total_combat = self.total_combat_rooms;
            let cleared_now = self.rooms_cleared;
            for (cx, cy, label) in newly_cleared_rooms {
                // Anchor floating text above an alive player nearest the cleared room so it's in view!
                let center = Vec2::new(cx, cy);
                let text_pos = self
                    .players
                    .iter()
                    .filter(|p| p.alive)
                    .min_by(|a, b| {
                        a.pos
                            .distance_squared(center)
                            .total_cmp(&b.pos.distance_squared(center))
                    })
                    .map(|p| Vec2::new(p.pos.x, p.pos.y - 0.6))
                    .unwrap_or(center);
                self.spawn_floating_text(text_pos, "ROOM CLEARED!", [110, 255, 165], 1.35);
                self.pending_events.push(SimEvent::RoomCleared {
                    x: text_pos.x,
                    y: text_pos.y,
                    room_label: label,
                    rooms_cleared: cleared_now,
                    total_combat_rooms: total_combat,
                });
            }
        }

        // Trigger RelicDraft once all combat chambers on the floor are cleared!
        if !self.relic_draft_done
            && self.total_combat_rooms > 0
            && self.rooms_cleared >= self.total_combat_rooms
        {
            self.relic_draft_done = true;
            let choices = self.roll_relic_choices();
            self.phase = GamePhase::RelicDraft {
                floor: self.current_floor,
                choices,
                time_left: 20.0,
                picked_by: Vec::new(),
            };
        }
    }

    pub(super) fn roll_relic_choices(&mut self) -> [RelicKind; 3] {
        // Prefer relics NOT owned by ANY alive player; fall back to not-owned-by-all, then any relic!
        let alive_players: Vec<&Player> = self.players.iter().filter(|p| p.alive).collect();
        let mut unowned_by_any = Vec::new();
        let mut unowned_by_some = Vec::new();
        let mut fallback = Vec::new();
        for &r in &RelicKind::ALL {
            let any_owns = alive_players.iter().any(|p| p.relics.contains(&r));
            let all_own = !alive_players.is_empty()
                && alive_players.iter().all(|p| p.relics.contains(&r));
            if !any_owns {
                unowned_by_any.push(r);
            } else if !all_own {
                unowned_by_some.push(r);
            } else {
                fallback.push(r);
            }
        }
        let mut out = Vec::with_capacity(3);
        while out.len() < 3 {
            if !unowned_by_any.is_empty() {
                let idx = self.rng.gen_range(0..unowned_by_any.len());
                out.push(unowned_by_any.remove(idx));
            } else if !unowned_by_some.is_empty() {
                let idx = self.rng.gen_range(0..unowned_by_some.len());
                out.push(unowned_by_some.remove(idx));
            } else if !fallback.is_empty() {
                let idx = self.rng.gen_range(0..fallback.len());
                out.push(fallback.remove(idx));
            } else {
                out.push(RelicKind::ALL[0]);
            }
        }
        [out[0], out[1], out[2]]
    }

}
