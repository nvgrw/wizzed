use wizzed_proto::{
    CastMode, EnemyKind, EntityId, FloatingText, GamePhase, InputAction, PlayerId, PlayerInput,
    PropKind, RelicKind, RobeColor, RoomKind, SimEvent, WizardHat,
};
use glam::Vec2;
use rand::Rng;
use rand_chacha::{rand_core::SeedableRng, ChaCha8Rng};
use std::collections::VecDeque;

use crate::dungeon::{build_hub_map, generate_procedural_floor};

use super::tables::{enemy_stats, prop_stats};
use super::{
    fresh_entropy_seed, Enemy, PendingEnemySpawn, Player, Prop, StashedPlayer, StatDelta, World,
    MAX_ACTIONS_PER_TICK, PLAYER_MAX_HP, PLAYER_RADIUS,
};

impl World {
    pub fn new_hub() -> Self {
        let map = build_hub_map();
        let mut world = Self {
            tick: 0,
            time: 0.0,
            rng: ChaCha8Rng::seed_from_u64(fresh_entropy_seed()),
            next_player_id: 1,
            next_entity_id: 100,
            next_text_id: 1,
            friendly_fire: true,
            paused: false,
            phase: GamePhase::Hub,
            current_floor: 0,
            current_seed: 0,
            run_elapsed_secs: 0.0,
            rooms_cleared: 0,
            total_combat_rooms: 0,
            relic_draft_done: false,
            boss_sealed: false,
            solo_second_wind_used: false,
            hp_party_scale_applied: 1,
            active_room_id: 0,
            summon_progress: 0.0,
            players_on_summon: 0,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
            fire_spread_timer: 0.0,
            map,
            players: Vec::new(),
            stashed_players: std::collections::HashMap::new(),
            enemies: Vec::new(),
            pending_room_spawns: Vec::new(),
            active_telegraphs: Vec::new(),
            props: Vec::new(),
            projectiles: Vec::new(),
            active_beams: Vec::new(),
            transient_beams: Vec::new(),
            singularities: Vec::new(),
            floating_texts: Vec::new(),
            pending_events: Vec::new(),
            stat_deltas: Vec::new(),
            flow_walkers: Vec::new(),
            flow_floaters: Vec::new(),
            flow_queue: VecDeque::with_capacity(512),
            flow_timer: 0.0,
            last_player_tiles: Vec::new(),
        };
        world.populate_entities_from_map(0);
        world
    }

    pub fn new_run(seed: u64, floor: u8) -> Self {
        let floor = floor.max(1);
        let map = generate_procedural_floor(seed, floor);
        let total_combat_rooms = map
            .rooms
            .iter()
            .filter(|r| r.kind == RoomKind::Combat)
            .count() as u8;
        let mut world = Self {
            tick: 0,
            time: 0.0,
            rng: ChaCha8Rng::seed_from_u64(seed ^ ((floor as u64).wrapping_mul(0x517C_C1B7_2722_0A95))),
            next_player_id: 1,
            next_entity_id: 100,
            next_text_id: 1,
            friendly_fire: true,
            paused: false,
            phase: GamePhase::ActiveRun {
                floor,
                seed,
                elapsed_secs: 0.0,
                rooms_cleared: 0,
                total_combat_rooms,
            },
            current_floor: floor,
            current_seed: seed,
            run_elapsed_secs: 0.0,
            rooms_cleared: 0,
            total_combat_rooms,
            relic_draft_done: false,
            boss_sealed: false,
            solo_second_wind_used: false,
            hp_party_scale_applied: 1,
            active_room_id: 0,
            summon_progress: 0.0,
            players_on_summon: 0,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
            fire_spread_timer: 0.0,
            map,
            players: Vec::new(),
            stashed_players: std::collections::HashMap::new(),
            enemies: Vec::new(),
            pending_room_spawns: Vec::new(),
            active_telegraphs: Vec::new(),
            props: Vec::new(),
            projectiles: Vec::new(),
            active_beams: Vec::new(),
            transient_beams: Vec::new(),
            singularities: Vec::new(),
            floating_texts: Vec::new(),
            pending_events: Vec::new(),
            stat_deltas: Vec::new(),
            flow_walkers: Vec::new(),
            flow_floaters: Vec::new(),
            flow_queue: VecDeque::with_capacity(512),
            flow_timer: 0.0,
            last_player_tiles: Vec::new(),
        };
        world.populate_entities_from_map(floor);
        world.pending_events.push(SimEvent::RunStarted { seed, floor });
        world
    }

    pub(super) fn alloc_entity_id(&mut self) -> EntityId {
        let id = self.next_entity_id;
        self.next_entity_id += 1;
        id
    }

    pub(super) fn spawn_floating_text(&mut self, pos: Vec2, text: impl Into<String>, color: [u8; 3], scale: f32) {
        let id = self.next_text_id;
        self.next_text_id += 1;
        self.floating_texts.push(FloatingText {
            id,
            x: pos.x,
            y: pos.y,
            text: text.into(),
            color,
            ttl: 1.25,
            max_ttl: 1.25,
            scale,
        });
    }

    pub(super) fn populate_entities_from_map(&mut self, floor: u8) {
        self.enemies.clear();
        self.pending_room_spawns.clear();
        self.active_telegraphs.clear();
        self.props.clear();
        self.projectiles.clear();
        self.active_beams.clear();
        self.transient_beams.clear();
        self.singularities.clear();
        self.flow_timer = 0.0;
        self.last_player_tiles.clear();

        let party_size = self.players.len().max(1);
        self.hp_party_scale_applied = party_size;

        let enemy_spawns = self.map.initial_enemies.clone();
        for es in enemy_spawns {
            if floor == 0 || es.kind == EnemyKind::TrainingDummy {
                let id = self.alloc_entity_id();
                self.enemies.push(Self::make_enemy(
                    id,
                    es.kind,
                    Vec2::new(es.x, es.y),
                    es.room_id,
                    floor,
                    party_size,
                ));
            } else {
                self.pending_room_spawns.push(PendingEnemySpawn {
                    kind: es.kind,
                    pos: Vec2::new(es.x, es.y),
                    room_id: es.room_id,
                });
            }
        }

        let prop_spawns = self.map.initial_props.clone();
        for ps in prop_spawns {
            let id = self.alloc_entity_id();
            let mut prop = Self::make_prop(
                id,
                ps.kind,
                Vec2::new(ps.x, ps.y),
                None,
                ps.relic_kind,
                ps.pedestal_tile,
            );
            prop.vine_bound = ps.vine_bound;
            prop.anchor_pos = ps.anchor_pos.map(|(ax, ay)| Vec2::new(ax, ay));
            self.props.push(prop);
        }
    }

    pub(super) fn party_hp_mult(kind: EnemyKind, party_size: usize) -> f32 {
        let extra = party_size.saturating_sub(1) as f32;
        1.0 + extra * enemy_stats(kind).party_hp_step
    }

    pub(super) fn make_enemy(
        id: EntityId,
        kind: EnemyKind,
        pos: Vec2,
        room_id: u8,
        floor: u8,
        party_size: usize,
    ) -> Enemy {
        let stats = enemy_stats(kind);
        let floor_extra = floor.saturating_sub(1) as f32;
        let floor_mult = 1.0 + floor_extra * stats.floor_hp_mult_step;
        let p_mult = Self::party_hp_mult(kind, party_size);
        let hp = (stats.base_hp + floor_extra * stats.floor_hp_add) * floor_mult * p_mult;
        let radius = stats.radius;
        let ward_active = stats.ward_active;
        let boss_phase = stats.boss_phase;
        Enemy {
            id,
            kind,
            room_id,
            pos,
            vel: Vec2::ZERO,
            facing: Vec2::new(-1.0, 0.0),
            hp,
            max_hp: hp,
            radius,
            ward_active,
            ward_hp: if ward_active { 100.0 } else { 0.0 },
            ward_vulnerable_timer: 0.0,
            boss_phase,
            status_wet: 0.0,
            status_burn: 0.0,
            status_frozen: 0.0,
            channeling_raise: None,
            raise_timer: 0.0,
            raise_cd: if kind == EnemyKind::ReliquaryLich { 3.0 } else { 0.0 },
            attack_cd: 0.6,
            melee_windup: 0.0,
            armor_broken_timer: 0.0,
            hit_flash: 0.0,
            hit_sfx_cd: 0.0,
            anim_time: 0.0,
            dummy_regen_timer: 0.0,
            knockback_timer: 0.0,
            fell_in_pit: false,
            last_attacker: None,
            activated: matches!(kind, EnemyKind::FriendlySkull | EnemyKind::TrainingDummy),
        }
    }

    pub(super) fn make_prop(
        id: EntityId,
        kind: PropKind,
        pos: Vec2,
        owner: Option<PlayerId>,
        relic_kind: Option<RelicKind>,
        pedestal_tile: Option<(u16, u16)>,
    ) -> Prop {
        let stats = prop_stats(kind);
        let (radius, hp, ttl) = (stats.radius, stats.hp, stats.ttl);
        Prop {
            id,
            kind,
            pos,
            vel: Vec2::ZERO,
            radius,
            hp,
            max_hp: hp,
            heat: if kind == PropKind::Campfire { 1.0 } else { 0.0 },
            charge: 0.0,
            angle: 0.0,
            active: true,
            owner,
            relic_kind,
            pedestal_tile,
            ttl,
            fuse_timer: None,
            pulse_timer: 0.4,
            stuck_timer: 0.0,
            last_shover: owner,
            crush_hit_cds: Vec::new(),
            vine_bound: false,
            anchor_pos: None,
        }
    }

    /// Finds a collision-safe position for a player circle (`PLAYER_RADIUS`) near `center`,
    /// never overlapping solid walls, pits, or solid props.
    pub(super) fn find_safe_pos_near(&self, center: Vec2) -> Vec2 {
        let offsets = [
            (0.65f32, 0.0),
            (-0.65, 0.0),
            (0.0, 0.65),
            (0.0, -0.65),
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (0.75, 0.75),
            (-0.75, -0.75),
            (0.75, -0.75),
            (-0.75, 0.75),
        ];
        for (dx, dy) in offsets {
            let cand = center + Vec2::new(dx, dy);
            if !self.collides_solid_tile(cand, PLAYER_RADIUS, true)
                && !self.collides_solid_prop(cand, PLAYER_RADIUS)
            {
                return cand;
            }
        }
        for (dx, dy) in offsets {
            let cand = center + Vec2::new(dx, dy);
            if !self.collides_solid_tile(cand, PLAYER_RADIUS, true) {
                return cand;
            }
        }
        if !self.collides_solid_tile(center, PLAYER_RADIUS, true) {
            return center;
        }
        center
    }

    pub(super) fn find_safe_hot_join_pos(&self) -> Vec2 {
        // Prefer spawning near an alive teammate during an active run.
        if !matches!(self.phase, GamePhase::Hub) {
            if let Some(mate) = self.players.iter().find(|p| p.alive) {
                return self.find_safe_pos_near(mate.pos);
            }
            if self.boss_sealed {
                let pull = Vec2::new(self.map.boss_entry_pull.0, self.map.boss_entry_pull.1);
                return self.find_safe_pos_near(pull);
            }
        }
        let idx = self.players.len() % self.map.spawn_points.len().max(1);
        let (sx, sy) = self.map.spawn_points.get(idx).copied().unwrap_or((5.5, 5.5));
        let base = Vec2::new(sx, sy);
        if !self.collides_solid_tile(base, PLAYER_RADIUS, true) {
            base
        } else {
            self.find_safe_pos_near(base)
        }
    }

    pub(super) fn sync_solo_second_wind(&mut self) {
        let is_hub = matches!(self.phase, GamePhase::Hub);
        if is_hub {
            for p in &mut self.players {
                p.second_wind_ready = true;
            }
            return;
        }
        let solo = self.players.len() == 1;
        for p in &mut self.players {
            p.second_wind_ready = solo && !self.solo_second_wind_used;
        }
    }

    pub(super) fn scale_unengaged_enemies_for_party(&mut self) {
        let new_size = self.players.len().max(1);
        if new_size <= self.hp_party_scale_applied || matches!(self.phase, GamePhase::Hub) {
            return;
        }
        let old_size = self.hp_party_scale_applied;
        self.hp_party_scale_applied = new_size;
        for e in &mut self.enemies {
            if !e.activated && (e.hp - e.max_hp).abs() < 0.01 {
                let old_m = Self::party_hp_mult(e.kind, old_size);
                let new_m = Self::party_hp_mult(e.kind, new_size);
                let ratio = new_m / old_m;
                e.max_hp *= ratio;
                e.hp = e.max_hp;
            }
        }
    }

    pub fn add_player(
        &mut self,
        account_id: String,
        name: String,
        robe: RobeColor,
        hat: WizardHat,
    ) -> PlayerId {
        let id = self.next_player_id;
        self.next_player_id += 1;
        let restored = if !matches!(self.phase, GamePhase::Hub) {
            self.stashed_players.remove(&account_id)
        } else {
            None
        };
        let pos = restored
            .as_ref()
            .map(|s| s.pos)
            .unwrap_or_else(|| self.find_safe_hot_join_pos());
        let (aim, hp, max_hp, alive, second_wind_ready, relics, ward_element, ward_hp, heal_cd) =
            if let Some(s) = restored {
                (
                    s.aim,
                    s.hp,
                    s.max_hp,
                    s.alive,
                    s.second_wind_ready,
                    s.relics,
                    s.ward_element,
                    s.ward_hp,
                    s.heal_cd,
                )
            } else {
                (
                    Vec2::new(1.0, 0.0),
                    PLAYER_MAX_HP,
                    PLAYER_MAX_HP,
                    true,
                    false,
                    Vec::new(),
                    None,
                    0.0,
                    0.0,
                )
            };
        self.players.push(Player {
            id,
            account_id,
            name,
            pos,
            vel: Vec2::ZERO,
            aim,
            hp,
            max_hp,
            alive,
            second_wind_ready,
            hub_revive_timer: 0.0,
            robe,
            hat,
            relics,
            queue: Vec::new(),
            status_wet: 0.0,
            status_burn: 0.0,
            status_frozen: 0.0,
            self_frozen: 0.0,
            ward_element,
            ward_hp,
            channeling: None,
            channel_power: 1,
            channel_timer: 0.0,
            channel_just_started: false,
            speed_boost_timer: 0.0,
            heal_cd,
            invuln_timer: 0.0,
            anim_time: 0.0,
            facing_left: false,
            hit_flash: 0.0,
            hit_sfx_cd: 0.0,
            steam_detonator_cd: 0.0,
            flame_grace_timer: 0.0,
            last_acked_seq: 0,
            did_interact_this_tick: false,
            input: PlayerInput::default(),
            pending_actions: Vec::new(),
            bowl_hit_cds: Vec::new(),
        });
        self.sync_solo_second_wind();
        self.scale_unengaged_enemies_for_party();
        id
    }

    pub fn remove_player(&mut self, id: PlayerId) {
        // Stash player progress during an active/paused run so stepping away on mobile
        // (tab suspend / WebSocket reconnect) restores exact tile, HP, and relics!
        if !matches!(self.phase, GamePhase::Hub | GamePhase::GameOver { .. }) {
            if let Some(p) = self.players.iter().find(|p| p.id == id) {
                self.stashed_players.insert(
                    p.account_id.clone(),
                    StashedPlayer {
                        pos: p.pos,
                        aim: p.aim,
                        hp: p.hp,
                        max_hp: p.max_hp,
                        alive: p.alive,
                        second_wind_ready: p.second_wind_ready,
                        relics: p.relics.clone(),
                        ward_element: p.ward_element,
                        ward_hp: p.ward_hp,
                        heal_cd: p.heal_cd,
                    },
                );
            }
        }
        self.players.retain(|p| p.id != id);
        self.sync_solo_second_wind();

        // If a player disconnects during RelicDraft and all remaining players already picked, resume immediately!
        let finish_draft = if let GamePhase::RelicDraft { picked_by, .. } = &self.phase {
            !self.players.is_empty() && self.players.iter().all(|p| picked_by.contains(&p.id))
        } else {
            false
        };
        if finish_draft {
            self.resume_active_run();
        }
    }

    pub fn set_player_loadout(
        &mut self,
        id: PlayerId,
        robe: RobeColor,
        hat: WizardHat,
        display_name: Option<String>,
    ) {
        if let Some(p) = self.players.iter_mut().find(|p| p.id == id) {
            p.robe = robe;
            p.hat = hat;
            if let Some(name) = display_name {
                if !name.trim().is_empty() {
                    p.name = name;
                }
            }
        }
    }

    pub fn set_friendly_fire(&mut self, enabled: bool) {
        self.friendly_fire = enabled;
    }

    pub fn set_paused(&mut self, paused: bool) {
        if paused && matches!(self.phase, GamePhase::ActiveRun { .. } | GamePhase::RelicDraft { .. }) {
            self.paused = true;
            for p in &mut self.players {
                p.pending_actions.clear();
                p.input.move_x = 0.0;
                p.input.move_y = 0.0;
                p.input.cast_forward_down = false;
            }
        } else if !paused {
            self.paused = false;
        }
    }

    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn apply_input(&mut self, id: PlayerId, input: PlayerInput) {
        if let Some(p) = self.players.iter_mut().find(|p| p.id == id) {
            p.input.seq = input.seq;
            p.last_acked_seq = input.seq;
            p.input.move_x = input.move_x;
            p.input.move_y = input.move_y;
            if input.aim_x.abs() > 1e-4 || input.aim_y.abs() > 1e-4 {
                p.input.aim_x = input.aim_x;
                p.input.aim_y = input.aim_y;
                p.aim = Vec2::new(input.aim_x, input.aim_y).normalize_or_zero();
                if p.aim.x < -0.1 {
                    p.facing_left = true;
                } else if p.aim.x > 0.1 {
                    p.facing_left = false;
                }
            }
            p.input.cast_forward_down = input.cast_forward_down;

            if !input.actions.is_empty() {
                for &act in input.actions.iter().take(MAX_ACTIONS_PER_TICK) {
                    if p.pending_actions.len() < MAX_ACTIONS_PER_TICK {
                        p.pending_actions.push(act);
                    }
                }
            } else {
                // Legacy single-slot fields translated into ordered actions for backwards compatibility.
                if input.queue_clear && p.pending_actions.len() < MAX_ACTIONS_PER_TICK {
                    p.pending_actions.push(InputAction::Clear);
                }
                if let Some(elem) = input.queue_push {
                    if p.pending_actions.len() < MAX_ACTIONS_PER_TICK {
                        p.pending_actions.push(InputAction::Push(elem));
                    }
                }
                if input.interact_trigger && p.pending_actions.len() < MAX_ACTIONS_PER_TICK {
                    p.pending_actions.push(InputAction::Interact);
                }
                if input.cast_self_trigger && p.pending_actions.len() < MAX_ACTIONS_PER_TICK {
                    p.pending_actions.push(InputAction::Cast(CastMode::SelfCast));
                } else if input.cast_aoe_trigger && p.pending_actions.len() < MAX_ACTIONS_PER_TICK {
                    p.pending_actions.push(InputAction::Cast(CastMode::AoE));
                } else if input.cast_forward_trigger
                    && p.pending_actions.len() < MAX_ACTIONS_PER_TICK
                {
                    p.pending_actions.push(InputAction::Cast(CastMode::Forward));
                }
            }
        }
    }

    pub fn pick_relic(&mut self, id: PlayerId, relic: RelicKind) {
        let mut finish_draft = false;
        let mut picked_pos: Option<Vec2> = None;
        let mut granted_relic = relic;
        if let GamePhase::RelicDraft {
            choices,
            picked_by,
            ..
        } = &mut self.phase
        {
            if !choices.contains(&relic) || picked_by.contains(&id) {
                return;
            }
            if let Some(p) = self.players.iter_mut().find(|p| p.id == id) {
                // Never waste a player's pick on a relic they already own if an unowned choice exists!
                if p.relics.contains(&relic) {
                    if let Some(&alt) = choices.iter().find(|r| !p.relics.contains(r)) {
                        granted_relic = alt;
                        p.relics.push(alt);
                    }
                } else {
                    p.relics.push(relic);
                }
                picked_by.push(id);
                picked_pos = Some(p.pos);
            }
            if self.players.iter().all(|p| picked_by.contains(&p.id)) {
                finish_draft = true;
            }
        }
        if let Some(pos) = picked_pos {
            self.pending_events.push(SimEvent::RelicPicked {
                player_id: id,
                relic: granted_relic,
            });
            self.spawn_floating_text(pos, format!("+{}", granted_relic.name()), [255, 224, 96], 1.2);
        }
        if finish_draft {
            self.resume_active_run();
        }
    }

    pub(super) fn resume_active_run(&mut self) {
        self.phase = GamePhase::ActiveRun {
            floor: self.current_floor,
            seed: self.current_seed,
            elapsed_secs: self.run_elapsed_secs,
            rooms_cleared: self.rooms_cleared,
            total_combat_rooms: self.total_combat_rooms,
        };
    }

    pub(super) fn start_floor(&mut self, seed: u64, floor: u8, keep_relics: bool) {
        self.paused = false;
        if !keep_relics {
            self.stashed_players.clear();
        }
        self.current_floor = floor;
        self.current_seed = seed;
        self.run_elapsed_secs = 0.0;
        self.rooms_cleared = 0;
        self.relic_draft_done = false;
        self.boss_sealed = false;
        self.solo_second_wind_used = false;
        self.active_room_id = 0;
        self.summon_progress = 0.0;
        self.players_on_summon = 0;
        self.floating_texts.clear();
        self.flow_timer = 0.0;

        self.map = generate_procedural_floor(seed, floor);
        self.total_combat_rooms = self
            .map
            .rooms
            .iter()
            .filter(|r| r.kind == RoomKind::Combat)
            .count() as u8;
        self.populate_entities_from_map(floor);

        let solo = self.players.len() == 1;
        let spawns = self.map.spawn_points.clone();
        for (i, p) in self.players.iter_mut().enumerate() {
            let (sx, sy) = if spawns.is_empty() {
                (8.5, 6.5)
            } else {
                spawns[i % spawns.len()]
            };
            p.pos = Vec2::new(sx, sy);
            p.vel = Vec2::ZERO;
            p.hp = p.max_hp;
            p.alive = true;
            p.second_wind_ready = solo;
            p.status_wet = 0.0;
            p.status_burn = 0.0;
            p.status_frozen = 0.0;
            p.self_frozen = 0.0;
            p.ward_element = None;
            p.ward_hp = 0.0;
            p.channeling = None;
            p.heal_cd = 0.0;
            p.invuln_timer = 0.0;
            p.queue.clear();
            if !keep_relics {
                p.relics.clear();
            }
        }

        self.resume_active_run();
        self.pending_events.push(SimEvent::RunStarted { seed, floor });
        if floor == 1 {
            let accounts: Vec<String> = self.players.iter().map(|p| p.account_id.clone()).collect();
            for acc in accounts {
                self.record_stat_delta(acc, |d| d.run_started = true);
            }
        }
    }

    pub fn continue_endless(&mut self) {
        let next_floor = self.current_floor.saturating_add(1).max(1);
        // Preserve the run's root seed across floors so `pick_biome_for_floor(seed, floor)`
        // steps through its non-repeating 6-biome permutation without accidental repeats!
        let run_seed = if self.current_seed == 0 {
            self.rng.gen::<u64>()
        } else {
            self.current_seed
        };
        self.start_floor(run_seed, next_floor, true);
    }

    pub fn return_to_hub(&mut self) {
        self.paused = false;
        self.stashed_players.clear();
        self.map = build_hub_map();
        self.current_floor = 0;
        self.current_seed = 0;
        self.run_elapsed_secs = 0.0;
        self.rooms_cleared = 0;
        self.total_combat_rooms = 0;
        self.relic_draft_done = false;
        self.boss_sealed = false;
        self.solo_second_wind_used = false;
        self.active_room_id = 0;
        self.summon_progress = 0.0;
        self.players_on_summon = 0;
        self.floating_texts.clear();
        self.flow_timer = 0.0;
        self.phase = GamePhase::Hub;
        self.populate_entities_from_map(0);

        let spawns = self.map.spawn_points.clone();
        for (i, p) in self.players.iter_mut().enumerate() {
            let (sx, sy) = if spawns.is_empty() {
                (7.5, 6.5)
            } else {
                spawns[i % spawns.len()]
            };
            p.pos = Vec2::new(sx, sy);
            p.vel = Vec2::ZERO;
            p.hp = p.max_hp;
            p.alive = true;
            p.second_wind_ready = true;
            p.relics.clear();
            p.queue.clear();
            p.status_wet = 0.0;
            p.status_burn = 0.0;
            p.status_frozen = 0.0;
            p.self_frozen = 0.0;
            p.ward_element = None;
            p.ward_hp = 0.0;
            p.channeling = None;
        }
    }

    pub(super) fn record_stat_delta(&mut self, account_id: String, f: impl FnOnce(&mut StatDelta)) {
        if let Some(existing) = self.stat_deltas.iter_mut().find(|d| d.account_id == account_id) {
            f(existing);
        } else {
            let mut delta = StatDelta {
                account_id,
                ..Default::default()
            };
            f(&mut delta);
            self.stat_deltas.push(delta);
        }
    }

    pub fn drain_stat_deltas(&mut self) -> Vec<StatDelta> {
        std::mem::take(&mut self.stat_deltas)
    }
}
