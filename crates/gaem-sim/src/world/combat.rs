use gaem_proto::{EnemyKind, PlayerId, PropKind, RelicKind, SimEvent, TileKind};
use glam::Vec2;
use rand::Rng;

use crate::dungeon::PuzzleTriggerKind;

use super::tables::PLAYER_INVULN_SECS;
use super::{
    DamageKind, World, DOT_HIT_SFX_COOLDOWN, ENEMY_EPITAPHS, FF_EPITAPHS, LICH_VULNERABLE_SECS,
};

/// Named specification for damage dealt to an enemy, eliminating positional boolean traps.
#[derive(Debug, Clone, Copy)]
pub(super) struct DamageSpec {
    pub amount: f32,
    pub kind: DamageKind,
    pub source_pos: Vec2,
    pub attacker: Option<PlayerId>,
    pub ignores_armor: bool,
    pub breaks_boss_ward: bool,
    pub heavy: bool,
    pub is_dot: bool,
}

impl DamageSpec {
    pub(super) fn new(
        amount: f32,
        kind: DamageKind,
        source_pos: Vec2,
        attacker: Option<PlayerId>,
    ) -> Self {
        Self {
            amount,
            kind,
            source_pos,
            attacker,
            ignores_armor: false,
            breaks_boss_ward: false,
            heavy: false,
            is_dot: false,
        }
    }
}

/// Named specification for radial AoE bursts, separating armor-piercing from boss-ward shattering.
#[derive(Debug, Clone, Copy)]
pub(super) struct AoeBurstSpec {
    pub center: Vec2,
    pub radius: f32,
    pub damage: f32,
    pub kind: DamageKind,
    pub owner: Option<PlayerId>,
    pub knockback: f32,
    pub ignores_armor: bool,
    pub breaks_boss_ward: bool,
}

impl World {
    // -------------------------------------------------------------------------
    // Damage, Puzzle Doors, Cracked Walls & Collision Helpers
    // -------------------------------------------------------------------------
    pub(super) fn damage_enemy(&mut self, eidx: usize, spec: DamageSpec) {
        let mut amount = spec.amount;
        let kind = spec.kind;
        let source_pos = spec.source_pos;
        let attacker = spec.attacker;
        let ignores_armor = spec.ignores_armor;
        let breaks_boss_ward = spec.breaks_boss_ward;
        let heavy = spec.heavy;
        let is_dot = spec.is_dot;
        if eidx >= self.enemies.len() || self.enemies[eidx].hp <= 0.0 {
            return;
        }
        self.enemies[eidx].activated = true;
        if attacker.is_some() {
            self.enemies[eidx].last_attacker = attacker;
        }

        let ekind = self.enemies[eidx].kind;
        let epos = self.enemies[eidx].pos;

        // FrostWraith immunity & weakness
        if ekind == EnemyKind::FrostWraith {
            if kind == DamageKind::Ice {
                return;
            }
            if matches!(kind, DamageKind::Fire | DamageKind::Steam) {
                amount *= 2.0;
            }
        }

        // Wet + Shock synergy!
        let wet_shock = kind == DamageKind::Shock && self.enemies[eidx].status_wet > 0.0;
        if wet_shock {
            amount *= if ekind == EnemyKind::DreadKnight { 2.5 } else { 2.2 };
        }

        // DreadKnight frontal 120° armor (blocks 80% unless bypassed or shattered by Boulder Crush!)
        if ekind == EnemyKind::DreadKnight
            && !ignores_armor
            && !wet_shock
            && self.enemies[eidx].armor_broken_timer <= 0.0
        {
            let to_src = (source_pos - epos).normalize_or_zero();
            let facing = self.enemies[eidx].facing.normalize_or_zero();
            if to_src.dot(facing) > 0.5 {
                amount *= 0.2;
            }
        }

        // Reliquary Lich ward
        if ekind == EnemyKind::ReliquaryLich && self.enemies[eidx].ward_active {
            if breaks_boss_ward {
                self.enemies[eidx].ward_active = false;
                self.enemies[eidx].ward_hp = 0.0;
                self.enemies[eidx].ward_vulnerable_timer = LICH_VULNERABLE_SECS;
                let phase = self.enemies[eidx].boss_phase;
                self.pending_events.push(SimEvent::BossWardBreak {
                    x: epos.x,
                    y: epos.y,
                    phase,
                });
                self.spawn_floating_text(epos, "WARD SHATTERED!", [255, 224, 72], 1.4);
                self.hitstop_secs = self.hitstop_secs.max(0.08);
                self.shake_intensity = self.shake_intensity.max(0.9);
            } else {
                amount *= 0.05;
            }
        }

        if amount <= 0.01 {
            return;
        }

        if ekind == EnemyKind::TrainingDummy {
            self.enemies[eidx].hp = (self.enemies[eidx].hp - amount).max(1.0);
            self.enemies[eidx].dummy_regen_timer = 2.0;
        } else {
            self.enemies[eidx].hp -= amount;
        }
        self.enemies[eidx].hit_flash = 1.0;

        // Tick-rate-independent HitImpact emission: instant hits always fire, DoTs rate-limited per enemy!
        let emit_hit = if is_dot && !heavy {
            if self.enemies[eidx].hit_sfx_cd <= 0.0 {
                self.enemies[eidx].hit_sfx_cd = DOT_HIT_SFX_COOLDOWN;
                true
            } else {
                false
            }
        } else {
            amount >= 1.5 || heavy
        };
        if emit_hit {
            self.pending_events.push(SimEvent::HitImpact {
                x: epos.x,
                y: epos.y,
                amount,
                friendly_fire: false,
                heavy: heavy || wet_shock,
            });
        }
    }

    pub(super) fn damage_player(
        &mut self,
        target_id: PlayerId,
        mut amount: f32,
        kind: DamageKind,
        attacker: Option<PlayerId>,
        is_dot: bool,
    ) {
        let Some(pidx) = self.players.iter().position(|p| p.id == target_id) else {
            return;
        };
        if !self.players[pidx].alive || self.players[pidx].self_frozen > 0.0 {
            return;
        }
        if attacker.is_some() && !self.friendly_fire {
            return;
        }
        // Post-hit invulnerability frames protect against multi-mob melee/contact shred!
        if !is_dot && attacker.is_none() && self.players[pidx].invuln_timer > 0.0 {
            return;
        }
        if self.players[pidx].has_relic(RelicKind::CursedOvercharge) {
            amount *= 1.2;
        }

        // Personal elemental ward absorption
        if self.players[pidx].ward_hp > 0.0 {
            let resists = self.players[pidx].ward_element == kind.to_element();
            let ward_cost = if resists { amount * 0.5 } else { amount };
            if self.players[pidx].ward_hp >= ward_cost {
                self.players[pidx].ward_hp -= ward_cost;
                amount = 0.0;
            } else {
                let absorbed = self.players[pidx].ward_hp * if resists { 2.0 } else { 1.0 };
                self.players[pidx].ward_hp = 0.0;
                self.players[pidx].ward_element = None;
                amount = (amount - absorbed).max(0.0);
            }
        }

        if amount <= 0.01 {
            return;
        }

        self.players[pidx].hp -= amount;
        self.players[pidx].hit_flash = 1.0;
        if !is_dot && attacker.is_none() && self.players[pidx].hp > 0.0 {
            self.players[pidx].invuln_timer = self.players[pidx].invuln_timer.max(PLAYER_INVULN_SECS);
        }
        let pos = self.players[pidx].pos;
        let emit_hit = if is_dot {
            if self.players[pidx].hit_sfx_cd <= 0.0 {
                self.players[pidx].hit_sfx_cd = DOT_HIT_SFX_COOLDOWN;
                true
            } else {
                false
            }
        } else {
            amount >= 1.5
        };
        if emit_hit {
            self.pending_events.push(SimEvent::HitImpact {
                x: pos.x,
                y: pos.y,
                amount,
                friendly_fire: attacker.is_some(),
                heavy: amount >= 20.0,
            });
        }

        if self.players[pidx].hp <= 0.0 {
            let (killer_name, is_ff) = match attacker {
                Some(aid) => {
                    let name = self
                        .players
                        .iter()
                        .find(|p| p.id == aid)
                        .map(|p| p.name.clone())
                        .unwrap_or_else(|| "Wizard".to_string());
                    (name, true)
                }
                None => ("The Crypt".to_string(), false),
            };
            self.handle_player_down(target_id, killer_name, attacker, is_ff);
        }
    }

    /// Applies a telegraphed enemy melee hit with i-frame gating AND crisp radial knockback separation!
    pub(super) fn damage_player_melee(
        &mut self,
        target_id: PlayerId,
        amount: f32,
        kind: DamageKind,
        attacker_pos: Vec2,
    ) -> bool {
        let Some(pidx) = self.players.iter().position(|p| p.id == target_id) else {
            return false;
        };
        if !self.players[pidx].alive
            || self.players[pidx].self_frozen > 0.0
            || self.players[pidx].invuln_timer > 0.0
        {
            return false;
        }
        let p_pos = self.players[pidx].pos;
        let hp_before = self.players[pidx].hp;
        let ward_before = self.players[pidx].ward_hp;
        self.damage_player(target_id, amount, kind, None, false);
        if let Some(pidx2) = self.players.iter().position(|p| p.id == target_id) {
            if self.players[pidx2].alive {
                let away = (p_pos - attacker_pos).normalize_or_zero();
                let kb_dir = if away.length_squared() > 1e-4 { away } else { Vec2::X };
                self.players[pidx2].vel += kb_dir * 7.2;
                self.players[pidx2].invuln_timer = self.players[pidx2].invuln_timer.max(PLAYER_INVULN_SECS);
            }
            return self.players[pidx2].hp < hp_before || self.players[pidx2].ward_hp < ward_before;
        }
        true
    }

    pub(super) fn handle_player_down(
        &mut self,
        victim_id: PlayerId,
        killer_name: String,
        killer_player: Option<PlayerId>,
        friendly_fire: bool,
    ) {
        let Some(pidx) = self.players.iter().position(|p| p.id == victim_id) else {
            return;
        };

        // Solo Second Wind phoenix revive!
        if self.players.len() == 1 && self.players[pidx].second_wind_ready {
            self.players[pidx].second_wind_ready = false;
            self.solo_second_wind_used = true;
            self.players[pidx].hp = self.players[pidx].max_hp * 0.65;
            self.players[pidx].status_burn = 0.0;
            self.players[pidx].status_frozen = 0.0;
            let pos = self.players[pidx].pos;
            self.apply_aoe_burst(AoeBurstSpec {
                center: pos,
                radius: 3.8,
                damage: 30.0,
                kind: DamageKind::Fire,
                owner: Some(victim_id),
                knockback: 9.0,
                ignores_armor: false,
                breaks_boss_ward: false,
            });
            self.pending_events.push(SimEvent::PlayerRevived {
                player_id: victim_id,
            });
            self.spawn_floating_text(pos, "SECOND WIND!", [255, 210, 80], 1.4);
            return;
        }

        self.players[pidx].alive = false;
        self.players[pidx].hp = 0.0;
        self.players[pidx].channeling = None;
        self.players[pidx].queue.clear();
        self.players[pidx].hub_revive_timer = 2.0;

        let epitaph = if friendly_fire {
            FF_EPITAPHS[self.rng.gen_range(0..FF_EPITAPHS.len())].to_string()
        } else {
            ENEMY_EPITAPHS[self.rng.gen_range(0..ENEMY_EPITAPHS.len())].to_string()
        };

        if friendly_fire {
            if let Some(kid) = killer_player {
                if kid != victim_id {
                    if let Some(acc) = self
                        .players
                        .iter()
                        .find(|p| p.id == kid)
                        .map(|p| p.account_id.clone())
                    {
                        self.record_stat_delta(acc, |d| d.friendly_fire_kills += 1);
                    }
                }
            }
        }

        self.pending_events.push(SimEvent::PlayerDown {
            player_id: victim_id,
            killer_name,
            friendly_fire,
            epitaph,
        });
    }

    pub(super) fn apply_aoe_burst(&mut self, spec: AoeBurstSpec) {
        let AoeBurstSpec {
            center,
            radius,
            damage,
            kind,
            owner,
            knockback,
            ignores_armor,
            breaks_boss_ward,
        } = spec;
        let reached_enemies: Vec<usize> = self
            .enemies
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.hp > 0.0
                    && e.kind != EnemyKind::FriendlySkull
                    && e.pos.distance(center) <= radius + e.radius
                    && self.aoe_reaches(center, e.pos)
            })
            .map(|(eidx, _)| eidx)
            .collect();
        for &eidx in &reached_enemies {
            let e = &mut self.enemies[eidx];
            let diff = e.pos - center;
            let dist = diff.length();
            let dir = if dist > 0.05 { diff / dist } else { Vec2::new(1.0, 0.0) };
            e.vel += dir * knockback;
            if knockback > 0.5 {
                e.knockback_timer = e.knockback_timer.max(0.65);
                if owner.is_some() {
                    e.last_attacker = owner;
                }
            }
            match kind {
                DamageKind::Fire => e.status_burn = e.status_burn.max(3.0),
                DamageKind::Ice if e.kind != EnemyKind::FrostWraith => {
                    e.status_frozen = e.status_frozen.max(2.0)
                }
                DamageKind::Steam => e.status_wet = e.status_wet.max(6.0),
                _ => {}
            }
        }
        for eidx in reached_enemies {
            self.damage_enemy(
                eidx,
                DamageSpec {
                    amount: damage,
                    kind,
                    source_pos: center,
                    attacker: owner,
                    ignores_armor,
                    breaks_boss_ward,
                    heavy: damage >= 45.0,
                    is_dot: false,
                },
            );
        }

        // Affect props in AoE (exhaustive treatment of every PropKind)
        let mut casks = Vec::new();
        let mut bones = Vec::new();
        let mut mines = Vec::new();
        let mut prisms_thermal = Vec::new();
        let mut prisms_kinetic = Vec::new();
        let mut ice_walls = Vec::new();
        let mut domes = Vec::new();
        let mut vines_to_burn = Vec::new();
        let mut campfires_douse = Vec::new();
        let mut campfires_relight = Vec::new();

        let mut props_in_range: Vec<usize> = Vec::new();
        for (i, prop) in self.props.iter().enumerate() {
            if !prop.active {
                continue;
            }
            let dist = prop.pos.distance(center);
            if dist <= radius + prop.radius && self.aoe_reaches(center, prop.pos) {
                props_in_range.push(i);
            }
        }
        for i in props_in_range {
            let prop = &mut self.props[i];
            match prop.kind {
                PropKind::OilCask => {
                    if kind == DamageKind::Fire {
                        casks.push(i);
                    }
                }
                PropKind::BonePile => {
                    if kind == DamageKind::Fire {
                        bones.push(i);
                    }
                }
                PropKind::MagmaMine => {
                    if matches!(kind, DamageKind::Fire | DamageKind::Shock) {
                        mines.push(i);
                    }
                }
                PropKind::ShieldDome => {
                    if kind == DamageKind::Fire {
                        prop.heat += 0.65;
                        if prop.heat >= 1.0 {
                            domes.push(i);
                        }
                    }
                }
                PropKind::GlassPrism => {
                    if kind == DamageKind::Fire {
                        prop.heat = (prop.heat + 0.9).min(2.0);
                    } else if kind == DamageKind::Ice && prop.heat >= 0.45 {
                        prisms_thermal.push(i);
                    } else if damage >= 50.0 {
                        prisms_kinetic.push(i);
                    }
                }
                PropKind::IceWall => {
                    if kind == DamageKind::Shock {
                        ice_walls.push(i);
                    }
                }
                PropKind::Campfire => {
                    if kind == DamageKind::Ice && prop.heat > 0.1 {
                        campfires_douse.push(i);
                    } else if kind == DamageKind::Fire && prop.heat <= 0.1 {
                        campfires_relight.push(i);
                    }
                }
                PropKind::StoneBoulder
                | PropKind::ShieldMonolith
                | PropKind::TeslaTurret
                | PropKind::MoltenBell
                | PropKind::Brazier
                | PropKind::LanternPost
                | PropKind::ConduitGrate
                | PropKind::RelicPickup
                | PropKind::CursedAltarProp => {}
            }
            if kind == DamageKind::Fire && prop.vine_bound {
                vines_to_burn.push(i);
            }
        }
        for idx in vines_to_burn {
            self.burn_vine_prop(idx, owner);
        }
        for idx in campfires_douse {
            self.douse_campfire(idx);
        }
        for idx in campfires_relight {
            self.relight_campfire(idx);
        }
        for idx in casks {
            // Staggered 0.12s chain-detonation fuse when caught in an explosion/fire AoE!
            self.ignite_oil_cask(idx, owner, true);
        }
        for idx in bones {
            self.cremate_bone_pile(idx, owner);
        }
        for idx in mines {
            self.detonate_magma_mine(idx, owner);
        }
        for idx in domes {
            self.convert_dome_to_molten_bell(idx, owner);
        }
        for idx in prisms_thermal {
            self.shatter_prism(idx, true, owner);
        }
        for idx in prisms_kinetic {
            self.shatter_prism(idx, false, owner);
        }
        for idx in ice_walls {
            self.shatter_ice_wall(idx, owner);
        }

        // Friendly fire on players (respects wall LOS!)
        if self.friendly_fire {
            let targets: Vec<PlayerId> = self
                .players
                .iter()
                .filter(|p| {
                    p.alive
                        && p.pos.distance(center) <= radius
                        && (Some(p.id) != owner || damage >= 50.0)
                        && self.aoe_reaches(center, p.pos)
                })
                .map(|p| p.id)
                .collect();
            for tid in targets {
                let scale = if Some(tid) == owner { 0.35 } else { 0.55 };
                self.damage_player(tid, damage * scale, kind, owner, false);
            }
        }
    }

    pub(super) fn trigger_puzzle_tile(&mut self, kind: PuzzleTriggerKind, tile: (u16, u16)) {
        let mut opened_gates = Vec::new();
        for link in &mut self.map.puzzle_links {
            if !link.unlocked && link.trigger_kind == kind && link.trigger_tile == tile {
                link.unlocked = true;
                opened_gates.extend(link.gate_tiles.iter().copied());
            }
        }
        if !opened_gates.is_empty() {
            let mut sum = Vec2::ZERO;
            for &(gx, gy) in &opened_gates {
                self.map.set_tile(gx, gy, TileKind::PortcullisOpen);
                sum += Vec2::new(gx as f32 + 0.5, gy as f32 + 0.5);
            }
            self.flow_timer = 0.0;
            let center = sum / opened_gates.len() as f32;
            self.pending_events.push(SimEvent::DoorOpened {
                x: center.x,
                y: center.y,
            });
            self.spawn_floating_text(center, "GATE UNLOCKED!", [120, 255, 160], 1.25);
            self.shake_intensity = self.shake_intensity.max(0.35);
        }
    }

    pub(super) fn break_cracked_walls_in_radius(&mut self, center: Vec2, radius: f32) {
        let min_x = (center.x - radius).floor().max(1.0) as u16;
        let max_x = (center.x + radius).ceil().min((self.map.width - 2) as f32) as u16;
        let min_y = (center.y - radius).floor().max(1.0) as u16;
        let max_y = (center.y + radius).ceil().min((self.map.height - 2) as f32) as u16;
        for ty in min_y..=max_y {
            for tx in min_x..=max_x {
                if self.map.tile(tx as i32, ty as i32) == TileKind::CrackedWall
                    && Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5).distance(center) <= radius + 0.5
                {
                    self.break_cracked_wall_tile(tx, ty);
                }
            }
        }
    }

    pub(super) fn break_cracked_wall_tile(&mut self, tx: u16, ty: u16) {
        if self.map.tile(tx as i32, ty as i32) != TileKind::CrackedWall {
            return;
        }
        self.map.set_tile(tx, ty, TileKind::Floor);
        self.flow_timer = 0.0;
        let pos = Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5);
        self.trigger_puzzle_tile(PuzzleTriggerKind::BlastSeal, (tx, ty));
        if self.map.secret_wall_tiles.contains(&(tx, ty)) {
            // Clear the entire secret archway for easy passage
            for &(sx, sy) in &self.map.secret_wall_tiles.clone() {
                if self.map.tile(sx as i32, sy as i32) == TileKind::CrackedWall {
                    self.map.set_tile(sx, sy, TileKind::Floor);
                }
            }
            if let Some(srid) = self.map.secret_room_id {
                if let Some(r) = self.map.rooms.iter_mut().find(|r| r.id == srid) {
                    if !r.discovered {
                        r.discovered = true;
                        self.pending_events.push(SimEvent::SecretFound { x: pos.x, y: pos.y });
                        self.spawn_floating_text(pos, "SECRET FOUND!", [255, 224, 96], 1.35);
                    }
                }
            }
        }
    }

}
