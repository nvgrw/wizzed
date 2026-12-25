use wizzed_proto::{
    CastMode, ChannelKind, Element, EnemyKind, GamePhase, InputAction, PlayerId, ProjectileKind,
    PropKind, RelicKind, SimEvent, TileKind, TileOverlayKind,
};
use glam::Vec2;

use crate::spells::{
    channel_kind_for_forward, classify_spell, generate_chant, NovaElement, SpellAction,
};

use super::combat::{AoeBurstSpec, DamageSpec};
use super::physics::{dist_sq_point_to_segment, rotate_vec2};
use super::tables::{
    BRAZIER_WARMTH_RANGE, FIREBALL_TIERS, PLAYER_HEAL_ALLY_HP, PLAYER_HEAL_ALLY_RADIUS,
    PLAYER_HEAL_COOLDOWN, PLAYER_HEAL_SELF_HP,
};
use super::{DamageKind, Projectile, World, CHANNEL_MAX_SECS, PLAYER_RADIUS};

impl World {
    // -------------------------------------------------------------------------
    // Players & Spell Casting
    // -------------------------------------------------------------------------
    pub(super) fn step_players(&mut self, dt: f32) {
        let player_ids: Vec<PlayerId> = self.players.iter().map(|p| p.id).collect();
        let is_hub = matches!(self.phase, GamePhase::Hub);

        for pid in player_ids {
            let Some(pidx) = self.players.iter().position(|p| p.id == pid) else {
                continue;
            };

            // Status timers & hub auto-revive
            if !self.players[pidx].alive {
                if is_hub {
                    self.players[pidx].hub_revive_timer -= dt;
                    if self.players[pidx].hub_revive_timer <= 0.0 {
                        self.players[pidx].alive = true;
                        self.players[pidx].hp = self.players[pidx].max_hp;
                        self.pending_events.push(SimEvent::PlayerRevived { player_id: pid });
                    }
                }
                continue;
            }

            {
                let p_pos_warm = self.players[pidx].pos;
                let near_brazier = self.props.iter().any(|pr| {
                    super::prop_is_lit_fire(pr.kind, pr.active, pr.heat)
                        && pr.pos.distance(p_pos_warm) <= BRAZIER_WARMTH_RANGE
                });
                let dry_mult = if near_brazier { 3.0 } else { 1.0 };

                let p = &mut self.players[pidx];
                p.hit_flash = (p.hit_flash - dt * 4.0).max(0.0);
                p.hit_sfx_cd = (p.hit_sfx_cd - dt).max(0.0);
                p.steam_detonator_cd = (p.steam_detonator_cd - dt).max(0.0);
                p.flame_grace_timer = (p.flame_grace_timer - dt).max(0.0);
                p.status_wet = (p.status_wet - dt * dry_mult).max(0.0);
                p.status_burn = (p.status_burn - dt).max(0.0);
                p.status_frozen = (p.status_frozen - dt * dry_mult).max(0.0);
                p.self_frozen = (p.self_frozen - dt).max(0.0);
                p.speed_boost_timer = (p.speed_boost_timer - dt).max(0.0);
                p.heal_cd = (p.heal_cd - dt).max(0.0);
                p.invuln_timer = (p.invuln_timer - dt).max(0.0);
                p.did_interact_this_tick = false;
                for (_, cd) in &mut p.bowl_hit_cds {
                    *cd -= dt;
                }
                p.bowl_hit_cds.retain(|(_, cd)| *cd > 0.0);

                // Burn DoT
                if p.status_burn > 0.0 && p.self_frozen <= 0.0 {
                    p.hp -= 6.0 * dt;
                }
            }

            if self.players[pidx].hp <= 0.0 {
                self.handle_player_down(pid, "Burning".to_string(), None, false);
                continue;
            }

            // Walk-over pickups (RelicPickup)
            self.check_player_pickups(pidx);

            // Process ordered discrete actions (Push / Clear / Cast / Interact) in exact sequence!
            let actions = std::mem::take(&mut self.players[pidx].pending_actions);
            for act in actions {
                if !self.players[pidx].alive {
                    break;
                }
                match act {
                    InputAction::Clear => {
                        self.players[pidx].queue.clear();
                    }
                    InputAction::Push(elem) => {
                        let q = &mut self.players[pidx].queue;
                        if q.len() >= 3 {
                            q.remove(0);
                        }
                        q.push(elem);
                    }
                    InputAction::Interact => {
                        self.players[pidx].did_interact_this_tick = true;
                        self.handle_player_interact_action(pidx);
                    }
                    InputAction::CastHeal => {
                        self.cast_player_heal(pid);
                    }
                    InputAction::Cast(mode) => {
                        if mode == CastMode::SelfCast && self.players[pidx].queue.is_empty() {
                            self.cast_player_heal(pid);
                        } else if self.players[pidx].self_frozen <= 0.0
                            && !self.players[pidx].queue.is_empty()
                        {
                            self.cast_player_spell(pid, mode);
                        }
                    }
                }
            }

            // Auto-start forward channeled beam when holding cast_forward_down with a beam queue
            if self.players[pidx].alive
                && self.players[pidx].self_frozen <= 0.0
                && !self.players[pidx].queue.is_empty()
                && self.players[pidx].input.cast_forward_down
                && self.players[pidx].channeling.is_none()
                && channel_kind_for_forward(&self.players[pidx].queue).is_some()
            {
                self.cast_player_spell(pid, CastMode::Forward);
            }

            if !self.players[pidx].alive {
                continue;
            }

            // Step player motion through shared `wizzed_proto::movement::step_player_motion`
            let cur_pos = self.players[pidx].pos;
            let pre_vel = self.players[pidx].vel;
            let move_sq = {
                let p = &self.players[pidx];
                p.input.move_x * p.input.move_x + p.input.move_y * p.input.move_y
            };
            if self.players[pidx].self_frozen <= 0.0 && move_sq > 0.01 {
                self.players[pidx].anim_time =
                    (self.players[pidx].anim_time + dt * 7.0).rem_euclid(4096.0);
            }
            let (new_pos, new_vel) = self.step_player_physics(pidx, dt);
            self.players[pidx].pos = new_pos;
            self.players[pidx].vel = new_vel;

            // Self-Freeze Bowling smash through enemies (swept segment test for 20Hz parity)!
            if self.players[pidx].self_frozen > 0.0 && pre_vel.length() > 2.4 {
                self.check_self_freeze_bowling(pidx, cur_pos, new_pos, pre_vel);
            }
        }
    }

    pub(super) fn check_player_pickups(&mut self, pidx: usize) {
        let p_pos = self.players[pidx].pos;
        let pid = self.players[pidx].id;

        let mut collected_idx = None;
        for (i, prop) in self.props.iter().enumerate() {
            if !prop.active {
                continue;
            }
            if prop.kind == PropKind::RelicPickup && prop.pos.distance(p_pos) < 1.15 {
                collected_idx = Some(i);
                break;
            }
        }

        if let Some(idx) = collected_idx {
            if let Some(relic) = self.props[idx].relic_kind {
                self.props[idx].active = false;
                if !self.players[pidx].relics.contains(&relic) {
                    self.players[pidx].relics.push(relic);
                }
                self.pending_events.push(SimEvent::RelicPicked {
                    player_id: pid,
                    relic,
                });
                self.spawn_floating_text(p_pos, format!("+{}", relic.name()), [255, 224, 96], 1.2);
            }
        }
    }

    pub(super) fn handle_player_interact_action(&mut self, pidx: usize) {
        let p_pos = self.players[pidx].pos;
        let pid = self.players[pidx].id;

        let mut altar_idx = None;
        let mut reset_boulder_idx = None;
        let mut reset_prism_ped: Option<(u16, u16)> = None;
        for (i, prop) in self.props.iter().enumerate() {
            if !prop.active {
                continue;
            }
            let dist = prop.pos.distance(p_pos);
            if prop.kind == PropKind::CursedAltarProp && dist < 1.8 {
                altar_idx = Some(i);
                break;
            }
            if prop.kind == PropKind::StoneBoulder {
                if let Some((hx, hy)) = prop.pedestal_tile {
                    let home = Vec2::new(hx as f32 + 0.5, hy as f32 + 0.5);
                    if prop.pos.distance(home) > 0.8 && (dist < 2.1 || p_pos.distance(home) < 2.1) {
                        reset_boulder_idx = Some((i, home));
                    }
                }
            }
        }
        if altar_idx.is_none() && reset_boulder_idx.is_none() {
            for ped in &self.map.prism_pedestals {
                let ped_pos = Vec2::new(ped.tile.0 as f32 + 0.5, ped.tile.1 as f32 + 0.5);
                if p_pos.distance(ped_pos) <= 2.5 {
                    reset_prism_ped = Some(ped.tile);
                    break;
                }
            }
        }

        if let Some(idx) = altar_idx {
            self.props[idx].active = false;
            let relic = self.props[idx]
                .relic_kind
                .unwrap_or(RelicKind::CursedOvercharge);
            if !self.players[pidx].relics.contains(&relic) {
                self.players[pidx].relics.push(relic);
            }
            // Cursed pact costs 20% max HP (non-lethal)
            let cost = self.players[pidx].max_hp * 0.20;
            self.players[pidx].hp = (self.players[pidx].hp - cost).max(1.0);
            self.pending_events.push(SimEvent::RelicPicked {
                player_id: pid,
                relic,
            });
            self.spawn_floating_text(p_pos, format!("CURSED: {}!", relic.name()), [210, 90, 255], 1.25);
        } else if let Some((idx, home)) = reset_boulder_idx {
            self.props[idx].pos = home;
            self.props[idx].vel = Vec2::ZERO;
            self.props[idx].stuck_timer = 0.0;
            self.spawn_floating_text(home, "BOULDER RESET!", [160, 235, 255], 1.05);
        } else if let Some(ped_tile) = reset_prism_ped {
            let ped_pos = Vec2::new(ped_tile.0 as f32 + 0.5, ped_tile.1 as f32 + 0.5);
            if let Some(existing) = self.props.iter_mut().find(|p| {
                p.active && p.kind == PropKind::GlassPrism && p.pedestal_tile == Some(ped_tile)
            }) {
                existing.pos = ped_pos;
                existing.vel = Vec2::ZERO;
                existing.stuck_timer = 0.0;
            } else {
                let id = self.alloc_entity_id();
                self.props.push(Self::make_prop(
                    id,
                    PropKind::GlassPrism,
                    ped_pos,
                    None,
                    None,
                    Some(ped_tile),
                ));
            }
            if let Some(ped) = self.map.prism_pedestals.iter_mut().find(|p| p.tile == ped_tile) {
                ped.respawn_timer = 0.0;
            }
            self.spawn_floating_text(ped_pos, "PRISM RESTORED", [140, 235, 255], 0.95);
        }
    }

    pub(super) fn check_self_freeze_bowling(
        &mut self,
        pidx: usize,
        seg_start: Vec2,
        seg_end: Vec2,
        p_vel: Vec2,
    ) {
        let pid = self.players[pidx].id;
        let speed = p_vel.length();
        let has_skates = self.players[pidx].has_relic(RelicKind::FrostSkates);

        let mut hit_list = Vec::new();
        for (eidx, e) in self.enemies.iter().enumerate() {
            if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                continue;
            }
            if self.players[pidx].bowl_hit_cds.iter().any(|(id, _)| *id == e.id) {
                continue;
            }
            let r_sum = PLAYER_RADIUS + e.radius + 0.25;
            if dist_sq_point_to_segment(e.pos, seg_start, seg_end) <= r_sum * r_sum {
                hit_list.push((eidx, e.id, e.pos));
            }
        }

        for (eidx, eid, epos) in hit_list {
            self.players[pidx].bowl_hit_cds.push((eid, 0.35));
            let base = 38.0 + speed * 3.8;
            let dmg = if has_skates { base * 1.5 } else { base };
            let knock = (epos - seg_start).normalize_or_zero() * (6.5 + speed * 0.5);
            self.enemies[eidx].vel += knock;
            self.enemies[eidx].knockback_timer = self.enemies[eidx].knockback_timer.max(0.75);
            self.enemies[eidx].last_attacker = Some(pid);
            self.damage_enemy(
                eidx,
                DamageSpec {
                    amount: dmg,
                    kind: DamageKind::Physical,
                    source_pos: seg_start,
                    attacker: Some(pid),
                    ignores_armor: true, // smashes right through DreadKnight armor!
                    breaks_boss_ward: false,
                    heavy: true,
                    is_dot: false,
                },
            );
            self.pending_events.push(SimEvent::SelfFreezeBowl {
                x: epos.x,
                y: epos.y,
            });
            self.spawn_floating_text(epos, "STRIKE!", [110, 235, 255], 1.2);
            self.hitstop_secs = self.hitstop_secs.max(0.035);
            self.shake_intensity = self.shake_intensity.max(0.45);
        }
    }

    pub(super) fn cast_player_spell(&mut self, pid: PlayerId, mode: CastMode) {
        let Some(pidx) = self.players.iter().position(|p| p.id == pid) else {
            return;
        };
        let elements = std::mem::take(&mut self.players[pidx].queue);
        let Some(action) = classify_spell(&elements, mode) else {
            return;
        };
        let chant = generate_chant(&elements, mode);
        let p_pos = self.players[pidx].pos;
        let aim = self.players[pidx].aim.normalize_or_zero();
        let aim = if aim.length_squared() < 0.01 {
            Vec2::new(1.0, 0.0)
        } else {
            aim
        };
        let elem_count = elements.len() as u8;
        let dmg_mult = self.players[pidx].damage_mult(elem_count);
        if dmg_mult > 1.01 {
            self.spawn_floating_text(p_pos + Vec2::new(0.0, -1.2), "OVERCHARGE!", [255, 130, 96], 0.95);
        }
        let chant_color = elements.first().copied().unwrap_or(Element::Fire).rgb();

        self.pending_events.push(SimEvent::SpellCast {
            x: p_pos.x,
            y: p_pos.y,
            elements: elements.clone(),
            mode,
            chant: chant.clone(),
            player_id: pid,
        });
        self.spawn_floating_text(p_pos + Vec2::new(0.0, -0.7), chant, chant_color, 1.05);

        match action {
            SpellAction::Revive => {
                let mut revived_any = false;
                let mut revived_ids = Vec::new();
                let safe_revive_pos = self.find_safe_pos_near(p_pos);
                for p in &mut self.players {
                    if !p.alive {
                        p.alive = true;
                        p.hp = p.max_hp * 0.65;
                        p.pos = safe_revive_pos;
                        p.vel = Vec2::ZERO;
                        p.status_burn = 0.0;
                        p.status_frozen = 0.0;
                        revived_ids.push((p.id, p.pos));
                        revived_any = true;
                    }
                }
                for (rid, rpos) in revived_ids {
                    self.pending_events.push(SimEvent::PlayerRevived { player_id: rid });
                    self.spawn_floating_text(rpos, "REVIVED!", [255, 240, 120], 1.3);
                }
                if !revived_any {
                    // Small healing pulse if everyone is alive
                    for p in &mut self.players {
                        if p.alive && p.pos.distance(p_pos) < 5.0 {
                            p.hp = (p.hp + 15.0).min(p.max_hp);
                        }
                    }
                }
            }

            SpellAction::Blink => {
                // Phase-dash up to 5.5 tiles along aim, validating full wall-LOS and solid-prop
                // clearance so players can cross chasm pits but NEVER bypass walls or puzzle bollards!
                let mut best = p_pos;
                for step in 1..=22 {
                    let dist = step as f32 * 0.25;
                    let cand = p_pos + aim * dist;
                    let tile = self.map.tile(cand.x.floor() as i32, cand.y.floor() as i32);
                    if tile.is_solid()
                        || self.collides_solid_tile(cand, PLAYER_RADIUS, false)
                        || !self.has_line_of_sight(p_pos, cand)
                        || self.collides_solid_prop(cand, PLAYER_RADIUS)
                    {
                        break;
                    }
                    if tile != TileKind::Pit
                        && !self.collides_solid_tile(cand, PLAYER_RADIUS, true)
                    {
                        best = cand;
                    }
                }
                self.players[pidx].pos = best;
                self.players[pidx].vel = aim * 4.0;
                self.players[pidx].speed_boost_timer = 0.6;
                self.paint_overlay_circle(best, 1.0, TileOverlayKind::Ice, 5.0, Some(pid));
            }

            SpellAction::Meteor => {
                // March along aim up to 5.2 tiles, stopping 0.35 tiles before any solid wall!
                let mut target = p_pos + aim * 5.2;
                let max_d = 5.2_f32;
                let steps = 36usize;
                for s in 1..=steps {
                    let d = (s as f32 / steps as f32) * max_d;
                    let pt = p_pos + aim * d;
                    if self.map.tile(pt.x.floor() as i32, pt.y.floor() as i32).is_solid() {
                        target = p_pos + aim * (d - 0.35).max(0.0);
                        break;
                    }
                }
                let id = self.alloc_entity_id();
                self.projectiles.push(Projectile {
                    id,
                    kind: ProjectileKind::MeteorShadow,
                    pos: target,
                    vel: Vec2::ZERO,
                    radius: 2.3,
                    ttl: 0.85,
                    damage: 98.0 * dmg_mult,
                    power: 3,
                    owner: Some(pid),
                    from_enemy: false,
                    brazier_boosted: false,
                });
            }

            SpellAction::Channel { kind, power } => {
                let p = &mut self.players[pidx];
                p.channeling = Some(kind);
                p.channel_power = power;
                p.channel_timer = CHANNEL_MAX_SECS;
                p.channel_just_started = true;
                if kind == ChannelKind::Flamethrower {
                    p.flame_grace_timer = p.flame_grace_timer.max(0.35);
                }
            }

            SpellAction::Fireball { power } => {
                // F = snappy Fireball; FF = Cluster Ember Mortar (splits into 4 fiery sub-munitions);
                // FFF = Hellfire Wave (blazing trail, huge blast, shatters CrackedWalls!).
                let (speed, radius, base_dmg) =
                    FIREBALL_TIERS[(power.saturating_sub(1) as usize).min(FIREBALL_TIERS.len() - 1)];
                let damage = base_dmg * dmg_mult;
                let id = self.alloc_entity_id();
                self.projectiles.push(Projectile {
                    id,
                    kind: ProjectileKind::Fireball,
                    pos: p_pos + aim * 0.65,
                    vel: aim * speed,
                    radius,
                    ttl: 1.6,
                    damage,
                    power,
                    owner: Some(pid),
                    from_enemy: false,
                    brazier_boosted: false,
                });
            }

            SpellAction::Icicle { power } => {
                if power == 1 {
                    let id = self.alloc_entity_id();
                    self.projectiles.push(Projectile {
                        id,
                        kind: ProjectileKind::Icicle,
                        pos: p_pos + aim * 0.65,
                        vel: aim * 12.8,
                        radius: 0.32,
                        ttl: 1.4,
                        damage: 30.0 * dmg_mult,
                        power: 1,
                        owner: Some(pid),
                        from_enemy: false,
                        brazier_boosted: false,
                    });
                } else if power == 2 {
                    // II = 3-Way Ice Shotgun Fan (-18 deg, 0 deg, +18 deg) painting a wide curling Ice runway!
                    for deg in [-18.0_f32, 0.0, 18.0] {
                        let d = rotate_vec2(aim, deg.to_radians());
                        let id = self.alloc_entity_id();
                        self.projectiles.push(Projectile {
                            id,
                            kind: ProjectileKind::Icicle,
                            pos: p_pos + d * 0.65,
                            vel: d * 13.6,
                            radius: 0.34,
                            ttl: 1.4,
                            damage: 28.0 * dmg_mult,
                            power: 2,
                            owner: Some(pid),
                            from_enemy: false,
                            brazier_boosted: false,
                        });
                    }
                } else {
                    // III = Glacial Spike Eruption: 3 sequential frost shockwaves down aim (1.8, 3.6, 5.4t) + heavy spike!
                    for dist in [1.8_f32, 3.6, 5.4] {
                        let pt = p_pos + aim * dist;
                        if self.map.tile(pt.x.floor() as i32, pt.y.floor() as i32).is_solid() {
                            break;
                        }
                        self.paint_overlay_circle(pt, 1.55, TileOverlayKind::Ice, 14.0, Some(pid));
                        self.apply_aoe_burst(AoeBurstSpec {
                            center: pt,
                            radius: 1.9,
                            damage: 34.0 * dmg_mult,
                            kind: DamageKind::Ice,
                            owner: Some(pid),
                            knockback: 6.5,
                            ignores_armor: false,
                            breaks_boss_ward: false,
                        });
                        self.pending_events.push(SimEvent::Explosion {
                            x: pt.x,
                            y: pt.y,
                            radius: 1.9,
                            element: Element::Ice,
                        });
                    }
                    let id = self.alloc_entity_id();
                    self.projectiles.push(Projectile {
                        id,
                        kind: ProjectileKind::Icicle,
                        pos: p_pos + aim * 0.65,
                        vel: aim * 14.4,
                        radius: 0.42,
                        ttl: 1.4,
                        damage: 44.0 * dmg_mult,
                        power: 3,
                        owner: Some(pid),
                        from_enemy: false,
                        brazier_boosted: false,
                    });
                    self.shake_intensity = self.shake_intensity.max(0.45);
                }
            }

            SpellAction::SteamOrb { power } => {
                // Fire + Ice = Pressurized Scalding Steam Geyser (3-orb billowing fan coating Steam/Wet + knockback!)
                for deg in [-20.0_f32, 0.0, 20.0] {
                    let d = rotate_vec2(aim, deg.to_radians());
                    let id = self.alloc_entity_id();
                    self.projectiles.push(Projectile {
                        id,
                        kind: ProjectileKind::SteamOrb,
                        pos: p_pos + d * 0.65,
                        vel: d * 9.0,
                        radius: 0.40 + power as f32 * 0.05,
                        ttl: 1.15,
                        damage: (16.0 + power as f32 * 7.0) * dmg_mult,
                        power,
                        owner: Some(pid),
                        from_enemy: false,
                        brazier_boosted: false,
                    });
                }
            }

            SpellAction::ShieldMonolith { power } => {
                // Single Shield Forward = Directional Kinetic Force-Push along `aim`!
                // Launches boulders/casks/prisms/Self-Frozen teammates/enemies straight where aimed,
                // and raises a ShieldMonolith on open floor ONLY when no movable prop was pushed!
                let heavy_shove = self.players[pidx].has_relic(RelicKind::HeavyShove);
                let mult = if heavy_shove { 1.5 } else { 1.0 };
                let shove_speed = (7.2 + power as f32 * 1.8) * mult;
                let range = 3.8_f32;
                let in_push_cone = |target_pos: Vec2, target_rad: f32| -> bool {
                    let diff = target_pos - p_pos;
                    let dist = diff.length();
                    if dist > range + target_rad {
                        return false;
                    }
                    let forward_proj = diff.dot(aim);
                    let dot = if dist > 0.01 { forward_proj / dist } else { 1.0 };
                    dot >= 0.35 || (dist <= 1.5 + target_rad && forward_proj >= -0.15)
                };

                let mut pushed_movable_prop = false;
                let mut pushed_braziers: Vec<Vec2> = Vec::new();
                let mut vine_blocked_pos: Vec<Vec2> = Vec::new();
                let reached_props: Vec<usize> = self
                    .props
                    .iter()
                    .enumerate()
                    .filter(|(_, prop)| {
                        prop.active
                            && in_push_cone(prop.pos, prop.radius)
                            && self.aoe_reaches(p_pos, prop.pos)
                    })
                    .map(|(i, _)| i)
                    .collect();
                for i in reached_props {
                    let prop = &mut self.props[i];
                    if super::prop_is_lit_fire(prop.kind, prop.active, prop.heat) {
                        pushed_braziers.push(prop.pos);
                        continue;
                    }
                    if matches!(
                        prop.kind,
                        PropKind::StoneBoulder
                            | PropKind::OilCask
                            | PropKind::GlassPrism
                            | PropKind::BonePile
                    ) {
                        if prop.vine_bound {
                            vine_blocked_pos.push(prop.pos);
                            continue;
                        }
                        prop.vel += aim * shove_speed;
                        prop.last_shover = Some(pid);
                        if matches!(
                            prop.kind,
                            PropKind::StoneBoulder | PropKind::OilCask | PropKind::GlassPrism
                        ) {
                            pushed_movable_prop = true;
                        }
                    }
                }
                for vpos in vine_blocked_pos {
                    self.spawn_floating_text(vpos, "VINE-BOUND! BURN!", [112, 232, 118], 1.0);
                }
                for bpos in pushed_braziers {
                    self.spray_brazier_embers(bpos, aim, pid, dmg_mult);
                }

                // Launch Self-Frozen teammates (1.35x!) or push allies straight along `aim` (wall-LOS gated!)
                let reached_players: Vec<usize> = self
                    .players
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| {
                        p.alive
                            && p.id != pid
                            && in_push_cone(p.pos, PLAYER_RADIUS)
                            && self.aoe_reaches(p_pos, p.pos)
                    })
                    .map(|(i, _)| i)
                    .collect();
                for i in reached_players {
                    let p = &mut self.players[i];
                    let boost = if p.self_frozen > 0.0 {
                        shove_speed * 1.35
                    } else {
                        shove_speed * 0.65
                    };
                    p.vel += aim * boost;
                }

                // Shove & chip-damage enemies along `aim` (wall-LOS gated!)
                let push_hits: Vec<usize> = self
                    .enemies
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        e.hp > 0.0
                            && e.kind != EnemyKind::FriendlySkull
                            && in_push_cone(e.pos, e.radius)
                            && self.aoe_reaches(p_pos, e.pos)
                    })
                    .map(|(eidx, _)| eidx)
                    .collect();
                for &eidx in &push_hits {
                    let e = &mut self.enemies[eidx];
                    e.vel += aim * (shove_speed * 0.85);
                    e.knockback_timer = e.knockback_timer.max(0.75);
                    e.last_attacker = Some(pid);
                }
                for eidx in push_hits {
                    self.damage_enemy(
                        eidx,
                        DamageSpec::new(
                            (10.0 + power as f32 * 4.0) * dmg_mult,
                            DamageKind::Physical,
                            p_pos,
                            Some(pid),
                        ),
                    );
                }

                self.pending_events.push(SimEvent::Explosion {
                    x: p_pos.x + aim.x * 1.2,
                    y: p_pos.y + aim.y * 1.2,
                    radius: 1.8,
                    element: Element::Shield,
                });
                self.shake_intensity = self.shake_intensity.max(0.3);

                // Smart monolith spawn: only raise a ShieldMonolith when no movable prop was pushed!
                if !pushed_movable_prop {
                    let spawn_pos = p_pos + aim * 1.6;
                    let tile = self.map.tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32);
                    if !tile.is_solid() && tile != TileKind::Pit && self.aoe_reaches(p_pos, spawn_pos) {
                        let id = self.alloc_entity_id();
                        self.props.push(Self::make_prop(
                            id,
                            PropKind::ShieldMonolith,
                            spawn_pos,
                            Some(pid),
                            None,
                            None,
                        ));
                    }
                }
            }

            SpellAction::HeatedMonolith { power } => {
                // Shield + Fire = 3 glowing pulsing Magma Landmines in a forward arc!
                for deg in [-32.0_f32, 0.0, 32.0] {
                    let d = rotate_vec2(aim, deg.to_radians());
                    let spawn_pos = p_pos + d * 1.8;
                    let tile = self.map.tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32);
                    if !tile.is_solid() && tile != TileKind::Pit && self.aoe_reaches(p_pos, spawn_pos) {
                        let id = self.alloc_entity_id();
                        let mut prop = Self::make_prop(
                            id,
                            PropKind::MagmaMine,
                            spawn_pos,
                            Some(pid),
                            None,
                            None,
                        );
                        prop.heat = 1.5 + power as f32 * 0.15;
                        prop.pulse_timer = 0.2;
                        self.props.push(prop);
                    }
                }
            }

            SpellAction::ShieldDome { power } => {
                let spawn_pos = p_pos + aim * 1.8;
                let tile = self.map.tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32);
                if !tile.is_solid() && tile != TileKind::Pit && self.aoe_reaches(p_pos, spawn_pos) {
                    let id = self.alloc_entity_id();
                    let mut prop = Self::make_prop(
                        id,
                        PropKind::ShieldDome,
                        spawn_pos,
                        Some(pid),
                        None,
                        None,
                    );
                    prop.hp = 70.0 + power as f32 * 25.0;
                    prop.max_hp = prop.hp;
                    self.props.push(prop);
                }
            }

            SpellAction::ChargedDome { power } => {
                // Shield + Shock = Hovering Tesla Storm Turret automatically zapping enemies with lightning arcs!
                let spawn_pos = p_pos + aim * 1.8;
                let tile = self.map.tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32);
                if !tile.is_solid() && tile != TileKind::Pit && self.aoe_reaches(p_pos, spawn_pos) {
                    let id = self.alloc_entity_id();
                    let mut prop = Self::make_prop(
                        id,
                        PropKind::TeslaTurret,
                        spawn_pos,
                        Some(pid),
                        None,
                        None,
                    );
                    prop.charge = 1.5 + power as f32 * 0.3;
                    prop.pulse_timer = 0.25;
                    self.props.push(prop);
                }
            }

            SpellAction::IceWall { power } => {
                let spawn_pos = p_pos + aim * 1.6;
                let tile = self.map.tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32);
                if !tile.is_solid() && tile != TileKind::Pit && self.aoe_reaches(p_pos, spawn_pos) {
                    let id = self.alloc_entity_id();
                    let mut prop = Self::make_prop(
                        id,
                        PropKind::IceWall,
                        spawn_pos,
                        Some(pid),
                        None,
                        None,
                    );
                    prop.hp = 35.0 + power as f32 * 15.0;
                    prop.max_hp = prop.hp;
                    self.props.push(prop);
                }
            }

            SpellAction::SelfFreeze { power } => {
                let p = &mut self.players[pidx];
                p.self_frozen = 3.2 + (power.saturating_sub(1) as f32) * 0.4;
                p.status_burn = 0.0;
                p.channeling = None;
                // Preserve momentum if moving
                if p.vel.length() < 1.5 {
                    p.vel += aim * 1.8;
                }
                self.paint_overlay_circle(p_pos, 1.1, TileOverlayKind::Ice, 12.0, Some(pid));
            }

            SpellAction::WarmCleanse { power: _ } => {
                // Cleanse-only (wet/frozen/burn/self-freeze + thaw Ice) so MEND (CastHeal) is the unmistakable heal spell!
                let p = &mut self.players[pidx];
                p.status_frozen = 0.0;
                p.status_wet = 0.0;
                p.status_burn = 0.0;
                p.self_frozen = 0.0;
                // Harmless cleansing warmth pulse: thaw surrounding Ice tiles dry without
                // painting burning Fire (which would ignite the caster) or re-wetting Steam.
                let radius = 1.4_f32;
                let min_x = (p_pos.x - radius).floor().max(1.0) as u16;
                let max_x = (p_pos.x + radius).ceil().min((self.map.width - 2) as f32) as u16;
                let min_y = (p_pos.y - radius).floor().max(1.0) as u16;
                let max_y = (p_pos.y + radius).ceil().min((self.map.height - 2) as f32) as u16;
                for ty in min_y..=max_y {
                    for tx in min_x..=max_x {
                        let c = Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5);
                        if c.distance(p_pos) <= radius
                            && self.map.overlay(tx as i32, ty as i32) == TileOverlayKind::Ice
                        {
                            self.map.set_overlay(tx, ty, TileOverlayKind::None, 0.0);
                        }
                    }
                }
            }

            SpellAction::PersonalWard { element, power } => {
                let p = &mut self.players[pidx];
                p.ward_element = Some(element);
                p.ward_hp = 35.0 + power as f32 * 22.0;
            }

            SpellAction::ShockJolt { power, bonus } => {
                self.players[pidx].speed_boost_timer = 1.6 + power as f32 * 0.4;
                self.players[pidx].vel += aim * 7.5;
                self.apply_aoe_burst(AoeBurstSpec {
                    center: p_pos,
                    radius: 2.2,
                    damage: 18.0 * power as f32 * dmg_mult,
                    kind: DamageKind::Shock,
                    owner: Some(pid),
                    knockback: 4.0,
                    ignores_armor: false,
                    breaks_boss_ward: false,
                });
                if bonus == Some(Element::Fire) {
                    self.players[pidx].flame_grace_timer =
                        self.players[pidx].flame_grace_timer.max(0.75);
                    self.paint_overlay_circle_outside(
                        p_pos,
                        1.7,
                        p_pos,
                        1.15,
                        TileOverlayKind::Fire,
                        2.4,
                        Some(pid),
                    );
                } else if bonus == Some(Element::Ice) {
                    self.paint_overlay_circle(p_pos, 1.5, TileOverlayKind::Ice, 10.0, Some(pid));
                }
            }

            SpellAction::SteamShroud { power } => {
                let p = &mut self.players[pidx];
                p.status_burn = 0.0;
                p.speed_boost_timer = 1.4;
                self.paint_overlay_circle(
                    p_pos,
                    1.6 + power as f32 * 0.3,
                    TileOverlayKind::Steam,
                    6.0,
                    Some(pid),
                );
            }

            SpellAction::KineticShove { power, bonus } => {
                let heavy_shove = self.players[pidx].has_relic(RelicKind::HeavyShove);
                let mult = if heavy_shove { 1.45 } else { 1.0 };
                let radius = 2.4 + power as f32 * 0.35;
                let shove_speed = (4.0 + power as f32 * 2.4) * mult;

                // Shove movable props (wall-LOS gated) + spray embers from lit Braziers/Campfires!
                let mut prism_thermal = Vec::new();
                let mut shoved_braziers: Vec<(Vec2, Vec2)> = Vec::new();
                let mut vine_blocked_pos: Vec<Vec2> = Vec::new();
                let mut vines_to_burn_nova: Vec<usize> = Vec::new();
                let reached_props: Vec<usize> = self
                    .props
                    .iter()
                    .enumerate()
                    .filter(|(_, prop)| {
                        prop.active
                            && prop.pos.distance(p_pos) <= radius
                            && self.aoe_reaches(p_pos, prop.pos)
                    })
                    .map(|(i, _)| i)
                    .collect();
                for i in reached_props {
                    let prop = &mut self.props[i];
                    let diff = prop.pos - p_pos;
                    let dist = diff.length();
                    let dir = if dist > 0.05 { diff / dist } else { aim };
                    match prop.kind {
                        PropKind::StoneBoulder
                        | PropKind::OilCask
                        | PropKind::GlassPrism
                        | PropKind::BonePile => {
                            if prop.vine_bound {
                                if bonus == Some(Element::Fire) {
                                    vines_to_burn_nova.push(i);
                                } else {
                                    vine_blocked_pos.push(prop.pos);
                                }
                                continue;
                            }
                            let falloff = 1.0 - 0.18 * (dist / radius).clamp(0.0, 1.0);
                            prop.vel += dir * (shove_speed * falloff);
                            prop.last_shover = Some(pid);
                            if prop.kind == PropKind::GlassPrism && bonus == Some(Element::Ice) && prop.heat >= 0.45 {
                                prism_thermal.push(i);
                            }
                            if prop.kind == PropKind::GlassPrism && bonus == Some(Element::Fire) {
                                prop.heat = (prop.heat + 0.8).min(2.0);
                            }
                        }
                        PropKind::Brazier | PropKind::Campfire => {
                            if super::prop_is_lit_fire(prop.kind, prop.active, prop.heat) {
                                shoved_braziers.push((prop.pos, dir));
                            }
                        }
                        PropKind::ShieldMonolith
                        | PropKind::MagmaMine
                        | PropKind::TeslaTurret
                        | PropKind::ShieldDome
                        | PropKind::MoltenBell
                        | PropKind::IceWall
                        | PropKind::LanternPost
                        | PropKind::ConduitGrate
                        | PropKind::RelicPickup
                        | PropKind::CursedAltarProp => {}
                    }
                }
                for vpos in vine_blocked_pos {
                    self.spawn_floating_text(vpos, "VINE-BOUND! BURN!", [112, 232, 118], 1.0);
                }
                for idx in vines_to_burn_nova {
                    self.burn_vine_prop(idx, Some(pid));
                }
                for (bpos, bdir) in shoved_braziers {
                    self.spray_brazier_embers(bpos, bdir, pid, dmg_mult);
                }
                for idx in prism_thermal {
                    self.shatter_prism(idx, true, Some(pid));
                }

                // Shove Self-Frozen teammates (wall-LOS gated)
                let reached_allies: Vec<usize> = self
                    .players
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| {
                        p.alive
                            && p.id != pid
                            && p.pos.distance(p_pos) <= radius
                            && self.aoe_reaches(p_pos, p.pos)
                    })
                    .map(|(i, _)| i)
                    .collect();
                for i in reached_allies {
                    let p = &mut self.players[i];
                    let diff = p.pos - p_pos;
                    let dist = diff.length();
                    let dir = if dist > 0.05 { diff / dist } else { aim };
                    let boost = if p.self_frozen > 0.0 {
                        shove_speed * 1.35
                    } else {
                        shove_speed * 0.65
                    };
                    p.vel += dir * boost;
                }

                // Shove & chip-damage enemies (wall-LOS gated)
                let shove_hits: Vec<usize> = self
                    .enemies
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        e.hp > 0.0
                            && e.kind != EnemyKind::FriendlySkull
                            && e.pos.distance(p_pos) <= radius
                            && self.aoe_reaches(p_pos, e.pos)
                    })
                    .map(|(eidx, _)| eidx)
                    .collect();
                for &eidx in &shove_hits {
                    let e = &mut self.enemies[eidx];
                    let diff = e.pos - p_pos;
                    let dist = diff.length();
                    let dir = if dist > 0.05 { diff / dist } else { aim };
                    e.vel += dir * (shove_speed * 0.85);
                    e.knockback_timer = e.knockback_timer.max(0.75);
                    e.last_attacker = Some(pid);
                }
                let kind = match bonus {
                    Some(Element::Fire) => DamageKind::Fire,
                    Some(Element::Ice) => DamageKind::Ice,
                    Some(Element::Shock) => DamageKind::Shock,
                    _ => DamageKind::Physical,
                };
                for eidx in shove_hits {
                    self.damage_enemy(
                        eidx,
                        DamageSpec::new(
                            (12.0 + power as f32 * 5.0) * dmg_mult,
                            kind,
                            p_pos,
                            Some(pid),
                        ),
                    );
                }
                if let Some(b) = bonus {
                    let ov = match b {
                        Element::Fire => TileOverlayKind::Fire,
                        Element::Ice => TileOverlayKind::Ice,
                        Element::Shock => TileOverlayKind::Electrified,
                        Element::Shield => TileOverlayKind::None,
                    };
                    if ov == TileOverlayKind::Fire {
                        self.players[pidx].flame_grace_timer =
                            self.players[pidx].flame_grace_timer.max(0.75);
                        self.paint_overlay_circle_outside(
                            p_pos,
                            radius * 0.85,
                            p_pos,
                            1.15,
                            ov,
                            2.4,
                            Some(pid),
                        );
                    } else if ov != TileOverlayKind::None {
                        self.paint_overlay_circle(p_pos, radius * 0.8, ov, 6.0, Some(pid));
                    }
                }
                self.pending_events.push(SimEvent::Explosion {
                    x: p_pos.x,
                    y: p_pos.y,
                    radius,
                    element: Element::Shield,
                });
                self.shake_intensity = self.shake_intensity.max(0.35);
            }

            SpellAction::ElementalNova {
                element,
                power,
                secondary_shock,
            } => {
                let radius = 2.6 + power as f32 * 0.55;
                let base_dmg = (24.0 + power as f32 * 12.0) * dmg_mult;
                let (dkind, ev_elem, ov, ttl) = match element {
                    NovaElement::Fire => (DamageKind::Fire, Element::Fire, TileOverlayKind::Fire, 2.6),
                    NovaElement::Ice => (DamageKind::Ice, Element::Ice, TileOverlayKind::Ice, 14.0),
                    NovaElement::Shock => (DamageKind::Shock, Element::Shock, TileOverlayKind::Electrified, 1.4),
                    NovaElement::Steam => (DamageKind::Steam, Element::Ice, TileOverlayKind::Steam, 6.5),
                };
                self.apply_aoe_burst(AoeBurstSpec {
                    center: p_pos,
                    radius,
                    damage: base_dmg,
                    kind: dkind,
                    owner: Some(pid),
                    knockback: 5.5,
                    ignores_armor: false,
                    breaks_boss_ward: false,
                });
                if secondary_shock {
                    self.apply_aoe_burst(AoeBurstSpec {
                        center: p_pos,
                        radius: radius + 0.5,
                        damage: 14.0 * dmg_mult,
                        kind: DamageKind::Shock,
                        owner: Some(pid),
                        knockback: 2.0,
                        ignores_armor: false,
                        breaks_boss_ward: false,
                    });
                }
                if matches!(element, NovaElement::Shock) || secondary_shock {
                    let braziers: Vec<(Vec2, Vec2)> = self
                        .props
                        .iter()
                        .filter(|pr| {
                            super::prop_is_lit_fire(pr.kind, pr.active, pr.heat)
                                && pr.pos.distance(p_pos) <= radius
                                && self.aoe_reaches(p_pos, pr.pos)
                        })
                        .map(|pr| (pr.pos, (pr.pos - p_pos).normalize_or_zero()))
                        .collect();
                    for (bpos, bdir) in braziers {
                        let d = if bdir.length_squared() > 0.01 { bdir } else { aim };
                        self.spray_brazier_embers(bpos, d, pid, dmg_mult);
                    }
                }
                if ov == TileOverlayKind::Fire {
                    self.players[pidx].flame_grace_timer =
                        self.players[pidx].flame_grace_timer.max(0.85);
                    self.paint_overlay_circle_outside(
                        p_pos,
                        radius * 0.85,
                        p_pos,
                        1.2,
                        ov,
                        ttl,
                        Some(pid),
                    );
                } else {
                    self.paint_overlay_circle(p_pos, radius * 0.85, ov, ttl, Some(pid));
                }
                self.pending_events.push(SimEvent::Explosion {
                    x: p_pos.x,
                    y: p_pos.y,
                    radius,
                    element: ev_elem,
                });
                self.shake_intensity = self.shake_intensity.max(0.4);
            }
        }
    }

    /// 1-tap Magicka Mend spell (`InputAction::CastHeal` or empty-queue `SelfCast`):
    /// restores +38 HP, cleanses burn, heals nearby allies (+25 HP within 2.6t), 4.5s CD.
    pub(super) fn cast_player_heal(&mut self, pid: PlayerId) {
        let Some(pidx) = self.players.iter().position(|p| p.id == pid) else {
            return;
        };
        if !self.players[pidx].alive
            || self.players[pidx].self_frozen > 0.0
            || self.players[pidx].heal_cd > 0.0
        {
            return;
        }
        let p_pos = self.players[pidx].pos;
        let max_hp = self.players[pidx].max_hp;
        self.players[pidx].hp = (self.players[pidx].hp + PLAYER_HEAL_SELF_HP).min(max_hp);
        self.players[pidx].status_burn = 0.0;
        self.players[pidx].heal_cd = PLAYER_HEAL_COOLDOWN;

        self.spawn_floating_text(
            p_pos + Vec2::new(0.0, -0.6),
            format!("+{} HP!", PLAYER_HEAL_SELF_HP as u32),
            [80, 255, 145],
            1.2,
        );
        self.pending_events.push(SimEvent::SpellCast {
            x: p_pos.x,
            y: p_pos.y,
            elements: vec![Element::Shield],
            mode: CastMode::SelfCast,
            chant: "MEND!".to_string(),
            player_id: pid,
        });

        let ally_ids: Vec<(PlayerId, Vec2)> = self
            .players
            .iter()
            .filter(|p| {
                p.alive
                    && p.id != pid
                    && p.pos.distance(p_pos) <= PLAYER_HEAL_ALLY_RADIUS
                    && self.aoe_reaches(p_pos, p.pos)
            })
            .map(|p| (p.id, p.pos))
            .collect();
        for (aid, apos) in ally_ids {
            if let Some(a) = self.players.iter_mut().find(|p| p.id == aid) {
                a.hp = (a.hp + PLAYER_HEAL_ALLY_HP).min(a.max_hp);
                a.status_burn = 0.0;
            }
            self.spawn_floating_text(
                apos + Vec2::new(0.0, -0.5),
                format!("+{} HP!", PLAYER_HEAL_ALLY_HP as u32),
                [80, 255, 145],
                1.05,
            );
        }
    }

    /// Sprays burning embers forward when a Brazier/Torch is hit by Shield push or Shock!
    pub(super) fn spray_brazier_embers(
        &mut self,
        brazier_pos: Vec2,
        dir: Vec2,
        owner: PlayerId,
        dmg_mult: f32,
    ) {
        let base_dir = if dir.length_squared() > 1e-4 {
            dir.normalize()
        } else {
            Vec2::X
        };
        for deg in [-22.0_f32, 0.0, 22.0] {
            let d = rotate_vec2(base_dir, deg.to_radians());
            let id = self.alloc_entity_id();
            self.projectiles.push(Projectile {
                id,
                kind: ProjectileKind::Fireball,
                pos: brazier_pos + d * 0.45,
                vel: d * 9.5,
                radius: 0.24,
                ttl: 0.45,
                damage: 20.0 * dmg_mult,
                power: 1,
                owner: Some(owner),
                from_enemy: false,
                brazier_boosted: true,
            });
        }
        self.spawn_floating_text(brazier_pos, "EMBER SPRAY!", [255, 165, 56], 1.0);
    }
}
