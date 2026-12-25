use gaem_proto::{
    CastMode, ChannelKind, Element, EnemyKind, GamePhase, InputAction, PlayerId, ProjectileKind,
    PropKind, RelicKind, SimEvent, TileKind, TileOverlayKind,
};
use glam::Vec2;

use crate::spells::{
    channel_kind_for_forward, classify_spell, generate_chant, NovaElement, SpellAction,
};

use super::physics::{dist_sq_point_to_segment, exp_lerp_factor, rotate_vec2};
use super::{
    DamageKind, Projectile, World, CHANNEL_MAX_SECS, PLAYER_MOVE_SPEED, PLAYER_RADIUS,
};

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
                let p = &mut self.players[pidx];
                p.hit_flash = (p.hit_flash - dt * 4.0).max(0.0);
                p.hit_sfx_cd = (p.hit_sfx_cd - dt).max(0.0);
                p.steam_detonator_cd = (p.steam_detonator_cd - dt).max(0.0);
                p.flame_grace_timer = (p.flame_grace_timer - dt).max(0.0);
                p.status_wet = (p.status_wet - dt).max(0.0);
                p.status_burn = (p.status_burn - dt).max(0.0);
                p.status_frozen = (p.status_frozen - dt).max(0.0);
                p.self_frozen = (p.self_frozen - dt).max(0.0);
                p.speed_boost_timer = (p.speed_boost_timer - dt).max(0.0);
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
                    InputAction::Cast(mode) => {
                        if self.players[pidx].self_frozen <= 0.0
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

            // Re-find index (players vec doesn't shrink during cast, safe)
            let p_pos = self.players[pidx].pos;
            let on_ice = self.map.overlay(p_pos.x.floor() as i32, p_pos.y.floor() as i32)
                == TileOverlayKind::Ice;
            let on_oil = self.map.overlay(p_pos.x.floor() as i32, p_pos.y.floor() as i32)
                == TileOverlayKind::Oil;
            let has_skates = self.players[pidx].has_relic(RelicKind::FrostSkates);

            // Movement & framerate-independent friction physics
            let mut self_freeze_half_decay: Option<f32> = None;
            {
                let p = &mut self.players[pidx];
                let mut move_dir = Vec2::new(p.input.move_x, p.input.move_y);
                if move_dir.length_squared() > 1.0 {
                    move_dir = move_dir.normalize();
                }

                if p.self_frozen > 0.0 {
                    // Sliding ice block! Strang-split exponential damping for 20Hz/60Hz parity.
                    let damping = if on_ice {
                        if has_skates { 0.10 } else { 0.15 }
                    } else {
                        1.5
                    };
                    let half_decay = (-0.5 * damping * dt).exp();
                    p.vel *= half_decay;
                    // Gentle nudge control while sliding
                    p.vel += move_dir * (if on_ice { 2.5 } else { 1.4 }) * dt;
                    self_freeze_half_decay = Some(half_decay);
                } else {
                    let mut max_speed = PLAYER_MOVE_SPEED;
                    if p.channeling.is_some() {
                        max_speed *= 0.55;
                    }
                    if p.status_frozen > 0.0 {
                        max_speed *= 0.45;
                    }
                    if on_oil {
                        max_speed *= 0.82;
                    }
                    if on_ice && has_skates {
                        max_speed *= 1.35;
                    }
                    if p.speed_boost_timer > 0.0 {
                        max_speed *= 1.45;
                    }

                    let target_vel = move_dir * max_speed;
                    let accel = if on_ice { 4.2 } else { 18.0 };
                    p.vel = p.vel.lerp(target_vel, exp_lerp_factor(accel, dt));
                    if move_dir.length_squared() > 0.01 {
                        p.anim_time = (p.anim_time + dt * 7.0).rem_euclid(4096.0);
                    }
                }
            }

            // Integrate position with substepped tile & solid-prop collision
            let vel = self.players[pidx].vel;
            let cur_pos = self.players[pidx].pos;
            let is_self_frozen = self.players[pidx].self_frozen > 0.0;
            let (new_pos, mut new_vel) = self.move_entity_against_world_and_props(
                cur_pos,
                vel,
                PLAYER_RADIUS,
                dt,
                true,
                is_self_frozen,
                Some(pid),
            );
            if let Some(half_decay) = self_freeze_half_decay {
                new_vel *= half_decay;
            }
            self.players[pidx].pos = new_pos;
            self.players[pidx].vel = new_vel;

            // Self-Freeze Bowling smash through enemies (swept segment test for 20Hz parity)!
            if self.players[pidx].self_frozen > 0.0 && vel.length() > 2.4 {
                self.check_self_freeze_bowling(pidx, cur_pos, new_pos, vel);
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
                dmg,
                DamageKind::Physical,
                seg_start,
                Some(pid),
                true,  // smashes right through DreadKnight armor!
                false,
                true,
                false,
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
                // Phase-dash up to 5.5 tiles along aim without stopping on hazards/pits
                let mut best = p_pos;
                for step in 1..=22 {
                    let dist = step as f32 * 0.25;
                    let cand = p_pos + aim * dist;
                    let tile = self.map.tile(cand.x.floor() as i32, cand.y.floor() as i32);
                    if tile.is_solid() {
                        break;
                    }
                    if tile != TileKind::Pit
                        && !self.collides_solid_tile(cand, PLAYER_RADIUS, true)
                        && !self.collides_solid_prop(cand, PLAYER_RADIUS)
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
                let (speed, radius, damage) = match power {
                    1 => (11.5, 0.34, 38.0 * dmg_mult),
                    2 => (9.8, 0.44, 48.0 * dmg_mult),
                    _ => (12.2, 0.54, 68.0 * dmg_mult),
                };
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
                        self.apply_aoe_burst(
                            pt,
                            1.9,
                            34.0 * dmg_mult,
                            DamageKind::Ice,
                            Some(pid),
                            6.5,
                            false,
                        );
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
                    });
                }
            }

            SpellAction::ShieldMonolith { power } => {
                // Single Shield Forward = Directional Kinetic Force-Push along `aim`!
                // Launches boulders/casks/prisms/Self-Frozen teammates/enemies straight where aimed,
                // and raises a ShieldMonolith on open floor ONLY when no movable prop was pushed!
                let heavy_shove = self.players[pidx].has_relic(RelicKind::HeavyShove);
                let mult = if heavy_shove { 1.6 } else { 1.0 };
                let shove_speed = (11.5 + power as f32 * 2.2) * mult;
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
                for prop in &mut self.props {
                    if !prop.active {
                        continue;
                    }
                    if matches!(
                        prop.kind,
                        PropKind::StoneBoulder
                            | PropKind::OilCask
                            | PropKind::GlassPrism
                            | PropKind::BonePile
                    ) && in_push_cone(prop.pos, prop.radius)
                    {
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

                // Launch Self-Frozen teammates (1.35x!) or push allies straight along `aim`
                for p in &mut self.players {
                    if !p.alive || p.id == pid {
                        continue;
                    }
                    if in_push_cone(p.pos, PLAYER_RADIUS) {
                        let boost = if p.self_frozen > 0.0 {
                            shove_speed * 1.35
                        } else {
                            shove_speed * 0.65
                        };
                        p.vel += aim * boost;
                    }
                }

                // Shove & chip-damage enemies along `aim`
                let mut push_hits = Vec::new();
                for (eidx, e) in self.enemies.iter_mut().enumerate() {
                    if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                        continue;
                    }
                    if in_push_cone(e.pos, e.radius) {
                        e.vel += aim * (shove_speed * 0.85);
                        e.knockback_timer = e.knockback_timer.max(0.75);
                        e.last_attacker = Some(pid);
                        push_hits.push(eidx);
                    }
                }
                for eidx in push_hits {
                    self.damage_enemy(
                        eidx,
                        (10.0 + power as f32 * 4.0) * dmg_mult,
                        DamageKind::Physical,
                        p_pos,
                        Some(pid),
                        false,
                        false,
                        false,
                        false,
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
                    if !self
                        .map
                        .tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32)
                        .is_solid()
                    {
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
                    if !tile.is_solid() && tile != TileKind::Pit {
                        let id = self.alloc_entity_id();
                        let mut prop = Self::make_prop(
                            id,
                            PropKind::ShieldMonolith,
                            spawn_pos,
                            Some(pid),
                            None,
                            None,
                        );
                        prop.radius = 0.38;
                        prop.heat = 1.5 + power as f32 * 0.15;
                        prop.ttl = Some(16.0);
                        prop.pulse_timer = 0.2;
                        self.props.push(prop);
                    }
                }
            }

            SpellAction::ShieldDome { power } => {
                let spawn_pos = p_pos + aim * 1.8;
                if !self.map.tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32).is_solid() {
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
                if !tile.is_solid() && tile != TileKind::Pit {
                    let id = self.alloc_entity_id();
                    let mut prop = Self::make_prop(
                        id,
                        PropKind::ShieldMonolith,
                        spawn_pos,
                        Some(pid),
                        None,
                        None,
                    );
                    prop.radius = 0.44;
                    prop.charge = 1.5 + power as f32 * 0.3;
                    prop.ttl = Some(6.5);
                    prop.pulse_timer = 0.25;
                    self.props.push(prop);
                }
            }

            SpellAction::IceWall { power } => {
                let spawn_pos = p_pos + aim * 1.6;
                if !self.map.tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32).is_solid() {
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

            SpellAction::WarmCleanse { power } => {
                let p = &mut self.players[pidx];
                p.status_frozen = 0.0;
                p.status_wet = 0.0;
                p.self_frozen = 0.0;
                p.hp = (p.hp + 8.0 * power as f32).min(p.max_hp);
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
                self.apply_aoe_burst(
                    p_pos,
                    2.2,
                    18.0 * power as f32 * dmg_mult,
                    DamageKind::Shock,
                    Some(pid),
                    4.0,
                    false,
                );
                if bonus == Some(Element::Fire) {
                    self.paint_overlay_circle(p_pos, 1.5, TileOverlayKind::Fire, 4.0, Some(pid));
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
                let mult = if heavy_shove { 1.6 } else { 1.0 };
                let radius = 3.2 + power as f32 * 0.45;
                let shove_speed = (10.5 + power as f32 * 2.2) * mult;

                // Shove movable props (StoneBoulder, OilCask, GlassPrism, BonePile)
                let mut prism_thermal = Vec::new();
                for (i, prop) in self.props.iter_mut().enumerate() {
                    if !prop.active {
                        continue;
                    }
                    let diff = prop.pos - p_pos;
                    let dist = diff.length();
                    if dist <= radius {
                        let dir = if dist > 0.05 { diff / dist } else { aim };
                        match prop.kind {
                            PropKind::StoneBoulder
                            | PropKind::OilCask
                            | PropKind::GlassPrism
                            | PropKind::BonePile => {
                                prop.vel += dir * shove_speed;
                                prop.last_shover = Some(pid);
                                if prop.kind == PropKind::GlassPrism && bonus == Some(Element::Ice) && prop.heat >= 0.45 {
                                    prism_thermal.push(i);
                                }
                                if prop.kind == PropKind::GlassPrism && bonus == Some(Element::Fire) {
                                    prop.heat = (prop.heat + 0.8).min(2.0);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                for idx in prism_thermal {
                    self.shatter_prism(idx, true, Some(pid));
                }

                // Shove Self-Frozen teammates (and push enemies)
                for p in &mut self.players {
                    if !p.alive || p.id == pid {
                        continue;
                    }
                    let diff = p.pos - p_pos;
                    let dist = diff.length();
                    if dist <= radius {
                        let dir = if dist > 0.05 { diff / dist } else { aim };
                        let boost = if p.self_frozen > 0.0 {
                            shove_speed * 1.35
                        } else {
                            shove_speed * 0.65
                        };
                        p.vel += dir * boost;
                    }
                }

                // Shove & chip-damage enemies
                let mut shove_hits = Vec::new();
                for (eidx, e) in self.enemies.iter_mut().enumerate() {
                    if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                        continue;
                    }
                    let diff = e.pos - p_pos;
                    let dist = diff.length();
                    if dist <= radius {
                        let dir = if dist > 0.05 { diff / dist } else { aim };
                        e.vel += dir * (shove_speed * 0.85);
                        e.knockback_timer = e.knockback_timer.max(0.75);
                        e.last_attacker = Some(pid);
                        shove_hits.push(eidx);
                    }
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
                        (12.0 + power as f32 * 5.0) * dmg_mult,
                        kind,
                        p_pos,
                        Some(pid),
                        false,
                        false,
                        false,
                        false,
                    );
                }
                if let Some(b) = bonus {
                    let ov = match b {
                        Element::Fire => TileOverlayKind::Fire,
                        Element::Ice => TileOverlayKind::Ice,
                        Element::Shock => TileOverlayKind::Electrified,
                        Element::Shield => TileOverlayKind::None,
                    };
                    if ov != TileOverlayKind::None {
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
                    NovaElement::Fire => (DamageKind::Fire, Element::Fire, TileOverlayKind::Fire, 5.5),
                    NovaElement::Ice => (DamageKind::Ice, Element::Ice, TileOverlayKind::Ice, 14.0),
                    NovaElement::Shock => (DamageKind::Shock, Element::Shock, TileOverlayKind::Electrified, 1.4),
                    NovaElement::Steam => (DamageKind::Steam, Element::Ice, TileOverlayKind::Steam, 6.5),
                };
                self.apply_aoe_burst(p_pos, radius, base_dmg, dkind, Some(pid), 5.5, false);
                if secondary_shock {
                    self.apply_aoe_burst(p_pos, radius + 0.5, 14.0 * dmg_mult, DamageKind::Shock, Some(pid), 2.0, false);
                }
                self.paint_overlay_circle(p_pos, radius * 0.85, ov, ttl, Some(pid));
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

}
