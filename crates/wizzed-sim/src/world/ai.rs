use wizzed_proto::{
    EnemyKind, EntityId, ProjectileKind, PropKind, SimEvent, TileKind, TileOverlayKind,
};
use glam::Vec2;

use super::combat::DamageSpec;
use super::physics::exp_lerp_factor;
use super::tables::{enemy_stats, ENEMY_MELEE_WINDUP_SECS};
use super::{
    DamageKind, Projectile, World, DREAD_KNIGHT_TURN_RATE, FLOW_CARDINAL_COST, FLOW_DIAG_COST,
    FLOW_HAZARD_PENALTY, FLOW_RECOMPUTE_SECS, FLOW_UNREACHABLE, PLAYER_RADIUS,
};

impl World {
    // -------------------------------------------------------------------------
    // Dual Multi-Source BFS Flow-Fields (Walkers & Floaters)
    // -------------------------------------------------------------------------
    pub(super) fn is_flow_tile_passable(&self, x: i32, y: i32, floater: bool) -> bool {
        if !self.map.in_bounds(x, y) {
            return false;
        }
        let t = self.map.tile(x, y);
        if t.is_solid() {
            return false;
        }
        if !floater && t == TileKind::Pit {
            return false;
        }
        true
    }

    pub(super) fn update_flow_fields(&mut self, dt: f32) {
        // Skip BFS completely when there are no active combat enemies (e.g. Hub with only TrainingDummy, or cleared rooms)
        if !self
            .enemies
            .iter()
            .any(|e| e.hp > 0.0 && e.kind != EnemyKind::TrainingDummy)
        {
            return;
        }
        let len = (self.map.width as usize) * (self.map.height as usize);
        let resized = self.flow_walkers.len() != len || self.flow_floaters.len() != len;
        if resized {
            self.flow_walkers.resize(len, FLOW_UNREACHABLE);
            self.flow_floaters.resize(len, FLOW_UNREACHABLE);
        }

        // Check whether any alive player changed integer tile
        let mut alive_count = 0usize;
        let mut tile_changed = false;
        for p in &self.players {
            if !p.alive {
                continue;
            }
            let pt = (p.pos.x.floor() as i32, p.pos.y.floor() as i32);
            if self.last_player_tiles.get(alive_count).copied() != Some(pt) {
                tile_changed = true;
            }
            alive_count += 1;
        }
        if alive_count != self.last_player_tiles.len() {
            tile_changed = true;
        }

        self.flow_timer -= dt;
        if resized || tile_changed || self.flow_timer <= 0.0 {
            self.flow_timer = FLOW_RECOMPUTE_SECS;
            self.last_player_tiles.clear();
            for p in &self.players {
                if p.alive {
                    self.last_player_tiles
                        .push((p.pos.x.floor() as i32, p.pos.y.floor() as i32));
                }
            }
            self.recompute_flow_field(false);
            self.recompute_flow_field(true);
        }
    }

    pub(super) fn recompute_flow_field(&mut self, floater: bool) {
        const DIRS: [(i32, i32, u16); 8] = [
            (1, 0, FLOW_CARDINAL_COST),
            (-1, 0, FLOW_CARDINAL_COST),
            (0, 1, FLOW_CARDINAL_COST),
            (0, -1, FLOW_CARDINAL_COST),
            (1, 1, FLOW_DIAG_COST),
            (1, -1, FLOW_DIAG_COST),
            (-1, 1, FLOW_DIAG_COST),
            (-1, -1, FLOW_DIAG_COST),
        ];

        let w = self.map.width as usize;
        let h = self.map.height as usize;
        let len = w * h;

        let mut field = if floater {
            std::mem::take(&mut self.flow_floaters)
        } else {
            std::mem::take(&mut self.flow_walkers)
        };
        field.resize(len, FLOW_UNREACHABLE);
        field.fill(FLOW_UNREACHABLE);

        self.flow_queue.clear();
        for &(px, py) in &self.last_player_tiles {
            if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                let idx = (py as usize) * w + (px as usize);
                if field[idx] != 0 {
                    field[idx] = 0;
                    self.flow_queue.push_back(idx);
                }
            }
        }

        while let Some(cidx) = self.flow_queue.pop_front() {
            let cur_cost = field[cidx];
            let cx = (cidx % w) as i32;
            let cy = (cidx / w) as i32;

            for &(dx, dy, step_cost) in &DIRS {
                let nx = cx + dx;
                let ny = cy + dy;
                if !self.is_flow_tile_passable(nx, ny, floater) {
                    continue;
                }
                // Strict no-corner-cutting on diagonal steps
                if dx != 0 && dy != 0 {
                    if !self.is_flow_tile_passable(cx + dx, cy, floater)
                        || !self.is_flow_tile_passable(cx, cy + dy, floater)
                    {
                        continue;
                    }
                }
                let nidx = (ny as usize) * w + (nx as usize);
                let hazard_pen = if !floater
                    && matches!(
                        self.map.overlays[nidx],
                        TileOverlayKind::Fire | TileOverlayKind::Electrified
                    ) {
                    FLOW_HAZARD_PENALTY
                } else {
                    0
                };
                let cand_cost = cur_cost.saturating_add(step_cost).saturating_add(hazard_pen);
                if cand_cost < field[nidx] {
                    field[nidx] = cand_cost;
                    self.flow_queue.push_back(nidx);
                }
            }
        }

        if floater {
            self.flow_floaters = field;
        } else {
            self.flow_walkers = field;
        }
    }

    pub(super) fn sample_flow_dir(&self, pos: Vec2, target_pos: Vec2, floater: bool) -> Vec2 {
        let direct = target_pos - pos;
        let dist = direct.length();
        let direct_dir = if dist > 1e-4 {
            direct / dist
        } else {
            Vec2::new(1.0, 0.0)
        };

        // Switch to smooth direct seek at close range when LOS is clear
        // (walkers also require no chasm Pit along the direct line so they route around chasms!)
        let direct_clear = if floater {
            self.has_line_of_sight(pos, target_pos)
        } else {
            self.has_line_of_sight_walkable(pos, target_pos)
        };
        if dist < 3.2 && direct_clear {
            return direct_dir;
        }

        let w = self.map.width as usize;
        let field = if floater {
            &self.flow_floaters
        } else {
            &self.flow_walkers
        };
        let cx = pos.x.floor() as i32;
        let cy = pos.y.floor() as i32;
        if !self.map.in_bounds(cx, cy) {
            return direct_dir;
        }
        let cidx = (cy as usize) * w + (cx as usize);
        let Some(&cur_cost) = field.get(cidx) else {
            return direct_dir;
        };
        if cur_cost == 0 || cur_cost == FLOW_UNREACHABLE {
            return direct_dir;
        }

        const DIRS: [(i32, i32); 8] = [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ];

        let mut grad = Vec2::ZERO;
        let mut best_cost = cur_cost;
        let mut best_center = Vec2::ZERO;
        for &(dx, dy) in &DIRS {
            let nx = cx + dx;
            let ny = cy + dy;
            if !self.is_flow_tile_passable(nx, ny, floater) {
                continue;
            }
            if dx != 0 && dy != 0 {
                if !self.is_flow_tile_passable(cx + dx, cy, floater)
                    || !self.is_flow_tile_passable(cx, cy + dy, floater)
                {
                    continue;
                }
            }
            let nidx = (ny as usize) * w + (nx as usize);
            let ncost = field[nidx];
            if ncost < cur_cost {
                let drop = (cur_cost - ncost) as f32;
                let center = Vec2::new(nx as f32 + 0.5, ny as f32 + 0.5);
                let to_center = (center - pos).normalize_or_zero();
                grad += to_center * (drop * drop);
                if ncost < best_cost {
                    best_cost = ncost;
                    best_center = center;
                }
            }
        }

        if grad.length_squared() > 1e-6 {
            grad.normalize()
        } else if best_cost < cur_cost {
            (best_center - pos).normalize_or_zero()
        } else {
            direct_dir
        }
    }

    // -------------------------------------------------------------------------
    // Enemies & Multi-Phase Reliquary Lich AI
    // -------------------------------------------------------------------------
    pub(super) fn step_enemies(&mut self, dt: f32) {
        let count = self.enemies.len();
        let mut spawned_skeletons: Vec<(Vec2, u8)> = Vec::new();
        let mut consumed_bones: Vec<EntityId> = Vec::new();
        let mut spawned_bones: Vec<Vec2> = Vec::new();

        for i in 0..count {
            if self.enemies[i].hp <= 0.0 {
                continue;
            }
            let kind = self.enemies[i].kind;

            // Status ticks
            self.enemies[i].hit_flash = (self.enemies[i].hit_flash - dt * 4.5).max(0.0);
            self.enemies[i].hit_sfx_cd = (self.enemies[i].hit_sfx_cd - dt).max(0.0);
            self.enemies[i].status_wet = (self.enemies[i].status_wet - dt).max(0.0);
            self.enemies[i].status_burn = (self.enemies[i].status_burn - dt).max(0.0);
            self.enemies[i].status_frozen = (self.enemies[i].status_frozen - dt).max(0.0);
            self.enemies[i].attack_cd = (self.enemies[i].attack_cd - dt).max(0.0);
            self.enemies[i].raise_cd = (self.enemies[i].raise_cd - dt).max(0.0);
            self.enemies[i].knockback_timer = (self.enemies[i].knockback_timer - dt).max(0.0);
            self.enemies[i].armor_broken_timer = (self.enemies[i].armor_broken_timer - dt).max(0.0);
            if self.enemies[i].knockback_timer > 0.25 {
                self.enemies[i].melee_windup = 0.0;
            }
            self.enemies[i].anim_time = (self.enemies[i].anim_time + dt * 5.0).rem_euclid(4096.0);

            if self.enemies[i].status_burn > 0.0 {
                let pos = self.enemies[i].pos;
                let att = self.enemies[i].last_attacker;
                self.damage_enemy(
                    i,
                    DamageSpec {
                        amount: 9.0 * dt,
                        kind: DamageKind::Fire,
                        source_pos: pos,
                        attacker: att,
                        ignores_armor: false,
                        breaks_boss_ward: false,
                        heavy: false,
                        is_dot: true,
                    },
                );
                if self.enemies[i].hp <= 0.0 {
                    continue;
                }
            }

            // Training dummy heals back up out of combat
            if kind == EnemyKind::TrainingDummy {
                self.enemies[i].dummy_regen_timer -= dt;
                if self.enemies[i].dummy_regen_timer <= 0.0 {
                    self.enemies[i].hp = self.enemies[i].max_hp;
                }
                self.enemies[i].vel *= (-6.0 * dt).exp();
                continue;
            }

            // Friendly flaming skull (BoneSpark relic) chases nearest hostile
            if kind == EnemyKind::FriendlySkull {
                let pos = self.enemies[i].pos;
                if let Some((tidx, tpos)) = self
                    .enemies
                    .iter()
                    .enumerate()
                    .filter(|(idx, e)| {
                        *idx != i && e.hp > 0.0 && !matches!(e.kind, EnemyKind::FriendlySkull | EnemyKind::TrainingDummy)
                    })
                    .min_by(|(_, a), (_, b)| {
                        a.pos
                            .distance_squared(pos)
                            .partial_cmp(&b.pos.distance_squared(pos))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(idx, e)| (idx, e.pos))
                {
                    let dir = (tpos - pos).normalize_or_zero();
                    self.enemies[i].vel = dir * 4.8;
                    let (np, nv) = self.move_circle_against_world(pos, self.enemies[i].vel, 0.32, dt, false);
                    self.enemies[i].pos = np;
                    self.enemies[i].vel = nv;
                    if np.distance(tpos) < 0.9 {
                        self.enemies[i].hp = 0.0;
                        self.damage_enemy(
                            tidx,
                            DamageSpec {
                                amount: enemy_stats(EnemyKind::FriendlySkull).melee_damage,
                                kind: DamageKind::Fire,
                                source_pos: np,
                                attacker: None,
                                ignores_armor: false,
                                breaks_boss_ward: false,
                                heavy: true,
                                is_dot: false,
                            },
                        );
                        self.paint_overlay_circle(np, 1.3, TileOverlayKind::Fire, 4.0, None);
                    }
                }
                continue;
            }

            // Find nearest alive player
            let pos = self.enemies[i].pos;
            let nearest = self
                .players
                .iter()
                .filter(|p| p.alive)
                .min_by(|a, b| {
                    a.pos
                        .distance_squared(pos)
                        .partial_cmp(&b.pos.distance_squared(pos))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|p| (p.id, p.pos));

            let Some((target_pid, target_pos)) = nearest else {
                continue;
            };

            // Wake up once player enters this enemy's room or gets within 11 tiles
            if !self.enemies[i].activated {
                let p_room = self.map.room_at(target_pos.x, target_pos.y);
                if p_room == Some(self.enemies[i].room_id) || target_pos.distance(pos) < 10.5 {
                    self.enemies[i].activated = true;
                } else {
                    continue;
                }
            }

            let to_player = target_pos - pos;
            let dist = to_player.length();
            let dir = if dist > 0.01 { to_player / dist } else { Vec2::new(1.0, 0.0) };
            let speed_mult = if self.enemies[i].status_frozen > 0.0 { 0.35 } else { 1.0 };

            // DreadKnight rate-limits facing rotation (~2.4 rad/s) so agile wizards can flank its 120° shield!
            if kind == EnemyKind::DreadKnight {
                let cur_facing = if self.enemies[i].facing.length_squared() > 1e-4 {
                    self.enemies[i].facing.normalize()
                } else {
                    dir
                };
                let cur_ang = cur_facing.y.atan2(cur_facing.x);
                let target_ang = dir.y.atan2(dir.x);
                let mut delta_ang = target_ang - cur_ang;
                while delta_ang > std::f32::consts::PI {
                    delta_ang -= std::f32::consts::TAU;
                }
                while delta_ang < -std::f32::consts::PI {
                    delta_ang += std::f32::consts::TAU;
                }
                let max_turn = DREAD_KNIGHT_TURN_RATE * dt * speed_mult;
                let new_ang = cur_ang + delta_ang.clamp(-max_turn, max_turn);
                self.enemies[i].facing = Vec2::new(new_ang.cos(), new_ang.sin());
            } else {
                self.enemies[i].facing = dir;
            }

            let estats = enemy_stats(kind);
            match kind {
                EnemyKind::Skeleton => {
                    let steer = self.sample_flow_dir(pos, target_pos, false);
                    let reach = self.enemies[i].radius + PLAYER_RADIUS + 0.35;
                    let windup_slow = if self.enemies[i].melee_windup > 0.0 { 0.35 } else { 1.0 };
                    let desired = steer * (estats.move_speed * speed_mult * windup_slow);
                    self.enemies[i].vel = self.enemies[i]
                        .vel
                        .lerp(desired, exp_lerp_factor(6.0, dt));
                    if self.enemies[i].melee_windup > 0.0 {
                        self.enemies[i].melee_windup =
                            (self.enemies[i].melee_windup + dt / ENEMY_MELEE_WINDUP_SECS).min(1.0);
                        if self.enemies[i].melee_windup >= 1.0 {
                            self.enemies[i].melee_windup = 0.0;
                            self.enemies[i].attack_cd = estats.attack_cd;
                            let facing = self.enemies[i].facing.normalize_or_zero();
                            if dist <= reach + 0.18 && dir.dot(facing) >= 0.2 {
                                self.damage_player_melee(
                                    target_pid,
                                    estats.melee_damage,
                                    DamageKind::Physical,
                                    pos,
                                );
                            }
                        }
                    } else if dist <= reach && self.enemies[i].attack_cd <= 0.0 {
                        self.enemies[i].melee_windup = (dt / ENEMY_MELEE_WINDUP_SECS).min(0.99);
                    }
                }

                EnemyKind::DreadKnight => {
                    let steer = self.sample_flow_dir(pos, target_pos, false);
                    let reach = self.enemies[i].radius + PLAYER_RADIUS + 0.45;
                    let windup_slow = if self.enemies[i].melee_windup > 0.0 { 0.30 } else { 1.0 };
                    let desired = steer * (estats.move_speed * speed_mult * windup_slow);
                    self.enemies[i].vel = self.enemies[i]
                        .vel
                        .lerp(desired, exp_lerp_factor(4.5, dt));
                    if self.enemies[i].melee_windup > 0.0 {
                        self.enemies[i].melee_windup =
                            (self.enemies[i].melee_windup + dt / ENEMY_MELEE_WINDUP_SECS).min(1.0);
                        if self.enemies[i].melee_windup >= 1.0 {
                            self.enemies[i].melee_windup = 0.0;
                            self.enemies[i].attack_cd = estats.attack_cd;
                            let facing = self.enemies[i].facing.normalize_or_zero();
                            if dist <= reach + 0.22 && dir.dot(facing) >= 0.2 {
                                self.damage_player_melee(
                                    target_pid,
                                    estats.melee_damage,
                                    DamageKind::Physical,
                                    pos,
                                );
                            }
                        }
                    } else if dist <= reach && self.enemies[i].attack_cd <= 0.0 {
                        self.enemies[i].melee_windup = (dt / ENEMY_MELEE_WINDUP_SECS).min(0.99);
                    }
                }

                EnemyKind::FrostWraith => {
                    let steer = self.sample_flow_dir(pos, target_pos, true);
                    let reach = self.enemies[i].radius + PLAYER_RADIUS + 0.35;
                    let windup_slow = if self.enemies[i].melee_windup > 0.0 { 0.35 } else { 1.0 };
                    let desired = steer * (estats.move_speed * windup_slow);
                    self.enemies[i].vel = self.enemies[i]
                        .vel
                        .lerp(desired, exp_lerp_factor(5.5, dt));
                    if self.enemies[i].melee_windup > 0.0 {
                        self.enemies[i].melee_windup =
                            (self.enemies[i].melee_windup + dt / ENEMY_MELEE_WINDUP_SECS).min(1.0);
                        if self.enemies[i].melee_windup >= 1.0 {
                            self.enemies[i].melee_windup = 0.0;
                            self.enemies[i].attack_cd = estats.attack_cd;
                            let facing = self.enemies[i].facing.normalize_or_zero();
                            if dist <= reach + 0.18 && dir.dot(facing) >= 0.2 {
                                if self.damage_player_melee(
                                    target_pid,
                                    estats.melee_damage,
                                    DamageKind::Ice,
                                    pos,
                                ) {
                                    if let Some(p) = self.players.iter_mut().find(|p| p.id == target_pid) {
                                        p.status_frozen = p.status_frozen.max(1.8);
                                    }
                                }
                            }
                        }
                    } else if dist <= reach && self.enemies[i].attack_cd <= 0.0 {
                        self.enemies[i].melee_windup = (dt / ENEMY_MELEE_WINDUP_SECS).min(0.99);
                    }
                }

                EnemyKind::OilGoblin => {
                    let has_los = self.has_line_of_sight(pos, target_pos);
                    let strafe_sign = if ((self.time * 0.45 + self.enemies[i].id as f32) as i32) % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    let perp = Vec2::new(-dir.y, dir.x) * strafe_sign;
                    let desired = if !has_los || dist > 8.5 {
                        self.sample_flow_dir(pos, target_pos, false) * (estats.move_speed * speed_mult)
                    } else if dist < 3.5 {
                        // Backpedal + strafe when rushed
                        let retreat = (-dir * 0.85 + perp * 0.55).normalize_or_zero();
                        retreat * (2.9 * speed_mult)
                    } else if dist < 4.2 {
                        let sidestep = (-dir * 0.30 + perp * 0.90).normalize_or_zero();
                        sidestep * (1.85 * speed_mult)
                    } else {
                        perp * (1.25 * speed_mult)
                    };
                    self.enemies[i].vel = self.enemies[i]
                        .vel
                        .lerp(desired, exp_lerp_factor(6.0, dt));
                    if dist <= 9.0 && self.enemies[i].attack_cd <= 0.0 && has_los {
                        self.enemies[i].attack_cd = estats.attack_cd;
                        let pid = self.alloc_entity_id();
                        self.projectiles.push(Projectile {
                            id: pid,
                            kind: ProjectileKind::OilPot,
                            pos: pos + dir * 0.5,
                            vel: dir * 6.8,
                            radius: 0.28,
                            ttl: (dist / 6.8).clamp(0.3, 1.4),
                            damage: estats.melee_damage,
                            power: 1,
                            owner: None,
                            from_enemy: true,
                            brazier_boosted: false,
                        });
                    }
                }

                EnemyKind::Necromancer => {
                    if let Some(bone_id) = self.enemies[i].channeling_raise {
                        // Continue raising BonePile if active and still in line-of-sight
                        let valid_bpos = self
                            .props
                            .iter()
                            .find(|p| p.active && p.id == bone_id && p.kind == PropKind::BonePile)
                            .map(|p| p.pos)
                            .filter(|&bpos| self.has_line_of_sight(pos, bpos));
                        if let Some(bpos) = valid_bpos {
                            self.enemies[i].vel *= (-8.0 * dt).exp();
                            self.enemies[i].raise_timer += dt;
                            if self.enemies[i].raise_timer >= 2.2 {
                                self.enemies[i].channeling_raise = None;
                                self.enemies[i].raise_timer = 0.0;
                                self.enemies[i].attack_cd = 2.0;
                                consumed_bones.push(bone_id);
                                spawned_skeletons.push((bpos, self.enemies[i].room_id));
                            }
                        } else {
                            self.enemies[i].channeling_raise = None;
                            self.enemies[i].raise_timer = 0.0;
                        }
                    } else {
                        // Check if any alive player is crowding within < 4.45 tiles
                        let threatened = dist < 4.45;

                        // Look for nearby BonePile with line-of-sight to raise!
                        let near_bone = if !threatened && self.enemies[i].attack_cd <= 0.0 {
                            self.props
                                .iter()
                                .filter(|p| {
                                    p.active
                                        && p.kind == PropKind::BonePile
                                        && p.pos.distance(pos) <= 9.5
                                        && self.has_line_of_sight(pos, p.pos)
                                })
                                .min_by(|a, b| {
                                    a.pos
                                        .distance_squared(pos)
                                        .partial_cmp(&b.pos.distance_squared(pos))
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .map(|p| p.id)
                        } else {
                            None
                        };

                        if let Some(bid) = near_bone {
                            self.enemies[i].channeling_raise = Some(bid);
                            self.enemies[i].raise_timer = 0.0;
                        } else if threatened {
                            // Kite away from close players while avoiding backing straight into walls
                            let strafe = Vec2::new(-dir.y, dir.x)
                                * if self.enemies[i].id % 2 == 0 { 1.0 } else { -1.0 };
                            let away = -dir;
                            let probe = pos + away * 0.9;
                            let kite_dir = if self.collides_solid_tile(probe, self.enemies[i].radius, true) {
                                (away * 0.35 + strafe * 0.95).normalize_or_zero()
                            } else {
                                (away * 0.85 + strafe * 0.30).normalize_or_zero()
                            };
                            let desired = kite_dir * (2.15 * speed_mult);
                            self.enemies[i].vel = self.enemies[i]
                                .vel
                                .lerp(desired, exp_lerp_factor(5.5, dt));
                        } else {
                            // Seek LOS to an uncremated BonePile within 9.5 tiles if one exists!
                            let blocked_bone = self
                                .props
                                .iter()
                                .filter(|p| {
                                    p.active
                                        && p.kind == PropKind::BonePile
                                        && p.pos.distance(pos) <= 9.5
                                })
                                .min_by(|a, b| {
                                    a.pos
                                        .distance_squared(pos)
                                        .partial_cmp(&b.pos.distance_squared(pos))
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .map(|p| p.pos);
                            let desired = if let Some(bpos) = blocked_bone {
                                (bpos - pos).normalize_or_zero() * (1.85 * speed_mult)
                            } else if dist > 8.5 || !self.has_line_of_sight(pos, target_pos) {
                                self.sample_flow_dir(pos, target_pos, false) * (1.9 * speed_mult)
                            } else {
                                Vec2::ZERO
                            };
                            self.enemies[i].vel = self.enemies[i]
                                .vel
                                .lerp(desired, exp_lerp_factor(5.0, dt));
                        }
                    }
                }


                EnemyKind::ReliquaryLich => {
                    self.step_reliquary_lich(
                        i,
                        pos,
                        dir,
                        dist,
                        speed_mult,
                        dt,
                        &mut consumed_bones,
                        &mut spawned_skeletons,
                        &mut spawned_bones,
                    );
                }


                EnemyKind::TrainingDummy | EnemyKind::FriendlySkull => {}
            }

            // Integrate enemy position against tiles & solid props:
            // Walking enemies steer around chasm Pits voluntarily, but fall into the abyss when knocked/shoved over!
            let vel = self.enemies[i].vel;
            let rad = self.enemies[i].radius;
            let is_walker = matches!(
                kind,
                EnemyKind::Skeleton
                    | EnemyKind::OilGoblin
                    | EnemyKind::DreadKnight
                    | EnemyKind::Necromancer
            );
            let avoid_pits = is_walker && self.enemies[i].knockback_timer <= 0.0;
            let (np, nv) =
                self.move_entity_against_world_and_props(pos, vel, rad, dt, avoid_pits, false, None);
            self.enemies[i].pos = np;
            self.enemies[i].vel = nv;

            if is_walker
                && self.map.tile(np.x.floor() as i32, np.y.floor() as i32) == TileKind::Pit
            {
                let max_hp = self.enemies[i].max_hp;
                self.enemies[i].hp = 0.0;
                self.enemies[i].fell_in_pit = true;
                self.enemies[i].channeling_raise = None;
                self.pending_events.push(SimEvent::HitImpact {
                    x: np.x,
                    y: np.y,
                    amount: max_hp,
                    friendly_fire: false,
                    heavy: true,
                });
                self.spawn_floating_text(np, "ABYSS!", [180, 120, 255], 1.25);
            }
        }

        // Pairwise enemy-enemy separation (dist < e1.radius + e2.radius + 0.16), tile/pit-safe,
        // with deterministic fallback angle on exact overlap so stacked hordes fan out cleanly!
        let n_enemies = self.enemies.len();
        if n_enemies >= 2 {
            let mut sep_push = vec![Vec2::ZERO; n_enemies];
            for i in 0..n_enemies {
                let e1 = &self.enemies[i];
                if e1.hp <= 0.0
                    || matches!(e1.kind, EnemyKind::TrainingDummy | EnemyKind::FriendlySkull)
                {
                    continue;
                }
                for j in (i + 1)..n_enemies {
                    let e2 = &self.enemies[j];
                    if e2.hp <= 0.0
                        || matches!(e2.kind, EnemyKind::TrainingDummy | EnemyKind::FriendlySkull)
                    {
                        continue;
                    }
                    let min_sep = e1.radius + e2.radius + 0.16;
                    let diff = e1.pos - e2.pos;
                    let dist_sq = diff.length_squared();
                    if dist_sq < min_sep * min_sep {
                        let (dir, dist) = if dist_sq > 1e-6 {
                            let d = dist_sq.sqrt();
                            (diff / d, d)
                        } else {
                            let hash = e1
                                .id
                                .wrapping_mul(2654435761)
                                ^ e2.id.wrapping_mul(2246822519);
                            let ang = (hash % 3600) as f32 * (std::f32::consts::TAU / 3600.0);
                            (Vec2::new(ang.cos(), ang.sin()), 0.0)
                        };
                        let overlap = min_sep - dist;
                        let push = dir * (overlap * 0.55);
                        sep_push[i] += push;
                        sep_push[j] -= push;
                    }
                }
            }
            let sep_factor = exp_lerp_factor(10.0, dt);
            for (i, push) in sep_push.into_iter().enumerate() {
                if push.length_squared() <= 1e-8 {
                    continue;
                }
                let kind = self.enemies[i].kind;
                let avoid_pits = matches!(
                    kind,
                    EnemyKind::Skeleton
                        | EnemyKind::OilGoblin
                        | EnemyKind::DreadKnight
                        | EnemyKind::Necromancer
                );
                let rad = self.enemies[i].radius;
                let pos = self.enemies[i].pos;
                let delta = push.clamp_length_max(1.25) * sep_factor;
                let cand = pos + delta;
                if !self.collides_solid_tile(cand, rad, avoid_pits)
                    && !self.collides_solid_prop(cand, rad)
                {
                    self.enemies[i].pos = cand;
                } else {
                    let cand_x = Vec2::new(cand.x, pos.y);
                    if !self.collides_solid_tile(cand_x, rad, avoid_pits)
                        && !self.collides_solid_prop(cand_x, rad)
                    {
                        self.enemies[i].pos.x = cand_x.x;
                    }
                    let cand_y = Vec2::new(self.enemies[i].pos.x, cand.y);
                    if !self.collides_solid_tile(cand_y, rad, avoid_pits)
                        && !self.collides_solid_prop(cand_y, rad)
                    {
                        self.enemies[i].pos.y = cand_y.y;
                    }
                }
            }
        }

        // Apply raised skeletons & consumed bones
        for bid in consumed_bones {
            if let Some(p) = self.props.iter_mut().find(|p| p.id == bid) {
                p.active = false;
            }
        }
        for (spos, room_id) in spawned_skeletons {
            let sid = self.alloc_entity_id();
            let party_size = self.players.len().max(1);
            let mut skel = Self::make_enemy(
                sid,
                EnemyKind::Skeleton,
                spos,
                room_id,
                self.current_floor,
                party_size,
            );
            skel.activated = true;
            self.enemies.push(skel);
            self.spawn_floating_text(spos, "RAISED!", [190, 120, 255], 1.0);
        }
        for bpos in spawned_bones {
            if !self.map.tile(bpos.x.floor() as i32, bpos.y.floor() as i32).is_solid() {
                let bid = self.alloc_entity_id();
                self.props.push(Self::make_prop(bid, PropKind::BonePile, bpos, None, None, None));
            }
        }
    }

}
