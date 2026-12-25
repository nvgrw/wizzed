use wizzed_proto::movement::{
    self, PlayerMotionParams, PlayerMotionState,
};
use wizzed_proto::{
    EnemyKind, PlayerId, ProjectileKind, PropKind, RelicKind, TileKind, TileOverlayKind,
};
use glam::Vec2;

use super::{DamageKind, World, PLAYER_RADIUS};

impl World {
    /// Steps a player's velocity and position using the shared `wizzed_proto::movement`
    /// solver (identical to `wizzed-web` client prediction) and imparts tactile walk-bump
    /// nudges to adjacent movable props.
    pub(super) fn step_player_physics(&mut self, pidx: usize, dt: f32) -> (Vec2, Vec2) {
        let pid = self.players[pidx].id;
        let prev_pos = self.players[pidx].pos;
        let prev_vel = self.players[pidx].vel;
        let params = PlayerMotionParams {
            move_x: self.players[pidx].input.move_x,
            move_y: self.players[pidx].input.move_y,
            channeling: self.players[pidx].channeling.is_some(),
            status_frozen: self.players[pidx].status_frozen > 0.0,
            self_frozen: self.players[pidx].self_frozen > 0.0,
            has_frost_skates: self.players[pidx].has_relic(RelicKind::FrostSkates),
            speed_boost: self.players[pidx].speed_boost_timer > 0.0,
        };
        let state = PlayerMotionState {
            x: prev_pos.x,
            y: prev_pos.y,
            vx: prev_vel.x,
            vy: prev_vel.y,
        };

        let solid_props: Vec<(f32, f32, f32)> = self
            .props
            .iter()
            .filter(|prop| prop.active && is_solid_prop(prop.kind))
            .map(|prop| (prop.pos.x, prop.pos.y, prop.radius))
            .collect();

        let next = movement::step_player_motion(state, &params, dt, &self.map, &solid_props);
        let new_pos = Vec2::new(next.x, next.y);
        let new_vel = Vec2::new(next.vx, next.vy);

        // Gentle tactile walk-bump nudge when pushing into movable props
        let (mx, my) = movement::clamp_move_dir(params.move_x, params.move_y);
        let push_vel = if params.self_frozen {
            prev_vel
        } else {
            Vec2::new(mx, my) * movement::PLAYER_MAX_SPEED
        };
        if push_vel.length_squared() > 0.04 {
            for prop in &mut self.props {
                if !prop.active || prop.vine_bound {
                    continue;
                }
                let nudge_strength = match prop.kind {
                    PropKind::StoneBoulder => {
                        let on_ice = self.map.overlay(
                            prop.pos.x.floor() as i32,
                            prop.pos.y.floor() as i32,
                        ) == TileOverlayKind::Ice;
                        if on_ice { 0.55 } else { 0.35 }
                    }
                    PropKind::OilCask => 1.6,
                    // Keep pedestal-bound puzzle prisms anchored against walking bumps!
                    PropKind::GlassPrism if prop.pedestal_tile.is_some() => 0.0,
                    PropKind::GlassPrism => 0.9,
                    PropKind::BonePile
                    | PropKind::ShieldMonolith
                    | PropKind::MagmaMine
                    | PropKind::TeslaTurret
                    | PropKind::ShieldDome
                    | PropKind::MoltenBell
                    | PropKind::IceWall
                    | PropKind::Brazier
                    | PropKind::Campfire
                    | PropKind::LanternPost
                    | PropKind::ConduitGrate
                    | PropKind::RelicPickup
                    | PropKind::CursedAltarProp => 0.0,
                };
                if nudge_strength <= 0.0 {
                    continue;
                }
                let contact_d = PLAYER_RADIUS + prop.radius + 0.06;
                let diff = new_pos - prop.pos;
                let dist_sq = diff.length_squared();
                if dist_sq < contact_d * contact_d && dist_sq > 1e-8 {
                    let n = diff / dist_sq.sqrt();
                    let vn = push_vel.dot(n);
                    if vn < 0.0 {
                        let push_speed = (-vn).min(6.5);
                        prop.vel += (-n) * push_speed * (nudge_strength * dt);
                        let on_ice = self.map.overlay(
                            prop.pos.x.floor() as i32,
                            prop.pos.y.floor() as i32,
                        ) == TileOverlayKind::Ice;
                        if prop.kind != PropKind::StoneBoulder || on_ice {
                            prop.last_shover = Some(pid);
                        }
                    }
                }
            }
        }

        (new_pos, new_vel)
    }

    /// Unified wall-LOS check for radial AoE blasts, knockbacks, singularities, and tile overlays.
    /// Returns `false` if any solid wall tile lies strictly between `center` and `target`.
    pub(super) fn aoe_reaches(&self, center: Vec2, target: Vec2) -> bool {
        self.has_line_of_sight(center, target)
    }

    /// Mass-weighted server-side player↔enemy circle separation so mobs can NEVER sit inside
    /// a player's hitbox (heavier enemies like DreadKnight / ReliquaryLich resist push more).
    pub(super) fn resolve_player_enemy_separation(&mut self) {
        let p_count = self.players.len();
        let e_count = self.enemies.len();
        if p_count == 0 || e_count == 0 {
            return;
        }
        let player_mass = 1.0_f32;
        for pidx in 0..p_count {
            if !self.players[pidx].alive || self.players[pidx].self_frozen > 0.0 {
                continue;
            }
            for eidx in 0..e_count {
                let ekind = self.enemies[eidx].kind;
                if self.enemies[eidx].hp <= 0.0 || ekind == EnemyKind::FriendlySkull {
                    continue;
                }
                let p_pos = self.players[pidx].pos;
                let e_pos = self.enemies[eidx].pos;
                let e_rad = self.enemies[eidx].radius;
                let min_d = PLAYER_RADIUS + e_rad;
                let diff = p_pos - e_pos;
                let dist_sq = diff.length_squared();
                if dist_sq >= min_d * min_d {
                    continue;
                }
                let (n, dist) = if dist_sq > 1e-6 {
                    let d = dist_sq.sqrt();
                    (diff / d, d)
                } else {
                    let ang = ((self.players[pidx].id.wrapping_mul(41)
                        ^ self.enemies[eidx].id.wrapping_mul(19))
                        % 360) as f32
                        * (std::f32::consts::TAU / 360.0);
                    (Vec2::new(ang.cos(), ang.sin()), 0.0)
                };
                let overlap = (min_d - dist) + 1e-3;
                let enemy_mass = match ekind {
                    EnemyKind::Skeleton => 0.75,
                    EnemyKind::OilGoblin => 0.70,
                    EnemyKind::FrostWraith => 0.80,
                    EnemyKind::Necromancer => 0.85,
                    EnemyKind::DreadKnight => 2.60,
                    EnemyKind::ReliquaryLich => 4.00,
                    EnemyKind::TrainingDummy => 1000.0,
                    EnemyKind::FriendlySkull => 0.50,
                };
                let total_m = player_mass + enemy_mass;
                let w_p = enemy_mass / total_m;
                let w_e = player_mass / total_m;

                let p_cand = p_pos + n * (overlap * w_p);
                let mut p_moved = false;
                if !self.collides_solid_tile(p_cand, PLAYER_RADIUS, true)
                    && !self.collides_solid_prop(p_cand, PLAYER_RADIUS)
                {
                    self.players[pidx].pos = p_cand;
                    p_moved = true;
                }

                let avoid_pits = matches!(
                    ekind,
                    EnemyKind::Skeleton
                        | EnemyKind::OilGoblin
                        | EnemyKind::DreadKnight
                        | EnemyKind::Necromancer
                );
                let e_share = if p_moved { w_e } else { 1.0 };
                let e_cand = e_pos - n * (overlap * e_share);
                let mut e_moved = false;
                if ekind != EnemyKind::TrainingDummy
                    && !self.collides_solid_tile(e_cand, e_rad, avoid_pits)
                    && !self.collides_solid_prop(e_cand, e_rad)
                {
                    self.enemies[eidx].pos = e_cand;
                    e_moved = true;
                }

                // If enemy is pinned against a wall, push the player by the remaining separation
                if p_moved && !e_moved && ekind != EnemyKind::TrainingDummy {
                    let p_full = p_pos + n * overlap;
                    if !self.collides_solid_tile(p_full, PLAYER_RADIUS, true)
                        && !self.collides_solid_prop(p_full, PLAYER_RADIUS)
                    {
                        self.players[pidx].pos = p_full;
                    }
                }
            }
        }
    }

    pub(super) fn is_prop_corner_wedged(&self, pos: Vec2, radius: f32) -> bool {
        // A wizard (diameter 2 * PLAYER_RADIUS = 0.72) cannot fit behind a prop closer than
        // radius + 2 * PLAYER_RADIUS + margin to a solid wall on two orthogonal sides.
        let probe = radius + PLAYER_RADIUS * 2.0 + 0.14;
        let blocked_l = self.collides_solid_tile(pos + Vec2::new(-probe, 0.0), 0.05, false);
        let blocked_r = self.collides_solid_tile(pos + Vec2::new(probe, 0.0), 0.05, false);
        let blocked_u = self.collides_solid_tile(pos + Vec2::new(0.0, -probe), 0.05, false);
        let blocked_d = self.collides_solid_tile(pos + Vec2::new(0.0, probe), 0.05, false);
        (blocked_l || blocked_r) && (blocked_u || blocked_d)
    }

    /// Moves a player or enemy circle against BOTH solid tiles and active solid props using
    /// matching substeps, imparting a gentle tactile nudge to movable props when bumped by players,
    /// bouncing Self-Frozen bowlers cleanly off solid props, and clamping against tiles so a prop
    /// can never squeeze an entity into a solid wall or pit.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn move_entity_against_world_and_props(
        &mut self,
        pos: Vec2,
        mut vel: Vec2,
        radius: f32,
        dt: f32,
        avoid_pits: bool,
        bounce_off_props: bool,
        pusher_player: Option<PlayerId>,
    ) -> (Vec2, Vec2) {
        let mut p = pos;
        let max_disp = (vel.x.abs().max(vel.y.abs())) * dt;
        let substeps = ((max_disp / (radius * 0.45).max(0.1)).ceil() as usize).clamp(1, 16);
        let sub_dt = dt / substeps as f32;

        for _ in 0..substeps {
            // 1. Tile collision step (X then Y with flush clamping)
            let (next_p, next_v) =
                self.move_circle_against_world_single_step(p, vel, radius, sub_dt, avoid_pits);
            p = next_p;
            vel = next_v;

            // 2. Circle-vs-solid-prop pushout & optional gentle nudge impulse
            let prop_count = self.props.len();
            for j in 0..prop_count {
                if !self.props[j].active || !is_solid_prop(self.props[j].kind) {
                    continue;
                }
                let prop_pos = self.props[j].pos;
                let prop_rad = self.props[j].radius;
                let min_d = radius + prop_rad;
                let diff = p - prop_pos;
                let dist_sq = diff.length_squared();
                if dist_sq < min_d * min_d {
                    let n = if dist_sq > 1e-8 {
                        diff / dist_sq.sqrt()
                    } else if vel.length_squared() > 1e-6 {
                        -vel.normalize()
                    } else {
                        Vec2::X
                    };
                    let pushed = prop_pos + n * min_d;

                    // Keep entity outside solid tiles/pits after prop pushout!
                    if !self.collides_solid_tile(pushed, radius, avoid_pits) {
                        p = pushed;
                    } else {
                        let cand_x = Vec2::new(pushed.x, p.y);
                        if !self.collides_solid_tile(cand_x, radius, avoid_pits) {
                            p.x = cand_x.x;
                        }
                        let cand_y = Vec2::new(p.x, pushed.y);
                        if !self.collides_solid_tile(cand_y, radius, avoid_pits) {
                            p.y = cand_y.y;
                        }
                    }

                    // Velocity response along inward normal + gentle tactile nudge on movable props
                    let vn = vel.dot(n);
                    if vn < 0.0 {
                        if let Some(pid) = pusher_player {
                            let kind = self.props[j].kind;
                            if matches!(
                                kind,
                                PropKind::StoneBoulder | PropKind::OilCask | PropKind::GlassPrism
                            ) {
                                let p_on_ice = self.map.overlay(
                                    prop_pos.x.floor() as i32,
                                    prop_pos.y.floor() as i32,
                                ) == TileOverlayKind::Ice;
                                let nudge_strength = match kind {
                                    PropKind::StoneBoulder if p_on_ice => 2.2,
                                    PropKind::StoneBoulder => 0.35, // heavy on dry stone; needs Ice + Shield shove
                                    PropKind::OilCask => 1.6,
                                    // Keep pedestal-bound puzzle prisms anchored against walking bumps!
                                    PropKind::GlassPrism if self.props[j].pedestal_tile.is_some() => 0.0,
                                    PropKind::GlassPrism => 0.9,
                                    _ => 0.0,
                                };
                                if nudge_strength > 0.0 {
                                    let push_speed = (-vn).min(6.5);
                                    self.props[j].vel += (-n) * push_speed * (nudge_strength * sub_dt);
                                    if kind != PropKind::StoneBoulder || p_on_ice {
                                        self.props[j].last_shover = Some(pid);
                                    }
                                }
                            }
                        }

                        if bounce_off_props {
                            // Self-Frozen bowling players bounce crisply off solid boulders/monoliths!
                            vel -= 1.55 * vn * n;
                        } else {
                            // Smooth circular sliding around solid props
                            vel -= vn * n;
                        }
                    }
                }
            }
        }

        (p, vel)
    }

    pub(super) fn move_circle_against_world_single_step(
        &self,
        mut p: Vec2,
        mut vel: Vec2,
        radius: f32,
        sub_dt: f32,
        avoid_pits: bool,
    ) -> (Vec2, Vec2) {
        // X step with flush clamping on impact
        if vel.x.abs() > 1e-6 {
            let cand_x = Vec2::new(p.x + vel.x * sub_dt, p.y);
            if !self.collides_solid_tile(cand_x, radius, avoid_pits) {
                p.x = cand_x.x;
            } else {
                let flush_x = if vel.x > 0.0 {
                    let wall_x = (cand_x.x + radius).floor();
                    (wall_x - radius - 1e-4).max(p.x)
                } else {
                    let wall_x = (cand_x.x - radius).floor() + 1.0;
                    (wall_x + radius + 1e-4).min(p.x)
                };
                if !self.collides_solid_tile(Vec2::new(flush_x, p.y), radius, avoid_pits) {
                    p.x = flush_x;
                }
                vel.x = -vel.x * 0.35;
            }
        }

        // Y step with flush clamping on impact
        if vel.y.abs() > 1e-6 {
            let cand_y = Vec2::new(p.x, p.y + vel.y * sub_dt);
            if !self.collides_solid_tile(cand_y, radius, avoid_pits) {
                p.y = cand_y.y;
            } else {
                let flush_y = if vel.y > 0.0 {
                    let wall_y = (cand_y.y + radius).floor();
                    (wall_y - radius - 1e-4).max(p.y)
                } else {
                    let wall_y = (cand_y.y - radius).floor() + 1.0;
                    (wall_y + radius + 1e-4).min(p.y)
                };
                if !self.collides_solid_tile(Vec2::new(p.x, flush_y), radius, avoid_pits) {
                    p.y = flush_y;
                }
                vel.y = -vel.y * 0.35;
            }
        }

        (p, vel)
    }

    pub(super) fn move_circle_against_world(
        &self,
        pos: Vec2,
        mut vel: Vec2,
        radius: f32,
        dt: f32,
        avoid_pits: bool,
    ) -> (Vec2, Vec2) {
        let mut p = pos;
        let max_disp = (vel.x.abs().max(vel.y.abs())) * dt;
        // Substep whenever displacement exceeds half-radius so fast boulders & Self-Frozen
        // wizards NEVER tunnel through 1-tile walls or closed portcullis gates at 20Hz!
        let substeps = ((max_disp / (radius * 0.45).max(0.1)).ceil() as usize).clamp(1, 16);
        let sub_dt = dt / substeps as f32;

        for _ in 0..substeps {
            let (np, nv) =
                self.move_circle_against_world_single_step(p, vel, radius, sub_dt, avoid_pits);
            p = np;
            vel = nv;
        }

        (p, vel)
    }

    pub(super) fn has_line_of_sight(&self, from: Vec2, to: Vec2) -> bool {
        let diff = to - from;
        let dist = diff.length();
        if dist < 0.05 {
            return true;
        }
        let steps = ((dist / 0.2).ceil() as usize).max(1);
        for s in 1..steps {
            let pt = from + diff * (s as f32 / steps as f32);
            if self.map.tile(pt.x.floor() as i32, pt.y.floor() as i32).is_solid() {
                return false;
            }
        }
        true
    }

    /// Pit-aware line-of-sight for ground walkers (blocks on both solid tiles AND chasm Pits
    /// so walkers steer via flow-fields around chasms instead of trying to direct-seek over a Pit).
    pub(super) fn has_line_of_sight_walkable(&self, from: Vec2, to: Vec2) -> bool {
        let diff = to - from;
        let dist = diff.length();
        if dist < 0.05 {
            return true;
        }
        let steps = ((dist / 0.2).ceil() as usize).max(1);
        for s in 1..steps {
            let pt = from + diff * (s as f32 / steps as f32);
            let tile = self.map.tile(pt.x.floor() as i32, pt.y.floor() as i32);
            if tile.is_solid() || tile == TileKind::Pit {
                return false;
            }
        }
        true
    }

    pub(super) fn collides_solid_prop(&self, pos: Vec2, radius: f32) -> bool {
        self.props.iter().any(|prop| {
            prop.active
                && is_solid_prop(prop.kind)
                && pos.distance_squared(prop.pos) < (radius + prop.radius).powi(2)
        })
    }

    pub(super) fn collides_solid_tile(&self, pos: Vec2, radius: f32, avoid_pits: bool) -> bool {
        movement::collides_solid_tile(pos.x, pos.y, radius, avoid_pits, &self.map)
    }
}

#[inline]
pub(super) fn rotate_vec2(v: Vec2, radians: f32) -> Vec2 {
    let (s, c) = radians.sin_cos();
    Vec2::new(v.x * c - v.y * s, v.x * s + v.y * c)
}

#[inline]
pub(super) fn is_solid_prop(kind: PropKind) -> bool {
    movement::is_solid_prop(kind)
}

/// Framerate-independent exponential lerp factor equivalent to continuous rate `rate`.
#[inline]
pub(super) fn exp_lerp_factor(rate: f32, dt: f32) -> f32 {
    movement::exp_lerp_factor(rate, dt)
}

/// Minimum squared distance from point `p` to closed line segment `a..=b`.
#[inline]
pub(super) fn dist_sq_point_to_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-8 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}

/// Returns earliest parametric `t in [0, 1]` where segment `a..=b` enters circle `(center, radius)`.
#[inline]
pub(super) fn segment_circle_hit_t(a: Vec2, b: Vec2, center: Vec2, radius: f32) -> Option<f32> {
    let r_sq = radius * radius;
    if a.distance_squared(center) <= r_sq {
        return Some(0.0);
    }
    let d = b - a;
    let len_sq = d.length_squared();
    if len_sq < 1e-8 {
        return None;
    }
    let f = a - center;
    let b_coef = 2.0 * f.dot(d);
    let c_coef = f.length_squared() - r_sq;
    let disc = b_coef * b_coef - 4.0 * len_sq * c_coef;
    if disc < 0.0 {
        return None;
    }
    let sqrt_disc = disc.sqrt();
    let t1 = (-b_coef - sqrt_disc) / (2.0 * len_sq);
    if (0.0..=1.0).contains(&t1) {
        return Some(t1);
    }
    let t2 = (-b_coef + sqrt_disc) / (2.0 * len_sq);
    if (0.0..=1.0).contains(&t2) {
        return Some(t2);
    }
    None
}

pub(super) fn projectile_damage_kind(kind: ProjectileKind) -> DamageKind {
    match kind {
        ProjectileKind::Fireball | ProjectileKind::MeteorShadow => DamageKind::Fire,
        ProjectileKind::Icicle => DamageKind::Ice,
        ProjectileKind::SteamOrb => DamageKind::Steam,
        ProjectileKind::StormShard => DamageKind::Shock,
        ProjectileKind::OilPot | ProjectileKind::GlassShard => DamageKind::Physical,
        ProjectileKind::LichOrb => DamageKind::Arcane,
    }
}

pub(super) fn segment_intersection(p1: Vec2, p2: Vec2, p3: Vec2, p4: Vec2) -> Option<Vec2> {
    let r = p2 - p1;
    let s = p4 - p3;
    let denom = r.x * s.y - r.y * s.x;
    if denom.abs() < 1e-4 {
        return None;
    }
    let qp = p3 - p1;
    let t = (qp.x * s.y - qp.y * s.x) / denom;
    let u = (qp.x * r.y - qp.y * r.x) / denom;
    if (0.06..=0.94).contains(&t) && (0.06..=0.94).contains(&u) {
        Some(p1 + r * t)
    } else {
        None
    }
}
