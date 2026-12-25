use wizzed_proto::{
    Element, EnemyKind, PlayerId, ProjectileKind, PropKind, SimEvent, TileKind, TileOverlayKind,
};
use glam::Vec2;

use super::combat::{AoeBurstSpec, DamageSpec};
use super::physics::{exp_lerp_factor, projectile_damage_kind, segment_circle_hit_t};
use super::tables::{BRAZIER_BOOST_RANGE, METEOR_BLAST_RADIUS};
use super::{DamageKind, Projectile, World, PLAYER_RADIUS};

impl World {
    // -------------------------------------------------------------------------
    // Projectiles & Delayed Meteor Slam
    // -------------------------------------------------------------------------
    pub(super) fn step_projectiles(&mut self, dt: f32) {
        let count = self.projectiles.len();
        let mut to_remove = vec![false; count];
        let mut impacts: Vec<(usize, Vec2)> = Vec::new();

        for i in 0..count {
            self.projectiles[i].ttl -= dt;
            let kind = self.projectiles[i].kind;
            let owner = self.projectiles[i].owner;
            let from_enemy = self.projectiles[i].from_enemy;

            // Delayed Meteor impact
            if kind == ProjectileKind::MeteorShadow {
                if self.projectiles[i].ttl <= 0.0 {
                    to_remove[i] = true;
                    impacts.push((i, self.projectiles[i].pos));
                }
                continue;
            }

            // Homing StormShard steering
            if kind == ProjectileKind::StormShard {
                let ppos = self.projectiles[i].pos;
                if let Some(target) = self
                    .enemies
                    .iter()
                    .filter(|e| e.hp > 0.0 && e.kind != EnemyKind::FriendlySkull)
                    .min_by(|a, b| {
                        a.pos
                            .distance_squared(ppos)
                            .partial_cmp(&b.pos.distance_squared(ppos))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                {
                    let desired = (target.pos - ppos).normalize_or_zero() * 11.5;
                    self.projectiles[i].vel = self.projectiles[i]
                        .vel
                        .lerp(desired, exp_lerp_factor(8.0, dt));
                }
            }

            let prev_pos = self.projectiles[i].pos;
            let step_pos = prev_pos + self.projectiles[i].vel * dt;
            let seg_len = prev_pos.distance(step_pos);

            // Swept tile march (<= 0.22 tiles/step) so fast projectiles never tunnel 1-tile walls
            // and Icicles paint continuous frictionless Ice trails at 20Hz or on lag spikes!
            let march_steps = ((seg_len / 0.22).ceil() as usize).clamp(1, 16);
            let mut tile_hit: Option<(f32, Vec2)> = None;
            let icicle_spread = if kind == ProjectileKind::Icicle && self.projectiles[i].power >= 2 {
                1i32
            } else {
                0i32
            };
            for s in 1..=march_steps {
                let frac = s as f32 / march_steps as f32;
                let pt = prev_pos.lerp(step_pos, frac);
                let tx = pt.x.floor() as i32;
                let ty = pt.y.floor() as i32;
                let tile = self.map.tile(tx, ty);
                if tile.is_solid() {
                    tile_hit = Some((frac, pt));
                    break;
                }
                if kind == ProjectileKind::Icicle {
                    for dy in -icicle_spread..=icicle_spread {
                        let ny = ty + dy;
                        let nt = self.map.tile(tx, ny);
                        if !nt.is_solid() && nt != TileKind::Pit {
                            self.paint_tile_overlay(
                                tx as u16,
                                ny as u16,
                                TileOverlayKind::Ice,
                                14.0,
                                owner,
                            );
                        }
                    }
                } else if kind == ProjectileKind::Fireball && self.projectiles[i].power >= 3 {
                    // FFF Hellfire Wave leaves a roaring fire trail along flight (safe from caster feet!)
                    let caster_pos = owner.and_then(|oid| {
                        self.players.iter().find(|p| p.id == oid).map(|p| p.pos)
                    });
                    let safe_from_caster = caster_pos
                        .map(|cp| Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5).distance(cp) >= 1.45)
                        .unwrap_or(true);
                    if safe_from_caster && !tile.is_solid() && tile != TileKind::Pit {
                        self.paint_tile_overlay(
                            tx as u16,
                            ty as u16,
                            TileOverlayKind::Fire,
                            4.5,
                            owner,
                        );
                    }
                }
            }

            let sweep_end = tile_hit.map(|(_, p)| p).unwrap_or(step_pos);
            let rad = self.projectiles[i].radius;

            // Brazier/Campfire Blaze Boost: Fireball passing within 1.2 tiles of a lit fire gains +50% damage!
            if kind == ProjectileKind::Fireball && !self.projectiles[i].brazier_boosted {
                let boosted_pos = self.props.iter().find_map(|pr| {
                    if super::prop_is_lit_fire(pr.kind, pr.active, pr.heat)
                        && segment_circle_hit_t(prev_pos, sweep_end, pr.pos, BRAZIER_BOOST_RANGE).is_some()
                    {
                        Some(pr.pos)
                    } else {
                        None
                    }
                });
                if let Some(bpos) = boosted_pos {
                    self.projectiles[i].brazier_boosted = true;
                    self.projectiles[i].damage *= 1.5;
                    self.spawn_floating_text(bpos, "BLAZE BOOST!", [255, 175, 60], 1.05);
                }
            }

            // Find earliest swept entity collision along (prev_pos .. sweep_end)
            #[derive(Clone, Copy)]
            enum SweepHit {
                Prop(usize),
                Enemy(usize),
                Player(PlayerId),
            }
            let mut best_hit: Option<(f32, SweepHit)> = None;

            for (pidx, prop) in self.props.iter().enumerate() {
                if !prop.active {
                    continue;
                }
                if matches!(
                    prop.kind,
                    PropKind::Brazier
                        | PropKind::LanternPost
                        | PropKind::ConduitGrate
                        | PropKind::RelicPickup
                        | PropKind::CursedAltarProp
                ) {
                    continue;
                }
                // Let Fireballs fly over lit Campfires for Blaze Boost; only collide to relight doused ones or douse with Ice!
                if prop.kind == PropKind::Campfire {
                    let should_hit = (kind == ProjectileKind::Icicle && prop.heat > 0.1)
                        || (kind == ProjectileKind::Fireball && prop.heat <= 0.1);
                    if !should_hit {
                        continue;
                    }
                }
                if let Some(t) = segment_circle_hit_t(prev_pos, sweep_end, prop.pos, prop.radius + rad)
                {
                    if best_hit.map(|(bt, _)| t < bt).unwrap_or(true) {
                        best_hit = Some((t, SweepHit::Prop(pidx)));
                    }
                }
            }

            if !from_enemy {
                for (eidx, e) in self.enemies.iter().enumerate() {
                    if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                        continue;
                    }
                    if let Some(t) = segment_circle_hit_t(prev_pos, sweep_end, e.pos, e.radius + rad)
                    {
                        if best_hit.map(|(bt, _)| t < bt).unwrap_or(true) {
                            best_hit = Some((t, SweepHit::Enemy(eidx)));
                        }
                    }
                }
            }

            for p in &self.players {
                if !p.alive {
                    continue;
                }
                if !from_enemy && (!self.friendly_fire || Some(p.id) == owner) {
                    continue;
                }
                if let Some(t) =
                    segment_circle_hit_t(prev_pos, sweep_end, p.pos, PLAYER_RADIUS + rad)
                {
                    if best_hit.map(|(bt, _)| t < bt).unwrap_or(true) {
                        best_hit = Some((t, SweepHit::Player(p.id)));
                    }
                }
            }

            if let Some((t, hit)) = best_hit {
                let hit_pos = prev_pos.lerp(sweep_end, t);
                self.projectiles[i].pos = hit_pos;
                to_remove[i] = true;
                match hit {
                    SweepHit::Prop(pidx) => {
                        self.handle_projectile_prop_hit(i, pidx);
                    }
                    SweepHit::Enemy(eidx) => {
                        self.handle_projectile_enemy_hit(i, eidx);
                    }
                    SweepHit::Player(target_pid) => {
                        let dmg = self.projectiles[i].damage * if from_enemy { 1.0 } else { 0.55 };
                        let dkind = projectile_damage_kind(kind);
                        self.damage_player(
                            target_pid,
                            dmg,
                            dkind,
                            if from_enemy { None } else { owner },
                            false,
                        );
                    }
                }
                impacts.push((i, hit_pos));
                continue;
            }

            if let Some((_, wall_pos)) = tile_hit {
                self.projectiles[i].pos = wall_pos;
                to_remove[i] = true;
                impacts.push((i, wall_pos));
                continue;
            }

            self.projectiles[i].pos = step_pos;
            if kind == ProjectileKind::Fireball {
                let ftx = step_pos.x.floor() as i32;
                let fty = step_pos.y.floor() as i32;
                if matches!(
                    self.map.overlay(ftx, fty),
                    TileOverlayKind::Vines | TileOverlayKind::Web
                ) {
                    self.paint_tile_overlay(ftx as u16, fty as u16, TileOverlayKind::Fire, 4.5, owner);
                }
            }
            if self.projectiles[i].ttl <= 0.0 {
                to_remove[i] = true;
                if matches!(kind, ProjectileKind::SteamOrb | ProjectileKind::OilPot) {
                    impacts.push((i, step_pos));
                }
                continue;
            }
        }

        // Process splash/detonation impacts
        for (i, pos) in impacts {
            let proj = self.projectiles[i].clone();
            match proj.kind {
                ProjectileKind::Fireball => {
                    let is_cluster_sub = proj.power == 1 && proj.brazier_boosted;
                    let (r, kb, fire_r, fire_ttl) = if proj.power >= 3 {
                        (2.4, 6.0, 1.25, 2.6)
                    } else if proj.power == 2 {
                        (1.55, 4.0, 0.85, 2.2)
                    } else if is_cluster_sub {
                        (0.85, 2.0, 0.0, 0.0)
                    } else {
                        (1.20, 2.8, 0.55, 2.0)
                    };
                    self.apply_aoe_burst(AoeBurstSpec {
                        center: pos,
                        radius: r,
                        damage: proj.damage * 0.65,
                        kind: DamageKind::Fire,
                        owner: proj.owner,
                        knockback: kb,
                        ignores_armor: false,
                        breaks_boss_ward: false,
                    });
                    if fire_r > 0.0 {
                        if let Some(owner_pos) = proj.owner.and_then(|oid| {
                            self.players.iter().find(|p| p.id == oid).map(|p| p.pos)
                        }) {
                            self.paint_overlay_circle_outside(
                                pos,
                                fire_r,
                                owner_pos,
                                1.05,
                                TileOverlayKind::Fire,
                                fire_ttl,
                                proj.owner,
                            );
                        } else {
                            self.paint_overlay_circle(
                                pos,
                                fire_r,
                                TileOverlayKind::Fire,
                                fire_ttl,
                                proj.owner,
                            );
                        }
                    }
                    if proj.power >= 3 {
                        self.break_cracked_walls_in_radius(pos, r);
                        self.shake_intensity = self.shake_intensity.max(0.5);
                    }
                    // FF = Cluster Ember Mortar: bursts into 4 compact fiery sub-embers (no extra floor fire spam!)
                    if proj.power == 2 {
                        for k in 0..4 {
                            let ang = (k as f32 + 0.5) * std::f32::consts::FRAC_PI_2;
                            let sdir = Vec2::new(ang.cos(), ang.sin());
                            let sid = self.alloc_entity_id();
                            self.projectiles.push(Projectile {
                                id: sid,
                                kind: ProjectileKind::Fireball,
                                pos: pos + sdir * 0.45,
                                vel: sdir * 6.5,
                                radius: 0.24,
                                ttl: 0.32,
                                damage: 22.0,
                                power: 1,
                                owner: proj.owner,
                                from_enemy: false,
                                brazier_boosted: true,
                            });
                        }
                    }
                    self.pending_events.push(SimEvent::Explosion {
                        x: pos.x,
                        y: pos.y,
                        radius: r,
                        element: Element::Fire,
                    });
                }
                ProjectileKind::SteamOrb => {
                    let r = 2.4 + proj.power as f32 * 0.35;
                    self.apply_aoe_burst(AoeBurstSpec {
                        center: pos,
                        radius: r,
                        damage: proj.damage,
                        kind: DamageKind::Steam,
                        owner: proj.owner,
                        knockback: 5.5,
                        ignores_armor: false,
                        breaks_boss_ward: false,
                    });
                    self.paint_overlay_circle(pos, r, TileOverlayKind::Steam, 7.5, proj.owner);
                    // Push light movable props back with pressurized steam jet!
                    for prop in &mut self.props {
                        if prop.active
                            && matches!(prop.kind, PropKind::OilCask | PropKind::GlassPrism | PropKind::BonePile)
                        {
                            let diff = prop.pos - pos;
                            let d = diff.length();
                            if d > 0.05 && d <= r + prop.radius {
                                prop.vel += (diff / d) * 6.5;
                            }
                        }
                    }
                }
                ProjectileKind::OilPot => {
                    self.paint_overlay_circle(pos, 1.8, TileOverlayKind::Oil, 22.0, None);
                }
                ProjectileKind::MeteorShadow => {
                    let r = METEOR_BLAST_RADIUS;
                    self.apply_aoe_burst(AoeBurstSpec {
                        center: pos,
                        radius: r,
                        damage: proj.damage,
                        kind: DamageKind::Fire,
                        owner: proj.owner,
                        knockback: 10.5,
                        ignores_armor: true,
                        breaks_boss_ward: true,
                    });
                    self.paint_overlay_circle(pos, r * 0.85, TileOverlayKind::Fire, 6.5, proj.owner);
                    self.break_cracked_walls_in_radius(pos, r);
                    self.pending_events.push(SimEvent::Explosion {
                        x: pos.x,
                        y: pos.y,
                        radius: r,
                        element: Element::Fire,
                    });
                    self.spawn_floating_text(pos, "METEOR SLAM!", [255, 130, 50], 1.35);
                    self.hitstop_secs = self.hitstop_secs.max(0.075);
                    self.shake_intensity = self.shake_intensity.max(0.95);
                }
                _ => {}
            }
        }

        // Remove consumed projectiles while preserving any shrapnel spawned mid-loop
        let mut idx = 0;
        self.projectiles.retain(|_| {
            let keep = to_remove.get(idx).copied().map(|rm| !rm).unwrap_or(true);
            idx += 1;
            keep
        });
    }

    pub(super) fn handle_projectile_prop_hit(&mut self, proj_idx: usize, prop_idx: usize) {
        let proj = self.projectiles[proj_idx].clone();
        let kind = self.props[prop_idx].kind;
        match kind {
            PropKind::ShieldDome => {
                if proj.kind == ProjectileKind::Fireball {
                    self.props[prop_idx].heat += 0.55 * proj.power as f32;
                    if self.props[prop_idx].heat >= 1.0 {
                        self.convert_dome_to_molten_bell(prop_idx, proj.owner);
                    }
                }
            }
            PropKind::MagmaMine => {
                if matches!(proj.kind, ProjectileKind::Fireball | ProjectileKind::StormShard) {
                    self.detonate_magma_mine(prop_idx, proj.owner);
                }
            }
            PropKind::GlassPrism => {
                if proj.kind == ProjectileKind::Fireball {
                    self.props[prop_idx].heat = (self.props[prop_idx].heat + 0.85).min(2.0);
                } else if proj.kind == ProjectileKind::Icicle && self.props[prop_idx].heat >= 0.45 {
                    self.shatter_prism(prop_idx, true, proj.owner);
                }
            }
            PropKind::OilCask => {
                if proj.kind == ProjectileKind::Fireball {
                    self.detonate_oil_cask(prop_idx, proj.owner);
                } else {
                    self.props[prop_idx].vel += proj.vel.normalize_or_zero() * 3.0;
                }
            }
            PropKind::BonePile => {
                if proj.kind == ProjectileKind::Fireball {
                    self.cremate_bone_pile(prop_idx, proj.owner);
                }
            }
            PropKind::IceWall => {
                if proj.kind == ProjectileKind::StormShard {
                    self.shatter_ice_wall(prop_idx, proj.owner);
                } else {
                    self.props[prop_idx].hp -= proj.damage * 0.6;
                    if self.props[prop_idx].hp <= 0.0 {
                        self.props[prop_idx].active = false;
                    }
                }
            }
            PropKind::Campfire => {
                if proj.kind == ProjectileKind::Icicle {
                    self.douse_campfire(prop_idx);
                } else if proj.kind == ProjectileKind::Fireball {
                    self.relight_campfire(prop_idx);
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
        if proj.kind == ProjectileKind::Fireball
            && prop_idx < self.props.len()
            && self.props[prop_idx].vine_bound
        {
            self.burn_vine_prop(prop_idx, proj.owner);
        }
    }

    pub(super) fn handle_projectile_enemy_hit(&mut self, proj_idx: usize, eidx: usize) {
        let proj = self.projectiles[proj_idx].clone();
        let dkind = projectile_damage_kind(proj.kind);
        match proj.kind {
            ProjectileKind::Fireball => self.enemies[eidx].status_burn = 3.5,
            ProjectileKind::Icicle => {
                if self.enemies[eidx].kind != EnemyKind::FrostWraith {
                    self.enemies[eidx].status_frozen = 2.0;
                }
            }
            ProjectileKind::SteamOrb => self.enemies[eidx].status_wet = 6.0,
            _ => {}
        }
        self.damage_enemy(
            eidx,
            DamageSpec {
                amount: proj.damage,
                kind: dkind,
                source_pos: proj.pos - proj.vel.normalize_or_zero(),
                attacker: proj.owner,
                ignores_armor: false,
                breaks_boss_ward: false,
                heavy: proj.power >= 3,
                is_dot: false,
            },
        );
    }

}
