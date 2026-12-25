use gaem_proto::{
    BeamSegment, ChannelKind, Element, EnemyKind, PlayerId, ProjectileKind, PropKind, RelicKind,
    SimEvent, TileKind, TileOverlayKind,
};
use glam::Vec2;

use crate::dungeon::PuzzleTriggerKind;

use super::combat::{AoeBurstSpec, DamageSpec};
use super::physics::{dist_sq_point_to_segment, exp_lerp_factor};
use super::tables::{
    MAGMA_MINE_BLAST_DAMAGE, MAGMA_MINE_BLAST_RADIUS, MAGMA_MINE_TRIGGER_RANGE,
    MOLTEN_BELL_BLAST_DAMAGE, MOLTEN_BELL_PULSE_DAMAGE, OIL_CASK_BLAST_DAMAGE,
    OIL_CASK_BLAST_RADIUS, OIL_CASK_FUSE_SECS, OIL_CASK_OIL_ZONE_RADIUS,
    TESLA_TURRET_BASE_DAMAGE, TESLA_TURRET_PULSE_SECS, TESLA_TURRET_RANGE,
};
use super::{DamageKind, Projectile, World, PRISM_RESPAWN_SECS};

impl World {
    // -------------------------------------------------------------------------
    // Props, Ice Friction Physics, Molten Bells, Prism Pedestals & Pressure Plates
    // -------------------------------------------------------------------------
    pub(super) fn step_props(&mut self, dt: f32) {
        let prop_count = self.props.len();
        let mut molten_detonations = Vec::new();
        let mut cask_detonations: Vec<(usize, Option<PlayerId>)> = Vec::new();
        let mut mine_detonations: Vec<(usize, Option<PlayerId>)> = Vec::new();
        let mut prism_shatters: Vec<(usize, bool, Option<PlayerId>)> = Vec::new();
        let mut bones_to_cremate: Vec<(usize, Option<PlayerId>)> = Vec::new();
        let mut vines_to_burn: Vec<(usize, Option<PlayerId>)> = Vec::new();

        for i in 0..prop_count {
            if !self.props[i].active {
                continue;
            }

            // Cooldowns & TTL
            for (_, cd) in &mut self.props[i].crush_hit_cds {
                *cd -= dt;
            }
            self.props[i].crush_hit_cds.retain(|(_, cd)| *cd > 0.0);

            let kind = self.props[i].kind;
            if let Some(ttl) = &mut self.props[i].ttl {
                *ttl -= dt;
                if *ttl <= 0.0 {
                    if kind == PropKind::MoltenBell {
                        molten_detonations.push(i);
                    } else {
                        self.props[i].active = false;
                    }
                    continue;
                }
            }

            // Special prop pulses (MoltenBell, HeatedMonolith, ChargedDome, Prism cooling)
            match kind {
                PropKind::GlassPrism => {
                    self.props[i].heat = (self.props[i].heat - 0.18 * dt).max(0.0);
                    let ppos = self.props[i].pos;
                    let ov = self.map.overlay(ppos.x.floor() as i32, ppos.y.floor() as i32);
                    if ov == TileOverlayKind::Fire {
                        self.props[i].heat = (self.props[i].heat + 0.9 * dt).min(2.0);
                    } else if ov == TileOverlayKind::Ice && self.props[i].heat >= 0.45 {
                        prism_shatters.push((i, true, self.props[i].last_shover));
                        continue;
                    }
                }
                PropKind::MoltenBell => {
                    self.props[i].heat += dt;
                    self.props[i].pulse_timer -= dt;
                    let owner = self.props[i].owner;
                    let resonance = owner
                        .and_then(|oid| self.players.iter().find(|p| p.id == oid))
                        .map(|p| p.has_relic(RelicKind::MoltenResonance))
                        .unwrap_or(false);
                    if resonance {
                        let bpos = self.props[i].pos;
                        for e in &mut self.enemies {
                            if e.hp > 0.0 && e.kind != EnemyKind::FriendlySkull {
                                let d = bpos - e.pos;
                                if d.length() < 5.5 && d.length() > 0.3 {
                                    e.vel += d.normalize() * 9.0 * dt;
                                }
                            }
                        }
                    }
                    if self.props[i].pulse_timer <= 0.0 {
                        self.props[i].pulse_timer = 0.5;
                        let bpos = self.props[i].pos;
                        self.apply_aoe_burst(AoeBurstSpec {
                            center: bpos,
                            radius: 2.8,
                            damage: MOLTEN_BELL_PULSE_DAMAGE,
                            kind: DamageKind::Fire,
                            owner,
                            knockback: 1.5,
                            ignores_armor: false,
                            breaks_boss_ward: false,
                        });
                    }
                }
                PropKind::MagmaMine => {
                    // Magma Landmine: detonates violently when any enemy steps within 1.2 tiles!
                    let pos = self.props[i].pos;
                    let owner = self.props[i].owner;
                    let triggered = self.enemies.iter().any(|e| {
                        e.hp > 0.0
                            && e.kind != EnemyKind::FriendlySkull
                            && e.pos.distance(pos) <= MAGMA_MINE_TRIGGER_RANGE + e.radius * 0.5
                    });
                    if triggered {
                        mine_detonations.push((i, owner));
                        continue;
                    }
                }
                PropKind::TeslaTurret => {
                    // Tesla Storm Turret: automatically zaps nearest enemy within 5.5 tiles every 0.55s
                    // with a visible crackling lightning arc (and chains to Wet/Steam foes)!
                    self.props[i].angle = (self.props[i].angle + dt * 2.4) % std::f32::consts::TAU;
                    self.props[i].pulse_timer -= dt;
                    if self.props[i].pulse_timer <= 0.0 {
                        self.props[i].pulse_timer = TESLA_TURRET_PULSE_SECS;
                        let pos = self.props[i].pos;
                        let owner = self.props[i].owner;
                        let charge = self.props[i].charge;
                        let target = self
                            .enemies
                            .iter()
                            .enumerate()
                            .filter(|(_, e)| {
                                e.hp > 0.0
                                    && e.kind != EnemyKind::FriendlySkull
                                    && e.pos.distance(pos) <= TESLA_TURRET_RANGE
                            })
                            .min_by(|(_, a), (_, b)| {
                                a.pos
                                    .distance_squared(pos)
                                    .partial_cmp(&b.pos.distance_squared(pos))
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .map(|(eidx, e)| (eidx, e.pos));
                        if let Some((eidx, tpos)) = target {
                            self.transient_beams.push((
                                BeamSegment {
                                    x1: pos.x,
                                    y1: pos.y,
                                    x2: tpos.x,
                                    y2: tpos.y,
                                    kind: ChannelKind::ShockBeam,
                                    width: 0.32,
                                    owner,
                                },
                                0.16,
                            ));
                            let dmg = TESLA_TURRET_BASE_DAMAGE + charge * 5.0;
                            self.damage_enemy(
                                eidx,
                                DamageSpec::new(dmg, DamageKind::Shock, pos, owner),
                            );
                            if self.enemies[eidx].status_wet > 0.0 {
                                let extra = owner
                                    .and_then(|oid| self.players.iter().find(|p| p.id == oid))
                                    .map(|p| if p.has_relic(RelicKind::StaticChain) { 2 } else { 0 })
                                    .unwrap_or(0);
                                if extra > 0 {
                                    self.spawn_floating_text(tpos, "CHAIN!", [120, 225, 255], 0.95);
                                }
                                self.chain_shock_from(eidx, dmg * 0.65, 2 + extra, 4.5, owner, false);
                            }
                        }
                    }
                }
                PropKind::OilCask => {
                    if let Some(fuse) = &mut self.props[i].fuse_timer {
                        *fuse -= dt;
                        if *fuse <= 0.0 {
                            self.props[i].fuse_timer = None;
                            cask_detonations.push((i, self.props[i].last_shover));
                            continue;
                        }
                    } else {
                        let pos = self.props[i].pos;
                        if self.map.overlay(pos.x.floor() as i32, pos.y.floor() as i32) == TileOverlayKind::Fire {
                            self.props[i].fuse_timer = Some(OIL_CASK_FUSE_SECS);
                        }
                    }
                }
                PropKind::BonePile => {
                    let pos = self.props[i].pos;
                    if self.map.overlay(pos.x.floor() as i32, pos.y.floor() as i32) == TileOverlayKind::Fire {
                        bones_to_cremate.push((i, None));
                        continue;
                    }
                }
                _ => {}
            }

            // Burn vine-bound props if standing on Fire overlay!
            if self.props[i].vine_bound {
                let pos = self.props[i].pos;
                if self.map.overlay(pos.x.floor() as i32, pos.y.floor() as i32) == TileOverlayKind::Fire {
                    vines_to_burn.push((i, self.props[i].last_shover));
                } else {
                    self.props[i].vel = Vec2::ZERO;
                }
            }

            // Movable prop physics (StoneBoulder, OilCask, GlassPrism, BonePile) — locked while vine_bound!
            if !self.props[i].vine_bound
                && matches!(
                    kind,
                    PropKind::StoneBoulder | PropKind::OilCask | PropKind::GlassPrism | PropKind::BonePile
                )
            {
                let pos = self.props[i].pos;
                let vel_now = self.props[i].vel;
                let lead_pos = pos + vel_now.normalize_or_zero() * (self.props[i].radius + 0.15);
                let tx = pos.x.floor() as i32;
                let ty = pos.y.floor() as i32;
                let tile = self.map.tile(tx, ty);
                let on_ice = self.map.overlay(tx, ty) == TileOverlayKind::Ice
                    || self.map.overlay(lead_pos.x.floor() as i32, lead_pos.y.floor() as i32)
                        == TileOverlayKind::Ice;

                // Controlled-glide Ice vs heavy stone friction with Strang-split damping (20Hz == 60Hz)!
                let damping = if kind == PropKind::StoneBoulder && tile == TileKind::PressurePlate {
                    // Subtle plate detent so sliding boulders seat cleanly on pressure plates
                    7.5
                } else if on_ice {
                    match kind {
                        PropKind::StoneBoulder => 0.62,
                        _ => 0.68,
                    }
                } else {
                    match kind {
                        PropKind::StoneBoulder => 3.4,
                        _ => 4.2,
                    }
                };
                let half_decay = (-0.5 * damping * dt).exp();
                self.props[i].vel *= half_decay;

                let vel = self.props[i].vel;
                if vel.length_squared() > 0.0001 {
                    let speed = vel.length();
                    let radius = self.props[i].radius;
                    let dir = vel / speed;
                    let next_pos = pos + vel * dt;

                    // Check CrackedWall shatter by fast StoneBoulder at LEADING EDGE (works at both 20Hz & 60Hz!)
                    if kind == PropKind::StoneBoulder && speed > 3.2 {
                        let edge_steps = ((speed * dt / 0.25).ceil() as usize).clamp(1, 12);
                        for s in 0..=edge_steps {
                            let frac = s as f32 / edge_steps as f32;
                            let lead = pos.lerp(next_pos, frac) + dir * (radius + 0.08);
                            let lx = lead.x.floor() as i32;
                            let ly = lead.y.floor() as i32;
                            if self.map.tile(lx, ly) == TileKind::CrackedWall {
                                self.break_cracked_wall_tile(lx as u16, ly as u16);
                            }
                        }
                    }

                    let avoid_pits = matches!(kind, PropKind::StoneBoulder | PropKind::OilCask);
                    // Depenetrate if a boulder/cask edge ever slightly touches a pit lip or wall corner
                    // so pushing along a pit ledge ALWAYS glides smoothly instead of wedging!
                    let mut start_pos = pos;
                    if self.collides_solid_tile(start_pos, radius, avoid_pits) {
                        'dep: for step in 1..=6 {
                            let d = step as f32 * 0.06;
                            for (dx, dy) in [
                                (0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0),
                                (-0.707, -0.707), (0.707, -0.707), (-0.707, 0.707), (0.707, 0.707),
                            ] {
                                let cand = start_pos + Vec2::new(dx * d, dy * d);
                                if !self.collides_solid_tile(cand, radius, avoid_pits) {
                                    start_pos = cand;
                                    break 'dep;
                                }
                            }
                        }
                    }

                    let (moved, mut new_vel) =
                        self.move_circle_against_world(start_pos, vel, radius, dt, avoid_pits);
                    new_vel *= half_decay;
                    if new_vel.length_squared() < 0.01 {
                        new_vel = Vec2::ZERO;
                    }
                    self.props[i].pos = moved;
                    self.props[i].vel = new_vel;

                    // Boulder interactions while moving fast (swept segment checks for 20Hz parity!)
                    if kind == PropKind::StoneBoulder && speed > 2.2 {
                        let bpos = self.props[i].pos;
                        let shover = self.props[i].last_shover;

                        // Deflect off ShieldMonolith / smash GlassPrism / detonate OilCask
                        for j in 0..prop_count {
                            if j == i || !self.props[j].active {
                                continue;
                            }
                            let min_d = radius + self.props[j].radius;
                            if dist_sq_point_to_segment(self.props[j].pos, pos, bpos) < min_d * min_d {
                                let diff = bpos - self.props[j].pos;
                                match self.props[j].kind {
                                    PropKind::ShieldMonolith | PropKind::TeslaTurret => {
                                        let n = diff.normalize_or_zero();
                                        let v = self.props[i].vel;
                                        if v.dot(n) < 0.0 {
                                            self.props[i].vel = (v - 2.0 * v.dot(n) * n) * 0.95;
                                            self.props[i].pos = self.props[j].pos + n * (min_d + 0.05);
                                        }
                                    }
                                    PropKind::MagmaMine if speed > 3.0 => {
                                        mine_detonations.push((j, shover));
                                    }
                                    PropKind::GlassPrism if speed > 4.5 => {
                                        prism_shatters.push((j, false, shover));
                                    }
                                    PropKind::OilCask if speed > 4.2 => {
                                        cask_detonations.push((j, shover));
                                    }
                                    PropKind::StoneBoulder
                                    | PropKind::MagmaMine
                                    | PropKind::GlassPrism
                                    | PropKind::OilCask
                                    | PropKind::BonePile
                                    | PropKind::ShieldDome
                                    | PropKind::MoltenBell
                                    | PropKind::IceWall
                                    | PropKind::Brazier
                                    | PropKind::Campfire
                                    | PropKind::LanternPost
                                    | PropKind::ConduitGrate
                                    | PropKind::RelicPickup
                                    | PropKind::CursedAltarProp => {}
                                }
                            }
                        }

                        // Crush enemies: velocity-squared impact damage + 0.85s stun + DreadKnight armor break!
                        let mut crushes = Vec::new();
                        for (eidx, e) in self.enemies.iter().enumerate() {
                            if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                                continue;
                            }
                            if self.props[i].crush_hit_cds.iter().any(|(id, _)| *id == e.id) {
                                continue;
                            }
                            let r_sum = radius + e.radius + 0.12;
                            if dist_sq_point_to_segment(e.pos, pos, bpos) <= r_sum * r_sum {
                                crushes.push((eidx, e.id, e.pos));
                            }
                        }
                        for (eidx, eid, epos) in crushes {
                            self.props[i].crush_hit_cds.push((eid, 0.4));
                            let dmg = (speed * speed * 4.5).clamp(30.0, 80.0);
                            self.enemies[eidx].vel += dir * (speed * 0.9);
                            self.enemies[eidx].knockback_timer =
                                self.enemies[eidx].knockback_timer.max(0.85);
                            self.enemies[eidx].melee_windup = 0.0;
                            if self.enemies[eidx].kind == EnemyKind::DreadKnight {
                                self.enemies[eidx].armor_broken_timer =
                                    self.enemies[eidx].armor_broken_timer.max(3.0);
                            }
                            if shover.is_some() {
                                self.enemies[eidx].last_attacker = shover;
                            }
                            self.damage_enemy(
                                eidx,
                                DamageSpec {
                                    amount: dmg,
                                    kind: DamageKind::Physical,
                                    source_pos: pos,
                                    attacker: shover,
                                    ignores_armor: true, // shatters DreadKnight armor!
                                    breaks_boss_ward: true, // breaks Reliquary Lich ward!
                                    heavy: true,
                                    is_dot: false,
                                },
                            );
                            self.spawn_floating_text(epos, "CRUSHED!", [255, 210, 96], 1.25);
                            self.pending_events.push(SimEvent::BoulderCrush {
                                x: epos.x,
                                y: epos.y,
                            });
                            self.hitstop_secs = self.hitstop_secs.max(0.05);
                            self.shake_intensity = self.shake_intensity.max(0.6);
                        }
                    }
                } else {
                    self.props[i].vel *= half_decay;
                    if self.props[i].vel.length_squared() < 0.01 {
                        self.props[i].vel = Vec2::ZERO;
                    }
                }

                // Check liquid-water sinking BEFORE PressurePlate activation so heavy boulders
                // can NEVER hydroplane or tunnel over an unfrozen moat onto the Frostweight plate!
                if kind == PropKind::StoneBoulder {
                    let bpos = self.props[i].pos;
                    let seg_len = bpos.distance(pos);
                    let water_steps = ((seg_len / 0.25).ceil() as usize).max(1);
                    let mut sank_in_water = false;
                    for s in 0..=water_steps {
                        let pt = pos.lerp(bpos, s as f32 / water_steps as f32);
                        let wx = pt.x.floor() as i32;
                        let wy = pt.y.floor() as i32;
                        if self.map.tile(wx, wy) == TileKind::Water
                            && self.map.overlay(wx, wy) != TileOverlayKind::Ice
                        {
                            sank_in_water = true;
                            break;
                        }
                    }

                    if sank_in_water {
                        if let Some((hx, hy)) = self.props[i].pedestal_tile {
                            let home = Vec2::new(hx as f32 + 0.5, hy as f32 + 0.5);
                            self.props[i].pos = home;
                            self.props[i].vel = Vec2::ZERO;
                            self.props[i].stuck_timer = 0.0;
                            self.spawn_floating_text(
                                home,
                                "SANK! FREEZE WATER!",
                                [120, 210, 255],
                                1.1,
                            );
                        } else {
                            self.props[i].vel = Vec2::ZERO;
                        }
                    } else {
                        let plate_hits: Vec<(u16, u16)> = self
                            .map
                            .puzzle_links
                            .iter()
                            .filter(|l| {
                                !l.unlocked
                                    && l.trigger_kind == PuzzleTriggerKind::PressurePlate
                                    && dist_sq_point_to_segment(
                                        Vec2::new(
                                            l.trigger_tile.0 as f32 + 0.5,
                                            l.trigger_tile.1 as f32 + 0.5,
                                        ),
                                        pos,
                                        bpos,
                                    ) <= 0.95 * 0.95
                            })
                            .map(|l| l.trigger_tile)
                            .collect();
                        for pt in plate_hits {
                            self.trigger_puzzle_tile(PuzzleTriggerKind::PressurePlate, pt);
                        }
                    }

                    let bpos = self.props[i].pos;

                    // Puzzle I anti-soft-lock: auto-reset home-linked boulders if dropped into a Pit
                    // or wedged motionless in a wall corner / pushed out of their room before solving!
                    if let Some((hx, hy)) = self.props[i].pedestal_tile {
                        let btx = bpos.x.floor() as i32;
                        let bty = bpos.y.floor() as i32;
                        let btile = self.map.tile(btx, bty);
                        let home = Vec2::new(hx as f32 + 0.5, hy as f32 + 0.5);
                        if btile == TileKind::Pit {
                            self.props[i].pos = home;
                            self.props[i].vel = Vec2::ZERO;
                            self.props[i].stuck_timer = 0.0;
                            self.spawn_floating_text(home, "BOULDER RESET!", [160, 235, 255], 1.05);
                        } else if btile != TileKind::PressurePlate
                            && self.props[i].vel.length_squared() < 0.04
                            && bpos.distance(home) > 1.0
                        {
                            let home_room = self.map.room_at(home.x, home.y);
                            let cur_room = self.map.room_at(bpos.x, bpos.y);
                            let puzzle_unsolved = self
                                .map
                                .puzzle_links
                                .iter()
                                .any(|l| !l.unlocked && l.trigger_kind == PuzzleTriggerKind::PressurePlate);
                            let corner_wedged = self.is_prop_corner_wedged(bpos, self.props[i].radius);
                            let escaped_room = puzzle_unsolved && home_room.is_some() && cur_room != home_room;
                            if corner_wedged || escaped_room {
                                self.props[i].stuck_timer += dt;
                                if self.props[i].stuck_timer >= 1.8 {
                                    self.props[i].pos = home;
                                    self.props[i].vel = Vec2::ZERO;
                                    self.props[i].stuck_timer = 0.0;
                                    self.spawn_floating_text(
                                        home,
                                        "BOULDER RESET!",
                                        [160, 235, 255],
                                        1.05,
                                    );
                                }
                            } else {
                                self.props[i].stuck_timer = 0.0;
                            }
                        } else {
                            self.props[i].stuck_timer = 0.0;
                        }
                    }
                }

                // Puzzle II pedestal anchoring: keep pedestal-bound GlassPrisms aligned on their
                // PrismPedestal so bumping/shoving them slightly off-axis never breaks the wall-slit
                // sightline to the BeamSensor!
                if kind == PropKind::GlassPrism {
                    if let Some((px, py)) = self.props[i].pedestal_tile {
                        let ppos = self.props[i].pos;
                        let ptile = self.map.tile(ppos.x.floor() as i32, ppos.y.floor() as i32);
                        let ped_pos = Vec2::new(px as f32 + 0.5, py as f32 + 0.5);
                        let drift = ppos.distance(ped_pos);
                        if ptile == TileKind::Pit {
                            // Shatter into pit so pedestal cleanly respawns it
                            prism_shatters.push((i, false, self.props[i].last_shover));
                        } else if drift > 0.02 && self.props[i].vel.length() < 0.4 {
                            // Gently spring/snap back onto pedestal center once blast velocity settles
                            let pull_t = exp_lerp_factor(9.0, dt);
                            let next_p = ppos.lerp(ped_pos, pull_t);
                            if next_p.distance(ped_pos) <= 0.04 {
                                self.props[i].pos = ped_pos;
                                self.props[i].vel = Vec2::ZERO;
                            } else {
                                self.props[i].pos = next_p;
                            }
                            self.props[i].stuck_timer = 0.0;
                        } else if drift > 6.0 {
                            self.props[i].stuck_timer += dt;
                            if self.props[i].stuck_timer >= 2.5 {
                                self.props[i].pos = ped_pos;
                                self.props[i].vel = Vec2::ZERO;
                                self.props[i].stuck_timer = 0.0;
                                self.spawn_floating_text(
                                    ped_pos,
                                    "PRISM RESTORED",
                                    [140, 235, 255],
                                    0.95,
                                );
                            }
                        } else {
                            self.props[i].stuck_timer = 0.0;
                        }
                    }
                }
            }
        }

        for idx in molten_detonations {
            self.detonate_molten_bell(idx);
        }
        for (idx, owner) in cask_detonations {
            self.detonate_oil_cask(idx, owner);
        }
        for (idx, owner) in mine_detonations {
            self.detonate_magma_mine(idx, owner);
        }
        for (idx, thermal, owner) in prism_shatters {
            self.shatter_prism(idx, thermal, owner);
        }
        for (idx, owner) in bones_to_cremate {
            self.cremate_bone_pile(idx, owner);
        }
        for (idx, owner) in vines_to_burn {
            self.burn_vine_prop(idx, owner);
        }

        // Remove inactive props
        self.props.retain(|p| p.active);

        // Check DualPressurePlate ("Twin Scales") and BowlingImpact ("Glacier Bowl") puzzle triggers!
        let dual_plate_hits: Vec<(u16, u16)> = self
            .map
            .puzzle_links
            .iter()
            .filter(|l| !l.unlocked && l.trigger_kind == PuzzleTriggerKind::DualPressurePlate)
            .filter_map(|l| {
                let b_tile = l.secondary_tile?;
                let is_weighted = |tile: (u16, u16)| -> bool {
                    let c = Vec2::new(tile.0 as f32 + 0.5, tile.1 as f32 + 0.5);
                    self.props.iter().any(|p| {
                        p.active
                            && matches!(
                                p.kind,
                                PropKind::StoneBoulder
                                    | PropKind::ShieldMonolith
                                    | PropKind::IceWall
                                    | PropKind::OilCask
                            )
                            && p.pos.distance(c) <= 0.85
                    }) || self
                        .players
                        .iter()
                        .any(|p| p.alive && p.pos.distance(c) <= 0.72)
                };
                if is_weighted(l.trigger_tile) && is_weighted(b_tile) {
                    Some(l.trigger_tile)
                } else {
                    None
                }
            })
            .collect();
        for pt in dual_plate_hits {
            self.trigger_puzzle_tile(PuzzleTriggerKind::DualPressurePlate, pt);
        }

        let bowling_hits: Vec<(u16, u16)> = self
            .map
            .puzzle_links
            .iter()
            .filter(|l| !l.unlocked && l.trigger_kind == PuzzleTriggerKind::BowlingImpact)
            .filter_map(|l| {
                let c = Vec2::new(l.trigger_tile.0 as f32 + 0.5, l.trigger_tile.1 as f32 + 0.5);
                let struck = self.players.iter().any(|p| {
                    p.alive && p.self_frozen > 0.0 && p.pos.distance(c) <= 0.95
                });
                if struck {
                    Some(l.trigger_tile)
                } else {
                    None
                }
            })
            .collect();
        for pt in bowling_hits {
            self.trigger_puzzle_tile(PuzzleTriggerKind::BowlingImpact, pt);
        }

        // Respawn shattered GlassPrisms on their PrismPedestals after 2.5s!
        let mut respawns = Vec::new();
        for ped in &mut self.map.prism_pedestals {
            let has_prism = self
                .props
                .iter()
                .any(|p| p.kind == PropKind::GlassPrism && p.pedestal_tile == Some(ped.tile));
            if has_prism {
                ped.respawn_timer = 0.0;
            } else {
                ped.respawn_timer += dt;
                if ped.respawn_timer >= PRISM_RESPAWN_SECS {
                    ped.respawn_timer = 0.0;
                    respawns.push(ped.tile);
                }
            }
        }
        for tile in respawns {
            let id = self.alloc_entity_id();
            let pos = Vec2::new(tile.0 as f32 + 0.5, tile.1 as f32 + 0.5);
            self.props.push(Self::make_prop(
                id,
                PropKind::GlassPrism,
                pos,
                None,
                None,
                Some(tile),
            ));
            self.spawn_floating_text(pos, "PRISM RESTORED", [140, 235, 255], 0.95);
        }

        // Respawn puzzle OilCasks on their pedestals after 2.5s while BlastSeal puzzles remain unsolved!
        let has_unsolved_blast = self
            .map
            .puzzle_links
            .iter()
            .any(|l| !l.unlocked && l.trigger_kind == PuzzleTriggerKind::BlastSeal);
        if has_unsolved_blast {
            let mut cask_respawns = Vec::new();
            for ped in &mut self.map.cask_pedestals {
                let has_cask = self
                    .props
                    .iter()
                    .any(|p| p.kind == PropKind::OilCask && p.pedestal_tile == Some(ped.tile));
                if has_cask {
                    ped.respawn_timer = 0.0;
                } else {
                    ped.respawn_timer += dt;
                    if ped.respawn_timer >= PRISM_RESPAWN_SECS {
                        ped.respawn_timer = 0.0;
                        cask_respawns.push(ped.tile);
                    }
                }
            }
            for tile in cask_respawns {
                let id = self.alloc_entity_id();
                let pos = Vec2::new(tile.0 as f32 + 0.5, tile.1 as f32 + 0.5);
                self.props.push(Self::make_prop(
                    id,
                    PropKind::OilCask,
                    pos,
                    None,
                    None,
                    Some(tile),
                ));
                self.spawn_floating_text(pos, "CASK RESTORED", [255, 196, 112], 0.95);
            }
        }
    }

    /// Burns vines off a vine-tethered prop, freeing it for Shield shoving & igniting nearby ground vines!
    pub(super) fn burn_vine_prop(&mut self, prop_idx: usize, owner: Option<PlayerId>) {
        if prop_idx >= self.props.len() || !self.props[prop_idx].active || !self.props[prop_idx].vine_bound {
            return;
        }
        let pos = self.props[prop_idx].pos;
        let is_cask = self.props[prop_idx].kind == PropKind::OilCask;
        self.props[prop_idx].vine_bound = false;
        self.props[prop_idx].anchor_pos = None;
        self.spawn_floating_text(pos, "VINES BURNED!", [255, 170, 64], 1.1);
        self.pending_events.push(SimEvent::Explosion {
            x: pos.x,
            y: pos.y,
            radius: 1.1,
            element: Element::Fire,
        });
        // Ignite any adjacent Vines overlay tiles so burning a vine-bound boulder can light a Briar Fuse!
        let min_x = (pos.x - 1.6).floor().max(1.0) as u16;
        let max_x = (pos.x + 1.6).ceil().min((self.map.width - 2) as f32) as u16;
        let min_y = (pos.y - 1.6).floor().max(1.0) as u16;
        let max_y = (pos.y + 1.6).ceil().min((self.map.height - 2) as f32) as u16;
        for ty in min_y..=max_y {
            for tx in min_x..=max_x {
                if self.map.overlay(tx as i32, ty as i32) == TileOverlayKind::Vines {
                    self.map.set_overlay(tx, ty, TileOverlayKind::Fire, 4.5);
                }
            }
        }
        if is_cask {
            self.ignite_oil_cask(prop_idx, owner, true);
        }
    }

    /// Burns any vine-bound props within `radius` of `center`.
    pub(super) fn burn_vines_near(&mut self, center: Vec2, radius: f32, owner: Option<PlayerId>) {
        let hits: Vec<usize> = self
            .props
            .iter()
            .enumerate()
            .filter(|(_, p)| p.active && p.vine_bound && p.pos.distance(center) <= radius)
            .map(|(i, _)| i)
            .collect();
        for idx in hits {
            self.burn_vine_prop(idx, owner);
        }
    }

    /// Douses a lit `PropKind::Campfire` with Ice into smoking embers + a Steam puff!
    pub(super) fn douse_campfire(&mut self, prop_idx: usize) {
        if prop_idx >= self.props.len()
            || !self.props[prop_idx].active
            || self.props[prop_idx].kind != PropKind::Campfire
            || self.props[prop_idx].heat <= 0.1
        {
            return;
        }
        self.props[prop_idx].heat = 0.0;
        let pos = self.props[prop_idx].pos;
        self.paint_overlay_circle(pos, 1.4, TileOverlayKind::Steam, 4.5, None);
        self.spawn_floating_text(pos, "DOUSED!", [150, 225, 255], 0.95);
    }

    /// Relights a doused `PropKind::Campfire` with Fire!
    pub(super) fn relight_campfire(&mut self, prop_idx: usize) {
        if prop_idx >= self.props.len()
            || !self.props[prop_idx].active
            || self.props[prop_idx].kind != PropKind::Campfire
            || self.props[prop_idx].heat > 0.1
        {
            return;
        }
        self.props[prop_idx].heat = 1.0;
        let pos = self.props[prop_idx].pos;
        self.spawn_floating_text(pos, "RELIT!", [255, 180, 68], 0.95);
    }

    pub(super) fn convert_dome_to_molten_bell(&mut self, prop_idx: usize, heater: Option<PlayerId>) {
        if !self.props[prop_idx].active || self.props[prop_idx].kind != PropKind::ShieldDome {
            return;
        }
        let pos = self.props[prop_idx].pos;
        self.props[prop_idx].kind = PropKind::MoltenBell;
        self.props[prop_idx].heat = 0.0;
        self.props[prop_idx].ttl = Some(2.2);
        self.props[prop_idx].pulse_timer = 0.45;
        if heater.is_some() {
            self.props[prop_idx].owner = heater;
        }
        self.spawn_floating_text(pos, "MOLTEN BELL!", [255, 140, 48], 1.3);
        self.shake_intensity = self.shake_intensity.max(0.35);
    }

    pub(super) fn detonate_molten_bell(&mut self, prop_idx: usize) {
        if !self.props[prop_idx].active {
            return;
        }
        self.props[prop_idx].active = false;
        let pos = self.props[prop_idx].pos;
        let owner = self.props[prop_idx].owner;
        let resonance = owner
            .and_then(|oid| self.players.iter().find(|p| p.id == oid))
            .map(|p| p.has_relic(RelicKind::MoltenResonance))
            .unwrap_or(false);
        let radius = if resonance { 5.5 } else { 4.2 };
        self.apply_aoe_burst(AoeBurstSpec {
            center: pos,
            radius,
            damage: MOLTEN_BELL_BLAST_DAMAGE,
            kind: DamageKind::Fire,
            owner,
            knockback: 9.0,
            ignores_armor: true,
            breaks_boss_ward: true,
        });
        self.paint_overlay_circle(pos, radius * 0.75, TileOverlayKind::Fire, 6.0, owner);
        self.break_cracked_walls_in_radius(pos, radius);
        // Trigger ResonanceLock ("Bell Alcove") puzzles when a MoltenBell detonates near their bell shrine!
        let bell_hits: Vec<(u16, u16)> = self
            .map
            .puzzle_links
            .iter()
            .filter(|l| {
                !l.unlocked
                    && l.trigger_kind == PuzzleTriggerKind::ResonanceBell
                    && Vec2::new(l.trigger_tile.0 as f32 + 0.5, l.trigger_tile.1 as f32 + 0.5)
                        .distance(pos)
                        <= radius + 0.4
            })
            .map(|l| l.trigger_tile)
            .collect();
        for bt in bell_hits {
            self.trigger_puzzle_tile(PuzzleTriggerKind::ResonanceBell, bt);
        }
        self.pending_events.push(SimEvent::Explosion {
            x: pos.x,
            y: pos.y,
            radius,
            element: Element::Fire,
        });
        self.hitstop_secs = self.hitstop_secs.max(0.06);
        self.shake_intensity = self.shake_intensity.max(0.85);
    }

    pub(super) fn ignite_oil_cask(
        &mut self,
        prop_idx: usize,
        attacker: Option<PlayerId>,
        staggered: bool,
    ) {
        if !self.props[prop_idx].active || self.props[prop_idx].kind != PropKind::OilCask {
            return;
        }
        if !staggered {
            self.detonate_oil_cask(prop_idx, attacker);
            return;
        }
        if self.props[prop_idx].fuse_timer.is_none() {
            self.props[prop_idx].fuse_timer = Some(OIL_CASK_FUSE_SECS);
            if attacker.is_some() {
                self.props[prop_idx].last_shover = attacker;
            }
        }
    }

    pub(super) fn detonate_oil_cask(&mut self, prop_idx: usize, attacker: Option<PlayerId>) {
        if !self.props[prop_idx].active {
            return;
        }
        self.props[prop_idx].active = false;
        let pos = self.props[prop_idx].pos;
        let radius = OIL_CASK_BLAST_RADIUS;
        self.apply_aoe_burst(AoeBurstSpec {
            center: pos,
            radius,
            damage: OIL_CASK_BLAST_DAMAGE,
            kind: DamageKind::Fire,
            owner: attacker,
            knockback: 8.0,
            ignores_armor: true,
            breaks_boss_ward: true,
        });
        // Paint generous sticky burning oil zone (2.6t oil + inner 2.0t fire)
        self.paint_overlay_circle(pos, OIL_CASK_OIL_ZONE_RADIUS, TileOverlayKind::Oil, 14.0, attacker);
        self.paint_overlay_circle(pos, 2.0, TileOverlayKind::Fire, 7.0, attacker);
        self.break_cracked_walls_in_radius(pos, radius);
        self.pending_events.push(SimEvent::Explosion {
            x: pos.x,
            y: pos.y,
            radius,
            element: Element::Fire,
        });
        self.spawn_floating_text(pos, "BARREL BLAST!", [255, 145, 50], 1.3);
        self.shake_intensity = self.shake_intensity.max(0.7);
    }

    pub(super) fn detonate_magma_mine(&mut self, prop_idx: usize, attacker: Option<PlayerId>) {
        if !self.props[prop_idx].active {
            return;
        }
        self.props[prop_idx].active = false;
        let pos = self.props[prop_idx].pos;
        let owner = attacker.or(self.props[prop_idx].owner);
        let radius = MAGMA_MINE_BLAST_RADIUS;
        self.apply_aoe_burst(AoeBurstSpec {
            center: pos,
            radius,
            damage: MAGMA_MINE_BLAST_DAMAGE,
            kind: DamageKind::Fire,
            owner,
            knockback: 7.5,
            ignores_armor: false,
            breaks_boss_ward: false,
        });
        self.paint_overlay_circle(pos, radius * 0.8, TileOverlayKind::Fire, 5.5, owner);
        self.pending_events.push(SimEvent::Explosion {
            x: pos.x,
            y: pos.y,
            radius,
            element: Element::Fire,
        });
        self.spawn_floating_text(pos, "MAGMA BLAST!", [255, 130, 48], 1.15);
        self.shake_intensity = self.shake_intensity.max(0.55);
    }

    pub(super) fn shatter_prism(&mut self, prop_idx: usize, thermal: bool, owner: Option<PlayerId>) {
        if !self.props[prop_idx].active {
            return;
        }
        self.props[prop_idx].active = false;
        let pos = self.props[prop_idx].pos;
        let shard_count = if thermal { 8 } else { 6 };
        for k in 0..shard_count {
            let ang = (k as f32 / shard_count as f32) * std::f32::consts::TAU;
            let dir = Vec2::new(ang.cos(), ang.sin());
            let id = self.alloc_entity_id();
            self.projectiles.push(Projectile {
                id,
                kind: ProjectileKind::GlassShard,
                pos: pos + dir * 0.4,
                vel: dir * 11.5,
                radius: 0.22,
                ttl: 0.75,
                damage: if thermal { 24.0 } else { 18.0 },
                power: 2,
                owner,
                from_enemy: false,
                brazier_boosted: false,
            });
        }
        self.paint_overlay_circle(pos, 1.5, TileOverlayKind::GlassShards, 18.0, owner);
        self.pending_events.push(SimEvent::PrismShatter {
            x: pos.x,
            y: pos.y,
            thermal,
        });
        if thermal {
            self.spawn_floating_text(pos, "THERMAL SHATTER!", [160, 240, 255], 1.25);
        }
        self.shake_intensity = self.shake_intensity.max(0.45);
    }

    pub(super) fn shatter_ice_wall(&mut self, prop_idx: usize, owner: Option<PlayerId>) {
        if !self.props[prop_idx].active {
            return;
        }
        self.props[prop_idx].active = false;
        let pos = self.props[prop_idx].pos;
        for k in 0..5 {
            let ang = (k as f32 / 5.0) * std::f32::consts::TAU;
            let dir = Vec2::new(ang.cos(), ang.sin());
            let id = self.alloc_entity_id();
            self.projectiles.push(Projectile {
                id,
                kind: ProjectileKind::StormShard,
                pos: pos + dir * 0.35,
                vel: dir * 10.0,
                radius: 0.24,
                ttl: 2.2,
                damage: 24.0,
                power: 2,
                owner,
                from_enemy: false,
                brazier_boosted: false,
            });
        }
        self.pending_events.push(SimEvent::Explosion {
            x: pos.x,
            y: pos.y,
            radius: 2.2,
            element: Element::Shock,
        });
        self.spawn_floating_text(pos, "STORM SHARDS!", [140, 235, 255], 1.15);
    }

    pub(super) fn cremate_bone_pile(&mut self, prop_idx: usize, owner: Option<PlayerId>) {
        if !self.props[prop_idx].active {
            return;
        }
        self.props[prop_idx].active = false;
        let bone_id = self.props[prop_idx].id;
        let pos = self.props[prop_idx].pos;

        // Check for Ritual Sabotage! Any Necromancer or Reliquary Lich actively raising this BonePile takes massive backlash!
        let mut sabotaged = Vec::new();
        for (eidx, e) in self.enemies.iter_mut().enumerate() {
            if e.hp > 0.0 && e.channeling_raise == Some(bone_id) {
                e.channeling_raise = None;
                e.raise_timer = 0.0;
                e.status_burn = 4.0;
                if e.kind == EnemyKind::ReliquaryLich {
                    e.attack_cd = e.attack_cd.max(1.8);
                    e.raise_cd = 6.5;
                    e.vel *= 0.2;
                }
                sabotaged.push((eidx, e.kind, e.pos));
            }
        }
        let sabotage = !sabotaged.is_empty();
        for (eidx, ekind, npos) in sabotaged {
            if ekind == EnemyKind::ReliquaryLich {
                // Ritual Sabotage blasts the Lich for bonus unmitigated damage + ward drain + stagger!
                let bonus = 65.0;
                self.enemies[eidx].hp -= bonus;
                self.enemies[eidx].hit_flash = 1.0;
                if self.enemies[eidx].ward_active {
                    self.enemies[eidx].ward_hp = (self.enemies[eidx].ward_hp - 50.0).max(0.0);
                }
                if owner.is_some() {
                    self.enemies[eidx].last_attacker = owner;
                }
                self.pending_events.push(SimEvent::HitImpact {
                    x: npos.x,
                    y: npos.y,
                    amount: bonus,
                    friendly_fire: false,
                    heavy: true,
                });
            } else {
                self.damage_enemy(
                    eidx,
                    DamageSpec {
                        amount: 50.0,
                        kind: DamageKind::Fire,
                        source_pos: pos,
                        attacker: owner,
                        ignores_armor: true,
                        breaks_boss_ward: false,
                        heavy: true,
                        is_dot: false,
                    },
                );
            }
            self.spawn_floating_text(npos, "RITUAL SABOTAGE!", [255, 110, 48], 1.35);
            self.hitstop_secs = self.hitstop_secs.max(0.05);
            self.shake_intensity = self.shake_intensity.max(0.6);
        }

        self.pending_events.push(SimEvent::BoneCremate {
            x: pos.x,
            y: pos.y,
            sabotage,
        });

        // BoneSpark relic: summon a friendly flaming skull minion!
        let has_bone_spark = owner
            .and_then(|oid| self.players.iter().find(|p| p.id == oid))
            .map(|p| p.has_relic(RelicKind::BoneSpark))
            .unwrap_or(false);
        if has_bone_spark {
            let sid = self.alloc_entity_id();
            let room_id = self.map.room_at(pos.x, pos.y).unwrap_or(0);
            self.enemies.push(Self::make_enemy(
                sid,
                EnemyKind::FriendlySkull,
                pos,
                room_id,
                self.current_floor,
                1,
            ));
            self.spawn_floating_text(pos, "SKULL!", [255, 165, 80], 1.0);
        }
    }

}
