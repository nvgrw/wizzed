use wizzed_proto::{
    BeamSegment, ChannelKind, Element, EnemyKind, EntityId, PlayerId, PropKind, RelicKind,
    SimEvent, TileKind, TileOverlayKind,
};
use glam::Vec2;

use crate::dungeon::PuzzleTriggerKind;

use super::combat::{AoeBurstSpec, DamageSpec};
use super::physics::{dist_sq_point_to_segment, rotate_vec2, segment_intersection};
use super::tables::{BRAZIER_BOOST_RANGE, SINGULARITY_IMPLOSION_DAMAGE};
use super::{ActiveBeam, DamageKind, Singularity, World, PLAYER_RADIUS};

impl World {
    // -------------------------------------------------------------------------
    // Channeled Beams, Glass Prism Refraction & Rift Singularities
    // -------------------------------------------------------------------------
    pub(super) fn step_channels_and_beams(&mut self, dt: f32) {
        self.active_beams.clear();

        let channelers: Vec<(PlayerId, Vec2, Vec2, ChannelKind, u8, bool)> = self
            .players
            .iter_mut()
            .filter_map(|p| {
                if !p.alive || p.self_frozen > 0.0 {
                    p.channeling = None;
                    return None;
                }
                let kind = p.channeling?;
                p.channel_timer -= dt;
                if !p.channel_just_started && (!p.input.cast_forward_down || p.channel_timer <= 0.0) {
                    p.channeling = None;
                    return None;
                }
                p.channel_just_started = false;
                let dir = if p.aim.length_squared() > 0.01 {
                    p.aim.normalize()
                } else {
                    Vec2::new(1.0, 0.0)
                };
                Some((
                    p.id,
                    p.pos,
                    dir,
                    kind,
                    p.channel_power,
                    p.has_relic(RelicKind::PrismSplit),
                ))
            })
            .collect();

        for (pid, origin, dir, kind, power, has_prism_split) in channelers {
            match kind {
                ChannelKind::Flamethrower => {
                    self.step_flamethrower(pid, origin, dir, power, dt);
                }
                ChannelKind::ShockBeam | ChannelKind::CryoBeam => {
                    self.trace_beam(
                        origin + dir * 0.45,
                        dir,
                        kind,
                        power,
                        Some(pid),
                        has_prism_split,
                        false,
                        None,
                        0,
                        dt,
                    );
                }
            }
        }

        // Detect crossing Shock/Cryo beams -> Rift Singularity!
        let mut new_singularities: Vec<(Vec2, Option<PlayerId>)> = Vec::new();
        for i in 0..self.active_beams.len() {
            let a = &self.active_beams[i];
            if a.segment.kind == ChannelKind::Flamethrower {
                continue;
            }
            for j in (i + 1)..self.active_beams.len() {
                let b = &self.active_beams[j];
                if b.segment.kind == ChannelKind::Flamethrower {
                    continue;
                }
                // Don't cross two sibling beams spawned from the exact same prism or same non-refracted owner
                if a.source_prism_id.is_some() && a.source_prism_id == b.source_prism_id {
                    continue;
                }
                if !a.is_refracted && !b.is_refracted && a.segment.owner == b.segment.owner {
                    continue;
                }
                let p1 = Vec2::new(a.segment.x1, a.segment.y1);
                let p2 = Vec2::new(a.segment.x2, a.segment.y2);
                let p3 = Vec2::new(b.segment.x1, b.segment.y1);
                let p4 = Vec2::new(b.segment.x2, b.segment.y2);
                if let Some(ix) = segment_intersection(p1, p2, p3, p4) {
                    let exists = self.singularities.iter().any(|s| s.pos.distance(ix) < 2.2)
                        || new_singularities.iter().any(|(p, _)| p.distance(ix) < 2.2);
                    if !exists {
                        new_singularities.push((ix, a.segment.owner));
                    }
                }
            }
        }

        for (pos, owner) in new_singularities {
            let id = self.alloc_entity_id();
            self.singularities.push(Singularity {
                id,
                pos,
                radius: 4.5,
                ttl: 2.6,
                owner,
            });
            self.pending_events.push(SimEvent::BeamCross { x: pos.x, y: pos.y });
            self.spawn_floating_text(pos, "RIFT SINGULARITY!", [194, 120, 255], 1.3);
            self.shake_intensity = self.shake_intensity.max(0.6);
        }
    }

    pub(super) fn step_flamethrower(&mut self, pid: PlayerId, origin: Vec2, dir: Vec2, power: u8, dt: f32) {
        let range = 5.2 + power as f32 * 0.7;
        let cos_half = 0.80; // generous ~37 degree half-cone for sweeping hordes!

        // Grant caster 0.35s fire-floor immunity grace while actively channeling Flamethrower
        if let Some(p) = self.players.iter_mut().find(|p| p.id == pid) {
            p.flame_grace_timer = p.flame_grace_timer.max(0.35);
        }

        // Visual stream segment
        let mut end = origin + dir * range;
        for step in 1..=24 {
            let d = (step as f32 / 24.0) * range;
            let pt = origin + dir * d;
            if self.map.tile(pt.x.floor() as i32, pt.y.floor() as i32).is_solid() {
                end = pt;
                break;
            }
        }
        self.active_beams.push(ActiveBeam {
            segment: BeamSegment {
                x1: origin.x + dir.x * 0.45,
                y1: origin.y + dir.y * 0.45,
                x2: end.x,
                y2: end.y,
                kind: ChannelKind::Flamethrower,
                width: 1.25,
                owner: Some(pid),
            },
            is_refracted: false,
            source_prism_id: None,
        });

        // Paint Fire along cone strictly >= 1.45 tiles from caster so Flamethrower NEVER self-burns!
        let max_len = origin.distance(end);
        for step in 1..=6 {
            let d = step as f32 * (range / 6.0);
            if d > max_len {
                break;
            }
            let pt = origin + dir * d;
            if self.map.tile(pt.x.floor() as i32, pt.y.floor() as i32).is_solid() {
                break;
            }
            if d >= 1.45 {
                self.paint_overlay_circle_outside(
                    pt,
                    0.8,
                    origin,
                    1.45,
                    TileOverlayKind::Fire,
                    4.0,
                    Some(pid),
                );
            }
        }

        // Check if Flamethrower passes within 1.2 tiles of a lit Brazier/Campfire -> +50% BLAZE BOOST!
        let mut brazier_boost = false;
        let mut boost_text_pos: Option<Vec2> = None;
        for prop in &mut self.props {
            if super::prop_is_lit_fire(prop.kind, prop.active, prop.heat) {
                prop.pulse_timer = (prop.pulse_timer - dt).max(0.0);
                if dist_sq_point_to_segment(prop.pos, origin, end)
                    <= BRAZIER_BOOST_RANGE * BRAZIER_BOOST_RANGE
                {
                    brazier_boost = true;
                    if prop.pulse_timer <= 0.0 {
                        prop.pulse_timer = 1.2;
                        boost_text_pos = Some(prop.pos);
                    }
                }
            }
        }
        if let Some(bpos) = boost_text_pos {
            self.spawn_floating_text(bpos, "BLAZE BOOST!", [255, 175, 60], 1.05);
        }

        // Affect props (respecting wall LOS): superheat ShieldDomes -> MoltenBell, heat + refract GlassPrisms,
        // cremate BonePiles, ignite OilCasks, detonate Magma Landmines, burn vines & relight campfires!
        let mut domes_to_convert = Vec::new();
        let mut bones_to_cremate = Vec::new();
        let mut casks_to_explode = Vec::new();
        let mut mines_to_detonate = Vec::new();
        let mut vines_to_burn = Vec::new();
        let mut campfires_relight = Vec::new();
        let mut refracted_prisms: Vec<Vec2> = Vec::new();
        let cone_props: Vec<usize> = self
            .props
            .iter()
            .enumerate()
            .filter(|(_, prop)| {
                if !prop.active {
                    return false;
                }
                let diff = prop.pos - origin;
                let dist = diff.length();
                dist <= range + prop.radius
                    && dist > 0.01
                    && (diff / dist).dot(dir) >= cos_half - 0.10
                    && self.aoe_reaches(origin, prop.pos)
            })
            .map(|(i, _)| i)
            .collect();
        for i in cone_props {
            let prop = &mut self.props[i];
            if prop.vine_bound {
                vines_to_burn.push(i);
            }
            match prop.kind {
                PropKind::ShieldDome => {
                    prop.heat += 1.65 * dt;
                    if prop.heat >= 1.0 {
                        domes_to_convert.push(i);
                    }
                }
                PropKind::MagmaMine => {
                    mines_to_detonate.push(i);
                }
                PropKind::GlassPrism => {
                    prop.heat = (prop.heat + 1.5 * dt).min(2.0);
                    refracted_prisms.push(prop.pos);
                }
                PropKind::BonePile => {
                    bones_to_cremate.push(i);
                }
                PropKind::OilCask => {
                    prop.heat += 2.4 * dt;
                    if prop.heat >= 0.45 {
                        casks_to_explode.push(i);
                    }
                }
                PropKind::Campfire if prop.heat <= 0.1 => {
                    campfires_relight.push(i);
                }
                PropKind::StoneBoulder
                | PropKind::ShieldMonolith
                | PropKind::TeslaTurret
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
        for idx in vines_to_burn {
            self.burn_vine_prop(idx, Some(pid));
        }
        for idx in campfires_relight {
            self.relight_campfire(idx);
        }
        for idx in domes_to_convert {
            self.convert_dome_to_molten_bell(idx, Some(pid));
        }
        for idx in bones_to_cremate {
            self.cremate_bone_pile(idx, Some(pid));
        }
        for idx in casks_to_explode {
            self.ignite_oil_cask(idx, Some(pid), true);
        }
        for idx in mines_to_detonate {
            self.detonate_magma_mine(idx, Some(pid));
        }

        // Damage enemies in cone (respecting wall LOS + Brazier Blaze Boost!)
        let dps = (38.0 + power as f32 * 10.0) * if brazier_boost { 1.5 } else { 1.0 };
        let mut hits = Vec::new();
        for (eidx, e) in self.enemies.iter().enumerate() {
            if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                continue;
            }
            let diff = e.pos - origin;
            let dist = diff.length();
            if dist <= range + e.radius
                && dist > 0.01
                && (diff / dist).dot(dir) >= cos_half
                && self.aoe_reaches(origin, e.pos)
            {
                hits.push(eidx);
            }
        }
        for eidx in hits {
            self.enemies[eidx].status_burn = 3.0;
            self.damage_enemy(
                eidx,
                DamageSpec {
                    amount: dps * dt,
                    kind: DamageKind::Fire,
                    source_pos: origin,
                    attacker: Some(pid),
                    ignores_armor: false,
                    breaks_boss_ward: false,
                    heavy: false,
                    is_dot: true,
                },
            );
        }

        // Refract Flamethrower through GlassPrisms into forked ±22° +50% DPS flame jets!
        for p_pos in refracted_prisms {
            let fork_range = 5.5_f32;
            let fork_dps = dps * 1.5;
            for deg in [-22.0_f32, 22.0] {
                let fdir = rotate_vec2(dir, deg.to_radians());
                let mut fend = p_pos + fdir * fork_range;
                for step in 1..=16 {
                    let pt = p_pos + fdir * (step as f32 / 16.0 * fork_range);
                    if self.map.tile(pt.x.floor() as i32, pt.y.floor() as i32).is_solid() {
                        fend = pt;
                        break;
                    }
                }
                self.active_beams.push(ActiveBeam {
                    segment: BeamSegment {
                        x1: p_pos.x,
                        y1: p_pos.y,
                        x2: fend.x,
                        y2: fend.y,
                        kind: ChannelKind::Flamethrower,
                        width: 0.72,
                        owner: Some(pid),
                    },
                    is_refracted: true,
                    source_prism_id: None,
                });
                let fork_hits: Vec<usize> = self
                    .enemies
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        e.hp > 0.0
                            && e.kind != EnemyKind::FriendlySkull
                            && dist_sq_point_to_segment(e.pos, p_pos, fend)
                                <= (e.radius + 0.45).powi(2)
                    })
                    .map(|(eidx, _)| eidx)
                    .collect();
                for eidx in fork_hits {
                    self.enemies[eidx].status_burn = 3.0;
                    self.damage_enemy(
                        eidx,
                        DamageSpec {
                            amount: fork_dps * dt,
                            kind: DamageKind::Fire,
                            source_pos: p_pos,
                            attacker: Some(pid),
                            ignores_armor: false,
                            breaks_boss_ward: false,
                            heavy: false,
                            is_dot: true,
                        },
                    );
                }
            }
        }

        // Friendly fire on players in cone (wall-LOS gated)
        if self.friendly_fire {
            let ff_targets: Vec<PlayerId> = self
                .players
                .iter()
                .filter(|p| {
                    p.alive
                        && p.id != pid
                        && self.aoe_reaches(origin, p.pos)
                        && {
                            let diff = p.pos - origin;
                            let dist = diff.length();
                            dist <= range && dist > 0.01 && (diff / dist).dot(dir) >= cos_half
                        }
                })
                .map(|p| p.id)
                .collect();
            for target_id in ff_targets {
                self.damage_player(target_id, 18.0 * dt, DamageKind::Fire, Some(pid), true);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn trace_beam(
        &mut self,
        origin: Vec2,
        dir: Vec2,
        kind: ChannelKind,
        power: u8,
        owner: Option<PlayerId>,
        has_prism_split: bool,
        is_refracted: bool,
        ignore_prism: Option<EntityId>,
        depth: u8,
        dt: f32,
    ) {
        let max_dist = 18.0;
        let step_size = 0.2;
        let steps = (max_dist / step_size) as usize;
        let mut end = origin + dir * max_dist;
        let mut hit_prism: Option<(usize, EntityId, Vec2)> = None;
        let mut hit_ice_wall: Option<usize> = None;
        let mut hit_magma_mine: Option<usize> = None;
        let mut douse_campfires: Vec<usize> = Vec::new();
        let mut hit_enemies: Vec<usize> = Vec::new();
        let mut hit_players: Vec<PlayerId> = Vec::new();
        let mut sensors_triggered: Vec<((u16, u16), u8)> = Vec::new();
        let mut water_tiles: Vec<(u16, u16)> = Vec::new();

        for s in 1..=steps {
            let pt = origin + dir * (s as f32 * step_size);
            let tx = pt.x.floor() as i32;
            let ty = pt.y.floor() as i32;
            let tile = self.map.tile(tx, ty);

            // BeamSensor triggers on refracted beams (depth >= 1 for single prism, depth >= 2 for twin prism!)
            if tile == TileKind::BeamSensor && is_refracted {
                let tcoord = (tx as u16, ty as u16);
                if !sensors_triggered.iter().any(|(c, _)| *c == tcoord) {
                    sensors_triggered.push((tcoord, depth));
                }
            }

            let tile_ov = self.map.overlay(tx, ty);
            if tile == TileKind::Water
                || tile_ov == TileOverlayKind::Steam
                || tile_ov == TileOverlayKind::Electrified
            {
                let tcoord = (tx as u16, ty as u16);
                if !water_tiles.contains(&tcoord) {
                    water_tiles.push(tcoord);
                }
            }

            if tile.is_solid() {
                end = pt;
                break;
            }

            // Check props
            let mut stopped = false;
            for (i, prop) in self.props.iter().enumerate() {
                if !prop.active {
                    continue;
                }
                if Some(prop.id) == ignore_prism {
                    continue;
                }
                if prop.pos.distance(pt) <= prop.radius + 0.14 {
                    match prop.kind {
                        PropKind::GlassPrism => {
                            end = prop.pos;
                            hit_prism = Some((i, prop.id, prop.pos));
                            stopped = true;
                            break;
                        }
                        PropKind::IceWall => {
                            end = prop.pos;
                            hit_ice_wall = Some(i);
                            stopped = true;
                            break;
                        }
                        PropKind::StoneBoulder => {
                            end = pt;
                            stopped = true;
                            break;
                        }
                        PropKind::MagmaMine => {
                            if kind == ChannelKind::ShockBeam {
                                hit_magma_mine = Some(i);
                            }
                            end = pt;
                            stopped = true;
                            break;
                        }
                        PropKind::ShieldMonolith | PropKind::TeslaTurret => {
                            end = pt;
                            stopped = true;
                            break;
                        }
                        PropKind::Campfire => {
                            if kind == ChannelKind::CryoBeam && prop.heat > 0.1 && !douse_campfires.contains(&i) {
                                douse_campfires.push(i);
                            }
                        }
                        PropKind::OilCask
                        | PropKind::BonePile
                        | PropKind::ShieldDome
                        | PropKind::MoltenBell
                        | PropKind::Brazier
                        | PropKind::LanternPost
                        | PropKind::ConduitGrate
                        | PropKind::RelicPickup
                        | PropKind::CursedAltarProp => {}
                    }
                }
            }
            if stopped {
                break;
            }

            // Check enemies
            for (eidx, e) in self.enemies.iter().enumerate() {
                if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                    continue;
                }
                if e.pos.distance(pt) <= e.radius + 0.22 && !hit_enemies.contains(&eidx) {
                    hit_enemies.push(eidx);
                }
            }

            // Check FF players
            if self.friendly_fire {
                for p in &self.players {
                    if p.alive && Some(p.id) != owner && p.pos.distance(pt) <= PLAYER_RADIUS + 0.18 {
                        if !hit_players.contains(&p.id) {
                            hit_players.push(p.id);
                        }
                    }
                }
            }
        }

        // Push segment
        self.active_beams.push(ActiveBeam {
            segment: BeamSegment {
                x1: origin.x,
                y1: origin.y,
                x2: end.x,
                y2: end.y,
                kind,
                width: if is_refracted { 0.42 } else { 0.34 },
                owner,
            },
            is_refracted,
            source_prism_id: ignore_prism,
        });

        // Trigger beam sensors (depth >= 1 for BeamSensor, depth >= 2 for DoubleBeamSensor!)
        for (st, sdepth) in sensors_triggered {
            if sdepth >= 1 {
                self.trigger_puzzle_tile(PuzzleTriggerKind::BeamSensor, st);
            }
            if sdepth >= 2 {
                self.trigger_puzzle_tile(PuzzleTriggerKind::DoubleBeamSensor, st);
            }
        }
        for cidx in douse_campfires {
            self.douse_campfire(cidx);
        }

        // Electrify or freeze water/steam
        for (wx, wy) in water_tiles {
            match kind {
                ChannelKind::ShockBeam => self.electrify_water_from(wx, wy),
                ChannelKind::CryoBeam => {
                    self.map.set_overlay(wx, wy, TileOverlayKind::Ice, 14.0);
                }
                ChannelKind::Flamethrower => {}
            }
        }

        // Apply damage to enemies along beam (Glass Prism refraction boosts DPS +50%!)
        let refracted_mult = if is_refracted { 1.50 } else { 1.0 };
        let dps = (34.0 + power as f32 * 9.0) * refracted_mult;
        let dkind = match kind {
            ChannelKind::ShockBeam => DamageKind::Shock,
            ChannelKind::CryoBeam => DamageKind::Ice,
            ChannelKind::Flamethrower => DamageKind::Fire,
        };
        for eidx in hit_enemies {
            if kind == ChannelKind::CryoBeam && self.enemies[eidx].kind != EnemyKind::FrostWraith {
                self.enemies[eidx].status_frozen = (self.enemies[eidx].status_frozen + 1.5 * dt).min(3.5);
            }
            // Refracted beam drains Reliquary Lich's ward!
            let mut break_ward = false;
            if is_refracted
                && self.enemies[eidx].kind == EnemyKind::ReliquaryLich
                && self.enemies[eidx].ward_active
            {
                self.enemies[eidx].ward_hp -= 260.0 * dt;
                if self.enemies[eidx].ward_hp <= 0.0 {
                    break_ward = true;
                }
            }
            self.damage_enemy(
                eidx,
                DamageSpec {
                    amount: dps * dt,
                    kind: dkind,
                    source_pos: origin,
                    attacker: owner,
                    ignores_armor: false,
                    breaks_boss_ward: break_ward,
                    heavy: false,
                    is_dot: true,
                },
            );

            // Forked secondary chain-lightning arcs for ZZ/ZZZ (power >= 2) or Wet targets!
            let is_wet = self.enemies[eidx].status_wet > 0.0;
            let high_shock = kind == ChannelKind::ShockBeam && power >= 2;
            if is_wet || high_shock {
                let extra = owner
                    .and_then(|oid| self.players.iter().find(|p| p.id == oid))
                    .map(|p| if p.has_relic(RelicKind::StaticChain) { 2 } else { 0 })
                    .unwrap_or(0);
                let base_jumps = if high_shock { 2 } else { 1 };
                let range = if is_wet { 4.5 } else { 4.0 };
                let arc_dmg = if high_shock { (22.0 + power as f32 * 4.0) * dt } else { 18.0 * dt };
                self.chain_shock_from(eidx, arc_dmg, base_jumps + extra, range, owner, true);
            }
        }

        for target_id in hit_players {
            self.damage_player(target_id, 16.0 * dt, dkind, owner, true);
        }

        // Detonate Magma Landmine if zapped by ShockBeam!
        if let Some(mine_idx) = hit_magma_mine {
            self.detonate_magma_mine(mine_idx, owner);
        }

        // Shatter IceWall into 5 Homing Storm Shards!
        if let Some(wall_idx) = hit_ice_wall {
            self.shatter_ice_wall(wall_idx, owner);
        }

        // Glass Prism refraction or thermal shock shatter!
        if let Some((p_idx, p_id, p_pos)) = hit_prism {
            if kind == ChannelKind::CryoBeam && self.props[p_idx].heat >= 0.45 {
                self.shatter_prism(p_idx, true, owner);
            } else if depth < 3 {
                let left = Vec2::new(-dir.y, dir.x);
                let right = Vec2::new(dir.y, -dir.x);
                let mut out_dirs = vec![left, right];
                if has_prism_split {
                    out_dirs.push(dir);
                }
                // Rewarding +-4.5 deg magnetic snap toward aligned BeamSensors & companion GlassPrisms!
                let snap_cos = 4.5_f32.to_radians().cos();
                for od in &mut out_dirs {
                    let mut best_dot = snap_cos;
                    let mut snapped = *od;
                    for link in &self.map.puzzle_links {
                        if matches!(
                            link.trigger_kind,
                            PuzzleTriggerKind::BeamSensor | PuzzleTriggerKind::DoubleBeamSensor
                        ) {
                            let sensor_pos = Vec2::new(
                                link.trigger_tile.0 as f32 + 0.5,
                                link.trigger_tile.1 as f32 + 0.5,
                            );
                            let to_sensor = sensor_pos - p_pos;
                            let d = to_sensor.length();
                            if d > 0.5 && d <= max_dist {
                                let nd = to_sensor / d;
                                let dot = od.dot(nd);
                                if dot > best_dot {
                                    best_dot = dot;
                                    snapped = nd;
                                }
                            }
                        }
                    }
                    for other in &self.props {
                        if other.active && other.kind == PropKind::GlassPrism && other.id != p_id {
                            let to_p = other.pos - p_pos;
                            let d = to_p.length();
                            if d > 0.5 && d <= max_dist {
                                let nd = to_p / d;
                                let dot = od.dot(nd);
                                if dot > best_dot {
                                    best_dot = dot;
                                    snapped = nd;
                                }
                            }
                        }
                    }
                    *od = snapped;
                }
                for od in out_dirs {
                    self.trace_beam(
                        p_pos,
                        od,
                        kind,
                        power,
                        owner,
                        has_prism_split,
                        true,
                        Some(p_id),
                        depth + 1,
                        dt,
                    );
                }
                // Secondary ±22° combat fork from primary prism hits (+50% DPS without disturbing puzzle reflections!)
                if depth == 0 {
                    for deg in [-22.0_f32, 22.0] {
                        let fork_dir = rotate_vec2(dir, deg.to_radians());
                        self.trace_beam(
                            p_pos,
                            fork_dir,
                            kind,
                            power,
                            owner,
                            false,
                            true,
                            Some(p_id),
                            2,
                            dt,
                        );
                    }
                }
            }
        }
    }

    pub(super) fn chain_shock_from(
        &mut self,
        source_eidx: usize,
        dmg: f32,
        max_jumps: usize,
        max_range: f32,
        owner: Option<PlayerId>,
        is_dot: bool,
    ) {
        let origin = self.enemies[source_eidx].pos;
        let mut candidates: Vec<(usize, Vec2, f32)> = self
            .enemies
            .iter()
            .enumerate()
            .filter(|(i, e)| {
                *i != source_eidx
                    && e.hp > 0.0
                    && e.kind != EnemyKind::FriendlySkull
                    && e.pos.distance(origin) <= max_range
            })
            .map(|(i, e)| (i, e.pos, e.pos.distance(origin)))
            .collect();
        candidates.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        for (target_idx, tpos, _) in candidates.into_iter().take(max_jumps) {
            self.transient_beams.push((
                BeamSegment {
                    x1: origin.x,
                    y1: origin.y,
                    x2: tpos.x,
                    y2: tpos.y,
                    kind: ChannelKind::ShockBeam,
                    width: 0.24,
                    owner,
                },
                if is_dot { 0.08 } else { 0.16 },
            ));
            self.damage_enemy(
                target_idx,
                DamageSpec {
                    amount: dmg,
                    kind: DamageKind::Shock,
                    source_pos: origin,
                    attacker: owner,
                    ignores_armor: false,
                    breaks_boss_ward: false,
                    heavy: false,
                    is_dot,
                },
            );
        }
    }


    // -------------------------------------------------------------------------
    // Singularities
    // -------------------------------------------------------------------------
    pub(super) fn step_singularities(&mut self, dt: f32) {
        let mut erupted = Vec::new();
        for i in 0..self.singularities.len() {
            self.singularities[i].ttl -= dt;
            let spos = self.singularities[i].pos;
            let rad = self.singularities[i].radius;
            let owner = self.singularities[i].owner;

            // Pull enemies inward & deal arcane DoT (wall-LOS gated!)
            let damaged: Vec<usize> = self
                .enemies
                .iter()
                .enumerate()
                .filter(|(_, e)| {
                    if e.hp <= 0.0 {
                        return false;
                    }
                    let dist = (spos - e.pos).length();
                    dist <= rad && dist > 0.15 && self.aoe_reaches(spos, e.pos)
                })
                .map(|(eidx, _)| eidx)
                .collect();
            for &eidx in &damaged {
                let e = &mut self.enemies[eidx];
                let diff = spos - e.pos;
                let dist = diff.length();
                if dist > 0.15 {
                    e.vel += (diff / dist) * 14.0 * dt;
                    e.knockback_timer = e.knockback_timer.max(0.5);
                    if owner.is_some() {
                        e.last_attacker = owner;
                    }
                }
            }
            for eidx in damaged {
                self.damage_enemy(
                    eidx,
                    DamageSpec {
                        amount: 18.0 * dt,
                        kind: DamageKind::Arcane,
                        source_pos: spos,
                        attacker: owner,
                        ignores_armor: true,
                        breaks_boss_ward: false,
                        heavy: false,
                        is_dot: true,
                    },
                );
            }

            // Pull movable props inward (wall-LOS gated!)
            let pulled_props: Vec<usize> = self
                .props
                .iter()
                .enumerate()
                .filter(|(_, prop)| {
                    if !prop.active {
                        return false;
                    }
                    matches!(
                        prop.kind,
                        PropKind::StoneBoulder
                            | PropKind::OilCask
                            | PropKind::GlassPrism
                            | PropKind::BonePile
                    ) && {
                        let dist = (spos - prop.pos).length();
                        dist <= rad && dist > 0.2 && self.aoe_reaches(spos, prop.pos)
                    }
                })
                .map(|(idx, _)| idx)
                .collect();
            for idx in pulled_props {
                let prop = &mut self.props[idx];
                let diff = spos - prop.pos;
                let dist = diff.length();
                if dist > 0.2 {
                    prop.vel += (diff / dist) * 12.0 * dt;
                }
            }

            // Pull players gently inward (wall-LOS gated!)
            let pulled_players: Vec<usize> = self
                .players
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    if !p.alive {
                        return false;
                    }
                    let dist = (spos - p.pos).length();
                    dist <= rad && dist > 0.2 && self.aoe_reaches(spos, p.pos)
                })
                .map(|(idx, _)| idx)
                .collect();
            for idx in pulled_players {
                let p = &mut self.players[idx];
                let diff = spos - p.pos;
                let dist = diff.length();
                if dist > 0.2 {
                    p.vel += (diff / dist) * 7.5 * dt;
                }
            }

            if self.singularities[i].ttl <= 0.0 {
                erupted.push((spos, rad, owner));
            }
        }
        self.singularities.retain(|s| s.ttl > 0.0);

        for (pos, rad, owner) in erupted {
            self.apply_aoe_burst(AoeBurstSpec {
                center: pos,
                radius: rad,
                damage: SINGULARITY_IMPLOSION_DAMAGE,
                kind: DamageKind::Shock,
                owner,
                knockback: 9.5,
                ignores_armor: true,
                breaks_boss_ward: true,
            });
            self.break_cracked_walls_in_radius(pos, rad);
            self.pending_events.push(SimEvent::Explosion {
                x: pos.x,
                y: pos.y,
                radius: rad,
                element: Element::Shock,
            });
            self.shake_intensity = self.shake_intensity.max(0.75);
        }
    }

}
