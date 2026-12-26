use wizzed_proto::{
    public_id_for_account, CompactTileMap, CompactWorldSnapshot, EnemyKind, EnemySnapshot,
    EntityId, GamePhase, PlayerId, PlayerSnapshot, ProjectileSnapshot, PropKind, PropSnapshot,
    RelicKind, SimEvent, SingularitySnapshot, SpawnTelegraph, TileKind, TileMapSnapshot,
    TileOverlayKind, WorldSnapshot,
};
use glam::Vec2;

use crate::dungeon::DungeonMap;

use super::tables::PLAYER_HEAL_COOLDOWN;
use super::World;

impl World {
    // -------------------------------------------------------------------------
    // Snapshot & ASCII Debug Renderer
    // -------------------------------------------------------------------------
    /// Produce a snapshot AND drain `pending_events` (intended for headless inspection/tests).
    pub fn snapshot(&mut self) -> WorldSnapshot {
        let events = std::mem::take(&mut self.pending_events);
        self.build_snapshot(events)
    }

    /// Encode base tiles directly into RLE without cloning the full `10,800`-tile array.
    pub fn rle_encode_tiles(&self) -> Vec<(u8, u16)> {
        CompactWorldSnapshot::rle_encode_tiles(&self.map.tiles)
    }

    /// Current base-tile revision number (for server-side RLE caching).
    #[inline]
    pub fn map_tiles_rev(&self) -> u32 {
        self.map.tiles_rev
    }

    /// True when the world is currently in the Camp Hub lobby.
    #[inline]
    pub fn is_hub(&self) -> bool {
        matches!(self.phase, GamePhase::Hub)
    }

    /// Number of currently connected players in this world.
    #[inline]
    pub fn player_count(&self) -> usize {
        self.players.len()
    }

    /// Build a wire-ready `CompactWorldSnapshot` directly from `&mut World` (drains `pending_events`),
    /// avoiding per-tick `tiles`/`overlays` clones & full-grid overlay scans, and strictly FoW-culling
    /// both undiscovered `rooms` and overlays inside undiscovered rooms!
    pub fn snapshot_compact(&mut self, include_tiles: bool) -> CompactWorldSnapshot {
        let events = std::mem::take(&mut self.pending_events);
        let tiles_rle = if include_tiles {
            Some(CompactWorldSnapshot::rle_encode_tiles(&self.map.tiles))
        } else {
            None
        };
        let w = self.map.width as usize;
        let mut overlays_sparse = Vec::with_capacity(self.map.active_overlays.len());
        for &idx in &self.map.active_overlays {
            if let Some(&ov) = self.map.overlays.get(idx) {
                if ov != TileOverlayKind::None && w > 0 {
                    let tx = (idx % w) as f32 + 0.5;
                    let ty = (idx / w) as f32 + 0.5;
                    if self.is_pos_visible_in_snapshot(Vec2::new(tx, ty)) {
                        overlays_sparse.push((idx as u16, ov as u8));
                    }
                }
            }
        }
        let rooms = if matches!(self.phase, GamePhase::Hub) {
            self.map.rooms.clone()
        } else {
            self.map
                .rooms
                .iter()
                .filter(|r| r.discovered)
                .cloned()
                .collect()
        };

        CompactWorldSnapshot {
            tick: self.tick,
            time: self.time,
            friendly_fire: self.friendly_fire,
            paused: self.paused,
            phase: self.phase.clone(),
            map: CompactTileMap {
                width: self.map.width,
                height: self.map.height,
                tiles_rev: self.map.tiles_rev,
                biome: self.map.biome,
                biome_seed: self.map.biome_seed,
                tiles_rle,
                overlays_sparse,
                rooms,
                active_room_id: self.active_room_id,
            },
            players: self
                .players
                .iter()
                .map(|p| PlayerSnapshot {
                    id: p.id,
                    public_id: public_id_for_account(&p.account_id),
                    name: p.name.clone(),
                    last_acked_seq: p.last_acked_seq,
                    x: p.pos.x,
                    y: p.pos.y,
                    vx: p.vel.x,
                    vy: p.vel.y,
                    aim_x: p.aim.x,
                    aim_y: p.aim.y,
                    hp: p.hp,
                    max_hp: p.max_hp,
                    alive: p.alive,
                    second_wind_ready: p.second_wind_ready,
                    robe: p.robe,
                    hat: p.hat,
                    relics: p.relics.clone(),
                    queue: p.queue.clone(),
                    status_wet: p.status_wet,
                    status_burn: p.status_burn,
                    status_frozen: p.status_frozen,
                    self_frozen: p.self_frozen,
                    ward_element: p.ward_element,
                    ward_hp: p.ward_hp,
                    channeling: p.channeling,
                    anim_frame: ((p.anim_time as u32) % 4) as u8,
                    facing_left: p.facing_left,
                    hit_flash: p.hit_flash,
                    heal_cd: p.heal_cd,
                    heal_max_cd: PLAYER_HEAL_COOLDOWN,
                    speed_boost: p.speed_boost_timer > 0.0,
                    invuln_timer: p.invuln_timer,
                })
                .collect(),
            enemies: self
                .enemies
                .iter()
                .filter(|e| self.is_pos_visible_in_snapshot(e.pos))
                .map(|e| EnemySnapshot {
                    id: e.id,
                    kind: e.kind,
                    x: e.pos.x,
                    y: e.pos.y,
                    vx: e.vel.x,
                    vy: e.vel.y,
                    facing_x: e.facing.x,
                    facing_y: e.facing.y,
                    hp: e.hp,
                    max_hp: e.max_hp,
                    radius: e.radius,
                    ward_active: e.ward_active,
                    ward_hp: e.ward_hp,
                    boss_phase: e.boss_phase,
                    status_wet: e.status_wet,
                    status_burn: e.status_burn,
                    status_frozen: e.status_frozen,
                    channeling_raise: e.channeling_raise,
                    hit_flash: e.hit_flash,
                    anim_frame: ((e.anim_time as u32) % 4) as u8,
                    melee_windup: e.melee_windup,
                })
                .collect(),
            props: self
                .props
                .iter()
                .filter(|p| self.is_pos_visible_in_snapshot(p.pos))
                .map(|p| PropSnapshot {
                    id: p.id,
                    kind: p.kind,
                    x: p.pos.x,
                    y: p.pos.y,
                    vx: p.vel.x,
                    vy: p.vel.y,
                    radius: p.radius,
                    hp: p.hp,
                    max_hp: p.max_hp,
                    heat: p.heat,
                    charge: p.charge,
                    angle: p.angle,
                    active: p.active,
                    owner: p.owner,
                    relic_kind: p.relic_kind,
                    vine_bound: p.vine_bound,
                    anchor_x: p.anchor_pos.map(|a| a.x).unwrap_or(0.0),
                    anchor_y: p.anchor_pos.map(|a| a.y).unwrap_or(0.0),
                })
                .collect(),
            projectiles: self
                .projectiles
                .iter()
                .map(|p| ProjectileSnapshot {
                    id: p.id,
                    kind: p.kind,
                    x: p.pos.x,
                    y: p.pos.y,
                    vx: p.vel.x,
                    vy: p.vel.y,
                    radius: p.radius,
                    ttl: p.ttl,
                    owner: p.owner,
                })
                .collect(),
            beams: self
                .active_beams
                .iter()
                .map(|b| b.segment.clone())
                .chain(self.transient_beams.iter().map(|(seg, _)| seg.clone()))
                .collect(),
            singularities: self
                .singularities
                .iter()
                .map(|s| SingularitySnapshot {
                    id: s.id,
                    x: s.pos.x,
                    y: s.pos.y,
                    radius: s.radius,
                    ttl: s.ttl,
                })
                .collect(),
            spawn_telegraphs: self
                .active_telegraphs
                .iter()
                .filter(|t| self.is_pos_visible_in_snapshot(t.pos))
                .map(|t| SpawnTelegraph {
                    x: t.pos.x,
                    y: t.pos.y,
                    progress: (t.elapsed / t.duration.max(0.001)).clamp(0.0, 1.0),
                    is_boss: t.is_boss,
                })
                .collect(),
            floating_texts: self.floating_texts.clone(),
            events,
            summon_progress: self.summon_progress,
            players_on_summon: self.players_on_summon,
            hitstop_secs: self.hitstop_secs,
            shake_intensity: self.shake_intensity,
        }
    }

    /// Discard accumulated `pending_events` when no clients are connected so stale SFX/VFX never pile up.
    pub fn discard_pending_events(&mut self) {
        self.pending_events.clear();
    }

    /// Produce a read-only snapshot without draining `pending_events` (safe for hot-join & inspection).
    pub fn snapshot_readonly(&self) -> WorldSnapshot {
        self.build_snapshot(Vec::new())
    }

    /// Anti-peek server-side culling: entities/props/telegraphs inside undiscovered rooms
    /// are omitted from wire snapshots; entities on connecting trails are visible within 5.5 tiles
    /// of any alive player. Everything is visible in the Hub.
    fn is_pos_visible_in_snapshot(&self, pos: Vec2) -> bool {
        if matches!(self.phase, GamePhase::Hub) {
            return true;
        }
        if let Some(rid) = self.map.room_at(pos.x, pos.y) {
            return self
                .map
                .rooms
                .iter()
                .any(|r| r.id == rid && r.discovered);
        }
        let max_sq = 5.5_f32 * 5.5_f32;
        self.players
            .iter()
            .any(|p| p.alive && p.pos.distance_squared(pos) <= max_sq)
    }

    pub(super) fn build_snapshot(&self, events: Vec<SimEvent>) -> WorldSnapshot {
        WorldSnapshot {
            tick: self.tick,
            time: self.time,
            friendly_fire: self.friendly_fire,
            paused: self.paused,
            phase: self.phase.clone(),
            map: TileMapSnapshot {
                width: self.map.width,
                height: self.map.height,
                tiles_rev: self.map.tiles_rev,
                biome: self.map.biome,
                biome_seed: self.map.biome_seed,
                tiles: self.map.tiles.clone(),
                overlays: self.map.overlays.clone(),
                rooms: self.map.rooms.clone(),
                active_room_id: self.active_room_id,
            },
            players: self
                .players
                .iter()
                .map(|p| PlayerSnapshot {
                    id: p.id,
                    public_id: public_id_for_account(&p.account_id),
                    name: p.name.clone(),
                    last_acked_seq: p.last_acked_seq,
                    x: p.pos.x,
                    y: p.pos.y,
                    vx: p.vel.x,
                    vy: p.vel.y,
                    aim_x: p.aim.x,
                    aim_y: p.aim.y,
                    hp: p.hp,
                    max_hp: p.max_hp,
                    alive: p.alive,
                    second_wind_ready: p.second_wind_ready,
                    robe: p.robe,
                    hat: p.hat,
                    relics: p.relics.clone(),
                    queue: p.queue.clone(),
                    status_wet: p.status_wet,
                    status_burn: p.status_burn,
                    status_frozen: p.status_frozen,
                    self_frozen: p.self_frozen,
                    ward_element: p.ward_element,
                    ward_hp: p.ward_hp,
                    channeling: p.channeling,
                    anim_frame: ((p.anim_time as u32) % 4) as u8,
                    facing_left: p.facing_left,
                    hit_flash: p.hit_flash,
                    heal_cd: p.heal_cd,
                    heal_max_cd: PLAYER_HEAL_COOLDOWN,
                    speed_boost: p.speed_boost_timer > 0.0,
                    invuln_timer: p.invuln_timer,
                })
                .collect(),
            enemies: self
                .enemies
                .iter()
                .filter(|e| self.is_pos_visible_in_snapshot(e.pos))
                .map(|e| EnemySnapshot {
                    id: e.id,
                    kind: e.kind,
                    x: e.pos.x,
                    y: e.pos.y,
                    vx: e.vel.x,
                    vy: e.vel.y,
                    facing_x: e.facing.x,
                    facing_y: e.facing.y,
                    hp: e.hp,
                    max_hp: e.max_hp,
                    radius: e.radius,
                    ward_active: e.ward_active,
                    ward_hp: e.ward_hp,
                    boss_phase: e.boss_phase,
                    status_wet: e.status_wet,
                    status_burn: e.status_burn,
                    status_frozen: e.status_frozen,
                    channeling_raise: e.channeling_raise,
                    hit_flash: e.hit_flash,
                    anim_frame: ((e.anim_time as u32) % 4) as u8,
                    melee_windup: e.melee_windup,
                })
                .collect(),
            props: self
                .props
                .iter()
                .filter(|p| self.is_pos_visible_in_snapshot(p.pos))
                .map(|p| PropSnapshot {
                    id: p.id,
                    kind: p.kind,
                    x: p.pos.x,
                    y: p.pos.y,
                    vx: p.vel.x,
                    vy: p.vel.y,
                    radius: p.radius,
                    hp: p.hp,
                    max_hp: p.max_hp,
                    heat: p.heat,
                    charge: p.charge,
                    angle: p.angle,
                    active: p.active,
                    owner: p.owner,
                    relic_kind: p.relic_kind,
                    vine_bound: p.vine_bound,
                    anchor_x: p.anchor_pos.map(|a| a.x).unwrap_or(0.0),
                    anchor_y: p.anchor_pos.map(|a| a.y).unwrap_or(0.0),
                })
                .collect(),
            projectiles: self
                .projectiles
                .iter()
                .map(|p| ProjectileSnapshot {
                    id: p.id,
                    kind: p.kind,
                    x: p.pos.x,
                    y: p.pos.y,
                    vx: p.vel.x,
                    vy: p.vel.y,
                    radius: p.radius,
                    ttl: p.ttl,
                    owner: p.owner,
                })
                .collect(),
            beams: self
                .active_beams
                .iter()
                .map(|b| b.segment.clone())
                .chain(self.transient_beams.iter().map(|(seg, _)| seg.clone()))
                .collect(),
            singularities: self
                .singularities
                .iter()
                .map(|s| SingularitySnapshot {
                    id: s.id,
                    x: s.pos.x,
                    y: s.pos.y,
                    radius: s.radius,
                    ttl: s.ttl,
                })
                .collect(),
            spawn_telegraphs: self
                .active_telegraphs
                .iter()
                .filter(|t| self.is_pos_visible_in_snapshot(t.pos))
                .map(|t| SpawnTelegraph {
                    x: t.pos.x,
                    y: t.pos.y,
                    progress: (t.elapsed / t.duration.max(0.001)).clamp(0.0, 1.0),
                    is_boss: t.is_boss,
                })
                .collect(),
            floating_texts: self.floating_texts.clone(),
            events,
            summon_progress: self.summon_progress,
            players_on_summon: self.players_on_summon,
            hitstop_secs: self.hitstop_secs,
            shake_intensity: self.shake_intensity,
        }
    }

    pub fn render_ascii(&self) -> String {
        let w = self.map.width as usize;
        let h = self.map.height as usize;
        let mut grid = vec![vec![' '; w]; h];

        for y in 0..h {
            for x in 0..w {
                let tile = self.map.tile(x as i32, y as i32);
                let ov = self.map.overlay(x as i32, y as i32);
                let ch = match tile {
                    TileKind::Void => ' ',
                    TileKind::Wall => '#',
                    TileKind::CrackedWall => '%',
                    TileKind::Water => '~',
                    TileKind::Pit => 'O',
                    TileKind::DoorOpen => '.',
                    TileKind::PortcullisClosed => '=',
                    TileKind::PortcullisOpen => '-',
                    TileKind::PressurePlate => '_',
                    TileKind::SummonCircle => '@',
                    TileKind::PrismPedestal => '^',
                    TileKind::RelicPedestal => '$',
                    TileKind::CursedAltar => '&',
                    TileKind::BeamSensor => '*',
                    TileKind::RockOutcrop => 'R',
                    TileKind::InteriorTree => 'Y',
                    TileKind::Floor => '.',
                };
                grid[y][x] = if matches!(tile, TileKind::Floor | TileKind::Water) && ov != TileOverlayKind::None {
                    match ov {
                        TileOverlayKind::Ice => 'i',
                        TileOverlayKind::Fire => 'f',
                        TileOverlayKind::Oil => 'o',
                        TileOverlayKind::Steam => 's',
                        TileOverlayKind::Electrified => 'z',
                        TileOverlayKind::GlassShards => ':',
                        TileOverlayKind::Vines => 'v',
                        TileOverlayKind::Web => 'w',
                        TileOverlayKind::None => ch,
                    }
                } else {
                    ch
                };
            }
        }

        for prop in &self.props {
            let x = prop.pos.x.floor() as isize;
            let y = prop.pos.y.floor() as isize;
            if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                grid[y as usize][x as usize] = match prop.kind {
                    PropKind::StoneBoulder => 'B',
                    PropKind::OilCask => 'C',
                    PropKind::GlassPrism => 'P',
                    PropKind::BonePile => 'b',
                    PropKind::ShieldMonolith | PropKind::ShieldDome => 'S',
                    PropKind::MagmaMine => 'm',
                    PropKind::TeslaTurret => 'T',
                    PropKind::MoltenBell => 'M',
                    PropKind::IceWall => 'I',
                    PropKind::Brazier => 't',
                    PropKind::Campfire => 'c',
                    PropKind::LanternPost => 'l',
                    PropKind::ConduitGrate => 'g',
                    PropKind::RelicPickup => 'R',
                    PropKind::CursedAltarProp => '&',
                };
            }
        }

        for e in &self.enemies {
            let x = e.pos.x.floor() as isize;
            let y = e.pos.y.floor() as isize;
            if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                grid[y as usize][x as usize] = match e.kind {
                    EnemyKind::Skeleton => 'e',
                    EnemyKind::Necromancer => 'N',
                    EnemyKind::OilGoblin => 'G',
                    EnemyKind::DreadKnight => 'K',
                    EnemyKind::FrostWraith => 'W',
                    EnemyKind::ReliquaryLich => 'L',
                    EnemyKind::TrainingDummy => 'D',
                    EnemyKind::FriendlySkull => 'a',
                };
            }
        }

        for (i, p) in self.players.iter().enumerate() {
            let x = p.pos.x.floor() as isize;
            let y = p.pos.y.floor() as isize;
            if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                grid[y as usize][x as usize] = if p.alive {
                    char::from_digit(((i % 9) + 1) as u32, 10).unwrap_or('P')
                } else {
                    'X'
                };
            }
        }

        let mut out = String::with_capacity((w + 1) * h);
        for row in grid {
            for c in row {
                out.push(c);
            }
            out.push('\n');
        }
        out
    }

    pub fn map(&self) -> &DungeonMap {
        &self.map
    }

    // Helper for deterministic test setup & scripted headless demos
    pub fn debug_teleport_player(&mut self, id: PlayerId, x: f32, y: f32) {
        if let Some(p) = self.players.iter_mut().find(|p| p.id == id) {
            p.pos = Vec2::new(x, y);
            p.vel = Vec2::ZERO;
        }
    }

    pub fn debug_set_tile(&mut self, x: u16, y: u16, kind: TileKind) {
        self.map.set_tile(x, y, kind);
        self.flow_timer = 0.0;
    }

    pub fn debug_set_overlay(&mut self, x: u16, y: u16, kind: TileOverlayKind, ttl: f32) {
        self.map.set_overlay(x, y, kind, ttl);
    }

    pub fn debug_clear_enemies(&mut self) {
        self.enemies.clear();
        self.pending_room_spawns.clear();
        self.active_telegraphs.clear();
    }

    pub fn debug_spawn_enemy(&mut self, kind: EnemyKind, x: f32, y: f32) -> EntityId {
        let id = self.alloc_entity_id();
        let room_id = self.map.room_at(x, y).unwrap_or(0);
        let mut e = Self::make_enemy(
            id,
            kind,
            Vec2::new(x, y),
            room_id,
            self.current_floor.max(1),
            self.players.len().max(1),
        );
        e.activated = true;
        self.enemies.push(e);
        id
    }

    pub fn debug_spawn_prop(&mut self, kind: PropKind, x: f32, y: f32) -> EntityId {
        let id = self.alloc_entity_id();
        self.props.push(Self::make_prop(id, kind, Vec2::new(x, y), None, None, None));
        id
    }

    pub fn debug_grant_relic(&mut self, id: PlayerId, relic: RelicKind) {
        if let Some(p) = self.players.iter_mut().find(|p| p.id == id) {
            if !p.relics.contains(&relic) {
                p.relics.push(relic);
            }
        }
    }

    pub fn debug_set_player_hp(&mut self, id: PlayerId, hp: f32) {
        if let Some(p) = self.players.iter_mut().find(|p| p.id == id) {
            p.hp = hp.clamp(1.0, p.max_hp);
        }
    }
}
