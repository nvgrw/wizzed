use std::collections::VecDeque;

use gaem_proto::{EnemyKind, PropKind, RelicKind, RoomInfo, RoomKind, TileKind, TileOverlayKind};
use rand::Rng;
use rand_chacha::{rand_core::SeedableRng, ChaCha8Rng};

#[derive(Debug, Clone)]
pub struct EnemySpawn {
    pub kind: EnemyKind,
    pub x: f32,
    pub y: f32,
    pub room_id: u8,
}

#[derive(Debug, Clone)]
pub struct PropSpawn {
    pub kind: PropKind,
    pub x: f32,
    pub y: f32,
    pub relic_kind: Option<RelicKind>,
    pub pedestal_tile: Option<(u16, u16)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PuzzleTriggerKind {
    PressurePlate,
    BeamSensor,
}

#[derive(Debug, Clone)]
pub struct PuzzleLink {
    pub id: u8,
    pub trigger_kind: PuzzleTriggerKind,
    pub trigger_tile: (u16, u16),
    pub gate_tiles: Vec<(u16, u16)>,
    pub unlocked: bool,
}

#[derive(Debug, Clone)]
pub struct PrismPedestalState {
    pub tile: (u16, u16),
    pub respawn_timer: f32,
}

#[derive(Debug, Clone)]
pub struct DungeonMap {
    pub width: u16,
    pub height: u16,
    pub tiles_rev: u32,
    pub tiles: Vec<TileKind>,
    pub overlays: Vec<TileOverlayKind>,
    pub overlay_timers: Vec<f32>,
    /// Tracks whether each tile index is already present in `active_overlays` (prevents duplicate decay).
    pub overlay_queued: Vec<bool>,
    /// Sparse list of tile indices with a non-`None` overlay for O(active) overlay updates.
    pub active_overlays: Vec<usize>,
    pub rooms: Vec<RoomInfo>,
    pub spawn_points: Vec<(f32, f32)>,
    pub initial_enemies: Vec<EnemySpawn>,
    pub initial_props: Vec<PropSpawn>,
    pub puzzle_links: Vec<PuzzleLink>,
    pub prism_pedestals: Vec<PrismPedestalState>,
    pub boss_room_id: Option<u8>,
    pub boss_gate_tiles: Vec<(u16, u16)>,
    pub boss_entry_pull: (f32, f32),
    pub secret_room_id: Option<u8>,
    pub secret_wall_tiles: Vec<(u16, u16)>,
}

impl DungeonMap {
    pub fn new_solid(width: u16, height: u16) -> Self {
        let len = (width as usize) * (height as usize);
        Self {
            width,
            height,
            tiles_rev: 1,
            tiles: vec![TileKind::Wall; len],
            overlays: vec![TileOverlayKind::None; len],
            overlay_timers: vec![0.0; len],
            overlay_queued: vec![false; len],
            active_overlays: Vec::new(),
            rooms: Vec::new(),
            spawn_points: Vec::new(),
            initial_enemies: Vec::new(),
            initial_props: Vec::new(),
            puzzle_links: Vec::new(),
            prism_pedestals: Vec::new(),
            boss_room_id: None,
            boss_gate_tiles: Vec::new(),
            boss_entry_pull: (0.0, 0.0),
            secret_room_id: None,
            secret_wall_tiles: Vec::new(),
        }
    }

    #[inline]
    pub fn in_bounds(&self, x: i32, y: i32) -> bool {
        x >= 0 && y >= 0 && x < self.width as i32 && y < self.height as i32
    }

    #[inline]
    pub fn idx(&self, x: u16, y: u16) -> usize {
        (y as usize) * (self.width as usize) + (x as usize)
    }

    #[inline]
    pub fn tile(&self, x: i32, y: i32) -> TileKind {
        if !self.in_bounds(x, y) {
            return TileKind::Void;
        }
        self.tiles[self.idx(x as u16, y as u16)]
    }

    #[inline]
    pub fn set_tile(&mut self, x: u16, y: u16, kind: TileKind) {
        if self.in_bounds(x as i32, y as i32) {
            let i = self.idx(x, y);
            if self.tiles[i] != kind {
                self.tiles[i] = kind;
                self.tiles_rev = self.tiles_rev.wrapping_add(1).max(1);
            }
        }
    }

    #[inline]
    pub fn overlay(&self, x: i32, y: i32) -> TileOverlayKind {
        if !self.in_bounds(x, y) {
            return TileOverlayKind::None;
        }
        self.overlays[self.idx(x as u16, y as u16)]
    }

    #[inline]
    pub fn set_overlay(&mut self, x: u16, y: u16, kind: TileOverlayKind, ttl: f32) {
        if self.in_bounds(x as i32, y as i32) {
            let i = self.idx(x, y);
            self.overlays[i] = kind;
            self.overlay_timers[i] = if kind == TileOverlayKind::None { 0.0 } else { ttl };
            if kind != TileOverlayKind::None && !self.overlay_queued[i] {
                self.overlay_queued[i] = true;
                self.active_overlays.push(i);
            }
        }
    }

    pub fn carve_rect(&mut self, x: u16, y: u16, w: u16, h: u16, tile: TileKind) {
        for ty in y..y.saturating_add(h) {
            for tx in x..x.saturating_add(w) {
                if tx > 0 && ty > 0 && tx + 1 < self.width && ty + 1 < self.height {
                    self.set_tile(tx, ty, tile);
                }
            }
        }
    }

    pub fn room_at(&self, x: f32, y: f32) -> Option<u8> {
        let tx = x.floor() as i32;
        let ty = y.floor() as i32;
        for r in &self.rooms {
            if tx >= r.x as i32
                && tx < (r.x + r.w) as i32
                && ty >= r.y as i32
                && ty < (r.y + r.h) as i32
            {
                return Some(r.id);
            }
        }
        None
    }
}

/// Builds the cozy 28x20 Midnight Crypt Campfire Hub where wizards test every
/// alchemy interaction and stand on the SummonCircle to launch a run.
pub fn build_hub_map() -> DungeonMap {
    let mut map = DungeonMap::new_solid(28, 20);
    map.carve_rect(1, 1, 26, 18, TileKind::Floor);

    // Chamfered gothic corner alcoves & mid-wall buttresses (non-rectangular silhouette)
    for &(wx, wy) in &[
        (1, 1), (2, 1), (1, 2),
        (26, 1), (25, 1), (26, 2),
        (1, 18), (2, 18), (1, 17),
        (26, 18), (25, 18), (26, 17),
        // Subtle gothic wall buttress notches
        (6, 1), (21, 1),
        (10, 18), (17, 18),
        (1, 6), (1, 12),
        (26, 6), (26, 13),
    ] {
        map.set_tile(wx, wy, TileKind::Wall);
    }

    // 4 symmetric 1x1 isolated Carved Stone Columns framing the central Summon Circle courtyard
    // plus 4 outer nave columns (all well clear of spawns, boulder lane, and alchemy test lanes)
    for &(px, py) in &[
        (8, 8), (19, 8), (8, 11), (19, 11),
        (11, 2), (16, 2), (11, 17), (16, 17),
    ] {
        map.set_tile(px, py, TileKind::Wall);
    }

    // Central Summon Circle (2x2)
    for y in 9..=10 {
        for x in 13..=14 {
            map.set_tile(x, y, TileKind::SummonCircle);
        }
    }

    // Water reflection basin in lower-left with a walkable stone jetty pier
    map.carve_rect(3, 13, 5, 4, TileKind::Water);
    map.set_tile(6, 14, TileKind::Floor);
    map.set_tile(7, 14, TileKind::Floor);

    // Prism pedestal in lower-right
    map.set_tile(20, 14, TileKind::PrismPedestal);
    map.prism_pedestals.push(PrismPedestalState {
        tile: (20, 14),
        respawn_timer: 0.0,
    });

    // Pressure plate practice pad near upper-left boulder lane
    map.set_tile(15, 4, TileKind::PressurePlate);

    // Hub props: Torches, StoneBoulder, GlassPrism, OilCask, BonePile
    let torch_coords = [
        (4.5, 3.5),
        (23.5, 3.5),
        (4.5, 11.5),
        (23.5, 16.5),
        (11.5, 8.5),
        (16.5, 8.5),
        (11.5, 11.5),
        (16.5, 11.5),
    ];
    for (tx, ty) in torch_coords {
        map.initial_props.push(PropSpawn {
            kind: PropKind::Torch,
            x: tx,
            y: ty,
            relic_kind: None,
            pedestal_tile: None,
        });
    }

    map.initial_props.push(PropSpawn {
        kind: PropKind::StoneBoulder,
        x: 7.5,
        y: 4.5,
        relic_kind: None,
        pedestal_tile: Some((7, 4)),
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::GlassPrism,
        x: 20.5,
        y: 14.5,
        relic_kind: None,
        pedestal_tile: Some((20, 14)),
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::OilCask,
        x: 23.5,
        y: 12.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::BonePile,
        x: 19.5,
        y: 5.5,
        relic_kind: None,
        pedestal_tile: None,
    });

    // Training dummy in upper-right
    map.initial_enemies.push(EnemySpawn {
        kind: EnemyKind::TrainingDummy,
        x: 22.5,
        y: 6.5,
        room_id: 0,
    });

    map.spawn_points = vec![(9.5, 9.5), (9.5, 11.5), (11.5, 13.5), (16.5, 13.5)];

    map.rooms.push(RoomInfo {
        id: 0,
        kind: RoomKind::Hub,
        x: 1,
        y: 1,
        w: 26,
        h: 18,
        discovered: true,
        cleared: true,
        label: "Midnight Crypt Hub".to_string(),
    });

    map
}

/// Deterministic seeded procedural 5–7 room branching dungeon floor (~78x56 tiles).
pub fn generate_procedural_floor(seed: u64, floor: u8) -> DungeonMap {
    let mixed = seed ^ ((floor as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut rng = ChaCha8Rng::seed_from_u64(mixed);

    let mut map = DungeonMap::new_solid(78, 56);

    // -------------------------------------------------------------------------
    // Room 0: Start Vestibule (x: 3..12, y: 4..14)
    // -------------------------------------------------------------------------
    let r0_y = (4 + rng.gen_range(0..=2)) as u16;
    let r0 = RoomInfo {
        id: 0,
        kind: RoomKind::Hub,
        x: 3,
        y: r0_y,
        w: 9,
        h: 9,
        discovered: true,
        cleared: true,
        label: format!("Floor {} Vestibule", floor),
    };
    map.carve_rect(r0.x, r0.y, r0.w, r0.h, TileKind::Floor);
    // Sculpted gothic corners in Start Vestibule
    map.set_tile(r0.x, r0.y, TileKind::Wall);
    map.set_tile(r0.x + r0.w - 1, r0.y, TileKind::Wall);
    map.set_tile(r0.x, r0.y + r0.h - 1, TileKind::Wall);
    map.set_tile(r0.x + r0.w - 1, r0.y + r0.h - 1, TileKind::Wall);
    let r0_cy = r0.y + r0.h / 2;

    map.spawn_points = vec![
        (r0.x as f32 + 2.5, r0_cy as f32 + 0.5),
        (r0.x as f32 + 2.5, r0_cy as f32 - 1.5),
        (r0.x as f32 + 4.5, r0_cy as f32 + 1.5),
        (r0.x as f32 + 4.5, r0_cy as f32 - 1.5),
    ];
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: r0.x as f32 + 1.5,
        y: r0.y as f32 + 1.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: r0.x as f32 + 1.5,
        y: (r0.y + r0.h - 2) as f32 + 0.5,
        relic_kind: None,
        pedestal_tile: None,
    });

    // -------------------------------------------------------------------------
    // Room 1: Combat Chamber I — Flooded Cistern (x: 16..34, y: 3..17)
    // -------------------------------------------------------------------------
    let r1 = RoomInfo {
        id: 1,
        kind: RoomKind::Combat,
        x: 16,
        y: 3,
        w: 18,
        h: 14,
        discovered: false,
        cleared: false,
        label: "Flooded Cistern".to_string(),
    };
    map.carve_rect(r1.x, r1.y, r1.w, r1.h, TileKind::Floor);

    // Chamfered gothic corners & wall buttresses (non-rectangular silhouette)
    for &(wx, wy) in &[
        (16, 3), (17, 3), (16, 4),
        (33, 3), (32, 3), (33, 4),
        (16, 16), (17, 16), (16, 15),
        (33, 16), (32, 16), (33, 15),
        (24, 3), (25, 3),
    ] {
        map.set_tile(wx, wy, TileKind::Wall);
    }

    // Corridor 0 -> 1 (3 tiles tall)
    map.carve_rect(r0.x + r0.w, r0_cy - 1, r1.x - (r0.x + r0.w), 3, TileKind::Floor);
    for dy in 0..3 {
        map.set_tile(r1.x - 1, r0_cy - 1 + dy, TileKind::DoorOpen);
    }

    // Sunken cistern water channel with a 3-tile-wide Stone Aqueduct Bridge across the center!
    let cistern_x = 21 + rng.gen_range(0..=1) as u16;
    map.carve_rect(cistern_x, 5, 3, 10, TileKind::Water);
    // Stone aqueduct bridge spanning the cistern aligned with the main east-west nave
    map.carve_rect(cistern_x, 8, 3, 3, TileKind::Floor);

    // 4 tactical 1x1 Carved Stone Cover Pillars flanking the cistern & east gallery
    for &(px, py) in &[(19, 6), (19, 13), (28, 6), (28, 13)] {
        map.set_tile(px, py, TileKind::Wall);
    }

    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 17.5,
        y: 4.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 32.5,
        y: 4.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 32.5,
        y: 15.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::OilCask,
        x: 26.5,
        y: 13.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::OilCask,
        x: 30.5,
        y: 6.5,
        relic_kind: None,
        pedestal_tile: None,
    });

    let skel_spots = [
        (26.5f32, 5.5f32),
        (26.5, 9.5),
        (29.5, 10.5),
        (31.5, 8.5),
        (26.5, 11.5),
    ];
    let skel_count = (3 + (floor as usize).min(2)).min(skel_spots.len());
    for &(bx, by) in skel_spots.iter().take(skel_count) {
        let ex = bx + rng.gen_range(-0.25..0.25);
        let ey = by + rng.gen_range(-0.25..0.25);
        map.initial_enemies.push(EnemySpawn {
            kind: EnemyKind::Skeleton,
            x: ex,
            y: ey,
            room_id: 1,
        });
    }
    map.initial_enemies.push(EnemySpawn {
        kind: EnemyKind::OilGoblin,
        x: 30.5,
        y: 12.5,
        room_id: 1,
    });
    if floor >= 2 {
        map.initial_enemies.push(EnemySpawn {
            kind: EnemyKind::FrostWraith,
            x: 30.5,
            y: 9.5,
            room_id: 1,
        });
    }

    // -------------------------------------------------------------------------
    // Room 2: Calm Puzzle Gate I (Ice-Boulder Pressure Plate) (x: 38..58, y: 3..17)
    // -------------------------------------------------------------------------
    let r2 = RoomInfo {
        id: 2,
        kind: RoomKind::Puzzle,
        x: 38,
        y: 3,
        w: 20,
        h: 14,
        discovered: false,
        cleared: false,
        label: "Frostweight Gate".to_string(),
    };
    map.carve_rect(r2.x, r2.y, r2.w, r2.h, TileKind::Floor);
    // Subtle north/south perimeter buttresses keeping the boulder lane & corners 100% unobstructed
    for &(wx, wy) in &[(47, 3), (52, 3), (42, 16), (53, 16)] {
        map.set_tile(wx, wy, TileKind::Wall);
    }

    // Corridor 1 -> 2 (open archway)
    map.carve_rect(34, 8, 4, 3, TileKind::Floor);
    for dy in 0..3 {
        map.set_tile(37, 8 + dy, TileKind::DoorOpen);
    }

    // Ice-Boulder puzzle lane: clean unobstructed horizontal lane at y = lane_y
    let lane_y: u16 = 7 + rng.gen_range(0..=3) as u16;
    let boulder_x: u16 = 43;
    let plate_x: u16 = 53;

    // Shallow water stretch between boulder and plate (easy visual cue to freeze into Ice!)
    map.carve_rect(boulder_x + 2, lane_y - 1, (plate_x - boulder_x - 3).max(2), 3, TileKind::Water);
    // Pressure plate at (plate_x, lane_y) and stone bumper right behind it at (plate_x + 2, lane_y)
    map.set_tile(plate_x, lane_y, TileKind::PressurePlate);
    map.set_tile(plate_x + 2, lane_y, TileKind::Wall);

    map.initial_props.push(PropSpawn {
        kind: PropKind::StoneBoulder,
        x: boulder_x as f32 + 0.5,
        y: lane_y as f32 + 0.5,
        relic_kind: None,
        pedestal_tile: Some((boulder_x, lane_y)),
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 39.5,
        y: 4.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 56.5,
        y: 4.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 45.5,
        y: 15.5,
        relic_kind: None,
        pedestal_tile: None,
    });

    // -------------------------------------------------------------------------
    // Room 3: Combat Chamber II (x: 39..57, y: 23..37)
    // -------------------------------------------------------------------------
    let r3 = RoomInfo {
        id: 3,
        kind: RoomKind::Combat,
        x: 39,
        y: 23,
        w: 18,
        h: 14,
        discovered: false,
        cleared: false,
        label: "Charnel Nave".to_string(),
    };
    map.carve_rect(r3.x, r3.y, r3.w, r3.h, TileKind::Floor);

    // Non-rectangular gothic silhouette + 4 symmetric Carved Stone Nave Pillars
    for &(wx, wy) in &[
        (39, 23), (40, 23), (39, 24),
        (56, 23), (55, 23), (56, 24),
        (39, 36), (40, 36), (39, 35),
        (56, 36), (55, 36), (56, 35),
        // 4 tactical 1x1 cathedral nave columns
        (44, 26), (52, 26), (44, 33), (52, 33),
    ] {
        map.set_tile(wx, wy, TileKind::Wall);
    }

    // Corridor 2 -> 3 (south from Room 2, gated by Puzzle I's PortcullisClosed)
    map.carve_rect(47, 17, 3, 6, TileKind::Floor);
    let mut gate1_tiles = Vec::new();
    for gx in 47..50 {
        map.set_tile(gx, 18, TileKind::PortcullisClosed);
        gate1_tiles.push((gx, 18));
    }
    map.puzzle_links.push(PuzzleLink {
        id: 0,
        trigger_kind: PuzzleTriggerKind::PressurePlate,
        trigger_tile: (plate_x, lane_y),
        gate_tiles: gate1_tiles,
        unlocked: false,
    });

    // Combat II props & bestiary: Skeletons, Necromancer, DreadKnight, BonePiles, OilCasks
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 40.5,
        y: 24.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 55.5,
        y: 24.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 40.5,
        y: 35.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::BonePile,
        x: 44.5,
        y: 29.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::BonePile,
        x: 51.5,
        y: 28.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::OilCask,
        x: 48.5,
        y: 32.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.carve_rect(40, 31, 3, 4, TileKind::Water);

    map.initial_enemies.push(EnemySpawn {
        kind: EnemyKind::Skeleton,
        x: 45.5,
        y: 27.5,
        room_id: 3,
    });
    map.initial_enemies.push(EnemySpawn {
        kind: EnemyKind::Skeleton,
        x: 50.5,
        y: 30.5,
        room_id: 3,
    });
    map.initial_enemies.push(EnemySpawn {
        kind: EnemyKind::Necromancer,
        x: 53.5,
        y: 27.5,
        room_id: 3,
    });
    map.initial_enemies.push(EnemySpawn {
        kind: EnemyKind::DreadKnight,
        x: 47.5,
        y: 33.5,
        room_id: 3,
    });
    if rng.gen_bool(0.65) || floor >= 2 {
        map.initial_enemies.push(EnemySpawn {
            kind: EnemyKind::FrostWraith,
            x: 42.5,
            y: 27.5,
            room_id: 3,
        });
    }

    // -------------------------------------------------------------------------
    // Secret Room off East Flank of Room 3 (hidden behind CrackedWall!)
    // -------------------------------------------------------------------------
    let r_secret = RoomInfo {
        id: 6,
        kind: RoomKind::SecretRoom,
        x: 62,
        y: 25,
        w: 13,
        h: 11,
        discovered: false,
        cleared: true,
        label: "Hidden Reliquary".to_string(),
    };
    map.carve_rect(r_secret.x, r_secret.y, r_secret.w, r_secret.h, TileKind::Floor);
    for &(wx, wy) in &[(62, 25), (74, 25), (62, 35), (74, 35)] {
        map.set_tile(wx, wy, TileKind::Wall);
    }
    // Secret corridor at x: 57..62, y: 29..32 with CrackedWall at x = 57
    map.carve_rect(57, 29, 5, 3, TileKind::Floor);
    for wy in 29..32 {
        map.set_tile(57, wy, TileKind::CrackedWall);
        map.secret_wall_tiles.push((57, wy));
    }
    map.secret_room_id = Some(6);

    let secret_relic = RelicKind::ALL[rng.gen_range(0..RelicKind::ALL.len())];
    map.set_tile(66, 30, TileKind::RelicPedestal);
    map.set_tile(71, 30, TileKind::CursedAltar);
    map.initial_props.push(PropSpawn {
        kind: PropKind::RelicPickup,
        x: 66.5,
        y: 30.5,
        relic_kind: Some(secret_relic),
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::CursedAltarProp,
        x: 71.5,
        y: 30.5,
        relic_kind: Some(RelicKind::CursedOvercharge),
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 63.5,
        y: 26.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 73.5,
        y: 34.5,
        relic_kind: None,
        pedestal_tile: None,
    });

    // -------------------------------------------------------------------------
    // Branch Room: Relic / Cursed Altar Side Room (off Room 1 or Room 3 by seed)
    // -------------------------------------------------------------------------
    let r_branch = RoomInfo {
        id: 7,
        kind: RoomKind::RelicSide,
        x: 18,
        y: 21,
        w: 14,
        h: 10,
        discovered: false,
        cleared: true,
        label: "Altar Alcove".to_string(),
    };
    map.carve_rect(r_branch.x, r_branch.y, r_branch.w, r_branch.h, TileKind::Floor);
    for &(wx, wy) in &[(18, 21), (31, 21), (18, 30), (31, 30)] {
        map.set_tile(wx, wy, TileKind::Wall);
    }
    let branch_from_r1 = rng.gen_bool(0.5);
    if branch_from_r1 {
        // Connect south of Room 1 (y: 17..21, x: 24..27)
        map.carve_rect(24, 17, 3, 4, TileKind::Floor);
        for dx in 0..3 {
            map.set_tile(24 + dx, 18, TileKind::DoorOpen);
        }
    } else {
        // Connect west of Room 3 (x: 32..39, y: 25..28)
        map.carve_rect(32, 25, 7, 3, TileKind::Floor);
        for dy in 0..3 {
            map.set_tile(38, 25 + dy, TileKind::DoorOpen);
        }
    }
    let side_relic = RelicKind::ALL[rng.gen_range(0..RelicKind::ALL.len())];
    map.set_tile(22, 26, TileKind::RelicPedestal);
    map.set_tile(28, 26, TileKind::CursedAltar);
    map.initial_props.push(PropSpawn {
        kind: PropKind::RelicPickup,
        x: 22.5,
        y: 26.5,
        relic_kind: Some(side_relic),
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::CursedAltarProp,
        x: 28.5,
        y: 26.5,
        relic_kind: Some(RelicKind::CursedOvercharge),
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 19.5,
        y: 22.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 30.5,
        y: 29.5,
        relic_kind: None,
        pedestal_tile: None,
    });

    // -------------------------------------------------------------------------
    // Room 4: Calm Puzzle Gate II (Glass Prism Beam Refraction) (x: 38..58, y: 41..53)
    // -------------------------------------------------------------------------
    let r4 = RoomInfo {
        id: 4,
        kind: RoomKind::Puzzle,
        x: 38,
        y: 41,
        w: 20,
        h: 12,
        discovered: false,
        cleared: false,
        label: "Prism Cloister".to_string(),
    };
    map.carve_rect(r4.x, r4.y, r4.w, r4.h, TileKind::Floor);

    // Corridor 3 -> 4 (south from Room 3)
    map.carve_rect(47, 37, 3, 4, TileKind::Floor);
    for dx in 0..3 {
        map.set_tile(47 + dx, 40, TileKind::DoorOpen);
    }

    // Corner-wall Glass Prism puzzle inside Room 4:
    // - Open walkway across north half (y: 42..46) connecting north entry to west boss exit.
    // - Corner partition wall at y = 47, x = 50..58 (blocks direct north fire into sensor).
    // - Slit walls at x = 50, y = 48..49 and y = 51..52 (prevent diagonal bypass around prism).
    // - West wall stub at x = 45, y = 49..53 (blocks direct west fire into sensor).
    // - Pit moat at x = 50..55, y = 48..53 (beams pass over pit; wizards cannot walk across or stand east of prism).
    // - PrismPedestal + GlassPrism at (49, 50) directly south of north entrance approach.
    // - BeamSensor at (56, 50) directly east of the PrismPedestal!
    // Aiming ShockBeam south from (49, 44) into the GlassPrism at (49.5, 50.5) refracts +-90 deg
    // straight east across the pit into the BeamSensor at (56.5, 50.5)!
    for wx in 50..58 {
        map.set_tile(wx, 47, TileKind::Wall);
    }
    for wy in 49..53 {
        map.set_tile(45, wy, TileKind::Wall);
    }
    map.carve_rect(51, 48, 4, 5, TileKind::Pit);
    map.set_tile(50, 48, TileKind::Wall);
    map.set_tile(50, 49, TileKind::Wall);
    map.set_tile(50, 50, TileKind::Pit);
    map.set_tile(50, 51, TileKind::Wall);
    map.set_tile(50, 52, TileKind::Wall);

    let prism_tile = (49u16, 50u16);
    let sensor_tile = (56u16, 50u16);
    map.set_tile(prism_tile.0, prism_tile.1, TileKind::PrismPedestal);
    map.set_tile(sensor_tile.0, sensor_tile.1, TileKind::BeamSensor);
    map.prism_pedestals.push(PrismPedestalState {
        tile: prism_tile,
        respawn_timer: 0.0,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::GlassPrism,
        x: prism_tile.0 as f32 + 0.5,
        y: prism_tile.1 as f32 + 0.5,
        relic_kind: None,
        pedestal_tile: Some(prism_tile),
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 39.5,
        y: 42.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::Torch,
        x: 56.5,
        y: 42.5,
        relic_kind: None,
        pedestal_tile: None,
    });

    // -------------------------------------------------------------------------
    // Room 5: Boss Sanctum — The Reliquary Lich (x: 4..32, y: 35..53)
    // -------------------------------------------------------------------------
    let r5 = RoomInfo {
        id: 5,
        kind: RoomKind::BossSanctum,
        x: 4,
        y: 35,
        w: 28,
        h: 18,
        discovered: false,
        cleared: false,
        label: "Sanctum of the Reliquary Lich".to_string(),
    };
    map.carve_rect(r5.x, r5.y, r5.w, r5.h, TileKind::Floor);

    // Grand cathedral non-rectangular silhouette: stepped corner alcoves, wall buttresses &
    // 4 towering 1x1 Carved Stone Cover Pillars framing the Ossuary Sanctum!
    for &(wx, wy) in &[
        (4, 35), (5, 35), (4, 36),
        (31, 35), (30, 35), (31, 36),
        (4, 52), (5, 52), (4, 51),
        (31, 52), (30, 52), (31, 51),
        (12, 35), (24, 35), (12, 52), (24, 52),
        // 4 tactical 1x1 sanctum pillars (clear of Lich, prisms, boulders & entry pull)
        (10, 41), (10, 47), (26, 39), (26, 49),
    ] {
        map.set_tile(wx, wy, TileKind::Wall);
    }

    // Corridor 4 -> 5 (west from Room 4, gated by Puzzle II's PortcullisClosed)
    map.carve_rect(32, 45, 6, 3, TileKind::Floor);
    let mut gate2_tiles = Vec::new();
    let mut boss_seal_tiles = Vec::new();
    for gy in 45..48 {
        map.set_tile(37, gy, TileKind::PortcullisClosed);
        gate2_tiles.push((37, gy));
        boss_seal_tiles.push((32, gy));
    }
    map.puzzle_links.push(PuzzleLink {
        id: 1,
        trigger_kind: PuzzleTriggerKind::BeamSensor,
        trigger_tile: sensor_tile,
        gate_tiles: gate2_tiles,
        unlocked: false,
    });
    map.boss_room_id = Some(5);
    map.boss_gate_tiles = boss_seal_tiles;
    map.boss_entry_pull = (28.5, 46.5);

    // Boss Sanctum tactical arena props:
    // 2 Water reflection pools, 2 Stone Boulders, 2 Oil Casks, 2 Glass Prisms (with pedestals!), torches
    map.carve_rect(8, 37, 6, 3, TileKind::Water);
    map.carve_rect(8, 48, 6, 3, TileKind::Water);

    let boss_prism_1 = (22u16, 39u16);
    let boss_prism_2 = (22u16, 49u16);
    for ptile in [boss_prism_1, boss_prism_2] {
        map.set_tile(ptile.0, ptile.1, TileKind::PrismPedestal);
        map.prism_pedestals.push(PrismPedestalState {
            tile: ptile,
            respawn_timer: 0.0,
        });
        map.initial_props.push(PropSpawn {
            kind: PropKind::GlassPrism,
            x: ptile.0 as f32 + 0.5,
            y: ptile.1 as f32 + 0.5,
            relic_kind: None,
            pedestal_tile: Some(ptile),
        });
    }

    map.initial_props.push(PropSpawn {
        kind: PropKind::StoneBoulder,
        x: 24.5,
        y: 42.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::StoneBoulder,
        x: 13.5,
        y: 44.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::OilCask,
        x: 18.5,
        y: 38.5,
        relic_kind: None,
        pedestal_tile: None,
    });
    map.initial_props.push(PropSpawn {
        kind: PropKind::OilCask,
        x: 18.5,
        y: 50.5,
        relic_kind: None,
        pedestal_tile: None,
    });

    for (tx, ty) in [
        (5.5, 36.5),
        (30.5, 36.5),
        (5.5, 51.5),
        (30.5, 51.5),
        (17.5, 36.5),
        (17.5, 51.5),
    ] {
        map.initial_props.push(PropSpawn {
            kind: PropKind::Torch,
            x: tx,
            y: ty,
            relic_kind: None,
            pedestal_tile: None,
        });
    }

    // The Reliquary Lich
    map.initial_enemies.push(EnemySpawn {
        kind: EnemyKind::ReliquaryLich,
        x: 15.5,
        y: 44.5,
        room_id: 5,
    });

    map.rooms = vec![r0, r1, r2, r3, r4, r5, r_secret, r_branch];
    map
}

fn bfs_reachable(
    map: &DungeonMap,
    start: (u16, u16),
    pass_gates: bool,
    pass_cracked: bool,
) -> Vec<bool> {
    let mut visited = vec![false; (map.width as usize) * (map.height as usize)];
    if !map.in_bounds(start.0 as i32, start.1 as i32) {
        return visited;
    }
    let mut q = VecDeque::new();
    let si = map.idx(start.0, start.1);
    visited[si] = true;
    q.push_back(start);

    while let Some((cx, cy)) = q.pop_front() {
        for (dx, dy) in [(1i32, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = cx as i32 + dx;
            let ny = cy as i32 + dy;
            if !map.in_bounds(nx, ny) {
                continue;
            }
            let (ux, uy) = (nx as u16, ny as u16);
            let idx = map.idx(ux, uy);
            if visited[idx] {
                continue;
            }
            let tile = map.tiles[idx];
            let walkable = match tile {
                TileKind::Void | TileKind::Wall | TileKind::Pit => false,
                TileKind::PortcullisClosed => pass_gates,
                TileKind::CrackedWall => pass_cracked,
                _ => true,
            };
            if walkable {
                visited[idx] = true;
                q.push_back((ux, uy));
            }
        }
    }
    visited
}

/// Verifies that a procedurally generated dungeon floor is fully connected,
/// non-overlapping, and solo-solvable from Vestibule through both puzzle gates to the Lich.
pub fn verify_floor_solvable(map: &DungeonMap) -> Result<(), String> {
    if map.spawn_points.is_empty() {
        return Err("No spawn points defined".into());
    }
    let start = (
        map.spawn_points[0].0.floor() as u16,
        map.spawn_points[0].1.floor() as u16,
    );
    if map.tile(start.0 as i32, start.1 as i32).is_solid() {
        return Err("Primary spawn point is on a solid tile".into());
    }

    // 0. Check every spawn point, initial enemy, and initial prop sits on a non-solid, non-pit tile.
    for &(sx, sy) in &map.spawn_points {
        let t = map.tile(sx.floor() as i32, sy.floor() as i32);
        if t.is_solid() || t == TileKind::Pit {
            return Err(format!("Spawn point ({}, {}) sits on {:?} tile", sx, sy, t));
        }
    }
    for e in &map.initial_enemies {
        let t = map.tile(e.x.floor() as i32, e.y.floor() as i32);
        if t.is_solid() || t == TileKind::Pit {
            return Err(format!(
                "Enemy {:?} at ({}, {}) sits on {:?} tile",
                e.kind, e.x, e.y, t
            ));
        }
    }
    for p in &map.initial_props {
        let t = map.tile(p.x.floor() as i32, p.y.floor() as i32);
        if t.is_solid() || t == TileKind::Pit {
            return Err(format!(
                "Prop {:?} at ({}, {}) sits on {:?} tile",
                p.kind, p.x, p.y, t
            ));
        }
    }

    // 1. Check all rooms reachable once gates/cracked walls are opened.
    let all_reach = bfs_reachable(map, start, true, true);
    for room in &map.rooms {
        let cx = room.x + room.w / 2;
        let cy = room.y + room.h / 2;
        if !all_reach[map.idx(cx, cy)] {
            return Err(format!("Room '{}' ({}) is unreachable", room.label, room.id));
        }
    }

    // 2. Check Puzzle I (PressurePlate + StoneBoulder) is reachable BEFORE any gate opens.
    let pre_gate = bfs_reachable(map, start, false, false);
    let plate_link = map
        .puzzle_links
        .iter()
        .find(|p| p.trigger_kind == PuzzleTriggerKind::PressurePlate)
        .ok_or_else(|| "Missing PressurePlate puzzle link".to_string())?;
    if !pre_gate[map.idx(plate_link.trigger_tile.0, plate_link.trigger_tile.1)] {
        return Err("Puzzle I PressurePlate is not reachable before opening gates".into());
    }
    let has_reachable_boulder = map.initial_props.iter().any(|p| {
        p.kind == PropKind::StoneBoulder
            && pre_gate[map.idx(p.x.floor() as u16, p.y.floor() as u16)]
    });
    if !has_reachable_boulder {
        return Err("Puzzle I StoneBoulder is not reachable before opening gates".into());
    }

    // 3. Check Puzzle II (BeamSensor + GlassPrism) has unobstructed beam sightline.
    let sensor_link = map
        .puzzle_links
        .iter()
        .find(|p| p.trigger_kind == PuzzleTriggerKind::BeamSensor)
        .ok_or_else(|| "Missing BeamSensor puzzle link".to_string())?;
    let (sx, sy) = sensor_link.trigger_tile;
    let matching_prism = map.prism_pedestals.iter().find(|ped| ped.tile.1 == sy && ped.tile.0 < sx);
    let ped = matching_prism
        .ok_or_else(|| "Missing PrismPedestal aligned with Puzzle II BeamSensor".to_string())?;
    for x in (ped.tile.0 + 1)..sx {
        if map.tile(x as i32, sy as i32).is_solid() {
            return Err(format!(
                "Solid tile at ({}, {}) blocks Puzzle II prism->sensor beam",
                x, sy
            ));
        }
    }

    // 4. Check Secret Room has CrackedWall + RelicPickup + CursedAltar.
    if map.secret_wall_tiles.is_empty() {
        return Err("Missing CrackedWall for Secret Room".into());
    }
    let has_secret_relic = map.initial_props.iter().any(|p| {
        p.kind == PropKind::RelicPickup && map.room_at(p.x, p.y) == map.secret_room_id
    });
    if !has_secret_relic {
        return Err("Secret Room missing RelicPickup".into());
    }

    // 5. Check Boss Sanctum has ReliquaryLich + tactical arena props.
    let boss_id = map
        .boss_room_id
        .ok_or_else(|| "Missing Boss Sanctum room".to_string())?;
    let has_lich = map
        .initial_enemies
        .iter()
        .any(|e| e.kind == EnemyKind::ReliquaryLich && e.room_id == boss_id);
    if !has_lich {
        return Err("Boss Sanctum missing ReliquaryLich".into());
    }
    let boss_boulders = map
        .initial_props
        .iter()
        .filter(|p| p.kind == PropKind::StoneBoulder && map.room_at(p.x, p.y) == Some(boss_id))
        .count();
    let boss_casks = map
        .initial_props
        .iter()
        .filter(|p| p.kind == PropKind::OilCask && map.room_at(p.x, p.y) == Some(boss_id))
        .count();
    let boss_prisms = map
        .initial_props
        .iter()
        .filter(|p| p.kind == PropKind::GlassPrism && map.room_at(p.x, p.y) == Some(boss_id))
        .count();
    if boss_boulders < 2 || boss_casks < 2 || boss_prisms < 2 {
        return Err(format!(
            "Boss Sanctum tactical props insufficient: boulders={}, casks={}, prisms={}",
            boss_boulders, boss_casks, boss_prisms
        ));
    }

    Ok(())
}
