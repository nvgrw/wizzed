use std::collections::VecDeque;

use gaem_proto::{EnemyKind, PropKind, RelicKind, RoomInfo, RoomKind, TileKind, TileOverlayKind};
use rand::Rng;
use rand_chacha::{rand_core::SeedableRng, ChaCha8Rng};

pub const GRID_COLS: usize = 5;
pub const GRID_ROWS: usize = 5;
pub const CELL_W: u16 = 16;
pub const CELL_H: u16 = 12;
pub const MAP_W: u16 = (GRID_COLS as u16) * CELL_W; // 80
pub const MAP_H: u16 = (GRID_ROWS as u16) * CELL_H; // 60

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PuzzleTriggerKind {
    PressurePlate,
    BeamSensor,
    ConductiveChannel,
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

impl gaem_proto::movement::TileQuery for DungeonMap {
    #[inline]
    fn tile_at(&self, tx: i32, ty: i32) -> TileKind {
        self.tile(tx, ty)
    }

    #[inline]
    fn overlay_at(&self, tx: i32, ty: i32) -> TileOverlayKind {
        self.overlay(tx, ty)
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

// =============================================================================
// Truly Procedural 5x5 Coarse-Grid Spine-with-Branches Generator (80x60)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PuzzleVariant {
    IceBoulder,
    GlassPrism,
    VoltSluice,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CombatTemplate {
    PillarNave,
    TwinBridgeCistern,
    ChasmPitRing,
    CruciformButtresses,
    CornerAlcoves,
    CentralDais,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HazardDressing {
    WaterBasin,
    OilField,
    PitChasms,
    BoneYard,
    BrazierHall,
    FrostRink,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cardinal {
    North,
    East,
    South,
    West,
}

impl Cardinal {
    const ALL: [Cardinal; 4] = [
        Cardinal::North,
        Cardinal::East,
        Cardinal::South,
        Cardinal::West,
    ];

    fn step(self, cx: usize, cy: usize) -> Option<(usize, usize)> {
        match self {
            Cardinal::North if cy > 0 => Some((cx, cy - 1)),
            Cardinal::East if cx + 1 < GRID_COLS => Some((cx + 1, cy)),
            Cardinal::South if cy + 1 < GRID_ROWS => Some((cx, cy + 1)),
            Cardinal::West if cx > 0 => Some((cx - 1, cy)),
            _ => None,
        }
    }

    fn between(a: (usize, usize), b: (usize, usize)) -> Cardinal {
        if b.0 > a.0 {
            Cardinal::East
        } else if b.0 < a.0 {
            Cardinal::West
        } else if b.1 > a.1 {
            Cardinal::South
        } else {
            Cardinal::North
        }
    }

    fn opposite(self) -> Cardinal {
        match self {
            Cardinal::North => Cardinal::South,
            Cardinal::East => Cardinal::West,
            Cardinal::South => Cardinal::North,
            Cardinal::West => Cardinal::East,
        }
    }
}

#[inline]
fn cell_room_rect(cx: usize, cy: usize) -> (u16, u16, u16, u16) {
    let rx = (cx as u16) * CELL_W + 1;
    let ry = (cy as u16) * CELL_H + 1;
    (rx, ry, CELL_W - 2, CELL_H - 2) // 14x10 interior inside 16x12 cell
}

/// Walks a non-intersecting 6-cell spine on the 5x5 coarse grid via randomized backtracking.
fn walk_spine_cells(rng: &mut ChaCha8Rng) -> Vec<(usize, usize)> {
    fn dfs(
        cur: (usize, usize),
        target_len: usize,
        visited: &mut [[bool; GRID_COLS]; GRID_ROWS],
        path: &mut Vec<(usize, usize)>,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        if path.len() == target_len {
            return true;
        }
        let mut dirs = Cardinal::ALL;
        // Fisher-Yates shuffle
        for i in (1..dirs.len()).rev() {
            let j = rng.gen_range(0..=i);
            dirs.swap(i, j);
        }
        for d in dirs {
            if let Some(next) = d.step(cur.0, cur.1) {
                if !visited[next.1][next.0] {
                    visited[next.1][next.0] = true;
                    path.push(next);
                    if dfs(next, target_len, visited, path, rng) {
                        return true;
                    }
                    path.pop();
                    visited[next.1][next.0] = false;
                }
            }
        }
        false
    }

    for _ in 0..32 {
        let sx = rng.gen_range(0..GRID_COLS);
        let sy = rng.gen_range(0..GRID_ROWS);
        let mut visited = [[false; GRID_COLS]; GRID_ROWS];
        visited[sy][sx] = true;
        let mut path = Vec::with_capacity(6);
        path.push((sx, sy));
        if dfs((sx, sy), 6, &mut visited, &mut path, rng) {
            return path;
        }
    }
    // Deterministic fallback snake across row 0->1
    vec![(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1)]
}

/// Connects two adjacent cells `a` -> `b` across their shared 2-tile cell boundary.
/// Returns `(exit_edge_tiles, entry_edge_tiles)` where `exit_edge_tiles` is on cell `a`'s side
/// and `entry_edge_tiles` is on cell `b`'s side.
fn carve_cell_corridor(
    map: &mut DungeonMap,
    a: (usize, usize),
    b: (usize, usize),
    exit_tile: TileKind,
    entry_tile: TileKind,
) -> (Vec<(u16, u16)>, Vec<(u16, u16)>) {
    let dir = Cardinal::between(a, b);
    let (ax, ay, aw, ah) = cell_room_rect(a.0, a.1);
    let mut exit_tiles = Vec::with_capacity(3);
    let mut entry_tiles = Vec::with_capacity(3);
    match dir {
        Cardinal::East => {
            let x1 = ax + aw; // local 15 of cell a
            let x2 = x1 + 1; // local 0 of cell b
            for dy in 3..6 {
                let y = ay + dy;
                map.set_tile(x1, y, exit_tile);
                map.set_tile(x2, y, entry_tile);
                exit_tiles.push((x1, y));
                entry_tiles.push((x2, y));
            }
        }
        Cardinal::West => {
            let x1 = ax - 1; // local 0 of cell a
            let x2 = x1 - 1; // local 15 of cell b
            for dy in 3..6 {
                let y = ay + dy;
                map.set_tile(x1, y, exit_tile);
                map.set_tile(x2, y, entry_tile);
                exit_tiles.push((x1, y));
                entry_tiles.push((x2, y));
            }
        }
        Cardinal::South => {
            let y1 = ay + ah; // local 11 of cell a
            let y2 = y1 + 1; // local 0 of cell b
            for dx in 5..8 {
                let x = ax + dx;
                map.set_tile(x, y1, exit_tile);
                map.set_tile(x, y2, entry_tile);
                exit_tiles.push((x, y1));
                entry_tiles.push((x, y2));
            }
        }
        Cardinal::North => {
            let y1 = ay - 1; // local 0 of cell a
            let y2 = y1 - 1; // local 11 of cell b
            for dx in 5..8 {
                let x = ax + dx;
                map.set_tile(x, y1, exit_tile);
                map.set_tile(x, y2, entry_tile);
                exit_tiles.push((x, y1));
                entry_tiles.push((x, y2));
            }
        }
    }
    (exit_tiles, entry_tiles)
}

fn is_safe_room_spawn(map: &DungeonMap, x: u16, y: u16) -> bool {
    let t = map.tile(x as i32, y as i32);
    if t.is_solid() || t == TileKind::Pit {
        return false;
    }
    // Avoid stacking directly on top of existing initial props
    let cx = x as f32 + 0.5;
    let cy = y as f32 + 0.5;
    !map.initial_props
        .iter()
        .any(|p| (p.x - cx).abs() < 0.85 && (p.y - cy).abs() < 0.85)
}

fn pick_safe_floor_in_room(
    map: &DungeonMap,
    rx: u16,
    ry: u16,
    rw: u16,
    rh: u16,
    prefer_x: u16,
    prefer_y: u16,
    rng: &mut ChaCha8Rng,
) -> (f32, f32) {
    // First try preferred spot if safe & not on outer doorway ring
    if prefer_x >= rx + 1
        && prefer_x + 1 < rx + rw
        && prefer_y >= ry + 1
        && prefer_y + 1 < ry + rh
        && is_safe_room_spawn(map, prefer_x, prefer_y)
    {
        return (prefer_x as f32 + 0.5, prefer_y as f32 + 0.5);
    }
    for _ in 0..48 {
        let tx = rx + 1 + rng.gen_range(0..(rw - 2));
        let ty = ry + 1 + rng.gen_range(0..(rh - 2));
        if is_safe_room_spawn(map, tx, ty) {
            return (tx as f32 + 0.5, ty as f32 + 0.5);
        }
    }
    for ty in ry..(ry + rh) {
        for tx in rx..(rx + rw) {
            let t = map.tile(tx as i32, ty as i32);
            if !t.is_solid() && t != TileKind::Pit {
                return (tx as f32 + 0.5, ty as f32 + 0.5);
            }
        }
    }
    (rx as f32 + 2.5, ry as f32 + 2.5)
}

fn dress_combat_room(
    map: &mut DungeonMap,
    room_id: u8,
    rx: u16,
    ry: u16,
    rw: u16,
    rh: u16,
    floor: u8,
    is_second_combat: bool,
    template: CombatTemplate,
    hazard: HazardDressing,
    rng: &mut ChaCha8Rng,
) -> String {
    // 1. Architectural room template (all keep N/E/S/W door sockets 100% open!)
    // Door sockets touch: W(0, 3..6), E(13, 3..6), N(5..8, 0), S(5..8, 9)
    match template {
        CombatTemplate::PillarNave => {
            for &(dx, dy) in &[
                (0, 0), (13, 0), (0, 9), (13, 9),
                (3, 2), (10, 2), (3, 7), (10, 7),
            ] {
                map.set_tile(rx + dx, ry + dy, TileKind::Wall);
            }
        }
        CombatTemplate::TwinBridgeCistern => {
            for &(dx, dy) in &[(0, 0), (13, 0), (0, 9), (13, 9)] {
                map.set_tile(rx + dx, ry + dy, TileKind::Wall);
            }
            // Sunken north-south water channel crossed by a central 3-tile stone aqueduct bridge
            map.carve_rect(rx + 5, ry + 1, 4, 8, TileKind::Water);
            map.carve_rect(rx + 5, ry + 3, 4, 3, TileKind::Floor);
            for &(dx, dy) in &[(3, 2), (3, 7), (10, 2), (10, 7)] {
                map.set_tile(rx + dx, ry + dy, TileKind::Wall);
            }
        }
        CombatTemplate::ChasmPitRing => {
            for &(dx, dy) in &[(0, 0), (13, 0), (0, 9), (13, 9)] {
                map.set_tile(rx + dx, ry + dy, TileKind::Wall);
            }
            // Four tactical 2x1 chasm pits framing the central combat arena (great for pit shoves!)
            for &(dx, dy) in &[
                (2, 2), (3, 2),
                (10, 2), (11, 2),
                (2, 7), (3, 7),
                (10, 7), (11, 7),
            ] {
                map.set_tile(rx + dx, ry + dy, TileKind::Pit);
            }
            map.set_tile(rx + 6, ry + 4, TileKind::Wall);
            map.set_tile(rx + 7, ry + 5, TileKind::Wall);
        }
        CombatTemplate::CruciformButtresses => {
            for &(dx, dy) in &[
                (0, 0), (1, 0), (0, 1),
                (13, 0), (12, 0), (13, 1),
                (0, 9), (1, 9), (0, 8),
                (13, 9), (12, 9), (13, 8),
                (4, 3), (9, 6),
            ] {
                map.set_tile(rx + dx, ry + dy, TileKind::Wall);
            }
        }
        CombatTemplate::CornerAlcoves => {
            for &(dx, dy) in &[
                (0, 0), (13, 0), (0, 9), (13, 9),
                (3, 0), (10, 0), (3, 9), (10, 9),
                (4, 4), (9, 4),
            ] {
                map.set_tile(rx + dx, ry + dy, TileKind::Wall);
            }
        }
        CombatTemplate::CentralDais => {
            for &(dx, dy) in &[
                (0, 0), (13, 0), (0, 9), (13, 9),
                (4, 3), (9, 3), (4, 6), (9, 6),
            ] {
                map.set_tile(rx + dx, ry + dy, TileKind::Wall);
            }
        }
    }

    // Standard corner torches (on safe interior tiles)
    for &(dx, dy) in &[(1, 1), (12, 1), (1, 8), (12, 8)] {
        if !map.tile((rx + dx) as i32, (ry + dy) as i32).is_solid() {
            map.initial_props.push(PropSpawn {
                kind: PropKind::Torch,
                x: (rx + dx) as f32 + 0.5,
                y: (ry + dy) as f32 + 0.5,
                relic_kind: None,
                pedestal_tile: None,
            });
        }
    }

    // 2. Separate Hazard Dressing Pass
    match hazard {
        HazardDressing::WaterBasin => {
            if template != CombatTemplate::TwinBridgeCistern {
                map.carve_rect(rx + 5, ry + 3, 4, 3, TileKind::Water);
            }
            for &(dx, dy) in &[(4, 6), (9, 2)] {
                let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + dx, ry + dy, rng);
                map.initial_props.push(PropSpawn {
                    kind: PropKind::OilCask,
                    x: px,
                    y: py,
                    relic_kind: None,
                    pedestal_tile: None,
                });
            }
        }
        HazardDressing::OilField => {
            for &(dx, dy) in &[(5, 4), (8, 5), (6, 2)] {
                let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + dx, ry + dy, rng);
                map.initial_props.push(PropSpawn {
                    kind: PropKind::OilCask,
                    x: px,
                    y: py,
                    relic_kind: None,
                    pedestal_tile: None,
                });
                let tx = px.floor() as u16;
                let ty = py.floor() as u16;
                if !map.tile(tx as i32, ty as i32).is_solid() {
                    map.set_overlay(tx, ty, TileOverlayKind::Oil, 45.0);
                }
            }
        }
        HazardDressing::PitChasms => {
            if template != CombatTemplate::ChasmPitRing {
                for &(dx, dy) in &[(2, 2), (11, 2), (2, 7), (11, 7)] {
                    if !map.tile((rx + dx) as i32, (ry + dy) as i32).is_solid() {
                        map.set_tile(rx + dx, ry + dy, TileKind::Pit);
                    }
                }
            }
            let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 7, ry + 4, rng);
            map.initial_props.push(PropSpawn {
                kind: PropKind::OilCask,
                x: px,
                y: py,
                relic_kind: None,
                pedestal_tile: None,
            });
        }
        HazardDressing::BoneYard => {
            for &(dx, dy) in &[(4, 4), (9, 5), (6, 7)] {
                let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + dx, ry + dy, rng);
                map.initial_props.push(PropSpawn {
                    kind: PropKind::BonePile,
                    x: px,
                    y: py,
                    relic_kind: None,
                    pedestal_tile: None,
                });
            }
            let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 7, ry + 2, rng);
            map.initial_props.push(PropSpawn {
                kind: PropKind::OilCask,
                x: px,
                y: py,
                relic_kind: None,
                pedestal_tile: None,
            });
        }
        HazardDressing::BrazierHall => {
            for &(dx, dy) in &[(6, 2), (7, 7)] {
                let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + dx, ry + dy, rng);
                map.initial_props.push(PropSpawn {
                    kind: PropKind::Torch,
                    x: px,
                    y: py,
                    relic_kind: None,
                    pedestal_tile: None,
                });
            }
            let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 5, ry + 5, rng);
            map.initial_props.push(PropSpawn {
                kind: PropKind::OilCask,
                x: px,
                y: py,
                relic_kind: None,
                pedestal_tile: None,
            });
        }
        HazardDressing::FrostRink => {
            for dy in 3..7 {
                for dx in 5..9 {
                    let t = map.tile((rx + dx) as i32, (ry + dy) as i32);
                    if !t.is_solid() && t != TileKind::Pit {
                        map.set_overlay(rx + dx, ry + dy, TileOverlayKind::Ice, 45.0);
                    }
                }
            }
            let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 10, ry + 5, rng);
            map.initial_props.push(PropSpawn {
                kind: PropKind::OilCask,
                x: px,
                y: py,
                relic_kind: None,
                pedestal_tile: None,
            });
        }
    }

    // 3. Budgeted Mob Wave with Hazard Affinity
    let mut budget: i32 = 4 + (floor as i32) * 2 + if is_second_combat { 2 } else { 0 };
    let mut spawned = 0usize;

    // Guaranteed signature hazard-affinity enemies first
    let signature: &[EnemyKind] = match hazard {
        HazardDressing::OilField => &[EnemyKind::OilGoblin, EnemyKind::OilGoblin],
        HazardDressing::BoneYard => &[EnemyKind::Necromancer],
        HazardDressing::FrostRink | HazardDressing::WaterBasin => &[EnemyKind::FrostWraith],
        HazardDressing::PitChasms => &[EnemyKind::DreadKnight],
        HazardDressing::BrazierHall => &[EnemyKind::OilGoblin],
    };

    for &kind in signature {
        let cost = enemy_budget_cost(kind);
        if budget >= cost && spawned < 7 {
            let (ex, ey) = pick_safe_floor_in_room(
                map,
                rx,
                ry,
                rw,
                rh,
                rx + 3 + rng.gen_range(0..8),
                ry + 2 + rng.gen_range(0..6),
                rng,
            );
            map.initial_enemies.push(EnemySpawn {
                kind,
                x: ex,
                y: ey,
                room_id,
            });
            budget -= cost;
            spawned += 1;
        }
    }

    // Combat II gets a guaranteed DreadKnight or Necromancer anchor if budget allows
    if is_second_combat && spawned < 7 {
        let anchor = if hazard == HazardDressing::BoneYard {
            EnemyKind::DreadKnight
        } else {
            EnemyKind::Necromancer
        };
        let cost = enemy_budget_cost(anchor);
        if budget >= cost {
            let (ex, ey) = pick_safe_floor_in_room(
                map,
                rx,
                ry,
                rw,
                rh,
                rx + 7,
                ry + 5,
                rng,
            );
            map.initial_enemies.push(EnemySpawn {
                kind: anchor,
                x: ex,
                y: ey,
                room_id,
            });
            budget -= cost;
            spawned += 1;
        }
    }

    // Fill remaining budget with Skeleton packs & occasional specialists
    while budget > 0 && spawned < 7 {
        let kind = if budget >= 3 && rng.gen_bool(0.28) {
            match rng.gen_range(0..4) {
                0 => EnemyKind::DreadKnight,
                1 => EnemyKind::Necromancer,
                2 => EnemyKind::FrostWraith,
                _ => EnemyKind::OilGoblin,
            }
        } else if budget >= 2 && rng.gen_bool(0.32) {
            if rng.gen_bool(0.5) {
                EnemyKind::OilGoblin
            } else {
                EnemyKind::FrostWraith
            }
        } else {
            EnemyKind::Skeleton
        };
        let cost = enemy_budget_cost(kind);
        let (ex, ey) = pick_safe_floor_in_room(
            map,
            rx,
            ry,
            rw,
            rh,
            rx + 2 + rng.gen_range(0..10),
            ry + 2 + rng.gen_range(0..6),
            rng,
        );
        map.initial_enemies.push(EnemySpawn {
            kind,
            x: ex,
            y: ey,
            room_id,
        });
        budget -= cost;
        spawned += 1;
    }

    match (template, hazard) {
        (CombatTemplate::TwinBridgeCistern, _) | (_, HazardDressing::WaterBasin) => {
            "Flooded Cistern".to_string()
        }
        (CombatTemplate::ChasmPitRing, _) | (_, HazardDressing::PitChasms) => {
            "Abyssal Crossing".to_string()
        }
        (_, HazardDressing::BoneYard) => "Charnel Nave".to_string(),
        (_, HazardDressing::FrostRink) => "Frostbite Gallery".to_string(),
        (_, HazardDressing::OilField) => "Oilslick Vault".to_string(),
        (CombatTemplate::CruciformButtresses, _) => "Cruciform Crypt".to_string(),
        _ => "Ossuary Hall".to_string(),
    }
}

#[inline]
fn enemy_budget_cost(kind: EnemyKind) -> i32 {
    match kind {
        EnemyKind::Skeleton => 1,
        EnemyKind::OilGoblin | EnemyKind::FrostWraith => 2,
        EnemyKind::Necromancer | EnemyKind::DreadKnight => 3,
        _ => 1,
    }
}

/// Dresses one of the 3 self-contained Puzzle Gates inside a 14x10 cell room,
/// leaving all 4 cardinal doorway sockets (W, E, N, S) 100% open & connected.
fn dress_puzzle_room(
    map: &mut DungeonMap,
    puzzle_id: u8,
    variant: PuzzleVariant,
    rx: u16,
    ry: u16,
    gate_tiles: Vec<(u16, u16)>,
) -> String {
    // Decorative torches tucked cleanly in outer corners
    for &(dx, dy) in &[(1, 1), (12, 1), (1, 8), (12, 8)] {
        map.initial_props.push(PropSpawn {
            kind: PropKind::Torch,
            x: (rx + dx) as f32 + 0.5,
            y: (ry + dy) as f32 + 0.5,
            relic_kind: None,
            pedestal_tile: None,
        });
    }

    match variant {
        PuzzleVariant::IceBoulder => {
            // Self-contained horizontal Ice-Boulder PressurePlate lane at ly = 5:
            // Boulder at lx=3, Water stretch lx=5..10 (ly=4..7), PressurePlate at lx=10, Bumper wall at lx=11.
            // Outer walkway rows (ly=0..3, ly=7..9) & side columns (lx=0..2, lx=12..13) stay 100% open!
            let boulder_tile = (rx + 3, ry + 5);
            let plate_tile = (rx + 10, ry + 5);
            map.carve_rect(rx + 5, ry + 4, 5, 3, TileKind::Water);
            map.set_tile(plate_tile.0, plate_tile.1, TileKind::PressurePlate);
            map.set_tile(rx + 11, ry + 5, TileKind::Wall);
            map.initial_props.push(PropSpawn {
                kind: PropKind::StoneBoulder,
                x: boulder_tile.0 as f32 + 0.5,
                y: boulder_tile.1 as f32 + 0.5,
                relic_kind: None,
                pedestal_tile: Some(boulder_tile),
            });
            map.puzzle_links.push(PuzzleLink {
                id: puzzle_id,
                trigger_kind: PuzzleTriggerKind::PressurePlate,
                trigger_tile: plate_tile,
                gate_tiles,
                unlocked: false,
            });
            "Frostweight Gate".to_string()
        }

        PuzzleVariant::GlassPrism => {
            // Self-contained interior refraction box at lx=6..12, ly=5..8:
            // - GlassPrism + PrismPedestal at (rx+6, ry+6)
            // - Pit moat at (rx+7..rx+10, ry+6)
            // - BeamSensor recessed at (rx+10, ry+6), shielded by Walls on N/S/E!
            // - Aiming Shock/Cryo beam south from (rx+6.5, ry+2.5) into GlassPrism refracts east
            //   across the pit into BeamSensor; direct unrefracted beams are rejected by sim!
            for wx in 7..=11 {
                map.set_tile(rx + wx, ry + 5, TileKind::Wall);
                map.set_tile(rx + wx, ry + 7, TileKind::Wall);
            }
            map.set_tile(rx + 11, ry + 6, TileKind::Wall);
            for px in 7..=9 {
                map.set_tile(rx + px, ry + 6, TileKind::Pit);
            }
            let prism_tile = (rx + 6, ry + 6);
            let sensor_tile = (rx + 10, ry + 6);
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
            map.puzzle_links.push(PuzzleLink {
                id: puzzle_id,
                trigger_kind: PuzzleTriggerKind::BeamSensor,
                trigger_tile: sensor_tile,
                gate_tiles,
                unlocked: false,
            });
            "Prism Cloister".to_string()
        }

        PuzzleVariant::VoltSluice => {
            // Self-contained baffled L-bend Volt Sluice conductive puzzle at lx=3..12, ly=2..7:
            // - Player-side Water pool at (rx+3, ry+3..=6) + (rx+4, ry+5..=6)
            // - Dry Floor conduit bend at (rx+5, ry+5) -> (rx+6, ry+5) -> (rx+6, ry+4) -> (rx+6, ry+3)
            //   with a Torch bollard at (rx+6.5, ry+5.5) so wizards cannot walk past the baffle!
            // - Far-side Water vault sealed by stone walls at (rx+7..=9, ry+3) touching BeamSensor at (rx+10, ry+3)
            //   (ZERO direct line-of-sight from any walkable tile to far-side water!)
            // - Spray Steam (Fire+Ice AoE or SteamOrb) into the dry bend and zap the west pool with Shock!
            for wy in 3..=6 {
                map.set_tile(rx + 3, ry + wy, TileKind::Water);
            }
            for wy in 5..=6 {
                map.set_tile(rx + 4, ry + wy, TileKind::Water);
            }
            for wx in 7..=9 {
                map.set_tile(rx + wx, ry + 3, TileKind::Water);
            }
            // Stone baffle & capacitor vault housing (blocks all direct ShockBeams to far-side water!)
            for wx in 4..=11 {
                map.set_tile(rx + wx, ry + 2, TileKind::Wall);
            }
            for wx in 4..=5 {
                map.set_tile(rx + wx, ry + 3, TileKind::Wall);
                map.set_tile(rx + wx, ry + 4, TileKind::Wall);
            }
            for wx in 7..=11 {
                map.set_tile(rx + wx, ry + 4, TileKind::Wall);
            }
            map.set_tile(rx + 7, ry + 5, TileKind::Wall);
            for wx in 5..=7 {
                map.set_tile(rx + wx, ry + 6, TileKind::Wall);
            }
            map.set_tile(rx + 11, ry + 3, TileKind::Wall);

            // Torch bollard at the bend mouth (rx+6, ry+5) stops walking into the vault while Steam flows around it
            map.initial_props.push(PropSpawn {
                kind: PropKind::Torch,
                x: (rx + 6) as f32 + 0.5,
                y: (ry + 5) as f32 + 0.5,
                relic_kind: None,
                pedestal_tile: None,
            });

            let sensor_tile = (rx + 10, ry + 3);
            map.set_tile(sensor_tile.0, sensor_tile.1, TileKind::BeamSensor);
            map.puzzle_links.push(PuzzleLink {
                id: puzzle_id,
                trigger_kind: PuzzleTriggerKind::ConductiveChannel,
                trigger_tile: sensor_tile,
                gate_tiles,
                unlocked: false,
            });
            "Volt Sluice".to_string()
        }
    }
}

fn generate_procedural_floor_once(seed: u64, floor: u8) -> DungeonMap {
    let mixed = seed ^ ((floor as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut rng = ChaCha8Rng::seed_from_u64(mixed);

    let mut map = DungeonMap::new_solid(MAP_W, MAP_H);

    // 1. Walk 6-cell non-intersecting spine:
    //    0: Vestibule -> 1: Combat I -> 2: Puzzle I -> 3: Combat II -> 4: Puzzle II -> 5: Boss Sanctum
    let spine = walk_spine_cells(&mut rng);
    let mut occupied = [[false; GRID_COLS]; GRID_ROWS];
    for &(cx, cy) in &spine {
        occupied[cy][cx] = true;
    }

    // 2. Attach 2 dead-end branches to free grid cells adjacent to spine rooms:
    //    - Relic/Altar Side Room (prefer Combat I or Combat II)
    //    - Secret Room behind CrackedWall (prefer Combat II, Combat I, Puzzle I, Puzzle II)
    let find_free_neighbor = |host_candidates: &[usize],
                              occ: &mut [[bool; GRID_COLS]; GRID_ROWS],
                              rng: &mut ChaCha8Rng|
     -> Option<(usize, (usize, usize))> {
        let mut order: Vec<usize> = host_candidates.to_vec();
        for i in (1..order.len()).rev() {
            let j = rng.gen_range(0..=i);
            order.swap(i, j);
        }
        for host_idx in order {
            let (hx, hy) = spine[host_idx];
            let mut dirs = Cardinal::ALL;
            for i in (1..dirs.len()).rev() {
                let j = rng.gen_range(0..=i);
                dirs.swap(i, j);
            }
            for d in dirs {
                if let Some((nx, ny)) = d.step(hx, hy) {
                    if !occ[ny][nx] {
                        occ[ny][nx] = true;
                        return Some((host_idx, (nx, ny)));
                    }
                }
            }
        }
        None
    };

    let relic_branch = find_free_neighbor(&[1, 3, 2, 0], &mut occupied, &mut rng);
    let secret_branch = find_free_neighbor(&[3, 1, 2, 4, 0], &mut occupied, &mut rng);

    // 3. Shuffle-bag of 3 puzzle types -> pick 2 distinct puzzles for this floor!
    let mut puzzle_bag = [
        PuzzleVariant::IceBoulder,
        PuzzleVariant::GlassPrism,
        PuzzleVariant::VoltSluice,
    ];
    for i in (1..puzzle_bag.len()).rev() {
        let j = rng.gen_range(0..=i);
        puzzle_bag.swap(i, j);
    }

    // Distinct templates & hazard dressings for Combat I and Combat II
    let mut templates = [
        CombatTemplate::PillarNave,
        CombatTemplate::TwinBridgeCistern,
        CombatTemplate::ChasmPitRing,
        CombatTemplate::CruciformButtresses,
        CombatTemplate::CornerAlcoves,
        CombatTemplate::CentralDais,
    ];
    let mut hazards = [
        HazardDressing::WaterBasin,
        HazardDressing::OilField,
        HazardDressing::PitChasms,
        HazardDressing::BoneYard,
        HazardDressing::BrazierHall,
        HazardDressing::FrostRink,
    ];
    for i in (1..templates.len()).rev() {
        let j = rng.gen_range(0..=i);
        templates.swap(i, j);
    }
    for i in (1..hazards.len()).rev() {
        let j = rng.gen_range(0..=i);
        hazards.swap(i, j);
    }

    // 4. Carve all spine rooms & corridors first
    for &(cx, cy) in &spine {
        let (rx, ry, rw, rh) = cell_room_rect(cx, cy);
        map.carve_rect(rx, ry, rw, rh, TileKind::Floor);
    }
    if let Some((_, (bx, by))) = relic_branch {
        let (rx, ry, rw, rh) = cell_room_rect(bx, by);
        map.carve_rect(rx, ry, rw, rh, TileKind::Floor);
    }
    if let Some((_, (sx, sy))) = secret_branch {
        let (rx, ry, rw, rh) = cell_room_rect(sx, sy);
        map.carve_rect(rx, ry, rw, rh, TileKind::Floor);
    }

    // Carve spine corridors:
    // 0->1: DoorOpen
    let _ = carve_cell_corridor(&mut map, spine[0], spine[1], TileKind::Floor, TileKind::DoorOpen);
    // 1->2: DoorOpen
    let _ = carve_cell_corridor(&mut map, spine[1], spine[2], TileKind::Floor, TileKind::DoorOpen);
    // 2->3: Puzzle I PortcullisClosed!
    let (gate1_tiles, _) = carve_cell_corridor(
        &mut map,
        spine[2],
        spine[3],
        TileKind::PortcullisClosed,
        TileKind::Floor,
    );
    // 3->4: DoorOpen
    let _ = carve_cell_corridor(&mut map, spine[3], spine[4], TileKind::Floor, TileKind::DoorOpen);
    // 4->5: Puzzle II PortcullisClosed on puzzle side + Boss seal tiles on boss side!
    let (gate2_tiles, boss_seal_tiles) = carve_cell_corridor(
        &mut map,
        spine[4],
        spine[5],
        TileKind::PortcullisClosed,
        TileKind::Floor,
    );

    // -------------------------------------------------------------------------
    // Room 0: Start Vestibule
    // -------------------------------------------------------------------------
    let (r0x, r0y, r0w, r0h) = cell_room_rect(spine[0].0, spine[0].1);
    for &(dx, dy) in &[(0, 0), (13, 0), (0, 9), (13, 9)] {
        map.set_tile(r0x + dx, r0y + dy, TileKind::Wall);
    }
    map.spawn_points = vec![
        (r0x as f32 + 5.5, r0y as f32 + 4.5),
        (r0x as f32 + 5.5, r0y as f32 + 6.5),
        (r0x as f32 + 7.5, r0y as f32 + 4.5),
        (r0x as f32 + 7.5, r0y as f32 + 6.5),
    ];
    for &(dx, dy) in &[(2, 2), (11, 2), (2, 7), (11, 7)] {
        map.initial_props.push(PropSpawn {
            kind: PropKind::Torch,
            x: (r0x + dx) as f32 + 0.5,
            y: (r0y + dy) as f32 + 0.5,
            relic_kind: None,
            pedestal_tile: None,
        });
    }
    let r0 = RoomInfo {
        id: 0,
        kind: RoomKind::Hub,
        x: r0x,
        y: r0y,
        w: r0w,
        h: r0h,
        discovered: true,
        cleared: true,
        label: format!("Floor {} Vestibule", floor),
    };

    // -------------------------------------------------------------------------
    // Room 1: Combat Chamber I
    // -------------------------------------------------------------------------
    let (r1x, r1y, r1w, r1h) = cell_room_rect(spine[1].0, spine[1].1);
    let r1_label = dress_combat_room(
        &mut map,
        1,
        r1x,
        r1y,
        r1w,
        r1h,
        floor,
        false,
        templates[0],
        hazards[0],
        &mut rng,
    );
    let r1 = RoomInfo {
        id: 1,
        kind: RoomKind::Combat,
        x: r1x,
        y: r1y,
        w: r1w,
        h: r1h,
        discovered: false,
        cleared: false,
        label: r1_label,
    };

    // -------------------------------------------------------------------------
    // Room 2: Calm Puzzle Gate I (from shuffle-bag slot 0)
    // -------------------------------------------------------------------------
    let (r2x, r2y, r2w, r2h) = cell_room_rect(spine[2].0, spine[2].1);
    let r2_label = dress_puzzle_room(&mut map, 0, puzzle_bag[0], r2x, r2y, gate1_tiles);
    let r2 = RoomInfo {
        id: 2,
        kind: RoomKind::Puzzle,
        x: r2x,
        y: r2y,
        w: r2w,
        h: r2h,
        discovered: false,
        cleared: false,
        label: r2_label,
    };

    // -------------------------------------------------------------------------
    // Room 3: Combat Chamber II
    // -------------------------------------------------------------------------
    let (r3x, r3y, r3w, r3h) = cell_room_rect(spine[3].0, spine[3].1);
    let r3_label = dress_combat_room(
        &mut map,
        3,
        r3x,
        r3y,
        r3w,
        r3h,
        floor,
        true,
        templates[1],
        hazards[1],
        &mut rng,
    );
    let r3 = RoomInfo {
        id: 3,
        kind: RoomKind::Combat,
        x: r3x,
        y: r3y,
        w: r3w,
        h: r3h,
        discovered: false,
        cleared: false,
        label: r3_label,
    };

    // -------------------------------------------------------------------------
    // Room 4: Calm Puzzle Gate II (from shuffle-bag slot 1 — distinct from Gate I!)
    // -------------------------------------------------------------------------
    let (r4x, r4y, r4w, r4h) = cell_room_rect(spine[4].0, spine[4].1);
    let r4_label = dress_puzzle_room(&mut map, 1, puzzle_bag[1], r4x, r4y, gate2_tiles);
    let r4 = RoomInfo {
        id: 4,
        kind: RoomKind::Puzzle,
        x: r4x,
        y: r4y,
        w: r4w,
        h: r4h,
        discovered: false,
        cleared: false,
        label: r4_label,
    };

    // -------------------------------------------------------------------------
    // Room 5: Boss Sanctum — The Reliquary Lich
    // -------------------------------------------------------------------------
    let (r5x, r5y, r5w, r5h) = cell_room_rect(spine[5].0, spine[5].1);
    for &(dx, dy) in &[(0, 0), (13, 0), (0, 9), (13, 9)] {
        map.set_tile(r5x + dx, r5y + dy, TileKind::Wall);
    }
    // 2 Water reflection pools + 2 tactical pillars + 2 prisms + 2 boulders + 2 oil casks (all clear of N/E/S/W doors!)
    map.carve_rect(r5x + 1, r5y + 1, 3, 2, TileKind::Water);
    map.carve_rect(r5x + 1, r5y + 7, 3, 2, TileKind::Water);
    map.set_tile(r5x + 4, r5y + 2, TileKind::Wall);
    map.set_tile(r5x + 4, r5y + 7, TileKind::Wall);

    let boss_prism_1 = (r5x + 9, r5y + 2);
    let boss_prism_2 = (r5x + 9, r5y + 7);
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
    for &(dx, dy) in &[(4, 4), (9, 5)] {
        map.initial_props.push(PropSpawn {
            kind: PropKind::StoneBoulder,
            x: (r5x + dx) as f32 + 0.5,
            y: (r5y + dy) as f32 + 0.5,
            relic_kind: None,
            pedestal_tile: None,
        });
    }
    for &(dx, dy) in &[(11, 2), (11, 7)] {
        map.initial_props.push(PropSpawn {
            kind: PropKind::OilCask,
            x: (r5x + dx) as f32 + 0.5,
            y: (r5y + dy) as f32 + 0.5,
            relic_kind: None,
            pedestal_tile: None,
        });
    }
    for &(dx, dy) in &[(2, 3), (12, 1), (2, 6), (12, 8)] {
        map.initial_props.push(PropSpawn {
            kind: PropKind::Torch,
            x: (r5x + dx) as f32 + 0.5,
            y: (r5y + dy) as f32 + 0.5,
            relic_kind: None,
            pedestal_tile: None,
        });
    }

    // Compute boss_entry_pull 2 tiles inside the Boss Sanctum from the entry corridor!
    let boss_enter_from = Cardinal::between(spine[4], spine[5]).opposite();
    let boss_entry_pull = match boss_enter_from {
        Cardinal::West => (r5x as f32 + 2.5, r5y as f32 + 4.5),
        Cardinal::East => (r5x as f32 + 11.5, r5y as f32 + 4.5),
        Cardinal::North => (r5x as f32 + 6.5, r5y as f32 + 2.5),
        Cardinal::South => (r5x as f32 + 6.5, r5y as f32 + 7.5),
    };
    map.boss_room_id = Some(5);
    map.boss_gate_tiles = boss_seal_tiles;
    map.boss_entry_pull = boss_entry_pull;

    map.initial_enemies.push(EnemySpawn {
        kind: EnemyKind::ReliquaryLich,
        x: r5x as f32 + 6.5,
        y: r5y as f32 + 4.5,
        room_id: 5,
    });
    let r5 = RoomInfo {
        id: 5,
        kind: RoomKind::BossSanctum,
        x: r5x,
        y: r5y,
        w: r5w,
        h: r5h,
        discovered: false,
        cleared: false,
        label: "Sanctum of the Reliquary Lich".to_string(),
    };

    let mut rooms = vec![r0, r1, r2, r3, r4, r5];

    // -------------------------------------------------------------------------
    // Dead-End Branch 1: Secret Room (hidden behind CrackedWall!)
    // -------------------------------------------------------------------------
    if let Some((host_idx, scell)) = secret_branch {
        let (sx, sy, sw, sh) = cell_room_rect(scell.0, scell.1);
        for &(dx, dy) in &[(0, 0), (13, 0), (0, 9), (13, 9)] {
            map.set_tile(sx + dx, sy + dy, TileKind::Wall);
        }
        let (cracked_tiles, _) = carve_cell_corridor(
            &mut map,
            spine[host_idx],
            scell,
            TileKind::CrackedWall,
            TileKind::Floor,
        );
        map.secret_wall_tiles = cracked_tiles;
        map.secret_room_id = Some(6);

        let secret_relic = RelicKind::ALL[rng.gen_range(0..RelicKind::ALL.len())];
        map.set_tile(sx + 4, sy + 4, TileKind::RelicPedestal);
        map.set_tile(sx + 9, sy + 4, TileKind::CursedAltar);
        map.initial_props.push(PropSpawn {
            kind: PropKind::RelicPickup,
            x: (sx + 4) as f32 + 0.5,
            y: (sy + 4) as f32 + 0.5,
            relic_kind: Some(secret_relic),
            pedestal_tile: None,
        });
        map.initial_props.push(PropSpawn {
            kind: PropKind::CursedAltarProp,
            x: (sx + 9) as f32 + 0.5,
            y: (sy + 4) as f32 + 0.5,
            relic_kind: Some(RelicKind::CursedOvercharge),
            pedestal_tile: None,
        });
        for &(dx, dy) in &[(2, 2), (11, 7)] {
            map.initial_props.push(PropSpawn {
                kind: PropKind::Torch,
                x: (sx + dx) as f32 + 0.5,
                y: (sy + dy) as f32 + 0.5,
                relic_kind: None,
                pedestal_tile: None,
            });
        }
        rooms.push(RoomInfo {
            id: 6,
            kind: RoomKind::SecretRoom,
            x: sx,
            y: sy,
            w: sw,
            h: sh,
            discovered: false,
            cleared: true,
            label: "Hidden Reliquary".to_string(),
        });
    }

    // -------------------------------------------------------------------------
    // Dead-End Branch 2: Relic / Cursed Altar Side Room
    // -------------------------------------------------------------------------
    if let Some((host_idx, bcell)) = relic_branch {
        let (bx, by, bw, bh) = cell_room_rect(bcell.0, bcell.1);
        for &(dx, dy) in &[(0, 0), (13, 0), (0, 9), (13, 9)] {
            map.set_tile(bx + dx, by + dy, TileKind::Wall);
        }
        let _ = carve_cell_corridor(
            &mut map,
            spine[host_idx],
            bcell,
            TileKind::Floor,
            TileKind::DoorOpen,
        );

        let side_relic = RelicKind::ALL[rng.gen_range(0..RelicKind::ALL.len())];
        map.set_tile(bx + 4, by + 4, TileKind::RelicPedestal);
        map.set_tile(bx + 9, by + 4, TileKind::CursedAltar);
        map.initial_props.push(PropSpawn {
            kind: PropKind::RelicPickup,
            x: (bx + 4) as f32 + 0.5,
            y: (by + 4) as f32 + 0.5,
            relic_kind: Some(side_relic),
            pedestal_tile: None,
        });
        map.initial_props.push(PropSpawn {
            kind: PropKind::CursedAltarProp,
            x: (bx + 9) as f32 + 0.5,
            y: (by + 4) as f32 + 0.5,
            relic_kind: Some(RelicKind::CursedOvercharge),
            pedestal_tile: None,
        });
        for &(dx, dy) in &[(2, 2), (11, 7)] {
            map.initial_props.push(PropSpawn {
                kind: PropKind::Torch,
                x: (bx + dx) as f32 + 0.5,
                y: (by + dy) as f32 + 0.5,
                relic_kind: None,
                pedestal_tile: None,
            });
        }
        rooms.push(RoomInfo {
            id: 7,
            kind: RoomKind::RelicSide,
            x: bx,
            y: by,
            w: bw,
            h: bh,
            discovered: false,
            cleared: true,
            label: "Altar Alcove".to_string(),
        });
    }

    map.rooms = rooms;
    map
}

/// Deterministic seeded procedural 5x5 spine-with-branches dungeon floor (80x60 tiles)
/// with built-in generate-and-verify solvability guarantee.
pub fn generate_procedural_floor(seed: u64, floor: u8) -> DungeonMap {
    for attempt in 0u64..16 {
        let trial_seed = seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let candidate = generate_procedural_floor_once(trial_seed, floor);
        if verify_floor_solvable(&candidate).is_ok() {
            return candidate;
        }
    }
    // Final deterministic fallback
    generate_procedural_floor_once(seed ^ 0x55AA_33CC_1122_7788, floor)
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
        let mut any_reach = false;
        for ty in room.y..(room.y + room.h) {
            for tx in room.x..(room.x + room.w) {
                if all_reach[map.idx(tx, ty)] {
                    any_reach = true;
                    break;
                }
            }
            if any_reach {
                break;
            }
        }
        if !any_reach {
            return Err(format!("Room '{}' ({}) is unreachable", room.label, room.id));
        }
    }

    // 2. Verify we have 2 distinct puzzle gates and every puzzle link is valid & solvable!
    if map.puzzle_links.len() < 2 {
        return Err(format!(
            "Expected at least 2 puzzle links, got {}",
            map.puzzle_links.len()
        ));
    }
    if map.puzzle_links[0].trigger_kind == map.puzzle_links[1].trigger_kind {
        return Err(format!(
            "Floor repeated the same puzzle kind {:?} twice",
            map.puzzle_links[0].trigger_kind
        ));
    }

    // Check Gate I puzzle is reachable BEFORE any gate opens
    let pre_gate = bfs_reachable(map, start, false, false);
    for (idx, link) in map.puzzle_links.iter().enumerate() {
        let reach = if idx == 0 { &pre_gate } else { &all_reach };
        if link.gate_tiles.is_empty() {
            return Err(format!("Puzzle link {} has no gate tiles", link.id));
        }
        match link.trigger_kind {
            PuzzleTriggerKind::PressurePlate => {
                let (px, py) = link.trigger_tile;
                if !reach[map.idx(px, py)] {
                    return Err(format!(
                        "PressurePlate at ({}, {}) is not reachable",
                        px, py
                    ));
                }
                let has_boulder = map.initial_props.iter().any(|p| {
                    p.kind == PropKind::StoneBoulder
                        && reach[map.idx(p.x.floor() as u16, p.y.floor() as u16)]
                });
                if !has_boulder {
                    return Err("IceBoulder puzzle missing reachable StoneBoulder".into());
                }
            }
            PuzzleTriggerKind::BeamSensor => {
                let (sx, sy) = link.trigger_tile;
                let ped = map
                    .prism_pedestals
                    .iter()
                    .find(|ped| ped.tile.1 == sy && ped.tile.0 < sx)
                    .ok_or_else(|| "Missing PrismPedestal aligned with BeamSensor".to_string())?;
                if !reach[map.idx(ped.tile.0, ped.tile.1)] {
                    return Err("GlassPrism pedestal is not reachable".into());
                }
                for x in (ped.tile.0 + 1)..sx {
                    if map.tile(x as i32, sy as i32).is_solid() {
                        return Err(format!(
                            "Solid tile at ({}, {}) blocks prism->sensor beam",
                            x, sy
                        ));
                    }
                }
            }
            PuzzleTriggerKind::ConductiveChannel => {
                let (sx, sy) = link.trigger_tile;
                // Must have water directly west of sensor (sx-1, sy) and reachable player-side water
                if map.tile(sx as i32 - 1, sy as i32) != TileKind::Water {
                    return Err("VoltSluice sensor missing adjacent far-side Water".into());
                }
                if !reach[map.idx(sx.saturating_sub(7), sy)] {
                    return Err("VoltSluice player-side water channel is not reachable".into());
                }
            }
        }
    }

    // 3. Check Secret Room has CrackedWall + RelicPickup.
    if map.secret_wall_tiles.is_empty() {
        return Err("Missing CrackedWall for Secret Room".into());
    }
    let has_secret_relic = map.initial_props.iter().any(|p| {
        p.kind == PropKind::RelicPickup && map.room_at(p.x, p.y) == map.secret_room_id
    });
    if !has_secret_relic {
        return Err("Secret Room missing RelicPickup".into());
    }

    // 4. Check Boss Sanctum has ReliquaryLich + tactical arena props.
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
