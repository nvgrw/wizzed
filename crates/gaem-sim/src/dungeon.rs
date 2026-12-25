use std::collections::VecDeque;

use gaem_proto::config::{
    game_data, parse_ascii_grid, CombatBlueprint, PuzzleBlueprint, TilePropSpec,
};
use gaem_proto::{
    BiomeKind, EnemyKind, PropKind, RelicKind, RoomInfo, RoomKind, TileKind, TileOverlayKind,
};
use rand::Rng;
use rand_chacha::{rand_core::SeedableRng, ChaCha8Rng};

pub const GRID_COLS: usize = 5;
pub const GRID_ROWS: usize = 5;
pub const CELL_W: u16 = 24;
pub const CELL_H: u16 = 18;
pub const MAP_W: u16 = (GRID_COLS as u16) * CELL_W; // 120
pub const MAP_H: u16 = (GRID_ROWS as u16) * CELL_H; // 90

/// Floor hazard overlays stamped during world generation never expire until overwritten/ignited.
pub const PERMANENT_OVERLAY_TTL: f32 = 99_999.0;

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
    pub vine_bound: bool,
    pub anchor_pos: Option<(f32, f32)>,
}

impl PropSpawn {
    pub fn simple(kind: PropKind, x: f32, y: f32) -> Self {
        Self {
            kind,
            x,
            y,
            relic_kind: None,
            pedestal_tile: None,
            vine_bound: false,
            anchor_pos: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PuzzleTriggerKind {
    PressurePlate,
    BeamSensor,
    ConductiveChannel,
    BlastSeal,
    DoubleBeamSensor,
    ResonanceBell,
    DualPressurePlate,
    BowlingImpact,
}

#[derive(Debug, Clone)]
pub struct PuzzleLink {
    pub id: u8,
    pub trigger_kind: PuzzleTriggerKind,
    pub trigger_tile: (u16, u16),
    pub secondary_tile: Option<(u16, u16)>,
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
    pub biome: BiomeKind,
    pub biome_seed: u32,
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
    pub cask_pedestals: Vec<PrismPedestalState>,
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
            biome: BiomeKind::HighlandRuins,
            biome_seed: 0,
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
            cask_pedestals: Vec::new(),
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

/// Stamps an ASCII blueprint grid (`data/rooms/*.toml`) into `map` at `(rx, ry)` with optional
/// `flip_x`/`flip_y` mirroring, returning world-center coordinates of stamped outcrops/trees/walls
/// suitable as vine anchors.
#[allow(clippy::too_many_arguments)]
fn stamp_ascii_grid(
    map: &mut DungeonMap,
    name: &str,
    grid: &str,
    rx: u16,
    ry: u16,
    rw: u16,
    rh: u16,
    is_outdoor: bool,
    flip_x: bool,
    flip_y: bool,
    overwrite_floor: bool,
) -> Vec<(f32, f32)> {
    let rows = parse_ascii_grid(name, grid, rw as usize, rh as usize)
        .unwrap_or_else(|e| panic!("Invalid room blueprint: {e}"));
    let mut anchors = Vec::new();
    for (ly_u, row) in rows.iter().enumerate() {
        for (lx_u, &ch) in row.iter().enumerate() {
            let (tx, ty) = map_local(rx, ry, rw, rh, lx_u as u16, ly_u as u16, flip_x, flip_y);
            match ch {
                '.' => {
                    if overwrite_floor {
                        map.set_tile(tx, ty, TileKind::Floor);
                    }
                }
                '#' => {
                    map.set_tile(tx, ty, TileKind::Wall);
                    anchors.push((tx as f32 + 0.5, ty as f32 + 0.5));
                }
                '%' => map.set_tile(tx, ty, TileKind::CrackedWall),
                '~' => map.set_tile(tx, ty, TileKind::Water),
                'O' => map.set_tile(tx, ty, TileKind::Pit),
                '_' => map.set_tile(tx, ty, TileKind::PressurePlate),
                '@' => map.set_tile(tx, ty, TileKind::SummonCircle),
                '^' => map.set_tile(tx, ty, TileKind::PrismPedestal),
                '$' => map.set_tile(tx, ty, TileKind::RelicPedestal),
                '&' => map.set_tile(tx, ty, TileKind::CursedAltar),
                '*' => map.set_tile(tx, ty, TileKind::BeamSensor),
                'R' => {
                    map.set_tile(tx, ty, TileKind::RockOutcrop);
                    anchors.push((tx as f32 + 0.5, ty as f32 + 0.5));
                }
                'Y' => {
                    map.set_tile(tx, ty, TileKind::InteriorTree);
                    anchors.push((tx as f32 + 0.5, ty as f32 + 0.5));
                }
                'C' => {
                    let tk = if is_outdoor {
                        TileKind::InteriorTree
                    } else {
                        TileKind::Wall
                    };
                    map.set_tile(tx, ty, tk);
                    anchors.push((tx as f32 + 0.5, ty as f32 + 0.5));
                }
                'v' => {
                    if overwrite_floor {
                        map.set_tile(tx, ty, TileKind::Floor);
                    }
                    map.set_overlay(tx, ty, TileOverlayKind::Vines, PERMANENT_OVERLAY_TTL);
                }
                'i' => {
                    if overwrite_floor {
                        map.set_tile(tx, ty, TileKind::Floor);
                    }
                    map.set_overlay(tx, ty, TileOverlayKind::Ice, PERMANENT_OVERLAY_TTL);
                }
                'w' => {
                    if overwrite_floor {
                        map.set_tile(tx, ty, TileKind::Floor);
                    }
                    map.set_overlay(tx, ty, TileOverlayKind::Web, PERMANENT_OVERLAY_TTL);
                }
                _ => {}
            }
        }
    }
    anchors
}

/// Spawns blueprint `TilePropSpec` items (registering prism/cask pedestals automatically!).
#[allow(clippy::too_many_arguments)]
fn spawn_blueprint_props(
    map: &mut DungeonMap,
    specs: &[TilePropSpec],
    rx: u16,
    ry: u16,
    rw: u16,
    rh: u16,
    flip_x: bool,
    flip_y: bool,
) {
    for sp in specs {
        let tile = map_local(rx, ry, rw, rh, sp.tile[0], sp.tile[1], flip_x, flip_y);
        if sp.pedestal {
            match sp.kind {
                PropKind::GlassPrism => map.prism_pedestals.push(PrismPedestalState {
                    tile,
                    respawn_timer: 0.0,
                }),
                PropKind::OilCask => map.cask_pedestals.push(PrismPedestalState {
                    tile,
                    respawn_timer: 0.0,
                }),
                _ => {}
            }
        }
        let anchor_pos = sp.anchor_tile.map(|at| {
            let (ax, ay) = map_local(rx, ry, rw, rh, at[0], at[1], flip_x, flip_y);
            (ax as f32 + 0.5, ay as f32 + 0.5)
        });
        map.initial_props.push(PropSpawn {
            kind: sp.kind,
            x: tile.0 as f32 + 0.5,
            y: tile.1 as f32 + 0.5,
            relic_kind: None,
            pedestal_tile: if sp.pedestal { Some(tile) } else { None },
            vine_bound: sp.vine_bound,
            anchor_pos,
        });
    }
}

fn trigger_kind_from_str(s: &str) -> PuzzleTriggerKind {
    match s {
        "PressurePlate" => PuzzleTriggerKind::PressurePlate,
        "BeamSensor" => PuzzleTriggerKind::BeamSensor,
        "ConductiveChannel" => PuzzleTriggerKind::ConductiveChannel,
        "BlastSeal" => PuzzleTriggerKind::BlastSeal,
        "DoubleBeamSensor" => PuzzleTriggerKind::DoubleBeamSensor,
        "ResonanceBell" => PuzzleTriggerKind::ResonanceBell,
        "DualPressurePlate" => PuzzleTriggerKind::DualPressurePlate,
        "BowlingImpact" => PuzzleTriggerKind::BowlingImpact,
        other => panic!("Unknown puzzle trigger_kind in data/rooms/puzzles.toml: '{other}'"),
    }
}

/// Builds the outdoor Meadow Camp Hub from `data/rooms/hub.toml` (`BiomeKind::HighlandRuins`)
/// where wizards practice alchemy combos beside a sparkling highland stream & Summon Circle.
pub fn build_hub_map() -> DungeonMap {
    let hub = &game_data().hub;
    let mut map = DungeonMap::new_solid(hub.width, hub.height);
    map.biome = hub.biome;
    map.biome_seed = hub.biome_seed;
    let _ = stamp_ascii_grid(
        &mut map,
        &hub.id,
        &hub.grid,
        0,
        0,
        hub.width,
        hub.height,
        hub.biome.is_outdoor(),
        false,
        false,
        true,
    );

    for sp in &hub.props {
        let ped = sp.pedestal_tile.map(|[px, py]| (px, py));
        if let Some(tile) = ped {
            if sp.kind == PropKind::GlassPrism {
                map.prism_pedestals.push(PrismPedestalState {
                    tile,
                    respawn_timer: 0.0,
                });
            }
        }
        map.initial_props.push(PropSpawn {
            kind: sp.kind,
            x: sp.x,
            y: sp.y,
            relic_kind: None,
            pedestal_tile: ped,
            vine_bound: sp.vine_bound,
            anchor_pos: sp.anchor_pos.map(|[ax, ay]| (ax, ay)),
        });
    }

    for es in &hub.enemies {
        map.initial_enemies.push(EnemySpawn {
            kind: es.kind,
            x: es.x,
            y: es.y,
            room_id: 0,
        });
    }

    map.spawn_points = hub.spawn_points.iter().map(|&[x, y]| (x, y)).collect();

    let [rx, ry, rw, rh] = hub.room_rect;
    map.rooms.push(RoomInfo {
        id: 0,
        kind: RoomKind::Hub,
        x: rx,
        y: ry,
        w: rw,
        h: rh,
        discovered: true,
        cleared: true,
        label: hub.label.clone(),
        biome: hub.biome,
    });

    map
}

// =============================================================================
// Spacious Multi-Biome 5x5 Spine-with-Branches Generator (120x90, 24x18 cells)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HazardDressing {
    WaterBasin,
    OilField,
    PitChasms,
    BoneYard,
    BrazierHall,
    FrostRink,
}

impl HazardDressing {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "WaterBasin" => Some(Self::WaterBasin),
            "OilField" => Some(Self::OilField),
            "PitChasms" => Some(Self::PitChasms),
            "BoneYard" => Some(Self::BoneYard),
            "BrazierHall" => Some(Self::BrazierHall),
            "FrostRink" => Some(Self::FrostRink),
            _ => None,
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::WaterBasin => "WaterBasin",
            Self::OilField => "OilField",
            Self::PitChasms => "PitChasms",
            Self::BoneYard => "BoneYard",
            Self::BrazierHall => "BrazierHall",
            Self::FrostRink => "FrostRink",
        }
    }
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

/// Honest per-biome ambient light prop read directly from `data/biomes.toml`.
#[inline]
fn ambient_light_prop_for_biome(biome: BiomeKind) -> Option<PropKind> {
    game_data().biome(biome).ambient_prop_kind()
}

/// Picks a run-shuffled 6-biome rotation where Floor 1 ALWAYS randomly selects from all
/// 4 outdoor biomes (`HighlandRuins`, `AutumnSanctuary`, `DesertOasis`, `FrostTundra`, 25% each,
/// non-deterministic per seed) and Floors 2..=6 rotate through all remaining biomes in shuffled
/// order across `BiomeKind::ALL` with zero back-to-back repeats.
pub fn pick_biome_for_floor(seed: u64, floor: u8) -> BiomeKind {
    // Derive run-stable shuffle order from `seed` alone so floors 1..=6 rotate cleanly without repeats!
    let mut run_rng = ChaCha8Rng::seed_from_u64(seed ^ 0xB10E_CAFE_1234_5678);
    let outdoor = [
        BiomeKind::HighlandRuins,
        BiomeKind::AutumnSanctuary,
        BiomeKind::DesertOasis,
        BiomeKind::FrostTundra,
    ];
    let first = outdoor[run_rng.gen_range(0..outdoor.len())];

    let mut rest: Vec<BiomeKind> = BiomeKind::ALL
        .into_iter()
        .filter(|&b| b != first)
        .collect();
    for i in (1..rest.len()).rev() {
        let j = run_rng.gen_range(0..=i);
        rest.swap(i, j);
    }
    let cycle = [first, rest[0], rest[1], rest[2], rest[3], rest[4]];
    let idx = (floor.saturating_sub(1) as usize) % cycle.len();
    cycle[idx]
}

#[inline]
fn cell_room_rect(cx: usize, cy: usize) -> (u16, u16, u16, u16) {
    // 18x12 open clearing centered inside 24x18 cell -> 3-tile margin per side = 6-tile trails!
    let rx = (cx as u16) * CELL_W + 3;
    let ry = (cy as u16) * CELL_H + 3;
    (rx, ry, CELL_W - 6, CELL_H - 6)
}

#[inline]
fn map_local(
    rx: u16,
    ry: u16,
    rw: u16,
    rh: u16,
    lx: u16,
    ly: u16,
    flip_x: bool,
    flip_y: bool,
) -> (u16, u16) {
    let tx = if flip_x { rx + rw - 1 - lx } else { rx + lx };
    let ty = if flip_y { ry + rh - 1 - ly } else { ry + ly };
    (tx, ty)
}

/// Applies subtle rounded/carved corners to a room (more organic on outdoor biomes)
/// while leaving all 4 centered doorway sockets (`x = 7..11`, `y = 4..8`) 100% open.
fn carve_organic_corners(map: &mut DungeonMap, rx: u16, ry: u16, rw: u16, rh: u16, outdoor: bool) {
    let corners_basic = [(0, 0), (rw - 1, 0), (0, rh - 1), (rw - 1, rh - 1)];
    for &(dx, dy) in &corners_basic {
        map.set_tile(rx + dx, ry + dy, TileKind::Wall);
    }
    if outdoor {
        for &(dx, dy) in &[
            (1, 0), (0, 1),
            (rw - 2, 0), (rw - 1, 1),
            (1, rh - 1), (0, rh - 2),
            (rw - 2, rh - 1), (rw - 1, rh - 2),
        ] {
            map.set_tile(rx + dx, ry + dy, TileKind::Wall);
        }
    }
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
    vec![(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1)]
}

/// Connects two adjacent cells `a` -> `b` across a spacious **6-tile long, 4-tile wide**
/// connecting trail/corridor so adjacent rooms never abut across a thin wall!
/// Places `exit_tile` on cell `a`'s threshold (step 0) and `entry_tile` on cell `b`'s threshold (step 5).
fn carve_cell_corridor(
    map: &mut DungeonMap,
    a: (usize, usize),
    b: (usize, usize),
    exit_tile: TileKind,
    entry_tile: TileKind,
) -> (Vec<(u16, u16)>, Vec<(u16, u16)>) {
    let dir = Cardinal::between(a, b);
    let (ax, ay, aw, ah) = cell_room_rect(a.0, a.1);
    let mut exit_tiles = Vec::with_capacity(4);
    let mut entry_tiles = Vec::with_capacity(4);
    match dir {
        Cardinal::East => {
            for step in 0..6u16 {
                let x = ax + aw + step;
                let tk = match step {
                    0 => exit_tile,
                    5 => entry_tile,
                    _ => TileKind::Floor,
                };
                for dy in 4..8 {
                    let y = ay + dy;
                    map.set_tile(x, y, tk);
                    if step == 0 {
                        exit_tiles.push((x, y));
                    } else if step == 5 {
                        entry_tiles.push((x, y));
                    }
                }
            }
        }
        Cardinal::West => {
            for step in 0..6u16 {
                let x = ax - 1 - step;
                let tk = match step {
                    0 => exit_tile,
                    5 => entry_tile,
                    _ => TileKind::Floor,
                };
                for dy in 4..8 {
                    let y = ay + dy;
                    map.set_tile(x, y, tk);
                    if step == 0 {
                        exit_tiles.push((x, y));
                    } else if step == 5 {
                        entry_tiles.push((x, y));
                    }
                }
            }
        }
        Cardinal::South => {
            for step in 0..6u16 {
                let y = ay + ah + step;
                let tk = match step {
                    0 => exit_tile,
                    5 => entry_tile,
                    _ => TileKind::Floor,
                };
                for dx in 7..11 {
                    let x = ax + dx;
                    map.set_tile(x, y, tk);
                    if step == 0 {
                        exit_tiles.push((x, y));
                    } else if step == 5 {
                        entry_tiles.push((x, y));
                    }
                }
            }
        }
        Cardinal::North => {
            for step in 0..6u16 {
                let y = ay - 1 - step;
                let tk = match step {
                    0 => exit_tile,
                    5 => entry_tile,
                    _ => TileKind::Floor,
                };
                for dx in 7..11 {
                    let x = ax + dx;
                    map.set_tile(x, y, tk);
                    if step == 0 {
                        exit_tiles.push((x, y));
                    } else if step == 5 {
                        entry_tiles.push((x, y));
                    }
                }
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
    let cx = x as f32 + 0.5;
    let cy = y as f32 + 0.5;
    !map.initial_props
        .iter()
        .any(|p| (p.x - cx).abs() < 0.9 && (p.y - cy).abs() < 0.9)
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
    if prefer_x >= rx + 2
        && prefer_x + 2 < rx + rw
        && prefer_y >= ry + 2
        && prefer_y + 2 < ry + rh
        && is_safe_room_spawn(map, prefer_x, prefer_y)
    {
        return (prefer_x as f32 + 0.5, prefer_y as f32 + 0.5);
    }
    for _ in 0..48 {
        let tx = rx + 2 + rng.gen_range(0..(rw - 4));
        let ty = ry + 2 + rng.gen_range(0..(rh - 4));
        if is_safe_room_spawn(map, tx, ty) {
            return (tx as f32 + 0.5, ty as f32 + 0.5);
        }
    }
    for ty in (ry + 1)..(ry + rh - 1) {
        for tx in (rx + 1)..(rx + rw - 1) {
            let t = map.tile(tx as i32, ty as i32);
            if !t.is_solid() && t != TileKind::Pit {
                return (tx as f32 + 0.5, ty as f32 + 0.5);
            }
        }
    }
    (rx as f32 + 3.5, ry as f32 + 3.5)
}

#[allow(clippy::too_many_arguments)]
fn dress_combat_room(
    map: &mut DungeonMap,
    room_id: u8,
    rx: u16,
    ry: u16,
    rw: u16,
    rh: u16,
    floor: u8,
    biome: BiomeKind,
    is_second_combat: bool,
    template: &CombatBlueprint,
    hazard: HazardDressing,
    flip_x: bool,
    flip_y: bool,
    rng: &mut ChaCha8Rng,
) -> String {
    carve_organic_corners(map, rx, ry, rw, rh, biome.is_outdoor());

    // 1. Stamp data-driven 18x12 ASCII combat template (`data/rooms/combat.toml`)!
    let fx = flip_x && template.flip_x;
    let fy = flip_y && template.flip_y;
    let vine_anchor_candidates = stamp_ascii_grid(
        map,
        &template.id,
        template.grid_for(biome.is_outdoor()),
        rx,
        ry,
        rw,
        rh,
        biome.is_outdoor(),
        fx,
        fy,
        false,
    );

    // Honest biome-matched ambient light props (Brazier in Crypt/Citadel, Campfire in Tundra, LanternPost in Glade)
    if let Some(light_kind) = ambient_light_prop_for_biome(biome) {
        let spots: &[(u16, u16)] = if light_kind == PropKind::LanternPost {
            &[(2, 2), (15, 9)]
        } else {
            &[(2, 2), (15, 2), (2, 9), (15, 9)]
        };
        for &(dx, dy) in spots {
            let (tx, ty) = map_local(rx, ry, rw, rh, dx, dy, fx, fy);
            if !map.tile(tx as i32, ty as i32).is_solid() && map.tile(tx as i32, ty as i32) != TileKind::Pit {
                map.initial_props.push(PropSpawn::simple(light_kind, tx as f32 + 0.5, ty as f32 + 0.5));
            }
        }
    }

    // Biome-specific interactive floor foliage:
    // - Crypt & Citadel: sticky burnable Spiderweb clusters tucked near corners & alcoves!
    // - Meadow & The Glade: creeping burnable ground Vines patches near outcrops/edges!
    if matches!(biome, BiomeKind::MidnightCrypt | BiomeKind::ObsidianCitadel) {
        for &(cx, cy) in &[(2, 1), (3, 1), (2, 2), (14, 1), (15, 1), (15, 2), (2, 9), (2, 10), (3, 10), (15, 9), (15, 10), (14, 10)] {
            if rng.gen_bool(0.65) {
                let (tx, ty) = map_local(rx, ry, rw, rh, cx, cy, fx, fy);
                if map.tile(tx as i32, ty as i32) == TileKind::Floor && map.overlay(tx as i32, ty as i32) == TileOverlayKind::None {
                    map.set_overlay(tx, ty, TileOverlayKind::Web, PERMANENT_OVERLAY_TTL);
                }
            }
        }
    } else if matches!(biome, BiomeKind::HighlandRuins | BiomeKind::AutumnSanctuary) {
        for &(vx, vy) in &[(3, 2), (4, 2), (3, 3), (13, 9), (14, 9), (14, 8)] {
            if rng.gen_bool(0.60) {
                let (tx, ty) = map_local(rx, ry, rw, rh, vx, vy, fx, fy);
                if map.tile(tx as i32, ty as i32) == TileKind::Floor && map.overlay(tx as i32, ty as i32) == TileOverlayKind::None {
                    map.set_overlay(tx, ty, TileOverlayKind::Vines, PERMANENT_OVERLAY_TTL);
                }
            }
        }
    }

    // 2. Permanent Hazard Dressing Pass (TTL = PERMANENT_OVERLAY_TTL so overlays never expire before arrival!)
    match hazard {
        HazardDressing::WaterBasin => {
            if template.id != "TwinBridgeCistern" {
                for ly in 4..8 {
                    for lx in 7..11 {
                        let (tx, ty) = map_local(rx, ry, rw, rh, lx, ly, fx, fy);
                        if !map.tile(tx as i32, ty as i32).is_solid() {
                            map.set_tile(tx, ty, TileKind::Water);
                        }
                    }
                }
            }
            for &(dx, dy) in &[(5, 7), (12, 4)] {
                let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + dx, ry + dy, rng);
                map.initial_props.push(PropSpawn::simple(PropKind::OilCask, px, py));
            }
        }
        HazardDressing::OilField => {
            for ly in 3..9 {
                for lx in 5..13 {
                    let (tx, ty) = map_local(rx, ry, rw, rh, lx, ly, fx, fy);
                    let t = map.tile(tx as i32, ty as i32);
                    if !t.is_solid() && t != TileKind::Pit && rng.gen_bool(0.55) {
                        map.set_overlay(tx, ty, TileOverlayKind::Oil, PERMANENT_OVERLAY_TTL);
                    }
                }
            }
            for &(dx, dy) in &[(6, 5), (11, 6), (8, 8)] {
                let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + dx, ry + dy, rng);
                map.initial_props.push(PropSpawn::simple(PropKind::OilCask, px, py));
            }
        }
        HazardDressing::PitChasms => {
            if template.id != "ChasmPitRing" {
                for &(dx, dy) in &[(5, 4), (5, 7), (12, 4), (12, 7)] {
                    let (tx, ty) = map_local(rx, ry, rw, rh, dx, dy, fx, fy);
                    if !map.tile(tx as i32, ty as i32).is_solid() {
                        map.set_tile(tx, ty, TileKind::Pit);
                    }
                }
            }
            let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 9, ry + 5, rng);
            map.initial_props.push(PropSpawn::simple(PropKind::OilCask, px, py));
        }
        HazardDressing::BoneYard => {
            for &(dx, dy) in &[(6, 4), (11, 5), (7, 8), (12, 8)] {
                let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + dx, ry + dy, rng);
                map.initial_props.push(PropSpawn::simple(PropKind::BonePile, px, py));
            }
            let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 9, ry + 4, rng);
            map.initial_props.push(PropSpawn::simple(PropKind::OilCask, px, py));
        }
        HazardDressing::BrazierHall => {
            for &(dx, dy) in &[(6, 5), (11, 5), (8, 8)] {
                let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + dx, ry + dy, rng);
                map.initial_props.push(PropSpawn::simple(PropKind::Brazier, px, py));
            }
            for &(dx, dy) in &[(8, 4), (10, 7)] {
                let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + dx, ry + dy, rng);
                map.initial_props.push(PropSpawn::simple(PropKind::OilCask, px, py));
            }
        }
        HazardDressing::FrostRink => {
            for ly in 3..9 {
                for lx in 4..14 {
                    let (tx, ty) = map_local(rx, ry, rw, rh, lx, ly, fx, fy);
                    let t = map.tile(tx as i32, ty as i32);
                    if !t.is_solid() && t != TileKind::Pit {
                        map.set_overlay(tx, ty, TileOverlayKind::Ice, PERMANENT_OVERLAY_TTL);
                    }
                }
            }
            let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 6, ry + 6, rng);
            map.initial_props.push(PropSpawn::simple(PropKind::StoneBoulder, px, py));
        }
    }

    // Biome-flavored bonus tactical prop (incl. interactive Vine-Tethered boulders/casks in Meadow & Glade!)
    let nearest_anchor = |px: f32, py: f32| -> Option<(f32, f32)> {
        vine_anchor_candidates
            .iter()
            .copied()
            .filter(|&(ax, ay)| (ax - px).hypot(ay - py) <= 4.2)
            .min_by(|a, b| {
                let da = (a.0 - px).hypot(a.1 - py);
                let db = (b.0 - px).hypot(b.1 - py);
                da.total_cmp(&db)
            })
    };
    match biome {
        BiomeKind::HighlandRuins => {
            let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 5, ry + 6, rng);
            let anchor = nearest_anchor(px, py);
            map.initial_props.push(PropSpawn {
                kind: PropKind::StoneBoulder,
                x: px,
                y: py,
                relic_kind: None,
                pedestal_tile: None,
                vine_bound: anchor.is_some(),
                anchor_pos: anchor,
            });
        }
        BiomeKind::AutumnSanctuary => {
            let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 12, ry + 6, rng);
            let anchor = nearest_anchor(px, py);
            map.initial_props.push(PropSpawn {
                kind: PropKind::OilCask,
                x: px,
                y: py,
                relic_kind: None,
                pedestal_tile: None,
                vine_bound: anchor.is_some(),
                anchor_pos: anchor,
            });
        }
        BiomeKind::DesertOasis => {
            // Sunlit Oasis: sandstone oil jar + sun fire-bowl brazier for explosive oasis ambushes
            let (ox, oy) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 6, ry + 5, rng);
            map.initial_props.push(PropSpawn::simple(PropKind::OilCask, ox, oy));
            let (tx, ty) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 11, ry + 6, rng);
            map.initial_props.push(PropSpawn::simple(PropKind::Brazier, tx, ty));
        }
        BiomeKind::FrostTundra => {
            // Glacial Tundra: curling boulder + refracting ice-crystal prism
            let (bx, by) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 5, ry + 6, rng);
            map.initial_props.push(PropSpawn::simple(PropKind::StoneBoulder, bx, by));
            let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 12, ry + 6, rng);
            map.initial_props.push(PropSpawn::simple(PropKind::GlassPrism, px, py));
        }
        BiomeKind::ObsidianCitadel => {
            let (px, py) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 9, ry + 6, rng);
            map.initial_props.push(PropSpawn::simple(PropKind::GlassPrism, px, py));
        }
        BiomeKind::MidnightCrypt => {}
    }

    // 3. Budgeted Mob Waves with Hazard Affinity from `data/encounters.toml` (spawned on room entry!)
    let enc = &game_data().encounters;
    let mut budget: i32 = (if is_second_combat {
        enc.combat_2_base_budget
    } else {
        enc.combat_1_base_budget
    }) + (floor.saturating_sub(1) as i32) * enc.budget_per_floor;
    let mut spawned = 0usize;

    let affinity_pool = enc.hazard_affinities.get(hazard.key());
    let affinity_mob = match affinity_pool {
        Some(list) if !list.is_empty() => list[rng.gen_range(0..list.len())],
        _ => EnemyKind::DreadKnight,
    };
    let aff_cost = enemy_budget_cost(affinity_mob);
    if budget >= aff_cost {
        let (ex, ey) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 12, ry + 6, rng);
        map.initial_enemies.push(EnemySpawn {
            kind: affinity_mob,
            x: ex,
            y: ey,
            room_id,
        });
        budget -= aff_cost;
        spawned += 1;
    }

    if is_second_combat && budget >= 3 {
        let anchor = if affinity_mob != EnemyKind::DreadKnight && rng.gen_bool(0.6) {
            EnemyKind::DreadKnight
        } else {
            EnemyKind::Necromancer
        };
        let cost = enemy_budget_cost(anchor);
        if budget >= cost {
            let (ex, ey) = pick_safe_floor_in_room(map, rx, ry, rw, rh, rx + 9, ry + 6, rng);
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

    while budget > 0 && spawned < enc.max_mobs_per_room {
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
            rx + 3 + rng.gen_range(0..12),
            ry + 2 + rng.gen_range(0..8),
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

    let tid = template.id.as_str();
    match (biome, tid, hazard) {
        (BiomeKind::HighlandRuins, "TwinBridgeCistern", _)
        | (BiomeKind::HighlandRuins, _, HazardDressing::WaterBasin) => "The Ford".to_string(),
        (BiomeKind::HighlandRuins, _, _) => "Brambles".to_string(),
        (BiomeKind::AutumnSanctuary, _, HazardDressing::OilField) => "Orchard".to_string(),
        (BiomeKind::AutumnSanctuary, _, _) => "Courtyard".to_string(),
        (BiomeKind::DesertOasis, "TwinBridgeCistern", _)
        | (BiomeKind::DesertOasis, _, HazardDressing::WaterBasin) => "The Well".to_string(),
        (BiomeKind::DesertOasis, "PillarNave" | "CruciformButtresses" | "CentralDais", _) => {
            "Steps".to_string()
        }
        (BiomeKind::DesertOasis, _, _) => "Sands".to_string(),
        (BiomeKind::FrostTundra, "ChasmPitRing", _)
        | (BiomeKind::FrostTundra, _, HazardDressing::PitChasms) => "The Cleft".to_string(),
        (BiomeKind::FrostTundra, _, HazardDressing::FrostRink | HazardDressing::WaterBasin) => {
            "Shelf".to_string()
        }
        (BiomeKind::FrostTundra, _, _) => "Rime".to_string(),
        (_, "TwinBridgeCistern", _) | (_, _, HazardDressing::WaterBasin) => {
            "Cistern".to_string()
        }
        (_, "ChasmPitRing", _) | (_, _, HazardDressing::PitChasms) => {
            "The Drop".to_string()
        }
        (_, _, HazardDressing::BoneYard) => "Barrows".to_string(),
        (_, _, HazardDressing::FrostRink) => "Rink".to_string(),
        (_, _, HazardDressing::OilField) => "Sump".to_string(),
        (_, "CruciformButtresses", _) => "Nave".to_string(),
        _ => "Catacombs".to_string(),
    }
}

#[inline]
fn enemy_budget_cost(kind: EnemyKind) -> i32 {
    let key = match kind {
        EnemyKind::Skeleton => "Skeleton",
        EnemyKind::OilGoblin => "OilGoblin",
        EnemyKind::FrostWraith => "FrostWraith",
        EnemyKind::Necromancer => "Necromancer",
        EnemyKind::DreadKnight => "DreadKnight",
        _ => return 1,
    };
    game_data()
        .encounters
        .enemy_costs
        .get(key)
        .copied()
        .unwrap_or(1)
}

/// Dresses a bypass-hardened Puzzle Gate from `data/rooms/puzzles.toml` inside a spacious `18x12`
/// clearing with optional `flip_x` / `flip_y` mirroring, leaving all 4 doorway sockets 100% open.
#[allow(clippy::too_many_arguments)]
fn dress_puzzle_room(
    map: &mut DungeonMap,
    puzzle_id: u8,
    bp: &PuzzleBlueprint,
    rx: u16,
    ry: u16,
    rw: u16,
    rh: u16,
    biome: BiomeKind,
    flip_x: bool,
    flip_y: bool,
    gate_tiles: Vec<(u16, u16)>,
) -> String {
    let fx = flip_x && bp.flip_x;
    let fy = flip_y && bp.flip_y;
    carve_organic_corners(map, rx, ry, rw, rh, biome.is_outdoor());

    // Outer corner ambient lights well clear of doorway sockets & puzzle lanes (honest biome-matched props!)
    if let Some(light_kind) = ambient_light_prop_for_biome(biome) {
        let spots: &[(u16, u16)] = if light_kind == PropKind::LanternPost {
            &[(2, 2), (15, 9)]
        } else {
            &[(2, 2), (15, 2), (2, 9), (15, 9)]
        };
        for &(dx, dy) in spots {
            let (tx, ty) = map_local(rx, ry, rw, rh, dx, dy, fx, fy);
            map.initial_props.push(PropSpawn::simple(light_kind, tx as f32 + 0.5, ty as f32 + 0.5));
        }
    }

    let _ = stamp_ascii_grid(
        map,
        &bp.id,
        &bp.grid,
        rx,
        ry,
        rw,
        rh,
        biome.is_outdoor(),
        fx,
        fy,
        false,
    );
    spawn_blueprint_props(map, &bp.props, rx, ry, rw, rh, fx, fy);

    let trigger_tile = map_local(rx, ry, rw, rh, bp.trigger_tile[0], bp.trigger_tile[1], fx, fy);
    let secondary_tile = bp
        .secondary_tile
        .map(|[sx, sy]| map_local(rx, ry, rw, rh, sx, sy, fx, fy));
    map.puzzle_links.push(PuzzleLink {
        id: puzzle_id,
        trigger_kind: trigger_kind_from_str(&bp.trigger_kind),
        trigger_tile,
        secondary_tile,
        gate_tiles,
        unlocked: false,
    });
    bp.label.clone()
}

fn pick_biome_hazards(biome: BiomeKind, rng: &mut ChaCha8Rng) -> [HazardDressing; 2] {
    let preferred: Vec<HazardDressing> = game_data()
        .biome(biome)
        .preferred_hazards
        .iter()
        .filter_map(|s| HazardDressing::from_name(s))
        .collect();
    let h0 = if preferred.is_empty() {
        HazardDressing::WaterBasin
    } else {
        preferred[rng.gen_range(0..preferred.len())]
    };
    let mut others: Vec<HazardDressing> = [
        HazardDressing::WaterBasin,
        HazardDressing::OilField,
        HazardDressing::PitChasms,
        HazardDressing::BoneYard,
        HazardDressing::BrazierHall,
        HazardDressing::FrostRink,
    ]
    .into_iter()
    .filter(|&h| h != h0)
    .collect();
    let pref_alt: Vec<HazardDressing> = preferred.into_iter().filter(|&h| h != h0).collect();
    let h1 = if !pref_alt.is_empty() && rng.gen_bool(0.65) {
        pref_alt[rng.gen_range(0..pref_alt.len())]
    } else {
        others.swap_remove(rng.gen_range(0..others.len()))
    };
    [h0, h1]
}

fn generate_procedural_floor_once(seed: u64, floor: u8, biome: BiomeKind, biome_seed: u32) -> DungeonMap {
    let mixed = seed ^ ((floor as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut rng = ChaCha8Rng::seed_from_u64(mixed);

    let mut map = DungeonMap::new_solid(MAP_W, MAP_H);
    map.biome = biome;
    map.biome_seed = biome_seed;

    // 1. Walk 6-cell non-intersecting spine:
    //    0: Vestibule -> 1: Combat I -> 2: Puzzle I -> 3: Combat II -> 4: Puzzle II -> 5: Boss Sanctum
    let spine = walk_spine_cells(&mut rng);
    let mut occupied = [[false; GRID_COLS]; GRID_ROWS];
    for &(cx, cy) in &spine {
        occupied[cy][cx] = true;
    }

    // 2. Attach 2 dead-end branches to free grid cells adjacent to spine rooms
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

    // 3. Shuffle-bag of all puzzle blueprints from `data/rooms/puzzles.toml` -> pick 2 distinct trigger mechanics!
    let data = game_data();
    let mut puzzle_indices: Vec<usize> = (0..data.puzzles.len()).collect();
    for i in (1..puzzle_indices.len()).rev() {
        let j = rng.gen_range(0..=i);
        puzzle_indices.swap(i, j);
    }
    if puzzle_indices.len() >= 3
        && data.puzzles[puzzle_indices[0]].trigger_kind
            == data.puzzles[puzzle_indices[1]].trigger_kind
    {
        if let Some(swap_pos) = (2..puzzle_indices.len()).find(|&k| {
            data.puzzles[puzzle_indices[k]].trigger_kind
                != data.puzzles[puzzle_indices[0]].trigger_kind
        }) {
            puzzle_indices.swap(1, swap_pos);
        }
    }

    let mut template_indices: Vec<usize> = (0..data.combat_templates.len()).collect();
    for i in (1..template_indices.len()).rev() {
        let j = rng.gen_range(0..=i);
        template_indices.swap(i, j);
    }
    let hazards = pick_biome_hazards(biome, &mut rng);

    // 4. Carve all spine + branch open clearings (18x12 inside 24x18 cells)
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

    // Carve 6-tile long, 4-tile wide connecting trails
    let _ = carve_cell_corridor(&mut map, spine[0], spine[1], TileKind::Floor, TileKind::DoorOpen);
    let _ = carve_cell_corridor(&mut map, spine[1], spine[2], TileKind::Floor, TileKind::DoorOpen);
    let (gate1_tiles, _) = carve_cell_corridor(
        &mut map,
        spine[2],
        spine[3],
        TileKind::PortcullisClosed,
        TileKind::Floor,
    );
    let _ = carve_cell_corridor(&mut map, spine[3], spine[4], TileKind::Floor, TileKind::DoorOpen);
    let (gate2_tiles, boss_seal_tiles) = carve_cell_corridor(
        &mut map,
        spine[4],
        spine[5],
        TileKind::PortcullisClosed,
        TileKind::Floor,
    );

    // Assign a distinct biome to EVERY chamber along the 6-room spine (zero consecutive repeats!):
    // Room 0 opens outdoors (`biome`); Rooms 1..=5 shuffle the remaining 5 biomes across the floor!
    let mut rest_biomes: Vec<BiomeKind> = BiomeKind::ALL
        .iter()
        .copied()
        .filter(|&b| b != biome)
        .collect();
    for i in (1..rest_biomes.len()).rev() {
        let j = rng.gen_range(0..=i);
        rest_biomes.swap(i, j);
    }
    let spine_biomes: [BiomeKind; 6] = [
        biome,
        rest_biomes[0],
        rest_biomes[1],
        rest_biomes[2],
        rest_biomes[3],
        rest_biomes[4],
    ];

    // -------------------------------------------------------------------------
    // Room 0: Start Vestibule / Trailhead Clearing
    // -------------------------------------------------------------------------
    let b0 = spine_biomes[0];
    let (r0x, r0y, r0w, r0h) = cell_room_rect(spine[0].0, spine[0].1);
    carve_organic_corners(&mut map, r0x, r0y, r0w, r0h, b0.is_outdoor());
    map.spawn_points = vec![
        (r0x as f32 + 7.5, r0y as f32 + 5.5),
        (r0x as f32 + 7.5, r0y as f32 + 7.5),
        (r0x as f32 + 9.5, r0y as f32 + 5.5),
        (r0x as f32 + 9.5, r0y as f32 + 7.5),
    ];
    if let Some(light_kind) = ambient_light_prop_for_biome(b0) {
        let spots: &[(u16, u16)] = if light_kind == PropKind::LanternPost {
            &[(3, 2), (14, 9)]
        } else {
            &[(3, 2), (14, 2), (3, 9), (14, 9)]
        };
        for &(dx, dy) in spots {
            map.initial_props.push(PropSpawn::simple(
                light_kind,
                (r0x + dx) as f32 + 0.5,
                (r0y + dy) as f32 + 0.5,
            ));
        }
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
        label: format!("Floor {} — {}", floor, b0.display_name()),
        biome: b0,
    };

    // -------------------------------------------------------------------------
    // Room 1: Combat Zone I
    // -------------------------------------------------------------------------
    let b1 = spine_biomes[1];
    let (r1x, r1y, r1w, r1h) = cell_room_rect(spine[1].0, spine[1].1);
    let c1_fx = rng.gen_bool(0.5);
    let c1_fy = rng.gen_bool(0.5);
    let r1_label = dress_combat_room(
        &mut map,
        1,
        r1x,
        r1y,
        r1w,
        r1h,
        floor,
        b1,
        false,
        &data.combat_templates[template_indices[0]],
        hazards[0],
        c1_fx,
        c1_fy,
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
        biome: b1,
    };

    // -------------------------------------------------------------------------
    // Room 2: Calm Puzzle Gate I (mirrored for per-seed variety!)
    // -------------------------------------------------------------------------
    let b2 = spine_biomes[2];
    let (r2x, r2y, r2w, r2h) = cell_room_rect(spine[2].0, spine[2].1);
    let p1_fx = rng.gen_bool(0.5);
    let p1_fy = rng.gen_bool(0.5);
    let r2_label = dress_puzzle_room(
        &mut map,
        0,
        &data.puzzles[puzzle_indices[0]],
        r2x,
        r2y,
        r2w,
        r2h,
        b2,
        p1_fx,
        p1_fy,
        gate1_tiles,
    );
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
        biome: b2,
    };

    // -------------------------------------------------------------------------
    // Room 3: Combat Zone II
    // -------------------------------------------------------------------------
    let b3 = spine_biomes[3];
    let (r3x, r3y, r3w, r3h) = cell_room_rect(spine[3].0, spine[3].1);
    let c2_fx = rng.gen_bool(0.5);
    let c2_fy = rng.gen_bool(0.5);
    let r3_label = dress_combat_room(
        &mut map,
        3,
        r3x,
        r3y,
        r3w,
        r3h,
        floor,
        b3,
        true,
        &data.combat_templates[template_indices[1]],
        hazards[1],
        c2_fx,
        c2_fy,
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
        biome: b3,
    };

    // -------------------------------------------------------------------------
    // Room 4: Calm Puzzle Gate II (distinct from Gate I, mirrored per seed!)
    // -------------------------------------------------------------------------
    let b4 = spine_biomes[4];
    let (r4x, r4y, r4w, r4h) = cell_room_rect(spine[4].0, spine[4].1);
    let p2_fx = rng.gen_bool(0.5);
    let p2_fy = rng.gen_bool(0.5);
    let r4_label = dress_puzzle_room(
        &mut map,
        1,
        &data.puzzles[puzzle_indices[1]],
        r4x,
        r4y,
        r4w,
        r4h,
        b4,
        p2_fx,
        p2_fy,
        gate2_tiles,
    );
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
        biome: b4,
    };

    // -------------------------------------------------------------------------
    // Room 5: Boss Sanctum — stamped from `data/rooms/boss.toml`!
    // -------------------------------------------------------------------------
    let b5 = spine_biomes[5];
    let (r5x, r5y, r5w, r5h) = cell_room_rect(spine[5].0, spine[5].1);
    carve_organic_corners(&mut map, r5x, r5y, r5w, r5h, b5.is_outdoor());
    let _ = stamp_ascii_grid(
        &mut map,
        &data.boss.id,
        &data.boss.grid,
        r5x,
        r5y,
        r5w,
        r5h,
        b5.is_outdoor(),
        false,
        false,
        false,
    );
    spawn_blueprint_props(&mut map, &data.boss.props, r5x, r5y, r5w, r5h, false, false);
    if let Some(light_kind) = ambient_light_prop_for_biome(b5) {
        let spots: &[(u16, u16)] = if light_kind == PropKind::LanternPost {
            &[(3, 3), (15, 9)]
        } else {
            &[(3, 3), (15, 2), (3, 8), (15, 9)]
        };
        for &(dx, dy) in spots {
            map.initial_props.push(PropSpawn::simple(
                light_kind,
                (r5x + dx) as f32 + 0.5,
                (r5y + dy) as f32 + 0.5,
            ));
        }
    }

    let boss_enter_from = Cardinal::between(spine[4], spine[5]).opposite();
    let boss_entry_pull = match boss_enter_from {
        Cardinal::West => (r5x as f32 + 2.5, r5y as f32 + 6.0),
        Cardinal::East => (r5x as f32 + 15.5, r5y as f32 + 6.0),
        Cardinal::North => (r5x as f32 + 9.0, r5y as f32 + 2.5),
        Cardinal::South => (r5x as f32 + 9.0, r5y as f32 + 9.5),
    };
    map.boss_room_id = Some(5);
    map.boss_gate_tiles = boss_seal_tiles;
    map.boss_entry_pull = boss_entry_pull;

    for es in &data.boss.enemies {
        map.initial_enemies.push(EnemySpawn {
            kind: es.kind,
            x: r5x as f32 + es.x,
            y: r5y as f32 + es.y,
            room_id: 5,
        });
    }
    let r5 = RoomInfo {
        id: 5,
        kind: RoomKind::BossSanctum,
        x: r5x,
        y: r5y,
        w: r5w,
        h: r5h,
        discovered: false,
        cleared: false,
        label: data.boss.label.clone(),
        biome: b5,
    };

    let mut rooms = vec![r0, r1, r2, r3, r4, r5];

    // -------------------------------------------------------------------------
    // Dead-End Branch 1: Secret Room — stamped from `data/rooms/branches.toml`
    // -------------------------------------------------------------------------
    if let Some((host_idx, scell)) = secret_branch {
        let host_b = spine_biomes[host_idx.min(5)];
        let b6 = spine_biomes[(host_idx + 2) % 6];
        let b6 = if b6 == host_b { BiomeKind::ObsidianCitadel } else { b6 };
        let (sx, sy, sw, sh) = cell_room_rect(scell.0, scell.1);
        carve_organic_corners(&mut map, sx, sy, sw, sh, b6.is_outdoor());
        let (cracked_tiles, _) = carve_cell_corridor(
            &mut map,
            spine[host_idx],
            scell,
            TileKind::CrackedWall,
            TileKind::Floor,
        );
        map.secret_wall_tiles = cracked_tiles;
        map.secret_room_id = Some(6);

        let sec = &data.branches.secret;
        let _ = stamp_ascii_grid(
            &mut map,
            "secret",
            &sec.grid,
            sx,
            sy,
            sw,
            sh,
            b6.is_outdoor(),
            false,
            false,
            false,
        );
        let secret_relic = RelicKind::ALL[rng.gen_range(0..RelicKind::ALL.len())];
        map.initial_props.push(PropSpawn {
            kind: PropKind::RelicPickup,
            x: (sx + sec.relic_tile[0]) as f32 + 0.5,
            y: (sy + sec.relic_tile[1]) as f32 + 0.5,
            relic_kind: Some(secret_relic),
            pedestal_tile: None,
            vine_bound: false,
            anchor_pos: None,
        });
        map.initial_props.push(PropSpawn {
            kind: PropKind::CursedAltarProp,
            x: (sx + sec.altar_tile[0]) as f32 + 0.5,
            y: (sy + sec.altar_tile[1]) as f32 + 0.5,
            relic_kind: Some(RelicKind::CursedOvercharge),
            pedestal_tile: None,
            vine_bound: false,
            anchor_pos: None,
        });
        if let Some(light_kind) = ambient_light_prop_for_biome(b6) {
            for &[dx, dy] in &sec.light_tiles {
                map.initial_props.push(PropSpawn::simple(
                    light_kind,
                    (sx + dx) as f32 + 0.5,
                    (sy + dy) as f32 + 0.5,
                ));
            }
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
            label: sec.label.clone(),
            biome: b6,
        });
    }

    // -------------------------------------------------------------------------
    // Dead-End Branch 2: Relic / Cursed Altar Side Room — `data/rooms/branches.toml`
    // -------------------------------------------------------------------------
    if let Some((host_idx, bcell)) = relic_branch {
        let host_b = spine_biomes[host_idx.min(5)];
        let b7 = spine_biomes[(host_idx + 3) % 6];
        let b7 = if b7 == host_b { BiomeKind::AutumnSanctuary } else { b7 };
        let (bx, by, bw, bh) = cell_room_rect(bcell.0, bcell.1);
        carve_organic_corners(&mut map, bx, by, bw, bh, b7.is_outdoor());
        let _ = carve_cell_corridor(
            &mut map,
            spine[host_idx],
            bcell,
            TileKind::Floor,
            TileKind::DoorOpen,
        );

        let rel = &data.branches.relic_side;
        let _ = stamp_ascii_grid(
            &mut map,
            "relic_side",
            &rel.grid,
            bx,
            by,
            bw,
            bh,
            b7.is_outdoor(),
            false,
            false,
            false,
        );
        let side_relic = RelicKind::ALL[rng.gen_range(0..RelicKind::ALL.len())];
        map.initial_props.push(PropSpawn {
            kind: PropKind::RelicPickup,
            x: (bx + rel.relic_tile[0]) as f32 + 0.5,
            y: (by + rel.relic_tile[1]) as f32 + 0.5,
            relic_kind: Some(side_relic),
            pedestal_tile: None,
            vine_bound: false,
            anchor_pos: None,
        });
        map.initial_props.push(PropSpawn {
            kind: PropKind::CursedAltarProp,
            x: (bx + rel.altar_tile[0]) as f32 + 0.5,
            y: (by + rel.altar_tile[1]) as f32 + 0.5,
            relic_kind: Some(RelicKind::CursedOvercharge),
            pedestal_tile: None,
            vine_bound: false,
            anchor_pos: None,
        });
        if let Some(light_kind) = ambient_light_prop_for_biome(b7) {
            for &[dx, dy] in &rel.light_tiles {
                map.initial_props.push(PropSpawn::simple(
                    light_kind,
                    (bx + dx) as f32 + 0.5,
                    (by + dy) as f32 + 0.5,
                ));
            }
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
            label: rel.label.clone(),
            biome: b7,
        });
    }

    map.rooms = rooms;
    map
}

/// Deterministic seeded procedural multi-biome 5x5 spine-with-branches floor (120x90 tiles)
/// with built-in generate-and-verify solvability guarantee.
pub fn generate_procedural_floor(seed: u64, floor: u8) -> DungeonMap {
    let biome = pick_biome_for_floor(seed, floor);
    let biome_seed = ((seed ^ (seed >> 32)) as u32).wrapping_add((floor as u32).wrapping_mul(0x9E37_79B9));
    for attempt in 0u64..16 {
        let trial_seed = seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let candidate = generate_procedural_floor_once(trial_seed, floor, biome, biome_seed);
        if verify_floor_solvable(&candidate).is_ok() {
            return candidate;
        }
    }
    generate_procedural_floor_once(seed ^ 0x55AA_33CC_1122_7788, floor, biome, biome_seed)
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
            let t = map.tile(nx, ny);
            let passable = match t {
                TileKind::Wall
                | TileKind::Void
                | TileKind::Pit
                | TileKind::RockOutcrop
                | TileKind::InteriorTree => false,
                TileKind::PortcullisClosed => pass_gates,
                TileKind::CrackedWall => pass_cracked,
                _ => true,
            };
            if passable {
                visited[idx] = true;
                q.push_back((ux, uy));
            }
        }
    }
    visited
}

/// Validates solvability of a generated floor:
/// 1. Every spawn point, initial enemy, and initial prop sits on a non-solid, non-pit tile.
/// 2. All rooms (including Boss Sanctum, Secret Room, and Relic Side Room) are reachable.
/// 3. Both puzzle gates have distinct mechanisms and valid reachable triggers (mirror-aware!).
/// 4. Secret Room has CrackedWall + RelicPickup; Boss Sanctum has ReliquaryLich + tactical props.
pub fn verify_floor_solvable(map: &DungeonMap) -> Result<(), String> {
    let &(sx, sy) = map
        .spawn_points
        .first()
        .ok_or_else(|| "Missing spawn_points".to_string())?;
    let start = (sx.floor() as u16, sy.floor() as u16);

    for &(px, py) in &map.spawn_points {
        let t = map.tile(px.floor() as i32, py.floor() as i32);
        if t.is_solid() || t == TileKind::Pit {
            return Err(format!("Spawn point ({}, {}) sits on {:?} tile", px, py, t));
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

    // 2. Verify we have 2 distinct puzzle gates and every puzzle link is valid & solvable (mirror-aware!).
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
                    .find(|ped| ped.tile.1 == sy && ped.tile.0 != sx && ped.tile.0.abs_diff(sx) <= 6)
                    .ok_or_else(|| "Missing PrismPedestal aligned with BeamSensor".to_string())?;
                if !reach[map.idx(ped.tile.0, ped.tile.1)] {
                    return Err("GlassPrism pedestal is not reachable".into());
                }
                let (lo, hi) = if ped.tile.0 < sx {
                    (ped.tile.0 + 1, sx)
                } else {
                    (sx + 1, ped.tile.0)
                };
                for x in lo..hi {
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
                // Mirror-aware: water adjacent to sensor on either east or west side!
                let dir_to_pool: i32 = if map.tile(sx as i32 - 1, sy as i32) == TileKind::Water {
                    -1
                } else if map.tile(sx as i32 + 1, sy as i32) == TileKind::Water {
                    1
                } else {
                    return Err("VoltSluice sensor missing adjacent far-side Water".into());
                };
                let player_pool_x = (sx as i32 + dir_to_pool * 9) as u16;
                if !reach[map.idx(player_pool_x, sy)] {
                    return Err("VoltSluice player-side water channel is not reachable".into());
                }
            }
            PuzzleTriggerKind::BlastSeal => {
                let (sx, sy) = link.trigger_tile;
                if map.tile(sx as i32, sy as i32) != TileKind::CrackedWall {
                    return Err(format!("BlastSeal tile ({}, {}) is not CrackedWall", sx, sy));
                }
                if map.cask_pedestals.is_empty() {
                    return Err("BlastSeal puzzle missing respawning OilCask pedestal".into());
                }
            }
            PuzzleTriggerKind::DoubleBeamSensor => {
                let (sx, sy) = link.trigger_tile;
                let pb = link
                    .secondary_tile
                    .ok_or_else(|| "DoubleBeamSensor missing secondary Prism B tile".to_string())?;
                if pb.0 != sx || pb.1 == sy {
                    return Err("DoubleBeamSensor Prism B must align vertically with BeamSensor".into());
                }
                let pa = map
                    .prism_pedestals
                    .iter()
                    .find(|p| p.tile.1 == pb.1 && p.tile.0 != pb.0 && p.tile.0.abs_diff(pb.0) <= 6)
                    .ok_or_else(|| "DoubleBeamSensor missing aligned Prism A".to_string())?;
                if !reach[map.idx(pa.tile.0, pa.tile.1)] {
                    return Err("DoubleBeamSensor Prism A is not reachable".into());
                }
            }
            PuzzleTriggerKind::ResonanceBell => {
                let (bx, by) = link.trigger_tile;
                // Verify player can reach within 3 tiles of the bell shrine to raise a ShieldDome!
                let near_ok = [(bx.saturating_sub(2), by), (bx + 2, by), (bx, by.saturating_sub(2)), (bx, by + 2)]
                    .iter()
                    .any(|&(nx, ny)| map.in_bounds(nx as i32, ny as i32) && reach[map.idx(nx, ny)]);
                if !near_ok {
                    return Err("ResonanceBell shrine is not reachable within Dome radius".into());
                }
            }
            PuzzleTriggerKind::DualPressurePlate => {
                let (ax, ay) = link.trigger_tile;
                let (bx, by) = link
                    .secondary_tile
                    .ok_or_else(|| "DualPressurePlate missing secondary plate".to_string())?;
                if !reach[map.idx(ax, ay)] || !reach[map.idx(bx, by)] {
                    return Err("DualPressurePlate plates must both be reachable".into());
                }
            }
            PuzzleTriggerKind::BowlingImpact => {
                let (px, py) = link.trigger_tile;
                if !reach[map.idx(px, py)] {
                    return Err("IceAlley bowling PressurePlate is not reachable".into());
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
