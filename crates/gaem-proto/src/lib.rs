use serde::{Deserialize, Serialize};

pub mod movement;

/// Wire protocol version checked during WebSocket `Welcome` handshake so stale
/// browser tabs detect breaking protocol deployments and cleanly auto-reload.
pub const PROTOCOL_VERSION: u32 = 7;

pub type PlayerId = u32;
pub type EntityId = u32;

/// The 4 core spell elements in GAEM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Element {
    Fire = 0,
    Ice = 1,
    Shock = 2,
    Shield = 3,
}

impl Element {
    pub const ALL: [Element; 4] = [Element::Fire, Element::Ice, Element::Shock, Element::Shield];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Element::Fire),
            1 => Some(Element::Ice),
            2 => Some(Element::Shock),
            3 => Some(Element::Shield),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Element::Fire => "Fire",
            Element::Ice => "Ice",
            Element::Shock => "Shock",
            Element::Shield => "Shield",
        }
    }

    /// Vivid jewel-tone RGB matching Concept A (Midnight Crypt).
    pub fn rgb(self) -> [u8; 3] {
        match self {
            Element::Fire => [255, 118, 42],
            Element::Ice => [88, 224, 255],
            Element::Shock => [255, 232, 74],
            Element::Shield => [194, 108, 255],
        }
    }
}

/// How queued elements are released.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CastMode {
    Forward,
    SelfCast,
    AoE,
}

/// Channeled continuous stream types (held while casting forward).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChannelKind {
    ShockBeam,
    CryoBeam,
    Flamethrower,
}

/// Midnight Crypt wizard robe palette options (swapped in WGSL).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[repr(u8)]
pub enum RobeColor {
    #[default]
    Crimson = 0,
    Teal = 1,
    Amethyst = 2,
    Ochre = 3,
    Emerald = 4,
    Cobalt = 5,
    Rose = 6,
    Bone = 7,
}

impl RobeColor {
    pub const ALL: [RobeColor; 8] = [
        RobeColor::Crimson,
        RobeColor::Teal,
        RobeColor::Amethyst,
        RobeColor::Ochre,
        RobeColor::Emerald,
        RobeColor::Cobalt,
        RobeColor::Rose,
        RobeColor::Bone,
    ];

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => RobeColor::Crimson,
            1 => RobeColor::Teal,
            2 => RobeColor::Amethyst,
            3 => RobeColor::Ochre,
            4 => RobeColor::Emerald,
            5 => RobeColor::Cobalt,
            6 => RobeColor::Rose,
            7 => RobeColor::Bone,
            _ => RobeColor::Crimson,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            RobeColor::Crimson => "Crimson",
            RobeColor::Teal => "Teal",
            RobeColor::Amethyst => "Amethyst",
            RobeColor::Ochre => "Ochre",
            RobeColor::Emerald => "Emerald",
            RobeColor::Cobalt => "Cobalt",
            RobeColor::Rose => "Rose",
            RobeColor::Bone => "Bone",
        }
    }

    /// Primary and shadow RGB colors for robe palette swapping.
    pub fn palette(self) -> ([u8; 3], [u8; 3]) {
        match self {
            RobeColor::Crimson => ([198, 44, 62], [116, 22, 42]),
            RobeColor::Teal => ([46, 174, 178], [22, 92, 108]),
            RobeColor::Amethyst => ([152, 76, 214], [82, 36, 128]),
            RobeColor::Ochre => ([218, 152, 48], [132, 78, 22]),
            RobeColor::Emerald => ([56, 184, 108], [26, 98, 62]),
            RobeColor::Cobalt => ([68, 118, 226], [34, 58, 134]),
            RobeColor::Rose => ([224, 96, 156], [132, 42, 86]),
            RobeColor::Bone => ([218, 212, 198], [128, 122, 118]),
        }
    }
}

/// Playful 8-bit headgear choices persisted per wizard profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[repr(u8)]
pub enum WizardHat {
    #[default]
    PointedHood = 0,
    TinBucket = 1,
    SparkCrown = 2,
    PlagueBeak = 3,
    JesterCowl = 4,
}

impl WizardHat {
    pub const ALL: [WizardHat; 5] = [
        WizardHat::PointedHood,
        WizardHat::TinBucket,
        WizardHat::SparkCrown,
        WizardHat::PlagueBeak,
        WizardHat::JesterCowl,
    ];

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => WizardHat::PointedHood,
            1 => WizardHat::TinBucket,
            2 => WizardHat::SparkCrown,
            3 => WizardHat::PlagueBeak,
            4 => WizardHat::JesterCowl,
            _ => WizardHat::PointedHood,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            WizardHat::PointedHood => "Hood",
            WizardHat::TinBucket => "Tin Bucket",
            WizardHat::SparkCrown => "Spark Crown",
            WizardHat::PlagueBeak => "Plague Beak",
            WizardHat::JesterCowl => "Jester Cowl",
        }
    }
}

/// Binding-of-Isaac style rule-bending relics picked during runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum RelicKind {
    /// Melting Ice with Fire triggers a violent Steam Explosion.
    SteamDetonator = 0,
    /// Cremating Bone-Piles spawns a friendly flaming skull minion.
    BoneSpark = 1,
    /// Glass Prisms split beams into 3-way fans instead of 2-way.
    PrismSplit = 2,
    /// Faster sliding & +50% impact damage on Ice / Self-Freeze Bowling.
    FrostSkates = 3,
    /// Molten Bells pull foes inward before exploding wider.
    MoltenResonance = 4,
    /// Shock jumps +2 extra targets across Wet/Steam tiles.
    StaticChain = 5,
    /// Shield AoE shoves boulders, casks & foes 60% harder.
    HeavyShove = 6,
    /// Cursed Pact: 3-element casts deal +45% damage, take +20% damage.
    CursedOvercharge = 7,
}

impl RelicKind {
    pub const ALL: [RelicKind; 8] = [
        RelicKind::SteamDetonator,
        RelicKind::BoneSpark,
        RelicKind::PrismSplit,
        RelicKind::FrostSkates,
        RelicKind::MoltenResonance,
        RelicKind::StaticChain,
        RelicKind::HeavyShove,
        RelicKind::CursedOvercharge,
    ];

    pub fn name(self) -> &'static str {
        match self {
            RelicKind::SteamDetonator => "Kettle",
            RelicKind::BoneSpark => "Cinder",
            RelicKind::PrismSplit => "Tri-Lens",
            RelicKind::FrostSkates => "Skates",
            RelicKind::MoltenResonance => "Bellwax",
            RelicKind::StaticChain => "Braid",
            RelicKind::HeavyShove => "Knuckle",
            RelicKind::CursedOvercharge => "Halo",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            RelicKind::SteamDetonator => "Melting Ice with Fire triggers a Steam blast.",
            RelicKind::BoneSpark => "Cremating bones summons a friendly flaming skull.",
            RelicKind::PrismSplit => "Glass Prisms split beams into 3-way fans.",
            RelicKind::FrostSkates => "Faster Ice sliding & +50% Self-Freeze Bowling impact.",
            RelicKind::MoltenResonance => "Molten Bells pull foes in and blast wider.",
            RelicKind::StaticChain => "Shock arcs jump +2 extra Wet targets.",
            RelicKind::HeavyShove => "Shield AoE shoves boulders & foes 60% harder.",
            RelicKind::CursedOvercharge => "3-element spells +45% dmg; you take +20% dmg.",
        }
    }
}

/// Static dungeon base tile types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TileKind {
    Void = 0,
    Floor = 1,
    Wall = 2,
    CrackedWall = 3,
    Water = 4,
    Pit = 5,
    DoorOpen = 6,
    PortcullisClosed = 7,
    PortcullisOpen = 8,
    PressurePlate = 9,
    SummonCircle = 10,
    PrismPedestal = 11,
    RelicPedestal = 12,
    CursedAltar = 13,
    BeamSensor = 14,
    RockOutcrop = 15,
    InteriorTree = 16,
}

impl TileKind {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => TileKind::Void,
            1 => TileKind::Floor,
            2 => TileKind::Wall,
            3 => TileKind::CrackedWall,
            4 => TileKind::Water,
            5 => TileKind::Pit,
            6 => TileKind::DoorOpen,
            7 => TileKind::PortcullisClosed,
            8 => TileKind::PortcullisOpen,
            9 => TileKind::PressurePlate,
            10 => TileKind::SummonCircle,
            11 => TileKind::PrismPedestal,
            12 => TileKind::RelicPedestal,
            13 => TileKind::CursedAltar,
            14 => TileKind::BeamSensor,
            15 => TileKind::RockOutcrop,
            16 => TileKind::InteriorTree,
            _ => TileKind::Void,
        }
    }

    pub fn is_solid(self) -> bool {
        matches!(
            self,
            TileKind::Void
                | TileKind::Wall
                | TileKind::CrackedWall
                | TileKind::PortcullisClosed
                | TileKind::RockOutcrop
                | TileKind::InteriorTree
        )
    }

    pub fn blocks_light(self) -> bool {
        matches!(
            self,
            TileKind::Wall | TileKind::CrackedWall | TileKind::RockOutcrop | TileKind::InteriorTree
        )
    }
}

/// Dynamic elemental floor alchemy overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[repr(u8)]
pub enum TileOverlayKind {
    #[default]
    None = 0,
    Ice = 1,
    Fire = 2,
    Oil = 3,
    Steam = 4,
    Electrified = 5,
    GlassShards = 6,
    Vines = 7,
    Web = 8,
}

impl TileOverlayKind {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => TileOverlayKind::Ice,
            2 => TileOverlayKind::Fire,
            3 => TileOverlayKind::Oil,
            4 => TileOverlayKind::Steam,
            5 => TileOverlayKind::Electrified,
            6 => TileOverlayKind::GlassShards,
            7 => TileOverlayKind::Vines,
            8 => TileOverlayKind::Web,
            _ => TileOverlayKind::None,
        }
    }
}

/// Visual & environmental biome palette for a floor or hub.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BiomeKind {
    #[default]
    HighlandRuins,
    AutumnSanctuary,
    DesertOasis,
    FrostTundra,
    MidnightCrypt,
    ObsidianCitadel,
}

impl BiomeKind {
    pub const ALL: [BiomeKind; 6] = [
        Self::HighlandRuins,
        Self::AutumnSanctuary,
        Self::DesertOasis,
        Self::FrostTundra,
        Self::MidnightCrypt,
        Self::ObsidianCitadel,
    ];

    pub fn index(self) -> u8 {
        match self {
            Self::HighlandRuins => 0,
            Self::AutumnSanctuary => 1,
            Self::DesertOasis => 2,
            Self::FrostTundra => 3,
            Self::MidnightCrypt => 4,
            Self::ObsidianCitadel => 5,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::HighlandRuins => "Meadow",
            Self::AutumnSanctuary => "The Glade",
            Self::DesertOasis => "Dunes",
            Self::FrostTundra => "Tundra",
            Self::MidnightCrypt => "The Crypt",
            Self::ObsidianCitadel => "Citadel",
        }
    }

    pub fn is_outdoor(self) -> bool {
        matches!(
            self,
            Self::HighlandRuins | Self::AutumnSanctuary | Self::DesertOasis | Self::FrostTundra
        )
    }
}

/// Summon portal telegraph shown on the ground before an enemy materializes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpawnTelegraph {
    pub x: f32,
    pub y: f32,
    /// 0.0..=1.0 summon portal buildup before enemy materializes.
    pub progress: f32,
    pub is_boss: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactTileMap {
    pub width: u16,
    pub height: u16,
    /// Monotonically increasing revision bumped whenever base tiles or dimensions change.
    #[serde(default)]
    pub tiles_rev: u32,
    /// Floor biome theme.
    #[serde(default)]
    pub biome: BiomeKind,
    /// Deterministic seed for biome foliage/stone variation.
    #[serde(default)]
    pub biome_seed: u32,
    /// RLE-encoded base tiles `[(tile_u8, run_len)]`, present only when tiles changed or on initial sync.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiles_rle: Option<Vec<(u8, u16)>>,
    /// Sparse active overlays `[(tile_index, overlay_u8)]` (omits `None` tiles).
    pub overlays_sparse: Vec<(u16, u8)>,
    pub rooms: Vec<RoomInfo>,
    pub active_room_id: u8,
}

#[inline]
fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

#[inline]
fn is_zero_u8(v: &u8) -> bool {
    *v == 0
}

#[inline]
fn is_false(v: &bool) -> bool {
    !*v
}

#[inline]
fn is_true(v: &bool) -> bool {
    *v
}

#[inline]
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactWorldSnapshot {
    pub tick: u64,
    pub time: f32,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub friendly_fire: bool,
    pub phase: GamePhase,
    pub map: CompactTileMap,
    pub players: Vec<PlayerSnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub enemies: Vec<EnemySnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub props: Vec<PropSnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub projectiles: Vec<ProjectileSnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub beams: Vec<BeamSegment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub singularities: Vec<SingularitySnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spawn_telegraphs: Vec<SpawnTelegraph>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub floating_texts: Vec<FloatingText>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<SimEvent>,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub summon_progress: f32,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub players_on_summon: u8,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub hitstop_secs: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub shake_intensity: f32,
}

impl CompactWorldSnapshot {
    pub fn rle_encode_tiles(tiles: &[TileKind]) -> Vec<(u8, u16)> {
        let mut rle: Vec<(u8, u16)> = Vec::with_capacity(256);
        for &t in tiles {
            let code = t as u8;
            if let Some(last) = rle.last_mut() {
                if last.0 == code && last.1 < u16::MAX {
                    last.1 += 1;
                    continue;
                }
            }
            rle.push((code, 1));
        }
        rle
    }

    pub fn from_world(snap: WorldSnapshot, include_tiles: bool) -> Self {
        let tiles_rle = if include_tiles {
            Some(Self::rle_encode_tiles(&snap.map.tiles))
        } else {
            None
        };

        let mut overlays_sparse = Vec::new();
        for (i, &ov) in snap.map.overlays.iter().enumerate() {
            if ov != TileOverlayKind::None {
                overlays_sparse.push((i as u16, ov as u8));
            }
        }

        Self {
            tick: snap.tick,
            time: snap.time,
            friendly_fire: snap.friendly_fire,
            phase: snap.phase,
            map: CompactTileMap {
                width: snap.map.width,
                height: snap.map.height,
                tiles_rev: snap.map.tiles_rev,
                biome: snap.map.biome,
                biome_seed: snap.map.biome_seed,
                tiles_rle,
                overlays_sparse,
                rooms: snap.map.rooms,
                active_room_id: snap.map.active_room_id,
            },
            players: snap.players,
            enemies: snap.enemies,
            props: snap.props,
            projectiles: snap.projectiles,
            beams: snap.beams,
            singularities: snap.singularities,
            spawn_telegraphs: snap.spawn_telegraphs,
            floating_texts: snap.floating_texts,
            events: snap.events,
            summon_progress: snap.summon_progress,
            players_on_summon: snap.players_on_summon,
            hitstop_secs: snap.hitstop_secs,
            shake_intensity: snap.shake_intensity,
        }
    }

    /// Decode this compact snapshot into `dst` in-place, reusing existing `tiles` and `overlays`
    /// allocations so 20Hz clients never clone 4,368-tile `Vec`s per tick.
    pub fn into_world_in_place(self, dst: &mut WorldSnapshot) {
        let total = (self.map.width as usize) * (self.map.height as usize);
        if let Some(rle) = self.map.tiles_rle {
            dst.map.tiles.clear();
            dst.map.tiles.reserve(total);
            for (code, count) in rle {
                let kind = TileKind::from_u8(code);
                for _ in 0..count {
                    dst.map.tiles.push(kind);
                }
            }
        }
        if dst.map.tiles.len() != total {
            dst.map.tiles.resize(total, TileKind::Void);
        }

        dst.map.overlays.clear();
        dst.map.overlays.resize(total, TileOverlayKind::None);
        for (idx, code) in self.map.overlays_sparse {
            if (idx as usize) < total {
                dst.map.overlays[idx as usize] = TileOverlayKind::from_u8(code);
            }
        }

        dst.tick = self.tick;
        dst.time = self.time;
        dst.friendly_fire = self.friendly_fire;
        dst.phase = self.phase;
        dst.map.width = self.map.width;
        dst.map.height = self.map.height;
        dst.map.tiles_rev = self.map.tiles_rev;
        dst.map.biome = self.map.biome;
        dst.map.biome_seed = self.map.biome_seed;
        dst.map.rooms = self.map.rooms;
        dst.map.active_room_id = self.map.active_room_id;
        dst.players = self.players;
        dst.enemies = self.enemies;
        dst.props = self.props;
        dst.projectiles = self.projectiles;
        dst.beams = self.beams;
        dst.singularities = self.singularities;
        dst.spawn_telegraphs = self.spawn_telegraphs;
        dst.floating_texts = self.floating_texts;
        dst.events = self.events;
        dst.summon_progress = self.summon_progress;
        dst.players_on_summon = self.players_on_summon;
        dst.hitstop_secs = self.hitstop_secs;
        dst.shake_intensity = self.shake_intensity;
    }

    pub fn into_world(self, cached_tiles: &mut Vec<TileKind>) -> WorldSnapshot {
        let total = (self.map.width as usize) * (self.map.height as usize);
        if let Some(rle) = self.map.tiles_rle {
            cached_tiles.clear();
            cached_tiles.reserve(total);
            for (code, count) in rle {
                let kind = TileKind::from_u8(code);
                for _ in 0..count {
                    cached_tiles.push(kind);
                }
            }
        }
        if cached_tiles.len() != total {
            cached_tiles.resize(total, TileKind::Void);
        }

        let mut overlays = vec![TileOverlayKind::None; total];
        for (idx, code) in self.map.overlays_sparse {
            if (idx as usize) < total {
                overlays[idx as usize] = TileOverlayKind::from_u8(code);
            }
        }

        WorldSnapshot {
            tick: self.tick,
            time: self.time,
            friendly_fire: self.friendly_fire,
            phase: self.phase,
            map: TileMapSnapshot {
                width: self.map.width,
                height: self.map.height,
                tiles_rev: self.map.tiles_rev,
                biome: self.map.biome,
                biome_seed: self.map.biome_seed,
                tiles: cached_tiles.clone(),
                overlays,
                rooms: self.map.rooms,
                active_room_id: self.map.active_room_id,
            },
            players: self.players,
            enemies: self.enemies,
            props: self.props,
            projectiles: self.projectiles,
            beams: self.beams,
            singularities: self.singularities,
            spawn_telegraphs: self.spawn_telegraphs,
            floating_texts: self.floating_texts,
            events: self.events,
            summon_progress: self.summon_progress,
            players_on_summon: self.players_on_summon,
            hitstop_secs: self.hitstop_secs,
            shake_intensity: self.shake_intensity,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoomKind {
    Hub,
    Combat,
    Puzzle,
    RelicSide,
    SecretRoom,
    BossSanctum,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoomInfo {
    pub id: u8,
    pub kind: RoomKind,
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
    pub discovered: bool,
    pub cleared: bool,
    pub label: String,
    /// Per-room biome palette so every chamber shifts cleanly into a new theme/biome!
    #[serde(default)]
    pub biome: BiomeKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TileMapSnapshot {
    pub width: u16,
    pub height: u16,
    #[serde(default)]
    pub tiles_rev: u32,
    #[serde(default)]
    pub biome: BiomeKind,
    #[serde(default)]
    pub biome_seed: u32,
    pub tiles: Vec<TileKind>,
    pub overlays: Vec<TileOverlayKind>,
    pub rooms: Vec<RoomInfo>,
    pub active_room_id: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum GamePhase {
    Hub,
    ActiveRun {
        floor: u8,
        seed: u64,
        elapsed_secs: f32,
        rooms_cleared: u8,
        total_combat_rooms: u8,
    },
    RelicDraft {
        floor: u8,
        choices: [RelicKind; 3],
        time_left: f32,
        picked_by: Vec<PlayerId>,
    },
    Victory {
        floor: u8,
        clear_secs: f32,
        seed: u64,
    },
    GameOver {
        floor: u8,
        rooms_cleared: u8,
        seed: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerSnapshot {
    pub id: PlayerId,
    /// Opaque public identifier derived from the private `account_id` (never exposes emails/PII).
    pub public_id: String,
    pub name: String,
    #[serde(default)]
    pub last_acked_seq: u32,
    pub x: f32,
    pub y: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub vx: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub vy: f32,
    pub aim_x: f32,
    pub aim_y: f32,
    pub hp: f32,
    pub max_hp: f32,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub alive: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub second_wind_ready: bool,
    pub robe: RobeColor,
    pub hat: WizardHat,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relics: Vec<RelicKind>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queue: Vec<Element>,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub status_wet: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub status_burn: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub status_frozen: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub self_frozen: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ward_element: Option<Element>,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub ward_hp: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channeling: Option<ChannelKind>,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub anim_frame: u8,
    #[serde(default, skip_serializing_if = "is_false")]
    pub facing_left: bool,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub hit_flash: f32,
    /// Remaining Mend/Heal cooldown in seconds (`0.0` when ready).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub heal_cd: f32,
    /// Maximum Mend/Heal cooldown duration in seconds (`4.5`).
    #[serde(default)]
    pub heal_max_cd: f32,
    /// Active Haste / Blink speed boost flag mirrored to client prediction.
    #[serde(default, skip_serializing_if = "is_false")]
    pub speed_boost: bool,
    /// Remaining post-hit invulnerability window in seconds.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub invuln_timer: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum EnemyKind {
    Skeleton = 0,
    Necromancer = 1,
    OilGoblin = 2,
    DreadKnight = 3,
    FrostWraith = 4,
    ReliquaryLich = 5,
    TrainingDummy = 6,
    FriendlySkull = 7,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnemySnapshot {
    pub id: EntityId,
    pub kind: EnemyKind,
    pub x: f32,
    pub y: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub vx: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub vy: f32,
    pub facing_x: f32,
    pub facing_y: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub radius: f32,
    #[serde(default, skip_serializing_if = "is_false")]
    pub ward_active: bool,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub ward_hp: f32,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub boss_phase: u8,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub status_wet: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub status_burn: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub status_frozen: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channeling_raise: Option<EntityId>,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub hit_flash: f32,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub anim_frame: u8,
    /// Telegraphed melee wind-up progress in `0.0..=1.0` prior to an enemy strike.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub melee_windup: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum PropKind {
    StoneBoulder = 0,
    OilCask = 1,
    GlassPrism = 2,
    BonePile = 3,
    ShieldMonolith = 4,
    ShieldDome = 5,
    MoltenBell = 6,
    IceWall = 7,
    Brazier = 8,
    RelicPickup = 9,
    CursedAltarProp = 10,
    MagmaMine = 11,
    TeslaTurret = 12,
    Campfire = 13,
    LanternPost = 14,
    ConduitGrate = 15,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropSnapshot {
    pub id: EntityId,
    pub kind: PropKind,
    pub x: f32,
    pub y: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub vx: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub vy: f32,
    pub radius: f32,
    pub hp: f32,
    pub max_hp: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub heat: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub charge: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub angle: f32,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub active: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<PlayerId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relic_kind: Option<RelicKind>,
    /// True when this prop is tangled in burnable vines (blocks Shield shoving until burned with Fire!).
    #[serde(default, skip_serializing_if = "is_false")]
    pub vine_bound: bool,
    /// Optional world X coordinate of the wall/tree/outcrop anchoring this prop's vine tether.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub anchor_x: f32,
    /// Optional world Y coordinate of the wall/tree/outcrop anchoring this prop's vine tether.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub anchor_y: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ProjectileKind {
    Fireball = 0,
    Icicle = 1,
    SteamOrb = 2,
    StormShard = 3,
    OilPot = 4,
    LichOrb = 5,
    MeteorShadow = 6,
    GlassShard = 7,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectileSnapshot {
    pub id: EntityId,
    pub kind: ProjectileKind,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub radius: f32,
    pub ttl: f32,
    pub owner: Option<PlayerId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeamSegment {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub kind: ChannelKind,
    pub width: f32,
    pub owner: Option<PlayerId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingularitySnapshot {
    pub id: EntityId,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub ttl: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FloatingText {
    pub id: u32,
    pub x: f32,
    pub y: f32,
    pub text: String,
    pub color: [u8; 3],
    pub ttl: f32,
    pub max_ttl: f32,
    pub scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SimEvent {
    SpellCast {
        x: f32,
        y: f32,
        elements: Vec<Element>,
        mode: CastMode,
        chant: String,
        player_id: PlayerId,
    },
    Explosion {
        x: f32,
        y: f32,
        radius: f32,
        element: Element,
    },
    PrismShatter {
        x: f32,
        y: f32,
        thermal: bool,
    },
    BoneCremate {
        x: f32,
        y: f32,
        sabotage: bool,
    },
    HitImpact {
        x: f32,
        y: f32,
        amount: f32,
        friendly_fire: bool,
        heavy: bool,
    },
    BeamCross {
        x: f32,
        y: f32,
    },
    SelfFreezeBowl {
        x: f32,
        y: f32,
    },
    BoulderCrush {
        x: f32,
        y: f32,
    },
    DoorOpened {
        x: f32,
        y: f32,
    },
    SecretFound {
        x: f32,
        y: f32,
    },
    PlayerDown {
        player_id: PlayerId,
        killer_name: String,
        friendly_fire: bool,
        epitaph: String,
    },
    PlayerRevived {
        player_id: PlayerId,
    },
    RelicPicked {
        player_id: PlayerId,
        relic: RelicKind,
    },
    BossWardBreak {
        x: f32,
        y: f32,
        phase: u8,
    },
    RunStarted {
        seed: u64,
        floor: u8,
    },
    RunVictory {
        floor: u8,
        clear_secs: f32,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSnapshot {
    pub tick: u64,
    pub time: f32,
    pub friendly_fire: bool,
    pub phase: GamePhase,
    pub map: TileMapSnapshot,
    pub players: Vec<PlayerSnapshot>,
    pub enemies: Vec<EnemySnapshot>,
    pub props: Vec<PropSnapshot>,
    pub projectiles: Vec<ProjectileSnapshot>,
    pub beams: Vec<BeamSegment>,
    pub singularities: Vec<SingularitySnapshot>,
    #[serde(default)]
    pub spawn_telegraphs: Vec<SpawnTelegraph>,
    pub floating_texts: Vec<FloatingText>,
    pub events: Vec<SimEvent>,
    pub summon_progress: f32,
    pub players_on_summon: u8,
    pub hitstop_secs: f32,
    pub shake_intensity: f32,
}

/// Ordered discrete input actions executed sequentially within a single tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InputAction {
    Push(Element),
    Clear,
    Cast(CastMode),
    Interact,
    CastHeal,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PlayerInput {
    #[serde(default)]
    pub seq: u32,
    #[serde(default)]
    pub move_x: f32,
    #[serde(default)]
    pub move_y: f32,
    #[serde(default)]
    pub aim_x: f32,
    #[serde(default)]
    pub aim_y: f32,
    /// Ordered discrete actions (preferred over legacy single-slot fields below).
    #[serde(default)]
    pub actions: Vec<InputAction>,
    #[serde(default)]
    pub queue_push: Option<Element>,
    #[serde(default)]
    pub queue_clear: bool,
    #[serde(default)]
    pub cast_forward_down: bool,
    #[serde(default)]
    pub cast_forward_trigger: bool,
    #[serde(default)]
    pub cast_self_trigger: bool,
    #[serde(default)]
    pub cast_aoe_trigger: bool,
    #[serde(default)]
    pub interact_trigger: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PlayerStats {
    pub best_floor: u32,
    pub fastest_lich_secs: Option<f32>,
    pub total_kills: u32,
    pub friendly_fire_kills: u32,
    pub runs_played: u32,
    pub runs_won: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccountProfile {
    pub account_id: String,
    pub display_name: String,
    pub robe: RobeColor,
    pub hat: WizardHat,
    pub stats: PlayerStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaderboardEntry {
    /// Opaque public identifier derived from the private `account_id` (never exposes emails/PII).
    pub public_id: String,
    pub display_name: String,
    pub robe: RobeColor,
    pub hat: WizardHat,
    pub stats: PlayerStats,
}

/// Derives a stable, opaque, non-PII public identifier from an internal `account_id`
/// (such as `"cf:alice@example.com"` or `"dev:local-wizard"`).
pub fn public_id_for_account(account_id: &str) -> String {
    // 64-bit FNV-1a with domain separator followed by SplitMix64 mixing.
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in b"gaem-public-id-v1:".iter().chain(account_id.as_bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d049bb133111eb);
    h ^= h >> 31;
    format!("w_{:012x}", h & 0x0000_ffff_ffff_ffff)
}

#[derive(Debug, Clone, Serialize)]
pub struct RobeMeta {
    pub id: RobeColor,
    pub name: &'static str,
    pub hex: String,
    pub rgb: [u8; 3],
}

#[derive(Debug, Clone, Serialize)]
pub struct HatMeta {
    pub id: WizardHat,
    pub label: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ElementMeta {
    pub id: Element,
    pub label: &'static str,
    pub hex: String,
    pub rgb: [u8; 3],
}

#[derive(Debug, Clone, Serialize)]
pub struct RelicMeta {
    pub id: RelicKind,
    pub name: &'static str,
    pub description: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct GameMetadata {
    pub robes: Vec<RobeMeta>,
    pub hats: Vec<HatMeta>,
    pub elements: Vec<ElementMeta>,
    pub relics: Vec<RelicMeta>,
}

/// Returns canonical JSON metadata for robes, hats, elements, and relics so thin
/// frontends (such as `web/main.js`) stay 100% in sync with `gaem-proto`.
pub fn metadata_json() -> String {
    let meta = GameMetadata {
        robes: RobeColor::ALL
            .iter()
            .map(|&r| {
                let (rgb, _) = r.palette();
                RobeMeta {
                    id: r,
                    name: r.name(),
                    hex: format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2]),
                    rgb,
                }
            })
            .collect(),
        hats: WizardHat::ALL
            .iter()
            .map(|&h| HatMeta {
                id: h,
                label: h.name(),
            })
            .collect(),
        elements: Element::ALL
            .iter()
            .map(|&e| {
                let rgb = e.rgb();
                ElementMeta {
                    id: e,
                    label: e.label(),
                    hex: format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2]),
                    rgb,
                }
            })
            .collect(),
        relics: RelicKind::ALL
            .iter()
            .map(|&rk| RelicMeta {
                id: rk,
                name: rk.name(),
                description: rk.description(),
            })
            .collect(),
    };
    serde_json::to_string(&meta).unwrap_or_else(|_| "{}".to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ClientMsg {
    Input(PlayerInput),
    SetLoadout {
        robe: RobeColor,
        hat: WizardHat,
        display_name: Option<String>,
    },
    ToggleFriendlyFire(bool),
    PickRelic(RelicKind),
    ContinueEndless,
    ReturnToHub,
    Ping(u64),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ServerMsg {
    Welcome {
        #[serde(default)]
        protocol_version: u32,
        player_id: PlayerId,
        account: AccountProfile,
        friendly_fire: bool,
    },
    Snapshot(WorldSnapshot),
    SnapshotCompact(CompactWorldSnapshot),
    Pong(u64),
    Error(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_id_is_deterministic_and_non_pii() {
        let a = public_id_for_account("cf:alice@example.com");
        let b = public_id_for_account("cf:alice@example.com");
        let c = public_id_for_account("cf:bob@example.com");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.starts_with("w_"));
        assert!(!a.contains("alice"));
        assert!(!a.contains("cf:"));
        assert!(!a.contains('@'));
    }

    #[test]
    fn input_action_and_legacy_player_input_serde() {
        let json = r#"{"seq":7,"move_x":1.0,"move_y":0.0,"actions":[{"Push":"Fire"},{"Push":"Ice"},{"Cast":"Forward"},"Clear","Interact","CastHeal"]}"#;
        let inp: PlayerInput = serde_json::from_str(json).unwrap();
        assert_eq!(inp.seq, 7);
        assert_eq!(
            inp.actions,
            vec![
                InputAction::Push(Element::Fire),
                InputAction::Push(Element::Ice),
                InputAction::Cast(CastMode::Forward),
                InputAction::Clear,
                InputAction::Interact,
                InputAction::CastHeal,
            ]
        );
        assert!(inp.queue_push.is_none());
        assert!(!inp.queue_clear);
    }

    #[test]
    fn metadata_json_is_valid() {
        let raw = metadata_json();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(v["robes"].as_array().unwrap().len(), RobeColor::ALL.len());
        assert_eq!(v["hats"].as_array().unwrap().len(), WizardHat::ALL.len());
        assert_eq!(v["elements"].as_array().unwrap().len(), Element::ALL.len());
        assert_eq!(v["relics"].as_array().unwrap().len(), RelicKind::ALL.len());
    }

    #[test]
    fn compact_snapshot_into_world_in_place_preserves_tiles_and_rev() {
        let initial = WorldSnapshot {
            tick: 1,
            time: 0.05,
            friendly_fire: true,
            phase: GamePhase::Hub,
            map: TileMapSnapshot {
                width: 2,
                height: 2,
                tiles_rev: 3,
                biome: BiomeKind::AutumnSanctuary,
                biome_seed: 0x5EED_1234,
                tiles: vec![
                    TileKind::Wall,
                    TileKind::Floor,
                    TileKind::Floor,
                    TileKind::Water,
                ],
                overlays: vec![
                    TileOverlayKind::None,
                    TileOverlayKind::Ice,
                    TileOverlayKind::None,
                    TileOverlayKind::Fire,
                ],
                rooms: vec![],
                active_room_id: 0,
            },
            players: vec![],
            enemies: vec![],
            props: vec![],
            projectiles: vec![],
            beams: vec![],
            singularities: vec![],
            spawn_telegraphs: vec![SpawnTelegraph {
                x: 4.5,
                y: 7.25,
                progress: 0.6,
                is_boss: false,
            }],
            floating_texts: vec![],
            events: vec![],
            summon_progress: 0.0,
            players_on_summon: 0,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
        };
        assert_eq!(BiomeKind::HighlandRuins.display_name(), "Meadow");
        assert_eq!(BiomeKind::AutumnSanctuary.display_name(), "The Glade");
        assert_eq!(BiomeKind::DesertOasis.display_name(), "Dunes");
        assert_eq!(BiomeKind::FrostTundra.display_name(), "Tundra");
        assert_eq!(BiomeKind::MidnightCrypt.display_name(), "The Crypt");
        assert_eq!(BiomeKind::ObsidianCitadel.display_name(), "Citadel");
        for (i, &b) in BiomeKind::ALL.iter().enumerate() {
            assert_eq!(b.index() as usize, i);
        }
        assert!(BiomeKind::HighlandRuins.is_outdoor());
        assert!(BiomeKind::AutumnSanctuary.is_outdoor());
        assert!(BiomeKind::DesertOasis.is_outdoor());
        assert!(BiomeKind::FrostTundra.is_outdoor());
        assert!(!BiomeKind::MidnightCrypt.is_outdoor());
        assert!(!BiomeKind::ObsidianCitadel.is_outdoor());

        let mut cache = Vec::new();
        let compact1 = CompactWorldSnapshot::from_world(initial.clone(), true);
        let compact1_rt: CompactWorldSnapshot =
            serde_json::from_str(&serde_json::to_string(&compact1).unwrap()).unwrap();
        let mut dst = compact1_rt.into_world(&mut cache);
        assert_eq!(dst.map.tiles_rev, 3);
        assert_eq!(dst.map.biome, BiomeKind::AutumnSanctuary);
        assert_eq!(dst.map.biome_seed, 0x5EED_1234);
        assert_eq!(dst.map.tiles, initial.map.tiles);
        assert_eq!(dst.map.overlays[1], TileOverlayKind::Ice);
        assert_eq!(dst.spawn_telegraphs, initial.spawn_telegraphs);

        // Second delta snapshot without tiles_rle should preserve tiles, update biome/seed & telegraphs, and clear old overlays.
        let mut second = initial;
        second.tick = 2;
        second.map.biome = BiomeKind::DesertOasis;
        second.map.biome_seed = 99;
        second.map.overlays = vec![TileOverlayKind::None; 4];
        second.map.overlays[2] = TileOverlayKind::Oil;
        second.spawn_telegraphs = vec![SpawnTelegraph {
            x: 12.0,
            y: 9.0,
            progress: 0.9,
            is_boss: true,
        }];
        let compact2 = CompactWorldSnapshot::from_world(second.clone(), false);
        let compact2_rt: CompactWorldSnapshot =
            serde_json::from_str(&serde_json::to_string(&compact2).unwrap()).unwrap();
        compact2_rt.into_world_in_place(&mut dst);
        assert_eq!(dst.tick, 2);
        assert_eq!(dst.map.tiles_rev, 3);
        assert_eq!(dst.map.biome, BiomeKind::DesertOasis);
        assert_eq!(dst.map.biome_seed, 99);
        assert_eq!(dst.map.tiles[0], TileKind::Wall);
        assert_eq!(dst.map.overlays[1], TileOverlayKind::None);
        assert_eq!(dst.map.overlays[2], TileOverlayKind::Oil);
        assert_eq!(dst.spawn_telegraphs, second.spawn_telegraphs);
    }

    #[test]
    fn welcome_protocol_version_roundtrip_and_legacy_default() {
        let msg = ServerMsg::Welcome {
            protocol_version: PROTOCOL_VERSION,
            player_id: 1,
            account: AccountProfile {
                account_id: "dev:test".into(),
                display_name: "Test".into(),
                robe: RobeColor::Crimson,
                hat: WizardHat::PointedHood,
                stats: PlayerStats::default(),
            },
            friendly_fire: true,
        };
        let encoded = serde_json::to_string(&msg).unwrap();
        let decoded: ServerMsg = serde_json::from_str(&encoded).unwrap();
        match decoded {
            ServerMsg::Welcome {
                protocol_version, ..
            } => assert_eq!(protocol_version, PROTOCOL_VERSION),
            _ => panic!("expected Welcome"),
        }

        // Legacy Welcome JSON without protocol_version field parses cleanly with 0.
        let legacy = r#"{"Welcome":{"player_id":1,"account":{"account_id":"dev:old","display_name":"Old","robe":"Crimson","hat":"PointedHood","stats":{"best_floor":0,"fastest_lich_secs":null,"total_kills":0,"friendly_fire_kills":0,"runs_played":0,"runs_won":0}},"friendly_fire":false}}"#;
        let parsed: ServerMsg = serde_json::from_str(legacy).unwrap();
        match parsed {
            ServerMsg::Welcome {
                protocol_version, ..
            } => assert_eq!(protocol_version, 0),
            _ => panic!("expected Welcome"),
        }
    }
}
