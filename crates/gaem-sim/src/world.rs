use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use gaem_proto::{
    public_id_for_account, BeamSegment, CastMode, ChannelKind, Element, EnemyKind, EnemySnapshot,
    EntityId, FloatingText, GamePhase, InputAction, PlayerId, PlayerInput, PlayerSnapshot,
    ProjectileKind, ProjectileSnapshot, PropKind, PropSnapshot, RelicKind, RobeColor, RoomKind,
    SimEvent, SingularitySnapshot, TileKind, TileMapSnapshot, TileOverlayKind, WizardHat,
    WorldSnapshot,
};
use glam::Vec2;
use rand::Rng;
use rand_chacha::{rand_core::SeedableRng, ChaCha8Rng};

use crate::dungeon::{
    build_hub_map, generate_procedural_floor, DungeonMap, PuzzleTriggerKind,
};
use crate::spells::{
    channel_kind_for_forward, classify_spell, generate_chant, NovaElement, SpellAction,
};

const PLAYER_RADIUS: f32 = 0.36;
const PLAYER_MOVE_SPEED: f32 = 5.4;
const PLAYER_MAX_HP: f32 = 100.0;
const CHANNEL_MAX_SECS: f32 = 2.8;
const PRISM_RESPAWN_SECS: f32 = 2.5;
const LICH_VULNERABLE_SECS: f32 = 8.0;
const MAX_ACTIONS_PER_TICK: usize = 8;
const MAX_LICH_BONE_PILES: usize = 10;
const DOT_HIT_SFX_COOLDOWN: f32 = 0.18;
const STEAM_DETONATOR_COOLDOWN: f32 = 0.25;
const FLOW_UNREACHABLE: u16 = u16::MAX;
const FLOW_CARDINAL_COST: u16 = 10;
const FLOW_DIAG_COST: u16 = 14;
const FLOW_HAZARD_PENALTY: u16 = 40;
const FLOW_RECOMPUTE_SECS: f32 = 0.20;
const DREAD_KNIGHT_TURN_RATE: f32 = 2.4;

const FF_EPITAPHS: [&str; 6] = [
    "Vaporized in the name of teamwork.",
    "Mistook a teammate for a skeleton.",
    "Learned the hard way about friendly fire.",
    "Turned into artisanal ash by a colleague.",
    "Stood slightly too close to the Molten Bell.",
    "Filed a formal HR complaint from the afterlife.",
];

const ENEMY_EPITAPHS: [&str; 5] = [
    "Out-boned by the local skeletons.",
    "Became permanent crypt decor.",
    "Forgot to freeze before bowling.",
    "Underestimated the Reliquary Lich.",
    "Tripped over an arcane hazard.",
];

/// Incremental account stat updates emitted by the simulation for persistence.
#[derive(Debug, Clone, Default)]
pub struct StatDelta {
    pub account_id: String,
    pub kills: u32,
    pub friendly_fire_kills: u32,
    pub best_floor: u32,
    pub lich_clear_secs: Option<f32>,
    pub run_started: bool,
    pub run_won: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DamageKind {
    Fire,
    Ice,
    Shock,
    Steam,
    Physical,
    Arcane,
}

impl DamageKind {
    fn to_element(self) -> Option<Element> {
        match self {
            DamageKind::Fire => Some(Element::Fire),
            DamageKind::Ice => Some(Element::Ice),
            DamageKind::Shock => Some(Element::Shock),
            DamageKind::Steam => Some(Element::Ice),
            DamageKind::Physical | DamageKind::Arcane => Some(Element::Shield),
        }
    }
}

#[derive(Debug, Clone)]
struct Player {
    id: PlayerId,
    account_id: String,
    name: String,
    pos: Vec2,
    vel: Vec2,
    aim: Vec2,
    hp: f32,
    max_hp: f32,
    alive: bool,
    second_wind_ready: bool,
    hub_revive_timer: f32,
    robe: RobeColor,
    hat: WizardHat,
    relics: Vec<RelicKind>,
    queue: Vec<Element>,
    status_wet: f32,
    status_burn: f32,
    status_frozen: f32,
    self_frozen: f32,
    ward_element: Option<Element>,
    ward_hp: f32,
    channeling: Option<ChannelKind>,
    channel_power: u8,
    channel_timer: f32,
    channel_just_started: bool,
    speed_boost_timer: f32,
    anim_time: f32,
    facing_left: bool,
    hit_flash: f32,
    hit_sfx_cd: f32,
    steam_detonator_cd: f32,
    flame_grace_timer: f32,
    last_acked_seq: u32,
    did_interact_this_tick: bool,
    input: PlayerInput,
    pending_actions: Vec<InputAction>,
    bowl_hit_cds: Vec<(EntityId, f32)>,
}

impl Player {
    fn has_relic(&self, r: RelicKind) -> bool {
        self.relics.contains(&r)
    }

    fn damage_mult(&self, elements_used: u8) -> f32 {
        if elements_used >= 3 && self.has_relic(RelicKind::CursedOvercharge) {
            1.45
        } else {
            1.0
        }
    }
}

#[derive(Debug, Clone)]
struct Enemy {
    id: EntityId,
    kind: EnemyKind,
    room_id: u8,
    pos: Vec2,
    vel: Vec2,
    facing: Vec2,
    hp: f32,
    max_hp: f32,
    radius: f32,
    ward_active: bool,
    ward_hp: f32,
    ward_vulnerable_timer: f32,
    boss_phase: u8,
    status_wet: f32,
    status_burn: f32,
    status_frozen: f32,
    channeling_raise: Option<EntityId>,
    raise_timer: f32,
    raise_cd: f32,
    attack_cd: f32,
    hit_flash: f32,
    hit_sfx_cd: f32,
    anim_time: f32,
    dummy_regen_timer: f32,
    knockback_timer: f32,
    fell_in_pit: bool,
    last_attacker: Option<PlayerId>,
    activated: bool,
}

#[derive(Debug, Clone)]
struct Prop {
    id: EntityId,
    kind: PropKind,
    pos: Vec2,
    vel: Vec2,
    radius: f32,
    hp: f32,
    max_hp: f32,
    heat: f32,
    charge: f32,
    angle: f32,
    active: bool,
    owner: Option<PlayerId>,
    relic_kind: Option<RelicKind>,
    pedestal_tile: Option<(u16, u16)>,
    ttl: Option<f32>,
    pulse_timer: f32,
    stuck_timer: f32,
    last_shover: Option<PlayerId>,
    crush_hit_cds: Vec<(EntityId, f32)>,
}

#[derive(Debug, Clone)]
struct Projectile {
    id: EntityId,
    kind: ProjectileKind,
    pos: Vec2,
    vel: Vec2,
    radius: f32,
    ttl: f32,
    damage: f32,
    power: u8,
    owner: Option<PlayerId>,
    from_enemy: bool,
}

#[derive(Debug, Clone)]
struct ActiveBeam {
    segment: BeamSegment,
    is_refracted: bool,
    source_prism_id: Option<EntityId>,
}

#[derive(Debug, Clone)]
struct Singularity {
    id: EntityId,
    pos: Vec2,
    radius: f32,
    ttl: f32,
    owner: Option<PlayerId>,
}

pub struct World {
    tick: u64,
    time: f32,
    rng: ChaCha8Rng,
    next_player_id: PlayerId,
    next_entity_id: EntityId,
    next_text_id: u32,

    friendly_fire: bool,
    phase: GamePhase,
    current_floor: u8,
    current_seed: u64,
    run_elapsed_secs: f32,
    rooms_cleared: u8,
    total_combat_rooms: u8,
    relic_draft_done: bool,
    boss_sealed: bool,
    solo_second_wind_used: bool,
    hp_party_scale_applied: usize,
    active_room_id: u8,

    summon_progress: f32,
    players_on_summon: u8,
    hitstop_secs: f32,
    shake_intensity: f32,
    fire_spread_timer: f32,

    map: DungeonMap,
    players: Vec<Player>,
    enemies: Vec<Enemy>,
    props: Vec<Prop>,
    projectiles: Vec<Projectile>,
    active_beams: Vec<ActiveBeam>,
    /// Short-lived visual lightning arcs (Tesla Storm Turrets & forked chain-lightning).
    transient_beams: Vec<(BeamSegment, f32)>,
    singularities: Vec<Singularity>,
    floating_texts: Vec<FloatingText>,
    pending_events: Vec<SimEvent>,
    stat_deltas: Vec<StatDelta>,

    /// Dual multi-source BFS flow-fields (walkers avoid walls+pits & penalize fire/shock; floaters cross pits/water).
    flow_walkers: Vec<u16>,
    flow_floaters: Vec<u16>,
    flow_queue: VecDeque<usize>,
    flow_timer: f32,
    last_player_tiles: Vec<(i32, i32)>,
}

static HUB_RNG_COUNTER: AtomicU64 = AtomicU64::new(1);

fn fresh_entropy_seed() -> u64 {
    let time_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64 ^ ((d.as_nanos() >> 64) as u64))
        .unwrap_or(0xCAFE_BABE_1337_0001);
    let seq = HUB_RNG_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut z = time_nanos.wrapping_add(seq.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl World {
    pub fn new_hub() -> Self {
        let map = build_hub_map();
        let mut world = Self {
            tick: 0,
            time: 0.0,
            rng: ChaCha8Rng::seed_from_u64(fresh_entropy_seed()),
            next_player_id: 1,
            next_entity_id: 100,
            next_text_id: 1,
            friendly_fire: true,
            phase: GamePhase::Hub,
            current_floor: 0,
            current_seed: 0,
            run_elapsed_secs: 0.0,
            rooms_cleared: 0,
            total_combat_rooms: 0,
            relic_draft_done: false,
            boss_sealed: false,
            solo_second_wind_used: false,
            hp_party_scale_applied: 1,
            active_room_id: 0,
            summon_progress: 0.0,
            players_on_summon: 0,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
            fire_spread_timer: 0.0,
            map,
            players: Vec::new(),
            enemies: Vec::new(),
            props: Vec::new(),
            projectiles: Vec::new(),
            active_beams: Vec::new(),
            transient_beams: Vec::new(),
            singularities: Vec::new(),
            floating_texts: Vec::new(),
            pending_events: Vec::new(),
            stat_deltas: Vec::new(),
            flow_walkers: Vec::new(),
            flow_floaters: Vec::new(),
            flow_queue: VecDeque::with_capacity(512),
            flow_timer: 0.0,
            last_player_tiles: Vec::new(),
        };
        world.populate_entities_from_map(0);
        world
    }

    pub fn new_run(seed: u64, floor: u8) -> Self {
        let floor = floor.max(1);
        let map = generate_procedural_floor(seed, floor);
        let total_combat_rooms = map
            .rooms
            .iter()
            .filter(|r| r.kind == RoomKind::Combat)
            .count() as u8;
        let mut world = Self {
            tick: 0,
            time: 0.0,
            rng: ChaCha8Rng::seed_from_u64(seed ^ ((floor as u64).wrapping_mul(0x517C_C1B7_2722_0A95))),
            next_player_id: 1,
            next_entity_id: 100,
            next_text_id: 1,
            friendly_fire: true,
            phase: GamePhase::ActiveRun {
                floor,
                seed,
                elapsed_secs: 0.0,
                rooms_cleared: 0,
                total_combat_rooms,
            },
            current_floor: floor,
            current_seed: seed,
            run_elapsed_secs: 0.0,
            rooms_cleared: 0,
            total_combat_rooms,
            relic_draft_done: false,
            boss_sealed: false,
            solo_second_wind_used: false,
            hp_party_scale_applied: 1,
            active_room_id: 0,
            summon_progress: 0.0,
            players_on_summon: 0,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
            fire_spread_timer: 0.0,
            map,
            players: Vec::new(),
            enemies: Vec::new(),
            props: Vec::new(),
            projectiles: Vec::new(),
            active_beams: Vec::new(),
            transient_beams: Vec::new(),
            singularities: Vec::new(),
            floating_texts: Vec::new(),
            pending_events: Vec::new(),
            stat_deltas: Vec::new(),
            flow_walkers: Vec::new(),
            flow_floaters: Vec::new(),
            flow_queue: VecDeque::with_capacity(512),
            flow_timer: 0.0,
            last_player_tiles: Vec::new(),
        };
        world.populate_entities_from_map(floor);
        world.pending_events.push(SimEvent::RunStarted { seed, floor });
        world
    }

    fn alloc_entity_id(&mut self) -> EntityId {
        let id = self.next_entity_id;
        self.next_entity_id += 1;
        id
    }

    fn spawn_floating_text(&mut self, pos: Vec2, text: impl Into<String>, color: [u8; 3], scale: f32) {
        let id = self.next_text_id;
        self.next_text_id += 1;
        self.floating_texts.push(FloatingText {
            id,
            x: pos.x,
            y: pos.y,
            text: text.into(),
            color,
            ttl: 1.25,
            max_ttl: 1.25,
            scale,
        });
    }

    fn populate_entities_from_map(&mut self, floor: u8) {
        self.enemies.clear();
        self.props.clear();
        self.projectiles.clear();
        self.active_beams.clear();
        self.transient_beams.clear();
        self.singularities.clear();
        self.flow_timer = 0.0;
        self.last_player_tiles.clear();

        let party_size = self.players.len().max(1);
        self.hp_party_scale_applied = party_size;

        let enemy_spawns = self.map.initial_enemies.clone();
        for es in enemy_spawns {
            let id = self.alloc_entity_id();
            self.enemies.push(Self::make_enemy(
                id,
                es.kind,
                Vec2::new(es.x, es.y),
                es.room_id,
                floor,
                party_size,
            ));
        }

        let prop_spawns = self.map.initial_props.clone();
        for ps in prop_spawns {
            let id = self.alloc_entity_id();
            self.props.push(Self::make_prop(
                id,
                ps.kind,
                Vec2::new(ps.x, ps.y),
                None,
                ps.relic_kind,
                ps.pedestal_tile,
            ));
        }
    }

    fn party_hp_mult(kind: EnemyKind, party_size: usize) -> f32 {
        let extra = party_size.saturating_sub(1) as f32;
        match kind {
            EnemyKind::ReliquaryLich => 1.0 + extra * 0.55,
            EnemyKind::TrainingDummy | EnemyKind::FriendlySkull => 1.0,
            _ => 1.0 + extra * 0.45,
        }
    }

    fn make_enemy(
        id: EntityId,
        kind: EnemyKind,
        pos: Vec2,
        room_id: u8,
        floor: u8,
        party_size: usize,
    ) -> Enemy {
        let scale = 1.0 + (floor.saturating_sub(1) as f32) * 0.25;
        let p_mult = Self::party_hp_mult(kind, party_size);
        let (hp, radius, ward_active, boss_phase) = match kind {
            EnemyKind::Skeleton => (45.0 * scale * p_mult, 0.42, false, 0),
            EnemyKind::Necromancer => (60.0 * scale * p_mult, 0.45, false, 0),
            EnemyKind::OilGoblin => (42.0 * scale * p_mult, 0.40, false, 0),
            EnemyKind::DreadKnight => (115.0 * scale * p_mult, 0.58, false, 0),
            EnemyKind::FrostWraith => (55.0 * scale * p_mult, 0.44, false, 0),
            EnemyKind::ReliquaryLich => (
                (450.0 + (floor.saturating_sub(1) as f32) * 120.0) * p_mult,
                0.82,
                true,
                1,
            ),
            EnemyKind::TrainingDummy => (500.0, 0.48, false, 0),
            EnemyKind::FriendlySkull => (30.0, 0.34, false, 0),
        };
        Enemy {
            id,
            kind,
            room_id,
            pos,
            vel: Vec2::ZERO,
            facing: Vec2::new(-1.0, 0.0),
            hp,
            max_hp: hp,
            radius,
            ward_active,
            ward_hp: if ward_active { 100.0 } else { 0.0 },
            ward_vulnerable_timer: 0.0,
            boss_phase,
            status_wet: 0.0,
            status_burn: 0.0,
            status_frozen: 0.0,
            channeling_raise: None,
            raise_timer: 0.0,
            raise_cd: if kind == EnemyKind::ReliquaryLich { 3.0 } else { 0.0 },
            attack_cd: 0.6,
            hit_flash: 0.0,
            hit_sfx_cd: 0.0,
            anim_time: 0.0,
            dummy_regen_timer: 0.0,
            knockback_timer: 0.0,
            fell_in_pit: false,
            last_attacker: None,
            activated: matches!(kind, EnemyKind::FriendlySkull | EnemyKind::TrainingDummy),
        }
    }

    fn make_prop(
        id: EntityId,
        kind: PropKind,
        pos: Vec2,
        owner: Option<PlayerId>,
        relic_kind: Option<RelicKind>,
        pedestal_tile: Option<(u16, u16)>,
    ) -> Prop {
        let (radius, hp, ttl) = match kind {
            PropKind::StoneBoulder => (0.52, 9999.0, None),
            PropKind::OilCask => (0.46, 25.0, None),
            PropKind::GlassPrism => (0.52, 35.0, None),
            PropKind::BonePile => (0.42, 20.0, None),
            PropKind::ShieldMonolith => (0.62, 70.0, Some(14.0)),
            PropKind::ShieldDome => (1.35, 90.0, Some(12.0)),
            PropKind::MoltenBell => (1.40, 120.0, Some(2.2)),
            PropKind::IceWall => (0.72, 45.0, Some(12.0)),
            PropKind::Torch => (0.26, 9999.0, None),
            PropKind::RelicPickup => (0.48, 9999.0, None),
            PropKind::CursedAltarProp => (0.65, 9999.0, None),
        };
        Prop {
            id,
            kind,
            pos,
            vel: Vec2::ZERO,
            radius,
            hp,
            max_hp: hp,
            heat: 0.0,
            charge: 0.0,
            angle: 0.0,
            active: true,
            owner,
            relic_kind,
            pedestal_tile,
            ttl,
            pulse_timer: 0.4,
            stuck_timer: 0.0,
            last_shover: owner,
            crush_hit_cds: Vec::new(),
        }
    }

    /// Finds a collision-safe position for a player circle (`PLAYER_RADIUS`) near `center`,
    /// never overlapping solid walls, pits, or solid props.
    fn find_safe_pos_near(&self, center: Vec2) -> Vec2 {
        let offsets = [
            (0.65f32, 0.0),
            (-0.65, 0.0),
            (0.0, 0.65),
            (0.0, -0.65),
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (0.75, 0.75),
            (-0.75, -0.75),
            (0.75, -0.75),
            (-0.75, 0.75),
        ];
        for (dx, dy) in offsets {
            let cand = center + Vec2::new(dx, dy);
            if !self.collides_solid_tile(cand, PLAYER_RADIUS, true)
                && !self.collides_solid_prop(cand, PLAYER_RADIUS)
            {
                return cand;
            }
        }
        for (dx, dy) in offsets {
            let cand = center + Vec2::new(dx, dy);
            if !self.collides_solid_tile(cand, PLAYER_RADIUS, true) {
                return cand;
            }
        }
        if !self.collides_solid_tile(center, PLAYER_RADIUS, true) {
            return center;
        }
        center
    }

    fn find_safe_hot_join_pos(&self) -> Vec2 {
        // Prefer spawning near an alive teammate during an active run.
        if !matches!(self.phase, GamePhase::Hub) {
            if let Some(mate) = self.players.iter().find(|p| p.alive) {
                return self.find_safe_pos_near(mate.pos);
            }
            if self.boss_sealed {
                let pull = Vec2::new(self.map.boss_entry_pull.0, self.map.boss_entry_pull.1);
                return self.find_safe_pos_near(pull);
            }
        }
        let idx = self.players.len() % self.map.spawn_points.len().max(1);
        let (sx, sy) = self.map.spawn_points.get(idx).copied().unwrap_or((5.5, 5.5));
        let base = Vec2::new(sx, sy);
        if !self.collides_solid_tile(base, PLAYER_RADIUS, true) {
            base
        } else {
            self.find_safe_pos_near(base)
        }
    }

    fn sync_solo_second_wind(&mut self) {
        let is_hub = matches!(self.phase, GamePhase::Hub);
        if is_hub {
            for p in &mut self.players {
                p.second_wind_ready = true;
            }
            return;
        }
        let solo = self.players.len() == 1;
        for p in &mut self.players {
            p.second_wind_ready = solo && !self.solo_second_wind_used;
        }
    }

    fn scale_unengaged_enemies_for_party(&mut self) {
        let new_size = self.players.len().max(1);
        if new_size <= self.hp_party_scale_applied || matches!(self.phase, GamePhase::Hub) {
            return;
        }
        let old_size = self.hp_party_scale_applied;
        self.hp_party_scale_applied = new_size;
        for e in &mut self.enemies {
            if !e.activated && (e.hp - e.max_hp).abs() < 0.01 {
                let old_m = Self::party_hp_mult(e.kind, old_size);
                let new_m = Self::party_hp_mult(e.kind, new_size);
                let ratio = new_m / old_m;
                e.max_hp *= ratio;
                e.hp = e.max_hp;
            }
        }
    }

    pub fn add_player(
        &mut self,
        account_id: String,
        name: String,
        robe: RobeColor,
        hat: WizardHat,
    ) -> PlayerId {
        let id = self.next_player_id;
        self.next_player_id += 1;
        let pos = self.find_safe_hot_join_pos();
        self.players.push(Player {
            id,
            account_id,
            name,
            pos,
            vel: Vec2::ZERO,
            aim: Vec2::new(1.0, 0.0),
            hp: PLAYER_MAX_HP,
            max_hp: PLAYER_MAX_HP,
            alive: true,
            second_wind_ready: false,
            hub_revive_timer: 0.0,
            robe,
            hat,
            relics: Vec::new(),
            queue: Vec::new(),
            status_wet: 0.0,
            status_burn: 0.0,
            status_frozen: 0.0,
            self_frozen: 0.0,
            ward_element: None,
            ward_hp: 0.0,
            channeling: None,
            channel_power: 1,
            channel_timer: 0.0,
            channel_just_started: false,
            speed_boost_timer: 0.0,
            anim_time: 0.0,
            facing_left: false,
            hit_flash: 0.0,
            hit_sfx_cd: 0.0,
            steam_detonator_cd: 0.0,
            flame_grace_timer: 0.0,
            last_acked_seq: 0,
            did_interact_this_tick: false,
            input: PlayerInput::default(),
            pending_actions: Vec::new(),
            bowl_hit_cds: Vec::new(),
        });
        self.sync_solo_second_wind();
        self.scale_unengaged_enemies_for_party();
        id
    }

    pub fn remove_player(&mut self, id: PlayerId) {
        self.players.retain(|p| p.id != id);
        self.sync_solo_second_wind();

        // If a player disconnects during RelicDraft and all remaining players already picked, resume immediately!
        let finish_draft = if let GamePhase::RelicDraft { picked_by, .. } = &self.phase {
            !self.players.is_empty() && self.players.iter().all(|p| picked_by.contains(&p.id))
        } else {
            false
        };
        if finish_draft {
            self.resume_active_run();
        }
    }

    pub fn set_player_loadout(
        &mut self,
        id: PlayerId,
        robe: RobeColor,
        hat: WizardHat,
        display_name: Option<String>,
    ) {
        if let Some(p) = self.players.iter_mut().find(|p| p.id == id) {
            p.robe = robe;
            p.hat = hat;
            if let Some(name) = display_name {
                if !name.trim().is_empty() {
                    p.name = name;
                }
            }
        }
    }

    pub fn set_friendly_fire(&mut self, enabled: bool) {
        self.friendly_fire = enabled;
    }

    pub fn apply_input(&mut self, id: PlayerId, input: PlayerInput) {
        if let Some(p) = self.players.iter_mut().find(|p| p.id == id) {
            p.input.seq = input.seq;
            p.last_acked_seq = input.seq;
            p.input.move_x = input.move_x;
            p.input.move_y = input.move_y;
            if input.aim_x.abs() > 1e-4 || input.aim_y.abs() > 1e-4 {
                p.input.aim_x = input.aim_x;
                p.input.aim_y = input.aim_y;
                p.aim = Vec2::new(input.aim_x, input.aim_y).normalize_or_zero();
                if p.aim.x < -0.1 {
                    p.facing_left = true;
                } else if p.aim.x > 0.1 {
                    p.facing_left = false;
                }
            }
            p.input.cast_forward_down = input.cast_forward_down;

            if !input.actions.is_empty() {
                for &act in input.actions.iter().take(MAX_ACTIONS_PER_TICK) {
                    if p.pending_actions.len() < MAX_ACTIONS_PER_TICK {
                        p.pending_actions.push(act);
                    }
                }
            } else {
                // Legacy single-slot fields translated into ordered actions for backwards compatibility.
                if input.queue_clear && p.pending_actions.len() < MAX_ACTIONS_PER_TICK {
                    p.pending_actions.push(InputAction::Clear);
                }
                if let Some(elem) = input.queue_push {
                    if p.pending_actions.len() < MAX_ACTIONS_PER_TICK {
                        p.pending_actions.push(InputAction::Push(elem));
                    }
                }
                if input.interact_trigger && p.pending_actions.len() < MAX_ACTIONS_PER_TICK {
                    p.pending_actions.push(InputAction::Interact);
                }
                if input.cast_self_trigger && p.pending_actions.len() < MAX_ACTIONS_PER_TICK {
                    p.pending_actions.push(InputAction::Cast(CastMode::SelfCast));
                } else if input.cast_aoe_trigger && p.pending_actions.len() < MAX_ACTIONS_PER_TICK {
                    p.pending_actions.push(InputAction::Cast(CastMode::AoE));
                } else if input.cast_forward_trigger
                    && p.pending_actions.len() < MAX_ACTIONS_PER_TICK
                {
                    p.pending_actions.push(InputAction::Cast(CastMode::Forward));
                }
            }
        }
    }

    pub fn pick_relic(&mut self, id: PlayerId, relic: RelicKind) {
        let mut finish_draft = false;
        let mut picked_pos: Option<Vec2> = None;
        if let GamePhase::RelicDraft {
            choices,
            picked_by,
            ..
        } = &mut self.phase
        {
            if !choices.contains(&relic) || picked_by.contains(&id) {
                return;
            }
            if let Some(p) = self.players.iter_mut().find(|p| p.id == id) {
                if !p.relics.contains(&relic) {
                    p.relics.push(relic);
                }
                picked_by.push(id);
                picked_pos = Some(p.pos);
            }
            if self.players.iter().all(|p| picked_by.contains(&p.id)) {
                finish_draft = true;
            }
        }
        if let Some(pos) = picked_pos {
            self.pending_events.push(SimEvent::RelicPicked {
                player_id: id,
                relic,
            });
            self.spawn_floating_text(pos, format!("+{}", relic.name()), [255, 224, 96], 1.2);
        }
        if finish_draft {
            self.resume_active_run();
        }
    }

    fn resume_active_run(&mut self) {
        self.phase = GamePhase::ActiveRun {
            floor: self.current_floor,
            seed: self.current_seed,
            elapsed_secs: self.run_elapsed_secs,
            rooms_cleared: self.rooms_cleared,
            total_combat_rooms: self.total_combat_rooms,
        };
    }

    fn start_floor(&mut self, seed: u64, floor: u8, keep_relics: bool) {
        self.current_floor = floor;
        self.current_seed = seed;
        self.run_elapsed_secs = 0.0;
        self.rooms_cleared = 0;
        self.relic_draft_done = false;
        self.boss_sealed = false;
        self.solo_second_wind_used = false;
        self.active_room_id = 0;
        self.summon_progress = 0.0;
        self.players_on_summon = 0;

        self.map = generate_procedural_floor(seed, floor);
        self.total_combat_rooms = self
            .map
            .rooms
            .iter()
            .filter(|r| r.kind == RoomKind::Combat)
            .count() as u8;
        self.populate_entities_from_map(floor);

        let solo = self.players.len() == 1;
        let spawns = self.map.spawn_points.clone();
        for (i, p) in self.players.iter_mut().enumerate() {
            let (sx, sy) = spawns[i % spawns.len().max(1)];
            p.pos = Vec2::new(sx, sy);
            p.vel = Vec2::ZERO;
            p.hp = p.max_hp;
            p.alive = true;
            p.second_wind_ready = solo;
            p.status_wet = 0.0;
            p.status_burn = 0.0;
            p.status_frozen = 0.0;
            p.self_frozen = 0.0;
            p.ward_element = None;
            p.ward_hp = 0.0;
            p.channeling = None;
            p.queue.clear();
            if !keep_relics {
                p.relics.clear();
            }
        }

        self.resume_active_run();
        self.pending_events.push(SimEvent::RunStarted { seed, floor });
        if floor == 1 {
            let accounts: Vec<String> = self.players.iter().map(|p| p.account_id.clone()).collect();
            for acc in accounts {
                self.record_stat_delta(acc, |d| d.run_started = true);
            }
        }
    }

    pub fn continue_endless(&mut self) {
        let next_floor = self.current_floor.saturating_add(1).max(1);
        let next_seed = self
            .current_seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(next_floor as u64 + 17);
        self.start_floor(next_seed, next_floor, true);
    }

    pub fn return_to_hub(&mut self) {
        self.map = build_hub_map();
        self.current_floor = 0;
        self.current_seed = 0;
        self.run_elapsed_secs = 0.0;
        self.rooms_cleared = 0;
        self.total_combat_rooms = 0;
        self.relic_draft_done = false;
        self.boss_sealed = false;
        self.solo_second_wind_used = false;
        self.active_room_id = 0;
        self.summon_progress = 0.0;
        self.players_on_summon = 0;
        self.phase = GamePhase::Hub;
        self.populate_entities_from_map(0);

        let spawns = self.map.spawn_points.clone();
        for (i, p) in self.players.iter_mut().enumerate() {
            let (sx, sy) = spawns[i % spawns.len().max(1)];
            p.pos = Vec2::new(sx, sy);
            p.vel = Vec2::ZERO;
            p.hp = p.max_hp;
            p.alive = true;
            p.second_wind_ready = true;
            p.relics.clear();
            p.queue.clear();
            p.status_wet = 0.0;
            p.status_burn = 0.0;
            p.status_frozen = 0.0;
            p.self_frozen = 0.0;
            p.ward_element = None;
            p.ward_hp = 0.0;
            p.channeling = None;
        }
    }

    fn record_stat_delta(&mut self, account_id: String, f: impl FnOnce(&mut StatDelta)) {
        if let Some(existing) = self.stat_deltas.iter_mut().find(|d| d.account_id == account_id) {
            f(existing);
        } else {
            let mut delta = StatDelta {
                account_id,
                ..Default::default()
            };
            f(&mut delta);
            self.stat_deltas.push(delta);
        }
    }

    pub fn drain_stat_deltas(&mut self) -> Vec<StatDelta> {
        std::mem::take(&mut self.stat_deltas)
    }

    // -------------------------------------------------------------------------
    // Main simulation tick
    // -------------------------------------------------------------------------
    pub fn step(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.1);
        self.tick += 1;
        self.time += dt;

        // Decay screen shake & hitstop
        self.shake_intensity = (self.shake_intensity - dt * 2.8).max(0.0);
        if self.hitstop_secs > 0.0 {
            self.hitstop_secs = (self.hitstop_secs - dt).max(0.0);
        }

        // Tick floating texts & transient lightning arcs
        for ft in &mut self.floating_texts {
            ft.ttl -= dt;
            ft.y -= dt * 0.7;
        }
        self.floating_texts.retain(|ft| ft.ttl > 0.0);
        for (_, ttl) in &mut self.transient_beams {
            *ttl -= dt;
        }
        self.transient_beams.retain(|(_, ttl)| *ttl > 0.0);

        // Handle RelicDraft pause phase
        if let GamePhase::RelicDraft {
            choices,
            time_left,
            picked_by,
            ..
        } = &mut self.phase
        {
            *time_left -= dt;
            if *time_left <= 0.0 {
                let choices_copy = *choices;
                let unpicked: Vec<(PlayerId, RelicKind)> = self
                    .players
                    .iter()
                    .filter(|p| !picked_by.contains(&p.id))
                    .map(|p| {
                        let pick = choices_copy
                            .iter()
                            .copied()
                            .find(|r| !p.relics.contains(r))
                            .unwrap_or(choices_copy[0]);
                        (p.id, pick)
                    })
                    .collect();
                for (pid, relic) in unpicked {
                    self.pick_relic(pid, relic);
                }
                self.resume_active_run();
            }
            self.clear_player_edge_triggers();
            return;
        }

        if matches!(self.phase, GamePhase::Victory { .. } | GamePhase::GameOver { .. }) {
            self.clear_player_edge_triggers();
            return;
        }

        if let GamePhase::ActiveRun { elapsed_secs, .. } = &mut self.phase {
            self.run_elapsed_secs += dt;
            *elapsed_secs = self.run_elapsed_secs;
        }

        // 1. Process player inputs, queues, casting, movement & Self-Freeze Bowling
        self.step_players(dt);

        // 2. Process channeled beams, prism refraction & beam crossings -> Singularities
        self.step_channels_and_beams(dt);

        // 3. Process projectiles & delayed meteor slams
        self.step_projectiles(dt);

        // 4. Process singularities (pull & implosion)
        self.step_singularities(dt);

        // 5. Process props (ice friction physics, boulder crush, MoltenBell, OilCask, PrismPedestals, PressurePlates)
        self.step_props(dt);

        // 6. Process elemental tile overlays (fire spread, burn, electrified water, steam wet, glass shards)
        self.step_overlays(dt);

        // 7. Refresh dual multi-source BFS flow-fields & step enemy tactical AI + separation
        self.update_flow_fields(dt);
        self.step_enemies(dt);

        // 8. Clean up dead enemies & check room clears, boss victory, hub summon circle, game over
        self.cleanup_dead_enemies();
        self.step_rooms_and_phase(dt);

        // Clear latched edge triggers
        self.clear_player_edge_triggers();
    }

    fn clear_player_edge_triggers(&mut self) {
        for p in &mut self.players {
            p.input.cast_forward_trigger = false;
            p.input.cast_self_trigger = false;
            p.input.cast_aoe_trigger = false;
            p.input.interact_trigger = false;
            p.did_interact_this_tick = false;
            p.pending_actions.clear();
        }
    }

    // -------------------------------------------------------------------------
    // Players & Spell Casting
    // -------------------------------------------------------------------------
    fn step_players(&mut self, dt: f32) {
        let player_ids: Vec<PlayerId> = self.players.iter().map(|p| p.id).collect();
        let is_hub = matches!(self.phase, GamePhase::Hub);

        for pid in player_ids {
            let Some(pidx) = self.players.iter().position(|p| p.id == pid) else {
                continue;
            };

            // Status timers & hub auto-revive
            if !self.players[pidx].alive {
                if is_hub {
                    self.players[pidx].hub_revive_timer -= dt;
                    if self.players[pidx].hub_revive_timer <= 0.0 {
                        self.players[pidx].alive = true;
                        self.players[pidx].hp = self.players[pidx].max_hp;
                        self.pending_events.push(SimEvent::PlayerRevived { player_id: pid });
                    }
                }
                continue;
            }

            {
                let p = &mut self.players[pidx];
                p.hit_flash = (p.hit_flash - dt * 4.0).max(0.0);
                p.hit_sfx_cd = (p.hit_sfx_cd - dt).max(0.0);
                p.steam_detonator_cd = (p.steam_detonator_cd - dt).max(0.0);
                p.flame_grace_timer = (p.flame_grace_timer - dt).max(0.0);
                p.status_wet = (p.status_wet - dt).max(0.0);
                p.status_burn = (p.status_burn - dt).max(0.0);
                p.status_frozen = (p.status_frozen - dt).max(0.0);
                p.self_frozen = (p.self_frozen - dt).max(0.0);
                p.speed_boost_timer = (p.speed_boost_timer - dt).max(0.0);
                p.did_interact_this_tick = false;
                for (_, cd) in &mut p.bowl_hit_cds {
                    *cd -= dt;
                }
                p.bowl_hit_cds.retain(|(_, cd)| *cd > 0.0);

                // Burn DoT
                if p.status_burn > 0.0 && p.self_frozen <= 0.0 {
                    p.hp -= 6.0 * dt;
                }
            }

            if self.players[pidx].hp <= 0.0 {
                self.handle_player_down(pid, "Burning".to_string(), None, false);
                continue;
            }

            // Walk-over pickups (RelicPickup)
            self.check_player_pickups(pidx);

            // Process ordered discrete actions (Push / Clear / Cast / Interact) in exact sequence!
            let actions = std::mem::take(&mut self.players[pidx].pending_actions);
            for act in actions {
                if !self.players[pidx].alive {
                    break;
                }
                match act {
                    InputAction::Clear => {
                        self.players[pidx].queue.clear();
                    }
                    InputAction::Push(elem) => {
                        let q = &mut self.players[pidx].queue;
                        if q.len() >= 3 {
                            q.remove(0);
                        }
                        q.push(elem);
                    }
                    InputAction::Interact => {
                        self.players[pidx].did_interact_this_tick = true;
                        self.handle_player_interact_action(pidx);
                    }
                    InputAction::Cast(mode) => {
                        if self.players[pidx].self_frozen <= 0.0
                            && !self.players[pidx].queue.is_empty()
                        {
                            self.cast_player_spell(pid, mode);
                        }
                    }
                }
            }

            // Auto-start forward channeled beam when holding cast_forward_down with a beam queue
            if self.players[pidx].alive
                && self.players[pidx].self_frozen <= 0.0
                && !self.players[pidx].queue.is_empty()
                && self.players[pidx].input.cast_forward_down
                && self.players[pidx].channeling.is_none()
                && channel_kind_for_forward(&self.players[pidx].queue).is_some()
            {
                self.cast_player_spell(pid, CastMode::Forward);
            }

            if !self.players[pidx].alive {
                continue;
            }

            // Re-find index (players vec doesn't shrink during cast, safe)
            let p_pos = self.players[pidx].pos;
            let on_ice = self.map.overlay(p_pos.x.floor() as i32, p_pos.y.floor() as i32)
                == TileOverlayKind::Ice;
            let on_oil = self.map.overlay(p_pos.x.floor() as i32, p_pos.y.floor() as i32)
                == TileOverlayKind::Oil;
            let has_skates = self.players[pidx].has_relic(RelicKind::FrostSkates);

            // Movement & framerate-independent friction physics
            let mut self_freeze_half_decay: Option<f32> = None;
            {
                let p = &mut self.players[pidx];
                let mut move_dir = Vec2::new(p.input.move_x, p.input.move_y);
                if move_dir.length_squared() > 1.0 {
                    move_dir = move_dir.normalize();
                }

                if p.self_frozen > 0.0 {
                    // Sliding ice block! Strang-split exponential damping for 20Hz/60Hz parity.
                    let damping = if on_ice {
                        if has_skates { 0.10 } else { 0.15 }
                    } else {
                        1.5
                    };
                    let half_decay = (-0.5 * damping * dt).exp();
                    p.vel *= half_decay;
                    // Gentle nudge control while sliding
                    p.vel += move_dir * (if on_ice { 2.5 } else { 1.4 }) * dt;
                    self_freeze_half_decay = Some(half_decay);
                } else {
                    let mut max_speed = PLAYER_MOVE_SPEED;
                    if p.channeling.is_some() {
                        max_speed *= 0.55;
                    }
                    if p.status_frozen > 0.0 {
                        max_speed *= 0.45;
                    }
                    if on_oil {
                        max_speed *= 0.82;
                    }
                    if on_ice && has_skates {
                        max_speed *= 1.35;
                    }
                    if p.speed_boost_timer > 0.0 {
                        max_speed *= 1.45;
                    }

                    let target_vel = move_dir * max_speed;
                    let accel = if on_ice { 4.2 } else { 18.0 };
                    p.vel = p.vel.lerp(target_vel, exp_lerp_factor(accel, dt));
                    if move_dir.length_squared() > 0.01 {
                        p.anim_time = (p.anim_time + dt * 7.0).rem_euclid(4096.0);
                    }
                }
            }

            // Integrate position with substepped tile & solid-prop collision
            let vel = self.players[pidx].vel;
            let cur_pos = self.players[pidx].pos;
            let is_self_frozen = self.players[pidx].self_frozen > 0.0;
            let (new_pos, mut new_vel) = self.move_entity_against_world_and_props(
                cur_pos,
                vel,
                PLAYER_RADIUS,
                dt,
                true,
                is_self_frozen,
                Some(pid),
            );
            if let Some(half_decay) = self_freeze_half_decay {
                new_vel *= half_decay;
            }
            self.players[pidx].pos = new_pos;
            self.players[pidx].vel = new_vel;

            // Self-Freeze Bowling smash through enemies (swept segment test for 20Hz parity)!
            if self.players[pidx].self_frozen > 0.0 && vel.length() > 2.4 {
                self.check_self_freeze_bowling(pidx, cur_pos, new_pos, vel);
            }
        }
    }

    fn check_player_pickups(&mut self, pidx: usize) {
        let p_pos = self.players[pidx].pos;
        let pid = self.players[pidx].id;

        let mut collected_idx = None;
        for (i, prop) in self.props.iter().enumerate() {
            if !prop.active {
                continue;
            }
            if prop.kind == PropKind::RelicPickup && prop.pos.distance(p_pos) < 1.15 {
                collected_idx = Some(i);
                break;
            }
        }

        if let Some(idx) = collected_idx {
            if let Some(relic) = self.props[idx].relic_kind {
                self.props[idx].active = false;
                if !self.players[pidx].relics.contains(&relic) {
                    self.players[pidx].relics.push(relic);
                }
                self.pending_events.push(SimEvent::RelicPicked {
                    player_id: pid,
                    relic,
                });
                self.spawn_floating_text(p_pos, format!("+{}", relic.name()), [255, 224, 96], 1.2);
            }
        }
    }

    fn handle_player_interact_action(&mut self, pidx: usize) {
        let p_pos = self.players[pidx].pos;
        let pid = self.players[pidx].id;

        let mut altar_idx = None;
        let mut reset_boulder_idx = None;
        let mut reset_prism_ped: Option<(u16, u16)> = None;
        for (i, prop) in self.props.iter().enumerate() {
            if !prop.active {
                continue;
            }
            let dist = prop.pos.distance(p_pos);
            if prop.kind == PropKind::CursedAltarProp && dist < 1.8 {
                altar_idx = Some(i);
                break;
            }
            if prop.kind == PropKind::StoneBoulder {
                if let Some((hx, hy)) = prop.pedestal_tile {
                    let home = Vec2::new(hx as f32 + 0.5, hy as f32 + 0.5);
                    if prop.pos.distance(home) > 0.8 && (dist < 2.1 || p_pos.distance(home) < 2.1) {
                        reset_boulder_idx = Some((i, home));
                    }
                }
            }
        }
        if altar_idx.is_none() && reset_boulder_idx.is_none() {
            for ped in &self.map.prism_pedestals {
                let ped_pos = Vec2::new(ped.tile.0 as f32 + 0.5, ped.tile.1 as f32 + 0.5);
                if p_pos.distance(ped_pos) <= 2.5 {
                    reset_prism_ped = Some(ped.tile);
                    break;
                }
            }
        }

        if let Some(idx) = altar_idx {
            self.props[idx].active = false;
            let relic = self.props[idx]
                .relic_kind
                .unwrap_or(RelicKind::CursedOvercharge);
            if !self.players[pidx].relics.contains(&relic) {
                self.players[pidx].relics.push(relic);
            }
            // Cursed pact costs 20% max HP (non-lethal)
            let cost = self.players[pidx].max_hp * 0.20;
            self.players[pidx].hp = (self.players[pidx].hp - cost).max(1.0);
            self.pending_events.push(SimEvent::RelicPicked {
                player_id: pid,
                relic,
            });
            self.spawn_floating_text(p_pos, format!("CURSED: {}!", relic.name()), [210, 90, 255], 1.25);
        } else if let Some((idx, home)) = reset_boulder_idx {
            self.props[idx].pos = home;
            self.props[idx].vel = Vec2::ZERO;
            self.props[idx].stuck_timer = 0.0;
            self.spawn_floating_text(home, "BOULDER RESET!", [160, 235, 255], 1.05);
        } else if let Some(ped_tile) = reset_prism_ped {
            let ped_pos = Vec2::new(ped_tile.0 as f32 + 0.5, ped_tile.1 as f32 + 0.5);
            if let Some(existing) = self.props.iter_mut().find(|p| {
                p.active && p.kind == PropKind::GlassPrism && p.pedestal_tile == Some(ped_tile)
            }) {
                existing.pos = ped_pos;
                existing.vel = Vec2::ZERO;
                existing.stuck_timer = 0.0;
            } else {
                let id = self.alloc_entity_id();
                self.props.push(Self::make_prop(
                    id,
                    PropKind::GlassPrism,
                    ped_pos,
                    None,
                    None,
                    Some(ped_tile),
                ));
            }
            if let Some(ped) = self.map.prism_pedestals.iter_mut().find(|p| p.tile == ped_tile) {
                ped.respawn_timer = 0.0;
            }
            self.spawn_floating_text(ped_pos, "PRISM RESTORED", [140, 235, 255], 0.95);
        }
    }

    fn check_self_freeze_bowling(
        &mut self,
        pidx: usize,
        seg_start: Vec2,
        seg_end: Vec2,
        p_vel: Vec2,
    ) {
        let pid = self.players[pidx].id;
        let speed = p_vel.length();
        let has_skates = self.players[pidx].has_relic(RelicKind::FrostSkates);

        let mut hit_list = Vec::new();
        for (eidx, e) in self.enemies.iter().enumerate() {
            if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                continue;
            }
            if self.players[pidx].bowl_hit_cds.iter().any(|(id, _)| *id == e.id) {
                continue;
            }
            let r_sum = PLAYER_RADIUS + e.radius + 0.25;
            if dist_sq_point_to_segment(e.pos, seg_start, seg_end) <= r_sum * r_sum {
                hit_list.push((eidx, e.id, e.pos));
            }
        }

        for (eidx, eid, epos) in hit_list {
            self.players[pidx].bowl_hit_cds.push((eid, 0.35));
            let base = 38.0 + speed * 3.8;
            let dmg = if has_skates { base * 1.5 } else { base };
            let knock = (epos - seg_start).normalize_or_zero() * (6.5 + speed * 0.5);
            self.enemies[eidx].vel += knock;
            self.enemies[eidx].knockback_timer = self.enemies[eidx].knockback_timer.max(0.75);
            self.enemies[eidx].last_attacker = Some(pid);
            self.damage_enemy(
                eidx,
                dmg,
                DamageKind::Physical,
                seg_start,
                Some(pid),
                true,  // smashes right through DreadKnight armor!
                false,
                true,
                false,
            );
            self.pending_events.push(SimEvent::SelfFreezeBowl {
                x: epos.x,
                y: epos.y,
            });
            self.spawn_floating_text(epos, "STRIKE!", [110, 235, 255], 1.2);
            self.hitstop_secs = self.hitstop_secs.max(0.035);
            self.shake_intensity = self.shake_intensity.max(0.45);
        }
    }

    fn cast_player_spell(&mut self, pid: PlayerId, mode: CastMode) {
        let Some(pidx) = self.players.iter().position(|p| p.id == pid) else {
            return;
        };
        let elements = std::mem::take(&mut self.players[pidx].queue);
        let Some(action) = classify_spell(&elements, mode) else {
            return;
        };
        let chant = generate_chant(&elements, mode);
        let p_pos = self.players[pidx].pos;
        let aim = self.players[pidx].aim.normalize_or_zero();
        let aim = if aim.length_squared() < 0.01 {
            Vec2::new(1.0, 0.0)
        } else {
            aim
        };
        let elem_count = elements.len() as u8;
        let dmg_mult = self.players[pidx].damage_mult(elem_count);
        let chant_color = elements.first().copied().unwrap_or(Element::Fire).rgb();

        self.pending_events.push(SimEvent::SpellCast {
            x: p_pos.x,
            y: p_pos.y,
            elements: elements.clone(),
            mode,
            chant: chant.clone(),
            player_id: pid,
        });
        self.spawn_floating_text(p_pos + Vec2::new(0.0, -0.7), chant, chant_color, 1.05);

        match action {
            SpellAction::Revive => {
                let mut revived_any = false;
                let mut revived_ids = Vec::new();
                let safe_revive_pos = self.find_safe_pos_near(p_pos);
                for p in &mut self.players {
                    if !p.alive {
                        p.alive = true;
                        p.hp = p.max_hp * 0.65;
                        p.pos = safe_revive_pos;
                        p.vel = Vec2::ZERO;
                        p.status_burn = 0.0;
                        p.status_frozen = 0.0;
                        revived_ids.push((p.id, p.pos));
                        revived_any = true;
                    }
                }
                for (rid, rpos) in revived_ids {
                    self.pending_events.push(SimEvent::PlayerRevived { player_id: rid });
                    self.spawn_floating_text(rpos, "REVIVED!", [255, 240, 120], 1.3);
                }
                if !revived_any {
                    // Small healing pulse if everyone is alive
                    for p in &mut self.players {
                        if p.alive && p.pos.distance(p_pos) < 5.0 {
                            p.hp = (p.hp + 15.0).min(p.max_hp);
                        }
                    }
                }
            }

            SpellAction::Blink => {
                // Phase-dash up to 5.5 tiles along aim without stopping on hazards/pits
                let mut best = p_pos;
                for step in 1..=22 {
                    let dist = step as f32 * 0.25;
                    let cand = p_pos + aim * dist;
                    let tile = self.map.tile(cand.x.floor() as i32, cand.y.floor() as i32);
                    if tile.is_solid() {
                        break;
                    }
                    if tile != TileKind::Pit
                        && !self.collides_solid_tile(cand, PLAYER_RADIUS, true)
                        && !self.collides_solid_prop(cand, PLAYER_RADIUS)
                    {
                        best = cand;
                    }
                }
                self.players[pidx].pos = best;
                self.players[pidx].vel = aim * 4.0;
                self.players[pidx].speed_boost_timer = 0.6;
                self.paint_overlay_circle(best, 1.0, TileOverlayKind::Ice, 5.0, Some(pid));
            }

            SpellAction::Meteor => {
                // March along aim up to 5.2 tiles, stopping 0.35 tiles before any solid wall!
                let mut target = p_pos + aim * 5.2;
                let max_d = 5.2_f32;
                let steps = 36usize;
                for s in 1..=steps {
                    let d = (s as f32 / steps as f32) * max_d;
                    let pt = p_pos + aim * d;
                    if self.map.tile(pt.x.floor() as i32, pt.y.floor() as i32).is_solid() {
                        target = p_pos + aim * (d - 0.35).max(0.0);
                        break;
                    }
                }
                let id = self.alloc_entity_id();
                self.projectiles.push(Projectile {
                    id,
                    kind: ProjectileKind::MeteorShadow,
                    pos: target,
                    vel: Vec2::ZERO,
                    radius: 2.3,
                    ttl: 0.85,
                    damage: 98.0 * dmg_mult,
                    power: 3,
                    owner: Some(pid),
                    from_enemy: false,
                });
            }

            SpellAction::Channel { kind, power } => {
                let p = &mut self.players[pidx];
                p.channeling = Some(kind);
                p.channel_power = power;
                p.channel_timer = CHANNEL_MAX_SECS;
                p.channel_just_started = true;
                if kind == ChannelKind::Flamethrower {
                    p.flame_grace_timer = p.flame_grace_timer.max(0.35);
                }
            }

            SpellAction::Fireball { power } => {
                // F = snappy Fireball; FF = Cluster Ember Mortar (splits into 4 fiery sub-munitions);
                // FFF = Hellfire Wave (blazing trail, huge blast, shatters CrackedWalls!).
                let (speed, radius, damage) = match power {
                    1 => (11.5, 0.34, 38.0 * dmg_mult),
                    2 => (9.8, 0.44, 48.0 * dmg_mult),
                    _ => (12.2, 0.54, 68.0 * dmg_mult),
                };
                let id = self.alloc_entity_id();
                self.projectiles.push(Projectile {
                    id,
                    kind: ProjectileKind::Fireball,
                    pos: p_pos + aim * 0.65,
                    vel: aim * speed,
                    radius,
                    ttl: 1.6,
                    damage,
                    power,
                    owner: Some(pid),
                    from_enemy: false,
                });
            }

            SpellAction::Icicle { power } => {
                if power == 1 {
                    let id = self.alloc_entity_id();
                    self.projectiles.push(Projectile {
                        id,
                        kind: ProjectileKind::Icicle,
                        pos: p_pos + aim * 0.65,
                        vel: aim * 12.8,
                        radius: 0.32,
                        ttl: 1.4,
                        damage: 30.0 * dmg_mult,
                        power: 1,
                        owner: Some(pid),
                        from_enemy: false,
                    });
                } else if power == 2 {
                    // II = 3-Way Ice Shotgun Fan (-18 deg, 0 deg, +18 deg) painting a wide curling Ice runway!
                    for deg in [-18.0_f32, 0.0, 18.0] {
                        let d = rotate_vec2(aim, deg.to_radians());
                        let id = self.alloc_entity_id();
                        self.projectiles.push(Projectile {
                            id,
                            kind: ProjectileKind::Icicle,
                            pos: p_pos + d * 0.65,
                            vel: d * 13.6,
                            radius: 0.34,
                            ttl: 1.4,
                            damage: 28.0 * dmg_mult,
                            power: 2,
                            owner: Some(pid),
                            from_enemy: false,
                        });
                    }
                } else {
                    // III = Glacial Spike Eruption: 3 sequential frost shockwaves down aim (1.8, 3.6, 5.4t) + heavy spike!
                    for dist in [1.8_f32, 3.6, 5.4] {
                        let pt = p_pos + aim * dist;
                        if self.map.tile(pt.x.floor() as i32, pt.y.floor() as i32).is_solid() {
                            break;
                        }
                        self.paint_overlay_circle(pt, 1.55, TileOverlayKind::Ice, 14.0, Some(pid));
                        self.apply_aoe_burst(
                            pt,
                            1.9,
                            34.0 * dmg_mult,
                            DamageKind::Ice,
                            Some(pid),
                            6.5,
                            false,
                        );
                        self.pending_events.push(SimEvent::Explosion {
                            x: pt.x,
                            y: pt.y,
                            radius: 1.9,
                            element: Element::Ice,
                        });
                    }
                    let id = self.alloc_entity_id();
                    self.projectiles.push(Projectile {
                        id,
                        kind: ProjectileKind::Icicle,
                        pos: p_pos + aim * 0.65,
                        vel: aim * 14.4,
                        radius: 0.42,
                        ttl: 1.4,
                        damage: 44.0 * dmg_mult,
                        power: 3,
                        owner: Some(pid),
                        from_enemy: false,
                    });
                    self.shake_intensity = self.shake_intensity.max(0.45);
                }
            }

            SpellAction::SteamOrb { power } => {
                // Fire + Ice = Pressurized Scalding Steam Geyser (3-orb billowing fan coating Steam/Wet + knockback!)
                for deg in [-20.0_f32, 0.0, 20.0] {
                    let d = rotate_vec2(aim, deg.to_radians());
                    let id = self.alloc_entity_id();
                    self.projectiles.push(Projectile {
                        id,
                        kind: ProjectileKind::SteamOrb,
                        pos: p_pos + d * 0.65,
                        vel: d * 9.0,
                        radius: 0.40 + power as f32 * 0.05,
                        ttl: 1.15,
                        damage: (16.0 + power as f32 * 7.0) * dmg_mult,
                        power,
                        owner: Some(pid),
                        from_enemy: false,
                    });
                }
            }

            SpellAction::ShieldMonolith { power } => {
                // Single Shield Forward = Directional Kinetic Force-Push along `aim`!
                // Launches boulders/casks/prisms/Self-Frozen teammates/enemies straight where aimed,
                // and raises a ShieldMonolith on open floor ONLY when no movable prop was pushed!
                let heavy_shove = self.players[pidx].has_relic(RelicKind::HeavyShove);
                let mult = if heavy_shove { 1.6 } else { 1.0 };
                let shove_speed = (11.5 + power as f32 * 2.2) * mult;
                let range = 3.8_f32;
                let in_push_cone = |target_pos: Vec2, target_rad: f32| -> bool {
                    let diff = target_pos - p_pos;
                    let dist = diff.length();
                    if dist > range + target_rad {
                        return false;
                    }
                    let forward_proj = diff.dot(aim);
                    let dot = if dist > 0.01 { forward_proj / dist } else { 1.0 };
                    dot >= 0.35 || (dist <= 1.5 + target_rad && forward_proj >= -0.15)
                };

                let mut pushed_movable_prop = false;
                for prop in &mut self.props {
                    if !prop.active {
                        continue;
                    }
                    if matches!(
                        prop.kind,
                        PropKind::StoneBoulder
                            | PropKind::OilCask
                            | PropKind::GlassPrism
                            | PropKind::BonePile
                    ) && in_push_cone(prop.pos, prop.radius)
                    {
                        prop.vel += aim * shove_speed;
                        prop.last_shover = Some(pid);
                        if matches!(
                            prop.kind,
                            PropKind::StoneBoulder | PropKind::OilCask | PropKind::GlassPrism
                        ) {
                            pushed_movable_prop = true;
                        }
                    }
                }

                // Launch Self-Frozen teammates (1.35x!) or push allies straight along `aim`
                for p in &mut self.players {
                    if !p.alive || p.id == pid {
                        continue;
                    }
                    if in_push_cone(p.pos, PLAYER_RADIUS) {
                        let boost = if p.self_frozen > 0.0 {
                            shove_speed * 1.35
                        } else {
                            shove_speed * 0.65
                        };
                        p.vel += aim * boost;
                    }
                }

                // Shove & chip-damage enemies along `aim`
                let mut push_hits = Vec::new();
                for (eidx, e) in self.enemies.iter_mut().enumerate() {
                    if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                        continue;
                    }
                    if in_push_cone(e.pos, e.radius) {
                        e.vel += aim * (shove_speed * 0.85);
                        e.knockback_timer = e.knockback_timer.max(0.75);
                        e.last_attacker = Some(pid);
                        push_hits.push(eidx);
                    }
                }
                for eidx in push_hits {
                    self.damage_enemy(
                        eidx,
                        (10.0 + power as f32 * 4.0) * dmg_mult,
                        DamageKind::Physical,
                        p_pos,
                        Some(pid),
                        false,
                        false,
                        false,
                        false,
                    );
                }

                self.pending_events.push(SimEvent::Explosion {
                    x: p_pos.x + aim.x * 1.2,
                    y: p_pos.y + aim.y * 1.2,
                    radius: 1.8,
                    element: Element::Shield,
                });
                self.shake_intensity = self.shake_intensity.max(0.3);

                // Smart monolith spawn: only raise a ShieldMonolith when no movable prop was pushed!
                if !pushed_movable_prop {
                    let spawn_pos = p_pos + aim * 1.6;
                    if !self
                        .map
                        .tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32)
                        .is_solid()
                    {
                        let id = self.alloc_entity_id();
                        self.props.push(Self::make_prop(
                            id,
                            PropKind::ShieldMonolith,
                            spawn_pos,
                            Some(pid),
                            None,
                            None,
                        ));
                    }
                }
            }

            SpellAction::HeatedMonolith { power } => {
                // Shield + Fire = 3 glowing pulsing Magma Landmines in a forward arc!
                for deg in [-32.0_f32, 0.0, 32.0] {
                    let d = rotate_vec2(aim, deg.to_radians());
                    let spawn_pos = p_pos + d * 1.8;
                    let tile = self.map.tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32);
                    if !tile.is_solid() && tile != TileKind::Pit {
                        let id = self.alloc_entity_id();
                        let mut prop = Self::make_prop(
                            id,
                            PropKind::ShieldMonolith,
                            spawn_pos,
                            Some(pid),
                            None,
                            None,
                        );
                        prop.radius = 0.38;
                        prop.heat = 1.5 + power as f32 * 0.15;
                        prop.ttl = Some(16.0);
                        prop.pulse_timer = 0.2;
                        self.props.push(prop);
                    }
                }
            }

            SpellAction::ShieldDome { power } => {
                let spawn_pos = p_pos + aim * 1.8;
                if !self.map.tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32).is_solid() {
                    let id = self.alloc_entity_id();
                    let mut prop = Self::make_prop(
                        id,
                        PropKind::ShieldDome,
                        spawn_pos,
                        Some(pid),
                        None,
                        None,
                    );
                    prop.hp = 70.0 + power as f32 * 25.0;
                    prop.max_hp = prop.hp;
                    self.props.push(prop);
                }
            }

            SpellAction::ChargedDome { power } => {
                // Shield + Shock = Hovering Tesla Storm Turret automatically zapping enemies with lightning arcs!
                let spawn_pos = p_pos + aim * 1.8;
                let tile = self.map.tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32);
                if !tile.is_solid() && tile != TileKind::Pit {
                    let id = self.alloc_entity_id();
                    let mut prop = Self::make_prop(
                        id,
                        PropKind::ShieldMonolith,
                        spawn_pos,
                        Some(pid),
                        None,
                        None,
                    );
                    prop.radius = 0.44;
                    prop.charge = 1.5 + power as f32 * 0.3;
                    prop.ttl = Some(6.5);
                    prop.pulse_timer = 0.25;
                    self.props.push(prop);
                }
            }

            SpellAction::IceWall { power } => {
                let spawn_pos = p_pos + aim * 1.6;
                if !self.map.tile(spawn_pos.x.floor() as i32, spawn_pos.y.floor() as i32).is_solid() {
                    let id = self.alloc_entity_id();
                    let mut prop = Self::make_prop(
                        id,
                        PropKind::IceWall,
                        spawn_pos,
                        Some(pid),
                        None,
                        None,
                    );
                    prop.hp = 35.0 + power as f32 * 15.0;
                    prop.max_hp = prop.hp;
                    self.props.push(prop);
                }
            }

            SpellAction::SelfFreeze { power } => {
                let p = &mut self.players[pidx];
                p.self_frozen = 3.2 + (power.saturating_sub(1) as f32) * 0.4;
                p.status_burn = 0.0;
                p.channeling = None;
                // Preserve momentum if moving
                if p.vel.length() < 1.5 {
                    p.vel += aim * 1.8;
                }
                self.paint_overlay_circle(p_pos, 1.1, TileOverlayKind::Ice, 12.0, Some(pid));
            }

            SpellAction::WarmCleanse { power } => {
                let p = &mut self.players[pidx];
                p.status_frozen = 0.0;
                p.status_wet = 0.0;
                p.self_frozen = 0.0;
                p.hp = (p.hp + 8.0 * power as f32).min(p.max_hp);
                // Harmless cleansing warmth pulse: thaw surrounding Ice tiles dry without
                // painting burning Fire (which would ignite the caster) or re-wetting Steam.
                let radius = 1.4_f32;
                let min_x = (p_pos.x - radius).floor().max(1.0) as u16;
                let max_x = (p_pos.x + radius).ceil().min((self.map.width - 2) as f32) as u16;
                let min_y = (p_pos.y - radius).floor().max(1.0) as u16;
                let max_y = (p_pos.y + radius).ceil().min((self.map.height - 2) as f32) as u16;
                for ty in min_y..=max_y {
                    for tx in min_x..=max_x {
                        let c = Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5);
                        if c.distance(p_pos) <= radius
                            && self.map.overlay(tx as i32, ty as i32) == TileOverlayKind::Ice
                        {
                            self.map.set_overlay(tx, ty, TileOverlayKind::None, 0.0);
                        }
                    }
                }
            }

            SpellAction::PersonalWard { element, power } => {
                let p = &mut self.players[pidx];
                p.ward_element = Some(element);
                p.ward_hp = 35.0 + power as f32 * 22.0;
            }

            SpellAction::ShockJolt { power, bonus } => {
                self.players[pidx].speed_boost_timer = 1.6 + power as f32 * 0.4;
                self.players[pidx].vel += aim * 7.5;
                self.apply_aoe_burst(
                    p_pos,
                    2.2,
                    18.0 * power as f32 * dmg_mult,
                    DamageKind::Shock,
                    Some(pid),
                    4.0,
                    false,
                );
                if bonus == Some(Element::Fire) {
                    self.paint_overlay_circle(p_pos, 1.5, TileOverlayKind::Fire, 4.0, Some(pid));
                } else if bonus == Some(Element::Ice) {
                    self.paint_overlay_circle(p_pos, 1.5, TileOverlayKind::Ice, 10.0, Some(pid));
                }
            }

            SpellAction::SteamShroud { power } => {
                let p = &mut self.players[pidx];
                p.status_burn = 0.0;
                p.speed_boost_timer = 1.4;
                self.paint_overlay_circle(
                    p_pos,
                    1.6 + power as f32 * 0.3,
                    TileOverlayKind::Steam,
                    6.0,
                    Some(pid),
                );
            }

            SpellAction::KineticShove { power, bonus } => {
                let heavy_shove = self.players[pidx].has_relic(RelicKind::HeavyShove);
                let mult = if heavy_shove { 1.6 } else { 1.0 };
                let radius = 3.2 + power as f32 * 0.45;
                let shove_speed = (10.5 + power as f32 * 2.2) * mult;

                // Shove movable props (StoneBoulder, OilCask, GlassPrism, BonePile)
                let mut prism_thermal = Vec::new();
                for (i, prop) in self.props.iter_mut().enumerate() {
                    if !prop.active {
                        continue;
                    }
                    let diff = prop.pos - p_pos;
                    let dist = diff.length();
                    if dist <= radius {
                        let dir = if dist > 0.05 { diff / dist } else { aim };
                        match prop.kind {
                            PropKind::StoneBoulder
                            | PropKind::OilCask
                            | PropKind::GlassPrism
                            | PropKind::BonePile => {
                                prop.vel += dir * shove_speed;
                                prop.last_shover = Some(pid);
                                if prop.kind == PropKind::GlassPrism && bonus == Some(Element::Ice) && prop.heat >= 0.45 {
                                    prism_thermal.push(i);
                                }
                                if prop.kind == PropKind::GlassPrism && bonus == Some(Element::Fire) {
                                    prop.heat = (prop.heat + 0.8).min(2.0);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                for idx in prism_thermal {
                    self.shatter_prism(idx, true, Some(pid));
                }

                // Shove Self-Frozen teammates (and push enemies)
                for p in &mut self.players {
                    if !p.alive || p.id == pid {
                        continue;
                    }
                    let diff = p.pos - p_pos;
                    let dist = diff.length();
                    if dist <= radius {
                        let dir = if dist > 0.05 { diff / dist } else { aim };
                        let boost = if p.self_frozen > 0.0 {
                            shove_speed * 1.35
                        } else {
                            shove_speed * 0.65
                        };
                        p.vel += dir * boost;
                    }
                }

                // Shove & chip-damage enemies
                let mut shove_hits = Vec::new();
                for (eidx, e) in self.enemies.iter_mut().enumerate() {
                    if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                        continue;
                    }
                    let diff = e.pos - p_pos;
                    let dist = diff.length();
                    if dist <= radius {
                        let dir = if dist > 0.05 { diff / dist } else { aim };
                        e.vel += dir * (shove_speed * 0.85);
                        e.knockback_timer = e.knockback_timer.max(0.75);
                        e.last_attacker = Some(pid);
                        shove_hits.push(eidx);
                    }
                }
                let kind = match bonus {
                    Some(Element::Fire) => DamageKind::Fire,
                    Some(Element::Ice) => DamageKind::Ice,
                    Some(Element::Shock) => DamageKind::Shock,
                    _ => DamageKind::Physical,
                };
                for eidx in shove_hits {
                    self.damage_enemy(
                        eidx,
                        (12.0 + power as f32 * 5.0) * dmg_mult,
                        kind,
                        p_pos,
                        Some(pid),
                        false,
                        false,
                        false,
                        false,
                    );
                }
                if let Some(b) = bonus {
                    let ov = match b {
                        Element::Fire => TileOverlayKind::Fire,
                        Element::Ice => TileOverlayKind::Ice,
                        Element::Shock => TileOverlayKind::Electrified,
                        Element::Shield => TileOverlayKind::None,
                    };
                    if ov != TileOverlayKind::None {
                        self.paint_overlay_circle(p_pos, radius * 0.8, ov, 6.0, Some(pid));
                    }
                }
                self.pending_events.push(SimEvent::Explosion {
                    x: p_pos.x,
                    y: p_pos.y,
                    radius,
                    element: Element::Shield,
                });
                self.shake_intensity = self.shake_intensity.max(0.35);
            }

            SpellAction::ElementalNova {
                element,
                power,
                secondary_shock,
            } => {
                let radius = 2.6 + power as f32 * 0.55;
                let base_dmg = (24.0 + power as f32 * 12.0) * dmg_mult;
                let (dkind, ev_elem, ov, ttl) = match element {
                    NovaElement::Fire => (DamageKind::Fire, Element::Fire, TileOverlayKind::Fire, 5.5),
                    NovaElement::Ice => (DamageKind::Ice, Element::Ice, TileOverlayKind::Ice, 14.0),
                    NovaElement::Shock => (DamageKind::Shock, Element::Shock, TileOverlayKind::Electrified, 1.4),
                    NovaElement::Steam => (DamageKind::Steam, Element::Ice, TileOverlayKind::Steam, 6.5),
                };
                self.apply_aoe_burst(p_pos, radius, base_dmg, dkind, Some(pid), 5.5, false);
                if secondary_shock {
                    self.apply_aoe_burst(p_pos, radius + 0.5, 14.0 * dmg_mult, DamageKind::Shock, Some(pid), 2.0, false);
                }
                self.paint_overlay_circle(p_pos, radius * 0.85, ov, ttl, Some(pid));
                self.pending_events.push(SimEvent::Explosion {
                    x: p_pos.x,
                    y: p_pos.y,
                    radius,
                    element: ev_elem,
                });
                self.shake_intensity = self.shake_intensity.max(0.4);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Channeled Beams, Glass Prism Refraction & Rift Singularities
    // -------------------------------------------------------------------------
    fn step_channels_and_beams(&mut self, dt: f32) {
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

    fn step_flamethrower(&mut self, pid: PlayerId, origin: Vec2, dir: Vec2, power: u8, dt: f32) {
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

        // Affect props: superheat ShieldDomes -> MoltenBell, heat GlassPrisms, cremate BonePiles,
        // ignite OilCasks, detonate Magma Landmines!
        let mut domes_to_convert = Vec::new();
        let mut bones_to_cremate = Vec::new();
        let mut casks_to_explode = Vec::new();
        let mut mines_to_detonate = Vec::new();
        for (i, prop) in self.props.iter_mut().enumerate() {
            if !prop.active {
                continue;
            }
            let diff = prop.pos - origin;
            let dist = diff.length();
            if dist <= range + prop.radius && dist > 0.01 && (diff / dist).dot(dir) >= cos_half - 0.10 {
                match prop.kind {
                    PropKind::ShieldDome => {
                        prop.heat += 1.65 * dt;
                        if prop.heat >= 1.0 {
                            domes_to_convert.push(i);
                        }
                    }
                    PropKind::ShieldMonolith if prop.heat > 0.5 => {
                        mines_to_detonate.push(i);
                    }
                    PropKind::GlassPrism => {
                        prop.heat = (prop.heat + 1.5 * dt).min(2.0);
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
                    _ => {}
                }
            }
        }
        for idx in domes_to_convert {
            self.convert_dome_to_molten_bell(idx, Some(pid));
        }
        for idx in bones_to_cremate {
            self.cremate_bone_pile(idx, Some(pid));
        }
        for idx in casks_to_explode {
            self.detonate_oil_cask(idx, Some(pid));
        }
        for idx in mines_to_detonate {
            self.detonate_magma_mine(idx, Some(pid));
        }

        // Damage enemies in cone
        let dps = 38.0 + power as f32 * 10.0;
        let mut hits = Vec::new();
        for (eidx, e) in self.enemies.iter().enumerate() {
            if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                continue;
            }
            let diff = e.pos - origin;
            let dist = diff.length();
            if dist <= range + e.radius && dist > 0.01 && (diff / dist).dot(dir) >= cos_half {
                hits.push(eidx);
            }
        }
        for eidx in hits {
            self.enemies[eidx].status_burn = 3.0;
            self.damage_enemy(
                eidx,
                dps * dt,
                DamageKind::Fire,
                origin,
                Some(pid),
                false,
                false,
                false,
                true,
            );
        }

        // Friendly fire on players in cone
        if self.friendly_fire {
            let ff_targets: Vec<PlayerId> = self
                .players
                .iter()
                .filter(|p| {
                    p.alive && p.id != pid && {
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
    fn trace_beam(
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
        let mut hit_enemies: Vec<usize> = Vec::new();
        let mut hit_players: Vec<PlayerId> = Vec::new();
        let mut sensors_triggered: Vec<(u16, u16)> = Vec::new();
        let mut water_tiles: Vec<(u16, u16)> = Vec::new();

        for s in 1..=steps {
            let pt = origin + dir * (s as f32 * step_size);
            let tx = pt.x.floor() as i32;
            let ty = pt.y.floor() as i32;
            let tile = self.map.tile(tx, ty);

            // BeamSensor ONLY triggers on a refracted beam (passed through a GlassPrism, depth >= 1)!
            if tile == TileKind::BeamSensor && is_refracted {
                let tcoord = (tx as u16, ty as u16);
                if !sensors_triggered.contains(&tcoord) {
                    sensors_triggered.push(tcoord);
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
                        PropKind::ShieldMonolith => {
                            if prop.heat > 0.5 && kind == ChannelKind::ShockBeam {
                                hit_magma_mine = Some(i);
                            }
                            end = pt;
                            stopped = true;
                            break;
                        }
                        _ => {}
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

        // Trigger beam sensors
        for st in sensors_triggered {
            self.trigger_puzzle_tile(PuzzleTriggerKind::BeamSensor, st);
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

        // Apply damage to enemies along beam
        let refracted_mult = if is_refracted { 1.35 } else { 1.0 };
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
                dps * dt,
                dkind,
                origin,
                owner,
                false,
                break_ward,
                false,
                true,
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
                // Rewarding +-4.5 deg magnetic snap toward aligned BeamSensors
                let snap_cos = 4.5_f32.to_radians().cos();
                for od in &mut out_dirs {
                    let mut best_dot = snap_cos;
                    let mut snapped = *od;
                    for link in &self.map.puzzle_links {
                        if link.trigger_kind == PuzzleTriggerKind::BeamSensor {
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
            }
        }
    }

    fn chain_shock_from(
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
                dmg,
                DamageKind::Shock,
                origin,
                owner,
                false,
                false,
                false,
                is_dot,
            );
        }
    }

    // -------------------------------------------------------------------------
    // Projectiles & Delayed Meteor Slam
    // -------------------------------------------------------------------------
    fn step_projectiles(&mut self, dt: f32) {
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
                    PropKind::Torch | PropKind::RelicPickup | PropKind::CursedAltarProp
                ) {
                    continue;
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
            if self.projectiles[i].ttl <= 0.0 {
                to_remove[i] = true;
                if matches!(
                    kind,
                    ProjectileKind::SteamOrb | ProjectileKind::OilPot | ProjectileKind::Fireball
                ) {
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
                    let (r, kb) = if proj.power >= 3 {
                        (2.8, 6.5)
                    } else if proj.power == 2 {
                        (2.0, 4.5)
                    } else {
                        (1.65, 3.2)
                    };
                    self.apply_aoe_burst(pos, r, proj.damage * 0.65, DamageKind::Fire, proj.owner, kb, false);
                    self.paint_overlay_circle(pos, r * 0.85, TileOverlayKind::Fire, 5.5, proj.owner);
                    if proj.power >= 3 {
                        self.break_cracked_walls_in_radius(pos, r);
                        self.shake_intensity = self.shake_intensity.max(0.6);
                    }
                    // FF = Cluster Ember Mortar: bursts into 4 fiery sub-munitions (power = 1, no recursion!)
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
                                ttl: 0.36,
                                damage: 22.0,
                                power: 1,
                                owner: proj.owner,
                                from_enemy: false,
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
                    self.apply_aoe_burst(pos, r, proj.damage, DamageKind::Steam, proj.owner, 5.5, false);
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
                    let r = 3.8;
                    self.apply_aoe_burst(pos, r, proj.damage, DamageKind::Fire, proj.owner, 10.5, true);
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

    fn handle_projectile_prop_hit(&mut self, proj_idx: usize, prop_idx: usize) {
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
            PropKind::ShieldMonolith if self.props[prop_idx].heat > 0.5 => {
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
            _ => {}
        }
    }

    fn handle_projectile_enemy_hit(&mut self, proj_idx: usize, eidx: usize) {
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
            proj.damage,
            dkind,
            proj.pos - proj.vel.normalize_or_zero(),
            proj.owner,
            false,
            false,
            proj.power >= 3,
            false,
        );
    }

    // -------------------------------------------------------------------------
    // Singularities
    // -------------------------------------------------------------------------
    fn step_singularities(&mut self, dt: f32) {
        let mut erupted = Vec::new();
        for i in 0..self.singularities.len() {
            self.singularities[i].ttl -= dt;
            let spos = self.singularities[i].pos;
            let rad = self.singularities[i].radius;
            let owner = self.singularities[i].owner;

            // Pull enemies inward & deal arcane DoT
            let mut damaged = Vec::new();
            for (eidx, e) in self.enemies.iter_mut().enumerate() {
                if e.hp <= 0.0 {
                    continue;
                }
                let diff = spos - e.pos;
                let dist = diff.length();
                if dist <= rad && dist > 0.15 {
                    e.vel += (diff / dist) * 14.0 * dt;
                    e.knockback_timer = e.knockback_timer.max(0.5);
                    if owner.is_some() {
                        e.last_attacker = owner;
                    }
                    damaged.push(eidx);
                }
            }
            for eidx in damaged {
                self.damage_enemy(
                    eidx,
                    18.0 * dt,
                    DamageKind::Arcane,
                    spos,
                    owner,
                    true,
                    false,
                    false,
                    true,
                );
            }

            // Pull movable props inward
            for prop in &mut self.props {
                if !prop.active {
                    continue;
                }
                if matches!(
                    prop.kind,
                    PropKind::StoneBoulder
                        | PropKind::OilCask
                        | PropKind::GlassPrism
                        | PropKind::BonePile
                ) {
                    let diff = spos - prop.pos;
                    let dist = diff.length();
                    if dist <= rad && dist > 0.2 {
                        prop.vel += (diff / dist) * 12.0 * dt;
                    }
                }
            }

            // Pull players gently inward
            for p in &mut self.players {
                if !p.alive {
                    continue;
                }
                let diff = spos - p.pos;
                let dist = diff.length();
                if dist <= rad && dist > 0.2 {
                    p.vel += (diff / dist) * 7.5 * dt;
                }
            }

            if self.singularities[i].ttl <= 0.0 {
                erupted.push((spos, rad, owner));
            }
        }
        self.singularities.retain(|s| s.ttl > 0.0);

        for (pos, rad, owner) in erupted {
            self.apply_aoe_burst(pos, rad, 68.0, DamageKind::Shock, owner, 9.5, true);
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

    // -------------------------------------------------------------------------
    // Props, Ice Friction Physics, Molten Bells, Prism Pedestals & Pressure Plates
    // -------------------------------------------------------------------------
    fn step_props(&mut self, dt: f32) {
        let prop_count = self.props.len();
        let mut molten_detonations = Vec::new();
        let mut cask_detonations = Vec::new();
        let mut mine_detonations: Vec<(usize, Option<PlayerId>)> = Vec::new();
        let mut prism_shatters: Vec<(usize, bool, Option<PlayerId>)> = Vec::new();
        let mut bones_to_cremate: Vec<(usize, Option<PlayerId>)> = Vec::new();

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
                        self.apply_aoe_burst(bpos, 2.8, 12.0, DamageKind::Fire, owner, 1.5, false);
                    }
                }
                PropKind::ShieldMonolith if self.props[i].heat > 0.5 => {
                    // Magma Landmine: detonates violently when any enemy steps within 1.2 tiles!
                    let pos = self.props[i].pos;
                    let owner = self.props[i].owner;
                    let triggered = self.enemies.iter().any(|e| {
                        e.hp > 0.0
                            && e.kind != EnemyKind::FriendlySkull
                            && e.pos.distance(pos) <= 1.2 + e.radius * 0.5
                    });
                    if triggered {
                        mine_detonations.push((i, owner));
                        continue;
                    }
                }
                PropKind::ShieldMonolith | PropKind::ShieldDome if self.props[i].charge > 0.5 => {
                    // Tesla Storm Turret: automatically zaps nearest enemy within 5.5 tiles every 0.55s
                    // with a visible crackling lightning arc (and chains to Wet/Steam foes)!
                    self.props[i].angle = (self.props[i].angle + dt * 2.4) % std::f32::consts::TAU;
                    self.props[i].pulse_timer -= dt;
                    if self.props[i].pulse_timer <= 0.0 {
                        self.props[i].pulse_timer = 0.55;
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
                                    && e.pos.distance(pos) <= 5.5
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
                            let dmg = 20.0 + charge * 5.0;
                            self.damage_enemy(
                                eidx,
                                dmg,
                                DamageKind::Shock,
                                pos,
                                owner,
                                false,
                                false,
                                false,
                                false,
                            );
                            if self.enemies[eidx].status_wet > 0.0 {
                                let extra = owner
                                    .and_then(|oid| self.players.iter().find(|p| p.id == oid))
                                    .map(|p| if p.has_relic(RelicKind::StaticChain) { 2 } else { 0 })
                                    .unwrap_or(0);
                                self.chain_shock_from(eidx, dmg * 0.65, 2 + extra, 4.5, owner, false);
                            }
                        }
                    }
                }
                PropKind::OilCask => {
                    let pos = self.props[i].pos;
                    if self.map.overlay(pos.x.floor() as i32, pos.y.floor() as i32) == TileOverlayKind::Fire {
                        cask_detonations.push(i);
                        continue;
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

            // Movable prop physics (StoneBoulder, OilCask, GlassPrism, BonePile)
            if matches!(
                kind,
                PropKind::StoneBoulder | PropKind::OilCask | PropKind::GlassPrism | PropKind::BonePile
            ) {
                let pos = self.props[i].pos;
                let vel_now = self.props[i].vel;
                let lead_pos = pos + vel_now.normalize_or_zero() * (self.props[i].radius + 0.15);
                let tx = pos.x.floor() as i32;
                let ty = pos.y.floor() as i32;
                let tile = self.map.tile(tx, ty);
                let on_ice = self.map.overlay(tx, ty) == TileOverlayKind::Ice
                    || self.map.overlay(lead_pos.x.floor() as i32, lead_pos.y.floor() as i32)
                        == TileOverlayKind::Ice;

                // Frictionless Ice vs heavy stone friction with Strang-split damping (20Hz == 60Hz)!
                let damping = if kind == PropKind::StoneBoulder && tile == TileKind::PressurePlate {
                    // Subtle plate detent so sliding boulders seat cleanly on pressure plates
                    7.5
                } else if on_ice {
                    0.18
                } else {
                    match kind {
                        PropKind::StoneBoulder => 5.2,
                        _ => 4.6,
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

                    let (moved, mut new_vel) = self.move_circle_against_world(pos, vel, radius, dt, false);
                    new_vel *= half_decay;
                    if new_vel.length_squared() < 0.01 {
                        new_vel = Vec2::ZERO;
                    }
                    self.props[i].pos = moved;
                    self.props[i].vel = new_vel;

                    // Boulder interactions while moving fast (swept segment checks for 20Hz parity!)
                    if kind == PropKind::StoneBoulder && speed > 3.0 {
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
                                    PropKind::ShieldMonolith => {
                                        let n = diff.normalize_or_zero();
                                        let v = self.props[i].vel;
                                        if v.dot(n) < 0.0 {
                                            self.props[i].vel = (v - 2.0 * v.dot(n) * n) * 0.95;
                                            self.props[i].pos = self.props[j].pos + n * (min_d + 0.05);
                                        }
                                    }
                                    PropKind::GlassPrism if speed > 4.5 => {
                                        prism_shatters.push((j, false, shover));
                                    }
                                    PropKind::OilCask if speed > 4.2 => {
                                        cask_detonations.push(j);
                                    }
                                    _ => {}
                                }
                            }
                        }

                        // Crush enemies (ignores DreadKnight armor & breaks Reliquary Lich ward!)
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
                            let dmg = 45.0 + speed * 4.5;
                            self.enemies[eidx].vel += dir * (speed * 0.9);
                            self.enemies[eidx].knockback_timer =
                                self.enemies[eidx].knockback_timer.max(0.75);
                            if shover.is_some() {
                                self.enemies[eidx].last_attacker = shover;
                            }
                            self.damage_enemy(
                                eidx,
                                dmg,
                                DamageKind::Physical,
                                pos,
                                shover,
                                true, // ignores DreadKnight armor
                                true, // breaks Reliquary Lich ward!
                                true,
                                false,
                            );
                            self.pending_events.push(SimEvent::BoulderCrush {
                                x: epos.x,
                                y: epos.y,
                            });
                            self.hitstop_secs = self.hitstop_secs.max(0.045);
                            self.shake_intensity = self.shake_intensity.max(0.55);
                        }
                    }
                } else {
                    self.props[i].vel *= half_decay;
                    if self.props[i].vel.length_squared() < 0.01 {
                        self.props[i].vel = Vec2::ZERO;
                    }
                }

                // Check PressurePlate activation by StoneBoulder (swept segment test)!
                if kind == PropKind::StoneBoulder {
                    let bpos = self.props[i].pos;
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
                        } else if drift > 0.35 && self.props[i].vel.length() < 0.4 {
                            // Gently spring/snap back onto pedestal center once blast velocity settles
                            let pull_t = exp_lerp_factor(9.0, dt);
                            let next_p = ppos.lerp(ped_pos, pull_t);
                            if next_p.distance(ped_pos) <= 0.06 {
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
        for idx in cask_detonations {
            self.detonate_oil_cask(idx, None);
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

        // Remove inactive props
        self.props.retain(|p| p.active);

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
    }

    fn convert_dome_to_molten_bell(&mut self, prop_idx: usize, heater: Option<PlayerId>) {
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

    fn detonate_molten_bell(&mut self, prop_idx: usize) {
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
        self.apply_aoe_burst(pos, radius, 78.0, DamageKind::Fire, owner, 9.0, true);
        self.paint_overlay_circle(pos, radius * 0.75, TileOverlayKind::Fire, 6.0, owner);
        self.break_cracked_walls_in_radius(pos, radius);
        self.pending_events.push(SimEvent::Explosion {
            x: pos.x,
            y: pos.y,
            radius,
            element: Element::Fire,
        });
        self.hitstop_secs = self.hitstop_secs.max(0.06);
        self.shake_intensity = self.shake_intensity.max(0.85);
    }

    fn detonate_oil_cask(&mut self, prop_idx: usize, attacker: Option<PlayerId>) {
        if !self.props[prop_idx].active {
            return;
        }
        self.props[prop_idx].active = false;
        let pos = self.props[prop_idx].pos;
        let radius = 3.5;
        self.apply_aoe_burst(pos, radius, 58.0, DamageKind::Fire, attacker, 8.0, true);
        self.paint_overlay_circle(pos, radius * 0.85, TileOverlayKind::Fire, 6.5, attacker);
        self.break_cracked_walls_in_radius(pos, radius);
        self.pending_events.push(SimEvent::Explosion {
            x: pos.x,
            y: pos.y,
            radius,
            element: Element::Fire,
        });
        self.shake_intensity = self.shake_intensity.max(0.65);
    }

    fn detonate_magma_mine(&mut self, prop_idx: usize, attacker: Option<PlayerId>) {
        if !self.props[prop_idx].active {
            return;
        }
        self.props[prop_idx].active = false;
        let pos = self.props[prop_idx].pos;
        let owner = attacker.or(self.props[prop_idx].owner);
        let radius = 2.8;
        self.apply_aoe_burst(pos, radius, 54.0, DamageKind::Fire, owner, 7.5, false);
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

    fn shatter_prism(&mut self, prop_idx: usize, thermal: bool, owner: Option<PlayerId>) {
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

    fn shatter_ice_wall(&mut self, prop_idx: usize, owner: Option<PlayerId>) {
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

    fn cremate_bone_pile(&mut self, prop_idx: usize, owner: Option<PlayerId>) {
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
                self.damage_enemy(eidx, 50.0, DamageKind::Fire, pos, owner, true, false, true, false);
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
        }
    }

    // -------------------------------------------------------------------------
    // Elemental Tile Alchemy & Overlays
    // -------------------------------------------------------------------------
    fn paint_overlay_circle(
        &mut self,
        center: Vec2,
        radius: f32,
        kind: TileOverlayKind,
        ttl: f32,
        owner: Option<PlayerId>,
    ) {
        let min_x = (center.x - radius).floor().max(1.0) as u16;
        let max_x = (center.x + radius).ceil().min((self.map.width - 2) as f32) as u16;
        let min_y = (center.y - radius).floor().max(1.0) as u16;
        let max_y = (center.y + radius).ceil().min((self.map.height - 2) as f32) as u16;
        for ty in min_y..=max_y {
            for tx in min_x..=max_x {
                let p = Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5);
                if p.distance(center) <= radius {
                    self.paint_tile_overlay(tx, ty, kind, ttl, owner);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_overlay_circle_outside(
        &mut self,
        center: Vec2,
        radius: f32,
        exclude_center: Vec2,
        exclude_radius: f32,
        kind: TileOverlayKind,
        ttl: f32,
        owner: Option<PlayerId>,
    ) {
        let min_x = (center.x - radius).floor().max(1.0) as u16;
        let max_x = (center.x + radius).ceil().min((self.map.width - 2) as f32) as u16;
        let min_y = (center.y - radius).floor().max(1.0) as u16;
        let max_y = (center.y + radius).ceil().min((self.map.height - 2) as f32) as u16;
        for ty in min_y..=max_y {
            for tx in min_x..=max_x {
                let p = Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5);
                if p.distance(center) <= radius && p.distance(exclude_center) >= exclude_radius {
                    self.paint_tile_overlay(tx, ty, kind, ttl, owner);
                }
            }
        }
    }

    fn paint_tile_overlay(
        &mut self,
        tx: u16,
        ty: u16,
        kind: TileOverlayKind,
        ttl: f32,
        owner: Option<PlayerId>,
    ) {
        let base = self.map.tile(tx as i32, ty as i32);
        if base.is_solid() || base == TileKind::Pit {
            return;
        }
        let existing = self.map.overlay(tx as i32, ty as i32);
        let tile_pos = Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5);

        match (existing, kind) {
            // Fire + Ice -> Steam (and throttled SteamDetonator explosion!)
            (TileOverlayKind::Ice, TileOverlayKind::Fire)
            | (TileOverlayKind::Fire, TileOverlayKind::Ice) => {
                self.map.set_overlay(tx, ty, TileOverlayKind::Steam, 6.5);
                let trigger_detonator = if let Some(oid) = owner {
                    if let Some(p) = self.players.iter_mut().find(|p| p.id == oid) {
                        if p.has_relic(RelicKind::SteamDetonator) && p.steam_detonator_cd <= 0.0 {
                            p.steam_detonator_cd = STEAM_DETONATOR_COOLDOWN;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if trigger_detonator {
                    self.apply_aoe_burst(tile_pos, 2.5, 28.0, DamageKind::Steam, owner, 5.0, false);
                    self.pending_events.push(SimEvent::Explosion {
                        x: tile_pos.x,
                        y: tile_pos.y,
                        radius: 2.5,
                        element: Element::Ice,
                    });
                }
            }
            // Fire onto Water -> Steam
            (_, TileOverlayKind::Fire) if base == TileKind::Water => {
                self.map.set_overlay(tx, ty, TileOverlayKind::Steam, 5.5);
            }
            // Shock onto Water/Steam/Electrified -> Electrify connected conductive channel
            (_, TileOverlayKind::Electrified)
                if base == TileKind::Water
                    || existing == TileOverlayKind::Steam
                    || existing == TileOverlayKind::Electrified =>
            {
                self.electrify_water_from(tx, ty);
            }
            _ => {
                self.map.set_overlay(tx, ty, kind, ttl);
            }
        }
    }

    fn electrify_water_from(&mut self, start_x: u16, start_y: u16) {
        // Fast short-circuit before allocating VecDeque!
        let start_base = self.map.tile(start_x as i32, start_y as i32);
        let start_ov = self.map.overlay(start_x as i32, start_y as i32);
        if start_base != TileKind::Water
            && start_ov != TileOverlayKind::Steam
            && start_ov != TileOverlayKind::Electrified
        {
            return;
        }
        let mut q = VecDeque::with_capacity(48);
        let mut visited: Vec<(u16, u16)> = Vec::with_capacity(40);
        let mut conductive_sensors: Vec<(u16, u16)> = Vec::new();
        q.push_back((start_x, start_y));
        visited.push((start_x, start_y));
        let mut count = 0usize;
        while let Some((cx, cy)) = q.pop_front() {
            if count >= 36 {
                break;
            }
            let base = self.map.tile(cx as i32, cy as i32);
            let ov = self.map.overlay(cx as i32, cy as i32);
            if base == TileKind::Water
                || ov == TileOverlayKind::Steam
                || ov == TileOverlayKind::Electrified
            {
                self.map.set_overlay(cx, cy, TileOverlayKind::Electrified, 1.2);
                count += 1;
                for (dx, dy) in [(1i32, 0), (-1, 0), (0, 1), (0, -1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if !self.map.in_bounds(nx, ny) {
                        continue;
                    }
                    let ncoord = (nx as u16, ny as u16);
                    let nbase = self.map.tile(nx, ny);
                    if nbase == TileKind::BeamSensor {
                        if !conductive_sensors.contains(&ncoord) {
                            conductive_sensors.push(ncoord);
                        }
                        continue;
                    }
                    let nov = self.map.overlay(nx, ny);
                    if (nbase == TileKind::Water
                        || nov == TileOverlayKind::Steam
                        || nov == TileOverlayKind::Electrified)
                        && !visited.contains(&ncoord)
                    {
                        visited.push(ncoord);
                        q.push_back(ncoord);
                    }
                }
            }
        }
        for sensor_tile in conductive_sensors {
            self.trigger_puzzle_tile(PuzzleTriggerKind::ConductiveChannel, sensor_tile);
        }
    }

    fn step_overlays(&mut self, dt: f32) {
        let w = self.map.width as usize;
        let h = self.map.height as usize;

        // Fire propagation through adjacent Oil tiles (sparse O(active_overlays), never scans 4,368 tiles!)
        self.fire_spread_timer -= dt;
        if self.fire_spread_timer <= 0.0 {
            self.fire_spread_timer = 0.14;
            if !self.map.active_overlays.is_empty() {
                let mut ignite_coords = Vec::new();
                for &idx in &self.map.active_overlays {
                    if self.map.overlays[idx] != TileOverlayKind::Fire {
                        continue;
                    }
                    let x = idx % w;
                    let y = idx / w;
                    if x == 0 || y == 0 || x + 1 >= w || y + 1 >= h {
                        continue;
                    }
                    for (dx, dy) in [(1isize, 0), (-1, 0), (0, 1), (0, -1)] {
                        let nx = (x as isize + dx) as usize;
                        let ny = (y as isize + dy) as usize;
                        let nidx = ny * w + nx;
                        if self.map.overlays[nidx] == TileOverlayKind::Oil {
                            ignite_coords.push((nx as u16, ny as u16));
                        }
                    }
                }
                for (ix, iy) in ignite_coords {
                    self.map.set_overlay(ix, iy, TileOverlayKind::Fire, 5.5);
                }
            }
        }

        // Decay overlay timers sparsely in O(active_overlays) with zero duplicate entries
        let mut idx_pos = 0;
        while idx_pos < self.map.active_overlays.len() {
            let i = self.map.active_overlays[idx_pos];
            if self.map.overlays[i] == TileOverlayKind::None {
                self.map.overlay_timers[i] = 0.0;
                self.map.overlay_queued[i] = false;
                self.map.active_overlays.swap_remove(idx_pos);
                continue;
            }
            self.map.overlay_timers[i] -= dt;
            if self.map.overlay_timers[i] <= 0.0 {
                self.map.overlays[i] = TileOverlayKind::None;
                self.map.overlay_timers[i] = 0.0;
                self.map.overlay_queued[i] = false;
                self.map.active_overlays.swap_remove(idx_pos);
            } else {
                idx_pos += 1;
            }
        }

        // Apply overlay hazards to enemies
        let enemy_count = self.enemies.len();
        for eidx in 0..enemy_count {
            if self.enemies[eidx].hp <= 0.0 || self.enemies[eidx].kind == EnemyKind::FriendlySkull {
                continue;
            }
            let pos = self.enemies[eidx].pos;
            let tx = pos.x.floor() as i32;
            let ty = pos.y.floor() as i32;
            let base = self.map.tile(tx, ty);
            let ov = self.map.overlay(tx, ty);
            if base == TileKind::Water && ov != TileOverlayKind::Ice {
                self.enemies[eidx].status_wet = self.enemies[eidx].status_wet.max(2.5);
            }
            match ov {
                TileOverlayKind::Fire => {
                    self.enemies[eidx].status_burn = self.enemies[eidx].status_burn.max(2.0);
                    self.damage_enemy(
                        eidx,
                        14.0 * dt,
                        DamageKind::Fire,
                        pos,
                        None,
                        false,
                        false,
                        false,
                        true,
                    );
                }
                TileOverlayKind::Steam => {
                    self.enemies[eidx].status_wet = self.enemies[eidx].status_wet.max(5.0);
                }
                TileOverlayKind::Electrified => {
                    self.damage_enemy(
                        eidx,
                        32.0 * dt,
                        DamageKind::Shock,
                        pos,
                        None,
                        false,
                        false,
                        false,
                        true,
                    );
                }
                TileOverlayKind::GlassShards => {
                    if self.enemies[eidx].kind != EnemyKind::FrostWraith
                        && self.enemies[eidx].vel.length() > 0.4
                    {
                        self.damage_enemy(
                            eidx,
                            16.0 * dt,
                            DamageKind::Physical,
                            pos,
                            None,
                            false,
                            false,
                            false,
                            true,
                        );
                    }
                }
                _ => {}
            }
        }

        // Apply overlay effects to players
        let pids: Vec<PlayerId> = self.players.iter().filter(|p| p.alive).map(|p| p.id).collect();
        for pid in pids {
            let Some(pidx) = self.players.iter().position(|p| p.id == pid) else {
                continue;
            };
            let pos = self.players[pidx].pos;
            let tx = pos.x.floor() as i32;
            let ty = pos.y.floor() as i32;
            let base = self.map.tile(tx, ty);
            let ov = self.map.overlay(tx, ty);
            if base == TileKind::Water && ov != TileOverlayKind::Ice {
                self.players[pidx].status_wet = self.players[pidx].status_wet.max(2.5);
            }
            match ov {
                TileOverlayKind::Fire => {
                    if self.players[pidx].self_frozen <= 0.0
                        && self.players[pidx].flame_grace_timer <= 0.0
                    {
                        self.players[pidx].status_burn = self.players[pidx].status_burn.max(1.5);
                        self.damage_player(pid, 10.0 * dt, DamageKind::Fire, None, true);
                    }
                }
                TileOverlayKind::Steam => {
                    self.players[pidx].status_wet = self.players[pidx].status_wet.max(4.5);
                }
                TileOverlayKind::Electrified => {
                    self.damage_player(pid, 20.0 * dt, DamageKind::Shock, None, true);
                }
                _ => {}
            }
        }
    }

    // -------------------------------------------------------------------------
    // Dual Multi-Source BFS Flow-Fields (Walkers & Floaters)
    // -------------------------------------------------------------------------
    fn is_flow_tile_passable(&self, x: i32, y: i32, floater: bool) -> bool {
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

    fn update_flow_fields(&mut self, dt: f32) {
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

    fn recompute_flow_field(&mut self, floater: bool) {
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

    fn sample_flow_dir(&self, pos: Vec2, target_pos: Vec2, floater: bool) -> Vec2 {
        let direct = target_pos - pos;
        let dist = direct.length();
        let direct_dir = if dist > 1e-4 {
            direct / dist
        } else {
            Vec2::new(1.0, 0.0)
        };

        // Switch to smooth direct seek at close range when LOS is clear (and no hazard underfoot for walkers)
        if dist < 3.2 && self.has_line_of_sight(pos, target_pos) {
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
    fn step_enemies(&mut self, dt: f32) {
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
            self.enemies[i].anim_time = (self.enemies[i].anim_time + dt * 5.0).rem_euclid(4096.0);

            if self.enemies[i].status_burn > 0.0 {
                let pos = self.enemies[i].pos;
                let att = self.enemies[i].last_attacker;
                self.damage_enemy(
                    i,
                    9.0 * dt,
                    DamageKind::Fire,
                    pos,
                    att,
                    false,
                    false,
                    false,
                    true,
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
                            35.0,
                            DamageKind::Fire,
                            np,
                            None,
                            false,
                            false,
                            true,
                            false,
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

            match kind {
                EnemyKind::Skeleton => {
                    let steer = self.sample_flow_dir(pos, target_pos, false);
                    let desired = steer * (2.65 * speed_mult);
                    self.enemies[i].vel = self.enemies[i]
                        .vel
                        .lerp(desired, exp_lerp_factor(6.0, dt));
                    if dist <= self.enemies[i].radius + PLAYER_RADIUS + 0.35 && self.enemies[i].attack_cd <= 0.0 {
                        self.enemies[i].attack_cd = 1.05;
                        self.damage_player(target_pid, 12.0, DamageKind::Physical, None, false);
                    }
                }

                EnemyKind::DreadKnight => {
                    let steer = self.sample_flow_dir(pos, target_pos, false);
                    let desired = steer * (1.85 * speed_mult);
                    self.enemies[i].vel = self.enemies[i]
                        .vel
                        .lerp(desired, exp_lerp_factor(4.5, dt));
                    if dist <= self.enemies[i].radius + PLAYER_RADIUS + 0.45 && self.enemies[i].attack_cd <= 0.0 {
                        self.enemies[i].attack_cd = 1.45;
                        self.damage_player(target_pid, 20.0, DamageKind::Physical, None, false);
                    }
                }

                EnemyKind::FrostWraith => {
                    let steer = self.sample_flow_dir(pos, target_pos, true);
                    let desired = steer * 2.55;
                    self.enemies[i].vel = self.enemies[i]
                        .vel
                        .lerp(desired, exp_lerp_factor(5.5, dt));
                    if dist <= self.enemies[i].radius + PLAYER_RADIUS + 0.35 && self.enemies[i].attack_cd <= 0.0 {
                        self.enemies[i].attack_cd = 1.15;
                        self.damage_player(target_pid, 11.0, DamageKind::Ice, None, false);
                        if let Some(p) = self.players.iter_mut().find(|p| p.id == target_pid) {
                            p.status_frozen = p.status_frozen.max(1.8);
                        }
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
                        self.sample_flow_dir(pos, target_pos, false) * (2.8 * speed_mult)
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
                        self.enemies[i].attack_cd = 2.6;
                        let pid = self.alloc_entity_id();
                        self.projectiles.push(Projectile {
                            id: pid,
                            kind: ProjectileKind::OilPot,
                            pos: pos + dir * 0.5,
                            vel: dir * 6.8,
                            radius: 0.28,
                            ttl: (dist / 6.8).clamp(0.3, 1.4),
                            damage: 8.0,
                            power: 1,
                            owner: None,
                            from_enemy: true,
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
                    // Multi-phase boss state machine!
                    // Defer phase-threshold ward reform until any active 8s vulnerable window finishes
                    // so breaking the ward never cancels the player's DPS window in 0ms!
                    let hp_frac = self.enemies[i].hp / self.enemies[i].max_hp;
                    let target_phase = if hp_frac <= 0.33 {
                        3
                    } else if hp_frac <= 0.66 {
                        2
                    } else {
                        1
                    };
                    let phase_advanced = target_phase > self.enemies[i].boss_phase;
                    if phase_advanced {
                        self.enemies[i].boss_phase = target_phase;
                        if self.enemies[i].ward_active || self.enemies[i].ward_vulnerable_timer <= 0.0 {
                            self.enemies[i].ward_active = true;
                            self.enemies[i].ward_hp = 100.0;
                            self.enemies[i].ward_vulnerable_timer = 0.0;
                            self.spawn_floating_text(
                                pos,
                                format!("PHASE {} WARD!", target_phase),
                                [200, 110, 255],
                                1.4,
                            );
                        } else {
                            self.spawn_floating_text(
                                pos,
                                format!("PHASE {}!", target_phase),
                                [255, 180, 96],
                                1.35,
                            );
                        }
                    }

                    // Manage 8s vulnerable window
                    if !self.enemies[i].ward_active {
                        self.enemies[i].ward_vulnerable_timer -= dt;
                        if self.enemies[i].ward_vulnerable_timer <= 0.0 {
                            self.enemies[i].ward_active = true;
                            self.enemies[i].ward_hp = 100.0;
                            self.spawn_floating_text(pos, "WARD REFORMED!", [200, 110, 255], 1.2);
                        }
                    }

                    // Hover & kite in sanctum
                    let orbit = Vec2::new(-dir.y, dir.x) * 1.4;
                    let desired = if dist < 5.5 {
                        (-dir * 1.6 + orbit) * speed_mult
                    } else if dist > 10.0 {
                        (dir * 1.8 + orbit) * speed_mult
                    } else {
                        orbit * speed_mult
                    };
                    self.enemies[i].vel = self.enemies[i]
                        .vel
                        .lerp(desired, exp_lerp_factor(4.0, dt));

                    // Attack cadence scales by phase
                    if self.enemies[i].attack_cd <= 0.0 {
                        let phase = self.enemies[i].boss_phase;
                        self.enemies[i].attack_cd = match phase {
                            1 => 2.2,
                            2 => 1.75,
                            _ => 1.35,
                        };
                        let orb_count: i32 = match phase {
                            1 => 3,
                            2 => 5,
                            _ => 7,
                        };
                        let base_ang = dir.y.atan2(dir.x);
                        let spread = 0.24;
                        let half = orb_count / 2;
                        for k in -half..=half {
                            let a = base_ang + (k as f32) * spread;
                            let odir = Vec2::new(a.cos(), a.sin());
                            let oid = self.alloc_entity_id();
                            self.projectiles.push(Projectile {
                                id: oid,
                                kind: ProjectileKind::LichOrb,
                                pos: pos + odir * 0.9,
                                vel: odir * (6.2 + phase as f32 * 0.7),
                                radius: 0.30,
                                ttl: 3.2,
                                damage: 15.0 + phase as f32 * 3.0,
                                power: phase,
                                owner: None,
                                from_enemy: true,
                            });
                        }
                        let active_bones = self
                            .props
                            .iter()
                            .filter(|p| p.active && p.kind == PropKind::BonePile)
                            .count()
                            + spawned_bones.len();
                        if active_bones < MAX_LICH_BONE_PILES && self.rng.gen_bool(0.35) {
                            spawned_bones.push(
                                pos + Vec2::new(
                                    self.rng.gen_range(-2.0..2.0),
                                    self.rng.gen_range(-2.0..2.0),
                                ),
                            );
                        }
                    }

                    // Reliquary Lich raises its own BonePiles (2.4s channel, 6.5s cd, <5 skeletons)
                    // and inherits Ritual Sabotage if players cremate the targeted bone pile mid-chant!
                    if let Some(bone_id) = self.enemies[i].channeling_raise {
                        let valid_bpos = self
                            .props
                            .iter()
                            .find(|p| p.active && p.id == bone_id && p.kind == PropKind::BonePile)
                            .map(|p| p.pos)
                            .filter(|&bpos| self.has_line_of_sight(pos, bpos));
                        if let Some(bpos) = valid_bpos {
                            self.enemies[i].vel *= (-3.5 * dt).exp();
                            self.enemies[i].raise_timer += dt;
                            if self.enemies[i].raise_timer >= 2.4 {
                                self.enemies[i].channeling_raise = None;
                                self.enemies[i].raise_timer = 0.0;
                                self.enemies[i].raise_cd = 6.5;
                                consumed_bones.push(bone_id);
                                spawned_skeletons.push((bpos, self.enemies[i].room_id));
                            }
                        } else {
                            self.enemies[i].channeling_raise = None;
                            self.enemies[i].raise_timer = 0.0;
                        }
                    } else if self.enemies[i].raise_cd <= 0.0 {
                        let lich_room = self.enemies[i].room_id;
                        let skels_in_sanctum = self
                            .enemies
                            .iter()
                            .filter(|e| {
                                e.hp > 0.0
                                    && e.kind == EnemyKind::Skeleton
                                    && e.room_id == lich_room
                            })
                            .count()
                            + spawned_skeletons.len();
                        if skels_in_sanctum < 5 {
                            let near_bone = self
                                .props
                                .iter()
                                .filter(|p| {
                                    p.active
                                        && p.kind == PropKind::BonePile
                                        && p.pos.distance(pos) <= 9.0
                                        && self.has_line_of_sight(pos, p.pos)
                                })
                                .min_by(|a, b| {
                                    a.pos
                                        .distance_squared(pos)
                                        .partial_cmp(&b.pos.distance_squared(pos))
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .map(|p| p.id);
                            if let Some(bid) = near_bone {
                                self.enemies[i].channeling_raise = Some(bid);
                                self.enemies[i].raise_timer = 0.0;
                            }
                        }
                    }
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

    fn cleanup_dead_enemies(&mut self) {
        let mut drops: Vec<(EnemyKind, Vec2, Option<PlayerId>, bool)> = Vec::new();
        let mut lich_defeated = false;

        for e in &self.enemies {
            if e.hp <= 0.0 && e.kind != EnemyKind::TrainingDummy {
                drops.push((e.kind, e.pos, e.last_attacker, e.fell_in_pit));
                if e.kind == EnemyKind::ReliquaryLich {
                    lich_defeated = true;
                }
            }
        }
        self.enemies.retain(|e| e.hp > 0.0 || e.kind == EnemyKind::TrainingDummy);

        for (kind, pos, attacker, fell_in_pit) in drops {
            if kind == EnemyKind::FriendlySkull {
                continue;
            }
            if let Some(pid) = attacker {
                if let Some(acc) = self.players.iter().find(|p| p.id == pid).map(|p| p.account_id.clone()) {
                    self.record_stat_delta(acc, |d| d.kills += 1);
                }
            }
            if fell_in_pit {
                // Enemy plummeted into a chasm pit — no bone pile or oil puddle left behind!
                continue;
            }
            match kind {
                EnemyKind::Skeleton => {
                    let bid = self.alloc_entity_id();
                    self.props.push(Self::make_prop(bid, PropKind::BonePile, pos, None, None, None));
                }
                EnemyKind::OilGoblin => {
                    self.paint_overlay_circle(pos, 1.8, TileOverlayKind::Oil, 22.0, None);
                }
                _ => {}
            }
        }

        if lich_defeated {
            // Reopen boss sanctum gate
            for &(gx, gy) in &self.map.boss_gate_tiles.clone() {
                self.map.set_tile(gx, gy, TileKind::PortcullisOpen);
            }
            let clear_secs = self.run_elapsed_secs;
            let floor = self.current_floor;
            let seed = self.current_seed;
            self.phase = GamePhase::Victory {
                floor,
                clear_secs,
                seed,
            };
            self.pending_events.push(SimEvent::RunVictory { floor, clear_secs });
            let accounts: Vec<String> = self.players.iter().map(|p| p.account_id.clone()).collect();
            for acc in accounts {
                self.record_stat_delta(acc, |d| {
                    d.run_won = true;
                    d.best_floor = d.best_floor.max(floor as u32);
                    d.lich_clear_secs = Some(match d.lich_clear_secs {
                        Some(prev) => prev.min(clear_secs),
                        None => clear_secs,
                    });
                });
            }
        }
    }

    // -------------------------------------------------------------------------
    // Room Discovery, Combat Clears, Relic Draft, Boss Seal & Hub Summon Circle
    // -------------------------------------------------------------------------
    fn step_rooms_and_phase(&mut self, dt: f32) {
        // Hub summon circle logic
        if matches!(self.phase, GamePhase::Hub) {
            let alive_count = self.players.iter().filter(|p| p.alive).count();
            let on_circle = self
                .players
                .iter()
                .filter(|p| {
                    p.alive
                        && self.map.tile(p.pos.x.floor() as i32, p.pos.y.floor() as i32)
                            == TileKind::SummonCircle
                })
                .count();
            self.players_on_summon = on_circle as u8;
            if alive_count > 0 && on_circle > 0 {
                let rate = if on_circle == alive_count { 1.0 / 1.4 } else { 0.35 };
                self.summon_progress = (self.summon_progress + dt * rate).min(1.0);
                if self.players.iter().any(|p| p.alive && p.did_interact_this_tick) {
                    self.summon_progress = (self.summon_progress + 0.5).min(1.0);
                }
                if self.summon_progress >= 1.0 {
                    let seed = self.rng.gen::<u64>();
                    self.start_floor(seed, 1, false);
                }
            } else {
                self.summon_progress = (self.summon_progress - dt * 1.5).max(0.0);
            }
            return;
        }

        if !matches!(self.phase, GamePhase::ActiveRun { .. }) {
            return;
        }

        // Check total party wipe -> GameOver
        if !self.players.is_empty() && !self.players.iter().any(|p| p.alive) {
            self.phase = GamePhase::GameOver {
                floor: self.current_floor,
                rooms_cleared: self.rooms_cleared,
                seed: self.current_seed,
            };
            return;
        }

        // Discover rooms players enter or approach
        let player_positions: Vec<Vec2> = self.players.iter().filter(|p| p.alive).map(|p| p.pos).collect();
        for pos in &player_positions {
            if let Some(rid) = self.map.room_at(pos.x, pos.y) {
                self.active_room_id = rid;
                if let Some(room) = self.map.rooms.iter_mut().find(|r| r.id == rid) {
                    room.discovered = true;
                }
            }
            // Reveal adjacent side room on minimap once close
            for room in &mut self.map.rooms {
                if room.kind == RoomKind::RelicSide && !room.discovered {
                    let cx = room.x as f32 + room.w as f32 * 0.5;
                    let cy = room.y as f32 + room.h as f32 * 0.5;
                    if Vec2::new(cx, cy).distance(*pos) < 12.0 {
                        room.discovered = true;
                    }
                }
            }
        }

        // Check Boss Sanctum entry -> pull stragglers & seal entrance!
        if let Some(boss_id) = self.map.boss_room_id {
            if !self.boss_sealed {
                let someone_in_boss = player_positions
                    .iter()
                    .any(|pos| self.map.room_at(pos.x, pos.y) == Some(boss_id));
                if someone_in_boss {
                    self.boss_sealed = true;
                    let pull = Vec2::new(self.map.boss_entry_pull.0, self.map.boss_entry_pull.1);
                    for p in &mut self.players {
                        if p.alive && self.map.room_at(p.pos.x, p.pos.y) != Some(boss_id) {
                            p.pos = pull;
                            p.vel = Vec2::ZERO;
                        }
                    }
                    for &(gx, gy) in &self.map.boss_gate_tiles.clone() {
                        self.map.set_tile(gx, gy, TileKind::PortcullisClosed);
                    }
                    self.spawn_floating_text(pull, "THE RELIQUARY LICH AWAKENS!", [210, 110, 255], 1.35);
                }
            }
        }

        // Check Combat Room clears
        let mut newly_cleared = 0u8;
        for room in &mut self.map.rooms {
            if room.kind == RoomKind::Combat && room.discovered && !room.cleared {
                let remaining = self
                    .enemies
                    .iter()
                    .any(|e| e.hp > 0.0 && e.room_id == room.id && e.kind != EnemyKind::FriendlySkull);
                if !remaining {
                    room.cleared = true;
                    newly_cleared += 1;
                }
            }
        }
        if newly_cleared > 0 {
            self.rooms_cleared = self.rooms_cleared.saturating_add(newly_cleared);
            if let GamePhase::ActiveRun { rooms_cleared, .. } = &mut self.phase {
                *rooms_cleared = self.rooms_cleared;
            }
        }

        // Trigger RelicDraft once all combat chambers on the floor are cleared!
        if !self.relic_draft_done
            && self.total_combat_rooms > 0
            && self.rooms_cleared >= self.total_combat_rooms
        {
            self.relic_draft_done = true;
            let choices = self.roll_relic_choices();
            self.phase = GamePhase::RelicDraft {
                floor: self.current_floor,
                choices,
                time_left: 20.0,
                picked_by: Vec::new(),
            };
        }
    }

    fn roll_relic_choices(&mut self) -> [RelicKind; 3] {
        // Prefer relics NOT already owned by all alive players; only fall back if all 8 are owned!
        let alive_players: Vec<&Player> = self.players.iter().filter(|p| p.alive).collect();
        let mut preferred = Vec::new();
        let mut fallback = Vec::new();
        for &r in &RelicKind::ALL {
            let owned_by_all = !alive_players.is_empty()
                && alive_players.iter().all(|p| p.relics.contains(&r));
            if owned_by_all {
                fallback.push(r);
            } else {
                preferred.push(r);
            }
        }
        let mut out = Vec::with_capacity(3);
        while out.len() < 3 {
            if !preferred.is_empty() {
                let idx = self.rng.gen_range(0..preferred.len());
                out.push(preferred.remove(idx));
            } else if !fallback.is_empty() {
                let idx = self.rng.gen_range(0..fallback.len());
                out.push(fallback.remove(idx));
            } else {
                out.push(RelicKind::ALL[0]);
            }
        }
        [out[0], out[1], out[2]]
    }

    // -------------------------------------------------------------------------
    // Damage, Puzzle Doors, Cracked Walls & Collision Helpers
    // -------------------------------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    fn damage_enemy(
        &mut self,
        eidx: usize,
        mut amount: f32,
        kind: DamageKind,
        source_pos: Vec2,
        attacker: Option<PlayerId>,
        ignores_armor: bool,
        breaks_boss_ward: bool,
        heavy: bool,
        is_dot: bool,
    ) {
        if eidx >= self.enemies.len() || self.enemies[eidx].hp <= 0.0 {
            return;
        }
        self.enemies[eidx].activated = true;
        if attacker.is_some() {
            self.enemies[eidx].last_attacker = attacker;
        }

        let ekind = self.enemies[eidx].kind;
        let epos = self.enemies[eidx].pos;

        // FrostWraith immunity & weakness
        if ekind == EnemyKind::FrostWraith {
            if kind == DamageKind::Ice {
                return;
            }
            if matches!(kind, DamageKind::Fire | DamageKind::Steam) {
                amount *= 2.0;
            }
        }

        // Wet + Shock synergy!
        let wet_shock = kind == DamageKind::Shock && self.enemies[eidx].status_wet > 0.0;
        if wet_shock {
            amount *= if ekind == EnemyKind::DreadKnight { 2.5 } else { 2.2 };
        }

        // DreadKnight frontal 120° armor (blocks 80% unless bypassed!)
        if ekind == EnemyKind::DreadKnight && !ignores_armor && !wet_shock {
            let to_src = (source_pos - epos).normalize_or_zero();
            let facing = self.enemies[eidx].facing.normalize_or_zero();
            if to_src.dot(facing) > 0.5 {
                amount *= 0.2;
            }
        }

        // Reliquary Lich ward
        if ekind == EnemyKind::ReliquaryLich && self.enemies[eidx].ward_active {
            if breaks_boss_ward {
                self.enemies[eidx].ward_active = false;
                self.enemies[eidx].ward_hp = 0.0;
                self.enemies[eidx].ward_vulnerable_timer = LICH_VULNERABLE_SECS;
                let phase = self.enemies[eidx].boss_phase;
                self.pending_events.push(SimEvent::BossWardBreak {
                    x: epos.x,
                    y: epos.y,
                    phase,
                });
                self.spawn_floating_text(epos, "WARD SHATTERED!", [255, 224, 72], 1.4);
                self.hitstop_secs = self.hitstop_secs.max(0.08);
                self.shake_intensity = self.shake_intensity.max(0.9);
            } else {
                amount *= 0.05;
            }
        }

        if amount <= 0.01 {
            return;
        }

        if ekind == EnemyKind::TrainingDummy {
            self.enemies[eidx].hp = (self.enemies[eidx].hp - amount).max(1.0);
            self.enemies[eidx].dummy_regen_timer = 2.0;
        } else {
            self.enemies[eidx].hp -= amount;
        }
        self.enemies[eidx].hit_flash = 1.0;

        // Tick-rate-independent HitImpact emission: instant hits always fire, DoTs rate-limited per enemy!
        let emit_hit = if is_dot && !heavy {
            if self.enemies[eidx].hit_sfx_cd <= 0.0 {
                self.enemies[eidx].hit_sfx_cd = DOT_HIT_SFX_COOLDOWN;
                true
            } else {
                false
            }
        } else {
            amount >= 1.5 || heavy
        };
        if emit_hit {
            self.pending_events.push(SimEvent::HitImpact {
                x: epos.x,
                y: epos.y,
                amount,
                friendly_fire: false,
                heavy: heavy || wet_shock,
            });
        }
    }

    fn damage_player(
        &mut self,
        target_id: PlayerId,
        mut amount: f32,
        kind: DamageKind,
        attacker: Option<PlayerId>,
        is_dot: bool,
    ) {
        let Some(pidx) = self.players.iter().position(|p| p.id == target_id) else {
            return;
        };
        if !self.players[pidx].alive || self.players[pidx].self_frozen > 0.0 {
            return;
        }
        if attacker.is_some() && !self.friendly_fire {
            return;
        }
        if self.players[pidx].has_relic(RelicKind::CursedOvercharge) {
            amount *= 1.2;
        }

        // Personal elemental ward absorption
        if self.players[pidx].ward_hp > 0.0 {
            let resists = self.players[pidx].ward_element == kind.to_element();
            let ward_cost = if resists { amount * 0.5 } else { amount };
            if self.players[pidx].ward_hp >= ward_cost {
                self.players[pidx].ward_hp -= ward_cost;
                amount = 0.0;
            } else {
                let absorbed = self.players[pidx].ward_hp * if resists { 2.0 } else { 1.0 };
                self.players[pidx].ward_hp = 0.0;
                self.players[pidx].ward_element = None;
                amount = (amount - absorbed).max(0.0);
            }
        }

        if amount <= 0.01 {
            return;
        }

        self.players[pidx].hp -= amount;
        self.players[pidx].hit_flash = 1.0;
        let pos = self.players[pidx].pos;
        let emit_hit = if is_dot {
            if self.players[pidx].hit_sfx_cd <= 0.0 {
                self.players[pidx].hit_sfx_cd = DOT_HIT_SFX_COOLDOWN;
                true
            } else {
                false
            }
        } else {
            amount >= 1.5
        };
        if emit_hit {
            self.pending_events.push(SimEvent::HitImpact {
                x: pos.x,
                y: pos.y,
                amount,
                friendly_fire: attacker.is_some(),
                heavy: amount >= 20.0,
            });
        }

        if self.players[pidx].hp <= 0.0 {
            let (killer_name, is_ff) = match attacker {
                Some(aid) => {
                    let name = self
                        .players
                        .iter()
                        .find(|p| p.id == aid)
                        .map(|p| p.name.clone())
                        .unwrap_or_else(|| "Wizard".to_string());
                    (name, true)
                }
                None => ("The Crypt".to_string(), false),
            };
            self.handle_player_down(target_id, killer_name, attacker, is_ff);
        }
    }

    fn handle_player_down(
        &mut self,
        victim_id: PlayerId,
        killer_name: String,
        killer_player: Option<PlayerId>,
        friendly_fire: bool,
    ) {
        let Some(pidx) = self.players.iter().position(|p| p.id == victim_id) else {
            return;
        };

        // Solo Second Wind phoenix revive!
        if self.players.len() == 1 && self.players[pidx].second_wind_ready {
            self.players[pidx].second_wind_ready = false;
            self.solo_second_wind_used = true;
            self.players[pidx].hp = self.players[pidx].max_hp * 0.65;
            self.players[pidx].status_burn = 0.0;
            self.players[pidx].status_frozen = 0.0;
            let pos = self.players[pidx].pos;
            self.apply_aoe_burst(pos, 3.8, 30.0, DamageKind::Fire, Some(victim_id), 9.0, false);
            self.pending_events.push(SimEvent::PlayerRevived {
                player_id: victim_id,
            });
            self.spawn_floating_text(pos, "SECOND WIND!", [255, 210, 80], 1.4);
            return;
        }

        self.players[pidx].alive = false;
        self.players[pidx].hp = 0.0;
        self.players[pidx].channeling = None;
        self.players[pidx].queue.clear();
        self.players[pidx].hub_revive_timer = 2.0;

        let epitaph = if friendly_fire {
            FF_EPITAPHS[self.rng.gen_range(0..FF_EPITAPHS.len())].to_string()
        } else {
            ENEMY_EPITAPHS[self.rng.gen_range(0..ENEMY_EPITAPHS.len())].to_string()
        };

        if friendly_fire {
            if let Some(kid) = killer_player {
                if kid != victim_id {
                    if let Some(acc) = self
                        .players
                        .iter()
                        .find(|p| p.id == kid)
                        .map(|p| p.account_id.clone())
                    {
                        self.record_stat_delta(acc, |d| d.friendly_fire_kills += 1);
                    }
                }
            }
        }

        self.pending_events.push(SimEvent::PlayerDown {
            player_id: victim_id,
            killer_name,
            friendly_fire,
            epitaph,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_aoe_burst(
        &mut self,
        center: Vec2,
        radius: f32,
        damage: f32,
        kind: DamageKind,
        owner: Option<PlayerId>,
        knockback: f32,
        breaks_boss_ward: bool,
    ) {
        let mut hits = Vec::new();
        for (eidx, e) in self.enemies.iter_mut().enumerate() {
            if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                continue;
            }
            let diff = e.pos - center;
            let dist = diff.length();
            if dist <= radius + e.radius {
                let dir = if dist > 0.05 { diff / dist } else { Vec2::new(1.0, 0.0) };
                e.vel += dir * knockback;
                if knockback > 0.5 {
                    e.knockback_timer = e.knockback_timer.max(0.65);
                    if owner.is_some() {
                        e.last_attacker = owner;
                    }
                }
                match kind {
                    DamageKind::Fire => e.status_burn = e.status_burn.max(3.0),
                    DamageKind::Ice if e.kind != EnemyKind::FrostWraith => {
                        e.status_frozen = e.status_frozen.max(2.0)
                    }
                    DamageKind::Steam => e.status_wet = e.status_wet.max(6.0),
                    _ => {}
                }
                hits.push(eidx);
            }
        }
        for eidx in hits {
            self.damage_enemy(
                eidx,
                damage,
                kind,
                center,
                owner,
                breaks_boss_ward,
                breaks_boss_ward,
                damage >= 45.0,
                false,
            );
        }

        // Affect props in AoE (OilCasks, BonePiles, GlassPrisms, IceWalls, ShieldDomes, Magma Mines)
        let mut casks = Vec::new();
        let mut bones = Vec::new();
        let mut mines = Vec::new();
        let mut prisms_thermal = Vec::new();
        let mut prisms_kinetic = Vec::new();
        let mut ice_walls = Vec::new();
        let mut domes = Vec::new();

        for (i, prop) in self.props.iter_mut().enumerate() {
            if !prop.active {
                continue;
            }
            let dist = prop.pos.distance(center);
            if dist <= radius + prop.radius {
                match (prop.kind, kind) {
                    (PropKind::OilCask, DamageKind::Fire) => casks.push(i),
                    (PropKind::BonePile, DamageKind::Fire) => bones.push(i),
                    (PropKind::ShieldMonolith, DamageKind::Fire | DamageKind::Shock)
                        if prop.heat > 0.5 =>
                    {
                        mines.push(i);
                    }
                    (PropKind::ShieldDome, DamageKind::Fire) => {
                        prop.heat += 0.65;
                        if prop.heat >= 1.0 {
                            domes.push(i);
                        }
                    }
                    (PropKind::GlassPrism, DamageKind::Fire) => {
                        prop.heat = (prop.heat + 0.9).min(2.0);
                    }
                    (PropKind::GlassPrism, DamageKind::Ice) if prop.heat >= 0.45 => {
                        prisms_thermal.push(i);
                    }
                    (PropKind::GlassPrism, _) if damage >= 50.0 => {
                        prisms_kinetic.push(i);
                    }
                    (PropKind::IceWall, DamageKind::Shock) => ice_walls.push(i),
                    _ => {}
                }
            }
        }
        for idx in casks {
            self.detonate_oil_cask(idx, owner);
        }
        for idx in bones {
            self.cremate_bone_pile(idx, owner);
        }
        for idx in mines {
            self.detonate_magma_mine(idx, owner);
        }
        for idx in domes {
            self.convert_dome_to_molten_bell(idx, owner);
        }
        for idx in prisms_thermal {
            self.shatter_prism(idx, true, owner);
        }
        for idx in prisms_kinetic {
            self.shatter_prism(idx, false, owner);
        }
        for idx in ice_walls {
            self.shatter_ice_wall(idx, owner);
        }

        // Friendly fire on players
        if self.friendly_fire {
            let targets: Vec<PlayerId> = self
                .players
                .iter()
                .filter(|p| {
                    p.alive
                        && p.pos.distance(center) <= radius
                        && (Some(p.id) != owner || damage >= 50.0)
                })
                .map(|p| p.id)
                .collect();
            for tid in targets {
                let scale = if Some(tid) == owner { 0.35 } else { 0.55 };
                self.damage_player(tid, damage * scale, kind, owner, false);
            }
        }
    }

    fn trigger_puzzle_tile(&mut self, kind: PuzzleTriggerKind, tile: (u16, u16)) {
        let mut opened_gates = Vec::new();
        for link in &mut self.map.puzzle_links {
            if !link.unlocked && link.trigger_kind == kind && link.trigger_tile == tile {
                link.unlocked = true;
                opened_gates.extend(link.gate_tiles.iter().copied());
            }
        }
        if !opened_gates.is_empty() {
            let mut sum = Vec2::ZERO;
            for &(gx, gy) in &opened_gates {
                self.map.set_tile(gx, gy, TileKind::PortcullisOpen);
                sum += Vec2::new(gx as f32 + 0.5, gy as f32 + 0.5);
            }
            let center = sum / opened_gates.len() as f32;
            self.pending_events.push(SimEvent::DoorOpened {
                x: center.x,
                y: center.y,
            });
            self.spawn_floating_text(center, "GATE UNLOCKED!", [120, 255, 160], 1.25);
            self.shake_intensity = self.shake_intensity.max(0.35);
        }
    }

    fn break_cracked_walls_in_radius(&mut self, center: Vec2, radius: f32) {
        let min_x = (center.x - radius).floor().max(1.0) as u16;
        let max_x = (center.x + radius).ceil().min((self.map.width - 2) as f32) as u16;
        let min_y = (center.y - radius).floor().max(1.0) as u16;
        let max_y = (center.y + radius).ceil().min((self.map.height - 2) as f32) as u16;
        for ty in min_y..=max_y {
            for tx in min_x..=max_x {
                if self.map.tile(tx as i32, ty as i32) == TileKind::CrackedWall
                    && Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5).distance(center) <= radius + 0.5
                {
                    self.break_cracked_wall_tile(tx, ty);
                }
            }
        }
    }

    fn break_cracked_wall_tile(&mut self, tx: u16, ty: u16) {
        if self.map.tile(tx as i32, ty as i32) != TileKind::CrackedWall {
            return;
        }
        self.map.set_tile(tx, ty, TileKind::Floor);
        let pos = Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5);
        if self.map.secret_wall_tiles.contains(&(tx, ty)) {
            // Clear the entire secret archway for easy passage
            for &(sx, sy) in &self.map.secret_wall_tiles.clone() {
                if self.map.tile(sx as i32, sy as i32) == TileKind::CrackedWall {
                    self.map.set_tile(sx, sy, TileKind::Floor);
                }
            }
            if let Some(srid) = self.map.secret_room_id {
                if let Some(r) = self.map.rooms.iter_mut().find(|r| r.id == srid) {
                    if !r.discovered {
                        r.discovered = true;
                        self.pending_events.push(SimEvent::SecretFound { x: pos.x, y: pos.y });
                        self.spawn_floating_text(pos, "SECRET FOUND!", [255, 224, 96], 1.35);
                    }
                }
            }
        }
    }

    fn is_prop_corner_wedged(&self, pos: Vec2, radius: f32) -> bool {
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
    fn move_entity_against_world_and_props(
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

    fn move_circle_against_world_single_step(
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

    fn move_circle_against_world(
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

    fn has_line_of_sight(&self, from: Vec2, to: Vec2) -> bool {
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

    fn collides_solid_prop(&self, pos: Vec2, radius: f32) -> bool {
        self.props.iter().any(|prop| {
            prop.active
                && is_solid_prop(prop.kind)
                && pos.distance_squared(prop.pos) < (radius + prop.radius).powi(2)
        })
    }

    fn collides_solid_tile(&self, pos: Vec2, radius: f32, avoid_pits: bool) -> bool {
        let min_x = (pos.x - radius).floor() as i32;
        let max_x = (pos.x + radius).floor() as i32;
        let min_y = (pos.y - radius).floor() as i32;
        let max_y = (pos.y + radius).floor() as i32;
        for ty in min_y..=max_y {
            for tx in min_x..=max_x {
                let tile = self.map.tile(tx, ty);
                if tile.is_solid() || (avoid_pits && tile == TileKind::Pit) {
                    return true;
                }
            }
        }
        false
    }

    // -------------------------------------------------------------------------
    // Snapshot & ASCII Debug Renderer
    // -------------------------------------------------------------------------
    /// Produce a snapshot AND drain `pending_events` (intended for the authoritative tick broadcast).
    pub fn snapshot(&mut self) -> WorldSnapshot {
        let events = std::mem::take(&mut self.pending_events);
        self.build_snapshot(events)
    }

    /// Produce a read-only snapshot without draining `pending_events` (safe for hot-join & inspection).
    pub fn snapshot_readonly(&self) -> WorldSnapshot {
        self.build_snapshot(Vec::new())
    }

    fn build_snapshot(&self, events: Vec<SimEvent>) -> WorldSnapshot {
        WorldSnapshot {
            tick: self.tick,
            time: self.time,
            friendly_fire: self.friendly_fire,
            phase: self.phase.clone(),
            map: TileMapSnapshot {
                width: self.map.width,
                height: self.map.height,
                tiles_rev: self.map.tiles_rev,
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
                })
                .collect(),
            enemies: self
                .enemies
                .iter()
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
                })
                .collect(),
            props: self
                .props
                .iter()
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
                    PropKind::MoltenBell => 'M',
                    PropKind::IceWall => 'I',
                    PropKind::Torch => 't',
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

    pub fn debug_clear_enemies(&mut self) {
        self.enemies.clear();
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
}

#[inline]
fn rotate_vec2(v: Vec2, radians: f32) -> Vec2 {
    let (s, c) = radians.sin_cos();
    Vec2::new(v.x * c - v.y * s, v.x * s + v.y * c)
}

#[inline]
fn is_solid_prop(kind: PropKind) -> bool {
    matches!(
        kind,
        PropKind::StoneBoulder
            | PropKind::OilCask
            | PropKind::GlassPrism
            | PropKind::ShieldMonolith
            | PropKind::IceWall
            | PropKind::Torch
            | PropKind::CursedAltarProp
    )
}

/// Framerate-independent exponential lerp factor equivalent to continuous rate `rate`.
#[inline]
fn exp_lerp_factor(rate: f32, dt: f32) -> f32 {
    (1.0 - (-rate * dt).exp()).clamp(0.0, 1.0)
}

/// Minimum squared distance from point `p` to closed line segment `a..=b`.
#[inline]
fn dist_sq_point_to_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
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
fn segment_circle_hit_t(a: Vec2, b: Vec2, center: Vec2, radius: f32) -> Option<f32> {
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

fn projectile_damage_kind(kind: ProjectileKind) -> DamageKind {
    match kind {
        ProjectileKind::Fireball | ProjectileKind::MeteorShadow => DamageKind::Fire,
        ProjectileKind::Icicle => DamageKind::Ice,
        ProjectileKind::SteamOrb => DamageKind::Steam,
        ProjectileKind::StormShard => DamageKind::Shock,
        ProjectileKind::OilPot | ProjectileKind::GlassShard => DamageKind::Physical,
        ProjectileKind::LichOrb => DamageKind::Arcane,
    }
}

fn segment_intersection(p1: Vec2, p2: Vec2, p3: Vec2, p4: Vec2) -> Option<Vec2> {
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
