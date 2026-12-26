mod ai;
mod beams;
mod boss;
mod casting;
mod combat;
mod entities;
mod overlays;
mod physics;
mod projectiles;
mod props;
mod snapshot;
mod tables;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use wizzed_proto::{
    BeamSegment, ChannelKind, Element, EnemyKind, EntityId, FloatingText, GamePhase, InputAction,
    PlayerId, PlayerInput, ProjectileKind, PropKind, RelicKind, RobeColor, SimEvent, WizardHat,
};
use glam::Vec2;
use rand_chacha::ChaCha8Rng;

use crate::dungeon::DungeonMap;

use wizzed_proto::movement::PLAYER_RADIUS;
use tables::{
    CHANNEL_MAX_SECS, DOT_HIT_SFX_COOLDOWN, DREAD_KNIGHT_TURN_RATE, FLOW_CARDINAL_COST,
    FLOW_DIAG_COST, FLOW_HAZARD_PENALTY, FLOW_RECOMPUTE_SECS, FLOW_UNREACHABLE,
    LICH_VULNERABLE_SECS, MAX_ACTIONS_PER_TICK, MAX_LICH_BONE_PILES, PLAYER_MAX_HP,
    PRISM_RESPAWN_SECS, STEAM_DETONATOR_COOLDOWN,
};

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
    heal_cd: f32,
    invuln_timer: f32,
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
    melee_windup: f32,
    armor_broken_timer: f32,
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
    fuse_timer: Option<f32>,
    pulse_timer: f32,
    stuck_timer: f32,
    last_shover: Option<PlayerId>,
    crush_hit_cds: Vec<(EntityId, f32)>,
    vine_bound: bool,
    anchor_pos: Option<Vec2>,
}

/// True when a prop is an actively burning open fire source (Brazier or a lit Campfire).
/// LanternPost, ConduitGrate, and doused Campfires return `false`.
#[inline]
pub(super) fn prop_is_lit_fire(kind: PropKind, active: bool, heat: f32) -> bool {
    active && (kind == PropKind::Brazier || (kind == PropKind::Campfire && heat > 0.1))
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
    brazier_boosted: bool,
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

#[derive(Debug, Clone)]
pub(super) struct PendingEnemySpawn {
    pub(super) kind: EnemyKind,
    pub(super) pos: Vec2,
    pub(super) room_id: u8,
}

#[derive(Debug, Clone)]
pub(super) struct ActiveSpawnTelegraph {
    pub(super) kind: EnemyKind,
    pub(super) pos: Vec2,
    pub(super) room_id: u8,
    pub(super) elapsed: f32,
    pub(super) duration: f32,
    pub(super) is_boss: bool,
}

#[derive(Debug, Clone)]
pub(super) struct StashedPlayer {
    pub(super) pos: Vec2,
    pub(super) aim: Vec2,
    pub(super) hp: f32,
    pub(super) max_hp: f32,
    pub(super) alive: bool,
    pub(super) second_wind_ready: bool,
    pub(super) relics: Vec<RelicKind>,
    pub(super) ward_element: Option<Element>,
    pub(super) ward_hp: f32,
    pub(super) heal_cd: f32,
}

pub struct World {
    tick: u64,
    time: f32,
    rng: ChaCha8Rng,
    next_player_id: PlayerId,
    next_entity_id: EntityId,
    next_text_id: u32,

    friendly_fire: bool,
    paused: bool,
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
    stashed_players: std::collections::HashMap<String, StashedPlayer>,
    enemies: Vec<Enemy>,
    pending_room_spawns: Vec<PendingEnemySpawn>,
    active_telegraphs: Vec<ActiveSpawnTelegraph>,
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
    // -------------------------------------------------------------------------
    // Main simulation tick — explicit deterministic system schedule:
    //   1. step_players          (input queues, spell casts, movement, bowling)
    //   2. step_channels_and_beams (flamethrower, prism refraction, beam crosses)
    //   3. step_projectiles      (swept collisions, meteor slams, shrapnel)
    //   4. step_singularities    (gravity pull & implosion)
    //   5. step_props            (ice friction, boulder plates, bells, prisms, mines/turrets)
    //   6. step_overlays         (oil/fire spread, sparse TTL decay, hazard DoTs)
    //   7. update_flow_fields + step_enemies (dual BFS flow-fields, AI, Lich, separation)
    //   8. cleanup_dead_enemies + step_rooms_and_phase (drops, boss seal, relic draft, victory)
    // -------------------------------------------------------------------------
    pub fn step(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.1);
        self.tick += 1;

        // While paused during an active run / relic draft, freeze all simulation timers,
        // enemies, projectiles, overlays, and player movement cleanly while still broadcasting
        // live snapshots (`self.tick` advances so clients stay synced).
        if self.paused {
            if !matches!(self.phase, GamePhase::ActiveRun { .. } | GamePhase::RelicDraft { .. }) {
                self.paused = false;
            } else {
                self.clear_player_edge_triggers();
                return;
            }
        }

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

        // 7. Tick encounter spawn telegraphs, refresh dual BFS flow-fields & step enemy AI + separation
        self.step_spawn_telegraphs(dt);
        self.update_flow_fields(dt);
        self.step_enemies(dt);
        self.resolve_player_enemy_separation();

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
}
