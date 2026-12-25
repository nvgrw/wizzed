//! Centralized simulation tuning tables for enemies, props, spells, and elemental hazards.
//!
//! Consolidating numerical parameters here makes balance adjustments inspectable in one place
//! without hunting across individual system modules.

use gaem_proto::{EnemyKind, PropKind};

pub(super) const PLAYER_MAX_HP: f32 = 100.0;
pub(super) const PLAYER_HEAL_COOLDOWN: f32 = 4.5;
pub(super) const PLAYER_HEAL_SELF_HP: f32 = 38.0;
pub(super) const PLAYER_HEAL_ALLY_HP: f32 = 25.0;
pub(super) const PLAYER_HEAL_ALLY_RADIUS: f32 = 2.6;
pub(super) const PLAYER_INVULN_SECS: f32 = 0.55;
pub(super) const ENEMY_MELEE_WINDUP_SECS: f32 = 0.38;
pub(super) const CHANNEL_MAX_SECS: f32 = 2.8;
pub(super) const PRISM_RESPAWN_SECS: f32 = 2.5;
pub(super) const LICH_VULNERABLE_SECS: f32 = 8.0;
pub(super) const MAX_ACTIONS_PER_TICK: usize = 8;
pub(super) const MAX_LICH_BONE_PILES: usize = 10;
pub(super) const DOT_HIT_SFX_COOLDOWN: f32 = 0.18;
pub(super) const STEAM_DETONATOR_COOLDOWN: f32 = 0.25;

pub(super) const FLOW_UNREACHABLE: u16 = u16::MAX;
pub(super) const FLOW_CARDINAL_COST: u16 = 10;
pub(super) const FLOW_DIAG_COST: u16 = 14;
pub(super) const FLOW_HAZARD_PENALTY: u16 = 40;
pub(super) const FLOW_RECOMPUTE_SECS: f32 = 0.20;
pub(super) const DREAD_KNIGHT_TURN_RATE: f32 = 2.4;

/// Static base stats for each [`EnemyKind`].
#[derive(Debug, Clone, Copy)]
pub(super) struct EnemyBaseStats {
    pub base_hp: f32,
    pub floor_hp_add: f32,
    pub floor_hp_mult_step: f32,
    pub party_hp_step: f32,
    pub radius: f32,
    pub ward_active: bool,
    pub boss_phase: u8,
    pub move_speed: f32,
    pub melee_damage: f32,
    pub attack_cd: f32,
}

pub(super) fn enemy_stats(kind: EnemyKind) -> EnemyBaseStats {
    match kind {
        EnemyKind::Skeleton => EnemyBaseStats {
            base_hp: 45.0,
            floor_hp_add: 0.0,
            floor_hp_mult_step: 0.25,
            party_hp_step: 0.45,
            radius: 0.42,
            ward_active: false,
            boss_phase: 0,
            move_speed: 3.10,
            melee_damage: 12.0,
            attack_cd: 1.05,
        },
        EnemyKind::Necromancer => EnemyBaseStats {
            base_hp: 60.0,
            floor_hp_add: 0.0,
            floor_hp_mult_step: 0.25,
            party_hp_step: 0.45,
            radius: 0.45,
            ward_active: false,
            boss_phase: 0,
            move_speed: 2.10,
            melee_damage: 0.0,
            attack_cd: 2.0,
        },
        EnemyKind::OilGoblin => EnemyBaseStats {
            base_hp: 42.0,
            floor_hp_add: 0.0,
            floor_hp_mult_step: 0.25,
            party_hp_step: 0.45,
            radius: 0.40,
            ward_active: false,
            boss_phase: 0,
            move_speed: 3.20,
            melee_damage: 8.0,
            attack_cd: 2.6,
        },
        EnemyKind::DreadKnight => EnemyBaseStats {
            base_hp: 115.0,
            floor_hp_add: 0.0,
            floor_hp_mult_step: 0.25,
            party_hp_step: 0.45,
            radius: 0.58,
            ward_active: false,
            boss_phase: 0,
            move_speed: 2.20,
            melee_damage: 20.0,
            attack_cd: 1.45,
        },
        EnemyKind::FrostWraith => EnemyBaseStats {
            base_hp: 55.0,
            floor_hp_add: 0.0,
            floor_hp_mult_step: 0.25,
            party_hp_step: 0.45,
            radius: 0.44,
            ward_active: false,
            boss_phase: 0,
            move_speed: 3.00,
            melee_damage: 11.0,
            attack_cd: 1.15,
        },
        EnemyKind::ReliquaryLich => EnemyBaseStats {
            base_hp: 450.0,
            floor_hp_add: 120.0,
            floor_hp_mult_step: 0.0,
            party_hp_step: 0.55,
            radius: 0.82,
            ward_active: true,
            boss_phase: 1,
            move_speed: 2.00,
            melee_damage: 15.0,
            attack_cd: 2.2,
        },
        EnemyKind::TrainingDummy => EnemyBaseStats {
            base_hp: 500.0,
            floor_hp_add: 0.0,
            floor_hp_mult_step: 0.0,
            party_hp_step: 0.0,
            radius: 0.48,
            ward_active: false,
            boss_phase: 0,
            move_speed: 0.0,
            melee_damage: 0.0,
            attack_cd: 0.0,
        },
        EnemyKind::FriendlySkull => EnemyBaseStats {
            base_hp: 30.0,
            floor_hp_add: 0.0,
            floor_hp_mult_step: 0.0,
            party_hp_step: 0.0,
            radius: 0.34,
            ward_active: false,
            boss_phase: 0,
            move_speed: 4.80,
            melee_damage: 35.0,
            attack_cd: 0.0,
        },
    }
}

/// Static base collision, health, and TTL stats for each [`PropKind`].
#[derive(Debug, Clone, Copy)]
pub(super) struct PropBaseStats {
    pub radius: f32,
    pub hp: f32,
    pub ttl: Option<f32>,
}

pub(super) fn prop_stats(kind: PropKind) -> PropBaseStats {
    match kind {
        PropKind::StoneBoulder => PropBaseStats { radius: 0.52, hp: 9999.0, ttl: None },
        PropKind::OilCask => PropBaseStats { radius: 0.46, hp: 25.0, ttl: None },
        PropKind::GlassPrism => PropBaseStats { radius: 0.52, hp: 35.0, ttl: None },
        PropKind::BonePile => PropBaseStats { radius: 0.42, hp: 20.0, ttl: None },
        PropKind::ShieldMonolith => PropBaseStats { radius: 0.62, hp: 70.0, ttl: Some(14.0) },
        PropKind::MagmaMine => PropBaseStats { radius: 0.38, hp: 45.0, ttl: Some(16.0) },
        PropKind::TeslaTurret => PropBaseStats { radius: 0.44, hp: 65.0, ttl: Some(6.5) },
        PropKind::ShieldDome => PropBaseStats { radius: 1.35, hp: 90.0, ttl: Some(12.0) },
        PropKind::MoltenBell => PropBaseStats { radius: 1.40, hp: 120.0, ttl: Some(2.2) },
        PropKind::IceWall => PropBaseStats { radius: 0.72, hp: 45.0, ttl: Some(12.0) },
        PropKind::Brazier => PropBaseStats { radius: 0.30, hp: 9999.0, ttl: None },
        PropKind::Campfire => PropBaseStats { radius: 0.38, hp: 9999.0, ttl: None },
        PropKind::LanternPost => PropBaseStats { radius: 0.28, hp: 9999.0, ttl: None },
        PropKind::ConduitGrate => PropBaseStats { radius: 0.42, hp: 9999.0, ttl: None },
        PropKind::RelicPickup => PropBaseStats { radius: 0.48, hp: 9999.0, ttl: None },
        PropKind::CursedAltarProp => PropBaseStats { radius: 0.65, hp: 9999.0, ttl: None },
    }
}

/// Spell & hazard tuning constants.
pub(super) const FIREBALL_TIERS: [(f32, f32, f32); 3] = [
    // (speed, radius, base_damage) for F, FF, FFF
    (11.5, 0.34, 38.0),
    (9.8, 0.44, 48.0),
    (12.2, 0.54, 68.0),
];
pub(super) const MOLTEN_BELL_BLAST_DAMAGE: f32 = 78.0;
pub(super) const MOLTEN_BELL_PULSE_DAMAGE: f32 = 12.0;
pub(super) const OIL_CASK_BLAST_RADIUS: f32 = 3.5;
pub(super) const OIL_CASK_BLAST_DAMAGE: f32 = 72.0;
pub(super) const OIL_CASK_FUSE_SECS: f32 = 0.12;
pub(super) const OIL_CASK_OIL_ZONE_RADIUS: f32 = 2.6;
pub(super) const BRAZIER_BOOST_RANGE: f32 = 1.2;
pub(super) const BRAZIER_WARMTH_RANGE: f32 = 1.8;
pub(super) const MAGMA_MINE_TRIGGER_RANGE: f32 = 1.2;
pub(super) const MAGMA_MINE_BLAST_RADIUS: f32 = 2.8;
pub(super) const MAGMA_MINE_BLAST_DAMAGE: f32 = 54.0;
pub(super) const TESLA_TURRET_RANGE: f32 = 5.5;
pub(super) const TESLA_TURRET_PULSE_SECS: f32 = 0.55;
pub(super) const TESLA_TURRET_BASE_DAMAGE: f32 = 20.0;
pub(super) const SINGULARITY_IMPLOSION_DAMAGE: f32 = 68.0;
pub(super) const METEOR_BLAST_RADIUS: f32 = 3.8;
pub(super) const OVERLAY_FIRE_ENEMY_DPS: f32 = 14.0;
pub(super) const OVERLAY_SHOCK_ENEMY_DPS: f32 = 32.0;
pub(super) const OVERLAY_GLASS_ENEMY_DPS: f32 = 16.0;
pub(super) const OVERLAY_FIRE_PLAYER_DPS: f32 = 10.0;
pub(super) const OVERLAY_SHOCK_PLAYER_DPS: f32 = 20.0;
