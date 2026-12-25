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
    let s = gaem_proto::config::game_data().enemy_stats(kind);
    EnemyBaseStats {
        base_hp: s.base_hp,
        floor_hp_add: s.floor_hp_add,
        floor_hp_mult_step: s.floor_hp_mult_step,
        party_hp_step: s.party_hp_step,
        radius: s.radius,
        ward_active: s.ward_active,
        boss_phase: s.boss_phase,
        move_speed: s.move_speed,
        melee_damage: s.melee_damage,
        attack_cd: s.attack_cd,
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
    let s = gaem_proto::config::game_data().prop_stats(kind);
    PropBaseStats {
        radius: s.radius,
        hp: s.hp,
        ttl: s.ttl,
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
