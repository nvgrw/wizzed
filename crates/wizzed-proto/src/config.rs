//! Data-driven TOML configuration loader for WIZZED rooms, biomes, balance, and encounters.
//!
//! Defaults are embedded at compile time via `include_str!` into a process-wide [`OnceLock`],
//! so `wizzed-web` WASM and headless tests require zero filesystem or HTTP fetches.
//! Native servers (`wizzed-server`) can call [`init_from_dir`] before world creation to override
//! any file from disk (`--data-dir` / `WIZZED_DATA_DIR`) for fast tuning without recompiling!

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

use serde::Deserialize;

use crate::{BiomeKind, EnemyKind, PropKind, RelicKind};

const DEFAULT_HUB_TOML: &str = include_str!("../../../data/rooms/hub.toml");
const DEFAULT_COMBAT_TOML: &str = include_str!("../../../data/rooms/combat.toml");
const DEFAULT_PUZZLES_TOML: &str = include_str!("../../../data/rooms/puzzles.toml");
const DEFAULT_BOSS_TOML: &str = include_str!("../../../data/rooms/boss.toml");
const DEFAULT_BRANCHES_TOML: &str = include_str!("../../../data/rooms/branches.toml");
const DEFAULT_BIOMES_TOML: &str = include_str!("../../../data/biomes.toml");
const DEFAULT_BALANCE_TOML: &str = include_str!("../../../data/balance.toml");
const DEFAULT_ENCOUNTERS_TOML: &str = include_str!("../../../data/encounters.toml");

static GAME_DATA: OnceLock<GameData> = OnceLock::new();

#[derive(Debug, Clone)]
pub struct GameData {
    pub hub: HubBlueprint,
    pub combat_templates: Vec<CombatBlueprint>,
    pub puzzles: Vec<PuzzleBlueprint>,
    pub boss: BossBlueprint,
    pub branches: BranchesFile,
    pub biomes: [BiomeConfig; 6],
    pub balance: BalanceConfig,
    pub encounters: EncountersConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HubBlueprint {
    pub id: String,
    pub label: String,
    pub biome: BiomeKind,
    pub biome_seed: u32,
    pub width: u16,
    pub height: u16,
    pub room_rect: [u16; 4],
    pub grid: String,
    pub spawn_points: Vec<[f32; 2]>,
    #[serde(default)]
    pub props: Vec<HubPropSpec>,
    #[serde(default)]
    pub enemies: Vec<EnemyPosSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HubPropSpec {
    pub kind: PropKind,
    pub x: f32,
    pub y: f32,
    #[serde(default)]
    pub pedestal_tile: Option<[u16; 2]>,
    #[serde(default)]
    pub vine_bound: bool,
    #[serde(default)]
    pub anchor_pos: Option<[f32; 2]>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EnemyPosSpec {
    pub kind: EnemyKind,
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CombatTemplatesFile {
    pub templates: Vec<CombatBlueprint>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CombatBlueprint {
    pub id: String,
    #[serde(default = "default_true")]
    pub flip_x: bool,
    #[serde(default = "default_true")]
    pub flip_y: bool,
    #[serde(default)]
    pub grid: Option<String>,
    #[serde(default)]
    pub outdoor_grid: Option<String>,
    #[serde(default)]
    pub indoor_grid: Option<String>,
}

impl CombatBlueprint {
    pub fn grid_for(&self, is_outdoor: bool) -> &str {
        if is_outdoor {
            self.outdoor_grid
                .as_deref()
                .or(self.grid.as_deref())
                .unwrap_or("")
        } else {
            self.indoor_grid
                .as_deref()
                .or(self.grid.as_deref())
                .unwrap_or("")
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct PuzzlesFile {
    pub puzzles: Vec<PuzzleBlueprint>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PuzzleBlueprint {
    pub id: String,
    pub label: String,
    pub trigger_kind: String,
    pub trigger_tile: [u16; 2],
    #[serde(default)]
    pub secondary_tile: Option<[u16; 2]>,
    #[serde(default = "default_true")]
    pub flip_x: bool,
    #[serde(default = "default_true")]
    pub flip_y: bool,
    pub grid: String,
    #[serde(default)]
    pub props: Vec<TilePropSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TilePropSpec {
    pub kind: PropKind,
    pub tile: [u16; 2],
    #[serde(default)]
    pub pedestal: bool,
    #[serde(default)]
    pub vine_bound: bool,
    #[serde(default)]
    pub anchor_tile: Option<[u16; 2]>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BossBlueprint {
    pub id: String,
    pub label: String,
    pub grid: String,
    #[serde(default)]
    pub props: Vec<TilePropSpec>,
    #[serde(default)]
    pub enemies: Vec<EnemyPosSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BranchesFile {
    pub secret: BranchBlueprint,
    pub relic_side: BranchBlueprint,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BranchBlueprint {
    pub label: String,
    pub grid: String,
    pub relic_tile: [u16; 2],
    pub altar_tile: [u16; 2],
    #[serde(default)]
    pub light_tiles: Vec<[u16; 2]>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BiomesFile {
    pub biomes: Vec<BiomeConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BiomeConfig {
    pub id: BiomeKind,
    pub display_name: String,
    pub is_outdoor: bool,
    pub ambient_light_prop: String,
    pub preferred_hazards: Vec<String>,
    pub lighting: BiomeLightingConfig,
    pub mesh: BiomeMeshConfig,
}

impl BiomeConfig {
    pub fn ambient_prop_kind(&self) -> Option<PropKind> {
        match self.ambient_light_prop.as_str() {
            "Brazier" => Some(PropKind::Brazier),
            "Campfire" => Some(PropKind::Campfire),
            "LanternPost" => Some(PropKind::LanternPost),
            "ConduitGrate" => Some(PropKind::ConduitGrate),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct BiomeLightingConfig {
    pub sun_dir: [f32; 3],
    pub sun_strength: f32,
    pub sun_srgb: [f32; 3],
    pub mist_srgb: [f32; 3],
    pub ambient_base_srgb: [f32; 3],
    pub ambient_blend: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BiomeMeshConfig {
    pub floor_primary: String,
    pub floor_accent: String,
    pub wall_top: String,
    pub wall_side: String,
    pub floor_tint: [f32; 3],
    pub floor_edge_tint: [f32; 3],
    pub wall_tint: [f32; 3],
    pub water_bed: [f32; 3],
    pub curb_tint: [f32; 3],
    pub perimeter_wall_h: f32,
    pub interior_wall_h: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BalanceConfig {
    pub player: PlayerBalanceConfig,
    pub combat: CombatBalanceConfig,
    pub chants: ChantsConfig,
    pub enemies: HashMap<String, EnemyStatsConfig>,
    pub props: HashMap<String, PropStatsConfig>,
    pub relics: Vec<RelicConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PlayerBalanceConfig {
    pub max_hp: f32,
    pub heal_cooldown: f32,
    pub heal_self_hp: f32,
    pub heal_ally_hp: f32,
    pub heal_ally_radius: f32,
    pub invuln_secs: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CombatBalanceConfig {
    pub enemy_melee_windup_secs: f32,
    pub channel_max_secs: f32,
    pub prism_respawn_secs: f32,
    pub lich_vulnerable_secs: f32,
    pub molten_bell_blast_damage: f32,
    pub molten_bell_pulse_damage: f32,
    pub oil_cask_blast_radius: f32,
    pub oil_cask_blast_damage: f32,
    pub oil_cask_fuse_secs: f32,
    pub oil_cask_oil_zone_radius: f32,
    pub brazier_boost_range: f32,
    pub brazier_warmth_range: f32,
    pub magma_mine_trigger_range: f32,
    pub magma_mine_blast_radius: f32,
    pub magma_mine_blast_damage: f32,
    pub tesla_turret_range: f32,
    pub tesla_turret_pulse_secs: f32,
    pub tesla_turret_base_damage: f32,
    pub singularity_implosion_damage: f32,
    pub meteor_blast_radius: f32,
    pub overlay_fire_enemy_dps: f32,
    pub overlay_shock_enemy_dps: f32,
    pub overlay_glass_enemy_dps: f32,
    pub overlay_fire_player_dps: f32,
    pub overlay_shock_player_dps: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChantsConfig {
    pub fire_stems: Vec<String>,
    pub ice_stems: Vec<String>,
    pub shock_stems: Vec<String>,
    pub shield_stems: Vec<String>,
    pub forward_suffixes: Vec<String>,
    pub self_suffixes: Vec<String>,
    pub aoe_suffixes: Vec<String>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct EnemyStatsConfig {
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

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct PropStatsConfig {
    pub radius: f32,
    pub hp: f32,
    #[serde(default)]
    pub ttl: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RelicConfig {
    pub id: RelicKind,
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EncountersConfig {
    pub combat_1_base_budget: i32,
    pub combat_2_base_budget: i32,
    pub budget_per_floor: i32,
    pub max_mobs_per_room: usize,
    pub enemy_costs: HashMap<String, i32>,
    pub hazard_affinities: HashMap<String, Vec<EnemyKind>>,
}

#[inline]
fn default_true() -> bool {
    true
}

/// Valid ASCII legend characters for `data/rooms/*.toml` grids.
pub fn is_valid_room_char(ch: char) -> bool {
    matches!(
        ch,
        '.' | '#' | '%' | '~' | 'O' | '_' | '@' | '^' | '$' | '&' | '*' | 'R' | 'Y' | 'C' | 'v' | 'i' | 'w'
    )
}

/// Parse non-empty trimmed lines of an ASCII room grid and validate dimensions & legend chars.
pub fn parse_ascii_grid(name: &str, grid: &str, expected_w: usize, expected_h: usize) -> Result<Vec<Vec<char>>, String> {
    let rows: Vec<Vec<char>> = grid
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| l.chars().collect())
        .collect();
    if rows.len() != expected_h {
        return Err(format!(
            "Blueprint '{name}' expected {expected_h} rows, got {}",
            rows.len()
        ));
    }
    for (y, row) in rows.iter().enumerate() {
        if row.len() != expected_w {
            return Err(format!(
                "Blueprint '{name}' row {y} expected width {expected_w}, got {}",
                row.len()
            ));
        }
        for (x, &ch) in row.iter().enumerate() {
            if !is_valid_room_char(ch) {
                return Err(format!(
                    "Blueprint '{name}' has invalid legend char '{ch}' at ({x}, {y})"
                ));
            }
        }
    }
    Ok(rows)
}

/// Verify that all 4 centered doorway sockets (`W(0,4..8)`, `E(17,4..8)`, `N(7..11,0)`, `S(7..11,11)`)
/// remain open walkable floor in an `18×12` room blueprint!
pub fn validate_18x12_doorways(name: &str, rows: &[Vec<char>]) -> Result<(), String> {
    for ly in 4..8 {
        if rows[ly][0] != '.' {
            return Err(format!("Blueprint '{name}' blocks West doorway at (0, {ly}) with '{}'", rows[ly][0]));
        }
        if rows[ly][17] != '.' {
            return Err(format!("Blueprint '{name}' blocks East doorway at (17, {ly}) with '{}'", rows[ly][17]));
        }
    }
    for lx in 7..11 {
        if rows[0][lx] != '.' {
            return Err(format!("Blueprint '{name}' blocks North doorway at ({lx}, 0) with '{}'", rows[0][lx]));
        }
        if rows[11][lx] != '.' {
            return Err(format!("Blueprint '{name}' blocks South doorway at ({lx}, 11) with '{}'", rows[11][lx]));
        }
    }
    Ok(())
}

impl GameData {
    #[allow(clippy::too_many_arguments)]
    pub fn parse_from_strs(
        hub_src: &str,
        combat_src: &str,
        puzzles_src: &str,
        boss_src: &str,
        branches_src: &str,
        biomes_src: &str,
        balance_src: &str,
        encounters_src: &str,
    ) -> Result<Self, String> {
        let hub: HubBlueprint =
            toml::from_str(hub_src).map_err(|e| format!("rooms/hub.toml: {e}"))?;
        let combat_file: CombatTemplatesFile =
            toml::from_str(combat_src).map_err(|e| format!("rooms/combat.toml: {e}"))?;
        let puzzles_file: PuzzlesFile =
            toml::from_str(puzzles_src).map_err(|e| format!("rooms/puzzles.toml: {e}"))?;
        let boss: BossBlueprint =
            toml::from_str(boss_src).map_err(|e| format!("rooms/boss.toml: {e}"))?;
        let branches: BranchesFile =
            toml::from_str(branches_src).map_err(|e| format!("rooms/branches.toml: {e}"))?;
        let biomes_file: BiomesFile =
            toml::from_str(biomes_src).map_err(|e| format!("biomes.toml: {e}"))?;
        let balance: BalanceConfig =
            toml::from_str(balance_src).map_err(|e| format!("balance.toml: {e}"))?;
        let encounters: EncountersConfig =
            toml::from_str(encounters_src).map_err(|e| format!("encounters.toml: {e}"))?;

        let mut biome_slots: [Option<BiomeConfig>; 6] = [None, None, None, None, None, None];
        for b in biomes_file.biomes {
            let idx = b.id.index() as usize;
            biome_slots[idx] = Some(b);
        }
        let biomes: [BiomeConfig; 6] = std::array::from_fn(|i| {
            biome_slots[i]
                .take()
                .unwrap_or_else(|| panic!("biomes.toml missing biome index {i}"))
        });

        let data = Self {
            hub,
            combat_templates: combat_file.templates,
            puzzles: puzzles_file.puzzles,
            boss,
            branches,
            biomes,
            balance,
            encounters,
        };
        data.validate()?;
        Ok(data)
    }

    pub fn load_embedded() -> Self {
        Self::parse_from_strs(
            DEFAULT_HUB_TOML,
            DEFAULT_COMBAT_TOML,
            DEFAULT_PUZZLES_TOML,
            DEFAULT_BOSS_TOML,
            DEFAULT_BRANCHES_TOML,
            DEFAULT_BIOMES_TOML,
            DEFAULT_BALANCE_TOML,
            DEFAULT_ENCOUNTERS_TOML,
        )
        .expect("Embedded data/*.toml must be valid")
    }

    pub fn load_from_dir(dir: &Path) -> Result<Self, String> {
        let read_opt = |rel: &str, fallback: &str| -> Result<String, String> {
            let p = dir.join(rel);
            if p.exists() {
                std::fs::read_to_string(&p)
                    .map_err(|e| format!("Failed reading {}: {e}", p.display()))
            } else {
                Ok(fallback.to_string())
            }
        };
        Self::parse_from_strs(
            &read_opt("rooms/hub.toml", DEFAULT_HUB_TOML)?,
            &read_opt("rooms/combat.toml", DEFAULT_COMBAT_TOML)?,
            &read_opt("rooms/puzzles.toml", DEFAULT_PUZZLES_TOML)?,
            &read_opt("rooms/boss.toml", DEFAULT_BOSS_TOML)?,
            &read_opt("rooms/branches.toml", DEFAULT_BRANCHES_TOML)?,
            &read_opt("biomes.toml", DEFAULT_BIOMES_TOML)?,
            &read_opt("balance.toml", DEFAULT_BALANCE_TOML)?,
            &read_opt("encounters.toml", DEFAULT_ENCOUNTERS_TOML)?,
        )
    }

    pub fn validate(&self) -> Result<(), String> {
        parse_ascii_grid(
            &self.hub.id,
            &self.hub.grid,
            self.hub.width as usize,
            self.hub.height as usize,
        )?;
        if self.hub.spawn_points.is_empty() {
            return Err("rooms/hub.toml missing spawn_points".into());
        }
        if self.combat_templates.len() < 2 {
            return Err("rooms/combat.toml needs at least 2 combat templates".into());
        }
        for c in &self.combat_templates {
            let mut checked = false;
            if let Some(g) = &c.grid {
                let rows = parse_ascii_grid(&c.id, g, 18, 12)?;
                validate_18x12_doorways(&c.id, &rows)?;
                checked = true;
            }
            if let Some(g) = &c.outdoor_grid {
                let rows = parse_ascii_grid(&format!("{}(outdoor)", c.id), g, 18, 12)?;
                validate_18x12_doorways(&format!("{}(outdoor)", c.id), &rows)?;
                checked = true;
            }
            if let Some(g) = &c.indoor_grid {
                let rows = parse_ascii_grid(&format!("{}(indoor)", c.id), g, 18, 12)?;
                validate_18x12_doorways(&format!("{}(indoor)", c.id), &rows)?;
                checked = true;
            }
            if !checked {
                return Err(format!("Combat template '{}' has no grid", c.id));
            }
        }
        if self.puzzles.len() < 2 {
            return Err("rooms/puzzles.toml needs at least 2 puzzles".into());
        }
        for p in &self.puzzles {
            let rows = parse_ascii_grid(&p.id, &p.grid, 18, 12)?;
            validate_18x12_doorways(&p.id, &rows)?;
            if p.trigger_tile[0] >= 18 || p.trigger_tile[1] >= 12 {
                return Err(format!("Puzzle '{}' trigger_tile out of bounds", p.id));
            }
            if let Some(st) = p.secondary_tile {
                if st[0] >= 18 || st[1] >= 12 {
                    return Err(format!("Puzzle '{}' secondary_tile out of bounds", p.id));
                }
            }
        }
        let boss_rows = parse_ascii_grid(&self.boss.id, &self.boss.grid, 18, 12)?;
        validate_18x12_doorways(&self.boss.id, &boss_rows)?;
        let sec_rows = parse_ascii_grid("secret", &self.branches.secret.grid, 18, 12)?;
        validate_18x12_doorways("secret", &sec_rows)?;
        let rel_rows = parse_ascii_grid("relic_side", &self.branches.relic_side.grid, 18, 12)?;
        validate_18x12_doorways("relic_side", &rel_rows)?;

        // Validate biomes & balance completeness
        for b in &self.biomes {
            if b.display_name.trim().is_empty() {
                return Err(format!("Biome {:?} has empty display_name", b.id));
            }
            if b.mesh.perimeter_wall_h <= 0.0 || b.mesh.interior_wall_h <= 0.0 {
                return Err(format!("Biome {:?} wall heights must be positive", b.id));
            }
        }
        for name in [
            "Skeleton",
            "Necromancer",
            "OilGoblin",
            "DreadKnight",
            "FrostWraith",
            "ReliquaryLich",
            "TrainingDummy",
            "FriendlySkull",
        ] {
            if !self.balance.enemies.contains_key(name) {
                return Err(format!("balance.toml missing [enemies.{name}]"));
            }
        }
        for name in [
            "StoneBoulder",
            "OilCask",
            "GlassPrism",
            "BonePile",
            "ShieldMonolith",
            "MagmaMine",
            "TeslaTurret",
            "ShieldDome",
            "MoltenBell",
            "IceWall",
            "Brazier",
            "Campfire",
            "LanternPost",
            "ConduitGrate",
            "RelicPickup",
            "CursedAltarProp",
        ] {
            if !self.balance.props.contains_key(name) {
                return Err(format!("balance.toml missing [props.{name}]"));
            }
        }
        if self.balance.chants.fire_stems.is_empty()
            || self.balance.chants.ice_stems.is_empty()
            || self.balance.chants.shock_stems.is_empty()
            || self.balance.chants.shield_stems.is_empty()
            || self.balance.chants.forward_suffixes.is_empty()
            || self.balance.chants.self_suffixes.is_empty()
            || self.balance.chants.aoe_suffixes.is_empty()
        {
            return Err("balance.toml [chants] arrays must all be non-empty".into());
        }
        if self.balance.relics.len() < RelicKind::ALL.len() {
            return Err("balance.toml missing one or more [[relics]] entries".into());
        }
        Ok(())
    }

    #[inline]
    pub fn biome(&self, kind: BiomeKind) -> &BiomeConfig {
        &self.biomes[kind.index() as usize]
    }

    pub fn enemy_stats(&self, kind: EnemyKind) -> EnemyStatsConfig {
        let key = match kind {
            EnemyKind::Skeleton => "Skeleton",
            EnemyKind::Necromancer => "Necromancer",
            EnemyKind::OilGoblin => "OilGoblin",
            EnemyKind::DreadKnight => "DreadKnight",
            EnemyKind::FrostWraith => "FrostWraith",
            EnemyKind::ReliquaryLich => "ReliquaryLich",
            EnemyKind::TrainingDummy => "TrainingDummy",
            EnemyKind::FriendlySkull => "FriendlySkull",
        };
        self.balance.enemies[key]
    }

    pub fn prop_stats(&self, kind: PropKind) -> PropStatsConfig {
        let key = match kind {
            PropKind::StoneBoulder => "StoneBoulder",
            PropKind::OilCask => "OilCask",
            PropKind::GlassPrism => "GlassPrism",
            PropKind::BonePile => "BonePile",
            PropKind::ShieldMonolith => "ShieldMonolith",
            PropKind::MagmaMine => "MagmaMine",
            PropKind::TeslaTurret => "TeslaTurret",
            PropKind::ShieldDome => "ShieldDome",
            PropKind::MoltenBell => "MoltenBell",
            PropKind::IceWall => "IceWall",
            PropKind::Brazier => "Brazier",
            PropKind::Campfire => "Campfire",
            PropKind::LanternPost => "LanternPost",
            PropKind::ConduitGrate => "ConduitGrate",
            PropKind::RelicPickup => "RelicPickup",
            PropKind::CursedAltarProp => "CursedAltarProp",
        };
        self.balance.props[key]
    }

    pub fn relic_meta(&self, kind: RelicKind) -> Option<&RelicConfig> {
        self.balance.relics.iter().find(|r| r.id == kind)
    }
}

/// Optional native startup override: loads `data/*.toml` from `dir` (falling back per-file to embedded defaults).
/// Must be called before the first [`game_data`] access.
pub fn init_from_dir(dir: &Path) -> Result<(), String> {
    let loaded = GameData::load_from_dir(dir)?;
    GAME_DATA
        .set(loaded)
        .map_err(|_| "GameData was already initialized".to_string())
}

/// Returns the active validated [`GameData`] singleton (lazily parses embedded TOML defaults once).
#[inline]
pub fn game_data() -> &'static GameData {
    GAME_DATA.get_or_init(GameData::load_embedded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_data_toml_parses_and_validates_all_rooms_biomes_and_balance() {
        let data = GameData::load_embedded();
        assert_eq!(data.combat_templates.len(), 6);
        assert_eq!(data.puzzles.len(), 9);
        assert_eq!(data.biomes.len(), 6);
        assert_eq!(data.balance.relics.len(), RelicKind::ALL.len());
        // Verify on-disk `data/` directory loads identically to embedded defaults!
        let disk_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let from_disk = GameData::load_from_dir(&disk_dir).expect("data/ directory must load cleanly");
        assert_eq!(from_disk.puzzles.len(), data.puzzles.len());
        assert_eq!(from_disk.combat_templates.len(), data.combat_templates.len());
    }

    #[test]
    fn ascii_grid_validator_rejects_bad_legend_and_blocked_doorways() {
        let bad_char = "..................\n".repeat(11) + "........X.........\n";
        assert!(parse_ascii_grid("bad_char", &bad_char, 18, 12).is_err());

        let mut blocked = vec!["..................".to_string(); 12];
        blocked[5] = "#.................".to_string(); // blocks West doorway (0, 5)!
        let grid = blocked.join("\n");
        let rows = parse_ascii_grid("blocked", &grid, 18, 12).unwrap();
        assert!(validate_18x12_doorways("blocked", &rows).is_err());
    }
}
