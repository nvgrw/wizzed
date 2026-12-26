pub mod dungeon;
pub mod spells;
pub mod world;

pub use dungeon::{
    build_hub_map, generate_procedural_floor, pick_biome_for_floor, verify_floor_solvable,
    DungeonMap, PuzzleLink, PuzzleTriggerKind,
};
pub use spells::{
    channel_kind_for_forward, classify_spell, count_elements, generate_chant, NovaElement,
    SpellAction,
};
pub use world::{StatDelta, World};

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use wizzed_proto::{
        BiomeKind, CastMode, Element, EnemyKind, GamePhase, InputAction, PlayerInput,
        ProjectileKind, PropKind, RelicKind, RobeColor, RoomKind, SimEvent, TileKind,
        TileOverlayKind, WizardHat,
    };

    use super::*;

    fn push_and_cast(
        world: &mut World,
        pid: u32,
        elems: &[Element],
        aim: (f32, f32),
        mode: CastMode,
    ) {
        for &e in elems {
            world.apply_input(
                pid,
                PlayerInput {
                    aim_x: aim.0,
                    aim_y: aim.1,
                    queue_push: Some(e),
                    ..Default::default()
                },
            );
        }
        let mut inp = PlayerInput {
            aim_x: aim.0,
            aim_y: aim.1,
            ..Default::default()
        };
        match mode {
            CastMode::Forward => {
                inp.cast_forward_trigger = true;
                inp.cast_forward_down = true;
            }
            CastMode::SelfCast => inp.cast_self_trigger = true,
            CastMode::AoE => inp.cast_aoe_trigger = true,
        }
        world.apply_input(pid, inp);
    }

    #[test]
    fn test_surreal_pseudo_english_chants_unique_and_clean() {
        // Verify exact curated iconic chants
        assert_eq!(
            generate_chant(&[Element::Fire, Element::Shock], CastMode::Forward),
            "SCROMZORPATE!"
        );
        assert_eq!(
            generate_chant(&[Element::Ice], CastMode::SelfCast),
            "CHUNDGLINTOID!"
        );
        assert_eq!(
            generate_chant(&[Element::Fire, Element::Ice], CastMode::Forward),
            "BLISPGLINTLE!"
        );
        assert_eq!(
            generate_chant(&[Element::Shield], CastMode::AoE),
            "BUNDLGRONKAGE!"
        );
        assert_eq!(
            generate_chant(&[Element::Shield, Element::Shock, Element::Fire], CastMode::Forward),
            "CLUMPZORPTINDLE!"
        );
        assert_eq!(
            generate_chant(&[Element::Ice, Element::Shock, Element::Shield], CastMode::Forward),
            "GLINTFLIMDORP!"
        );
        assert_eq!(
            generate_chant(&[Element::Fire, Element::Fire, Element::Shock], CastMode::Forward),
            "SNARKSCROMZORP!"
        );

        // Verify ALL 34 unordered 1..=3 element combos x 3 modes = 102 distinct single-word chants
        let mut seen = HashSet::new();
        let elems = Element::ALL;
        let modes = [CastMode::Forward, CastMode::SelfCast, CastMode::AoE];

        let mut combos: Vec<Vec<Element>> = Vec::new();
        for a in 0..4 {
            combos.push(vec![elems[a]]);
            for b in a..4 {
                combos.push(vec![elems[a], elems[b]]);
                for c in b..4 {
                    combos.push(vec![elems[a], elems[b], elems[c]]);
                }
            }
        }
        assert_eq!(combos.len(), 34);

        for combo in &combos {
            for &mode in &modes {
                let chant = generate_chant(combo, mode);
                assert!(chant.ends_with('!'), "chant must end with !: {}", chant);
                assert!(!chant.contains('-'), "chant must have no hyphens: {}", chant);
                assert!(!chant.contains(' '), "chant must be one word: {}", chant);
                assert!(
                    chant[..chant.len() - 1]
                        .chars()
                        .all(|c| c.is_ascii_uppercase()),
                    "chant must be uppercase ASCII: {}",
                    chant
                );
                assert!(
                    seen.insert(chant.clone()),
                    "duplicate chant {} for {:?} {:?}",
                    chant,
                    combo,
                    mode
                );
            }
        }
        assert_eq!(seen.len(), 102);
    }

    fn find_seed_with_puzzle(kind: PuzzleTriggerKind) -> u64 {
        for s in 1u64..=200 {
            let seed = s.wrapping_mul(1337).wrapping_add(42);
            let m = generate_procedural_floor(seed, 1);
            if m.puzzle_links.iter().any(|l| l.trigger_kind == kind) {
                return seed;
            }
        }
        panic!("No seed in 1..=200 contained puzzle {:?}", kind);
    }

    fn find_room_for_tile(map: &DungeonMap, tile: (u16, u16)) -> wizzed_proto::RoomInfo {
        let rid = map
            .room_at(tile.0 as f32 + 0.5, tile.1 as f32 + 0.5)
            .expect("tile must lie inside a room");
        map.rooms
            .iter()
            .find(|r| r.id == rid)
            .expect("room info missing")
            .clone()
    }

    fn find_approach_dir(map: &DungeonMap, tile: (u16, u16)) -> (i32, i32) {
        for (dx, dy) in [(1i32, 0), (-1, 0), (0, 1), (0, -1)] {
            let b1 = map.tile(tile.0 as i32 - dx, tile.1 as i32 - dy);
            let b2 = map.tile(tile.0 as i32 - 2 * dx, tile.1 as i32 - 2 * dy);
            let b3 = map.tile(tile.0 as i32 - 3 * dx, tile.1 as i32 - 3 * dy);
            if !b1.is_solid()
                && b1 != TileKind::Pit
                && !b2.is_solid()
                && b2 != TileKind::Pit
                && !b3.is_solid()
                && b3 != TileKind::Pit
            {
                return (dx, dy);
            }
        }
        panic!("Could not find clear approach direction for tile {:?}", tile);
    }

    #[test]
    fn test_procedural_floors_solvable_across_100_seeds() {
        // Verify Hub map is outdoor Meadow Camp and all spawns, props, and enemies are clear of walls
        let hub = build_hub_map();
        assert_eq!(hub.biome, BiomeKind::HighlandRuins);
        assert_eq!(hub.rooms[0].label, "Camp");
        for &(sx, sy) in &hub.spawn_points {
            assert!(!hub.tile(sx.floor() as i32, sy.floor() as i32).is_solid());
        }
        for e in &hub.initial_enemies {
            assert!(!hub.tile(e.x.floor() as i32, e.y.floor() as i32).is_solid());
        }
        for p in &hub.initial_props {
            assert!(!hub.tile(p.x.floor() as i32, p.y.floor() as i32).is_solid());
        }

        let mut distinct_layouts: HashSet<Vec<(u16, u16)>> = HashSet::new();
        let mut distinct_boss_coords: HashSet<(u16, u16)> = HashSet::new();
        let mut seen_puzzles: HashSet<PuzzleTriggerKind> = HashSet::new();
        let mut seen_biomes: HashSet<BiomeKind> = HashSet::new();

        for seed in 0u64..100 {
            let floor = (seed % 6) as u8 + 1;
            let map = generate_procedural_floor(seed.wrapping_mul(7919).wrapping_add(1), floor);
            assert_eq!(map.width, 120, "Expanded 5x5 grid must be 120 tiles wide");
            assert_eq!(map.height, 90, "Expanded 5x5 grid must be 90 tiles tall");
            seen_biomes.insert(map.biome);
            verify_floor_solvable(&map).unwrap_or_else(|e| {
                panic!("Seed {} floor {} failed verification: {}", seed, floor, e)
            });

            // Every floor must have 2 distinct puzzles
            assert_eq!(map.puzzle_links.len(), 2);
            assert_ne!(
                map.puzzle_links[0].trigger_kind, map.puzzle_links[1].trigger_kind,
                "Seed {} generated duplicate puzzle variants on the same floor",
                seed
            );
            for link in &map.puzzle_links {
                seen_puzzles.insert(link.trigger_kind);
            }

            let coords: Vec<(u16, u16)> = map.rooms.iter().map(|r| (r.x, r.y)).collect();
            distinct_layouts.insert(coords);
            if let Some(boss) = map.rooms.iter().find(|r| Some(r.id) == map.boss_room_id) {
                distinct_boss_coords.insert((boss.x, boss.y));
            }
        }

        assert!(
            distinct_layouts.len() >= 25,
            "Expected genuinely distinct procedural room layouts across 100 seeds, got {}",
            distinct_layouts.len()
        );
        assert!(
            distinct_boss_coords.len() >= 8,
            "Expected varied Boss Sanctum cell placements across 100 seeds, got {}",
            distinct_boss_coords.len()
        );
        assert!(
            seen_puzzles.contains(&PuzzleTriggerKind::PressurePlate)
                && seen_puzzles.contains(&PuzzleTriggerKind::BeamSensor)
                && seen_puzzles.contains(&PuzzleTriggerKind::ConductiveChannel),
            "All 3 puzzle variants must appear across 100 seeds (saw {:?})",
            seen_puzzles
        );
        assert_eq!(
            seen_biomes.len(),
            6,
            "All 6 BiomeKinds must appear across 100 procedural floors (saw {:?})",
            seen_biomes
        );
    }

    #[test]
    fn test_ice_boulder_pressure_plate_opens_portcullis() {
        let seed = find_seed_with_puzzle(PuzzleTriggerKind::PressurePlate);
        let mut world = World::new_run(seed, 1);
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Crimson, WizardHat::PointedHood);

        // Dynamically locate IceBoulder puzzle link, gate tile, and StoneBoulder (mirror-aware!)
        let link = world
            .map()
            .puzzle_links
            .iter()
            .find(|l| l.trigger_kind == PuzzleTriggerKind::PressurePlate)
            .expect("IceBoulder puzzle link missing")
            .clone();
        let room = find_room_for_tile(world.map(), link.trigger_tile);
        let (gx, gy) = link.gate_tiles[0];
        let boulder_init = world
            .map()
            .initial_props
            .iter()
            .find(|p| {
                p.kind == PropKind::StoneBoulder
                    && p.x >= room.x as f32
                    && p.x < (room.x + room.w) as f32
                    && p.y >= room.y as f32
                    && p.y < (room.y + room.h) as f32
            })
            .expect("IceBoulder room boulder missing")
            .clone();
        let (bx, by) = (boulder_init.x, boulder_init.y);
        let dx = ((link.trigger_tile.0 as f32 + 0.5) - bx).signum();

        let snap0 = world.snapshot();
        assert_eq!(
            snap0.map.tiles[gy as usize * snap0.map.width as usize + gx as usize],
            TileKind::PortcullisClosed
        );

        // Stand on the moat side of the boulder and shoot Ice across the water moat to freeze a bridge,
        // then step behind the boulder and Shield AoE shove it onto the PressurePlate!
        world.debug_teleport_player(p1, bx + dx * 0.8, by);
        push_and_cast(&mut world, p1, &[Element::Ice, Element::Ice], (dx, 0.0), CastMode::Forward);
        for _ in 0..65 {
            world.step(1.0 / 60.0);
        }

        // Now shove the boulder across the frozen Ice bridge onto the PressurePlate!
        world.debug_teleport_player(p1, bx - dx * 1.1, by);
        push_and_cast(&mut world, p1, &[Element::Shield, Element::Shield], (dx, 0.0), CastMode::AoE);

        let mut door_opened = false;
        for _ in 0..180 {
            world.step(1.0 / 60.0);
            let s = world.snapshot();
            if s.events.iter().any(|e| matches!(e, SimEvent::DoorOpened { .. })) {
                door_opened = true;
                break;
            }
        }
        assert!(door_opened, "Sliding boulder onto PressurePlate must open PortcullisClosed");
        let snap1 = world.snapshot();
        assert_eq!(
            snap1.map.tiles[gy as usize * snap1.map.width as usize + gx as usize],
            TileKind::PortcullisOpen
        );
    }

    #[test]
    fn test_glass_prism_refraction_opens_gate_and_thermal_shatter_respawns() {
        let seed = find_seed_with_puzzle(PuzzleTriggerKind::BeamSensor);
        let mut world = World::new_run(seed, 1);
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Teal, WizardHat::SparkCrown);

        let link = world
            .map()
            .puzzle_links
            .iter()
            .find(|l| l.trigger_kind == PuzzleTriggerKind::BeamSensor)
            .expect("GlassPrism puzzle link missing")
            .clone();
        let room = find_room_for_tile(world.map(), link.trigger_tile);
        let (gx, gy) = link.gate_tiles[0];
        let prism_init = world
            .map()
            .initial_props
            .iter()
            .find(|p| {
                p.kind == PropKind::GlassPrism
                    && p.x >= room.x as f32
                    && p.x < (room.x + room.w) as f32
                    && p.y >= room.y as f32
                    && p.y < (room.y + room.h) as f32
            })
            .expect("Prism Cloister GlassPrism missing")
            .clone();
        let (px, py) = (prism_init.x, prism_init.y);
        let stand_dy = if (py - room.y as f32) >= room.h as f32 * 0.5 { -1.0 } else { 1.0 };
        let aim_y = -stand_dy;

        let s0 = world.snapshot();
        assert_eq!(
            s0.map.tiles[gy as usize * s0.map.width as usize + gx as usize],
            TileKind::PortcullisClosed
        );

        // Stand on open vertical side of GlassPrism and fire ShockBeam perpendicular into prism
        world.debug_teleport_player(p1, px, py + stand_dy * 3.5);
        push_and_cast(&mut world, p1, &[Element::Shock], (0.0, aim_y), CastMode::Forward);

        let mut gate_opened = false;
        for _ in 0..20 {
            world.apply_input(
                p1,
                PlayerInput {
                    aim_x: 0.0,
                    aim_y,
                    cast_forward_down: true,
                    ..Default::default()
                },
            );
            world.step(1.0 / 60.0);
            let snap = world.snapshot();
            if snap.events.iter().any(|e| matches!(e, SimEvent::DoorOpened { .. })) {
                gate_opened = true;
                break;
            }
        }
        assert!(gate_opened, "ShockBeam refracted through GlassPrism must unlock BeamSensor gate");
        let s1 = world.snapshot();
        assert_eq!(
            s1.map.tiles[gy as usize * s1.map.width as usize + gx as usize],
            TileKind::PortcullisOpen
        );

        // Stop channeling, then trigger Thermal Shock: Fireball -> Icicle on the GlassPrism!
        world.apply_input(p1, PlayerInput { aim_x: 0.0, aim_y, cast_forward_down: false, ..Default::default() });
        world.step(1.0 / 60.0);
        push_and_cast(&mut world, p1, &[Element::Fire], (0.0, aim_y), CastMode::Forward);
        for _ in 0..45 {
            world.step(1.0 / 60.0);
        }
        push_and_cast(&mut world, p1, &[Element::Ice], (0.0, aim_y), CastMode::Forward);

        let mut thermal_shatter = false;
        for _ in 0..60 {
            world.step(1.0 / 60.0);
            let snap = world.snapshot();
            if snap.events.iter().any(|e| matches!(e, SimEvent::PrismShatter { thermal: true, .. })) {
                thermal_shatter = true;
                break;
            }
        }
        assert!(thermal_shatter, "Heating prism with Fire then hitting with Ice must trigger thermal shatter");

        // Advance 2.7s and verify PrismPedestal respawns the GlassPrism!
        for _ in 0..170 {
            world.step(1.0 / 60.0);
        }
        let s_respawn = world.snapshot();
        let prism_back = s_respawn
            .props
            .iter()
            .any(|p| p.kind == PropKind::GlassPrism && (p.x - px).abs() < 0.6 && (p.y - py).abs() < 0.6);
        assert!(prism_back, "PrismPedestal must respawn GlassPrism after 2.5s");
    }

    #[test]
    fn test_volt_sluice_steam_and_shock_unlocks_gate() {
        let seed = find_seed_with_puzzle(PuzzleTriggerKind::ConductiveChannel);
        let mut world = World::new_run(seed, 1);
        let p1 = world.add_player("v1".into(), "Volt".into(), RobeColor::Cobalt, WizardHat::SparkCrown);

        let link = world
            .map()
            .puzzle_links
            .iter()
            .find(|l| l.trigger_kind == PuzzleTriggerKind::ConductiveChannel)
            .expect("VoltSluice puzzle link missing")
            .clone();
        let room = find_room_for_tile(world.map(), link.trigger_tile);
        let (gx, gy) = link.gate_tiles[0];
        let rcx = room.x as f32 + room.w as f32 * 0.5;
        let rcy = room.y as f32 + room.h as f32 * 0.5;
        let bollard = world
            .map()
            .initial_props
            .iter()
            .filter(|p| {
                p.kind == PropKind::ConduitGrate
                    && p.x >= room.x as f32
                    && p.x < (room.x + room.w) as f32
                    && p.y >= room.y as f32
                    && p.y < (room.y + room.h) as f32
            })
            .min_by(|a, b| {
                let da = (a.x - rcx).powi(2) + (a.y - rcy).powi(2);
                let db = (b.x - rcx).powi(2) + (b.y - rcy).powi(2);
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("VoltSluice bend bollard missing")
            .clone();
        let dir_x = ((link.trigger_tile.0 as f32 + 0.5) - bollard.x).signum();
        let mouth_x = bollard.x - dir_x * 1.0;
        let mouth_y = bollard.y;
        let zap_x = bollard.x - dir_x * 4.5;
        let zap_y = bollard.y;

        let s0 = world.snapshot();
        assert_eq!(
            s0.map.tiles[gy as usize * s0.map.width as usize + gx as usize],
            TileKind::PortcullisClosed
        );

        // 1. Zapping the player-side pool BEFORE bridging the dry gap with Steam must NOT unlock the gate
        world.debug_teleport_player(p1, zap_x, zap_y);
        push_and_cast(&mut world, p1, &[Element::Shock], (dir_x, 0.0), CastMode::Forward);
        for _ in 0..6 {
            world.apply_input(
                p1,
                PlayerInput {
                    aim_x: dir_x,
                    aim_y: 0.0,
                    cast_forward_down: true,
                    ..Default::default()
                },
            );
            world.step(0.05);
        }
        world.apply_input(
            p1,
            PlayerInput {
                aim_x: dir_x,
                aim_y: 0.0,
                cast_forward_down: false,
                ..Default::default()
            },
        );
        world.step(0.05);
        let s_dry = world.snapshot();
        assert_eq!(
            s_dry.map.tiles[gy as usize * s_dry.map.width as usize + gx as usize],
            TileKind::PortcullisClosed,
            "Shocking the left pool without bridging the dry sluice gap with Steam must NOT unlock VoltSluice"
        );

        // 2. Step beside the dry conduit mouth beside the bollard, cast Steam AoE (Fire+Ice AoE) to flood
        // the L-bend conduit with Steam, then zap the player-side pool with ShockBeam!
        world.debug_teleport_player(p1, mouth_x, mouth_y);
        push_and_cast(&mut world, p1, &[Element::Fire, Element::Ice], (dir_x, 0.0), CastMode::AoE);
        world.step(0.05);

        world.debug_teleport_player(p1, zap_x, zap_y);
        push_and_cast(&mut world, p1, &[Element::Shock], (dir_x, 0.0), CastMode::Forward);
        let mut gate_opened = false;
        for _ in 0..12 {
            world.apply_input(
                p1,
                PlayerInput {
                    aim_x: dir_x,
                    aim_y: 0.0,
                    cast_forward_down: true,
                    ..Default::default()
                },
            );
            world.step(0.05);
            let s = world.snapshot();
            if s.events.iter().any(|e| matches!(e, SimEvent::DoorOpened { .. })) {
                gate_opened = true;
                break;
            }
        }
        assert!(
            gate_opened,
            "Bridging VoltSluice dry gap with Steam and shocking the pool must unlock PortcullisClosed"
        );
        let s_end = world.snapshot();
        assert_eq!(
            s_end.map.tiles[gy as usize * s_end.map.width as usize + gx as usize],
            TileKind::PortcullisOpen
        );
    }

    #[test]
    fn test_flamethrower_superheats_shield_dome_into_molten_bell_explosion() {
        let mut world = World::new_hub();
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Amethyst, WizardHat::PointedHood);
        let p2 = world.add_player("a2".into(), "B".into(), RobeColor::Crimson, WizardHat::TinBucket);

        world.debug_teleport_player(p1, 10.0, 7.0);
        world.debug_teleport_player(p2, 9.0, 7.0);

        // P1 raises a ShieldDome (SS Forward)
        push_and_cast(&mut world, p1, &[Element::Shield, Element::Shield], (1.0, 0.0), CastMode::Forward);
        world.step(1.0 / 60.0);
        let s0 = world.snapshot();
        assert!(s0.props.iter().any(|p| p.kind == PropKind::ShieldDome));

        // P2 channels Fire+Shock Flamethrower at the ShieldDome!
        push_and_cast(&mut world, p2, &[Element::Fire, Element::Shock], (1.0, 0.0), CastMode::Forward);
        let mut became_molten = false;
        let mut exploded = false;

        for _ in 0..240 {
            world.apply_input(
                p2,
                PlayerInput {
                    aim_x: 1.0,
                    aim_y: 0.0,
                    cast_forward_down: !became_molten,
                    ..Default::default()
                },
            );
            world.step(1.0 / 60.0);
            let snap = world.snapshot();
            if snap.props.iter().any(|p| p.kind == PropKind::MoltenBell) {
                became_molten = true;
            }
            if became_molten
                && snap
                    .events
                    .iter()
                    .any(|e| matches!(e, SimEvent::Explosion { element: Element::Fire, radius, .. } if *radius >= 4.0))
            {
                exploded = true;
                break;
            }
        }
        assert!(became_molten, "Flamethrower must convert ShieldDome into MoltenBell");
        assert!(exploded, "MoltenBell must explode outward after fusing");
    }

    #[test]
    fn test_crossing_shock_beams_creates_rift_singularity_that_pulls_entities() {
        let mut world = World::new_hub();
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Cobalt, WizardHat::SparkCrown);
        let p2 = world.add_player("a2".into(), "B".into(), RobeColor::Emerald, WizardHat::PlagueBeak);

        world.debug_teleport_player(p1, 8.0, 10.0);
        world.debug_teleport_player(p2, 13.0, 6.0);
        let enemy_id = world.debug_spawn_enemy(EnemyKind::Skeleton, 15.0, 11.5);

        // P1 shoots ShockBeam east (+1, 0), P2 shoots ShockBeam south (0, +1) -> cross at (13, 10)
        push_and_cast(&mut world, p1, &[Element::Shock], (1.0, 0.0), CastMode::Forward);
        push_and_cast(&mut world, p2, &[Element::Shock], (0.0, 1.0), CastMode::Forward);

        let mut crossed = false;
        let mut initial_dist = None;
        let mut pulled_closer = false;

        for _ in 0..40 {
            world.apply_input(p1, PlayerInput { aim_x: 1.0, aim_y: 0.0, cast_forward_down: true, ..Default::default() });
            world.apply_input(p2, PlayerInput { aim_x: 0.0, aim_y: 1.0, cast_forward_down: true, ..Default::default() });
            world.step(1.0 / 60.0);
            let snap = world.snapshot();
            if snap.events.iter().any(|e| matches!(e, SimEvent::BeamCross { .. })) {
                crossed = true;
            }
            if let (Some(sing), Some(enemy)) = (
                snap.singularities.first(),
                snap.enemies.iter().find(|e| e.id == enemy_id),
            ) {
                let d = ((enemy.x - sing.x).powi(2) + (enemy.y - sing.y).powi(2)).sqrt();
                match initial_dist {
                    None => initial_dist = Some(d),
                    Some(d0) if d < d0 - 0.15 => pulled_closer = true,
                    _ => {}
                }
            }
        }
        assert!(crossed, "Crossing two ShockBeams must emit BeamCross and spawn a Singularity");
        assert!(pulled_closer, "Singularity must pull nearby enemies inward");
    }

    #[test]
    fn test_self_freeze_bowling_smashes_skeleton_and_dread_knight() {
        let mut world = World::new_hub();
        let bowler = world.add_player("a1".into(), "IceBall".into(), RobeColor::Teal, WizardHat::TinBucket);
        let shover = world.add_player("a2".into(), "Shover".into(), RobeColor::Ochre, WizardHat::JesterCowl);

        world.debug_teleport_player(shover, 8.0, 7.0);
        world.debug_teleport_player(bowler, 9.5, 5.5);

        // Paint ice track along y = 7.0 before placing the two enemies & stepping onto the lane
        push_and_cast(&mut world, shover, &[Element::Ice, Element::Ice], (1.0, 0.0), CastMode::Forward);
        for _ in 0..55 {
            world.step(1.0 / 60.0);
        }

        let skel_id = world.debug_spawn_enemy(EnemyKind::Skeleton, 12.2, 7.0);
        let dk_id = world.debug_spawn_enemy(EnemyKind::DreadKnight, 14.2, 7.0);

        // Bowler steps onto the ice lane, Self-Freezes, then Shover launches them with Shield AoE!
        world.debug_teleport_player(bowler, 9.5, 7.0);
        push_and_cast(&mut world, bowler, &[Element::Ice, Element::Ice], (1.0, 0.0), CastMode::SelfCast);
        world.step(1.0 / 60.0);
        push_and_cast(&mut world, shover, &[Element::Shield, Element::Shield], (1.0, 0.0), CastMode::AoE);

        let mut bowl_hits = 0usize;
        for _ in 0..90 {
            world.step(1.0 / 60.0);
            let snap = world.snapshot();
            bowl_hits += snap
                .events
                .iter()
                .filter(|e| matches!(e, SimEvent::SelfFreezeBowl { .. }))
                .count();
        }
        let s_end = world.snapshot();
        let skel_dead = !s_end.enemies.iter().any(|e| e.id == skel_id);
        let dk_damaged = s_end
            .enemies
            .iter()
            .find(|e| e.id == dk_id)
            .map(|e| e.hp < e.max_hp - 40.0)
            .unwrap_or(true);
        assert!(bowl_hits >= 2, "Expected >=2 bowling impacts, got {}", bowl_hits);
        assert!(skel_dead, "Self-Freeze Bowling should smash straight through Skeleton");
        assert!(dk_damaged, "Self-Freeze Bowling must ignore DreadKnight frontal armor and deal heavy damage");
    }

    #[test]
    fn test_necromancer_bone_raise_and_ritual_sabotage() {
        // Part A: Necromancer raises a BonePile into a Skeleton after 2.2s
        let mut world_raise = World::new_hub();
        let p1 = world_raise.add_player("a1".into(), "A".into(), RobeColor::Bone, WizardHat::PlagueBeak);
        world_raise.debug_teleport_player(p1, 5.0, 5.0);
        let _necro = world_raise.debug_spawn_enemy(EnemyKind::Necromancer, 15.0, 7.0);
        let _bone = world_raise.debug_spawn_prop(PropKind::BonePile, 16.5, 7.0);

        for _ in 0..180 {
            world_raise.step(1.0 / 60.0);
        }
        let s_raise = world_raise.snapshot();
        assert!(
            s_raise.enemies.iter().any(|e| e.kind == EnemyKind::Skeleton),
            "Necromancer must raise a Skeleton from nearby BonePile after 2.2s"
        );

        // Part B: Cremating the BonePile mid-channel triggers Ritual Sabotage!
        let mut world_sab = World::new_hub();
        let p2 = world_sab.add_player("a2".into(), "Pyro".into(), RobeColor::Crimson, WizardHat::PointedHood);
        world_sab.debug_teleport_player(p2, 10.5, 12.0);
        let necro_id = world_sab.debug_spawn_enemy(EnemyKind::Necromancer, 15.0, 12.0);
        let _bone2 = world_sab.debug_spawn_prop(PropKind::BonePile, 13.0, 12.0);

        // Let Necromancer's initial cooldown expire and begin channeling raise
        for _ in 0..45 {
            world_sab.step(1.0 / 60.0);
        }
        let s_mid = world_sab.snapshot();
        let necro_before = s_mid
            .enemies
            .iter()
            .find(|e| e.id == necro_id)
            .expect("Necromancer present");
        assert!(necro_before.channeling_raise.is_some());
        let hp_before = necro_before.hp;

        // Shoot Fireball at the BonePile!
        push_and_cast(&mut world_sab, p2, &[Element::Fire], (1.0, 0.0), CastMode::Forward);
        let mut sabotaged = false;
        for _ in 0..40 {
            world_sab.step(1.0 / 60.0);
            let snap = world_sab.snapshot();
            if snap
                .events
                .iter()
                .any(|e| matches!(e, SimEvent::BoneCremate { sabotage: true, .. }))
            {
                sabotaged = true;
                break;
            }
        }
        assert!(sabotaged, "Cremating targeted BonePile mid-chant must trigger Ritual Sabotage");
        let s_after = world_sab.snapshot();
        let hp_after = s_after
            .enemies
            .iter()
            .find(|e| e.id == necro_id)
            .map(|e| e.hp)
            .unwrap_or(0.0);
        assert!(hp_after < hp_before - 40.0, "Ritual Sabotage must deal massive backlash damage to Necromancer");
    }

    #[test]
    fn test_reliquary_lich_ward_break_and_victory() {
        let mut world = World::new_run(777, 1);
        let p1 = world.add_player("hero".into(), "Archmage".into(), RobeColor::Amethyst, WizardHat::SparkCrown);

        let boss_room = world
            .map()
            .rooms
            .iter()
            .find(|r| Some(r.id) == world.map().boss_room_id)
            .expect("Boss Sanctum missing")
            .clone();
        let (bx0, by0) = (boss_room.x as f32, boss_room.y as f32);

        // Teleport into Boss Sanctum and wait 1.0s for the Reliquary Lich summon portal to materialize!
        world.debug_teleport_player(p1, bx0 + 15.5, by0 + 6.0);
        for _ in 0..62 {
            world.step(1.0 / 60.0);
        }

        let s0 = world.snapshot();
        let lich0 = s0
            .enemies
            .iter()
            .find(|e| e.kind == EnemyKind::ReliquaryLich)
            .expect("Reliquary Lich present after summon telegraph");
        assert!(lich0.ward_active, "Lich must start with ward active");

        let mut ward_breaks = 0usize;
        let mut won = false;

        // Loop: break ward with Meteor slam (FFZ -> SNARKSCROMZORP!), then blast with FFF fireballs until Lich falls!
        for _cycle in 0..16 {
            let s = world.snapshot();
            if matches!(s.phase, GamePhase::Victory { .. }) {
                won = true;
                break;
            }
            let Some(lich) = s.enemies.iter().find(|e| e.kind == EnemyKind::ReliquaryLich) else {
                won = true;
                break;
            };
            let lx = lich.x;
            let ly = lich.y;
            let was_warded = lich.ward_active;
            // Pick clear firing perch in central open lane away from pillars
            let py = ly.clamp(by0 + 4.0, by0 + 7.5);
            let px = if (bx0 + 15.8 - lx).abs() >= (lx - (bx0 + 2.2)).abs() {
                bx0 + 15.8
            } else {
                bx0 + 2.2
            };
            let aim = (lx - px, ly - py);
            world.debug_teleport_player(p1, px, py);

            if was_warded {
                // Cast Meteor (Fire+Fire+Shock) aimed at Lich to shatter ward!
                push_and_cast(
                    &mut world,
                    p1,
                    &[Element::Fire, Element::Fire, Element::Shock],
                    aim,
                    CastMode::Forward,
                );
            } else {
                // DPS window: blast FFF fireball!
                push_and_cast(
                    &mut world,
                    p1,
                    &[Element::Fire, Element::Fire, Element::Fire],
                    aim,
                    CastMode::Forward,
                );
            }

            let ticks = if was_warded { 68 } else { 35 };
            for _ in 0..ticks {
                world.step(1.0 / 60.0);
                let snap = world.snapshot();
                ward_breaks += snap
                    .events
                    .iter()
                    .filter(|e| matches!(e, SimEvent::BossWardBreak { .. }))
                    .count();
                if matches!(snap.phase, GamePhase::Victory { .. }) {
                    won = true;
                    break;
                }
            }
            if won {
                break;
            }
        }

        assert!(ward_breaks >= 1, "Must shatter Reliquary Lich ward at least once");
        assert!(won, "Defeating Reliquary Lich must transition to GamePhase::Victory");
        let deltas = world.drain_stat_deltas();
        assert!(
            deltas.iter().any(|d| d.account_id == "hero" && d.run_won && d.lich_clear_secs.is_some()),
            "StatDelta must record Lich victory and clear time"
        );
    }

    #[test]
    fn test_20hz_anti_tunneling_self_freeze_and_boulder_against_1tile_portcullis() {
        let mut world = World::new_run(42, 1);
        let bowler = world.add_player("a1".into(), "IceBall".into(), RobeColor::Teal, WizardHat::TinBucket);
        let shover = world.add_player("a2".into(), "Shover".into(), RobeColor::Ochre, WizardHat::JesterCowl);
        world.debug_grant_relic(shover, RelicKind::HeavyShove);

        // Dynamically locate the center tile of the first procedural PortcullisClosed gate and its open approach side
        let gate_tiles = world.map().puzzle_links[0].gate_tiles.clone();
        let (gx, gy) = gate_tiles[gate_tiles.len() / 2];
        let (dx, dy) = find_approach_dir(world.map(), (gx, gy));
        let (fx, fy) = (dx as f32, dy as f32);
        let gate_cx = gx as f32 + 0.5;
        let gate_cy = gy as f32 + 0.5;

        let crossed_gate = |x: f32, y: f32| -> bool {
            if dx > 0 {
                x >= gx as f32
            } else if dx < 0 {
                x <= (gx + 1) as f32
            } else if dy > 0 {
                y >= gy as f32
            } else {
                y <= (gy + 1) as f32
            }
        };

        // Place Self-Frozen bowler just before the closed portcullis and max-shove (SSS + HeavyShove = 36.9 t/s!)
        world.debug_teleport_player(bowler, gate_cx - fx * 1.1, gate_cy - fy * 1.1);
        world.debug_teleport_player(shover, gate_cx - fx * 2.3, gate_cy - fy * 2.3);
        push_and_cast(&mut world, bowler, &[Element::Ice, Element::Ice], (fx, fy), CastMode::SelfCast);
        world.step(0.05);
        push_and_cast(
            &mut world,
            shover,
            &[Element::Shield, Element::Shield, Element::Shield],
            (fx, fy),
            CastMode::AoE,
        );

        for _ in 0..30 {
            world.step(0.05);
            let s = world.snapshot();
            let b = s.players.iter().find(|p| p.id == bowler).unwrap();
            assert!(
                !crossed_gate(b.x, b.y),
                "Self-Frozen wizard at max 20Hz shove must NEVER tunnel through PortcullisClosed ({},{}) (pos=({},{}))",
                gx,
                gy,
                b.x,
                b.y
            );
        }

        // Also test StoneBoulder shoved at max speed into PortcullisClosed at 20Hz
        let bid = world.debug_spawn_prop(PropKind::StoneBoulder, gate_cx - fx * 1.2, gate_cy - fy * 1.2);
        world.debug_teleport_player(shover, gate_cx - fx * 2.5, gate_cy - fy * 2.5);
        push_and_cast(
            &mut world,
            shover,
            &[Element::Shield, Element::Shield, Element::Shield],
            (fx, fy),
            CastMode::AoE,
        );
        for _ in 0..30 {
            world.step(0.05);
            let s = world.snapshot();
            let b = s.props.iter().find(|p| p.id == bid).unwrap();
            assert!(
                !crossed_gate(b.x, b.y),
                "StoneBoulder at max 20Hz shove must NEVER tunnel through PortcullisClosed ({},{}) (pos=({},{}))",
                gx,
                gy,
                b.x,
                b.y
            );
        }
    }

    #[test]
    fn test_boulder_breaks_cracked_wall_at_both_20hz_and_60hz() {
        for &(dt, ticks) in &[(0.05_f32, 30usize), (1.0 / 60.0, 90usize)] {
            let mut world = World::new_run(42, 1);
            let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Crimson, WizardHat::PointedHood);

            // Dynamically locate Secret Room CrackedWall middle tile and open approach side
            let secret_tiles = world.map().secret_wall_tiles.clone();
            let (wx, wy) = secret_tiles[secret_tiles.len() / 2];
            let (dx, dy) = find_approach_dir(world.map(), (wx, wy));
            let (fx, fy) = (dx as f32, dy as f32);

            let s0 = world.snapshot();
            assert_eq!(
                s0.map.tiles[wy as usize * s0.map.width as usize + wx as usize],
                TileKind::CrackedWall
            );
            let rev0 = s0.map.tiles_rev;

            // Spawn boulder just before CrackedWall and shove into it with Shield AoE
            let wcx = wx as f32 + 0.5;
            let wcy = wy as f32 + 0.5;
            let _bid = world.debug_spawn_prop(PropKind::StoneBoulder, wcx - fx * 1.4, wcy - fy * 1.4);
            world.debug_teleport_player(p1, wcx - fx * 2.6, wcy - fy * 2.6);
            push_and_cast(
                &mut world,
                p1,
                &[Element::Shield, Element::Shield],
                (fx, fy),
                CastMode::AoE,
            );

            let mut secret_found = false;
            for _ in 0..ticks {
                world.step(dt);
                let s = world.snapshot();
                if s.events.iter().any(|e| matches!(e, SimEvent::SecretFound { .. })) {
                    secret_found = true;
                    break;
                }
            }
            let s1 = world.snapshot();
            assert!(
                secret_found,
                "Fast StoneBoulder must break CrackedWall at dt={}",
                dt
            );
            assert_eq!(s1.map.tiles[wy as usize * s1.map.width as usize + wx as usize], TileKind::Floor);
            assert!(
                s1.map.tiles_rev > rev0,
                "Breaking CrackedWall must increment tiles_rev"
            );
        }
    }

    #[test]
    fn test_puzzles_i_and_ii_solvable_at_20hz_and_boulder_corner_resets() {
        // 1. IceBoulder puzzle at 20Hz (dt = 0.05): freeze moat + shove boulder onto PressurePlate
        let seed_ice = find_seed_with_puzzle(PuzzleTriggerKind::PressurePlate);
        let mut world = World::new_run(seed_ice, 1);
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Crimson, WizardHat::PointedHood);

        let ice_link = world
            .map()
            .puzzle_links
            .iter()
            .find(|l| l.trigger_kind == PuzzleTriggerKind::PressurePlate)
            .unwrap()
            .clone();
        let ice_room = find_room_for_tile(world.map(), ice_link.trigger_tile);
        let boulder_init = world
            .map()
            .initial_props
            .iter()
            .find(|p| {
                p.kind == PropKind::StoneBoulder
                    && p.x >= ice_room.x as f32
                    && p.x < (ice_room.x + ice_room.w) as f32
                    && p.y >= ice_room.y as f32
                    && p.y < (ice_room.y + ice_room.h) as f32
            })
            .expect("IceBoulder room boulder missing")
            .clone();
        let (bx, by) = (boulder_init.x, boulder_init.y);
        let ice_dx = ((ice_link.trigger_tile.0 as f32 + 0.5) - bx).signum();

        world.debug_teleport_player(p1, bx + ice_dx * 0.8, by);
        push_and_cast(&mut world, p1, &[Element::Ice, Element::Ice], (ice_dx, 0.0), CastMode::Forward);
        for _ in 0..22 {
            world.step(0.05);
        }

        world.debug_teleport_player(p1, bx - ice_dx * 1.1, by);
        push_and_cast(&mut world, p1, &[Element::Shield, Element::Shield], (ice_dx, 0.0), CastMode::AoE);
        let mut gate1_open = false;
        for _ in 0..60 {
            world.step(0.05);
            if world
                .snapshot()
                .events
                .iter()
                .any(|e| matches!(e, SimEvent::DoorOpened { .. }))
            {
                gate1_open = true;
                break;
            }
        }
        assert!(gate1_open, "IceBoulder puzzle must open PortcullisClosed cleanly at 20Hz");

        // 2. GlassPrism puzzle at 20Hz with slight 4-degree aim offset (tests +-4.5 deg refraction snap!)
        let seed_prism = find_seed_with_puzzle(PuzzleTriggerKind::BeamSensor);
        let mut w_prism = World::new_run(seed_prism, 1);
        let p_prism = w_prism.add_player("a2".into(), "B".into(), RobeColor::Teal, WizardHat::SparkCrown);
        let prism_link = w_prism
            .map()
            .puzzle_links
            .iter()
            .find(|l| l.trigger_kind == PuzzleTriggerKind::BeamSensor)
            .unwrap()
            .clone();
        let prism_room = find_room_for_tile(w_prism.map(), prism_link.trigger_tile);
        let prism_init = w_prism
            .map()
            .initial_props
            .iter()
            .find(|p| {
                p.kind == PropKind::GlassPrism
                    && p.x >= prism_room.x as f32
                    && p.x < (prism_room.x + prism_room.w) as f32
                    && p.y >= prism_room.y as f32
                    && p.y < (prism_room.y + prism_room.h) as f32
            })
            .expect("Prism Cloister GlassPrism missing")
            .clone();
        let stand_dy = if (prism_init.y - prism_room.y as f32) >= prism_room.h as f32 * 0.5 {
            -1.0
        } else {
            1.0
        };

        w_prism.debug_teleport_player(p_prism, prism_init.x, prism_init.y + stand_dy * 3.5);
        let off_ang = 4.0_f32.to_radians();
        let aim = (off_ang.sin(), -stand_dy * off_ang.cos());
        push_and_cast(&mut w_prism, p_prism, &[Element::Shock], aim, CastMode::Forward);
        let mut gate2_open = false;
        for _ in 0..10 {
            w_prism.apply_input(
                p_prism,
                PlayerInput {
                    aim_x: aim.0,
                    aim_y: aim.1,
                    cast_forward_down: true,
                    ..Default::default()
                },
            );
            w_prism.step(0.05);
            if w_prism
                .snapshot()
                .events
                .iter()
                .any(|e| matches!(e, SimEvent::DoorOpened { .. }))
            {
                gate2_open = true;
                break;
            }
        }
        assert!(
            gate2_open,
            "Prism Cloister must unlock BeamSensor at 20Hz even with slight 4 deg aim offset"
        );

        // 3. IceBoulder corner anti-soft-lock: shove boulder into dry room corner away from moat -> auto-resets!
        let mut w_corner = World::new_run(seed_ice, 1);
        let p_c = w_corner.add_player("c1".into(), "C".into(), RobeColor::Cobalt, WizardHat::TinBucket);
        w_corner.debug_teleport_player(p_c, bx - ice_dx * 1.1, by);
        w_corner.step(0.05);
        let s_c0 = w_corner.snapshot();
        let b0 = s_c0
            .props
            .iter()
            .find(|p| {
                p.kind == PropKind::StoneBoulder
                    && p.x >= ice_room.x as f32
                    && p.x < (ice_room.x + ice_room.w) as f32
                    && p.y >= ice_room.y as f32
                    && p.y < (ice_room.y + ice_room.h) as f32
            })
            .unwrap()
            .clone();
        let home = (b0.x, b0.y);
        // Shove boulder diagonally into the dry outer corner away from the water moat
        // until it wedges against the corner walls, then wait 2.5s for corner auto-reset!
        for _ in 0..4 {
            w_corner.debug_set_player_hp(p_c, 100.0);
            let s = w_corner.snapshot();
            let b = s.props.iter().find(|p| p.id == b0.id).unwrap();
            let near_x = if ice_dx > 0.0 {
                b.x < ice_room.x as f32 + 1.2
            } else {
                b.x > (ice_room.x + ice_room.w) as f32 - 1.2
            };
            let near_y = b.y < ice_room.y as f32 + 3.2;
            if near_x && near_y {
                break;
            }
            w_corner.debug_teleport_player(p_c, b.x + ice_dx * 0.9, b.y + 0.9);
            push_and_cast(
                &mut w_corner,
                p_c,
                &[Element::Shield, Element::Shield],
                (-ice_dx, -1.0),
                CastMode::AoE,
            );
            for _ in 0..12 {
                w_corner.step(0.05);
            }
        }
        // Wait 2.5s for corner auto-reset
        w_corner.debug_set_player_hp(p_c, 100.0);
        w_corner.debug_teleport_player(p_c, home.0, home.1 + 2.5);
        for _ in 0..50 {
            w_corner.debug_set_player_hp(p_c, 100.0);
            w_corner.step(0.05);
        }
        let s_after = w_corner.snapshot();
        let b_after = s_after.props.iter().find(|p| p.id == b0.id).unwrap();
        assert!(
            ((b_after.x - home.0).powi(2) + (b_after.y - home.1).powi(2)).sqrt() < 0.25,
            "Corner-wedged IceBoulder must auto-reset back to home ({}, {}), got ({}, {})",
            home.0,
            home.1,
            b_after.x,
            b_after.y
        );
    }

    #[test]
    fn test_ordered_input_actions_and_snapshot_readonly_and_public_id() {
        let mut world = World::new_hub();
        let pid = world.add_player(
            "cf:alice@example.com".into(),
            "Alice".into(),
            RobeColor::Amethyst,
            WizardHat::PointedHood,
        );
        // Send Push(Fire), Push(Shock), Cast(Forward), Push(Ice) in ONE 20Hz tick!
        world.apply_input(
            pid,
            PlayerInput {
                seq: 77,
                aim_x: 1.0,
                aim_y: 0.0,
                cast_forward_down: true,
                actions: vec![
                    InputAction::Push(Element::Fire),
                    InputAction::Push(Element::Shock),
                    InputAction::Cast(CastMode::Forward),
                    InputAction::Push(Element::Ice),
                ],
                ..Default::default()
            },
        );
        world.step(0.05);

        // snapshot_readonly must NOT drain pending_events and must not expose raw email PII!
        let ro = world.snapshot_readonly();
        assert!(ro.events.is_empty());
        let p = ro.players.iter().find(|p| p.id == pid).unwrap();
        assert_eq!(p.last_acked_seq, 77);
        assert_eq!(p.queue, vec![Element::Ice], "Post-cast Push(Ice) must stay queued after Cast!");
        assert!(
            !p.public_id.contains("alice") && !p.public_id.contains('@'),
            "public_id must never leak email PII: {}",
            p.public_id
        );

        // Authoritative snapshot() still receives the SpellCast event!
        let auth = world.snapshot();
        assert!(
            auth.events
                .iter()
                .any(|e| matches!(e, SimEvent::SpellCast { chant, .. } if chant == "SCROMZORPATE!")),
            "Ordered actions must cast SCROMZORPATE! and survive snapshot_readonly()"
        );
    }

    #[test]
    fn test_player_collides_solidly_with_boulder_torch_and_monolith() {
        const PLAYER_RADIUS: f32 = 0.36;

        for (label, kind, dt) in [
            ("StoneBoulder 20Hz", PropKind::StoneBoulder, 0.05_f32),
            ("StoneBoulder 60Hz", PropKind::StoneBoulder, 1.0 / 60.0),
            ("Brazier 20Hz", PropKind::Brazier, 0.05_f32),
            ("ConduitGrate 20Hz", PropKind::ConduitGrate, 0.05_f32),
            ("ShieldMonolith 20Hz", PropKind::ShieldMonolith, 0.05_f32),
        ] {
            let mut world = World::new_hub();
            let pid = world.add_player(
                "walker".into(),
                "Walker".into(),
                RobeColor::Teal,
                WizardHat::PointedHood,
            );
            let prop_id = world.debug_spawn_prop(kind, 15.0, 7.0);
            world.debug_teleport_player(pid, 12.5, 7.0);

            // Walk straight east into the solid prop for 1.5 seconds
            let steps = (1.5 / dt).round() as usize;
            for _ in 0..steps {
                world.apply_input(
                    pid,
                    PlayerInput {
                        move_x: 1.0,
                        move_y: 0.0,
                        aim_x: 1.0,
                        aim_y: 0.0,
                        ..Default::default()
                    },
                );
                world.step(dt);
                let s = world.snapshot();
                let p = s.players.iter().find(|p| p.id == pid).unwrap();
                let prop = s.props.iter().find(|pr| pr.id == prop_id).unwrap();
                let dist = ((p.x - prop.x).powi(2) + (p.y - prop.y).powi(2)).sqrt();
                let min_allowed = PLAYER_RADIUS + prop.radius - 0.02;
                assert!(
                    dist >= min_allowed,
                    "{}: player clipped into prop! dist={} < min_allowed={} (p=({},{}), prop=({},{}), r={})",
                    label,
                    dist,
                    min_allowed,
                    p.x,
                    p.y,
                    prop.x,
                    prop.y,
                    prop.radius
                );
            }
        }
    }

    #[test]
    fn test_warm_cleanse_self_fire_cleanses_without_burning_caster() {
        let mut world = World::new_hub();
        let pid = world.add_player(
            "pyro".into(),
            "Pyro".into(),
            RobeColor::Crimson,
            WizardHat::PointedHood,
        );
        // Step into water briefly to get Wet, then step onto dry floor and cast Self-Fire (WarmCleanse)
        world.debug_teleport_player(pid, 4.5, 14.5);
        world.step(0.05);
        world.debug_teleport_player(pid, 12.0, 7.0);
        world.step(0.05);
        let pre = world.snapshot();
        let p_pre = pre.players.iter().find(|p| p.id == pid).unwrap();
        assert!(p_pre.status_wet > 0.0, "Setup: player should start Wet");
        let start_hp = p_pre.hp;

        // Cast Self-Fire ([Element::Fire], CastMode::SelfCast)
        push_and_cast(&mut world, pid, &[Element::Fire], (1.0, 0.0), CastMode::SelfCast);
        world.step(0.05);
        let post = world.snapshot();
        let p_post = post.players.iter().find(|p| p.id == pid).unwrap();
        assert_eq!(p_post.status_wet, 0.0, "WarmCleanse must cleanse Wet");
        assert_eq!(p_post.status_frozen, 0.0, "WarmCleanse must cleanse Frozen");
        assert_eq!(p_post.status_burn, 0.0, "WarmCleanse must NOT ignite the caster");

        // Advance 3.0 seconds at 20Hz and ensure caster NEVER loses HP or catches fire
        for _ in 0..60 {
            world.step(0.05);
            let s = world.snapshot();
            let p = s.players.iter().find(|p| p.id == pid).unwrap();
            assert!(
                p.hp >= start_hp - 1e-4,
                "WarmCleanse must never damage caster (hp={} < start_hp={})",
                p.hp,
                start_hp
            );
            assert_eq!(p.status_burn, 0.0, "WarmCleanse must never apply Burn to caster");
        }
    }

    #[test]
    fn test_flamethrower_while_walking_forward_never_self_burns() {
        let mut world = World::new_hub();
        let pid = world.add_player(
            "flamer".into(),
            "Flamer".into(),
            RobeColor::Crimson,
            WizardHat::PointedHood,
        );
        world.debug_teleport_player(pid, 10.0, 9.5);
        world.step(0.05);
        let start_hp = world.snapshot().players[0].hp;

        // Start channeling Fire+Shock Flamethrower and walk straight east into the cone for 1.5s!
        push_and_cast(
            &mut world,
            pid,
            &[Element::Fire, Element::Shock],
            (1.0, 0.0),
            CastMode::Forward,
        );
        for _ in 0..30 {
            world.apply_input(
                pid,
                PlayerInput {
                    move_x: 1.0,
                    move_y: 0.0,
                    aim_x: 1.0,
                    aim_y: 0.0,
                    cast_forward_down: true,
                    ..Default::default()
                },
            );
            world.step(0.05);
            let s = world.snapshot();
            let p = s.players.iter().find(|p| p.id == pid).unwrap();
            assert!(
                p.hp >= start_hp - 1e-4,
                "Flamethrower must NEVER self-burn caster while walking forward (hp={})",
                p.hp
            );
            assert_eq!(p.status_burn, 0.0, "Flamethrower must NOT set Burn on caster");
        }
    }

    #[test]
    fn test_overhauled_magicka_spell_combos_cluster_mines_turret_and_forks() {
        // 1. FF Cluster Ember Mortar bursts into 4 sub-munitions on impact
        let mut world = World::new_hub();
        let pid = world.add_player("m".into(), "Mage".into(), RobeColor::Amethyst, WizardHat::SparkCrown);
        world.debug_teleport_player(pid, 10.0, 7.0);
        let _target = world.debug_spawn_enemy(EnemyKind::TrainingDummy, 13.5, 7.0);
        push_and_cast(&mut world, pid, &[Element::Fire, Element::Fire], (1.0, 0.0), CastMode::Forward);
        let mut saw_cluster = false;
        for _ in 0..15 {
            world.step(0.05);
            let s = world.snapshot();
            if s.projectiles.len() >= 4 {
                saw_cluster = true;
                break;
            }
        }
        assert!(saw_cluster, "FF Cluster Ember Mortar must split into 4 fiery sub-munitions");

        // 2. S+F drops 3 Magma Landmines (dedicated PropKind::MagmaMine) that detonate on enemy proximity
        let mut w_mine = World::new_hub();
        let pm = w_mine.add_player("m".into(), "Miner".into(), RobeColor::Ochre, WizardHat::TinBucket);
        w_mine.debug_teleport_player(pm, 11.0, 7.0);
        push_and_cast(&mut w_mine, pm, &[Element::Shield, Element::Fire], (1.0, 0.0), CastMode::Forward);
        w_mine.step(0.05);
        let sm0 = w_mine.snapshot();
        let mine_count = sm0
            .props
            .iter()
            .filter(|p| p.kind == PropKind::MagmaMine)
            .count();
        assert_eq!(mine_count, 3, "S+F must drop 3 MagmaMine props");
        let _skel = w_mine.debug_spawn_enemy(EnemyKind::Skeleton, 12.8, 7.0);
        let mut mine_blasted = false;
        for _ in 0..10 {
            w_mine.step(0.05);
            let s = w_mine.snapshot();
            if s.events.iter().any(|e| matches!(e, SimEvent::Explosion { element: Element::Fire, .. })) {
                mine_blasted = true;
                break;
            }
        }
        assert!(mine_blasted, "Magma Landmine must detonate when enemy approaches");

        // 3. S+Z spawns Tesla Storm Turret that zaps nearby enemies with visible BeamSegments!
        let mut w_turret = World::new_hub();
        let pt = w_turret.add_player("t".into(), "Tesla".into(), RobeColor::Cobalt, WizardHat::SparkCrown);
        w_turret.debug_teleport_player(pt, 10.0, 7.0);
        let skel_id = w_turret.debug_spawn_enemy(EnemyKind::Skeleton, 14.5, 7.0);
        push_and_cast(&mut w_turret, pt, &[Element::Shield, Element::Shock], (1.0, 0.0), CastMode::Forward);
        let mut saw_turret_beam = false;
        let mut skel_damaged = false;
        for _ in 0..20 {
            w_turret.step(0.05);
            let s = w_turret.snapshot();
            if !s.beams.is_empty() {
                saw_turret_beam = true;
            }
            if s.enemies.iter().find(|e| e.id == skel_id).map(|e| e.hp < e.max_hp).unwrap_or(true) {
                skel_damaged = true;
            }
        }
        assert!(saw_turret_beam, "S+Z Tesla Storm Turret must emit visible lightning BeamSegments");
        assert!(skel_damaged, "S+Z Tesla Storm Turret must zap nearby enemies");

        // 4. ZZ Shock Beam forks secondary chain-lightning BeamSegments to nearby enemies!
        let mut w_fork = World::new_hub();
        let pf = w_fork.add_player("f".into(), "Storm".into(), RobeColor::Teal, WizardHat::SparkCrown);
        w_fork.debug_teleport_player(pf, 10.0, 7.0);
        let _e1 = w_fork.debug_spawn_enemy(EnemyKind::Skeleton, 13.5, 7.0);
        let e2 = w_fork.debug_spawn_enemy(EnemyKind::Skeleton, 14.0, 9.0);
        push_and_cast(&mut w_fork, pf, &[Element::Shock, Element::Shock], (1.0, 0.0), CastMode::Forward);
        let mut saw_fork_beam = false;
        let mut e2_hit = false;
        for _ in 0..8 {
            w_fork.apply_input(
                pf,
                PlayerInput {
                    aim_x: 1.0,
                    aim_y: 0.0,
                    cast_forward_down: true,
                    ..Default::default()
                },
            );
            w_fork.step(0.05);
            let s = w_fork.snapshot();
            if s.beams.len() >= 2 {
                saw_fork_beam = true;
            }
            if s.enemies.iter().find(|e| e.id == e2).map(|e| e.hp < e.max_hp).unwrap_or(true) {
                e2_hit = true;
            }
        }
        assert!(saw_fork_beam && e2_hit, "ZZ Shock Beam must fork secondary lightning arcs to nearby foes");
    }

    #[test]
    fn test_shield_forward_directional_force_push_solves_puzzle_i_without_blocking_monolith() {
        let seed = find_seed_with_puzzle(PuzzleTriggerKind::PressurePlate);
        let mut world = World::new_run(seed, 1);
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Crimson, WizardHat::PointedHood);

        let link = world
            .map()
            .puzzle_links
            .iter()
            .find(|l| l.trigger_kind == PuzzleTriggerKind::PressurePlate)
            .unwrap()
            .clone();
        let room = find_room_for_tile(world.map(), link.trigger_tile);

        let boulder_init = world
            .map()
            .initial_props
            .iter()
            .find(|p| {
                p.kind == PropKind::StoneBoulder
                    && p.x >= room.x as f32
                    && p.x < (room.x + room.w) as f32
                    && p.y >= room.y as f32
                    && p.y < (room.y + room.h) as f32
            })
            .expect("IceBoulder room boulder missing")
            .clone();
        let (bx, by) = (boulder_init.x, boulder_init.y);
        let dx = ((link.trigger_tile.0 as f32 + 0.5) - bx).signum();

        // Freeze the water moat between boulder and plate
        world.debug_teleport_player(p1, bx + dx * 1.0, by);
        push_and_cast(&mut world, p1, &[Element::Ice, Element::Ice], (dx, 0.0), CastMode::Forward);
        for _ in 0..22 {
            world.step(0.05);
        }

        // Stand behind boulder and cast single Shield Forward aimed straight toward plate!
        world.debug_teleport_player(p1, bx - dx * 1.2, by);
        push_and_cast(&mut world, p1, &[Element::Shield], (dx, 0.0), CastMode::Forward);
        world.step(0.05);

        let after_push = world.snapshot();
        assert!(
            !after_push
                .props
                .iter()
                .any(|p| p.kind == PropKind::ShieldMonolith),
            "Shield Forward pushing a StoneBoulder must NOT spawn a blocking ShieldMonolith in front of it"
        );
        assert!(
            after_push
                .events
                .iter()
                .any(|e| matches!(e, SimEvent::Explosion { element: Element::Shield, .. })),
            "Shield Forward force-push must emit Shield Explosion feedback"
        );

        let mut gate_opened = false;
        for _ in 0..60 {
            world.step(0.05);
            if world
                .snapshot()
                .events
                .iter()
                .any(|e| matches!(e, SimEvent::DoorOpened { .. }))
            {
                gate_opened = true;
                break;
            }
        }
        assert!(
            gate_opened,
            "Single Shield Forward force-push must slide StoneBoulder across Ice onto PressurePlate and open PortcullisClosed"
        );

        // On open floor with no movable prop in front, Shield Forward still raises a ShieldMonolith!
        world.debug_teleport_player(p1, room.x as f32 + 3.5, room.y as f32 + 9.5);
        push_and_cast(&mut world, p1, &[Element::Shield], (1.0, 0.0), CastMode::Forward);
        world.step(0.05);
        let open_snap = world.snapshot();
        assert!(
            open_snap
                .props
                .iter()
                .any(|p| p.kind == PropKind::ShieldMonolith),
            "Shield Forward on open floor must still raise a ShieldMonolith"
        );
    }

    #[test]
    fn test_puzzle_ii_glass_prism_anchored_against_bumps_snaps_back_and_use_resets() {
        let seed = find_seed_with_puzzle(PuzzleTriggerKind::BeamSensor);
        let mut world = World::new_run(seed, 1);
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Teal, WizardHat::SparkCrown);
        let link = world
            .map()
            .puzzle_links
            .iter()
            .find(|l| l.trigger_kind == PuzzleTriggerKind::BeamSensor)
            .unwrap()
            .clone();
        let room = find_room_for_tile(world.map(), link.trigger_tile);
        let prism0 = world
            .map()
            .initial_props
            .iter()
            .find(|p| {
                p.kind == PropKind::GlassPrism
                    && p.x >= room.x as f32
                    && p.x < (room.x + room.w) as f32
                    && p.y >= room.y as f32
                    && p.y < (room.y + room.h) as f32
            })
            .expect("Prism Cloister GlassPrism missing")
            .clone();
        let ped = (prism0.x, prism0.y);
        let stand_dy = if (ped.1 - room.y as f32) >= room.h as f32 * 0.5 { -1.0 } else { 1.0 };
        let aim_y = -stand_dy;

        // 1. Walking directly into the pedestal-bound GlassPrism must NOT nudge it off-axis!
        world.debug_teleport_player(p1, ped.0, ped.1 + stand_dy * 1.7);
        for _ in 0..25 {
            world.apply_input(
                p1,
                PlayerInput {
                    move_x: 0.0,
                    move_y: aim_y,
                    aim_x: 0.0,
                    aim_y,
                    ..Default::default()
                },
            );
            world.step(0.05);
        }
        let s_bump = world.snapshot();
        let prism = s_bump
            .props
            .iter()
            .find(|p| p.kind == PropKind::GlassPrism && (p.x - ped.0).abs() < 2.0 && (p.y - ped.1).abs() < 2.0)
            .expect("Prism Cloister prism missing");
        let bump_drift = ((prism.x - ped.0).powi(2) + (prism.y - ped.1).powi(2)).sqrt();
        assert!(
            bump_drift < 0.05,
            "Walking into pedestal GlassPrism must not bump it off pedestal (drift={})",
            bump_drift
        );

        // 2. Explicitly shoving it with Shield AoE moves it, then once velocity settles it
        // smoothly springs/snaps back onto pedestal center!
        world.debug_teleport_player(p1, ped.0, ped.1 + stand_dy * 1.2);
        push_and_cast(&mut world, p1, &[Element::Shield], (-1.0, 0.0), CastMode::AoE);
        world.step(0.05);
        world.debug_teleport_player(p1, ped.0, ped.1 + stand_dy * 3.5);
        for _ in 0..45 {
            world.step(0.05);
        }
        let s_snap = world.snapshot();
        let prism2 = s_snap
            .props
            .iter()
            .find(|p| p.kind == PropKind::GlassPrism && (p.x - ped.0).abs() < 2.0 && (p.y - ped.1).abs() < 2.0)
            .expect("Prism Cloister prism missing after spring-back");
        let snap_drift = ((prism2.x - ped.0).powi(2) + (prism2.y - ped.1).powi(2)).sqrt();
        assert!(
            snap_drift < 0.08,
            "Displaced pedestal GlassPrism must spring back to pedestal center (drift={})",
            snap_drift
        );

        // 3. Shattering the prism and pressing Interact (USE) within 2.5t immediately restores it!
        push_and_cast(&mut world, p1, &[Element::Fire], (0.0, aim_y), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }
        push_and_cast(&mut world, p1, &[Element::Ice], (0.0, aim_y), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }
        world.debug_teleport_player(p1, ped.0, ped.1 + stand_dy * 2.0);
        world.apply_input(
            p1,
            PlayerInput {
                actions: vec![InputAction::Interact],
                ..Default::default()
            },
        );
        world.step(0.05);
        let s_use = world.snapshot();
        assert!(
            s_use.props.iter().any(|p| {
                p.kind == PropKind::GlassPrism
                    && (p.x - ped.0).abs() < 0.05
                    && (p.y - ped.1).abs() < 0.05
            }),
            "Pressing Interact (USE) within 2.5t of PrismPedestal must immediately restore the GlassPrism"
        );
    }

    #[test]
    fn test_shoving_enemy_into_pit_kills_it_immediately() {
        let seed = find_seed_with_puzzle(PuzzleTriggerKind::BeamSensor);
        let mut world = World::new_run(seed, 1);
        let p1 = world.add_player(
            "shover-acc".into(),
            "Shover".into(),
            RobeColor::Ochre,
            WizardHat::TinBucket,
        );

        let link = world
            .map()
            .puzzle_links
            .iter()
            .find(|l| l.trigger_kind == PuzzleTriggerKind::BeamSensor)
            .unwrap()
            .clone();
        let room = find_room_for_tile(world.map(), link.trigger_tile);
        let prism = world
            .map()
            .initial_props
            .iter()
            .find(|p| {
                p.kind == PropKind::GlassPrism
                    && p.x >= room.x as f32
                    && p.x < (room.x + room.w) as f32
                    && p.y >= room.y as f32
                    && p.y < (room.y + room.h) as f32
            })
            .expect("Prism Cloister prism missing")
            .clone();
        let (px, py) = (prism.x, prism.y);
        let dir_x = ((link.trigger_tile.0 as f32 + 0.5) - px).signum();
        let stand_dy = if (py - room.y as f32) >= room.h as f32 * 0.5 { -1.0 } else { 1.0 };
        let aim_y = -stand_dy;

        // Shatter Prism so path toward Pit moat at (px + dir_x, py) is clear!
        world.debug_teleport_player(p1, px, py + stand_dy * 3.5);
        push_and_cast(&mut world, p1, &[Element::Fire], (0.0, aim_y), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }
        push_and_cast(&mut world, p1, &[Element::Ice], (0.0, aim_y), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }

        // Spawn Skeleton right before Pit moat, stand behind it, and Shield+Cast into Pit!
        let skel_id = world.debug_spawn_enemy(EnemyKind::Skeleton, px - dir_x * 0.2, py);
        world.debug_teleport_player(p1, px - dir_x * 2.3, py);
        push_and_cast(&mut world, p1, &[Element::Shield], (dir_x, 0.0), CastMode::Forward);

        let mut died = false;
        let mut saw_abyss_text = false;
        for _ in 0..20 {
            world.step(0.05);
            let s = world.snapshot();
            if s.floating_texts.iter().any(|t| t.text == "ABYSS!") {
                saw_abyss_text = true;
            }
            if !s.enemies.iter().any(|e| e.id == skel_id) {
                died = true;
                break;
            }
        }
        assert!(died, "Shoving Skeleton into a Pit must kill it immediately");
        assert!(saw_abyss_text, "Falling into a Pit must emit ABYSS! floating text");
        let s_end = world.snapshot();
        assert!(
            !s_end.props.iter().any(|p| {
                p.kind == PropKind::BonePile
                    && (p.x - (px + dir_x * 1.0)).abs() < 2.0
                    && (p.y - py).abs() < 1.0
            }),
            "Skeleton falling into a Pit must NOT drop a BonePile"
        );
        let deltas = world.drain_stat_deltas();
        assert!(
            deltas.iter().any(|d| d.account_id == "shover-acc" && d.kills >= 1),
            "Pit kill must credit the player who shoved the enemy"
        );
    }

    #[test]
    fn test_prism_cloister_rejects_direct_unrefracted_beam_and_accepts_refracted() {
        let seed = find_seed_with_puzzle(PuzzleTriggerKind::BeamSensor);
        let mut world = World::new_run(seed, 1);
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Teal, WizardHat::SparkCrown);

        let link = world
            .map()
            .puzzle_links
            .iter()
            .find(|l| l.trigger_kind == PuzzleTriggerKind::BeamSensor)
            .unwrap()
            .clone();
        let room = find_room_for_tile(world.map(), link.trigger_tile);
        let (gx, gy) = link.gate_tiles[0];
        let prism = world
            .map()
            .initial_props
            .iter()
            .find(|p| {
                p.kind == PropKind::GlassPrism
                    && p.x >= room.x as f32
                    && p.x < (room.x + room.w) as f32
                    && p.y >= room.y as f32
                    && p.y < (room.y + room.h) as f32
            })
            .expect("Prism Cloister prism missing")
            .clone();
        let (px, py) = (prism.x, prism.y);
        let dir_x = ((link.trigger_tile.0 as f32 + 0.5) - px).signum();
        let stand_dy = if (py - room.y as f32) >= room.h as f32 * 0.5 { -1.0 } else { 1.0 };
        let aim_y = -stand_dy;

        // Shatter the GlassPrism so a straight shot hits BeamSensor directly!
        world.debug_teleport_player(p1, px, py + stand_dy * 3.5);
        push_and_cast(&mut world, p1, &[Element::Fire], (0.0, aim_y), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }
        push_and_cast(&mut world, p1, &[Element::Ice], (0.0, aim_y), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }

        // Fire a DIRECT unrefracted ShockBeam straight into BeamSensor
        world.debug_teleport_player(p1, px - dir_x * 2.0, py);
        push_and_cast(&mut world, p1, &[Element::Shock], (dir_x, 0.0), CastMode::Forward);
        for _ in 0..8 {
            world.apply_input(
                p1,
                PlayerInput {
                    aim_x: dir_x,
                    aim_y: 0.0,
                    cast_forward_down: true,
                    ..Default::default()
                },
            );
            world.step(0.05);
        }
        let s_direct = world.snapshot();
        assert_eq!(
            s_direct.map.tiles[gy as usize * s_direct.map.width as usize + gx as usize],
            TileKind::PortcullisClosed,
            "Direct unrefracted beam MUST NOT unlock Prism Cloister BeamSensor"
        );

        // Stop channeling, restore the prism via USE, and fire a REFRACTED beam perpendicularly!
        world.apply_input(
            p1,
            PlayerInput {
                aim_x: 0.0,
                aim_y,
                cast_forward_down: false,
                actions: vec![InputAction::Interact],
                ..Default::default()
            },
        );
        world.step(0.05);
        world.debug_teleport_player(p1, px, py + stand_dy * 3.5);
        push_and_cast(&mut world, p1, &[Element::Shock], (0.0, aim_y), CastMode::Forward);
        for _ in 0..6 {
            world.apply_input(
                p1,
                PlayerInput {
                    aim_x: 0.0,
                    aim_y,
                    cast_forward_down: true,
                    ..Default::default()
                },
            );
            world.step(0.05);
        }
        let s_refracted = world.snapshot();
        assert_eq!(
            s_refracted.map.tiles[gy as usize * s_refracted.map.width as usize + gx as usize],
            TileKind::PortcullisOpen,
            "Refracted beam through GlassPrism MUST unlock Prism Cloister BeamSensor"
        );
    }

    #[test]
    fn test_line_of_sight_blocks_goblin_throw_necro_raise_and_meteor_through_wall() {
        let mut world = World::new_hub();
        world.debug_clear_enemies();
        let p1 = world.add_player("los".into(), "LOS".into(), RobeColor::Crimson, WizardHat::PointedHood);

        // Place a solid horizontal wall at y = 10, x = 8..=16
        for x in 8..=16 {
            world.debug_set_tile(x, 10, TileKind::Wall);
        }

        // 1. Meteor aimed south from (12.5, 8.0) MUST stop in front of wall y = 10, never landing past y = 10.0!
        world.debug_teleport_player(p1, 12.5, 8.0);
        push_and_cast(
            &mut world,
            p1,
            &[Element::Fire, Element::Fire, Element::Shock],
            (0.0, 1.0),
            CastMode::Forward,
        );
        world.step(0.05);
        let s_met = world.snapshot();
        let meteor = s_met
            .projectiles
            .iter()
            .find(|pr| pr.kind == ProjectileKind::MeteorShadow)
            .expect("MeteorShadow should exist");
        assert!(
            meteor.y < 10.0,
            "Meteor must stop before solid wall y=10 (got y={})",
            meteor.y
        );

        // 2. OilGoblin & Necromancer on south side of wall y=10 vs player & BonePile on north side -> no LOS!
        let mut w_mob = World::new_hub();
        w_mob.debug_clear_enemies();
        for x in 1..25 {
            w_mob.debug_set_tile(x, 10, TileKind::Wall);
        }
        let p2 = w_mob.add_player("los2".into(), "LOS2".into(), RobeColor::Teal, WizardHat::PointedHood);
        w_mob.debug_teleport_player(p2, 12.5, 8.0);
        let _gob = w_mob.debug_spawn_enemy(EnemyKind::OilGoblin, 12.5, 12.0);
        let necro_id = w_mob.debug_spawn_enemy(EnemyKind::Necromancer, 13.5, 12.0);
        let _bone = w_mob.debug_spawn_prop(PropKind::BonePile, 13.5, 8.0);

        for _ in 0..30 {
            w_mob.step(0.05);
            let s = w_mob.snapshot();
            assert!(
                !s.projectiles.iter().any(|pr| pr.kind == ProjectileKind::OilPot),
                "OilGoblin must not throw OilPot without line-of-sight through wall"
            );
            let necro = s.enemies.iter().find(|e| e.id == necro_id).unwrap();
            assert!(
                necro.channeling_raise.is_none(),
                "Necromancer must not channel raise on BonePile behind a solid wall"
            );
        }
    }

    #[test]
    fn test_overlay_clear_and_repaint_same_tick_no_double_decay() {
        let mut world = World::new_hub();
        let pid = world.add_player("ov".into(), "OV".into(), RobeColor::Crimson, WizardHat::PointedHood);
        world.debug_teleport_player(pid, 12.5, 7.5);

        // Paint Ice under player with SelfFreeze (12s ttl), then WarmCleanse clears Ice to None,
        // then Ice Nova repaints Ice (14s ttl) — all in ONE tick!
        world.apply_input(
            pid,
            PlayerInput {
                aim_x: 1.0,
                aim_y: 0.0,
                actions: vec![
                    InputAction::Push(Element::Ice),
                    InputAction::Cast(CastMode::SelfCast),
                    InputAction::Push(Element::Fire),
                    InputAction::Cast(CastMode::SelfCast),
                    InputAction::Push(Element::Ice),
                    InputAction::Cast(CastMode::AoE),
                ],
                ..Default::default()
            },
        );
        // Step 11 seconds (220 ticks at 0.05s). With double decay (2x rate), a 14s Ice tile would expire at 7s!
        for _ in 0..220 {
            world.step(0.05);
        }
        let s = world.snapshot();
        let ov = s.map.overlays[7 * s.map.width as usize + 12];
        assert_eq!(
            ov,
            TileOverlayKind::Ice,
            "Repainting a cleared overlay in the same tick must NOT double-decay (should survive 11s of 14s TTL)"
        );
    }

    #[test]
    fn test_anim_frame_never_freezes_and_lich_raises_bones_with_sabotage() {
        // 1. Animation frame keeps cycling past 60s of continuous walking (never saturates u8 at 255!)
        let mut w_anim = World::new_hub();
        let pid = w_anim.add_player("walk".into(), "Walk".into(), RobeColor::Teal, WizardHat::PointedHood);
        w_anim.debug_teleport_player(pid, 12.0, 9.5);
        for tick in 0..1200 {
            let dir_x = if (tick / 20) % 2 == 0 { 1.0 } else { -1.0 };
            w_anim.apply_input(
                pid,
                PlayerInput {
                    move_x: dir_x,
                    move_y: 0.0,
                    ..Default::default()
                },
            );
            w_anim.step(0.05);
        }
        let mut seen_frames = HashSet::new();
        for _ in 0..24 {
            w_anim.apply_input(
                pid,
                PlayerInput {
                    move_x: 1.0,
                    move_y: 0.0,
                    ..Default::default()
                },
            );
            w_anim.step(0.05);
            let s = w_anim.snapshot();
            seen_frames.insert(s.players[0].anim_frame);
        }
        assert!(
            seen_frames.len() >= 3,
            "Player anim_frame must keep cycling smoothly after 60s (saw {:?})",
            seen_frames
        );

        // 2. Reliquary Lich channels raise on a nearby BonePile and suffers Ritual Sabotage when cremated!
        let mut w_lich = World::new_run(777, 1);
        let p1 = w_lich.add_player("sab".into(), "Sab".into(), RobeColor::Crimson, WizardHat::SparkCrown);
        let boss_room = w_lich
            .map()
            .rooms
            .iter()
            .find(|r| Some(r.id) == w_lich.map().boss_room_id)
            .unwrap()
            .clone();
        let (bx0, by0) = (boss_room.x as f32, boss_room.y as f32);
        w_lich.debug_teleport_player(p1, bx0 + 15.5, by0 + 6.0);
        let _bone = w_lich.debug_spawn_prop(PropKind::BonePile, bx0 + 10.5, by0 + 6.0);

        let mut target_bone_id = None;
        for _ in 0..105 {
            w_lich.step(0.05);
            let s = w_lich.snapshot();
            if let Some(lich) = s.enemies.iter().find(|e| e.kind == EnemyKind::ReliquaryLich) {
                if let Some(bid) = lich.channeling_raise {
                    target_bone_id = Some(bid);
                    break;
                }
            }
        }
        let target_bone_id =
            target_bone_id.expect("Reliquary Lich must begin channeling raise on nearby BonePile");
        let ro = w_lich.snapshot_readonly();
        let hp_before = ro
            .enemies
            .iter()
            .find(|e| e.kind == EnemyKind::ReliquaryLich)
            .unwrap()
            .hp;
        let bone_prop = ro
            .props
            .iter()
            .find(|p| p.id == target_bone_id)
            .expect("Targeted BonePile must exist");
        // Position right beside the targeted BonePile and cremate it mid-chant with a Fireball!
        let fire_x = if bone_prop.x + 1.4 < bx0 + 16.5 {
            bone_prop.x + 1.4
        } else {
            bone_prop.x - 1.4
        };
        let aim_x = if bone_prop.x > fire_x { 1.0 } else { -1.0 };
        w_lich.debug_teleport_player(p1, fire_x, bone_prop.y);
        push_and_cast(&mut w_lich, p1, &[Element::Fire], (aim_x, 0.0), CastMode::Forward);
        let mut sabotaged = false;
        for _ in 0..20 {
            w_lich.step(0.05);
            let s = w_lich.snapshot();
            if s.events.iter().any(|e| matches!(e, SimEvent::BoneCremate { sabotage: true, .. })) {
                sabotaged = true;
                break;
            }
        }
        assert!(sabotaged, "Cremating Lich's targeted BonePile must trigger Ritual Sabotage");
        let hp_after = w_lich
            .snapshot_readonly()
            .enemies
            .iter()
            .find(|e| e.kind == EnemyKind::ReliquaryLich)
            .unwrap()
            .hp;
        assert!(
            hp_after <= hp_before - 50.0,
            "Ritual Sabotage must blast Reliquary Lich for bonus damage (before={}, after={})",
            hp_before,
            hp_after
        );
    }

    #[test]
    fn test_enemy_separation_fans_out_five_stacked_skeletons() {
        let mut world = World::new_hub();
        world.debug_clear_enemies();
        let pid = world.add_player("sep".into(), "Sep".into(), RobeColor::Teal, WizardHat::PointedHood);
        // Place player on open floor far enough not to get killed while skeletons fan out
        world.debug_teleport_player(pid, 7.5, 9.5);

        let mut ids = Vec::new();
        for _ in 0..5 {
            ids.push(world.debug_spawn_enemy(EnemyKind::Skeleton, 15.5, 9.5));
        }

        // Step 1.0s at 20Hz
        for _ in 0..20 {
            world.step(0.05);
        }

        let snap = world.snapshot();
        let skels: Vec<_> = ids
            .iter()
            .map(|&id| snap.enemies.iter().find(|e| e.id == id).expect("Skeleton alive"))
            .collect();

        for i in 0..skels.len() {
            for j in (i + 1)..skels.len() {
                let d = ((skels[i].x - skels[j].x).powi(2) + (skels[i].y - skels[j].y).powi(2)).sqrt();
                assert!(
                    d >= 0.72,
                    "5 stacked Skeletons must separate cleanly within 1s (pair {},{} dist={})",
                    i,
                    j,
                    d
                );
            }
        }
    }

    #[test]
    fn test_flow_field_navigates_skeleton_around_l_shaped_wall() {
        let mut world = World::new_hub();
        world.debug_clear_enemies();
        let pid = world.add_player("nav".into(), "Nav".into(), RobeColor::Crimson, WizardHat::PointedHood);

        // Build an L-shaped wall blocking direct east/north movement:
        // vertical wall at x = 13, y = 5..=11, plus horizontal top bar at x = 9..=13, y = 5.
        for y in 5..=11 {
            world.debug_set_tile(13, y, TileKind::Wall);
        }
        for x in 9..=13 {
            world.debug_set_tile(x, 5, TileKind::Wall);
        }

        // Place Skeleton inside the L-pocket at (11.5, 8.5) and player across the wall at (16.5, 8.5).
        // Direct line is blocked; flow_walkers must guide it SOUTH around y = 12, then EAST and NORTH!
        world.debug_teleport_player(pid, 16.5, 8.5);
        let skel_id = world.debug_spawn_enemy(EnemyKind::Skeleton, 11.5, 8.5);

        let mut cleared_wall = false;
        let mut min_dist = f32::MAX;
        for _ in 0..140 {
            world.step(0.05); // up to 7.0s
            let s = world.snapshot();
            if let Some(sk) = s.enemies.iter().find(|e| e.id == skel_id) {
                if sk.x > 13.4 {
                    cleared_wall = true;
                }
                let d = ((sk.x - 16.5).powi(2) + (sk.y - 8.5).powi(2)).sqrt();
                if d < min_dist {
                    min_dist = d;
                }
            }
        }
        assert!(
            cleared_wall,
            "Skeleton behind L-shaped wall must navigate around the corner via flow_walkers"
        );
        assert!(
            min_dist < 2.2,
            "Skeleton should close in on player after rounding L-shaped wall (min_dist={})",
            min_dist
        );
    }

    #[test]
    fn test_dread_knight_facing_rotates_gradually_for_flanking() {
        let mut world = World::new_hub();
        world.debug_clear_enemies();
        let pid = world.add_player("flank".into(), "Flank".into(), RobeColor::Amethyst, WizardHat::SparkCrown);

        // DreadKnight starts facing West (-1, 0); place player directly behind it to the East!
        let dk_id = world.debug_spawn_enemy(EnemyKind::DreadKnight, 12.5, 9.5);
        world.debug_teleport_player(pid, 16.5, 9.5);

        // After 1 tick (0.05s), facing should rotate by at most ~0.12 rad — MUST NOT snap 180 deg!
        world.step(0.05);
        let s1 = world.snapshot();
        let dk1 = s1.enemies.iter().find(|e| e.id == dk_id).unwrap();
        assert!(
            dk1.facing_x < -0.85,
            "DreadKnight must NOT snap 180° in 1 tick (facing=({}, {}))",
            dk1.facing_x,
            dk1.facing_y
        );

        // After 0.5s total (~1.2 rad turn), still mid-turn (flankable window!)
        for _ in 0..9 {
            world.step(0.05);
        }
        let s_mid = world.snapshot();
        let dk_mid = s_mid.enemies.iter().find(|e| e.id == dk_id).unwrap();
        assert!(
            dk_mid.facing_x < 0.5,
            "DreadKnight should still be turning at 0.5s so wizards can flank (facing=({}, {}))",
            dk_mid.facing_x,
            dk_mid.facing_y
        );

        // After 1.5s total (> pi / 2.4 = 1.31s), DreadKnight finishes turning to face East (+1, 0)
        for _ in 0..22 {
            world.step(0.05);
        }
        let s_end = world.snapshot();
        let dk_end = s_end.enemies.iter().find(|e| e.id == dk_id).unwrap();
        assert!(
            dk_end.facing_x > 0.9,
            "DreadKnight must finish turning toward player within ~1.5s (facing=({}, {}))",
            dk_end.facing_x,
            dk_end.facing_y
        );
    }

    #[test]
    fn test_magma_mine_behavior_lock_proximity_and_fire_detonation() {
        // Part A: Proximity detonation deals Fire AoE damage, paints Fire overlay, and consumes the mine
        let mut w_prox = World::new_hub();
        w_prox.debug_clear_enemies();
        let p1 = w_prox.add_player("m1".into(), "Pyro".into(), RobeColor::Ochre, WizardHat::TinBucket);
        w_prox.debug_teleport_player(p1, 10.0, 8.5);
        push_and_cast(&mut w_prox, p1, &[Element::Shield, Element::Fire], (1.0, 0.0), CastMode::Forward);
        w_prox.step(0.05);

        let s0 = w_prox.snapshot();
        let mines0: Vec<_> = s0
            .props
            .iter()
            .filter(|p| p.kind == PropKind::MagmaMine)
            .collect();
        assert_eq!(mines0.len(), 3, "S+F must spawn 3 PropKind::MagmaMine");
        assert!(
            !s0.props.iter().any(|p| p.kind == PropKind::ShieldMonolith),
            "S+F must NOT overload PropKind::ShieldMonolith"
        );
        let m0 = (mines0[0].x, mines0[0].y);

        // Spawn a DreadKnight right beside mine 0 so proximity triggers it
        let dk_id = w_prox.debug_spawn_enemy(EnemyKind::DreadKnight, m0.0 + 0.9, m0.1);
        let mut saw_explosion = false;
        let mut saw_blast_text = false;
        for _ in 0..8 {
            w_prox.step(0.05);
            let s = w_prox.snapshot();
            if s.events
                .iter()
                .any(|e| matches!(e, SimEvent::Explosion { element: Element::Fire, radius, .. } if *radius >= 2.5))
            {
                saw_explosion = true;
            }
            if s.floating_texts.iter().any(|t| t.text == "MAGMA BLAST!") {
                saw_blast_text = true;
            }
        }
        let s1 = w_prox.snapshot();
        assert!(saw_explosion, "Magma Mine proximity must trigger Fire Explosion");
        assert!(saw_blast_text, "Magma Mine detonation must emit MAGMA BLAST! floating text");
        let dk_damaged = s1
            .enemies
            .iter()
            .find(|e| e.id == dk_id)
            .map(|e| e.hp < e.max_hp - 30.0)
            .unwrap_or(true);
        assert!(dk_damaged, "Magma Mine detonation must deal heavy Fire damage to nearby enemy");
        let fire_tile = s1.map.overlays[m0.1.floor() as usize * s1.map.width as usize + m0.0.floor() as usize];
        assert_eq!(fire_tile, TileOverlayKind::Fire, "Magma Mine detonation must paint Fire overlay");
        let remaining_mines = s1
            .props
            .iter()
            .filter(|p| p.kind == PropKind::MagmaMine)
            .count();
        assert!(remaining_mines < 3, "Detonated Magma Mine must be consumed");

        // Part B: Direct Fireball hit detonates a Magma Mine early even with no enemies nearby
        let mut w_fire = World::new_hub();
        w_fire.debug_clear_enemies();
        let p2 = w_fire.add_player("m2".into(), "Ignite".into(), RobeColor::Crimson, WizardHat::PointedHood);
        w_fire.debug_teleport_player(p2, 10.0, 8.5);
        push_and_cast(&mut w_fire, p2, &[Element::Shield, Element::Fire], (1.0, 0.0), CastMode::Forward);
        w_fire.step(0.05);
        let sf0 = w_fire.snapshot();
        let target_mine = sf0
            .props
            .iter()
            .find(|p| p.kind == PropKind::MagmaMine)
            .expect("S+F must spawn PropKind::MagmaMine");
        let (mx, my) = (target_mine.x, target_mine.y);
        w_fire.debug_teleport_player(p2, mx - 2.2, my);
        push_and_cast(&mut w_fire, p2, &[Element::Fire], (1.0, 0.0), CastMode::Forward);

        let mut detonated_by_fire = false;
        for _ in 0..16 {
            w_fire.step(0.05);
            let s = w_fire.snapshot();
            if s.floating_texts.iter().any(|t| t.text == "MAGMA BLAST!") {
                detonated_by_fire = true;
                break;
            }
        }
        assert!(detonated_by_fire, "Fireball hitting a Magma Mine must detonate it");
    }

    #[test]
    fn test_tesla_storm_turret_behavior_lock_zaps_chains_wet_and_expires() {
        let mut world = World::new_hub();
        world.debug_clear_enemies();
        let pid = world.add_player("t1".into(), "Tesla".into(), RobeColor::Cobalt, WizardHat::SparkCrown);
        world.debug_teleport_player(pid, 10.0, 8.5);

        // Place a water tile under enemy 1 so it becomes Wet and triggers chain lightning to enemy 2!
        world.debug_set_tile(14, 8, TileKind::Water);
        let e1 = world.debug_spawn_enemy(EnemyKind::DreadKnight, 14.5, 8.5);
        let e2 = world.debug_spawn_enemy(EnemyKind::DreadKnight, 17.2, 8.5);

        // Cast S+Z Forward -> spawns dedicated PropKind::TeslaTurret
        push_and_cast(&mut world, pid, &[Element::Shield, Element::Shock], (1.0, 0.0), CastMode::Forward);
        world.step(0.05);
        let s0 = world.snapshot();
        let turret0 = s0
            .props
            .iter()
            .find(|p| p.kind == PropKind::TeslaTurret)
            .expect("S+Z Forward must spawn PropKind::TeslaTurret");
        assert!(
            !s0.props.iter().any(|p| p.kind == PropKind::ShieldMonolith),
            "S+Z Forward must NOT overload PropKind::ShieldMonolith"
        );
        let turret_id = turret0.id;
        let angle0 = turret0.angle;

        let mut saw_shock_beams = 0usize;
        let mut angle_rotated = false;
        for _ in 0..24 {
            world.step(0.05);
            let s = world.snapshot();
            saw_shock_beams += s
                .beams
                .iter()
                .filter(|b| b.kind == wizzed_proto::ChannelKind::ShockBeam)
                .count();
            if let Some(t) = s.props.iter().find(|p| p.id == turret_id) {
                if (t.angle - angle0).abs() > 0.1 {
                    angle_rotated = true;
                }
            }
        }
        let s_mid = world.snapshot();
        let e1_dmg = s_mid
            .enemies
            .iter()
            .find(|e| e.id == e1)
            .map(|e| e.hp < e.max_hp)
            .unwrap_or(true);
        let e2_dmg = s_mid
            .enemies
            .iter()
            .find(|e| e.id == e2)
            .map(|e| e.hp < e.max_hp)
            .unwrap_or(true);
        assert!(saw_shock_beams >= 2, "Tesla Storm Turret must emit ShockBeam arcs (saw {})", saw_shock_beams);
        assert!(angle_rotated, "Tesla Storm Turret must rotate while active");
        assert!(e1_dmg, "Tesla Storm Turret must zap primary enemy in range");
        assert!(e2_dmg, "Tesla Storm Turret hitting a Wet foe must chain lightning to nearby enemy");

        // Advance past turret TTL (~14s) and verify it expires cleanly
        for _ in 0..290 {
            world.step(0.05);
        }
        let s_end = world.snapshot();
        assert!(
            !s_end.props.iter().any(|p| p.id == turret_id),
            "Tesla Storm Turret must expire cleanly after its TTL"
        );
    }

    #[test]
    fn test_cast_heal_restores_hp_enforces_cooldown_and_heals_nearby_ally() {
        let mut world = World::new_hub();
        world.debug_clear_enemies();
        let p1 = world.add_player("h1".into(), "Healer".into(), RobeColor::Emerald, WizardHat::PointedHood);
        let p2 = world.add_player("h2".into(), "NearAlly".into(), RobeColor::Cobalt, WizardHat::TinBucket);
        let p3 = world.add_player("h3".into(), "FarAlly".into(), RobeColor::Crimson, WizardHat::SparkCrown);

        world.debug_teleport_player(p1, 10.0, 9.0);
        world.debug_teleport_player(p2, 11.8, 9.0); // within 2.6t
        world.debug_teleport_player(p3, 16.5, 9.0); // outside 2.6t
        world.debug_set_player_hp(p1, 40.0);
        world.debug_set_player_hp(p2, 50.0);
        world.debug_set_player_hp(p3, 50.0);

        // 1. 1-tap InputAction::CastHeal heals p1 (+38), p2 (+25), leaves p3 untouched, sets 4.5s CD
        world.apply_input(
            p1,
            PlayerInput {
                actions: vec![InputAction::CastHeal],
                ..Default::default()
            },
        );
        world.step(0.05);
        let s1 = world.snapshot();
        let sp1 = s1.players.iter().find(|p| p.id == p1).unwrap();
        let sp2 = s1.players.iter().find(|p| p.id == p2).unwrap();
        let sp3 = s1.players.iter().find(|p| p.id == p3).unwrap();
        assert!((sp1.hp - 78.0).abs() < 0.1, "p1 should heal +38 HP (got {})", sp1.hp);
        assert!((sp2.hp - 75.0).abs() < 0.1, "nearby ally should heal +25 HP (got {})", sp2.hp);
        assert!((sp3.hp - 50.0).abs() < 0.1, "far ally must not be healed (got {})", sp3.hp);
        assert!(sp1.heal_cd > 4.0, "heal_cd must be set to 4.5s (got {})", sp1.heal_cd);
        assert_eq!(sp1.heal_max_cd, 4.5);
        assert!(s1.floating_texts.iter().any(|t| t.text == "+38 HP!"));

        // 2. Trying CastHeal again while on cooldown must do nothing
        world.debug_set_player_hp(p1, 40.0);
        world.apply_input(
            p1,
            PlayerInput {
                actions: vec![InputAction::CastHeal],
                ..Default::default()
            },
        );
        world.step(0.05);
        let s2 = world.snapshot();
        assert!(
            (s2.players.iter().find(|p| p.id == p1).unwrap().hp - 40.0).abs() < 0.1,
            "CastHeal must respect cooldown"
        );

        // 3. After cooldown expires (4.5s), empty-queue Cast(SelfCast) also triggers MEND heal!
        for _ in 0..92 {
            world.step(0.05);
        }
        world.apply_input(
            p1,
            PlayerInput {
                actions: vec![InputAction::Cast(CastMode::SelfCast)],
                ..Default::default()
            },
        );
        world.step(0.05);
        let s3 = world.snapshot();
        let sp1_end = s3.players.iter().find(|p| p.id == p1).unwrap();
        assert!(
            (sp1_end.hp - 78.0).abs() < 0.1,
            "Empty-queue SelfCast must also cast MEND heal (got hp={})",
            sp1_end.hp
        );
    }

    #[test]
    fn test_player_enemy_separation_melee_windup_and_post_hit_iframes() {
        // Part A: Mass-weighted separation pushes overlapping enemy out of player's hitbox
        let mut world = World::new_hub();
        world.debug_clear_enemies();
        let pid = world.add_player("kite".into(), "Kiter".into(), RobeColor::Teal, WizardHat::PointedHood);
        world.debug_teleport_player(pid, 12.5, 9.5);
        let skel_id = world.debug_spawn_enemy(EnemyKind::Skeleton, 12.55, 9.5);

        world.step(0.05);
        let s_sep = world.snapshot();
        let p = s_sep.players.iter().find(|p| p.id == pid).unwrap();
        let e = s_sep.enemies.iter().find(|e| e.id == skel_id).unwrap();
        let sep_dist = ((p.x - e.x).powi(2) + (p.y - e.y).powi(2)).sqrt();
        assert!(
            sep_dist >= 0.36 + e.radius - 0.03,
            "Player and Skeleton must separate cleanly without overlapping hitboxes (dist={})",
            sep_dist
        );

        // Part B: Telegraphed 0.38s melee windup lets a kiting player dodge the swing completely!
        let mut w_dodge = World::new_hub();
        w_dodge.debug_clear_enemies();
        let pd = w_dodge.add_player("dodge".into(), "Dodger".into(), RobeColor::Cobalt, WizardHat::PointedHood);
        w_dodge.debug_teleport_player(pd, 12.5, 9.5);
        let sid = w_dodge.debug_spawn_enemy(EnemyKind::Skeleton, 13.4, 9.5);

        // Let initial attack_cd (0.6s) expire and observe melee_windup ramping up BEFORE any HP loss
        let mut saw_windup = false;
        for _ in 0..16 {
            w_dodge.step(0.05);
            let s = w_dodge.snapshot();
            let sk = s.enemies.iter().find(|e| e.id == sid).unwrap();
            let pl = s.players.iter().find(|p| p.id == pd).unwrap();
            if sk.melee_windup > 0.05 {
                saw_windup = true;
                assert!(
                    (pl.hp - 100.0).abs() < 0.1,
                    "Player must not take damage while melee_windup is still telegraphing"
                );
                break;
            }
        }
        assert!(saw_windup, "Skeleton must telegraph melee_windup before dealing melee damage");

        // Now kite away before windup completes -> swing must whiff cleanly!
        w_dodge.debug_teleport_player(pd, 9.0, 9.5);
        for _ in 0..10 {
            w_dodge.step(0.05);
        }
        let s_whiff = w_dodge.snapshot();
        assert!(
            (s_whiff.players.iter().find(|p| p.id == pd).unwrap().hp - 100.0).abs() < 0.1,
            "Kiting out of range during melee_windup must dodge the swing"
        );

        // Part C: 3 surrounding Skeletons trigger post-hit i-frames so player takes ONLY 1 hit, not 3!
        let mut w_if = World::new_hub();
        w_if.debug_clear_enemies();
        let pi = w_if.add_player("if".into(), "Survivor".into(), RobeColor::Crimson, WizardHat::PointedHood);
        w_if.debug_teleport_player(pi, 12.5, 9.5);
        w_if.debug_spawn_enemy(EnemyKind::Skeleton, 13.4, 9.5);
        w_if.debug_spawn_enemy(EnemyKind::Skeleton, 11.6, 9.5);
        w_if.debug_spawn_enemy(EnemyKind::Skeleton, 12.5, 10.4);

        let mut saw_invuln = false;
        for _ in 0..24 {
            w_if.step(0.05);
            let s = w_if.snapshot();
            let pl = s.players.iter().find(|p| p.id == pi).unwrap();
            if pl.invuln_timer > 0.2 {
                saw_invuln = true;
                // Only 1 Skeleton hit (12 dmg -> 88 HP) allowed inside the 0.55s i-frame window!
                assert!(
                    pl.hp >= 85.0,
                    "Post-hit i-frames must prevent simultaneous multi-mob shred (hp={})",
                    pl.hp
                );
                break;
            }
        }
        assert!(saw_invuln, "Melee hit must grant 0.55s post-hit invuln_timer");
    }

    #[test]
    fn test_aoe_reaches_blocks_explosions_and_overlays_through_walls() {
        let mut world = World::new_hub();
        world.debug_clear_enemies();
        // Solid dividing wall at x = 12 across the whole Hub
        for y in 1..17 {
            world.debug_set_tile(12, y, TileKind::Wall);
        }
        let pid = world.add_player("wall".into(), "Wall".into(), RobeColor::Crimson, WizardHat::PointedHood);
        world.debug_teleport_player(pid, 10.8, 9.5);
        let skel_behind = world.debug_spawn_enemy(EnemyKind::Skeleton, 13.3, 9.5);
        let cask_behind = world.debug_spawn_prop(PropKind::OilCask, 13.4, 10.2);

        // Cast massive FFF Fire Nova (radius 4.25) on west side of wall x=12
        push_and_cast(&mut world, pid, &[Element::Fire, Element::Fire, Element::Fire], (1.0, 0.0), CastMode::AoE);
        for _ in 0..6 {
            world.step(0.05);
        }

        let s = world.snapshot();
        let sk = s.enemies.iter().find(|e| e.id == skel_behind).expect("Skeleton behind wall must survive");
        assert!(
            (sk.hp - sk.max_hp).abs() < 0.01,
            "Fire Nova must NOT damage enemy through solid wall (hp={}/{})",
            sk.hp,
            sk.max_hp
        );
        assert!(
            s.props.iter().any(|p| p.id == cask_behind),
            "Fire Nova must NOT ignite OilCask through solid wall"
        );
        let ov_behind = s.map.overlays[9 * s.map.width as usize + 13];
        assert_eq!(
            ov_behind,
            TileOverlayKind::None,
            "paint_overlay_circle must NOT bleed Fire overlay through solid wall"
        );
    }

    #[test]
    fn test_boulder_crush_armor_break_and_staggered_oil_cask_chain_blast() {
        // Part A: StoneBoulder crushes DreadKnight for velocity-squared damage + "CRUSHED!" + breaks frontal armor
        let mut world = World::new_hub();
        world.debug_clear_enemies();
        let pid = world.add_player("bowl".into(), "Crusher".into(), RobeColor::Ochre, WizardHat::TinBucket);
        // Freeze lane along y = 9.5
        world.debug_teleport_player(pid, 9.0, 9.5);
        push_and_cast(&mut world, pid, &[Element::Ice, Element::Ice], (1.0, 0.0), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }
        let _bid = world.debug_spawn_prop(PropKind::StoneBoulder, 11.0, 9.5);
        let dk_id = world.debug_spawn_enemy(EnemyKind::DreadKnight, 13.6, 9.5);
        world.debug_teleport_player(pid, 9.9, 9.5);
        push_and_cast(&mut world, pid, &[Element::Shield, Element::Shield], (1.0, 0.0), CastMode::AoE);

        let mut saw_crushed = false;
        for _ in 0..20 {
            world.step(0.05);
            let s = world.snapshot();
            if s.floating_texts.iter().any(|t| t.text == "CRUSHED!") {
                saw_crushed = true;
                break;
            }
        }
        assert!(saw_crushed, "Fast StoneBoulder must emit CRUSHED! on enemy impact");
        let s_crush = world.snapshot();
        let dk = s_crush.enemies.iter().find(|e| e.id == dk_id).expect("DreadKnight alive after 1 crush");
        let dmg_dealt = dk.max_hp - dk.hp;
        assert!(
            (30.0..=85.0).contains(&dmg_dealt),
            "Boulder velocity-squared crush damage should be in 30..=80 (+chip) (got {})",
            dmg_dealt
        );

        // Part B: Staggered 0.12s Oil Cask chain-detonation (second cask pops AFTER first cask, not same tick!)
        let mut w_cask = World::new_hub();
        w_cask.debug_clear_enemies();
        let pc = w_cask.add_player("pyro".into(), "Pyro".into(), RobeColor::Crimson, WizardHat::PointedHood);
        let c1 = w_cask.debug_spawn_prop(PropKind::OilCask, 12.5, 9.5);
        let c2 = w_cask.debug_spawn_prop(PropKind::OilCask, 14.5, 9.5);
        w_cask.debug_teleport_player(pc, 10.0, 9.5);
        push_and_cast(&mut w_cask, pc, &[Element::Fire], (1.0, 0.0), CastMode::Forward);

        let mut c1_popped_tick: Option<usize> = None;
        let mut c2_popped_tick: Option<usize> = None;
        let mut barrel_blasts = 0usize;
        for tick in 0..25 {
            w_cask.step(0.05);
            let s = w_cask.snapshot();
            barrel_blasts += s.floating_texts.iter().filter(|t| t.text == "BARREL BLAST!").count();
            if c1_popped_tick.is_none() && !s.props.iter().any(|p| p.id == c1) {
                c1_popped_tick = Some(tick);
            }
            if c2_popped_tick.is_none() && !s.props.iter().any(|p| p.id == c2) {
                c2_popped_tick = Some(tick);
            }
        }
        let t1 = c1_popped_tick.expect("First OilCask must detonate");
        let t2 = c2_popped_tick.expect("Second OilCask must chain-detonate");
        assert!(
            t2 >= t1 + 2,
            "Second OilCask must detonate on a staggered 0.12s fuse, not same tick (t1={}, t2={})",
            t1,
            t2
        );
        assert!(barrel_blasts >= 2, "Both detonating OilCasks must emit BARREL BLAST!");
    }

    #[test]
    fn test_encounter_on_entry_zero_prespawn_and_telegraph_materializes() {
        let mut world = World::new_run(101, 1);
        let p1 = world.add_player("scout".into(), "Scout".into(), RobeColor::Teal, WizardHat::PointedHood);

        // 1. At floor start in Entry room, ZERO combat/boss enemies or telegraphs exist!
        world.step(0.05);
        let s0 = world.snapshot();
        assert!(
            s0.enemies.is_empty(),
            "Combat/boss enemies must NOT be pre-spawned at floor start (found {})",
            s0.enemies.len()
        );
        assert!(s0.spawn_telegraphs.is_empty(), "No spawn telegraphs should be active in Entry room");

        // 2. Step into first Combat room -> 0.9s SpawnTelegraph portals appear >= 2.8t from player!
        let combat_room = world
            .map()
            .rooms
            .iter()
            .find(|r| r.kind == RoomKind::Combat)
            .expect("Floor must have a Combat room")
            .clone();
        let px = combat_room.x as f32 + 2.5;
        let py = combat_room.y as f32 + combat_room.h as f32 * 0.5;
        world.debug_teleport_player(p1, px, py);
        world.step(0.05);
        let s_enter = world.snapshot();
        assert!(
            !s_enter.spawn_telegraphs.is_empty(),
            "Entering Combat room must spawn 0.9s SpawnTelegraph portals"
        );
        assert!(
            s_enter.enemies.is_empty(),
            "Enemies must wait for 0.9s summon telegraph before materializing"
        );
        for tg in &s_enter.spawn_telegraphs {
            let d = ((tg.x - px).powi(2) + (tg.y - py).powi(2)).sqrt();
            assert!(
                d >= 2.75,
                "Spawn telegraph must stay >= 2.8 tiles from player (dist={})",
                d
            );
            let tile = world.map().tile(tg.x.floor() as i32, tg.y.floor() as i32);
            assert!(
                !tile.is_solid() && tile != TileKind::Pit,
                "Spawn telegraph must lie on valid walkable tile (got {:?})",
                tile
            );
            assert!(!tg.is_boss, "Combat room telegraphs must have is_boss=false");
        }
        let combat_state = s_enter.map.rooms.iter().find(|r| r.id == combat_room.id).unwrap();
        assert!(
            !combat_state.cleared,
            "Combat room must NOT prematurely clear while summon telegraphs are active!"
        );

        // 3. Advance 1.0s (20 ticks at 20Hz) -> telegraphs finish and real enemies materialize!
        for _ in 0..20 {
            world.step(0.05);
        }
        let s_mat = world.snapshot();
        assert!(s_mat.spawn_telegraphs.is_empty(), "Telegraphs must clear after 0.9s");
        assert!(
            !s_mat.enemies.is_empty(),
            "Combat room enemies must materialize once telegraphs complete"
        );
        assert!(
            !s_mat.enemies.iter().any(|e| e.kind == EnemyKind::ReliquaryLich),
            "Reliquary Lich must stay unspawned until Boss Sanctum is entered"
        );

        // 4. Enter Boss Sanctum -> Boss telegraph appears, then Reliquary Lich materializes!
        let boss_room = world
            .map()
            .rooms
            .iter()
            .find(|r| Some(r.id) == world.map().boss_room_id)
            .expect("Boss Sanctum missing")
            .clone();
        world.debug_teleport_player(p1, boss_room.x as f32 + 2.5, boss_room.y as f32 + 6.0);
        world.step(0.05);
        let s_boss_tg = world.snapshot();
        assert!(
            s_boss_tg.spawn_telegraphs.iter().any(|t| t.is_boss),
            "Entering Boss Sanctum must create an is_boss=true SpawnTelegraph"
        );
        for _ in 0..20 {
            world.step(0.05);
        }
        let s_boss = world.snapshot();
        assert!(
            s_boss.enemies.iter().any(|e| e.kind == EnemyKind::ReliquaryLich),
            "Reliquary Lich must materialize after 0.9s Boss Sanctum telegraph"
        );
    }

    #[test]
    fn test_snapshot_culls_undiscovered_room_entities_and_props() {
        let seed = find_seed_with_puzzle(PuzzleTriggerKind::PressurePlate);
        let mut world = World::new_run(seed, 1);
        let p1 = world.add_player("cull".into(), "Cull".into(), RobeColor::Amethyst, WizardHat::PointedHood);
        world.step(0.05);

        let snap0 = world.snapshot();
        let undiscovered_ids: HashSet<u8> = snap0
            .map
            .rooms
            .iter()
            .filter(|r| !r.discovered)
            .map(|r| r.id)
            .collect();
        assert!(!undiscovered_ids.is_empty(), "Floor must start with undiscovered rooms");

        // Verify map actually has props inside undiscovered rooms, yet snapshot omits EVERY single one!
        let hidden_init_props = world
            .map()
            .initial_props
            .iter()
            .filter(|p| {
                world
                    .map()
                    .room_at(p.x, p.y)
                    .map(|rid| undiscovered_ids.contains(&rid))
                    .unwrap_or(false)
            })
            .count();
        assert!(hidden_init_props >= 5, "Floor must have props in undiscovered rooms");
        for prop in &snap0.props {
            if let Some(rid) = world.map().room_at(prop.x, prop.y) {
                assert!(
                    !undiscovered_ids.contains(&rid),
                    "Snapshot leaked prop {:?} inside undiscovered room {}",
                    prop.kind,
                    rid
                );
            }
        }

        // Entering the Frostweight Gate room reveals ITS StoneBoulder while keeping other rooms culled!
        let link = world
            .map()
            .puzzle_links
            .iter()
            .find(|l| l.trigger_kind == PuzzleTriggerKind::PressurePlate)
            .unwrap()
            .clone();
        let puzzle_room = find_room_for_tile(world.map(), link.trigger_tile);
        world.debug_teleport_player(p1, puzzle_room.x as f32 + 2.5, puzzle_room.y as f32 + 6.0);
        world.step(0.05);
        let snap1 = world.snapshot();
        assert!(
            snap1.props.iter().any(|p| {
                p.kind == PropKind::StoneBoulder
                    && world.map().room_at(p.x, p.y) == Some(puzzle_room.id)
            }),
            "Entering puzzle room must reveal its StoneBoulder in snapshot()"
        );
        for prop in &snap1.props {
            if let Some(rid) = world.map().room_at(prop.x, prop.y) {
                let room = snap1.map.rooms.iter().find(|r| r.id == rid).unwrap();
                assert!(
                    room.discovered,
                    "Undiscovered room {} must still have its props culled from snapshot()",
                    rid
                );
            }
        }
    }

    #[test]
    fn test_puzzle_bypass_fuzzer_all_three_variants() {
        // 1. Frostweight Gate (PressurePlate): WITHOUT freezing water (no Ice!), Shield Shove,
        // Shock Nova, Blink, and Meteor MUST NEVER unlock the gate!
        {
            let seed = find_seed_with_puzzle(PuzzleTriggerKind::PressurePlate);
            let mut world = World::new_run(seed, 1);
            let p1 = world.add_player("fuzz1".into(), "F1".into(), RobeColor::Crimson, WizardHat::PointedHood);
            world.debug_grant_relic(p1, RelicKind::HeavyShove);
            let link = world
                .map()
                .puzzle_links
                .iter()
                .find(|l| l.trigger_kind == PuzzleTriggerKind::PressurePlate)
                .unwrap()
                .clone();
            let room = find_room_for_tile(world.map(), link.trigger_tile);
            let (gx, gy) = link.gate_tiles[0];
            let boulder_init = world
                .map()
                .initial_props
                .iter()
                .find(|p| {
                    p.kind == PropKind::StoneBoulder
                        && p.x >= room.x as f32
                        && p.x < (room.x + room.w) as f32
                        && p.y >= room.y as f32
                        && p.y < (room.y + room.h) as f32
                })
                .unwrap()
                .clone();
            let dx = ((link.trigger_tile.0 as f32 + 0.5) - boulder_init.x).signum();

            // Attempt heavy Shield AoE + Shield Forward shove WITHOUT freezing the Water moat!
            for &mode in &[CastMode::AoE, CastMode::Forward] {
                world.debug_teleport_player(p1, boulder_init.x - dx * 1.1, boulder_init.y);
                push_and_cast(
                    &mut world,
                    p1,
                    &[Element::Shield, Element::Shield, Element::Shield],
                    (dx, 0.0),
                    mode,
                );
                for _ in 0..30 {
                    world.step(0.05);
                }
            }
            // Attempt Shock Nova, Meteor, and 16-angle ShockBeams near plate
            world.debug_teleport_player(p1, boulder_init.x + dx * 1.0, boulder_init.y);
            push_and_cast(&mut world, p1, &[Element::Shock, Element::Shock, Element::Shock], (dx, 0.0), CastMode::AoE);
            world.step(0.05);
            push_and_cast(&mut world, p1, &[Element::Fire, Element::Fire, Element::Shock], (dx, 0.0), CastMode::Forward);
            for _ in 0..24 {
                world.step(0.05);
            }
            let s = world.snapshot();
            assert_eq!(
                s.map.tiles[gy as usize * s.map.width as usize + gx as usize],
                TileKind::PortcullisClosed,
                "Frostweight Gate must NEVER unlock without freezing an Ice bridge across the Water moat!"
            );
        }

        // 2. Prism Cloister (BeamSensor): WITHOUT the GlassPrism, 16-angle ShockBeams, Shock Nova,
        // Blink, Shield Shove, and Meteor from reachable tiles MUST NEVER unlock the gate!
        {
            let seed = find_seed_with_puzzle(PuzzleTriggerKind::BeamSensor);
            let probe_world = World::new_run(seed, 1);
            let link = probe_world
                .map()
                .puzzle_links
                .iter()
                .find(|l| l.trigger_kind == PuzzleTriggerKind::BeamSensor)
                .unwrap()
                .clone();
            let room = find_room_for_tile(probe_world.map(), link.trigger_tile);
            let (gx, gy) = link.gate_tiles[0];
            let prism_init = probe_world
                .map()
                .initial_props
                .iter()
                .find(|p| {
                    p.kind == PropKind::GlassPrism
                        && p.x >= room.x as f32
                        && p.x < (room.x + room.w) as f32
                        && p.y >= room.y as f32
                        && p.y < (room.y + room.h) as f32
                })
                .unwrap()
                .clone();
            let dir_x = ((link.trigger_tile.0 as f32 + 0.5) - prism_init.x).signum();
            let stand_dy = if (prism_init.y - room.y as f32) >= room.h as f32 * 0.5 { -1.0 } else { 1.0 };

            // Run each reachable spot on a fresh shattered-prism world (< 2.5s PRISM_RESPAWN_SECS)
            // so the prism remains genuinely absent for the entire 16-angle + spell fuzz!
            let spots = [
                (prism_init.x - dir_x * 1.5, prism_init.y),
                (prism_init.x, prism_init.y + stand_dy * 2.5),
            ];
            for &(sx, sy) in &spots {
                let mut world = World::new_run(seed, 1);
                let p1 = world.add_player("fuzz2".into(), "F2".into(), RobeColor::Teal, WizardHat::SparkCrown);
                world.debug_teleport_player(p1, prism_init.x, prism_init.y + stand_dy * 3.5);
                push_and_cast(&mut world, p1, &[Element::Fire], (0.0, -stand_dy), CastMode::Forward);
                for _ in 0..16 {
                    world.step(0.05);
                }
                push_and_cast(&mut world, p1, &[Element::Ice], (0.0, -stand_dy), CastMode::Forward);
                for _ in 0..12 {
                    world.step(0.05);
                }
                for a in 0..16 {
                    let ang = (a as f32 / 16.0) * std::f32::consts::TAU;
                    let aim = (ang.cos(), ang.sin());
                    world.debug_teleport_player(p1, sx, sy);
                    push_and_cast(&mut world, p1, &[Element::Shock], aim, CastMode::Forward);
                    world.step(0.05);
                    world.apply_input(p1, PlayerInput { cast_forward_down: false, ..Default::default() });
                    world.step(0.05);
                }
                world.debug_teleport_player(p1, sx, sy);
                push_and_cast(&mut world, p1, &[Element::Shock, Element::Shock, Element::Shock], (dir_x, 0.0), CastMode::AoE);
                world.step(0.05);
                push_and_cast(&mut world, p1, &[Element::Fire, Element::Fire, Element::Shock], (dir_x, 0.0), CastMode::Forward);
                world.step(0.05);
                push_and_cast(&mut world, p1, &[Element::Ice, Element::Shock, Element::Shield], (dir_x, 0.0), CastMode::Forward);
                world.step(0.05);

                let s = world.snapshot();
                assert!(
                    !s.props.iter().any(|p| p.kind == PropKind::GlassPrism),
                    "Test invariant: GlassPrism must remain absent during no-prism bypass fuzz"
                );
                assert_eq!(
                    s.map.tiles[gy as usize * s.map.width as usize + gx as usize],
                    TileKind::PortcullisClosed,
                    "Prism Cloister must NEVER unlock without refracting a beam through the GlassPrism!"
                );
            }
        }

        // 3. Volt Sluice (ConductiveChannel): WITHOUT Steam bridging, 16-angle ShockBeams, Shock Nova,
        // Shield Shove, Blink, and Meteor from ALL reachable floor positions MUST NEVER unlock the gate!
        {
            let seed = find_seed_with_puzzle(PuzzleTriggerKind::ConductiveChannel);
            let mut world = World::new_run(seed, 1);
            let p1 = world.add_player("fuzz3".into(), "F3".into(), RobeColor::Cobalt, WizardHat::SparkCrown);
            let link = world
                .map()
                .puzzle_links
                .iter()
                .find(|l| l.trigger_kind == PuzzleTriggerKind::ConductiveChannel)
                .unwrap()
                .clone();
            let room = find_room_for_tile(world.map(), link.trigger_tile);
            let (gx, gy) = link.gate_tiles[0];
            let rcx = room.x as f32 + room.w as f32 * 0.5;
            let rcy = room.y as f32 + room.h as f32 * 0.5;
            let bollard = world
                .map()
                .initial_props
                .iter()
                .filter(|p| {
                    p.kind == PropKind::ConduitGrate
                        && p.x >= room.x as f32
                        && p.x < (room.x + room.w) as f32
                        && p.y >= room.y as f32
                        && p.y < (room.y + room.h) as f32
                })
                .min_by(|a, b| {
                    let da = (a.x - rcx).powi(2) + (a.y - rcy).powi(2);
                    let db = (b.x - rcx).powi(2) + (b.y - rcy).powi(2);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap()
                .clone();
            let dir_x = ((link.trigger_tile.0 as f32 + 0.5) - bollard.x).signum();
            let dir_y = ((link.trigger_tile.1 as f32 + 0.5) - bollard.y).signum();

            // Reachable spots outside the sealed vault: conduit mouth, pool edge, north/south flanks, east outer wall
            let spots = [
                (bollard.x - dir_x * 1.0, bollard.y),
                (bollard.x - dir_x * 3.0, bollard.y),
                (bollard.x - dir_x * 4.5, bollard.y),
                (bollard.x - dir_x * 1.0, bollard.y - dir_y * 2.0),
                (bollard.x + dir_x * 2.0, bollard.y - dir_y * 2.0),
                (bollard.x + dir_x * 4.0, bollard.y + dir_y * 4.0),
            ];
            for &(sx, sy) in &spots {
                if world.map().tile(sx.floor() as i32, sy.floor() as i32).is_solid() {
                    continue;
                }
                // Try Blinking in 16 directions (must never cross bollard or baffle wall into far vault!)
                for a in 0..16 {
                    let ang = (a as f32 / 16.0) * std::f32::consts::TAU;
                    let aim = (ang.cos(), ang.sin());
                    world.debug_teleport_player(p1, sx, sy);
                    push_and_cast(&mut world, p1, &[Element::Ice, Element::Shock, Element::Shield], aim, CastMode::Forward);
                    world.step(0.05);
                    // Fire 16-angle ShockBeam from the post-blink position too!
                    push_and_cast(&mut world, p1, &[Element::Shock], aim, CastMode::Forward);
                    world.step(0.05);
                    world.apply_input(p1, PlayerInput { cast_forward_down: false, ..Default::default() });
                    world.step(0.05);
                }
                // Try Shock Nova (ZZZ), Shield Shove (SSS), and Meteor
                world.debug_teleport_player(p1, sx, sy);
                push_and_cast(&mut world, p1, &[Element::Shock, Element::Shock, Element::Shock], (dir_x, dir_y), CastMode::AoE);
                world.step(0.05);
                push_and_cast(&mut world, p1, &[Element::Shield, Element::Shield, Element::Shield], (dir_x, 0.0), CastMode::AoE);
                world.step(0.05);
                push_and_cast(&mut world, p1, &[Element::Fire, Element::Fire, Element::Shock], (dir_x, dir_y), CastMode::Forward);
                for _ in 0..20 {
                    world.step(0.05);
                }
            }
            let s = world.snapshot();
            assert_eq!(
                s.map.tiles[gy as usize * s.map.width as usize + gx as usize],
                TileKind::PortcullisClosed,
                "Volt Sluice must NEVER unlock via Shock Nova, Blink, Shield Shove, Meteor, or 16-angle beams without Steam!"
            );
        }
    }

    #[test]
    fn test_multi_biome_variety_and_no_back_to_back_repeats() {
        let mut f1_outdoor = 0usize;
        let mut seen_f1 = HashSet::new();
        let mut seen_all = HashSet::new();

        for i in 0u64..80 {
            let seed = i.wrapping_mul(104729).wrapping_add(13);
            let mut prev = None;
            let mut run_biomes = HashSet::new();
            for floor in 1u8..=6 {
                let biome = pick_biome_for_floor(seed, floor);
                seen_all.insert(biome);
                run_biomes.insert(biome);
                if floor == 1 {
                    seen_f1.insert(biome);
                    if biome.is_outdoor() {
                        f1_outdoor += 1;
                    }
                }
                if let Some(p) = prev {
                    assert_ne!(
                        biome, p,
                        "Seed {} floor {} repeated biome {:?} back-to-back!",
                        seed, floor, biome
                    );
                }
                prev = Some(biome);
            }
            assert_eq!(
                run_biomes.len(),
                6,
                "Seed {} must visit all 6 distinct biomes across floors 1..=6 (saw {:?})",
                seed,
                run_biomes
            );
            // Also verify endless wrap floor 6 -> floor 7 never repeats back-to-back!
            assert_ne!(
                pick_biome_for_floor(seed, 7),
                prev.unwrap(),
                "Seed {} repeated biome across floor 6 -> 7 wrap!",
                seed
            );
        }
        assert_eq!(seen_all.len(), 6, "All 6 biomes must appear across runs");
        assert_eq!(
            seen_f1.len(),
            4,
            "Floor 1 must procedurally mix all 4 outdoor biomes across seeds (saw {:?})",
            seen_f1
        );
        assert_eq!(
            f1_outdoor, 80,
            "Floor 1 must be 100% outdoor across all 80 seeds (got {}/80)",
            f1_outdoor
        );
    }

    #[test]
    fn test_walker_routes_around_chasm_pit_via_flow_field() {
        let mut world = World::new_hub();
        world.debug_clear_enemies();
        let pid = world.add_player("pit".into(), "Pit".into(), RobeColor::Teal, WizardHat::PointedHood);

        // Place a 2-tile-tall Pit barrier at x = 13, y = 8..=9 between Skeleton (11.5, 8.5) and Player (14.5, 8.5)
        // Distance is 3.0 < 3.2 (within direct-seek range!), so pit-aware walker LOS MUST reject direct seek
        // and steer Skeleton around the Pit via flow_walkers!
        world.debug_set_tile(13, 8, TileKind::Pit);
        world.debug_set_tile(13, 9, TileKind::Pit);
        world.debug_teleport_player(pid, 14.5, 8.5);
        let skel_id = world.debug_spawn_enemy(EnemyKind::Skeleton, 11.5, 8.5);

        let mut reached_around = false;
        for _ in 0..80 {
            world.step(0.05);
            let s = world.snapshot();
            if let Some(sk) = s.enemies.iter().find(|e| e.id == skel_id) {
                if sk.x > 13.5 {
                    reached_around = true;
                    break;
                }
            }
        }
        assert!(
            reached_around,
            "Walker Skeleton < 3.2t across a chasm Pit must route around the Pit via flow_walkers!"
        );
    }

    #[test]
    fn test_campfire_douse_and_relight_and_web_chain_burn() {
        let mut world = World::new_hub();
        let pid = world.add_player("camper".into(), "Camper".into(), RobeColor::Ochre, WizardHat::PointedHood);

        // Hub has an honest lit Campfire at (4.5, 3.5) with heat == 1.0
        let s0 = world.snapshot();
        let cf0 = s0.props.iter().find(|p| p.kind == PropKind::Campfire).expect("Hub Campfire missing");
        assert!(cf0.heat > 0.5, "Campfire should start lit");
        let (cx, cy) = (cf0.x, cf0.y);

        // Ice AoE next to Campfire douses it into smoking embers + Steam!
        world.debug_teleport_player(pid, cx + 1.2, cy);
        push_and_cast(&mut world, pid, &[Element::Ice], (-1.0, 0.0), CastMode::AoE);
        world.step(0.05);
        let s1 = world.snapshot();
        let cf1 = s1.props.iter().find(|p| p.kind == PropKind::Campfire).unwrap();
        assert!(cf1.heat <= 0.1, "Ice must douse Campfire");

        // Fire AoE relights the Campfire!
        push_and_cast(&mut world, pid, &[Element::Fire], (-1.0, 0.0), CastMode::AoE);
        world.step(0.05);
        let s2 = world.snapshot();
        let cf2 = s2.props.iter().find(|p| p.kind == PropKind::Campfire).unwrap();
        assert!(cf2.heat > 0.5, "Fire must relight Campfire");

        // Sticky Web cluster chain-burns in one Fire cast!
        world.debug_set_overlay(10, 6, TileOverlayKind::Web, 999.0);
        world.debug_set_overlay(11, 6, TileOverlayKind::Web, 999.0);
        world.debug_set_overlay(12, 6, TileOverlayKind::Web, 999.0);
        world.debug_teleport_player(pid, 9.5, 6.5);
        push_and_cast(&mut world, pid, &[Element::Fire], (1.0, 0.0), CastMode::AoE);
        world.step(0.05);
        assert_eq!(world.map().overlay(10, 6), TileOverlayKind::Fire);
        assert_eq!(world.map().overlay(12, 6), TileOverlayKind::Fire);
    }

    #[test]
    fn test_six_new_puzzles_solvable_and_bypass_hardened() {
        // 1. OvergrownLock ("Briar Fuse") — vine-bound boulder resists Shield shove until Fire burns vines & ignites fuse!
        let mut seed_briar = None;
        for s in 1..400u64 {
            let m = generate_procedural_floor(s, 1);
            if m.puzzle_links.iter().any(|l| {
                l.trigger_kind == PuzzleTriggerKind::BlastSeal
                    && m.rooms.iter().any(|r| {
                        r.label == "Briar Fuse"
                            && l.trigger_tile.0 >= r.x
                            && l.trigger_tile.0 < r.x + r.w
                            && l.trigger_tile.1 >= r.y
                            && l.trigger_tile.1 < r.y + r.h
                    })
            }) {
                seed_briar = Some(s);
                break;
            }
        }
        let sb = seed_briar.expect("Briar Fuse puzzle must appear in shuffle bag");
        {
            let mut world = World::new_run(sb, 1);
            let p1 = world.add_player("b1".into(), "B1".into(), RobeColor::Emerald, WizardHat::PointedHood);
            let link = world
                .map()
                .puzzle_links
                .iter()
                .find(|l| l.trigger_kind == PuzzleTriggerKind::BlastSeal)
                .unwrap()
                .clone();
            let room = find_room_for_tile(world.map(), link.trigger_tile);
            let (gx, gy) = link.gate_tiles[0];
            let boulder = world
                .map()
                .initial_props
                .iter()
                .find(|p| {
                    p.kind == PropKind::StoneBoulder
                        && p.vine_bound
                        && p.x >= room.x as f32
                        && p.x < (room.x + room.w) as f32
                        && p.y >= room.y as f32
                        && p.y < (room.y + room.h) as f32
                })
                .expect("Briar Fuse must have vine-bound StoneBoulder")
                .clone();
            let dir_x = ((link.trigger_tile.0 as f32 + 0.5) - boulder.x).signum();

            // Bypass test: Shield shove alone MUST NOT move the vine-bound boulder or open gate!
            world.debug_teleport_player(p1, boulder.x - dir_x * 1.1, boulder.y);
            push_and_cast(&mut world, p1, &[Element::Shield, Element::Shield], (dir_x, 0.0), CastMode::AoE);
            for _ in 0..10 {
                world.step(0.05);
            }
            let s_lock = world.snapshot();
            let b_now = s_lock.props.iter().find(|p| p.kind == PropKind::StoneBoulder && p.vine_bound).unwrap();
            assert!((b_now.x - boulder.x).abs() < 0.05, "Vine-bound boulder must resist Shield shove");
            assert_eq!(s_lock.map.tiles[gy as usize * s_lock.map.width as usize + gx as usize], TileKind::PortcullisClosed);

            // Real solution: Cast Fire on the vine-bound boulder / fuse mouth -> burns vines, races through grate, detonates OilCask & blows BlastSeal!
            world.debug_teleport_player(p1, boulder.x + dir_x * 0.6, boulder.y);
            push_and_cast(&mut world, p1, &[Element::Fire], (dir_x, 0.0), CastMode::AoE);
            for _ in 0..90 {
                world.step(0.05);
            }
            let s_open = world.snapshot();
            assert_eq!(
                s_open.map.tiles[gy as usize * s_open.map.width as usize + gx as usize],
                TileKind::PortcullisOpen,
                "Briar Fuse vine chain must detonate trapped OilCask and open gate!"
            );
        }

        // 2. DoubleRefraction ("Twin Prisms") — requires depth >= 2 bounce through Prism A -> Prism B -> BeamSensor!
        let s_dbl = find_seed_with_puzzle(PuzzleTriggerKind::DoubleBeamSensor);
        {
            let mut world = World::new_run(s_dbl, 1);
            let p1 = world.add_player("d1".into(), "D1".into(), RobeColor::Cobalt, WizardHat::SparkCrown);
            let link = world
                .map()
                .puzzle_links
                .iter()
                .find(|l| l.trigger_kind == PuzzleTriggerKind::DoubleBeamSensor)
                .unwrap()
                .clone();
            let room = find_room_for_tile(world.map(), link.trigger_tile);
            let (gx, gy) = link.gate_tiles[0];
            let pb = link.secondary_tile.unwrap();
            let pa = world
                .map()
                .prism_pedestals
                .iter()
                .find(|p| p.tile.1 == pb.1 && p.tile.0 != pb.0)
                .unwrap()
                .tile;
            let (px, py) = (pa.0 as f32 + 0.5, pa.1 as f32 + 0.5);
            let stand_dy = if (py - room.y as f32) >= room.h as f32 * 0.5 { -1.0 } else { 1.0 };
            let aim_y = -stand_dy;

            world.debug_teleport_player(p1, px, py + stand_dy * 3.0);
            push_and_cast(&mut world, p1, &[Element::Shock], (0.0, aim_y), CastMode::Forward);
            for _ in 0..10 {
                world.apply_input(
                    p1,
                    PlayerInput {
                        aim_x: 0.0,
                        aim_y,
                        cast_forward_down: true,
                        ..Default::default()
                    },
                );
                world.step(0.05);
            }
            let s_open = world.snapshot();
            assert_eq!(
                s_open.map.tiles[gy as usize * s_open.map.width as usize + gx as usize],
                TileKind::PortcullisOpen,
                "Twin Prisms double-refraction must unlock gate!"
            );
        }

        // 3. ResonanceLock ("Bell Alcove") — ShockBeam must NOT open it; MoltenBell detonation opens it!
        let s_res = find_seed_with_puzzle(PuzzleTriggerKind::ResonanceBell);
        {
            let mut world = World::new_run(s_res, 1);
            let p1 = world.add_player("r1".into(), "R1".into(), RobeColor::Amethyst, WizardHat::PointedHood);
            let link = world
                .map()
                .puzzle_links
                .iter()
                .find(|l| l.trigger_kind == PuzzleTriggerKind::ResonanceBell)
                .unwrap()
                .clone();
            let (gx, gy) = link.gate_tiles[0];
            let (bx, by) = (link.trigger_tile.0 as f32 + 0.5, link.trigger_tile.1 as f32 + 0.5);

            // Bypass test: direct ShockBeam MUST NOT unlock Bell Alcove
            world.debug_teleport_player(p1, bx - 2.5, by);
            push_and_cast(&mut world, p1, &[Element::Shock], (1.0, 0.0), CastMode::Forward);
            world.step(0.05);
            world.apply_input(p1, PlayerInput { cast_forward_down: false, ..Default::default() });
            world.step(0.05);
            let s_no = world.snapshot();
            assert_eq!(s_no.map.tiles[gy as usize * s_no.map.width as usize + gx as usize], TileKind::PortcullisClosed);

            // Solution: Raise ShieldDome + superheat with Fire -> MoltenBell detonates and opens gate!
            push_and_cast(&mut world, p1, &[Element::Shield, Element::Shield], (1.0, 0.0), CastMode::Forward);
            world.step(0.05);
            push_and_cast(&mut world, p1, &[Element::Fire, Element::Fire], (1.0, 0.0), CastMode::Forward);
            for _ in 0..8 {
                world.step(0.05);
            }
            push_and_cast(&mut world, p1, &[Element::Fire, Element::Fire], (1.0, 0.0), CastMode::Forward);
            for _ in 0..60 {
                world.step(0.05);
            }
            let s_yes = world.snapshot();
            assert_eq!(
                s_yes.map.tiles[gy as usize * s_yes.map.width as usize + gx as usize],
                TileKind::PortcullisOpen,
                "MoltenBell detonation must unlock Bell Alcove!"
            );
        }

        // 4. WeightAndIce ("Twin Scales") — single weighted plate must NOT unlock; both plates weighted simultaneously unlocks!
        let s_dual = find_seed_with_puzzle(PuzzleTriggerKind::DualPressurePlate);
        {
            let mut world = World::new_run(s_dual, 1);
            let p1 = world.add_player("w1".into(), "W1".into(), RobeColor::Teal, WizardHat::PointedHood);
            let p2 = world.add_player("w2".into(), "W2".into(), RobeColor::Rose, WizardHat::TinBucket);
            let link = world
                .map()
                .puzzle_links
                .iter()
                .find(|l| l.trigger_kind == PuzzleTriggerKind::DualPressurePlate)
                .unwrap()
                .clone();
            let (gx, gy) = link.gate_tiles[0];
            let pa = link.trigger_tile;
            let pb = link.secondary_tile.unwrap();

            // Bypass test: only Plate A weighted MUST NOT open gate
            world.debug_teleport_player(p1, pa.0 as f32 + 0.5, pa.1 as f32 + 0.5);
            world.step(0.05);
            let s_one = world.snapshot();
            assert_eq!(s_one.map.tiles[gy as usize * s_one.map.width as usize + gx as usize], TileKind::PortcullisClosed);

            // Both plates weighted -> opens!
            world.debug_teleport_player(p2, pb.0 as f32 + 0.5, pb.1 as f32 + 0.5);
            world.step(0.05);
            let s_two = world.snapshot();
            assert_eq!(s_two.map.tiles[gy as usize * s_two.map.width as usize + gx as usize], TileKind::PortcullisOpen);
        }

        // 5. IceAlley ("Glacier Bowl") — normal walking onto plate MUST NOT unlock; Self-Freeze Bowling unlocks!
        let s_bowl = find_seed_with_puzzle(PuzzleTriggerKind::BowlingImpact);
        {
            let mut world = World::new_run(s_bowl, 1);
            let p1 = world.add_player("i1".into(), "I1".into(), RobeColor::Cobalt, WizardHat::JesterCowl);
            let link = world
                .map()
                .puzzle_links
                .iter()
                .find(|l| l.trigger_kind == PuzzleTriggerKind::BowlingImpact)
                .unwrap()
                .clone();
            let (gx, gy) = link.gate_tiles[0];
            let (px, py) = (link.trigger_tile.0 as f32 + 0.5, link.trigger_tile.1 as f32 + 0.5);

            // Bypass test: standing on plate normally MUST NOT unlock!
            world.debug_teleport_player(p1, px, py);
            world.step(0.05);
            let s_walk = world.snapshot();
            assert_eq!(s_walk.map.tiles[gy as usize * s_walk.map.width as usize + gx as usize], TileKind::PortcullisClosed);

            // Self-Freeze Ice onto plate -> unlocks!
            push_and_cast(&mut world, p1, &[Element::Ice], (1.0, 0.0), CastMode::SelfCast);
            world.step(0.05);
            let s_frozen = world.snapshot();
            assert_eq!(s_frozen.map.tiles[gy as usize * s_frozen.map.width as usize + gx as usize], TileKind::PortcullisOpen);
        }
    }

    #[test]
    fn test_boulder_glides_along_pit_ledge_without_sticking_or_falling() {
        let mut world = World::new_hub();
        let pid = world.add_player("ledge".into(), "Ledge".into(), RobeColor::Cobalt, WizardHat::PointedHood);

        // Build a 1-tile-wide icy bridge at y=7 flanked on BOTH sides (y=6 and y=8) by Pit chasms!
        for x in 10..=16u16 {
            world.debug_set_tile(x, 6, TileKind::Pit);
            world.debug_set_tile(x, 7, TileKind::Floor);
            world.debug_set_tile(x, 8, TileKind::Pit);
            world.debug_set_overlay(x, 7, TileOverlayKind::Ice, 99.0);
        }
        // Spawn a StoneBoulder slightly off-center near the south Pit lip (y = 7.62) and shove it West-Southwest!
        let bid = world.debug_spawn_prop(PropKind::StoneBoulder, 14.5, 7.62);
        world.debug_teleport_player(pid, 15.6, 7.5);
        push_and_cast(&mut world, pid, &[Element::Shield], (-0.92, 0.38), CastMode::Forward);
        for _ in 0..30 {
            world.step(0.05);
        }
        let s = world.snapshot();
        let b = s.props.iter().find(|p| p.id == bid).expect("boulder must still exist");
        assert!(
            b.x < 12.0,
            "Boulder must glide smoothly west along the 1-tile pit ledge without getting stuck (got x={})",
            b.x
        );
        assert!(
            b.y >= 7.0 && b.y < 8.0,
            "Boulder must stay safely on the y=7 ledge without falling into the Pit (got y={})",
            b.y
        );
    }

    #[test]
    fn test_fire_nova_and_fireballs_never_self_damage_caster() {
        let mut world = World::new_hub();
        let pid = world.add_player("pyro".into(), "Pyro".into(), RobeColor::Crimson, WizardHat::PointedHood);
        world.debug_teleport_player(pid, 13.5, 7.5);
        world.debug_spawn_enemy(EnemyKind::TrainingDummy, 14.8, 7.5);

        // 1. Fire Area Nova (FFF AoE) must NOT paint Fire under the caster's feet or damage caster!
        push_and_cast(&mut world, pid, &[Element::Fire, Element::Fire, Element::Fire], (1.0, 0.0), CastMode::AoE);
        for _ in 0..20 {
            world.step(0.05);
        }
        let s1 = world.snapshot();
        let p1 = s1.players.iter().find(|p| p.id == pid).unwrap();
        assert_eq!(p1.hp, p1.max_hp, "Fire Area Nova must never self-damage caster (hp={})", p1.hp);
        assert_eq!(p1.status_burn, 0.0, "Fire Area Nova must never self-burn caster");
        assert_ne!(
            world.map().overlay(13, 7),
            TileOverlayKind::Fire,
            "Fire Area Nova must not paint Fire directly under the caster's feet"
        );

        // 2. Close-range FF Cluster Mortar hitting nearby dummy must NOT self-damage caster!
        push_and_cast(&mut world, pid, &[Element::Fire, Element::Fire], (1.0, 0.0), CastMode::Forward);
        for _ in 0..25 {
            world.step(0.05);
        }
        let s2 = world.snapshot();
        let p2 = s2.players.iter().find(|p| p.id == pid).unwrap();
        assert_eq!(p2.hp, p2.max_hp, "Close-range FF Cluster Mortar must not self-damage caster (hp={})", p2.hp);
    }

    #[test]
    fn test_room_cleared_event_and_pause_reconnect_preserve_state() {
        let mut world = World::new_run(77, 1);
        let pid = world.add_player("acct-pause".into(), "N".into(), RobeColor::Amethyst, WizardHat::SparkCrown);
        world.debug_grant_relic(pid, RelicKind::FrostSkates);

        // Step into first combat room to trigger its encounter
        let combat_room = world
            .map()
            .rooms
            .iter()
            .find(|r| r.kind == RoomKind::Combat)
            .cloned()
            .expect("floor 1 must have a combat room");
        let cx = combat_room.x as f32 + combat_room.w as f32 * 0.5;
        let cy = combat_room.y as f32 + combat_room.h as f32 * 0.5;
        world.debug_teleport_player(pid, cx, cy);
        for _ in 0..25 {
            world.step(0.05);
        }

        // Pause freezes simulation time, run timer, and enemy positions completely!
        world.set_paused(true);
        assert!(world.is_paused());
        let before = world.snapshot_readonly();
        assert!(before.paused);
        let t_before = before.time;
        let enemies_before: Vec<(u32, f32, f32)> = before
            .enemies
            .iter()
            .map(|e| (e.id, e.x, e.y))
            .collect();
        for _ in 0..40 {
            world.step(0.05);
        }
        let after_pause = world.snapshot_readonly();
        assert_eq!(after_pause.time, t_before, "Paused world must freeze sim time");
        let enemies_after: Vec<(u32, f32, f32)> = after_pause
            .enemies
            .iter()
            .map(|e| (e.id, e.x, e.y))
            .collect();
        assert_eq!(enemies_before, enemies_after, "Paused world must freeze all mobs");

        // Disconnect while paused & reconnect later -> exact tile & relics restored!
        world.remove_player(pid);
        assert_eq!(world.player_count(), 0);
        assert!(world.is_paused());
        let pid2 = world.add_player("acct-pause".into(), "N".into(), RobeColor::Amethyst, WizardHat::SparkCrown);
        let rejoined = world.snapshot_readonly();
        let p2 = rejoined.players.iter().find(|p| p.id == pid2).unwrap();
        assert!((p2.x - cx).abs() < 1.0 && (p2.y - cy).abs() < 1.0, "Reconnecting player must resume at exact room position");
        assert!(p2.relics.contains(&RelicKind::FrostSkates), "Reconnecting player must keep relics");

        // Unpause & clear all enemies in the combat room -> RoomCleared event + ROOM CLEARED! text emitted!
        world.set_paused(false);
        assert!(!world.is_paused());
        let mut saw_room_cleared = false;
        let mut saw_floating = false;
        world.debug_clear_enemies();
        for _ in 0..10 {
            world.step(0.05);
            let s = world.snapshot();
            if s.events
                .iter()
                .any(|e| matches!(e, SimEvent::RoomCleared { rooms_cleared, .. } if *rooms_cleared >= 1))
            {
                saw_room_cleared = true;
            }
            if s.floating_texts.iter().any(|ft| ft.text == "ROOM CLEARED!") {
                saw_floating = true;
            }
        }
        assert!(saw_room_cleared, "Clearing all mobs in a combat room must emit SimEvent::RoomCleared");
        assert!(saw_floating, "Clearing all mobs in a combat room must spawn ROOM CLEARED! floating text");
    }
}
