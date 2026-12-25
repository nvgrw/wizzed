pub mod dungeon;
pub mod spells;
pub mod world;

pub use dungeon::{build_hub_map, generate_procedural_floor, verify_floor_solvable, DungeonMap};
pub use spells::{
    channel_kind_for_forward, classify_spell, count_elements, generate_chant, NovaElement,
    SpellAction,
};
pub use world::{StatDelta, World};

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use gaem_proto::{
        CastMode, Element, EnemyKind, GamePhase, InputAction, PlayerInput, ProjectileKind,
        PropKind, RelicKind, RobeColor, SimEvent, TileKind, TileOverlayKind, WizardHat,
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

    #[test]
    fn test_procedural_floors_solvable_across_20_seeds() {
        // Verify Hub map spawns, props, and enemies are all clear of pillars/walls
        let hub = build_hub_map();
        for &(sx, sy) in &hub.spawn_points {
            assert!(!hub.tile(sx.floor() as i32, sy.floor() as i32).is_solid());
        }
        for e in &hub.initial_enemies {
            assert!(!hub.tile(e.x.floor() as i32, e.y.floor() as i32).is_solid());
        }
        for p in &hub.initial_props {
            assert!(!hub.tile(p.x.floor() as i32, p.y.floor() as i32).is_solid());
        }

        for seed in 1u64..=20 {
            let floor = ((seed - 1) % 3) as u8 + 1;
            let map = generate_procedural_floor(seed * 7919, floor);
            verify_floor_solvable(&map).unwrap_or_else(|e| {
                panic!("Seed {} floor {} failed verification: {}", seed, floor, e)
            });
        }
    }

    #[test]
    fn test_ice_boulder_pressure_plate_opens_portcullis() {
        let mut world = World::new_run(42, 1);
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Crimson, WizardHat::PointedHood);

        // Locate Puzzle I boulder & pressure plate
        let snap0 = world.snapshot();
        let boulder = snap0
            .props
            .iter()
            .find(|p| p.kind == PropKind::StoneBoulder && p.x > 38.0 && p.y < 20.0)
            .expect("Puzzle I boulder missing");
        let bx = boulder.x;
        let by = boulder.y;
        assert_eq!(
            snap0.map.tiles[18 * snap0.map.width as usize + 48],
            TileKind::PortcullisClosed
        );

        // Stand just east of the boulder and shoot Ice east to freeze the water lane,
        // then step west of the boulder and Shield AoE shove it onto the PressurePlate!
        world.debug_teleport_player(p1, bx + 0.8, by);
        push_and_cast(&mut world, p1, &[Element::Ice, Element::Ice], (1.0, 0.0), CastMode::Forward);
        for _ in 0..60 {
            world.step(1.0 / 60.0);
        }

        // Now shove the boulder across the Ice lane onto the PressurePlate!
        world.debug_teleport_player(p1, bx - 1.1, by);
        push_and_cast(&mut world, p1, &[Element::Shield, Element::Shield], (1.0, 0.0), CastMode::AoE);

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
            snap1.map.tiles[18 * snap1.map.width as usize + 48],
            TileKind::PortcullisOpen
        );
    }

    #[test]
    fn test_glass_prism_refraction_opens_gate_and_thermal_shatter_respawns() {
        let mut world = World::new_run(99, 1);
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Teal, WizardHat::SparkCrown);

        // Verify Boss Gate PortcullisClosed at (37, 46)
        let s0 = world.snapshot();
        assert_eq!(
            s0.map.tiles[46 * s0.map.width as usize + 37],
            TileKind::PortcullisClosed
        );

        // Stand north of Puzzle II GlassPrism at (49.5, 50.5) and fire ShockBeam south (0, +1)
        world.debug_teleport_player(p1, 49.5, 45.0);
        push_and_cast(&mut world, p1, &[Element::Shock], (0.0, 1.0), CastMode::Forward);

        let mut gate_opened = false;
        for _ in 0..20 {
            world.apply_input(
                p1,
                PlayerInput {
                    aim_x: 0.0,
                    aim_y: 1.0,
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
            s1.map.tiles[46 * s1.map.width as usize + 37],
            TileKind::PortcullisOpen
        );

        // Stop channeling, then trigger Thermal Shock: Fireball -> Icicle on the GlassPrism!
        world.apply_input(p1, PlayerInput { aim_x: 0.0, aim_y: 1.0, cast_forward_down: false, ..Default::default() });
        world.step(1.0 / 60.0);
        push_and_cast(&mut world, p1, &[Element::Fire], (0.0, 1.0), CastMode::Forward);
        for _ in 0..45 {
            world.step(1.0 / 60.0);
        }
        push_and_cast(&mut world, p1, &[Element::Ice], (0.0, 1.0), CastMode::Forward);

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
            .any(|p| p.kind == PropKind::GlassPrism && (p.x - 49.5).abs() < 0.6 && (p.y - 50.5).abs() < 0.6);
        assert!(prism_back, "PrismPedestal must respawn GlassPrism after 2.5s");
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

        // Teleport into Boss Sanctum near Reliquary Lich (15.5, 44.5)
        world.debug_teleport_player(p1, 19.5, 44.5);
        world.step(1.0 / 60.0);

        let s0 = world.snapshot();
        let lich0 = s0
            .enemies
            .iter()
            .find(|e| e.kind == EnemyKind::ReliquaryLich)
            .expect("Reliquary Lich present");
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
            world.debug_teleport_player(p1, lx + 5.0, ly);

            if was_warded {
                // Cast Meteor (Fire+Fire+Shock) aimed at Lich to shatter ward!
                push_and_cast(
                    &mut world,
                    p1,
                    &[Element::Fire, Element::Fire, Element::Shock],
                    (-1.0, 0.0),
                    CastMode::Forward,
                );
            } else {
                // DPS window: blast FFF fireball!
                push_and_cast(
                    &mut world,
                    p1,
                    &[Element::Fire, Element::Fire, Element::Fire],
                    (-1.0, 0.0),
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

        // Room 2 -> Room 3 PortcullisClosed is a 1-tile wall at y = 18, x = 47..50!
        // Place Self-Frozen bowler just north of the closed portcullis (y = 17.5) and max-shove south (SSS + HeavyShove = 36.9 t/s!).
        world.debug_teleport_player(bowler, 48.5, 17.4);
        world.debug_teleport_player(shover, 48.5, 16.2);
        push_and_cast(&mut world, bowler, &[Element::Ice, Element::Ice], (0.0, 1.0), CastMode::SelfCast);
        world.step(0.05);
        push_and_cast(
            &mut world,
            shover,
            &[Element::Shield, Element::Shield, Element::Shield],
            (0.0, 1.0),
            CastMode::AoE,
        );

        for _ in 0..30 {
            world.step(0.05);
            let s = world.snapshot();
            let b = s.players.iter().find(|p| p.id == bowler).unwrap();
            assert!(
                b.y < 18.0,
                "Self-Frozen wizard at max 20Hz shove must NEVER tunnel through 1-tile PortcullisClosed (y={})",
                b.y
            );
        }

        // Also test StoneBoulder shoved at max speed into 1-tile PortcullisClosed at 20Hz
        let bid = world.debug_spawn_prop(PropKind::StoneBoulder, 48.5, 17.3);
        world.debug_teleport_player(shover, 48.5, 16.0);
        push_and_cast(
            &mut world,
            shover,
            &[Element::Shield, Element::Shield, Element::Shield],
            (0.0, 1.0),
            CastMode::AoE,
        );
        for _ in 0..30 {
            world.step(0.05);
            let s = world.snapshot();
            let b = s.props.iter().find(|p| p.id == bid).unwrap();
            assert!(
                b.y < 18.0,
                "StoneBoulder at max 20Hz shove must NEVER tunnel through 1-tile PortcullisClosed (y={})",
                b.y
            );
        }
    }

    #[test]
    fn test_boulder_breaks_cracked_wall_at_both_20hz_and_60hz() {
        for &(dt, ticks) in &[(0.05_f32, 30usize), (1.0 / 60.0, 90usize)] {
            let mut world = World::new_run(42, 1);
            let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Crimson, WizardHat::PointedHood);

            // Secret Room CrackedWall is at x = 57, y = 29..32
            let s0 = world.snapshot();
            assert_eq!(
                s0.map.tiles[30 * s0.map.width as usize + 57],
                TileKind::CrackedWall
            );
            let rev0 = s0.map.tiles_rev;

            // Spawn boulder just west of CrackedWall and shove east with Shield AoE
            let _bid = world.debug_spawn_prop(PropKind::StoneBoulder, 55.6, 30.5);
            world.debug_teleport_player(p1, 54.4, 30.5);
            push_and_cast(
                &mut world,
                p1,
                &[Element::Shield, Element::Shield],
                (1.0, 0.0),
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
            assert_eq!(s1.map.tiles[30 * s1.map.width as usize + 57], TileKind::Floor);
            assert!(
                s1.map.tiles_rev > rev0,
                "Breaking CrackedWall must increment tiles_rev"
            );
        }
    }

    #[test]
    fn test_puzzles_i_and_ii_solvable_at_20hz_and_boulder_corner_resets() {
        let mut world = World::new_run(42, 1);
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Crimson, WizardHat::PointedHood);

        // 1. Puzzle I at 20Hz (dt = 0.05): freeze lane + shove boulder onto PressurePlate
        let snap0 = world.snapshot();
        let boulder = snap0
            .props
            .iter()
            .find(|p| p.kind == PropKind::StoneBoulder && p.x > 38.0 && p.y < 20.0)
            .expect("Puzzle I boulder missing");
        let (bx, by) = (boulder.x, boulder.y);

        world.debug_teleport_player(p1, bx + 0.8, by);
        push_and_cast(&mut world, p1, &[Element::Ice, Element::Ice], (1.0, 0.0), CastMode::Forward);
        for _ in 0..20 {
            world.step(0.05);
        }

        world.debug_teleport_player(p1, bx - 1.1, by);
        push_and_cast(&mut world, p1, &[Element::Shield, Element::Shield], (1.0, 0.0), CastMode::AoE);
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
        assert!(gate1_open, "Puzzle I must open PortcullisClosed cleanly at 20Hz");

        // 2. Puzzle II at 20Hz with slight 4-degree aim offset (tests +-4.5 deg refraction snap!)
        world.debug_teleport_player(p1, 49.5, 45.0);
        let off_ang = 4.0_f32.to_radians();
        let aim = (off_ang.sin(), off_ang.cos());
        push_and_cast(&mut world, p1, &[Element::Shock], aim, CastMode::Forward);
        let mut gate2_open = false;
        for _ in 0..10 {
            world.apply_input(
                p1,
                PlayerInput {
                    aim_x: aim.0,
                    aim_y: aim.1,
                    cast_forward_down: true,
                    ..Default::default()
                },
            );
            world.step(0.05);
            if world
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
            "Puzzle II must unlock BeamSensor at 20Hz even with slight 5 deg aim offset"
        );

        // 3. Puzzle I boulder corner anti-soft-lock: shove boulder into Room 2 NW corner -> auto-resets!
        let mut w_corner = World::new_run(42, 1);
        let p_c = w_corner.add_player("c1".into(), "C".into(), RobeColor::Cobalt, WizardHat::TinBucket);
        let s_c0 = w_corner.snapshot();
        let b0 = s_c0
            .props
            .iter()
            .find(|p| p.kind == PropKind::StoneBoulder && p.x > 38.0 && p.y < 20.0)
            .unwrap();
        let home = (b0.x, b0.y);
        // Repeatedly shove boulder NW into Room 2's top-left corner (38, 3)
        for _ in 0..8 {
            let s = w_corner.snapshot();
            let b = s.props.iter().find(|p| p.id == b0.id).unwrap();
            w_corner.debug_teleport_player(p_c, b.x + 0.9, b.y + 0.9);
            push_and_cast(
                &mut w_corner,
                p_c,
                &[Element::Shield, Element::Shield, Element::Shield],
                (-1.0, -1.0),
                CastMode::AoE,
            );
            for _ in 0..12 {
                w_corner.step(0.05);
            }
        }
        // Wait 2.2s for corner auto-reset
        for _ in 0..50 {
            w_corner.step(0.05);
        }
        let s_after = w_corner.snapshot();
        let b_after = s_after.props.iter().find(|p| p.id == b0.id).unwrap();
        assert!(
            ((b_after.x - home.0).powi(2) + (b_after.y - home.1).powi(2)).sqrt() < 0.25,
            "Corner-wedged Puzzle I boulder must auto-reset back to home ({}, {}), got ({}, {})",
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
            ("Torch 20Hz", PropKind::Torch, 0.05_f32),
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

        // 2. S+F drops 3 Magma Landmines that detonate on enemy proximity
        let mut w_mine = World::new_hub();
        let pm = w_mine.add_player("m".into(), "Miner".into(), RobeColor::Ochre, WizardHat::TinBucket);
        w_mine.debug_teleport_player(pm, 11.0, 7.0);
        push_and_cast(&mut w_mine, pm, &[Element::Shield, Element::Fire], (1.0, 0.0), CastMode::Forward);
        w_mine.step(0.05);
        let sm0 = w_mine.snapshot();
        let mine_count = sm0
            .props
            .iter()
            .filter(|p| p.kind == PropKind::ShieldMonolith && p.heat > 0.5)
            .count();
        assert_eq!(mine_count, 3, "S+F must drop 3 Magma Landmines");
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
        let mut world = World::new_run(42, 1);
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Crimson, WizardHat::PointedHood);

        let snap0 = world.snapshot();
        let boulder = snap0
            .props
            .iter()
            .find(|p| p.kind == PropKind::StoneBoulder && p.x > 38.0 && p.y < 20.0)
            .expect("Puzzle I boulder missing");
        let (bx, by) = (boulder.x, boulder.y);

        // Freeze the water lane east of the boulder
        world.debug_teleport_player(p1, bx + 1.0, by);
        push_and_cast(&mut world, p1, &[Element::Ice, Element::Ice], (1.0, 0.0), CastMode::Forward);
        for _ in 0..20 {
            world.step(0.05);
        }

        // Stand west of boulder and cast single Shield Forward aimed straight east!
        world.debug_teleport_player(p1, bx - 1.2, by);
        push_and_cast(&mut world, p1, &[Element::Shield], (1.0, 0.0), CastMode::Forward);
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
        world.debug_teleport_player(p1, 41.0, 14.0);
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
        let mut world = World::new_run(99, 1);
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Teal, WizardHat::SparkCrown);
        let ped = (49.5_f32, 50.5_f32);

        // 1. Walking directly into the pedestal-bound GlassPrism must NOT nudge it off-axis!
        world.debug_teleport_player(p1, 49.5, 48.8);
        for _ in 0..25 {
            world.apply_input(
                p1,
                PlayerInput {
                    move_x: 0.0,
                    move_y: 1.0,
                    aim_x: 0.0,
                    aim_y: 1.0,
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
            .expect("Puzzle II prism missing");
        let bump_drift = ((prism.x - ped.0).powi(2) + (prism.y - ped.1).powi(2)).sqrt();
        assert!(
            bump_drift < 0.05,
            "Walking into pedestal GlassPrism must not bump it off pedestal (drift={})",
            bump_drift
        );

        // 2. Explicitly shoving it west with Shield AoE moves it, then once velocity settles it
        // smoothly springs/snaps back onto (49.5, 50.5)!
        world.debug_teleport_player(p1, 49.5, 49.3);
        push_and_cast(&mut world, p1, &[Element::Shield], (-1.0, 0.0), CastMode::AoE);
        world.step(0.05);
        // Step back north so player doesn't sit on pedestal, and let prism settle + spring back
        world.debug_teleport_player(p1, 49.5, 45.0);
        for _ in 0..45 {
            world.step(0.05);
        }
        let s_snap = world.snapshot();
        let prism2 = s_snap
            .props
            .iter()
            .find(|p| p.kind == PropKind::GlassPrism && (p.x - ped.0).abs() < 2.0 && (p.y - ped.1).abs() < 2.0)
            .expect("Puzzle II prism missing after spring-back");
        let snap_drift = ((prism2.x - ped.0).powi(2) + (prism2.y - ped.1).powi(2)).sqrt();
        assert!(
            snap_drift < 0.08,
            "Displaced pedestal GlassPrism must spring back to pedestal center (drift={})",
            snap_drift
        );

        // 3. Shattering the prism and pressing Interact (USE) within 2.5t immediately restores it!
        push_and_cast(&mut world, p1, &[Element::Fire], (0.0, 1.0), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }
        push_and_cast(&mut world, p1, &[Element::Ice], (0.0, 1.0), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }
        // Walk within 2.5t of pedestal and press Interact
        world.debug_teleport_player(p1, 49.5, 48.5);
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
        let mut world = World::new_run(99, 1);
        let p1 = world.add_player(
            "shover-acc".into(),
            "Shover".into(),
            RobeColor::Ochre,
            WizardHat::TinBucket,
        );

        // Room 4 (Prism Cloister) has a Pit moat at x = 50..55, y = 50 (with open floor at x = 48..49, y = 50)
        // Spawn a DreadKnight right west of the Pit at (49.3, 50.5) and shove it east with Shield+Cast!
        // First clear the GlassPrism out of the way by shattering it or spawn right next to (50, 50)
        // Actually spawn at (49.4, 50.5) is on the prism; let's use the open corridor south of the wall:
        // Wait: (50, 50) is Pit, (49, 50) has Prism; shatter Prism first so path to Pit (50, 50) is clear!
        world.debug_teleport_player(p1, 49.5, 45.0);
        push_and_cast(&mut world, p1, &[Element::Fire], (0.0, 1.0), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }
        push_and_cast(&mut world, p1, &[Element::Ice], (0.0, 1.0), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }

        // Spawn a Skeleton (radius 0.42, fits through 1-tile pit slit at (50, 50)) right west of Pit,
        // and stand at (47.2, 50.5) so Shield+Cast shoves it straight east into (50, 50) Pit!
        let skel_id = world.debug_spawn_enemy(EnemyKind::Skeleton, 49.3, 50.5);
        world.debug_teleport_player(p1, 47.2, 50.5);
        push_and_cast(&mut world, p1, &[Element::Shield], (1.0, 0.0), CastMode::Forward);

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
            !s_end
                .props
                .iter()
                .any(|p| p.kind == PropKind::BonePile && p.x >= 50.0 && p.y >= 49.0),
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
        let mut world = World::new_run(99, 1);
        let p1 = world.add_player("a1".into(), "A".into(), RobeColor::Teal, WizardHat::SparkCrown);

        // Shatter the GlassPrism at (49.5, 50.5) so a straight east shot through (50, 50) hits BeamSensor (56, 50)!
        world.debug_teleport_player(p1, 49.5, 45.0);
        push_and_cast(&mut world, p1, &[Element::Fire], (0.0, 1.0), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }
        push_and_cast(&mut world, p1, &[Element::Ice], (0.0, 1.0), CastMode::Forward);
        for _ in 0..16 {
            world.step(0.05);
        }

        // Fire a DIRECT unrefracted ShockBeam straight east from (47.5, 50.5) into BeamSensor (56, 50)
        world.debug_teleport_player(p1, 47.5, 50.5);
        push_and_cast(&mut world, p1, &[Element::Shock], (1.0, 0.0), CastMode::Forward);
        for _ in 0..8 {
            world.apply_input(
                p1,
                PlayerInput {
                    aim_x: 1.0,
                    aim_y: 0.0,
                    cast_forward_down: true,
                    ..Default::default()
                },
            );
            world.step(0.05);
        }
        let s_direct = world.snapshot();
        assert_eq!(
            s_direct.map.tiles[46 * s_direct.map.width as usize + 37],
            TileKind::PortcullisClosed,
            "Direct unrefracted beam MUST NOT unlock Prism Cloister BeamSensor"
        );

        // Stop channeling, restore the prism via USE, and fire a REFRACTED beam from north!
        world.apply_input(
            p1,
            PlayerInput {
                aim_x: 0.0,
                aim_y: 1.0,
                cast_forward_down: false,
                actions: vec![InputAction::Interact],
                ..Default::default()
            },
        );
        world.step(0.05);
        world.debug_teleport_player(p1, 49.5, 45.0);
        push_and_cast(&mut world, p1, &[Element::Shock], (0.0, 1.0), CastMode::Forward);
        for _ in 0..6 {
            world.apply_input(
                p1,
                PlayerInput {
                    aim_x: 0.0,
                    aim_y: 1.0,
                    cast_forward_down: true,
                    ..Default::default()
                },
            );
            world.step(0.05);
        }
        let s_refracted = world.snapshot();
        assert_eq!(
            s_refracted.map.tiles[46 * s_refracted.map.width as usize + 37],
            TileKind::PortcullisOpen,
            "Refracted beam through GlassPrism MUST unlock Prism Cloister BeamSensor"
        );
    }

    #[test]
    fn test_line_of_sight_blocks_goblin_throw_necro_raise_and_meteor_through_wall() {
        let mut world = World::new_run(42, 1);
        let p1 = world.add_player("los".into(), "LOS".into(), RobeColor::Crimson, WizardHat::PointedHood);

        // Room 4 has a solid wall at y = 47, x = 50..58.
        // 1. Meteor aimed south from (53.5, 45.0) MUST stop in front of wall y = 47, never landing past y = 47.0!
        world.debug_teleport_player(p1, 53.5, 45.0);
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
            meteor.y < 47.0,
            "Meteor must stop before solid wall y=47 (got y={})",
            meteor.y
        );

        // 2. OilGoblin on north side of Room 4 wall stub (x=45, y=49..53) vs player on west side:
        // Place OilGoblin at (46.5, 51.0) and player across solid wall x=45 at (43.5, 51.0) -> no LOS!
        let mut w_mob = World::new_run(42, 1);
        let p2 = w_mob.add_player("los2".into(), "LOS2".into(), RobeColor::Teal, WizardHat::PointedHood);
        w_mob.debug_teleport_player(p2, 43.5, 51.0);
        let _gob = w_mob.debug_spawn_enemy(EnemyKind::OilGoblin, 46.5, 51.0);
        let necro_id = w_mob.debug_spawn_enemy(EnemyKind::Necromancer, 46.5, 51.5);
        let _bone = w_mob.debug_spawn_prop(PropKind::BonePile, 43.5, 51.5);

        // Step for 1.5s: OilGoblin must NOT throw an OilPot through wall x=45,
        // and Necromancer must NOT channel a raise on BonePile across wall x=45!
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
        w_lich.debug_teleport_player(p1, 21.5, 44.5);
        let _bone = w_lich.debug_spawn_prop(PropKind::BonePile, 18.0, 44.5);

        let mut target_bone_id = None;
        for _ in 0..80 {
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
        w_lich.debug_teleport_player(p1, bone_prop.x + 1.4, bone_prop.y);
        push_and_cast(&mut w_lich, p1, &[Element::Fire], (-1.0, 0.0), CastMode::Forward);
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
}
