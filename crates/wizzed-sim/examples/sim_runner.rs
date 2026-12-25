use wizzed_proto::{
    CastMode, Element, EnemyKind, GamePhase, PlayerInput, PropKind, RobeColor, RoomKind, SimEvent,
    WizardHat,
};
use wizzed_sim::{verify_floor_solvable, PuzzleTriggerKind, World};

fn queue_and_cast(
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
    let mut input = PlayerInput {
        aim_x: aim.0,
        aim_y: aim.1,
        ..Default::default()
    };
    match mode {
        CastMode::Forward => {
            input.cast_forward_trigger = true;
            input.cast_forward_down = true;
        }
        CastMode::SelfCast => input.cast_self_trigger = true,
        CastMode::AoE => input.cast_aoe_trigger = true,
    }
    world.apply_input(pid, input);
}

fn step_and_collect(w: &mut World, ticks: usize, out: &mut Vec<SimEvent>) {
    for _ in 0..ticks {
        w.step(1.0 / 60.0);
        let snap = w.snapshot();
        out.extend(snap.events);
    }
}

fn solve_puzzle(
    world: &mut World,
    p1: u32,
    p2: u32,
    kind: PuzzleTriggerKind,
    trigger_tile: (u16, u16),
    all_events: &mut Vec<SimEvent>,
) {
    let rid = world
        .map()
        .room_at(trigger_tile.0 as f32 + 0.5, trigger_tile.1 as f32 + 0.5)
        .expect("puzzle trigger must lie inside a room");
    let room = world
        .map()
        .rooms
        .iter()
        .find(|r| r.id == rid)
        .expect("puzzle room missing")
        .clone();
    let (rx, ry) = (room.x as f32, room.y as f32);

    // Bring both wizards into the puzzle room and revive if either was downed in combat!
    let safe_x = rx + 2.5;
    let safe_y = ry + room.h as f32 * 0.5;
    world.debug_teleport_player(p1, safe_x, safe_y);
    world.debug_teleport_player(p2, safe_x, safe_y + 1.0);
    let ro = world.snapshot_readonly();
    let p1_alive = ro.players.iter().any(|p| p.id == p1 && p.alive);
    let p2_alive = ro.players.iter().any(|p| p.id == p2 && p.alive);
    if !p1_alive && p2_alive {
        queue_and_cast(
            world,
            p2,
            &[Element::Shield, Element::Shock, Element::Fire],
            (1.0, 0.0),
            CastMode::Forward,
        );
        step_and_collect(world, 4, all_events);
    } else if !p2_alive && p1_alive {
        queue_and_cast(
            world,
            p1,
            &[Element::Shield, Element::Shock, Element::Fire],
            (1.0, 0.0),
            CastMode::Forward,
        );
        step_and_collect(world, 4, all_events);
    }

    match kind {
        PuzzleTriggerKind::PressurePlate => {
            if let Some(boulder) = world.map().initial_props.iter().find(|p| {
                p.kind == PropKind::StoneBoulder
                    && p.x >= rx
                    && p.x < rx + room.w as f32
                    && p.y >= ry
                    && p.y < ry + room.h as f32
            }).cloned() {
                let (bx, by) = (boulder.x, boulder.y);
                let dx = ((trigger_tile.0 as f32 + 0.5) - bx).signum();
                world.debug_teleport_player(p2, bx + dx * 0.8, by);
                queue_and_cast(world, p2, &[Element::Ice, Element::Ice], (dx, 0.0), CastMode::Forward);
                step_and_collect(world, 65, all_events);

                world.debug_teleport_player(p1, bx - dx * 1.1, by);
                queue_and_cast(world, p1, &[Element::Shield, Element::Shield], (dx, 0.0), CastMode::AoE);
                step_and_collect(world, 120, all_events);
            }
        }
        PuzzleTriggerKind::BeamSensor => {
            if let Some(prism) = world.map().initial_props.iter().find(|p| {
                p.kind == PropKind::GlassPrism
                    && p.x >= rx
                    && p.x < rx + room.w as f32
                    && p.y >= ry
                    && p.y < ry + room.h as f32
            }).cloned() {
                let (px, py) = (prism.x, prism.y);
                let stand_dy = if (py - ry) >= room.h as f32 * 0.5 { -1.0 } else { 1.0 };
                let aim_y = -stand_dy;
                world.debug_teleport_player(p2, px, py + stand_dy * 3.5);
                queue_and_cast(world, p2, &[Element::Shock], (0.0, aim_y), CastMode::Forward);
                for _ in 0..15 {
                    world.apply_input(
                        p2,
                        PlayerInput {
                            aim_x: 0.0,
                            aim_y,
                            cast_forward_down: true,
                            ..Default::default()
                        },
                    );
                    step_and_collect(world, 1, all_events);
                }
                world.apply_input(
                    p2,
                    PlayerInput {
                        aim_x: 0.0,
                        aim_y,
                        cast_forward_down: false,
                        ..Default::default()
                    },
                );
                step_and_collect(world, 5, all_events);
            }
        }
        PuzzleTriggerKind::ConductiveChannel => {
            let rcx = rx + room.w as f32 * 0.5;
            let rcy = ry + room.h as f32 * 0.5;
            if let Some(bollard) = world
                .map()
                .initial_props
                .iter()
                .filter(|p| {
                    p.kind == PropKind::ConduitGrate
                        && p.x >= rx
                        && p.x < rx + room.w as f32
                        && p.y >= ry
                        && p.y < ry + room.h as f32
                })
                .min_by(|a, b| {
                    let da = (a.x - rcx).powi(2) + (a.y - rcy).powi(2);
                    let db = (b.x - rcx).powi(2) + (b.y - rcy).powi(2);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
                .cloned()
            {
                let dir_x = ((trigger_tile.0 as f32 + 0.5) - bollard.x).signum();
                world.debug_teleport_player(p1, bollard.x - dir_x * 1.0, bollard.y);
                queue_and_cast(world, p1, &[Element::Fire, Element::Ice], (dir_x, 0.0), CastMode::AoE);
                step_and_collect(world, 3, all_events);
                world.debug_teleport_player(p2, bollard.x - dir_x * 4.5, bollard.y);
                queue_and_cast(world, p2, &[Element::Shock], (dir_x, 0.0), CastMode::Forward);
                for _ in 0..12 {
                    world.apply_input(
                        p2,
                        PlayerInput {
                            aim_x: dir_x,
                            aim_y: 0.0,
                            cast_forward_down: true,
                            ..Default::default()
                        },
                    );
                    step_and_collect(world, 1, all_events);
                }
                world.apply_input(p2, PlayerInput { cast_forward_down: false, ..Default::default() });
                step_and_collect(world, 5, all_events);
            }
        }
        PuzzleTriggerKind::BlastSeal => {
            // Either Briar Fuse (has ConduitGrate + vine-bound boulder) OR Powder Run (respawning OilCask on player side)
            let has_grate = world.map().initial_props.iter().any(|p| {
                p.kind == PropKind::ConduitGrate
                    && p.x >= rx
                    && p.x < rx + room.w as f32
                    && p.y >= ry
                    && p.y < ry + room.h as f32
            });
            if has_grate {
                if let Some(grate) = world.map().initial_props.iter().find(|p| {
                    p.kind == PropKind::ConduitGrate
                        && p.x >= rx
                        && p.x < rx + room.w as f32
                        && p.y >= ry
                        && p.y < ry + room.h as f32
                }).cloned() {
                    let dir_x = ((trigger_tile.0 as f32 + 0.5) - grate.x).signum();
                    world.debug_teleport_player(p1, grate.x - dir_x * 1.6, grate.y);
                    queue_and_cast(world, p1, &[Element::Fire], (dir_x, 0.0), CastMode::AoE);
                    step_and_collect(world, 140, all_events);
                }
            } else if let Some(cask) = world.map().initial_props.iter().find(|p| {
                p.kind == PropKind::OilCask
                    && p.x >= rx
                    && p.x < rx + room.w as f32
                    && p.y >= ry
                    && p.y < ry + room.h as f32
            }).cloned() {
                let dx = ((trigger_tile.0 as f32 + 0.5) - cask.x).signum();
                world.debug_teleport_player(p2, cask.x + dx * 1.0, cask.y);
                queue_and_cast(world, p2, &[Element::Ice, Element::Ice], (dx, 0.0), CastMode::Forward);
                step_and_collect(world, 60, all_events);
                world.debug_teleport_player(p1, cask.x - dx * 1.1, cask.y);
                queue_and_cast(world, p1, &[Element::Shield, Element::Shield], (dx, 0.0), CastMode::AoE);
                step_and_collect(world, 60, all_events);
                world.debug_teleport_player(p1, cask.x + dx * 1.0, cask.y);
                queue_and_cast(world, p1, &[Element::Fire], (dx, 0.0), CastMode::Forward);
                step_and_collect(world, 60, all_events);
            }
        }
        PuzzleTriggerKind::DoubleBeamSensor => {
            if let Some(link) = world
                .map()
                .puzzle_links
                .iter()
                .find(|l| l.trigger_kind == PuzzleTriggerKind::DoubleBeamSensor && l.trigger_tile == trigger_tile)
                .cloned()
            {
                if let Some(pb) = link.secondary_tile {
                    if let Some(pa) = world.map().prism_pedestals.iter().find(|p| p.tile.1 == pb.1 && p.tile.0 != pb.0).cloned() {
                        let (px, py) = (pa.tile.0 as f32 + 0.5, pa.tile.1 as f32 + 0.5);
                        let stand_dy = if (py - ry) >= room.h as f32 * 0.5 { -1.0 } else { 1.0 };
                        let aim_y = -stand_dy;
                        world.debug_teleport_player(p2, px, py + stand_dy * 3.0);
                        queue_and_cast(world, p2, &[Element::Shock], (0.0, aim_y), CastMode::Forward);
                        for _ in 0..15 {
                            world.apply_input(
                                p2,
                                PlayerInput {
                                    aim_x: 0.0,
                                    aim_y,
                                    cast_forward_down: true,
                                    ..Default::default()
                                },
                            );
                            step_and_collect(world, 1, all_events);
                        }
                        world.apply_input(p2, PlayerInput { cast_forward_down: false, ..Default::default() });
                        step_and_collect(world, 5, all_events);
                    }
                }
            }
        }
        PuzzleTriggerKind::ResonanceBell => {
            let (bx, by) = (trigger_tile.0 as f32 + 0.5, trigger_tile.1 as f32 + 0.5);
            world.debug_teleport_player(p1, bx - 2.5, by);
            queue_and_cast(world, p1, &[Element::Shield, Element::Shield], (1.0, 0.0), CastMode::Forward);
            step_and_collect(world, 4, all_events);
            queue_and_cast(world, p1, &[Element::Fire, Element::Fire], (1.0, 0.0), CastMode::Forward);
            step_and_collect(world, 20, all_events);
            queue_and_cast(world, p1, &[Element::Fire, Element::Fire], (1.0, 0.0), CastMode::Forward);
            step_and_collect(world, 150, all_events);
        }
        PuzzleTriggerKind::DualPressurePlate => {
            if let Some(link) = world
                .map()
                .puzzle_links
                .iter()
                .find(|l| l.trigger_kind == PuzzleTriggerKind::DualPressurePlate && l.trigger_tile == trigger_tile)
                .cloned()
            {
                if let Some(pb) = link.secondary_tile {
                    world.debug_teleport_player(p1, trigger_tile.0 as f32 + 0.5, trigger_tile.1 as f32 + 0.5);
                    world.debug_teleport_player(p2, pb.0 as f32 + 0.5, pb.1 as f32 + 0.5);
                    step_and_collect(world, 6, all_events);
                }
            }
        }
        PuzzleTriggerKind::BowlingImpact => {
            let (px, py) = (trigger_tile.0 as f32 + 0.5, trigger_tile.1 as f32 + 0.5);
            let dir_x = if px > rx + room.w as f32 * 0.5 { 1.0 } else { -1.0 };
            world.debug_teleport_player(p1, px - dir_x * 4.5, py);
            for _ in 0..24 {
                world.apply_input(
                    p1,
                    PlayerInput {
                        move_x: dir_x,
                        move_y: 0.0,
                        aim_x: dir_x,
                        aim_y: 0.0,
                        ..Default::default()
                    },
                );
                step_and_collect(world, 1, all_events);
            }
            queue_and_cast(world, p1, &[Element::Ice], (dir_x, 0.0), CastMode::SelfCast);
            step_and_collect(world, 60, all_events);
        }
    }
}

fn main() {
    let seed = 20261224u64;
    let map_check = wizzed_sim::generate_procedural_floor(seed, 1);
    verify_floor_solvable(&map_check).expect("Generated floor must be solvable");

    let mut world = World::new_run(seed, 1);
    let p1 = world.add_player(
        "acct-pyro".into(),
        "Pyro".into(),
        RobeColor::Crimson,
        WizardHat::PointedHood,
    );
    let p2 = world.add_player(
        "acct-cryo".into(),
        "Cryo".into(),
        RobeColor::Teal,
        WizardHat::SparkCrown,
    );

    let mut all_events: Vec<SimEvent> = Vec::new();
    let snap0 = world.snapshot();
    all_events.extend(snap0.events);

    // 1. Dynamically solve whichever procedural Puzzle Gate I was generated
    let puzzle_links = world.map().puzzle_links.clone();
    if let Some(link0) = puzzle_links.first() {
        solve_puzzle(&mut world, p1, p2, link0.trigger_kind, link0.trigger_tile, &mut all_events);
    }

    // 2. Co-op Molten Bell combo inside a procedural Combat Chamber
    if let Some(combat_room) = world
        .map()
        .rooms
        .iter()
        .filter(|r| r.kind == RoomKind::Combat)
        .last()
        .cloned()
    {
        let cx = combat_room.x as f32 + combat_room.w as f32 * 0.5;
        let cy = combat_room.y as f32 + combat_room.h as f32 * 0.5;
        world.debug_teleport_player(p1, cx - 1.5, cy);
        world.debug_teleport_player(p2, cx - 2.5, cy);
        queue_and_cast(&mut world, p1, &[Element::Shield, Element::Shield], (1.0, 0.0), CastMode::Forward);
        step_and_collect(&mut world, 2, &mut all_events);
        queue_and_cast(&mut world, p2, &[Element::Fire, Element::Shock], (1.0, 0.0), CastMode::Forward);
        for _ in 0..60 {
            world.apply_input(
                p2,
                PlayerInput {
                    aim_x: 1.0,
                    aim_y: 0.0,
                    cast_forward_down: true,
                    ..Default::default()
                },
            );
            step_and_collect(&mut world, 1, &mut all_events);
        }
        world.apply_input(
            p2,
            PlayerInput {
                aim_x: 1.0,
                aim_y: 0.0,
                cast_forward_down: false,
                ..Default::default()
            },
        );
        world.debug_teleport_player(p2, combat_room.x as f32 + 1.5, cy);
        step_and_collect(&mut world, 150, &mut all_events);
        // If friendly fire downed Pyro, Cryo casts CLUMPZORPTINDLE! (Shield+Shock+Fire Revive)
        queue_and_cast(
            &mut world,
            p2,
            &[Element::Shield, Element::Shock, Element::Fire],
            (1.0, 0.0),
            CastMode::Forward,
        );
        step_and_collect(&mut world, 10, &mut all_events);
    }

    // 3. Dynamically solve whichever procedural Puzzle Gate II was generated
    if let Some(link1) = puzzle_links.get(1) {
        solve_puzzle(&mut world, p1, p2, link1.trigger_kind, link1.trigger_tile, &mut all_events);
    }

    // 4. Enter Boss Sanctum dynamically, wait for 0.9s summon telegraph, and defeat the Reliquary Lich!
    let boss_room = world
        .map()
        .rooms
        .iter()
        .find(|r| Some(r.id) == world.map().boss_room_id)
        .expect("Boss Sanctum missing")
        .clone();
    let (bx0, by0) = (boss_room.x as f32, boss_room.y as f32);
    world.debug_teleport_player(p1, bx0 + 15.8, by0 + 5.0);
    world.debug_teleport_player(p2, bx0 + 15.8, by0 + 6.8);
    // Raise personal Fire/Arcane wards while the Reliquary Lich materializes (0.9s telegraph)!
    queue_and_cast(&mut world, p1, &[Element::Shield, Element::Fire], (-1.0, 0.0), CastMode::SelfCast);
    queue_and_cast(&mut world, p2, &[Element::Shield, Element::Fire], (-1.0, 0.0), CastMode::SelfCast);
    step_and_collect(&mut world, 62, &mut all_events);

    for cycle in 0..24 {
        let s = world.snapshot();
        all_events.extend(s.events);
        if matches!(s.phase, GamePhase::Victory { .. }) {
            break;
        }
        let Some(lich) = s.enemies.iter().find(|e| e.kind == EnemyKind::ReliquaryLich) else {
            break;
        };
        let was_warded = lich.ward_active;
        // Strafe between safe corners of the Boss Sanctum so Lich orbs & fire trails miss!
        let p1_y = if cycle % 2 == 0 { by0 + 4.2 } else { by0 + 7.5 };
        let p2_y = if cycle % 2 == 0 { by0 + 7.5 } else { by0 + 4.2 };
        let p1_pos = if (bx0 + 15.8 - lich.x).abs() >= (lich.x - (bx0 + 2.2)).abs() {
            (bx0 + 15.8, p1_y)
        } else {
            (bx0 + 2.2, p1_y)
        };
        let p2_pos = (p1_pos.0, p2_y);
        world.debug_teleport_player(p1, p1_pos.0, p1_pos.1);
        world.debug_teleport_player(p2, p2_pos.0, p2_pos.1);

        // Co-op revive if either wizard gets downed!
        let p1_alive = s.players.iter().any(|p| p.id == p1 && p.alive);
        let p2_alive = s.players.iter().any(|p| p.id == p2 && p.alive);
        if !p1_alive && p2_alive {
            queue_and_cast(
                &mut world,
                p2,
                &[Element::Shield, Element::Shock, Element::Fire],
                (0.0, p1_pos.1 - p2_pos.1),
                CastMode::Forward,
            );
            step_and_collect(&mut world, 4, &mut all_events);
        } else if !p2_alive && p1_alive {
            queue_and_cast(
                &mut world,
                p1,
                &[Element::Shield, Element::Shock, Element::Fire],
                (0.0, p2_pos.1 - p1_pos.1),
                CastMode::Forward,
            );
            step_and_collect(&mut world, 4, &mut all_events);
        }

        let aim1 = (lich.x - p1_pos.0, lich.y - p1_pos.1);
        let aim2 = (lich.x - p2_pos.0, lich.y - p2_pos.1);
        if was_warded {
            queue_and_cast(
                &mut world,
                p1,
                &[Element::Fire, Element::Fire, Element::Shock],
                aim1,
                CastMode::Forward,
            );
            queue_and_cast(
                &mut world,
                p2,
                &[Element::Shield, Element::Shock],
                aim2,
                CastMode::Forward,
            );
            step_and_collect(&mut world, 68, &mut all_events);
        } else {
            queue_and_cast(
                &mut world,
                p1,
                &[Element::Fire, Element::Fire, Element::Fire],
                aim1,
                CastMode::Forward,
            );
            queue_and_cast(
                &mut world,
                p2,
                &[Element::Ice, Element::Ice, Element::Ice],
                aim2,
                CastMode::Forward,
            );
            step_and_collect(&mut world, 35, &mut all_events);
        }
    }

    println!("=== WIZZED HEADLESS SIM RUNNER (seed={}) ===", seed);
    println!("{}", world.render_ascii());

    let final_snap = world.snapshot();
    all_events.extend(final_snap.events);
    let spell_casts = all_events.iter().filter(|e| matches!(e, SimEvent::SpellCast { .. })).count();
    let doors_opened = all_events.iter().filter(|e| matches!(e, SimEvent::DoorOpened { .. })).count();
    let ward_breaks = all_events.iter().filter(|e| matches!(e, SimEvent::BossWardBreak { .. })).count();
    let explosions = all_events.iter().filter(|e| matches!(e, SimEvent::Explosion { .. })).count();
    let victories = all_events.iter().filter(|e| matches!(e, SimEvent::RunVictory { .. })).count();

    let deltas = world.drain_stat_deltas();
    println!("Phase: {:?}", final_snap.phase);
    println!(
        "Summary: {} events | {} spell casts | {} gates unlocked | {} explosions | {} boss ward breaks | {} victories",
        all_events.len(),
        spell_casts,
        doors_opened,
        explosions,
        ward_breaks,
        victories
    );
    println!("Stat deltas: {:?}", deltas);

    // Explicit end-to-end assertions so `sim_runner` acts as a real regression gate!
    match final_snap.phase {
        GamePhase::Victory {
            floor, clear_secs, ..
        } => {
            assert_eq!(floor, 1, "Expected Victory on Floor 1");
            assert!(
                clear_secs > 0.5 && clear_secs < 120.0,
                "Clear time out of sane bounds: {}s",
                clear_secs
            );
        }
        other => panic!("Expected GamePhase::Victory, got {:?}", other),
    }
    assert!(
        doors_opened >= 2,
        "Expected >= 2 puzzle gates unlocked, got {}",
        doors_opened
    );
    assert!(
        ward_breaks >= 1,
        "Expected >= 1 Reliquary Lich ward break, got {}",
        ward_breaks
    );
    assert!(victories >= 1, "Expected >= 1 RunVictory event");
    assert!(spell_casts > 0, "Expected > 0 spell casts");
    assert!(explosions > 0, "Expected > 0 explosions");
    assert!(
        deltas
            .iter()
            .any(|d| d.run_won && d.lich_clear_secs.is_some()),
        "Expected StatDelta recording run_won and lich_clear_secs"
    );
}
