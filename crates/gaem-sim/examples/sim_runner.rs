use gaem_proto::{CastMode, Element, EnemyKind, GamePhase, PlayerInput, PropKind, RobeColor, SimEvent, WizardHat};
use gaem_sim::{verify_floor_solvable, World};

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

fn main() {
    let seed = 20261224u64;
    let map_check = gaem_sim::generate_procedural_floor(seed, 1);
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

    fn step_and_collect(w: &mut World, ticks: usize, out: &mut Vec<SimEvent>) {
        for _ in 0..ticks {
            w.step(1.0 / 60.0);
            let snap = w.snapshot();
            out.extend(snap.events);
        }
    }

    let mut all_events: Vec<SimEvent> = Vec::new();

    // 1. Solve Puzzle Gate I (Ice-Boulder Pressure Plate)
    let snap0 = world.snapshot();
    all_events.extend(snap0.events);
    if let Some(boulder) = snap0
        .props
        .iter()
        .find(|p| p.kind == PropKind::StoneBoulder && p.x > 38.0 && p.y < 20.0)
    {
        world.debug_teleport_player(p2, boulder.x + 0.8, boulder.y);
        queue_and_cast(&mut world, p2, &[Element::Ice, Element::Ice], (1.0, 0.0), CastMode::Forward);
        step_and_collect(&mut world, 55, &mut all_events);

        world.debug_teleport_player(p1, boulder.x - 1.1, boulder.y);
        queue_and_cast(&mut world, p1, &[Element::Shield, Element::Shield], (1.0, 0.0), CastMode::AoE);
        step_and_collect(&mut world, 120, &mut all_events);
    }

    // 2. Co-op Molten Bell combo inside Combat Chamber II
    world.debug_teleport_player(p1, 45.0, 29.0);
    world.debug_teleport_player(p2, 44.0, 29.0);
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
    world.apply_input(p2, PlayerInput { aim_x: 1.0, aim_y: 0.0, cast_forward_down: false, ..Default::default() });
    // Step back slightly before Molten Bell pops (or revive if FF downs Pyro!)
    world.debug_teleport_player(p2, 41.0, 29.0);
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

    // 3. Solve Puzzle Gate II (Glass Prism Refraction)
    world.debug_teleport_player(p2, 49.5, 45.0);
    queue_and_cast(&mut world, p2, &[Element::Shock], (0.0, 1.0), CastMode::Forward);
    for _ in 0..15 {
        world.apply_input(
            p2,
            PlayerInput {
                aim_x: 0.0,
                aim_y: 1.0,
                cast_forward_down: true,
                ..Default::default()
            },
        );
        step_and_collect(&mut world, 1, &mut all_events);
    }
    world.apply_input(p2, PlayerInput { aim_x: 0.0, aim_y: 1.0, cast_forward_down: false, ..Default::default() });
    step_and_collect(&mut world, 5, &mut all_events);

    // 4. Enter Boss Sanctum and defeat the Reliquary Lich!
    world.debug_teleport_player(p1, 20.5, 44.5);
    world.debug_teleport_player(p2, 20.5, 46.5);
    step_and_collect(&mut world, 5, &mut all_events);

    for _ in 0..16 {
        let s = world.snapshot();
        all_events.extend(s.events);
        if matches!(s.phase, GamePhase::Victory { .. }) {
            break;
        }
        let Some(lich) = s.enemies.iter().find(|e| e.kind == EnemyKind::ReliquaryLich) else {
            break;
        };
        let was_warded = lich.ward_active;
        let p1_pos = (lich.x + 5.0, lich.y.clamp(37.5, 50.5));
        let p2_pos = (lich.x + 5.5, (lich.y - 3.5).max(37.5));
        world.debug_teleport_player(p1, p1_pos.0, p1_pos.1);
        world.debug_teleport_player(p2, p2_pos.0, p2_pos.1);
        let aim2_x = lich.x - p2_pos.0;
        let aim2_y = lich.y - p2_pos.1;
        if was_warded {
            queue_and_cast(
                &mut world,
                p1,
                &[Element::Fire, Element::Fire, Element::Shock],
                (-1.0, 0.0),
                CastMode::Forward,
            );
            // Co-op teammate drops a Tesla Storm Turret to zap the Lich!
            queue_and_cast(
                &mut world,
                p2,
                &[Element::Shield, Element::Shock],
                (aim2_x, aim2_y),
                CastMode::Forward,
            );
            step_and_collect(&mut world, 60, &mut all_events);
        } else {
            queue_and_cast(
                &mut world,
                p1,
                &[Element::Fire, Element::Fire, Element::Fire],
                (-1.0, 0.0),
                CastMode::Forward,
            );
            queue_and_cast(
                &mut world,
                p2,
                &[Element::Fire, Element::Fire],
                (aim2_x, aim2_y),
                CastMode::Forward,
            );
            step_and_collect(&mut world, 35, &mut all_events);
        }
    }

    println!("=== GAEM HEADLESS SIM RUNNER (seed={}) ===", seed);
    println!("{}", world.render_ascii());

    let final_snap = world.snapshot();
    all_events.extend(final_snap.events);
    let spell_casts = all_events.iter().filter(|e| matches!(e, SimEvent::SpellCast { .. })).count();
    let doors_opened = all_events.iter().filter(|e| matches!(e, SimEvent::DoorOpened { .. })).count();
    let ward_breaks = all_events.iter().filter(|e| matches!(e, SimEvent::BossWardBreak { .. })).count();
    let explosions = all_events.iter().filter(|e| matches!(e, SimEvent::Explosion { .. })).count();
    let victories = all_events.iter().filter(|e| matches!(e, SimEvent::RunVictory { .. })).count();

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
    println!("Stat deltas: {:?}", world.drain_stat_deltas());
}
