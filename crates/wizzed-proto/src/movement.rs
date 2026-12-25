//! Shared deterministic player movement and collision physics.
//!
//! Pure Rust with zero RNG/platform dependencies so both authoritative `wizzed-sim`
//! (20Hz) and client-side prediction in `wizzed-web` (60/120Hz WASM) execute the
//! exact same movement constants, acceleration curves, and collision resolution.

use crate::{PropKind, TileKind, TileMapSnapshot, TileOverlayKind};

pub const PLAYER_RADIUS: f32 = 0.36;
pub const PLAYER_MAX_SPEED: f32 = 5.8;
pub const PLAYER_ACCEL: f32 = 18.0;
pub const PLAYER_ACCEL_ICE: f32 = 4.2;

pub const CHANNEL_SPEED_MULT: f32 = 0.55;
pub const FROZEN_SPEED_MULT: f32 = 0.45;
pub const OIL_SPEED_MULT: f32 = 0.82;
pub const WATER_SPEED_MULT: f32 = 0.78;
pub const WEB_SPEED_MULT: f32 = 0.60;
pub const ICE_SKATES_SPEED_MULT: f32 = 1.35;
pub const SPEED_BOOST_MULT: f32 = 1.45;

pub const SELF_FREEZE_DAMPING_STONE: f32 = 1.5;
pub const SELF_FREEZE_DAMPING_ICE: f32 = 0.15;
pub const SELF_FREEZE_DAMPING_ICE_SKATES: f32 = 0.10;
pub const SELF_FREEZE_NUDGE_STONE: f32 = 1.4;
pub const SELF_FREEZE_NUDGE_ICE: f32 = 2.5;

pub const WALL_BOUNCE_RESTITUTION: f32 = 0.35;
const MAX_MOTION_SUBSTEP_SECS: f32 = 1.0 / 60.0;

/// Framerate-independent exponential lerp factor `1 - exp(-rate * dt)`.
#[inline]
pub fn exp_lerp_factor(rate: f32, dt: f32) -> f32 {
    if dt <= 0.0 || rate <= 0.0 {
        0.0
    } else {
        1.0 - (-rate * dt).exp()
    }
}

/// Returns true for props that physically block player/enemy movement circles.
#[inline]
pub fn is_solid_prop(kind: PropKind) -> bool {
    matches!(
        kind,
        PropKind::StoneBoulder
            | PropKind::OilCask
            | PropKind::GlassPrism
            | PropKind::ShieldMonolith
            | PropKind::MagmaMine
            | PropKind::TeslaTurret
            | PropKind::IceWall
            | PropKind::Brazier
            | PropKind::Campfire
            | PropKind::LanternPost
            | PropKind::ConduitGrate
            | PropKind::CursedAltarProp
    )
}

/// Lightweight read-only tile/overlay accessor shared between `wizzed-sim` and `wizzed-web`.
pub trait TileQuery {
    fn tile_at(&self, tx: i32, ty: i32) -> TileKind;
    fn overlay_at(&self, tx: i32, ty: i32) -> TileOverlayKind;
}

impl TileQuery for TileMapSnapshot {
    #[inline]
    fn tile_at(&self, tx: i32, ty: i32) -> TileKind {
        let w = self.width as i32;
        let h = self.height as i32;
        if tx < 0 || ty < 0 || tx >= w || ty >= h {
            return TileKind::Void;
        }
        self.tiles
            .get((ty * w + tx) as usize)
            .copied()
            .unwrap_or(TileKind::Void)
    }

    #[inline]
    fn overlay_at(&self, tx: i32, ty: i32) -> TileOverlayKind {
        let w = self.width as i32;
        let h = self.height as i32;
        if tx < 0 || ty < 0 || tx >= w || ty >= h {
            return TileOverlayKind::None;
        }
        self.overlays
            .get((ty * w + tx) as usize)
            .copied()
            .unwrap_or(TileOverlayKind::None)
    }
}

/// Per-step player input and status modifiers for [`step_player_motion`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PlayerMotionParams {
    pub move_x: f32,
    pub move_y: f32,
    pub channeling: bool,
    pub status_frozen: bool,
    pub self_frozen: bool,
    pub has_frost_skates: bool,
    pub speed_boost: bool,
}

/// Position and velocity state stepped by [`step_player_motion`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PlayerMotionState {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
}

/// Check if a circle `(x, y, radius)` overlaps any solid tile (and optionally `TileKind::Pit`).
#[inline]
pub fn collides_solid_tile<Q: TileQuery>(
    x: f32,
    y: f32,
    radius: f32,
    avoid_pits: bool,
    query: &Q,
) -> bool {
    let min_x = (x - radius).floor() as i32;
    let max_x = (x + radius).floor() as i32;
    let min_y = (y - radius).floor() as i32;
    let max_y = (y + radius).floor() as i32;

    for ty in min_y..=max_y {
        for tx in min_x..=max_x {
            let tile = query.tile_at(tx, ty);
            if tile.is_solid() || (avoid_pits && tile == TileKind::Pit) {
                return true;
            }
        }
    }
    false
}

/// Clamp a 2D move vector to unit length without altering analog magnitudes `<= 1.0`.
#[inline]
pub fn clamp_move_dir(move_x: f32, move_y: f32) -> (f32, f32) {
    let mx = if move_x.is_finite() { move_x } else { 0.0 };
    let my = if move_y.is_finite() { move_y } else { 0.0 };
    let len_sq = mx * mx + my * my;
    if len_sq > 1.0 {
        let inv = len_sq.sqrt().recip();
        (mx * inv, my * inv)
    } else {
        (mx, my)
    }
}

/// Compute effective max walking speed for the given status and floor overlay.
#[inline]
pub fn effective_walk_speed(params: &PlayerMotionParams, overlay: TileOverlayKind) -> f32 {
    let mut speed = PLAYER_MAX_SPEED;
    if params.channeling {
        speed *= CHANNEL_SPEED_MULT;
    }
    if params.status_frozen {
        speed *= FROZEN_SPEED_MULT;
    }
    if overlay == TileOverlayKind::Oil {
        speed *= OIL_SPEED_MULT;
    }
    if overlay == TileOverlayKind::Web {
        speed *= WEB_SPEED_MULT;
    }
    if overlay == TileOverlayKind::Ice && params.has_frost_skates {
        speed *= ICE_SKATES_SPEED_MULT;
    }
    if params.speed_boost {
        speed *= SPEED_BOOST_MULT;
    }
    speed
}

/// Single substep circle-vs-tile collision with flush wall clamping.
pub fn move_circle_against_tiles_single_step<Q: TileQuery>(
    mut x: f32,
    mut y: f32,
    mut vx: f32,
    mut vy: f32,
    radius: f32,
    sub_dt: f32,
    avoid_pits: bool,
    query: &Q,
) -> (f32, f32, f32, f32) {
    if vx.abs() > 1e-6 {
        let cand_x = x + vx * sub_dt;
        if !collides_solid_tile(cand_x, y, radius, avoid_pits, query) {
            x = cand_x;
        } else {
            let flush_x = if vx > 0.0 {
                let wall_x = (cand_x + radius).floor();
                (wall_x - radius - 1e-4).max(x)
            } else {
                let wall_x = (cand_x - radius).floor() + 1.0;
                (wall_x + radius + 1e-4).min(x)
            };
            if !collides_solid_tile(flush_x, y, radius, avoid_pits, query) {
                x = flush_x;
            }
            vx = -vx * WALL_BOUNCE_RESTITUTION;
        }
    }

    if vy.abs() > 1e-6 {
        let cand_y = y + vy * sub_dt;
        if !collides_solid_tile(x, cand_y, radius, avoid_pits, query) {
            y = cand_y;
        } else {
            let flush_y = if vy > 0.0 {
                let wall_y = (cand_y + radius).floor();
                (wall_y - radius - 1e-4).max(y)
            } else {
                let wall_y = (cand_y - radius).floor() + 1.0;
                (wall_y + radius + 1e-4).min(y)
            };
            if !collides_solid_tile(x, flush_y, radius, avoid_pits, query) {
                y = flush_y;
            }
            vy = -vy * WALL_BOUNCE_RESTITUTION;
        }
    }

    (x, y, vx, vy)
}

/// Resolve a circle `(x, y, radius)` against a slice of solid prop circles `[(px, py, pradius)]`,
/// guarding against squeezing into solid tiles/pits.
pub fn resolve_circle_against_props<Q: TileQuery>(
    mut x: f32,
    mut y: f32,
    mut vx: f32,
    mut vy: f32,
    radius: f32,
    avoid_pits: bool,
    bounce_off_props: bool,
    query: &Q,
    solid_props: &[(f32, f32, f32)],
) -> (f32, f32, f32, f32) {
    if solid_props.is_empty() {
        return (x, y, vx, vy);
    }

    for _ in 0..2 {
        let mut any_hit = false;
        for &(px, py, pr) in solid_props {
            let min_d = radius + pr;
            let dx = x - px;
            let dy = y - py;
            let dist_sq = dx * dx + dy * dy;
            if dist_sq < min_d * min_d {
                any_hit = true;
                let (nx, ny) = if dist_sq > 1e-8 {
                    let inv = dist_sq.sqrt().recip();
                    (dx * inv, dy * inv)
                } else {
                    let vlen_sq = vx * vx + vy * vy;
                    if vlen_sq > 1e-6 {
                        let inv = vlen_sq.sqrt().recip();
                        (-vx * inv, -vy * inv)
                    } else {
                        (1.0, 0.0)
                    }
                };

                let cand_x = px + nx * (min_d + 1e-4);
                let cand_y = py + ny * (min_d + 1e-4);
                if !collides_solid_tile(cand_x, cand_y, radius, avoid_pits, query) {
                    x = cand_x;
                    y = cand_y;
                } else {
                    if !collides_solid_tile(cand_x, y, radius, avoid_pits, query) {
                        x = cand_x;
                    }
                    if !collides_solid_tile(x, cand_y, radius, avoid_pits, query) {
                        y = cand_y;
                    }
                }

                let vn = vx * nx + vy * ny;
                if vn < 0.0 {
                    if bounce_off_props {
                        vx -= 1.55 * vn * nx;
                        vy -= 1.55 * vn * ny;
                    } else {
                        vx -= vn * nx;
                        vy -= vn * ny;
                    }
                }
            }
        }
        if !any_hit {
            break;
        }
    }

    (x, y, vx, vy)
}

/// Substepped circle movement against both solid tiles and solid prop circles.
#[allow(clippy::too_many_arguments)]
pub fn move_circle_against_tiles_and_props<Q: TileQuery>(
    mut x: f32,
    mut y: f32,
    mut vx: f32,
    mut vy: f32,
    radius: f32,
    dt: f32,
    avoid_pits: bool,
    bounce_off_props: bool,
    query: &Q,
    solid_props: &[(f32, f32, f32)],
) -> (f32, f32, f32, f32) {
    if dt <= 0.0 {
        return resolve_circle_against_props(
            x,
            y,
            vx,
            vy,
            radius,
            avoid_pits,
            bounce_off_props,
            query,
            solid_props,
        );
    }

    let max_disp = vx.abs().max(vy.abs()) * dt;
    let substeps = ((max_disp / (radius * 0.45).max(0.1)).ceil() as usize).clamp(1, 16);
    let sub_dt = dt / substeps as f32;

    for _ in 0..substeps {
        (x, y, vx, vy) =
            move_circle_against_tiles_single_step(x, y, vx, vy, radius, sub_dt, avoid_pits, query);
        (x, y, vx, vy) = resolve_circle_against_props(
            x,
            y,
            vx,
            vy,
            radius,
            avoid_pits,
            bounce_off_props,
            query,
            solid_props,
        );
    }

    (x, y, vx, vy)
}

/// Advance player position and velocity by `dt` seconds using the canonical WIZZED movement model.
///
/// Substeps automatically at `<= 1/60s` with midpoint integration so 20Hz (`wizzed-sim`),
/// 60Hz, and 120Hz (`wizzed-web`) produce tightly matching trajectories on stone, ice,
/// and wall slides.
pub fn step_player_motion<Q: TileQuery>(
    mut state: PlayerMotionState,
    params: &PlayerMotionParams,
    dt: f32,
    query: &Q,
    solid_props: &[(f32, f32, f32)],
) -> PlayerMotionState {
    if dt <= 0.0 {
        return state;
    }

    let steps = ((dt / MAX_MOTION_SUBSTEP_SECS).ceil() as usize).clamp(1, 32);
    let sub_dt = dt / steps as f32;
    let (mx, my) = clamp_move_dir(params.move_x, params.move_y);

    for _ in 0..steps {
        let tx = state.x.floor() as i32;
        let ty = state.y.floor() as i32;
        let tile = query.tile_at(tx, ty);
        let overlay = query.overlay_at(tx, ty);
        let on_ice = overlay == TileOverlayKind::Ice;
        let wading_water = tile == TileKind::Water && !on_ice;

        if params.self_frozen {
            let damping = if on_ice {
                if params.has_frost_skates {
                    SELF_FREEZE_DAMPING_ICE_SKATES
                } else {
                    SELF_FREEZE_DAMPING_ICE
                }
            } else {
                SELF_FREEZE_DAMPING_STONE
            };
            let half_decay = (-0.5 * damping * sub_dt).exp();
            state.vx *= half_decay;
            state.vy *= half_decay;
            let nudge = if on_ice {
                SELF_FREEZE_NUDGE_ICE
            } else {
                SELF_FREEZE_NUDGE_STONE
            };
            state.vx += mx * nudge * sub_dt;
            state.vy += my * nudge * sub_dt;

            let (nx, ny, nvx, nvy) = move_circle_against_tiles_and_props(
                state.x,
                state.y,
                state.vx,
                state.vy,
                PLAYER_RADIUS,
                sub_dt,
                true,
                true,
                query,
                solid_props,
            );
            state.x = nx;
            state.y = ny;
            state.vx = nvx * half_decay;
            state.vy = nvy * half_decay;
        } else {
            let mut max_speed = effective_walk_speed(params, overlay);
            if wading_water {
                max_speed *= WATER_SPEED_MULT;
            }
            let accel = if on_ice {
                PLAYER_ACCEL_ICE
            } else {
                PLAYER_ACCEL
            };
            let k = exp_lerp_factor(accel, sub_dt);
            let prev_vx = state.vx;
            let prev_vy = state.vy;
            let next_vx = prev_vx + (mx * max_speed - prev_vx) * k;
            let next_vy = prev_vy + (my * max_speed - prev_vy) * k;

            // Midpoint velocity integration ensures 20Hz / 60Hz / 120Hz positional parity during ramps.
            let mid_vx = 0.5 * (prev_vx + next_vx);
            let mid_vy = 0.5 * (prev_vy + next_vy);

            let (nx, ny, post_vx, post_vy) = move_circle_against_tiles_and_props(
                state.x,
                state.y,
                mid_vx,
                mid_vy,
                PLAYER_RADIUS,
                sub_dt,
                true,
                false,
                query,
                solid_props,
            );
            state.x = nx;
            state.y = ny;
            // Preserve wall/prop collision velocity damping while keeping ramped target velocity on free axes.
            state.vx = if (post_vx - mid_vx).abs() > 1e-4 {
                post_vx
            } else {
                next_vx
            };
            state.vy = if (post_vy - mid_vy).abs() > 1e-4 {
                post_vy
            } else {
                next_vy
            };
        }
    }

    state
}

/// Timestamped movement input sent to the server, kept for authoritative input-replay
/// reconciliation across high-RTT / jittery cellular connections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendingMoveInput {
    pub seq: u32,
    pub sent_time: f32,
    pub move_x: f32,
    pub move_y: f32,
}

/// Returns `true` only when the server position jumped farther than physically possible
/// over `delta_server_secs` (e.g., Blink teleport, floor transition, respawn, or boss pull),
/// preventing normal walking during a slow cellular packet burst from falsely triggering a snap!
pub fn is_server_teleport(
    prev_x: f32,
    prev_y: f32,
    cur_x: f32,
    cur_y: f32,
    delta_server_secs: f32,
) -> bool {
    let dt = delta_server_secs.max(0.05);
    let max_plausible = dt * (PLAYER_MAX_SPEED * SPEED_BOOST_MULT) * 1.45 + 2.4;
    let dx = cur_x - prev_x;
    let dy = cur_y - prev_y;
    dx * dx + dy * dy > max_plausible * max_plausible
}

/// Replays unacknowledged movement inputs from the server's authoritative state at
/// `acked_sent_time` up to `now` using [`step_player_motion`], producing an exact
/// RTT-independent predicted state even on 500–1500ms slow cellular connections.
#[allow(clippy::too_many_arguments)]
pub fn reconcile_player_timeline<Q: TileQuery>(
    server_state: PlayerMotionState,
    base_params: &PlayerMotionParams,
    acked_sent_time: Option<f32>,
    acked_move: (f32, f32),
    unacked_inputs: &[PendingMoveInput],
    now: f32,
    current_move: (f32, f32),
    fallback_rtt: f32,
    query: &Q,
    solid_props: &[(f32, f32, f32)],
) -> PlayerMotionState {
    let mut sim = server_state;
    let mut params = *base_params;

    // Server applies `last_acked_seq` and runs one 50ms tick before emitting the snapshot.
    let mut cursor_t = acked_sent_time
        .map(|t| t + 0.05)
        .unwrap_or_else(|| now - fallback_rtt.clamp(0.0, 0.50));
    let (mut mx, mut my) = acked_move;

    for inp in unacked_inputs {
        if inp.sent_time <= cursor_t {
            mx = inp.move_x;
            my = inp.move_y;
            continue;
        }
        let seg_dt = (inp.sent_time - cursor_t).clamp(0.0, 0.50);
        if seg_dt > 1e-4 {
            params.move_x = mx;
            params.move_y = my;
            sim = step_player_motion(sim, &params, seg_dt, query, solid_props);
        }
        cursor_t = inp.sent_time;
        mx = inp.move_x;
        my = inp.move_y;
    }

    let tail_dt = (now - cursor_t).clamp(0.0, 0.50);
    if tail_dt > 1e-4 {
        params.move_x = current_move.0;
        params.move_y = current_move.1;
        sim = step_player_motion(sim, &params, tail_dt, query, solid_props);
    }

    sim
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_box_room(width: u16, height: u16, overlay: TileOverlayKind) -> TileMapSnapshot {
        let total = (width as usize) * (height as usize);
        let mut tiles = vec![TileKind::Floor; total];
        for x in 0..width as usize {
            tiles[x] = TileKind::Wall;
            tiles[(height as usize - 1) * width as usize + x] = TileKind::Wall;
        }
        for y in 0..height as usize {
            tiles[y * width as usize] = TileKind::Wall;
            tiles[y * width as usize + (width as usize - 1)] = TileKind::Wall;
        }
        TileMapSnapshot {
            width,
            height,
            tiles_rev: 1,
            biome: crate::BiomeKind::default(),
            biome_seed: 0,
            tiles,
            overlays: vec![overlay; total],
            rooms: vec![],
            active_room_id: 0,
        }
    }

    fn simulate_1s(
        map: &TileMapSnapshot,
        start: PlayerMotionState,
        params: &PlayerMotionParams,
        hz: usize,
        props: &[(f32, f32, f32)],
    ) -> PlayerMotionState {
        let dt = 1.0 / hz as f32;
        let mut st = start;
        for _ in 0..hz {
            st = step_player_motion(st, params, dt, map, props);
        }
        st
    }

    #[test]
    fn motion_parity_across_120hz_60hz_and_20hz_stone_ice_and_wall_slide() {
        let start = PlayerMotionState {
            x: 2.5,
            y: 2.5,
            vx: 0.0,
            vy: 0.0,
        };

        // 1. Open stone walk for 1.0s
        let stone_map = make_box_room(16, 16, TileOverlayKind::None);
        let walk_diag = PlayerMotionParams {
            move_x: 0.8,
            move_y: 0.6,
            ..Default::default()
        };
        let s120 = simulate_1s(&stone_map, start, &walk_diag, 120, &[]);
        let s60 = simulate_1s(&stone_map, start, &walk_diag, 60, &[]);
        let s20 = simulate_1s(&stone_map, start, &walk_diag, 20, &[]);
        assert!((s120.x - s60.x).abs() < 0.01 && (s120.y - s60.y).abs() < 0.01);
        assert!((s60.x - s20.x).abs() < 0.01 && (s60.y - s20.y).abs() < 0.01);

        // 2. Ice walk for 1.0s (slow 4.2 accel ramp)
        let ice_map = make_box_room(16, 16, TileOverlayKind::Ice);
        let i120 = simulate_1s(&ice_map, start, &walk_diag, 120, &[]);
        let i60 = simulate_1s(&ice_map, start, &walk_diag, 60, &[]);
        let i20 = simulate_1s(&ice_map, start, &walk_diag, 20, &[]);
        assert!((i120.x - i60.x).abs() < 0.01 && (i120.y - i60.y).abs() < 0.01);
        assert!((i60.x - i20.x).abs() < 0.01 && (i60.y - i20.y).abs() < 0.01);

        // 3. Diagonal slide along the north wall (y = 1.0 wall edge -> flush at y ~= 1.36)
        let wall_start = PlayerMotionState {
            x: 2.0,
            y: 1.5,
            vx: 0.0,
            vy: 0.0,
        };
        let wall_slide = PlayerMotionParams {
            move_x: 0.85,
            move_y: -0.52,
            ..Default::default()
        };
        let w120 = simulate_1s(&stone_map, wall_start, &wall_slide, 120, &[]);
        let w60 = simulate_1s(&stone_map, wall_start, &wall_slide, 60, &[]);
        let w20 = simulate_1s(&stone_map, wall_start, &wall_slide, 20, &[]);
        assert!(
            (w120.x - w60.x).abs() < 0.03 && (w120.y - w60.y).abs() < 0.02,
            "120Hz vs 60Hz wall slide mismatch: {w120:?} vs {w60:?}"
        );
        assert!(
            (w60.x - w20.x).abs() < 0.03 && (w60.y - w20.y).abs() < 0.02,
            "60Hz vs 20Hz wall slide mismatch: {w60:?} vs {w20:?}"
        );
        assert!(w20.y >= 1.0 + PLAYER_RADIUS - 1e-3);

        // 4. Prop pushout keeps circle outside solid prop radius
        let props = [(4.0, 2.5, 0.52)];
        let walk_right = PlayerMotionParams {
            move_x: 1.0,
            move_y: 0.0,
            ..Default::default()
        };
        let p20 = simulate_1s(&stone_map, start, &walk_right, 20, &props);
        let dist = ((p20.x - 4.0).powi(2) + (p20.y - 2.5).powi(2)).sqrt();
        assert!(dist >= PLAYER_RADIUS + 0.52 - 1e-3);

        // 5. Speed-boosted (Haste/Blink) walk parity across 120Hz / 60Hz / 20Hz
        let boost_params = PlayerMotionParams {
            move_x: 1.0,
            move_y: 0.0,
            speed_boost: true,
            ..Default::default()
        };
        let b120 = simulate_1s(&stone_map, start, &boost_params, 120, &[]);
        let b60 = simulate_1s(&stone_map, start, &boost_params, 60, &[]);
        let b20 = simulate_1s(&stone_map, start, &boost_params, 20, &[]);
        assert!((b120.x - b60.x).abs() < 0.015 && (b60.x - b20.x).abs() < 0.015);
        assert!(b20.x > s20.x + 1.5, "speed_boost must travel significantly farther than base walk");

        // 6. Self-frozen ice bowling parity across 120Hz / 60Hz / 20Hz
        let bowl_start = PlayerMotionState {
            x: 2.0,
            y: 5.0,
            vx: 9.0,
            vy: 0.0,
        };
        let bowl_params = PlayerMotionParams {
            move_x: 0.0,
            move_y: 0.4,
            self_frozen: true,
            has_frost_skates: true,
            ..Default::default()
        };
        let f120 = simulate_1s(&ice_map, bowl_start, &bowl_params, 120, &[]);
        let f60 = simulate_1s(&ice_map, bowl_start, &bowl_params, 60, &[]);
        let f20 = simulate_1s(&ice_map, bowl_start, &bowl_params, 20, &[]);
        assert!(
            (f120.x - f60.x).abs() < 0.02 && (f120.y - f60.y).abs() < 0.02,
            "120Hz vs 60Hz self_frozen mismatch: {f120:?} vs {f60:?}"
        );
        assert!(
            (f60.x - f20.x).abs() < 0.02 && (f60.y - f20.y).abs() < 0.02,
            "60Hz vs 20Hz self_frozen mismatch: {f60:?} vs {f20:?}"
        );
        assert!(f20.vx > 6.5, "ice bowling with skates should retain high slide velocity");
    }

    #[test]
    fn high_rtt_and_cellular_burst_reconciliation_has_zero_glitching() {
        let map = make_box_room(24, 24, TileOverlayKind::None);
        let mut server = PlayerMotionState {
            x: 2.0,
            y: 5.0,
            vx: 0.0,
            vy: 0.0,
        };
        let mut pred = server;
        let base_params = PlayerMotionParams::default();

        // Simulate 600ms RTT (300ms up + 300ms down) + a 350ms TCP-ordered cellular downlink stall
        // AND a 200ms uplink stall where `ack_seq` stays flat across multiple server ticks!
        let mut sent_inputs: Vec<PendingMoveInput> = Vec::new();
        let mut in_flight_to_srv: Vec<(f32, PendingMoveInput)> = Vec::new();
        let mut in_flight_snaps: Vec<(f32, u32, PlayerMotionState, u64)> = Vec::new();
        let mut srv_move = (0.0_f32, 0.0_f32);
        let mut srv_last_seq = 0_u32;
        let mut next_seq = 0_u32;
        let mut last_send = -1.0_f32;
        let mut max_reconcile_err = 0.0_f32;
        let mut prev_snap_pos = (server.x, server.y, 0_u64);
        let mut client_acked_seq = 0_u32;
        let mut client_acked_sent_t: Option<f32> = None;
        let mut client_acked_move = (0.0_f32, 0.0_f32);
        let mut client_acked_srv_tick = 0_u64;

        for tick in 0..90_u64 {
            let t = tick as f32 * 0.05;
            // Walk right for 1.5s, turn down for 1.0s, then stop cleanly for 2.0s
            let (mx, my) = if t < 1.5 {
                (1.0, 0.0)
            } else if t < 2.5 {
                (0.0, 1.0)
            } else {
                (0.0, 0.0)
            };

            // Client predicts locally
            let p = PlayerMotionParams {
                move_x: mx,
                move_y: my,
                ..base_params
            };
            pred = step_player_motion(pred, &p, 0.05, &map, &[]);

            if t - last_send >= 0.049 {
                next_seq += 1;
                let inp = PendingMoveInput {
                    seq: next_seq,
                    sent_time: t,
                    move_x: mx,
                    move_y: my,
                };
                sent_inputs.push(inp);
                // 300ms uplink + 200ms TCP head-of-line uplink stall between t=0.40..0.60
                let uplink_deliver = if (0.40..0.60).contains(&t) {
                    0.90
                } else {
                    t + 0.30
                };
                in_flight_to_srv.push((uplink_deliver, inp));
                last_send = t;
            }

            // Deliver inputs to server in TCP order
            in_flight_to_srv.retain(|(deliver_t, inp)| {
                if *deliver_t <= t + 1e-4 {
                    srv_move = (inp.move_x, inp.move_y);
                    srv_last_seq = inp.seq;
                    false
                } else {
                    true
                }
            });

            // Server ticks authoritatively
            let sp = PlayerMotionParams {
                move_x: srv_move.0,
                move_y: srv_move.1,
                ..base_params
            };
            server = step_player_motion(server, &sp, 0.05, &map, &[]);
            // 300ms downlink + 350ms TCP head-of-line cellular stall between t=1.00..1.35 (all arrive at t=1.65)
            let downlink_deliver = if (1.00..1.35).contains(&t) {
                1.65
            } else {
                t + 0.30
            };
            in_flight_snaps.push((downlink_deliver, srv_last_seq, server, tick));

            // Deliver delayed snapshots to client and reconcile via timeline replay
            let mut arrived = Vec::new();
            in_flight_snaps.retain(|s| {
                if s.0 <= t + 1e-4 {
                    arrived.push(*s);
                    false
                } else {
                    true
                }
            });
            for (_, ack_seq, srv_st, srv_tick) in arrived {
                let dt_srv = (srv_tick.saturating_sub(prev_snap_pos.2) as f32) * 0.05;
                assert!(
                    !is_server_teleport(prev_snap_pos.0, prev_snap_pos.1, srv_st.x, srv_st.y, dt_srv),
                    "normal walk across cellular burst must NEVER trigger teleport snap"
                );
                prev_snap_pos = (srv_st.x, srv_st.y, srv_tick);

                if ack_seq > client_acked_seq {
                    client_acked_seq = ack_seq;
                    client_acked_srv_tick = srv_tick;
                    sent_inputs.retain(|inp| {
                        if inp.seq <= ack_seq {
                            client_acked_sent_t = Some(inp.sent_time);
                            client_acked_move = (inp.move_x, inp.move_y);
                            false
                        } else {
                            true
                        }
                    });
                }

                let extra_srv_secs = (srv_tick.saturating_sub(client_acked_srv_tick) as f32) * 0.05;
                let effective_acked_t = client_acked_sent_t.map(|at| at + extra_srv_secs);
                let reconciled = reconcile_player_timeline(
                    srv_st,
                    &base_params,
                    effective_acked_t,
                    client_acked_move,
                    &sent_inputs,
                    t,
                    (mx, my),
                    0.60,
                    &map,
                    &[],
                );
                // Ignore initial pre-first-ack bootstrap snapshots (`ack_seq == 0`)
                if ack_seq > 0 {
                    let err =
                        ((reconciled.x - pred.x).powi(2) + (reconciled.y - pred.y).powi(2)).sqrt();
                    max_reconcile_err = max_reconcile_err.max(err);
                }
                pred = reconciled;
            }
        }

        assert!(
            max_reconcile_err < 0.50,
            "600ms RTT + 200ms uplink stall + 350ms downlink burst should reconcile smoothly without glitching, got max_err={max_reconcile_err}"
        );
    }
}
