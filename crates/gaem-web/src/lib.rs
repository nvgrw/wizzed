use std::collections::VecDeque;

use gaem_audio::AudioEngine;
use gaem_proto::{
    ChannelKind, Element, EnemyKind, EntityId, GamePhase, PlayerId, PropKind, PropSnapshot,
    RelicKind, RobeColor, RoomKind, ServerMsg, TileKind, TileMapSnapshot, TileOverlayKind,
    WorldSnapshot,
};
use gaem_render::{ActiveBackend, Renderer};
use serde::Serialize;
use wasm_bindgen::prelude::*;

const PLAYER_MOVE_SPEED: f32 = 5.4;
const PLAYER_RADIUS: f32 = 0.36;
const PLAYER_ACCEL_GROUND: f32 = 18.0;
const PLAYER_ACCEL_ICE: f32 = 4.2;
const SERVER_TICK_SECS: f32 = 0.05;
const INTERP_DELAY_SECS: f32 = 0.085;
const MAX_EXTRAP_SECS: f32 = 0.06;
const MAX_INTERP_FRAMES: usize = 6;
const MAX_PENDING_INPUTS: usize = 64;
const SNAP_TELEPORT_DIST: f32 = 2.4; // Hard-snap on Blink / room pull / respawn / hub return
const SNAP_TELEPORT_DIST_SQ: f32 = SNAP_TELEPORT_DIST * SNAP_TELEPORT_DIST;
const REMOTE_TELEPORT_DIST_SQ: f32 = 16.0;
const WALK_RECONCILE_DEADBAND: f32 = 0.95;
const STOP_SETTLE_DELAY_SECS: f32 = 0.12;
const BEAM_AIM_SMOOTH_RATE: f32 = 35.0;
const BEAM_SERVER_HIT_COS_TOL: f32 = 0.9703; // cos(14 deg)

#[derive(Clone, Copy)]
struct SentInputStamp {
    seq: u32,
    sent_time: f32,
}

struct EntityPoseFrame {
    server_time: f32,
    players: Vec<(PlayerId, f32, f32, f32, f32)>,
    enemies: Vec<(EntityId, f32, f32, f32, f32)>,
    props: Vec<(EntityId, f32, f32, f32)>,
    projectiles: Vec<(EntityId, f32, f32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HudPhaseKey {
    Hub,
    ActiveRun {
        floor: u8,
        rooms_cleared: u8,
        total_combat_rooms: u8,
    },
    RelicDraft {
        floor: u8,
        choices: [RelicKind; 3],
        time_left_ceil: i32,
        picked_by: Vec<PlayerId>,
    },
    Victory {
        floor: u8,
        clear_tenths: i32,
        seed: u64,
    },
    GameOver {
        floor: u8,
        rooms_cleared: u8,
        seed: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HudLocalDigest {
    hp_ceil: i32,
    max_hp_ceil: i32,
    alive: bool,
    ward_element: Option<Element>,
    ward_active: bool,
    self_frozen: bool,
    status_wet: bool,
    status_burn: bool,
    second_wind_ready: bool,
    relics: Vec<RelicKind>,
    queue: Vec<Element>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HudPartyDigest {
    id: PlayerId,
    name: String,
    hp_ceil: i32,
    max_hp_ceil: i32,
    alive: bool,
    robe: RobeColor,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HudBossDigest {
    hp_permille: i32,
    alive: bool,
    ward_active: bool,
    phase: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HudDigest {
    friendly_fire: bool,
    phase: HudPhaseKey,
    room_label: String,
    summon_pct: u8,
    players_on_summon: u8,
    player_count: usize,
    local: Option<HudLocalDigest>,
    players: Vec<HudPartyDigest>,
    boss: Option<HudBossDigest>,
}

#[derive(Serialize)]
struct HudLocalPayload<'a> {
    hp: f32,
    max_hp: f32,
    alive: bool,
    ward_element: Option<Element>,
    ward_hp: f32,
    self_frozen: f32,
    status_wet: f32,
    status_burn: f32,
    second_wind_ready: bool,
    relics: &'a [RelicKind],
    queue: &'a [Element],
}

#[derive(Serialize)]
struct HudPartyPayload<'a> {
    id: PlayerId,
    name: &'a str,
    hp: f32,
    max_hp: f32,
    alive: bool,
    robe: RobeColor,
}

#[derive(Serialize)]
struct HudBossPayload {
    hp: f32,
    max_hp: f32,
    ward_active: bool,
    phase: u8,
}

#[derive(Serialize)]
struct HudPayload<'a> {
    kind: &'static str,
    friendly_fire: bool,
    phase: &'a GamePhase,
    room_label: &'a str,
    summon_progress: f32,
    players_on_summon: u8,
    player_count: usize,
    local: Option<HudLocalPayload<'a>>,
    players: Vec<HudPartyPayload<'a>>,
    boss: Option<HudBossPayload>,
}

/// Converts a 2D screen-space vector `(sx, sy)` into a normalized orthogonal
/// world-space direction vector (1:1 top-down 3/4 projection).
#[wasm_bindgen]
pub fn screen_vec_to_world_dir(sx: f32, sy: f32) -> js_sys::Float32Array {
    let (wx, wy) = screen_to_world_dir_tuple(sx, sy);
    let arr = js_sys::Float32Array::new_with_length(2);
    arr.set_index(0, wx);
    arr.set_index(1, wy);
    arr
}

/// Returns canonical JSON metadata (robes, hats, elements, relics) from `gaem-proto`.
#[wasm_bindgen]
pub fn metadata_json() -> String {
    gaem_proto::metadata_json()
}

fn screen_to_world_dir_tuple(sx: f32, sy: f32) -> (f32, f32) {
    let len = (sx * sx + sy * sy).sqrt();
    if len <= 1e-6 {
        (0.0, 0.0)
    } else {
        (sx / len, sy / len)
    }
}

/// Thin WASM bridge wrapping pure-Rust `gaem-render` (wgpu) and `gaem-audio`.
/// All game logic stays in native Rust crates; this crate only marshals canvas,
/// snapshots, prediction/interpolation, and PCM audio buffers across the browser boundary.
#[wasm_bindgen]
pub struct GaemWebClient {
    renderer: Renderer,
    audio: AudioEngine,
    sample_rate: f32,
    muted: bool,
    bgm_enabled: bool,
    last_in_combat: bool,
    last_is_boss: bool,
    last_channel: Option<ChannelKind>,
    cached_tiles: Vec<TileKind>,
    latest_snap: Option<WorldSnapshot>,
    local_player_id: Option<PlayerId>,
    local_move_x: f32,
    local_move_y: f32,
    local_aim_x: f32,
    local_aim_y: f32,
    local_beam_aim: (f32, f32),
    beam_aim_active: bool,
    server_beams_raw: Vec<(f32, f32, f32, f32)>,
    local_time: f32,
    local_anim_time: f32,
    local_facing_left: bool,
    stopped_time: f32,
    pred_initialized: bool,
    pred_x: f32,
    pred_y: f32,
    pred_vx: f32,
    pred_vy: f32,
    target_server_x: f32,
    target_server_y: f32,
    target_server_vx: f32,
    target_server_vy: f32,
    server_snapshot_age: f32,
    rtt_est: f32,
    sent_inputs: VecDeque<SentInputStamp>,
    server_clock_initialized: bool,
    server_clock: f32,
    latest_server_time: f32,
    interp_frames: VecDeque<EntityPoseFrame>,
    last_hud_digest: Option<HudDigest>,
}

#[cfg(target_arch = "wasm32")]
fn init_wasm_diagnostics() {
    console_error_panic_hook::set_once();
    #[cfg(debug_assertions)]
    let _ = console_log::init_with_level(log::Level::Info);
    #[cfg(not(debug_assertions))]
    let _ = console_log::init_with_level(log::Level::Warn);
}

#[cfg(target_arch = "wasm32")]
fn build_web_client(renderer: Renderer, sample_rate: f32) -> GaemWebClient {
    let sr = sample_rate.max(8000.0);
    let audio = AudioEngine::new(sr);
    GaemWebClient {
        renderer,
        audio,
        sample_rate: sr,
        muted: false,
        bgm_enabled: true,
        last_in_combat: false,
        last_is_boss: false,
        last_channel: None,
        cached_tiles: Vec::new(),
        latest_snap: None,
        local_player_id: None,
        local_move_x: 0.0,
        local_move_y: 0.0,
        local_aim_x: 1.0,
        local_aim_y: 0.0,
        local_beam_aim: (1.0, 0.0),
        beam_aim_active: false,
        server_beams_raw: Vec::new(),
        local_time: 0.0,
        local_anim_time: 0.0,
        local_facing_left: false,
        stopped_time: 0.0,
        pred_initialized: false,
        pred_x: 0.0,
        pred_y: 0.0,
        pred_vx: 0.0,
        pred_vy: 0.0,
        target_server_x: 0.0,
        target_server_y: 0.0,
        target_server_vx: 0.0,
        target_server_vy: 0.0,
        server_snapshot_age: 0.0,
        rtt_est: 0.06,
        sent_inputs: VecDeque::with_capacity(MAX_PENDING_INPUTS),
        server_clock_initialized: false,
        server_clock: 0.0,
        latest_server_time: 0.0,
        interp_frames: VecDeque::with_capacity(MAX_INTERP_FRAMES),
        last_hud_digest: None,
    }
}

#[wasm_bindgen]
impl GaemWebClient {
    /// Boot `GaemWebClient` targeting an explicit single backend (`use_webgpu = true` for WebGPU,
    /// `false` for WebGL2). Callers should supply a fresh, untouched `<canvas>` element when
    /// falling back from WebGPU to WebGL2 so Safari's canvas context lock never rejects WebGL2.
    #[cfg(target_arch = "wasm32")]
    pub async fn create_with_backend(
        canvas: web_sys::HtmlCanvasElement,
        width: u32,
        height: u32,
        sample_rate: f32,
        use_webgpu: bool,
    ) -> Result<GaemWebClient, JsValue> {
        init_wasm_diagnostics();
        let renderer = Renderer::new_from_canvas_backend(
            canvas,
            width.max(1),
            height.max(1),
            use_webgpu,
        )
        .await
        .map_err(|e| {
            let tag = if use_webgpu { "webgpu" } else { "webgl2" };
            let msg = if e.starts_with('[') {
                e
            } else {
                format!("[{tag}] {e}")
            };
            JsValue::from_str(&msg)
        })?;
        Ok(build_web_client(renderer, sample_rate))
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn create(
        canvas: web_sys::HtmlCanvasElement,
        width: u32,
        height: u32,
        sample_rate: f32,
    ) -> Result<GaemWebClient, JsValue> {
        init_wasm_diagnostics();
        let renderer = Renderer::new_from_canvas(canvas, width.max(1), height.max(1))
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(build_web_client(renderer, sample_rate))
    }

    pub fn backend_name(&self) -> String {
        match self.renderer.backend() {
            ActiveBackend::WebGpu => "WebGPU".to_string(),
            ActiveBackend::WebGl2 => "WebGL2".to_string(),
            ActiveBackend::Native => "Native".to_string(),
        }
    }

    /// Canonical robe/hat/element/relic metadata JSON from `gaem-proto`.
    pub fn metadata_json(&self) -> String {
        gaem_proto::metadata_json()
    }

    /// Orthogonal 1:1 direction helper: normalizes screen vector `(sx, sy)` into world `(wx, wy)`.
    pub fn screen_vec_to_world_dir(&self, sx: f32, sy: f32) -> js_sys::Float32Array {
        screen_vec_to_world_dir(sx, sy)
    }

    /// Read-only diagnostic accessor returning `[pred_x, pred_y, target_server_x, target_server_y]`.
    pub fn debug_local_pos(&self) -> js_sys::Float32Array {
        let arr = js_sys::Float32Array::new_with_length(4);
        arr.set_index(0, self.pred_x);
        arr.set_index(1, self.pred_y);
        arr.set_index(2, self.target_server_x);
        arr.set_index(3, self.target_server_y);
        arr
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.renderer.resize(width.max(1), height.max(1));
    }

    pub fn set_safe_insets(&mut self, top: f32, right: f32, bottom: f32, left: f32) {
        self.renderer.set_safe_insets(top, right, bottom, left);
    }

    pub fn set_dof_enabled(&mut self, enabled: bool) {
        self.renderer.set_dof_enabled(enabled);
    }

    pub fn set_local_player_id(&mut self, id: u32) {
        self.local_player_id = Some(id);
    }

    pub fn set_local_motion(&mut self, move_x: f32, move_y: f32, aim_x: f32, aim_y: f32) {
        self.local_move_x = move_x;
        self.local_move_y = move_y;
        if aim_x.abs() > 1e-4 || aim_y.abs() > 1e-4 {
            self.local_aim_x = aim_x;
            self.local_aim_y = aim_y;
        }
    }

    /// Sequenced input hook called by `web/main.js` when sending an `Input` packet;
    /// tracks send timestamps for smooth RTT estimation against `last_acked_seq`.
    pub fn record_sent_input(&mut self, seq: u32, move_x: f32, move_y: f32) {
        self.local_move_x = move_x;
        self.local_move_y = move_y;
        if self.sent_inputs.len() >= MAX_PENDING_INPUTS {
            self.sent_inputs.pop_front();
        }
        self.sent_inputs.push_back(SentInputStamp {
            seq,
            sent_time: self.local_time,
        });
    }

    /// Optional sequenced input hook with explicit aim + dt.
    pub fn record_local_input(
        &mut self,
        seq: u32,
        move_x: f32,
        move_y: f32,
        aim_x: f32,
        aim_y: f32,
        _dt: f32,
    ) {
        self.set_local_motion(move_x, move_y, aim_x, aim_y);
        if self.sent_inputs.len() >= MAX_PENDING_INPUTS {
            self.sent_inputs.pop_front();
        }
        self.sent_inputs.push_back(SentInputStamp {
            seq,
            sent_time: self.local_time,
        });
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        self.audio.set_muted(muted);
    }

    pub fn set_bgm_enabled(&mut self, enabled: bool) {
        self.bgm_enabled = enabled;
        self.audio.set_bgm_enabled(enabled);
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        if (sr - self.sample_rate).abs() < 1.0 {
            return;
        }
        self.sample_rate = sr;
        self.audio = AudioEngine::new(sr);
        self.audio.set_muted(self.muted);
        self.audio.set_bgm_enabled(self.bgm_enabled);
        self.audio
            .set_in_combat(self.last_in_combat, self.last_is_boss);
        self.audio.set_channel_sound(self.last_channel);
    }

    /// Feed a serialized `ServerMsg` JSON frame from the WebSocket.
    /// Returns a compact JSON string for the thin HTML HUD overlay ONLY when HUD
    /// state has actually changed (returns `""` otherwise to avoid JS JSON/DOM churn).
    pub fn on_server_message(&mut self, json: &str) -> Result<String, JsValue> {
        let msg: ServerMsg =
            serde_json::from_str(json).map_err(|e| JsValue::from_str(&e.to_string()))?;

        match msg {
            ServerMsg::Welcome {
                player_id,
                account,
                friendly_fire,
            } => {
                self.local_player_id = Some(player_id);
                self.pred_initialized = false;
                self.pred_vx = 0.0;
                self.pred_vy = 0.0;
                self.sent_inputs.clear();
                self.server_clock_initialized = false;
                self.interp_frames.clear();
                self.server_beams_raw.clear();
                self.beam_aim_active = false;
                self.last_hud_digest = None;
                let out = serde_json::json!({
                    "kind": "welcome",
                    "player_id": player_id,
                    "account": account,
                    "friendly_fire": friendly_fire,
                });
                Ok(out.to_string())
            }
            ServerMsg::Snapshot(snap) => {
                self.latest_snap = Some(snap);
                Ok(self.post_ingest_snapshot())
            }
            ServerMsg::SnapshotCompact(compact) => {
                if let Some(dst) = self.latest_snap.as_mut() {
                    compact.into_world_in_place(dst);
                } else {
                    let snap = compact.into_world(&mut self.cached_tiles);
                    self.latest_snap = Some(snap);
                }
                Ok(self.post_ingest_snapshot())
            }
            ServerMsg::Pong(ts) => {
                Ok(serde_json::json!({ "kind": "pong", "ts": ts }).to_string())
            }
            ServerMsg::Error(e) => {
                Ok(serde_json::json!({ "kind": "error", "error": e }).to_string())
            }
        }
    }

    fn post_ingest_snapshot(&mut self) -> String {
        let snap = match self.latest_snap.as_ref() {
            Some(s) => s,
            None => return String::new(),
        };

        // 1. Audio state & events (play local beam or nearest audible teammate beam within 14 tiles)
        let (lx, ly, local_channeling) = self
            .local_player_id
            .and_then(|pid| snap.players.iter().find(|p| p.id == pid))
            .map(|p| (p.x, p.y, p.channeling))
            .unwrap_or((0.0, 0.0, None));

        let channeling = local_channeling.or_else(|| {
            const MAX_AUDIBLE_DIST_SQ: f32 = 14.0 * 14.0;
            snap.players
                .iter()
                .filter(|p| p.alive && p.channeling.is_some())
                .filter_map(|p| {
                    let dx = p.x - lx;
                    let dy = p.y - ly;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= MAX_AUDIBLE_DIST_SQ {
                        Some((d2, p.channeling))
                    } else {
                        None
                    }
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .and_then(|(_, ch)| ch)
        });

        self.audio.process_events(&snap.events, lx, ly);
        self.last_channel = channeling;
        self.audio.set_channel_sound(channeling);

        // Preserve unmodified server beam endpoints for 60/120fps local beam rotation prediction.
        self.server_beams_raw.clear();
        self.server_beams_raw
            .extend(snap.beams.iter().map(|b| (b.x1, b.y1, b.x2, b.y2)));

        let active_room = snap
            .map
            .rooms
            .iter()
            .find(|r| r.id == snap.map.active_room_id);
        let is_boss = active_room
            .map(|r| r.kind == RoomKind::BossSanctum)
            .unwrap_or(false)
            && snap
                .enemies
                .iter()
                .any(|e| e.kind == EnemyKind::ReliquaryLich && e.hp > 0.0);
        let in_combat = matches!(snap.phase, GamePhase::ActiveRun { .. })
            && active_room
                .map(|r| matches!(r.kind, RoomKind::Combat | RoomKind::BossSanctum) && !r.cleared)
                .unwrap_or(false);
        self.last_in_combat = in_combat;
        self.last_is_boss = is_boss;
        self.audio.set_in_combat(in_combat, is_boss);

        // 2. Push authoritative entity pose frame stamped by server tick time
        //    (immune to mobile cellular packet arrival bursts).
        let server_time = (snap.tick as f32) * SERVER_TICK_SECS;
        if let Some(prev) = self.interp_frames.back() {
            if server_time < prev.server_time || (server_time - prev.server_time) > 0.6 {
                // World reset or long mobile stall: reset interpolation history cleanly.
                self.interp_frames.clear();
                self.server_clock_initialized = false;
            }
        }
        if !self.server_clock_initialized {
            self.server_clock = server_time;
            self.server_clock_initialized = true;
        }
        self.latest_server_time = server_time;

        let should_push = self
            .interp_frames
            .back()
            .map(|prev| server_time > prev.server_time + 1e-4)
            .unwrap_or(true);
        if should_push {
            if self.interp_frames.len() >= MAX_INTERP_FRAMES {
                self.interp_frames.pop_front();
            }
            self.interp_frames.push_back(EntityPoseFrame {
                server_time,
                players: snap
                    .players
                    .iter()
                    .map(|p| (p.id, p.x, p.y, p.aim_x, p.aim_y))
                    .collect(),
                enemies: snap
                    .enemies
                    .iter()
                    .map(|e| (e.id, e.x, e.y, e.facing_x, e.facing_y))
                    .collect(),
                props: snap
                    .props
                    .iter()
                    .map(|pr| (pr.id, pr.x, pr.y, pr.angle))
                    .collect(),
                projectiles: snap
                    .projectiles
                    .iter()
                    .map(|pr| (pr.id, pr.x, pr.y))
                    .collect(),
            });
        }

        // 3. Update authoritative local target & RTT estimate (NEVER hard-snap during normal walking)
        if let Some(pid) = self.local_player_id {
            if let Some(p) = snap.players.iter().find(|p| p.id == pid) {
                let mut newest_acked_time: Option<f32> = None;
                while let Some(front) = self.sent_inputs.front() {
                    if front.seq <= p.last_acked_seq {
                        newest_acked_time = Some(front.sent_time);
                        self.sent_inputs.pop_front();
                    } else {
                        break;
                    }
                }
                if let Some(t_sent) = newest_acked_time {
                    let measured = (self.local_time - t_sent).clamp(0.02, 0.30);
                    self.rtt_est = self.rtt_est * 0.85 + measured * 0.15;
                }

                self.target_server_x = p.x;
                self.target_server_y = p.y;
                self.target_server_vx = p.vx;
                self.target_server_vy = p.vy;
                self.server_snapshot_age = 0.0;

                if !self.pred_initialized {
                    self.pred_x = p.x;
                    self.pred_y = p.y;
                    self.pred_vx = p.vx;
                    self.pred_vy = p.vy;
                    self.pred_initialized = true;
                } else {
                    let dx = self.pred_x - p.x;
                    let dy = self.pred_y - p.y;
                    if dx * dx + dy * dy > SNAP_TELEPORT_DIST_SQ {
                        // Floor transition / respawn / Blink teleport: snap cleanly.
                        self.pred_x = p.x;
                        self.pred_y = p.y;
                        self.pred_vx = p.vx;
                        self.pred_vy = p.vy;
                    }
                }
            }
        }

        // 4. Dirty-check HUD state so unchanged 20Hz ticks return "" (zero JSON/DOM churn)
        let room_label = active_room
            .map(|r| r.label.as_str())
            .unwrap_or("Midnight Crypt");

        let local_player = self
            .local_player_id
            .and_then(|pid| snap.players.iter().find(|p| p.id == pid));
        let in_boss_sanctum = active_room
            .map(|r| r.kind == RoomKind::BossSanctum)
            .unwrap_or(false);
        let boss = if in_boss_sanctum {
            snap.enemies
                .iter()
                .find(|e| e.kind == EnemyKind::ReliquaryLich)
        } else {
            None
        };

        let digest = HudDigest {
            friendly_fire: snap.friendly_fire,
            phase: match &snap.phase {
                GamePhase::Hub => HudPhaseKey::Hub,
                GamePhase::ActiveRun {
                    floor,
                    rooms_cleared,
                    total_combat_rooms,
                    ..
                } => HudPhaseKey::ActiveRun {
                    floor: *floor,
                    rooms_cleared: *rooms_cleared,
                    total_combat_rooms: *total_combat_rooms,
                },
                GamePhase::RelicDraft {
                    floor,
                    choices,
                    time_left,
                    picked_by,
                } => HudPhaseKey::RelicDraft {
                    floor: *floor,
                    choices: *choices,
                    time_left_ceil: time_left.ceil() as i32,
                    picked_by: picked_by.clone(),
                },
                GamePhase::Victory {
                    floor,
                    clear_secs,
                    seed,
                } => HudPhaseKey::Victory {
                    floor: *floor,
                    clear_tenths: (*clear_secs * 10.0).round() as i32,
                    seed: *seed,
                },
                GamePhase::GameOver {
                    floor,
                    rooms_cleared,
                    seed,
                } => HudPhaseKey::GameOver {
                    floor: *floor,
                    rooms_cleared: *rooms_cleared,
                    seed: *seed,
                },
            },
            room_label: room_label.to_string(),
            summon_pct: (snap.summon_progress.clamp(0.0, 1.0) * 100.0).round() as u8,
            players_on_summon: snap.players_on_summon,
            player_count: snap.players.len(),
            local: local_player.map(|p| HudLocalDigest {
                hp_ceil: p.hp.ceil() as i32,
                max_hp_ceil: p.max_hp.ceil() as i32,
                alive: p.alive,
                ward_element: p.ward_element,
                ward_active: p.ward_element.is_some() && p.ward_hp > 0.0,
                self_frozen: p.self_frozen > 0.0,
                status_wet: p.status_wet > 0.0,
                status_burn: p.status_burn > 0.0,
                second_wind_ready: p.second_wind_ready,
                relics: p.relics.clone(),
                queue: p.queue.clone(),
            }),
            players: snap
                .players
                .iter()
                .map(|p| HudPartyDigest {
                    id: p.id,
                    name: p.name.clone(),
                    hp_ceil: p.hp.ceil() as i32,
                    max_hp_ceil: p.max_hp.ceil() as i32,
                    alive: p.alive,
                    robe: p.robe,
                })
                .collect(),
            boss: boss.map(|b| HudBossDigest {
                hp_permille: ((b.hp / b.max_hp.max(1.0)).clamp(0.0, 1.0) * 1000.0).round() as i32,
                alive: b.hp > 0.0,
                ward_active: b.ward_active,
                phase: b.boss_phase,
            }),
        };

        if self.last_hud_digest.as_ref() == Some(&digest) {
            return String::new();
        }
        self.last_hud_digest = Some(digest);

        let payload = HudPayload {
            kind: "hud",
            friendly_fire: snap.friendly_fire,
            phase: &snap.phase,
            room_label,
            summon_progress: snap.summon_progress,
            players_on_summon: snap.players_on_summon,
            player_count: snap.players.len(),
            local: local_player.map(|p| HudLocalPayload {
                hp: p.hp,
                max_hp: p.max_hp,
                alive: p.alive,
                ward_element: p.ward_element,
                ward_hp: p.ward_hp,
                self_frozen: p.self_frozen,
                status_wet: p.status_wet,
                status_burn: p.status_burn,
                second_wind_ready: p.second_wind_ready,
                relics: &p.relics,
                queue: &p.queue,
            }),
            players: snap
                .players
                .iter()
                .map(|p| HudPartyPayload {
                    id: p.id,
                    name: &p.name,
                    hp: p.hp,
                    max_hp: p.max_hp,
                    alive: p.alive,
                    robe: p.robe,
                })
                .collect(),
            boss: boss.map(|b| HudBossPayload {
                hp: b.hp,
                max_hp: b.max_hp,
                ward_active: b.ward_active,
                phase: b.boss_phase,
            }),
        };

        serde_json::to_string(&payload).unwrap_or_default()
    }

    /// Advance velocity-matched local client-side prediction, phase-locked remote
    /// entity interpolation, and render a `wgpu` frame.
    pub fn frame(&mut self, dt: f32) {
        let clamped_dt = dt.clamp(0.0, 0.05);
        self.local_time += clamped_dt;
        self.server_snapshot_age = (self.server_snapshot_age + clamped_dt).min(0.20);

        let Some(snap) = self.latest_snap.as_mut() else {
            return;
        };

        // 1. Advance phase-locked server clock & interpolate all remote entities at `clock - 85ms`
        if self.server_clock_initialized {
            self.server_clock += clamped_dt;
            let clock_err = self.latest_server_time - self.server_clock;
            if clock_err.abs() > 0.35 {
                self.server_clock = self.latest_server_time;
            } else {
                // Gentle phase lock absorbs cellular packet jitter without warping entity speed.
                self.server_clock += clock_err * (1.0 - (-4.5 * clamped_dt).exp());
            }
            let render_time = self.server_clock - INTERP_DELAY_SECS;
            apply_entity_interpolation(
                snap,
                &self.interp_frames,
                self.local_player_id,
                render_time,
            );
        }

        // 2. Advance local player continuously using exact `gaem-sim` movement physics + gentle correction
        if let Some(pid) = self.local_player_id {
            if let Some(p) = snap.players.iter_mut().find(|p| p.id == pid) {
                if self.pred_initialized {
                    let tx = self.pred_x.floor() as i32;
                    let ty = self.pred_y.floor() as i32;
                    let ov = overlay_at(&snap.map, tx, ty);
                    let on_ice = ov == TileOverlayKind::Ice;
                    let on_oil = ov == TileOverlayKind::Oil;
                    let has_skates = p.relics.contains(&RelicKind::FrostSkates);

                    let mut mx = self.local_move_x;
                    let mut my = self.local_move_y;
                    let m_len_sq = mx * mx + my * my;
                    let move_mag = m_len_sq.sqrt();
                    if move_mag > 1.0 {
                        let inv = move_mag.recip();
                        mx *= inv;
                        my *= inv;
                    }

                    if move_mag > 0.05 {
                        self.stopped_time = 0.0;
                    } else {
                        self.stopped_time = (self.stopped_time + clamped_dt).min(10.0);
                    }

                    let can_walk = p.alive && p.self_frozen <= 0.0;
                    if can_walk {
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
                        let accel = if on_ice {
                            PLAYER_ACCEL_ICE
                        } else {
                            PLAYER_ACCEL_GROUND
                        };
                        let k = 1.0 - (-accel * clamped_dt).exp();
                        self.pred_vx += (mx * max_speed - self.pred_vx) * k;
                        self.pred_vy += (my * max_speed - self.pred_vy) * k;

                        (self.pred_x, self.pred_y, self.pred_vx, self.pred_vy) =
                            move_circle_against_tiles(
                                self.pred_x,
                                self.pred_y,
                                self.pred_vx,
                                self.pred_vy,
                                clamped_dt,
                                &snap.map,
                            );
                        (self.pred_x, self.pred_y, self.pred_vx, self.pred_vy) =
                            resolve_solid_props_and_tiles(
                                self.pred_x,
                                self.pred_y,
                                self.pred_vx,
                                self.pred_vy,
                                &snap.props,
                                &snap.map,
                            );
                    } else if p.alive && p.self_frozen > 0.0 {
                        // Self-freeze bowling: glide smoothly along server velocity between ticks.
                        let damping = if on_ice {
                            if has_skates { 0.10 } else { 0.15 }
                        } else {
                            1.5
                        };
                        let half_decay = (-0.5 * damping * clamped_dt).exp();
                        self.pred_vx *= half_decay;
                        self.pred_vy *= half_decay;
                        let nudge = if on_ice { 2.5 } else { 1.4 };
                        self.pred_vx += mx * nudge * clamped_dt;
                        self.pred_vy += my * nudge * clamped_dt;
                        (self.pred_x, self.pred_y, self.pred_vx, self.pred_vy) =
                            move_circle_against_tiles(
                                self.pred_x,
                                self.pred_y,
                                self.pred_vx,
                                self.pred_vy,
                                clamped_dt,
                                &snap.map,
                            );
                        (self.pred_x, self.pred_y, self.pred_vx, self.pred_vy) =
                            resolve_solid_props_and_tiles(
                                self.pred_x,
                                self.pred_y,
                                self.pred_vx,
                                self.pred_vy,
                                &snap.props,
                                &snap.map,
                            );
                        self.pred_vx *= half_decay;
                        self.pred_vy *= half_decay;
                    } else {
                        self.pred_vx = 0.0;
                        self.pred_vy = 0.0;
                    }

                    // Estimate current authoritative server position accounting for RTT + 75ms server tick pipeline.
                    let lead = (self.rtt_est + 0.075 + self.server_snapshot_age).clamp(0.075, 0.32);
                    let (auth_x, auth_y, _, _) = move_circle_against_tiles(
                        self.target_server_x,
                        self.target_server_y,
                        self.target_server_vx,
                        self.target_server_vy,
                        lead,
                        &snap.map,
                    );
                    let (auth_x, auth_y, _, _) = resolve_solid_props_and_tiles(
                        auth_x,
                        auth_y,
                        self.target_server_vx,
                        self.target_server_vy,
                        &snap.props,
                        &snap.map,
                    );

                    let ex = auth_x - self.pred_x;
                    let ey = auth_y - self.pred_y;
                    let dist = (ex * ex + ey * ey).sqrt();

                    let raw_ex = self.target_server_x - self.pred_x;
                    let raw_ey = self.target_server_y - self.pred_y;
                    let raw_dist = (raw_ex * raw_ex + raw_ey * raw_ey).sqrt();

                    if dist > SNAP_TELEPORT_DIST && raw_dist > SNAP_TELEPORT_DIST {
                        self.pred_x = self.target_server_x;
                        self.pred_y = self.target_server_y;
                        self.pred_vx = self.target_server_vx;
                        self.pred_vy = self.target_server_vy;
                    } else if !p.alive || p.self_frozen > 0.0 || p.hit_flash > 0.05 {
                        // Tight tracking during bowling, knockback, or death.
                        let pull = 1.0 - (-16.0 * clamped_dt).exp();
                        self.pred_x += ex * pull;
                        self.pred_y += ey * pull;
                        self.pred_vx += (self.target_server_vx - self.pred_vx) * pull;
                        self.pred_vy += (self.target_server_vy - self.pred_vy) * pull;
                    } else if move_mag <= 0.05 {
                        // Stopped: wait > 0.12s so in-flight stop packets settle, then smoothly glide to exact server pos.
                        if self.stopped_time > STOP_SETTLE_DELAY_SECS {
                            let pull = 1.0 - (-8.0 * clamped_dt).exp();
                            let cand_x = self.pred_x + raw_ex * pull;
                            let cand_y = self.pred_y + raw_ey * pull;
                            if !collides_solid_or_pit(cand_x, cand_y, PLAYER_RADIUS, &snap.map) {
                                self.pred_x = cand_x;
                                self.pred_y = cand_y;
                            }
                        }
                    } else if dist > WALK_RECONCILE_DEADBAND {
                        // Actively walking: 0.95-tile deadband eliminates 20Hz tug completely;
                        // only gently pull excess drift (e.g. blocked by dynamic door/boulder).
                        let excess = dist - WALK_RECONCILE_DEADBAND;
                        let step = excess * (1.0 - (-3.5 * clamped_dt).exp());
                        let inv = 1.0 / dist;
                        let cand_x = self.pred_x + ex * inv * step;
                        let cand_y = self.pred_y + ey * inv * step;
                        if !collides_solid_or_pit(cand_x, cand_y, PLAYER_RADIUS, &snap.map) {
                            self.pred_x = cand_x;
                            self.pred_y = cand_y;
                        }
                    }

                    // Final solid-prop + tile clamp ensures reconciliation never pulls inside a boulder/torch.
                    if p.alive {
                        (self.pred_x, self.pred_y, self.pred_vx, self.pred_vy) =
                            resolve_solid_props_and_tiles(
                                self.pred_x,
                                self.pred_y,
                                self.pred_vx,
                                self.pred_vy,
                                &snap.props,
                                &snap.map,
                            );
                    }

                    p.x = self.pred_x;
                    p.y = self.pred_y;
                    p.vx = self.pred_vx;
                    p.vy = self.pred_vy;

                    // Advance local walk animation smoothly at display frame rate without 20Hz flicker.
                    if can_walk && (self.pred_vx * self.pred_vx + self.pred_vy * self.pred_vy) > 0.09
                    {
                        self.local_anim_time = (self.local_anim_time + clamped_dt * 7.0) % 4096.0;
                        p.anim_frame = (self.local_anim_time as u8) % 4;
                    } else if can_walk {
                        p.anim_frame = 0;
                    }
                }

                if p.alive && p.self_frozen <= 0.0 {
                    p.aim_x = self.local_aim_x;
                    p.aim_y = self.local_aim_y;
                    if self.local_aim_x < -0.1 {
                        self.local_facing_left = true;
                    } else if self.local_aim_x > 0.1 {
                        self.local_facing_left = false;
                    }
                    p.facing_left = self.local_facing_left;
                }
            }
        }

        // 3. Smooth 60/120fps local beam rotation prediction with exact DDA wall + prop raycast clamping
        let target_aim_len =
            (self.local_aim_x * self.local_aim_x + self.local_aim_y * self.local_aim_y).sqrt();
        let (target_ax, target_ay) = if target_aim_len > 1e-4 {
            (
                self.local_aim_x / target_aim_len,
                self.local_aim_y / target_aim_len,
            )
        } else {
            self.local_beam_aim
        };

        let mut has_local_primary_beam = false;
        if let Some(pid) = self.local_player_id {
            if self.pred_initialized && !snap.beams.is_empty() {
                for (i, b) in snap.beams.iter().enumerate() {
                    if b.owner != Some(pid) {
                        continue;
                    }
                    let (sx1, sy1, _, _) = self
                        .server_beams_raw
                        .get(i)
                        .copied()
                        .unwrap_or((b.x1, b.y1, b.x2, b.y2));
                    let d_pred_sq =
                        (sx1 - self.pred_x).powi(2) + (sy1 - self.pred_y).powi(2);
                    let d_srv_sq = (sx1 - self.target_server_x).powi(2)
                        + (sy1 - self.target_server_y).powi(2);
                    if d_pred_sq <= 1.44 || d_srv_sq <= 1.44 {
                        has_local_primary_beam = true;
                        break;
                    }
                }
            }
        }

        if has_local_primary_beam {
            if !self.beam_aim_active {
                self.local_beam_aim = (target_ax, target_ay);
                self.beam_aim_active = true;
            } else {
                let cur_ang = self.local_beam_aim.1.atan2(self.local_beam_aim.0);
                let tgt_ang = target_ay.atan2(target_ax);
                let alpha = 1.0 - (-BEAM_AIM_SMOOTH_RATE * clamped_dt).exp();
                let next_ang = lerp_angle(cur_ang, tgt_ang, alpha);
                self.local_beam_aim = (next_ang.cos(), next_ang.sin());
            }

            let (aim_x, aim_y) = self.local_beam_aim;
            let pid = self.local_player_id;
            for (i, b) in snap.beams.iter_mut().enumerate() {
                if b.owner != pid {
                    continue;
                }
                let (sx1, sy1, sx2, sy2) = self
                    .server_beams_raw
                    .get(i)
                    .copied()
                    .unwrap_or((b.x1, b.y1, b.x2, b.y2));
                let d_pred_sq =
                    (sx1 - self.pred_x).powi(2) + (sy1 - self.pred_y).powi(2);
                let d_srv_sq = (sx1 - self.target_server_x).powi(2)
                    + (sy1 - self.target_server_y).powi(2);
                if d_pred_sq > 1.44 && d_srv_sq > 1.44 {
                    // Secondary / prism-refracted branch: keep server endpoints untouched.
                    continue;
                }

                let start_x = self.pred_x + aim_x * 0.45;
                let start_y = self.pred_y + aim_y * 0.45;
                let max_reach = match b.kind {
                    ChannelKind::Flamethrower => 5.8,
                    ChannelKind::ShockBeam | ChannelKind::CryoBeam => 13.5,
                };

                let mut len =
                    raycast_solid_tile_dda(start_x, start_y, aim_x, aim_y, max_reach, &snap.map);

                // Also clip cleanly against solid blocking props (boulders, prisms, monoliths, ice walls).
                for prop in &snap.props {
                    if !prop.active || !is_beam_blocking_prop(prop.kind) {
                        continue;
                    }
                    if let Some(hit_t) = ray_circle_hit_dist(
                        start_x,
                        start_y,
                        aim_x,
                        aim_y,
                        prop.x,
                        prop.y,
                        prop.radius,
                    ) {
                        if hit_t < len {
                            len = hit_t;
                        }
                    }
                }

                // If server beam stopped early (e.g. hit an enemy/sensor) along our current aim (±14°), preserve it.
                let sdx = sx2 - sx1;
                let sdy = sy2 - sy1;
                let srv_len = (sdx * sdx + sdy * sdy).sqrt();
                if srv_len > 0.05 {
                    let dot = (sdx / srv_len) * aim_x + (sdy / srv_len) * aim_y;
                    if dot >= BEAM_SERVER_HIT_COS_TOL && srv_len < len {
                        len = srv_len;
                    }
                }

                len = len.max(0.05);
                b.x1 = start_x;
                b.y1 = start_y;
                b.x2 = start_x + aim_x * len;
                b.y2 = start_y + aim_y * len;
            }
        } else {
            self.beam_aim_active = false;
            self.local_beam_aim = (target_ax, target_ay);
        }

        self.renderer
            .update_and_render(snap, self.local_player_id, clamped_dt);
    }

    /// Fill an output mono f32 buffer with synthesized 8-bit chiptune PCM samples.
    pub fn render_audio(&mut self, out: &mut [f32]) {
        self.audio.render_samples(out);
    }
}

fn apply_entity_interpolation(
    snap: &mut WorldSnapshot,
    frames: &VecDeque<EntityPoseFrame>,
    local_player_id: Option<PlayerId>,
    render_time: f32,
) {
    if frames.is_empty() {
        return;
    }

    if frames.len() == 1 {
        let f = &frames[0];
        let extrap = (render_time - f.server_time).clamp(0.0, MAX_EXTRAP_SECS);
        extrapolate_from_frame(snap, f, local_player_id, extrap);
        return;
    }

    // Find bracket `[a, b]` straddling `render_time`.
    let mut pair: Option<(&EntityPoseFrame, &EntityPoseFrame, f32)> = None;
    for i in 0..(frames.len() - 1) {
        let a = &frames[i];
        let b = &frames[i + 1];
        if render_time >= a.server_time && render_time <= b.server_time {
            let span = (b.server_time - a.server_time).max(1e-4);
            let alpha = ((render_time - a.server_time) / span).clamp(0.0, 1.0);
            pair = Some((a, b, alpha));
            break;
        }
    }

    if let Some((a, b, alpha)) = pair {
        for p in &mut snap.players {
            if Some(p.id) == local_player_id {
                continue;
            }
            if let Some(&(_, bx, by, bax, bay)) = b.players.iter().find(|e| e.0 == p.id) {
                if let Some(&(_, ax, ay, aax, aay)) = a.players.iter().find(|e| e.0 == p.id) {
                    let (nx, ny) = lerp_pos_clamped(ax, ay, bx, by, alpha);
                    p.x = nx;
                    p.y = ny;
                    p.aim_x = aax + (bax - aax) * alpha;
                    p.aim_y = aay + (bay - aay) * alpha;
                } else {
                    p.x = bx;
                    p.y = by;
                }
            }
        }

        for e in &mut snap.enemies {
            if let Some(&(_, bx, by, bfx, bfy)) = b.enemies.iter().find(|x| x.0 == e.id) {
                if let Some(&(_, ax, ay, afx, afy)) = a.enemies.iter().find(|x| x.0 == e.id) {
                    let (nx, ny) = lerp_pos_clamped(ax, ay, bx, by, alpha);
                    e.x = nx;
                    e.y = ny;
                    e.facing_x = afx + (bfx - afx) * alpha;
                    e.facing_y = afy + (bfy - afy) * alpha;
                } else {
                    e.x = bx;
                    e.y = by;
                }
            }
        }

        for pr in &mut snap.props {
            if let Some(&(_, bx, by, bang)) = b.props.iter().find(|x| x.0 == pr.id) {
                if let Some(&(_, ax, ay, aang)) = a.props.iter().find(|x| x.0 == pr.id) {
                    let (nx, ny) = lerp_pos_clamped(ax, ay, bx, by, alpha);
                    pr.x = nx;
                    pr.y = ny;
                    pr.angle = lerp_angle(aang, bang, alpha);
                } else {
                    pr.x = bx;
                    pr.y = by;
                }
            }
        }

        for proj in &mut snap.projectiles {
            if let Some(&(_, bx, by)) = b.projectiles.iter().find(|x| x.0 == proj.id) {
                if let Some(&(_, ax, ay)) = a.projectiles.iter().find(|x| x.0 == proj.id) {
                    let (nx, ny) = lerp_pos_clamped(ax, ay, bx, by, alpha);
                    proj.x = nx;
                    proj.y = ny;
                } else {
                    proj.x = bx;
                    proj.y = by;
                }
            }
        }
    } else if render_time < frames[0].server_time {
        let first = &frames[0];
        extrapolate_from_frame(snap, first, local_player_id, 0.0);
    } else {
        let last = frames.back().unwrap();
        let extrap = (render_time - last.server_time).clamp(0.0, MAX_EXTRAP_SECS);
        extrapolate_from_frame(snap, last, local_player_id, extrap);
    }
}

fn extrapolate_from_frame(
    snap: &mut WorldSnapshot,
    f: &EntityPoseFrame,
    local_player_id: Option<PlayerId>,
    dt: f32,
) {
    for p in &mut snap.players {
        if Some(p.id) == local_player_id {
            continue;
        }
        if let Some(&(_, x, y, _, _)) = f.players.iter().find(|e| e.0 == p.id) {
            p.x = x + p.vx * dt;
            p.y = y + p.vy * dt;
        }
    }
    for e in &mut snap.enemies {
        if let Some(&(_, x, y, _, _)) = f.enemies.iter().find(|x| x.0 == e.id) {
            e.x = x + e.vx * dt;
            e.y = y + e.vy * dt;
        }
    }
    for pr in &mut snap.props {
        if let Some(&(_, x, y, _)) = f.props.iter().find(|x| x.0 == pr.id) {
            pr.x = x + pr.vx * dt;
            pr.y = y + pr.vy * dt;
        }
    }
    for proj in &mut snap.projectiles {
        if let Some(&(_, x, y)) = f.projectiles.iter().find(|x| x.0 == proj.id) {
            proj.x = x + proj.vx * dt;
            proj.y = y + proj.vy * dt;
        }
    }
}

fn lerp_pos_clamped(ax: f32, ay: f32, bx: f32, by: f32, alpha: f32) -> (f32, f32) {
    let dx = bx - ax;
    let dy = by - ay;
    if dx * dx + dy * dy > REMOTE_TELEPORT_DIST_SQ {
        (bx, by)
    } else {
        (ax + dx * alpha, ay + dy * alpha)
    }
}

fn lerp_angle(a: f32, b: f32, alpha: f32) -> f32 {
    let mut diff = (b - a) % std::f32::consts::TAU;
    if diff > std::f32::consts::PI {
        diff -= std::f32::consts::TAU;
    } else if diff < -std::f32::consts::PI {
        diff += std::f32::consts::TAU;
    }
    a + diff * alpha
}

fn overlay_at(map: &TileMapSnapshot, tx: i32, ty: i32) -> TileOverlayKind {
    let w = map.width as i32;
    let h = map.height as i32;
    if tx < 0 || ty < 0 || tx >= w || ty >= h {
        return TileOverlayKind::None;
    }
    map.overlays
        .get((ty * w + tx) as usize)
        .copied()
        .unwrap_or(TileOverlayKind::None)
}

/// Circle-vs-tile collision with flush wall clamping matching `gaem-sim`
/// (`PLAYER_RADIUS = 0.36`, avoiding solid tiles & pits).
fn move_circle_against_tiles(
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    dt: f32,
    map: &TileMapSnapshot,
) -> (f32, f32, f32, f32) {
    if dt <= 0.0 || (vx.abs() < 1e-5 && vy.abs() < 1e-5) {
        return (x, y, vx, vy);
    }
    let disp = (vx * vx + vy * vy).sqrt() * dt;
    let steps = ((disp / (PLAYER_RADIUS * 0.45)).ceil() as usize).clamp(1, 8);
    let sub_dt = dt / steps as f32;
    let mut cx = x;
    let mut cy = y;
    let mut cvx = vx;
    let mut cvy = vy;

    for _ in 0..steps {
        if cvx.abs() > 1e-5 {
            let nx = cx + cvx * sub_dt;
            if !collides_solid_or_pit(nx, cy, PLAYER_RADIUS, map) {
                cx = nx;
            } else {
                if cvx > 0.0 {
                    let wall_x = (nx + PLAYER_RADIUS).floor();
                    let clamped = wall_x - PLAYER_RADIUS - 1e-3;
                    if clamped > cx && !collides_solid_or_pit(clamped, cy, PLAYER_RADIUS, map) {
                        cx = clamped;
                    }
                } else {
                    let wall_x = (nx - PLAYER_RADIUS).floor() + 1.0;
                    let clamped = wall_x + PLAYER_RADIUS + 1e-3;
                    if clamped < cx && !collides_solid_or_pit(clamped, cy, PLAYER_RADIUS, map) {
                        cx = clamped;
                    }
                }
                cvx = 0.0;
            }
        }
        if cvy.abs() > 1e-5 {
            let ny = cy + cvy * sub_dt;
            if !collides_solid_or_pit(cx, ny, PLAYER_RADIUS, map) {
                cy = ny;
            } else {
                if cvy > 0.0 {
                    let wall_y = (ny + PLAYER_RADIUS).floor();
                    let clamped = wall_y - PLAYER_RADIUS - 1e-3;
                    if clamped > cy && !collides_solid_or_pit(cx, clamped, PLAYER_RADIUS, map) {
                        cy = clamped;
                    }
                } else {
                    let wall_y = (ny - PLAYER_RADIUS).floor() + 1.0;
                    let clamped = wall_y + PLAYER_RADIUS + 1e-3;
                    if clamped < cy && !collides_solid_or_pit(cx, clamped, PLAYER_RADIUS, map) {
                        cy = clamped;
                    }
                }
                cvy = 0.0;
            }
        }
    }
    (cx, cy, cvx, cvy)
}

fn is_beam_blocking_prop(kind: PropKind) -> bool {
    matches!(
        kind,
        PropKind::StoneBoulder
            | PropKind::GlassPrism
            | PropKind::ShieldMonolith
            | PropKind::IceWall
    )
}

/// Exact 2D Amanatides & Woo grid DDA raycast against solid tiles (`TileKind::is_solid()`).
fn raycast_solid_tile_dda(
    x0: f32,
    y0: f32,
    dx: f32,
    dy: f32,
    max_dist: f32,
    map: &TileMapSnapshot,
) -> f32 {
    let w = map.width as i32;
    let h = map.height as i32;
    if w <= 0 || h <= 0 || map.tiles.len() < (w * h) as usize {
        return max_dist;
    }

    let tile_solid = |tx: i32, ty: i32| -> bool {
        if tx < 0 || ty < 0 || tx >= w || ty >= h {
            return true;
        }
        map.tiles[(ty * w + tx) as usize].is_solid()
    };

    let mut tx = x0.floor() as i32;
    let mut ty = y0.floor() as i32;
    if tile_solid(tx, ty) {
        return 0.0;
    }

    let step_x = if dx > 0.0 { 1 } else if dx < 0.0 { -1 } else { 0 };
    let step_y = if dy > 0.0 { 1 } else if dy < 0.0 { -1 } else { 0 };

    let t_delta_x = if dx.abs() > 1e-6 {
        (1.0 / dx).abs()
    } else {
        f32::INFINITY
    };
    let t_delta_y = if dy.abs() > 1e-6 {
        (1.0 / dy).abs()
    } else {
        f32::INFINITY
    };

    let mut t_max_x = if dx > 1e-6 {
        ((tx as f32 + 1.0) - x0) / dx
    } else if dx < -1e-6 {
        (x0 - tx as f32) / (-dx)
    } else {
        f32::INFINITY
    };

    let mut t_max_y = if dy > 1e-6 {
        ((ty as f32 + 1.0) - y0) / dy
    } else if dy < -1e-6 {
        (y0 - ty as f32) / (-dy)
    } else {
        f32::INFINITY
    };

    for _ in 0..64 {
        let t_next;
        if t_max_x < t_max_y {
            t_next = t_max_x;
            t_max_x += t_delta_x;
            tx += step_x;
        } else {
            t_next = t_max_y;
            t_max_y += t_delta_y;
            ty += step_y;
        }
        if t_next >= max_dist {
            return max_dist;
        }
        if tile_solid(tx, ty) {
            return t_next.max(0.0);
        }
    }

    max_dist
}

fn ray_circle_hit_dist(
    ox: f32,
    oy: f32,
    dx: f32,
    dy: f32,
    cx: f32,
    cy: f32,
    r: f32,
) -> Option<f32> {
    let fx = ox - cx;
    let fy = oy - cy;
    let b = fx * dx + fy * dy;
    let c = fx * fx + fy * fy - r * r;
    if c <= 0.0 {
        return Some(0.0);
    }
    if b > 0.0 {
        return None;
    }
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t >= 0.0 {
        Some(t)
    } else {
        None
    }
}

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

/// Circle-vs-solid-prop pushout followed by tile-collision safety check so
/// predicted movement never clips through boulders/props or gets squeezed into walls.
fn resolve_solid_props_and_tiles(
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    props: &[PropSnapshot],
    map: &TileMapSnapshot,
) -> (f32, f32, f32, f32) {
    let mut cx = x;
    let mut cy = y;
    let mut cvx = vx;
    let mut cvy = vy;

    for _ in 0..2 {
        let mut any_hit = false;
        for prop in props {
            if !prop.active || !is_solid_prop(prop.kind) {
                continue;
            }
            let min_dist = PLAYER_RADIUS + prop.radius;
            let dx = cx - prop.x;
            let dy = cy - prop.y;
            let dist_sq = dx * dx + dy * dy;
            if dist_sq < min_dist * min_dist {
                any_hit = true;
                let (nx, ny) = if dist_sq > 1e-8 {
                    let inv = dist_sq.sqrt().recip();
                    (dx * inv, dy * inv)
                } else {
                    (1.0, 0.0)
                };
                let target_x = prop.x + nx * min_dist;
                let target_y = prop.y + ny * min_dist;
                if !collides_solid_or_pit(target_x, target_y, PLAYER_RADIUS, map) {
                    cx = target_x;
                    cy = target_y;
                } else {
                    if !collides_solid_or_pit(target_x, cy, PLAYER_RADIUS, map) {
                        cx = target_x;
                    }
                    if !collides_solid_or_pit(cx, target_y, PLAYER_RADIUS, map) {
                        cy = target_y;
                    }
                }
                let vn = cvx * nx + cvy * ny;
                if vn < 0.0 {
                    cvx -= nx * vn;
                    cvy -= ny * vn;
                }
            }
        }
        if !any_hit {
            break;
        }
    }

    (cx, cy, cvx, cvy)
}

fn collides_solid_or_pit(x: f32, y: f32, radius: f32, map: &TileMapSnapshot) -> bool {
    let w = map.width as i32;
    let h = map.height as i32;
    if w <= 0 || h <= 0 || map.tiles.len() < (w * h) as usize {
        return false;
    }
    let min_x = (x - radius).floor() as i32;
    let max_x = (x + radius).floor() as i32;
    let min_y = (y - radius).floor() as i32;
    let max_y = (y + radius).floor() as i32;

    for ty in min_y..=max_y {
        for tx in min_x..=max_x {
            let tile = if tx < 0 || ty < 0 || tx >= w || ty >= h {
                TileKind::Void
            } else {
                map.tiles[(ty * w + tx) as usize]
            };
            if tile.is_solid() || tile == TileKind::Pit {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ortho_screen_to_world_dir_cardinals() {
        let (wx, wy) = screen_to_world_dir_tuple(0.0, -1.0);
        assert!(wx.abs() < 1e-5);
        assert!((wy + 1.0).abs() < 1e-5);

        let (rx, ry) = screen_to_world_dir_tuple(1.0, 0.0);
        assert!((rx - 1.0).abs() < 1e-5);
        assert!(ry.abs() < 1e-5);

        let (dx, dy) = screen_to_world_dir_tuple(3.0, 4.0);
        assert!((dx - 0.6).abs() < 1e-5);
        assert!((dy - 0.8).abs() < 1e-5);
    }

    #[test]
    fn client_prediction_pushes_out_of_solid_props_without_wall_clip() {
        let map = TileMapSnapshot {
            width: 8,
            height: 8,
            tiles_rev: 1,
            tiles: {
                let mut t = vec![TileKind::Floor; 64];
                for i in 0..8 {
                    t[i] = TileKind::Wall;
                    t[56 + i] = TileKind::Wall;
                    t[i * 8] = TileKind::Wall;
                    t[i * 8 + 7] = TileKind::Wall;
                }
                t
            },
            overlays: vec![TileOverlayKind::None; 64],
            rooms: vec![],
            active_room_id: 0,
        };
        let props = vec![PropSnapshot {
            id: 1,
            kind: PropKind::StoneBoulder,
            x: 4.0,
            y: 4.0,
            vx: 0.0,
            vy: 0.0,
            radius: 0.52,
            hp: 100.0,
            max_hp: 100.0,
            heat: 0.0,
            charge: 0.0,
            angle: 0.0,
            active: true,
            owner: None,
            relic_kind: None,
        }];
        let (rx, ry, rvx, _) = resolve_solid_props_and_tiles(3.6, 4.0, 5.4, 0.0, &props, &map);
        let dist = ((rx - 4.0).powi(2) + (ry - 4.0).powi(2)).sqrt();
        assert!(dist >= PLAYER_RADIUS + 0.52 - 1e-4);
        assert!(rvx <= 1e-4);
        assert!(!collides_solid_or_pit(rx, ry, PLAYER_RADIUS, &map));
    }

    #[test]
    fn dda_raycast_clamps_beam_cleanly_at_solid_walls() {
        let map = TileMapSnapshot {
            width: 8,
            height: 8,
            tiles_rev: 1,
            tiles: {
                let mut t = vec![TileKind::Floor; 64];
                for i in 0..8 {
                    t[i] = TileKind::Wall;
                    t[56 + i] = TileKind::Wall;
                    t[i * 8] = TileKind::Wall;
                    t[i * 8 + 7] = TileKind::Wall;
                }
                t
            },
            overlays: vec![TileOverlayKind::None; 64],
            rooms: vec![],
            active_room_id: 0,
        };
        // From x=2.5 heading +X hits wall at x=7.0 -> exact distance 4.5.
        let d_east = raycast_solid_tile_dda(2.5, 3.5, 1.0, 0.0, 13.5, &map);
        assert!((d_east - 4.5).abs() < 1e-4, "expected 4.5, got {d_east}");

        // Short max_reach stops before wall.
        let d_short = raycast_solid_tile_dda(2.5, 3.5, 1.0, 0.0, 2.0, &map);
        assert!((d_short - 2.0).abs() < 1e-4);
    }
}
