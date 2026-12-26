use std::collections::VecDeque;

use wizzed_audio::{event_to_sfx, spatial_pan, AudioEngine, BgmMode};
use wizzed_proto::movement::{
    collides_solid_tile, is_server_teleport, is_solid_prop, reconcile_player_timeline,
    step_player_motion, PendingMoveInput, PlayerMotionParams, PlayerMotionState, PLAYER_RADIUS,
};
use wizzed_proto::{
    BiomeKind, ChannelKind, Element, EnemyKind, EntityId, GamePhase, LeaderboardEntry, PlayerId,
    PropKind, RelicKind, RobeColor, RoomKind, ServerMsg, SimEvent, TileKind, TileMapSnapshot,
    WorldSnapshot, PROTOCOL_VERSION,
};
use wizzed_render::{
    ActiveBackend, HostPrefs, KeymapPreset, Renderer, UiCommand, UiState, UiViewModel,
};
use serde::Serialize;
use wasm_bindgen::prelude::*;

const SERVER_TICK_SECS: f32 = 0.05;
const MIN_INTERP_DELAY_SECS: f32 = 0.085;
const MAX_INTERP_DELAY_SECS: f32 = 0.24;
const MAX_EXTRAP_SECS: f32 = 0.08;
const MAX_INTERP_FRAMES: usize = 24;
const MAX_PENDING_INPUTS: usize = 160;
const RECONCILE_HARD_SNAP_DIST: f32 = 4.5;
const RECONCILE_HARD_SNAP_DIST_SQ: f32 = RECONCILE_HARD_SNAP_DIST * RECONCILE_HARD_SNAP_DIST;
const MAX_VISUAL_ERR_DIST: f32 = 2.5;
const REMOTE_TELEPORT_DIST_SQ: f32 = 16.0;
const AIM_ACTIVE_DURATION_SECS: f32 = 0.65;
const AUTO_FACE_SMOOTH_RATE: f32 = 14.0;
const BEAM_AIM_SMOOTH_RATE: f32 = 35.0;
const BEAM_SERVER_HIT_COS_TOL: f32 = 0.9703; // cos(14 deg)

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
    heal_cd_tenths: i32,
    heal_max_cd_tenths: i32,
    heal_on_cd: bool,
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
    biome: BiomeKind,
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
    heal_cd: f32,
    heal_max_cd: f32,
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
    biome: &'static str,
    room_label: &'a str,
    summon_progress: f32,
    players_on_summon: u8,
    player_count: usize,
    heal_cd: f32,
    heal_max_cd: f32,
    relics: &'a [RelicKind],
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

/// Returns canonical JSON metadata (robes, hats, elements, relics) from `wizzed-proto`.
#[wasm_bindgen]
pub fn metadata_json() -> String {
    wizzed_proto::metadata_json()
}

fn screen_to_world_dir_tuple(sx: f32, sy: f32) -> (f32, f32) {
    let len = (sx * sx + sy * sy).sqrt();
    if len <= 1e-6 {
        (0.0, 0.0)
    } else {
        (sx / len, sy / len)
    }
}

/// Thin WASM bridge wrapping pure-Rust `wizzed-render` (wgpu) and `wizzed-audio`.
/// All game logic stays in native Rust crates; this crate only marshals canvas,
/// snapshots, prediction/interpolation, and PCM audio buffers across the browser boundary.
#[wasm_bindgen]
pub struct WizzedWebClient {
    renderer: Renderer,
    audio: AudioEngine,
    sample_rate: f32,
    muted: bool,
    sfx_enabled: bool,
    bgm_enabled: bool,
    fallback_audio_active: bool,
    reload_needed: bool,
    pending_audio_cmds: Vec<i32>,
    pending_frame_events: Vec<SimEvent>,
    last_bgm_cmd: Option<(u32, u32)>,
    last_beam_cmd: Option<(bool, u32, i32)>,
    last_biome_cmd: Option<(u8, u32)>,
    auth_solid_props: Vec<(f32, f32, f32)>,
    cached_tiles: Vec<TileKind>,
    latest_snap: Option<WorldSnapshot>,
    local_player_id: Option<PlayerId>,
    local_move_x: f32,
    local_move_y: f32,
    local_aim_x: f32,
    local_aim_y: f32,
    prev_explicit_aim: (f32, f32),
    explicit_aim_initialized: bool,
    aim_active_timer: f32,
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
    vis_err_x: f32,
    vis_err_y: f32,
    prev_server_local_pos: Option<(f32, f32, u64)>,
    prev_server_tiles_rev: Option<u32>,
    target_server_x: f32,
    target_server_y: f32,
    target_server_vx: f32,
    target_server_vy: f32,
    server_snapshot_age: f32,
    last_snapshot_arrival_time: f32,
    jitter_est: f32,
    smooth_interp_delay: f32,
    rtt_est: f32,
    last_acked_seq: u32,
    last_acked_server_tick: u64,
    last_acked_sent_time: Option<f32>,
    last_acked_move: (f32, f32),
    sent_inputs: VecDeque<PendingMoveInput>,
    server_clock_initialized: bool,
    server_clock: f32,
    latest_server_time: f32,
    interp_frames: VecDeque<EntityPoseFrame>,
    last_hud_digest: Option<HudDigest>,
    last_hud_json: String,

    // Pure-Rust egui UI & live 3D Wizard Preview host state
    ui: UiState,
    prefs: HostPrefs,
    leaderboard: Vec<LeaderboardEntry>,
    leaderboard_loaded: bool,
    connection_toast: Option<(String, bool)>,
    backend_fps_label: String,
    room_label: String,
    screen_w_pts: f32,
    screen_h_pts: f32,
    pixels_per_point: f32,
    safe_insets_pts: [f32; 4],
    pending_ui_cmds: Vec<UiCommand>,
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
fn build_web_client(renderer: Renderer, sample_rate: f32) -> WizzedWebClient {
    let sr = sample_rate.max(8000.0);
    let mut audio = AudioEngine::new(sr);
    audio.set_bgm_enabled(false);
    let backend_fps_label = match renderer.backend() {
        ActiveBackend::WebGpu => "WebGPU".to_string(),
        ActiveBackend::WebGl2 => "WebGL2".to_string(),
        ActiveBackend::Native => "Native".to_string(),
    };
    WizzedWebClient {
        renderer,
        audio,
        sample_rate: sr,
        muted: false,
        sfx_enabled: true,
        bgm_enabled: false,
        fallback_audio_active: false,
        reload_needed: false,
        pending_audio_cmds: Vec::with_capacity(64),
        pending_frame_events: Vec::with_capacity(16),
        last_bgm_cmd: None,
        last_beam_cmd: None,
        last_biome_cmd: None,
        auth_solid_props: Vec::with_capacity(32),
        cached_tiles: Vec::new(),
        latest_snap: None,
        local_player_id: None,
        local_move_x: 0.0,
        local_move_y: 0.0,
        local_aim_x: 1.0,
        local_aim_y: 0.0,
        prev_explicit_aim: (1.0, 0.0),
        explicit_aim_initialized: false,
        aim_active_timer: 0.0,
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
        vis_err_x: 0.0,
        vis_err_y: 0.0,
        prev_server_local_pos: None,
        prev_server_tiles_rev: None,
        target_server_x: 0.0,
        target_server_y: 0.0,
        target_server_vx: 0.0,
        target_server_vy: 0.0,
        server_snapshot_age: 0.0,
        last_snapshot_arrival_time: 0.0,
        jitter_est: 0.0,
        smooth_interp_delay: MIN_INTERP_DELAY_SECS,
        rtt_est: 0.06,
        last_acked_seq: 0,
        last_acked_server_tick: 0,
        last_acked_sent_time: None,
        last_acked_move: (0.0, 0.0),
        sent_inputs: VecDeque::with_capacity(MAX_PENDING_INPUTS),
        server_clock_initialized: false,
        server_clock: 0.0,
        latest_server_time: 0.0,
        interp_frames: VecDeque::with_capacity(MAX_INTERP_FRAMES),
        last_hud_digest: None,
        last_hud_json: String::new(),
        ui: UiState::new(),
        prefs: HostPrefs::default(),
        leaderboard: Vec::new(),
        leaderboard_loaded: false,
        connection_toast: None,
        backend_fps_label,
        room_label: "Camp".to_string(),
        screen_w_pts: 800.0,
        screen_h_pts: 600.0,
        pixels_per_point: 1.0,
        safe_insets_pts: [0.0; 4],
        pending_ui_cmds: Vec::with_capacity(8),
    }
}

#[wasm_bindgen]
impl WizzedWebClient {
    /// Boot `WizzedWebClient` targeting an explicit single backend (`use_webgpu = true` for WebGPU,
    /// `false` for WebGL2). Callers should supply a fresh, untouched `<canvas>` element when
    /// falling back from WebGPU to WebGL2 so Safari's canvas context lock never rejects WebGL2.
    #[cfg(target_arch = "wasm32")]
    pub async fn create_with_backend(
        canvas: web_sys::HtmlCanvasElement,
        width: u32,
        height: u32,
        sample_rate: f32,
        use_webgpu: bool,
    ) -> Result<WizzedWebClient, JsValue> {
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
    ) -> Result<WizzedWebClient, JsValue> {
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

    /// Canonical robe/hat/element/relic metadata JSON from `wizzed-proto`.
    pub fn metadata_json(&self) -> String {
        wizzed_proto::metadata_json()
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

    pub fn set_viewport_metrics(
        &mut self,
        css_w: f32,
        css_h: f32,
        safe_top_css: f32,
        safe_right_css: f32,
        safe_bottom_css: f32,
        safe_left_css: f32,
    ) {
        let cw = css_w.max(1.0);
        let ch = css_h.max(1.0);
        let (sw, sh) = self.renderer.swap_size();
        self.screen_w_pts = cw;
        self.screen_h_pts = ch;
        self.pixels_per_point = (sw as f32 / cw).clamp(0.5, 4.0);
        self.safe_insets_pts = [
            safe_top_css.max(0.0),
            safe_right_css.max(0.0),
            safe_bottom_css.max(0.0),
            safe_left_css.max(0.0),
        ];
        let sx = sw as f32 / cw;
        let sy = sh as f32 / ch;
        self.renderer.set_safe_insets(
            safe_top_css * sy,
            safe_right_css * sx,
            safe_bottom_css * sy,
            safe_left_css * sx,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_host_prefs(
        &mut self,
        bgm_enabled: bool,
        sfx_enabled: bool,
        dof_enabled: bool,
        hi_dpr: bool,
        fps_cap60: bool,
        is_fullscreen: bool,
        touch_enabled: bool,
        is_coarse_pointer: bool,
        is_colemak: bool,
    ) {
        self.prefs = HostPrefs {
            bgm_enabled,
            sfx_enabled,
            dof_enabled,
            hi_dpr,
            fps_cap60,
            is_fullscreen,
            touch_enabled,
            is_coarse_pointer,
            keymap: if is_colemak {
                KeymapPreset::Colemak
            } else {
                KeymapPreset::Qwerty
            },
        };
    }

    pub fn set_fps_badge(&mut self, label: &str) {
        self.backend_fps_label.clear();
        self.backend_fps_label.push_str(label);
    }

    pub fn set_connection_toast(&mut self, text: &str, clickable: bool) {
        if text.is_empty() {
            self.connection_toast = None;
        } else {
            self.connection_toast = Some((text.to_string(), clickable));
        }
    }

    pub fn show_ui_toast(&mut self, text: &str, secs: f32) {
        if !text.is_empty() {
            self.ui.show_toast(text.to_string(), secs, false);
        }
    }

    pub fn set_leaderboard_json(&mut self, json: &str) {
        if let Ok(rows) = serde_json::from_str::<Vec<LeaderboardEntry>>(json) {
            self.leaderboard = rows;
            self.leaderboard_loaded = true;
        }
    }

    pub fn ui_pointer_move(&mut self, x: f32, y: f32) {
        self.ui.push_pointer_moved(x, y);
    }

    pub fn ui_pointer_gone(&mut self) {
        self.ui.push_pointer_gone();
    }

    pub fn ui_pointer_button(&mut self, x: f32, y: f32, button: u8, pressed: bool) {
        self.ui.push_pointer_button(x, y, button, pressed);
    }

    pub fn ui_wheel(&mut self, dx: f32, dy: f32) {
        self.ui.push_wheel(dx, dy);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ui_key(
        &mut self,
        code: &str,
        key: &str,
        pressed: bool,
        ctrl: bool,
        alt: bool,
        meta: bool,
        shift: bool,
    ) {
        self.ui.push_key(code, key, pressed, ctrl, alt, meta, shift);
    }

    pub fn ui_set_ime_text(&mut self, text: &str) {
        self.ui.set_draft_name_from_ime(text.to_string());
    }

    pub fn ui_toggle_guide(&mut self) {
        self.ui.toggle_guide();
    }

    pub fn ui_close_modals(&mut self) -> bool {
        if self.ui.close_all_modals() {
            return true;
        }
        // If no local UI modal was open and the run is paused, ESC resumes cleanly!
        if self.latest_snap.as_ref().map(|s| s.paused).unwrap_or(false) {
            self.pending_ui_cmds
                .push(UiCommand::SendClientMsg(wizzed_proto::ClientMsg::SetPaused(false)));
            return true;
        }
        false
    }

    /// Toggle server-authoritative pause during an active run (`P` shortcut).
    pub fn ui_toggle_pause(&mut self) {
        if let Some(snap) = &self.latest_snap {
            if matches!(
                snap.phase,
                GamePhase::ActiveRun { .. } | GamePhase::RelicDraft { .. }
            ) {
                self.pending_ui_cmds
                    .push(UiCommand::SendClientMsg(wizzed_proto::ClientMsg::SetPaused(!snap.paused)));
            }
        }
    }

    pub fn ui_wants_pointer(&self) -> bool {
        self.ui.wants_pointer
    }

    pub fn ui_wants_keyboard(&self) -> bool {
        self.ui.wants_keyboard
    }

    pub fn ui_is_modal_open(&self) -> bool {
        self.ui
            .is_modal_open(self.latest_snap.as_ref(), self.local_player_id)
    }

    pub fn touch_pointer_down(&mut self, pointer_id: i32, x: f32, y: f32) -> String {
        if !self.prefs.touch_enabled || self.ui_is_modal_open() || self.ui.is_pos_over_hud(x, y) {
            return String::new();
        }
        let (consumed, action, is_heal) = self.ui.touch.on_pointer_down(
            pointer_id as i64,
            wizzed_render::ui::touch::TouchOverlay::pos(x, y),
            self.screen_w_pts,
            self.screen_h_pts,
            self.safe_insets_pts,
        );
        if !consumed {
            return String::new();
        }
        serde_json::json!({
            "consumed": true,
            "action": action,
            "is_heal": is_heal,
        })
        .to_string()
    }

    pub fn touch_pointer_move(&mut self, pointer_id: i32, x: f32, y: f32) -> bool {
        if !self.prefs.touch_enabled {
            return false;
        }
        self.ui.touch.on_pointer_move(
            pointer_id as i64,
            wizzed_render::ui::touch::TouchOverlay::pos(x, y),
        )
    }

    pub fn touch_pointer_up(&mut self, pointer_id: i32, cancelled: bool) -> String {
        let (consumed, action) = self.ui.touch.on_pointer_up(pointer_id as i64, cancelled);
        if !consumed {
            return String::new();
        }
        serde_json::json!({
            "consumed": true,
            "action": action,
        })
        .to_string()
    }

    pub fn touch_reset(&mut self) {
        self.ui.touch.reset();
    }

    pub fn touch_state(&self) -> js_sys::Float32Array {
        let s = self.ui.touch.current_input();
        let arr = js_sys::Float32Array::new_with_length(6);
        arr.set_index(0, s.move_x);
        arr.set_index(1, s.move_y);
        arr.set_index(2, s.aim_x);
        arr.set_index(3, s.aim_y);
        arr.set_index(4, if s.cast_down { 1.0 } else { 0.0 });
        arr.set_index(5, if s.active { 1.0 } else { 0.0 });
        arr
    }

    pub fn drain_ui_commands_json(&mut self) -> String {
        if self.pending_ui_cmds.is_empty() {
            return String::new();
        }
        let cmds = std::mem::take(&mut self.pending_ui_cmds);
        serde_json::to_string(&cmds).unwrap_or_default()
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
        let aim_len = (aim_x * aim_x + aim_y * aim_y).sqrt();
        if aim_len > 1e-4 {
            let nx = aim_x / aim_len;
            let ny = aim_y / aim_len;
            if !self.explicit_aim_initialized {
                self.prev_explicit_aim = (nx, ny);
                self.explicit_aim_initialized = true;
                self.local_aim_x = nx;
                self.local_aim_y = ny;
            } else {
                let dx = nx - self.prev_explicit_aim.0;
                let dy = ny - self.prev_explicit_aim.1;
                if dx * dx + dy * dy > 0.015 * 0.015 {
                    self.prev_explicit_aim = (nx, ny);
                    self.local_aim_x = nx;
                    self.local_aim_y = ny;
                    self.aim_active_timer = AIM_ACTIVE_DURATION_SECS;
                }
            }
        }
    }

    /// 1-tap `HEAL` client bridge hook (paired with `InputAction::CastHeal` sent over WS).
    pub fn cast_heal(&mut self) {
        // Authoritative heal is dispatched via `InputAction::CastHeal` from `web/main.js`.
        // Keeping this hook clean ensures zero aim-override jitter while walking & healing.
    }

    /// Returns the most recently serialized HUD JSON payload (or `""` before the first snapshot).
    pub fn hud_state_json(&self) -> String {
        self.last_hud_json.clone()
    }

    /// Sequenced input hook called by `web/main.js` when sending an `Input` packet;
    /// records timestamped movement inputs for exact timeline replay across high-RTT cellular links.
    pub fn record_sent_input(&mut self, seq: u32, move_x: f32, move_y: f32) {
        self.local_move_x = move_x;
        self.local_move_y = move_y;
        if self.sent_inputs.len() >= MAX_PENDING_INPUTS {
            self.sent_inputs.pop_front();
        }
        self.sent_inputs.push_back(PendingMoveInput {
            seq,
            sent_time: self.local_time,
            move_x,
            move_y,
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
        self.sent_inputs.push_back(PendingMoveInput {
            seq,
            sent_time: self.local_time,
            move_x,
            move_y,
        });
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        self.sfx_enabled = !muted;
        self.audio.set_sfx_enabled(self.sfx_enabled);
        self.audio.set_muted(!self.bgm_enabled && !self.sfx_enabled);
    }

    pub fn set_sfx_enabled(&mut self, enabled: bool) {
        self.sfx_enabled = enabled;
        self.muted = !enabled;
        self.audio.set_sfx_enabled(enabled);
        self.audio.set_muted(!self.bgm_enabled && !self.sfx_enabled);
    }

    pub fn set_bgm_enabled(&mut self, enabled: bool) {
        self.bgm_enabled = enabled;
        self.audio.set_bgm_enabled(enabled);
        self.audio.set_muted(!self.bgm_enabled && !self.sfx_enabled);
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        if (sr - self.sample_rate).abs() < 1.0 {
            return;
        }
        self.sample_rate = sr;
        self.audio.set_sample_rate(sr);
    }

    /// Returns true when the server's `Welcome.protocol_version` differs from this
    /// WASM client's `PROTOCOL_VERSION`, prompting `web/main.js` to reload cleanly.
    pub fn needs_reload(&self) -> bool {
        self.reload_needed
    }

    /// Fast zero-allocation check so JS skips `drain_audio_commands()` when idle at 60/120Hz.
    pub fn has_audio_commands(&self) -> bool {
        !self.pending_audio_cmds.is_empty()
    }

    /// Drain queued stride-5 audio commands (`[kind, a, b, c, d, ...]`) for transfer
    /// to the dedicated-thread stereo `AudioWorkletProcessor`.
    pub fn drain_audio_commands(&mut self) -> js_sys::Int32Array {
        let arr = js_sys::Int32Array::from(self.pending_audio_cmds.as_slice());
        self.pending_audio_cmds.clear();
        arr
    }

    /// Smart magnetic aim-assist for touch walk-to-aim: snaps smoothly onto the best clear-LOS
    /// physical puzzle prop (`StoneBoulder`, `OilCask`, `GlassPrism`) or live enemy within a
    /// generous forward cone of `(raw_ax, raw_ay)`. Returns `[ax, ay]`.
    pub fn compute_aim_assist(&self, raw_ax: f32, raw_ay: f32) -> js_sys::Float32Array {
        let arr = js_sys::Float32Array::new_with_length(2);
        let (ax, ay) = if let Some(snap) = self.latest_snap.as_ref() {
            let (px, py) = if self.pred_initialized {
                (self.pred_x, self.pred_y)
            } else if let Some(pid) = self.local_player_id {
                snap.players
                    .iter()
                    .find(|p| p.id == pid)
                    .map(|p| (p.x, p.y))
                    .unwrap_or((0.0, 0.0))
            } else {
                (0.0, 0.0)
            };
            compute_aim_assist_dir(px, py, raw_ax, raw_ay, snap)
        } else {
            (raw_ax, raw_ay)
        };
        arr.set_index(0, ax);
        arr.set_index(1, ay);
        arr
    }

    /// Clears cached biome, BGM, and beam audio state so the next snapshot cleanly replays
    /// active biome, music mode, and held beams after iOS AudioContext unlock/interruption.
    pub fn on_audio_reset(&mut self) {
        self.last_bgm_cmd = None;
        self.last_beam_cmd = None;
        self.last_biome_cmd = None;
        if self.fallback_audio_active {
            self.audio.reset_sfx();
        }
    }

    /// Feed a serialized `ServerMsg` JSON frame from the WebSocket.
    /// Returns a compact JSON string for the thin HTML HUD overlay ONLY when HUD
    /// state has actually changed (returns `""` otherwise to avoid JS JSON/DOM churn).
    pub fn on_server_message(&mut self, json: &str) -> Result<String, JsValue> {
        let msg: ServerMsg =
            serde_json::from_str(json).map_err(|e| JsValue::from_str(&e.to_string()))?;

        match msg {
            ServerMsg::Welcome {
                protocol_version,
                player_id,
                account,
                friendly_fire,
            } => {
                if protocol_version != PROTOCOL_VERSION {
                    self.reload_needed = true;
                }
                self.local_player_id = Some(player_id);
                self.pred_initialized = false;
                self.pred_vx = 0.0;
                self.pred_vy = 0.0;
                self.vis_err_x = 0.0;
                self.vis_err_y = 0.0;
                self.prev_server_local_pos = None;
                self.prev_server_tiles_rev = None;
                self.last_acked_seq = 0;
                self.last_acked_server_tick = 0;
                self.last_acked_sent_time = None;
                self.last_acked_move = (0.0, 0.0);
                self.last_snapshot_arrival_time = 0.0;
                self.jitter_est = 0.0;
                self.smooth_interp_delay = MIN_INTERP_DELAY_SECS;
                self.rtt_est = 0.06;
                self.aim_active_timer = 0.0;
                self.explicit_aim_initialized = false;
                self.auth_solid_props.clear();
                self.sent_inputs.clear();
                self.server_clock_initialized = false;
                self.interp_frames.clear();
                self.server_beams_raw.clear();
                self.beam_aim_active = false;
                self.last_hud_digest = None;
                self.last_hud_json.clear();
                self.last_bgm_cmd = None;
                self.last_beam_cmd = None;
                self.last_biome_cmd = None;
                self.pending_frame_events.clear();
                self.ui.sync_profile(
                    account.display_name.clone(),
                    account.robe,
                    account.hat,
                );
                let out = serde_json::json!({
                    "kind": "welcome",
                    "protocol_version": protocol_version,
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

        // 1. Event-driven stereo audio command queue (stride-5 Int32 tuples for AudioWorklet)
        let (lx, ly, local_channeling) = self
            .local_player_id
            .and_then(|pid| snap.players.iter().find(|p| p.id == pid))
            .map(|p| (p.x, p.y, p.channeling))
            .unwrap_or((0.0, 0.0, None));

        // 1a. SFX events -> kind 1: [1, sfx_id, gain_milli, pan_milli, pitch_milli]
        for ev in &snap.events {
            if let Some((sfx_id, gain, pan, pitch)) = event_to_sfx(ev, lx, ly) {
                self.pending_audio_cmds.extend_from_slice(&[
                    1,
                    sfx_id as i32,
                    (gain * 1000.0).round() as i32,
                    (pan * 1000.0).round() as i32,
                    (pitch * 1000.0).round() as i32,
                ]);
            }
            // Buffer events across coalesced 20Hz snapshots so 3D particles never drop a tick's
            // bursts if 2+ WebSocket frames arrive between consecutive `requestAnimationFrame`s.
            let high_priority = matches!(
                ev,
                SimEvent::RoomCleared { .. }
                    | SimEvent::DoorOpened { .. }
                    | SimEvent::SecretFound { .. }
                    | SimEvent::BossWardBreak { .. }
                    | SimEvent::RunVictory { .. }
            );
            if self.pending_frame_events.len() < 64 || high_priority {
                self.pending_frame_events.push(ev.clone());
            }
        }
        // Observe snapshot immediately in UI state so `RoomCleared` / `DoorOpened` banners
        // never get overwritten by a subsequent WebSocket tick before `frame()` runs!
        self.ui.observe_snapshot(snap);

        // 1b. Continuous channeled beam -> kind 3: [3, active, beam_kind, pan_milli, 0]
        let beam_source: Option<(ChannelKind, f32)> = local_channeling
            .map(|ch| (ch, 0.0_f32))
            .or_else(|| {
                const MAX_AUDIBLE_DIST_SQ: f32 = 14.0 * 14.0;
                snap.players
                    .iter()
                    .filter(|p| p.alive && p.channeling.is_some())
                    .filter_map(|p| {
                        let dx = p.x - lx;
                        let dy = p.y - ly;
                        let d2 = dx * dx + dy * dy;
                        if d2 <= MAX_AUDIBLE_DIST_SQ {
                            Some((d2, p.channeling?, spatial_pan(p.x, lx)))
                        } else {
                            None
                        }
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(_, ch, pan)| (ch, pan))
            });

        let (beam_active, beam_kind_id, beam_pan_milli) = match beam_source {
            Some((ch, pan)) => {
                let kind_id = match ch {
                    ChannelKind::ShockBeam => 0u32,
                    ChannelKind::CryoBeam => 1u32,
                    ChannelKind::Flamethrower => 2u32,
                };
                (true, kind_id, (pan * 1000.0).round() as i32)
            }
            None => (false, 0u32, 0i32),
        };
        let beam_changed = match self.last_beam_cmd {
            Some((prev_active, prev_kind, prev_pan)) => {
                prev_active != beam_active
                    || (beam_active
                        && (prev_kind != beam_kind_id || (prev_pan - beam_pan_milli).abs() >= 35))
            }
            None => beam_active,
        };
        if beam_changed {
            self.last_beam_cmd = Some((beam_active, beam_kind_id, beam_pan_milli));
            self.pending_audio_cmds.extend_from_slice(&[
                3,
                if beam_active { 1 } else { 0 },
                beam_kind_id as i32,
                beam_pan_milli,
                0,
            ]);
        }

        // Preserve unmodified server beam endpoints for 60/120fps local beam rotation prediction.
        self.server_beams_raw.clear();
        self.server_beams_raw
            .extend(snap.beams.iter().map(|b| (b.x1, b.y1, b.x2, b.y2)));

        // Cache latest raw authoritative solid prop circles BEFORE entity interpolation rewrites `snap.props`.
        self.auth_solid_props.clear();
        self.auth_solid_props.extend(
            snap.props
                .iter()
                .filter(|pr| pr.active && is_solid_prop(pr.kind))
                .map(|pr| (pr.x, pr.y, pr.radius)),
        );

        let active_room = snap
            .map
            .rooms
            .iter()
            .find(|r| r.id == snap.map.active_room_id);
        let has_boss_telegraph = snap.spawn_telegraphs.iter().any(|t| t.is_boss);
        let has_any_telegraph = !snap.spawn_telegraphs.is_empty();
        let is_boss = has_boss_telegraph
            || (active_room
                .map(|r| r.kind == RoomKind::BossSanctum)
                .unwrap_or(false)
                && snap
                    .enemies
                    .iter()
                    .any(|e| e.kind == EnemyKind::ReliquaryLich && e.hp > 0.0));
        let in_combat = has_any_telegraph
            || (matches!(snap.phase, GamePhase::ActiveRun { .. })
                && active_room
                    .map(|r| {
                        matches!(r.kind, RoomKind::Combat | RoomKind::BossSanctum) && !r.cleared
                    })
                    .unwrap_or(false));

        // 1c. Active-room biome & procedural composer seed -> kind 4: [4, biome_id, biome_seed, 0, 0]
        let active_biome = active_room
            .map(|r| r.biome)
            .unwrap_or(snap.map.biome);
        let biome_id: u8 = active_biome.index();
        if self.last_biome_cmd != Some((biome_id, snap.map.biome_seed)) {
            self.last_biome_cmd = Some((biome_id, snap.map.biome_seed));
            self.pending_audio_cmds.extend_from_slice(&[
                4,
                biome_id as i32,
                snap.map.biome_seed as i32,
                0,
                0,
            ]);
        }

        // 1d. BGM mode & enemy intensity -> kind 2: [2, mode, intensity, 0, 0]
        let bgm_mode_id: u32 = if is_boss {
            2
        } else if in_combat {
            1
        } else {
            0
        };
        let active_enemies: u32 = if in_combat || is_boss {
            let live_enemies = snap
                .enemies
                .iter()
                .filter(|e| {
                    e.hp > 0.0
                        && !matches!(e.kind, EnemyKind::TrainingDummy | EnemyKind::FriendlySkull)
                        && ((e.x - lx).powi(2) + (e.y - ly).powi(2)) <= 18.0 * 18.0
                })
                .count();
            let incoming_telegraphs = snap
                .spawn_telegraphs
                .iter()
                .filter(|t| ((t.x - lx).powi(2) + (t.y - ly).powi(2)) <= 18.0 * 18.0)
                .count();
            (live_enemies + incoming_telegraphs).min(255) as u32
        } else {
            0
        };
        if self.last_bgm_cmd != Some((bgm_mode_id, active_enemies)) {
            self.last_bgm_cmd = Some((bgm_mode_id, active_enemies));
            self.pending_audio_cmds.extend_from_slice(&[
                2,
                bgm_mode_id as i32,
                active_enemies as i32,
                0,
                0,
            ]);
        }

        // Keep fallback ScriptProcessor AudioEngine synced only when fallback is actually active.
        if self.fallback_audio_active {
            self.audio.set_biome(biome_id, snap.map.biome_seed);
            self.audio.process_events(&snap.events, lx, ly);
            self.audio
                .set_beam_audio(beam_active, beam_kind_id, (beam_pan_milli as f32) * 0.001);
            let mode = match bgm_mode_id {
                1 => BgmMode::Combat,
                2 => BgmMode::Boss,
                _ => BgmMode::CryptCalm,
            };
            self.audio.set_bgm_mode(mode);
            self.audio.set_bgm_intensity(active_enemies as u8);
        }

        // Track snapshot arrival jitter for adaptive remote entity interpolation delay on cellular links.
        if self.last_snapshot_arrival_time > 0.0 {
            let arrival_gap = (self.local_time - self.last_snapshot_arrival_time).clamp(0.0, 1.5);
            let jitter_sample = (arrival_gap - SERVER_TICK_SECS).abs();
            self.jitter_est = self.jitter_est * 0.88 + jitter_sample * 0.12;
        }
        self.last_snapshot_arrival_time = self.local_time;

        // 2. Push authoritative entity pose frame stamped by server tick time
        //    (immune to mobile cellular packet arrival bursts).
        let server_time = (snap.tick as f32) * SERVER_TICK_SECS;
        if let Some(prev) = self.interp_frames.back() {
            if server_time < prev.server_time || (server_time - prev.server_time) > 2.0 {
                // World reset or very long mobile stall: reset interpolation history cleanly.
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
            // Recycle popped frame allocations when buffer is full to avoid per-tick Vec churn!
            let mut frame = if self.interp_frames.len() >= MAX_INTERP_FRAMES {
                let mut reused = self.interp_frames.pop_front().unwrap();
                reused.players.clear();
                reused.enemies.clear();
                reused.props.clear();
                reused.projectiles.clear();
                reused
            } else {
                EntityPoseFrame {
                    server_time,
                    players: Vec::with_capacity(snap.players.len()),
                    enemies: Vec::with_capacity(snap.enemies.len()),
                    props: Vec::with_capacity(snap.props.len()),
                    projectiles: Vec::with_capacity(snap.projectiles.len()),
                }
            };
            frame.server_time = server_time;
            frame
                .players
                .extend(snap.players.iter().map(|p| (p.id, p.x, p.y, p.aim_x, p.aim_y)));
            frame
                .enemies
                .extend(snap.enemies.iter().map(|e| (e.id, e.x, e.y, e.facing_x, e.facing_y)));
            frame
                .props
                .extend(snap.props.iter().map(|pr| (pr.id, pr.x, pr.y, pr.angle)));
            frame
                .projectiles
                .extend(snap.projectiles.iter().map(|pr| (pr.id, pr.x, pr.y)));
            // Keep sorted by ID so 60/120Hz interpolation uses O(log N) binary search instead of O(N^2)!
            frame.players.sort_unstable_by_key(|x| x.0);
            frame.enemies.sort_unstable_by_key(|x| x.0);
            frame.props.sort_unstable_by_key(|x| x.0);
            frame.projectiles.sort_unstable_by_key(|x| x.0);
            self.interp_frames.push_back(frame);
        }

        // 3. Authoritative input-history replay reconciliation (RTT-independent even on 500–1500ms cellular!)
        let map_changed = self
            .prev_server_tiles_rev
            .map(|r| r != snap.map.tiles_rev)
            .unwrap_or(false);
        self.prev_server_tiles_rev = Some(snap.map.tiles_rev);

        if let Some(pid) = self.local_player_id {
            if let Some(p) = snap.players.iter().find(|p| p.id == pid) {
                let mut newest_acked_time: Option<f32> = None;
                if p.last_acked_seq > self.last_acked_seq {
                    self.last_acked_seq = p.last_acked_seq;
                    self.last_acked_server_tick = snap.tick;
                    while let Some(front) = self.sent_inputs.front() {
                        if front.seq <= p.last_acked_seq {
                            newest_acked_time = Some(front.sent_time);
                            self.last_acked_sent_time = Some(front.sent_time);
                            self.last_acked_move = (front.move_x, front.move_y);
                            self.sent_inputs.pop_front();
                        } else {
                            break;
                        }
                    }
                }
                if let Some(t_sent) = newest_acked_time {
                    let measured = (self.local_time - t_sent).clamp(0.02, 2.50);
                    self.rtt_est = self.rtt_est * 0.85 + measured * 0.15;
                }

                let server_jumped = map_changed
                    || self
                        .prev_server_local_pos
                        .map(|(px, py, prev_tick)| {
                            let dt_srv = ((snap.tick.saturating_sub(prev_tick)) as f32)
                                * SERVER_TICK_SECS;
                            is_server_teleport(px, py, p.x, p.y, dt_srv)
                        })
                        .unwrap_or(false);
                self.prev_server_local_pos = Some((p.x, p.y, snap.tick));

                self.target_server_x = p.x;
                self.target_server_y = p.y;
                self.target_server_vx = p.vx;
                self.target_server_vy = p.vy;
                self.server_snapshot_age = 0.0;

                let predict_active = !snap.paused
                    && matches!(snap.phase, GamePhase::Hub | GamePhase::ActiveRun { .. });

                if !self.pred_initialized || server_jumped || !p.alive {
                    self.pred_x = p.x;
                    self.pred_y = p.y;
                    self.pred_vx = p.vx;
                    self.pred_vy = p.vy;
                    self.vis_err_x = 0.0;
                    self.vis_err_y = 0.0;
                    self.pred_initialized = true;
                } else if predict_active {
                    let base_params = PlayerMotionParams {
                        move_x: self.local_move_x,
                        move_y: self.local_move_y,
                        channeling: p.channeling.is_some(),
                        status_frozen: p.status_frozen > 0.0,
                        self_frozen: p.self_frozen > 0.0,
                        has_frost_skates: p.relics.contains(&RelicKind::FrostSkates),
                        speed_boost: p.speed_boost,
                    };
                    let unacked: Vec<PendingMoveInput> = self.sent_inputs.iter().copied().collect();
                    let extra_srv_secs =
                        (snap.tick.saturating_sub(self.last_acked_server_tick) as f32)
                            * SERVER_TICK_SECS;
                    let effective_acked_time =
                        self.last_acked_sent_time.map(|t| t + extra_srv_secs);
                    let reconciled = reconcile_player_timeline(
                        PlayerMotionState {
                            x: p.x,
                            y: p.y,
                            vx: p.vx,
                            vy: p.vy,
                        },
                        &base_params,
                        effective_acked_time,
                        self.last_acked_move,
                        &unacked,
                        self.local_time,
                        (self.local_move_x, self.local_move_y),
                        self.rtt_est,
                        &snap.map,
                        &self.auth_solid_props,
                    );

                    // Preserve visual continuity by shifting any reconciliation delta into `vis_err`,
                    // which decays smoothly over ~100ms in `frame()` instead of snapping!
                    let old_vis_x = self.pred_x + self.vis_err_x;
                    let old_vis_y = self.pred_y + self.vis_err_y;
                    let ex = old_vis_x - reconciled.x;
                    let ey = old_vis_y - reconciled.y;
                    let err_sq = ex * ex + ey * ey;

                    self.pred_x = reconciled.x;
                    self.pred_y = reconciled.y;
                    self.pred_vx = reconciled.vx;
                    self.pred_vy = reconciled.vy;

                    if err_sq > RECONCILE_HARD_SNAP_DIST_SQ {
                        self.vis_err_x = 0.0;
                        self.vis_err_y = 0.0;
                    } else if err_sq > 1e-4 {
                        let err_len = err_sq.sqrt();
                        if err_len > MAX_VISUAL_ERR_DIST {
                            let s = MAX_VISUAL_ERR_DIST / err_len;
                            self.vis_err_x = ex * s;
                            self.vis_err_y = ey * s;
                        } else {
                            self.vis_err_x = ex;
                            self.vis_err_y = ey;
                        }
                    } else {
                        self.vis_err_x = 0.0;
                        self.vis_err_y = 0.0;
                    }
                }
            }
        }

        // 4. Dirty-check HUD state so unchanged 20Hz ticks return "" (zero JSON/DOM churn)
        let biome_name = active_biome.display_name();
        let room_label = match active_room.map(|r| r.label.as_str()) {
            Some(label) if !label.is_empty() && !label.contains(biome_name) => {
                format!("{label} • {biome_name}")
            }
            Some(label) if !label.is_empty() => label.to_string(),
            _ => biome_name.to_string(),
        };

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
            biome: active_biome,
            room_label: room_label.clone(),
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
                heal_cd_tenths: (p.heal_cd.max(0.0) * 10.0).round() as i32,
                heal_max_cd_tenths: (p.heal_max_cd.max(0.0) * 10.0).round() as i32,
                heal_on_cd: p.heal_cd > 0.05,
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

        let top_heal_cd = local_player.map(|p| p.heal_cd).unwrap_or(0.0);
        let top_heal_max_cd = local_player.map(|p| p.heal_max_cd).unwrap_or(4.5);
        let top_relics: &[RelicKind] = local_player
            .map(|p| p.relics.as_slice())
            .unwrap_or(&[]);

        let payload = HudPayload {
            kind: "hud",
            friendly_fire: snap.friendly_fire,
            phase: &snap.phase,
            biome: biome_name,
            room_label: &room_label,
            summon_progress: snap.summon_progress,
            players_on_summon: snap.players_on_summon,
            player_count: snap.players.len(),
            heal_cd: top_heal_cd,
            heal_max_cd: top_heal_max_cd,
            relics: top_relics,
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
                heal_cd: p.heal_cd,
                heal_max_cd: p.heal_max_cd,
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

        let json = serde_json::to_string(&payload).unwrap_or_default();
        self.last_hud_json = json.clone();
        json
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

        // 1. Advance phase-locked server clock & interpolate all remote entities with adaptive jitter buffer
        if self.server_clock_initialized {
            self.server_clock += clamped_dt;
            let clock_err = self.latest_server_time - self.server_clock;
            if clock_err.abs() > 0.75 {
                self.server_clock = self.latest_server_time;
            } else {
                // Gentle phase lock absorbs cellular packet jitter without warping entity speed.
                self.server_clock += clock_err * (1.0 - (-4.0 * clamped_dt).exp());
            }
            let target_delay = (MIN_INTERP_DELAY_SECS + self.jitter_est * 1.4)
                .clamp(MIN_INTERP_DELAY_SECS, MAX_INTERP_DELAY_SECS);
            // Smoothly slew interp_delay (never faster than +0.45x wall time) so render_time never rewinds!
            let max_step = clamped_dt * 0.45;
            self.smooth_interp_delay += (target_delay - self.smooth_interp_delay).clamp(-max_step, max_step);
            let render_time = self.server_clock - self.smooth_interp_delay;
            apply_entity_interpolation(
                snap,
                &self.interp_frames,
                self.local_player_id,
                render_time,
            );
        }

        // 2. Advance local player continuously using shared `wizzed_proto::movement` + gentle correction
        self.aim_active_timer = (self.aim_active_timer - clamped_dt).max(0.0);
        let predict_active =
            !snap.paused && matches!(snap.phase, GamePhase::Hub | GamePhase::ActiveRun { .. });

        if let Some(pid) = self.local_player_id {
            if let Some(p) = snap.players.iter_mut().find(|p| p.id == pid) {
                let move_mag = (self.local_move_x * self.local_move_x
                    + self.local_move_y * self.local_move_y)
                    .sqrt();
                let can_walk = p.alive && p.self_frozen <= 0.0;

                if self.pred_initialized {
                    if !predict_active {
                        // Phase-gated: zero movement / rubber-banding during RelicDraft, Victory, GameOver.
                        self.stopped_time = 0.0;
                        self.pred_vx = 0.0;
                        self.pred_vy = 0.0;
                        self.vis_err_x = 0.0;
                        self.vis_err_y = 0.0;
                        let raw_ex = self.target_server_x - self.pred_x;
                        let raw_ey = self.target_server_y - self.pred_y;
                        if raw_ex * raw_ex + raw_ey * raw_ey > RECONCILE_HARD_SNAP_DIST_SQ {
                            self.pred_x = self.target_server_x;
                            self.pred_y = self.target_server_y;
                        } else {
                            let pull = 1.0 - (-14.0 * clamped_dt).exp();
                            self.pred_x += raw_ex * pull;
                            self.pred_y += raw_ey * pull;
                        }
                    } else {
                        if move_mag > 0.05 {
                            self.stopped_time = 0.0;
                        } else {
                            self.stopped_time = (self.stopped_time + clamped_dt).min(10.0);
                        }

                        if p.alive {
                            let motion_params = PlayerMotionParams {
                                move_x: self.local_move_x,
                                move_y: self.local_move_y,
                                channeling: p.channeling.is_some(),
                                status_frozen: p.status_frozen > 0.0,
                                self_frozen: p.self_frozen > 0.0,
                                has_frost_skates: p.relics.contains(&RelicKind::FrostSkates),
                                speed_boost: p.speed_boost,
                            };
                            let next_st = step_player_motion(
                                PlayerMotionState {
                                    x: self.pred_x,
                                    y: self.pred_y,
                                    vx: self.pred_vx,
                                    vy: self.pred_vy,
                                },
                                &motion_params,
                                clamped_dt,
                                &snap.map,
                                &self.auth_solid_props,
                            );
                            self.pred_x = next_st.x;
                            self.pred_y = next_st.y;
                            self.pred_vx = next_st.vx;
                            self.pred_vy = next_st.vy;
                        } else {
                            self.pred_vx = 0.0;
                            self.pred_vy = 0.0;
                        }

                        // Smoothly decay any visual reconciliation offset (e.g., from enemy knockback or shove)
                        let decay_rate = if p.self_frozen > 0.0 || p.hit_flash > 0.05 {
                            16.0
                        } else {
                            9.0
                        };
                        let decay = (-decay_rate * clamped_dt).exp();
                        self.vis_err_x *= decay;
                        self.vis_err_y *= decay;
                        if self.vis_err_x.abs() < 0.002 {
                            self.vis_err_x = 0.0;
                        }
                        if self.vis_err_y.abs() < 0.002 {
                            self.vis_err_y = 0.0;
                        }
                    }

                    let mut vis_x = self.pred_x + self.vis_err_x;
                    let mut vis_y = self.pred_y + self.vis_err_y;
                    if collides_solid_tile(vis_x, vis_y, PLAYER_RADIUS, true, &snap.map) {
                        vis_x = self.pred_x;
                        vis_y = self.pred_y;
                        self.vis_err_x = 0.0;
                        self.vis_err_y = 0.0;
                    }
                    p.x = vis_x;
                    p.y = vis_y;
                    p.vx = self.pred_vx;
                    p.vy = self.pred_vy;

                    // Advance local walk animation smoothly at display frame rate without 20Hz flicker.
                    if predict_active
                        && can_walk
                        && (self.pred_vx * self.pred_vx + self.pred_vy * self.pred_vy) > 0.09
                    {
                        self.local_anim_time = (self.local_anim_time + clamped_dt * 7.0) % 4096.0;
                        p.anim_frame = (self.local_anim_time as u8) % 4;
                    } else if can_walk {
                        p.anim_frame = 0;
                    }
                }

                if p.channeling.is_some() {
                    self.aim_active_timer = AIM_ACTIVE_DURATION_SECS;
                    if self.explicit_aim_initialized {
                        self.local_aim_x = self.prev_explicit_aim.0;
                        self.local_aim_y = self.prev_explicit_aim.1;
                    }
                } else if predict_active
                    && can_walk
                    && move_mag > 0.08
                    && self.aim_active_timer <= 0.0
                {
                    let walk_ang =
                        (self.local_move_y / move_mag).atan2(self.local_move_x / move_mag);
                    let cur_ang = self.local_aim_y.atan2(self.local_aim_x);
                    let alpha = 1.0 - (-AUTO_FACE_SMOOTH_RATE * clamped_dt).exp();
                    let next_ang = lerp_angle(cur_ang, walk_ang, alpha);
                    self.local_aim_x = next_ang.cos();
                    self.local_aim_y = next_ang.sin();
                }

                if can_walk {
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

        let room_label = match &snap.phase {
            GamePhase::Hub => "Camp".to_string(),
            GamePhase::ActiveRun { floor, .. }
            | GamePhase::RelicDraft { floor, .. }
            | GamePhase::Victory { floor, .. }
            | GamePhase::GameOver { floor, .. } => {
                if let Some(r) = snap.map.rooms.iter().find(|r| r.id == snap.map.active_room_id) {
                    format!("F{} {}", floor, r.label)
                } else {
                    format!("F{} {}", floor, snap.map.biome.display_name())
                }
            }
        };
        self.room_label = room_label;

        if !self.pending_frame_events.is_empty() {
            snap.events = std::mem::take(&mut self.pending_frame_events);
        }

        let conn_toast = self
            .connection_toast
            .as_ref()
            .map(|(s, c)| (s.as_str(), *c));
        let vm = UiViewModel {
            snapshot: Some(snap),
            local_player_id: self.local_player_id,
            room_label: &self.room_label,
            backend_fps_label: &self.backend_fps_label,
            screen_w_pts: self.screen_w_pts,
            screen_h_pts: self.screen_h_pts,
            pixels_per_point: self.pixels_per_point,
            safe_insets_pts: self.safe_insets_pts,
            time_secs: self.local_time as f64,
            prefs: &self.prefs,
            leaderboard: &self.leaderboard,
            leaderboard_loaded: self.leaderboard_loaded,
            connection_toast: conn_toast,
        };
        let preview_tex = self.renderer.preview_texture_id();
        let (ui_output, ui_cmds) = self.ui.run(&vm, Some(preview_tex), clamped_dt);
        if !ui_cmds.is_empty() {
            self.pending_ui_cmds.extend(ui_cmds);
        }
        let (preview_req, preview_animate) = self.ui.preview_request();
        self.renderer.update_and_render_with_ui(
            snap,
            self.local_player_id,
            clamped_dt,
            ui_output,
            &self.ui.ctx,
            self.pixels_per_point,
            preview_req,
            preview_animate,
        );
    }

    /// Fallback mono PCM render path when `AudioWorklet` is unavailable.
    pub fn render_audio(&mut self, out: &mut [f32]) {
        if !self.fallback_audio_active {
            self.fallback_audio_active = true;
            if let Some((mode_id, intensity)) = self.last_bgm_cmd {
                let mode = match mode_id {
                    1 => BgmMode::Combat,
                    2 => BgmMode::Boss,
                    _ => BgmMode::CryptCalm,
                };
                self.audio.set_bgm_mode(mode);
                self.audio.set_bgm_intensity(intensity as u8);
            }
            if let Some((active, kind, pan_milli)) = self.last_beam_cmd {
                self.audio
                    .set_beam_audio(active, kind, (pan_milli as f32) * 0.001);
            }
        }
        self.audio.render_samples(out);
    }

    /// Alias matching `web/main.js` fallback audio call (`client.render_audio_samples`).
    pub fn render_audio_samples(&mut self, out: &mut [f32]) {
        self.render_audio(out);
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
            if let Ok(bi) = b.players.binary_search_by_key(&p.id, |e| e.0) {
                let (_, bx, by, bax, bay) = b.players[bi];
                if let Ok(ai) = a.players.binary_search_by_key(&p.id, |e| e.0) {
                    let (_, ax, ay, aax, aay) = a.players[ai];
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
            if let Ok(bi) = b.enemies.binary_search_by_key(&e.id, |x| x.0) {
                let (_, bx, by, bfx, bfy) = b.enemies[bi];
                if let Ok(ai) = a.enemies.binary_search_by_key(&e.id, |x| x.0) {
                    let (_, ax, ay, afx, afy) = a.enemies[ai];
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
            if let Ok(bi) = b.props.binary_search_by_key(&pr.id, |x| x.0) {
                let (_, bx, by, bang) = b.props[bi];
                if let Ok(ai) = a.props.binary_search_by_key(&pr.id, |x| x.0) {
                    let (_, ax, ay, aang) = a.props[ai];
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
            if let Ok(bi) = b.projectiles.binary_search_by_key(&proj.id, |x| x.0) {
                let (_, bx, by) = b.projectiles[bi];
                if let Ok(ai) = a.projectiles.binary_search_by_key(&proj.id, |x| x.0) {
                    let (_, ax, ay) = a.projectiles[ai];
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

fn is_beam_blocking_prop(kind: PropKind) -> bool {
    matches!(
        kind,
        PropKind::StoneBoulder
            | PropKind::GlassPrism
            | PropKind::ShieldMonolith
            | PropKind::TeslaTurret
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

/// Pure-Rust smart cone aim-assist: snaps `(raw_ax, raw_ay)` smoothly onto the best clear-LOS
/// physical puzzle prop (`StoneBoulder`, `OilCask`, `GlassPrism`) or live enemy within a generous
/// forward cone, making walk-to-aim puzzles & combat effortless on mobile!
fn compute_aim_assist_dir(
    px: f32,
    py: f32,
    raw_ax: f32,
    raw_ay: f32,
    snap: &WorldSnapshot,
) -> (f32, f32) {
    let raw_len = (raw_ax * raw_ax + raw_ay * raw_ay).sqrt();
    if raw_len < 1e-4 {
        return (raw_ax, raw_ay);
    }
    let rx = raw_ax / raw_len;
    let ry = raw_ay / raw_len;

    let mut best_score = f32::MAX;
    let mut best_dir: Option<(f32, f32)> = None;

    // 1. Physical puzzle props (StoneBoulder, OilCask, GlassPrism): generous close-range snap!
    for pr in &snap.props {
        if !pr.active {
            continue;
        }
        let max_range = match pr.kind {
            PropKind::GlassPrism => 9.5,
            PropKind::StoneBoulder | PropKind::OilCask => 5.5,
            _ => continue,
        };
        let dx = pr.x - px;
        let dy = pr.y - py;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < 0.35 || dist > max_range {
            continue;
        }
        let ux = dx / dist;
        let uy = dy / dist;
        let cos_a = ux * rx + uy * ry;
        let min_cos = if dist < 4.0 { 0.56 } else { 0.72 };
        if cos_a < min_cos {
            continue;
        }
        let wall_d = raycast_solid_tile_dda(px, py, ux, uy, dist, &snap.map);
        if wall_d + 0.45 < dist {
            continue;
        }
        let angle_pen = (1.0 - cos_a) * 9.0;
        let score = dist * 0.65 + angle_pen - 1.2;
        if score < best_score {
            best_score = score;
            best_dir = Some((ux, uy));
        }
    }

    // 2. Live hostile enemies & Boss within 11.5 tiles
    for e in &snap.enemies {
        if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
            continue;
        }
        let dx = e.x - px;
        let dy = e.y - py;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < 0.35 || dist > 11.5 {
            continue;
        }
        let ux = dx / dist;
        let uy = dy / dist;
        let cos_a = ux * rx + uy * ry;
        let min_cos = if dist < 4.2 { 0.64 } else { 0.78 };
        if cos_a < min_cos {
            continue;
        }
        let wall_d = raycast_solid_tile_dda(px, py, ux, uy, dist, &snap.map);
        if wall_d + 0.45 < dist {
            continue;
        }
        let angle_pen = (1.0 - cos_a) * 11.0;
        let score = dist * 0.72 + angle_pen;
        if score < best_score {
            best_score = score;
            best_dir = Some((ux, uy));
        }
    }

    best_dir.unwrap_or((rx, ry))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wizzed_proto::movement::resolve_circle_against_props;
    use wizzed_proto::{PropSnapshot, TileOverlayKind};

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
            biome: BiomeKind::default(),
            biome_seed: 0,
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
        let props = [(4.0_f32, 4.0_f32, 0.52_f32)];
        let (rx, ry, rvx, _) = resolve_circle_against_props(
            3.6,
            4.0,
            5.4,
            0.0,
            PLAYER_RADIUS,
            true,
            false,
            &map,
            &props,
        );
        let dist = ((rx - 4.0).powi(2) + (ry - 4.0).powi(2)).sqrt();
        assert!(dist >= PLAYER_RADIUS + 0.52 - 1e-4);
        assert!(rvx <= 1e-4);
        assert!(!collides_solid_tile(rx, ry, PLAYER_RADIUS, true, &map));
    }

    #[test]
    fn dda_raycast_clamps_beam_cleanly_at_solid_walls() {
        let map = TileMapSnapshot {
            width: 8,
            height: 8,
            tiles_rev: 1,
            biome: BiomeKind::default(),
            biome_seed: 0,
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

    #[test]
    fn aim_assist_snaps_to_boulder_in_cone_and_ignores_wall_occluded() {
        let mut tiles = vec![TileKind::Floor; 64];
        for i in 0..8 {
            tiles[i] = TileKind::Wall;
            tiles[56 + i] = TileKind::Wall;
            tiles[i * 8] = TileKind::Wall;
            tiles[i * 8 + 7] = TileKind::Wall;
        }
        let snap = WorldSnapshot {
            tick: 1,
            time: 0.05,
            friendly_fire: true,
            paused: false,
            phase: GamePhase::Hub,
            map: TileMapSnapshot {
                width: 8,
                height: 8,
                tiles_rev: 1,
                biome: BiomeKind::default(),
                biome_seed: 0,
                tiles,
                overlays: vec![TileOverlayKind::None; 64],
                rooms: vec![],
                active_room_id: 0,
            },
            players: vec![],
            enemies: vec![],
            props: vec![PropSnapshot {
                id: 1,
                kind: PropKind::StoneBoulder,
                x: 5.0,
                y: 4.5,
                vx: 0.0,
                vy: 0.0,
                radius: 0.48,
                hp: 100.0,
                max_hp: 100.0,
                heat: 0.0,
                charge: 0.0,
                angle: 0.0,
                active: true,
                owner: None,
                relic_kind: None,
                vine_bound: false,
                anchor_x: 0.0,
                anchor_y: 0.0,
            }],
            projectiles: vec![],
            beams: vec![],
            singularities: vec![],
            spawn_telegraphs: vec![],
            floating_texts: vec![],
            events: vec![],
            summon_progress: 0.0,
            players_on_summon: 0,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
        };
        let (ax, ay) = compute_aim_assist_dir(2.5, 3.5, 1.0, 0.0, &snap);
        let expected_dx = 2.5_f32 / (2.5_f32.hypot(1.0));
        let expected_dy = 1.0_f32 / (2.5_f32.hypot(1.0));
        assert!((ax - expected_dx).abs() < 1e-4 && (ay - expected_dy).abs() < 1e-4);
    }
}
