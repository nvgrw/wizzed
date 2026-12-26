//! Pure-Rust, platform-agnostic immediate-mode UI (`egui 0.31`) for Wizzed.
//!
//! Renders 100% of the HUD, collapsible toolbar, Wizard Loadout (with live 3D rotating
//! wizard preview), Leaderboard, Relic Draft, Spell & Alchemy Guide, Victory/Game Over
//! screens, Desktop keycap bar, and Mobile multi-touch controller directly through `wgpu 24`.

pub mod hud_panels;
pub mod modals;
pub mod touch;

use crate::preview::WizardPreviewRequest;
use egui::{Color32, CornerRadius, FontFamily, FontId, Margin, Pos2, Rect, Stroke, Vec2};
use serde::{Deserialize, Serialize};
use wizzed_proto::{
    ClientMsg, Element, GamePhase, InputAction, LeaderboardEntry, PlayerId, RelicKind, RobeColor,
    RoomKind, SimEvent, WizardHat, WorldSnapshot,
};

pub use touch::{TouchInputOut, TouchOverlay};

// Wizzed dark-arcane palette matching original visual identity
pub const COL_BG_PANEL: Color32 = Color32::from_rgba_premultiplied(16, 12, 30, 232);
pub const COL_BG_CARD: Color32 = Color32::from_rgb(24, 19, 44);
pub const COL_BG_BTN: Color32 = Color32::from_rgb(29, 23, 54);
pub const COL_BG_BTN_HOVER: Color32 = Color32::from_rgb(42, 33, 78);
pub const COL_BORDER: Color32 = Color32::from_rgb(61, 50, 100);
pub const COL_BORDER_HI: Color32 = Color32::from_rgb(124, 103, 184);
pub const COL_TEXT: Color32 = Color32::from_rgb(236, 231, 248);
pub const COL_MUTED: Color32 = Color32::from_rgb(159, 148, 189);
pub const COL_ACCENT: Color32 = Color32::from_rgb(243, 196, 107);
pub const COL_FIRE: Color32 = Color32::from_rgb(255, 118, 42);
pub const COL_ICE: Color32 = Color32::from_rgb(88, 224, 255);
pub const COL_SHOCK: Color32 = Color32::from_rgb(255, 232, 74);
pub const COL_SHIELD: Color32 = Color32::from_rgb(194, 108, 255);
pub const COL_HEAL: Color32 = Color32::from_rgb(76, 232, 150);
pub const COL_HP_HIGH: Color32 = Color32::from_rgb(64, 214, 124);
pub const COL_HP_MID: Color32 = Color32::from_rgb(240, 186, 62);
pub const COL_HP_LOW: Color32 = Color32::from_rgb(228, 66, 92);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KeymapPreset {
    Qwerty,
    Colemak,
}

impl KeymapPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Qwerty => "QWERTY",
            Self::Colemak => "COLEMAK",
        }
    }

    pub fn keycaps(self) -> (&'static str, &'static str, &'static str, &'static str, &'static str, &'static str) {
        match self {
            Self::Qwerty => ("1/Q", "2/E", "3/R", "4/F", "C", "G"),
            Self::Colemak => ("1/Q", "2/F", "3/P", "4/T", "C", "D"),
        }
    }
}

/// Outgoing UI commands executed by the thin platform host (`wizzed-web` or future `winit`).
#[derive(Debug, Clone, Serialize)]
pub enum UiCommand {
    SendClientMsg(ClientMsg),
    SaveLoadout {
        display_name: String,
        robe: RobeColor,
        hat: WizardHat,
    },
    RefreshLeaderboard,
    SetBgm(bool),
    SetSfx(bool),
    SetDof(bool),
    ToggleDpr,
    ToggleFpsCap,
    SetTouchOverlay(bool),
    SetKeymap(KeymapPreset),
    RequestFullscreen,
    TriggerHeal,
    PushAction(InputAction),
    ClickToast,
    FocusSoftKeyboard {
        focused: bool,
        text: String,
    },
}

#[derive(Debug, Clone)]
pub struct HostPrefs {
    pub bgm_enabled: bool,
    pub sfx_enabled: bool,
    pub dof_enabled: bool,
    pub hi_dpr: bool,
    pub fps_cap60: bool,
    pub is_fullscreen: bool,
    pub touch_enabled: bool,
    pub is_coarse_pointer: bool,
    pub keymap: KeymapPreset,
}

impl Default for HostPrefs {
    fn default() -> Self {
        Self {
            bgm_enabled: false,
            sfx_enabled: true,
            dof_enabled: true,
            hi_dpr: true,
            fps_cap60: false,
            is_fullscreen: false,
            touch_enabled: false,
            is_coarse_pointer: false,
            keymap: KeymapPreset::Qwerty,
        }
    }
}

#[derive(Debug, Clone)]
pub struct UiToast {
    pub text: String,
    pub remaining_secs: f32,
    pub is_relic: bool,
    pub clickable: bool,
}

#[derive(Debug, Clone)]
pub struct RoomBanner {
    pub title: String,
    pub subtitle: String,
    pub remaining_secs: f32,
    pub total_secs: f32,
    pub is_complete: bool,
}

/// Read-only per-frame view model passed into [`UiState::run`].
pub struct UiViewModel<'a> {
    pub snapshot: Option<&'a WorldSnapshot>,
    pub local_player_id: Option<PlayerId>,
    pub room_label: &'a str,
    pub backend_fps_label: &'a str,
    pub screen_w_pts: f32,
    pub screen_h_pts: f32,
    pub pixels_per_point: f32,
    /// Safe-area insets `[top, right, bottom, left]` in logical points.
    pub safe_insets_pts: [f32; 4],
    pub time_secs: f64,
    pub prefs: &'a HostPrefs,
    pub leaderboard: &'a [LeaderboardEntry],
    pub leaderboard_loaded: bool,
    pub connection_toast: Option<(&'a str, bool)>,
}

/// Persistent pure-Rust UI state (zero DOM or `wgpu` dependency — 100% headless-testable!).
pub struct UiState {
    pub ctx: egui::Context,
    pub touch: TouchOverlay,
    pub show_loadout: bool,
    pub show_guide: bool,
    pub show_relic_popover: bool,
    pub toolbar_open: bool,

    // Editable Wizard loadout draft
    pub draft_name: String,
    pub draft_robe: RobeColor,
    pub draft_hat: WizardHat,
    pub draft_initialized: bool,
    pub preview_yaw: f32,
    pub preview_dragging: bool,

    // Smooth HP trail, room clear celebration banner & transient toasts
    pub hp_trail_ratio: f32,
    pub room_banner: Option<RoomBanner>,
    pub transient_toast: Option<UiToast>,
    pub owned_relics: Vec<RelicKind>,
    pub relics_initialized: bool,
    pub picked_draft_key: Option<(u8, [RelicKind; 3])>,
    last_event_tick: Option<u64>,
    run_banner_key: Option<(u8, u64)>,
    announced_cleared_rooms: Vec<u8>,

    // Platform input routing state
    raw_events: Vec<egui::Event>,
    modifiers: egui::Modifiers,
    pub wants_pointer: bool,
    pub wants_keyboard: bool,
    pub last_ime_focused: bool,
    pub modal_open_cached: bool,
    pub hud_rects: Vec<Rect>,
    pub time_accum: f32,
}

impl Default for UiState {
    fn default() -> Self {
        Self::new()
    }
}

impl UiState {
    pub fn new() -> Self {
        let ctx = egui::Context::default();
        apply_wizzed_style(&ctx);
        Self {
            ctx,
            touch: TouchOverlay::new(),
            show_loadout: false,
            show_guide: false,
            show_relic_popover: false,
            toolbar_open: false,
            draft_name: "Wizard".to_string(),
            draft_robe: RobeColor::Amethyst,
            draft_hat: WizardHat::PointedHood,
            draft_initialized: false,
            preview_yaw: 0.38,
            preview_dragging: false,
            hp_trail_ratio: 1.0,
            room_banner: None,
            transient_toast: None,
            owned_relics: Vec::new(),
            relics_initialized: false,
            picked_draft_key: None,
            last_event_tick: None,
            run_banner_key: None,
            announced_cleared_rooms: Vec::new(),
            raw_events: Vec::with_capacity(32),
            modifiers: egui::Modifiers::NONE,
            wants_pointer: false,
            wants_keyboard: false,
            last_ime_focused: false,
            modal_open_cached: false,
            hud_rects: Vec::with_capacity(8),
            time_accum: 0.0,
        }
    }

    /// True if logical screen point `(x, y)` lies over any HUD panel, toolbar, popover, or toast
    /// (prevents mobile `TouchOverlay` from stealing taps on `= MENU` or toolbar buttons!).
    pub fn is_pos_over_hud(&self, x: f32, y: f32) -> bool {
        let p = Pos2::new(x, y);
        self.hud_rects.iter().any(|r| r.expand(6.0).contains(p))
    }

    pub fn sync_profile(&mut self, name: String, robe: RobeColor, hat: WizardHat) {
        self.draft_name = if name.trim().is_empty() {
            "Wizard".to_string()
        } else {
            name
        };
        self.draft_robe = robe;
        self.draft_hat = hat;
        self.draft_initialized = true;
    }

    pub fn set_draft_name_from_ime(&mut self, text: String) {
        self.draft_name = text.chars().take(20).collect();
    }

    pub fn show_toast(&mut self, text: impl Into<String>, secs: f32, is_relic: bool) {
        self.transient_toast = Some(UiToast {
            text: text.into(),
            remaining_secs: secs.max(0.5),
            is_relic,
            clickable: false,
        });
    }

    pub fn show_room_banner(
        &mut self,
        title: impl Into<String>,
        subtitle: impl Into<String>,
        secs: f32,
        is_complete: bool,
    ) {
        let total = secs.max(1.0);
        self.room_banner = Some(RoomBanner {
            title: title.into(),
            subtitle: subtitle.into(),
            remaining_secs: total,
            total_secs: total,
            is_complete,
        });
    }

    /// Observe an authoritative snapshot immediately upon receipt (safe to call both on WebSocket
    /// arrival and during `UiState::run`). Deduplicates by `snap.tick` and combines event-driven
    /// triggers with an authoritative `room.cleared` state-diff fallback so a `ROOM CLEARED!`
    /// banner can never be lost if multiple ticks coalesce between render frames.
    pub fn observe_snapshot(&mut self, snap: &WorldSnapshot) {
        if self.last_event_tick == Some(snap.tick) {
            return;
        }
        self.last_event_tick = Some(snap.tick);

        let run_key = match &snap.phase {
            GamePhase::Hub => None,
            GamePhase::ActiveRun { floor, seed, .. }
            | GamePhase::Victory { floor, seed, .. }
            | GamePhase::GameOver { floor, seed, .. } => Some((*floor, *seed)),
            GamePhase::RelicDraft { floor, .. } => Some((
                *floor,
                self.run_banner_key
                    .filter(|(f, _)| *f == *floor)
                    .map(|(_, s)| s)
                    .unwrap_or(0),
            )),
        };

        let has_room_cleared_event = snap
            .events
            .iter()
            .any(|ev| matches!(ev, SimEvent::RoomCleared { .. }));

        match run_key {
            None => {
                self.run_banner_key = None;
                self.announced_cleared_rooms.clear();
            }
            Some(key) if self.run_banner_key != Some(key) => {
                self.run_banner_key = Some(key);
                self.announced_cleared_rooms.clear();
                // Establish baseline for rooms already cleared before hot-join (unless cleared this tick).
                if !has_room_cleared_event {
                    for r in &snap.map.rooms {
                        if r.kind == RoomKind::Combat && r.cleared {
                            self.announced_cleared_rooms.push(r.id);
                        }
                    }
                }
            }
            Some(_) => {}
        }

        let mut fired_clear_banner = false;
        for ev in &snap.events {
            if let SimEvent::RoomCleared {
                room_label,
                rooms_cleared,
                total_combat_rooms,
                ..
            } = ev
            {
                for r in &snap.map.rooms {
                    if r.kind == RoomKind::Combat
                        && r.cleared
                        && !self.announced_cleared_rooms.contains(&r.id)
                    {
                        self.announced_cleared_rooms.push(r.id);
                    }
                }
                let is_all = *total_combat_rooms > 0 && *rooms_cleared >= *total_combat_rooms;
                let (title, subtitle, dur) = if is_all {
                    (
                        "ALL CHAMBERS CLEARED!",
                        format!("{room_label} • {rooms_cleared}/{total_combat_rooms}"),
                        4.0,
                    )
                } else if *total_combat_rooms > 0 {
                    (
                        "ROOM CLEARED!",
                        format!("{room_label} • {rooms_cleared}/{total_combat_rooms} Chambers"),
                        3.6,
                    )
                } else {
                    ("ROOM CLEARED!", room_label.clone(), 3.6)
                };
                self.show_room_banner(title, subtitle, dur, is_all);
                fired_clear_banner = true;
            }
        }

        if !fired_clear_banner && run_key.is_some() {
            // Authoritative state-diff fallback: if any combat chamber transitioned to `cleared`
            // (even across dropped/resynced events), guarantee the ROOM CLEARED banner still shows!
            let mut newly_cleared: Option<(u8, String)> = None;
            for r in &snap.map.rooms {
                if r.kind == RoomKind::Combat
                    && r.cleared
                    && !self.announced_cleared_rooms.contains(&r.id)
                {
                    self.announced_cleared_rooms.push(r.id);
                    newly_cleared = Some((r.id, r.label.clone()));
                }
            }
            if let Some((_, room_label)) = newly_cleared {
                let (rooms_cleared, total_combat_rooms) = match &snap.phase {
                    GamePhase::ActiveRun {
                        rooms_cleared,
                        total_combat_rooms,
                        ..
                    } => (*rooms_cleared, *total_combat_rooms),
                    GamePhase::RelicDraft { .. } => {
                        let n = snap
                            .map
                            .rooms
                            .iter()
                            .filter(|r| r.kind == RoomKind::Combat && r.cleared)
                            .count() as u8;
                        (n, n)
                    }
                    _ => {
                        let n = snap
                            .map
                            .rooms
                            .iter()
                            .filter(|r| r.kind == RoomKind::Combat && r.cleared)
                            .count() as u8;
                        (n, 0)
                    }
                };
                let is_all = total_combat_rooms > 0 && rooms_cleared >= total_combat_rooms;
                let (title, subtitle, dur) = if is_all {
                    (
                        "ALL CHAMBERS CLEARED!",
                        format!("{room_label} • {rooms_cleared}/{total_combat_rooms}"),
                        4.0,
                    )
                } else if total_combat_rooms > 0 {
                    (
                        "ROOM CLEARED!",
                        format!("{room_label} • {rooms_cleared}/{total_combat_rooms} Chambers"),
                        3.6,
                    )
                } else {
                    ("ROOM CLEARED!", room_label, 3.6)
                };
                self.show_room_banner(title, subtitle, dur, is_all);
                fired_clear_banner = true;
            }
        }

        if !fired_clear_banner {
            if snap
                .events
                .iter()
                .any(|ev| matches!(ev, SimEvent::DoorOpened { .. }))
            {
                let room_name = snap
                    .map
                    .rooms
                    .iter()
                    .find(|r| r.id == snap.map.active_room_id)
                    .map(|r| r.label.clone())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "Path Ahead Open".to_string());
                self.show_room_banner("GATE UNLOCKED!", room_name, 2.8, false);
            }
        }
    }

    pub fn toggle_guide(&mut self) {
        self.show_guide = !self.show_guide;
        if self.show_guide {
            self.show_loadout = false;
            self.show_relic_popover = false;
        }
    }

    pub fn close_all_modals(&mut self) -> bool {
        let had = self.show_loadout || self.show_guide || self.show_relic_popover;
        self.show_loadout = false;
        self.show_guide = false;
        self.show_relic_popover = false;
        had
    }

    pub fn is_modal_open(&self, snap: Option<&WorldSnapshot>, local_id: Option<PlayerId>) -> bool {
        if self.show_loadout || self.show_guide {
            return true;
        }
        if let Some(s) = snap {
            if s.paused {
                return true;
            }
            match &s.phase {
                GamePhase::Victory { .. } | GamePhase::GameOver { .. } => return true,
                GamePhase::RelicDraft {
                    floor,
                    choices,
                    picked_by,
                    ..
                } => {
                    let already_local = self.picked_draft_key == Some((*floor, *choices));
                    let already_srv = local_id.map(|id| picked_by.contains(&id)).unwrap_or(false);
                    if !already_local && !already_srv {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    /// Build the 3D Wizard Preview request for the current frame.
    pub fn preview_request(&self) -> (WizardPreviewRequest, bool) {
        let req = WizardPreviewRequest {
            robe: self.draft_robe,
            hat: self.draft_hat,
            yaw: self.preview_yaw,
            bob_time: self.time_accum,
        };
        (req, self.show_loadout)
    }

    pub fn push_pointer_moved(&mut self, x: f32, y: f32) {
        self.raw_events.push(egui::Event::PointerMoved(Pos2::new(x, y)));
    }

    pub fn push_pointer_gone(&mut self) {
        self.raw_events.push(egui::Event::PointerGone);
    }

    pub fn push_pointer_button(&mut self, x: f32, y: f32, button: u8, pressed: bool) {
        let btn = match button {
            0 => egui::PointerButton::Primary,
            1 => egui::PointerButton::Middle,
            2 => egui::PointerButton::Secondary,
            _ => return,
        };
        self.raw_events.push(egui::Event::PointerMoved(Pos2::new(x, y)));
        self.raw_events.push(egui::Event::PointerButton {
            pos: Pos2::new(x, y),
            button: btn,
            pressed,
            modifiers: self.modifiers,
        });
    }

    pub fn push_wheel(&mut self, dx: f32, dy: f32) {
        self.raw_events.push(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: Vec2::new(-dx, -dy),
            modifiers: self.modifiers,
        });
    }

    pub fn push_key(&mut self, code: &str, key: &str, pressed: bool, ctrl: bool, alt: bool, meta: bool, shift: bool) {
        self.modifiers = egui::Modifiers {
            alt,
            ctrl,
            shift,
            mac_cmd: meta,
            command: ctrl || meta,
        };
        if let Some(ek) = map_dom_code_to_egui_key(code) {
            self.raw_events.push(egui::Event::Key {
                key: ek,
                physical_key: Some(ek),
                pressed,
                repeat: false,
                modifiers: self.modifiers,
            });
        }
        if pressed && !ctrl && !alt && !meta && key.chars().count() == 1 {
            let ch = key.chars().next().unwrap();
            if !ch.is_control() {
                self.raw_events.push(egui::Event::Text(key.to_string()));
            }
        }
    }

    pub fn push_text(&mut self, text: String) {
        if !text.is_empty() {
            self.raw_events.push(egui::Event::Text(text));
        }
    }

    /// Run one frame of pure-Rust UI layout and return `(egui::FullOutput, Vec<UiCommand>)`.
    pub fn run(
        &mut self,
        vm: &UiViewModel<'_>,
        preview_tex: Option<egui::TextureId>,
        dt: f32,
    ) -> (egui::FullOutput, Vec<UiCommand>) {
        self.time_accum += dt;
        if self.show_loadout && !self.preview_dragging {
            self.preview_yaw = (self.preview_yaw + dt * 0.72) % std::f32::consts::TAU;
        }
        if let Some(b) = &mut self.room_banner {
            b.remaining_secs -= dt;
            if b.remaining_secs <= 0.0 {
                self.room_banner = None;
            }
        }
        if let Some(t) = &mut self.transient_toast {
            t.remaining_secs -= dt;
            if t.remaining_secs <= 0.0 {
                self.transient_toast = None;
            }
        }

        // Track new relic pickups & combat room clears for celebration banners & smooth HP trail
        if let Some(snap) = vm.snapshot {
            self.observe_snapshot(snap);
            if !matches!(snap.phase, GamePhase::RelicDraft { .. }) {
                self.picked_draft_key = None;
            }
            if let Some(local) = vm
                .local_player_id
                .and_then(|id| snap.players.iter().find(|p| p.id == id))
            {
                let ratio = (local.hp / local.max_hp.max(1.0)).clamp(0.0, 1.0);
                if ratio >= self.hp_trail_ratio {
                    self.hp_trail_ratio = ratio;
                } else {
                    self.hp_trail_ratio =
                        (self.hp_trail_ratio - dt * 0.45).max(ratio);
                }

                if !self.draft_initialized {
                    self.sync_profile(local.name.clone(), local.robe, local.hat);
                }

                if local.relics.is_empty() {
                    self.owned_relics.clear();
                    self.relics_initialized = true;
                } else {
                    if self.relics_initialized {
                        for &rk in &local.relics {
                            if !self.owned_relics.contains(&rk) {
                                self.show_toast(
                                    format!("RELIC: {} — {}", rk.name(), rk.description()),
                                    3.2,
                                    true,
                                );
                            }
                        }
                    }
                    self.owned_relics = local.relics.clone();
                    self.relics_initialized = true;
                }
            }
        }

        let modal_open = self.is_modal_open(vm.snapshot, vm.local_player_id);
        self.modal_open_cached = modal_open;
        if modal_open {
            self.touch.reset();
        }

        let ppp = vm.pixels_per_point.clamp(0.5, 4.0);
        // Never call `set_pixels_per_point(ppp)` here — in egui 0.31 it mutates `zoom_factor = ppp / prev_native`,
        // corrupting layout scale whenever DPR changes! Setting `zoom_factor = 1.0` + `native_pixels_per_point = Some(ppp)`
        // guarantees exact crisp native Hi-DPI rendering at every DPR and viewport size.
        self.ctx.set_zoom_factor(1.0);

        let mut raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(vm.screen_w_pts.max(1.0), vm.screen_h_pts.max(1.0)),
            )),
            time: Some(vm.time_secs),
            predicted_dt: dt.clamp(1.0 / 240.0, 0.1),
            modifiers: self.modifiers,
            events: std::mem::take(&mut self.raw_events),
            focused: true,
            ..Default::default()
        };
        if let Some(vp) = raw_input.viewports.get_mut(&egui::ViewportId::ROOT) {
            vp.native_pixels_per_point = Some(ppp);
        }

        let mut cmds: Vec<UiCommand> = Vec::new();
        let mut ime_focused_now = false;
        self.hud_rects.clear();

        let ctx = self.ctx.clone();
        let output = ctx.run(raw_input, |ctx| {
            // 1. Mobile pure-Rust multi-touch overlay (painted underneath modals, only when no modal is open)
            if vm.prefs.touch_enabled && !modal_open {
                let (heal_cd, low_hp) = local_heal_state(vm);
                self.touch.paint(
                    ctx,
                    vm.screen_w_pts,
                    vm.screen_h_pts,
                    vm.safe_insets_pts,
                    heal_cd,
                    low_hp,
                    self.time_accum,
                );
            }

            // 2. Top-left HUD card, Active Relics popover, collapsible Toolbar, Boss/Summon banners & Desktop bar
            hud_panels::draw_hud_panels(self, ctx, vm, preview_tex, modal_open, &mut cmds);

            // 3. Modals (Wizard Loadout + 3D Preview + Leaderboard, Relic Draft, Spell Guide, Victory/Game Over)
            ime_focused_now = modals::draw_modals(self, ctx, vm, preview_tex, &mut cmds);

            // 4. Dedicated Top-Center Room Cleared / Gate Unlocked celebration banner
            hud_panels::draw_room_banner(self, ctx, vm);

            // 5. Connection / Relic / Pointer-Lock Toast banner
            hud_panels::draw_toast(self, ctx, vm, &mut cmds);
        });

        if ime_focused_now != self.last_ime_focused {
            self.last_ime_focused = ime_focused_now;
            cmds.push(UiCommand::FocusSoftKeyboard {
                focused: ime_focused_now,
                text: self.draft_name.clone(),
            });
        }

        self.wants_pointer =
            modal_open || self.ctx.is_pointer_over_area() || self.ctx.is_using_pointer();
        self.wants_keyboard = self.ctx.wants_keyboard_input();

        (output, cmds)
    }
}

pub fn local_heal_state(vm: &UiViewModel<'_>) -> (f32, bool) {
    if let (Some(snap), Some(lid)) = (vm.snapshot, vm.local_player_id) {
        if let Some(p) = snap.players.iter().find(|p| p.id == lid) {
            let low = p.heal_cd <= 0.05 && p.alive && p.hp > 0.0 && p.hp < 45.0;
            return (p.heal_cd.max(0.0), low);
        }
    }
    (0.0, false)
}

pub fn element_color(el: Element) -> Color32 {
    match el {
        Element::Fire => COL_FIRE,
        Element::Ice => COL_ICE,
        Element::Shock => COL_SHOCK,
        Element::Shield => COL_SHIELD,
    }
}

pub fn robe_color32(robe: RobeColor) -> Color32 {
    let (rgb, _) = robe.palette();
    Color32::from_rgb(rgb[0], rgb[1], rgb[2])
}

pub fn apply_wizzed_style(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.text_styles.insert(
        egui::TextStyle::Body,
        FontId::new(12.5, FontFamily::Monospace),
    );
    style.text_styles.insert(
        egui::TextStyle::Button,
        FontId::new(11.5, FontFamily::Monospace),
    );
    style.text_styles.insert(
        egui::TextStyle::Heading,
        FontId::new(15.5, FontFamily::Monospace),
    );
    style.text_styles.insert(
        egui::TextStyle::Small,
        FontId::new(10.5, FontFamily::Monospace),
    );
    style.spacing.item_spacing = Vec2::new(6.0, 5.0);
    style.spacing.button_padding = Vec2::new(8.0, 4.0);
    style.spacing.window_margin = Margin::same(12);

    let mut v = egui::Visuals::dark();
    v.window_fill = COL_BG_PANEL;
    v.panel_fill = COL_BG_PANEL;
    v.faint_bg_color = COL_BG_CARD;
    v.extreme_bg_color = Color32::from_rgb(14, 10, 26);
    v.window_stroke = Stroke::new(2.0_f32, COL_BORDER_HI);
    v.window_corner_radius = CornerRadius::same(2);
    v.override_text_color = Some(COL_TEXT);

    v.widgets.noninteractive.bg_fill = COL_BG_CARD;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, COL_BORDER);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(2);

    v.widgets.inactive.bg_fill = COL_BG_BTN;
    v.widgets.inactive.weak_bg_fill = COL_BG_BTN;
    v.widgets.inactive.bg_stroke = Stroke::new(1.5_f32, COL_BORDER);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, COL_TEXT);
    v.widgets.inactive.corner_radius = CornerRadius::same(2);

    v.widgets.hovered.bg_fill = COL_BG_BTN_HOVER;
    v.widgets.hovered.weak_bg_fill = COL_BG_BTN_HOVER;
    v.widgets.hovered.bg_stroke = Stroke::new(1.5_f32, COL_BORDER_HI);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, COL_ACCENT);
    v.widgets.hovered.corner_radius = CornerRadius::same(2);

    v.widgets.active.bg_fill = Color32::from_rgb(56, 42, 102);
    v.widgets.active.weak_bg_fill = Color32::from_rgb(56, 42, 102);
    v.widgets.active.bg_stroke = Stroke::new(2.0_f32, COL_ACCENT);
    v.widgets.active.fg_stroke = Stroke::new(1.0_f32, COL_ACCENT);
    v.widgets.active.corner_radius = CornerRadius::same(2);

    v.selection.bg_fill = Color32::from_rgb(92, 68, 160);
    v.selection.stroke = Stroke::new(1.5_f32, COL_ACCENT);

    style.visuals = v;
    ctx.set_style(style);
}

fn map_dom_code_to_egui_key(code: &str) -> Option<egui::Key> {
    use egui::Key;
    match code {
        "Backspace" => Some(Key::Backspace),
        "Delete" => Some(Key::Delete),
        "Enter" | "NumpadEnter" => Some(Key::Enter),
        "Escape" => Some(Key::Escape),
        "Tab" => Some(Key::Tab),
        "Space" => Some(Key::Space),
        "ArrowLeft" => Some(Key::ArrowLeft),
        "ArrowRight" => Some(Key::ArrowRight),
        "ArrowUp" => Some(Key::ArrowUp),
        "ArrowDown" => Some(Key::ArrowDown),
        "Home" => Some(Key::Home),
        "End" => Some(Key::End),
        "KeyA" => Some(Key::A),
        "KeyC" => Some(Key::C),
        "KeyV" => Some(Key::V),
        "KeyX" => Some(Key::X),
        _ => None,
    }
}
