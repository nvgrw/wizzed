//! Pure-Rust multi-touch mobile controller (`TouchOverlay`):
//! - Left floating virtual joystick (walk-to-aim + analog speed)
//! - Right curved 4-element arc (`FIRE`, `ICE`, `ZAP`, `SHIELD`)
//! - Right auxiliary buttons (`SELF`, `AREA`, emerald `HEAL`, `USE`, `CLR`)
//! - Right tap/hold `CAST` orb
//!
//! Uses independent `pointer_id` tracking so simultaneous dual-thumb play works seamlessly
//! on iOS/Android/Web and future native `winit` mobile builds with zero DOM elements.

use super::{
    COL_ACCENT, COL_BG_PANEL, COL_BORDER, COL_BORDER_HI, COL_FIRE, COL_HEAL, COL_ICE, COL_MUTED,
    COL_SHIELD, COL_SHOCK, COL_TEXT,
};
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Stroke, Vec2};
use wizzed_proto::{Element, InputAction};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RightControlId {
    Elem(Element),
    SelfCast,
    AreaCast,
    Heal,
    Use,
    Clear,
    Cast,
}

#[derive(Debug, Clone, Copy)]
struct CircleBtn {
    id: RightControlId,
    center: Pos2,
    radius: f32,
}

#[derive(Debug, Clone, Copy)]
struct RectBtn {
    id: RightControlId,
    rect: Rect,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TouchInputOut {
    pub move_x: f32,
    pub move_y: f32,
    pub aim_x: f32,
    pub aim_y: f32,
    pub cast_down: bool,
    pub active: bool,
}

pub struct TouchOverlay {
    move_pointer_id: Option<i64>,
    move_origin: Pos2,
    move_vec: Vec2,
    last_aim: Vec2,

    cast_pointer_id: Option<i64>,
    cast_down: bool,

    pressed_aux: Vec<(i64, RightControlId)>,
    last_screen: (f32, f32),
    last_safe: [f32; 4],
}

impl Default for TouchOverlay {
    fn default() -> Self {
        Self::new()
    }
}

impl TouchOverlay {
    #[inline]
    pub fn pos(x: f32, y: f32) -> Pos2 {
        Pos2::new(x, y)
    }

    pub fn new() -> Self {
        Self {
            move_pointer_id: None,
            move_origin: Pos2::ZERO,
            move_vec: Vec2::ZERO,
            last_aim: Vec2::new(1.0, 0.0),
            cast_pointer_id: None,
            cast_down: false,
            pressed_aux: Vec::with_capacity(4),
            last_screen: (800.0, 400.0),
            last_safe: [0.0; 4],
        }
    }

    pub fn reset(&mut self) {
        self.move_pointer_id = None;
        self.move_vec = Vec2::ZERO;
        self.cast_pointer_id = None;
        self.cast_down = false;
        self.pressed_aux.clear();
    }

    pub fn current_input(&self) -> TouchInputOut {
        TouchInputOut {
            move_x: self.move_vec.x,
            move_y: self.move_vec.y,
            aim_x: self.last_aim.x,
            aim_y: self.last_aim.y,
            cast_down: self.cast_down,
            active: self.move_pointer_id.is_some() || self.cast_pointer_id.is_some(),
        }
    }

    fn compute_layout(&self, w: f32, h: f32, safe: [f32; 4]) -> (Vec<CircleBtn>, Vec<RectBtn>, CircleBtn) {
        let [_, sar, sab, _] = safe;
        let scale = (h.min(w) / 390.0).clamp(0.76, 1.12);
        let cast_r = 38.0 * scale;
        let el_r = 22.0 * scale;
        let cast_c = Pos2::new(w - sar - 16.0 - cast_r, h - sab - 16.0 - cast_r);

        // Curved 4-element arc cleanly above-left of CAST (160°..76° -> zero overlap with SELF/AREA/HEAL!)
        let arc_r = 114.0 * scale;
        let angles_deg = [160.0_f32, 132.0, 104.0, 76.0];
        let elems = [Element::Fire, Element::Ice, Element::Shock, Element::Shield];
        let mut circles = Vec::with_capacity(4);
        for (&ang, &el) in angles_deg.iter().zip(elems.iter()) {
            let rad = ang.to_radians();
            let c = Pos2::new(
                cast_c.x + rad.cos() * arc_r,
                cast_c.y - rad.sin() * arc_r,
            );
            circles.push(CircleBtn {
                id: RightControlId::Elem(el),
                center: c,
                radius: el_r,
            });
        }

        let aux_w = 44.0 * scale;
        let aux_h = 26.0 * scale;
        let gap = 6.0 * scale;
        let heal_w = 48.0 * scale;
        let heal_h = 36.0 * scale;

        // Emerald HEAL button cleanly left of CAST bottom-half
        let heal_rect = Rect::from_center_size(
            Pos2::new(cast_c.x - cast_r - 12.0 * scale - heal_w * 0.5, cast_c.y + 16.0 * scale),
            Vec2::new(heal_w, heal_h),
        );
        // SELF & AREA stacked neatly left of HEAL (strictly below FIRE at dy = -39)
        let self_rect = Rect::from_center_size(
            Pos2::new(heal_rect.min.x - gap - aux_w * 0.5, cast_c.y + 4.0 * scale),
            Vec2::new(aux_w, aux_h),
        );
        let area_rect = Rect::from_center_size(
            Pos2::new(self_rect.center().x, self_rect.max.y + gap + aux_h * 0.5),
            Vec2::new(aux_w, aux_h),
        );
        // CLR & USE tucked neatly between CAST and the upper arc
        let small_w = 38.0 * scale;
        let small_h = 24.0 * scale;
        let clr_rect = Rect::from_center_size(
            Pos2::new(cast_c.x - small_w * 0.56, cast_c.y - cast_r - 10.0 * scale - small_h * 0.5),
            Vec2::new(small_w, small_h),
        );
        let use_rect = Rect::from_center_size(
            Pos2::new(cast_c.x + small_w * 0.56, clr_rect.center().y),
            Vec2::new(small_w, small_h),
        );

        let rects = vec![
            RectBtn { id: RightControlId::Heal, rect: heal_rect },
            RectBtn { id: RightControlId::SelfCast, rect: self_rect },
            RectBtn { id: RightControlId::AreaCast, rect: area_rect },
            RectBtn { id: RightControlId::Clear, rect: clr_rect },
            RectBtn { id: RightControlId::Use, rect: use_rect },
        ];
        let cast_btn = CircleBtn {
            id: RightControlId::Cast,
            center: cast_c,
            radius: cast_r,
        };
        (circles, rects, cast_btn)
    }

    #[cfg(test)]
    pub fn debug_layout_rects(&self, w: f32, h: f32, safe: [f32; 4]) -> Vec<Rect> {
        let (circles, rects, cast_btn) = self.compute_layout(w, h, safe);
        let mut out = Vec::new();
        for c in circles {
            out.push(Rect::from_center_size(c.center, Vec2::splat(c.radius * 2.0)));
        }
        for r in rects {
            out.push(r.rect);
        }
        out.push(Rect::from_center_size(cast_btn.center, Vec2::splat(cast_btn.radius * 2.0)));
        out
    }

    /// Process a touch pointer down event; returns `(consumed, Option<InputAction>)`.
    pub fn on_pointer_down(
        &mut self,
        pointer_id: i64,
        pos: Pos2,
        w: f32,
        h: f32,
        safe: [f32; 4],
    ) -> (bool, Option<InputAction>, bool) {
        self.last_screen = (w, h);
        self.last_safe = safe;
        let (circles, rects, cast_btn) = self.compute_layout(w, h, safe);

        // 1. Check CAST orb
        if pos.distance(cast_btn.center) <= cast_btn.radius * 1.15 {
            self.cast_pointer_id = Some(pointer_id);
            self.cast_down = true;
            return (true, None, false);
        }

        // 2. Check curved 4-element arc
        for btn in &circles {
            if pos.distance(btn.center) <= btn.radius * 1.16 {
                self.pressed_aux.push((pointer_id, btn.id));
                if let RightControlId::Elem(el) = btn.id {
                    return (true, Some(InputAction::Push(el)), false);
                }
            }
        }

        // 3. Check auxiliary buttons
        for btn in &rects {
            if btn.rect.expand(4.0).contains(pos) {
                self.pressed_aux.push((pointer_id, btn.id));
                return match btn.id {
                    RightControlId::SelfCast => (true, Some(InputAction::Cast(wizzed_proto::CastMode::SelfCast)), false),
                    RightControlId::AreaCast => (true, Some(InputAction::Cast(wizzed_proto::CastMode::AoE)), false),
                    RightControlId::Heal => (true, Some(InputAction::CastHeal), true),
                    RightControlId::Use => (true, Some(InputAction::Interact), false),
                    RightControlId::Clear => (true, Some(InputAction::Clear), false),
                    _ => (true, None, false),
                };
            }
        }

        // 4. Left-half floating virtual movement stick (below top HUD bar)
        if pos.x <= w * 0.52 && pos.y >= safe[0] + 68.0 {
            self.move_pointer_id = Some(pointer_id);
            self.move_origin = pos;
            self.move_vec = Vec2::ZERO;
            return (true, None, false);
        }

        (false, None, false)
    }

    pub fn on_pointer_move(&mut self, pointer_id: i64, pos: Pos2) -> bool {
        if self.move_pointer_id == Some(pointer_id) {
            let max_r = 44.0_f32;
            let delta = pos - self.move_origin;
            let dist = delta.length();
            if dist > 4.0 {
                let mag = (dist / max_r).min(1.0);
                let dir = delta / dist;
                self.move_vec = dir * mag;
                self.last_aim = dir;
            } else {
                self.move_vec = Vec2::ZERO;
            }
            return true;
        }
        self.cast_pointer_id == Some(pointer_id)
            || self.pressed_aux.iter().any(|(id, _)| *id == pointer_id)
    }

    /// Process pointer up/cancel; returns `(consumed, Option<InputAction>)`.
    pub fn on_pointer_up(&mut self, pointer_id: i64, cancelled: bool) -> (bool, Option<InputAction>) {
        if self.move_pointer_id == Some(pointer_id) {
            self.move_pointer_id = None;
            self.move_vec = Vec2::ZERO;
            return (true, None);
        }
        if self.cast_pointer_id == Some(pointer_id) {
            self.cast_pointer_id = None;
            self.cast_down = false;
            let act = if cancelled {
                None
            } else {
                Some(InputAction::Cast(wizzed_proto::CastMode::Forward))
            };
            return (true, act);
        }
        let before = self.pressed_aux.len();
        self.pressed_aux.retain(|(id, _)| *id != pointer_id);
        (self.pressed_aux.len() != before, None)
    }

    pub fn paint(
        &mut self,
        ctx: &egui::Context,
        w: f32,
        h: f32,
        safe: [f32; 4],
        heal_cd: f32,
        low_hp: bool,
        time: f32,
    ) {
        self.last_screen = (w, h);
        self.last_safe = safe;
        let (circles, rects, cast_btn) = self.compute_layout(w, h, safe);
        let is_pressed = |id: RightControlId| self.pressed_aux.iter().any(|(_, b)| *b == id);

        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Background,
            egui::Id::new("wizzed_touch_painter"),
        ));

        // 1. Floating left virtual joystick (only visible while dragging!)
        if self.move_pointer_id.is_some() {
            painter.circle_filled(
                self.move_origin,
                46.0,
                Color32::from_rgba_unmultiplied(18, 14, 36, 130),
            );
            painter.circle_stroke(
                self.move_origin,
                46.0,
                Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(140, 118, 205, 190)),
            );
            let knob = self.move_origin + self.move_vec * 44.0;
            painter.circle_filled(knob, 20.0, Color32::from_rgba_unmultiplied(243, 196, 107, 210));
            painter.circle_stroke(knob, 20.0, Stroke::new(2.0_f32, Color32::WHITE));
        }

        // 2. Curved 4-element buttons
        for btn in &circles {
            let RightControlId::Elem(el) = btn.id else { continue };
            let (col, lbl, glyph) = match el {
                Element::Fire => (COL_FIRE, "FIRE", "F"),
                Element::Ice => (COL_ICE, "ICE", "I"),
                Element::Shock => (COL_SHOCK, "ZAP", "Z"),
                Element::Shield => (COL_SHIELD, "SHD", "S"),
            };
            let pressed = is_pressed(btn.id);
            let r = if pressed { btn.radius * 0.92 } else { btn.radius };
            painter.circle_filled(
                btn.center,
                r,
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), if pressed { 255 } else { 225 }),
            );
            painter.circle_stroke(
                btn.center,
                r,
                Stroke::new(if pressed { 3.0_f32 } else { 2.0_f32 }, Color32::from_rgb(18, 12, 30)),
            );
            painter.text(
                Pos2::new(btn.center.x, btn.center.y - 5.0),
                Align2::CENTER_CENTER,
                glyph,
                FontId::monospace(14.0),
                Color32::from_rgb(20, 12, 26),
            );
            painter.text(
                Pos2::new(btn.center.x, btn.center.y + 10.0),
                Align2::CENTER_CENTER,
                lbl,
                FontId::monospace(8.5),
                Color32::from_rgb(20, 12, 26),
            );
        }

        // 3. Auxiliary buttons (SELF, AREA, HEAL, USE, CLR)
        for btn in &rects {
            let pressed = is_pressed(btn.id);
            let rect = if pressed { btn.rect.shrink(2.0) } else { btn.rect };
            match btn.id {
                RightControlId::Heal => {
                    let on_cd = heal_cd > 0.05;
                    let pulse = if low_hp { 0.5 + 0.5 * (time * 8.0).sin() } else { 0.0 };
                    let fill = if on_cd {
                        COL_BG_PANEL
                    } else {
                        Color32::from_rgba_unmultiplied(18, 56, 40, 235)
                    };
                    let stroke = if on_cd {
                        Stroke::new(1.5_f32, COL_BORDER)
                    } else {
                        Stroke::new(2.0 + pulse * 1.4, COL_HEAL)
                    };
                    painter.rect_filled(rect, CornerRadius::same(4), fill);
                    painter.rect_stroke(rect, CornerRadius::same(4), stroke, egui::StrokeKind::Inside);
                    let lbl = if on_cd {
                        format!("{:.1}s", heal_cd)
                    } else {
                        "+ HEAL".to_string()
                    };
                    painter.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        lbl,
                        FontId::monospace(10.0),
                        if on_cd { COL_MUTED } else { COL_HEAL },
                    );
                }
                _ => {
                    let lbl = match btn.id {
                        RightControlId::SelfCast => "SELF",
                        RightControlId::AreaCast => "AREA",
                        RightControlId::Use => "USE",
                        RightControlId::Clear => "CLR",
                        _ => "",
                    };
                    painter.rect_filled(rect, CornerRadius::same(3), COL_BG_PANEL);
                    painter.rect_stroke(
                        rect,
                        CornerRadius::same(3),
                        Stroke::new(1.5_f32, if pressed { COL_ACCENT } else { COL_BORDER_HI }),
                        egui::StrokeKind::Inside,
                    );
                    painter.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        lbl,
                        FontId::monospace(10.0),
                        if pressed { COL_ACCENT } else { COL_TEXT },
                    );
                }
            }
        }

        // 4. Right CAST orb
        let cr = if self.cast_down { cast_btn.radius * 0.93 } else { cast_btn.radius };
        painter.circle_filled(
            cast_btn.center,
            cr + 6.0,
            Color32::from_rgba_unmultiplied(18, 14, 34, 175),
        );
        painter.circle_stroke(
            cast_btn.center,
            cr + 6.0,
            Stroke::new(2.5_f32, COL_ACCENT),
        );
        painter.circle_filled(
            cast_btn.center,
            cr * 0.72,
            if self.cast_down {
                Color32::from_rgb(255, 224, 130)
            } else {
                COL_ACCENT
            },
        );
        painter.text(
            cast_btn.center,
            Align2::CENTER_CENTER,
            "CAST",
            FontId::monospace(12.0),
            Color32::from_rgb(22, 16, 36),
        );
    }
}
