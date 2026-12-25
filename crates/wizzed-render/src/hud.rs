//! Crisp native-resolution 2D screen-space HUD builder:
//! overhead 3-element spell pips, micro HP/ward bars, status icons, aim reticle,
//! floating pixel combat chants (`SCROMZORPATE!`), and strict Fog-of-War corner minimap.

use crate::atlas::{font_glyph_uv, SpriteId};
use crate::camera::CameraState;
use crate::pipelines::HudInstance;
use wizzed_proto::{Element, EnemyKind, PlayerId, PropKind, RoomInfo, RoomKind, TileKind, WorldSnapshot};
use glam::{Vec2, Vec3};

/// Fog-of-War predicate: ONLY `discovered == true` rooms appear on the corner minimap
/// (guarantees undiscovered procedural wings & `RoomKind::SecretRoom` are never leaked).
#[inline]
pub fn minimap_room_visible(r: &RoomInfo) -> bool {
    r.discovered
}

/// Computes the minimap framing `(view_min_x, view_min_y, span_x, span_y)` strictly from
/// discovered rooms (never leaking undiscovered room coordinates). Multi-room floors enforce a
/// crisp minimum span so a single starting chamber stays well-proportioned and expands smoothly
/// as players discover adjacent rooms.
pub fn minimap_discovered_bounds(rooms: &[RoomInfo]) -> Option<(f32, f32, f32, f32)> {
    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    let mut visible_count = 0usize;
    for r in rooms {
        if !minimap_room_visible(r) {
            continue;
        }
        visible_count += 1;
        min_x = min_x.min(r.x as f32);
        min_y = min_y.min(r.y as f32);
        max_x = max_x.max((r.x + r.w) as f32);
        max_y = max_y.max((r.y + r.h) as f32);
    }
    if visible_count == 0 {
        return None;
    }
    let (min_span_x, min_span_y) = if rooms.len() > 1 {
        (34.0_f32, 26.0_f32)
    } else {
        (1.0_f32, 1.0_f32)
    };
    let span_x = (max_x - min_x).max(min_span_x);
    let span_y = (max_y - min_y).max(min_span_y);
    let cx = (min_x + max_x) * 0.5;
    let cy = (min_y + max_y) * 0.5;
    Some((cx - span_x * 0.5, cy - span_y * 0.5, span_x, span_y))
}

#[inline]
pub fn safe_top_right_hud(
    safe_insets: [f32; 4],
    swap_w: u32,
    swap_h: u32,
    virt_w: f32,
    virt_h: f32,
) -> (f32, f32) {
    let sw = swap_w.max(1) as f32;
    let sh = swap_h.max(1) as f32;
    let top_hud = (safe_insets[0] * (virt_h / sh)).clamp(0.0, virt_h * 0.25);
    let right_hud = (safe_insets[1] * (virt_w / sw)).clamp(0.0, virt_w * 0.25);
    (top_hud, right_hud)
}

#[inline]
pub fn make_hud(x: f32, y: f32, w: f32, h: f32, sprite: SpriteId, tint: [f32; 4]) -> HudInstance {
    HudInstance {
        pos_size: [x, y, w, h],
        uv_rect: sprite.uv_rect(),
        tint,
    }
}

pub fn push_micro_hp_bar(
    out: &mut Vec<HudInstance>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    ratio: f32,
    fill_color: [f32; 4],
) {
    out.push(make_hud(
        x - 1.0,
        y - 1.0,
        w + 2.0,
        h + 2.0,
        SpriteId::WhitePixel,
        [0.05, 0.04, 0.09, 0.92],
    ));
    out.push(make_hud(
        x,
        y,
        w,
        h,
        SpriteId::WhitePixel,
        [0.14, 0.11, 0.22, 0.92],
    ));
    let fw = (w * ratio.clamp(0.0, 1.0)).ceil();
    if fw > 0.0 {
        out.push(make_hud(x, y, fw, h, SpriteId::WhitePixel, fill_color));
    }
}

pub fn push_pixel_text_centered(
    out: &mut Vec<HudInstance>,
    text: &str,
    center_x: f32,
    y: f32,
    scale: f32,
    color: [f32; 4],
) {
    let char_count = text.chars().count();
    if char_count == 0 {
        return;
    }
    let glyph_w = (5.0 * scale).max(3.0);
    let glyph_h = (7.0 * scale).max(5.0);
    let advance = (6.0 * scale).max(4.0);
    let total_w = char_count as f32 * advance - (advance - glyph_w);
    let start_x = (center_x - total_w * 0.5).round();
    let shadow_col = [0.05, 0.03, 0.10, color[3] * 0.92];

    for (i, ch) in text.chars().enumerate() {
        if ch == ' ' {
            continue;
        }
        let gx = (start_x + i as f32 * advance).round();
        let uv = font_glyph_uv(ch);
        out.push(HudInstance {
            pos_size: [gx + 1.0, y + 1.0, glyph_w, glyph_h],
            uv_rect: uv,
            tint: shadow_col,
        });
        out.push(HudInstance {
            pos_size: [gx, y, glyph_w, glyph_h],
            uv_rect: uv,
            tint: color,
        });
    }
}

/// Populate all native-resolution 2D HUD overlays (overhead spell pips, micro HP bars,
/// status icons, local aim crosshair, floating pixel chants, and fog-of-war corner minimap).
#[allow(clippy::too_many_arguments)]
pub fn build_hud_overlay(
    out: &mut Vec<HudInstance>,
    snap: &WorldSnapshot,
    camera: &CameraState,
    local_player_id: Option<PlayerId>,
    focus_xz: Vec2,
    safe_insets: [f32; 4],
    swap_w: u32,
    swap_h: u32,
    virt_w: f32,
    virt_h: f32,
    t: f32,
) {
    // 1. Player overhead pips, micro HP/ward bars, status icons, aim reticle & co-op names
    for p in &snap.players {
        if (p.x - focus_xz.x).abs() > 19.0 || (p.y - focus_xz.y).abs() > 19.0 {
            continue;
        }
        let is_local = local_player_id == Some(p.id);
        if p.alive {
            if !p.queue.is_empty() {
                if let Some((hx, hy)) =
                    camera.project_world_to_hud(Vec3::new(p.x, 1.56, p.y), virt_w, virt_h)
                {
                    let n = p.queue.len().min(3);
                    let spacing = 9.0;
                    let start_x = hx - ((n as f32 - 1.0) * spacing) * 0.5 - 4.0;
                    for (i, &el) in p.queue.iter().take(3).enumerate() {
                        let pip_sp = match el {
                            Element::Fire => SpriteId::PipFire,
                            Element::Ice => SpriteId::PipIce,
                            Element::Shock => SpriteId::PipShock,
                            Element::Shield => SpriteId::PipShield,
                        };
                        let bob = (t * 6.0 + i as f32 * 1.1).sin() * 1.0;
                        out.push(make_hud(
                            (start_x + i as f32 * spacing).round(),
                            (hy - 8.0 + bob).round(),
                            8.0,
                            8.0,
                            pip_sp,
                            [1.0; 4],
                        ));
                    }
                }
            }

            let is_damaged = p.hp < p.max_hp - 0.5;
            let has_ward = p.ward_hp > 0.5;
            if (is_damaged || has_ward) && p.max_hp > 0.0 {
                if let Some((hx, hy)) =
                    camera.project_world_to_hud(Vec3::new(p.x, 1.32, p.y), virt_w, virt_h)
                {
                    let ratio = (p.hp / p.max_hp).clamp(0.0, 1.0);
                    let hp_col = if ratio > 0.60 {
                        [0.24, 0.90, 0.52, 1.0]
                    } else if ratio > 0.30 {
                        [0.98, 0.78, 0.24, 1.0]
                    } else {
                        [0.96, 0.26, 0.34, 1.0]
                    };
                    let bw = 20.0;
                    let bx = (hx - bw * 0.5).round();
                    let by = (hy - 3.0).round();
                    push_micro_hp_bar(out, bx, by, bw, 3.0, ratio, hp_col);

                    if has_ward {
                        let ward_w = (bw * (p.ward_hp / 50.0).clamp(0.15, 1.0)).ceil();
                        let pulse = 0.84 + 0.16 * (t * 8.0).sin();
                        out.push(make_hud(
                            bx,
                            by - 2.0,
                            ward_w,
                            1.5,
                            SpriteId::WhitePixel,
                            [0.78, 0.44, 1.0, 0.96 * pulse],
                        ));
                    }
                }
            }

            if p.status_burn > 0.05 || p.status_wet > 0.05 || p.status_frozen > 0.05 {
                if let Some((hx, hy)) =
                    camera.project_world_to_hud(Vec3::new(p.x + 0.52, 0.95, p.y), virt_w, virt_h)
                {
                    let mut st_x = hx.round();
                    let st_y = hy.round();
                    if p.status_burn > 0.05 {
                        out.push(make_hud(st_x, st_y, 7.0, 7.0, SpriteId::StatusBurn, [1.0; 4]));
                        st_x += 7.0;
                    }
                    if p.status_wet > 0.05 {
                        out.push(make_hud(st_x, st_y, 7.0, 7.0, SpriteId::StatusWet, [1.0; 4]));
                        st_x += 7.0;
                    }
                    if p.status_frozen > 0.05 {
                        out.push(make_hud(
                            st_x,
                            st_y,
                            7.0,
                            7.0,
                            SpriteId::StatusFrozen,
                            [1.0; 4],
                        ));
                    }
                }
            }

            if is_local {
                let aim = Vec2::new(p.aim_x, p.aim_y).normalize_or_zero();
                if aim.length_squared() > 0.1 {
                    let outline = [0.04, 0.03, 0.08, 0.94];
                    for (dist, alpha) in [(1.10_f32, 0.72_f32), (1.80_f32, 0.88_f32)] {
                        let dot_w = Vec3::new(p.x + aim.x * dist, 0.12, p.y + aim.y * dist);
                        if let Some((dx, dy)) = camera.project_world_to_hud(dot_w, virt_w, virt_h) {
                            if dx >= 6.0 && dx <= virt_w - 6.0 && dy >= 6.0 && dy <= virt_h - 6.0 {
                                let dpx = dx.round();
                                let dpy = dy.round();
                                out.push(make_hud(
                                    dpx - 1.0,
                                    dpy - 1.0,
                                    3.5,
                                    3.5,
                                    SpriteId::WhitePixel,
                                    [outline[0], outline[1], outline[2], alpha * 0.92],
                                ));
                                out.push(make_hud(
                                    dpx,
                                    dpy,
                                    1.5,
                                    1.5,
                                    SpriteId::WhitePixel,
                                    [1.0, 0.98, 0.86, alpha],
                                ));
                            }
                        }
                    }

                    let ret_world = Vec3::new(p.x + aim.x * 2.55, 0.12, p.y + aim.y * 2.55);
                    if let Some((rx, ry)) = camera.project_world_to_hud(ret_world, virt_w, virt_h) {
                        let rx = rx.clamp(8.0, (virt_w - 8.0).max(8.0)).round();
                        let ry = ry.clamp(8.0, (virt_h - 8.0).max(8.0)).round();
                        let ret_col = [1.0, 0.98, 0.82, 0.98];
                        // Crisp dark charcoal halo behind all 4 crosshair ticks for daylight legibility!
                        out.push(make_hud(rx - 5.0, ry - 1.0, 5.0, 3.0, SpriteId::WhitePixel, outline));
                        out.push(make_hud(rx + 1.0, ry - 1.0, 5.0, 3.0, SpriteId::WhitePixel, outline));
                        out.push(make_hud(rx - 1.0, ry - 5.0, 3.0, 5.0, SpriteId::WhitePixel, outline));
                        out.push(make_hud(rx - 1.0, ry + 1.0, 3.0, 5.0, SpriteId::WhitePixel, outline));
                        // Bright inner warm-white crosshair arms
                        out.push(make_hud(rx - 4.0, ry, 3.0, 1.0, SpriteId::WhitePixel, ret_col));
                        out.push(make_hud(rx + 2.0, ry, 3.0, 1.0, SpriteId::WhitePixel, ret_col));
                        out.push(make_hud(rx, ry - 4.0, 1.0, 3.0, SpriteId::WhitePixel, ret_col));
                        out.push(make_hud(rx, ry + 2.0, 1.0, 3.0, SpriteId::WhitePixel, ret_col));
                    }

                    // Crisp target lock-on corner brackets when aim points straight at a puzzle prop or enemy!
                    let mut lock_pos: Option<(f32, f32, f32, [f32; 4])> = None;
                    let mut best_d = 12.0_f32;
                    for pr in &snap.props {
                        if !pr.active
                            || !matches!(
                                pr.kind,
                                PropKind::StoneBoulder | PropKind::OilCask | PropKind::GlassPrism
                            )
                        {
                            continue;
                        }
                        let dx = pr.x - p.x;
                        let dy = pr.y - p.y;
                        let dist = (dx * dx + dy * dy).sqrt();
                        let max_r = if pr.kind == PropKind::GlassPrism { 10.0 } else { 6.0 };
                        if dist > 0.35 && dist < max_r && dist < best_d {
                            let cos_a = (dx * aim.x + dy * aim.y) / dist;
                            if cos_a > 0.985 {
                                best_d = dist;
                                lock_pos = Some((pr.x, 0.55, pr.y, [0.42, 0.96, 1.0, 0.96]));
                            }
                        }
                    }
                    for e in &snap.enemies {
                        if e.hp <= 0.0 || e.kind == EnemyKind::FriendlySkull {
                            continue;
                        }
                        let dx = e.x - p.x;
                        let dy = e.y - p.y;
                        let dist = (dx * dx + dy * dy).sqrt();
                        if dist > 0.35 && dist < best_d {
                            let cos_a = (dx * aim.x + dy * aim.y) / dist;
                            if cos_a > 0.985 {
                                best_d = dist;
                                lock_pos = Some((e.x, 0.65, e.y, [1.0, 0.86, 0.36, 0.96]));
                            }
                        }
                    }
                    if let Some((lx, ly, lz, lcol)) = lock_pos {
                        if let Some((bx, by)) = camera.project_world_to_hud(Vec3::new(lx, ly, lz), virt_w, virt_h) {
                            let bx = bx.round();
                            let by = by.round();
                            let r = 6.0_f32;
                            // 4 crisp dark-outlined lock-on corner brackets
                            for &(sx, sy) in &[(-1.0_f32, -1.0_f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                                let cx = bx + sx * r;
                                let cy = by + sy * r;
                                let hx = if sx < 0.0 { cx } else { cx - 3.0 };
                                let vy = if sy < 0.0 { cy } else { cy - 3.0 };
                                out.push(make_hud(hx - 1.0, cy - 1.0, 5.0, 3.0, SpriteId::WhitePixel, outline));
                                out.push(make_hud(cx - 1.0, vy - 1.0, 3.0, 5.0, SpriteId::WhitePixel, outline));
                                out.push(make_hud(hx, cy, 3.0, 1.0, SpriteId::WhitePixel, lcol));
                                out.push(make_hud(cx, vy, 1.0, 3.0, SpriteId::WhitePixel, lcol));
                            }
                        }
                    }
                }
            } else if !p.name.is_empty() {
                if let Some((hx, hy)) =
                    camera.project_world_to_hud(Vec3::new(p.x, 1.72, p.y), virt_w, virt_h)
                {
                    push_pixel_text_centered(
                        out,
                        &p.name,
                        hx.round(),
                        hy.round(),
                        0.75,
                        [0.86, 0.88, 0.96, 0.88],
                    );
                }
            }
        } else if let Some((hx, hy)) =
            camera.project_world_to_hud(Vec3::new(p.x, 1.0, p.y), virt_w, virt_h)
        {
            push_pixel_text_centered(
                out,
                "DOWN!",
                hx.round(),
                hy.round(),
                0.85,
                [1.0, 0.42, 0.48, 0.96],
            );
        }
    }

    // 2. Non-boss enemy micro HP bars
    for e in &snap.enemies {
        if (e.hp <= 0.0 && e.kind != EnemyKind::TrainingDummy)
            || e.kind == EnemyKind::ReliquaryLich
            || e.max_hp <= 0.0
            || e.hp >= e.max_hp
        {
            continue;
        }
        if (e.x - focus_xz.x).abs() > 19.0 || (e.y - focus_xz.y).abs() > 19.0 {
            continue;
        }
        let phase_seed = e.id as f32 * 1.73;
        let hover_y = match e.kind {
            EnemyKind::Necromancer => 0.06 + 0.045 * (t * 2.8 + phase_seed).sin(),
            EnemyKind::FrostWraith => 0.22 + 0.08 * (t * 3.5 + phase_seed).sin(),
            EnemyKind::FriendlySkull => 0.36 + 0.08 * (t * 5.0 + phase_seed).sin(),
            _ => 0.0,
        };
        let bar_y = match e.kind {
            EnemyKind::DreadKnight => 1.62,
            EnemyKind::Necromancer | EnemyKind::FrostWraith => 1.52,
            _ => 1.34,
        };
        if let Some((hx, hy)) =
            camera.project_world_to_hud(Vec3::new(e.x, bar_y + hover_y, e.y), virt_w, virt_h)
        {
            let ratio = (e.hp / e.max_hp).clamp(0.0, 1.0);
            let col = if e.kind == EnemyKind::FriendlySkull {
                [1.0, 0.72, 0.28, 1.0]
            } else {
                [0.94, 0.28, 0.34, 1.0]
            };
            push_micro_hp_bar(out, (hx - 8.0).round(), (hy - 4.0).round(), 16.0, 2.0, ratio, col);
        }
    }

    // 3. Projected floating cursed pseudo-English pixel chants (`SCROMZORPATE!`)
    for ft in &snap.floating_texts {
        let frac = if ft.max_ttl > 0.001 {
            (ft.ttl / ft.max_ttl).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let alpha = (frac * 2.4).min(1.0);
        let lift_y = 1.25 + (1.0 - frac) * 0.95;
        if let Some((hx, hy)) =
            camera.project_world_to_hud(Vec3::new(ft.x, lift_y, ft.y), virt_w, virt_h)
        {
            let col = [
                ft.color[0] as f32 / 255.0,
                ft.color[1] as f32 / 255.0,
                ft.color[2] as f32 / 255.0,
                alpha,
            ];
            let scale = ft.scale.clamp(0.75, 1.85);
            push_pixel_text_centered(out, &ft.text, hx.round(), hy.round(), scale, col);
        }
    }

    // 3b. Diegetic world prompts above nearby interactive Relic Altars & Relic Pickups
    if let Some(lp) = local_player_id.and_then(|pid| snap.players.iter().find(|p| p.id == pid && p.alive)) {
        for prop in &snap.props {
            let dist_sq = (prop.x - lp.x).powi(2) + (prop.y - lp.y).powi(2);
            if dist_sq > 3.4 * 3.4 {
                continue;
            }
            let (label, col) = match prop.kind {
                PropKind::CursedAltarProp => ("USE ALTAR: -20HP +RELIC", [1.0, 0.44, 0.54, 0.98]),
                PropKind::RelicPickup => ("USE: TAKE RELIC", [1.0, 0.88, 0.36, 0.98]),
                _ => continue,
            };
            if let Some((hx, hy)) =
                camera.project_world_to_hud(Vec3::new(prop.x, 1.72, prop.y), virt_w, virt_h)
            {
                let bob = (t * 4.0).sin() * 1.0;
                push_pixel_text_centered(out, label, hx.round(), (hy - 4.0 + bob).round(), 0.72, col);
            }
        }
    }

    // 4. Top-right Binding-of-Isaac Fog-of-War Corner Minimap
    push_corner_minimap(out, snap, safe_insets, swap_w, swap_h, virt_w, virt_h, t);
}

/// Crisp top-right dungeon corner minimap with real connecting passageways/corridors,
/// outward unexplored-exit doorway stubs, water/portal landmarks, directional player arrow,
/// and strict Fog-of-War (ONLY `discovered == true` rooms are drawn; respecting iOS safe-area insets!).
#[allow(clippy::too_many_arguments)]
pub fn push_corner_minimap(
    out: &mut Vec<HudInstance>,
    snap: &WorldSnapshot,
    safe_insets: [f32; 4],
    swap_w: u32,
    swap_h: u32,
    virt_w: f32,
    virt_h: f32,
    t: f32,
) {
    if snap.map.rooms.is_empty() {
        return;
    }

    let Some((view_min_x, view_min_y, span_x, span_y)) = minimap_discovered_bounds(&snap.map.rooms)
    else {
        return;
    };

    let (safe_top_hud, safe_right_hud) =
        safe_top_right_hud(safe_insets, swap_w, swap_h, virt_w, virt_h);
    let panel_w = if virt_w < 260.0 { 58.0 } else { 74.0 };
    let panel_h = if virt_w < 260.0 { 42.0 } else { 52.0 };
    let px = (virt_w - safe_right_hud - panel_w - 6.0).max(4.0).round();
    let py = (safe_top_hud + 6.0).round();

    // Soft outer drop-shadow + gilded-obsidian double-bevel frame
    out.push(make_hud(
        px - 2.0,
        py - 2.0,
        panel_w + 4.0,
        panel_h + 4.0,
        SpriteId::WhitePixel,
        [0.03, 0.03, 0.06, 0.72],
    ));
    out.push(make_hud(
        px - 1.0,
        py - 1.0,
        panel_w + 2.0,
        panel_h + 2.0,
        SpriteId::WhitePixel,
        [0.44, 0.38, 0.62, 0.94],
    ));
    out.push(make_hud(
        px,
        py,
        panel_w,
        panel_h,
        SpriteId::WhitePixel,
        [0.05, 0.05, 0.10, 0.88],
    ));
    // Subtle corner gold rivets
    let rivet = [0.95, 0.80, 0.44, 0.95];
    out.push(make_hud(px - 1.0, py - 1.0, 2.0, 2.0, SpriteId::WhitePixel, rivet));
    out.push(make_hud(px + panel_w - 1.0, py - 1.0, 2.0, 2.0, SpriteId::WhitePixel, rivet));
    out.push(make_hud(px - 1.0, py + panel_h - 1.0, 2.0, 2.0, SpriteId::WhitePixel, rivet));
    out.push(make_hud(px + panel_w - 1.0, py + panel_h - 1.0, 2.0, 2.0, SpriteId::WhitePixel, rivet));

    let pad = 5.0;
    let scale = ((panel_w - pad * 2.0) / span_x).min((panel_h - pad * 2.0) / span_y);
    let used_w = span_x * scale;
    let used_h = span_y * scale;
    let ox = px + (panel_w - used_w) * 0.5;
    let oy = py + (panel_h - used_h) * 0.5;

    let map_w = snap.map.width as i32;
    let map_h = snap.map.height as i32;
    let tile_at = |tx: i32, ty: i32| -> TileKind {
        if tx < 0 || ty < 0 || tx >= map_w || ty >= map_h {
            return TileKind::Void;
        }
        snap.map
            .tiles
            .get((ty as usize) * (map_w as usize) + (tx as usize))
            .copied()
            .unwrap_or(TileKind::Void)
    };
    let is_passage_tile = |tk: TileKind| -> bool {
        matches!(
            tk,
            TileKind::Floor
                | TileKind::DoorOpen
                | TileKind::PortcullisOpen
                | TileKind::PortcullisClosed
                | TileKind::Water
                | TileKind::PressurePlate
        )
    };
    let room_containing = |tx: i32, ty: i32| -> Option<&RoomInfo> {
        snap.map.rooms.iter().find(|r| {
            tx >= r.x as i32
                && tx < (r.x + r.w) as i32
                && ty >= r.y as i32
                && ty < (r.y + r.h) as i32
        })
    };

    // Pass 1: Real connecting passageways/corridors & unexplored doorway exit stubs!
    // Drawn BEFORE rooms so room borders sit cleanly on top of corridor joins.
    if map_w > 0 && map_h > 0 && snap.map.tiles.len() == (map_w as usize) * (map_h as usize) {
        let wall_outline = [0.08, 0.08, 0.14, 0.96];
        let corr_open = [0.68, 0.66, 0.80, 0.95];
        let corr_locked = [0.96, 0.52, 0.22, 0.98];
        let stub_open = [0.76, 0.90, 1.0, 0.88];
        let stub_locked = [0.96, 0.36, 0.28, 0.94];

        let mut push_clamped_bar = |x0: f32, y0: f32, x1: f32, y1: f32, col: [f32; 4]| {
            let lx = x0.min(x1).clamp(px + 1.0, px + panel_w - 2.0);
            let rx = x0.max(x1).clamp(px + 1.0, px + panel_w - 1.0);
            let ty = y0.min(y1).clamp(py + 1.0, py + panel_h - 2.0);
            let by = y0.max(y1).clamp(py + 1.0, py + panel_h - 1.0);
            let w = (rx - lx).max(1.5);
            let h = (by - ty).max(1.5);
            out.push(make_hud(lx - 0.5, ty - 0.5, w + 1.0, h + 1.0, SpriteId::WhitePixel, wall_outline));
            out.push(make_hud(lx, ty, w, h, SpriteId::WhitePixel, col));
        };

        for r in &snap.map.rooms {
            if !minimap_room_visible(r) {
                continue;
            }
            // Scan all 4 cardinal walls of `r` for passageways (N, S, W, E)
            let edges: [(i32, i32, i32, i32, i32, bool); 4] = [
                // (dx, dy, fixed_coord, start_along, end_along, is_horizontal_edge)
                (0, -1, r.y as i32 - 1, r.x as i32, (r.x + r.w) as i32, true),
                (0, 1, (r.y + r.h) as i32, r.x as i32, (r.x + r.w) as i32, true),
                (-1, 0, r.x as i32 - 1, r.y as i32, (r.y + r.h) as i32, false),
                (1, 0, (r.x + r.w) as i32, r.y as i32, (r.y + r.h) as i32, false),
            ];
            for &(dx, dy, fixed, start_c, end_c, horiz) in &edges {
                let mut c = start_c;
                while c < end_c {
                    let (sx, sy) = if horiz { (c, fixed) } else { (fixed, c) };
                    if !is_passage_tile(tile_at(sx, sy)) {
                        c += 1;
                        continue;
                    }
                    let span_start = c;
                    let mut locked = tile_at(sx, sy) == TileKind::PortcullisClosed;
                    while c < end_c {
                        let (tx, ty) = if horiz { (c, fixed) } else { (fixed, c) };
                        let tk = tile_at(tx, ty);
                        if !is_passage_tile(tk) {
                            break;
                        }
                        if tk == TileKind::PortcullisClosed {
                            locked = true;
                        }
                        c += 1;
                    }
                    let span_end = c;
                    let mid = (span_start + span_end) / 2;
                    // Trace outward along `(dx, dy)` up to 12 tiles to find the connected room
                    let mut target_room: Option<&RoomInfo> = None;
                    let mut steps = 1i32;
                    while steps <= 12 {
                        let tx = if horiz { mid } else { fixed + dx * (steps - 1) };
                        let ty = if horiz { fixed + dy * (steps - 1) } else { mid };
                        let tk = tile_at(tx, ty);
                        if tk == TileKind::PortcullisClosed {
                            locked = true;
                        }
                        if !is_passage_tile(tk) {
                            break;
                        }
                        let nx = tx + dx;
                        let ny = ty + dy;
                        if let Some(other) = room_containing(nx, ny) {
                            if other.id != r.id {
                                target_room = Some(other);
                                break;
                            }
                        }
                        steps += 1;
                    }

                    let edge_w_x = if horiz {
                        ox + ((span_start as f32 + span_end as f32) * 0.5 - view_min_x) * scale
                    } else if dx < 0 {
                        ox + (r.x as f32 - view_min_x) * scale
                    } else {
                        ox + ((r.x + r.w) as f32 - view_min_x) * scale
                    };
                    let edge_w_y = if !horiz {
                        oy + ((span_start as f32 + span_end as f32) * 0.5 - view_min_y) * scale
                    } else if dy < 0 {
                        oy + (r.y as f32 - view_min_y) * scale
                    } else {
                        oy + ((r.y + r.h) as f32 - view_min_y) * scale
                    };
                    let half_thick = (((span_end - span_start) as f32 * scale) * 0.36).clamp(1.2, 2.6);

                    if let Some(other) = target_room {
                        if minimap_room_visible(other) {
                            // Draw each discovered<->discovered corridor once
                            if r.id < other.id {
                                let end_x = if horiz {
                                    edge_w_x
                                } else if dx < 0 {
                                    ox + ((other.x + other.w) as f32 - view_min_x) * scale
                                } else {
                                    ox + (other.x as f32 - view_min_x) * scale
                                };
                                let end_y = if !horiz {
                                    edge_w_y
                                } else if dy < 0 {
                                    oy + ((other.y + other.h) as f32 - view_min_y) * scale
                                } else {
                                    oy + (other.y as f32 - view_min_y) * scale
                                };
                                let col = if locked { corr_locked } else { corr_open };
                                if horiz {
                                    push_clamped_bar(
                                        (edge_w_x - half_thick).round(),
                                        edge_w_y.round(),
                                        (edge_w_x + half_thick).round(),
                                        end_y.round(),
                                        col,
                                    );
                                } else {
                                    push_clamped_bar(
                                        edge_w_x.round(),
                                        (edge_w_y - half_thick).round(),
                                        end_x.round(),
                                        (edge_w_y + half_thick).round(),
                                        col,
                                    );
                                }
                            }
                        } else {
                            // Unexplored exit: short doorway stub on this discovered room's edge (no next-room leak!)
                            let stub_len = (2.6 * scale).clamp(2.5, 4.0);
                            let col = if locked { stub_locked } else { stub_open };
                            if horiz {
                                push_clamped_bar(
                                    (edge_w_x - half_thick * 0.85).round(),
                                    edge_w_y.round(),
                                    (edge_w_x + half_thick * 0.85).round(),
                                    (edge_w_y + dy as f32 * stub_len).round(),
                                    col,
                                );
                            } else {
                                push_clamped_bar(
                                    edge_w_x.round(),
                                    (edge_w_y - half_thick * 0.85).round(),
                                    (edge_w_x + dx as f32 * stub_len).round(),
                                    (edge_w_y + half_thick * 0.85).round(),
                                    col,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    let active_pulse = 0.78 + 0.22 * (t * 6.0).sin();

    // Pass 2: Discovered Rooms with crisp wall borders, top highlight bevel & in-room landmarks
    for r in &snap.map.rooms {
        if !minimap_room_visible(r) {
            continue;
        }
        let is_active = r.id == snap.map.active_room_id;

        let rx = (ox + (r.x as f32 - view_min_x) * scale).round();
        let ry = (oy + (r.y as f32 - view_min_y) * scale).round();
        let rw = (r.w as f32 * scale - 0.5).max(5.0).round();
        let rh = (r.h as f32 * scale - 0.5).max(5.0).round();

        let fill = match r.kind {
            RoomKind::Hub => [0.42, 0.44, 0.62, 0.94],
            RoomKind::Combat => {
                if r.cleared {
                    [0.30, 0.40, 0.56, 0.94]
                } else {
                    [0.62, 0.26, 0.36, 0.95]
                }
            }
            RoomKind::Puzzle => [0.22, 0.58, 0.68, 0.95],
            RoomKind::RelicSide => [0.84, 0.62, 0.22, 0.96],
            RoomKind::SecretRoom => [0.72, 0.40, 0.94, 0.96],
            RoomKind::BossSanctum => [0.76, 0.18, 0.30, 0.98],
        };

        // Crisp dark wall outline or glowing golden active-room frame
        let border_col = if is_active {
            [1.0, 0.92, 0.54, active_pulse]
        } else {
            [0.10, 0.10, 0.18, 0.98]
        };
        out.push(make_hud(
            rx - 1.0,
            ry - 1.0,
            rw + 2.0,
            rh + 2.0,
            SpriteId::WhitePixel,
            border_col,
        ));
        out.push(make_hud(rx, ry, rw, rh, SpriteId::WhitePixel, fill));
        // Subtle 1px sunlit top inner bevel so rooms read as clean crisp tiles
        if rh >= 4.0 {
            out.push(make_hud(
                rx,
                ry,
                rw,
                1.0,
                SpriteId::WhitePixel,
                [1.0, 1.0, 1.0, if is_active { 0.26 } else { 0.14 }],
            ));
        }

        // Subtle landmarks strictly inside this discovered room (water pools, portals/summon circles)
        if map_w > 0 && map_h > 0 && snap.map.tiles.len() == (map_w as usize) * (map_h as usize) {
            let mut portal_sum_x = 0.0_f32;
            let mut portal_sum_y = 0.0_f32;
            let mut portal_n = 0u32;
            let step = if scale < 0.75 { 2 } else { 1 };
            let mut ty = r.y as i32;
            while ty < (r.y + r.h) as i32 {
                let mut tx = r.x as i32;
                while tx < (r.x + r.w) as i32 {
                    match tile_at(tx, ty) {
                        TileKind::Water => {
                            let wx = (ox + (tx as f32 - view_min_x) * scale).round();
                            let wy = (oy + (ty as f32 - view_min_y) * scale).round();
                            let ws = (step as f32 * scale).max(1.0);
                            out.push(make_hud(
                                wx,
                                wy,
                                ws,
                                ws,
                                SpriteId::WhitePixel,
                                [0.24, 0.76, 0.96, 0.68],
                            ));
                        }
                        TileKind::SummonCircle | TileKind::RelicPedestal | TileKind::CursedAltar => {
                            portal_sum_x += tx as f32 + 0.5;
                            portal_sum_y += ty as f32 + 0.5;
                            portal_n += 1;
                        }
                        _ => {}
                    }
                    tx += step;
                }
                ty += step;
            }
            if portal_n > 0 {
                let bx = (ox + (portal_sum_x / portal_n as f32 - view_min_x) * scale).round();
                let by = (oy + (portal_sum_y / portal_n as f32 - view_min_y) * scale).round();
                out.push(make_hud(bx - 1.5, by - 1.5, 3.0, 3.0, SpriteId::WhitePixel, [0.96, 0.46, 1.0, 0.96]));
            }
        }

        if r.kind == RoomKind::BossSanctum && rw >= 6.0 && rh >= 6.0 {
            out.push(make_hud(
                (rx + rw * 0.5 - 3.0).round(),
                (ry + rh * 0.5 - 3.0).round(),
                6.0,
                6.0,
                SpriteId::IconCrown,
                [1.0; 4],
            ));
        }
    }

    // Tactical minimap pips for player-deployed MagmaMines & TeslaTurrets inside discovered rooms only
    for prop in &snap.props {
        let pip_col = match prop.kind {
            PropKind::MagmaMine => Some([1.0, 0.48, 0.16, 0.96]),
            PropKind::TeslaTurret => Some([0.42, 0.95, 1.0, 0.96]),
            PropKind::StoneBoulder
            | PropKind::OilCask
            | PropKind::GlassPrism
            | PropKind::BonePile
            | PropKind::ShieldMonolith
            | PropKind::ShieldDome
            | PropKind::MoltenBell
            | PropKind::IceWall
            | PropKind::Brazier
            | PropKind::Campfire
            | PropKind::LanternPost
            | PropKind::ConduitGrate
            | PropKind::RelicPickup
            | PropKind::CursedAltarProp => None,
        };
        let Some(col) = pip_col else {
            continue;
        };
        let in_discovered = snap.map.rooms.iter().any(|r| {
            minimap_room_visible(r)
                && prop.x >= r.x as f32
                && prop.x <= (r.x + r.w) as f32
                && prop.y >= r.y as f32
                && prop.y <= (r.y + r.h) as f32
        });
        if !in_discovered {
            continue;
        }
        let mx = (ox + (prop.x - view_min_x) * scale)
            .round()
            .clamp(px + 1.0, px + panel_w - 2.5);
        let my = (oy + (prop.y - view_min_y) * scale)
            .round()
            .clamp(py + 1.0, py + panel_h - 2.5);
        out.push(make_hud(mx, my, 1.5, 1.5, SpriteId::WhitePixel, col));
    }

    // Crisp high-contrast outlined player markers + golden aim-facing indicator!
    for p in &snap.players {
        if !p.alive {
            continue;
        }
        let (pri, _) = p.robe.palette();
        let mx = (ox + (p.x - view_min_x) * scale)
            .round()
            .clamp(px + 2.0, px + panel_w - 4.0);
        let my = (oy + (p.y - view_min_y) * scale)
            .round()
            .clamp(py + 2.0, py + panel_h - 4.0);
        // Dark border + bright robe-tinted dot with white glint
        out.push(make_hud(mx - 1.0, my - 1.0, 4.0, 4.0, SpriteId::WhitePixel, [0.04, 0.04, 0.08, 0.98]));
        out.push(make_hud(
            mx,
            my,
            2.0,
            2.0,
            SpriteId::WhitePixel,
            [
                (pri[0] as f32 / 255.0).max(0.55),
                (pri[1] as f32 / 255.0).max(0.55),
                (pri[2] as f32 / 255.0).max(0.55),
                1.0,
            ],
        ));
        let aim = Vec2::new(p.aim_x, p.aim_y).normalize_or_zero();
        if aim.length_squared() > 0.1 {
            let ax = (mx + 0.5 + aim.x * 2.4).round().clamp(px + 1.0, px + panel_w - 2.0);
            let ay = (my + 0.5 + aim.y * 2.4).round().clamp(py + 1.0, py + panel_h - 2.0);
            out.push(make_hud(ax, ay, 1.5, 1.5, SpriteId::WhitePixel, [1.0, 0.96, 0.62, 0.98]));
        }
    }

    // Room label below minimap with crisp dark drop-shadow so it reads cleanly over sunlit biomes!
    if let Some(active) = snap
        .map
        .rooms
        .iter()
        .find(|r| r.id == snap.map.active_room_id && minimap_room_visible(r))
    {
        if !active.label.is_empty() {
            let char_count = active.label.chars().count().max(1);
            let max_label_w = panel_w + 10.0;
            let raw_scale = (max_label_w / (char_count as f32 * 6.0)).clamp(0.46, 0.70);
            let glyph_w = (5.0 * raw_scale).max(2.5);
            let advance = (6.0 * raw_scale).max(3.2);
            let text_w = char_count as f32 * advance - (advance - glyph_w);
            let max_cx = (virt_w - safe_right_hud - 4.0 - text_w * 0.5).max(text_w * 0.5 + 4.0);
            let label_cx = (px + panel_w * 0.5).min(max_cx).round();
            let label_y = py + panel_h + 3.5;
            push_pixel_text_centered(
                out,
                &active.label,
                label_cx + 1.0,
                label_y + 1.0,
                raw_scale,
                [0.04, 0.03, 0.08, 0.92],
            );
            push_pixel_text_centered(
                out,
                &active.label,
                label_cx,
                label_y,
                raw_scale,
                [0.96, 0.94, 1.0, 0.98],
            );
        }
    }
}
