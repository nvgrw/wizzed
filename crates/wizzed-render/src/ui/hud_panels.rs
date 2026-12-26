//! Always-on HUD panels: top-left status card, Active Relics popover, collapsible toolbar
//! (with live 3D wizard portrait button), top-center Boss/Summon banners, desktop bottom bar,
//! and connection/relic toasts.

use super::{
    element_color, local_heal_state, KeymapPreset, UiCommand, UiState, UiViewModel, COL_ACCENT,
    COL_BG_BTN, COL_BG_CARD, COL_BG_PANEL, COL_BORDER, COL_BORDER_HI, COL_FIRE, COL_HEAL,
    COL_HP_HIGH, COL_HP_LOW, COL_HP_MID, COL_ICE, COL_MUTED, COL_SHIELD, COL_SHOCK, COL_TEXT,
};
use egui::{
    Align2, Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Sense, Stroke, Vec2,
};
use wizzed_proto::{Element, GamePhase, InputAction, RelicKind};

pub fn draw_hud_panels(
    state: &mut UiState,
    ctx: &egui::Context,
    vm: &UiViewModel<'_>,
    preview_tex: Option<egui::TextureId>,
    modal_open: bool,
    cmds: &mut Vec<UiCommand>,
) {
    let [sat, _sar, sab, sal] = vm.safe_insets_pts;
    let compact = vm.screen_w_pts < 760.0 || vm.prefs.is_coarse_pointer;

    // 1. Top-Left HUD Stack (compact 218pt status card + relics popover + collapsible toolbar)
    let top_left_resp = egui::Area::new(egui::Id::new("wizzed_hud_top_left"))
        .fixed_pos(Pos2::new(sal + 8.0, sat + 8.0))
        .order(egui::Order::Middle)
        .show(ctx, |ui| {
            let panel_w = 218.0_f32;
            Frame::NONE
                .fill(COL_BG_PANEL)
                .stroke(Stroke::new(2.0_f32, COL_BORDER))
                .inner_margin(Margin::symmetric(9, 7))
                .show(ui, |ui| {
                    ui.set_width(panel_w);
                    ui.set_max_width(panel_w);

                    // Title + Room badge + Backend/FPS badge
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("WIZZED").strong().size(13.0).color(COL_ACCENT));
                        Frame::NONE
                            .fill(Color32::from_rgb(30, 23, 56))
                            .stroke(Stroke::new(1.0_f32, COL_BORDER))
                            .inner_margin(Margin::symmetric(5, 1))
                            .show(ui, |ui| {
                                ui.label(RichText::new(vm.room_label).size(10.5).color(COL_TEXT));
                            });
                        ui.label(
                            RichText::new(vm.backend_fps_label)
                                .size(10.0)
                                .color(COL_ICE),
                        );
                    });

                    // Local HP + Ward bar
                    let (hp_ratio, ward_ratio, hp_text, status_chips, relics) =
                        extract_local_status(vm);
                    let bar_w = panel_w;
                    let bar_h = 16.0;
                    let (bar_rect, _) =
                        ui.allocate_exact_size(Vec2::new(bar_w, bar_h), Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(bar_rect, 1.0, Color32::from_rgb(20, 14, 34));
                    p.rect_stroke(bar_rect, 1.0, Stroke::new(1.5_f32, COL_BORDER), egui::StrokeKind::Inside);

                    let inner = bar_rect.shrink(1.5);
                    let trail_w = inner.width() * state.hp_trail_ratio.clamp(0.0, 1.0);
                    if trail_w > 0.5 {
                        p.rect_filled(
                            Rect::from_min_size(inner.min, Vec2::new(trail_w, inner.height())),
                            0.0,
                            Color32::from_rgb(235, 110, 125),
                        );
                    }
                    let hp_col = if hp_ratio > 0.6 {
                        COL_HP_HIGH
                    } else if hp_ratio > 0.3 {
                        COL_HP_MID
                    } else {
                        COL_HP_LOW
                    };
                    let fill_w = inner.width() * hp_ratio;
                    if fill_w > 0.5 {
                        p.rect_filled(
                            Rect::from_min_size(inner.min, Vec2::new(fill_w, inner.height())),
                            0.0,
                            hp_col,
                        );
                    }
                    if ward_ratio > 0.01 {
                        let ww = inner.width() * ward_ratio.clamp(0.12, 1.0);
                        p.rect_filled(
                            Rect::from_min_size(
                                Pos2::new(inner.min.x, inner.min.y),
                                Vec2::new(ww, 3.5),
                            ),
                            0.0,
                            COL_SHIELD,
                        );
                    }
                    p.text(
                        bar_rect.center(),
                        Align2::CENTER_CENTER,
                        hp_text,
                        egui::FontId::monospace(10.5),
                        Color32::WHITE,
                    );

                    // Party HP rows
                    if let Some(snap) = vm.snapshot {
                        for pl in &snap.players {
                            let is_you = Some(pl.id) == vm.local_player_id;
                            let name_txt = if is_you {
                                format!("{} (you)", pl.name)
                            } else {
                                pl.name.clone()
                            };
                            let hp_tag = if pl.alive {
                                format!("{}HP", pl.hp.ceil() as i32)
                            } else {
                                "DOWN".to_string()
                            };
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(name_txt).size(10.5).color(COL_MUTED));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(hp_tag)
                                            .size(10.5)
                                            .color(if pl.alive { COL_TEXT } else { COL_HP_LOW }),
                                    );
                                });
                            });
                        }
                    }

                    // Status chips
                    if !status_chips.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            for chip in &status_chips {
                                Frame::NONE
                                    .fill(Color32::from_rgb(38, 28, 70))
                                    .stroke(Stroke::new(1.0_f32, COL_BORDER_HI))
                                    .inner_margin(Margin::symmetric(5, 1))
                                    .show(ui, |ui| {
                                        ui.label(RichText::new(chip).size(9.5).color(COL_ACCENT));
                                    });
                            }
                        });
                    }

                    // Clickable active Relic pills
                    if !relics.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            for rk in &relics {
                                let btn = egui::Button::new(
                                    RichText::new(format!("* {}", relic_short_name(*rk)))
                                        .size(10.0)
                                        .color(COL_ACCENT),
                                )
                                .fill(Color32::from_rgb(35, 24, 62))
                                .stroke(Stroke::new(1.0_f32, COL_ACCENT));
                                if ui.add(btn).on_hover_text(rk.description()).clicked() {
                                    state.show_relic_popover = !state.show_relic_popover;
                                }
                            }
                        });
                    }
                });

            // Active Relics inspector popover
            if state.show_relic_popover {
                let (_, _, _, _, relics) = extract_local_status(vm);
                if relics.is_empty() {
                    state.show_relic_popover = false;
                } else {
                    ui.add_space(4.0);
                    Frame::NONE
                        .fill(COL_BG_PANEL)
                        .stroke(Stroke::new(2.0_f32, COL_ACCENT))
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_max_width(260.0);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("ACTIVE RELICS").strong().size(11.0).color(COL_ACCENT));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("X").clicked() {
                                        state.show_relic_popover = false;
                                    }
                                });
                            });
                            ui.separator();
                            for rk in &relics {
                                ui.label(RichText::new(rk.name()).strong().size(11.0).color(COL_TEXT));
                                ui.label(RichText::new(rk.description()).size(10.0).color(COL_MUTED));
                                ui.add_space(2.0);
                            }
                        });
                }
            }

            ui.add_space(5.0);

            // Toolbar (collapsible on mobile/compact screens, expanded on wide desktop)
            let show_items = !compact || state.toolbar_open;
            let toolbar_max_w = if compact {
                (vm.screen_w_pts - sal - 260.0).clamp(218.0, 340.0)
            } else {
                (vm.screen_w_pts - sal - 160.0).max(260.0)
            };
            ui.set_max_width(toolbar_max_w);
            ui.horizontal_wrapped(|ui| {
                let can_pause = vm
                    .snapshot
                    .map(|s| matches!(s.phase, GamePhase::ActiveRun { .. } | GamePhase::RelicDraft { .. }))
                    .unwrap_or(false);
                let is_paused = vm.snapshot.map(|s| s.paused).unwrap_or(false);

                if compact {
                    let lbl = if state.toolbar_open { "X MENU" } else { "= MENU" };
                    if ui.button(RichText::new(lbl).strong().size(11.0)).clicked() {
                        state.toolbar_open = !state.toolbar_open;
                    }
                }
                if can_pause {
                    let pause_lbl = if is_paused { "> RESUME" } else { "|| PAUSE" };
                    if toggle_btn(ui, pause_lbl, is_paused)
                        .on_hover_text("Pause run & prevent idle reset to Hub (P)")
                        .clicked()
                    {
                        state.toolbar_open = false;
                        cmds.push(UiCommand::SendClientMsg(
                            wizzed_proto::ClientMsg::SetPaused(!is_paused),
                        ));
                    }
                }
                if show_items {
                    if ui.button(RichText::new("? SPELLS").size(10.5)).clicked() {
                        state.toolbar_open = false;
                        state.show_guide = !state.show_guide;
                        if state.show_guide {
                            state.show_loadout = false;
                        }
                    }

                    // WIZARD button with LIVE 3D wizard portrait right on the button!
                    let wiz_resp = wizard_toolbar_button(ui, preview_tex, state.show_loadout);
                    if wiz_resp.clicked() {
                        state.toolbar_open = false;
                        state.show_loadout = !state.show_loadout;
                        if state.show_loadout {
                            state.show_guide = false;
                            cmds.push(UiCommand::RefreshLeaderboard);
                        }
                    }

                    let bgm_lbl = if vm.prefs.bgm_enabled { "BGM ON" } else { "BGM OFF" };
                    if toggle_btn(ui, bgm_lbl, vm.prefs.bgm_enabled).clicked() {
                        cmds.push(UiCommand::SetBgm(!vm.prefs.bgm_enabled));
                    }

                    let sfx_lbl = if vm.prefs.sfx_enabled { "SFX ON" } else { "SFX OFF" };
                    if toggle_btn(ui, sfx_lbl, vm.prefs.sfx_enabled).clicked() {
                        cmds.push(UiCommand::SetSfx(!vm.prefs.sfx_enabled));
                    }

                    if toggle_btn(ui, "TOUCH", vm.prefs.touch_enabled).clicked() {
                        cmds.push(UiCommand::SetTouchOverlay(!vm.prefs.touch_enabled));
                    }

                    let dpr_lbl = if vm.prefs.hi_dpr { "HD DPR" } else { "1X DPR" };
                    if toggle_btn(ui, dpr_lbl, vm.prefs.hi_dpr).clicked() {
                        cmds.push(UiCommand::ToggleDpr);
                    }

                    let fps_lbl = if vm.prefs.fps_cap60 { "60 FPS" } else { "MAX FPS" };
                    if toggle_btn(ui, fps_lbl, !vm.prefs.fps_cap60).clicked() {
                        cmds.push(UiCommand::ToggleFpsCap);
                    }

                    let dof_lbl = if vm.prefs.dof_enabled { "DOF ON" } else { "DOF OFF" };
                    if toggle_btn(ui, dof_lbl, vm.prefs.dof_enabled).clicked() {
                        cmds.push(UiCommand::SetDof(!vm.prefs.dof_enabled));
                    }

                    let full_lbl = if vm.prefs.is_fullscreen { "FULL ON" } else { "FULL" };
                    if toggle_btn(ui, full_lbl, vm.prefs.is_fullscreen).clicked() {
                        state.toolbar_open = false;
                        cmds.push(UiCommand::RequestFullscreen);
                    }
                }
            });
        });
    state.hud_rects.push(top_left_resp.response.rect);

    // 2. Top-Center Boss Bar or Hub Summon Prompt
    if let Some(snap) = vm.snapshot {
        if let Some(boss) = snap
            .enemies
            .iter()
            .find(|e| e.kind == wizzed_proto::EnemyKind::ReliquaryLich && e.hp > 0.0)
        {
            egui::Area::new(egui::Id::new("wizzed_boss_banner"))
                .anchor(Align2::CENTER_TOP, Vec2::new(0.0, sat + 10.0))
                .order(egui::Order::Middle)
                .show(ctx, |ui| {
                    Frame::NONE
                        .fill(COL_BG_PANEL)
                        .stroke(Stroke::new(2.0_f32, COL_HP_LOW))
                        .inner_margin(Margin::symmetric(12, 6))
                        .show(ui, |ui| {
                            let bw = (vm.screen_w_pts * 0.34).clamp(210.0, 340.0);
                            ui.set_width(bw);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("THE LICH").strong().size(12.0).color(COL_TEXT));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    let tag = if boss.ward_active {
                                        format!("PHASE {} • WARDED", boss.boss_phase)
                                    } else {
                                        format!("PHASE {} • EXPOSED!", boss.boss_phase)
                                    };
                                    ui.label(
                                        RichText::new(tag)
                                            .size(10.5)
                                            .color(if boss.ward_active { COL_SHIELD } else { COL_ACCENT }),
                                    );
                                });
                            });
                            let (rect, _) = ui.allocate_exact_size(Vec2::new(bw, 10.0), Sense::hover());
                            let p = ui.painter();
                            p.rect_filled(rect, 1.0, Color32::from_rgb(28, 12, 22));
                            let frac = (boss.hp / boss.max_hp.max(1.0)).clamp(0.0, 1.0);
                            p.rect_filled(
                                Rect::from_min_size(rect.min, Vec2::new(rect.width() * frac, rect.height())),
                                1.0,
                                COL_HP_LOW,
                            );
                        });
                });
        } else if matches!(snap.phase, GamePhase::Hub) && !modal_open {
            // Keep Hub summon prompt neatly centered in the open gap between top-left HUD & top-right minimap
            let avail_center = (vm.screen_w_pts - sal - _sar - 380.0).clamp(180.0, 340.0);
            let banner_offset_x = if compact { 28.0 } else { 0.0 };
            egui::Area::new(egui::Id::new("wizzed_summon_banner"))
                .anchor(Align2::CENTER_TOP, Vec2::new(banner_offset_x, sat + 8.0))
                .order(egui::Order::Middle)
                .show(ctx, |ui| {
                    Frame::NONE
                        .fill(COL_BG_PANEL)
                        .stroke(Stroke::new(2.0_f32, COL_BORDER_HI))
                        .inner_margin(Margin::symmetric(10, 5))
                        .show(ui, |ui| {
                            ui.set_max_width(avail_center);
                            let txt = if snap.players_on_summon > 0 {
                                format!(
                                    "SUMMONING RUN... ({}/{})",
                                    snap.players_on_summon,
                                    snap.players.len().max(1)
                                )
                            } else {
                                "STEP ON SUMMON CIRCLE TO START".to_string()
                            };
                            ui.label(RichText::new(txt).strong().size(10.5).color(COL_ACCENT));
                            let bw = avail_center.min(220.0);
                            let (rect, _) = ui.allocate_exact_size(Vec2::new(bw, 5.0), Sense::hover());
                            let p = ui.painter();
                            p.rect_filled(rect, 1.0, Color32::from_rgb(22, 16, 40));
                            let frac = snap.summon_progress.clamp(0.0, 1.0);
                            if frac > 0.005 {
                                p.rect_filled(
                                    Rect::from_min_size(rect.min, Vec2::new(rect.width() * frac, rect.height())),
                                    1.0,
                                    COL_ACCENT,
                                );
                            }
                        });
                });
        }
    }

    // 3. Bottom-Center Desktop Element & Keycap Bar (hidden when touch overlay is active)
    if !vm.prefs.touch_enabled && !modal_open {
        let (k_fire, k_ice, k_shock, k_shield, k_clr, k_use) = vm.prefs.keymap.keycaps();
        let (heal_cd, low_hp) = local_heal_state(vm);
        egui::Area::new(egui::Id::new("wizzed_desktop_bar"))
            .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -(sab + 10.0)))
            .order(egui::Order::Middle)
            .show(ctx, |ui| {
                Frame::NONE
                    .fill(COL_BG_PANEL)
                    .stroke(Stroke::new(2.0_f32, COL_BORDER))
                    .inner_margin(Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            for (el, name, key) in [
                                (Element::Fire, "FIRE", k_fire),
                                (Element::Ice, "ICE", k_ice),
                                (Element::Shock, "SHOCK", k_shock),
                                (Element::Shield, "SHIELD", k_shield),
                            ] {
                                if elem_slot_btn(ui, element_color(el), name, key).clicked() {
                                    cmds.push(UiCommand::PushAction(InputAction::Push(el)));
                                }
                            }
                            ui.separator();
                            ui.label(RichText::new("LMB Cast").size(10.0).color(COL_MUTED));
                            ui.label(RichText::new("SHIFT Self").size(10.0).color(COL_MUTED));
                            ui.label(RichText::new("RMB/SPC Area").size(10.0).color(COL_MUTED));

                            // Emerald 1-tap HEAL button
                            let on_cd = heal_cd > 0.05;
                            let h_lbl = if on_cd {
                                format!("+ {:.1}s [H]", heal_cd)
                            } else {
                                "+ HEAL [H]".to_string()
                            };
                            let pulse = if low_hp {
                                0.5 + 0.5 * (state.time_accum * 8.0).sin()
                            } else {
                                0.0
                            };
                            let h_stroke = if on_cd {
                                Stroke::new(1.0_f32, COL_BORDER)
                            } else {
                                Stroke::new(1.5 + pulse * 1.2, COL_HEAL)
                            };
                            let h_btn = egui::Button::new(
                                RichText::new(h_lbl)
                                    .strong()
                                    .size(10.5)
                                    .color(if on_cd { COL_MUTED } else { COL_HEAL }),
                            )
                            .fill(if on_cd {
                                COL_BG_CARD
                            } else {
                                Color32::from_rgb(18, 52, 38)
                            })
                            .stroke(h_stroke);
                            if ui.add(h_btn).clicked() {
                                cmds.push(UiCommand::TriggerHeal);
                            }

                            ui.label(RichText::new(format!("{} Use", k_use)).size(10.0).color(COL_MUTED));
                            ui.label(RichText::new(format!("{} Clr", k_clr)).size(10.0).color(COL_MUTED));

                            if ui
                                .button(RichText::new(vm.prefs.keymap.label()).size(10.0).color(COL_ACCENT))
                                .clicked()
                            {
                                let next = match vm.prefs.keymap {
                                    KeymapPreset::Qwerty => KeymapPreset::Colemak,
                                    KeymapPreset::Colemak => KeymapPreset::Qwerty,
                                };
                                cmds.push(UiCommand::SetKeymap(next));
                            }
                        });
                    });
            });
    }
}

pub fn draw_room_banner(
    state: &UiState,
    ctx: &egui::Context,
    vm: &UiViewModel<'_>,
) {
    let Some(banner) = &state.room_banner else {
        return;
    };
    let elapsed = (banner.total_secs - banner.remaining_secs).max(0.0);
    let fade_in = (elapsed / 0.18).clamp(0.0, 1.0);
    let fade_out = (banner.remaining_secs / 0.55).clamp(0.0, 1.0);
    let alpha = (fade_in * fade_out).clamp(0.0, 1.0);
    if alpha <= 0.01 {
        return;
    }

    let [sat, _sar, _sab, _sal] = vm.safe_insets_pts;
    let base_y = if vm.screen_w_pts >= 680.0 {
        sat + 12.0
    } else {
        sat + 78.0
    };
    let slide_y = (1.0 - fade_in) * -10.0;
    let max_w = (vm.screen_w_pts - 40.0).clamp(200.0, 340.0);

    let accent = if banner.is_complete { COL_ACCENT } else { COL_HEAL };
    let border_col = Color32::from_rgba_unmultiplied(
        accent.r(),
        accent.g(),
        accent.b(),
        (alpha * 255.0).round() as u8,
    );
    let bg_col = Color32::from_rgba_unmultiplied(16, 12, 30, (alpha * 238.0).round() as u8);
    let title_col = Color32::from_rgba_unmultiplied(
        accent.r(),
        accent.g(),
        accent.b(),
        (alpha * 255.0).round() as u8,
    );
    let sub_col = Color32::from_rgba_unmultiplied(
        COL_TEXT.r(),
        COL_TEXT.g(),
        COL_TEXT.b(),
        (alpha * 235.0).round() as u8,
    );

    egui::Area::new(egui::Id::new("wizzed_room_banner"))
        .anchor(Align2::CENTER_TOP, Vec2::new(0.0, base_y + slide_y))
        .order(egui::Order::Tooltip)
        .interactable(false)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(bg_col)
                .stroke(Stroke::new(2.0_f32, border_col))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(18, 8))
                .show(ui, |ui| {
                    ui.set_max_width(max_w);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new(&banner.title)
                                .strong()
                                .size(16.0)
                                .color(title_col),
                        );
                        if !banner.subtitle.is_empty() {
                            ui.label(
                                RichText::new(&banner.subtitle)
                                    .size(11.0)
                                    .color(sub_col),
                            );
                        }
                    });
                });
        });
}

pub fn draw_toast(
    state: &mut UiState,
    ctx: &egui::Context,
    vm: &UiViewModel<'_>,
    cmds: &mut Vec<UiCommand>,
) {
    let [_, _, sab, _] = vm.safe_insets_pts;
    let toast_info: Option<(&str, bool, bool)> = if let Some((msg, clickable)) = vm.connection_toast {
        Some((msg, false, clickable))
    } else if let Some(t) = &state.transient_toast {
        Some((t.text.as_str(), t.is_relic, t.clickable))
    } else {
        None
    };

    if let Some((text, is_relic, clickable)) = toast_info {
        let y_off = if vm.prefs.touch_enabled {
            -(sab + 24.0)
        } else {
            -(sab + 52.0)
        };
        let toast_resp = egui::Area::new(egui::Id::new("wizzed_toast"))
            .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, y_off))
            .order(egui::Order::Tooltip)
            .show(ctx, |ui| {
                let border = if is_relic { COL_ACCENT } else { COL_BORDER_HI };
                let resp = Frame::NONE
                    .fill(COL_BG_PANEL)
                    .stroke(Stroke::new(2.0_f32, border))
                    .inner_margin(Margin::symmetric(12, 6))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(text)
                                .strong()
                                .size(11.5)
                                .color(if is_relic { COL_ACCENT } else { COL_TEXT }),
                        );
                    })
                    .response;
                if clickable && resp.interact(Sense::click()).clicked() {
                    cmds.push(UiCommand::ClickToast);
                }
            });
        if clickable {
            state.hud_rects.push(toast_resp.response.rect);
        }
    }
}

fn wizard_toolbar_button(
    ui: &mut egui::Ui,
    preview_tex: Option<egui::TextureId>,
    active: bool,
) -> egui::Response {
    let desired = Vec2::new(82.0, 24.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let bg = if active {
        Color32::from_rgb(56, 42, 102)
    } else if resp.hovered() {
        Color32::from_rgb(42, 33, 78)
    } else {
        COL_BG_BTN
    };
    let stroke = if active || resp.hovered() {
        Stroke::new(1.5_f32, COL_ACCENT)
    } else {
        Stroke::new(1.5_f32, COL_BORDER)
    };
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(2), bg);
    p.rect_stroke(rect, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);

    if let Some(tid) = preview_tex {
        let img_rect = Rect::from_min_size(Pos2::new(rect.min.x + 3.0, rect.min.y + 1.0), Vec2::splat(22.0));
        p.image(
            tid,
            img_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
    }
    p.text(
        Pos2::new(rect.min.x + 28.0, rect.center().y),
        Align2::LEFT_CENTER,
        "WIZARD",
        egui::FontId::monospace(10.5),
        if active || resp.hovered() { COL_ACCENT } else { COL_TEXT },
    );
    resp.on_hover_text("Wizard Loadout & Leaderboard")
}

fn toggle_btn(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let btn = egui::Button::new(
        RichText::new(label)
            .size(10.5)
            .color(if active { COL_ACCENT } else { COL_TEXT }),
    )
    .fill(if active {
        Color32::from_rgb(44, 34, 82)
    } else {
        COL_BG_BTN
    })
    .stroke(Stroke::new(1.5_f32, if active { COL_ACCENT } else { COL_BORDER }));
    ui.add(btn)
}

fn elem_slot_btn(ui: &mut egui::Ui, dot_col: Color32, name: &str, key: &str) -> egui::Response {
    let desired = Vec2::new(82.0, 22.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let bg = if resp.hovered() {
        Color32::from_rgb(38, 30, 72)
    } else {
        COL_BG_CARD
    };
    let p = ui.painter();
    p.rect_filled(rect, 2.0, bg);
    p.rect_stroke(
        rect,
        2.0,
        Stroke::new(1.0_f32, if resp.hovered() { COL_BORDER_HI } else { COL_BORDER }),
        egui::StrokeKind::Inside,
    );
    let dot = Rect::from_min_size(Pos2::new(rect.min.x + 5.0, rect.center().y - 4.5), Vec2::splat(9.0));
    p.rect_filled(dot, 1.0, dot_col);
    p.text(
        Pos2::new(dot.max.x + 4.0, rect.center().y),
        Align2::LEFT_CENTER,
        name,
        egui::FontId::monospace(10.0),
        COL_TEXT,
    );
    p.text(
        Pos2::new(rect.max.x - 4.0, rect.center().y),
        Align2::RIGHT_CENTER,
        key,
        egui::FontId::monospace(9.5),
        COL_ACCENT,
    );
    resp
}

fn extract_local_status(vm: &UiViewModel<'_>) -> (f32, f32, String, Vec<String>, Vec<RelicKind>) {
    let Some(snap) = vm.snapshot else {
        return (1.0, 0.0, "-- / --".to_string(), Vec::new(), Vec::new());
    };
    let Some(local) = vm
        .local_player_id
        .and_then(|id| snap.players.iter().find(|p| p.id == id))
    else {
        return (1.0, 0.0, "-- / --".to_string(), Vec::new(), Vec::new());
    };
    let max_hp = local.max_hp.max(1.0);
    let ratio = (local.hp / max_hp).clamp(0.0, 1.0);
    let ward_ratio = if local.ward_hp > 0.5 {
        (local.ward_hp / max_hp).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let hp_text = if local.alive {
        format!("{} / {}", local.hp.ceil() as i32, max_hp.ceil() as i32)
    } else {
        "DOWN • REVIVE".to_string()
    };

    let mut chips = Vec::new();
    if let (Some(we), true) = (local.ward_element, local.ward_hp > 0.0) {
        chips.push(format!("WARD: {}", we.label()));
    }
    if local.self_frozen > 0.0 {
        chips.push("BOWLING ICE!".to_string());
    }
    if local.status_wet > 0.0 {
        chips.push("WET".to_string());
    }
    if local.status_burn > 0.0 {
        chips.push("BURNING".to_string());
    }
    if local.second_wind_ready && snap.players.len() == 1 {
        chips.push("REVIVE READY".to_string());
    }

    (ratio, ward_ratio, hp_text, chips, local.relics.clone())
}

pub fn relic_short_name(rk: RelicKind) -> &'static str {
    match rk {
        RelicKind::SteamDetonator => "Steam Blast",
        RelicKind::BoneSpark => "Skull Minion",
        RelicKind::PrismSplit => "3-Way Prism",
        RelicKind::FrostSkates => "Ice +50%",
        RelicKind::MoltenResonance => "Bell Pull",
        RelicKind::StaticChain => "+2 Chain Zap",
        RelicKind::HeavyShove => "Mega Shove",
        RelicKind::CursedOvercharge => "+45% 3-Elem",
    }
}

#[allow(dead_code)]
fn _keep_palette_refs() {
    let _ = (COL_FIRE, COL_SHOCK);
}
