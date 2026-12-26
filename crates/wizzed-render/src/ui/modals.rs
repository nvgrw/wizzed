//! Pure-Rust modal windows:
//! 1. Wizard Loadout (with interactive drag-to-spin live 3D Wizard Preview) & Leaderboard
//! 2. Relic Draft (3 cards + countdown timer)
//! 3. Spell & Alchemy Guide (scrollable 2-column reference)
//! 4. Victory / Game Over summary

use super::{
    robe_color32, UiCommand, UiState, UiViewModel, COL_ACCENT, COL_BG_BTN, COL_BG_CARD,
    COL_BG_PANEL, COL_BORDER, COL_BORDER_HI, COL_MUTED, COL_TEXT,
};
use egui::{
    Align2, Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Sense, Stroke, Vec2,
};
use wizzed_proto::{ClientMsg, GamePhase, RobeColor, WizardHat};

/// Renders any active modal and returns `true` if a text input currently has focus (for mobile IME).
pub fn draw_modals(
    state: &mut UiState,
    ctx: &egui::Context,
    vm: &UiViewModel<'_>,
    preview_tex: Option<egui::TextureId>,
    cmds: &mut Vec<UiCommand>,
) -> bool {
    let mut ime_focused = false;

    let any_modal = state.is_modal_open(vm.snapshot, vm.local_player_id);
    if any_modal {
        // Soft dimmed backdrop behind modals
        egui::Area::new(egui::Id::new("wizzed_modal_scrim"))
            .fixed_pos(Pos2::ZERO)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                let rect = Rect::from_min_size(
                    Pos2::ZERO,
                    Vec2::new(vm.screen_w_pts, vm.screen_h_pts),
                );
                ui.painter()
                    .rect_filled(rect, 0.0, Color32::from_rgba_unmultiplied(6, 4, 14, 155));
                ui.allocate_rect(rect, Sense::click());
            });
    }

    if state.show_loadout {
        ime_focused |= draw_loadout_modal(state, ctx, vm, preview_tex, cmds);
    }
    if state.show_guide {
        draw_spell_guide_modal(state, ctx, vm);
    }

    if let Some(snap) = vm.snapshot {
        if snap.paused && !state.show_loadout && !state.show_guide {
            draw_pause_modal(ctx, vm, snap, cmds);
        } else {
            match &snap.phase {
                GamePhase::RelicDraft {
                    floor,
                    choices,
                    time_left,
                    picked_by,
                } => {
                    let already_local = state.picked_draft_key == Some((*floor, *choices));
                    let already_srv = vm
                        .local_player_id
                        .map(|id| picked_by.contains(&id))
                        .unwrap_or(false);
                    if !already_local && !already_srv {
                        draw_relic_draft_modal(state, ctx, vm, *floor, *choices, *time_left, cmds);
                    }
                }
                GamePhase::Victory {
                    floor,
                    clear_secs,
                    seed,
                } => {
                    draw_end_modal(
                        ctx,
                        vm,
                        &format!("FLOOR {} CLEARED!", floor),
                        &format!("The Reliquary Lich fell in {:.1}s (Seed {}).", clear_secs, seed),
                        true,
                        cmds,
                    );
                }
                GamePhase::GameOver {
                    floor,
                    rooms_cleared,
                    seed,
                } => {
                    draw_end_modal(
                        ctx,
                        vm,
                        "PARTY WIPED",
                        &format!(
                            "Reached Floor {}, cleared {} chambers (Seed {}).",
                            floor, rooms_cleared, seed
                        ),
                        false,
                        cmds,
                    );
                }
                _ => {}
            }
        }
    }

    ime_focused
}

fn draw_loadout_modal(
    state: &mut UiState,
    ctx: &egui::Context,
    vm: &UiViewModel<'_>,
    preview_tex: Option<egui::TextureId>,
    cmds: &mut Vec<UiCommand>,
) -> bool {
    let mut name_focused = false;
    let safe_x = vm.safe_insets_pts[1].max(vm.safe_insets_pts[3]);
    let max_w = (vm.screen_w_pts - safe_x * 2.0 - 28.0).clamp(280.0, 680.0);
    let max_h = (vm.screen_h_pts - vm.safe_insets_pts[0] - vm.safe_insets_pts[2] - 28.0).clamp(240.0, 540.0);
    let two_col = max_w >= 540.0;

    egui::Window::new("WIZZED — WIZARD & LEADERBOARD")
        .id(egui::Id::new("wizzed_loadout_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .collapsible(false)
        .resizable(false)
        .title_bar(false)
        .order(egui::Order::Tooltip)
        .fixed_size(Vec2::new(max_w, max_h))
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("WIZZED — WIZARD & LEADERBOARD")
                        .strong()
                        .size(14.5)
                        .color(COL_ACCENT),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button(RichText::new("X").strong()).clicked() {
                        state.show_loadout = false;
                    }
                });
            });
            ui.separator();

            egui::ScrollArea::vertical().show(ui, |ui| {
                if two_col {
                    ui.columns(2, |cols| {
                        name_focused |= draw_loadout_col(state, &mut cols[0], vm, preview_tex, cmds);
                        draw_leaderboard_col(&mut cols[1], vm);
                    });
                } else {
                    name_focused |= draw_loadout_col(state, ui, vm, preview_tex, cmds);
                    ui.add_space(10.0);
                    ui.separator();
                    draw_leaderboard_col(ui, vm);
                }
            });
        });

    name_focused
}

fn draw_loadout_col(
    state: &mut UiState,
    ui: &mut egui::Ui,
    vm: &UiViewModel<'_>,
    preview_tex: Option<egui::TextureId>,
    cmds: &mut Vec<UiCommand>,
) -> bool {
    ui.label(RichText::new("WIZARD LOADOUT").strong().size(12.0).color(COL_ACCENT));
    ui.add_space(4.0);

    // Live rotating 3D Wizard Preview stage (interactive click-drag 360° spin!)
    Frame::NONE
        .fill(Color32::from_rgb(16, 12, 32))
        .stroke(Stroke::new(2.0_f32, COL_BORDER_HI))
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let stage_sz = Vec2::splat(112.0);
                let (rect, resp) = ui.allocate_exact_size(stage_sz, Sense::click_and_drag());
                if resp.dragged() {
                    state.preview_dragging = true;
                    state.preview_yaw =
                        (state.preview_yaw + resp.drag_delta().x * 0.025).rem_euclid(std::f32::consts::TAU);
                } else {
                    state.preview_dragging = false;
                }
                let p = ui.painter();
                p.rect_filled(rect, 3.0, Color32::from_rgb(22, 16, 44));
                p.circle_filled(
                    Pos2::new(rect.center().x, rect.max.y - 18.0),
                    34.0,
                    Color32::from_rgba_unmultiplied(124, 103, 184, 38),
                );
                if let Some(tid) = preview_tex {
                    p.image(
                        tid,
                        rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                } else {
                    p.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        "3D PREVIEW",
                        egui::FontId::monospace(10.0),
                        COL_MUTED,
                    );
                }
                resp.on_hover_text("Drag to spin 3D wizard");

                ui.vertical(|ui| {
                    let live_name = if state.draft_name.trim().is_empty() {
                        "Wizard"
                    } else {
                        state.draft_name.trim()
                    };
                    ui.label(RichText::new(live_name).strong().size(14.0).color(COL_ACCENT));
                    ui.label(
                        RichText::new(state.draft_robe.name())
                            .size(11.0)
                            .color(COL_TEXT),
                    );
                    ui.label(
                        RichText::new(state.draft_hat.name())
                            .size(11.0)
                            .color(COL_MUTED),
                    );
                    ui.add_space(6.0);
                    ui.label(RichText::new("Drag to spin 360°").size(9.5).color(COL_MUTED));
                });
            });
        });

    ui.add_space(6.0);
    ui.label(RichText::new("Display Name").size(11.0).color(COL_MUTED));
    let edit_resp = ui.add(
        egui::TextEdit::singleline(&mut state.draft_name)
            .char_limit(20)
            .desired_width(f32::INFINITY)
            .hint_text("Wizard"),
    );
    let name_focused = edit_resp.has_focus();

    ui.add_space(6.0);
    ui.label(RichText::new("Robe Palette").size(11.0).color(COL_MUTED));
    ui.horizontal_wrapped(|ui| {
        for robe in RobeColor::ALL {
            let selected = state.draft_robe == robe;
            let (rect, resp) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::click());
            let p = ui.painter();
            p.rect_filled(rect, CornerRadius::same(2), robe_color32(robe));
            p.rect_stroke(
                rect,
                CornerRadius::same(2),
                Stroke::new(
                    if selected { 2.5_f32 } else { 1.5_f32 },
                    if selected { Color32::WHITE } else { COL_BORDER },
                ),
                egui::StrokeKind::Inside,
            );
            if resp.on_hover_text(robe.name()).clicked() {
                state.draft_robe = robe;
            }
        }
    });

    ui.add_space(6.0);
    ui.label(RichText::new("Headgear").size(11.0).color(COL_MUTED));
    ui.horizontal_wrapped(|ui| {
        for hat in WizardHat::ALL {
            let selected = state.draft_hat == hat;
            let btn = egui::Button::new(
                RichText::new(hat.name())
                    .size(11.0)
                    .color(if selected { COL_ACCENT } else { COL_TEXT }),
            )
            .fill(if selected {
                Color32::from_rgb(52, 38, 96)
            } else {
                COL_BG_BTN
            })
            .stroke(Stroke::new(1.5_f32, if selected { COL_ACCENT } else { COL_BORDER }));
            if ui.add(btn).clicked() {
                state.draft_hat = hat;
            }
        }
    });

    ui.add_space(6.0);
    let mut ff = vm.snapshot.map(|s| s.friendly_fire).unwrap_or(true);
    if ui
        .checkbox(&mut ff, "Friendly Fire (Classic Chaos)")
        .changed()
    {
        cmds.push(UiCommand::SendClientMsg(ClientMsg::ToggleFriendlyFire(ff)));
    }

    ui.add_space(8.0);
    ui.horizontal(|ui| {
        let save_btn = egui::Button::new(
            RichText::new("SAVE WIZARD")
                .strong()
                .size(11.5)
                .color(Color32::from_rgb(22, 16, 36)),
        )
        .fill(COL_ACCENT)
        .stroke(Stroke::new(1.5_f32, COL_ACCENT));
        if ui.add(save_btn).clicked() {
            let final_name = if state.draft_name.trim().is_empty() {
                "Wizard".to_string()
            } else {
                state.draft_name.trim().to_string()
            };
            state.draft_name = final_name.clone();
            cmds.push(UiCommand::SaveLoadout {
                display_name: final_name,
                robe: state.draft_robe,
                hat: state.draft_hat,
            });
            state.show_loadout = false;
        }

        if ui
            .button(RichText::new("RETURN TO HUB").strong().size(11.5))
            .clicked()
        {
            cmds.push(UiCommand::SendClientMsg(ClientMsg::ReturnToHub));
            state.show_loadout = false;
        }
    });

    name_focused
}

fn draw_leaderboard_col(ui: &mut egui::Ui, vm: &UiViewModel<'_>) {
    ui.label(RichText::new("LEADERBOARD").strong().size(12.0).color(COL_ACCENT));
    ui.add_space(4.0);
    if !vm.leaderboard_loaded {
        ui.label(RichText::new("Loading...").color(COL_MUTED));
        return;
    }
    if vm.leaderboard.is_empty() {
        ui.label(
            RichText::new("No runs recorded yet. Step on the Summon Circle!")
                .size(11.0)
                .color(COL_MUTED),
        );
        return;
    }

    egui::Grid::new("wizzed_lb_grid")
        .num_columns(4)
        .spacing(Vec2::new(10.0, 4.0))
        .striped(true)
        .show(ui, |ui| {
            ui.label(RichText::new("WIZARD").strong().size(10.5).color(COL_MUTED));
            ui.label(RichText::new("FLR").strong().size(10.5).color(COL_MUTED));
            ui.label(RichText::new("LICH").strong().size(10.5).color(COL_MUTED));
            ui.label(RichText::new("FF").strong().size(10.5).color(COL_MUTED));
            ui.end_row();

            for row in vm.leaderboard {
                let lich = row
                    .stats
                    .fastest_lich_secs
                    .map(|s| format!("{:.1}s", s))
                    .unwrap_or_else(|| "-".to_string());
                ui.label(RichText::new(&row.display_name).size(11.0).color(COL_TEXT));
                ui.label(RichText::new(format!("F{}", row.stats.best_floor)).size(11.0).color(COL_ACCENT));
                ui.label(RichText::new(lich).size(11.0).color(COL_TEXT));
                ui.label(
                    RichText::new(format!("{}", row.stats.friendly_fire_kills))
                        .size(11.0)
                        .color(COL_MUTED),
                );
                ui.end_row();
            }
        });
}

fn draw_relic_draft_modal(
    state: &mut UiState,
    ctx: &egui::Context,
    vm: &UiViewModel<'_>,
    floor: u8,
    choices: [wizzed_proto::RelicKind; 3],
    time_left: f32,
    cmds: &mut Vec<UiCommand>,
) {
    let safe_x = vm.safe_insets_pts[1].max(vm.safe_insets_pts[3]);
    let max_w = (vm.screen_w_pts - safe_x * 2.0 - 28.0).clamp(280.0, 580.0);
    egui::Window::new("CHOOSE A RELIC")
        .id(egui::Id::new("wizzed_relic_draft_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .collapsible(false)
        .resizable(false)
        .title_bar(false)
        .order(egui::Order::Tooltip)
        .fixed_size(Vec2::new(max_w, 0.0))
        .max_width(max_w)
        .show(ctx, |ui| {
            ui.set_width(max_w);
            ui.set_max_width(max_w);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("CHOOSE A RELIC")
                        .strong()
                        .size(14.5)
                        .color(COL_ACCENT),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    Frame::NONE
                        .fill(Color32::from_rgb(48, 34, 88))
                        .stroke(Stroke::new(1.5_f32, COL_ACCENT))
                        .inner_margin(Margin::symmetric(8, 2))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!("{}s", time_left.ceil().max(0.0) as i32))
                                    .strong()
                                    .color(COL_ACCENT),
                            );
                        });
                });
            });
            ui.separator();

            let horiz = max_w >= 460.0;
            let draw_card = |ui: &mut egui::Ui, rk: wizzed_proto::RelicKind| -> bool {
                let avail = ui.available_width().max(110.0);
                let resp = Frame::NONE
                    .fill(COL_BG_CARD)
                    .stroke(Stroke::new(2.0_f32, COL_BORDER_HI))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.vertical(|ui| {
                            ui.set_width((avail - 20.0).max(90.0));
                            ui.set_max_width((avail - 20.0).max(90.0));
                            ui.add(
                                egui::Label::new(
                                    RichText::new(rk.name()).strong().size(12.5).color(COL_ACCENT),
                                )
                                .wrap(),
                            );
                            ui.add_space(4.0);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(rk.description()).size(10.5).color(COL_TEXT),
                                )
                                .wrap(),
                            );
                        });
                    })
                    .response
                    .interact(Sense::click());
                if resp.hovered() {
                    ui.painter().rect_stroke(
                        resp.rect,
                        2.0,
                        Stroke::new(2.0_f32, COL_ACCENT),
                        egui::StrokeKind::Inside,
                    );
                }
                resp.clicked()
            };

            if horiz {
                ui.columns(3, |cols| {
                    for (idx, rk) in choices.iter().copied().enumerate() {
                        if draw_card(&mut cols[idx], rk) {
                            state.picked_draft_key = Some((floor, choices));
                            cmds.push(UiCommand::SendClientMsg(ClientMsg::PickRelic(rk)));
                        }
                    }
                });
            } else {
                for rk in choices {
                    if draw_card(ui, rk) {
                        state.picked_draft_key = Some((floor, choices));
                        cmds.push(UiCommand::SendClientMsg(ClientMsg::PickRelic(rk)));
                    }
                    ui.add_space(6.0);
                }
            }
        });
}

fn draw_pause_modal(
    ctx: &egui::Context,
    vm: &UiViewModel<'_>,
    snap: &wizzed_proto::WorldSnapshot,
    cmds: &mut Vec<UiCommand>,
) {
    let safe_x = vm.safe_insets_pts[1].max(vm.safe_insets_pts[3]);
    let max_w = (vm.screen_w_pts - safe_x * 2.0 - 28.0).clamp(260.0, 420.0);
    let progress_line = match &snap.phase {
        GamePhase::ActiveRun {
            floor,
            rooms_cleared,
            total_combat_rooms,
            ..
        } => format!(
            "Floor {floor} • {rooms_cleared}/{total_combat_rooms} combat rooms cleared"
        ),
        GamePhase::RelicDraft { floor, .. } => format!("Floor {floor} • Relic Draft paused"),
        _ => "Run paused".to_string(),
    };

    egui::Window::new("GAME PAUSED")
        .id(egui::Id::new("wizzed_pause_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .collapsible(false)
        .resizable(false)
        .title_bar(false)
        .order(egui::Order::Tooltip)
        .fixed_size(Vec2::new(max_w, 0.0))
        .max_width(max_w)
        .show(ctx, |ui| {
            ui.set_width(max_w);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("GAME PAUSED").strong().size(18.0).color(COL_ACCENT));
                ui.add_space(4.0);
                ui.label(RichText::new(progress_line).size(11.5).color(COL_TEXT));
                ui.add_space(4.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(
                            "Simulation & idle lobby timeout are frozen. Step away safely anytime.",
                        )
                        .size(10.5)
                        .color(COL_MUTED),
                    )
                    .wrap(),
                );
                ui.add_space(12.0);
                ui.horizontal_wrapped(|ui| {
                    let resume_btn = egui::Button::new(
                        RichText::new("> RESUME RUN")
                            .strong()
                            .size(12.0)
                            .color(Color32::from_rgb(22, 16, 36)),
                    )
                    .fill(COL_ACCENT)
                    .stroke(Stroke::new(1.5_f32, COL_ACCENT));
                    if ui.add(resume_btn).clicked() {
                        cmds.push(UiCommand::SendClientMsg(ClientMsg::SetPaused(false)));
                    }
                    if ui
                        .button(RichText::new("RETURN TO HUB").strong().size(11.5))
                        .clicked()
                    {
                        cmds.push(UiCommand::SendClientMsg(ClientMsg::ReturnToHub));
                    }
                });
            });
        });
}

fn draw_end_modal(
    ctx: &egui::Context,
    vm: &UiViewModel<'_>,
    title: &str,
    subtitle: &str,
    show_endless: bool,
    cmds: &mut Vec<UiCommand>,
) {
    let safe_x = vm.safe_insets_pts[1].max(vm.safe_insets_pts[3]);
    let max_w = (vm.screen_w_pts - safe_x * 2.0 - 28.0).clamp(260.0, 440.0);
    egui::Window::new("RUN SUMMARY")
        .id(egui::Id::new("wizzed_end_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .collapsible(false)
        .resizable(false)
        .title_bar(false)
        .order(egui::Order::Tooltip)
        .fixed_size(Vec2::new(max_w, 0.0))
        .max_width(max_w)
        .show(ctx, |ui| {
            ui.set_width(max_w);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new(title).strong().size(18.0).color(COL_ACCENT));
                ui.add_space(6.0);
                ui.add(egui::Label::new(RichText::new(subtitle).size(12.0).color(COL_TEXT)).wrap());
                ui.add_space(12.0);
                ui.horizontal_wrapped(|ui| {
                    if show_endless {
                        let next_btn = egui::Button::new(
                            RichText::new("DESCEND NEXT FLOOR")
                                .strong()
                                .size(11.5)
                                .color(Color32::from_rgb(22, 16, 36)),
                        )
                        .fill(COL_ACCENT);
                        if ui.add(next_btn).clicked() {
                            cmds.push(UiCommand::SendClientMsg(ClientMsg::ContinueEndless));
                        }
                    }
                    if ui
                        .button(RichText::new("BACK TO CAMPFIRE HUB").strong().size(11.5))
                        .clicked()
                    {
                        cmds.push(UiCommand::SendClientMsg(ClientMsg::ReturnToHub));
                    }
                });
            });
        });
}

fn draw_spell_guide_modal(state: &mut UiState, ctx: &egui::Context, vm: &UiViewModel<'_>) {
    let safe_x = vm.safe_insets_pts[1].max(vm.safe_insets_pts[3]);
    let max_w = (vm.screen_w_pts - safe_x * 2.0 - 28.0).clamp(280.0, 700.0);
    let max_h = (vm.screen_h_pts - vm.safe_insets_pts[0] - vm.safe_insets_pts[2] - 28.0).clamp(240.0, 520.0);
    let two_col = max_w >= 540.0;

    egui::Window::new("SPELL & ALCHEMY GUIDE")
        .id(egui::Id::new("wizzed_guide_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .collapsible(false)
        .resizable(false)
        .title_bar(false)
        .order(egui::Order::Tooltip)
        .fixed_size(Vec2::new(max_w, max_h))
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("SPELL & ALCHEMY GUIDE")
                        .strong()
                        .size(14.5)
                        .color(COL_ACCENT),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button(RichText::new("X").strong()).clicked() {
                        state.show_guide = false;
                    }
                });
            });
            ui.separator();

            egui::ScrollArea::vertical().show(ui, |ui| {
                let left = |ui: &mut egui::Ui| {
                    sec(ui, "2-STEP CASTING & MEND");
                    bullet(ui, "Queue 1-3 elements", "Release via Cast (tap/hold), Self, or Area. Physical scan codes work on Colemak/QWERTY.");
                    bullet(ui, "MEND (H / HEAL)", "+38 HP, cleanses Burn, heals nearby allies (4.5s CD).");
                    ui.add_space(6.0);
                    sec(ui, "KEY COMBOS");
                    bullet(ui, "Shield (Cast)", "Directional Force-Push on boulders/casks/prisms/foes, or Wall on open floor.");
                    bullet(ui, "Shield (Area)", "360° Kinetic Shove around your wizard.");
                    bullet(ui, "Fire + Fire / FFF", "Cluster Mortar (4 mini-embers) / Hellfire Wave (breaks Cracked Walls!).");
                    bullet(ui, "Ice + Ice / III", "3-Way Ice Fan runway / Glacial Spike Chain.");
                    bullet(ui, "Fire + Zap (Hold)", "Roaring Flamethrower Cone.");
                    bullet(ui, "Zap / Zap+Ice (Hold)", "Forked Beam (refracts off Glass Prisms!).");
                    bullet(ui, "Fire + Ice", "Steam Geyser (Wet knockback -> Zap crits!).");
                    bullet(ui, "Shield + Fire", "3 pulsing Magma Landmines.");
                    bullet(ui, "Shield + Zap", "Tesla Storm Turret (auto-zaps foes).");
                    bullet(ui, "Fire + Fire + Zap", "Sky Meteor (breaks Cracked Walls & Lich Ward!).");
                    bullet(ui, "Ice (Self)", "Self-Freeze Bowling! Teammates shove you with Shield.");
                    bullet(ui, "S+Z+F / I+Z+S", "Instant Revive / Phase Blink.");
                };
                let right = |ui: &mut egui::Ui| {
                    sec(ui, "PHYSICS PROP COMBOS");
                    bullet(ui, "Boulder Crush", "Freeze floor + Shield (Cast) to slide boulders through packs, onto Plates, or into Lich Ward.");
                    bullet(ui, "Barrel Blast", "Shove Oil Casks into enemies & ignite with Fire.");
                    bullet(ui, "Brazier Boost", "Cast Fire across lit Braziers/Campfires to supercharge flames.");
                    bullet(ui, "Prism Fork", "Channel Zap/Cryo beams into Glass Prisms to bounce around corners.");
                    ui.add_space(6.0);
                    sec(ui, "EMERGENT ALCHEMY");
                    bullet(ui, "Fire -> Shield Dome", "Superheats into exploding Molten Bell.");
                    bullet(ui, "Shock -> Ice Wall", "Shatters into homing Storm Shards.");
                    bullet(ui, "Cross 2 Beams", "Spawns gravity Rift Singularity.");
                    bullet(ui, "Fire -> Ice on Prism", "Thermal shatter shrapnel!");
                    bullet(ui, "Fire on Bone-Piles", "Cremates before Necromancers raise them.");
                    bullet(ui, "Lich Ward", "Crack with Boulders, Oil/Molten blasts, Prism beams, or Rifts.");
                };
                if two_col {
                    ui.columns(2, |cols| {
                        left(&mut cols[0]);
                        right(&mut cols[1]);
                    });
                } else {
                    left(ui);
                    ui.add_space(8.0);
                    right(ui);
                }
            });
        });
}

fn sec(ui: &mut egui::Ui, title: &str) {
    ui.label(RichText::new(title).strong().size(11.5).color(COL_ACCENT));
    ui.add_space(2.0);
}

fn bullet(ui: &mut egui::Ui, lead: &str, body: &str) {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format!("• {}:", lead)).strong().size(10.5).color(COL_TEXT));
        ui.label(RichText::new(body).size(10.5).color(COL_MUTED));
    });
}

#[allow(dead_code)]
fn _keep_panel_ref() {
    let _ = COL_BG_PANEL;
}
