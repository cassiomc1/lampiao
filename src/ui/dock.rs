//! Dock inferior retrátil (Fase G6): Timeline + Curvas Bezier (`anim`), Editor de Nós,
//! Sequencer & Áudio (`lampiao edit`), JSON & Console ao vivo, e diálogos integrados de Render / Vídeo / Bake / Export.
use crate::ui::node_editor::NodeEditorState;
use crate::ui::state::SceneDoc;
use crate::ui::theme;
use egui::{Color32, Pos2, Stroke, Vec2};
use serde_json::json;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DockTab {
    Timeline,
    Nodes,
    Sequencer,
    Console,
}

#[derive(Clone, Debug)]
pub struct SeqClipUi {
    pub kind: String,
    pub label: String,
    pub start: f32,
    pub duration: f32,
    pub transition: String,
}

pub struct DockState {
    pub tab: DockTab,
    pub current_frame: u32,
    pub frame_start: u32,
    pub frame_end: u32,
    pub playing: bool,
    pub node_editor: NodeEditorState,
    pub seq_clips: Vec<SeqClipUi>,
    pub seq_srt_path: String,
    pub json_buf: String,
    pub json_dirty: bool,
    // Diálogos integrados
    pub show_render_dialog: bool,
    pub render_out_dir: String,
    pub render_video_file: String,
    pub show_bake_dialog: bool,
    pub bake_pass: String,
    pub bake_size: u32,
    pub bake_out: String,
    pub show_export_dialog: bool,
    pub export_out: String,
}

impl Default for DockState {
    fn default() -> Self {
        Self {
            tab: DockTab::Timeline,
            current_frame: 0,
            frame_start: 0,
            frame_end: 120,
            playing: false,
            node_editor: NodeEditorState::default(),
            seq_clips: vec![
                SeqClipUi { kind: "sequence".into(), label: "Render Principal".into(), start: 0.0, duration: 5.0, transition: "fade_in".into() },
                SeqClipUi { kind: "text".into(), label: "Título".into(), start: 0.5, duration: 2.5, transition: "none".into() },
            ],
            seq_srt_path: String::new(),
            json_buf: String::new(),
            json_dirty: false,
            show_render_dialog: false,
            render_out_dir: "out_render".into(),
            render_video_file: String::new(),
            show_bake_dialog: false,
            bake_pass: "albedo".into(),
            bake_size: 1024,
            bake_out: "baked_albedo.png".into(),
            show_export_dialog: false,
            export_out: "scene_export.glb".into(),
        }
    }
}

impl DockState {
    pub fn show(&mut self, ui: &mut egui::Ui, doc: &mut SceneDoc, selected_obj: Option<usize>) -> bool {
        let mut frame_changed = false;
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.tab, DockTab::Timeline, "Timeline & Curvas");
            ui.selectable_value(&mut self.tab, DockTab::Nodes, "Nós (Shader / Geo)");
            ui.selectable_value(&mut self.tab, DockTab::Sequencer, "Sequencer & Áudio");
            ui.selectable_value(&mut self.tab, DockTab::Console, "JSON & Console");
        });
        ui.separator();

        match self.tab {
            DockTab::Timeline => {
                frame_changed = self.show_timeline(ui, doc, selected_obj);
            }
            DockTab::Nodes => {
                self.node_editor.show(ui, doc, selected_obj);
            }
            DockTab::Sequencer => {
                self.show_sequencer(ui, doc);
            }
            DockTab::Console => {
                self.show_console(ui, doc);
            }
        }
        frame_changed
    }

    fn show_timeline(&mut self, ui: &mut egui::Ui, doc: &mut SceneDoc, selected_obj: Option<usize>) -> bool {
        let mut changed = false;
        ui.horizontal(|ui| {
            if ui.button(if self.playing { "⏸ Pausar" } else { "▶ Reproduzir" }).clicked() {
                self.playing = !self.playing;
            }
            if ui.button("⏮").clicked() {
                self.current_frame = self.frame_start;
                changed = true;
            }
            ui.label("Quadro:");
            if ui.add(egui::DragValue::new(&mut self.current_frame).range(self.frame_start..=self.frame_end)).changed() {
                changed = true;
            }
            ui.label("Início:");
            ui.add(egui::DragValue::new(&mut self.frame_start).range(0..=10000));
            ui.label("Fim:");
            ui.add(egui::DragValue::new(&mut self.frame_end).range(1..=10000));
            ui.separator();
            if let Some(idx) = selected_obj {
                if ui.button("+ Keyframe Loc (I)").clicked() {
                    let loc = doc.object_loc(idx);
                    doc.insert_keyframe(&format!("objects.{idx}.loc"), self.current_frame as f32, json!([loc.x, loc.y, loc.z]));
                }
                if ui.button("+ Keyframe Rot").clicked() {
                    let rot = doc.object_rot(idx);
                    doc.insert_keyframe(&format!("objects.{idx}.rot"), self.current_frame as f32, json!([rot.x, rot.y, rot.z]));
                }
                if ui.button("+ Keyframe Scale").clicked() {
                    let sc = doc.object_scale(idx);
                    doc.insert_keyframe(&format!("objects.{idx}.scale"), self.current_frame as f32, json!([sc.x, sc.y, sc.z]));
                }
            }
        });

        // Régua de quadros + visualização de keyframes e curvas `anim`
        let avail = ui.available_size();
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(avail.x.max(200.0), avail.y.max(90.0)), egui::Sense::click_and_drag());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 4.0, theme::BG_VIEWPORT);

        let span = (self.frame_end.saturating_sub(self.frame_start)).max(1) as f32;
        if resp.clicked() || resp.dragged() {
            if let Some(mp) = resp.interact_pointer_pos() {
                let u = ((mp.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                self.current_frame = self.frame_start + (u * span).round() as u32;
                changed = true;
            }
        }

        // Marcações de quadros
        let step = ((span / 12.0).ceil() as u32).max(1);
        let mut f = self.frame_start;
        while f <= self.frame_end {
            let x = rect.left() + ((f - self.frame_start) as f32 / span) * rect.width();
            p.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 16)));
            p.text(Pos2::new(x + 3.0, rect.top() + 3.0), egui::Align2::LEFT_TOP, format!("{f}"), egui::FontId::proportional(10.0), theme::TEXT_MUTED);
            f = f.saturating_add(step);
        }

        // Keyframes de `anim`
        if let Some(anims) = doc.root.get("anim").and_then(|v| v.as_array()) {
            for (ci, curve) in anims.iter().enumerate() {
                let y = rect.top() + 24.0 + (ci as f32 * 18.0);
                if y > rect.bottom() - 8.0 {
                    break;
                }
                let target = curve.get("path").and_then(|v| v.as_str()).unwrap_or("anim");
                p.text(Pos2::new(rect.left() + 6.0, y), egui::Align2::LEFT_CENTER, target, egui::FontId::monospace(10.0), theme::TEXT_MUTED);
                if let Some(keys) = curve.get("keys").and_then(|v| v.as_array()) {
                    let mut prev_x: Option<f32> = None;
                    for k in keys {
                        let kf = k.get("f").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                        let x = rect.left() + ((kf - self.frame_start as f32) / span).clamp(0.0, 1.0) * rect.width();
                        if let Some(px) = prev_x {
                            p.line_segment([Pos2::new(px, y), Pos2::new(x, y)], Stroke::new(1.5_f32, theme::ACCENT_DIM));
                        }
                        p.circle_filled(Pos2::new(x, y), 4.0, theme::ACCENT);
                        prev_x = Some(x);
                    }
                }
            }
        }

        // Playhead atual
        let cur_x = rect.left() + ((self.current_frame.saturating_sub(self.frame_start)) as f32 / span) * rect.width();
        p.line_segment([Pos2::new(cur_x, rect.top()), Pos2::new(cur_x, rect.bottom())], Stroke::new(2.0_f32, theme::ACCENT));
        changed
    }

    fn show_sequencer(&mut self, ui: &mut egui::Ui, doc: &mut SceneDoc) {
        ui.horizontal(|ui| {
            if ui.button("+ Clipe Vídeo/Seq").clicked() {
                let start = self.seq_clips.last().map(|c| c.start + c.duration).unwrap_or(0.0);
                self.seq_clips.push(SeqClipUi { kind: "sequence".into(), label: format!("Clipe {}", self.seq_clips.len()), start, duration: 3.0, transition: "fade_in".into() });
            }
            if ui.button("+ Texto").clicked() {
                self.seq_clips.push(SeqClipUi { kind: "text".into(), label: "Legenda".into(), start: 0.0, duration: 2.0, transition: "none".into() });
            }
            if ui.button("+ Trilha Áudio").clicked() {
                doc.push_undo();
                if !doc.root.get("audio").map(|v| v.is_array()).unwrap_or(false) {
                    doc.root["audio"] = json!([]);
                }
                doc.root["audio"].as_array_mut().unwrap().push(json!({"tone_hz": 440.0, "start": 0.0, "duration": 2.0, "volume": 0.25}));
                doc.mark_changed();
            }
            ui.label("SRT:");
            ui.text_edit_singleline(&mut self.seq_srt_path);
        });
        egui::ScrollArea::vertical().show(ui, |ui| {
            let avail_w = ui.available_width().max(260.0);
            for (i, c) in self.seq_clips.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(format!("#{i} [{}]", c.kind));
                    ui.add(egui::TextEdit::singleline(&mut c.label).desired_width(120.0));
                    ui.label("Início (s):");
                    ui.add(egui::DragValue::new(&mut c.start).speed(0.1).range(0.0..=600.0));
                    ui.label("Dur (s):");
                    ui.add(egui::DragValue::new(&mut c.duration).speed(0.1).range(0.1..=600.0));
                    egui::ComboBox::from_id_salt(("seq_tr", i))
                        .selected_text(&c.transition)
                        .width(72.0)
                        .show_ui(ui, |ui| {
                            for tr in ["none", "fade_in", "fade_out", "wipe"] {
                                ui.selectable_value(&mut c.transition, tr.into(), tr);
                            }
                        });
                    let bar_w = (c.duration * 22.0).clamp(30.0, avail_w * 0.35);
                    let (r, _) = ui.allocate_exact_size(Vec2::new(bar_w, 16.0), egui::Sense::hover());
                    ui.painter().rect_filled(r, 3.0, if c.kind == "text" { theme::AXIS_Z } else { theme::ACCENT_DIM });
                    ui.painter().rect_stroke(r, 3.0, Stroke::new(1.0_f32, theme::ACCENT));
                });
            }
            if let Some(aud) = doc.root.get("audio").and_then(|v| v.as_array()) {
                if !aud.is_empty() {
                    ui.separator();
                    ui.label(format!("Trilhas de áudio na cena: {}", aud.len()));
                }
            }
        });
    }

    fn show_console(&mut self, ui: &mut egui::Ui, doc: &mut SceneDoc) {
        ui.columns(2, |cols| {
            cols[0].horizontal(|ui| {
                ui.label("scene.json ao vivo");
                if ui.button("Recarregar texto").clicked() || self.json_buf.is_empty() {
                    self.json_buf = serde_json::to_string_pretty(&doc.root).unwrap_or_default();
                    self.json_dirty = false;
                }
                if ui.button("Aplicar JSON").clicked() {
                    match serde_json::from_str::<serde_json::Value>(&self.json_buf) {
                        Ok(val) => match serde_json::from_value::<crate::scene::Scene>(val.clone()) {
                            Ok(_) => {
                                doc.push_undo();
                                doc.root = val;
                                doc.mark_changed();
                                doc.last_error = None;
                                self.json_dirty = false;
                            }
                            Err(e) => doc.last_error = Some(format!("Erro de esquema: {e}")),
                        },
                        Err(e) => doc.last_error = Some(format!("JSON inválido: {e}")),
                    }
                }
            });
            egui::ScrollArea::vertical().id_salt("json_scroll").show(&mut cols[0], |ui| {
                if ui.add(egui::TextEdit::multiline(&mut self.json_buf).font(egui::TextStyle::Monospace).desired_width(f32::INFINITY)).changed() {
                    self.json_dirty = true;
                }
            });

            cols[1].label("Eventos & Logs");
            if let Some(err) = &doc.last_error {
                cols[1].colored_label(theme::ERR_RED, err);
            }
            egui::ScrollArea::vertical().id_salt("log_scroll").stick_to_bottom(true).show(&mut cols[1], |ui| {
                for line in &doc.logs {
                    ui.monospace(line);
                }
            });
        });
    }

    /// Mostra diálogos modais integrados de Render / Vídeo, Bake e Export.
    pub fn show_dialogs(&mut self, ctx: &egui::Context, doc: &mut SceneDoc, selected_obj: Option<usize>) {
        if self.show_render_dialog {
            let mut open = self.show_render_dialog;
            egui::Window::new("Render / Vídeo").open(&mut open).resizable(false).show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Pasta de saída:");
                    ui.text_edit_singleline(&mut self.render_out_dir);
                });
                ui.horizontal(|ui| {
                    ui.label("Vídeo (.avi/.y4m opcional):");
                    ui.text_edit_singleline(&mut self.render_video_file);
                });
                ui.horizontal(|ui| {
                    if ui.button("Iniciar Render").clicked() {
                        let tmp_sc = std::env::temp_dir().join("lampiao_ui_render_scene.json");
                        let tmp_fr = std::env::temp_dir().join("lampiao_ui_render_frames.jsonl");
                        if let Ok(s) = serde_json::to_string_pretty(&doc.root) {
                            let _ = std::fs::write(&tmp_sc, s);
                            let flines: Vec<String> = doc.frames.iter().map(|f| f.to_string()).collect();
                            let _ = std::fs::write(&tmp_fr, flines.join("\n"));
                            let exe = std::env::current_exe().unwrap_or_else(|_| "lampiao".into());
                            let mut cmd = std::process::Command::new(exe);
                            cmd.arg("render").arg(&tmp_sc).arg(&tmp_fr).arg("--out").arg(&self.render_out_dir);
                            if !self.render_video_file.trim().is_empty() {
                                cmd.arg("--video").arg(self.render_video_file.trim());
                            }
                            match cmd.spawn() {
                                Ok(_) => doc.log(format!("Render iniciado em '{}'", self.render_out_dir)),
                                Err(e) => doc.last_error = Some(format!("Erro ao iniciar render: {e}")),
                            }
                        }
                        self.show_render_dialog = false;
                    }
                    if ui.button("Cancelar").clicked() {
                        self.show_render_dialog = false;
                    }
                });
            });
            self.show_render_dialog = open && self.show_render_dialog;
        }

        if self.show_bake_dialog {
            let mut open = self.show_bake_dialog;
            egui::Window::new("Bake de Textura UV").open(&mut open).resizable(false).show(ctx, |ui| {
                egui::ComboBox::from_label("Passe")
                    .selected_text(&self.bake_pass)
                    .show_ui(ui, |ui| {
                        for p in ["albedo", "normal", "ao", "rough", "emit"] {
                            ui.selectable_value(&mut self.bake_pass, p.into(), p);
                        }
                    });
                ui.horizontal(|ui| {
                    ui.label("Resolução:");
                    ui.add(egui::DragValue::new(&mut self.bake_size).range(128..=4096));
                });
                ui.horizontal(|ui| {
                    ui.label("Arquivo PNG:");
                    ui.text_edit_singleline(&mut self.bake_out);
                });
                if ui.button("Executar Bake").clicked() {
                    let tmp_sc = std::env::temp_dir().join("lampiao_ui_bake_scene.json");
                    if let Ok(s) = serde_json::to_string_pretty(&doc.root) {
                        let _ = std::fs::write(&tmp_sc, s);
                        let obj_arg = selected_obj.unwrap_or(0).to_string();
                        let exe = std::env::current_exe().unwrap_or_else(|_| "lampiao".into());
                        match std::process::Command::new(exe)
                            .args(["bake", tmp_sc.to_str().unwrap_or(""), "--object", &obj_arg, "--pass", &self.bake_pass, "--size", &self.bake_size.to_string(), "--out", &self.bake_out])
                            .spawn()
                        {
                            Ok(_) => doc.log(format!("Bake '{}' iniciado → {}", self.bake_pass, self.bake_out)),
                            Err(e) => doc.last_error = Some(format!("Erro no bake: {e}")),
                        }
                    }
                    self.show_bake_dialog = false;
                }
            });
            self.show_bake_dialog = open && self.show_bake_dialog;
        }

        if self.show_export_dialog {
            let mut open = self.show_export_dialog;
            egui::Window::new("Exportar Cena 3D").open(&mut open).resizable(false).show(ctx, |ui| {
                ui.label("Extensões: .glb, .obj, .ply, .stl");
                ui.text_edit_singleline(&mut self.export_out);
                if ui.button("Exportar").clicked() {
                    let tmp_sc = std::env::temp_dir().join("lampiao_ui_export_scene.json");
                    if let Ok(s) = serde_json::to_string_pretty(&doc.root) {
                        let _ = std::fs::write(&tmp_sc, s);
                        let exe = std::env::current_exe().unwrap_or_else(|_| "lampiao".into());
                        match std::process::Command::new(exe)
                            .args(["export", tmp_sc.to_str().unwrap_or(""), "--out", &self.export_out, "--frame", &self.current_frame.to_string()])
                            .spawn()
                        {
                            Ok(_) => doc.log(format!("Exportação iniciada → {}", self.export_out)),
                            Err(e) => doc.last_error = Some(format!("Erro na exportação: {e}")),
                        }
                    }
                    self.show_export_dialog = false;
                }
            });
            self.show_export_dialog = open && self.show_export_dialog;
        }
    }
}
