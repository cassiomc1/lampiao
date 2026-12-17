//! Minimalist side panels (Outliner on the left `T`, full Inspector on the right `N`),
//! quick creation menu (`Shift+A`) and Command Palette (`Cmd/Ctrl+K`).
use crate::ui::state::{SceneDoc, ALL_AOVS, ALL_COMPOSITOR_NODES, ALL_CONSTRAINTS, ALL_MODIFIERS};
use crate::ui::theme;
use egui::Ui;
use serde_json::{json, Value};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InspectorTab {
    Transform,
    Params,
    Modifiers,
    Material,
    Rig,
    WorldPost,
}

pub struct PanelsState {
    pub show_outliner: bool,
    pub show_inspector: bool,
    pub show_dock: bool,
    pub inspector_tab: InspectorTab,
    pub outliner_filter: String,
    pub new_mod_idx: usize,
    pub new_con_idx: usize,
    pub new_comp_idx: usize,
    pub new_driver_expr: String,
    pub new_driver_target: String,
    pub driver_error: Option<String>,
    pub show_add_menu: bool,
    pub show_cmd_palette: bool,
    pub cmd_query: String,
    pub aov_view: String,
    pub new_param_name: String,
    pub new_param_value: String,
    pub param_error: Option<String>,
    pub param_drag_ranges: std::collections::HashMap<String, (f64, f64)>,
}

impl Default for PanelsState {
    fn default() -> Self {
        Self {
            show_outliner: true,
            show_inspector: true,
            show_dock: true,
            inspector_tab: InspectorTab::Transform,
            outliner_filter: String::new(),
            new_mod_idx: 0,
            new_con_idx: 0,
            new_comp_idx: 0,
            new_driver_expr: "sin(t * 2.0) * 0.5".into(),
            new_driver_target: "objects.1.loc.z".into(),
            driver_error: None,
            show_add_menu: false,
            show_cmd_palette: false,
            cmd_query: String::new(),
            aov_view: "object".into(),
            new_param_name: String::new(),
            new_param_value: "1.0".into(),
            param_error: None,
            param_drag_ranges: std::collections::HashMap::new(),
        }
    }
}

/// Collapsible left panel (`T`): hierarchical Outliner with search, per-type icons and visibility.
pub fn show_outliner(
    ui: &mut Ui,
    state: &mut PanelsState,
    doc: &mut SceneDoc,
    selected: &mut Vec<usize>,
) {
    ui.horizontal(|ui| {
        ui.heading("Outliner");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("+").on_hover_text("Add object (Shift+A)").clicked() {
                state.show_add_menu = true;
            }
        });
    });
    ui.add(egui::TextEdit::singleline(&mut state.outliner_filter).hint_text("Filter objects..."));
    ui.separator();

    let filter = state.outliner_filter.to_ascii_lowercase();
    let count = doc.objects().len();
    let mut toggle_hide: Option<usize> = None;
    let mut dup_idx: Option<usize> = None;
    let mut del_idx: Option<usize> = None;

    egui::ScrollArea::vertical().show(ui, |ui| {
        for i in 0..count {
            let o = &doc.objects()[i];
            let name = o.get("name").and_then(|v| v.as_str()).unwrap_or("Obj");
            let kind = o.get("kind").and_then(|v| v.as_str()).unwrap_or("mesh");
            if !filter.is_empty() && !name.to_ascii_lowercase().contains(&filter) && !kind.contains(&filter) {
                continue;
            }
            let hidden = o.get("hide").and_then(|v| v.as_bool()).unwrap_or(false);
            let is_sel = selected.contains(&i);
            let icon = match kind {
                "light" => "☀",
                "curve" => "〰",
                "fog" => "☁",
                "particles" => "✦",
                "hair" | "grass" => "⌇",
                "text" => "T",
                "glb" => "❖",
                "empty" => "┼",
                _ => "◼",
            };
            ui.horizontal(|ui| {
                if ui.small_button(if hidden { "○" } else { "●" }).on_hover_text("Toggle visibility").clicked() {
                    toggle_hide = Some(i);
                }
                let lbl = format!("{icon} {name}");
                let resp = ui.selectable_label(is_sel, lbl);
                if resp.clicked() {
                    if ui.input(|inp| inp.modifiers.shift) {
                        if !is_sel {
                            selected.push(i);
                        } else {
                            selected.retain(|&x| x != i);
                        }
                    } else {
                        selected.clear();
                        selected.push(i);
                    }
                }
                resp.context_menu(|ui| {
                    if ui.button("Duplicate (Shift+D)").clicked() {
                        dup_idx = Some(i);
                        ui.close_menu();
                    }
                    if ui.button("Remove (X)").clicked() {
                        del_idx = Some(i);
                        ui.close_menu();
                    }
                });
            });
        }
    });

    if let Some(i) = toggle_hide {
        doc.push_undo();
        if let Some(o) = doc.objects_mut().get_mut(i) {
            let h = o.get("hide").and_then(|v| v.as_bool()).unwrap_or(false);
            o["hide"] = json!(!h);
            doc.mark_changed();
        }
    }
    if let Some(i) = dup_idx {
        if let Some(ni) = doc.duplicate_object(i) {
            *selected = vec![ni];
        }
    }
    if let Some(i) = del_idx {
        doc.delete_object(i);
        selected.retain(|&x| x != i);
    }
}

/// Collapsible right panel (`N`): full Inspector in compact tabs.
pub fn show_inspector(
    ui: &mut Ui,
    state: &mut PanelsState,
    doc: &mut SceneDoc,
    selected: &[usize],
    open_nodes_cb: &mut bool,
) {
    let param_count = doc
        .root
        .get("params")
        .and_then(|v| v.as_object())
        .map(|m| m.len())
        .unwrap_or(0);
    let params_label = if param_count > 0 {
        format!("Params ({param_count})")
    } else {
        "Params".to_string()
    };
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut state.inspector_tab, InspectorTab::Transform, "Obj");
        ui.selectable_value(&mut state.inspector_tab, InspectorTab::Params, params_label);
        ui.selectable_value(&mut state.inspector_tab, InspectorTab::Modifiers, "Mods");
        ui.selectable_value(&mut state.inspector_tab, InspectorTab::Material, "Mat");
        ui.selectable_value(&mut state.inspector_tab, InspectorTab::Rig, "Rig");
        ui.selectable_value(&mut state.inspector_tab, InspectorTab::WorldPost, "World");
    });
    ui.separator();

    let sel = selected.first().copied().filter(|&i| i < doc.objects().len());
    egui::ScrollArea::vertical().show(ui, |ui| match state.inspector_tab {
        InspectorTab::Transform => {
            if param_count > 0 {
                egui::CollapsingHeader::new(format!("Parameters ({param_count})"))
                    .default_open(true)
                    .show(ui, |ui| {
                        show_params_controls(ui, state, doc, false);
                    });
                ui.add_space(4.0);
            }
            show_tab_transform(ui, doc, sel);
        }
        InspectorTab::Params => show_tab_params(ui, state, doc),
        InspectorTab::Modifiers => show_tab_modifiers(ui, state, doc, sel),
        InspectorTab::Material => show_tab_material(ui, doc, sel, open_nodes_cb),
        InspectorTab::Rig => show_tab_rig(ui, state, doc, sel),
        InspectorTab::WorldPost => show_tab_world_post(ui, state, doc),
    });
}

fn format_param_value(v: &Value) -> String {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(f) = n.as_f64() {
                format!("{f:.4}")
            } else {
                n.to_string()
            }
        }
        Value::Array(a) => {
            let parts: Vec<String> = a.iter().map(format_param_value).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::String(s) => format!("\"{s}\""),
        other => other.to_string(),
    }
}

fn show_tab_params(ui: &mut Ui, state: &mut PanelsState, doc: &mut SceneDoc) {
    ui.heading("Scene Parameters");
    ui.colored_label(
        theme::TEXT_MUTED,
        "Drag sliders to rebuild parametric scenes live. Formula (=) values are read-only.",
    );
    ui.add_space(4.0);
    show_params_controls(ui, state, doc, true);

    ui.separator();
    egui::CollapsingHeader::new("+ Add Parameter").default_open(false).show(ui, |ui| {
        egui::Grid::new("add_param_grid").num_columns(2).spacing([6.0, 4.0]).show(ui, |ui| {
            ui.label("Name");
            ui.add(egui::TextEdit::singleline(&mut state.new_param_name).hint_text("e.g. RADIUS").desired_width(140.0));
            ui.end_row();
            ui.label("Value");
            ui.add(egui::TextEdit::singleline(&mut state.new_param_value).hint_text("1.0, [1,2,3], or =R*2").desired_width(140.0));
            ui.end_row();
        });
        if ui.button("Add / Update").clicked() {
            let name = state.new_param_name.trim().to_string();
            let raw = state.new_param_value.trim();
            if name.is_empty() {
                state.param_error = Some("Parameter name cannot be empty.".into());
            } else {
                let parsed: Value = if raw.starts_with('=') {
                    Value::String(raw.to_string())
                } else if let Ok(v) = serde_json::from_str::<Value>(raw) {
                    v
                } else {
                    Value::String(raw.to_string())
                };
                let mut candidate = doc.root.clone();
                if !candidate.get("params").map(|v| v.is_object()).unwrap_or(false) {
                    candidate["params"] = json!({});
                }
                candidate["params"][&name] = parsed.clone();
                let eval_ok = candidate
                    .get("params")
                    .and_then(|v| v.as_object())
                    .map(crate::params::eval_params)
                    .transpose();
                match eval_ok {
                    Ok(_) => {
                        doc.add_param(&name, parsed);
                        state.new_param_name.clear();
                        state.param_error = None;
                    }
                    Err(e) => {
                        state.param_error = Some(format!("{e:#}"));
                    }
                }
            }
        }
        if let Some(err) = &state.param_error {
            ui.colored_label(theme::ERR_RED, err);
        }
    });
}

fn show_params_controls(ui: &mut Ui, state: &mut PanelsState, doc: &mut SceneDoc, allow_delete: bool) {
    use crate::params::{slider_range_for, ParamKind};
    let entries = doc.params_entries();
    if entries.is_empty() {
        ui.colored_label(theme::TEXT_MUTED, "No \"params\" block in this scene.");
        return;
    }

    let mut delete_key: Option<String> = None;
    let mut formulas: Vec<(String, String, Option<Value>, Option<String>)> = Vec::new();
    let mut others: Vec<(String, Value)> = Vec::new();

    for entry in entries {
        match entry.kind {
            ParamKind::Scalar { mut value, is_int } => {
                let range = *state
                    .param_drag_ranges
                    .entry(entry.name.clone())
                    .or_insert_with(|| slider_range_for(value, is_int));
                let mut push_undo = false;
                let mut changed = false;
                let mut dragging = false;
                ui.horizontal(|ui| {
                    ui.colored_label(theme::TEXT_PRIMARY, &entry.name);
                    let slider = if is_int {
                        egui::Slider::new(&mut value, range.0..=range.1)
                            .step_by(1.0)
                            .max_decimals(0)
                    } else {
                        egui::Slider::new(&mut value, range.0..=range.1).max_decimals(4)
                    };
                    let resp = ui.add(slider);
                    // one undo step per drag, and one per click or typed value (those change without a drag)
                    if resp.drag_started() || (resp.changed() && !resp.dragged()) {
                        push_undo = true;
                    }
                    if resp.dragged() {
                        dragging = true;
                    }
                    if resp.changed() {
                        changed = true;
                    }
                    if allow_delete && ui.small_button("✕").on_hover_text("Remove parameter").clicked() {
                        delete_key = Some(entry.name.clone());
                    }
                });
                // a drag's first frame may not move the value yet: still take its undo snapshot then
                if changed || push_undo {
                    doc.set_param_scalar(&entry.name, value, is_int, push_undo);
                }
                if !dragging {
                    // Refresh dynamic range once user stops dragging if value moved near/outside bounds
                    if value < range.0 || value > range.1 {
                        state
                            .param_drag_ranges
                            .insert(entry.name.clone(), slider_range_for(value, is_int));
                    }
                }
            }
            ParamKind::Vec { mut values } => {
                ui.horizontal(|ui| {
                    ui.colored_label(theme::TEXT_PRIMARY, &entry.name);
                    if allow_delete && ui.small_button("✕").on_hover_text("Remove parameter").clicked() {
                        delete_key = Some(entry.name.clone());
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    let axis_labels = [("X", theme::AXIS_X), ("Y", theme::AXIS_Y), ("Z", theme::AXIS_Z), ("W", theme::TEXT_MUTED)];
                    for (idx, val) in values.iter_mut().enumerate() {
                        if let Some((lbl, col)) = axis_labels.get(idx) {
                            ui.colored_label(*col, *lbl);
                        } else {
                            ui.colored_label(theme::TEXT_MUTED, format!("[{idx}]"));
                        }
                        let resp = ui.add(egui::DragValue::new(val).speed(0.05).max_decimals(4));
                        let push_undo = resp.drag_started() || (resp.changed() && !resp.dragged());
                        if resp.changed() || push_undo {
                            doc.set_param_vec_elem(&entry.name, idx, *val, push_undo);
                        }
                    }
                });
            }
            ParamKind::Formula { expr, evaluated, error } => {
                formulas.push((entry.name, expr, evaluated, error));
            }
            ParamKind::Other(val) => {
                others.push((entry.name, val));
            }
        }
    }

    if !formulas.is_empty() {
        ui.add_space(4.0);
        ui.colored_label(theme::TEXT_MUTED, "Computed (= formulas)");
        egui::Grid::new("formula_params_grid")
            .num_columns(3)
            .spacing([8.0, 3.0])
            .show(ui, |ui| {
                for (name, expr, evaluated, error) in formulas {
                    ui.colored_label(theme::ACCENT, &name).on_hover_text(&expr);
                    if let Some(err) = error {
                        ui.colored_label(theme::ERR_RED, "err").on_hover_text(err);
                    } else if let Some(val) = evaluated {
                        ui.monospace(format_param_value(&val));
                    } else {
                        ui.colored_label(theme::TEXT_MUTED, "—");
                    }
                    ui.colored_label(theme::TEXT_MUTED, &expr);
                    ui.end_row();
                }
            });
    }

    if !others.is_empty() {
        ui.add_space(4.0);
        for (name, val) in others {
            ui.horizontal(|ui| {
                ui.colored_label(theme::TEXT_MUTED, &name);
                ui.monospace(format_param_value(&val));
            });
        }
    }

    if let Some(k) = delete_key {
        state.param_drag_ranges.remove(&k);
        doc.remove_param(&k);
    }
}

fn show_tab_transform(ui: &mut Ui, doc: &mut SceneDoc, sel: Option<usize>) {
    let Some(idx) = sel else {
        ui.colored_label(theme::TEXT_MUTED, "Select an object in the viewport or Outliner.");
        return;
    };
    let mut loc = doc.object_loc(idx);
    let mut rot_deg = doc.object_rot(idx) * (180.0 / std::f32::consts::PI);
    let mut scale = doc.object_scale(idx);
    let mut name = doc.objects()[idx].get("name").and_then(|v| v.as_str()).unwrap_or("Obj").to_string();
    let kind = doc.objects()[idx].get("kind").and_then(|v| v.as_str()).unwrap_or("mesh").to_string();

    egui::Grid::new("obj_hdr_grid").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
        ui.colored_label(theme::TEXT_MUTED, "Name");
        if ui.add(egui::TextEdit::singleline(&mut name).desired_width(160.0)).changed() {
            doc.objects_mut()[idx]["name"] = json!(name);
            doc.mark_changed();
        }
        ui.end_row();
        ui.colored_label(theme::TEXT_MUTED, "Type");
        ui.label(format!("{kind}  (#{idx})"));
        ui.end_row();
    });
    ui.add_space(4.0);

    egui::CollapsingHeader::new("Transform").default_open(true).show(ui, |ui| {
        let mut tr_changed = false;
        tr_changed |= vec3_row_unit(ui, "Pos", &mut loc, 0.05, "m");
        tr_changed |= vec3_row_unit(ui, "Rot", &mut rot_deg, 1.0, "°");
        tr_changed |= vec3_row_unit(ui, "Esc", &mut scale, 0.02, "");
        if tr_changed {
            let rot_rad = rot_deg * (std::f32::consts::PI / 180.0);
            doc.set_object_transform(idx, loc, rot_rad, scale);
        }
    });

    if kind == "light" {
        egui::CollapsingHeader::new("Light").default_open(true).show(ui, |ui| {
            let o = &mut doc.objects_mut()[idx];
            let mut energy = o.get("energy").and_then(|v| v.as_f64()).unwrap_or(100.0) as f32;
            let mut size = o.get("size").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
            let mut shadow = o.get("shadow").and_then(|v| v.as_bool()).unwrap_or(true);
            let mut visible = o.get("visible").and_then(|v| v.as_bool()).unwrap_or(false);
            let mut grp = o.get("group").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let mut ch = false;
            egui::Grid::new("light_grid").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                ui.colored_label(theme::TEXT_MUTED, "Energy");
                ch |= ui.add(egui::DragValue::new(&mut energy).speed(2.0).range(0.0..=100000.0).suffix(" W")).changed();
                ui.end_row();
                ui.colored_label(theme::TEXT_MUTED, "Size");
                ch |= ui.add(egui::DragValue::new(&mut size).speed(0.05).range(0.001..=50.0).suffix(" m")).changed();
                ui.end_row();
                ui.colored_label(theme::TEXT_MUTED, "Group");
                ch |= ui.add(egui::TextEdit::singleline(&mut grp).desired_width(120.0)).changed();
                ui.end_row();
            });
            ch |= ui.checkbox(&mut shadow, "Cast shadow").changed();
            ch |= ui.checkbox(&mut visible, "Area visible to camera").changed();
            if ch {
                o["energy"] = json!(energy);
                o["size"] = json!(size);
                o["shadow"] = json!(shadow);
                o["visible"] = json!(visible);
                if grp.trim().is_empty() {
                    if let Some(m) = o.as_object_mut() { m.remove("group"); }
                } else {
                    o["group"] = json!(grp.trim());
                }
                doc.mark_changed();
            }
        });
    }

    egui::CollapsingHeader::new("Visibility & Light Linking").default_open(false).show(ui, |ui| {
        let o = &mut doc.objects_mut()[idx];
        if !o.get("vis").map(|v| v.is_object()).unwrap_or(false) {
            o["vis"] = json!({"cam": true, "shadow": true, "diffuse": true, "glossy": true, "holdout": false, "shadow_catcher": false});
        }
        let mut cam = o["vis"].get("cam").and_then(|v| v.as_bool()).unwrap_or(true);
        let mut sh = o["vis"].get("shadow").and_then(|v| v.as_bool()).unwrap_or(true);
        let mut dif = o["vis"].get("diffuse").and_then(|v| v.as_bool()).unwrap_or(true);
        let mut glo = o["vis"].get("glossy").and_then(|v| v.as_bool()).unwrap_or(true);
        let mut hold = o["vis"].get("holdout").and_then(|v| v.as_bool()).unwrap_or(false);
        let mut sc = o["vis"].get("shadow_catcher").and_then(|v| v.as_bool()).unwrap_or(false);
        let mut lg = o.get("light_group").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let mut ch = false;
        egui::Grid::new("vis_grid").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
            ch |= ui.checkbox(&mut cam, "Camera").changed();
            ch |= ui.checkbox(&mut sh, "Shadow").changed();
            ui.end_row();
            ch |= ui.checkbox(&mut dif, "Diffuse").changed();
            ch |= ui.checkbox(&mut glo, "Glossy").changed();
            ui.end_row();
            ch |= ui.checkbox(&mut hold, "Holdout").changed();
            ch |= ui.checkbox(&mut sc, "Shadow Catcher").changed();
            ui.end_row();
        });
        ui.horizontal(|ui| {
            ui.colored_label(theme::TEXT_MUTED, "Light Group");
            ch |= ui.add(egui::TextEdit::singleline(&mut lg).desired_width(115.0)).changed();
        });
        if ch {
            o["vis"] = json!({"cam": cam, "shadow": sh, "diffuse": dif, "glossy": glo, "holdout": hold, "shadow_catcher": sc});
            if lg.trim().is_empty() {
                if let Some(m) = o.as_object_mut() { m.remove("light_group"); }
            } else {
                o["light_group"] = json!(lg.trim());
            }
            doc.mark_changed();
        }
    });

    egui::CollapsingHeader::new("Physics (Rigid Body)").default_open(false).show(ui, |ui| {
        let has_rigid = doc.objects()[idx].get("rigid").map(|v| v.is_object()).unwrap_or(false);
        let mut rigid_on = has_rigid;
        if ui.checkbox(&mut rigid_on, "Enable rigid body").changed() {
            doc.push_undo();
            if rigid_on {
                doc.objects_mut()[idx]["rigid"] = json!({"type": "active", "bounce": 0.3, "friction": 0.5});
            } else if let Some(m) = doc.objects_mut()[idx].as_object_mut() {
                m.remove("rigid");
            }
            doc.mark_changed();
        }
        if rigid_on {
            let mut rtype = doc.objects()[idx]["rigid"].get("type").and_then(|v| v.as_str()).unwrap_or("active").to_string();
            egui::ComboBox::from_id_salt("rigid_type")
                .selected_text(&rtype)
                .show_ui(ui, |ui| {
                    for t in ["active", "passive", "kinematic"] {
                        if ui.selectable_value(&mut rtype, t.into(), t).changed() {
                            doc.objects_mut()[idx]["rigid"]["type"] = json!(t);
                            doc.mark_changed();
                        }
                    }
                });
        }
    });
}

fn show_tab_modifiers(ui: &mut Ui, state: &mut PanelsState, doc: &mut SceneDoc, sel: Option<usize>) {
    let Some(idx) = sel else {
        ui.colored_label(theme::TEXT_MUTED, "Select an object to edit modifiers.");
        return;
    };
    ui.horizontal(|ui| {
        state.new_mod_idx = state.new_mod_idx.min(ALL_MODIFIERS.len() - 1);
        egui::ComboBox::from_id_salt("add_mod_combo")
            .selected_text(ALL_MODIFIERS[state.new_mod_idx])
            .show_ui(ui, |ui| {
                for (i, m) in ALL_MODIFIERS.iter().enumerate() {
                    ui.selectable_value(&mut state.new_mod_idx, i, *m);
                }
            });
        if ui.button("+ Add").clicked() {
            doc.add_modifier(idx, ALL_MODIFIERS[state.new_mod_idx]);
        }
    });
    ui.separator();

    let n_mods = doc.objects()[idx].get("modifiers").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
    if n_mods == 0 {
        ui.colored_label(theme::TEXT_MUTED, "No modifiers on this object.");
        return;
    }

    let mut action: Option<(usize, &str)> = None;
    let mut edited = false;
    for mi in 0..n_mods {
        let mtype = doc.objects()[idx]["modifiers"][mi]
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("mod")
            .to_string();
        egui::CollapsingHeader::new(format!("#{mi} {mtype}"))
            .id_salt(("mod_hdr", idx, mi))
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if mi > 0 && ui.small_button("↑").clicked() {
                        action = Some((mi, "up"));
                    }
                    if mi + 1 < n_mods && ui.small_button("↓").clicked() {
                        action = Some((mi, "down"));
                    }
                    if ui.small_button("✕").clicked() {
                        action = Some((mi, "del"));
                    }
                });
                // Generic editing of the modifier's numeric/boolean fields
                if let Some(obj) = doc.objects_mut()[idx]["modifiers"][mi].as_object_mut() {
                    let keys: Vec<String> = obj.keys().filter(|k| k.as_str() != "type").cloned().collect();
                    for k in keys {
                        match &obj[&k] {
                            Value::Number(num) => {
                                if let Some(mut v) = num.as_f64() {
                                    ui.horizontal(|ui| {
                                        ui.label(&k);
                                        if ui.add(egui::DragValue::new(&mut v).speed(0.05)).changed() {
                                            obj.insert(k.clone(), json!(v));
                                            edited = true;
                                        }
                                    });
                                }
                            }
                            Value::Bool(b) => {
                                let mut bv = *b;
                                if ui.checkbox(&mut bv, &k).changed() {
                                    obj.insert(k.clone(), json!(bv));
                                    edited = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            });
    }
    if edited {
        doc.mark_changed();
    }
    if let Some((mi, act)) = action {
        match act {
            "up" => doc.move_modifier(idx, mi, mi - 1),
            "down" => doc.move_modifier(idx, mi, mi + 1),
            "del" => doc.remove_modifier(idx, mi),
            _ => {}
        }
    }
}

fn show_tab_material(ui: &mut Ui, doc: &mut SceneDoc, sel: Option<usize>, open_nodes_cb: &mut bool) {
    let mats: Vec<String> = doc
        .root
        .get("materials")
        .and_then(|m| m.as_object())
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    let mut cur_mat = sel
        .and_then(|i| doc.objects()[i].get("mat").and_then(|v| v.as_str()).map(|s| s.to_string()))
        .or_else(|| mats.first().cloned())
        .unwrap_or_else(|| "studio_clay".into());

    ui.horizontal(|ui| {
        ui.label("Material:");
        egui::ComboBox::from_id_salt("obj_mat_combo")
            .selected_text(&cur_mat)
            .show_ui(ui, |ui| {
                for m in &mats {
                    if ui.selectable_value(&mut cur_mat, m.clone(), m).changed() {
                        if let Some(i) = sel {
                            doc.objects_mut()[i]["mat"] = json!(m);
                            doc.mark_changed();
                        }
                    }
                }
            });
        if ui.button("+ New").clicked() {
            doc.push_undo();
            let nm = format!("mat_{}", mats.len());
            doc.root["materials"][&nm] = json!({"base": [0.6, 0.6, 0.62], "rough": 0.45, "metal": 0.0});
            if let Some(i) = sel {
                doc.objects_mut()[i]["mat"] = json!(&nm);
            }
            cur_mat = nm;
            doc.mark_changed();
        }
    });

    if ui.button("Open Node Editor (Shader)").clicked() {
        *open_nodes_cb = true;
    }
    ui.separator();

    if let Some(mat) = doc.root.get_mut("materials").and_then(|m| m.get_mut(&cur_mat)) {
        let mut base = crate::ui::state::arr3(mat.get("base"), [0.6, 0.6, 0.6]).to_array();
        let mut rough = mat.get("rough").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
        let mut metal = mat.get("metal").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let mut transm = mat.get("transm").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let mut ior = mat.get("ior").and_then(|v| v.as_f64()).unwrap_or(1.45) as f32;
        let mut coat = mat.get("coat").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let mut sheen = mat.get("sheen").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let mut sss = mat.get("sss").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let mut alpha = mat.get("alpha").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let mut emit_k = mat.get("emit_k").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let mut unlit = mat.get("unlit").and_then(|v| v.as_bool()).unwrap_or(false);

        let mut ch = false;
        ui.horizontal(|ui| {
            ui.label("Base color:");
            ch |= ui.color_edit_button_rgb(&mut base).changed();
        });
        ch |= slider_row(ui, "Rugosidade", &mut rough, 0.0..=1.0);
        ch |= slider_row(ui, "Metallic", &mut metal, 0.0..=1.0);
        ch |= slider_row(ui, "Transmission", &mut transm, 0.0..=1.0);
        ch |= slider_row(ui, "IOR", &mut ior, 1.0..=2.5);
        ch |= slider_row(ui, "Clearcoat", &mut coat, 0.0..=1.0);
        ch |= slider_row(ui, "Sheen", &mut sheen, 0.0..=1.0);
        ch |= slider_row(ui, "Subsurface", &mut sss, 0.0..=1.0);
        ch |= slider_row(ui, "Alfa", &mut alpha, 0.0..=1.0);
        ch |= slider_row(ui, "Emission", &mut emit_k, 0.0..=50.0);
        ch |= ui.checkbox(&mut unlit, "Unlit (no shading)").changed();

        if ch {
            mat["base"] = json!(base);
            mat["rough"] = json!(rough);
            mat["metal"] = json!(metal);
            mat["transm"] = json!(transm);
            mat["ior"] = json!(ior);
            mat["coat"] = json!(coat);
            mat["sheen"] = json!(sheen);
            mat["sss"] = json!(sss);
            mat["alpha"] = json!(alpha);
            mat["emit_k"] = json!(emit_k);
            mat["unlit"] = json!(unlit);
            doc.mark_changed();
        }
    }
}

fn show_tab_rig(ui: &mut Ui, state: &mut PanelsState, doc: &mut SceneDoc, sel: Option<usize>) {
    ui.label("Constraints (16 types)");
    if let Some(idx) = sel {
        ui.horizontal(|ui| {
            state.new_con_idx = state.new_con_idx.min(ALL_CONSTRAINTS.len() - 1);
            egui::ComboBox::from_id_salt("add_con_combo")
                .selected_text(ALL_CONSTRAINTS[state.new_con_idx])
                .show_ui(ui, |ui| {
                    for (i, c) in ALL_CONSTRAINTS.iter().enumerate() {
                        ui.selectable_value(&mut state.new_con_idx, i, *c);
                    }
                });
            if ui.button("+").clicked() {
                doc.add_constraint(idx, ALL_CONSTRAINTS[state.new_con_idx]);
            }
        });
        let n_con = doc.objects()[idx].get("constraints").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
        let mut del_c = None;
        for ci in 0..n_con {
            let ct = doc.objects()[idx]["constraints"][ci].get("type").and_then(|v| v.as_str()).unwrap_or("constraint").to_string();
            ui.horizontal(|ui| {
                ui.label(format!("#{ci} {ct}"));
                if ui.small_button("✕").clicked() {
                    del_c = Some(ci);
                }
            });
        }
        if let Some(ci) = del_c {
            doc.push_undo();
            if let Some(arr) = doc.objects_mut()[idx].get_mut("constraints").and_then(|v| v.as_array_mut()) {
                arr.remove(ci);
                doc.mark_changed();
            }
        }
    }

    ui.separator();
    ui.label("Drivers (math expression)");
    ui.horizontal(|ui| {
        ui.label("Target:");
        ui.text_edit_singleline(&mut state.new_driver_target);
    });
    ui.horizontal(|ui| {
        ui.label("Expr:");
        ui.text_edit_singleline(&mut state.new_driver_expr);
    });
    if ui.button("+ Add Driver").clicked() {
        match crate::drivers::parse_expr(&state.new_driver_expr) {
            Ok(_) => {
                doc.push_undo();
                if !doc.root.get("drivers").map(|v| v.is_array()).unwrap_or(false) {
                    doc.root["drivers"] = json!([]);
                }
                doc.root["drivers"].as_array_mut().unwrap().push(json!({
                    "target": state.new_driver_target,
                    "expr": state.new_driver_expr
                }));
                state.driver_error = None;
                doc.mark_changed();
            }
            Err(e) => state.driver_error = Some(format!("Expression error: {e}")),
        }
    }
    if let Some(err) = &state.driver_error {
        ui.colored_label(theme::ERR_RED, err);
    }
}

fn show_tab_world_post(ui: &mut Ui, state: &mut PanelsState, doc: &mut SceneDoc) {
    ui.label("Engine & Post-processing");
    if !doc.root.get("post").map(|v| v.is_object()).unwrap_or(false) {
        doc.root["post"] = json!({});
    }
    let post = &mut doc.root["post"];
    let mut engine = post.get("engine").and_then(|v| v.as_str()).unwrap_or("raster").to_string();
    let mut look = post.get("look").and_then(|v| v.as_str()).unwrap_or("agx").to_string();
    let mut samples = post.get("samples").and_then(|v| v.as_u64()).unwrap_or(32) as u32;
    let mut max_bounces = post.get("max_bounces").and_then(|v| v.as_u64()).unwrap_or(8) as u32;
    let mut bloom = post.get("bloom").and_then(|v| v.as_f64()).unwrap_or(0.04) as f32;
    let mut outline = post.get("outline").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let mut denoise = post.get("denoise").and_then(|v| v.as_bool()).unwrap_or(true);
    let mut denoise_passes = post.get("denoise_passes").and_then(|v| v.as_u64()).unwrap_or(5) as u32;
    let mut caustics = post.get("caustics").and_then(|v| v.as_bool()).unwrap_or(false);
    let mut noise_th = post.get("noise_threshold").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let mut time_lim = post.get("time_limit").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let mut transparent = post.get("transparent").and_then(|v| v.as_bool()).unwrap_or(false);

    let mut ch = false;
    egui::ComboBox::from_label("Engine")
        .selected_text(&engine)
        .show_ui(ui, |ui| {
            ch |= ui.selectable_value(&mut engine, "raster".into(), "raster").changed();
            ch |= ui.selectable_value(&mut engine, "path".into(), "path").changed();
        });
    egui::ComboBox::from_label("Look")
        .selected_text(&look)
        .show_ui(ui, |ui| {
            for l in ["agx", "punchy", "high_contrast", "standard"] {
                ch |= ui.selectable_value(&mut look, l.into(), l).changed();
            }
        });
    ui.horizontal(|ui| {
        ui.label("Samples:");
        ch |= ui.add(egui::DragValue::new(&mut samples).range(1..=2048)).changed();
        ui.label("Bounces:");
        ch |= ui.add(egui::DragValue::new(&mut max_bounces).range(0..=32)).changed();
    });
    ch |= slider_row(ui, "Bloom", &mut bloom, 0.0..=1.0);
    ch |= slider_row(ui, "Outline", &mut outline, 0.0..=1.0);
    ch |= ui.checkbox(&mut denoise, "Denoiser à-trous").changed();
    ui.horizontal(|ui| {
        ui.label("DN passes:");
        ch |= ui.add(egui::DragValue::new(&mut denoise_passes).range(1..=5)).changed();
    });
    ch |= ui.checkbox(&mut caustics, "Caustics").changed();
    ch |= ui.checkbox(&mut transparent, "Transparent background").changed();
    ch |= slider_row(ui, "Noise Th.", &mut noise_th, 0.0..=0.5);
    ch |= slider_row(ui, "Time Limit (s)", &mut time_lim, 0.0..=60.0);

    if ch {
        post["engine"] = json!(engine);
        post["look"] = json!(look);
        post["samples"] = json!(samples);
        post["max_bounces"] = json!(max_bounces);
        post["bloom"] = json!(bloom);
        post["outline"] = json!(outline);
        post["denoise"] = json!(denoise);
        post["denoise_passes"] = json!(denoise_passes);
        post["caustics"] = json!(caustics);
        post["noise_threshold"] = json!(noise_th);
        post["time_limit"] = json!(time_lim);
        post["transparent"] = json!(transparent);
        doc.mark_changed();
    }

    // Passes AOV
    ui.separator();
    ui.label("Viewport AOV pass:");
    egui::ComboBox::from_id_salt("aov_view_pick")
        .selected_text(&state.aov_view)
        .show_ui(ui, |ui| {
            for a in ALL_AOVS {
                ui.selectable_value(&mut state.aov_view, (*a).into(), *a);
            }
        });

    // Compositor float RGBA
    ui.separator();
    ui.label("Compositor (float RGBA)");
    ui.horizontal(|ui| {
        state.new_comp_idx = state.new_comp_idx.min(ALL_COMPOSITOR_NODES.len() - 1);
        egui::ComboBox::from_id_salt("add_comp_combo")
            .selected_text(ALL_COMPOSITOR_NODES[state.new_comp_idx])
            .show_ui(ui, |ui| {
                for (i, c) in ALL_COMPOSITOR_NODES.iter().enumerate() {
                    ui.selectable_value(&mut state.new_comp_idx, i, *c);
                }
            });
        if ui.button("+").clicked() {
            doc.add_compositor_node(ALL_COMPOSITOR_NODES[state.new_comp_idx]);
        }
    });
    let n_comp = doc.root.get("compositor").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
    let mut del_cp = None;
    for ci in 0..n_comp {
        let ct = doc.root["compositor"][ci].get("type").and_then(|v| v.as_str()).unwrap_or("node").to_string();
        ui.horizontal(|ui| {
            ui.label(format!("#{ci} {ct}"));
            if ui.small_button("✕").clicked() {
                del_cp = Some(ci);
            }
        });
    }
    if let Some(ci) = del_cp {
        doc.push_undo();
        if let Some(arr) = doc.root.get_mut("compositor").and_then(|v| v.as_array_mut()) {
            arr.remove(ci);
            doc.mark_changed();
        }
    }
}

/// Quick `Shift+A` menu and `Cmd/Ctrl+K` Command Palette.
pub fn show_quick_menus(
    ctx: &egui::Context,
    state: &mut PanelsState,
    doc: &mut SceneDoc,
    selected: &mut Vec<usize>,
) {
    if state.show_add_menu {
        let mut open = state.show_add_menu;
        egui::Window::new("Add Object (Shift+A)")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                let presets = [
                    ("Cube", "box"), ("Plane", "plane"), ("Sphere", "sphere"),
                    ("Cylinder", "cyl"), ("Cone", "cone"), ("3D Text", "text"),
                    ("Bézier Curve", "curve"), ("Point Light", "light_point"),
                    ("Area Light", "light_area"), ("Spot Light", "light_spot"),
                    ("Sun Light", "light_sun"), ("Fog Volume", "fog"),
                    ("Particles", "particles"), ("Hair", "hair"),
                    ("Grass", "grass"), ("Empty", "empty"),
                ];
                egui::Grid::new("add_obj_grid").num_columns(2).show(ui, |ui| {
                    for (i, (lbl, key)) in presets.iter().enumerate() {
                        if ui.button(*lbl).clicked() {
                            let idx = doc.add_object(key);
                            *selected = vec![idx];
                            state.show_add_menu = false;
                        }
                        if i % 2 == 1 {
                            ui.end_row();
                        }
                    }
                });
            });
        state.show_add_menu = open && state.show_add_menu;
    }

    if state.show_cmd_palette {
        let mut open = state.show_cmd_palette;
        egui::Window::new("Command Palette (Ctrl/Cmd+K)")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_TOP, egui::Vec2::new(0.0, 60.0))
            .show(ctx, |ui| {
                ui.add(egui::TextEdit::singleline(&mut state.cmd_query).hint_text("Search action, primitive or modifier..."));
                let q = state.cmd_query.to_ascii_lowercase();
                egui::ScrollArea::vertical().max_height(240.0).show(ui, |ui| {
                    for (lbl, key) in [("Add Cube", "box"), ("Add Sphere", "sphere"), ("Add Area Light", "light_area"), ("Add Curve", "curve"), ("Add Particles", "particles"), ("Add Hair", "hair")] {
                        if q.is_empty() || lbl.to_ascii_lowercase().contains(&q) {
                            if ui.selectable_label(false, lbl).clicked() {
                                let idx = doc.add_object(key);
                                *selected = vec![idx];
                                state.show_cmd_palette = false;
                            }
                        }
                    }
                    if let Some(&obj_i) = selected.first() {
                        for m in ALL_MODIFIERS {
                            let lbl = format!("Modifier: {m}");
                            if q.is_empty() || lbl.to_ascii_lowercase().contains(&q) {
                                if ui.selectable_label(false, &lbl).clicked() {
                                    doc.add_modifier(obj_i, m);
                                    state.show_cmd_palette = false;
                                }
                            }
                        }
                    }
                });
            });
        state.show_cmd_palette = open && state.show_cmd_palette;
    }
}

fn vec3_row_unit(ui: &mut Ui, label: &str, v: &mut glam::Vec3, speed: f32, unit: &str) -> bool {
    let mut ch = false;
    ui.horizontal(|ui| {
        ui.colored_label(theme::TEXT_MUTED, format!("{label:<3}"));
        ui.colored_label(theme::AXIS_X, "X");
        ch |= ui.add(egui::DragValue::new(&mut v.x).speed(speed).suffix(unit)).changed();
        ui.colored_label(theme::AXIS_Y, "Y");
        ch |= ui.add(egui::DragValue::new(&mut v.y).speed(speed).suffix(unit)).changed();
        ui.colored_label(theme::AXIS_Z, "Z");
        ch |= ui.add(egui::DragValue::new(&mut v.z).speed(speed).suffix(unit)).changed();
    });
    ch
}

fn slider_row(ui: &mut Ui, label: &str, v: &mut f32, range: std::ops::RangeInclusive<f32>) -> bool {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(egui::Slider::new(v, range))
    })
    .inner
    .changed()
}
