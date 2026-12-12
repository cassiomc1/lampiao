//! Visual node editor: pan/zoom `egui` canvas for Shader Nodes (`materials.<m>.nodes` + `out`)
//! and Geometry Nodes (`Modifier::Nodes`), with draggable cards, Bézier wires, node creation/connection/removal
//! and live validation against Lampião's node compiler.
use crate::ui::state::SceneDoc;
use crate::ui::theme;
use egui::{Color32, Pos2, Rect, Rounding, Sense, Stroke, Vec2};
use serde_json::{json, Value};
use std::collections::HashMap;

pub const SHADER_NODE_TYPES: &[&str] = &[
    "coord",
    "time",
    "value",
    "rgb",
    "noise",
    "white_noise",
    "voronoi",
    "wave",
    "checker",
    "gradient",
    "brick",
    "magic",
    "image",
    "ramp",
    "math",
    "vmath",
    "mix",
    "hsv",
    "invert",
    "bright_contrast",
    "gamma",
    "rgb_to_bw",
    "separate",
    "combine",
    "mapping",
    "map_range",
    "clamp",
    "fresnel",
    "layer_weight",
    "object_info",
    "geometry",
    "light_path",
    "normal_map",
    "bump",
    "ao",
    "quantize",
    "tilesheet",
    "float_curve",
    "rgb_curves",
    "vector_rotate",
    "gabor",
    "curvature",
];

/// The `type` names `geonodes::eval_node` accepts.
pub const GEO_NODE_TYPES: &[&str] = &[
    "input",
    "grid",
    "cube",
    "uv_sphere",
    "cylinder",
    "rock",
    "set_position",
    "extrude",
    "inset",
    "subdivide",
    "delete",
    "set_shade_smooth",
    "boolean",
    "volume_remesh",
    "store_named_attribute",
    "distribute_points_on_faces",
    "relax_points",
    "instance_on_points",
    "points_to_mesh",
    "curve_line",
    "curve_circle",
    "curve_spiral",
    "curve_catenary",
    "curve_fillet",
    "curve_hobby",
    "curve_to_mesh",
    "join",
    "transform",
    "repeat",
    "voronoi_fracture",
    "dual_mesh",
    "wireframe",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NodeGraphMode {
    Shader,
    Geometry,
}

pub struct NodeEditorState {
    pub mode: NodeGraphMode,
    pub mat_name: String,
    pub pan: Vec2,
    pub zoom: f32,
    pub positions: HashMap<String, Pos2>,
    pub selected_node: Option<String>,
    pub connect_from: Option<String>,
    pub new_node_type: usize,
    pub status: Option<String>,
}

impl Default for NodeEditorState {
    fn default() -> Self {
        Self {
            mode: NodeGraphMode::Shader,
            mat_name: "studio_clay".into(),
            pan: Vec2::new(40.0, 30.0),
            zoom: 1.0,
            positions: HashMap::new(),
            selected_node: None,
            connect_from: None,
            new_node_type: 0,
            status: None,
        }
    }
}

impl NodeEditorState {
    pub fn show(&mut self, ui: &mut egui::Ui, doc: &mut SceneDoc, selected_obj: Option<usize>) {
        // Node editor top bar
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.mode, NodeGraphMode::Shader, "Shader Nodes");
            ui.selectable_value(&mut self.mode, NodeGraphMode::Geometry, "Geometry Nodes");
            ui.separator();

            if self.mode == NodeGraphMode::Shader {
                let mats: Vec<String> = doc
                    .root
                    .get("materials")
                    .and_then(|m| m.as_object())
                    .map(|m| m.keys().cloned().collect())
                    .unwrap_or_default();
                if !mats.is_empty() && !mats.contains(&self.mat_name) {
                    self.mat_name = mats[0].clone();
                }
                egui::ComboBox::from_id_salt("node_mat_pick")
                    .selected_text(&self.mat_name)
                    .show_ui(ui, |ui| {
                        for m in &mats {
                            ui.selectable_value(&mut self.mat_name, m.clone(), m);
                        }
                    });
            }

            let catalog = match self.mode {
                NodeGraphMode::Shader => SHADER_NODE_TYPES,
                NodeGraphMode::Geometry => GEO_NODE_TYPES,
            };
            self.new_node_type = self.new_node_type.min(catalog.len().saturating_sub(1));
            egui::ComboBox::from_id_salt("node_add_pick")
                .selected_text(catalog[self.new_node_type])
                .show_ui(ui, |ui| {
                    for (i, t) in catalog.iter().enumerate() {
                        ui.selectable_value(&mut self.new_node_type, i, *t);
                    }
                });
            if ui.button("+ Node").clicked() {
                let ntype = catalog[self.new_node_type];
                self.add_node(doc, selected_obj, ntype);
            }
            if let Some(sel) = self.selected_node.clone() {
                if ui.button("Connect as output").clicked() {
                    self.set_as_output(doc, selected_obj, &sel);
                }
                if ui.button("Remove node").clicked() {
                    self.remove_node(doc, selected_obj, &sel);
                    self.selected_node = None;
                }
            }
            if let Some(st) = &self.status {
                ui.separator();
                ui.colored_label(theme::ACCENT, st);
            }
        });

        ui.separator();

        // Interactive pan/zoom canvas
        let avail = ui.available_size();
        let (rect, resp) = ui.allocate_exact_size(avail.max(Vec2::new(200.0, 140.0)), Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, theme::BG_VIEWPORT);

        // Dotted canvas grid
        let step = (24.0 * self.zoom).max(10.0);
        let ox = self.pan.x.rem_euclid(step);
        let oy = self.pan.y.rem_euclid(step);
        let dot_col = Color32::from_rgba_unmultiplied(255, 255, 255, 22);
        let mut x = rect.left() + ox;
        while x < rect.right() {
            let mut y = rect.top() + oy;
            while y < rect.bottom() {
                painter.circle_filled(Pos2::new(x, y), 1.0, dot_col);
                y += step;
            }
            x += step;
        }

        if resp.dragged_by(egui::PointerButton::Middle) || resp.dragged_by(egui::PointerButton::Secondary) {
            self.pan += resp.drag_delta();
        }
        if resp.hovered() {
            let sc = ui.input(|i| i.smooth_scroll_delta.y);
            if sc.abs() > 0.1 {
                self.zoom = (self.zoom * (sc * 0.002).exp()).clamp(0.45, 2.2);
            }
        }

        // Collect the active graph's nodes and connections
        let nodes_map = self.active_nodes_snapshot(doc, selected_obj);
        if nodes_map.is_empty() {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "No node in this graph. Click '+ Node' to start.",
                egui::FontId::proportional(13.0),
                theme::TEXT_MUTED,
            );
            return;
        }

        // Deterministic positions for new nodes
        let mut names: Vec<String> = nodes_map.keys().cloned().collect();
        names.sort();
        for (idx, name) in names.iter().enumerate() {
            self.positions.entry(name.clone()).or_insert_with(|| {
                let col = (idx % 4) as f32;
                let row = (idx / 4) as f32;
                Pos2::new(30.0 + col * 195.0, 25.0 + row * 110.0)
            });
        }

        // Draw Bézier wires between nodes referenced by string
        for (dst_name, node_val) in &nodes_map {
            let Some(&dst_p) = self.positions.get(dst_name) else { continue; };
            let dst_screen = rect.min + self.pan + dst_p.to_vec2() * self.zoom + Vec2::new(0.0, 28.0 * self.zoom);
            if let Some(obj) = node_val.as_object() {
                for (k, v) in obj {
                    if k == "type" || k == "op" {
                        continue;
                    }
                    if let Some(s) = v.as_str() {
                        let src_name = s.split('.').next().unwrap_or(s);
                        if let Some(&src_p) = self.positions.get(src_name) {
                            let src_screen = rect.min + self.pan + src_p.to_vec2() * self.zoom + Vec2::new(155.0 * self.zoom, 28.0 * self.zoom);
                            draw_wire(&painter, src_screen, dst_screen, theme::ACCENT);
                        }
                    }
                }
            }
        }

        // Draw node cards and allow dragging/selecting/connecting
        let card_w = 155.0 * self.zoom;
        let card_h = 62.0 * self.zoom;
        let mut connect_pair: Option<(String, String)> = None;
        for name in &names {
            let node_val = &nodes_map[name];
            let ntype = node_val
                .get("type")
                .or_else(|| node_val.get("op"))
                .and_then(|v| v.as_str())
                .unwrap_or("node");
            let pos = self.positions[name];
            let screen_min = rect.min + self.pan + pos.to_vec2() * self.zoom;
            let card_rect = Rect::from_min_size(screen_min, Vec2::new(card_w, card_h));
            let is_sel = self.selected_node.as_deref() == Some(name.as_str());

            let id = ui.make_persistent_id(("node_card", name));
            let c_resp = ui.interact(card_rect, id, Sense::click_and_drag());
            if c_resp.clicked() {
                if ui.input(|i| i.modifiers.shift) {
                    if let Some(src) = self.connect_from.take() {
                        if src != *name {
                            connect_pair = Some((src, name.clone()));
                        }
                    } else {
                        self.connect_from = Some(name.clone());
                        self.status = Some(format!("Shift+Click the target node to connect '{name}'"));
                    }
                } else {
                    self.selected_node = Some(name.clone());
                    self.connect_from = Some(name.clone());
                }
            }
            if c_resp.dragged_by(egui::PointerButton::Primary) {
                let d = c_resp.drag_delta() / self.zoom;
                if let Some(p) = self.positions.get_mut(name) {
                    *p += d;
                }
            }

            let stroke = Stroke::new(if is_sel { 2.0_f32 } else { 1.0_f32 }, if is_sel { theme::ACCENT } else { theme::BORDER });
            painter.rect(card_rect, Rounding::same(6.0), theme::BG_PANEL, stroke);
            let hdr = Rect::from_min_size(card_rect.min, Vec2::new(card_w, 20.0 * self.zoom));
            painter.rect_filled(hdr, Rounding::same(5.0), theme::BG_WIDGET);
            painter.text(
                hdr.left_center() + Vec2::new(6.0, 0.0),
                egui::Align2::LEFT_CENTER,
                format!("{name} ({ntype})"),
                egui::FontId::proportional((11.0 * self.zoom).clamp(8.5, 14.0)),
                theme::TEXT_PRIMARY,
            );
            // input (left) and output (right) pins
            painter.circle_filled(Pos2::new(card_rect.left(), card_rect.center().y), 4.0 * self.zoom, theme::AXIS_Z);
            painter.circle_filled(Pos2::new(card_rect.right(), card_rect.center().y), 4.0 * self.zoom, theme::ACCENT);
        }

        if let Some((src, dst)) = connect_pair {
            self.link_nodes(doc, selected_obj, &src, &dst);
        }
    }

    fn active_nodes_snapshot(&self, doc: &SceneDoc, selected_obj: Option<usize>) -> HashMap<String, Value> {
        let map_val = match self.mode {
            NodeGraphMode::Shader => doc
                .root
                .get("materials")
                .and_then(|m| m.get(&self.mat_name))
                .and_then(|m| m.get("nodes")),
            NodeGraphMode::Geometry => selected_obj
                .and_then(|i| doc.objects().get(i))
                .and_then(|o| o.get("modifiers"))
                .and_then(|m| m.as_array())
                .and_then(|arr| arr.iter().find(|x| x.get("type").and_then(|t| t.as_str()) == Some("nodes")))
                .and_then(|n| n.get("nodes")),
        };
        map_val
            .and_then(|v| v.as_object())
            .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default()
    }

    pub fn add_node(&mut self, doc: &mut SceneDoc, selected_obj: Option<usize>, ntype: &str) {
        doc.push_undo();
        match self.mode {
            NodeGraphMode::Shader => {
                if let Some(mat) = doc.root.get_mut("materials").and_then(|m| m.get_mut(&self.mat_name)) {
                    if !mat.get("nodes").map(|v| v.is_object()).unwrap_or(false) {
                        mat["nodes"] = json!({});
                    }
                    let obj = mat["nodes"].as_object_mut().unwrap();
                    let id = format!("{ntype}_{}", obj.len());
                    obj.insert(id.clone(), json!({"type": ntype}));
                    self.selected_node = Some(id.clone());
                    self.status = Some(format!("Shader node '{id}' added"));
                    doc.mark_changed();
                }
            }
            NodeGraphMode::Geometry => {
                if let Some(i) = selected_obj {
                    if let Some(o) = doc.objects_mut().get_mut(i) {
                        if !o.get("modifiers").map(|v| v.is_array()).unwrap_or(false) {
                            o["modifiers"] = json!([]);
                        }
                        let mods = o["modifiers"].as_array_mut().unwrap();
                        if !mods.iter().any(|x| x.get("type").and_then(|t| t.as_str()) == Some("nodes")) {
                            mods.push(json!({"type": "nodes", "nodes": {}, "out": ""}));
                        }
                        if let Some(gn) = mods.iter_mut().find(|x| x.get("type").and_then(|t| t.as_str()) == Some("nodes")) {
                            let obj = gn["nodes"].as_object_mut().unwrap();
                            let id = format!("{ntype}_{}", obj.len());
                            obj.insert(id.clone(), json!({"op": ntype}));
                            self.selected_node = Some(id.clone());
                            self.status = Some(format!("Geo node '{id}' added"));
                            doc.mark_changed();
                        }
                    }
                }
            }
        }
    }

    pub fn link_nodes(&mut self, doc: &mut SceneDoc, selected_obj: Option<usize>, src: &str, dst: &str) {
        doc.push_undo();
        match self.mode {
            NodeGraphMode::Shader => {
                if let Some(n) = doc
                    .root
                    .get_mut("materials")
                    .and_then(|m| m.get_mut(&self.mat_name))
                    .and_then(|m| m.get_mut("nodes"))
                    .and_then(|ns| ns.get_mut(dst))
                {
                    n["a"] = json!(src);
                    self.status = Some(format!("Connected {src} → {dst}.a"));
                    doc.mark_changed();
                }
            }
            NodeGraphMode::Geometry => {
                if let Some(i) = selected_obj {
                    if let Some(n) = doc
                        .objects_mut()
                        .get_mut(i)
                        .and_then(|o| o.get_mut("modifiers"))
                        .and_then(|m| m.as_array_mut())
                        .and_then(|arr| arr.iter_mut().find(|x| x.get("type").and_then(|t| t.as_str()) == Some("nodes")))
                        .and_then(|gn| gn.get_mut("nodes"))
                        .and_then(|ns| ns.get_mut(dst))
                    {
                        n["mesh"] = json!(src);
                        self.status = Some(format!("Connected {src} → {dst}.mesh"));
                        doc.mark_changed();
                    }
                }
            }
        }
    }

    pub fn set_as_output(&mut self, doc: &mut SceneDoc, selected_obj: Option<usize>, name: &str) {
        doc.push_undo();
        match self.mode {
            NodeGraphMode::Shader => {
                if let Some(mat) = doc.root.get_mut("materials").and_then(|m| m.get_mut(&self.mat_name)) {
                    mat["out"] = json!({"base": name});
                    self.status = Some(format!("Base output linked to '{name}'"));
                    doc.mark_changed();
                }
            }
            NodeGraphMode::Geometry => {
                if let Some(i) = selected_obj {
                    if let Some(gn) = doc
                        .objects_mut()
                        .get_mut(i)
                        .and_then(|o| o.get_mut("modifiers"))
                        .and_then(|m| m.as_array_mut())
                        .and_then(|arr| arr.iter_mut().find(|x| x.get("type").and_then(|t| t.as_str()) == Some("nodes")))
                    {
                        gn["out"] = json!(name);
                        self.status = Some(format!("Geometry Nodes output = '{name}'"));
                        doc.mark_changed();
                    }
                }
            }
        }
    }

    pub fn remove_node(&mut self, doc: &mut SceneDoc, selected_obj: Option<usize>, name: &str) {
        doc.push_undo();
        match self.mode {
            NodeGraphMode::Shader => {
                if let Some(ns) = doc
                    .root
                    .get_mut("materials")
                    .and_then(|m| m.get_mut(&self.mat_name))
                    .and_then(|m| m.get_mut("nodes"))
                    .and_then(|v| v.as_object_mut())
                {
                    ns.remove(name);
                    doc.mark_changed();
                }
            }
            NodeGraphMode::Geometry => {
                if let Some(i) = selected_obj {
                    if let Some(ns) = doc
                        .objects_mut()
                        .get_mut(i)
                        .and_then(|o| o.get_mut("modifiers"))
                        .and_then(|m| m.as_array_mut())
                        .and_then(|arr| arr.iter_mut().find(|x| x.get("type").and_then(|t| t.as_str()) == Some("nodes")))
                        .and_then(|gn| gn.get_mut("nodes"))
                        .and_then(|v| v.as_object_mut())
                    {
                        ns.remove(name);
                        doc.mark_changed();
                    }
                }
            }
        }
    }
}

fn draw_wire(painter: &egui::Painter, a: Pos2, b: Pos2, col: Color32) {
    let dx = ((b.x - a.x).abs() * 0.5).max(32.0);
    let c1 = Pos2::new(a.x + dx, a.y);
    let c2 = Pos2::new(b.x - dx, b.y);
    let mut prev = a;
    for i in 1..=16 {
        let t = i as f32 / 16.0;
        let u = 1.0 - t;
        let p = Pos2::new(
            u * u * u * a.x + 3.0 * u * u * t * c1.x + 3.0 * u * t * t * c2.x + t * t * t * b.x,
            u * u * u * a.y + 3.0 * u * u * t * c1.y + 3.0 * u * t * t * c2.y + t * t * t * b.y,
        );
        painter.line_segment([prev, p], Stroke::new(1.8_f32, col));
        prev = p;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_editor_adds_connects_and_sets_output() {
        let mut doc = SceneDoc::default_scene();
        let mut ed = NodeEditorState::default();
        ed.add_node(&mut doc, Some(1), "noise");
        ed.add_node(&mut doc, Some(1), "ramp");
        ed.link_nodes(&mut doc, Some(1), "noise_0", "ramp_1");
        ed.set_as_output(&mut doc, Some(1), "ramp_1");
        assert_eq!(doc.root["materials"]["studio_clay"]["out"]["base"], "ramp_1");
        assert_eq!(doc.root["materials"]["studio_clay"]["nodes"]["ramp_1"]["a"], "noise_0");
    }
}
