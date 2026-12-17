//! Lampião's minimalist dark-theme GUI (`lampiao ui [scene.json]`).
//! Built in pure Rust with `winit 0.30` + `egui 0.30` + `egui-wgpu 0.30` on `wgpu 23`.
mod dock;
mod edit_mesh;
mod node_editor;
mod panels;
mod prefs;
mod state;
mod theme;
mod viewport;

use crate::scene::{Cam, Frame, Proj};
use crate::ui::dock::DockState;
use crate::ui::edit_mesh::{MeshEditSession, SubSelMode};
use crate::ui::panels::PanelsState;
use crate::ui::prefs::{PreviewQuality, UiPrefs};
use crate::ui::state::SceneDoc;
use crate::ui::viewport::{
    composite_selection_outline, compute_modal_transform, draw_agent_presence_and_pins, draw_gizmo,
    draw_grid_overlay, draw_nav_gizmo, draw_object_markers, pick_object_by_id, pick_object_fallback,
    write_selection_scope, AxisConstraint, EditMode, MarkupState, ModalTransform, OrbitCam, ShadingMode, TransformOp,
};
use glam::Vec3;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

/// Entry point of the `lampiao ui [scene.json]` subcommand.
pub fn run(scene_path: Option<PathBuf>) -> anyhow::Result<()> {
    let doc = match scene_path {
        Some(ref p) => SceneDoc::load_file(p)?,
        None => SceneDoc::default_scene(),
    };
    let event_loop = EventLoop::new()?;
    let mut app = App::new(doc);
    event_loop.run_app(&mut app)?;
    Ok(())
}

struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

struct App {
    gfx: Option<Gfx>,
    doc: SceneDoc,
    world: Option<crate::world::World>,
    loaded_version: u64,
    loaded_transform_version: u64,
    cam: OrbitCam,
    shading: ShadingMode,
    edit_mode: EditMode,
    gizmo_op: TransformOp,
    selected: Vec<usize>,
    modal: Option<ModalTransform>,
    mesh_edit: Option<MeshEditSession>,
    panels: PanelsState,
    dock: DockState,
    prefs: UiPrefs,
    fullscreen_vp: bool,
    /// note being written (C): text, frame, object
    note: Option<(String, i64, Option<usize>)>,
    /// freehand visual markup mode over the viewport (M)
    markup: MarkupState,
    vp_tex: Option<egui::TextureHandle>,
    vp_rgba_base: Vec<u8>,
    vp_obj_ids: Vec<u16>,
    vp_size: (u32, u32),
    vp_dirty: bool,
    outline_dirty: bool,
    is_interacting: bool,
    was_interacting: bool,
    gpu_label: String,
    last_frame_time: Instant,
    fps_smooth: f32,
    last_hot_check: Instant,
}

impl App {
    fn new(doc: SceneDoc) -> Self {
        let prefs = UiPrefs::load();
        let mut panels = PanelsState::default();
        panels.show_outliner = prefs.show_outliner;
        panels.show_inspector = prefs.show_inspector;
        panels.show_dock = prefs.show_dock;
        Self {
            gfx: None,
            doc,
            world: None,
            loaded_version: 0,
            loaded_transform_version: 0,
            cam: OrbitCam::default(),
            shading: ShadingMode::Raster,
            edit_mode: EditMode::Object,
            gizmo_op: TransformOp::Move,
            selected: vec![1],
            modal: None,
            mesh_edit: None,
            panels,
            dock: DockState::default(),
            prefs,
            fullscreen_vp: false,
            note: None,
            markup: MarkupState::default(),
            vp_tex: None,
            vp_rgba_base: Vec::new(),
            vp_obj_ids: Vec::new(),
            vp_size: (640, 400),
            vp_dirty: true,
            outline_dirty: false,
            is_interacting: false,
            was_interacting: false,
            gpu_label: "wgpu".into(),
            last_frame_time: Instant::now(),
            fps_smooth: 60.0,
            last_hot_check: Instant::now(),
        }
    }

    fn save_prefs(&mut self) {
        self.prefs.show_outliner = self.panels.show_outliner;
        self.prefs.show_inspector = self.panels.show_inspector;
        self.prefs.show_dock = self.panels.show_dock;
        self.prefs.save();
    }

    fn init_gfx(&mut self, event_loop: &ActiveEventLoop) -> anyhow::Result<()> {
        let attrs = Window::default_attributes()
            .with_title("Lampião — 3D Studio")
            .with_inner_size(LogicalSize::new(1440.0, 900.0))
            .with_maximized(true);
        let window = Arc::new(event_loop.create_window(attrs)?);
        window.set_maximized(true);
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| anyhow::anyhow!("no compatible GPU adapter found"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default(), None))?;
        let sz = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let fmt = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: fmt,
            width: sz.width.max(1),
            height: sz.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let egui_ctx = egui::Context::default();
        theme::apply(&egui_ctx);
        egui_ctx.set_zoom_factor(self.prefs.ui_scale.clamp(0.85, 1.5));
        let info = adapter.get_info();
        self.gpu_label = format!("{} ({:?})", info.name, info.backend);
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, fmt, None, 1, false);
        self.gfx = Some(Gfx { window, surface, device, queue, config, egui_ctx, egui_state, egui_renderer });
        Ok(())
    }

    /// Reloads the `World` only on structural changes; transforms update through `frame.set` in ~1 ms (60 FPS).
    /// Supports native HiDPI / Retina physical resolution (up to 3840×2400 in Raster).
    fn update_viewport_render(&mut self, ctx: &egui::Context, logical_w: f32, logical_h: f32) {
        // During interactive dragging or in `Light` mode, uses 1× resolution; in `Balanced`/`Final`, native Retina once it stops.
        let ppp = if self.is_interacting || self.prefs.preview_quality == PreviewQuality::Fast {
            1.0
        } else {
            ctx.pixels_per_point().max(1.0)
        };
        let phys_w = (logical_w * ppp).round() as u32;
        let phys_h = (logical_h * ppp).round() as u32;
        let (max_w, max_h) = if self.shading == ShadingMode::Path {
            (1280, 800)
        } else if self.prefs.preview_quality == PreviewQuality::Fast {
            (1440, 900)
        } else {
            (3840, 2400)
        };
        let rw = phys_w.clamp(160, max_w) & !1;
        let rh = phys_h.clamp(120, max_h) & !1;
        if (rw, rh) != self.vp_size {
            self.vp_size = (rw, rh);
            self.vp_dirty = true;
        }
        if self.was_interacting && !self.is_interacting {
            self.vp_dirty = true;
        }
        self.was_interacting = self.is_interacting;
        if self.loaded_transform_version != self.doc.transform_version {
            self.loaded_transform_version = self.doc.transform_version;
            self.vp_dirty = true;
        }
        if self.loaded_version != self.doc.version {
            let mut sc_val = self.doc.root.clone();
            sc_val["width"] = serde_json::json!(rw);
            sc_val["height"] = serde_json::json!(rh);
            sc_val["ss"] = serde_json::json!(1);
            if self.shading == ShadingMode::Path {
                sc_val["post"]["engine"] = serde_json::json!("path");
                let spp = match self.prefs.preview_quality {
                    PreviewQuality::Fast => 4,
                    PreviewQuality::Balanced => 8,
                    PreviewQuality::Full => sc_val["post"].get("samples").and_then(|v| v.as_u64()).unwrap_or(32),
                };
                sc_val["post"]["samples"] = serde_json::json!(spp);
            } else {
                sc_val["post"]["engine"] = serde_json::json!("raster");
            }
            // Applies the quality profile only to the viewport (without changing `self.doc.root` saved on disk)
            match self.prefs.preview_quality {
                PreviewQuality::Fast => {
                    cap_u64(&mut sc_val["post"], "shadow_res", 512);
                    cap_u64(&mut sc_val["post"], "shadow_layers", 4);
                    cap_u64(&mut sc_val["post"], "fog_steps", 16);
                }
                PreviewQuality::Balanced => {
                    cap_u64(&mut sc_val["post"], "shadow_res", 1024);
                    cap_u64(&mut sc_val["post"], "shadow_layers", 8);
                    cap_u64(&mut sc_val["post"], "fog_steps", 24);
                }
                PreviewQuality::Full => {}
            }
            if self.shading == ShadingMode::Aov {
                let mut aovs = vec!["object".to_string()];
                if self.panels.aov_view != "object" {
                    aovs.push(self.panels.aov_view.clone());
                }
                sc_val["post"]["aov"] = serde_json::json!(aovs);
            } else {
                // `object` pass always on for exact per-pixel selection and the amber outline
                sc_val["post"]["aov"] = serde_json::json!(["object"]);
            }
            match crate::scene::from_value(sc_val, Some(&self.doc.base_dir)) {
                Ok(sc) => {
                    // Marks every object as dynamic through `f0.set` for ~1 ms transforms without `World::load`
                    let f0 = Frame {
                        f: self.dock.current_frame as i64,
                        t: None,
                        cam: None,
                        env: None,
                        set: self.doc.build_frame_set(),
                        mat: Default::default(),
                        width: None,
                        height: None,
                        out: None,
                        skip: false,
                    };
                    match crate::world::World::load(sc, &[f0], &self.doc.base_dir) {
                        Ok(world) => {
                            self.world = Some(world);
                            self.loaded_version = self.doc.version;
                            self.loaded_transform_version = self.doc.transform_version;
                            self.doc.last_error = None;
                            self.vp_dirty = true;
                        }
                        Err(e) => {
                            self.doc.last_error = Some(format!("Error loading the scene on the GPU: {e:#}"));
                            self.loaded_version = self.doc.version;
                        }
                    }
                }
                Err(e) => {
                    self.doc.last_error = Some(format!("Invalid schema: {e}"));
                    self.loaded_version = self.doc.version;
                }
            }
        }

        if !self.vp_dirty {
            if self.outline_dirty && !self.vp_rgba_base.is_empty() {
                let (iw, ih) = self.vp_size;
                let mut rgba = self.vp_rgba_base.clone();
                composite_selection_outline(&mut rgba, iw, ih, &self.vp_obj_ids, &self.selected);
                let img = egui::ColorImage::from_rgba_unmultiplied([iw as usize, ih as usize], &rgba);
                if let Some(h) = &mut self.vp_tex {
                    h.set(img, egui::TextureOptions::LINEAR);
                }
                self.outline_dirty = false;
            }
            return;
        }
        let Some(world) = self.world.as_mut() else { return; };
        world.skip_aov = self.is_interacting && self.shading != ShadingMode::Aov;
        let eye = self.cam.eye();
        let tgt = self.cam.target;
        let frame = Frame {
            f: self.dock.current_frame as i64,
            t: None,
            cam: Some(Cam {
                pos: [eye.x, eye.y, eye.z],
                target: [tgt.x, tgt.y, tgt.z],
                lens: self.cam.lens,
                clip: [0.05, 500.0],
                fstop: None,
                focus: None,
                projection: Proj::Persp,
                fov: None,
            }),
            env: None,
            set: self.doc.build_frame_set(),
            mat: Default::default(),
            width: Some(rw),
            height: Some(rh),
            out: None,
            skip: false,
        };
        if let Some((iw, ih, pix)) = world.frame(&frame, true) {
            if !world.skip_aov {
                self.vp_obj_ids.clear();
                if let Some(obj_aov) = world.aov_out.iter().find(|a| a.name == "object") {
                    if let Some(l16) = &obj_aov.l16 {
                        self.vp_obj_ids = l16.clone();
                    }
                }
            }
            let mut rgba = if self.shading == ShadingMode::Aov {
                if let Some(aov) = world.aov_out.iter().find(|a| a.name == self.panels.aov_view) {
                    if let Some(rgb) = &aov.rgb8 {
                        let mut out = Vec::with_capacity((iw * ih * 4) as usize);
                        for c in rgb.chunks_exact(3) {
                            out.extend_from_slice(&[c[0], c[1], c[2], 255]);
                        }
                        out
                    } else if let Some(l16) = &aov.l16 {
                        let mut out = Vec::with_capacity((iw * ih * 4) as usize);
                        for &v in l16 {
                            let b = ((v.wrapping_mul(53) & 0xff) as u8).max(if v > 0 { 60 } else { 0 });
                            let g = ((v.wrapping_mul(97) & 0xff) as u8).max(if v > 0 { 40 } else { 0 });
                            let r = ((v.wrapping_mul(193) & 0xff) as u8).max(if v > 0 { 80 } else { 0 });
                            out.extend_from_slice(&[r, g, b, 255]);
                        }
                        out
                    } else {
                        vec![24; (iw * ih * 4) as usize]
                    }
                } else {
                    vec![24; (iw * ih * 4) as usize]
                }
            } else {
                match pix {
                    crate::gpu::Pix::U8(v) => v,
                    crate::gpu::Pix::U16(v) => v.into_iter().map(|x| (x >> 8) as u8).collect(),
                    crate::gpu::Pix::F32(v) => v.into_iter().map(|x| (x.clamp(0.0, 1.0) * 255.0) as u8).collect(),
                }
            };
            self.vp_rgba_base = rgba.clone();
            if !self.is_interacting {
                composite_selection_outline(&mut rgba, iw, ih, &self.vp_obj_ids, &self.selected);
            }
            let img = egui::ColorImage::from_rgba_unmultiplied([iw as usize, ih as usize], &rgba);
            match &mut self.vp_tex {
                Some(h) => h.set(img, egui::TextureOptions::LINEAR),
                None => {
                    self.vp_tex = Some(ctx.load_texture("viewport_img", img, egui::TextureOptions::LINEAR));
                }
            }
            self.vp_dirty = false;
            self.outline_dirty = false;
        }
    }

    fn build_ui(&mut self, ctx: &egui::Context) {
        let dt = self.last_frame_time.elapsed().as_secs_f32().max(1e-4);
        self.last_frame_time = Instant::now();
        self.fps_smooth = self.fps_smooth * 0.9 + (1.0 / dt) * 0.1;

        if self.last_hot_check.elapsed().as_secs_f32() > 1.0 {
            self.last_hot_check = Instant::now();
            if self.doc.check_hot_reload() {
                self.vp_dirty = true;
            }
        }
        if self.dock.playing {
            self.dock.current_frame += 1;
            if self.dock.current_frame > self.dock.frame_end {
                self.dock.current_frame = self.dock.frame_start;
            }
            self.vp_dirty = true;
        }

        self.handle_global_shortcuts(ctx);

        // 1. Barra superior minimalista (32 px)
        egui::TopBottomPanel::top("top_bar").exact_height(32.0).show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                ui.colored_label(theme::ACCENT, "◈ LAMPIÃO");
                ui.separator();
                ui.menu_button("File", |ui| {
                    if ui.button("New Scene").clicked() {
                        self.doc = SceneDoc::default_scene();
                        self.selected = vec![1];
                        self.vp_dirty = true;
                        ui.close_menu();
                    }
                    if ui.button("Open scene.json...").clicked() {
                        if let Some(p) = rfd::FileDialog::new().add_filter("Scene JSON", &["json"]).pick_file() {
                            match SceneDoc::load_file(&p) {
                                Ok(d) => { self.doc = d; self.selected.clear(); self.vp_dirty = true; }
                                Err(e) => self.doc.last_error = Some(format!("{e:#}")),
                            }
                        }
                        ui.close_menu();
                    }
                    if ui.button("Save (Ctrl+S)").clicked() {
                        self.save_scene(false);
                        ui.close_menu();
                    }
                    if ui.button("Save As...").clicked() {
                        self.save_scene(true);
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Import 3D (GLB/OBJ/PLY/STL/USDA/FBX)...").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("3D Models", &["glb", "gltf", "obj", "ply", "stl", "usda", "usd", "fbx"])
                            .pick_file()
                        {
                            let idx = self.doc.add_imported_file(&p);
                            self.selected = vec![idx];
                            self.vp_dirty = true;
                        }
                        ui.close_menu();
                    }
                    if ui.button("Export 3D...").clicked() {
                        self.dock.show_export_dialog = true;
                        ui.close_menu();
                    }
                });

                ui.separator();
                if ui.selectable_label(self.edit_mode == EditMode::Object, "Object").clicked() {
                    self.exit_edit_mesh();
                    self.edit_mode = EditMode::Object;
                }
                if ui.selectable_label(self.edit_mode == EditMode::EditMesh, "Edit (Tab)").clicked() {
                    self.toggle_edit_mesh();
                }
                if ui.selectable_label(self.edit_mode == EditMode::Pose, "Pose").clicked() {
                    self.exit_edit_mesh();
                    self.edit_mode = EditMode::Pose;
                }

                ui.separator();
                for (m, lbl) in [(ShadingMode::Wireframe, "Wire"), (ShadingMode::Raster, "Raster"), (ShadingMode::Path, "Path"), (ShadingMode::Aov, "AOV")] {
                    if ui.selectable_label(self.shading == m, lbl).clicked() {
                        self.shading = m;
                        self.loaded_version = 0; // forces an engine reload
                        self.vp_dirty = true;
                    }
                }

                ui.separator();
                if ui.button("Render / Video").clicked() { self.dock.show_render_dialog = true; }
                if ui.button("Bake UV").clicked() { self.dock.show_bake_dialog = true; }
                if ui.selectable_label(self.markup.active, "Markup (M)").on_hover_text("Draw visual feedback strokes onto the viewport and save to review.json").clicked() {
                    self.markup.active = !self.markup.active;
                    if self.markup.active {
                        self.modal = None;
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    // UI scale control saved in preferences
                    let mut scale_changed = false;
                    egui::ComboBox::from_id_salt("ui_scale_pick")
                        .width(56.0)
                        .selected_text(format!("{}%", (self.prefs.ui_scale * 100.0).round() as u32))
                        .show_ui(ui, |ui| {
                            for (lbl, sc) in [("90%", 0.9), ("100%", 1.0), ("115%", 1.15), ("130%", 1.3)] {
                                if ui.selectable_value(&mut self.prefs.ui_scale, sc, lbl).changed() {
                                    scale_changed = true;
                                }
                            }
                        });
                    if scale_changed {
                        ctx.set_zoom_factor(self.prefs.ui_scale);
                        self.save_prefs();
                    }
                    // Explicit viewport Preview quality selector (does not change scene.json)
                    let mut pq_changed = false;
                    egui::ComboBox::from_id_salt("preview_quality_pick")
                        .width(108.0)
                        .selected_text(format!("Preview: {}", self.prefs.preview_quality.label()))
                        .show_ui(ui, |ui| {
                            for pq in [PreviewQuality::Fast, PreviewQuality::Balanced, PreviewQuality::Full] {
                                if ui.selectable_value(&mut self.prefs.preview_quality, pq, pq.label()).on_hover_text(pq.tooltip()).changed() {
                                    pq_changed = true;
                                }
                            }
                        })
                        .response
                        .on_hover_text(self.prefs.preview_quality.tooltip());
                    if pq_changed {
                        self.loaded_version = 0; // reloads the World with the new preview profile
                        self.vp_dirty = true;
                        self.save_prefs();
                    }
                    if ui.selectable_label(self.prefs.show_grid, "Grid").on_hover_text("Show/hide the 3D grid").clicked() {
                        self.prefs.show_grid = !self.prefs.show_grid;
                        self.save_prefs();
                    }
                    if self.doc.dirty {
                        ui.colored_label(theme::ACCENT, "●");
                    }
                    if ui.add_enabled(self.doc.can_redo(), egui::Button::new("↪")).on_hover_text("Redo").clicked() {
                        self.doc.redo();
                        self.vp_dirty = true;
                    }
                    if ui.add_enabled(self.doc.can_undo(), egui::Button::new("↩")).on_hover_text("Undo").clicked() {
                        self.doc.undo();
                        self.vp_dirty = true;
                    }
                });
            });
        });

        // 2. Discreet status bar at the bottom (22 px)
        egui::TopBottomPanel::bottom("status_bar")
            .exact_height(22.0)
            .frame(egui::Frame::none().fill(theme::BG_PANEL).inner_margin(egui::Margin::symmetric(10.0, 2.0)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    let sel_info = self
                        .selected
                        .first()
                        .and_then(|&i| self.doc.objects().get(i))
                        .map(|o| {
                            let n = o.get("name").and_then(|v| v.as_str()).unwrap_or("Obj");
                            let k = o.get("kind").and_then(|v| v.as_str()).unwrap_or("mesh");
                            format!("{n} ({k})")
                        })
                        .unwrap_or_else(|| "No object selected".into());
                    ui.colored_label(theme::ACCENT, sel_info);
                    ui.separator();
                    ui.colored_label(theme::TEXT_MUTED, "MMB orbit · Shift+MMB pan · G/R/S · Tab edit · Shift+A add · Cmd+K search");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let ppp = ctx.pixels_per_point();
                        ui.colored_label(
                            theme::TEXT_MUTED,
                            format!(
                                "Preview: {}  |  {}  |  {}×{} @{:.1}x  |  {:.0} fps",
                                self.prefs.preview_quality.label(),
                                self.gpu_label,
                                self.vp_size.0,
                                self.vp_size.1,
                                ppp,
                                self.fps_smooth
                            ),
                        );
                    });
                });
            });

        // 3. Collapsible left panel (`T`): Outliner
        let prev_sel = self.selected.clone();
        if !self.fullscreen_vp && self.panels.show_outliner {
            egui::SidePanel::left("outliner_panel")
                .default_width(210.0)
                .resizable(true)
                .show(ctx, |ui| {
                    panels::show_outliner(ui, &mut self.panels, &mut self.doc, &mut self.selected);
                });
        }
        if self.selected != prev_sel {
            self.outline_dirty = true;
        }

        // 3. Collapsible right panel (`N`): full Inspector
        let mut open_nodes = false;
        if !self.fullscreen_vp && self.panels.show_inspector {
            egui::SidePanel::right("inspector_panel")
                .default_width(265.0)
                .resizable(true)
                .show(ctx, |ui| {
                    panels::show_inspector(ui, &mut self.panels, &mut self.doc, &self.selected, &mut open_nodes);
                });
        }
        if open_nodes {
            self.panels.show_dock = true;
            self.dock.tab = dock::DockTab::Nodes;
        }

        // 4. Collapsible bottom dock: Timeline / Nodes / Sequencer / Console
        if !self.fullscreen_vp && self.panels.show_dock {
            egui::TopBottomPanel::bottom("dock_panel")
                .default_height(195.0)
                .resizable(true)
                .show(ctx, |ui| {
                    if self.dock.show(ui, &mut self.doc, self.selected.first().copied()) {
                        self.vp_dirty = true;
                    }
                });
        }

        // 5. Viewport 3D central
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(theme::BG_VIEWPORT))
            .show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                self.update_viewport_render(ctx, rect.width(), rect.height());
                let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
                let painter = ui.painter_at(rect);

                if self.shading != ShadingMode::Wireframe {
                    if let Some(tex) = &self.vp_tex {
                        painter.image(tex.id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                    }
                }
                if self.prefs.show_grid {
                    draw_grid_overlay(&painter, &self.cam, rect);
                }
                draw_object_markers(&painter, &self.cam, rect, self.doc.objects(), &self.selected);
                let scene_dir = self.doc.path.as_deref().and_then(|p| p.parent());
                draw_agent_presence_and_pins(&painter, &self.cam, rect, scene_dir);
                if self.outline_dirty {
                    write_selection_scope(scene_dir, self.doc.objects(), &self.selected);
                }

                // Mesh Edit Mode overlay or Object Gizmo (suppressed during Markup Mode)
                if let Some(sess) = &self.mesh_edit {
                    sess.draw_overlay(&painter, &self.cam, rect);
                } else if !self.markup.active {
                    if let Some(&sel_idx) = self.selected.first() {
                        if sel_idx < self.doc.objects().len() {
                            let origin = self.doc.object_loc(sel_idx);
                            let hover = resp.hover_pos();
                            let hit_axis = draw_gizmo(&painter, &self.cam, rect, origin, self.gizmo_op, hover);
                            if resp.drag_started_by(egui::PointerButton::Primary) && self.modal.is_none() {
                                if let Some(ax) = hit_axis {
                                    self.start_modal(self.gizmo_op, ax, hover.unwrap_or(rect.center()), true);
                                }
                            }
                        }
                    }
                }
                self.markup.draw_overlay(&painter, rect);

                // Interactive 3D navigation cube (top-right corner)
                let nav_clicked = draw_nav_gizmo(ui, &painter, &mut self.cam, rect);
                if nav_clicked {
                    self.vp_dirty = true;
                }

                // Floating side toolbar in the viewport (left)
                egui::Area::new(egui::Id::new("vp_floating_tools"))
                    .fixed_pos(rect.left_top() + egui::vec2(12.0, 14.0))
                    .show(ctx, |ui| {
                        egui::Frame::none()
                            .fill(theme::BG_FLOATING)
                            .stroke(egui::Stroke::new(1.0_f32, theme::BORDER))
                            .rounding(egui::Rounding::same(8.0))
                            .inner_margin(egui::Margin::same(5.0))
                            .show(ui, |ui| {
                                ui.vertical(|ui| {
                                    if ui.selectable_label(self.gizmo_op == TransformOp::Move && self.edit_mode == EditMode::Object, "✥").on_hover_text("Move (G)").clicked() {
                                        self.gizmo_op = TransformOp::Move;
                                    }
                                    if ui.selectable_label(self.gizmo_op == TransformOp::Rotate && self.edit_mode == EditMode::Object, "⟳").on_hover_text("Rotate (R)").clicked() {
                                        self.gizmo_op = TransformOp::Rotate;
                                    }
                                    if ui.selectable_label(self.gizmo_op == TransformOp::Scale && self.edit_mode == EditMode::Object, "⤢").on_hover_text("Scale (S)").clicked() {
                                        self.gizmo_op = TransformOp::Scale;
                                    }
                                    ui.separator();
                                    if ui.button("＋").on_hover_text("Add Object (Shift+A)").clicked() {
                                        self.panels.show_add_menu = true;
                                    }
                                    if ui.selectable_label(self.edit_mode == EditMode::EditMesh, "✎").on_hover_text("Mesh Edit Mode (Tab)").clicked() {
                                        self.toggle_edit_mesh();
                                    }
                                    if ui.button("⌖").on_hover_text("Frame Selection (F)").clicked() {
                                        if let Some(&idx) = self.selected.first() {
                                            self.cam.frame_point(self.doc.object_loc(idx));
                                            self.vp_dirty = true;
                                        }
                                    }
                                    if ui.selectable_label(self.cam.ortho, "◫").on_hover_text("Perspective / Orthographic (5)").clicked() {
                                        self.cam.ortho = !self.cam.ortho;
                                        self.vp_dirty = true;
                                    }
                                    if ui.selectable_label(self.markup.active, "🖍").on_hover_text("Markup Mode (M)").clicked() {
                                        self.markup.active = !self.markup.active;
                                        if self.markup.active {
                                            self.modal = None;
                                        }
                                    }
                                });
                            });
                    });

                if !nav_clicked {
                    self.handle_viewport_input(ui, &resp, rect);
                }

                // Discreet floating HUD only while a modal transform, Edit Mode, or Markup Mode is active
                let pill_text = if self.markup.active {
                    Some(format!("MARKUP · {} stroke(s) · Drag LMB to draw · MMB orbit · M exit", self.markup.strokes.len()))
                } else if let Some(mt) = &self.modal {
                    Some(format!("{:?} · {} · {} (Enter confirms · Esc cancels)", mt.op, mt.axis.label(), if mt.num_input.is_empty() { "mouse" } else { &mt.num_input }))
                } else if let Some(sess) = &self.mesh_edit {
                    Some(format!("EDIT ({:?}) · V:{} F:{} · E extrude · I inset · Cmd+B bevel · M weld · U unwrap · Tab exit", sess.mode, sess.mesh.pos.len(), sess.mesh.faces.len()))
                } else {
                    None
                };
                if let Some(txt) = pill_text {
                    let pill_pos = egui::pos2(rect.center().x, rect.top() + 14.0);
                    let galley = painter.layout_no_wrap(txt, egui::FontId::proportional(11.5), theme::TEXT_PRIMARY);
                    let pill_rect = egui::Rect::from_center_size(pill_pos + egui::vec2(0.0, 10.0), galley.size() + egui::vec2(18.0, 10.0));
                    painter.rect(pill_rect, egui::Rounding::same(12.0), theme::BG_FLOATING, egui::Stroke::new(1.0_f32, theme::ACCENT));
                    painter.galley(pill_rect.left_top() + egui::vec2(9.0, 5.0), galley, theme::TEXT_PRIMARY);
                }

                // Floating Markup controls bar (bottom-center of viewport)
                if self.markup.active {
                    let mut do_save = false;
                    let mut do_exit = false;
                    egui::Area::new(egui::Id::new("vp_markup_controls"))
                        .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -34.0))
                        .show(ctx, |ui| {
                            egui::Frame::none()
                                .fill(theme::BG_FLOATING)
                                .stroke(egui::Stroke::new(1.0_f32, theme::BORDER))
                                .rounding(egui::Rounding::same(8.0))
                                .inner_margin(egui::Margin::symmetric(10.0, 6.0))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        for (lbl, rgb) in [("●", [255, 72, 52]), ("●", [255, 200, 52]), ("●", [64, 210, 255])] {
                                            let col = egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                                            let sel = self.markup.stroke_rgb == rgb;
                                            if ui.selectable_label(sel, egui::RichText::new(lbl).color(col)).clicked() {
                                                self.markup.stroke_rgb = rgb;
                                            }
                                        }
                                        ui.add(
                                            egui::TextEdit::singleline(&mut self.markup.note_text)
                                                .hint_text("Markup feedback note...")
                                                .desired_width(220.0),
                                        );
                                        if ui.add_enabled(!self.markup.strokes.is_empty(), egui::Button::new("Undo")).clicked() {
                                            self.markup.undo_stroke();
                                        }
                                        if ui.add_enabled(!self.markup.strokes.is_empty(), egui::Button::new("Clear")).clicked() {
                                            self.markup.clear();
                                        }
                                        let can_save = !self.markup.strokes.is_empty() || !self.markup.note_text.trim().is_empty();
                                        if ui.add_enabled(can_save, egui::Button::new("Save Note")).clicked() {
                                            do_save = true;
                                        }
                                        if ui.button("Close").clicked() {
                                            do_exit = true;
                                        }
                                    });
                                });
                        });
                    if do_save {
                        self.save_markup_note();
                    }
                    if do_exit {
                        self.markup.active = false;
                    }
                }
            });

        // Quick menus and dialogs
        panels::show_quick_menus(ctx, &mut self.panels, &mut self.doc, &mut self.selected);
        self.dock.show_dialogs(ctx, &mut self.doc, self.selected.first().copied());
        self.show_note_dialog(ctx);
    }

    /// The note window (C): pins the text to the current frame and the selected object in review.json.
    fn show_note_dialog(&mut self, ctx: &egui::Context) {
        let Some((mut text, frame, obj)) = self.note.take() else { return };
        let name = obj.and_then(|i| self.doc.objects().get(i)).and_then(|o| o.get("name")).and_then(|n| n.as_str()).map(str::to_string);
        let mut keep = true;
        let mut pin = false;
        egui::Window::new(format!("Note · frame {frame}{}", name.as_deref().map(|n| format!(" · {n}")).unwrap_or_default()))
            .collapsible(false)
            .resizable(false)
            .show(ctx, |ui| {
                let r = ui.add(egui::TextEdit::multiline(&mut text).desired_rows(3).hint_text("What should change here?"));
                r.request_focus();
                ui.horizontal(|ui| {
                    if ui.button("Pin").clicked() || (ui.input(|i| i.key_pressed(egui::Key::Enter) && i.modifiers.command)) {
                        pin = true;
                    }
                    if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        keep = false;
                    }
                });
            });
        if pin && !text.trim().is_empty() {
            if let Some(dir) = self.doc.path.as_deref().and_then(|p| p.parent()) {
                let pos = obj.map(|i| self.doc.object_loc(i)).unwrap_or(self.cam.target);
                if let Err(e) = crate::review::add_note(&dir.join("review.json"), pos.into(), Some(frame), name.as_deref(), text.trim()) {
                    eprintln!("{}", serde_json::json!({"ev": "warn", "msg": format!("note not saved: {e:#}")}));
                }
            }
            keep = false;
        }
        if keep {
            self.note = Some((text, frame, obj));
        }
    }

    fn handle_global_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        ctx.input(|i| {
            let cmd = i.modifiers.command;
            if cmd && i.key_pressed(egui::Key::S) {
                self.save_scene(false);
            }
            if cmd && i.key_pressed(egui::Key::Z) {
                if let Some(sess) = &mut self.mesh_edit {
                    sess.undo();
                } else {
                    if i.modifiers.shift { self.doc.redo(); } else { self.doc.undo(); }
                    self.vp_dirty = true;
                }
            }
            if cmd && i.key_pressed(egui::Key::K) {
                self.panels.show_cmd_palette = !self.panels.show_cmd_palette;
            }
            if cmd && i.key_pressed(egui::Key::Space) {
                self.fullscreen_vp = !self.fullscreen_vp;
            }
            if i.modifiers.shift && i.key_pressed(egui::Key::A) {
                self.panels.show_add_menu = true;
            }
            if i.modifiers.shift && i.key_pressed(egui::Key::D) {
                if let Some(&idx) = self.selected.first() {
                    if let Some(ni) = self.doc.duplicate_object(idx) {
                        self.selected = vec![ni];
                        self.vp_dirty = true;
                    }
                }
            }
            if i.key_pressed(egui::Key::Tab) {
                self.toggle_edit_mesh();
            }
            if i.key_pressed(egui::Key::T) && !cmd && self.modal.is_none() {
                self.panels.show_outliner = !self.panels.show_outliner;
                self.save_prefs();
            }
            if i.key_pressed(egui::Key::N) && !cmd && self.modal.is_none() {
                self.panels.show_inspector = !self.panels.show_inspector;
                self.save_prefs();
            }
            if i.key_pressed(egui::Key::Backtick) {
                self.panels.show_dock = !self.panels.show_dock;
                self.save_prefs();
            }
            if i.key_pressed(egui::Key::C) && !cmd && self.modal.is_none() && self.mesh_edit.is_none() && self.note.is_none() {
                self.note = Some((String::new(), self.dock.current_frame as i64, self.selected.first().copied()));
            }
            if i.key_pressed(egui::Key::M) && !cmd && self.modal.is_none() && self.mesh_edit.is_none() && self.note.is_none() {
                self.markup.active = !self.markup.active;
            }
            if i.key_pressed(egui::Key::F) && self.modal.is_none() {
                if let Some(&idx) = self.selected.first() {
                    self.cam.frame_point(self.doc.object_loc(idx));
                    self.vp_dirty = true;
                }
            }
            if i.key_pressed(egui::Key::Num1) && self.edit_mode != EditMode::EditMesh { self.cam.set_view_front(); self.vp_dirty = true; }
            if i.key_pressed(egui::Key::Num3) && self.edit_mode != EditMode::EditMesh { self.cam.set_view_right(); self.vp_dirty = true; }
            if i.key_pressed(egui::Key::Num7) && self.edit_mode != EditMode::EditMesh { self.cam.set_view_top(); self.vp_dirty = true; }
            if i.key_pressed(egui::Key::Num5) && self.edit_mode != EditMode::EditMesh { self.cam.ortho = !self.cam.ortho; self.vp_dirty = true; }

            // Mesh Edit Mode shortcuts
            if let Some(sess) = &mut self.mesh_edit {
                if i.key_pressed(egui::Key::Num1) { sess.mode = SubSelMode::Vertex; }
                if i.key_pressed(egui::Key::Num2) { sess.mode = SubSelMode::Edge; }
                if i.key_pressed(egui::Key::Num3) { sess.mode = SubSelMode::Face; }
                if i.key_pressed(egui::Key::A) { sess.select_all(); }
                if i.key_pressed(egui::Key::E) { sess.extrude(0.25); }
                if i.key_pressed(egui::Key::I) { sess.inset(0.2); }
                if cmd && i.key_pressed(egui::Key::B) { sess.bevel(0.05, 2); }
                if cmd && i.key_pressed(egui::Key::R) { sess.subdivide(); }
                if i.key_pressed(egui::Key::M) { sess.weld(0.005); }
                if i.key_pressed(egui::Key::U) { sess.uv_unwrap(); }
                if i.key_pressed(egui::Key::X) || i.key_pressed(egui::Key::Delete) { sess.delete_selected_faces(); }
                if i.key_pressed(egui::Key::ArrowUp) { sess.translate_selected(Vec3::new(0.0, 0.0, 0.1)); }
                if i.key_pressed(egui::Key::ArrowDown) { sess.translate_selected(Vec3::new(0.0, 0.0, -0.1)); }
            } else if self.modal.is_none() {
                if i.key_pressed(egui::Key::X) || i.key_pressed(egui::Key::Delete) {
                    if let Some(&idx) = self.selected.first() {
                        self.doc.delete_object(idx);
                        self.selected.clear();
                        self.vp_dirty = true;
                    }
                }
                if i.key_pressed(egui::Key::I) {
                    if let Some(&idx) = self.selected.first() {
                        let loc = self.doc.object_loc(idx);
                        self.doc.insert_keyframe(&format!("objects.{idx}.loc"), self.dock.current_frame as f32, serde_json::json!([loc.x, loc.y, loc.z]));
                    }
                }
            }
        });
    }

    fn handle_viewport_input(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: egui::Rect) {
        let mouse = ui.input(|i| i.pointer.hover_pos()).unwrap_or(rect.center());
        self.is_interacting = false;

        // Orbit navigation (MMB or Alt+LMB), pan (Shift+MMB) and zoom (Scroll)
        if resp.dragged_by(egui::PointerButton::Middle)
            || (ui.input(|i| i.modifiers.alt) && resp.dragged_by(egui::PointerButton::Primary))
        {
            let d = resp.drag_delta();
            if ui.input(|i| i.modifiers.shift) {
                self.cam.pan(d.x, d.y);
            } else {
                self.cam.orbit(d.x, d.y);
            }
            self.is_interacting = true;
            self.vp_dirty = true;
        }
        if resp.hovered() {
            let sc = ui.input(|i| i.smooth_scroll_delta.y);
            if sc.abs() > 0.1 {
                self.cam.zoom(sc);
                self.is_interacting = true;
                self.vp_dirty = true;
            }
        }

        // Markup mode: freehand highlight strokes on primary drag
        if self.markup.active {
            if !ui.input(|i| i.modifiers.alt) {
                if resp.drag_started_by(egui::PointerButton::Primary) {
                    if let Some(p) = ui.input(|i| i.pointer.interact_pos()) {
                        self.markup.push_screen_point(p, rect);
                    }
                } else if resp.dragged_by(egui::PointerButton::Primary) {
                    if let Some(p) = ui.input(|i| i.pointer.interact_pos()) {
                        self.markup.push_screen_point(p, rect);
                    }
                } else if resp.drag_stopped_by(egui::PointerButton::Primary) {
                    self.markup.finish_stroke();
                } else if resp.clicked_by(egui::PointerButton::Primary) {
                    if let Some(p) = ui.input(|i| i.pointer.interact_pos()) {
                        self.markup.push_screen_point(p, rect);
                        self.markup.finish_stroke();
                    }
                }
            }
            return;
        }

        // Starts a modal G/R/S transform in Object Mode
        if self.edit_mode == EditMode::Object && self.modal.is_none() && !ui.ctx().wants_keyboard_input() {
            ui.input(|i| {
                if i.key_pressed(egui::Key::G) { self.gizmo_op = TransformOp::Move; self.start_modal(TransformOp::Move, AxisConstraint::Free, mouse, false); }
                if i.key_pressed(egui::Key::R) { self.gizmo_op = TransformOp::Rotate; self.start_modal(TransformOp::Rotate, AxisConstraint::Free, mouse, false); }
                if i.key_pressed(egui::Key::S) && !i.modifiers.command { self.gizmo_op = TransformOp::Scale; self.start_modal(TransformOp::Scale, AxisConstraint::Free, mouse, false); }
            });
        }

        // Updates / confirms / cancels the active modal transform
        if let Some(mut mt) = self.modal.take() {
            let mut confirm = false;
            let mut cancel = false;
            ui.input(|i| {
                if i.key_pressed(egui::Key::X) { mt.axis = if i.modifiers.shift { AxisConstraint::PlaneYZ } else { AxisConstraint::X }; }
                if i.key_pressed(egui::Key::Y) { mt.axis = if i.modifiers.shift { AxisConstraint::PlaneXZ } else { AxisConstraint::Y }; }
                if i.key_pressed(egui::Key::Z) { mt.axis = if i.modifiers.shift { AxisConstraint::PlaneXY } else { AxisConstraint::Z }; }
                for ev in &i.events {
                    if let egui::Event::Text(t) = ev {
                        for ch in t.chars() {
                            if ch.is_ascii_digit() || ch == '.' || ch == '-' {
                                mt.num_input.push(ch);
                            }
                        }
                    }
                }
                if i.key_pressed(egui::Key::Backspace) { mt.num_input.pop(); }
                if mt.from_gizmo_drag && !i.pointer.primary_down() {
                    confirm = true;
                }
                if i.key_pressed(egui::Key::Enter) || (!mt.from_gizmo_drag && i.pointer.primary_clicked()) {
                    confirm = true;
                }
                if i.key_pressed(egui::Key::Escape) || i.pointer.secondary_clicked() { cancel = true; }
            });

            if cancel {
                for &(idx, loc, rot, sc) in &mt.orig_transforms {
                    self.doc.set_object_transform(idx, loc, rot, sc);
                }
                self.vp_dirty = true;
            } else {
                for &(idx, loc, rot, sc) in &mt.orig_transforms {
                    let (nl, nr, ns) = compute_modal_transform(&mt, mouse, &self.cam, loc, rot, sc);
                    self.doc.set_object_transform(idx, nl, nr, ns);
                }
                self.vp_dirty = true;
                if !confirm {
                    self.is_interacting = true;
                    self.modal = Some(mt);
                }
            }
            return;
        }

        // Click selection in the viewport (exact per pixel through the `object` pass + fallback for lights/curves)
        if resp.clicked_by(egui::PointerButton::Primary) && !ui.input(|i| i.modifiers.alt) {
            let add = ui.input(|i| i.modifiers.shift);
            if let Some(sess) = &mut self.mesh_edit {
                sess.pick(&self.cam, rect, mouse, add);
            } else {
                let hit = pick_object_by_id(&self.vp_obj_ids, self.vp_size.0, self.vp_size.1, mouse, rect)
                    .or_else(|| pick_object_fallback(&self.cam, rect, mouse, self.doc.objects()));
                if let Some(idx) = hit {
                    if add {
                        if !self.selected.contains(&idx) {
                            self.selected.push(idx);
                        }
                    } else {
                        self.selected = vec![idx];
                    }
                    self.outline_dirty = true;
                } else if !add {
                    self.selected.clear();
                    self.outline_dirty = true;
                }
            }
        }
    }

    fn start_modal(&mut self, op: TransformOp, axis: AxisConstraint, mouse: egui::Pos2, from_gizmo_drag: bool) {
        if self.selected.is_empty() {
            return;
        }
        self.doc.push_undo();
        let orig_transforms = self
            .selected
            .iter()
            .filter(|&&i| i < self.doc.objects().len())
            .map(|&i| (i, self.doc.object_loc(i), self.doc.object_rot(i), self.doc.object_scale(i)))
            .collect();
        self.modal = Some(ModalTransform { op, axis, start_mouse: mouse, num_input: String::new(), orig_transforms, from_gizmo_drag });
    }

    fn toggle_edit_mesh(&mut self) {
        if self.mesh_edit.is_some() {
            self.exit_edit_mesh();
            self.edit_mode = EditMode::Object;
        } else if let Some(&idx) = self.selected.first() {
            if let Some(obj) = self.doc.objects().get(idx) {
                match MeshEditSession::from_object(idx, obj, &self.doc.base_dir) {
                    Ok(sess) => {
                        self.mesh_edit = Some(sess);
                        self.edit_mode = EditMode::EditMesh;
                        self.doc.log(format!("Entered Edit Mode (object #{idx})"));
                    }
                    Err(e) => self.doc.last_error = Some(format!("Cannot edit the mesh: {e}")),
                }
            }
        }
    }

    fn exit_edit_mesh(&mut self) {
        if let Some(sess) = self.mesh_edit.take() {
            let rel = format!("meshes/edit_obj_{}.bin", sess.obj_idx);
            let full = self.doc.base_dir.join(&rel);
            if let Err(e) = sess.save_raw(&full) {
                self.doc.last_error = Some(format!("Error saving the edited mesh: {e}"));
                return;
            }
            self.doc.push_undo();
            if let Some(o) = self.doc.objects_mut().get_mut(sess.obj_idx) {
                o["mesh"] = serde_json::json!({"prim": "raw", "path": rel});
                self.doc.mark_changed();
                self.vp_dirty = true;
            }
        }
    }

    fn save_markup_note(&mut self) {
        self.markup.finish_stroke();
        let strokes = self.markup.all_strokes();
        let text = {
            let trimmed = self.markup.note_text.trim();
            if trimmed.is_empty() {
                "Visual markup".to_string()
            } else {
                trimmed.to_string()
            }
        };
        let scene_dir = self
            .doc
            .path
            .as_deref()
            .and_then(|p| p.parent())
            .unwrap_or(&self.doc.base_dir)
            .to_path_buf();
        let (rel_img, full_img) = crate::review::next_markup_image_path(&scene_dir);
        let bbox = crate::review::compute_strokes_bbox(&strokes);
        let base = if !self.vp_rgba_base.is_empty()
            && self.vp_rgba_base.len() == (self.vp_size.0 as usize) * (self.vp_size.1 as usize) * 4
        {
            Some((self.vp_rgba_base.as_slice(), self.vp_size.0, self.vp_size.1))
        } else {
            None
        };
        if let Err(e) = crate::review::render_markup_overlay(
            base,
            self.vp_size,
            &strokes,
            bbox,
            self.markup.stroke_rgb,
            &full_img,
        ) {
            self.doc.last_error = Some(format!("Markup PNG save failed: {e:#}"));
            return;
        }
        let obj = self.selected.first().copied().filter(|&i| i < self.doc.objects().len());
        let obj_name = obj
            .and_then(|i| self.doc.objects().get(i))
            .and_then(|o| o.get("name"))
            .and_then(|n| n.as_str())
            .map(str::to_string);
        let pos = obj.map(|i| self.doc.object_loc(i)).unwrap_or(self.cam.target);
        let frame = self.dock.current_frame as i64;
        let rev_path = scene_dir.join("review.json");
        let extras = crate::review::NoteExtras {
            source: Some("markup"),
            image: Some(&rel_img),
            bbox,
            strokes: if strokes.is_empty() { None } else { Some(&strokes) },
        };
        match crate::review::add_note_ext(&rev_path, pos.into(), Some(frame), obj_name.as_deref(), &text, &extras) {
            Ok(n) => {
                self.doc.log(format!("Saved markup pin #{n} -> {rel_img}"));
                self.markup.clear();
                self.markup.note_text.clear();
            }
            Err(e) => {
                self.doc.last_error = Some(format!("Markup review.json write failed: {e:#}"));
            }
        }
    }

    fn save_scene(&mut self, save_as: bool) {
        let target = if !save_as {
            self.doc.path.clone()
        } else {
            None
        }
        .or_else(|| rfd::FileDialog::new().set_file_name("scene.json").add_filter("Scene JSON", &["json"]).save_file());
        if let Some(p) = target {
            if let Err(e) = self.doc.save_file(&p) {
                self.doc.last_error = Some(format!("{e:#}"));
            }
        }
    }

    fn render_frame(&mut self) {
        let Some(gfx) = self.gfx.as_mut() else { return; };
        let raw_input = gfx.egui_state.take_egui_input(&gfx.window);
        let ctx = gfx.egui_ctx.clone();
        let full_output = ctx.run(raw_input, |ctx| {
            self.build_ui(ctx);
        });
        let Some(gfx) = self.gfx.as_mut() else { return; };
        gfx.egui_state.handle_platform_output(&gfx.window, full_output.platform_output);
        let tris = gfx.egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, delta) in &full_output.textures_delta.set {
            gfx.egui_renderer.update_texture(&gfx.device, &gfx.queue, *id, delta);
        }
        let Ok(output) = gfx.surface.get_current_texture() else { return; };
        let view = output.texture.create_view(&Default::default());
        let mut encoder = gfx.device.create_command_encoder(&Default::default());
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gfx.config.width, gfx.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        gfx.egui_renderer.update_buffers(&gfx.device, &gfx.queue, &mut encoder, &tris, &screen);
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lampiao_ui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.07, g: 0.07, b: 0.08, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut rpass = rpass.forget_lifetime();
            gfx.egui_renderer.render(&mut rpass, &tris, &screen);
        }
        gfx.queue.submit(Some(encoder.finish()));
        output.present();
        for id in &full_output.textures_delta.free {
            gfx.egui_renderer.free_texture(id);
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_none() {
            if let Err(e) = self.init_gfx(event_loop) {
                eprintln!("error starting the GUI window: {e:#}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let Some(gfx) = self.gfx.as_mut() {
            let _ = gfx.egui_state.on_window_event(&gfx.window, &event);
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(sz) => {
                if let Some(gfx) = self.gfx.as_mut() {
                    gfx.config.width = sz.width.max(1);
                    gfx.config.height = sz.height.max(1);
                    gfx.surface.configure(&gfx.device, &gfx.config);
                }
                self.vp_dirty = true;
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(gfx) = self.gfx.as_mut() {
                    let sz = gfx.window.inner_size();
                    gfx.config.width = sz.width.max(1);
                    gfx.config.height = sz.height.max(1);
                    gfx.surface.configure(&gfx.device, &gfx.config);
                }
                self.vp_dirty = true;
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
                if self.dock.playing || self.vp_dirty || self.outline_dirty || self.is_interacting || self.was_interacting {
                    if let Some(gfx) = self.gfx.as_ref() {
                        gfx.window.request_redraw();
                    }
                }
            }
            _ => {
                if let Some(gfx) = self.gfx.as_ref() {
                    gfx.window.request_redraw();
                }
            }
        }
    }
}

fn cap_u64(post: &mut serde_json::Value, key: &str, max_v: u64) {
    let cur = post.get(key).and_then(|v| v.as_u64()).unwrap_or(max_v);
    post[key] = serde_json::json!(cur.min(max_v));
}
