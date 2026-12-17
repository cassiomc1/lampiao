//! 3D viewport: free orbit camera, 3D→2D projection, grid and axes, translate/rotate/scale gizmos,
//! modal keyboard transforms (`G`/`R`/`S` + `X`/`Y`/`Z` + numeric input), selection and box select.
use crate::ui::theme;
use egui::{Color32, Pos2, Rect, Stroke, Vec2 as EguiVec2};
use glam::{Mat4, Vec3, Vec4};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ShadingMode {
    Wireframe,
    Raster,
    Path,
    Aov,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EditMode {
    Object,
    EditMesh,
    Pose,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TransformOp {
    Move,
    Rotate,
    Scale,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AxisConstraint {
    Free,
    X,
    Y,
    Z,
    PlaneYZ, // Shift+X
    PlaneXZ, // Shift+Y
    PlaneXY, // Shift+Z
}

impl AxisConstraint {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Free => "Livre",
            Self::X => "X Axis",
            Self::Y => "Y Axis",
            Self::Z => "Z Axis",
            Self::PlaneYZ => "Plano YZ",
            Self::PlaneXZ => "Plano XZ",
            Self::PlaneXY => "Plano XY",
        }
    }

    pub fn mask(&self) -> Vec3 {
        match self {
            Self::Free => Vec3::ONE,
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
            Self::PlaneYZ => Vec3::new(0.0, 1.0, 1.0),
            Self::PlaneXZ => Vec3::new(1.0, 0.0, 1.0),
            Self::PlaneXY => Vec3::new(1.0, 1.0, 0.0),
        }
    }
}

/// State of an active modal transform (`G`/`R`/`S` in the viewport).
#[derive(Clone, Debug)]
pub struct ModalTransform {
    pub op: TransformOp,
    pub axis: AxisConstraint,
    pub start_mouse: Pos2,
    pub num_input: String,
    pub orig_transforms: Vec<(usize, Vec3, Vec3, Vec3)>,
    /// true when started by dragging a gizmo axis with the mouse (releasing LMB confirms immediately)
    pub from_gizmo_drag: bool,
}

/// Freehand visual markup overlay state for viewport review annotations.
#[derive(Clone, Debug)]
pub struct MarkupState {
    pub active: bool,
    /// Completed polylines in normalized `[0, 1]` viewport coordinates.
    pub strokes: Vec<Vec<[f32; 2]>>,
    /// Polyline currently being drawn by dragging the primary mouse button.
    pub current_stroke: Vec<[f32; 2]>,
    pub note_text: String,
    pub stroke_rgb: [u8; 3],
}

impl Default for MarkupState {
    fn default() -> Self {
        Self {
            active: false,
            strokes: Vec::new(),
            current_stroke: Vec::new(),
            note_text: String::new(),
            stroke_rgb: [255, 72, 52],
        }
    }
}

impl MarkupState {
    pub fn clear(&mut self) {
        self.strokes.clear();
        self.current_stroke.clear();
    }

    pub fn undo_stroke(&mut self) {
        if !self.current_stroke.is_empty() {
            self.current_stroke.clear();
        } else {
            self.strokes.pop();
        }
    }

    pub fn push_screen_point(&mut self, pos: Pos2, rect: Rect) {
        let u = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
        let v = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
        let pt = [u, v];
        if let Some(last) = self.current_stroke.last() {
            let dx = pt[0] - last[0];
            let dy = pt[1] - last[1];
            if dx * dx + dy * dy < 1e-6 {
                return;
            }
        }
        self.current_stroke.push(pt);
    }

    pub fn finish_stroke(&mut self) {
        if !self.current_stroke.is_empty() {
            let s = std::mem::take(&mut self.current_stroke);
            self.strokes.push(s);
        }
    }

    pub fn all_strokes(&self) -> Vec<Vec<[f32; 2]>> {
        let mut all = self.strokes.clone();
        if !self.current_stroke.is_empty() {
            all.push(self.current_stroke.clone());
        }
        all
    }

    pub fn draw_overlay(&self, painter: &egui::Painter, rect: Rect) {
        if !self.active && self.strokes.is_empty() && self.current_stroke.is_empty() {
            return;
        }
        let col = Color32::from_rgb(self.stroke_rgb[0], self.stroke_rgb[1], self.stroke_rgb[2]);
        let halo = Color32::from_rgba_unmultiplied(0, 0, 0, 150);
        let to_screen = |pt: [f32; 2]| {
            Pos2::new(
                rect.left() + pt[0].clamp(0.0, 1.0) * rect.width(),
                rect.top() + pt[1].clamp(0.0, 1.0) * rect.height(),
            )
        };
        let all = self.all_strokes();
        if let Some([x0, y0, x1, y1]) = crate::review::compute_strokes_bbox(&all) {
            let bb_rect = Rect::from_min_max(to_screen([x0, y0]), to_screen([x1, y1]));
            painter.rect_stroke(
                bb_rect,
                2.0,
                Stroke::new(1.25_f32, Color32::from_rgba_unmultiplied(255, 200, 64, 210)),
            );
        }
        for stroke in &all {
            if stroke.len() == 1 {
                let p = to_screen(stroke[0]);
                painter.circle_filled(p, 4.0, halo);
                painter.circle_filled(p, 2.8, col);
            } else {
                let pts: Vec<Pos2> = stroke.iter().copied().map(to_screen).collect();
                painter.add(egui::Shape::line(pts.clone(), Stroke::new(5.0_f32, halo)));
                painter.add(egui::Shape::line(pts, Stroke::new(2.8_f32, col)));
            }
        }
        if self.active {
            // Subtle border indicating active markup drawing mode
            painter.rect_stroke(
                rect.shrink(1.5),
                0.0,
                Stroke::new(2.0_f32, col.gamma_multiply(0.75)),
            );
        }
    }
}

/// Free orbit camera of the viewport (Z-up, same as Lampião and Blender).
#[derive(Clone, Debug)]
pub struct OrbitCam {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
    pub lens: f32,
    pub ortho: bool,
}

impl Default for OrbitCam {
    fn default() -> Self {
        Self {
            target: Vec3::new(0.0, 0.0, 0.5),
            yaw: -0.68,
            pitch: 0.42,
            dist: 6.2,
            lens: 50.0,
            ortho: false,
        }
    }
}

impl OrbitCam {
    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let dir = Vec3::new(self.yaw.sin() * cp, -self.yaw.cos() * cp, sp);
        self.target + dir * self.dist.max(0.1)
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.007;
        self.pitch = (self.pitch + dy * 0.007).clamp(-1.52, 1.52);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let eye = self.eye();
        let fwd = (self.target - eye).normalize_or_zero();
        let up = if fwd.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
        let right = fwd.cross(up).normalize_or_zero();
        let cam_up = right.cross(fwd).normalize_or_zero();
        let speed = self.dist * 0.0016;
        self.target -= right * (dx * speed);
        self.target += cam_up * (dy * speed);
    }

    pub fn zoom(&mut self, scroll_y: f32) {
        let factor = (-scroll_y * 0.0025).exp();
        self.dist = (self.dist * factor).clamp(0.25, 250.0);
    }

    pub fn set_view_front(&mut self) { self.yaw = 0.0; self.pitch = 0.0; }
    pub fn set_view_back(&mut self) { self.yaw = std::f32::consts::PI; self.pitch = 0.0; }
    pub fn set_view_right(&mut self) { self.yaw = std::f32::consts::FRAC_PI_2; self.pitch = 0.0; }
    pub fn set_view_left(&mut self) { self.yaw = -std::f32::consts::FRAC_PI_2; self.pitch = 0.0; }
    pub fn set_view_top(&mut self) { self.yaw = 0.0; self.pitch = 1.51; }
    pub fn set_view_bottom(&mut self) { self.yaw = 0.0; self.pitch = -1.51; }
    pub fn frame_point(&mut self, p: Vec3) { self.target = p; self.dist = self.dist.clamp(1.5, 10.0); }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let eye = self.eye();
        let fwd = (self.target - eye).normalize_or_zero();
        let up = if fwd.z.abs() > 0.995 { Vec3::Y } else { Vec3::Z };
        let view = Mat4::look_at_rh(eye, self.target, up);
        let fovy = 2.0 * (0.018 / (self.lens / 1000.0)).atan();
        let proj = if self.ortho {
            let h = self.dist * (fovy * 0.5).tan();
            let w = h * aspect;
            Mat4::orthographic_rh(-w, w, -h, h, 0.05, 500.0)
        } else {
            Mat4::perspective_rh(fovy, aspect.max(0.1), 0.05, 500.0)
        };
        proj * view
    }

    /// Projects a 3D world point to screen coordinates inside `rect`.
    pub fn project(&self, p: Vec3, rect: Rect) -> Option<Pos2> {
        let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
        let clip = self.view_proj(aspect) * Vec4::new(p.x, p.y, p.z, 1.0);
        if clip.w <= 1e-4 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.z < -0.1 || ndc.z > 1.05 {
            return None;
        }
        let sx = rect.left() + (ndc.x * 0.5 + 0.5) * rect.width();
        let sy = rect.top() + (0.5 - ndc.y * 0.5) * rect.height();
        Some(Pos2::new(sx, sy))
    }

    /// Builds a ray `(origin, direction)` from a mouse position in `rect`.
    #[allow(dead_code)]
    pub fn ray(&self, mouse: Pos2, rect: Rect) -> (Vec3, Vec3) {
        let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
        let inv = self.view_proj(aspect).inverse();
        let nx = ((mouse.x - rect.left()) / rect.width().max(1.0)) * 2.0 - 1.0;
        let ny = 1.0 - ((mouse.y - rect.top()) / rect.height().max(1.0)) * 2.0;
        let p0 = inv * Vec4::new(nx, ny, 0.0, 1.0);
        let p1 = inv * Vec4::new(nx, ny, 1.0, 1.0);
        let o = p0.truncate() / p0.w.max(1e-6);
        let t = p1.truncate() / p1.w.max(1e-6);
        (o, (t - o).normalize_or_zero())
    }
}

/// Draws the infinite 3D grid + X/Y/Z axes on the Z=0 plane over the viewport.
pub fn draw_grid_overlay(painter: &egui::Painter, cam: &OrbitCam, rect: Rect) {
    let half = 10i32;
    let grid_col = Color32::from_rgba_unmultiplied(255, 255, 255, 22);
    for i in -half..=half {
        let f = i as f32;
        if i != 0 {
            if let (Some(a), Some(b)) = (cam.project(Vec3::new(f, -half as f32, 0.0), rect), cam.project(Vec3::new(f, half as f32, 0.0), rect)) {
                painter.line_segment([a, b], Stroke::new(1.0_f32, grid_col));
            }
            if let (Some(a), Some(b)) = (cam.project(Vec3::new(-half as f32, f, 0.0), rect), cam.project(Vec3::new(half as f32, f, 0.0), rect)) {
                painter.line_segment([a, b], Stroke::new(1.0_f32, grid_col));
            }
        }
    }
    // Main axes X (red) and Y (green) on the floor, Z (blue) vertical
    if let (Some(a), Some(b)) = (cam.project(Vec3::new(-half as f32, 0.0, 0.0), rect), cam.project(Vec3::new(half as f32, 0.0, 0.0), rect)) {
        painter.line_segment([a, b], Stroke::new(1.5_f32, theme::AXIS_X.gamma_multiply(0.75)));
    }
    if let (Some(a), Some(b)) = (cam.project(Vec3::new(0.0, -half as f32, 0.0), rect), cam.project(Vec3::new(0.0, half as f32, 0.0), rect)) {
        painter.line_segment([a, b], Stroke::new(1.5_f32, theme::AXIS_Y.gamma_multiply(0.75)));
    }
    if let (Some(a), Some(b)) = (cam.project(Vec3::ZERO, rect), cam.project(Vec3::new(0.0, 0.0, 2.0), rect)) {
        painter.line_segment([a, b], Stroke::new(1.2_f32, theme::AXIS_Z.gamma_multiply(0.65)));
    }
}

/// Draws the 3D gizmo (Move/Rotate/Scale) at the selected object's center and returns the clicked axis (if any).
pub fn draw_gizmo(
    painter: &egui::Painter,
    cam: &OrbitCam,
    rect: Rect,
    origin: Vec3,
    op: TransformOp,
    hover_pos: Option<Pos2>,
) -> Option<AxisConstraint> {
    let o2 = cam.project(origin, rect)?;
    let len = (cam.dist * 0.18).clamp(0.35, 3.0);
    let axes = [
        (Vec3::X, theme::AXIS_X, AxisConstraint::X, "X"),
        (Vec3::Y, theme::AXIS_Y, AxisConstraint::Y, "Y"),
        (Vec3::Z, theme::AXIS_Z, AxisConstraint::Z, "Z"),
    ];
    let mut hit_axis = None;
    for (dir, col, ac, lbl) in axes {
        if let Some(tip) = cam.project(origin + dir * len, rect) {
            let near = hover_pos.map(|m| dist_seg(m, o2, tip) < 10.0).unwrap_or(false);
            if near {
                hit_axis = Some(ac);
            }
            let w = if near { 3.5_f32 } else { 2.2_f32 };
            let c = if near { Color32::WHITE } else { col };
            painter.line_segment([o2, tip], Stroke::new(w, c));
            match op {
                TransformOp::Move => {
                    painter.circle_filled(tip, if near { 5.5 } else { 4.2 }, c);
                }
                TransformOp::Scale => {
                    let s = if near { 5.0 } else { 4.0 };
                    painter.rect_filled(Rect::from_center_size(tip, EguiVec2::splat(s * 2.0)), 1.0, c);
                }
                TransformOp::Rotate => {
                    painter.circle_stroke(tip, if near { 6.0 } else { 4.5 }, Stroke::new(2.0_f32, c));
                }
            }
            painter.text(
                tip + EguiVec2::new(6.0, -6.0),
                egui::Align2::LEFT_BOTTOM,
                lbl,
                egui::FontId::proportional(10.5),
                c,
            );
        }
    }
    painter.circle_filled(o2, 4.0, theme::ACCENT);
    hit_axis
}

/// Draws light markers for selected objects, lights and curves.
pub fn draw_object_markers(
    painter: &egui::Painter,
    cam: &OrbitCam,
    rect: Rect,
    objects: &[serde_json::Value],
    selected: &[usize],
) {
    for (i, o) in objects.iter().enumerate() {
        if o.get("hide").and_then(|v| v.as_bool()).unwrap_or(false) {
            continue;
        }
        let loc = crate::ui::state::arr3(o.get("loc"), [0.0; 3]);
        let kind = o.get("kind").and_then(|v| v.as_str()).unwrap_or("mesh");
        let is_sel = selected.contains(&i);
        if let Some(p) = cam.project(loc, rect) {
            if kind == "light" {
                let col = if is_sel { theme::ACCENT } else { Color32::from_rgb(255, 224, 130) };
                painter.circle_stroke(p, 7.0, Stroke::new(1.5_f32, col));
                painter.circle_filled(p, 2.5, col);
            } else if kind == "curve" {
                if let Some(pts) = o.get("points").and_then(|v| v.as_array()) {
                    let mut prev: Option<Pos2> = None;
                    for pt in pts {
                        let q = loc + crate::ui::state::arr3(pt.get("p"), [0.0; 3]);
                        if let Some(sp) = cam.project(q, rect) {
                            if let Some(pr) = prev {
                                painter.line_segment([pr, sp], Stroke::new(1.8_f32, if is_sel { theme::ACCENT } else { theme::TEXT_MUTED }));
                            }
                            painter.circle_filled(sp, 3.0, theme::ACCENT);
                            prev = Some(sp);
                        }
                    }
                }
            } else if is_sel {
                painter.circle_stroke(p, 6.0, Stroke::new(1.6_f32, theme::ACCENT));
            }
        }
    }
}

/// Computes the modal transform delta from the mouse offset or the typed numeric value.
pub fn compute_modal_transform(
    mt: &ModalTransform,
    mouse: Pos2,
    cam: &OrbitCam,
    orig_loc: Vec3,
    orig_rot: Vec3,
    orig_scale: Vec3,
) -> (Vec3, Vec3, Vec3) {
    let delta_px = mouse - mt.start_mouse;
    let typed: Option<f32> = mt.num_input.trim().parse::<f32>().ok();
    match mt.op {
        TransformOp::Move => {
            let delta = if let Some(val) = typed {
                match mt.axis {
                    AxisConstraint::X => Vec3::new(val, 0.0, 0.0),
                    AxisConstraint::Y => Vec3::new(0.0, val, 0.0),
                    AxisConstraint::Z => Vec3::new(0.0, 0.0, val),
                    _ => Vec3::new(val, 0.0, 0.0),
                }
            } else {
                let eye = cam.eye();
                let fwd = (cam.target - eye).normalize_or_zero();
                let up = if fwd.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
                let right = fwd.cross(up).normalize_or_zero();
                let cam_up = right.cross(fwd).normalize_or_zero();
                let s = cam.dist * 0.0022;
                let world_d = right * (delta_px.x * s) - cam_up * (delta_px.y * s);
                world_d * mt.axis.mask()
            };
            (orig_loc + delta, orig_rot, orig_scale)
        }
        TransformOp::Rotate => {
            let rad = if let Some(deg) = typed {
                deg.to_radians()
            } else {
                delta_px.x * 0.012
            };
            let dr = match mt.axis {
                AxisConstraint::X => Vec3::new(rad, 0.0, 0.0),
                AxisConstraint::Y => Vec3::new(0.0, rad, 0.0),
                AxisConstraint::Z | AxisConstraint::Free => Vec3::new(0.0, 0.0, rad),
                AxisConstraint::PlaneYZ => Vec3::new(rad, 0.0, 0.0),
                AxisConstraint::PlaneXZ => Vec3::new(0.0, rad, 0.0),
                AxisConstraint::PlaneXY => Vec3::new(0.0, 0.0, rad),
            };
            (orig_loc, orig_rot + dr, orig_scale)
        }
        TransformOp::Scale => {
            let fac = if let Some(val) = typed {
                val.max(0.01)
            } else {
                (1.0 + delta_px.x * 0.006).max(0.05)
            };
            let m = mt.axis.mask();
            let sf = Vec3::new(
                if m.x > 0.5 { fac } else { 1.0 },
                if m.y > 0.5 { fac } else { 1.0 },
                if m.z > 0.5 { fac } else { 1.0 },
            );
            (orig_loc, orig_rot, orig_scale * sf)
        }
    }
}

/// 3D navigation cube / gizmo in the viewport's top-right corner.
/// Returns `true` if the user clicked an axis to align the view.
pub fn draw_nav_gizmo(ui: &egui::Ui, painter: &egui::Painter, cam: &mut OrbitCam, rect: Rect) -> bool {
    let center = Pos2::new(rect.right() - 52.0, rect.top() + 52.0);
    let radius = 34.0;
    let gizmo_rect = Rect::from_center_size(center, EguiVec2::splat(radius * 2.3));
    let resp = ui.interact(gizmo_rect, ui.make_persistent_id("nav_axis_gizmo"), egui::Sense::click());

    painter.circle_filled(center, radius + 6.0, theme::BG_FLOATING);
    painter.circle_stroke(center, radius + 6.0, Stroke::new(1.0_f32, theme::BORDER));

    let eye = cam.eye();
    let fwd = (cam.target - eye).normalize_or_zero();
    let up = if fwd.z.abs() > 0.995 { Vec3::Y } else { Vec3::Z };
    let right = fwd.cross(up).normalize_or_zero();
    let cam_up = right.cross(fwd).normalize_or_zero();

    let mut handles = [
        (Vec3::X, "+X", theme::AXIS_X, true, 0u8),
        (-Vec3::X, "-X", theme::AXIS_X.gamma_multiply(0.55), false, 1u8),
        (Vec3::Y, "+Y", theme::AXIS_Y, true, 2u8),
        (-Vec3::Y, "-Y", theme::AXIS_Y.gamma_multiply(0.55), false, 3u8),
        (Vec3::Z, "+Z", theme::AXIS_Z, true, 4u8),
        (-Vec3::Z, "-Z", theme::AXIS_Z.gamma_multiply(0.55), false, 5u8),
    ];
    // Sort from farthest to closest to the camera
    handles.sort_by(|a, b| {
        let da = a.0.dot(fwd);
        let db = b.0.dot(fwd);
        db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
    });

    let hover = resp.hover_pos();
    let mut clicked_id: Option<u8> = None;
    for (dir, lbl, col, pos_axis, id) in handles {
        let sx = dir.dot(right) * (radius - 7.0);
        let sy = -dir.dot(cam_up) * (radius - 7.0);
        let tip = center + EguiVec2::new(sx, sy);
        if pos_axis {
            painter.line_segment([center, tip], Stroke::new(1.8_f32, col));
        }
        let r_dot = if pos_axis { 8.0 } else { 5.5 };
        let is_hov = hover.map(|m| m.distance(tip) <= r_dot + 3.0).unwrap_or(false);
        if is_hov && resp.clicked() {
            clicked_id = Some(id);
        }
        painter.circle_filled(tip, if is_hov { r_dot + 1.5 } else { r_dot }, col);
        if is_hov {
            painter.circle_stroke(tip, r_dot + 2.0, Stroke::new(1.2_f32, Color32::WHITE));
        }
        if pos_axis {
            painter.text(tip, egui::Align2::CENTER_CENTER, &lbl[1..], egui::FontId::proportional(9.5), Color32::from_rgb(16, 16, 20));
        }
    }

    if let Some(id) = clicked_id {
        match id {
            0 => cam.set_view_right(),
            1 => cam.set_view_left(),
            2 => cam.set_view_back(),
            3 => cam.set_view_front(),
            4 => cam.set_view_top(),
            5 => cam.set_view_bottom(),
            _ => {}
        }
        return true;
    }
    false
}

/// Exact per-pixel picking using the GPU `object` pass (ID 0 = background, id = obj_idx + 1).
pub fn pick_object_by_id(obj_ids: &[u16], w: u32, h: u32, mouse: Pos2, rect: Rect) -> Option<usize> {
    if obj_ids.len() != (w * h) as usize || w == 0 || h == 0 {
        return None;
    }
    let u = ((mouse.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 0.9999);
    let v = ((mouse.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 0.9999);
    let px = (u * w as f32) as u32;
    let py = (v * h as f32) as u32;
    let id = obj_ids[(py * w + px) as usize];
    if id > 0 { Some((id - 1) as usize) } else { None }
}

/// Draws a fast amber outline (4 neighbours, <2 ms on Retina) over the RGBA texture around the selected objects.
pub fn composite_selection_outline(rgba: &mut [u8], w: u32, h: u32, obj_ids: &[u16], selected: &[usize]) {
    if selected.is_empty() || obj_ids.len() != (w * h) as usize || rgba.len() != (w * h * 4) as usize || w < 3 || h < 3 {
        return;
    }
    let (wu, hu) = (w as usize, h as usize);
    let [ar, ag, ab] = [theme::ACCENT.r(), theme::ACCENT.g(), theme::ACCENT.b()];
    let mut is_sel = [false; 1024];
    for &s in selected {
        if s + 1 < is_sel.len() {
            is_sel[s + 1] = true;
        }
    }
    for y in 1..hu - 1 {
        let row = y * wu;
        for x in 1..wu - 1 {
            let idx = row + x;
            let id = obj_ids[idx] as usize;
            if id == 0 || id >= is_sel.len() || !is_sel[id] {
                continue;
            }
            if obj_ids[idx - 1] as usize != id
                || obj_ids[idx + 1] as usize != id
                || obj_ids[idx - wu] as usize != id
                || obj_ids[idx + wu] as usize != id
            {
                let p = idx * 4;
                rgba[p] = ar;
                rgba[p + 1] = ag;
                rgba[p + 2] = ab;
                rgba[p + 3] = 255;
            }
        }
    }
}

/// Fast picking by projected distance + radius when the `object` pass is not available.
pub fn pick_object_fallback(
    cam: &OrbitCam,
    rect: Rect,
    mouse: Pos2,
    objects: &[serde_json::Value],
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (i, o) in objects.iter().enumerate() {
        if o.get("hide").and_then(|v| v.as_bool()).unwrap_or(false) {
            continue;
        }
        let loc = crate::ui::state::arr3(o.get("loc"), [0.0; 3]);
        if let Some(sp) = cam.project(loc, rect) {
            let d = sp.distance(mouse);
            if d < 36.0 && best.map(|(_, bd)| d < bd).unwrap_or(true) {
                best = Some((i, d));
            }
        }
    }
    best.map(|(i, _)| i)
}

fn dist_seg(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len2 = ab.length_sq().max(1e-6);
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Draws agent presence camera frusta (`<scene_dir>/.lampiao_presence.json`, written by `lampiao look` / MCP)
/// and 3D pinned review comments (`<scene_dir>/review.json`) directly in the 3D viewport.
pub fn draw_agent_presence_and_pins(
    painter: &egui::Painter,
    cam: &OrbitCam,
    rect: Rect,
    scene_dir: Option<&std::path::Path>,
) {
    let Some(dir) = scene_dir else { return };

    // 1. Agent Presence Frusta (inspired by dsh-blender-plugin)
    let pres_path = dir.join(".lampiao_presence.json");
    if let Ok(txt) = std::fs::read_to_string(&pres_path) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
            let aid = v.get("agent_id").and_then(|s| s.as_str()).unwrap_or("A1");
            if let Some(cams) = v.get("cameras").and_then(|c| c.as_array()) {
                let col = Color32::from_rgba_unmultiplied(72, 198, 255, 190);
                let stroke = Stroke::new(1.25_f32, col);
                for c in cams.iter().take(4) {
                    let pos = crate::ui::state::arr3(c.get("pos"), [0.0; 3]);
                    let tgt = crate::ui::state::arr3(c.get("target"), [0.0; 3]);
                    let label = c.get("label").and_then(|s| s.as_str()).unwrap_or("cam");
                    let fwd = (tgt - pos).normalize_or_zero();
                    if fwd.length_squared() < 0.5 { continue; }
                    let up_ref = if fwd.z.abs() < 0.95 { Vec3::Z } else { Vec3::Y };
                    let right = fwd.cross(up_ref).normalize_or_zero();
                    let up = right.cross(fwd).normalize_or_zero();
                    let d = 0.45f32;
                    let w = 0.28f32;
                    let h = 0.18f32;
                    let c_far = pos + fwd * d;
                    let corners = [
                        c_far - right * w + up * h,
                        c_far + right * w + up * h,
                        c_far + right * w - up * h,
                        c_far - right * w - up * h,
                    ];
                    if let Some(p0) = cam.project(pos, rect) {
                        let proj: Vec<Option<Pos2>> = corners.iter().map(|&pt| cam.project(pt, rect)).collect();
                        for cp in proj.iter().flatten() {
                            painter.line_segment([p0, *cp], stroke);
                        }
                        for k in 0..4 {
                            if let (Some(a), Some(b)) = (proj[k], proj[(k + 1) % 4]) {
                                painter.line_segment([a, b], stroke);
                            }
                        }
                        painter.text(
                            p0 + EguiVec2::new(6.0, -8.0),
                            egui::Align2::LEFT_CENTER,
                            format!("{aid}·{label}"),
                            egui::FontId::monospace(10.0),
                            col,
                        );
                    }
                }
            }
        }
    }

    // 2. 3D Pinned Review Comments (`review.json`, inspired by raea)
    let rev_path = dir.join("review.json");
    if let Ok(txt) = std::fs::read_to_string(&rev_path) {
        if let Ok(pins) = serde_json::from_str::<Vec<serde_json::Value>>(&txt) {
            let pin_col = Color32::from_rgb(245, 168, 45);
            let markup_col = Color32::from_rgb(255, 86, 68);
            for (i, pin) in pins.iter().enumerate() {
                let pos = crate::ui::state::arr3(pin.get("pos"), [0.0; 3]);
                let msg = pin.get("text").and_then(|s| s.as_str()).unwrap_or("");
                let is_markup = pin.get("source").and_then(|s| s.as_str()) == Some("markup");
                let col = if is_markup { markup_col } else { pin_col };
                if let Some(sp) = cam.project(pos, rect) {
                    painter.circle_filled(sp, 5.0, col);
                    painter.circle_stroke(sp, 6.5, Stroke::new(1.0_f32, Color32::BLACK));
                    let lbl = if is_markup {
                        format!("#{} [markup] {}", i + 1, msg)
                    } else {
                        format!("#{} {}", i + 1, msg)
                    };
                    painter.text(
                        sp + EguiVec2::new(9.0, 0.0),
                        egui::Align2::LEFT_CENTER,
                        lbl,
                        egui::FontId::proportional(11.0),
                        col,
                    );
                }
            }
        }
    }
}

/// Exports the current GUI selection scope to `<scene_dir>/.lampiao_selection.json` (for agent scoped edits).
pub fn write_selection_scope(scene_dir: Option<&std::path::Path>, objects: &[serde_json::Value], selected: &[usize]) {
    let Some(dir) = scene_dir else { return };
    let names: Vec<&str> = selected
        .iter()
        .filter_map(|&i| objects.get(i).and_then(|o| o.get("name")).and_then(|n| n.as_str()))
        .collect();
    let payload = serde_json::json!({
        "selected_indices": selected,
        "selected_names": names,
    });
    let _ = std::fs::write(dir.join(".lampiao_selection.json"), payload.to_string());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_cam_projects_the_origin_at_the_center() {
        let cam = OrbitCam { target: Vec3::ZERO, yaw: 0.0, pitch: 0.0, dist: 5.0, lens: 50.0, ortho: false };
        let rect = Rect::from_min_size(Pos2::ZERO, EguiVec2::new(800.0, 600.0));
        let p = cam.project(Vec3::ZERO, rect).expect("origin visible");
        assert!((p.x - 400.0).abs() < 1.0);
        assert!((p.y - 300.0).abs() < 1.0);
    }

    #[test]
    fn numeric_modal_transform_locks_the_axis() {
        let cam = OrbitCam::default();
        let mt = ModalTransform {
            op: TransformOp::Move,
            axis: AxisConstraint::Z,
            start_mouse: Pos2::ZERO,
            num_input: "2.5".into(),
            orig_transforms: vec![],
            from_gizmo_drag: false,
        };
        let (loc, rot, scale) = compute_modal_transform(&mt, Pos2::new(100.0, 50.0), &cam, Vec3::ZERO, Vec3::ZERO, Vec3::ONE);
        assert!((loc - Vec3::new(0.0, 0.0, 2.5)).length() < 1e-5);
        assert_eq!(rot, Vec3::ZERO);
        assert_eq!(scale, Vec3::ONE);
    }
}
