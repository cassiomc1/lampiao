//! Tema escuro minimalista "Lampião Dark" para a interface gráfica.
use egui::{Color32, FontId, Margin, Rounding, Stroke, Style, TextStyle, Visuals};

pub const BG_VIEWPORT: Color32 = Color32::from_rgb(0x12, 0x12, 0x15);
pub const BG_PANEL: Color32 = Color32::from_rgb(0x1A, 0x1A, 0x1F);
pub const BG_WIDGET: Color32 = Color32::from_rgb(0x23, 0x23, 0x2A);
pub const BG_HOVER: Color32 = Color32::from_rgb(0x2C, 0x2C, 0x36);
pub const BORDER: Color32 = Color32::from_rgb(0x2E, 0x2E, 0x38);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xEA, 0xEA, 0xF0);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x8E, 0x8E, 0x9E);
pub const ACCENT: Color32 = Color32::from_rgb(0xE5, 0x9A, 0x3C);
pub const ACCENT_DIM: Color32 = Color32::from_rgb(0x5A, 0x3D, 0x1A);
pub const AXIS_X: Color32 = Color32::from_rgb(0xE0, 0x5A, 0x5A);
pub const AXIS_Y: Color32 = Color32::from_rgb(0x5E, 0xC2, 0x69);
pub const AXIS_Z: Color32 = Color32::from_rgb(0x53, 0x90, 0xE8);
pub const ERR_RED: Color32 = Color32::from_rgb(0xE0, 0x52, 0x52);
#[allow(dead_code)]
pub const OK_GREEN: Color32 = Color32::from_rgb(0x58, 0xC4, 0x72);

/// Aplica o tema escuro minimalista no contexto egui.
pub fn apply(ctx: &egui::Context) {
    let mut style = Style::default();
    let mut v = Visuals::dark();
    v.override_text_color = Some(TEXT_PRIMARY);
    v.panel_fill = BG_PANEL;
    v.window_fill = BG_PANEL;
    v.extreme_bg_color = BG_VIEWPORT;
    v.faint_bg_color = BG_WIDGET;
    v.code_bg_color = BG_VIEWPORT;
    v.window_stroke = Stroke::new(1.0_f32, BORDER);
    v.window_rounding = Rounding::same(6.0);
    v.menu_rounding = Rounding::same(5.0);
    v.selection.bg_fill = ACCENT_DIM;
    v.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    v.hyperlink_color = ACCENT;

    v.widgets.noninteractive.bg_fill = BG_PANEL;
    v.widgets.noninteractive.weak_bg_fill = BG_WIDGET;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_MUTED);
    v.widgets.noninteractive.rounding = Rounding::same(4.0);

    v.widgets.inactive.bg_fill = BG_WIDGET;
    v.widgets.inactive.weak_bg_fill = BG_WIDGET;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    v.widgets.inactive.rounding = Rounding::same(4.0);

    v.widgets.hovered.bg_fill = BG_HOVER;
    v.widgets.hovered.weak_bg_fill = BG_HOVER;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    v.widgets.hovered.rounding = Rounding::same(4.0);

    v.widgets.active.bg_fill = ACCENT_DIM;
    v.widgets.active.weak_bg_fill = ACCENT_DIM;
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.active.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    v.widgets.active.rounding = Rounding::same(4.0);

    v.widgets.open.bg_fill = BG_HOVER;
    v.widgets.open.weak_bg_fill = BG_HOVER;
    v.widgets.open.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.open.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);

    style.visuals = v;
    style.spacing.item_spacing = egui::vec2(6.0, 5.0);
    style.spacing.window_margin = Margin::same(8.0);
    style.spacing.button_padding = egui::vec2(7.0, 3.0);
    style.spacing.indent = 14.0;
    style.text_styles = [
        (TextStyle::Heading, FontId::proportional(14.0)),
        (TextStyle::Body, FontId::proportional(12.5)),
        (TextStyle::Monospace, FontId::monospace(11.5)),
        (TextStyle::Button, FontId::proportional(12.0)),
        (TextStyle::Small, FontId::proportional(10.5)),
    ]
    .into();
    ctx.set_style(style);
}
