//! Tema escuro minimalista refinado "Lampião Dark" para a interface gráfica.
use egui::{Color32, FontId, Margin, Rounding, Shadow, Stroke, Style, TextStyle, Visuals};

pub const BG_VIEWPORT: Color32 = Color32::from_rgb(0x11, 0x11, 0x14);
pub const BG_PANEL: Color32 = Color32::from_rgb(0x18, 0x18, 0x1D);
pub const BG_WIDGET: Color32 = Color32::from_rgb(0x21, 0x21, 0x28);
pub const BG_HOVER: Color32 = Color32::from_rgb(0x2B, 0x2B, 0x35);
pub const BG_FLOATING: Color32 = Color32::from_rgba_premultiplied(0x16, 0x16, 0x1C, 224);
pub const BORDER: Color32 = Color32::from_rgb(0x2B, 0x2B, 0x36);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xEE, 0xEE, 0xF4);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x8C, 0x8C, 0x9E);
pub const ACCENT: Color32 = Color32::from_rgb(0xE5, 0x9A, 0x3C);
pub const ACCENT_DIM: Color32 = Color32::from_rgb(0x52, 0x36, 0x15);
pub const AXIS_X: Color32 = Color32::from_rgb(0xE0, 0x5A, 0x5A);
pub const AXIS_Y: Color32 = Color32::from_rgb(0x5E, 0xC2, 0x69);
pub const AXIS_Z: Color32 = Color32::from_rgb(0x53, 0x90, 0xE8);
pub const ERR_RED: Color32 = Color32::from_rgb(0xE0, 0x52, 0x52);
#[allow(dead_code)]
pub const OK_GREEN: Color32 = Color32::from_rgb(0x58, 0xC4, 0x72);

/// Aplica o tema escuro minimalista refinado no contexto egui.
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
    v.window_rounding = Rounding::same(7.0);
    v.menu_rounding = Rounding::same(6.0);
    v.window_shadow = Shadow {
        offset: egui::vec2(0.0, 4.0),
        blur: 14.0,
        spread: 0.0,
        color: Color32::from_black_alpha(110),
    };
    v.popup_shadow = Shadow {
        offset: egui::vec2(0.0, 3.0),
        blur: 10.0,
        spread: 0.0,
        color: Color32::from_black_alpha(100),
    };
    v.selection.bg_fill = ACCENT_DIM;
    v.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    v.hyperlink_color = ACCENT;

    v.widgets.noninteractive.bg_fill = BG_PANEL;
    v.widgets.noninteractive.weak_bg_fill = BG_WIDGET;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_MUTED);
    v.widgets.noninteractive.rounding = Rounding::same(5.0);

    v.widgets.inactive.bg_fill = BG_WIDGET;
    v.widgets.inactive.weak_bg_fill = BG_WIDGET;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    v.widgets.inactive.rounding = Rounding::same(5.0);

    v.widgets.hovered.bg_fill = BG_HOVER;
    v.widgets.hovered.weak_bg_fill = BG_HOVER;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    v.widgets.hovered.rounding = Rounding::same(5.0);

    v.widgets.active.bg_fill = ACCENT_DIM;
    v.widgets.active.weak_bg_fill = ACCENT_DIM;
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.active.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    v.widgets.active.rounding = Rounding::same(5.0);

    v.widgets.open.bg_fill = BG_HOVER;
    v.widgets.open.weak_bg_fill = BG_HOVER;
    v.widgets.open.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.open.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);

    style.visuals = v;
    style.spacing.item_spacing = egui::vec2(6.0, 5.0);
    style.spacing.window_margin = Margin::same(10.0);
    style.spacing.button_padding = egui::vec2(8.0, 3.5);
    style.spacing.indent = 12.0;
    style.spacing.slider_width = 110.0;
    style.text_styles = [
        (TextStyle::Heading, FontId::proportional(13.5)),
        (TextStyle::Body, FontId::proportional(12.2)),
        (TextStyle::Monospace, FontId::monospace(11.2)),
        (TextStyle::Button, FontId::proportional(11.8)),
        (TextStyle::Small, FontId::proportional(10.2)),
    ]
    .into();
    ctx.set_style(style);
}
