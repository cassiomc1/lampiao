//! Finish materials for `lampiao plan`: a small library of architectural finishes (concrete, wood floor, paint,
//! glass, tiles, pool mosaic, water, brick, stone, marble, grass, metal) and the seamless PNG textures behind them.
//!
//! A finish is named by a short spec: `concrete`, `wood`, `wood:walnut`, `paint:#e8e2d6`, `paint:sage`,
//! `tile:white:0.3`, `pool_tile`, `glass`, `water`, `brick`, `stone`, `marble`, `grass`, `steel`… or any Lampião
//! preset (`preset:<name>` or the bare preset name). Textures are periodic (they tile without seams), sRGB PNG,
//! 512 px, and each covers a known size in meters, so the builder writes UVs in texture repeats: a 20 cm tile is
//! 20 cm wherever it is. Plain image textures survive every export (GLB, USD, OBJ), unlike node graphs.

use anyhow::{bail, Result};
use serde_json::{json, Value};

/// A resolved finish: the material JSON for the scene, its texture (if any) and the texture's size in meters.
#[derive(Clone, Debug)]
pub struct Finish {
    /// material key in the scene (`concrete`, `paint_e8e2d6`, `tile_ffffff_0.30`…)
    pub key: String,
    /// material JSON (texture paths relative to the scene folder)
    pub mat: Value,
    /// meters covered by one texture repeat (u, v)
    pub tile_m: [f64; 2],
    /// texture to write: (kind, colors, tile size in meters)
    pub tex: Option<Tex>,
    /// short label for reports and IFC (`Concrete`, `Oak wood`…)
    pub label: String,
    /// approximate density for quantity take-off (kg/m³), when the finish is a solid material
    pub density: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Tex {
    Concrete([f64; 3]),
    Planks { color: [f64; 3], plank_w: f64, plank_l: f64 },
    Grain([f64; 3]),
    Tiles { color: [f64; 3], grout: [f64; 3], n: usize },
    Brick { color: [f64; 3], mortar: [f64; 3] },
    Stone([f64; 3]),
    Marble([f64; 3]),
    Grass([f64; 3]),
    Noise([f64; 3], f64),
    /// a texture image given by the plan (path relative to plan.json); its luminance becomes the height map
    Image(String),
}

const NAMED: &[(&str, [u8; 3])] = &[
    ("white", [242, 240, 235]),
    ("offwhite", [232, 226, 214]),
    ("charcoal", [48, 50, 54]),
    ("graphite", [70, 72, 76]),
    ("ivory", [238, 232, 212]),
    ("beige", [214, 199, 172]),
    ("sand", [204, 186, 150]),
    ("gray", [150, 150, 148]),
    ("grey", [150, 150, 148]),
    ("lightgray", [196, 196, 192]),
    ("darkgray", [80, 80, 82]),
    ("graphite", [58, 60, 64]),
    ("black", [28, 28, 30]),
    ("terracotta", [184, 98, 66]),
    ("red", [170, 40, 36]),
    ("sage", [156, 170, 140]),
    ("green", [70, 120, 70]),
    ("olive", [120, 118, 72]),
    ("navy", [36, 52, 86]),
    ("blue", [60, 110, 170]),
    ("skyblue", [150, 196, 226]),
    ("pool", [64, 156, 196]),
    ("teal", [40, 120, 120]),
    ("yellow", [226, 190, 80]),
    ("ochre", [196, 146, 60]),
    ("brown", [110, 76, 50]),
    ("pink", [222, 170, 170]),
    // Portuguese names, as an agent may pass them from a brief
    ("branco", [242, 240, 235]),      // pt-ok
    ("cinza", [150, 150, 148]),       // pt-ok
    ("preto", [28, 28, 30]),          // pt-ok
    ("azul", [60, 110, 170]),         // pt-ok
    ("verde", [70, 120, 70]),         // pt-ok
    ("vermelho", [170, 40, 36]),      // pt-ok
    ("amarelo", [226, 190, 80]),      // pt-ok
    ("marrom", [110, 76, 50]),        // pt-ok
    ("areia", [204, 186, 150]),       // pt-ok
];

/// Portuguese and other aliases of finish names.
const ALIASES: &[(&str, &str)] = &[
    ("concreto", "concrete"),         // pt-ok
    ("cimento", "concrete"),          // pt-ok
    ("madeira", "wood"),              // pt-ok
    ("piso_madeira", "wood"),         // pt-ok
    ("tinta", "paint"),               // pt-ok
    ("pintura", "paint"),             // pt-ok
    ("vidro", "glass"),               // pt-ok
    ("vidro_fosco", "frosted_glass"), // pt-ok
    ("agua", "water"),                // pt-ok
    ("água", "water"),                // pt-ok
    ("azulejo", "tile"),              // pt-ok
    ("ladrilho", "tile"),             // pt-ok
    ("porcelanato", "tile"),          // pt-ok
    ("piscina", "pool_tile"),         // pt-ok
    ("pastilha", "pool_tile"),        // pt-ok
    ("tijolo", "brick"),              // pt-ok
    ("pedra", "stone"),               // pt-ok
    ("marmore", "marble"),            // pt-ok
    ("mármore", "marble"),            // pt-ok
    ("grama", "grass"),               // pt-ok
    ("aco", "steel"),                 // pt-ok
    ("aço", "steel"),                 // pt-ok
    ("aluminio", "aluminum"),         // pt-ok
    ("gesso", "plaster"),             // pt-ok
    ("reboco", "plaster"),            // pt-ok
    ("timber", "wood_solid"),
    ("lumber", "wood_solid"),
    ("parquet", "wood"),
    ("tiles", "tile"),
    ("mosaic", "pool_tile"),
    ("lawn", "grass"),
    ("stainless", "steel"),
    ("aluminium", "aluminum"),
];

fn srgb(c: [u8; 3]) -> [f64; 3] {
    [c[0] as f64 / 255.0, c[1] as f64 / 255.0, c[2] as f64 / 255.0]
}

fn to_linear(c: f64) -> f64 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// A color by name or `#rrggbb` (sRGB 0..1).
pub fn color(s: &str) -> Option<[f64; 3]> {
    let s = s.trim().to_ascii_lowercase();
    if let Some(h) = s.strip_prefix('#') {
        if h.len() == 6 {
            let v = u32::from_str_radix(h, 16).ok()?;
            return Some(srgb([(v >> 16) as u8, (v >> 8) as u8, v as u8]));
        }
        return None;
    }
    NAMED.iter().find(|(n, _)| *n == s).map(|(_, c)| srgb(*c))
}

fn hex(c: [f64; 3]) -> String {
    format!("{:02x}{:02x}{:02x}", (c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8)
}

fn textured(key: String, label: &str, tex: Tex, tile_m: [f64; 2], rough: f64, bump: f64, density: Option<f64>) -> Finish {
    let mut mat = json!({"albedo_tex": format!("textures/{key}.png"), "rough": rough});
    if bump > 0.0 {
        mat["bump_tex"] = json!(format!("textures/{key}_h.png"));
        mat["bump"] = json!(bump);
    }
    Finish { key, mat, tile_m, tex: Some(tex), label: label.into(), density }
}

fn plain(key: String, label: &str, mat: Value, density: Option<f64>) -> Finish {
    Finish { key, mat, tile_m: [1.0, 1.0], tex: None, label: label.into(), density }
}

/// Resolves a finish spec. Unknown names are an error that lists the known ones.
pub fn finish(spec: &str) -> Result<Finish> {
    let raw = spec.trim();
    // image:<file>[@tile_m]: a texture image (a photo, or one made by an image model), tiled every tile_m meters
    // `get` instead of slicing: a non-ASCII finish name may have no char boundary at byte 6 (pt-ok: "tijolão")
    if let Some(rest) = raw.get(..6).filter(|p| p.eq_ignore_ascii_case("image:")).map(|_| raw[6..].trim()) {
        let (path, tile) = match rest.rsplit_once('@') {
            Some((p, t)) => match t.trim().parse::<f64>() {
                Ok(tile) => (p.trim(), tile),
                // "foto@2x.png": the @ belongs to the file name
                Err(_) if std::path::Path::new(t.trim()).extension().is_some() => (rest, 1.0),
                Err(_) => bail!("finish \"{raw}\": the tile size after @ must be meters, e.g. image:marble.jpg@1.5"),
            },
            None => (rest, 1.0),
        };
        if path.is_empty() || !(tile > 0.0) {
            bail!("finish \"{raw}\": write image:<file>[@tile_m]");
        }
        let stem = std::path::Path::new(path).file_stem().and_then(|x| x.to_str()).unwrap_or("image");
        let stem: String = stem.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
        let mut h: u64 = 0xcbf29ce484222325;
        for b in format!("{path}@{tile}").bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        let key = format!("img_{stem}_{:06x}", h & 0xffffff);
        return Ok(textured(key, stem.as_str(), Tex::Image(path.to_string()), [tile, tile], 0.6, 0.15, None));
    }
    let lower = raw.to_ascii_lowercase();
    let mut parts = lower.splitn(3, ':');
    let head0 = parts.next().unwrap_or("").replace([' ', '-'], "_");
    let head = ALIASES.iter().find(|(a, _)| *a == head0).map(|(_, b)| b.to_string()).unwrap_or(head0);
    let a1 = parts.next().map(|s| s.to_string());
    let a2 = parts.next().map(|s| s.to_string());
    let col = |d: [f64; 3]| -> Result<[f64; 3]> {
        match &a1 {
            Some(c) if !c.is_empty() => color(c).ok_or_else(|| anyhow::anyhow!("finish \"{raw}\": unknown color \"{c}\" (a name like white, sage, navy, or #rrggbb)")),
            _ => Ok(d),
        }
    };
    Ok(match head.as_str() {
        "concrete" => {
            let c = col(srgb([150, 148, 142]))?;
            textured(format!("concrete_{}", hex(c)), "Concrete", Tex::Concrete(c), [2.0, 2.0], 0.85, 0.25, Some(2400.0))
        }
        "polished_concrete" => {
            let c = col(srgb([160, 158, 152]))?;
            textured(format!("pconcrete_{}", hex(c)), "Polished concrete", Tex::Concrete(c), [2.0, 2.0], 0.3, 0.05, Some(2400.0))
        }
        "wood" | "wood_solid" => {
            let (c, label) = match a1.as_deref() {
                None | Some("") | Some("oak") | Some("carvalho") => (srgb([168, 122, 78]), "Oak wood"), // pt-ok
                Some("walnut") | Some("nogueira") => (srgb([104, 70, 46]), "Walnut wood"),             // pt-ok
                Some("pine") | Some("pinus") => (srgb([206, 168, 116]), "Pine wood"),
                Some("teak") | Some("teca") => (srgb([150, 96, 52]), "Teak wood"),
                Some("ipe") | Some("ipê") => (srgb([122, 78, 48]), "Ipe wood"), // pt-ok
                Some(other) => (color(other).ok_or_else(|| anyhow::anyhow!("finish \"{raw}\": wood species oak, walnut, pine, teak, ipe or a color"))?, "Wood"),
            };
            if head == "wood_solid" {
                textured(format!("woodsolid_{}", hex(c)), label, Tex::Grain(c), [1.0, 1.0], 0.5, 0.1, Some(700.0))
            } else {
                textured(format!("wood_{}", hex(c)), label, Tex::Planks { color: c, plank_w: 0.15, plank_l: 1.2 }, [1.2, 1.2], 0.45, 0.15, Some(700.0))
            }
        }
        "paint" | "plaster" => {
            let c = col(if head == "plaster" { srgb([236, 232, 224]) } else { srgb([242, 240, 235]) })?;
            let lin = [to_linear(c[0]), to_linear(c[1]), to_linear(c[2])];
            plain(format!("paint_{}", hex(c)), "Paint", json!({"base": lin, "rough": 0.85}), None)
        }
        "tile" | "pool_tile" => {
            let pool = head == "pool_tile";
            let c = col(if pool { srgb([64, 156, 196]) } else { srgb([228, 226, 220]) })?;
            let size = a2.as_deref().and_then(|s| s.parse::<f64>().ok()).unwrap_or(if pool { 0.05 } else { 0.3 }).clamp(0.01, 2.0);
            // a texture holds 4 tiles (8 for mosaic) per side
            let n = if size < 0.08 { 8 } else { 4 };
            let grout = if pool { srgb([226, 232, 232]) } else { srgb([196, 192, 184]) };
            let label = if pool { "Pool mosaic" } else { "Ceramic tile" };
            textured(format!("tile_{}_{}", hex(c), (size * 1000.0).round() as u32), label, Tex::Tiles { color: c, grout, n }, [size * n as f64, size * n as f64], 0.18, 0.3, Some(2000.0))
        }
        "brick" => {
            let c = col(srgb([156, 72, 50]))?;
            textured(format!("brick_{}", hex(c)), "Brick", Tex::Brick { color: c, mortar: srgb([186, 180, 170]) }, [0.45, 0.3], 0.85, 0.5, Some(1900.0))
        }
        "stone" => {
            let c = col(srgb([150, 140, 124]))?;
            textured(format!("stone_{}", hex(c)), "Stone", Tex::Stone(c), [1.5, 1.5], 0.75, 0.5, Some(2600.0))
        }
        "marble" => {
            let c = col(srgb([234, 232, 228]))?;
            textured(format!("marble_{}", hex(c)), "Marble", Tex::Marble(c), [1.5, 1.5], 0.12, 0.0, Some(2700.0))
        }
        "grass" => {
            let c = col(srgb([86, 120, 52]))?;
            textured(format!("grass_{}", hex(c)), "Grass", Tex::Grass(c), [2.0, 2.0], 0.9, 0.3, None)
        }
        "gravel" | "sand" => {
            let c = col(if head == "sand" { srgb([210, 192, 154]) } else { srgb([150, 146, 140]) })?;
            textured(format!("{head}_{}", hex(c)), if head == "sand" { "Sand" } else { "Gravel" }, Tex::Noise(c, if head == "sand" { 0.08 } else { 0.25 }), [1.0, 1.0], 0.95, 0.4, Some(1600.0))
        }
        "glass" => plain("glass".into(), "Glass", json!({"preset": "glass_clear", "transm": 0.95, "rough": 0.02, "ior": 1.5}), Some(2500.0)),
        "frosted_glass" => plain("frosted_glass".into(), "Frosted glass", json!({"preset": "glass_frosted"}), Some(2500.0)),
        "water" => {
            let c = col(srgb([150, 214, 222]))?;
            let lin = [to_linear(c[0]), to_linear(c[1]), to_linear(c[2])];
            plain(format!("water_{}", hex(c)), "Water", json!({"preset": "water", "base": lin, "transm": 0.9, "rough": 0.03, "ior": 1.333}), None)
        }
        "steel" => plain("steel".into(), "Steel", json!({"preset": "brushed_steel"}), Some(7850.0)),
        "aluminum" => plain("aluminum".into(), "Aluminum", json!({"preset": "aluminum"}), Some(2700.0)),
        "metal" => {
            let c = col(srgb([60, 62, 66]))?;
            let lin = [to_linear(c[0]), to_linear(c[1]), to_linear(c[2])];
            plain(format!("metal_{}", hex(c)), "Painted metal", json!({"base": lin, "rough": 0.4, "metal": 0.6}), Some(7850.0))
        }
        "ceramic" => plain("ceramic".into(), "Ceramic", json!({"preset": "ceramic_glazed"}), Some(2000.0)),
        "preset" => {
            let name = a1.unwrap_or_default();
            if crate::presets::find_preset(&name).is_none() {
                bail!("finish \"{raw}\": unknown preset (see `lampiao presets`)");
            }
            plain(format!("preset_{name}"), &name, json!({"preset": name}), None)
        }
        other => {
            if crate::presets::find_preset(other).is_some() {
                plain(format!("preset_{other}"), other, json!({"preset": other}), None)
            } else {
                bail!(
                    "unknown finish \"{raw}\": use concrete, polished_concrete, wood[:oak|walnut|pine|teak|ipe], wood_solid, paint[:color], plaster, tile[:color[:size_m]], pool_tile[:color], brick, stone, marble, grass, gravel, sand, glass, frosted_glass, water, steel, aluminum, metal[:color], ceramic, or a preset name"
                )
            }
        }
    })
}

// ------------------------------------------------------------------ seamless textures

const N: usize = 512;

fn hash(x: i64, y: i64, s: u64) -> f64 {
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ s.wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 29;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Periodic value noise: `period` cells across the texture, so it tiles.
fn vnoise(u: f64, v: f64, period: i64, seed: u64) -> f64 {
    let (x, y) = (u * period as f64, v * period as f64);
    let (x0, y0) = (x.floor() as i64, y.floor() as i64);
    let (fx, fy) = (x - x0 as f64, y - y0 as f64);
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let w = |a: i64| a.rem_euclid(period);
    let c = |dx: i64, dy: i64| hash(w(x0 + dx), w(y0 + dy), seed);
    let (a, b, cc, d) = (c(0, 0), c(1, 0), c(0, 1), c(1, 1));
    let (sx, sy) = (s(fx), s(fy));
    (a + (b - a) * sx) * (1.0 - sy) + (cc + (d - cc) * sx) * sy
}

fn fbm(u: f64, v: f64, base: i64, oct: u32, seed: u64) -> f64 {
    let (mut sum, mut amp, mut norm) = (0.0, 1.0, 0.0);
    for o in 0..oct {
        sum += amp * vnoise(u, v, base << o, seed + o as u64 * 101);
        norm += amp;
        amp *= 0.5;
    }
    sum / norm
}

fn shade(c: [f64; 3], k: f64) -> [f64; 3] {
    [(c[0] * k).clamp(0.0, 1.0), (c[1] * k).clamp(0.0, 1.0), (c[2] * k).clamp(0.0, 1.0)]
}

fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// Renders a texture: (sRGB color, height 0..1) per pixel, row-major, `N`×`N`.
pub fn render(t: &Tex) -> Vec<([f64; 3], f64)> {
    let mut px = Vec::with_capacity(N * N);
    for j in 0..N {
        for i in 0..N {
            let (u, v) = ((i as f64 + 0.5) / N as f64, (j as f64 + 0.5) / N as f64);
            px.push(sample(t, u, v));
        }
    }
    px
}

fn sample(t: &Tex, u: f64, v: f64) -> ([f64; 3], f64) {
    match t {
        Tex::Concrete(c) => {
            let n = fbm(u, v, 8, 5, 1);
            let pores = if hash((u * 512.0) as i64, (v * 512.0) as i64, 7) > 0.985 { 0.82 } else { 1.0 };
            let stain = fbm(u, v, 2, 3, 9);
            (shade(*c, (0.86 + n * 0.24 - (stain - 0.5) * 0.12) * pores), n * pores)
        }
        Tex::Planks { color, plank_w, plank_l } => {
            let tile = 1.2;
            let (rows, cols) = ((tile / plank_w).round() as i64, (tile / plank_l).round().max(1.0) as i64);
            let row = (v * rows as f64).floor() as i64;
            let shift = hash(row, 0, 3) * 0.999;
            let uu = (u + shift).fract();
            let col = (uu * cols as f64).floor() as i64;
            let (fu, fv) = ((uu * cols as f64).fract(), (v * rows as f64).fract());
            let plank_tone = 0.82 + hash(row, col, 5) * 0.3;
            // grain: stretched noise along the plank
            let g = fbm(u, v * 6.0 % 1.0, 4, 4, (row * 31 + col) as u64);
            let grain = 0.9 + 0.2 * ((g * 18.0 + v * rows as f64 * 2.0).sin() * 0.5 + 0.5) * g;
            let seam = fu.min(1.0 - fu) * plank_l * cols as f64 / tile < 0.002 || fv.min(1.0 - fv) * plank_w * rows as f64 / tile < 0.004;
            let k = if seam { 0.45 } else { plank_tone * grain };
            (shade(*color, k), if seam { 0.0 } else { 0.6 + g * 0.4 })
        }
        Tex::Grain(c) => {
            let g = fbm(u, v * 4.0 % 1.0, 4, 4, 11);
            let k = 0.85 + 0.25 * ((g * 22.0 + u * 40.0).sin() * 0.5 + 0.5);
            (shade(*c, k), g)
        }
        Tex::Tiles { color, grout, n } => {
            let n = *n as f64;
            let (cu, cv) = ((u * n).floor() as i64, (v * n).floor() as i64);
            let (fu, fv) = ((u * n).fract(), (v * n).fract());
            let joint = if n > 6.0 { 0.06 } else { 0.02 };
            let edge = fu.min(1.0 - fu).min(fv.min(1.0 - fv));
            if edge < joint {
                (shade(*grout, 0.95 + vnoise(u, v, 64, 4) * 0.1), 0.0)
            } else {
                let tone = 0.93 + hash(cu, cv, 13) * 0.12;
                let bevel = ((edge - joint) / 0.03).min(1.0);
                (shade(*color, tone * (0.92 + 0.08 * bevel) + fbm(u, v, 16, 2, 17) * 0.04), 0.5 + 0.5 * bevel)
            }
        }
        Tex::Brick { color, mortar } => {
            // 2 bricks wide, 4 courses high; 10 mm joints on a 225 × 75 mm module
            let (bu, bv) = (u * 2.0, v * 4.0);
            let row = bv.floor() as i64;
            let uu = bu + if row % 2 == 1 { 0.5 } else { 0.0 };
            let col = uu.floor() as i64;
            let (fu, fv) = (uu.fract(), bv.fract());
            let (ju, jv) = (0.01 / 0.225, 0.01 / 0.075);
            if fu < ju * 0.5 || fu > 1.0 - ju * 0.5 || fv < jv * 0.5 || fv > 1.0 - jv * 0.5 {
                (shade(*mortar, 0.9 + vnoise(u, v, 64, 19) * 0.15), 0.0)
            } else {
                let tone = 0.8 + hash(col.rem_euclid(2), row, 23) * 0.35;
                (shade(*color, tone * (0.9 + fbm(u, v, 16, 3, 29) * 0.2)), 0.7 + fbm(u, v, 32, 2, 31) * 0.3)
            }
        }
        Tex::Stone(c) => {
            // flagstones: periodic Voronoi cells with joints
            let cells = 4i64;
            let (x, y) = (u * cells as f64, v * cells as f64);
            let (cx, cy) = (x.floor() as i64, y.floor() as i64);
            let (mut d1, mut d2, mut id) = (9.0f64, 9.0f64, (0, 0));
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (gx, gy) = (cx + dx, cy + dy);
                    let (wx, wy) = (gx.rem_euclid(cells), gy.rem_euclid(cells));
                    let px = gx as f64 + 0.15 + 0.7 * hash(wx, wy, 37);
                    let py = gy as f64 + 0.15 + 0.7 * hash(wx, wy, 41);
                    let d = ((x - px).powi(2) + (y - py).powi(2)).sqrt();
                    if d < d1 {
                        d2 = d1;
                        d1 = d;
                        id = (wx, wy);
                    } else if d < d2 {
                        d2 = d;
                    }
                }
            }
            if d2 - d1 < 0.05 {
                (shade(*c, 0.55), 0.0)
            } else {
                let tone = 0.8 + hash(id.0, id.1, 43) * 0.35;
                (shade(*c, tone * (0.88 + fbm(u, v, 16, 4, 47) * 0.24)), 0.6 + fbm(u, v, 32, 3, 53) * 0.4)
            }
        }
        Tex::Marble(c) => {
            let n = fbm(u, v, 4, 5, 59);
            let vein = ((u + v + n * 1.6) * std::f64::consts::TAU * 2.0).sin().abs().powf(0.15);
            let k = 0.78 + 0.22 * vein;
            (lerp3(shade(*c, 0.7), *c, k), 0.5)
        }
        Tex::Grass(c) => {
            let n = fbm(u, v, 16, 4, 61);
            let blades = hash((u * 512.0) as i64, (v * 512.0) as i64, 67);
            let k = 0.7 + n * 0.45 + (blades - 0.5) * 0.25;
            let dry = fbm(u, v, 3, 2, 71);
            (lerp3(shade(*c, k), shade([0.55, 0.5, 0.3], k), (dry - 0.6).max(0.0) * 1.5), n * 0.5 + blades * 0.5)
        }
        Tex::Noise(c, amount) => {
            let n = fbm(u, v, 32, 4, 73);
            let g = hash((u * 512.0) as i64, (v * 512.0) as i64, 79);
            (shade(*c, 1.0 + (n - 0.5) * amount * 2.0 + (g - 0.5) * amount), n)
        }
        Tex::Image(_) => ([0.5; 3], 0.5),
    }
}

/// Writes `<key>.png` (and `<key>_h.png` when the finish bumps) into `dir`, unless they exist.
pub fn write_textures(f: &Finish, dir: &std::path::Path, base: &std::path::Path) -> Result<()> {
    let Some(t) = &f.tex else { return Ok(()) };
    let col = dir.join(format!("{}.png", f.key));
    let h = dir.join(format!("{}_h.png", f.key));
    let need_h = f.mat.get("bump_tex").is_some();
    if let Tex::Image(src) = t {
        let sp = base.join(src);
        let img = image::open(&sp).map_err(|e| anyhow::anyhow!("finish image:{src}: cannot read {}: {e}", sp.display()))?;
        let img = if img.width().max(img.height()) > 2048 { img.resize(2048, 2048, image::imageops::FilterType::Lanczos3) } else { img };
        std::fs::create_dir_all(dir)?;
        let rgb = img.to_rgb8();
        rgb.save(&col)?;
        if need_h {
            // height from luminance, stretched to the full range
            let l = img.to_luma8();
            let (lo, hi) = l.pixels().fold((255u8, 0u8), |(a, b), p| (a.min(p.0[0]), b.max(p.0[0])));
            let span = (hi.saturating_sub(lo)).max(1) as f32;
            let hh: Vec<u8> = l.pixels().map(|p| (((p.0[0] - lo) as f32 / span) * 255.0).round() as u8).collect();
            image::save_buffer(&h, &hh, l.width(), l.height(), image::ExtendedColorType::L8)?;
        }
        return Ok(());
    }
    if col.exists() && (!need_h || h.exists()) {
        return Ok(());
    }
    std::fs::create_dir_all(dir)?;
    let px = render(t);
    let mut rgb = Vec::with_capacity(N * N * 3);
    let mut hh = Vec::with_capacity(N * N);
    for (c, ht) in &px {
        for k in 0..3 {
            rgb.push((c[k].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        hh.push((ht.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    image::save_buffer(&col, &rgb, N as u32, N as u32, image::ExtendedColorType::Rgb8)?;
    if need_h {
        image::save_buffer(&h, &hh, N as u32, N as u32, image::ExtendedColorType::L8)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finishes_resolve_with_aliases_and_colors() {
        assert_eq!(finish("concrete").unwrap().tile_m, [2.0, 2.0]);
        assert_eq!(finish("madeira").unwrap().label, "Oak wood"); // pt-ok
        assert_eq!(finish("paint:#ff0000").unwrap().key, "paint_ff0000");
        assert_eq!(finish("paint:sage").unwrap().key, "paint_9caa8c");
        let t = finish("tile:white:0.6").unwrap();
        assert!((t.tile_m[0] - 2.4).abs() < 1e-9, "{:?}", t.tile_m);
        assert_eq!(finish("piscina").unwrap().label, "Pool mosaic"); // pt-ok
        assert!(finish("glass").unwrap().mat["transm"].as_f64().unwrap() > 0.5);
        assert!(finish("brushed_steel").is_ok());
        assert!(finish("unobtainium").is_err());
        assert!(finish("paint:notacolor").is_err());
    }

    #[test]
    fn textures_tile_without_seams() {
        // the left and right columns (and top and bottom rows) must continue each other
        for t in [Tex::Concrete([0.5; 3]), Tex::Stone([0.5; 3]), Tex::Grass([0.3, 0.5, 0.2]), Tex::Marble([0.9; 3])] {
            let px = render(&t);
            let mut diff = 0.0;
            for j in 0..N {
                let (a, b) = (px[j * N].0, px[j * N + N - 1].0);
                diff += (a[0] - b[0]).abs();
            }
            assert!(diff / (N as f64) < 0.08, "{t:?} seam {}", diff / N as f64);
        }
    }
    #[test]
    fn image_finish_keeps_the_path_and_tile_and_derives_a_height_map() {
        let f = finish("image:tex/My Marble.JPG@2.4").unwrap();
        assert!(matches!(&f.tex, Some(Tex::Image(p)) if p == "tex/My Marble.JPG"));
        assert_eq!(f.tile_m, [2.4, 2.4]);
        assert!(f.key.starts_with("img_my_marble_"));
        assert!(finish("image:x.png@big").is_err());
        assert!(matches!(&finish("image:foto@2x.png").unwrap().tex, Some(Tex::Image(p)) if p == "foto@2x.png"));
        // non-ASCII finish names are an ordinary error or finish, never a panic
        let _ = finish("tijolão"); // pt-ok
        let _ = finish("cinzaé"); // pt-ok
        let dir = std::env::temp_dir().join(format!("lampiao_imgfin_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("tex")).unwrap();
        let px: Vec<u8> = (0..16u32 * 16).flat_map(|i| [(i % 256) as u8, 40, 200]).collect();
        image::save_buffer(dir.join("tex/My Marble.JPG.png"), &px, 16, 16, image::ExtendedColorType::Rgb8).unwrap();
        let f = finish("image:tex/My Marble.JPG.png").unwrap();
        write_textures(&f, &dir.join("out"), &dir).unwrap();
        let h = image::open(dir.join(format!("out/{}_h.png", f.key))).unwrap().to_luma8();
        assert_eq!(h.dimensions(), (16, 16));
        assert!(h.pixels().any(|p| p.0[0] == 0) && h.pixels().any(|p| p.0[0] == 255), "height is stretched to the full range");
        assert!(write_textures(&finish("image:missing.png").unwrap(), &dir.join("out"), &dir).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
