//! Calibrated PBR material presets (`preset:<name>` / `Material.preset`, inspired by `hypbr`) and a compiler
//! for inline shader expressions (`Material.shader`, inspired by `jolteon`) that builds Lampião's `nodes` + `out`
//! graph (works the same in `raster` and `path`).

use crate::scene::{Kind, Material, Scene};
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub struct PbrPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub base: [f32; 3],
    pub rough: f32,
    pub metal: f32,
    pub ior: f32,
    pub coat: f32,
    pub coat_rough: f32,
    pub sheen: f32,
    pub aniso: f32,
    pub transm: f32,
    pub sss: f32,
    pub sss_radius: f32,
    pub tile_m: f32,
}

/// 32 physically calibrated PBR materials (approximate linear sRGB->linear albedo, real IOR and roughness).
pub const PRESETS: &[PbrPreset] = &[
    // Metais
    PbrPreset { name: "brushed_steel", category: "metal", base: [0.62, 0.64, 0.67], rough: 0.28, metal: 1.0, ior: 2.5, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.55, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.5 },
    PbrPreset { name: "chrome", category: "metal", base: [0.85, 0.87, 0.89], rough: 0.05, metal: 1.0, ior: 2.5, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 1.0 },
    PbrPreset { name: "gold", category: "metal", base: [0.95, 0.74, 0.30], rough: 0.16, metal: 1.0, ior: 1.5, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.1, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.5 },
    PbrPreset { name: "copper", category: "metal", base: [0.92, 0.48, 0.34], rough: 0.22, metal: 1.0, ior: 1.5, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.15, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.5 },
    PbrPreset { name: "brass", category: "metal", base: [0.88, 0.72, 0.38], rough: 0.24, metal: 1.0, ior: 1.5, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.2, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.5 },
    PbrPreset { name: "aluminum", category: "metal", base: [0.78, 0.80, 0.82], rough: 0.22, metal: 1.0, ior: 1.5, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.3, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.5 },
    PbrPreset { name: "cast_iron", category: "metal", base: [0.16, 0.16, 0.17], rough: 0.58, metal: 0.92, ior: 2.5, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.4 },
    PbrPreset { name: "titanium", category: "metal", base: [0.54, 0.52, 0.49], rough: 0.30, metal: 1.0, ior: 2.2, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.35, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.5 },
    // Madeiras
    PbrPreset { name: "oak_wood", category: "wood", base: [0.46, 0.31, 0.18], rough: 0.52, metal: 0.0, ior: 1.5, coat: 0.15, coat_rough: 0.22, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 1.2 },
    PbrPreset { name: "walnut_wood", category: "wood", base: [0.22, 0.13, 0.08], rough: 0.42, metal: 0.0, ior: 1.5, coat: 0.25, coat_rough: 0.18, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 1.2 },
    PbrPreset { name: "pine_wood", category: "wood", base: [0.68, 0.51, 0.31], rough: 0.60, metal: 0.0, ior: 1.5, coat: 0.05, coat_rough: 0.3, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 1.5 },
    // Architecture / Stone
    PbrPreset { name: "concrete", category: "stone", base: [0.45, 0.44, 0.42], rough: 0.82, metal: 0.0, ior: 1.5, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 2.0 },
    PbrPreset { name: "brick_red", category: "stone", base: [0.44, 0.16, 0.11], rough: 0.85, metal: 0.0, ior: 1.5, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 1.0 },
    PbrPreset { name: "marble_white", category: "stone", base: [0.86, 0.85, 0.83], rough: 0.16, metal: 0.0, ior: 1.49, coat: 0.4, coat_rough: 0.08, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.12, sss_radius: 0.015, tile_m: 1.5 },
    PbrPreset { name: "granite", category: "stone", base: [0.34, 0.33, 0.32], rough: 0.38, metal: 0.0, ior: 1.55, coat: 0.2, coat_rough: 0.15, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 1.0 },
    PbrPreset { name: "slate", category: "stone", base: [0.18, 0.20, 0.22], rough: 0.68, metal: 0.0, ior: 1.5, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 1.0 },
    PbrPreset { name: "sandstone", category: "stone", base: [0.68, 0.56, 0.40], rough: 0.84, metal: 0.0, ior: 1.5, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 1.5 },
    PbrPreset { name: "terracotta", category: "stone", base: [0.62, 0.27, 0.16], rough: 0.72, metal: 0.0, ior: 1.52, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.6 },
    PbrPreset { name: "plaster_white", category: "architecture", base: [0.84, 0.83, 0.80], rough: 0.86, metal: 0.0, ior: 1.45, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 2.0 },
    PbrPreset { name: "asphalt", category: "architecture", base: [0.10, 0.10, 0.11], rough: 0.88, metal: 0.0, ior: 1.5, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 3.0 },
    // Glass / Water / Ice
    PbrPreset { name: "glass_clear", category: "glass", base: [0.98, 0.99, 1.0], rough: 0.02, metal: 0.0, ior: 1.52, coat: 0.0, coat_rough: 0.02, sheen: 0.0, aniso: 0.0, transm: 0.96, sss: 0.0, sss_radius: 0.01, tile_m: 1.0 },
    PbrPreset { name: "glass_frosted", category: "glass", base: [0.94, 0.96, 0.98], rough: 0.28, metal: 0.0, ior: 1.52, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.0, transm: 0.88, sss: 0.0, sss_radius: 0.01, tile_m: 1.0 },
    PbrPreset { name: "water", category: "glass", base: [0.92, 0.98, 1.0], rough: 0.02, metal: 0.0, ior: 1.333, coat: 0.0, coat_rough: 0.02, sheen: 0.0, aniso: 0.0, transm: 0.95, sss: 0.0, sss_radius: 0.01, tile_m: 2.0 },
    PbrPreset { name: "ice", category: "glass", base: [0.85, 0.94, 1.0], rough: 0.14, metal: 0.0, ior: 1.31, coat: 0.2, coat_rough: 0.05, sheen: 0.0, aniso: 0.0, transm: 0.78, sss: 0.25, sss_radius: 0.03, tile_m: 1.0 },
    // Polymers / Ceramics / Organics
    PbrPreset { name: "plastic_glossy", category: "polymer", base: [0.80, 0.18, 0.15], rough: 0.12, metal: 0.0, ior: 1.46, coat: 0.6, coat_rough: 0.05, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.5 },
    PbrPreset { name: "plastic_matte", category: "polymer", base: [0.22, 0.24, 0.27], rough: 0.62, metal: 0.0, ior: 1.46, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.5 },
    PbrPreset { name: "rubber_black", category: "polymer", base: [0.06, 0.06, 0.065], rough: 0.78, metal: 0.0, ior: 1.52, coat: 0.0, coat_rough: 0.03, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.5 },
    PbrPreset { name: "ceramic_glazed", category: "ceramic", base: [0.90, 0.89, 0.86], rough: 0.14, metal: 0.0, ior: 1.52, coat: 0.85, coat_rough: 0.04, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.05, sss_radius: 0.008, tile_m: 0.5 },
    PbrPreset { name: "leather_brown", category: "fabric", base: [0.24, 0.12, 0.06], rough: 0.48, metal: 0.0, ior: 1.48, coat: 0.15, coat_rough: 0.25, sheen: 0.15, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.4 },
    PbrPreset { name: "cotton_fabric", category: "fabric", base: [0.76, 0.74, 0.70], rough: 0.90, metal: 0.0, ior: 1.45, coat: 0.0, coat_rough: 0.03, sheen: 0.65, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.25 },
    PbrPreset { name: "velvet_red", category: "fabric", base: [0.36, 0.04, 0.06], rough: 0.82, metal: 0.0, ior: 1.45, coat: 0.0, coat_rough: 0.03, sheen: 0.95, aniso: 0.0, transm: 0.0, sss: 0.0, sss_radius: 0.01, tile_m: 0.3 },
    PbrPreset { name: "skin_warm", category: "organic", base: [0.78, 0.52, 0.40], rough: 0.42, metal: 0.0, ior: 1.40, coat: 0.08, coat_rough: 0.25, sheen: 0.15, aniso: 0.0, transm: 0.0, sss: 0.65, sss_radius: 0.012, tile_m: 0.2 },
    PbrPreset { name: "wax_candle", category: "organic", base: [0.92, 0.88, 0.76], rough: 0.35, metal: 0.0, ior: 1.44, coat: 0.15, coat_rough: 0.18, sheen: 0.0, aniso: 0.0, transm: 0.0, sss: 0.80, sss_radius: 0.025, tile_m: 0.3 },
];

pub fn find_preset(name: &str) -> Option<&'static PbrPreset> {
    let key = name.strip_prefix("preset:").unwrap_or(name).trim().to_ascii_lowercase();
    PRESETS.iter().find(|p| p.name == key)
}

pub fn preset_to_material(p: &PbrPreset) -> Material {
    let mut m: Material = serde_json::from_str("{}").expect("default Material");
    m.base = p.base;
    m.rough = p.rough;
    m.metal = p.metal;
    m.ior = p.ior;
    m.coat = p.coat;
    m.coat_rough = p.coat_rough;
    m.sheen = p.sheen;
    m.aniso = p.aniso;
    m.transm = p.transm;
    m.sss = p.sss;
    m.sss_radius = p.sss_radius;
    m.tex_scale = 1.0 / p.tile_m.max(1e-3);
    m
}

pub fn list_presets_json() -> Value {
    let items: Vec<Value> = PRESETS
        .iter()
        .map(|p| {
            json!({
                "name": p.name,
                "ref": format!("preset:{}", p.name),
                "category": p.category,
                "base": p.base,
                "rough": p.rough,
                "metal": p.metal,
                "ior": p.ior,
                "coat": p.coat,
                "sheen": p.sheen,
                "transm": p.transm,
                "sss": p.sss,
                "tile_m": p.tile_m,
            })
        })
        .collect();
    json!({"count": items.len(), "presets": items})
}

/// Expands `preset:<name>` in objects, `Material.preset` and `Material.shader` (inline shorthand -> `nodes` + `out`).
pub fn expand_scene(sc: &mut Scene) -> Result<()> {
    // 1. Auto-create materials referenced as "preset:<name>" by objects
    let mut needed: Vec<String> = Vec::new();
    for o in &sc.objects {
        let mat_opt = match &o.kind {
            Kind::Mesh { mat, .. }
            | Kind::Text { mat, .. }
            | Kind::Grass { mat, .. }
            | Kind::Rain { mat, .. }
            | Kind::Lightning { mat, .. }
            | Kind::Hair { mat, .. }
            | Kind::Curve { mat, .. } => mat.as_deref(),
            Kind::Precipitation(spec) => spec.mat.as_deref(),
            _ => None,
        };
        if let Some(mname) = mat_opt {
            if mname.starts_with("preset:") && !sc.materials.contains_key(mname) {
                needed.push(mname.to_string());
            }
        }
        for v in o.variations.values() {
            if let Some(mname) = v.mat.as_deref() {
                if mname.starts_with("preset:") && !sc.materials.contains_key(mname) {
                    needed.push(mname.to_string());
                }
            }
        }
    }
    for mname in needed {
        let p = find_preset(&mname)
            .ok_or_else(|| anyhow!("unknown material preset \"{mname}\" (use `lampiao presets` to list them)"))?;
        sc.materials.insert(mname, preset_to_material(p));
    }

    // 2. Apply Material.preset and compile Material.shader
    let keys: Vec<String> = sc.materials.keys().cloned().collect();
    for k in keys {
        let m = sc.materials.get_mut(&k).unwrap();
        if let Some(pname) = m.preset.clone() {
            let p = find_preset(&pname)
                .ok_or_else(|| anyhow!("material \"{k}\": unknown preset \"{pname}\""))?;
            let pm = preset_to_material(p);
            // Only overwrite fields still at the Material default
            if (m.base[0] - 0.8).abs() < 1e-6 && (m.base[1] - 0.8).abs() < 1e-6 && (m.base[2] - 0.8).abs() < 1e-6 {
                m.base = pm.base;
            }
            if (m.rough - 0.5).abs() < 1e-6 {
                m.rough = pm.rough;
            }
            if m.metal == 0.0 {
                m.metal = pm.metal;
            }
            if (m.ior - 1.45).abs() < 1e-6 {
                m.ior = pm.ior;
            }
            if m.coat == 0.0 {
                m.coat = pm.coat;
                m.coat_rough = pm.coat_rough;
            }
            if m.sheen == 0.0 {
                m.sheen = pm.sheen;
            }
            if m.aniso == 0.0 {
                m.aniso = pm.aniso;
            }
            if m.transm == 0.0 {
                m.transm = pm.transm;
            }
            if m.sss == 0.0 {
                m.sss = pm.sss;
                m.sss_radius = pm.sss_radius;
            }
        }
        if let Some(code) = m.shader.clone() {
            if !code.trim().is_empty() && m.nodes.is_none() {
                let (nodes, out) = compile_shader_shorthand(&code, m)?;
                m.nodes = Some(nodes);
                m.out = Some(out);
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ inline shader compiler

#[derive(Clone, Debug)]
enum Tok {
    Ident(String),
    Num(f32),
    LParen,
    RParen,
    Comma,
    Eq,
    Semi,
    Plus,
    Minus,
    Star,
    Slash,
    Eof,
}

fn tokenize(src: &str) -> Result<Vec<Tok>> {
    let mut out = Vec::new();
    let b = src.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == '#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match c {
            '(' => { out.push(Tok::LParen); i += 1; }
            ')' => { out.push(Tok::RParen); i += 1; }
            ',' => { out.push(Tok::Comma); i += 1; }
            '=' => { out.push(Tok::Eq); i += 1; }
            ';' => { out.push(Tok::Semi); i += 1; }
            '+' => { out.push(Tok::Plus); i += 1; }
            '-' => { out.push(Tok::Minus); i += 1; }
            '*' => { out.push(Tok::Star); i += 1; }
            '/' => { out.push(Tok::Slash); i += 1; }
            c if c.is_ascii_digit() || c == '.' => {
                let s = i;
                while i < b.len() && ((b[i] as char).is_ascii_digit() || b[i] == b'.') {
                    i += 1;
                }
                let v: f32 = src[s..i].parse().map_err(|_| anyhow!("shader: invalid number '{}'", &src[s..i]))?;
                out.push(Tok::Num(v));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let s = i;
                while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                out.push(Tok::Ident(src[s..i].to_string()));
            }
            other => bail!("shader: unexpected character '{other}'"),
        }
    }
    out.push(Tok::Eof);
    Ok(out)
}

#[derive(Clone, Debug)]
enum SVal {
    Num(f32),
    Vec3([f32; 3]),
    Ref(String, bool), // (node.out, is_vec_or_color)
}

impl SVal {
    fn to_json(&self) -> Value {
        match self {
            SVal::Num(x) => json!(*x),
            SVal::Vec3(v) => json!([v[0], v[1], v[2]]),
            SVal::Ref(r, _) => json!(r),
        }
    }
    fn is_vec(&self) -> bool {
        match self {
            SVal::Num(_) => false,
            SVal::Vec3(_) => true,
            SVal::Ref(_, v) => *v,
        }
    }
}

struct Compiler {
    toks: Vec<Tok>,
    pos: usize,
    nodes: BTreeMap<String, Value>,
    vars: BTreeMap<String, SVal>,
    next_id: usize,
}

impl Compiler {
    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }
    fn next(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }
    fn fresh(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("_{prefix}_{id}")
    }
    fn ensure_coord(&mut self) {
        if !self.nodes.contains_key("_coord") {
            self.nodes.insert("_coord".into(), json!({"type": "coord"}));
        }
    }
    fn ensure_time(&mut self) {
        if !self.nodes.contains_key("_time") {
            self.nodes.insert("_time".into(), json!({"type": "time"}));
        }
    }
    fn ensure_curvature(&mut self) {
        if !self.nodes.contains_key("_curv") {
            self.nodes.insert("_curv".into(), json!({"type": "curvature", "radius": 0.15}));
        }
    }
    fn ensure_up(&mut self) {
        self.ensure_coord();
        if !self.nodes.contains_key("_up_sep") {
            self.nodes.insert("_up_sep".into(), json!({"type": "separate", "vector": "_coord.normal"}));
        }
        if !self.nodes.contains_key("_up") {
            self.nodes.insert("_up".into(), json!({"type": "clamp", "value": "_up_sep.z", "min": 0.0, "max": 1.0}));
        }
    }

    fn parse_expr(&mut self) -> Result<SVal> {
        let mut lhs = self.parse_term()?;
        loop {
            match self.peek() {
                Tok::Plus => {
                    self.next();
                    let rhs = self.parse_term()?;
                    lhs = self.emit_binop("add", lhs, rhs);
                }
                Tok::Minus => {
                    self.next();
                    let rhs = self.parse_term()?;
                    lhs = self.emit_binop("subtract", lhs, rhs);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<SVal> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Tok::Star => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = self.emit_binop("multiply", lhs, rhs);
                }
                Tok::Slash => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = self.emit_binop("divide", lhs, rhs);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<SVal> {
        if matches!(self.peek(), Tok::Minus) {
            self.next();
            let v = self.parse_unary()?;
            return match v {
                SVal::Num(x) => Ok(SVal::Num(-x)),
                SVal::Vec3(a) => Ok(SVal::Vec3([-a[0], -a[1], -a[2]])),
                other => Ok(self.emit_binop("multiply", other, SVal::Num(-1.0))),
            };
        }
        self.parse_primary()
    }

    fn emit_binop(&mut self, op: &str, a: SVal, b: SVal) -> SVal {
        if let (SVal::Num(x), SVal::Num(y)) = (&a, &b) {
            return SVal::Num(match op {
                "add" => x + y,
                "subtract" => x - y,
                "multiply" => x * y,
                "divide" => if y.abs() > 1e-9 { x / y } else { 0.0 },
                _ => *x,
            });
        }
        if a.is_vec() || b.is_vec() {
            let n = self.fresh("vm");
            if op == "multiply" && (!b.is_vec() || !a.is_vec()) {
                let (vec_arg, sc_arg) = if a.is_vec() { (a, b) } else { (b, a) };
                self.nodes.insert(
                    n.clone(),
                    json!({"type": "vmath", "op": "scale", "a": vec_arg.to_json(), "scale": sc_arg.to_json()}),
                );
            } else {
                self.nodes.insert(
                    n.clone(),
                    json!({"type": "vmath", "op": op, "a": a.to_json(), "b": b.to_json()}),
                );
            }
            SVal::Ref(format!("{n}.vector"), true)
        } else {
            let n = self.fresh("m");
            self.nodes.insert(
                n.clone(),
                json!({"type": "math", "op": op, "a": a.to_json(), "b": b.to_json()}),
            );
            SVal::Ref(format!("{n}.value"), false)
        }
    }

    fn parse_call_args(&mut self) -> Result<(Vec<SVal>, BTreeMap<String, SVal>)> {
        let mut pos_args = Vec::new();
        let mut kw_args = BTreeMap::new();
        if matches!(self.peek(), Tok::RParen) {
            self.next();
            return Ok((pos_args, kw_args));
        }
        loop {
            if let Tok::Ident(k) = self.peek().clone() {
                if matches!(self.toks.get(self.pos + 1), Some(Tok::Eq)) {
                    self.next();
                    self.next();
                    let val = self.parse_expr()?;
                    kw_args.insert(k, val);
                } else {
                    pos_args.push(self.parse_expr()?);
                }
            } else {
                pos_args.push(self.parse_expr()?);
            }
            match self.peek() {
                Tok::Comma => { self.next(); }
                Tok::RParen => { self.next(); break; }
                other => bail!("shader: expected ',' or ')' in the arguments, got {other:?}"),
            }
        }
        Ok((pos_args, kw_args))
    }

    fn parse_primary(&mut self) -> Result<SVal> {
        match self.next() {
            Tok::Num(x) => Ok(SVal::Num(x)),
            Tok::LParen => {
                let e = self.parse_expr()?;
                if !matches!(self.next(), Tok::RParen) {
                    bail!("shader: expected ')'");
                }
                Ok(e)
            }
            Tok::Ident(name) => {
                if matches!(self.peek(), Tok::LParen) {
                    self.next();
                    let (args, kw) = self.parse_call_args()?;
                    return self.emit_call(&name, args, kw);
                }
                if let Some(v) = self.vars.get(&name) {
                    return Ok(v.clone());
                }
                match name.as_str() {
                    "pos" | "position" => { self.ensure_coord(); Ok(SVal::Ref("_coord.position".into(), true)) }
                    "obj" | "object" => { self.ensure_coord(); Ok(SVal::Ref("_coord.object".into(), true)) }
                    "gen" | "generated" => { self.ensure_coord(); Ok(SVal::Ref("_coord.generated".into(), true)) }
                    "uv" => { self.ensure_coord(); Ok(SVal::Ref("_coord.uv".into(), true)) }
                    "nrm" | "normal" => { self.ensure_coord(); Ok(SVal::Ref("_coord.normal".into(), true)) }
                    "curv" | "curvature" => { self.ensure_curvature(); Ok(SVal::Ref("_curv.curvature".into(), false)) }
                    "cavity" => { self.ensure_curvature(); Ok(SVal::Ref("_curv.concave".into(), false)) }
                    "edges" => { self.ensure_curvature(); Ok(SVal::Ref("_curv.convex".into(), false)) }
                    "up" => { self.ensure_up(); Ok(SVal::Ref("_up.result".into(), false)) }
                    "time" | "t" => { self.ensure_time(); Ok(SVal::Ref("_time.value".into(), false)) }
                    other => bail!("shader: unknown identifier '{other}'"),
                }
            }
            other => bail!("shader: unexpected token {other:?}"),
        }
    }

    fn emit_call(&mut self, name: &str, args: Vec<SVal>, kw: BTreeMap<String, SVal>) -> Result<SVal> {
        match name {
            "rgb" | "vec3" => {
                let mut vals = [0.0f32; 3];
                let mut all_const = true;
                for i in 0..3 {
                    match args.get(i) {
                        Some(SVal::Num(x)) => vals[i] = *x,
                        None => vals[i] = vals[0],
                        _ => all_const = false,
                    }
                }
                if all_const {
                    Ok(SVal::Vec3(vals))
                } else {
                    let n = self.fresh("cmb");
                    let x = args.first().map(|v| v.to_json()).unwrap_or(json!(0.0));
                    let y = args.get(1).map(|v| v.to_json()).unwrap_or_else(|| x.clone());
                    let z = args.get(2).map(|v| v.to_json()).unwrap_or_else(|| x.clone());
                    self.nodes.insert(n.clone(), json!({"type": "combine", "x": x, "y": y, "z": z}));
                    Ok(SVal::Ref(format!("{n}.color"), true))
                }
            }
            "noise" | "voronoi" | "wave" | "checker" | "brick" | "magic" => {
                let n = self.fresh(name);
                let mut obj = serde_json::Map::new();
                obj.insert("type".into(), json!(name));
                if let Some(v) = args.first() {
                    obj.insert("vector".into(), v.to_json());
                }
                if let Some(s) = args.get(1) {
                    obj.insert("scale".into(), s.to_json());
                } else {
                    // when `noise(pos * 6)` is passed, the default scale 1.0 keeps the user's frequency
                    if args.first().is_some() && !kw.contains_key("scale") {
                        obj.insert("scale".into(), json!(1.0));
                    }
                }
                for (k, v) in kw {
                    obj.insert(k, v.to_json());
                }
                self.nodes.insert(n.clone(), Value::Object(obj));
                let out_sock = if name == "voronoi" { "distance" } else { "fac" };
                Ok(SVal::Ref(format!("{n}.{out_sock}"), false))
            }
            "mix" => {
                anyhow::ensure!(args.len() >= 3, "shader: mix(a, b, fac) needs 3 arguments");
                let is_v = args[0].is_vec() || args[1].is_vec();
                let n = self.fresh("mix");
                if is_v {
                    self.nodes.insert(
                        n.clone(),
                        json!({"type": "mix", "a": args[0].to_json(), "b": args[1].to_json(), "fac": args[2].to_json()}),
                    );
                    Ok(SVal::Ref(format!("{n}.color"), true))
                } else {
                    // scalar mix via map_range(fac, 0, 1, a, b)
                    self.nodes.insert(
                        n.clone(),
                        json!({"type": "map_range", "value": args[2].to_json(), "from_min": 0.0, "from_max": 1.0, "to_min": args[0].to_json(), "to_max": args[1].to_json(), "clamp": false}),
                    );
                    Ok(SVal::Ref(format!("{n}.result"), false))
                }
            }
            "clamp" => {
                anyhow::ensure!(!args.is_empty(), "shader: clamp(x[, lo, hi])");
                let lo = args.get(1).map(|v| v.to_json()).unwrap_or(json!(0.0));
                let hi = args.get(2).map(|v| v.to_json()).unwrap_or(json!(1.0));
                let n = self.fresh("cl");
                self.nodes.insert(n.clone(), json!({"type": "clamp", "value": args[0].to_json(), "min": lo, "max": hi}));
                Ok(SVal::Ref(format!("{n}.result"), false))
            }
            "fresnel" => {
                let ior = args.first().map(|v| v.to_json()).unwrap_or(json!(1.45));
                let n = self.fresh("fr");
                self.nodes.insert(n.clone(), json!({"type": "fresnel", "ior": ior}));
                Ok(SVal::Ref(format!("{n}.fac"), false))
            }
            "map_range" => {
                anyhow::ensure!(args.len() >= 5, "shader: map_range(v, f0, f1, t0, t1)");
                let n = self.fresh("mr");
                self.nodes.insert(
                    n.clone(),
                    json!({"type": "map_range", "value": args[0].to_json(), "from_min": args[1].to_json(), "from_max": args[2].to_json(), "to_min": args[3].to_json(), "to_max": args[4].to_json(), "clamp": true}),
                );
                Ok(SVal::Ref(format!("{n}.result"), false))
            }
            "sin" | "cos" | "abs" | "sqrt" | "pow" | "min" | "max" | "fract" => {
                anyhow::ensure!(!args.is_empty(), "shader: {name}() needs an argument");
                let op = match name {
                    "sin" => "sine",
                    "cos" => "cosine",
                    "abs" => "absolute",
                    "pow" => "power",
                    "min" => "minimum",
                    "max" => "maximum",
                    other => other,
                };
                let n = self.fresh("fn");
                let mut obj = serde_json::Map::new();
                obj.insert("type".into(), json!("math"));
                obj.insert("op".into(), json!(op));
                obj.insert("a".into(), args[0].to_json());
                if let Some(b) = args.get(1) {
                    obj.insert("b".into(), b.to_json());
                }
                self.nodes.insert(n.clone(), Value::Object(obj));
                Ok(SVal::Ref(format!("{n}.value"), false))
            }
            other => bail!("shader: unknown function '{other}'"),
        }
    }
}

/// Compiles a compact inline shader expression into `(nodes, out)` compatible with `src/nodes.rs`.
pub fn compile_shader_shorthand(
    src: &str,
    mat: &Material,
) -> Result<(BTreeMap<String, Value>, BTreeMap<String, Value>)> {
    let toks = tokenize(src)?;
    let mut c = Compiler {
        toks,
        pos: 0,
        nodes: BTreeMap::new(),
        vars: BTreeMap::new(),
        next_id: 0,
    };
    // Initialize variables with the material's scalar/base values so `base = mix(base, ...)` works
    c.vars.insert("base".into(), SVal::Vec3(mat.base));
    c.vars.insert("rough".into(), SVal::Num(mat.rough));
    c.vars.insert("metal".into(), SVal::Num(mat.metal));
    c.vars.insert("alpha".into(), SVal::Num(mat.alpha));
    c.vars.insert("transm".into(), SVal::Num(mat.transm));

    let mut out = BTreeMap::new();
    const OUT_NAMES: &[&str] = &["base", "alpha", "rough", "metal", "emit", "height", "transm", "normal"];

    while !matches!(c.peek(), Tok::Eof) {
        if matches!(c.peek(), Tok::Semi) {
            c.next();
            continue;
        }
        let lhs = match c.next() {
            Tok::Ident(s) => s,
            other => bail!("shader: expected an identifier before '=', got {other:?}"),
        };
        if !matches!(c.next(), Tok::Eq) {
            bail!("shader: expected '=' after '{lhs}'");
        }
        let val = c.parse_expr()?;
        c.vars.insert(lhs.clone(), val.clone());
        if OUT_NAMES.contains(&lhs.as_str()) {
            out.insert(lhs, val.to_json());
        }
        if matches!(c.peek(), Tok::Semi) {
            c.next();
        }
    }
    anyhow::ensure!(!out.is_empty(), "shader: no output (base, rough, metal, alpha, emit, height, transm, normal) assigned");
    Ok((c.nodes, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_shorthand_compiles_with_nodes_compiler() {
        let mut sc: Scene = serde_json::from_str(
            r#"{
                "width": 64, "height": 64,
                "materials": {
                    "ceramic": {
                        "preset": "ceramic_glazed",
                        "shader": "grain = noise(pos * 6, detail=4); base = mix(base, rgb(0.1, 0.3, 0.8), grain); rough = clamp(0.1 + grain * 0.5, 0.05, 0.95); height = voronoi(uv * 8) * 0.2"
                    }
                },
                "objects": [
                    {"name": "a", "kind": "mesh", "mesh": {"prim": "sphere", "r": 0.5}, "mat": "ceramic"},
                    {"name": "b", "kind": "mesh", "mesh": {"prim": "box", "size": [1, 1, 1]}, "mat": "preset:brushed_steel"}
                ]
            }"#,
        )
        .unwrap();
        expand_scene(&mut sc).unwrap();
        assert!(sc.materials.contains_key("preset:brushed_steel"));
        assert_eq!(sc.materials["preset:brushed_steel"].metal, 1.0);
        assert!(sc.materials["ceramic"].nodes.is_some());
        assert!(sc.materials["ceramic"].out.as_ref().unwrap().contains_key("base"));
        assert!(sc.materials["ceramic"].out.as_ref().unwrap().contains_key("rough"));
        assert!(sc.materials["ceramic"].out.as_ref().unwrap().contains_key("height"));

        // Checks that Lampião's real WGSL compiler accepts the generated graph
        let mut names: Vec<&String> = sc.materials.keys().collect();
        names.sort();
        let list: Vec<(&String, &Material)> = names.into_iter().map(|k| (k, &sc.materials[k])).collect();
        let compiled = crate::nodes::compile(&list, &crate::nodes::Anim::new()).unwrap();
        assert!(!compiled.wgsl.is_empty());
        assert!(compiled.graphs.contains_key("ceramic"));
    }
}
