//! Drivers: safe math expressions compiled at load
//! that read transforms/materials/time and write to objects, bones, shape keys (morph) and materials.

use crate::scene::Scene;
use anyhow::{anyhow, bail, ensure, Context};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct DriverSpec {
    /// target written by the driver (e.g. "objects.ball.loc.z", "objects.face.morph.smile", "materials.lamp.emit_k")
    pub path: String,
    /// safe math expression (no I/O)
    pub expr: String,
    /// variables read by the expression: name -> property path
    #[serde(default)]
    pub vars: HashMap<String, String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Prop {
    Time,
    Frame,
    AudioLow,
    AudioMid,
    AudioHigh,
    AudioEnergy,
    ObjLoc(usize, usize),
    ObjRot(usize, usize),
    ObjScale(usize, usize),
    ObjEnergy(usize),
    ObjEmitK(usize),
    ObjPathOffset(usize),
    ObjHide(usize),
    ObjMorph(usize, String),
    ObjBoneRot(usize, String, usize),
    ObjBoneLoc(usize, String, usize),
    MatRough(String),
    MatAlpha(String),
    MatEmitK(String),
    MatBase(String, usize),
}

#[derive(Clone, Debug)]
pub struct Driver {
    pub target: Prop,
    pub vars: Vec<(String, Prop)>,
    pub ast: Expr,
}

#[derive(Clone, Debug)]
pub enum Expr {
    Num(f64),
    Var(String),
    Neg(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BinOp {
    Add, Sub, Mul, Div, Mod, Pow,
    Lt, Le, Gt, Ge, Eq, Ne,
}

fn axis_idx(s: &str) -> Option<usize> {
    match s {
        "x" | "r" | "0" => Some(0),
        "y" | "g" | "1" => Some(1),
        "z" | "b" | "2" => Some(2),
        _ => None,
    }
}

pub fn parse_prop(sc: &Scene, path: &str, writable: bool) -> anyhow::Result<Prop> {
    if !writable {
        match path {
            "t" | "time" => return Ok(Prop::Time),
            "f" | "frame" => return Ok(Prop::Frame),
            "audio.low" => return Ok(Prop::AudioLow),
            "audio.mid" => return Ok(Prop::AudioMid),
            "audio.high" => return Ok(Prop::AudioHigh),
            "audio.energy" | "audio.all" => return Ok(Prop::AudioEnergy),
            _ => {}
        }
    }
    let (head, rest) = path.split_once('.').ok_or_else(|| anyhow!("driver: invalid path \"{path}\""))?;
    match head {
        "objects" => {
            let (oi, field) = sc
                .objects
                .iter()
                .enumerate()
                .filter_map(|(i, o)| rest.strip_prefix(&o.name).and_then(|r| r.strip_prefix('.')).map(|f| (i, f)))
                .max_by_key(|(i, _)| sc.objects[*i].name.len())
                .or_else(|| {
                    let (n, f) = rest.split_once('.')?;
                    let i: usize = n.parse().ok()?;
                    (i < sc.objects.len()).then_some((i, f))
                })
                .ok_or_else(|| anyhow!("driver: object not found in \"{path}\""))?;
            if let Some(a) = field.strip_prefix("loc.").and_then(axis_idx) {
                return Ok(Prop::ObjLoc(oi, a));
            }
            if let Some(a) = field.strip_prefix("rot.").and_then(axis_idx) {
                return Ok(Prop::ObjRot(oi, a));
            }
            if let Some(a) = field.strip_prefix("scale.").and_then(axis_idx) {
                return Ok(Prop::ObjScale(oi, a));
            }
            if let Some(k) = field.strip_prefix("morph.") {
                ensure!(!k.is_empty(), "driver: empty morph in \"{path}\"");
                return Ok(Prop::ObjMorph(oi, k.to_string()));
            }
            if let Some(b) = field.strip_prefix("bones.") {
                if let Some((bn, rest_b)) = b.rsplit_once('.') {
                    if let Some(a) = axis_idx(rest_b) {
                        if let Some(name) = bn.strip_suffix(".rot") {
                            return Ok(Prop::ObjBoneRot(oi, name.to_string(), a));
                        }
                        if let Some(name) = bn.strip_suffix(".loc") {
                            return Ok(Prop::ObjBoneLoc(oi, name.to_string(), a));
                        }
                    }
                }
            }
            match field {
                "energy" => Ok(Prop::ObjEnergy(oi)),
                "emit_k" => Ok(Prop::ObjEmitK(oi)),
                "path_offset" => Ok(Prop::ObjPathOffset(oi)),
                "hide" => Ok(Prop::ObjHide(oi)),
                _ => bail!("driver: unknown object property \"{field}\" in \"{path}\""),
            }
        }
        "materials" => {
            if let Some((name, rest_m)) = rest.rsplit_once('.') {
                if let Some(a) = axis_idx(rest_m) {
                    if let Some(mname) = name.strip_suffix(".base") {
                        ensure!(sc.materials.contains_key(mname), "driver: material \"{mname}\" does not exist");
                        return Ok(Prop::MatBase(mname.to_string(), a));
                    }
                }
                ensure!(sc.materials.contains_key(name), "driver: material \"{name}\" does not exist");
                match rest_m {
                    "rough" => return Ok(Prop::MatRough(name.to_string())),
                    "alpha" => return Ok(Prop::MatAlpha(name.to_string())),
                    "emit_k" => return Ok(Prop::MatEmitK(name.to_string())),
                    _ => bail!("driver: unknown material property \"{rest_m}\" in \"{path}\""),
                }
            }
            bail!("driver: invalid material path \"{path}\"")
        }
        _ => bail!("driver: unknown prefix \"{head}\" in \"{path}\""),
    }
}

pub fn compile(sc: &Scene) -> anyhow::Result<Vec<Driver>> {
    let mut out = Vec::with_capacity(sc.drivers.len());
    for (i, d) in sc.drivers.iter().enumerate() {
        let target = parse_prop(sc, &d.path, true).with_context(|| format!("drivers[{i}].path"))?;
        let mut vars = Vec::with_capacity(d.vars.len());
        let mut keys: Vec<&String> = d.vars.keys().collect();
        keys.sort();
        for k in keys {
            let p = parse_prop(sc, &d.vars[k], false).with_context(|| format!("drivers[{i}].vars.{k}"))?;
            vars.push((k.clone(), p));
        }
        let ast = parse_expr(&d.expr).with_context(|| format!("drivers[{i}].expr"))?;
        out.push(Driver { target, vars, ast });
    }
    Ok(out)
}

// ---- lexer & parser recursive-descent ----

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Plus, Minus, Star, Slash, Percent, Caret,
    LParen, RParen, Comma, Question, Colon,
    Lt, Le, Gt, Ge, Eq, Ne,
}

fn lex(src: &str) -> anyhow::Result<Vec<Tok>> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < b.len() && (b[i + 1] as char).is_ascii_digit()) {
            let s = i;
            while i < b.len() && ((b[i] as char).is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                i += 1;
                if i < b.len() && (b[i] == b'+' || b[i] == b'-') { i += 1; }
                while i < b.len() && (b[i] as char).is_ascii_digit() { i += 1; }
            }
            let v: f64 = src[s..i].parse().map_err(|_| anyhow!("invalid number \"{}\"", &src[s..i]))?;
            out.push(Tok::Num(v));
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let s = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(src[s..i].to_string()));
            continue;
        }
        let next = if i + 1 < b.len() { b[i + 1] as char } else { '\0' };
        let tok = match (c, next) {
            ('<', '=') => { i += 2; Tok::Le }
            ('>', '=') => { i += 2; Tok::Ge }
            ('=', '=') => { i += 2; Tok::Eq }
            ('!', '=') => { i += 2; Tok::Ne }
            ('*', '*') => { i += 2; Tok::Caret }
            ('+', _) => { i += 1; Tok::Plus }
            ('-', _) => { i += 1; Tok::Minus }
            ('*', _) => { i += 1; Tok::Star }
            ('/', _) => { i += 1; Tok::Slash }
            ('%', _) => { i += 1; Tok::Percent }
            ('^', _) => { i += 1; Tok::Caret }
            ('(', _) => { i += 1; Tok::LParen }
            (')', _) => { i += 1; Tok::RParen }
            (',', _) => { i += 1; Tok::Comma }
            ('?', _) => { i += 1; Tok::Question }
            (':', _) => { i += 1; Tok::Colon }
            ('<', _) => { i += 1; Tok::Lt }
            ('>', _) => { i += 1; Tok::Gt }
            _ => bail!("unexpected character '{c}' in the expression \"{src}\""),
        };
        out.push(tok);
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> { self.toks.get(self.pos) }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() { self.pos += 1; }
        t
    }
    fn parse_ternary(&mut self) -> anyhow::Result<Expr> {
        let c = self.parse_cmp()?;
        if self.peek() == Some(&Tok::Question) {
            self.next();
            let a = self.parse_ternary()?;
            ensure!(self.next() == Some(Tok::Colon), "expected ':' in the ternary operator");
            let b = self.parse_ternary()?;
            Ok(Expr::Ternary(Box::new(c), Box::new(a), Box::new(b)))
        } else {
            Ok(c)
        }
    }
    fn parse_cmp(&mut self) -> anyhow::Result<Expr> {
        let mut l = self.parse_add()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Lt) => Some(BinOp::Lt),
            Some(Tok::Le) => Some(BinOp::Le),
            Some(Tok::Gt) => Some(BinOp::Gt),
            Some(Tok::Ge) => Some(BinOp::Ge),
            Some(Tok::Eq) => Some(BinOp::Eq),
            Some(Tok::Ne) => Some(BinOp::Ne),
            _ => None,
        } {
            self.next();
            let r = self.parse_add()?;
            l = Expr::Bin(op, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn parse_add(&mut self) -> anyhow::Result<Expr> {
        let mut l = self.parse_mul()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Plus) => Some(BinOp::Add),
            Some(Tok::Minus) => Some(BinOp::Sub),
            _ => None,
        } {
            self.next();
            let r = self.parse_mul()?;
            l = Expr::Bin(op, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn parse_mul(&mut self) -> anyhow::Result<Expr> {
        let mut l = self.parse_pow()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Star) => Some(BinOp::Mul),
            Some(Tok::Slash) => Some(BinOp::Div),
            Some(Tok::Percent) => Some(BinOp::Mod),
            _ => None,
        } {
            self.next();
            let r = self.parse_pow()?;
            l = Expr::Bin(op, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn parse_pow(&mut self) -> anyhow::Result<Expr> {
        let l = self.parse_unary()?;
        if self.peek() == Some(&Tok::Caret) {
            self.next();
            let r = self.parse_pow()?;
            Ok(Expr::Bin(BinOp::Pow, Box::new(l), Box::new(r)))
        } else {
            Ok(l)
        }
    }
    fn parse_unary(&mut self) -> anyhow::Result<Expr> {
        match self.peek() {
            Some(Tok::Minus) => { self.next(); Ok(Expr::Neg(Box::new(self.parse_unary()?))) }
            Some(Tok::Plus) => { self.next(); self.parse_unary() }
            _ => self.parse_primary(),
        }
    }
    fn parse_primary(&mut self) -> anyhow::Result<Expr> {
        match self.next() {
            Some(Tok::Num(v)) => Ok(Expr::Num(v)),
            Some(Tok::Ident(name)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.next();
                    let mut args = Vec::new();
                    if self.peek() != Some(&Tok::RParen) {
                        loop {
                            args.push(self.parse_ternary()?);
                            if self.peek() == Some(&Tok::Comma) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    ensure!(self.next() == Some(Tok::RParen), "expected ')' after the arguments of {name}");
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Var(name))
                }
            }
            Some(Tok::LParen) => {
                let e = self.parse_ternary()?;
                ensure!(self.next() == Some(Tok::RParen), "expected ')'");
                Ok(e)
            }
            t => bail!("unexpected token {t:?}"),
        }
    }
}

pub fn parse_expr(src: &str) -> anyhow::Result<Expr> {
    let toks = lex(src)?;
    ensure!(!toks.is_empty(), "empty expression");
    let mut p = Parser { toks, pos: 0 };
    let e = p.parse_ternary()?;
    ensure!(p.pos == p.toks.len(), "extra tokens after the end of the expression");
    Ok(e)
}

pub fn eval(e: &Expr, env: &HashMap<&str, f64>) -> f64 {
    let v = match e {
        Expr::Num(x) => *x,
        Expr::Var(n) => match n.as_str() {
            "pi" | "PI" => std::f64::consts::PI,
            "tau" | "TAU" => std::f64::consts::TAU,
            "e" | "E" => std::f64::consts::E,
            k => env.get(k).copied().unwrap_or(0.0),
        },
        Expr::Neg(a) => -eval(a, env),
        Expr::Ternary(c, a, b) => if eval(c, env) != 0.0 { eval(a, env) } else { eval(b, env) },
        Expr::Bin(op, a, b) => {
            let (x, y) = (eval(a, env), eval(b, env));
            match op {
                BinOp::Add => x + y,
                BinOp::Sub => x - y,
                BinOp::Mul => x * y,
                BinOp::Div => if y.abs() < 1e-12 { 0.0 } else { x / y },
                BinOp::Mod => if y.abs() < 1e-12 { 0.0 } else { x.rem_euclid(y) },
                BinOp::Pow => x.powf(y),
                BinOp::Lt => if x < y { 1.0 } else { 0.0 },
                BinOp::Le => if x <= y { 1.0 } else { 0.0 },
                BinOp::Gt => if x > y { 1.0 } else { 0.0 },
                BinOp::Ge => if x >= y { 1.0 } else { 0.0 },
                BinOp::Eq => if (x - y).abs() < 1e-9 { 1.0 } else { 0.0 },
                BinOp::Ne => if (x - y).abs() >= 1e-9 { 1.0 } else { 0.0 },
            }
        }
        Expr::Call(name, args) => {
            let a0 = args.first().map(|x| eval(x, env)).unwrap_or(0.0);
            let a1 = args.get(1).map(|x| eval(x, env)).unwrap_or(0.0);
            let a2 = args.get(2).map(|x| eval(x, env)).unwrap_or(0.0);
            let a3 = args.get(3).map(|x| eval(x, env)).unwrap_or(0.0);
            match name.as_str() {
                "sin" => a0.sin(),
                "cos" => a0.cos(),
                "tan" => a0.tan(),
                "asin" => a0.clamp(-1.0, 1.0).asin(),
                "acos" => a0.clamp(-1.0, 1.0).acos(),
                "atan" => a0.atan(),
                "atan2" => a0.atan2(a1),
                "abs" => a0.abs(),
                "sqrt" => a0.max(0.0).sqrt(),
                "pow" => a0.powf(a1),
                "exp" => a0.exp(),
                "log" | "ln" => a0.max(1e-12).ln(),
                "floor" => a0.floor(),
                "ceil" => a0.ceil(),
                "round" => a0.round(),
                "fract" => a0 - a0.floor(),
                "sign" => if a0 > 0.0 { 1.0 } else if a0 < 0.0 { -1.0 } else { 0.0 },
                "min" => a0.min(a1),
                "max" => a0.max(a1),
                "clamp" => a0.clamp(a1.min(a2), a1.max(a2)),
                "mix" | "lerp" => a0 + (a1 - a0) * a2,
                "step" => if a1 >= a0 { 1.0 } else { 0.0 },
                "smoothstep" => {
                    let t = ((a2 - a0) / (a1 - a0).max(1e-12)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                }
                "rad" | "radians" => a0.to_radians(),
                "deg" | "degrees" => a0.to_degrees(),
                "noise" => noise(a0, a1),
                "inertialize" => crate::anim::bollo_inertialize(a0 as f32, a1 as f32, a2 as f32, a3 as f32) as f64,
                _ => 0.0,
            }
        }
    };
    if v.is_finite() { v } else { 0.0 }
}

/// Smooth 1D gradient noise in [-1, 1]: `noise(x, seed)`, 0 at every integer `x`, continuous with a continuous
/// slope, and the same for the same inputs on every machine (handheld camera sway, flicker, wobble). Drivers call it
/// as `noise(t * freq)` or `noise(t * freq, seed)`.
pub fn noise(x: f64, seed: f64) -> f64 {
    fn grad(i: f64, seed: f64) -> f64 {
        // SplitMix64 over the lattice point and the seed, mapped to [-1, 1].
        let mut z = (i as i64 as u64) ^ seed.to_bits().wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
    if !x.is_finite() {
        return 0.0;
    }
    let i = x.floor();
    let t = x - i;
    let fade = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (g0, g1) = (grad(i, seed), grad(i + 1.0, seed));
    // Each gradient's ramp is at most 0.5 in size between the lattice points; ×2 fills [-1, 1].
    2.0 * (g0 * t + (g1 * (t - 1.0) - g0 * t) * fade)
}

#[cfg(test)]
mod tests {

    #[test]
    fn noise_is_bounded_smooth_and_seeded() {
        let mut prev = noise(0.0, 0.0);
        assert_eq!(prev, 0.0);
        let mut spread = 0.0f64;
        for k in 1..4000 {
            let x = k as f64 * 0.01;
            let v = noise(x, 0.0);
            assert!((-1.0..=1.0).contains(&v), "x={x} v={v}");
            assert!((v - prev).abs() < 0.05, "jump at x={x}");
            spread = spread.max(v.abs());
            prev = v;
        }
        assert!(spread > 0.3, "noise is almost flat: {spread}");
        assert_eq!(noise(3.7, 2.0), noise(3.7, 2.0));
        assert_ne!(noise(3.7, 2.0), noise(3.7, 5.0));
        let e = parse_expr("noise(t * 2, 7)").unwrap();
        let mut env = HashMap::new();
        env.insert("t", 1.3);
        assert_eq!(eval(&e, &env), noise(2.6, 7.0));
    }
    use super::*;

    #[test]
    fn math_expressions_and_ternary() {
        let e = parse_expr("clamp(sin(pi * 0.5) * 2.0 + a, 0.0, 2.5)").unwrap();
        let mut env = HashMap::new();
        env.insert("a", 1.0);
        assert!((eval(&e, &env) - 2.5).abs() < 1e-6);

        let t = parse_expr("x > 0.5 ? lerp(0.0, 10.0, x) : -1.0").unwrap();
        env.insert("x", 0.7);
        assert!((eval(&t, &env) - 7.0).abs() < 1e-6);
        env.insert("x", 0.2);
        assert!((eval(&t, &env) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn compiles_object_material_and_morph_drivers() {
        let sc: Scene = serde_json::from_str(r#"{
            "width": 64, "height": 64,
            "materials": {"m": {"base": [1, 0, 0]}},
            "objects": [
                {"name": "ctrl", "kind": "empty"},
                {"name": "face", "kind": "empty"}
            ],
            "drivers": [
                {"path": "objects.face.morph.smile", "expr": "clamp(a * 2, 0, 1)", "vars": {"a": "objects.ctrl.loc.z"}},
                {"path": "materials.m.emit_k", "expr": "sin(t) * 0.5 + 0.5"}
            ]
        }"#).unwrap();
        let ds = compile(&sc).unwrap();
        assert_eq!(ds.len(), 2);
        assert_eq!(ds[0].target, Prop::ObjMorph(1, "smile".into()));
        assert_eq!(ds[1].target, Prop::MatEmitK("m".into()));
    }
}
