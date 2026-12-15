//! USD ASCII (`.usda`) and package (`.usdz`) reader with layer composition, for `prim: "usda"`.
//!
//! It parses the text format into prim specs and composes them before reading geometry:
//! - layer stacks: `subLayers` (earlier = stronger), with the root layer strongest;
//! - arcs, strongest first as in USD's LIVRPS: local opinions, `inherits`, the selected `variants`, then
//!   `references` and `payload` (external `@file.usda@</Prim>`, `@file.usda@` = its `defaultPrim`, or internal
//!   `</Prim>`); paths inside a referenced prim are remapped under the prim that references it;
//! - `over` specs only add opinions, `class` prims are abstract, `active = false` and `visibility = "invisible"`
//!   prims are skipped.
//! Then every `Mesh` is read in world space: `xformOpOrder` (translate, scale, rotateX/Y/Z, rotateXYZ and the
//! other Euler orders, orient, transform, `!invert!` ops, `!resetXformStack!`), `points`, `faceVertexCounts`,
//! `faceVertexIndices`, `primvars:st` (vertex or face-varying, indexed or not), `normals`, `orientation`,
//! and `material:binding` to a `UsdPreviewSurface` (diffuseColor, roughness, metallic, emissiveColor, opacity,
//! diffuseColor from a `UsdUVTexture` file). A time-sampled attribute uses its first sample.
//! The root layer's `upAxis` and `metersPerUnit` are honored when declared (they override `up`).
//!
//! Binary crate files (`.usdc`, also inside `.usdz`) are read by `usdc.rs` into the same layer model. A mesh prim
//! (`prim: "usda"`) stays in its bind pose; `kind: "glb"` with a USD path skins and animates it (`load_glb`).
//! Not read: gprims other than `Mesh`, and `specializes` beyond being treated
//! like `inherits`. A reference whose target prim exists only through its ancestors' arcs is found by expanding
//! those ancestors first (ancestral composition).

use crate::geom::{GlbImage, GlbMat};
use crate::import::Imported;
use crate::mesh::Mesh;
use anyhow::{bail, ensure, Context, Result};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use std::collections::HashMap;
use std::rc::Rc;

// ------------------------------------------------------------------ tokens and values

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Str(String),
    Asset(String),
    Path(String),
    Num(f64),
    Ident(String),
    P(char),
}

fn lex(src: &str) -> Result<Vec<Tok>> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c == '#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if c == '"' || c == '\'' {
            let triple = src[i..].starts_with(if c == '"' { "\"\"\"" } else { "'''" });
            let q = if triple { &src[i..i + 3] } else { &src[i..i + 1] };
            let start = i + q.len();
            let mut j = start;
            let mut s = String::new();
            loop {
                ensure!(j < b.len(), "unterminated string");
                if src[j..].starts_with(q) {
                    break;
                }
                if b[j] == b'\\' && j + 1 < b.len() {
                    s.push(match b[j + 1] { b'n' => '\n', b't' => '\t', x => x as char });
                    j += 2;
                    continue;
                }
                let ch = src[j..].chars().next().unwrap();
                s.push(ch);
                j += ch.len_utf8();
            }
            out.push(Tok::Str(s));
            i = j + q.len();
        } else if c == '@' {
            let triple = src[i..].starts_with("@@@");
            let q = if triple { "@@@" } else { "@" };
            let start = i + q.len();
            let end = src[start..].find(q).context("unterminated asset path")? + start;
            out.push(Tok::Asset(src[start..end].to_string()));
            i = end + q.len();
        } else if c == '<' {
            let end = src[i..].find('>').context("unterminated prim path")? + i;
            out.push(Tok::Path(src[i + 1..end].to_string()));
            i = end + 1;
        } else if c.is_ascii_digit() || ((c == '-' || c == '+' || c == '.') && i + 1 < b.len() && (b[i + 1].is_ascii_digit() || b[i + 1] == b'.')) {
            let start = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || matches!(b[i], b'.' | b'-' | b'+')) {
                // an exponent sign is the only sign allowed inside a number
                if matches!(b[i], b'-' | b'+') && !matches!(b[i - 1], b'e' | b'E') {
                    break;
                }
                i += 1;
            }
            let t = &src[start..i];
            out.push(Tok::Num(t.parse::<f64>().with_context(|| format!("bad number \"{t}\""))?));
        } else if c.is_alphabetic() || c == '_' || c == '!' {
            let start = i;
            while i < b.len() && ((b[i] as char).is_alphanumeric() || matches!(b[i], b'_' | b':' | b'.' | b'!' | b'-') || b[i] >= 0x80) {
                i += 1;
            }
            let t = &src[start..i];
            match t {
                "inf" | "nan" | "-inf" => out.push(Tok::Num(t.parse().unwrap_or(0.0))),
                _ => out.push(Tok::Ident(t.to_string())),
            }
        } else if "=[](){},;:".contains(c) {
            out.push(Tok::P(c));
            i += 1;
        } else {
            bail!("unexpected character '{c}'");
        }
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
enum Val {
    Num(f64),
    Str(String),
    Ident(String),
    Path(String),
    /// asset reference with an optional target prim (`@a.usda@</X>`)
    Ref(String, Option<String>),
    List(Vec<Val>),
    Tuple(Vec<Val>),
    Dict(Vec<(String, Val)>),
}

impl Val {
    fn nums(&self, out: &mut Vec<f64>) {
        match self {
            Val::Num(x) => out.push(*x),
            Val::List(v) | Val::Tuple(v) => v.iter().for_each(|x| x.nums(out)),
            _ => {}
        }
    }
    fn flat(&self) -> Vec<f64> {
        let mut v = Vec::new();
        self.nums(&mut v);
        v
    }
    fn text(&self) -> Option<&str> {
        match self {
            Val::Str(s) | Val::Ident(s) => Some(s),
            _ => None,
        }
    }
    fn items(&self) -> Vec<&Val> {
        match self {
            Val::List(v) => v.iter().collect(),
            other => vec![other],
        }
    }
}

struct Parser {
    t: Vec<Tok>,
    i: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn peek_at(&self, k: usize) -> Option<&Tok> {
        self.t.get(self.i + k)
    }
    fn next(&mut self) -> Result<Tok> {
        let t = self.t.get(self.i).cloned().context("unexpected end of file")?;
        self.i += 1;
        Ok(t)
    }
    fn is(&self, c: char) -> bool {
        self.peek() == Some(&Tok::P(c))
    }
    fn eat(&mut self, c: char) -> bool {
        if self.is(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, c: char) -> Result<()> {
        let t = self.next()?;
        ensure!(t == Tok::P(c), "expected '{c}', found {t:?}");
        Ok(())
    }

    fn value(&mut self) -> Result<Val> {
        Ok(match self.next()? {
            Tok::Num(x) => Val::Num(x),
            Tok::Str(s) => Val::Str(s),
            Tok::Ident(s) => Val::Ident(s),
            Tok::Path(p) => Val::Path(p),
            Tok::Asset(a) => {
                let target = match self.peek() {
                    Some(Tok::Path(p)) => {
                        let p = p.clone();
                        self.i += 1;
                        Some(p)
                    }
                    _ => None,
                };
                // layer offset / reference metadata: `@a@ (offset = 10)`
                if self.is('(') {
                    self.skip_group()?;
                }
                Val::Ref(a, target)
            }
            Tok::P('[') => Val::List(self.seq(']')?),
            Tok::P('(') => Val::Tuple(self.seq(')')?),
            Tok::P('{') => {
                // `string shape = "box"` (variants, customData) or `1: (0, 0, 3)` (timeSamples)
                let mut d = Vec::new();
                while !self.eat('}') {
                    if self.eat(',') || self.eat(';') {
                        continue;
                    }
                    let typed = matches!((self.peek(), self.peek_at(1)), (Some(Tok::Ident(_)), Some(Tok::Ident(_)) | Some(Tok::Str(_))));
                    if typed {
                        self.i += 1;
                    }
                    let key = match self.next()? {
                        Tok::Num(x) => format!("{x}"),
                        Tok::Str(s) | Tok::Ident(s) => s,
                        t => bail!("bad dictionary key {t:?}"),
                    };
                    if !self.eat(':') {
                        self.expect('=')?;
                    }
                    let v = self.value()?;
                    d.push((key, v));
                }
                Val::Dict(d)
            }
            t => bail!("unexpected {t:?} where a value was expected"),
        })
    }

    fn seq(&mut self, close: char) -> Result<Vec<Val>> {
        let mut v = Vec::new();
        while !self.eat(close) {
            v.push(self.value()?);
            self.eat(',');
        }
        Ok(v)
    }

    fn skip_group(&mut self) -> Result<()> {
        let open = match self.next()? {
            Tok::P(c @ ('(' | '[' | '{')) => c,
            t => bail!("expected a group, found {t:?}"),
        };
        let close = match open { '(' => ')', '[' => ']', _ => '}' };
        let mut depth = 1;
        while depth > 0 {
            match self.next()? {
                Tok::P(c) if c == open => depth += 1,
                Tok::P(c) if c == close => depth -= 1,
                _ => {}
            }
        }
        Ok(())
    }

    /// `( key = value  prepend key = value  "doc" )`
    fn metadata(&mut self) -> Result<Vec<(String, Val)>> {
        let mut out = Vec::new();
        if !self.eat('(') {
            return Ok(out);
        }
        while !self.eat(')') {
            match self.next()? {
                Tok::Str(_) => {}
                Tok::Ident(mut k) => {
                    if matches!(k.as_str(), "prepend" | "append" | "add" | "delete" | "reorder") {
                        let op = k.clone();
                        k = match self.next()? {
                            Tok::Ident(s) => s,
                            t => bail!("expected a field after {op}, found {t:?}"),
                        };
                        if op == "delete" || op == "reorder" {
                            self.expect('=')?;
                            self.value()?;
                            continue;
                        }
                    }
                    if self.eat('=') {
                        let v = self.value()?;
                        out.push((k, v));
                    }
                }
                Tok::P(';') | Tok::P(',') => {}
                t => bail!("unexpected {t:?} in metadata"),
            }
        }
        Ok(out)
    }
}

// ------------------------------------------------------------------ specs

#[derive(Clone, Debug, PartialEq)]
enum Spec {
    Def,
    Over,
    Class,
}

#[derive(Clone, Debug)]
struct PrimSpec {
    spec: Spec,
    ty: Option<String>,
    name: String,
    meta: Vec<(String, Val)>,
    props: Vec<(String, Val)>,
    children: Vec<PrimSpec>,
    /// variant set → [(variant name, body)]
    variants: Vec<(String, Vec<(String, PrimSpec)>)>,
    /// key of the layer stack this spec came from (for asset paths and internal references)
    layer: Rc<str>,
}

impl PrimSpec {
    fn meta(&self, k: &str) -> Option<&Val> {
        self.meta.iter().find(|(n, _)| n == k).map(|(_, v)| v)
    }
}

fn is_spec(t: Option<&Tok>) -> bool {
    matches!(t, Some(Tok::Ident(s)) if s == "def" || s == "over" || s == "class")
}

fn prim(p: &mut Parser, layer: &Rc<str>) -> Result<PrimSpec> {
    let spec = match p.next()? {
        Tok::Ident(s) if s == "def" => Spec::Def,
        Tok::Ident(s) if s == "over" => Spec::Over,
        Tok::Ident(s) if s == "class" => Spec::Class,
        t => bail!("expected def/over/class, found {t:?}"),
    };
    let ty = match p.peek() {
        Some(Tok::Ident(t)) => {
            let t = t.clone();
            p.i += 1;
            Some(t)
        }
        _ => None,
    };
    let name = match p.next()? {
        Tok::Str(s) => s,
        t => bail!("expected a prim name, found {t:?}"),
    };
    let meta = p.metadata()?;
    let mut ps = PrimSpec { spec, ty, name, meta, props: Vec::new(), children: Vec::new(), variants: Vec::new(), layer: layer.clone() };
    p.expect('{')?;
    body(p, &mut ps, layer)?;
    Ok(ps)
}

fn body(p: &mut Parser, ps: &mut PrimSpec, layer: &Rc<str>) -> Result<()> {
    loop {
        if p.eat('}') {
            return Ok(());
        }
        if p.eat(';') {
            continue;
        }
        if is_spec(p.peek()) {
            ps.children.push(prim(p, layer)?);
            continue;
        }
        if matches!(p.peek(), Some(Tok::Ident(s)) if s == "variantSet") {
            p.i += 1;
            let set = match p.next()? {
                Tok::Str(s) => s,
                t => bail!("expected a variant set name, found {t:?}"),
            };
            p.expect('=')?;
            p.expect('{')?;
            let mut list = Vec::new();
            while !p.eat('}') {
                let vname = match p.next()? {
                    Tok::Str(s) => s,
                    t => bail!("expected a variant name, found {t:?}"),
                };
                let meta = p.metadata()?;
                p.expect('{')?;
                let mut vb = PrimSpec { spec: Spec::Over, ty: None, name: ps.name.clone(), meta, props: Vec::new(), children: Vec::new(), variants: Vec::new(), layer: layer.clone() };
                body(p, &mut vb, layer)?;
                list.push((vname, vb));
            }
            ps.variants.push((set, list));
            continue;
        }
        // property: [custom] [uniform|varying|config] <type>[[]] <name> [= value] [(metadata)]  |  rel <name> [= targets]
        let mut words: Vec<String> = Vec::new();
        loop {
            match p.peek() {
                Some(Tok::Ident(s)) => {
                    words.push(s.clone());
                    p.i += 1;
                    if p.is('[') && p.peek_at(1) == Some(&Tok::P(']')) {
                        p.i += 2;
                    }
                }
                _ => break,
            }
        }
        ensure!(!words.is_empty(), "unexpected {:?} in prim \"{}\"", p.peek(), ps.name);
        let name = words.pop().unwrap();
        if p.eat('=') {
            let v = p.value()?;
            ps.props.push((name.clone(), v));
        }
        if p.is('(') {
            // attribute metadata: keep the primvar layout (`elementSize`, `interpolation`), skip the rest
            let at = p.i;
            match p.metadata() {
                Ok(m) => {
                    for (k, v) in m {
                        if k == "elementSize" || k == "interpolation" {
                            ps.props.push((format!("{name}.{k}"), v));
                        }
                    }
                }
                Err(_) => {
                    p.i = at;
                    p.skip_group()?;
                }
            }
        }
    }
}

struct Layer {
    meta: Vec<(String, Val)>,
    roots: Vec<PrimSpec>,
}

fn parse_layer(text: &str, key: &Rc<str>) -> Result<Layer> {
    let first = text.trim_start();
    ensure!(first.starts_with("#usda"), "not a USDA layer (missing #usda header)");
    let mut p = Parser { t: lex(text)?, i: 0 };
    let meta = p.metadata()?;
    let mut roots = Vec::new();
    while p.peek().is_some() {
        if p.eat(';') {
            continue;
        }
        roots.push(prim(&mut p, key)?);
    }
    Ok(Layer { meta, roots })
}

// ------------------------------------------------------------------ files and layer stacks

/// Where layers come from: the file system, or the entries of a `.usdz` package.
struct Store {
    pkg: HashMap<String, Vec<u8>>,
    stacks: HashMap<String, Rc<Vec<Rc<Layer>>>>,
    warns: Vec<String>,
}

fn join(base: &str, rel: &str) -> String {
    if rel.starts_with('/') || base.is_empty() {
        return rel.to_string();
    }
    let dir = match base.rfind('/') {
        Some(i) => &base[..=i],
        None => "",
    };
    let full = format!("{dir}{rel}");
    let mut parts: Vec<&str> = Vec::new();
    for s in full.split('/') {
        match s {
            "." => {}
            ".." if parts.last().is_some_and(|x| *x != "..") => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

#[path = "usdc.rs"]
mod usdc;

/// A layer from its bytes: binary crate (`PXR-USDC`) or text.
fn parse_bytes(bytes: &[u8], key: &Rc<str>) -> Result<Layer> {
    if bytes.starts_with(b"PXR-USDC") {
        return usdc::parse(bytes, key);
    }
    parse_layer(&String::from_utf8_lossy(bytes), key)
}

impl Store {
    fn read(&self, key: &str) -> Result<Vec<u8>> {
        if let Some(b) = self.pkg.get(key) {
            return Ok(b.clone());
        }
        let b = std::fs::read(key).with_context(|| format!("reading layer {key}"))?;
        if key.to_ascii_lowercase().ends_with(".usdz") {
            bail!("{key}: a .usdz referenced from another layer is not supported");
        }
        Ok(b)
    }

    /// The layer stack rooted at `key`: the layer and its sublayers, strongest first.
    fn stack(&mut self, key: &str, depth: usize) -> Result<Rc<Vec<Rc<Layer>>>> {
        if let Some(s) = self.stacks.get(key) {
            return Ok(s.clone());
        }
        ensure!(depth < 32, "layer composition deeper than 32 (a cycle?) at {key}");
        let rk: Rc<str> = Rc::from(key);
        let layer = Rc::new(parse_bytes(&self.read(key)?, &rk).with_context(|| key.to_string())?);
        let mut out = vec![layer.clone()];
        if let Some(Val::List(subs)) = layer.meta.iter().find(|(k, _)| k == "subLayers").map(|(_, v)| v) {
            for s in subs {
                if let Val::Ref(a, _) = s {
                    let sk = join(key, a);
                    out.extend(self.stack(&sk, depth + 1)?.iter().cloned());
                }
            }
        }
        let rc = Rc::new(out);
        self.stacks.insert(key.to_string(), rc.clone());
        Ok(rc)
    }
}

/// Specs at `path` (`/A/B`) in a layer stack, strongest first.
fn specs_at(stack: &[Rc<Layer>], path: &str) -> Vec<PrimSpec> {
    let names: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    let mut out = Vec::new();
    for l in stack {
        let mut level: Vec<&PrimSpec> = l.roots.iter().collect();
        let mut found: Option<&PrimSpec> = None;
        for (k, n) in names.iter().enumerate() {
            found = level.iter().copied().find(|p| p.name == *n);
            match found {
                Some(p) if k + 1 < names.len() => level = p.children.iter().collect(),
                _ => break,
            }
        }
        if let Some(p) = found {
            out.push(p.clone());
        }
    }
    out
}

fn default_prim(stack: &[Rc<Layer>]) -> Option<String> {
    stack.iter().find_map(|l| l.meta.iter().find(|(k, _)| k == "defaultPrim").and_then(|(_, v)| v.text().map(String::from)))
        .or_else(|| stack.first().and_then(|l| l.roots.iter().find(|p| p.spec == Spec::Def).map(|p| p.name.clone())))
}

/// Rewrites prim paths under `from` to live under `to` (reference remapping).
fn remap(ps: &mut PrimSpec, from: &str, to: &str) {
    fn fix(v: &mut Val, from: &str, to: &str) {
        match v {
            Val::Path(p) => {
                if p == from || p.starts_with(&format!("{from}/")) || p.starts_with(&format!("{from}.")) {
                    *p = format!("{to}{}", &p[from.len()..]);
                }
            }
            Val::List(l) | Val::Tuple(l) => l.iter_mut().for_each(|x| fix(x, from, to)),
            Val::Dict(d) => d.iter_mut().for_each(|(_, x)| fix(x, from, to)),
            _ => {}
        }
    }
    ps.props.iter_mut().for_each(|(_, v)| fix(v, from, to));
    ps.meta.iter_mut().for_each(|(_, v)| fix(v, from, to));
    ps.children.iter_mut().for_each(|c| remap(c, from, to));
    for (_, vs) in &mut ps.variants {
        vs.iter_mut().for_each(|(_, b)| remap(b, from, to));
    }
}

// ------------------------------------------------------------------ composition

struct Node {
    path: String,
    ty: Option<String>,
    defined: bool,
    abstract_: bool,
    props: HashMap<String, Val>,
    children: Vec<Node>,
}

impl Node {
    fn prop(&self, k: &str) -> Option<&Val> {
        self.props.get(k).or_else(|| match self.props.get(&format!("{k}.timeSamples")) {
            Some(Val::Dict(d)) => d.first().map(|(_, v)| v),
            _ => None,
        })
    }
    fn find(&self, path: &str) -> Option<&Node> {
        if self.path == path {
            return Some(self);
        }
        self.children.iter().find(|c| path == c.path || path.starts_with(&format!("{}/", c.path))).and_then(|c| c.find(path))
    }
}

/// Flattens the opinions for one prim, strongest first: local specs, inherits, selected variants, references and
/// payloads (each target expanded the same way). `path` is the prim's composed path; `root` the root stack key.
fn expand(st: &mut Store, local: Vec<PrimSpec>, path: &str, sel: &mut HashMap<String, String>, depth: usize) -> Result<Vec<PrimSpec>> {
    ensure!(depth < 32, "composition deeper than 32 at {path} (a reference cycle?)");
    let mut out = local;
    // variant selections: the strongest opinion wins
    for s in &out {
        if let Some(Val::Dict(d)) = s.meta("variants") {
            for (k, v) in d {
                if let Some(t) = v.text() {
                    sel.entry(k.clone()).or_insert_with(|| t.to_string());
                }
            }
        }
    }
    let mut arcs_inh: Vec<(Rc<str>, String)> = Vec::new();
    let mut arcs_ref: Vec<(Rc<str>, Val)> = Vec::new();
    let mut variant_bodies = Vec::new();
    for s in &out {
        for key in ["inherits", "specializes"] {
            if let Some(v) = s.meta(key) {
                for it in v.items() {
                    if let Val::Path(p) = it {
                        arcs_inh.push((s.layer.clone(), p.clone()));
                    }
                }
            }
        }
        for (set, vs) in &s.variants {
            if let Some(chosen) = sel.get(set) {
                if let Some((_, b)) = vs.iter().find(|(n, _)| n == chosen) {
                    variant_bodies.push(b.clone());
                }
            }
        }
        for key in ["references", "payload"] {
            if let Some(v) = s.meta(key) {
                for it in v.items() {
                    arcs_ref.push((s.layer.clone(), it.clone()));
                }
            }
        }
    }
    // inherits: same layer stack, the class prim's opinions under this path
    for (layer, cls) in arcs_inh {
        let stack = st.stack(&layer, 0)?;
        let mut specs = specs_at(&stack, &cls);
        specs.iter_mut().for_each(|s| remap(s, &cls, path));
        let more = expand(st, specs, path, sel, depth + 1)?;
        out.extend(more);
    }
    if !variant_bodies.is_empty() {
        let more = expand(st, variant_bodies, path, sel, depth + 1)?;
        out.extend(more);
    }
    for (layer, r) in arcs_ref {
        let (key, target) = match r {
            Val::Ref(a, t) => (join(&layer, &a), t),
            Val::Path(p) => (layer.to_string(), Some(p)),
            _ => continue,
        };
        let stack = st.stack(&key, depth + 1)?;
        let Some(target) = target.or_else(|| default_prim(&stack).map(|n| format!("/{n}"))) else {
            st.warns.push(format!("USD: reference to {key} has no target prim and the layer no defaultPrim"));
            continue;
        };
        let mut specs = specs_at(&stack, &target);
        if specs.is_empty() {
            specs = ancestral(st, &stack, &target, depth + 1)?;
        }
        if specs.is_empty() {
            st.warns.push(format!("USD: reference target {target} not found in {key}"));
            continue;
        }
        specs.iter_mut().for_each(|s| remap(s, &target, path));
        let more = expand(st, specs, path, sel, depth + 1)?;
        out.extend(more);
    }
    Ok(out)
}

/// Specs of a prim that only exists through its ancestors' arcs (ancestral composition): each ancestor is expanded
/// in turn and the next name is looked up among the children it brings.
fn ancestral(st: &mut Store, stack: &[Rc<Layer>], target: &str, depth: usize) -> Result<Vec<PrimSpec>> {
    let names: Vec<&str> = target.split('/').filter(|s| !s.is_empty()).collect();
    if names.len() < 2 {
        return Ok(Vec::new());
    }
    let mut p = format!("/{}", names[0]);
    let mut specs = specs_at(stack, &p);
    for n in &names[1..] {
        if specs.is_empty() {
            break;
        }
        let full = expand(st, specs, &p, &mut HashMap::new(), depth)?;
        specs = full.iter().flat_map(|s| s.children.iter().filter(|c| c.name == *n).cloned()).collect();
        p = format!("{p}/{n}");
    }
    Ok(specs)
}

fn compose(st: &mut Store, local: Vec<PrimSpec>, path: String, depth: usize) -> Result<Node> {
    let mut sel = HashMap::new();
    let specs = expand(st, local, &path, &mut sel, depth)?;
    let mut node = Node { path: path.clone(), ty: None, defined: false, abstract_: false, props: HashMap::new(), children: Vec::new() };
    let mut child_specs: Vec<(String, Vec<PrimSpec>)> = Vec::new();
    for s in &specs {
        if node.ty.is_none() {
            node.ty = s.ty.clone();
        }
        node.defined |= s.spec == Spec::Def;
        for (k, v) in &s.props {
            // asset paths resolve against the layer that authored them
            node.props.entry(k.clone()).or_insert_with(|| match v {
                Val::Ref(a, t) => Val::Ref(join(&s.layer, a), t.clone()),
                other => other.clone(),
            });
        }
        for c in &s.children {
            match child_specs.iter_mut().find(|(n, _)| n == &c.name) {
                Some((_, l)) => l.push(c.clone()),
                None => child_specs.push((c.name.clone(), vec![c.clone()])),
            }
        }
    }
    // the strongest spec decides class-ness and activity
    node.abstract_ = specs.first().map(|s| s.spec == Spec::Class).unwrap_or(false);
    let active = specs.iter().find_map(|s| s.meta("active")).map(|v| !matches!(v, Val::Ident(x) if x == "false")).unwrap_or(true);
    if !active {
        node.defined = false;
        return Ok(node);
    }
    for (name, l) in child_specs {
        let cp = if path == "/" { format!("/{name}") } else { format!("{path}/{name}") };
        node.children.push(compose(st, l, cp, depth)?);
    }
    Ok(node)
}

// ------------------------------------------------------------------ transforms

fn op_matrix(op: &str, v: &Val) -> Option<Mat4> {
    let f = v.flat();
    let base = op.trim_start_matches("xformOp:");
    let kind = base.split(':').next().unwrap_or("");
    let v3 = || (f.len() >= 3).then(|| Vec3::new(f[0] as f32, f[1] as f32, f[2] as f32));
    let ang = |i: usize| (f.get(i).copied().unwrap_or(0.0) as f32).to_radians();
    Some(match kind {
        "translate" => Mat4::from_translation(v3()?),
        "scale" => Mat4::from_scale(if f.len() == 1 { Vec3::splat(f[0] as f32) } else { v3()? }),
        "rotateX" => Mat4::from_rotation_x(ang(0)),
        "rotateY" => Mat4::from_rotation_y(ang(0)),
        "rotateZ" => Mat4::from_rotation_z(ang(0)),
        // rotateABC: rotate about A first, then B, then C (column vectors: C·B·A)
        k if k.len() == 9 && k.starts_with("rotate") => {
            let axes: Vec<char> = k[6..].chars().collect();
            let mut m = Mat4::IDENTITY;
            for (i, a) in axes.iter().enumerate() {
                let r = match a {
                    'X' => Mat4::from_rotation_x(ang(i)),
                    'Y' => Mat4::from_rotation_y(ang(i)),
                    _ => Mat4::from_rotation_z(ang(i)),
                };
                m = r * m;
            }
            m
        }
        // quaternion (real, i, j, k)
        "orient" if f.len() == 4 => Mat4::from_quat(Quat::from_xyzw(f[1] as f32, f[2] as f32, f[3] as f32, f[0] as f32).normalize()),
        // row-major with row vectors in USD: its rows are glam's columns
        "transform" if f.len() == 16 => Mat4::from_cols_array(&std::array::from_fn(|i| f[i] as f32)),
        _ => return None,
    })
}

/// Local matrix and whether `!resetXformStack!` cuts the parent transform.
fn local_xf(n: &Node, warns: &mut Vec<String>) -> (Mat4, bool) {
    let Some(Val::List(order)) = n.prop("xformOpOrder") else { return (Mat4::IDENTITY, false) };
    let mut m = Mat4::IDENTITY;
    let mut reset = false;
    for o in order {
        let Some(name) = o.text() else { continue };
        if name == "!resetXformStack!" {
            reset = true;
            m = Mat4::IDENTITY;
            continue;
        }
        let (inv, op) = match name.strip_prefix("!invert!") {
            Some(x) => (true, x),
            None => (false, name),
        };
        match n.prop(op).and_then(|v| op_matrix(op, v)) {
            Some(x) => m *= if inv { x.inverse() } else { x },
            None => warns.push(format!("USD: {} op {op} not understood (ignored)", n.path)),
        }
    }
    (m, reset)
}

// ------------------------------------------------------------------ materials

struct Mats<'a> {
    root: &'a Node,
    ids: HashMap<String, u32>,
    mats: Vec<GlbMat>,
    names: Vec<String>,
    images: Vec<GlbImage>,
    pkg: &'a HashMap<String, Vec<u8>>,
}

fn color(v: Option<&Val>) -> Option<[f32; 3]> {
    let f = v?.flat();
    (f.len() >= 3).then(|| [f[0] as f32, f[1] as f32, f[2] as f32])
}

impl Mats<'_> {
    fn surface<'n>(&self, mat: &'n Node) -> Option<&'n Node> {
        fn walk<'n>(n: &'n Node) -> Option<&'n Node> {
            if n.ty.as_deref() == Some("Shader") && n.prop("info:id").and_then(|v| v.text()) == Some("UsdPreviewSurface") {
                return Some(n);
            }
            n.children.iter().find_map(walk)
        }
        walk(mat)
    }

    fn texture(&mut self, shader: &Node, input: &str, warns: &mut Vec<String>) -> Option<usize> {
        let src = match shader.props.get(&format!("{input}.connect")) {
            Some(Val::Path(p)) => p.clone(),
            Some(Val::List(l)) => match l.first() {
                Some(Val::Path(p)) => p.clone(),
                _ => return None,
            },
            _ => return None,
        };
        let tex_path = src.split('.').next().unwrap_or(&src);
        let tex = self.root.find(tex_path)?;
        let Some(Val::Ref(key, _)) = tex.prop("inputs:file") else { return None };
        let key = key.clone();
        let img = match self.pkg.get(&key) {
            Some(b) => image::load_from_memory(b),
            None => image::open(&key),
        };
        match img {
            Ok(im) => {
                let im = im.to_rgba8();
                let (w, h) = im.dimensions();
                self.images.push(GlbImage { w, h, rgba: im.into_raw() });
                Some(self.images.len() - 1)
            }
            Err(e) => {
                warns.push(format!("USD: texture {key}: {e}"));
                None
            }
        }
    }

    /// Face material id (0 = none) for a bound material path.
    fn id(&mut self, path: &str, warns: &mut Vec<String>) -> u32 {
        if let Some(&i) = self.ids.get(path) {
            return i;
        }
        let root = self.root;
        let Some(mat) = root.find(path) else {
            warns.push(format!("USD: material {path} not found"));
            self.ids.insert(path.to_string(), 0);
            return 0;
        };
        let mut gm = GlbMat { base: [0.18, 0.18, 0.18, 1.0], rough: 0.5, metal: 0.0, emit: [0.0; 3], base_tex: None, normal_tex: None, mr_tex: None, occ_tex: None, occ_strength: 0.0, alpha_blend: false, alpha_mask: false, nearest: false };
        match self.surface(mat) {
            Some(s) => {
                if let Some(c) = color(s.prop("inputs:diffuseColor")) {
                    gm.base = [c[0], c[1], c[2], 1.0];
                }
                if let Some(t) = self.texture(s, "inputs:diffuseColor", warns) {
                    gm.base_tex = Some(t);
                    gm.base = [1.0, 1.0, 1.0, 1.0];
                }
                if let Some(x) = s.prop("inputs:roughness").and_then(|v| v.flat().first().copied()) {
                    gm.rough = x as f32;
                }
                if let Some(x) = s.prop("inputs:metallic").and_then(|v| v.flat().first().copied()) {
                    gm.metal = x as f32;
                }
                if let Some(c) = color(s.prop("inputs:emissiveColor")) {
                    gm.emit = c;
                }
                if let Some(x) = s.prop("inputs:opacity").and_then(|v| v.flat().first().copied()) {
                    gm.base[3] = x as f32;
                    gm.alpha_blend = x < 1.0;
                }
            }
            None => warns.push(format!("USD: material {path} has no UsdPreviewSurface shader (default grey)")),
        }
        self.mats.push(gm);
        self.names.push(path.rsplit('/').next().unwrap_or(path).to_string());
        let id = self.mats.len() as u32;
        self.ids.insert(path.to_string(), id);
        id
    }
}

// ------------------------------------------------------------------ meshes

fn read_mesh(n: &Node, xf: Mat4, out: &mut Mesh, mat: u32, face_mat: &HashMap<usize, u32>, warns: &mut Vec<String>) -> Result<bool> {
    let pts = n.prop("points").map(|v| v.flat()).unwrap_or_default();
    let counts: Vec<i64> = n.prop("faceVertexCounts").map(|v| v.flat()).unwrap_or_default().into_iter().map(|x| x as i64).collect();
    let idx: Vec<i64> = n.prop("faceVertexIndices").map(|v| v.flat()).unwrap_or_default().into_iter().map(|x| x as i64).collect();
    if pts.is_empty() || counts.is_empty() {
        warns.push(format!("USD: mesh {} without points or faces (skipped)", n.path));
        return Ok(false);
    }
    let base = out.pos.len() as u32;
    let nv = pts.len() / 3;
    for c in pts.chunks_exact(3) {
        out.pos.push(xf.transform_point3(Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32)));
    }
    // primvar expansion: indexed values become per-element values
    let expand = |name: &str, dim: usize| -> Vec<f64> {
        let raw = n.prop(name).map(|v| v.flat()).unwrap_or_default();
        match n.prop(&format!("{name}:indices")) {
            Some(iv) => iv.flat().into_iter().flat_map(|i| raw.get(i as usize * dim..i as usize * dim + dim).map(|s| s.to_vec()).unwrap_or(vec![0.0; dim])).collect(),
            None => raw,
        }
    };
    let st = expand("primvars:st", 2);
    let st = if st.is_empty() { expand("primvars:UVMap", 2) } else { st };
    let nr = expand("normals", 3);
    let nr = if nr.is_empty() { expand("primvars:normals", 3) } else { nr };
    let nm = Mat3::from_mat4(xf).inverse().transpose();
    let left = n.prop("orientation").and_then(|v| v.text()) == Some("leftHanded");
    let flip = left != (xf.determinant() < 0.0);
    let has_n = !nr.is_empty();
    let mut cur = 0usize;
    for (fi, &c) in counts.iter().enumerate() {
        let mat = face_mat.get(&fi).copied().unwrap_or(mat);
        let k = c.max(0) as usize;
        ensure!(cur + k <= idx.len(), "USD: mesh {} has fewer faceVertexIndices than its counts need", n.path);
        if k >= 3 {
            let mut vs = Vec::with_capacity(k);
            let mut us = Vec::with_capacity(k);
            let mut ns = Vec::with_capacity(k);
            for j in 0..k {
                let ci = cur + j;
                let vi = idx[ci];
                ensure!(vi >= 0 && (vi as usize) < nv, "USD: mesh {} vertex index {vi} out of range", n.path);
                let vi = vi as usize;
                vs.push(base + vi as u32);
                let pick = |a: &[f64], d: usize| -> Option<Vec<f64>> {
                    let e = if a.len() == idx.len() * d { ci } else if a.len() == nv * d { vi } else { return None };
                    Some(a[e * d..e * d + d].to_vec())
                };
                us.push(pick(&st, 2).map(|u| Vec2::new(u[0] as f32, 1.0 - u[1] as f32)).unwrap_or(Vec2::ZERO));
                ns.push(pick(&nr, 3).map(|v| (nm * Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32)).normalize_or_zero()).unwrap_or(Vec3::ZERO));
            }
            if flip {
                vs.reverse();
                us.reverse();
                ns.reverse();
            }
            out.add_face(&vs, &us, &ns, mat, has_n);
        }
        cur += k;
    }
    Ok(has_n)
}

fn walk(n: &Node, parent: Mat4, out: &mut Mesh, mats: &mut Mats, warns: &mut Vec<String>, has_n: &mut bool, skel: &mut bool) -> Result<()> {
    if !n.defined || n.abstract_ {
        return Ok(());
    }
    if n.prop("visibility").and_then(|v| v.text()) == Some("invisible") {
        return Ok(());
    }
    let (l, reset) = local_xf(n, warns);
    let xf = if reset { l } else { parent * l };
    match n.ty.as_deref() {
        Some("Mesh") => {
            let bind = |n: &Node, mats: &mut Mats, warns: &mut Vec<String>| match n.prop("material:binding") {
                Some(Val::Path(p)) => mats.id(p, warns),
                Some(Val::List(l)) => match l.first() {
                    Some(Val::Path(p)) => mats.id(p, warns),
                    _ => 0,
                },
                _ => 0,
            };
            let mat = bind(n, mats, warns);
            // GeomSubset children (elementType "face", family "materialBind" or unnamed) bind their faces
            let mut face_mat = HashMap::new();
            for c in n.children.iter().filter(|c| c.defined && c.ty.as_deref() == Some("GeomSubset")) {
                if c.prop("elementType").and_then(|v| v.text()).is_some_and(|t| t != "face") {
                    continue;
                }
                if c.prop("familyName").and_then(|v| v.text()).is_some_and(|f| f != "materialBind") {
                    continue;
                }
                let m = bind(c, mats, warns);
                if m == 0 {
                    continue;
                }
                for i in c.prop("indices").map(|v| v.flat()).unwrap_or_default() {
                    face_mat.insert(i as usize, m);
                }
            }
            *has_n |= read_mesh(n, xf, out, mat, &face_mat, warns)?;
        }
        Some("SkelRoot" | "Skeleton" | "SkelAnimation") => *skel = true,
        Some(t @ ("Cube" | "Sphere" | "Cylinder" | "Cone" | "Capsule" | "Plane" | "BasisCurves" | "Points" | "NurbsPatch")) => {
            warns.push(format!("USD: {} is a {t}; only Mesh prims are imported", n.path))
        }
        _ => {}
    }
    for c in &n.children {
        walk(c, xf, out, mats, warns, has_n, skel)?;
    }
    Ok(())
}

// ------------------------------------------------------------------ entry

/// Stored (uncompressed) zip entries, as `.usdz` requires.
fn unzip_stored(b: &[u8]) -> Result<Vec<(String, Vec<u8>)>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 30 <= b.len() && b[i..i + 4] == [0x50, 0x4b, 0x03, 0x04] {
        let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as usize;
        let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as usize;
        let method = u16_at(i + 8);
        let size = u32_at(i + 18);
        let nlen = u16_at(i + 26);
        let xlen = u16_at(i + 28);
        let name_end = i + 30 + nlen;
        ensure!(name_end <= b.len(), "usdz: truncated entry header");
        let name = String::from_utf8_lossy(&b[i + 30..name_end]).into_owned();
        ensure!(method == 0, "usdz: entry {name} is compressed (a .usdz must store its files uncompressed)");
        let start = name_end + xlen;
        ensure!(start + size <= b.len(), "usdz: truncated entry {name}");
        out.push((name, b[start..start + size].to_vec()));
        i = start + size;
    }
    ensure!(!out.is_empty(), "usdz: no zip entries");
    Ok(out)
}

/// Imports a `.usda` or `.usdz`. Returns the mesh and whether the stage's `upAxis` was applied (then the caller
/// must not rotate again).
/// A composed stage: every root prim, the stage fix (Y-up → Z-up, units → meters) and time base.
struct Stage {
    store: Store,
    world: Node,
    fix: Mat4,
    oriented: bool,
    /// time codes per second (`timeCodesPerSecond`, else `framesPerSecond`, else 24)
    tcps: f32,
}

fn open_stage(path: &str, bytes: &[u8]) -> Result<Stage> {
    let mut store = Store { pkg: HashMap::new(), stacks: HashMap::new(), warns: Vec::new() };
    let root_key = if path.to_ascii_lowercase().ends_with(".usdz") {
        let entries = unzip_stored(bytes).with_context(|| path.to_string())?;
        let first = entries.first().map(|e| e.0.clone()).unwrap();
        for (n, b) in entries {
            store.pkg.insert(n, b);
        }
        first
    } else {
        // `std::fs` paths, normalized to `/` so `join` resolves relative assets
        let p = path.replace('\\', "/");
        let rk: Rc<str> = Rc::from(p.as_str());
        let layer = Rc::new(parse_bytes(bytes, &rk)?);
        let mut stack = vec![layer.clone()];
        if let Some(Val::List(subs)) = layer.meta.iter().find(|(k, _)| k == "subLayers").map(|(_, v)| v) {
            for s in subs {
                if let Val::Ref(a, _) = s {
                    stack.extend(store.stack(&join(&p, a), 1)?.iter().cloned());
                }
            }
        }
        store.stacks.insert(p.clone(), Rc::new(stack));
        p
    };
    let stack = store.stack(&root_key, 0)?;
    let meta = &stack[0].meta;
    let up_axis = meta.iter().find(|(k, _)| k == "upAxis").and_then(|(_, v)| v.text().map(String::from));
    let mpu = meta.iter().find(|(k, _)| k == "metersPerUnit").and_then(|(_, v)| v.flat().first().copied()).unwrap_or(1.0) as f32;
    // compose every root prim name across the stack
    let mut names: Vec<String> = Vec::new();
    for l in stack.iter() {
        for r in &l.roots {
            if !names.contains(&r.name) {
                names.push(r.name.clone());
            }
        }
    }
    let mut roots = Vec::new();
    for n in names {
        let specs = specs_at(&stack, &format!("/{n}"));
        roots.push(compose(&mut store, specs, format!("/{n}"), 0)?);
    }
    let world = Node { path: "/".into(), ty: None, defined: true, abstract_: false, props: HashMap::new(), children: roots };
    let tcps = meta
        .iter()
        .find(|(k, _)| k == "timeCodesPerSecond")
        .or_else(|| meta.iter().find(|(k, _)| k == "framesPerSecond"))
        .and_then(|(_, v)| v.flat().first().copied())
        .filter(|x| *x > 0.0)
        .unwrap_or(24.0) as f32;
    // stage orientation: Z-up stays, Y-up is turned to Z-up here; units become meters
    let fix = match up_axis.as_deref() {
        Some("Y") => crate::geom::y_to_z(),
        _ => Mat4::IDENTITY,
    } * Mat4::from_scale(Vec3::splat(mpu));
    Ok(Stage { store, world, fix, oriented: up_axis.is_some(), tcps })
}

pub fn import(path: &str, bytes: &[u8]) -> Result<(Imported, bool)> {
    let Stage { mut store, world, fix, oriented, .. } = open_stage(path, bytes)?;
    let mut warns = std::mem::take(&mut store.warns);
    let mut mesh = Mesh::default();
    let mut mats = Mats { root: &world, ids: HashMap::new(), mats: Vec::new(), names: Vec::new(), images: Vec::new(), pkg: &store.pkg };
    let (mut has_n, mut skel) = (false, false);
    for c in &world.children {
        walk(c, fix, &mut mesh, &mut mats, &mut warns, &mut has_n, &mut skel)?;
    }
    if skel {
        warns.push("USD: UsdSkel skinning/animation is not applied to a mesh prim (bind pose); load the file as `kind: \"glb\"` to skin and animate it".into());
    }
    let (m, names, images) = (std::mem::take(&mut mats.mats), std::mem::take(&mut mats.names), std::mem::take(&mut mats.images));
    if has_n {
        mesh.corner_nrm.iter_mut().for_each(|n| *n = n.normalize_or_zero());
        mesh.derive_flags();
    } else {
        mesh.recompute_normals(None);
    }
    Ok((Imported { mesh, mats: m, mat_names: names, images, warns }, oriented))
}

// ------------------------------------------------------------------ UsdSkel → rig (kind: "glb")

fn rel_target(n: &Node, k: &str) -> Option<String> {
    match n.props.get(k)? {
        Val::Path(p) => Some(p.clone()),
        Val::List(l) => l.iter().find_map(|v| if let Val::Path(p) = v { Some(p.clone()) } else { None }),
        _ => None,
    }
}

fn tokens(v: Option<&Val>) -> Vec<String> {
    match v {
        Some(Val::List(l)) => l.iter().filter_map(|x| x.text().map(String::from)).collect(),
        _ => Vec::new(),
    }
}

fn mat4s(v: Option<&Val>) -> Vec<Mat4> {
    let f = v.map(|v| v.flat()).unwrap_or_default();
    f.chunks_exact(16).map(|c| Mat4::from_cols_array(&std::array::from_fn(|i| c[i] as f32))).collect()
}

/// Time samples of an attribute (time code, value), or its default as one sample at 0.
fn samples<'a>(n: &'a Node, k: &str) -> Vec<(f64, &'a Val)> {
    if let Some(Val::Dict(d)) = n.props.get(&format!("{k}.timeSamples")) {
        let mut v: Vec<(f64, &Val)> = d.iter().filter_map(|(t, v)| t.parse::<f64>().ok().map(|t| (t, v))).collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        if !v.is_empty() {
            return v;
        }
    }
    n.props.get(k).map(|v| vec![(0.0, v)]).unwrap_or_default()
}

struct SkelFound<'a> {
    node: &'a Node,
    xf: Mat4,
    anim: Option<String>,
}

struct MeshFound<'a> {
    node: &'a Node,
    xf: Mat4,
    skel: Option<String>,
}

fn find_skel<'a>(n: &'a Node, parent: Mat4, skel: Option<String>, anim: Option<String>, sk: &mut Vec<SkelFound<'a>>, ms: &mut Vec<MeshFound<'a>>, warns: &mut Vec<String>) {
    if !n.defined || n.abstract_ || n.prop("visibility").and_then(|v| v.text()) == Some("invisible") {
        return;
    }
    let (l, reset) = local_xf(n, warns);
    let xf = if reset { l } else { parent * l };
    // skel:skeleton and skel:animationSource are inherited down the namespace
    let skel = rel_target(n, "skel:skeleton").or(skel);
    let anim = rel_target(n, "skel:animationSource").or(anim);
    match n.ty.as_deref() {
        Some("Skeleton") => sk.push(SkelFound { node: n, xf, anim: anim.clone() }),
        Some("Mesh") => ms.push(MeshFound { node: n, xf, skel: skel.clone() }),
        _ => {}
    }
    for c in &n.children {
        find_skel(c, xf, skel.clone(), anim.clone(), sk, ms, warns);
    }
}

fn trs(m: Mat4) -> (Vec3, Quat, Vec3) {
    let (s, r, t) = m.to_scale_rotation_translation();
    (t, r.normalize(), s)
}

/// Loads a USD stage as a model with its skeletons (`kind: "glb"` with a `.usda`/`.usdz` path): every `Skeleton`
/// becomes joints (rest from `restTransforms`, else from `bindTransforms`), every mesh bound to one
/// (`skel:skeleton`, inherited) is skinned by `primvars:skel:jointIndices`/`jointWeights` (vertex or constant,
/// any `elementSize`, the four strongest kept, `skel:joints` remapping, `geomBindTransform`), and every
/// `SkelAnimation` reached through `skel:animationSource` becomes an animation (translations, rotations, scales;
/// time codes / `timeCodesPerSecond` = seconds). Other meshes come along unskinned.
pub fn load_glb(path: &str) -> Result<crate::geom::Glb> {
    use crate::anim::{Anim, Chan, NodeRest, Path as AP, Rig, RigPrim, Skin};
    use crate::geom::{MeshData, Vertex};
    let bytes = std::fs::read(path).with_context(|| path.to_string())?;
    let Stage { mut store, world, fix, tcps, .. } = open_stage(path, &bytes)?;
    let mut warns = std::mem::take(&mut store.warns);
    let mut mats = Mats { root: &world, ids: HashMap::new(), mats: Vec::new(), names: Vec::new(), images: Vec::new(), pkg: &store.pkg };
    let (mut sks, mut mss) = (Vec::new(), Vec::new());
    for c in &world.children {
        find_skel(c, Mat4::IDENTITY, None, None, &mut sks, &mut mss, &mut warns);
    }
    // node 0: unskinned meshes, already in stage space
    let mut nodes = vec![NodeRest { name: "<static>".into(), t: Vec3::ZERO, r: Quat::IDENTITY, s: Vec3::ONE, parent: None }];
    let mut skins: Vec<Skin> = Vec::new();
    let mut skel_of: HashMap<String, (usize, Vec<String>, usize)> = HashMap::new(); // path → (skin, joint tokens, first node)
    let mut anims: Vec<Anim> = Vec::new();
    for sk in &sks {
        let joints = tokens(sk.node.props.get("joints"));
        if joints.is_empty() {
            warns.push(format!("USD: skeleton {} has no joints", sk.node.path));
            continue;
        }
        let bind = mat4s(sk.node.props.get("bindTransforms"));
        let rest = mat4s(sk.node.props.get("restTransforms"));
        let (st, sr, ss) = trs(sk.xf);
        let sk_node = nodes.len();
        let sname = sk.node.path.rsplit('/').next().unwrap_or("Skeleton").to_string();
        nodes.push(NodeRest { name: sname, t: st, r: sr, s: ss, parent: None });
        let first = nodes.len();
        let parent_of = |j: &str| j.rfind('/').and_then(|i| joints.iter().position(|x| x == &j[..i]));
        for (i, j) in joints.iter().enumerate() {
            let par = parent_of(j);
            let local = match rest.get(i) {
                Some(m) => *m,
                None => match (bind.get(i), par.and_then(|p| bind.get(p))) {
                    (Some(b), Some(pb)) => pb.inverse() * *b,
                    (Some(b), None) => *b,
                    _ => Mat4::IDENTITY,
                },
            };
            let (t, r, s) = trs(local);
            let name = j.rsplit('/').next().unwrap_or(j).to_string();
            nodes.push(NodeRest { name, t, r, s, parent: Some(par.map(|p| first + p).unwrap_or(sk_node)) });
        }
        // joints' skeleton-space bind matrices; without bindTransforms, the rest pose is the bind pose
        let mut bind_sk = bind.clone();
        if bind_sk.len() != joints.len() {
            bind_sk = vec![Mat4::IDENTITY; joints.len()];
            for (i, j) in joints.iter().enumerate() {
                let l = Mat4::from_scale_rotation_translation(nodes[first + i].s, nodes[first + i].r, nodes[first + i].t);
                bind_sk[i] = match parent_of(j) { Some(p) => bind_sk[p] * l, None => l };
            }
        }
        skins.push(Skin { joints: (first..first + joints.len()).collect(), ibm: bind_sk.iter().map(|b| b.inverse()).collect() });
        skel_of.insert(sk.node.path.clone(), (skins.len() - 1, joints.clone(), first));
        // its animation
        if let Some(ap) = &sk.anim {
            let Some(an) = world.find(ap).filter(|a| a.ty.as_deref() == Some("SkelAnimation")) else {
                warns.push(format!("USD: animation source {ap} of {} not found", sk.node.path));
                continue;
            };
            let aj = tokens(an.props.get("joints"));
            let mut chans = Vec::new();
            let mut dur = 0.0f32;
            for (key, path, dim) in [("translations", AP::T, 3), ("rotations", AP::R, 4), ("scales", AP::S, 3)] {
                let smp = samples(an, key);
                if smp.is_empty() {
                    continue;
                }
                for (k, jn) in aj.iter().enumerate() {
                    let Some(ji) = joints.iter().position(|x| x == jn) else { continue };
                    let mut times = Vec::new();
                    let mut vals = Vec::new();
                    for (t, v) in &smp {
                        let f = v.flat();
                        let Some(c) = f.get(k * dim..k * dim + dim) else { continue };
                        times.push(*t as f32 / tcps);
                        vals.push(match path {
                            // USD quaternions are (real, i, j, k)
                            AP::R => glam::Vec4::new(c[1] as f32, c[2] as f32, c[3] as f32, c[0] as f32),
                            _ => glam::Vec4::new(c[0] as f32, c[1] as f32, c[2] as f32, 0.0),
                        });
                    }
                    if !times.is_empty() {
                        dur = dur.max(*times.last().unwrap());
                        chans.push(Chan { node: first + ji, path, times, vals, wvals: Vec::new(), step: false });
                    }
                }
            }
            let name = an.path.rsplit('/').next().unwrap_or("anim").to_string();
            if !anims.iter().any(|a| a.name == name) {
                anims.push(Anim { name, chans, dur });
            }
        }
    }
    // meshes
    let mut rprims: Vec<RigPrim> = Vec::new();
    let mut prim_mat: Vec<Option<usize>> = Vec::new();
    let mut prim_idx: Vec<Vec<u32>> = Vec::new();
    for mf in &mss {
        let n = mf.node;
        let skinned = mf.skel.as_ref().and_then(|p| skel_of.get(p)).filter(|_| n.props.contains_key("primvars:skel:jointIndices"));
        let bind = |n: &Node, mats: &mut Mats, warns: &mut Vec<String>| match rel_target(n, "material:binding") {
            Some(p) => mats.id(&p, warns),
            None => 0,
        };
        let mat = bind(n, &mut mats, &mut warns);
        let mut face_mat = HashMap::new();
        for c in n.children.iter().filter(|c| c.defined && c.ty.as_deref() == Some("GeomSubset")) {
            let m = bind(c, &mut mats, &mut warns);
            if m != 0 {
                for i in c.prop("indices").map(|v| v.flat()).unwrap_or_default() {
                    face_mat.insert(i as usize, m);
                }
            }
        }
        let xf = match skinned {
            Some(_) => mat4s(n.prop("primvars:skel:geomBindTransform")).first().copied().unwrap_or(Mat4::IDENTITY),
            None => mf.xf,
        };
        let mut m = Mesh::default();
        let has_n = read_mesh(n, xf, &mut m, mat, &face_mat, &mut warns)?;
        if has_n {
            m.corner_nrm.iter_mut().for_each(|x| *x = x.normalize_or_zero());
        } else {
            m.recompute_normals(None);
        }
        // per-point weights (top four, normalized)
        let np = m.pos.len();
        let wts: Vec<([u16; 4], [f32; 4])> = match skinned {
            Some((_, sjoints, _)) => {
                let ji = n.prop("primvars:skel:jointIndices").map(|v| v.flat()).unwrap_or_default();
                let jw = n.prop("primvars:skel:jointWeights").map(|v| v.flat()).unwrap_or_default();
                let constant = n.props.get("primvars:skel:jointIndices.interpolation").and_then(|v| v.text()) == Some("constant");
                let es = n.props.get("primvars:skel:jointIndices.elementSize").and_then(|v| v.flat().first().copied()).map(|x| x as usize)
                    .unwrap_or(if constant || np == 0 { ji.len().max(1) } else { (ji.len() / np).max(1) });
                let remap = tokens(n.props.get("skel:joints"));
                let to_skel = |j: usize| -> Option<u16> {
                    match remap.get(j) {
                        Some(name) => sjoints.iter().position(|x| x == name).map(|x| x as u16),
                        None if remap.is_empty() => Some(j as u16),
                        None => None,
                    }
                };
                (0..np)
                    .map(|p| {
                        let base = if constant { 0 } else { p * es };
                        let mut v: Vec<(u16, f32)> = (0..es)
                            .filter_map(|k| Some((to_skel(*ji.get(base + k)? as usize)?, *jw.get(base + k)? as f32)))
                            .filter(|x| x.1 > 0.0)
                            .collect();
                        v.sort_by(|a, b| b.1.total_cmp(&a.1));
                        v.truncate(4);
                        let sum: f32 = v.iter().map(|x| x.1).sum();
                        let (mut j, mut w) = ([0u16; 4], [0f32; 4]);
                        for (k, (a, b)) in v.iter().enumerate() {
                            j[k] = *a;
                            w[k] = if sum > 0.0 { b / sum } else { 0.0 };
                        }
                        if sum <= 0.0 {
                            w[0] = 1.0;
                        }
                        (j, w)
                    })
                    .collect()
            }
            None => Vec::new(),
        };
        // one primitive per material, one vertex per face corner
        let mut groups: Vec<(u32, MeshData, Vec<[u16; 4]>, Vec<[f32; 4]>)> = Vec::new();
        for f in &m.faces {
            let gi = match groups.iter().position(|g| g.0 == f.mat) {
                Some(i) => i,
                None => {
                    groups.push((f.mat, MeshData::default(), Vec::new(), Vec::new()));
                    groups.len() - 1
                }
            };
            let g = &mut groups[gi];
            let first = g.1.v.len() as u32;
            for k in 0..f.len as usize {
                let ci = f.start as usize + k;
                let pv = m.corner_vert[ci] as usize;
                let p = m.pos[pv];
                g.1.v.push(Vertex { pos: p.into(), nrm: m.corner_nrm[ci].into(), uv: m.corner_uv[ci].into(), gen: [0.0; 3], opos: p.into() });
                if let Some((j, w)) = wts.get(pv) {
                    g.2.push(*j);
                    g.3.push(*w);
                }
            }
            for k in 1..(f.len - 1) {
                g.1.i.extend([first, first + k, first + k + 1]);
            }
        }
        for (mid, md, j, w) in groups {
            let skin = skinned.map(|s| s.0);
            prim_idx.push(md.i);
            rprims.push(RigPrim { node: 0, skin, verts: md.v, joints: j, weights: w, morph_pos: Vec::new(), morph_nrm: Vec::new(), morph_default: Vec::new(), morph_names: Vec::new() });
            prim_mat.push((mid > 0).then(|| mid as usize - 1));
        }
    }
    if sks.is_empty() {
        warns.push(format!("USD: {path} has no Skeleton; loaded as a static model"));
    }
    for w in &warns {
        eprintln!("{}", serde_json::json!({"ev": "warn", "msg": w}));
    }
    let n = nodes.len();
    let depth = |mut i: usize| {
        let mut d = 0;
        while let Some(p) = nodes[i].parent {
            i = p;
            d += 1;
        }
        d
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| depth(i));
    let mut rig = Rig { nodes, order, skins, anims, prims: rprims, root: fix };
    // rest pose: the static meshes and every skinned one at bind
    let (g, w) = rig.pose_full(None, 0.0, false, &crate::anim::Over::default(), &[], &[], &[]);
    let mut prims: Vec<(MeshData, Option<usize>)> = (0..rig.prims.len())
        .map(|pi| {
            let v = rig.skin(pi, &g, &w, &crate::anim::Over::default());
            (MeshData { v, i: std::mem::take(&mut prim_idx[pi]) }, prim_mat[pi])
        })
        .collect();
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for (md, _) in &prims {
        for v in &md.v {
            lo = lo.min(Vec3::from(v.pos));
            hi = hi.max(Vec3::from(v.pos));
        }
    }
    let d = (hi - lo).max(Vec3::splat(1e-6));
    for (pi, (md, _)) in prims.iter_mut().enumerate() {
        for (v, rv) in md.v.iter_mut().zip(rig.prims[pi].verts.iter_mut()) {
            v.gen = ((Vec3::from(v.pos) - lo) / d).into();
            v.opos = v.pos;
            rv.gen = v.gen;
        }
    }
    let has_skel = !sks.is_empty();
    Ok(crate::geom::Glb { prims, mats: std::mem::take(&mut mats.mats), images: std::mem::take(&mut mats.images), rig: has_skel.then_some(rig) })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(dir: &str, files: &[(&str, &str)]) -> String {
        let d = std::env::temp_dir().join(format!("lampiao_usd_{dir}_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for (n, t) in files {
            std::fs::write(d.join(n), t).unwrap();
        }
        d.to_string_lossy().replace('\\', "/")
    }

    const QUAD: &str = r#"#usda 1.0
(
    defaultPrim = "Quad"
    upAxis = "Z"
)
def Xform "Quad" {
    def Mesh "Geo" {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (
            interpolation = "vertex"
        )
    }
}
"#;

    fn bounds(m: &Mesh) -> (Vec3, Vec3) {
        m.pos.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(a, b), p| (a.min(*p), b.max(*p)))
    }

    #[test]
    fn transforms_variants_references_and_sublayers_compose() {
        let d = tmp(
            "compose",
            &[
                ("quad.usda", QUAD),
                (
                    "base.usda",
                    r#"#usda 1.0
def Xform "World" {
    def "A" (
        prepend references = @./quad.usda@
    ) {
        double3 xformOp:translate = (10, 0, 0)
        float3 xformOp:scale = (2, 2, 2)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }
}
"#,
                ),
                (
                    "shot.usda",
                    r#"#usda 1.0
(
    subLayers = [@base.usda@]
    upAxis = "Z"
    metersPerUnit = 0.01
)
over "World" {
    over "A" {
        double3 xformOp:translate = (100, 0, 0)
    }
    def Xform "B" (
        variants = { string size = "big" }
        prepend variantSets = "size"
    ) {
        variantSet "size" = {
            "small" { float3 xformOp:scale = (1, 1, 1) uniform token[] xformOpOrder = ["xformOp:scale"] }
            "big" {
                float3 xformOp:scale = (5, 5, 5)
                uniform token[] xformOpOrder = ["xformOp:scale"]
                def "Inst" ( references = </World/A> ) { }
            }
        }
    }
    class "Hidden" { def Mesh "X" { point3f[] points = [(0,0,0)] } }
    def "Off" ( active = false ) { def Mesh "X" { } }
}
"#,
                ),
            ],
        );
        let p = format!("{d}/shot.usda");
        let (im, oriented) = import(&p, &std::fs::read(&p).unwrap()).unwrap();
        assert!(oriented);
        assert_eq!(im.mesh.faces.len(), 2, "A's quad + the instance under B: {:?}", im.warns);
        // A: the stronger shot layer moved it to x = 100 cm = 1 m, scale 2 → spans [1, 1.02] m
        let a: Vec<Vec3> = im.mesh.pos[..4].to_vec();
        let (lo, hi) = (a.iter().fold(Vec3::MAX, |x, p| x.min(*p)), a.iter().fold(Vec3::MIN, |x, p| x.max(*p)));
        assert!((lo - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5 && (hi - Vec3::new(1.02, 0.02, 0.0)).length() < 1e-5, "{lo} {hi}");
        // B picks variant "big" (scale 5), whose internal reference brings all of A (translate 100, scale 2, quad)
        let b: Vec<Vec3> = im.mesh.pos[4..].to_vec();
        let lo_b = b.iter().fold(Vec3::MAX, |x, p| x.min(*p));
        let hi_b = b.iter().fold(Vec3::MIN, |x, p| x.max(*p));
        assert!((lo_b - Vec3::new(5.0, 0.0, 0.0)).length() < 1e-4 && (hi_b - Vec3::new(5.1, 0.1, 0.0)).length() < 1e-4, "{lo_b} {hi_b}");
        // UVs came through the reference
        assert!(im.mesh.corner_uv.iter().any(|u| (u.x - 1.0).abs() < 1e-6));
    }

    #[test]
    fn reference_to_a_prim_brought_by_an_ancestor_arc() {
        let kit = "#usda 1.0\ndef Xform \"Kit\" {\n    def Mesh \"Geo\" {\n        double3 xformOp:translate = (3, 0, 0)\n        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n        int[] faceVertexCounts = [3]\n        int[] faceVertexIndices = [0, 1, 2]\n        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n    }\n}\n";
        let base = "#usda 1.0\ndef Xform \"World\" {\n    def \"A\" ( references = @kit.usda@</Kit> ) { }\n}\n";
        let d = tmp("ancestral", &[("kit.usda", kit), ("base.usda", base)]);
        // /World/A/Geo exists in base.usda only through A's reference
        let root = "#usda 1.0\n(\n    upAxis = \"Z\"\n)\ndef \"Copy\" ( references = @base.usda@</World/A/Geo> ) { }\n";
        let p = format!("{d}/root.usda");
        std::fs::write(&p, root).unwrap();
        let (im, _) = import(&p, root.as_bytes()).unwrap();
        assert_eq!(im.mesh.faces.len(), 1, "{:?}", im.warns);
        assert!(im.mesh.pos.iter().all(|p| p.x >= 3.0 - 1e-6), "Geo's own transform came along: {:?}", im.mesh.pos);
        assert!(im.warns.is_empty(), "{:?}", im.warns);
    }

    #[test]
    fn geom_subsets_bind_materials_per_face() {
        let src = r#"#usda 1.0
(
    upAxis = "Z"
)
def Mesh "M" (
    prepend apiSchemas = ["MaterialBindingAPI"]
) {
    int[] faceVertexCounts = [3, 3, 3]
    int[] faceVertexIndices = [0, 1, 2, 0, 2, 3, 0, 3, 1]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    rel material:binding = </Looks/Red>
    def GeomSubset "blue" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    ) {
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices = [1, 2]
        rel material:binding = </Looks/Blue>
    }
}
def Scope "Looks" {
    def Material "Red" {
        token outputs:surface.connect = </Looks/Red/S.outputs:surface>
        def Shader "S" { uniform token info:id = "UsdPreviewSurface" color3f inputs:diffuseColor = (1, 0, 0) }
    }
    def Material "Blue" {
        token outputs:surface.connect = </Looks/Blue/S.outputs:surface>
        def Shader "S" { uniform token info:id = "UsdPreviewSurface" color3f inputs:diffuseColor = (0, 0, 1) }
    }
}
"#;
        let (im, _) = import("m.usda", src.as_bytes()).unwrap();
        let mats: Vec<u32> = im.mesh.faces.iter().map(|f| f.mat).collect();
        let name = |id: u32| im.mat_names[id as usize - 1].clone();
        assert_eq!(mats.len(), 3);
        assert_eq!((name(mats[0]), name(mats[1]), name(mats[2])), ("Red".into(), "Blue".into(), "Blue".into()));
        assert!(im.warns.is_empty(), "{:?}", im.warns);
    }

    pub(super) const SKEL: &str = r#"#usda 1.0
(
    upAxis = "Z"
    timeCodesPerSecond = 24
)
def SkelRoot "Char" (
    prepend apiSchemas = ["SkelBindingAPI"]
) {
    rel skel:skeleton = </Char/Skel>
    rel skel:animationSource = </Char/Wave>
    def Skeleton "Skel" {
        uniform token[] joints = ["Root", "Root/Arm"]
        uniform matrix4d[] bindTransforms = [( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1) ), ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 1, 1) )]
        uniform matrix4d[] restTransforms = [( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1) ), ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 1, 1) )]
    }
    def SkelAnimation "Wave" {
        uniform token[] joints = ["Root/Arm"]
        float3[] translations = [(0, 0, 1)]
        quatf[] rotations.timeSamples = {
            0: [(1, 0, 0, 0)],
            24: [(0.70710677, 0, 0.70710677, 0)],
        }
        half3[] scales = [(1, 1, 1)]
    }
    def Mesh "Arm" {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 1), (1, 0, 1), (0, 0.2, 1)]
        int[] primvars:skel:jointIndices = [1, 1, 1] (
            elementSize = 1
            interpolation = "vertex"
        )
        float[] primvars:skel:jointWeights = [1, 1, 1] (
            elementSize = 1
            interpolation = "vertex"
        )
    }
    def Mesh "Prop" {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(5, 0, 0), (6, 0, 0), (5, 1, 0)]
    }
}
"#;

    #[test]
    fn usd_skeleton_skins_and_animates_through_the_model_path() {
        let d = tmp("skel_rig", &[("char.usda", SKEL)]);
        let g = crate::geom::load_glb(&format!("{d}/char.usda")).unwrap();
        let rig = g.rig.as_ref().expect("a rig");
        assert_eq!(rig.anims.len(), 1);
        assert_eq!(rig.anims[0].name, "Wave");
        assert!((rig.anims[0].dur - 1.0).abs() < 1e-6, "24 time codes at 24/s = 1 s");
        assert_eq!(g.prims.len(), 2);
        assert!(rig.nodes.iter().any(|n| n.name == "Arm"));
        // rest: the arm tip at (1, 0, 1)
        let has = |v: &[crate::geom::Vertex], p: Vec3| v.iter().any(|x| (Vec3::from(x.pos) - p).length() < 1e-4);
        assert!(has(&g.prims[0].0.v, Vec3::new(1.0, 0.0, 1.0)));
        // t = 1 s: the arm turned 90° about +Y, the tip went down to the origin
        let ov = crate::anim::Over::default();
        let (gm, w) = rig.pose_full(Some(0), 1.0, false, &ov, &[], &[], &[]);
        let v = rig.skin(0, &gm, &w, &ov);
        assert!(has(&v, Vec3::new(0.0, 0.0, 0.0)), "{:?}", v.iter().map(|x| x.pos).collect::<Vec<_>>());
        // the unskinned prop stays put
        let v2 = rig.skin(1, &gm, &w, &ov);
        assert!(has(&v2, Vec3::new(6.0, 0.0, 0.0)));
    }

    #[test]
    fn y_up_stage_and_preview_surface_material() {
        let src = r#"#usda 1.0
(
    upAxis = "Y"
)
def Xform "Root" {
    def Mesh "Tri" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    ) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        rel material:binding = </Root/Looks/Red>
    }
    def Scope "Looks" {
        def Material "Red" {
            token outputs:surface.connect = </Root/Looks/Red/PBR.outputs:surface>
            def Shader "PBR" {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.9, 0.1, 0.1)
                float inputs:roughness = 0.25
                float inputs:metallic = 1
                float inputs:opacity = 0.5
                token outputs:surface
            }
        }
    }
}
"#;
        let (im, oriented) = import("mem.usda", src.as_bytes()).unwrap();
        assert!(oriented);
        let (_, hi) = bounds(&im.mesh);
        // file +Y became world +Z
        assert!((hi.z - 1.0).abs() < 1e-6 && hi.y.abs() < 1e-6, "{hi}");
        assert_eq!(im.mats.len(), 1);
        assert_eq!(im.mat_names, vec!["Red".to_string()]);
        let m = &im.mats[0];
        assert_eq!(m.base, [0.9, 0.1, 0.1, 0.5]);
        assert!(m.alpha_blend && (m.rough - 0.25).abs() < 1e-6 && m.metal == 1.0);
        assert_eq!(im.mesh.faces[0].mat, 1);
    }

    #[test]
    fn indexed_face_varying_uvs_and_time_samples() {
        let src = r#"#usda 1.0
def Mesh "M" {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    texCoord2f[] primvars:st = [(0, 0), (0.5, 1)] ( interpolation = "faceVarying" )
    int[] primvars:st:indices = [0, 1, 1]
    double3 xformOp:translate.timeSamples = { 1: (0, 0, 3), 2: (0, 0, 4) }
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
"#;
        let (im, oriented) = import("mem.usda", src.as_bytes()).unwrap();
        assert!(!oriented, "no upAxis declared: the caller's `up` applies");
        assert!(im.mesh.pos.iter().all(|p| (p.z - 3.0).abs() < 1e-6), "first time sample");
        assert_eq!(im.mesh.corner_uv[1], Vec2::new(0.5, 0.0));
    }

    #[test]
    fn usdz_package_and_binary_crate_refusal() {
        let a = QUAD.as_bytes();
        let zip = crate::export::zip_for_tests(&[("scene.usda", a)]);
        let (im, _) = import("pkg.usdz", &zip).unwrap();
        assert_eq!(im.mesh.faces.len(), 1);
        let err = import("x.usdc", b"PXR-USDC\0\0\0\0").err().unwrap();
        assert!(format!("{err:#}").contains("crate"), "{err:#}");
    }

    #[test]
    fn texture_paths_resolve_against_the_layer_that_authored_them() {
        let part = r#"#usda 1.0
(
    defaultPrim = "Part"
)
def Mesh "Part" (
    prepend apiSchemas = ["MaterialBindingAPI"]
) {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    rel material:binding = </Part/Mat>
    def Material "Mat" {
        def Shader "PBR" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Part/Mat/Tex.outputs:rgb>
        }
        def Shader "Tex" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @tex.png@
        }
    }
}
"#;
        let d = tmp("texrel", &[]);
        std::fs::create_dir_all(format!("{d}/sub")).unwrap();
        std::fs::write(format!("{d}/sub/part.usda"), part).unwrap();
        image::RgbaImage::from_pixel(2, 2, image::Rgba([10, 20, 30, 255])).save(format!("{d}/sub/tex.png")).unwrap();
        let root = "#usda 1.0\ndef \"A\" ( prepend references = @sub/part.usda@ ) { }\n";
        let p = format!("{d}/root.usda");
        std::fs::write(&p, root).unwrap();
        let (im, _) = import(&p, root.as_bytes()).unwrap();
        assert_eq!(im.mesh.faces.len(), 1, "{:?}", im.warns);
        assert_eq!(im.images.len(), 1, "texture next to the referenced layer: {:?}", im.warns);
        assert!(!im.warns.iter().any(|w| w.contains("texture")), "{:?}", im.warns);
    }

    #[test]
    fn skel_warning_and_missing_reference_warning() {
        let src = r#"#usda 1.0
def SkelRoot "Char" {
    def Skeleton "Skel" { }
    def Mesh "Body" ( prepend references = @missing_target.usda@</Nope> ) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    }
}
"#;
        let d = tmp("skel", &[("missing_target.usda", "#usda 1.0\n")]);
        let p = format!("{d}/c.usda");
        std::fs::write(&p, src).unwrap();
        let (im, _) = import(&p, src.as_bytes()).unwrap();
        assert!(im.warns.iter().any(|w| w.contains("UsdSkel")), "{:?}", im.warns);
        assert!(im.warns.iter().any(|w| w.contains("/Nope")), "{:?}", im.warns);
    }
}
