//! ISO 10303-21 ("STEP physical file", the `.ifc` text encoding) reader and writer helpers.
//!
//! The reader turns the DATA section into `id → Entity { ty, args }` with typed parameters (references,
//! strings with the `\X\`, `\X2\..\X0\` and `\S\` escapes decoded, enums, numbers, lists, `$`, `*` and typed
//! values such as `IFCLABEL('x')`). The writer side formats parameters back with the same escapes.

use anyhow::{bail, Context, Result};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub enum P {
    Ref(u32),
    Str(String),
    Enum(String),
    Int(i64),
    Real(f64),
    List(Vec<P>),
    Null,
    Derived,
    Typed(String, Box<P>),
}

impl P {
    pub fn as_ref(&self) -> Option<u32> {
        match self {
            P::Ref(r) => Some(*r),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            P::Str(s) => Some(s),
            P::Typed(_, p) => p.as_str(),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            P::Real(x) => Some(*x),
            P::Int(i) => Some(*i as f64),
            P::Typed(_, p) => p.as_f64(),
            _ => None,
        }
    }
    pub fn as_list(&self) -> &[P] {
        match self {
            P::List(l) => l,
            _ => &[],
        }
    }
    pub fn as_enum(&self) -> Option<&str> {
        match self {
            P::Enum(e) => Some(e),
            _ => None,
        }
    }
    /// Refs of a list parameter.
    pub fn refs(&self) -> Vec<u32> {
        self.as_list().iter().filter_map(|p| p.as_ref()).collect()
    }
    /// The value as JSON (for property sets).
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::json;
        match self {
            P::Str(s) => json!(s),
            P::Enum(e) => match e.as_str() {
                "T" => json!(true),
                "F" => json!(false),
                "U" => serde_json::Value::Null,
                _ => json!(e),
            },
            P::Int(i) => json!(i),
            P::Real(x) => json!(x),
            P::List(l) => serde_json::Value::Array(l.iter().map(|p| p.to_json()).collect()),
            P::Typed(_, p) => p.to_json(),
            P::Ref(r) => json!(format!("#{r}")),
            P::Null | P::Derived => serde_json::Value::Null,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Entity {
    /// upper-case type name (`IFCWALL`)
    pub ty: String,
    pub args: Vec<P>,
}

impl Entity {
    pub fn arg(&self, i: usize) -> &P {
        self.args.get(i).unwrap_or(&P::Null)
    }
}

pub struct File {
    pub schema: String,
    pub ents: HashMap<u32, Entity>,
}

impl File {
    pub fn get(&self, id: u32) -> Option<&Entity> {
        self.ents.get(&id)
    }
    /// Entity behind a reference parameter.
    pub fn deref(&self, p: &P) -> Option<&Entity> {
        p.as_ref().and_then(|r| self.ents.get(&r))
    }
    /// Ids of every entity of one type, in id order.
    pub fn of_type(&self, ty: &str) -> Vec<u32> {
        let mut v: Vec<u32> = self.ents.iter().filter(|(_, e)| e.ty == ty).map(|(k, _)| *k).collect();
        v.sort_unstable();
        v
    }
}

/// Decodes the ISO 10303-21 string escapes (`''`, `\\`, `\X\HH`, `\X2\HHHH..\X0\`, `\X4\..\X0\`, `\S\c`).
pub fn decode_str(s: &str) -> String {
    let b: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    let at = |i: usize, pat: &str| -> bool { pat.chars().enumerate().all(|(k, c)| b.get(i + k) == Some(&c)) };
    while i < b.len() {
        if at(i, "''") {
            out.push('\'');
            i += 2;
        } else if at(i, "\\\\") {
            out.push('\\');
            i += 2;
        } else if at(i, "\\X2\\") || at(i, "\\X4\\") {
            let w = if at(i, "\\X2\\") { 4 } else { 8 };
            i += 4;
            while i < b.len() && !at(i, "\\X0\\") {
                let hex: String = b[i..(i + w).min(b.len())].iter().collect();
                if let Some(c) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                    out.push(c);
                }
                i += w;
            }
            i += 4;
        } else if at(i, "\\X\\") && i + 5 <= b.len() {
            let hex: String = b[i + 3..i + 5].iter().collect();
            if let Ok(v) = u8::from_str_radix(&hex, 16) {
                out.push(v as char); // ISO 8859-1
            }
            i += 5;
        } else if at(i, "\\S\\") && i + 3 < b.len() {
            out.push(char::from_u32(b[i + 3] as u32 + 128).unwrap_or('?'));
            i += 4;
        } else if at(i, "\\P") && i + 3 < b.len() && b[i + 3] == '\\' {
            i += 4; // code page switch: ignored
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    out
}

/// Encodes a string for a STEP file (ASCII; anything else as `\X2\`).
pub fn encode_str(s: &str) -> String {
    let mut out = String::from("'");
    let mut wide = String::new();
    let flush = |out: &mut String, wide: &mut String| {
        if !wide.is_empty() {
            out.push_str("\\X2\\");
            out.push_str(wide);
            out.push_str("\\X0\\");
            wide.clear();
        }
    };
    for c in s.chars() {
        if c.is_ascii() && !c.is_ascii_control() {
            flush(&mut out, &mut wide);
            match c {
                '\'' => out.push_str("''"),
                '\\' => out.push_str("\\\\"),
                c => out.push(c),
            }
        } else {
            let mut buf = [0u16; 2];
            for u in c.encode_utf16(&mut buf) {
                wide.push_str(&format!("{u:04X}"));
            }
        }
    }
    flush(&mut out, &mut wide);
    out.push('\'');
    out
}

struct Lex<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Lex<'a> {
    fn ws(&mut self) {
        loop {
            while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
                self.i += 1;
            }
            if self.s[self.i..].starts_with(b"/*") {
                match self.s[self.i + 2..].windows(2).position(|w| w == b"*/") {
                    Some(k) => self.i += k + 4,
                    None => self.i = self.s.len(),
                }
            } else {
                break;
            }
        }
    }
    fn param(&mut self) -> Result<P> {
        self.ws();
        let c = *self.s.get(self.i).context("unexpected end of STEP data")?;
        match c {
            b'#' => {
                self.i += 1;
                let st = self.i;
                while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                    self.i += 1;
                }
                Ok(P::Ref(std::str::from_utf8(&self.s[st..self.i])?.parse()?))
            }
            b'\'' => {
                self.i += 1;
                let st = self.i;
                loop {
                    let ch = *self.s.get(self.i).context("unterminated string")?;
                    if ch == b'\'' {
                        if self.s.get(self.i + 1) == Some(&b'\'') {
                            self.i += 2;
                            continue;
                        }
                        break;
                    }
                    self.i += 1;
                }
                let raw = String::from_utf8_lossy(&self.s[st..self.i]).into_owned();
                self.i += 1;
                Ok(P::Str(decode_str(&raw)))
            }
            b'.' => {
                self.i += 1;
                let st = self.i;
                while self.i < self.s.len() && self.s[self.i] != b'.' {
                    self.i += 1;
                }
                let e = String::from_utf8_lossy(&self.s[st..self.i]).into_owned();
                self.i += 1;
                Ok(P::Enum(e))
            }
            b'$' => {
                self.i += 1;
                Ok(P::Null)
            }
            b'*' => {
                self.i += 1;
                Ok(P::Derived)
            }
            b'(' => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b')') {
                    self.i += 1;
                    return Ok(P::List(v));
                }
                loop {
                    v.push(self.param()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b')') => {
                            self.i += 1;
                            break;
                        }
                        _ => bail!("expected , or ) at byte {}", self.i),
                    }
                }
                Ok(P::List(v))
            }
            b'"' => {
                // binary
                self.i += 1;
                let st = self.i;
                while self.i < self.s.len() && self.s[self.i] != b'"' {
                    self.i += 1;
                }
                let v = String::from_utf8_lossy(&self.s[st..self.i]).into_owned();
                self.i += 1;
                Ok(P::Str(v))
            }
            c if c == b'-' || c == b'+' || c.is_ascii_digit() => {
                let st = self.i;
                self.i += 1;
                while self.i < self.s.len() && (self.s[self.i].is_ascii_digit() || b".eE+-".contains(&self.s[self.i])) {
                    self.i += 1;
                }
                let t = std::str::from_utf8(&self.s[st..self.i])?;
                if t.contains(['.', 'e', 'E']) {
                    Ok(P::Real(t.parse().with_context(|| format!("number {t}"))?))
                } else {
                    Ok(P::Int(t.parse().with_context(|| format!("number {t}"))?))
                }
            }
            c if c.is_ascii_alphabetic() => {
                let st = self.i;
                while self.i < self.s.len() && (self.s[self.i].is_ascii_alphanumeric() || self.s[self.i] == b'_') {
                    self.i += 1;
                }
                let name = String::from_utf8_lossy(&self.s[st..self.i]).to_ascii_uppercase();
                self.ws();
                anyhow::ensure!(self.s.get(self.i) == Some(&b'('), "typed value {name} without (");
                self.i += 1;
                let inner = self.param()?;
                self.ws();
                anyhow::ensure!(self.s.get(self.i) == Some(&b')'), "typed value {name}: expected )");
                self.i += 1;
                Ok(P::Typed(name, Box::new(inner)))
            }
            c => bail!("unexpected '{}' at byte {}", c as char, self.i),
        }
    }
}

/// Parses a STEP physical file.
pub fn parse(text: &str) -> Result<File> {
    let schema = text
        .find("FILE_SCHEMA")
        .and_then(|k| text[k..].find('\'').map(|q| k + q + 1))
        .and_then(|st| text[st..].find('\'').map(|e| text[st..st + e].to_string()))
        .unwrap_or_default();
    let data = text.find("DATA;").context("not a STEP file: no DATA; section")?;
    let s = text.as_bytes();
    let mut lx = Lex { s, i: data + 5 };
    let mut ents = HashMap::new();
    loop {
        lx.ws();
        if lx.i >= s.len() || s[lx.i..].starts_with(b"ENDSEC") {
            break;
        }
        anyhow::ensure!(s[lx.i] == b'#', "expected #id at byte {}", lx.i);
        lx.i += 1;
        let st = lx.i;
        while lx.i < s.len() && s[lx.i].is_ascii_digit() {
            lx.i += 1;
        }
        let id: u32 = std::str::from_utf8(&s[st..lx.i])?.parse()?;
        lx.ws();
        anyhow::ensure!(s.get(lx.i) == Some(&b'='), "#{id}: expected =");
        lx.i += 1;
        lx.ws();
        if s.get(lx.i) == Some(&b'(') {
            // complex entity instance: skip it (rare in IFC; units may use it)
            let mut depth = 0i32;
            while lx.i < s.len() {
                match s[lx.i] {
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    b'\'' => {
                        lx.i += 1;
                        while lx.i < s.len() && !(s[lx.i] == b'\'' && s.get(lx.i + 1) != Some(&b'\'')) {
                            lx.i += if s[lx.i] == b'\'' { 2 } else { 1 };
                        }
                    }
                    _ => {}
                }
                lx.i += 1;
                if depth == 0 {
                    break;
                }
            }
        } else {
            let st = lx.i;
            while lx.i < s.len() && (s[lx.i].is_ascii_alphanumeric() || s[lx.i] == b'_') {
                lx.i += 1;
            }
            let ty = String::from_utf8_lossy(&s[st..lx.i]).to_ascii_uppercase();
            let args = match lx.param().with_context(|| format!("#{id}={ty}"))? {
                P::List(v) => v,
                other => vec![other],
            };
            ents.insert(id, Entity { ty, args });
        }
        lx.ws();
        anyhow::ensure!(s.get(lx.i) == Some(&b';'), "#{id}: expected ;");
        lx.i += 1;
    }
    Ok(File { schema, ents })
}

/// A REAL always carries a decimal point (`1.` not `1`).
pub fn fmt_real(x: f64) -> String {
    if !x.is_finite() {
        return "0.".into();
    }
    let s = format!("{}", (x * 1e9).round() / 1e9);
    if s.contains(['.', 'e', 'E']) { s } else { format!("{s}.") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_entities_strings_and_typed_values() {
        let t = "ISO-10303-21;\nHEADER;FILE_SCHEMA(('IFC4'));ENDSEC;\nDATA;\n\
                 #1= IFCWALL('2O2Fr$t4X7Zf8NOew3FLOH',$,'Mur d''angle \\X2\\00E9\\X0\\',$,$,#2,#3,$,.STANDARD.);\n\
                 #2=IFCCARTESIANPOINT((0.,-1.5,2.E-1));\n\
                 #3=IFCPROPERTYSINGLEVALUE('IsExternal',$,IFCBOOLEAN(.T.),$);\n/* comment */\nENDSEC;\nEND-ISO-10303-21;";
        let f = parse(t).unwrap();
        assert_eq!(f.schema, "IFC4");
        let w = f.get(1).unwrap();
        assert_eq!(w.ty, "IFCWALL");
        assert_eq!(w.arg(2).as_str(), Some("Mur d'angle é")); // pt-ok: escape test data
        assert_eq!(w.arg(5).as_ref(), Some(2));
        assert_eq!(w.arg(8).as_enum(), Some("STANDARD"));
        let p = f.get(2).unwrap();
        assert_eq!(p.arg(0).as_list().iter().map(|x| x.as_f64().unwrap()).collect::<Vec<_>>(), vec![0.0, -1.5, 0.2]);
        assert_eq!(f.get(3).unwrap().arg(2).to_json(), serde_json::json!(true));
    }

    #[test]
    fn string_escapes_round_trip() {
        for s in ["plain", "it's", "back\\slash", "Ação №5"] { // pt-ok: escape test data
            let e = encode_str(s);
            assert_eq!(decode_str(&e[1..e.len() - 1]), s, "{e}");
        }
        assert_eq!(fmt_real(1.0), "1.");
        assert_eq!(fmt_real(-0.25), "-0.25");
    }
}
