//! Rule checks (`lampiao check --rules rules.json|rules.ids`), in the spirit of buildingSMART IDS / ifctester.
//!
//! Each rule selects objects (`applies`) and states what they must satisfy (`require`). Facts per object:
//! `name`, `kind`, `mat`, `props.*` (dotted, e.g. `props.psets.Pset_WallCommon.IsExternal`; a bare key such as
//! `ifc_class` falls back to `props.ifc_class`), the world bounds `min.x..max.z`, `size.x|y|z`, `center.*`,
//! `height` (= size.z), `area`, `volume`, `closed`, `tris`, and `headroom`: the free vertical distance from the
//! object's top to the next object above that overlaps its footprint (the clear ceiling height over a slab).
//!
//! ```json
//! {"rules": [
//!   {"id": "doors-oak", "applies": {"ifc_class": "IfcDoor"}, "require": {"mat": "oak*"}},
//!   {"id": "above-ground", "applies": "*", "require": {"min.z": {">=": -0.001}}, "severity": "warning"},
//!   {"id": "ceiling", "applies": {"ifc_class": "IfcSlab"}, "require": {"headroom": {">=": 2.5}}},
//!   {"id": "guid", "applies": {"ifc_class": "Ifc*"}, "require": {"guid": {"exists": true}}}
//! ]}
//! ```
//! A condition is a glob string (`*` wildcard, case-insensitive), a number or bool (equality), or an object of
//! operators: `exists`, `==`, `!=`, `>=`, `<=`, `>`, `<`, `in` (list), `match` (glob). An IDS 1.0 XML file is
//! read as the same rules: entity → `ifc_class`, attribute → `props.<Name>`, property → `props.psets.<Set>.<Name>`,
//! material → `mat`, with `simpleValue` and `xs:enumeration` restrictions.

use crate::inspect::{eval_scene, obj_world_aabb, Aabb};
use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};

fn glob(pat: &str, v: &str) -> bool {
    let (p, v) = (pat.to_ascii_lowercase(), v.to_ascii_lowercase());
    let parts: Vec<&str> = p.split('*').collect();
    if parts.len() == 1 {
        return p == v;
    }
    let mut rest = v.as_str();
    for (i, part) in parts.iter().enumerate() {
        if i == 0 {
            if !rest.starts_with(part) {
                return false;
            }
            rest = &rest[part.len()..];
        } else if i == parts.len() - 1 {
            return rest.ends_with(part);
        } else if let Some(k) = rest.find(part) {
            rest = &rest[k + part.len()..];
        } else {
            return false;
        }
    }
    true
}

fn flatten(prefix: &str, v: &Value, out: &mut Map<String, Value>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                flatten(&format!("{prefix}.{k}"), x, out);
            }
        }
        _ => {
            out.insert(prefix.to_string(), v.clone());
        }
    }
}

fn lookup<'a>(facts: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    facts.get(key).or_else(|| facts.get(&format!("props.{key}"))).filter(|v| !v.is_null())
}

fn as_text(v: &Value) -> String {
    v.as_str().map(String::from).unwrap_or_else(|| v.to_string())
}

/// Evaluates one condition; `Err(reason)` on failure.
fn cond(facts: &Map<String, Value>, key: &str, c: &Value) -> std::result::Result<(), String> {
    let got = lookup(facts, key);
    let show = || got.map(as_text).unwrap_or_else(|| "(missing)".into());
    let cmp = |op: &str, want: &Value| -> std::result::Result<(), String> {
        let fail = || Err(format!("{key} = {} (requires {op} {})", show(), as_text(want)));
        match op {
            "exists" => {
                let want = want.as_bool().unwrap_or(true);
                if got.is_some() == want { Ok(()) } else { Err(format!("{key} {}", if want { "is missing" } else { "must not exist" })) }
            }
            "==" | "!=" => {
                let eq = match (got, want) {
                    (Some(g), Value::String(w)) => glob(w, &as_text(g)),
                    (Some(g), w) if g.is_number() && w.is_number() => (g.as_f64().unwrap() - w.as_f64().unwrap()).abs() < 1e-6,
                    (Some(g), w) => g == w || as_text(g).eq_ignore_ascii_case(&as_text(w)),
                    (None, _) => false,
                };
                if eq == (op == "==") { Ok(()) } else { fail() }
            }
            ">=" | "<=" | ">" | "<" => {
                let (Some(g), Some(w)) = (got.and_then(|g| g.as_f64().or_else(|| as_text(g).parse().ok())), want.as_f64()) else {
                    return fail();
                };
                let ok = match op {
                    ">=" => g >= w - 1e-9,
                    "<=" => g <= w + 1e-9,
                    ">" => g > w,
                    _ => g < w,
                };
                if ok { Ok(()) } else { fail() }
            }
            "in" => {
                let ok = got.map(|g| want.as_array().into_iter().flatten().any(|w| glob(&as_text(w), &as_text(g)))).unwrap_or(false);
                if ok { Ok(()) } else { fail() }
            }
            "match" => {
                if got.map(|g| glob(&as_text(want), &as_text(g))).unwrap_or(false) { Ok(()) } else { fail() }
            }
            o => Err(format!("unknown operator \"{o}\"")),
        }
    };
    match c {
        Value::Object(ops) => {
            for (op, w) in ops {
                cmp(op, w)?;
            }
            Ok(())
        }
        w => cmp("==", w),
    }
}

fn applies(facts: &Map<String, Value>, sel: &Value) -> bool {
    match sel {
        Value::Null => true,
        Value::String(s) => s == "*" || glob(s, facts.get("name").and_then(|v| v.as_str()).unwrap_or("")),
        Value::Object(m) => m.iter().all(|(k, c)| cond(facts, k, c).is_ok()),
        Value::Array(a) => a.iter().any(|s| applies(facts, s)),
        _ => false,
    }
}

/// Facts of every object of an evaluated scene.
pub fn facts(ctx: &crate::inspect::EvalCtx) -> Vec<Map<String, Value>> {
    let s = ctx.scene.unit_scale() as f64;
    let boxes: Vec<(String, Aabb)> = ctx.exp.objs.iter().map(|o| (o.name.clone(), obj_world_aabb(o))).collect();
    let qrows = crate::qto::rows(ctx, &std::collections::HashMap::new());
    let r = |x: f32| ((x as f64) * s * 1e4).round() / 1e4;
    let mut out = Vec::new();
    for so in &ctx.scene.objects {
        let mut f = Map::new();
        f.insert("name".into(), json!(so.name));
        let (kind, mat) = match &so.kind {
            crate::scene::Kind::Mesh { mat, .. } => ("mesh", mat.clone()),
            crate::scene::Kind::Glb { .. } => ("glb", None),
            crate::scene::Kind::Light { .. } => ("light", None),
            crate::scene::Kind::Empty => ("empty", None),
            crate::scene::Kind::Text { mat, .. } => ("text", mat.clone()),
            _ => ("other", None),
        };
        f.insert("kind".into(), json!(kind));
        if let Some(m) = mat {
            f.insert("mat".into(), json!(m));
        }
        if let Some(p) = &so.props {
            flatten("props", p, &mut f);
            if let Some(m) = p.get("material").filter(|_| !f.contains_key("mat")) {
                f.insert("mat".into(), m.clone());
            }
        }
        if let Some((_, b)) = boxes.iter().find(|(n, b)| *n == so.name && b.is_valid()) {
            for (axis, i) in [("x", 0), ("y", 1), ("z", 2)] {
                f.insert(format!("min.{axis}"), json!(r(b.min[i])));
                f.insert(format!("max.{axis}"), json!(r(b.max[i])));
                f.insert(format!("size.{axis}"), json!(r(b.size()[i])));
                f.insert(format!("center.{axis}"), json!(r(b.center()[i])));
            }
            f.insert("height".into(), json!(r(b.size().z)));
            // headroom: free height above the top, up to the lowest box above that overlaps the footprint
            let above = boxes
                .iter()
                .filter(|(n, o)| *n != so.name && o.is_valid())
                .filter(|(_, o)| o.min.x < b.max.x - 1e-4 && b.min.x < o.max.x - 1e-4 && o.min.y < b.max.y - 1e-4 && b.min.y < o.max.y - 1e-4)
                .filter(|(_, o)| o.min.z >= b.max.z - 1e-4)
                .map(|(_, o)| o.min.z - b.max.z)
                .fold(f32::INFINITY, f32::min);
            if above.is_finite() {
                f.insert("headroom".into(), json!(r(above)));
            }
        }
        let mine: Vec<&crate::qto::Row> = qrows.iter().filter(|q| q.object == so.name).collect();
        if !mine.is_empty() {
            let area: f64 = mine.iter().map(|q| q.q.area).sum();
            let vol: f64 = mine.iter().map(|q| q.q.volume).sum();
            f.insert("area".into(), json!((area * 1e4).round() / 1e4));
            f.insert("volume".into(), json!((vol * 1e6).round() / 1e6));
            f.insert("closed".into(), json!(mine.iter().all(|q| q.q.closed)));
            f.insert("tris".into(), json!(mine.iter().map(|q| q.q.tris).sum::<usize>()));
            if !f.contains_key("mat") {
                f.insert("mat".into(), json!(mine[0].material));
            }
        }
        out.push(f);
    }
    out
}

/// Evaluates the rules over the object facts.
pub fn evaluate(rules: &Value, facts: &[Map<String, Value>]) -> Result<Value> {
    let list = rules.get("rules").and_then(|r| r.as_array()).or_else(|| rules.as_array()).context("rules: expected {\"rules\": [..]}")?;
    let mut out = Vec::new();
    let (mut errors, mut warnings) = (0usize, 0usize);
    let mut covered = std::collections::HashSet::new();
    for (i, rule) in list.iter().enumerate() {
        let id = rule.get("id").and_then(|v| v.as_str()).map(String::from).unwrap_or_else(|| format!("rule{}", i + 1));
        let sev = rule.get("severity").and_then(|v| v.as_str()).unwrap_or("error");
        let req = rule.get("require").cloned().unwrap_or(Value::Null);
        let Some(reqm) = req.as_object() else { bail!("rule {id}: \"require\" must be an object") };
        let min_count = rule.get("min_count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let mut applicable = 0;
        let mut failed = Vec::new();
        for (oi, f) in facts.iter().enumerate() {
            if !applies(f, rule.get("applies").unwrap_or(&Value::Null)) {
                continue;
            }
            applicable += 1;
            covered.insert(oi);
            let reasons: Vec<String> = reqm.iter().filter_map(|(k, c)| cond(f, k, c).err()).collect();
            if !reasons.is_empty() {
                failed.push(json!({"object": f["name"], "guid": lookup(f, "guid"), "reasons": reasons}));
            }
        }
        let mut problems = failed.len();
        let mut note = Value::Null;
        if applicable < min_count {
            problems += 1;
            note = json!(format!("only {applicable} object(s) apply, min_count is {min_count}"));
        }
        if problems > 0 {
            if sev == "warning" { warnings += problems } else { errors += problems }
        }
        out.push(json!({
            "id": id, "severity": sev, "description": rule.get("description"),
            "applicable": applicable, "passed": applicable - failed.len(), "failed": failed,
            "ok": problems == 0, "note": note,
        }));
    }
    Ok(json!({
        "ev": "check_rules",
        "ok": errors == 0,
        "errors": errors,
        "warnings": warnings,
        "objects": facts.len(),
        "coverage": if facts.is_empty() { 0.0 } else { ((covered.len() as f64 / facts.len() as f64) * 1000.0).round() / 1000.0 },
        "rules": out,
    }))
}

// ------------------------------------------------------------------ IDS (XML) subset

#[derive(Debug, Default, Clone)]
struct El {
    name: String,
    attrs: Vec<(String, String)>,
    kids: Vec<El>,
    text: String,
}

impl El {
    fn local(&self) -> &str {
        self.name.rsplit(':').next().unwrap_or(&self.name)
    }
    fn child(&self, n: &str) -> Option<&El> {
        self.kids.iter().find(|k| k.local() == n)
    }
    fn children<'a>(&'a self, n: &'a str) -> impl Iterator<Item = &'a El> {
        self.kids.iter().filter(move |k| k.local() == n)
    }
    fn attr(&self, n: &str) -> Option<&str> {
        self.attrs.iter().find(|(k, _)| k == n).map(|(_, v)| v.as_str())
    }
}

fn unescape(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&")
}

/// Small XML reader (elements, attributes, text; skips declarations and comments).
fn parse_xml(src: &str) -> Result<El> {
    let b = src.as_bytes();
    let mut stack: Vec<El> = vec![El { name: "#root".into(), ..Default::default() }];
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'<' {
            if src[i..].starts_with("<!--") {
                i = src[i..].find("-->").map(|k| i + k + 3).context("unterminated comment")?;
                continue;
            }
            if src[i..].starts_with("<?") || src[i..].starts_with("<!") {
                i = src[i..].find('>').map(|k| i + k + 1).context("unterminated declaration")?;
                continue;
            }
            let end = src[i..].find('>').map(|k| i + k).context("unterminated tag")?;
            let tag = &src[i + 1..end];
            if let Some(name) = tag.strip_prefix('/') {
                let el = stack.pop().context("unbalanced XML")?;
                anyhow::ensure!(el.name == name.trim(), "XML: </{}> closes <{}>", name.trim(), el.name);
                stack.last_mut().context("unbalanced XML")?.kids.push(el);
            } else {
                let self_close = tag.ends_with('/');
                let tag = tag.trim_end_matches('/');
                let name_end = tag.find(char::is_whitespace).unwrap_or(tag.len());
                let mut el = El { name: tag[..name_end].to_string(), ..Default::default() };
                let mut rest = &tag[name_end..];
                while let Some(eq) = rest.find('=') {
                    let key = rest[..eq].trim().to_string();
                    let after = rest[eq + 1..].trim_start();
                    let q = after.chars().next().context("XML attribute without quotes")?;
                    let close = after[1..].find(q).context("unterminated attribute")?;
                    el.attrs.push((key, unescape(&after[1..1 + close])));
                    rest = &after[close + 2..];
                }
                if self_close {
                    stack.last_mut().unwrap().kids.push(el);
                } else {
                    stack.push(el);
                }
            }
            i = end + 1;
        } else {
            let next = src[i..].find('<').map(|k| i + k).unwrap_or(b.len());
            let t = src[i..next].trim();
            if !t.is_empty() {
                stack.last_mut().unwrap().text.push_str(&unescape(t));
            }
            i = next;
        }
    }
    anyhow::ensure!(stack.len() == 1, "XML: unclosed <{}>", stack.last().map(|e| e.name.as_str()).unwrap_or(""));
    Ok(stack.pop().unwrap())
}

/// An IDS value (`simpleValue` or `xs:restriction` with enumerations / pattern) as a rule condition.
fn ids_value(el: Option<&El>) -> Option<Value> {
    let el = el?;
    if let Some(sv) = el.child("simpleValue") {
        return Some(json!(sv.text));
    }
    let r = el.child("restriction")?;
    let en: Vec<Value> = r.children("enumeration").filter_map(|e| e.attr("value")).map(|v| json!(v)).collect();
    if !en.is_empty() {
        return Some(json!({"in": en}));
    }
    let mut ops = Map::new();
    for (tag, op) in [("minInclusive", ">="), ("maxInclusive", "<="), ("minExclusive", ">"), ("maxExclusive", "<")] {
        if let Some(v) = r.child(tag).and_then(|e| e.attr("value")).and_then(|v| v.parse::<f64>().ok()) {
            ops.insert(op.into(), json!(v));
        }
    }
    if let Some(p) = r.child("pattern").and_then(|e| e.attr("value")) {
        // regex `.*` → glob `*` (the common IDS patterns)
        ops.insert("match".into(), json!(p.replace(".*", "*")));
    }
    (!ops.is_empty()).then_some(Value::Object(ops))
}

/// IFC entity names in IDS are upper case (`IFCWALL`); the scene keeps `IfcWall`. The glob is case-insensitive,
/// so only a trailing `TYPE` predefined-type form needs nothing special.
pub fn ids_to_rules(xml: &str) -> Result<Value> {
    let root = parse_xml(xml)?;
    let ids = root.kids.first().context("IDS: empty document")?;
    let specs = ids.child("specifications").context("IDS: no <specifications>")?;
    let mut rules = Vec::new();
    for (i, spec) in specs.children("specification").enumerate() {
        let id = spec.attr("name").map(String::from).unwrap_or_else(|| format!("spec{}", i + 1));
        let mut applies = Map::new();
        if let Some(app) = spec.child("applicability") {
            if let Some(ent) = app.child("entity") {
                if let Some(v) = ids_value(ent.child("name")) {
                    applies.insert("ifc_class".into(), v);
                }
            }
            for a in app.children("attribute") {
                if let (Some(n), v) = (a.child("name").and_then(|n| n.child("simpleValue")), ids_value(a.child("value"))) {
                    applies.insert(format!("props.{}", n.text), v.unwrap_or(json!({"exists": true})));
                }
            }
        }
        let mut require = Map::new();
        if let Some(req) = spec.child("requirements") {
            for a in req.children("attribute") {
                if let Some(n) = a.child("name").and_then(|n| n.child("simpleValue")) {
                    let k = if n.text == "Name" { "name".to_string() } else { format!("props.{}", n.text) };
                    require.insert(k, ids_value(a.child("value")).unwrap_or(json!({"exists": true})));
                }
            }
            for p in req.children("property") {
                let set = p.child("propertySet").and_then(|e| e.child("simpleValue")).map(|e| e.text.clone());
                let base = p.child("baseName").and_then(|e| e.child("simpleValue")).map(|e| e.text.clone());
                if let (Some(s), Some(b)) = (set, base) {
                    require.insert(format!("props.psets.{s}.{b}"), ids_value(p.child("value")).unwrap_or(json!({"exists": true})));
                }
            }
            if let Some(m) = req.child("material") {
                require.insert("mat".into(), ids_value(m.child("value")).unwrap_or(json!({"exists": true})));
            }
        }
        let prohibited = spec.child("applicability").and_then(|a| a.attr("maxOccurs")) == Some("0");
        let min = spec.child("applicability").and_then(|a| a.attr("minOccurs")).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        let mut r = json!({"id": id, "applies": applies, "require": require, "source": "ids", "description": spec.attr("description")});
        if min > 0 {
            r["min_count"] = json!(min);
        }
        if prohibited {
            // maxOccurs=0: no object may match the applicability
            r["require"] = json!({"name": {"exists": false}});
        }
        rules.push(r);
    }
    Ok(json!({"rules": rules}))
}

pub fn load_rules(path: &str) -> Result<Value> {
    let txt = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    if path.to_ascii_lowercase().ends_with(".ids") || txt.trim_start().starts_with('<') {
        ids_to_rules(&txt)
    } else {
        serde_json::from_str(&txt).with_context(|| format!("{path}: invalid JSON"))
    }
}

pub fn run_rules(scene: &str, frames: Option<&str>, frame: Option<i64>, rules_path: &str) -> Result<Value> {
    let ctx = eval_scene(scene, frames, frame)?;
    let rules = load_rules(rules_path)?;
    let mut rep = evaluate(&rules, &facts(&ctx))?;
    rep["frame"] = json!(ctx.frame_num);
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(v: Value) -> Map<String, Value> {
        let mut m = Map::new();
        for (k, x) in v.as_object().unwrap() {
            if k == "props" {
                flatten("props", x, &mut m);
            } else {
                m.insert(k.clone(), x.clone());
            }
        }
        m
    }

    #[test]
    fn rules_pass_fail_and_coverage() {
        let facts = vec![
            f(json!({"name": "D1", "mat": "oak_door", "size.x": 0.9, "props": {"ifc_class": "IfcDoor", "guid": "g1"}})),
            f(json!({"name": "D2", "mat": "pvc", "size.x": 0.7, "props": {"ifc_class": "IfcDoor"}})),
            f(json!({"name": "S1", "headroom": 2.4, "props": {"ifc_class": "IfcSlab"}})),
            f(json!({"name": "Lamp", "props": {}})),
        ];
        let rules = json!({"rules": [
            {"id": "door-oak", "applies": {"ifc_class": "IFCDOOR"}, "require": {"mat": "oak*", "size.x": {">=": 0.8}}},
            {"id": "ceiling", "applies": {"ifc_class": "IfcSlab"}, "require": {"headroom": {">=": 2.5}}, "severity": "warning"},
            {"id": "guid", "applies": {"ifc_class": "Ifc*"}, "require": {"guid": {"exists": true}}},
        ]});
        let r = evaluate(&rules, &facts).unwrap();
        assert_eq!(r["rules"][0]["applicable"], 2);
        assert_eq!(r["rules"][0]["failed"][0]["object"], "D2");
        assert_eq!(r["rules"][0]["failed"][0]["reasons"].as_array().unwrap().len(), 2);
        assert_eq!(r["rules"][1]["ok"], false);
        assert_eq!(r["warnings"], 1);
        assert_eq!(r["errors"], 3); // D2 twice-failing counts once + 2 objects without guid
        assert_eq!(r["coverage"], 0.75);
        assert_eq!(r["ok"], false);
    }

    #[test]
    fn ids_xml_becomes_rules() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<ids:ids xmlns:ids="http://standards.buildingsmart.org/IDS" xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <ids:info><ids:title>Demo</ids:title></ids:info>
  <ids:specifications>
    <ids:specification name="Walls are external" ifcVersion="IFC4">
      <ids:applicability minOccurs="1" maxOccurs="unbounded">
        <ids:entity><ids:name><ids:simpleValue>IFCWALL</ids:simpleValue></ids:name></ids:entity>
      </ids:applicability>
      <ids:requirements>
        <ids:property dataType="IFCBOOLEAN">
          <ids:propertySet><ids:simpleValue>Pset_WallCommon</ids:simpleValue></ids:propertySet>
          <ids:baseName><ids:simpleValue>IsExternal</ids:simpleValue></ids:baseName>
          <ids:value><ids:simpleValue>TRUE</ids:simpleValue></ids:value>
        </ids:property>
        <ids:material><ids:value><xs:restriction base="xs:string"><xs:enumeration value="concrete"/><xs:enumeration value="brick"/></xs:restriction></ids:value></ids:material>
      </ids:requirements>
    </ids:specification>
  </ids:specifications>
</ids:ids>"#;
        let r = ids_to_rules(xml).unwrap();
        let rule = &r["rules"][0];
        assert_eq!(rule["applies"]["ifc_class"], "IFCWALL");
        assert_eq!(rule["require"]["props.psets.Pset_WallCommon.IsExternal"], "TRUE");
        assert_eq!(rule["min_count"], 1);
        let facts = vec![
            f(json!({"name": "W1", "mat": "concrete", "props": {"ifc_class": "IfcWall", "psets": {"Pset_WallCommon": {"IsExternal": true}}}})),
            f(json!({"name": "W2", "mat": "glass", "props": {"ifc_class": "IfcWall"}})),
        ];
        let e = evaluate(&r, &facts).unwrap();
        assert_eq!(e["rules"][0]["passed"], 1);
        assert_eq!(e["rules"][0]["failed"][0]["object"], "W2");
    }

    #[test]
    fn glob_is_case_insensitive_with_wildcards() {
        assert!(glob("ifc*", "IfcWallStandardCase"));
        assert!(glob("*door*", "Main_DOOR_01"));
        assert!(!glob("IfcWall", "IfcWallStandardCase"));
    }
}
