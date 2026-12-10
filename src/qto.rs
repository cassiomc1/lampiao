//! Quantity take-off (`lampiao qto`) and version comparison (`lampiao diff`).
//!
//! `qto` evaluates the scene and measures every object in world space and metric units: surface area (m²),
//! enclosed volume (m³, only meaningful for closed parts, which are flagged), bounding size, triangle count and
//! mass (volume × density). Rows are grouped by `object`, `material`, or any `props` key (`ifc_class`,
//! `storey`, ...), and written as JSON, CSV or a minimal XLSX workbook.
//!
//! `diff` compares two scene files with a stable key per object (`props.guid` when present, else the name):
//! added, removed and changed objects with the changed fields, plus the area/volume/position deltas measured
//! the same way as `qto` (the ifcdiff / revision-package idea, without a database).

use crate::export::ExpObj;
use crate::inspect::{collect_world_tris, eval_scene, EvalCtx};
use anyhow::{bail, Context, Result};
use glam::Vec3;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

/// Measured quantities of one part (or a sum of parts).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Q {
    pub area: f64,
    pub volume: f64,
    pub tris: usize,
    pub mass: f64,
    /// true when every measured part is a closed surface (the volume is then exact)
    pub closed: bool,
    pub count: usize,
}

impl Q {
    fn add(&mut self, o: &Q) {
        self.closed = if self.count == 0 { o.closed } else { self.closed && o.closed };
        self.area += o.area;
        self.volume += o.volume;
        self.tris += o.tris;
        self.mass += o.mass;
        self.count += o.count;
    }
}

/// Area, signed volume and closedness of a triangle soup (vertices welded by position for the closed test).
pub fn measure_tris(pos: &[Vec3], tris: &[[u32; 3]]) -> (f64, f64, bool) {
    let mut area = 0.0f64;
    let mut vol = 0.0f64;
    for t in tris {
        let (a, b, c) = (pos[t[0] as usize].as_dvec3(), pos[t[1] as usize].as_dvec3(), pos[t[2] as usize].as_dvec3());
        area += (b - a).cross(c - a).length() * 0.5;
        vol += a.dot(b.cross(c)) / 6.0;
    }
    // closed = every edge (between welded positions) is shared by exactly two triangles
    let key = |p: Vec3| ((p.x * 1e5).round() as i64, (p.y * 1e5).round() as i64, (p.z * 1e5).round() as i64);
    let mut ids: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let weld: Vec<u32> = pos
        .iter()
        .map(|p| {
            let n = ids.len() as u32;
            *ids.entry(key(*p)).or_insert(n)
        })
        .collect();
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    let mut degenerate = 0usize;
    for t in tris {
        let w = [weld[t[0] as usize], weld[t[1] as usize], weld[t[2] as usize]];
        if w[0] == w[1] || w[1] == w[2] || w[0] == w[2] {
            degenerate += 1;
            continue;
        }
        for k in 0..3 {
            let (a, b) = (w[k], w[(k + 1) % 3]);
            *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    let closed = !tris.is_empty() && degenerate < tris.len() && edges.values().all(|&n| n == 2);
    (area, vol, closed)
}

/// Default densities (kg/m³) guessed from a material name, so `mass` is filled for common building materials.
pub fn density_guess(mat: &str) -> Option<f64> {
    let m = mat.to_ascii_lowercase();
    const T: &[(&str, f64)] = &[
        ("concrete", 2400.0), ("cement", 2400.0), ("steel", 7850.0), ("iron", 7870.0), ("alumin", 2700.0),
        ("copper", 8960.0), ("brass", 8500.0), ("gold", 19300.0), ("silver", 10490.0), ("brick", 1900.0),
        ("stone", 2600.0), ("marble", 2700.0), ("granite", 2700.0), ("glass", 2500.0), ("oak", 750.0),
        ("pine", 500.0), ("wood", 600.0), ("timber", 600.0), ("plywood", 600.0), ("gypsum", 1000.0),
        ("plaster", 1100.0), ("rubber", 1100.0), ("plastic", 1200.0), ("pvc", 1400.0), ("insulation", 30.0),
        ("water", 1000.0),
    ];
    T.iter().find(|(k, _)| m.contains(k)).map(|(_, d)| *d)
}

/// One measured row: object, material, its props, and the quantities.
pub struct Row {
    pub object: String,
    pub material: String,
    pub props: Value,
    pub q: Q,
    pub center: Vec3,
}

fn parse_density(spec: &str) -> Result<HashMap<String, f64>> {
    let mut m = HashMap::new();
    for kv in spec.split(',').filter(|s| !s.trim().is_empty()) {
        let (k, v) = kv.split_once('=').with_context(|| format!("--density: \"{kv}\" is not material=kg/m3"))?;
        m.insert(k.trim().to_string(), v.trim().parse::<f64>().with_context(|| format!("--density {kv}"))?);
    }
    Ok(m)
}

/// Measures every exported object part by part (one row per object × material).
pub fn rows(ctx: &EvalCtx, densities: &HashMap<String, f64>) -> Vec<Row> {
    let s = ctx.scene.unit_scale() as f64;
    let props: HashMap<&str, &Value> =
        ctx.scene.objects.iter().filter_map(|o| o.props.as_ref().map(|p| (o.name.as_str(), p))).collect();
    let mut out = Vec::new();
    for eo in &ctx.exp.objs {
        let p = props.get(eo.name.as_str()).cloned().cloned().unwrap_or(Value::Null);
        let obj_density = p.get("density").and_then(|d| d.as_f64());
        for (pi, (_, mi)) in eo.parts.iter().enumerate() {
            let one = ExpObj { name: eo.name.clone(), parts: vec![eo.parts[pi].clone()], xf: eo.xf.clone() };
            let (pos, _, tris, _, _) = collect_world_tris(&one);
            if tris.is_empty() {
                continue;
            }
            let (a, v, closed) = measure_tris(&pos, &tris);
            // the BIM material name (props.material) when there is one, else the scene material
            let mat = p
                .get("material")
                .and_then(|m| m.as_str())
                .map(String::from)
                .unwrap_or_else(|| ctx.exp.mats.get(*mi).map(|m| m.name.clone()).unwrap_or_default());
            let volume = v.abs() * s * s * s;
            let dens = obj_density.or_else(|| densities.get(&mat).copied()).or_else(|| density_guess(&mat));
            let center = pos.iter().fold(Vec3::ZERO, |acc, p| acc + *p) / pos.len().max(1) as f32;
            out.push(Row {
                object: eo.name.clone(),
                material: mat,
                props: p.clone(),
                q: Q { area: a * s * s, volume, tris: tris.len(), mass: dens.map(|d| d * volume).unwrap_or(0.0), closed, count: 1 },
                center: center * s as f32,
            });
        }
    }
    out
}

fn group_key(r: &Row, by: &str) -> String {
    match by {
        "object" => r.object.clone(),
        "material" => r.material.clone(),
        k => match r.props.get(k) {
            Some(Value::String(s)) => s.clone(),
            Some(v) if !v.is_null() => v.to_string(),
            _ => "(none)".into(),
        },
    }
}

/// Groups rows: `{key: Q}` in key order.
pub fn group(rows: &[Row], by: &str) -> BTreeMap<String, Q> {
    let mut g: BTreeMap<String, Q> = BTreeMap::new();
    for r in rows {
        g.entry(group_key(r, by)).or_default().add(&r.q);
    }
    g
}

fn r4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

pub fn run_qto(scene: &str, frames: Option<&str>, frame: Option<i64>, by: &str, density: &str) -> Result<(Value, Vec<Vec<String>>)> {
    let ctx = eval_scene(scene, frames, frame)?;
    let rows = rows(&ctx, &parse_density(density)?);
    let g = group(&rows, by);
    let header: Vec<String> = [by, "count", "area_m2", "volume_m3", "closed", "mass_kg", "triangles"].iter().map(|s| s.to_string()).collect();
    let mut table = vec![header];
    let mut items = Vec::new();
    let mut total = Q::default();
    for (k, q) in &g {
        total.add(q);
        table.push(vec![
            k.clone(),
            q.count.to_string(),
            format!("{:.4}", q.area),
            format!("{:.4}", q.volume),
            q.closed.to_string(),
            format!("{:.2}", q.mass),
            q.tris.to_string(),
        ]);
        items.push(json!({"key": k, "count": q.count, "area_m2": r4(q.area), "volume_m3": r4(q.volume),
                          "closed": q.closed, "mass_kg": r4(q.mass), "triangles": q.tris}));
    }
    let open: Vec<&str> = rows.iter().filter(|r| !r.q.closed).map(|r| r.object.as_str()).collect();
    let rep = json!({
        "ev": "qto", "frame": ctx.frame_num, "group_by": by, "units": "m",
        "rows": items,
        "total": {"count": total.count, "area_m2": r4(total.area), "volume_m3": r4(total.volume), "mass_kg": r4(total.mass), "triangles": total.tris},
        "open_parts": open,
        "note": if open.is_empty() { Value::Null } else { json!("volume of open parts is not a solid volume; close them (solidify) for exact numbers") },
    });
    Ok((rep, table))
}

fn csv_cell(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

pub fn to_csv(table: &[Vec<String>]) -> String {
    table.iter().map(|r| r.iter().map(|c| csv_cell(c)).collect::<Vec<_>>().join(",")).collect::<Vec<_>>().join("\n") + "\n"
}

fn xml_esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn col_name(mut c: usize) -> String {
    let mut s = String::new();
    c += 1;
    while c > 0 {
        let r = (c - 1) % 26;
        s.insert(0, (b'A' + r as u8) as char);
        c = (c - 1) / 26;
    }
    s
}

/// Minimal XLSX (Office Open XML) with one sheet: numbers as numeric cells, the rest as inline strings.
pub fn to_xlsx(table: &[Vec<String>], sheet: &str) -> Vec<u8> {
    let mut rows = String::new();
    for (ri, r) in table.iter().enumerate() {
        rows.push_str(&format!("<row r=\"{}\">", ri + 1));
        for (ci, c) in r.iter().enumerate() {
            let rf = format!("{}{}", col_name(ci), ri + 1);
            if ri > 0 && c.parse::<f64>().is_ok() {
                rows.push_str(&format!("<c r=\"{rf}\"><v>{c}</v></c>"));
            } else {
                rows.push_str(&format!("<c r=\"{rf}\" t=\"inlineStr\"><is><t>{}</t></is></c>", xml_esc(c)));
            }
        }
        rows.push_str("</row>");
    }
    let sheet_xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\"><sheetData>{rows}</sheetData></worksheet>"
    );
    let ct = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\"><Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/><Default Extension=\"xml\" ContentType=\"application/xml\"/><Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/><Override PartName=\"/xl/worksheets/sheet1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/></Types>";
    let rels = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"xl/workbook.xml\"/></Relationships>";
    let wb = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\"><sheets><sheet name=\"{}\" sheetId=\"1\" r:id=\"rId1\"/></sheets></workbook>",
        xml_esc(&sheet.chars().take(31).collect::<String>())
    );
    let wb_rels = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"worksheets/sheet1.xml\"/></Relationships>";
    crate::export::zip_store(
        &[
            ("[Content_Types].xml", ct.as_bytes()),
            ("_rels/.rels", rels.as_bytes()),
            ("xl/workbook.xml", wb.as_bytes()),
            ("xl/_rels/workbook.xml.rels", wb_rels.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet_xml.as_bytes()),
        ],
        false,
    )
}

/// Writes a table by extension (`.csv`, `.xlsx`, `.json`).
pub fn write_table(out: &str, table: &[Vec<String>], rep: &Value, sheet: &str) -> Result<()> {
    let lower = out.to_ascii_lowercase();
    if lower.ends_with(".csv") {
        std::fs::write(out, to_csv(table))?;
    } else if lower.ends_with(".xlsx") {
        std::fs::write(out, to_xlsx(table, sheet))?;
    } else if lower.ends_with(".json") {
        std::fs::write(out, serde_json::to_string_pretty(rep)?)?;
    } else {
        bail!("--out must end in .csv, .xlsx or .json");
    }
    Ok(())
}

// ------------------------------------------------------------------ diff

fn stable_key(o: &Value, i: usize) -> String {
    if let Some(g) = o.get("props").and_then(|p| p.get("guid")).and_then(|g| g.as_str()) {
        return format!("guid:{g}");
    }
    o.get("name").and_then(|n| n.as_str()).map(String::from).unwrap_or_else(|| format!("#{i}"))
}

fn keyed(v: &Value) -> BTreeMap<String, Value> {
    v.get("objects")
        .and_then(|o| o.as_array())
        .map(|a| a.iter().enumerate().map(|(i, o)| (stable_key(o, i), o.clone())).collect())
        .unwrap_or_default()
}

fn per_object(ctx: &EvalCtx) -> HashMap<String, (Q, Vec3)> {
    let mut m: HashMap<String, (Q, Vec3, usize)> = HashMap::new();
    for r in rows(ctx, &HashMap::new()) {
        let e = m.entry(r.object.clone()).or_insert((Q::default(), Vec3::ZERO, 0));
        e.0.add(&r.q);
        e.1 += r.center;
        e.2 += 1;
    }
    m.into_iter().map(|(k, (q, c, n))| (k, (q, c / n.max(1) as f32))).collect()
}

pub fn run_diff(a_in: &str, b_in: &str, measure: bool) -> Result<Value> {
    // .ifc / .step / .blend compare through their converted scenes
    let (a_res, _) = crate::cad::resolve(a_in)?;
    let (b_res, _) = crate::cad::resolve(b_in)?;
    let (a, b) = (a_res.as_str(), b_res.as_str());
    let va: Value = serde_json::from_str(&std::fs::read_to_string(a).with_context(|| format!("reading {a}"))?)?;
    let vb: Value = serde_json::from_str(&std::fs::read_to_string(b).with_context(|| format!("reading {b}"))?)?;
    let (ka, kb) = (keyed(&va), keyed(&vb));
    let (qa, qb) = if measure {
        (Some(per_object(&eval_scene(a, None, None)?)), Some(per_object(&eval_scene(b, None, None)?)))
    } else {
        (None, None)
    };
    let name = |o: &Value| o.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
    let (mut added, mut removed, mut changed, mut same) = (Vec::new(), Vec::new(), Vec::new(), 0usize);
    // a key missing on one side falls back to the object name (e.g. a GUID added in the new version)
    let mut alias: HashMap<String, String> = HashMap::new();
    for (k, ob) in &kb {
        if !ka.contains_key(k) {
            if let Some((ak, _)) = ka.iter().find(|(ak, oa)| !kb.contains_key(*ak) && name(oa) == name(ob) && !name(ob).is_empty()) {
                alias.insert(k.clone(), ak.clone());
            }
        }
    }
    let matched_a: std::collections::HashSet<&String> = alias.values().collect();
    for (k, ob) in &kb {
        match ka.get(alias.get(k).unwrap_or(k)) {
            None => added.push(json!({"key": k, "name": name(ob)})),
            Some(oa) if oa != ob => {
                let mut fields: Vec<String> = Vec::new();
                if let (Some(ma), Some(mb)) = (oa.as_object(), ob.as_object()) {
                    let mut ks: Vec<&String> = ma.keys().chain(mb.keys()).collect();
                    ks.sort();
                    ks.dedup();
                    fields = ks.into_iter().filter(|f| ma.get(*f) != mb.get(*f)).cloned().collect();
                }
                let mut e = json!({"key": k, "name": name(ob), "fields": fields});
                if name(oa) != name(ob) {
                    e["renamed_from"] = json!(name(oa));
                }
                if let (Some(qa), Some(qb)) = (&qa, &qb) {
                    if let (Some((q0, c0)), Some((q1, c1))) = (qa.get(&name(oa)), qb.get(&name(ob))) {
                        e["delta"] = json!({
                            "area_m2": r4(q1.area - q0.area),
                            "volume_m3": r4(q1.volume - q0.volume),
                            "moved_m": r4((*c1 - *c0).length() as f64),
                        });
                    }
                }
                changed.push(e);
            }
            Some(_) => same += 1,
        }
    }
    for (k, oa) in &ka {
        if !kb.contains_key(k) && !matched_a.contains(k) {
            removed.push(json!({"key": k, "name": name(oa)}));
        }
    }
    let scene_fields: Vec<&str> = ["width", "height", "units", "world", "post", "materials", "anim", "drivers", "camera"]
        .into_iter()
        .filter(|k| va.get(*k) != vb.get(*k))
        .collect();
    Ok(json!({
        "ev": "diff", "a": a_in, "b": b_in,
        "summary": {"added": added.len(), "removed": removed.len(), "changed": changed.len(), "unchanged": same},
        "added": added, "removed": removed, "changed": changed, "scene_fields_changed": scene_fields,
    }))
}

pub fn run_qto_cli(a: &[String]) -> Result<()> {
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    let sp = a.get(2).filter(|x| !x.starts_with("--")).context("qto: missing scene.json")?;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    let frame = get("--frame").map(|s| s.parse::<i64>().context("--frame")).transpose()?;
    let by = get("--by").unwrap_or_else(|| "object".into());
    let (rep, table) = run_qto(sp, fp, frame, &by, &get("--density").unwrap_or_default())?;
    if let Some(out) = get("--out") {
        write_table(&out, &table, &rep, "Quantities")?;
    }
    println!("{}", serde_json::to_string_pretty(&rep)?);
    Ok(())
}

pub fn run_diff_cli(a: &[String]) -> Result<()> {
    let sa = a.get(2).filter(|x| !x.starts_with("--")).context("diff: missing <a.json>")?;
    let sb = a.get(3).filter(|x| !x.starts_with("--")).context("diff: missing <b.json>")?;
    let rep = run_diff(sa, sb, !a.iter().any(|x| x == "--no-measure"))?;
    if let Some(i) = a.iter().position(|x| x == "--out") {
        let out = a.get(i + 1).context("--out needs a path")?;
        std::fs::write(out, serde_json::to_string_pretty(&rep)?)?;
    }
    println!("{}", serde_json::to_string_pretty(&rep)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(s: f32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let p: Vec<Vec3> = (0..8).map(|i| Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32) * s).collect();
        let t = vec![
            [0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
            [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5],
        ];
        (p, t)
    }

    #[test]
    fn cube_area_volume_closed() {
        let (p, t) = cube(2.0);
        let (a, v, closed) = measure_tris(&p, &t);
        assert!((a - 24.0).abs() < 1e-6, "{a}");
        assert!((v.abs() - 8.0).abs() < 1e-6, "{v}");
        assert!(closed);
        let (_, _, closed) = measure_tris(&p, &t[..10]);
        assert!(!closed);
    }

    #[test]
    fn density_guess_by_name() {
        assert_eq!(density_guess("Concrete_C30"), Some(2400.0));
        assert_eq!(density_guess("brushed_steel"), Some(7850.0));
        assert_eq!(density_guess("mystery"), None);
    }

    #[test]
    fn csv_quotes_and_xlsx_is_a_zip() {
        let t = vec![vec!["k".into(), "v".into()], vec!["a,b".into(), "1.5".into()]];
        assert_eq!(to_csv(&t), "k,v\n\"a,b\",1.5\n");
        let x = to_xlsx(&t, "Q");
        assert_eq!(&x[..4], b"PK\x03\x04");
        let s = String::from_utf8_lossy(&x);
        assert!(s.contains("<v>1.5</v>") && s.contains("<t>a,b</t>"));
        assert_eq!(col_name(0), "A");
        assert_eq!(col_name(27), "AB");
    }

    #[test]
    fn diff_uses_guid_as_stable_key() {
        let dir = std::env::temp_dir().join(format!("lampiao_diff_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.json");
        let b = dir.join("b.json");
        std::fs::write(&a, r#"{"width":8,"height":8,"objects":[{"name":"W1","kind":"mesh","mesh":{"prim":"box","size":[1,1,1]},"props":{"guid":"G1"}},{"name":"Old","kind":"empty"}]}"#).unwrap();
        std::fs::write(&b, r#"{"width":8,"height":8,"objects":[{"name":"Wall","kind":"mesh","mesh":{"prim":"box","size":[2,1,1]},"props":{"guid":"G1"}},{"name":"New","kind":"empty"}]}"#).unwrap();
        let d = run_diff(a.to_str().unwrap(), b.to_str().unwrap(), false).unwrap();
        assert_eq!(d["summary"]["added"], 1);
        assert_eq!(d["summary"]["removed"], 1);
        assert_eq!(d["changed"][0]["renamed_from"], "W1");
        // measuring evaluates the scene on the GPU; CI runners without one skip this part
        if let Ok(d) = run_diff(a.to_str().unwrap(), b.to_str().unwrap(), true) {
            assert!((d["changed"][0]["delta"]["volume_m3"].as_f64().unwrap() - 1.0).abs() < 1e-3, "{d}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
