//! Named parameters in `scene.json`: change one number and every size that depends on it follows.
//!
//! ```json
//! {"params": {"R": 0.054, "LEN": 1.02, "W": "=LEN * 0.36", "SIZE": [1, 0.6, 0.1]},
//!  "objects": [{"name": "wheel", "kind": "mesh", "mesh": {"prim": "cyl", "r": "=R", "h": "=R * 0.9"},
//!               "loc": ["=LEN * 0.34", 0, "=R"]},
//!              {"name": "deck", "kind": "mesh", "mesh": {"prim": "box", "size": "=SIZE"}}]}
//! ```
//!
//! - In a scene that has a `params` block, a string that starts with `=` anywhere outside `params` and `props` is
//!   an expression, replaced by its value before the scene is read (a scene without `params` is read exactly as
//!   before, so names or BIM properties like `=A1.K2` stay text): `+ - * / % ^`, comparisons, `c ? a : b`, and the driver functions (`sin`, `rad`,
//!   `min`, `clamp`, `mix`, ...; `pi`, `tau`, `e`). It may read any numeric parameter.
//! - A parameter is a number, an expression (a string starting with `=`) over the other parameters in any order, or
//!   any other JSON value (an array, a plain string...), which only `"=NAME"` takes whole.
//! - A whole number comes out as an integer, so counts (`segs`, `v`, `count`) take expressions too.
//! - Unknown names, unknown functions, cycles and non-finite results are errors that name the parameter or the
//!   place in the scene.
//!
//! `prepare` runs wherever a scene is read; the GeoFunc primitives are built there too (`geofunc.rs`), after the
//! parameters, so a program's `params` can be expressions as well.

use crate::drivers::{self, Expr};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

const FUNCS: &[&str] = &[
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "abs", "sqrt", "pow", "exp", "log", "ln", "floor", "ceil", "round",
    "fract", "sign", "min", "max", "clamp", "mix", "lerp", "step", "smoothstep", "rad", "radians", "deg", "degrees", "noise",
];
const CONSTS: &[&str] = &["pi", "PI", "tau", "TAU", "e", "E"];

fn walk_expr<'a>(e: &'a Expr, vars: &mut Vec<&'a str>, funcs: &mut Vec<&'a str>) {
    match e {
        Expr::Num(_) => {}
        Expr::Var(n) => vars.push(n),
        Expr::Neg(a) => walk_expr(a, vars, funcs),
        Expr::Bin(_, a, b) => {
            walk_expr(a, vars, funcs);
            walk_expr(b, vars, funcs);
        }
        Expr::Ternary(c, a, b) => {
            walk_expr(c, vars, funcs);
            walk_expr(a, vars, funcs);
            walk_expr(b, vars, funcs);
        }
        Expr::Call(n, args) => {
            funcs.push(n);
            for a in args {
                walk_expr(a, vars, funcs);
            }
        }
    }
}

/// Parses an expression and returns it with the variables it reads (constants left out).
fn parse(src: &str) -> Result<(Expr, Vec<String>)> {
    let e = drivers::parse_expr(src)?;
    let (mut vars, mut funcs) = (Vec::new(), Vec::new());
    walk_expr(&e, &mut vars, &mut funcs);
    if let Some(f) = funcs.iter().find(|f| !FUNCS.contains(f)) {
        bail!("unknown function {f}()");
    }
    let vars = vars.into_iter().filter(|v| !CONSTS.contains(v)).map(str::to_string).collect();
    Ok((e, vars))
}

/// Number as JSON: whole numbers as integers.
fn num(x: f64) -> Value {
    if x.fract() == 0.0 && x.abs() < 9.0e15 {
        Value::from(x as i64)
    } else {
        Value::from(x)
    }
}

/// Evaluates the `params` block: every numeric parameter as a number, the others kept as they are.
pub fn evaluate(params: &Map<String, Value>) -> Result<BTreeMap<String, Value>> {
    let mut out: BTreeMap<String, Value> = BTreeMap::new();
    let mut nums: HashMap<String, f64> = HashMap::new();
    let mut pending: BTreeMap<&str, (Expr, Vec<String>)> = BTreeMap::new();
    for (k, v) in params {
        ensure!(!k.is_empty() && !CONSTS.contains(&k.as_str()), "params: \"{k}\" cannot be a parameter name");
        match v {
            Value::Number(n) => {
                let x = n.as_f64().with_context(|| format!("params.{k}"))?;
                nums.insert(k.clone(), x);
                out.insert(k.clone(), v.clone());
            }
            Value::String(s) if s.starts_with('=') => {
                let src = &s[1..];
                pending.insert(k, parse(src).with_context(|| format!("params.{k}: \"{s}\""))?);
            }
            other => {
                out.insert(k.clone(), other.clone());
            }
        }
    }
    while !pending.is_empty() {
        let ready: Vec<&str> = pending.iter().filter(|(_, (_, vars))| vars.iter().all(|v| nums.contains_key(v))).map(|(k, _)| *k).collect();
        if ready.is_empty() {
            let (k, (_, vars)) = pending.iter().next().unwrap();
            let missing: Vec<&String> = vars.iter().filter(|v| !nums.contains_key(*v)).collect();
            let unknown: Vec<&&String> = missing.iter().filter(|v| !params.contains_key(v.as_str())).collect();
            if let Some(u) = unknown.first() {
                bail!("params.{k}: unknown parameter {u}");
            }
            bail!("params: {k} depends on itself through {} (a cycle)", missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "));
        }
        for k in ready {
            let (e, _) = pending.remove(k).unwrap();
            let env: HashMap<&str, f64> = nums.iter().map(|(a, b)| (a.as_str(), *b)).collect();
            let x = drivers::eval(&e, &env);
            ensure!(x.is_finite(), "params.{k}: not a finite number");
            nums.insert(k.to_string(), x);
            out.insert(k.to_string(), num(x));
        }
    }
    Ok(out)
}

fn substitute(v: &mut Value, env: &BTreeMap<String, Value>, nums: &HashMap<&str, f64>, at: &str) -> Result<()> {
    match v {
        Value::String(s) => {
            let Some(src) = s.strip_prefix('=') else { return Ok(()) };
            let name = src.trim();
            if let Some(whole) = env.get(name) {
                *v = whole.clone();
                return Ok(());
            }
            let (e, vars) = parse(src).with_context(|| format!("{at}: \"{s}\""))?;
            if let Some(u) = vars.iter().find(|x| !nums.contains_key(x.as_str())) {
                if env.contains_key(u) {
                    bail!("{at}: \"{s}\": parameter {u} is not a number");
                }
                bail!("{at}: \"{s}\": unknown parameter {u} (declare it in \"params\")");
            }
            let x = drivers::eval(&e, nums);
            *v = num(x);
        }
        Value::Array(a) => {
            for (i, x) in a.iter_mut().enumerate() {
                substitute(x, env, nums, &format!("{at}[{i}]"))?;
            }
        }
        Value::Object(o) => {
            for (k, x) in o.iter_mut() {
                // free metadata (BIM psets, notes) is never evaluated
                if k == "props" {
                    continue;
                }
                substitute(x, env, nums, &if at.is_empty() { k.clone() } else { format!("{at}.{k}") })?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Replaces the `=` expressions of a scene document by their values (the `params` block itself is replaced by
/// its evaluated form).
pub fn apply(doc: &mut Value) -> Result<()> {
    let Some(root) = doc.as_object_mut() else { return Ok(()) };
    let params = match root.get("params") {
        None => return Ok(()),
        Some(Value::Null) => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(_) => bail!("params must be an object of name → value"),
    };
    let env = evaluate(&params)?;
    let nums: HashMap<&str, f64> = env.iter().filter_map(|(k, v)| v.as_f64().map(|x| (k.as_str(), x))).collect();
    for (k, x) in root.iter_mut() {
        if k != "params" {
            substitute(x, &env, &nums, k)?;
        }
    }
    if !params.is_empty() {
        root.insert("params".into(), Value::Object(env.into_iter().collect()));
    }
    Ok(())
}

/// Whether a scene document needs `prepare` (a `params` block or a GeoFunc primitive); otherwise it is read as is.
pub fn needed(txt: &str) -> bool {
    txt.contains("\"params\"") || txt.contains("\"geofunc\"") || txt.contains("\"geometry_script\"")
}

/// Alias for `evaluate` exposed for UI and tools.
#[allow(dead_code)]
pub fn eval_params(params: &Map<String, Value>) -> Result<BTreeMap<String, Value>> {
    evaluate(params)
}

/// Classification of a raw `"params"` entry in `scene.json`.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub enum ParamKind {
    Scalar { value: f64, is_int: bool },
    Vec { values: Vec<f64> },
    Formula { expr: String, evaluated: Option<Value>, error: Option<String> },
    Other(Value),
}

/// One parameter entry extracted from raw `scene.json`, distinguishing editable base
/// values from `=` formula-computed values.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub struct ParamEntry {
    pub name: String,
    pub kind: ParamKind,
}

/// Extracts all `"params"` entries from a raw scene JSON document and evaluates `=` formulas.
#[allow(dead_code)]
pub fn extract_params(root: &Value) -> Vec<ParamEntry> {
    let Some(map) = root.get("params").and_then(|v| v.as_object()) else {
        return Vec::new();
    };
    let (eval_map, global_err) = match eval_params(map) {
        Ok(m) => (m, None),
        Err(e) => (BTreeMap::new(), Some(format!("{e:#}"))),
    };
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort();
    let mut entries = Vec::with_capacity(keys.len());
    for k in keys {
        let v = &map[k];
        let kind = match v {
            Value::Number(n) => ParamKind::Scalar {
                value: n.as_f64().unwrap_or(0.0),
                is_int: n.is_i64() || n.is_u64(),
            },
            Value::Array(arr) if !arr.is_empty() && arr.iter().all(|x| x.is_number()) => {
                let values = arr.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
                ParamKind::Vec { values }
            }
            Value::String(s) if s.starts_with('=') => {
                let evaluated = eval_map.get(k).cloned();
                let error = if evaluated.is_none() {
                    // Try evaluating this single formula against numeric params for a specific error
                    let mut sub = Map::new();
                    for (pk, pv) in map {
                        if pk == k || pv.is_number() || pv.as_str().is_some_and(|st| st.starts_with('=')) {
                            sub.insert(pk.clone(), pv.clone());
                        }
                    }
                    eval_params(&sub).err().map(|e| format!("{e:#}")).or_else(|| global_err.clone())
                } else {
                    None
                };
                ParamKind::Formula {
                    expr: s.clone(),
                    evaluated,
                    error,
                }
            }
            other => ParamKind::Other(other.clone()),
        };
        entries.push(ParamEntry {
            name: k.clone(),
            kind,
        });
    }
    entries
}

/// Updates a numeric scalar parameter in raw `scene.json`. Returns `true` if modified.
#[allow(dead_code)]
pub fn set_param_scalar(root: &mut Value, name: &str, value: f64, is_int: bool) -> bool {
    if !value.is_finite() {
        return false;
    }
    let Some(map) = root.get_mut("params").and_then(|v| v.as_object_mut()) else {
        return false;
    };
    let new_val = if is_int {
        Value::from(value.round() as i64)
    } else {
        Value::from(value)
    };
    if map.get(name) == Some(&new_val) {
        return false;
    }
    map.insert(name.to_string(), new_val);
    true
}

/// Updates one element of a numeric vector parameter in raw `scene.json`. Returns `true` if modified.
#[allow(dead_code)]
pub fn set_param_vec_elem(root: &mut Value, name: &str, idx: usize, value: f64) -> bool {
    if !value.is_finite() {
        return false;
    }
    let Some(arr) = root
        .get_mut("params")
        .and_then(|v| v.as_object_mut())
        .and_then(|m| m.get_mut(name))
        .and_then(|v| v.as_array_mut())
    else {
        return false;
    };
    let Some(slot) = arr.get_mut(idx) else {
        return false;
    };
    let new_val = Value::from(value);
    if *slot == new_val {
        return false;
    }
    *slot = new_val;
    true
}

/// Computes a sensible dynamic slider range `(min, max)` for a parameter value.
#[allow(dead_code)]
pub fn slider_range_for(value: f64, is_int: bool) -> (f64, f64) {
    if is_int {
        if value >= 0.0 {
            (0.0, (value * 2.0).max(16.0))
        } else {
            ((value * 2.0).min(-16.0), (-value * 2.0).max(16.0))
        }
    } else if value.abs() < 1e-6 {
        (-1.0, 1.0)
    } else if value > 0.0 {
        (0.0, (value * 2.5).max(1.0))
    } else {
        (value * 2.5, -value * 2.5)
    }
}

/// Everything a scene document needs before it is deserialized: parameters, then (with the scene folder) the
/// GeoFunc primitives built into cached GLBs.
pub fn prepare(doc: &mut Value, base: Option<&Path>) -> Result<()> {
    apply(doc)?;
    if let Some(b) = base {
        crate::geofunc::resolve_in(doc, b)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn expressions_follow_the_parameters() {
        let mut d = json!({
            "params": {"W": "=LEN * 0.5", "LEN": 2, "SIZE": [1, 2, 3], "SEGS": "=4*8", "MAT": "steel"},
            "objects": [{"name": "deck", "mat": "=MAT", "mesh": {"prim": "box", "size": "=SIZE"}, "loc": ["=W + 1", 0, "=rad(180)"], "segs": "=SEGS"}]
        });
        apply(&mut d).unwrap();
        let o = &d["objects"][0];
        assert_eq!(o["mesh"]["size"], json!([1, 2, 3]));
        assert_eq!(o["loc"][0], json!(2));
        assert!((o["loc"][2].as_f64().unwrap() - std::f64::consts::PI).abs() < 1e-12);
        assert_eq!(o["segs"], json!(32));
        assert_eq!(o["mat"], json!("steel"));
        assert!(o["segs"].is_u64());
        assert_eq!(d["params"]["W"], json!(1));
    }

    #[test]
    fn errors_name_the_place() {
        let e = apply(&mut json!({"params": {"A": "=B + 1", "B": "=A"}})).unwrap_err().to_string();
        assert!(e.contains("cycle"), "{e}");
        let e = apply(&mut json!({"params": {"A": "=Q * 2"}})).unwrap_err().to_string();
        assert!(e.contains("unknown parameter Q"), "{e}");
        let e = format!("{:#}", apply(&mut json!({"params": {}, "objects": [{"loc": [0, "=R", 0]}]})).unwrap_err());
        assert!(e.contains("objects[0].loc[1]") && e.contains("unknown parameter R"), "{e}");
        let e = format!("{:#}", apply(&mut json!({"params": {"A": "=wobble(1)"}})).unwrap_err());
        assert!(e.contains("unknown function wobble"), "{e}");
        let e = format!("{:#}", apply(&mut json!({"params": {"S": [1, 2]}, "x": "=S * 2"})).unwrap_err());
        assert!(e.contains("not a number"), "{e}");
    }

    #[test]
    fn scenes_without_params_are_untouched() {
        let d0 = json!({"width": 64, "objects": [{"name": "=A1.K2", "mat": "preset:brushed_steel", "shader": "g=noise(pos*6)"}]});
        let mut d = d0.clone();
        apply(&mut d).unwrap();
        assert_eq!(d, d0);
        // with params, props stay text
        let mut d = json!({"params": {"R": 1}, "objects": [{"name": "a", "loc": ["=R", 0, 0], "props": {"tag": "=A1.K2", "psets": {"x": "=R"}}}]});
        apply(&mut d).unwrap();
        assert_eq!(d["objects"][0]["loc"][0], json!(1));
        assert_eq!(d["objects"][0]["props"]["tag"], json!("=A1.K2"));
        assert_eq!(d["objects"][0]["props"]["psets"]["x"], json!("=R"));
    }

    #[test]
    fn a_parametric_scene_deserializes() {
        let mut d = json!({"width": 64, "height": 64, "params": {"R": 0.25, "N": 12},
            "objects": [{"name": "c", "kind": "mesh", "mesh": {"prim": "cyl", "r": "=R", "h": "=R*4", "v": "=N"}, "mat": "m"}]});
        prepare(&mut d, None).unwrap();
        let sc: crate::scene::Scene = serde_json::from_value(d).unwrap();
        assert_eq!(sc.objects.len(), 1);
    }

    #[test]
    fn extract_mutate_and_reevaluate_params() {
        let mut doc = json!({
            "width": 64,
            "height": 64,
            "params": {
                "R": 0.25,
                "SEGS": 16,
                "SIZE": [1.0, 2.0, 0.5],
                "DIAM": "=R * 2.0",
                "LABEL": "wheel"
            },
            "objects": []
        });
        let entries = extract_params(&doc);
        assert_eq!(entries.len(), 5);
        assert!(matches!(
            entries.iter().find(|e| e.name == "R").unwrap().kind,
            ParamKind::Scalar { value, is_int: false } if (value - 0.25).abs() < 1e-9
        ));
        assert!(matches!(
            entries.iter().find(|e| e.name == "SEGS").unwrap().kind,
            ParamKind::Scalar { value, is_int: true } if (value - 16.0).abs() < 1e-9
        ));
        assert!(matches!(
            entries.iter().find(|e| e.name == "SIZE").unwrap().kind,
            ParamKind::Vec { ref values } if values == &[1.0, 2.0, 0.5]
        ));
        assert!(matches!(
            entries.iter().find(|e| e.name == "DIAM").unwrap().kind,
            ParamKind::Formula { ref expr, evaluated: Some(ref v), error: None }
            if expr == "=R * 2.0" && (v.as_f64().unwrap() - 0.5).abs() < 1e-9
        ));
        assert!(matches!(
            entries.iter().find(|e| e.name == "LABEL").unwrap().kind,
            ParamKind::Other(ref v) if v == &json!("wheel")
        ));

        // Mutate R and verify formula DIAM re-evaluates automatically
        assert!(set_param_scalar(&mut doc, "R", 0.75, false));
        assert!(set_param_scalar(&mut doc, "SEGS", 24.4, true));
        assert!(set_param_vec_elem(&mut doc, "SIZE", 1, 3.5));

        let entries2 = extract_params(&doc);
        assert!(matches!(
            entries2.iter().find(|e| e.name == "DIAM").unwrap().kind,
            ParamKind::Formula { evaluated: Some(ref v), error: None, .. }
            if (v.as_f64().unwrap() - 1.5).abs() < 1e-9
        ));
        assert_eq!(doc["params"]["SEGS"], json!(24));
        assert_eq!(doc["params"]["SIZE"][1], json!(3.5));
    }
}
