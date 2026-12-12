//! GeoFunc programs as meshes: `{"prim": "geofunc", "path": "skateboard.py", "params": {"RADIUS": 0.08}}`.
//!
//! GeoFunc (Code-Any-Shape, `pip install geofunc`, Apache-2.0) is a functional geometry language in Python: a
//! program defines `geometry()` from `gf.*` words, and the `geofunc` runtime runs it in Blender 5.0.1 (one
//! thread, sandboxed, Linux x86-64 only) into a GLB. Lampião does not run the program itself: it calls that runtime
//! once per program text and caches the GLB, so the scene, `compare`, `export` and the rest read an ordinary mesh.
//!
//! `params` overrides the program's module-level constants (`RADIUS = .054` → `RADIUS = 0.08`) before it runs,
//! which is how a GeoFunc program is meant to be edited: a number changes, the shape follows. Only a constant
//! assigned on one line at the start of a line can be overridden; anything else is an error that names it.
//!
//! The runtime is `geofunc` on `PATH`, or the command in `LAMPIAO_GEOFUNC`; it runs with `--permissive` (the
//! namespace Code-Any-Shape's predictions are evaluated in; a conforming program gives the same mesh under both).
//! The cache lives in `<tmp>/lampiao_geofunc_cache/<stem>_<hash>/`, keyed by the program text after the
//! overrides; the program keeps its file name there, because the runtime seeds random draws with it.

use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The runtime command (`LAMPIAO_GEOFUNC`, else `geofunc`).
pub fn runtime() -> String {
    std::env::var("LAMPIAO_GEOFUNC").ok().filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "geofunc".into())
}

fn valid_name(n: &str) -> bool {
    let mut c = n.chars();
    matches!(c.next(), Some(ch) if ch == '_' || ch.is_ascii_alphabetic()) && c.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

/// A JSON value as a Python literal: numbers, booleans, null, strings and arrays (as tuples, like GeoFunc's own
/// constants: `SIZE = (1, .6, .1)`).
pub fn py_literal(v: &Value) -> Result<String> {
    Ok(match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else {
                let f = n.as_f64().context("number out of range")?;
                ensure!(f.is_finite(), "{f}: not a finite number");
                format!("{f:?}")
            }
        }
        // a JSON string literal is a valid Python string literal
        Value::String(_) => serde_json::to_string(v)?,
        Value::Array(a) => {
            let items = a.iter().map(py_literal).collect::<Result<Vec<_>>>()?;
            if items.len() == 1 { format!("({},)", items[0]) } else { format!("({})", items.join(", ")) }
        }
        Value::Object(_) => bail!("an object cannot be a GeoFunc constant"),
    })
}

/// Brackets still open at the end of `line` (strings and comments skipped, roughly as Python reads them).
fn open_brackets(line: &str) -> i32 {
    let mut depth = 0;
    let mut quote: Option<char> = None;
    let mut esc = false;
    for ch in line.chars() {
        if let Some(q) = quote {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '#' => break,
            '\'' | '"' => quote = Some(ch),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
    }
    depth
}

/// The program with its module-level constants replaced by `params`.
pub fn override_constants(src: &str, params: &Map<String, Value>) -> Result<String> {
    let mut lines: Vec<String> = src.lines().map(str::to_string).collect();
    for (name, v) in params {
        ensure!(valid_name(name), "params: \"{name}\" is not a Python name");
        let lit = py_literal(v).with_context(|| format!("params.{name}"))?;
        let mut hit = None;
        for (k, l) in lines.iter().enumerate() {
            let Some(rest) = l.strip_prefix(name.as_str()) else { continue };
            let rest = rest.trim_start();
            if rest.starts_with('=') && !rest.starts_with("==") {
                ensure!(hit.is_none(), "params.{name}: the program assigns {name} more than once at module level");
                ensure!(
                    open_brackets(l) == 0 && !l.trim_end().ends_with('\\'),
                    "params.{name}: line {} continues on the next line; only one-line constants can be overridden",
                    k + 1
                );
                hit = Some(k);
            }
        }
        let k = hit.with_context(|| format!("params.{name}: the program has no module-level constant {name} (a line starting \"{name} = \")"))?;
        lines[k] = format!("{name} = {lit}");
    }
    let mut out = lines.join("\n");
    out.push('\n');
    Ok(out)
}

/// Builds the program at `py` (with `params` overrides) into a cached GLB and returns its path.
pub fn build(py: &Path, params: &Map<String, Value>) -> Result<PathBuf> {
    build_with(&runtime(), py, params)
}

/// `build` with an explicit runtime command.
pub fn build_with(rt: &str, py: &Path, params: &Map<String, Value>) -> Result<PathBuf> {
    let src = std::fs::read_to_string(py).with_context(|| format!("geofunc: reading {}", py.display()))?;
    ensure!(src.contains("def geometry"), "geofunc: {} defines no geometry() function, so it is not a GeoFunc program", py.display());
    let text = override_constants(&src, params).with_context(|| format!("geofunc: {}", py.display()))?;
    let rt = rt.to_string();
    let stem = py.file_stem().and_then(|s| s.to_str()).unwrap_or("program").to_string();
    let key = crate::sha256::hex(format!("{text}\u{0}{rt}\u{0}{}", env!("CARGO_PKG_VERSION")).as_bytes());
    let dir = std::env::temp_dir().join("lampiao_geofunc_cache").join(format!("{stem}_{}", &key[..12]));
    let glb = dir.join(format!("{stem}.glb"));
    if glb.exists() {
        return Ok(glb);
    }
    let tmp = dir.with_extension("tmp");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let prog = tmp.join(format!("{stem}.py"));
    std::fs::write(&prog, &text)?;
    let out_glb = tmp.join(format!("{stem}.glb"));
    let res = Command::new(&rt)
        .arg("run")
        .arg(&prog)
        .arg("-o")
        .arg(&out_glb)
        .args(["--json", "--permissive"])
        .output();
    let res = match res {
        Ok(r) => r,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp);
            bail!(
                "geofunc: cannot start \"{rt}\" ({e}). GeoFunc programs need the geofunc runtime (pip install geofunc) and \
                 Blender 5.0.1 on Linux x86-64 (GEOFUNC_BLENDER); set LAMPIAO_GEOFUNC to its command. Or build the GLB \
                 elsewhere (geofunc run {} -o x.glb, or the Code-Any-Shape demo) and use {{\"prim\": \"glb\", \"path\": \"x.glb\"}}",
                py.display()
            )
        }
    };
    let stdout = String::from_utf8_lossy(&res.stdout);
    let status: Value = stdout.lines().rev().find_map(|l| serde_json::from_str::<Value>(l.trim()).ok().filter(Value::is_object))
        .or_else(|| serde_json::from_str(stdout.trim()).ok())
        .unwrap_or(Value::Null);
    let ok = status.get("ok").and_then(Value::as_bool).unwrap_or(res.status.success());
    if !ok || !out_glb.exists() {
        let _ = std::fs::remove_dir_all(&tmp);
        let why = status
            .get("error")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| String::from_utf8_lossy(&res.stderr).lines().rev().take(6).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(" | "));
        let note = status.get("note").and_then(Value::as_str).map(|n| format!(" ({n})")).unwrap_or_default();
        bail!("geofunc: {} did not build a mesh: {why}{note}", py.display());
    }
    std::fs::write(tmp.join("status.json"), serde_json::to_string_pretty(&status)?)?;
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::rename(&tmp, &dir)?;
    let brief: Map<String, Value> = ["ok", "n_verts", "n_faces", "dt"]
        .iter()
        .filter_map(|k| status.get(*k).filter(|v| !v.is_null()).map(|v| (k.to_string(), v.clone())))
        .collect();
    eprintln!("{}", json!({"ev": "geofunc", "source": py, "params": params, "cache": dir, "status": brief}));
    Ok(glb)
}

/// Replaces every `{"prim": "geofunc", ...}` in a scene document with `{"prim": "glb", "path": <cached GLB>}`,
/// paths relative to `base`.
pub fn resolve_in(v: &mut Value, base: &Path) -> Result<()> {
    resolve_with(v, base, &runtime())
}

fn resolve_with(v: &mut Value, base: &Path, rt: &str) -> Result<()> {
    match v {
        Value::Object(o) => {
            if o.get("prim").and_then(Value::as_str) == Some("geometry_script") {
                *v = crate::geometry_script::resolve_obj(o, base)?;
                return Ok(());
            }
            if o.get("prim").and_then(Value::as_str) == Some("geofunc") {
                let path = o.get("path").and_then(Value::as_str).context("prim geofunc: missing \"path\" (the program, .py)")?;
                let p = base.join(path);
                let params = match o.get("params") {
                    None | Some(Value::Null) => Map::new(),
                    Some(Value::Object(m)) => m.clone(),
                    Some(_) => bail!("prim geofunc: \"params\" must be an object of constants"),
                };
                for k in o.keys() {
                    ensure!(matches!(k.as_str(), "prim" | "path" | "params"), "prim geofunc: unknown field \"{k}\" (path, params)");
                }
                let glb = build_with(rt, &p, &params)?;
                *v = json!({"prim": "glb", "path": glb.to_string_lossy()});
                return Ok(());
            }
            for x in o.values_mut() {
                resolve_with(x, base, rt)?;
            }
        }
        Value::Array(a) => {
            for x in a {
                resolve_with(x, base, rt)?;
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SKATE: &str = "LENGTH = 1.02\nWIDTH = .372\nRADIUS = .054\nSIZE = (1, .6, .1)\nDECK_RIBS = 3\n\ndef geometry():\n    r = RADIUS\n    return gf.box((LENGTH, WIDTH, r))\n";

    fn m(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn constants_are_overridden_in_place() {
        let out = override_constants(SKATE, &m(json!({"RADIUS": 0.08, "DECK_RIBS": 5, "SIZE": [1, 0.5, 0.2]}))).unwrap();
        assert!(out.contains("\nRADIUS = 0.08\n"), "{out}");
        assert!(out.contains("\nDECK_RIBS = 5\n"));
        assert!(out.contains("\nSIZE = (1, 0.5, 0.2)\n"));
        // the body that reads RADIUS is untouched
        assert!(out.contains("    r = RADIUS\n"));
        assert_eq!(out.lines().count(), SKATE.lines().count());
    }

    #[test]
    fn unknown_or_multiline_constants_are_errors() {
        let e = override_constants(SKATE, &m(json!({"WHEELS": 4}))).unwrap_err().to_string();
        assert!(e.contains("no module-level constant WHEELS"), "{e}");
        let src = "PTS = [\n  (0, 0),\n]\ndef geometry():\n    return gf.box((1, 1, 1))\n";
        let e = override_constants(src, &m(json!({"PTS": [[1, 2]]}))).unwrap_err().to_string();
        assert!(e.contains("continues on the next line"), "{e}");
        assert!(override_constants(SKATE, &m(json!({"1X": 2}))).is_err());
        // an indented assignment (inside geometry()) is not a module constant
        let e = override_constants(SKATE, &m(json!({"r": 1}))).unwrap_err().to_string();
        assert!(e.contains("no module-level constant r"), "{e}");
    }

    #[test]
    fn python_literals() {
        assert_eq!(py_literal(&json!(true)).unwrap(), "True");
        assert_eq!(py_literal(&json!(null)).unwrap(), "None");
        assert_eq!(py_literal(&json!(0.5)).unwrap(), "0.5");
        assert_eq!(py_literal(&json!(3)).unwrap(), "3");
        assert_eq!(py_literal(&json!([2])).unwrap(), "(2,)");
        assert_eq!(py_literal(&json!("a\"b")).unwrap(), "\"a\\\"b\"");
        assert!(py_literal(&json!({"x": 1})).is_err());
    }

    #[test]
    fn open_brackets_skip_strings_and_comments() {
        assert_eq!(open_brackets("X = (1, 2)"), 0);
        assert_eq!(open_brackets("X = [  # ("), 1);
        assert_eq!(open_brackets("S = \"(\""), 0);
    }

    #[test]
    fn a_missing_runtime_says_how_to_get_one() {
        let dir = std::env::temp_dir().join(format!("lampiao_geofunc_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("unique_program_for_missing_runtime_test.py");
        std::fs::write(&p, format!("{SKATE}# {}\n", std::process::id())).unwrap();
        let e = build_with("/nonexistent/geofunc-for-lampiao-test", &p, &Map::new()).unwrap_err().to_string();
        assert!(e.contains("pip install geofunc") && e.contains("prim\": \"glb"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A stand-in runtime (a shell script) that writes a real GLB: the scene path from `prim: "geofunc"` to the
    /// cached file, the constant override, the cache hit and a failing program.
    #[cfg(unix)]
    #[test]
    fn a_scene_prim_is_built_once_and_cached() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("lampiao_geofunc_stub_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // a one-triangle glTF (JSON with an embedded buffer: no GPU, no exporter)
        let glb = dir.join("ref.gltf");
        std::fs::write(&glb, r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],"bufferViews":[{"buffer":0,"byteLength":36}],"buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}]}"#).unwrap();
        // the stub: run <py> -o <glb> --json --permissive; fails when the program says so; logs every run
        let stub = dir.join("geofunc.sh");
        std::fs::write(&stub, format!(
            "#!/bin/sh\necho run >> {log}\nif grep -q FAIL \"$2\"; then echo '{{\"ok\": false, \"error\": \"NameError: FAIL\"}}'; exit 1; fi\n\
             grep -q '^R = 0.25$' \"$2\" || exit 3\ncp {glb} \"$4\"\necho '{{\"ok\": true, \"n_verts\": 24}}'\n",
            log = dir.join("runs.log").display(), glb = glb.display())).unwrap();
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
        let tag = format!("{}_{}", std::process::id(), dir.display().to_string().len());
        std::fs::write(dir.join("part.py"), format!("R = .1  # {tag}\n\ndef geometry():\n    return gf.box((R, R, R))\n")).unwrap();
        let mut doc = json!({"objects": [{"name": "p", "kind": "mesh", "mesh": {"prim": "geofunc", "path": "part.py", "params": {"R": 0.25}}}]});
        let mut doc2 = doc.clone();
        resolve_with(&mut doc, &dir, stub.to_str().unwrap()).unwrap();
        assert_eq!(doc["objects"][0]["mesh"]["prim"], "glb");
        let built = doc["objects"][0]["mesh"]["path"].as_str().unwrap().to_string();
        assert!(Path::new(&built).exists());
        // the cached program carries the override; the second read does not run the runtime again
        let cached_py = Path::new(&built).with_extension("py");
        assert!(std::fs::read_to_string(&cached_py).unwrap().starts_with("R = 0.25\n"));
        resolve_with(&mut doc2, &dir, stub.to_str().unwrap()).unwrap();
        assert_eq!(doc2, doc);
        assert_eq!(std::fs::read_to_string(dir.join("runs.log")).unwrap().lines().count(), 1);
        // the GLB reads back as a prim: "glb" mesh
        let im = crate::import::load(&built, crate::import::Fmt::Glb, crate::import::Up::Z).unwrap();
        let tris: usize = (0..im.mesh.faces.len()).map(|f| im.mesh.triangulate_face(f).len()).sum();
        assert_eq!(tris, 1);
        // a failing program reports the runtime's error
        std::fs::write(dir.join("bad.py"), format!("R = .1  # FAIL {tag}\ndef geometry():\n    return gf.box((R, R, R))\n")).unwrap();
        let e = build_with(stub.to_str().unwrap(), &dir.join("bad.py"), &Map::new()).unwrap_err().to_string();
        assert!(e.contains("NameError: FAIL"), "{e}");
        let _ = std::fs::remove_dir_all(Path::new(&built).parent().unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
