//! CAD/BIM import (`lampiao import`) and the cached conversion that lets every command open `.ifc`, `.ifczip`,
//! `.step`/`.stp`, `.iges`/`.igs` and `.brep` directly (as `render` already does with `.blend`).
//!
//! IFC: the pure-Rust reader (`ifc.rs`) always supplies the metadata. Geometry comes from IfcOpenShell's
//! `IfcConvert` when it is installed (`--engine auto`, the default, or `ifcconvert`; exact B-reps with openings
//! cut) and from the native reader otherwise (`--engine native`). The objects are joined by GUID
//! (`IfcConvert --use-element-guids`).
//!
//! STEP/IGES/BREP: FreeCAD's command-line interpreter (`FreeCADCmd`/`freecadcmd`, or `FREECAD_BIN`) runs
//! `py/lampiao_freecad.py`, which tessellates every solid with its label and color.
//!
//! Converted scenes are cached under the system temp dir, keyed by the file's path, size, modification time
//! and the engine, like the `.blend` bridge.

use crate::ifc::{self, Soup};
use anyhow::{bail, Context, Result};
use glam::DVec3;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const CAD_EXTS: &[&str] = &["ifc", "ifczip", "step", "stp", "iges", "igs", "brep"];

fn ext_of(p: &str) -> String {
    Path::new(p).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

pub fn is_cad(p: &str) -> bool {
    CAD_EXTS.contains(&ext_of(p).as_str())
}

/// First executable found on PATH among `names` (or the env override).
fn find_tool(env: &str, names: &[&str]) -> Option<PathBuf> {
    if let Some(v) = std::env::var_os(env).filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(v));
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for n in names {
            let c = dir.join(n);
            if c.is_file() {
                return Some(c);
            }
        }
    }
    for n in names {
        for extra in ["/Applications/FreeCAD.app/Contents/Resources/bin", "/usr/local/bin", "/opt/homebrew/bin"] {
            let c = Path::new(extra).join(n);
            if c.is_file() {
                return Some(c);
            }
        }
    }
    None
}

pub fn ifcconvert_bin() -> Option<PathBuf> {
    find_tool("IFCCONVERT_BIN", &["IfcConvert", "ifcconvert", "IfcConvert.exe"])
}

pub fn freecad_bin() -> Option<PathBuf> {
    find_tool("FREECAD_BIN", &["FreeCADCmd", "freecadcmd", "FreeCADCmd.exe"])
}

/// Reads the `.ifc` entry of an `.ifczip` (stored or deflated).
fn unzip_ifc(bytes: &[u8]) -> Result<String> {
    let mut i = 0;
    while i + 30 <= bytes.len() && bytes[i..i + 4] == [0x50, 0x4b, 0x03, 0x04] {
        let u16_at = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]) as usize;
        let u32_at = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as usize;
        let (method, csize, nlen, xlen) = (u16_at(i + 8), u32_at(i + 18), u16_at(i + 26), u16_at(i + 28));
        let flags = u16_at(i + 6);
        let name = String::from_utf8_lossy(&bytes[i + 30..i + 30 + nlen]).to_string();
        let start = i + 30 + nlen + xlen;
        anyhow::ensure!(flags & 8 == 0 || csize > 0, "ifczip: streamed entries without sizes are not supported");
        let data = bytes.get(start..start + csize).context("ifczip: truncated")?;
        if name.to_ascii_lowercase().ends_with(".ifc") {
            let raw = match method {
                0 => data.to_vec(),
                8 => {
                    use std::io::Read;
                    let mut out = Vec::new();
                    flate2::read::DeflateDecoder::new(data).read_to_end(&mut out)?;
                    out
                }
                m => bail!("ifczip: compression method {m} is not supported"),
            };
            return Ok(String::from_utf8_lossy(&raw).into_owned());
        }
        i = start + csize;
    }
    bail!("ifczip: no .ifc entry found")
}

fn read_ifc_text(path: &str) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {path}"))?;
    if ext_of(path) == "ifczip" || bytes.starts_with(b"PK\x03\x04") {
        unzip_ifc(&bytes)
    } else {
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// OBJ written by IfcConvert, split by group/object name (the element GUID with `--use-element-guids`).
pub fn obj_groups(text: &str) -> HashMap<String, Soup> {
    let mut v: Vec<DVec3> = Vec::new();
    let mut out: HashMap<String, Soup> = HashMap::new();
    let mut cur = String::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let c: Vec<f64> = it.take(3).filter_map(|x| x.parse().ok()).collect();
                if c.len() == 3 {
                    v.push(DVec3::new(c[0], c[1], c[2]));
                }
            }
            Some("g") | Some("o") => cur = it.collect::<Vec<_>>().join(" "),
            Some("f") => {
                let idx: Vec<usize> = it
                    .filter_map(|t| t.split('/').next()?.parse::<i64>().ok())
                    .map(|k| if k < 0 { (v.len() as i64 + k) as usize } else { (k - 1) as usize })
                    .collect();
                let s = out.entry(cur.clone()).or_default();
                for k in 1..idx.len().saturating_sub(1) {
                    if let (Some(a), Some(b), Some(c)) = (v.get(idx[0]), v.get(idx[k]), v.get(idx[k + 1])) {
                        let n = s.pos.len() as u32;
                        s.pos.extend([*a, *b, *c]);
                        s.tris.push([n, n + 1, n + 2]);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn run_ifcconvert(bin: &Path, ifc_path: &str, work: &Path) -> Result<HashMap<String, Soup>> {
    let obj = work.join("ifcconvert.obj");
    let st = Command::new(bin)
        .args(["-y", "-q", "--use-element-guids", ifc_path])
        .arg(&obj)
        .status()
        .with_context(|| format!("running {}", bin.display()))?;
    anyhow::ensure!(st.success(), "IfcConvert failed on {ifc_path}");
    Ok(obj_groups(&std::fs::read_to_string(&obj)?))
}

/// Converts an IFC file into a scene folder. Returns the import report.
pub fn import_ifc(path: &str, out_dir: &Path, engine: &str, spaces: bool) -> Result<Value> {
    let text = read_ifc_text(path)?;
    let model = ifc::read(&text, &ifc::Opts { spaces, openings: false })?;
    std::fs::create_dir_all(out_dir)?;
    let mut used = "native";
    let mut extra = HashMap::new();
    let want_ic = matches!(engine, "auto" | "ifcconvert");
    if want_ic {
        match ifcconvert_bin() {
            Some(bin) => {
                // IfcConvert needs a plain .ifc on disk
                let src = if ext_of(path) == "ifczip" {
                    let p = out_dir.join("source.ifc");
                    std::fs::write(&p, &text)?;
                    p.to_string_lossy().into_owned()
                } else {
                    path.to_string()
                };
                extra = run_ifcconvert(&bin, &src, out_dir)?;
                used = "ifcconvert";
            }
            None if engine == "ifcconvert" => bail!(
                "IfcConvert not found. Fix: install IfcOpenShell's IfcConvert (https://docs.ifcopenshell.org/ifcconvert/installation.html) and put it on PATH, or set IFCCONVERT_BIN"
            ),
            None => {}
        }
    }
    let mut rep = ifc::write_scene(&model, out_dir, &extra)?;
    rep["engine"] = json!(used);
    rep["source"] = json!(path);
    if used == "native" && model.openings > 0 {
        rep["hint"] = json!("openings are not cut by the native reader; install IfcConvert (IfcOpenShell) for exact geometry");
    }
    Ok(rep)
}

/// Converts a STEP/IGES/BREP file through FreeCAD.
pub fn import_step(path: &str, out_dir: &Path) -> Result<Value> {
    let bin = freecad_bin().context(
        "FreeCAD not found. Fix: install FreeCAD (https://www.freecad.org) and put FreeCADCmd/freecadcmd on PATH, or set FREECAD_BIN",
    )?;
    let script = locate_script("py/lampiao_freecad.py")?;
    std::fs::create_dir_all(out_dir)?;
    let parts_dir = out_dir.join("parts");
    std::fs::create_dir_all(&parts_dir)?;
    let abs = std::fs::canonicalize(path).with_context(|| format!("opening {path}"))?;
    let st = Command::new(&bin)
        .arg(&script)
        .env("LAMPIAO_IN", &abs)
        .env("LAMPIAO_OUT", &parts_dir)
        .status()
        .with_context(|| format!("running {}", bin.display()))?;
    anyhow::ensure!(st.success(), "FreeCAD bridge failed on {path}");
    let list: Value = serde_json::from_str(&std::fs::read_to_string(parts_dir.join("parts.json")).context("FreeCAD bridge wrote no parts.json")?)?;
    let mut parts = Vec::new();
    for p in list["parts"].as_array().into_iter().flatten() {
        let file = parts_dir.join(p["file"].as_str().unwrap_or(""));
        let soup = read_tri(&file).with_context(|| format!("reading {}", file.display()))?;
        let rgb = p["color"].as_array().map(|c| [c[0].as_f64().unwrap_or(0.8) as f32, c[1].as_f64().unwrap_or(0.8) as f32, c[2].as_f64().unwrap_or(0.8) as f32]);
        let props = json!({"name": p["name"], "source_format": ext_of(path), "step_label": p["label"], "volume_m3": p["volume_m3"]});
        parts.push((p["name"].as_str().unwrap_or("part").to_string(), props, rgb, soup));
    }
    let model = ifc::model_from_parts(&format!("{} via FreeCAD", ext_of(path).to_ascii_uppercase()), parts);
    let mut rep = ifc::write_scene(&model, out_dir, &HashMap::new())?;
    rep["engine"] = json!("freecad");
    rep["source"] = json!(path);
    Ok(rep)
}

/// `.tri` part written by the FreeCAD bridge: u32 nv, u32 nt, nv×f32×3 (mm), nt×u32×3.
fn read_tri(p: &Path) -> Result<Soup> {
    let b = std::fs::read(p)?;
    anyhow::ensure!(b.len() >= 8, "short file");
    let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let f = |o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as f64;
    let (nv, nt) = (u(0) as usize, u(4) as usize);
    anyhow::ensure!(b.len() >= 8 + nv * 12 + nt * 12, "size does not match");
    let mut s = Soup::default();
    for k in 0..nv {
        let o = 8 + k * 12;
        s.pos.push(DVec3::new(f(o), f(o + 4), f(o + 8)) * 1e-3);
    }
    let o = 8 + nv * 12;
    for k in 0..nt {
        let t = [u(o + k * 12), u(o + k * 12 + 4), u(o + k * 12 + 8)];
        if t.iter().all(|&i| (i as usize) < nv) {
            s.tris.push(t);
        }
    }
    Ok(s)
}

fn locate_script(rel: &str) -> Result<PathBuf> {
    let mut cands = vec![PathBuf::from(rel)];
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            cands.push(anc.join(rel));
        }
    }
    cands.push(Path::new(env!("CARGO_MANIFEST_DIR")).join(rel));
    cands.into_iter().find(|c| c.is_file()).and_then(|c| std::fs::canonicalize(c).ok()).with_context(|| format!("{rel} not found next to the lampiao binary or in the workspace"))
}

pub fn import_any(path: &str, out_dir: &Path, engine: &str, spaces: bool) -> Result<Value> {
    match ext_of(path).as_str() {
        "ifc" | "ifczip" => import_ifc(path, out_dir, engine, spaces),
        "step" | "stp" | "iges" | "igs" | "brep" => import_step(path, out_dir),
        e => bail!("import: unsupported extension .{e} (use .ifc, .ifczip, .step/.stp, .iges/.igs, .brep)"),
    }
}

/// Resolves a CAD/BIM or `.blend` input to a cached scene: `(scene.json, frames.jsonl)`. Other paths pass through.
pub fn resolve(path: &str) -> Result<(String, Option<String>)> {
    if !is_cad(path) {
        return crate::agent_ux::resolve_blend_if_needed(path);
    }
    let abs = std::fs::canonicalize(path).with_context(|| format!("opening {path}"))?;
    let md = std::fs::metadata(&abs)?;
    let mtime = md.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
    let engine = std::env::var("LAMPIAO_IFC_ENGINE").unwrap_or_else(|_| "auto".into());
    let tool = if ext_of(path).starts_with("ifc") { ifcconvert_bin().map(|_| "ic").unwrap_or("native") } else { "fc" };
    let key = crate::sha256::hex(format!("{}|{}|{}|{}|{}|{}", abs.display(), md.len(), mtime, engine, tool, env!("CARGO_PKG_VERSION")).as_bytes());
    let stem = abs.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "cad".into());
    let dir = std::env::temp_dir().join("lampiao_cad_cache").join(format!("{stem}_{}", &key[..12]));
    let sc = dir.join("scene.json");
    if !sc.exists() {
        let tmp = dir.with_extension("tmp");
        let _ = std::fs::remove_dir_all(&tmp);
        let rep = import_any(abs.to_str().unwrap_or(path), &tmp, &engine, false)?;
        std::fs::write(tmp.join("import.json"), serde_json::to_string_pretty(&rep)?)?;
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::rename(&tmp, &dir)?;
        eprintln!("{}", json!({"ev": "cad_import", "source": path, "cache": dir, "report": rep}));
    }
    let fr = dir.join("frames.jsonl");
    Ok((sc.to_string_lossy().into_owned(), fr.exists().then(|| fr.to_string_lossy().into_owned())))
}

pub fn run_import_cli(a: &[String]) -> Result<()> {
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    let src = a.get(2).filter(|x| !x.starts_with("--")).context("import: missing <file.ifc|.step|...>")?;
    let out = get("--out").context("import: missing --out <folder>")?;
    let engine = get("--engine").unwrap_or_else(|| "auto".into());
    anyhow::ensure!(matches!(engine.as_str(), "auto" | "native" | "ifcconvert"), "--engine must be auto, native or ifcconvert");
    let rep = import_any(src, Path::new(&out), &engine, a.iter().any(|x| x == "--spaces"))?;
    let mut ev = json!({"ev": "imported", "out": out, "scene": Path::new(&out).join("scene.json"), "frames": Path::new(&out).join("frames.jsonl")});
    ev["report"] = rep;
    println!("{}", serde_json::to_string_pretty(&ev)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obj_groups_split_by_guid() {
        let t = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\ng 1YvctVUKr0kugbFTf53O9L\nf 1 2 3\ng 2YvctVUKr0kugbFTf53O9L\nf 2/1 4/2 3/3\nf -4 -3 -2\n";
        let g = obj_groups(t);
        assert_eq!(g["1YvctVUKr0kugbFTf53O9L"].tris.len(), 1);
        assert_eq!(g["2YvctVUKr0kugbFTf53O9L"].tris.len(), 2);
    }

    #[test]
    fn ifczip_stored_and_deflated() {
        let ifc = "ISO-10303-21;\nDATA;\nENDSEC;";
        let z = crate::export::zip_store(&[("a/model.ifc", ifc.as_bytes())], false);
        assert_eq!(unzip_ifc(&z).unwrap(), ifc);
        // deflated entry
        use std::io::Write;
        let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(ifc.as_bytes()).unwrap();
        let comp = enc.finish().unwrap();
        let mut z2 = z.clone();
        // patch method and sizes of the first local header, then the data
        z2[8] = 8;
        z2[18..22].copy_from_slice(&(comp.len() as u32).to_le_bytes());
        let start = 30 + "a/model.ifc".len();
        let mut rebuilt = z2[..start].to_vec();
        rebuilt.extend_from_slice(&comp);
        assert_eq!(unzip_ifc(&rebuilt).unwrap(), ifc);
    }
}
