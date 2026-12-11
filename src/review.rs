//! Notes pinned to a moment: `review.json` (next to the scene) holds 3D pins `{pos, text, source, status, …}` that
//! `lampiao ui` draws; `clash --pins` writes some, and a note adds the frame and the object it is about, so an agent
//! reading it knows exactly which moment and which thing to change. In the UI: select an object, press C, type.
//! From a shell: `lampiao note scene.json --text "slower here" [--frame 42] [--object ball] [--at x,y,z]`.

use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::path::Path;

/// Appends a note pin to `review.json`; returns how many pins the file now has.
pub fn add_note(path: &Path, pos: [f32; 3], frame: Option<i64>, object: Option<&str>, text: &str) -> Result<usize> {
    let mut pins: Vec<Value> = match std::fs::read_to_string(path) {
        Ok(t) => serde_json::from_str(&t).with_context(|| format!("{}: expected a JSON array of pins", path.display()))?,
        Err(_) => Vec::new(),
    };
    let mut p = json!({"pos": pos, "text": text, "source": "note", "status": "open"});
    if let Some(f) = frame {
        p["frame"] = json!(f);
    }
    if let Some(o) = object {
        p["object"] = json!(o);
    }
    pins.push(p);
    std::fs::write(path, serde_json::to_string_pretty(&pins)?)?;
    Ok(pins.len())
}

pub fn run_note_cli(a: &[String]) -> Result<()> {
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    let sp = a.get(2).filter(|x| !x.starts_with("--")).context("note: missing scene.json")?;
    let text = get("--text").context("note: missing --text")?;
    let frame = get("--frame").map(|s| s.parse::<i64>().with_context(|| format!("--frame {s}"))).transpose()?;
    let object = get("--object");
    let pos = match get("--at") {
        Some(s) => {
            let v: Vec<f32> = s.split(',').map(|x| x.trim().parse::<f32>()).collect::<Result<_, _>>().context("--at x,y,z")?;
            anyhow::ensure!(v.len() == 3, "--at x,y,z");
            [v[0], v[1], v[2]]
        }
        None => {
            // the object's own location, else the origin
            let sc = crate::scene::read(sp)?;
            object.as_deref().and_then(|n| sc.objects.iter().find(|o| o.name == n)).map(|o| o.loc).unwrap_or([0.0; 3])
        }
    };
    let path = Path::new(sp).parent().unwrap_or(Path::new(".")).join("review.json");
    let n = add_note(&path, pos, frame, object.as_deref(), &text)?;
    eprintln!("{}", json!({"ev": "done", "review": path, "pins": n}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notes_append_with_frame_and_object() {
        let dir = std::env::temp_dir().join(format!("lampiao_note_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("review.json");
        std::fs::write(&p, r#"[{"pos": [0, 0, 0], "text": "clash", "source": "clash"}]"#).unwrap();
        assert_eq!(add_note(&p, [1.0, 2.0, 3.0], Some(42), Some("ball"), "slower here").unwrap(), 2);
        let v: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        assert_eq!(v[1]["frame"], 42);
        assert_eq!(v[1]["object"], "ball");
        assert_eq!(v[0]["source"], "clash");
        std::fs::remove_dir_all(&dir).ok();
    }
}
