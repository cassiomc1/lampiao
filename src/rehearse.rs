//! Rehearsed scene edits: dry run → confirmation token → apply → read back.
//!
//! `edit-scene --dry-run` applies the patch in memory, validates it and returns the diff plus a `token` that
//! binds the exact scene bytes, the patch and the output path. `edit-scene --confirm <token>` writes only when
//! the token still matches (nothing changed since the rehearsal), then reads the file back and checks that what
//! landed on disk is the scene that was rehearsed. `--identity` is the identity guard: a map from object name to
//! the fingerprint (or `props.guid`) the caller believes it is editing; the whole edit is refused, writing
//! nothing, when any named object is missing or is no longer that object.
//!
//! `LAMPIAO_REQUIRE_REHEARSAL=1` makes every `edit-scene` write require a `--confirm` token.

use anyhow::{bail, Result};
use serde_json::{json, Map, Value};

/// Short content fingerprint of one object (16 hex chars of SHA-256 of its JSON).
pub fn fingerprint(obj: &Value) -> String {
    let s = serde_json::to_string(obj).unwrap_or_default();
    crate::sha256::hex(s.as_bytes())[..16].to_string()
}

/// Token binding the scene bytes, the patch and the destination.
pub fn token(scene_text: &str, patch: &Value, out: &str) -> String {
    let p = serde_json::to_string(patch).unwrap_or_default();
    let mut buf = Vec::with_capacity(scene_text.len() + p.len() + out.len() + 2);
    buf.extend_from_slice(scene_text.as_bytes());
    buf.push(0);
    buf.extend_from_slice(p.as_bytes());
    buf.push(0);
    buf.extend_from_slice(out.as_bytes());
    crate::sha256::hex(&buf)[..20].to_string()
}

fn objects_by_name(scene: &Value) -> Vec<(String, &Value)> {
    scene
        .get("objects")
        .and_then(|o| o.as_array())
        .map(|a| {
            a.iter()
                .enumerate()
                .map(|(i, o)| (o.get("name").and_then(|n| n.as_str()).map(String::from).unwrap_or_else(|| format!("#{i}")), o))
                .collect()
        })
        .unwrap_or_default()
}

fn guid_of(o: &Value) -> Option<&str> {
    o.get("props").and_then(|p| p.get("guid")).and_then(|g| g.as_str())
}

/// Identity of the objects an edit touches (changed or removed in `diff`): `{name: {"fp", "guid"?, "index"}}`.
pub fn touched_identity(before: &Value, diff: &Value) -> Value {
    let mut names: Vec<String> = Vec::new();
    if let Some(a) = diff.get("objects_changed").and_then(|c| c.as_array()) {
        names.extend(a.iter().filter_map(|c| c.get("name").and_then(|n| n.as_str()).map(String::from)));
    }
    if let Some(a) = diff.get("objects_removed").and_then(|c| c.as_array()) {
        names.extend(a.iter().filter_map(|c| c.as_str().map(String::from)));
    }
    let objs = objects_by_name(before);
    let mut out = Map::new();
    for n in names {
        if let Some((i, (_, o))) = objs.iter().enumerate().find(|(_, (k, _))| *k == n) {
            let mut e = json!({"fp": fingerprint(o), "index": i});
            if let Some(g) = guid_of(o) {
                e["guid"] = json!(g);
            }
            out.insert(n, e);
        }
    }
    Value::Object(out)
}

/// Identity guard: every `name → expected` pair must name an existing object whose fingerprint or `props.guid`
/// equals `expected` (a string, or `{"fp": ..}` / `{"guid": ..}` as `touched_identity` returns it).
pub fn check_identity(before: &Value, identity: &Value) -> Result<()> {
    let Some(map) = identity.as_object() else { bail!("--identity must be a JSON object {{name: fingerprint|guid}}") };
    let objs = objects_by_name(before);
    let mut bad = Vec::new();
    for (name, want) in map {
        let wants: Vec<&str> = match want {
            Value::String(s) => vec![s.as_str()],
            Value::Object(o) => ["fp", "guid"].iter().filter_map(|k| o.get(*k).and_then(|v| v.as_str())).collect(),
            _ => vec![],
        };
        match objs.iter().find(|(k, _)| k == name) {
            None => bad.push(json!({"object": name, "problem": "missing"})),
            Some((_, o)) => {
                let fp = fingerprint(o);
                let guid = guid_of(o);
                if wants.is_empty() || !wants.iter().all(|w| *w == fp || Some(*w) == guid) {
                    bad.push(json!({"object": name, "problem": "changed", "expected": want, "actual_fp": fp, "actual_guid": guid}));
                }
            }
        }
    }
    if !bad.is_empty() {
        bail!(
            "{}",
            json!({"ev": "identity_mismatch", "objects": bad, "wrote": false,
                   "fix": "Re-read the scene (inspect or edit-scene --dry-run) and rehearse the edit again."})
        );
    }
    Ok(())
}

/// Reads the written scene back and checks it is the rehearsed one.
pub fn read_back(path: &str, expected: &Value) -> Result<Value> {
    let txt = std::fs::read_to_string(path)?;
    let got: Value = serde_json::from_str(&txt)?;
    let _: crate::scene::Scene = crate::scene::from_value(got.clone(), None).map_err(|e| anyhow::anyhow!("read back: {e:#}"))?;
    if &got != expected {
        bail!("read back: {path} does not hold the rehearsed scene (another process wrote it?)");
    }
    let n = got.get("objects").and_then(|o| o.as_array()).map(|a| a.len()).unwrap_or(0);
    Ok(json!({"ok": true, "objects": n, "sha256": crate::sha256::hex(txt.as_bytes())[..16].to_string()}))
}

pub fn rehearsal_required() -> bool {
    matches!(std::env::var("LAMPIAO_REQUIRE_REHEARSAL").as_deref(), Ok("1") | Ok("true") | Ok("yes"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_binds_scene_patch_and_out() {
        let p = json!({"a": 1});
        let t = token("{}", &p, "o.json");
        assert_eq!(t, token("{}", &p, "o.json"));
        assert_ne!(t, token("{ }", &p, "o.json"));
        assert_ne!(t, token("{}", &json!({"a": 2}), "o.json"));
        assert_ne!(t, token("{}", &p, "x.json"));
    }

    #[test]
    fn identity_guard_refuses_changed_or_missing_objects() {
        let sc = json!({"objects": [{"name": "Wall", "kind": "empty", "props": {"guid": "2O2Fr$t4X7Zf8NOew3FLOH"}}]});
        let fp = fingerprint(&sc["objects"][0]);
        check_identity(&sc, &json!({"Wall": fp})).unwrap();
        check_identity(&sc, &json!({"Wall": "2O2Fr$t4X7Zf8NOew3FLOH"})).unwrap();
        check_identity(&sc, &json!({"Wall": {"fp": fp, "guid": "2O2Fr$t4X7Zf8NOew3FLOH"}})).unwrap();
        let e = check_identity(&sc, &json!({"Wall": "0000000000000000"})).unwrap_err().to_string();
        assert!(e.contains("identity_mismatch") && e.contains("changed"), "{e}");
        let e = check_identity(&sc, &json!({"Door": fp})).unwrap_err().to_string();
        assert!(e.contains("missing"), "{e}");
    }

    #[test]
    fn touched_identity_lists_changed_and_removed() {
        let sc = json!({"objects": [{"name": "A"}, {"name": "B"}, {"name": "C"}]});
        let diff = json!({"objects_changed": [{"name": "A", "fields": ["loc"]}], "objects_removed": ["C"], "objects_added": []});
        let id = touched_identity(&sc, &diff);
        assert_eq!(id["A"]["index"], 0);
        assert_eq!(id["C"]["index"], 2);
        assert!(id.get("B").is_none());
    }
}
