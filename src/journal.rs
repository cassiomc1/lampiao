//! Call journal of the MCP server (`lampiao mcp`): each `tools/call` writes a start line before it runs and
//! an end line after, in JSON Lines. If the process dies in the middle of a call, the journal still has the start line
//! without the end line, which identifies the call that was running. Arguments are summarized, never copied: keys
//! that look like secrets become "<redacted>", long texts are cut and `run_python` code never goes in.
//!
//! Where it writes: `LAMPIAO_JOURNAL` (a path) or, without it, `~/Library/Logs/lampiao/journal.jsonl` on macOS and
//! `$XDG_STATE_HOME/lampiao/journal.jsonl` (or `~/.local/state`) on other platforms. `LAMPIAO_JOURNAL=0` turns it off.
//! Once the file passes 16 MB it is renamed to `journal.1.jsonl`, replacing the previous one.
//!
//! Write failures never bring a call down: the journal is a record, not a success condition.

use serde_json::{json, Map, Value};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const ROTATE_BYTES: u64 = 16 * 1024 * 1024;
const STR_CHARS: usize = 60;
const MAX_KEYS: usize = 24;
const ERR_CHARS: usize = 200;
const SECRET_WORDS: &[&str] = &["token", "password", "passwd", "secret", "apikey", "api_key", "credential", "authorization"];

static LOCK: Mutex<()> = Mutex::new(());

/// Journal path, or `None` when turned off with `LAMPIAO_JOURNAL=0`.
pub fn path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("LAMPIAO_JOURNAL") {
        if p == "0" {
            return None;
        }
        return Some(PathBuf::from(p));
    }
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    if cfg!(target_os = "macos") {
        return Some(home.join("Library/Logs/lampiao/journal.jsonl"));
    }
    let base = std::env::var_os("XDG_STATE_HOME").map(PathBuf::from).unwrap_or_else(|| home.join(".local/state"));
    Some(base.join("lampiao/journal.jsonl"))
}

/// Seconds since the epoch; duration measurement uses the same clock as `start`/`end`.
pub fn now_secs() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// One argument value summarized for the journal.
fn short(value: &Value) -> Value {
    match value {
        Value::String(s) if s.chars().count() > STR_CHARS => {
            let head: String = s.chars().take(32).collect();
            let tail: String = s.chars().rev().take(20).collect::<Vec<_>>().into_iter().rev().collect();
            json!(format!("{head}...{tail} ({} chars)", s.chars().count()))
        }
        Value::Array(items) if items.len() > 4 => json!(format!("[{} itens]", items.len())),
        Value::Object(map) => json!(format!("{{{}}}", map.keys().take(8).cloned().collect::<Vec<_>>().join(", "))),
        other => other.clone(),
    }
}

/// A call's arguments, summarized: sorted keys and cut values.
pub fn summarize(tool: &str, args: &Map<String, Value>) -> Value {
    let mut keys: Vec<&String> = args.keys().collect();
    keys.sort();
    let mut shown = Map::new();
    for k in keys.iter().take(MAX_KEYS) {
        let lower = k.to_lowercase();
        let v = &args[*k];
        let value = if SECRET_WORDS.iter().any(|w| lower.contains(w)) {
            json!("<redacted>")
        } else if matches!(tool, "run_python") && (k.as_str() == "code" || k.as_str() == "script") {
            let text = v.as_str().unwrap_or("");
            json!(format!("<{} chars, code not recorded>", text.chars().count()))
        } else {
            short(v)
        };
        shown.insert((*k).clone(), value);
    }
    json!({"keys": keys.iter().map(|k| k.as_str()).collect::<Vec<_>>(), "args": shown})
}

fn write_record(record: &Value) {
    let Some(path) = path() else { return };
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if std::fs::metadata(&path).map(|m| m.len() > ROTATE_BYTES).unwrap_or(false) {
        let prev = path.with_file_name("journal.1.jsonl");
        let _ = std::fs::rename(&path, prev);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let line = format!("{record}\n");
        let _ = f.write_all(line.as_bytes());
    }
}

/// Records the start of a call and returns the identifier the call's end uses.
pub fn start(id: &Value, tool: &str, args: &Map<String, Value>) -> String {
    // per-process counter: two calls in the same millisecond cannot share a token
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let token = format!("{}-{}-{}", std::process::id(), (now_secs() * 1000.0) as u64, seq);
    write_record(&json!({
        "t": now_secs(), "ev": "start", "pid": std::process::id(), "call": token,
        "id": id, "tool": tool, "input": summarize(tool, args),
    }));
    token
}

/// Records the end of a call: `ok` says whether it succeeded; `error` is the start of the message when it failed.
pub fn end(call: &str, tool: &str, ok: bool, started: f64, error: Option<&str>) {
    let mut rec = json!({
        "t": now_secs(), "ev": "end", "pid": std::process::id(), "call": call,
        "tool": tool, "ok": ok, "ms": ((now_secs() - started) * 1000.0).round(),
    });
    if let Some(e) = error {
        rec["error"] = json!(e.chars().take(ERR_CHARS).collect::<String>());
    }
    write_record(&rec);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secrets_are_redacted_and_long_strings_cut() {
        let mut args = Map::new();
        args.insert("api_token".into(), json!("abc"));
        args.insert("scene".into(), json!("x".repeat(100)));
        args.insert("code".into(), json!("print(1)"));
        let s = summarize("run_python", &args);
        assert_eq!(s["args"]["api_token"], "<redacted>");
        assert!(s["args"]["scene"].as_str().unwrap().contains("100 chars"));
        assert!(s["args"]["code"].as_str().unwrap().contains("code not recorded"));
        assert!(!s.to_string().contains("print(1)"));
    }

    #[test]
    fn keys_are_sorted_and_arrays_counted() {
        let mut args = Map::new();
        args.insert("z".into(), json!(1));
        args.insert("a".into(), json!([1, 2, 3, 4, 5]));
        let s = summarize("check", &args);
        assert_eq!(s["keys"], json!(["a", "z"]));
        assert_eq!(s["args"]["a"], "[5 itens]");
    }

    #[test]
    fn disabled_by_env_zero() {
        std::env::set_var("LAMPIAO_JOURNAL", "0");
        assert!(path().is_none());
        std::env::remove_var("LAMPIAO_JOURNAL");
    }
}
