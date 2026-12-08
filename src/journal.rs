//! Diário das chamadas do servidor MCP (`lampiao mcp`): cada `tools/call` escreve uma linha de início antes de rodar e
//! uma de fim depois, em JSON Lines. Se o processo cair no meio de uma chamada, o diário ainda tem a linha de início
//! sem a de fim, e isso identifica a chamada que estava rodando. Os argumentos são resumidos, nunca copiados: chaves
//! com cara de segredo viram "<redacted>", textos longos são cortados e código de `run_python` nunca entra.
//!
//! Onde grava: `LAMPIAO_JOURNAL` (um caminho) ou, sem ele, `~/Library/Logs/lampiao/journal.jsonl` no macOS e
//! `$XDG_STATE_HOME/lampiao/journal.jsonl` (ou `~/.local/state`) nas outras plataformas. `LAMPIAO_JOURNAL=0` desliga.
//! O arquivo passa de 16 MB é renomeado para `journal.1.jsonl`, substituindo o anterior.
//!
//! Falhas de escrita nunca derrubam uma chamada: o diário é um registro, não uma condição de sucesso.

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

/// Caminho do diário, ou `None` quando desligado com `LAMPIAO_JOURNAL=0`.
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

/// Segundos desde a época; a medição de duração usa o mesmo relógio de `start`/`end`.
pub fn now_secs() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Um valor de argumento resumido para o diário.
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

/// Os argumentos de uma chamada, resumidos: chaves ordenadas e valores cortados.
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
            json!(format!("<{} chars, código não registrado>", text.chars().count()))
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

/// Registra o início de uma chamada e devolve o identificador que a fim da chamada usa.
pub fn start(id: &Value, tool: &str, args: &Map<String, Value>) -> String {
    // contador por processo: duas chamadas no mesmo milissegundo não podem compartilhar o token
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let token = format!("{}-{}-{}", std::process::id(), (now_secs() * 1000.0) as u64, seq);
    write_record(&json!({
        "t": now_secs(), "ev": "start", "pid": std::process::id(), "call": token,
        "id": id, "tool": tool, "input": summarize(tool, args),
    }));
    token
}

/// Registra o fim de uma chamada: `ok` diz se deu certo; `error` é o começo da mensagem, quando falhou.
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
        assert!(s["args"]["code"].as_str().unwrap().contains("código não registrado"));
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
