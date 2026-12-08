//! Servidor MCP (Model Context Protocol) do lampião: `lampiao mcp [--read-only]` fala JSON-RPC 2.0 por stdio
//! (uma mensagem por linha) e expõe tools (com retorno de imagem inline em `look`/`snapshot`), prompts e resources.
//! Comandos pesados rodam este mesmo executável como subprocesso, então o stdout do servidor fica só para o protocolo.

use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

const PROTOCOL: &str = "2024-11-05";
const MAX_INLINE_IMAGE_BYTES: usize = 4 * 1024 * 1024;
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const READ_ONLY_TOOLS: &[&str] = &["spec", "probe", "doctor", "presets", "inspect", "check", "measure", "look", "check_level", "voxel_info"];

/// Compact 64-bit FNV-1a hash for tracking `scene.json` staleness (`sync`) across MCP and GUI edits.
fn sync_hash(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

struct AsyncJob {
    tool: String,
    status: String,
    output: Option<String>,
    ok: Option<bool>,
}

#[derive(Default)]
struct JobStore {
    jobs: Mutex<HashMap<String, Arc<Mutex<AsyncJob>>>>,
    changed: Condvar,
}

impl JobStore {
    fn complete(&self, id: &str, result: Result<(String, bool), String>) {
        let jobs = self.jobs.lock().unwrap();
        if let Some(job) = jobs.get(id) {
            let mut job = job.lock().unwrap();
            if job.status != "running" {
                return;
            }
            let (output, ok) = result.unwrap_or_else(|error| (error, false));
            job.status = if ok { "done" } else { "error" }.into();
            job.output = Some(output);
            job.ok = Some(ok);
            self.changed.notify_all();
        }
    }
}

fn job_store() -> &'static JobStore {
    static JOBS: OnceLock<JobStore> = OnceLock::new();
    JOBS.get_or_init(JobStore::default)
}

const MAX_WAIT_MS: u64 = 60_000;
const MAX_WAIT_JOBS: usize = 128;
const MAX_PENDING_WAITS: usize = 16;
static JOB_SEQ: AtomicU64 = AtomicU64::new(1);

struct JobWait {
    targets: Vec<(String, Arc<Mutex<AsyncJob>>)>,
    any: bool,
    deadline: Instant,
}

impl JobWait {
    fn prepare(args: &Map<String, Value>, store: &JobStore) -> Result<Self, String> {
        if let Some(key) = args.keys().find(|key| !["action", "job_id", "job_ids", "any", "timeout_ms"].contains(&key.as_str())) {
            return Err(format!("job wait: unknown argument \"{key}\""));
        }
        let ids: Vec<String> = match (args.get("job_id"), args.get("job_ids")) {
            (Some(Value::String(id)), None) if !id.trim().is_empty() => vec![id.clone()],
            (None, Some(Value::Array(ids))) if !ids.is_empty() && ids.len() <= MAX_WAIT_JOBS => {
                ids.iter().map(|id| {
                    id.as_str().filter(|s| !s.trim().is_empty()).map(str::to_owned)
                        .ok_or_else(|| "job wait: job_ids must contain nonempty strings".to_string())
                }).collect::<Result<_, _>>()?
            }
            _ => return Err(format!("job wait: supply either job_id or job_ids (1..={MAX_WAIT_JOBS} IDs), not both")),
        };
        let any = match args.get("any") {
            None => false,
            Some(Value::Bool(value)) => *value,
            _ => return Err("job wait: any must be a boolean".into()),
        };
        let timeout_ms = match args.get("timeout_ms") {
            None => 30_000,
            Some(value) => value.as_u64().filter(|ms| *ms <= MAX_WAIT_MS)
                .ok_or_else(|| format!("job wait: timeout_ms must be an integer in 0..={MAX_WAIT_MS}"))?,
        };
        for (index, id) in ids.iter().enumerate() {
            if ids[..index].contains(id) {
                return Err(format!("job wait: duplicate job_id \"{id}\""));
            }
        }
        let jobs = store.jobs.lock().unwrap();
        let targets = ids.into_iter().map(|id| {
            jobs.get(&id).cloned().map(|job| (id.clone(), job))
                .ok_or_else(|| format!("job wait: job_id \"{id}\" not found"))
        }).collect::<Result<_, _>>()?;
        Ok(Self { targets, any, deadline: Instant::now() + Duration::from_millis(timeout_ms) })
    }

    fn run(&self, store: &JobStore, closed: &AtomicBool) -> Value {
        // The registry lock orders predicate checks, completion, and notifications to avoid lost wakeups.
        let mut guard = store.jobs.lock().unwrap();
        loop {
            let mut completed_ids = Vec::new();
            let jobs: Vec<Value> = self.targets.iter().map(|(id, job)| {
                let job = job.lock().unwrap();
                if job.status != "running" {
                    completed_ids.push(id.clone());
                }
                json!({"job_id": id, "tool": job.tool, "status": job.status, "ok": job.ok})
            }).collect();
            let all_done = completed_ids.len() == self.targets.len();
            let ready = if self.any { !completed_ids.is_empty() } else { all_done };
            let remaining = self.deadline.saturating_duration_since(Instant::now());
            if ready || remaining.is_zero() {
                return text(json!({
                    "ev": "job_wait", "jobs": jobs, "completed_ids": completed_ids,
                    "all_done": all_done, "timed_out": !ready
                }).to_string(), false);
            }
            if closed.load(Ordering::Acquire) {
                return text("job wait: interrupted because MCP input closed; jobs were not canceled", true);
            }
            guard = store.changed.wait_timeout(guard, remaining).unwrap().0;
        }
    }
}

fn handle_job(args: &Map<String, Value>, read_only: bool) -> Value {
    let action = match str_arg(args, "action") {
        Ok(Some(a)) => a,
        Ok(None) => return text("job: missing \"action\" (submit|status|wait|collect|cancel|list)", true),
        Err(e) => return text(e, true),
    };
    let store = job_store();
    match action.as_str() {
        "wait" => match JobWait::prepare(args, store) {
            Ok(wait) => wait.run(store, &AtomicBool::new(false)),
            Err(error) => text(error, true),
        },
        "list" => {
            let jobs = store.jobs.lock().unwrap();
            let list: Vec<Value> = jobs.iter().map(|(id, job)| {
                let job = job.lock().unwrap();
                json!({"job_id": id, "tool": job.tool, "status": job.status})
            }).collect();
            text(json!({"ev": "job_list", "jobs": list}).to_string(), false)
        }
        "status" | "collect" | "cancel" => {
            let id = match need(args, "job_id") { Ok(s) => s, Err(e) => return text(e, true) };
            let mut jobs = store.jobs.lock().unwrap();
            let Some(job) = jobs.get(&id).cloned() else {
                return text(format!("job {action}: job_id \"{id}\" not found"), true);
            };
            let mut job = job.lock().unwrap();
            match action.as_str() {
                "status" => text(json!({"ev": "job_status", "job_id": id, "tool": job.tool, "status": job.status, "ok": job.ok}).to_string(), false),
                "collect" if job.status == "running" => {
                    text(json!({"ev": "job_running", "job_id": id, "tool": job.tool}).to_string(), false)
                }
                "collect" => {
                    jobs.remove(&id);
                    let ok = job.ok.unwrap_or(false);
                    text(json!({"ev": "job_collected", "job_id": id, "tool": job.tool, "status": job.status, "ok": ok, "output": job.output}).to_string(), !ok)
                }
                _ if job.status == "done" || job.status == "error" => {
                    text(format!("job cancel: job_id \"{id}\" already finished ({})", job.status), true)
                }
                _ => {
                    job.status = "canceled".into();
                    job.ok = Some(false);
                    store.changed.notify_all();
                    text(json!({"ev": "job_canceled", "job_id": id}).to_string(), false)
                }
            }
        }
        "submit" => {
            if read_only {
                return text("job submit blocked in --read-only mode", true);
            }
            let tool = match need(args, "tool") { Ok(s) => s, Err(e) => return text(e, true) };
            let sub_args = args.get("args").and_then(|v| v.as_object()).cloned().unwrap_or_default();
            let cmd = match command_args(&tool, &sub_args) {
                Ok(c) => c,
                Err(e) => return text(format!("job submit ({tool}): {e}"), true),
            };
            let seq = JOB_SEQ.fetch_add(1, Ordering::Relaxed);
            let job_id = format!("j{seq}");
            store.jobs.lock().unwrap().insert(job_id.clone(), Arc::new(Mutex::new(AsyncJob {
                tool: tool.clone(), status: "running".into(), output: None, ok: None,
            })));
            let jid = job_id.clone();
            std::thread::spawn(move || store.complete(&jid, run_self_raw(&cmd)));
            text(json!({"ev": "job_submitted", "job_id": job_id, "tool": tool, "status": "running"}).to_string(), false)
        }
        other => text(format!("job: invalid action \"{other}\" (use submit|status|wait|collect|cancel|list)"), true),
    }
}

/// Fused `edit_scene`: auto-checkpoint `tx`, optimistic `expected_sync` guard, delta-first patch + diff,
/// and optional inline `check` / `look_out` / `export_out` in a single turn.
fn handle_edit_scene_fused(args: &Map<String, Value>, read_only: bool) -> Value {
    if read_only {
        return text("edit_scene blocked in --read-only mode", true);
    }
    let scene = match need(args, "scene") { Ok(s) => s, Err(e) => return text(e, true) };
    let patch = match need(args, "patch") { Ok(s) => s, Err(e) => return text(e, true) };
    let out_p = str_arg(args, "out").ok().flatten().unwrap_or_else(|| scene.clone());
    let expected_sync = str_arg(args, "expected_sync").ok().flatten();
    let do_check = bool_arg(args, "check", false).unwrap_or(false);
    let look_out = str_arg(args, "look_out").ok().flatten();
    let export_out = str_arg(args, "export_out").ok().flatten();
    let auto_tx = bool_arg(args, "auto_tx", do_check || look_out.is_some() || export_out.is_some()).unwrap_or(false);

    // 1. Check staleness and save auto-checkpoint in tx
    if let Ok(before_txt) = std::fs::read_to_string(&scene) {
        let cur_sync = sync_hash(&before_txt);
        if let Some(exp) = expected_sync {
            if exp != cur_sync {
                return text(
                    json!({"ev": "stale_scene", "expected_sync": exp, "actual_sync": cur_sync, "fix": "Re-read the scene with inspect before applying the patch."}).to_string(),
                    true,
                );
            }
        }
        if auto_tx {
            let mut store = tx_store().lock().unwrap();
            let list = store.entry(scene.clone()).or_default();
            let tag = format!("auto_{}", list.len() + 1);
            list.push((tag, before_txt));
        }
    }

    // 2. Apply edit-scene
    let mut cmd = vec!["edit-scene".into(), scene.clone(), "--patch".into(), patch];
    if out_p != scene {
        cmd.extend(["--out".into(), out_p.clone()]);
    }
    let (edit_txt, ok) = match run_self_raw(&cmd) {
        Ok(r) => r,
        Err(e) => return text(e, true),
    };
    if !ok {
        return text(edit_txt, true);
    }

    let new_sync = std::fs::read_to_string(&out_p).map(|s| sync_hash(&s)).unwrap_or_default();
    let mut summary = json!({
        "ev": "edit_scene_fused",
        "scene": out_p,
        "sync": new_sync,
        "auto_tx": auto_tx,
        "edit": edit_txt.trim(),
    });

    // 3. Optional geometry check (0-token when clean)
    if do_check {
        match crate::inspect::run_check(&out_p, None, None, "general", None, &[], None) {
            Ok(chk) => {
                let issues = chk.get("issues").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
                if issues == 0 {
                    summary["check"] = json!("clean");
                } else {
                    summary["check"] = chk;
                }
            }
            Err(e) => {
                summary["check_error"] = json!(format!("{e:#}"));
            }
        }
    }

    // 4. Optional same-turn export
    if let Some(eo) = export_out {
        let mut ecmd = vec!["export".into(), out_p.clone(), "--out".into(), eo.clone()];
        if bool_arg(args, "quantize", false).unwrap_or(false) {
            ecmd.push("--quantize".into());
        }
        match run_self_raw(&ecmd) {
            Ok((et, true)) => summary["export"] = json!({"ok": true, "out": eo, "detail": et.trim()}),
            Ok((et, false)) => summary["export"] = json!({"ok": false, "out": eo, "error": et.trim()}),
            Err(e) => summary["export"] = json!({"ok": false, "error": e}),
        }
    }

    // 5. Optional inline look preview in the same turn
    if let Some(lo) = look_out {
        let mut lcmd = vec!["look".into(), out_p.clone(), "--out".into(), lo.clone()];
        if let Some(vs) = csv_arg(args, "views").ok().flatten() {
            lcmd.extend(["--views".into(), vs]);
        }
        if let Some(lens) = str_arg(args, "lens").ok().flatten() {
            lcmd.extend(["--lens".into(), lens]);
        }
        if bool_arg(args, "strict", false).unwrap_or(false) {
            lcmd.push("--strict".into());
        }
        if let Ok((lt, true)) = run_self_raw(&lcmd) {
            summary["look"] = json!(lt.trim());
            if let Ok(bytes) = std::fs::read(&lo) {
                if bytes.len() <= MAX_INLINE_IMAGE_BYTES {
                    return text_with_image(summary.to_string(), &bytes, mime_for_path(&lo));
                }
            }
        }
    }

    text(summary.to_string(), false)
}

/// Snapshots transacionais O(1) em memória por caminho de cena (ação `tx`: save | rollback | diff | list).
fn tx_store() -> &'static Mutex<HashMap<String, Vec<(String, String)>>> {
    static STORE: OnceLock<Mutex<HashMap<String, Vec<(String, String)>>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn handle_tx(args: &Map<String, Value>, read_only: bool) -> Value {
    let action = match str_arg(args, "action") {
        Ok(Some(a)) => a,
        Ok(None) => return text("tx: falta \"action\" (save|rollback|diff|list)", true),
        Err(e) => return text(e, true),
    };
    let scene = match need(args, "scene") {
        Ok(s) => s,
        Err(e) => return text(e, true),
    };
    let tag = str_arg(args, "tag").ok().flatten().unwrap_or_default();
    let mut store = tx_store().lock().unwrap();
    match action.as_str() {
        "save" => {
            let content = match std::fs::read_to_string(&scene) {
                Ok(c) => c,
                Err(e) => return text(format!("tx save: lendo {scene}: {e}"), true),
            };
            let list = store.entry(scene.clone()).or_default();
            let name = if tag.is_empty() { format!("s{}", list.len() + 1) } else { tag };
            list.push((name.clone(), content));
            text(json!({"ev": "tx_saved", "scene": scene, "tag": name, "depth": list.len()}).to_string(), false)
        }
        "list" => {
            let tags: Vec<&str> = store.get(&scene).map(|v| v.iter().map(|(k, _)| k.as_str()).collect()).unwrap_or_default();
            text(json!({"ev": "tx_list", "scene": scene, "snapshots": tags}).to_string(), false)
        }
        "rollback" => {
            if read_only {
                return text("tx rollback bloqueado em --read-only", true);
            }
            let Some(list) = store.get_mut(&scene) else {
                return text("tx rollback: nenhum snapshot salvo para esta cena", true);
            };
            let snap = if tag.is_empty() {
                list.pop()
            } else if let Some(pos) = list.iter().rposition(|(k, _)| k == &tag) {
                let s = list[pos].clone();
                list.truncate(pos + 1);
                Some(s)
            } else {
                None
            };
            let Some((name, content)) = snap else {
                return text(format!("tx rollback: snapshot \"{tag}\" não encontrado"), true);
            };
            match std::fs::write(&scene, content.as_bytes()) {
                Ok(()) => text(json!({"ev": "tx_rollback", "scene": scene, "tag": name, "remaining": list.len()}).to_string(), false),
                Err(e) => text(format!("tx rollback: gravando {scene}: {e}"), true),
            }
        }
        "diff" => {
            let Some(list) = store.get(&scene) else {
                return text("tx diff: nenhum snapshot salvo", true);
            };
            let snap = if tag.is_empty() { list.last() } else { list.iter().rev().find(|(k, _)| k == &tag) };
            let Some((name, before_txt)) = snap else {
                return text(format!("tx diff: snapshot \"{tag}\" não encontrado"), true);
            };
            let after_txt = match std::fs::read_to_string(&scene) {
                Ok(c) => c,
                Err(e) => return text(format!("tx diff: lendo {scene}: {e}"), true),
            };
            let before_v: Value = serde_json::from_str(before_txt).unwrap_or(Value::Null);
            let after_v: Value = serde_json::from_str(&after_txt).unwrap_or(Value::Null);
            let diff = crate::inspect::diff_scene_json(&before_v, &after_v);
            text(json!({"ev": "tx_diff", "scene": scene, "tag": name, "diff": diff}).to_string(), false)
        }
        other => text(format!("tx: ação inválida \"{other}\" (use save|rollback|diff|list)"), true),
    }
}

/// Esquema MCP compacto (6 ferramentas, orçamento de 3200 bytes UTF-8; hoje ~1920, maior ferramenta ~430),
/// ativado por `lampiao mcp --compact`. Ver `tests::compact_schema_budget`.
fn compact_tools() -> Value {
    json!([
        {
            "name": "inspect",
            "description": "Inspeciona cena (resumo, check de malha/contatos, bounds/overlaps, check_level ou presets PBR).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "description": "inspect|check|measure|check_level|presets"},
                    "scene": {"type": "string"},
                    "frames": {"type": "string"},
                    "profile": {"type": "string"},
                    "action": {"type": "string"},
                    "object": {"type": "string"}
                },
                "required": ["mode"]
            }
        },
        {
            "name": "edit_scene",
            "description": "Aplica JSON Merge Patch (RFC 7396) em scene.json, valida e devolve diff.",
            "inputSchema": {
                "type": "object",
                "properties": {"scene": {"type": "string"}, "patch": {"type": "string"}, "out": {"type": "string"}},
                "required": ["scene", "patch"]
            }
        },
        {
            "name": "tx",
            "description": "Snapshots transacionais O(1) de scene.json em memória (save|rollback|diff|list).",
            "inputSchema": {
                "type": "object",
                "properties": {"action": {"type": "string"}, "scene": {"type": "string"}, "tag": {"type": "string"}},
                "required": ["action", "scene"]
            }
        },
        {
            "name": "render",
            "description": "Renderiza contact sheet visual inline (mode=look) ou quadros/vídeo (mode=render), com --strict opcional.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "description": "look|render"},
                    "scene": {"type": "string"},
                    "frames": {"type": "string"},
                    "out": {"type": "string"},
                    "views": {"type": "string"},
                    "frames_list": {"type": "string"},
                    "strict": {"type": "boolean"}
                },
                "required": ["scene"]
            }
        },
        {
            "name": "export",
            "description": "Exporta malha (.glb/.3mf/.usdz/.obj/.stl), blueprint SVG (draw), bake UV/ORM ou condition.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "description": "export|draw|condition|bake|trace"},
                    "scene": {"type": "string"},
                    "out": {"type": "string"},
                    "quantize": {"type": "boolean"},
                    "object": {"type": "string"},
                    "pass": {"type": "string"}
                },
                "required": ["scene", "out"]
            }
        },
        {
            "name": "spec",
            "description": "Imprime formato scene.json/frames.jsonl ou probe de GPU.",
            "inputSchema": {"type": "object", "properties": {}}
        }
    ])
}

fn tools() -> Value {
    json!([
        {
            "name": "spec",
            "description": "Input format by topic (core|materials|modifiers|anim|physics|render|export|mcp|all). Use topic='core' to save tokens.",
            "inputSchema": {
                "type": "object",
                "properties": {"topic": {"type": "string", "description": "core|materials|modifiers|anim|physics|render|export|mcp|all"}},
                "additionalProperties": false
            }
        },
        {
            "name": "doctor",
            "description": "Environment diagnostics (wgpu GPU, adapters, ffmpeg, blender, gltf_validator).",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false}
        },
        {
            "name": "job",
            "description": "Async jobs: submit, status, wait (one/all/any without polling), collect, cancel, list. Wait does not collect output or cancel jobs on timeout.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["submit", "status", "wait", "collect", "cancel", "list"]},
                    "tool": {"type": "string", "description": "render|bake_sim|condition|export"},
                    "args": {"type": "object"},
                    "job_id": {"type": "string", "minLength": 1},
                    "job_ids": {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1, "maxItems": MAX_WAIT_JOBS, "uniqueItems": true, "description": "Wait only: use instead of job_id."},
                    "any": {"type": "boolean", "default": false, "description": "Wait only: return when any target is terminal instead of all."},
                    "timeout_ms": {"type": "integer", "minimum": 0, "maximum": MAX_WAIT_MS, "default": 30000, "description": "Wait only: zero returns an immediate snapshot; at most 16 concurrent waits per connection."}
                },
                "required": ["action"]
            }
        },
        {
            "name": "probe",
            "description": "GPU encontrada pelo wgpu (nome, backend, tipo).",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false}
        },
        {
            "name": "inspect",
            "description": "Resumo compacto da cena avaliada (resolução, objetos, tipos, bounds, triângulos, materiais, luzes) ou detalhes de um objeto específico, sem precisar ler um scene.json inteiro.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "caminho do scene.json"},
                    "frames": {"type": "string", "description": "caminho do frames.jsonl (opcional)"},
                    "frame": {"type": "integer", "description": "quadro a avaliar (padrão: o primeiro)"},
                    "object": {"type": "string", "description": "nome do objeto para detalhar (opcional)"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "check",
            "description": "Auditoria geométrica em Rust puro sobre as malhas avaliadas: non-manifold, normais invertidas, watertight (impressão 3D), faces degeneradas, shells, UVs e orçamento de triângulos.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "caminho do scene.json"},
                    "frames": {"type": "string", "description": "caminho do frames.jsonl (opcional)"},
                    "frame": {"type": "integer", "description": "quadro a avaliar (padrão: o primeiro)"},
                    "profile": {"type": "string", "enum": ["general", "game", "print"], "description": "perfil de destino (padrão: general)"},
                    "max_tris": {"type": "integer", "minimum": 1, "description": "orçamento máximo de triângulos por objeto"},
                    "target": {"type": "string", "enum": ["game", "unity", "mobile", "print"], "description": "orçamentos por alvo (triângulos, lado de textura) por cima do perfil"},
                    "objects": {"type": "array", "items": {"type": "string"}, "description": "lista opcional de nomes/prefixos* de objetos"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "compare",
            "description": "Compara duas imagens (PNG/JPEG) pixel a pixel: PSNR em dB, diferença máxima por canal e contagem de pixels diferentes; com diff, grava uma imagem marcando os pixels diferentes em vermelho.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "a": {"type": "string", "description": "primeira imagem (.png/.jpg)"},
                    "b": {"type": "string", "description": "segunda imagem (.png/.jpg), mesmo tamanho de a"},
                    "diff": {"type": "string", "description": "caminho opcional da imagem de diferença a gravar (.png)"}
                },
                "required": ["a", "b"],
                "additionalProperties": false
            }
        },
        {
            "name": "measure",
            "description": "Mede bounding boxes (bounds), distância entre origens/AABBs/superfícies (distance, 2 objetos) ou sobreposições entre objetos (overlaps) em world-space.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "caminho do scene.json"},
                    "frames": {"type": "string", "description": "caminho do frames.jsonl (opcional)"},
                    "frame": {"type": "integer", "description": "quadro a avaliar (padrão: o primeiro)"},
                    "action": {"type": "string", "enum": ["bounds", "distance", "overlaps"], "description": "tipo de medição (padrão: bounds)"},
                    "objects": {"type": "array", "items": {"type": "string"}, "description": "lista de nomes/prefixos* de objetos (distance exige 2)"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "look",
            "description": "Inspeção visual multi-ângulo: renderiza vistas nomeadas (iso, front, right, top, back, left, bottom, iso_back, camera) em um contact sheet JPEG com rótulos e devolve a imagem diretamente na resposta MCP.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "caminho do scene.json"},
                    "frames": {"type": "string", "description": "caminho do frames.jsonl (opcional)"},
                    "frame": {"type": "integer", "description": "quadro a inspecionar (padrão: o primeiro)"},
                    "out": {"type": "string", "description": "caminho opcional para salvar o JPEG (se omitido, devolve apenas inline)"},
                    "views": {"type": "array", "items": {"type": "string"}, "description": "vistas desejadas (padrão: [\"iso\",\"front\",\"right\",\"top\"])"},
                    "objects": {"type": "array", "items": {"type": "string"}, "description": "objetos a enquadrar (padrão: todos exceto Stage_*)"},
                    "size": {"type": "integer", "minimum": 64, "maximum": 1024, "description": "tamanho de cada tile em pixels (padrão: 384)"},
                    "max_side": {"type": "integer", "minimum": 128, "maximum": 2048, "description": "maior lado do contact sheet final (padrão: 1280)"},
                    "quality": {"type": "integer", "minimum": 40, "maximum": 100, "description": "qualidade JPEG (padrão: 85)"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "stage",
            "description": "Configura estúdio completo em 1 chamada: enquadra câmera pelo bounding box do assunto, cria iluminação 3-pontos (Stage_Key/Fill/Rim), chão (Stage_Ground) e mundo proporcionais à escala.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "caminho do scene.json"},
                    "out": {"type": "string", "description": "caminho de saída do scene.json (padrão: sobrescreve scene)"},
                    "frames_out": {"type": "string", "description": "caminho opcional para gravar frames.jsonl com a câmera enquadrada"},
                    "view": {"type": "string", "description": "ângulo da câmera: iso, iso_back, front, back, right, left, top, bottom (padrão: iso)"},
                    "preset": {"type": "string", "enum": ["studio", "dark", "bright"], "description": "clima de iluminação (padrão: studio)"},
                    "objects": {"type": "array", "items": {"type": "string"}, "description": "objetos do assunto a enquadrar"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "render",
            "description": "Renderiza scene.json + frames.jsonl em <out>/fNNNN.jpg|png. Devolve os eventos JSON (load, frame, warn, done, error). Caminhos relativos são relativos à pasta onde o servidor roda; prefira absolutos.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "caminho do scene.json"},
                    "frames": {"type": "string", "description": "caminho do frames.jsonl"},
                    "out": {"type": "string", "description": "pasta de saída (padrão: out)"},
                    "only": {"type": "string", "description": "intervalo de quadros A-B"},
                    "every": {"type": "integer", "minimum": 1, "description": "renderiza 1 a cada N quadros"},
                    "skip_existing": {"type": "boolean", "description": "pula quadros que já existem (retomada)"},
                    "threads": {"type": "integer", "minimum": 1, "description": "threads de gravação de imagem"},
                    "video": {"type": "string", "description": "arquivo de vídeo de saída (.avi MJPEG ou .y4m)"}
                },
                "required": ["scene", "frames"],
                "additionalProperties": false
            }
        },
        {
            "name": "snapshot",
            "description": "Renderiza um RemoteSceneSnapshot (JSON) numa imagem .jpg ou .png e devolve a imagem inline quando return_image != false.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "caminho do snapshot JSON"},
                    "out": {"type": "string", "description": "imagem de saída (.jpg ou .png)"},
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                    "samples": {"type": "integer", "minimum": 1},
                    "quality": {"type": "integer", "minimum": 1, "maximum": 100},
                    "return_image": {"type": "boolean", "description": "inclui a imagem renderizada inline na resposta MCP (padrão: true)"}
                },
                "required": ["scene", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "export",
            "description": "Exporta a cena avaliada num quadro (modificadores aplicados, posições/curvas/física/poses até o quadro) para .glb, .obj (+.mtl), .ply ou .stl, pela extensão de out. Devolve os eventos JSON (warn, done, error).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "caminho do scene.json"},
                    "frames": {"type": "string", "description": "caminho do frames.jsonl (opcional)"},
                    "out": {"type": "string", "description": "arquivo de saída (.glb, .obj, .ply ou .stl)"},
                    "frame": {"type": "integer", "description": "quadro (padrão: o primeiro)"}
                },
                "required": ["scene", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "bake",
            "description": "Assa um passe em espaço UV (albedo, normal, ao, rough, emit) de um objeto para PNG.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string"},
                    "object": {"type": "string"},
                    "pass": {"type": "string"},
                    "size": {"type": "integer", "minimum": 16},
                    "out": {"type": "string"}
                },
                "required": ["scene", "object", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "bake_sim",
            "description": "Pré-simula sistemas de partículas para arquivos de cache binário (.lptc).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string"},
                    "frames": {"type": "string"},
                    "out": {"type": "string"}
                },
                "required": ["scene", "frames", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "edit",
            "description": "Executa o sequencer (edit.json): clipes, transições, legendas SRT, áudio WAV e vídeo.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": {"type": "string"},
                    "out": {"type": "string"}
                },
                "required": ["spec", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "edit_scene",
            "description": "Aplica JSON Merge Patch (RFC 7396) — via caminho de arquivo ou JSON inline — em um scene.json, valida a cena resultante e devolve o diff do que mudou.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string"},
                    "patch": {"type": "string", "description": "JSON inline (começando com '{') ou caminho de arquivo .json"},
                    "out": {"type": "string"}
                },
                "required": ["scene", "patch"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_init",
            "description": "Cria um personagem modular voxel/pixel-art estilo Minecraft/Blockbench (.voxel.json) com corpo base (Box-UV 64x64) e biblioteca de acessórios trocáveis (hair, outfit, backpack, accessory).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "caminho do .voxel.json a criar"},
                    "name": {"type": "string", "description": "nome do personagem"}
                },
                "required": ["model"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_info",
            "description": "Lista grupos, slots, acessórios equipados e disponíveis de um .voxel.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "caminho do .voxel.json"}
                },
                "required": ["model"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_equip",
            "description": "Equipa, troca ou remove ('none') um acessório em um slot (hair, outfit, backpack, accessory, etc.).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "caminho do .voxel.json"},
                    "slot": {"type": "string", "description": "slot modular (ex.: hair, outfit, backpack, accessory)"},
                    "item": {"type": "string", "description": "nome do acessório ou 'none' para desequipar"}
                },
                "required": ["model", "slot", "item"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_add_cube",
            "description": "Adiciona ou atualiza um cuboide estilo Blockbench (from/to/inflate/origin/rot/uv/color) no modelo base.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "caminho do .voxel.json"},
                    "spec": {"type": "string", "description": "JSON inline do VoxelCube ou caminho de arquivo JSON"}
                },
                "required": ["model", "spec"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_add_accessory",
            "description": "Adiciona ou atualiza um acessório modular customizado (cabelo, roupa, mochila, arma, etc.) em qualquer slot.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "caminho do .voxel.json"},
                    "spec": {"type": "string", "description": "JSON inline do Accessory ou caminho de arquivo JSON"},
                    "equip": {"type": "boolean", "description": "equipa automaticamente após adicionar"}
                },
                "required": ["model", "spec"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_paint",
            "description": "Aplica operações de pintura pixel-art (pixel, rect, checker, fill_face) no atlas do .voxel.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "caminho do .voxel.json"},
                    "ops": {"type": "string", "description": "JSON inline (array de PixelOp) ou caminho de arquivo JSON"}
                },
                "required": ["model", "ops"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_export",
            "description": "Exporta o personagem voxel modular para .glb (nós nomeados por peça + textura nearest), .bbmodel (Blockbench 4.x), .png (atlas), ou pasta --studio pronta para `render` (scene.json + frames.jsonl + glb + texture.png).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "caminho do .voxel.json"},
                    "out": {"type": "string", "description": "arquivo (.glb, .bbmodel, .png, .obj) ou pasta (com studio: true)"},
                    "studio": {"type": "boolean", "description": "gera pasta completa de estúdio (scene.json + frames.jsonl + .glb + texture.png)"}
                },
                "required": ["model", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_import_bbmodel",
            "description": "Importa um arquivo .bbmodel do Blockbench (incluindo textura base64 embutida) para .voxel.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bbmodel": {"type": "string", "description": "caminho do arquivo .bbmodel"},
                    "out": {"type": "string", "description": "caminho do .voxel.json de saída"}
                },
                "required": ["bbmodel", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "presets",
            "description": "Lista os 32 materiais PBR calibrados embutidos (preset:<nome>).",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false}
        },
        {
            "name": "tx",
            "description": "Snapshots transacionais O(1) de scene.json em memória (save|rollback|diff|list).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "save | rollback | diff | list"},
                    "scene": {"type": "string", "description": "caminho do scene.json"},
                    "tag": {"type": "string", "description": "nome opcional do snapshot"}
                },
                "required": ["action", "scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "draw",
            "description": "Gera blueprint técnico SVG cotado em 4 vistas ortográficas (TOP, FRONT, RIGHT, ISO).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string"},
                    "frames": {"type": "string"},
                    "frame": {"type": "integer"},
                    "out": {"type": "string", "description": "caminho do .svg de saída"},
                    "objects": {"type": "string"}
                },
                "required": ["scene", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "trace",
            "description": "Traça imagem PNG para curvas 2D Bézier (kind: curve) em Rust puro.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "image": {"type": "string", "description": "caminho da imagem PNG"},
                    "out": {"type": "string", "description": "caminho do JSON de saída"}
                },
                "required": ["image", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "condition",
            "description": "Condiciona malha (weld, LODs QEM, cascos convexos CoACD, inércia exata e estabilidade).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string"},
                    "out": {"type": "string"},
                    "lods": {"type": "string", "description": "ex: 0.5,0.25"},
                    "hulls": {"type": "integer"},
                    "quantize": {"type": "boolean"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "check_level",
            "description": "Verifica vazamentos (leak flood-fill 3D), navmesh voxel, A* e linha de visão (LOS).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string"},
                    "reach": {"type": "string", "description": "objA:objB"},
                    "seed": {"type": "string", "description": "x,y,z"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        }
    ])
}

// ------------------------------------------------------------------ prompts & resources MCP

const PROMPTS: &[(&str, &str, (&str, &str), &str)] = &[
    (
        "product_render",
        "Fluxo guiado para montar, enquadrar, revisar visualmente e renderizar um produto em estúdio.",
        ("scene", "caminho do scene.json ou descrição do produto"),
        "Monte e renderize um product render para: {arg}.\n1. Use `inspect` para conferir os objetos e bounds atuais (ou leia `spec` para criar scene.json).\n2. Use `stage` (preset: studio/dark/bright) para gerar iluminação 3-pontos, chão e câmera.\n3. Use `look` para inspecionar múltiplos ângulos no contact sheet inline.\n4. Ajuste materiais/posições com `edit_scene` (JSON Merge Patch inline) e rode `render` final.",
    ),
    (
        "game_asset",
        "Fluxo guiado para validar geometria, UVs, orçamento de triângulos e exportar um asset para engine (.glb).",
        ("scene", "caminho do scene.json do asset"),
        "Prepare o game asset em: {arg}.\n1. Rode `check` com `profile: \"game\"` para conferir non-manifold, normais, UVs e contagem de triângulos.\n2. Use `measure` (`action: \"bounds\"` e `\"overlaps\"`) para conferir escala e encaixes.\n3. Use `look` para inspeção visual 360°.\n4. Se precisar de texturas assadas, use `bake`; finalize com `export` para `.glb`.",
    ),
    (
        "print_ready",
        "Fluxo guiado para auditar estanqueidade (watertight), dimensões em mm e exportar .stl para impressão 3D.",
        ("scene", "caminho do scene.json do modelo"),
        "Valide o modelo para impressão 3D em: {arg}.\n1. Rode `check` com `profile: \"print\"` para verificar watertight, normais, shells e tamanho em mm.\n2. Use `measure` (`action: \"bounds\"`) para confirmar dimensões exatas.\n3. Use `look` para conferir visualmente se há partes flutuando.\n4. Exporte com `export` para `.stl`.",
    ),
    (
        "review_scene",
        "Auditoria completa (estrutural, espacial, geométrica e visual) de uma cena existente.",
        ("scene", "caminho do scene.json"),
        "Faça uma revisão completa da cena em: {arg}.\n1. Chame `inspect` para listar objetos, materiais, luzes e triângulos.\n2. Chame `measure` (`bounds` e `overlaps`) para detectar objetos flutuando ou se interseccionando.\n3. Chame `check` (`profile: \"general\"`) para detectar problemas de malha.\n4. Chame `look` para avaliar composição, proporções e iluminação visualmente.",
    ),
    (
        "voxel_character",
        "Fluxo guiado para criar, customizar, pintar e renderizar um personagem voxel modular (Blockbench).",
        ("name", "nome ou tema do personagem"),
        "Crie um personagem voxel modular: {arg}.\n1. Chame `voxel_init` e `voxel_info` para ver slots disponíveis.\n2. Equipe ou crie acessórios com `voxel_equip` / `voxel_add_accessory` e pinte detalhes com `voxel_paint`.\n3. Exporte com `voxel_export` (`studio: true`) e use `look` na cena gerada para revisar todos os ângulos.",
    ),
];

const RESOURCES: &[(&str, &str, &str)] = &[
    ("lampiao://spec", "Formato Lampião (FORMATO.md)", "Especificação completa de scene.json, frames.jsonl, nós de material e motores."),
    ("lampiao://probe", "GPU Probe", "Adaptadores e GPU detectados pelo wgpu neste host."),
];

// ------------------------------------------------------------------ codificação base64 (sem deps)

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn text(t: impl Into<String>, is_error: bool) -> Value {
    json!({"content": [{"type": "text", "text": t.into()}], "isError": is_error})
}

fn text_with_image(t: impl Into<String>, img_bytes: &[u8], mime: &str) -> Value {
    json!({
        "content": [
            {"type": "text", "text": t.into()},
            {"type": "image", "data": base64_encode(img_bytes), "mimeType": mime}
        ],
        "isError": false
    })
}

fn str_arg(a: &Map<String, Value>, k: &str) -> Result<Option<String>, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("\"{k}\" precisa ser texto")),
    }
}

fn csv_arg(a: &Map<String, Value>, k: &str) -> Result<Option<String>, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Array(arr)) => {
            let mut items = Vec::with_capacity(arr.len());
            for v in arr {
                let s = v.as_str().ok_or_else(|| format!("\"{k}\" precisa ser lista de textos"))?;
                if !s.is_empty() {
                    items.push(s);
                }
            }
            Ok(if items.is_empty() { None } else { Some(items.join(",")) })
        }
        Some(_) => Err(format!("\"{k}\" precisa ser lista de textos ou texto")),
    }
}

fn int_arg(a: &Map<String, Value>, k: &str) -> Result<Option<u64>, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_u64().filter(|n| *n >= 1).map(Some).ok_or_else(|| format!("\"{k}\" precisa ser inteiro ≥ 1")),
    }
}

fn i64_arg(a: &Map<String, Value>, k: &str) -> Result<Option<i64>, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_i64().map(Some).ok_or_else(|| format!("\"{k}\" precisa ser inteiro")),
    }
}

fn bool_arg(a: &Map<String, Value>, k: &str, default: bool) -> Result<bool, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("\"{k}\" precisa ser true/false")),
    }
}

fn need(a: &Map<String, Value>, k: &str) -> Result<String, String> {
    str_arg(a, k)?.filter(|s| !s.is_empty()).ok_or_else(|| format!("falta \"{k}\""))
}

/// Linha de comando do subprocesso para cada ferramenta (sem o executável).
fn command_args(name: &str, a: &Map<String, Value>) -> Result<Vec<String>, String> {
    let mut v = Vec::new();
    match name {
        "inspect" => {
            v.extend(["inspect".into(), need(a, "scene")?]);
            if let Some(f) = str_arg(a, "frames")? { v.push(f); }
            if let Some(n) = i64_arg(a, "frame")? { v.extend(["--frame".into(), n.to_string()]); }
            if let Some(o) = str_arg(a, "object")? { v.extend(["--object".into(), o]); }
        }
        "check" => {
            v.extend(["check".into(), need(a, "scene")?]);
            if let Some(f) = str_arg(a, "frames")? { v.push(f); }
            if let Some(n) = i64_arg(a, "frame")? { v.extend(["--frame".into(), n.to_string()]); }
            if let Some(p) = str_arg(a, "profile")? { v.extend(["--profile".into(), p]); }
            if let Some(m) = int_arg(a, "max_tris")? { v.extend(["--max-tris".into(), m.to_string()]); }
            if let Some(t) = str_arg(a, "target")? { v.extend(["--target".into(), t]); }
            if let Some(o) = csv_arg(a, "objects")? { v.extend(["--objects".into(), o]); }
            if bool_arg(a, "anim", false)? { v.push("--anim".into()); }
        }
        "compare" => {
            v.extend(["compare".into(), need(a, "a")?, need(a, "b")?]);
            if let Some(d) = str_arg(a, "diff")? { v.extend(["--diff".into(), d]); }
        }
        "measure" => {
            v.extend(["measure".into(), need(a, "scene")?]);
            if let Some(f) = str_arg(a, "frames")? { v.push(f); }
            if let Some(n) = i64_arg(a, "frame")? { v.extend(["--frame".into(), n.to_string()]); }
            if let Some(ac) = str_arg(a, "action")? { v.extend(["--action".into(), ac]); }
            if let Some(o) = csv_arg(a, "objects")? { v.extend(["--objects".into(), o]); }
        }
        "look" => {
            v.extend(["look".into(), need(a, "scene")?]);
            if let Some(f) = str_arg(a, "frames")? { v.push(f); }
            if let Some(o) = str_arg(a, "out")? { v.extend(["--out".into(), o]); }
            if let Some(n) = i64_arg(a, "frame")? { v.extend(["--frame".into(), n.to_string()]); }
            if let Some(fl) = csv_arg(a, "frames_list")? { v.extend(["--frames".into(), fl]); }
            if let Some(vs) = csv_arg(a, "views")? { v.extend(["--views".into(), vs]); }
            if let Some(o) = csv_arg(a, "objects")? { v.extend(["--objects".into(), o]); }
            if let Some(n) = int_arg(a, "size")? { v.extend(["--size".into(), n.to_string()]); }
            if let Some(n) = int_arg(a, "max_side")? { v.extend(["--max-side".into(), n.to_string()]); }
            if let Some(n) = int_arg(a, "quality")? { v.extend(["--quality".into(), n.to_string()]); }
            if bool_arg(a, "strict", false)? { v.push("--strict".into()); }
            if let Some(l) = str_arg(a, "lens")? { v.extend(["--lens".into(), l]); }
        }
        "stage" => {
            v.extend(["stage".into(), need(a, "scene")?]);
            if let Some(o) = str_arg(a, "out")? { v.extend(["--out".into(), o]); }
            if let Some(fo) = str_arg(a, "frames_out")? { v.extend(["--frames-out".into(), fo]); }
            if let Some(vw) = str_arg(a, "view")? { v.extend(["--view".into(), vw]); }
            if let Some(pr) = str_arg(a, "preset")? { v.extend(["--preset".into(), pr]); }
            if let Some(o) = csv_arg(a, "objects")? { v.extend(["--objects".into(), o]); }
        }
        "render" => {
            v.extend(["render".into(), need(a, "scene")?, need(a, "frames")?, "--out".into(), str_arg(a, "out")?.unwrap_or_else(|| "out".into())]);
            if let Some(o) = str_arg(a, "only")? { v.extend(["--only".into(), o]); }
            if let Some(n) = int_arg(a, "every")? { v.extend(["--every".into(), n.to_string()]); }
            if bool_arg(a, "skip_existing", false)? { v.push("--skip-existing".into()); }
            if let Some(n) = int_arg(a, "threads")? { v.extend(["--threads".into(), n.to_string()]); }
            if let Some(vp) = str_arg(a, "video")? { v.extend(["--video".into(), vp]); }
            if let Some(pr) = str_arg(a, "profile")? { v.extend(["--profile".into(), pr]); }
            if bool_arg(a, "strict", false)? { v.push("--strict".into()); }
        }
        "snapshot" => {
            v.extend(["snapshot".into(), need(a, "scene")?, "--out".into(), need(a, "out")?]);
            for k in ["width", "height", "samples", "quality"] {
                if let Some(n) = int_arg(a, k)? { v.extend([format!("--{k}"), n.to_string()]); }
            }
            let _ = bool_arg(a, "return_image", true)?;
        }
        "export" => {
            v.extend(["export".into(), need(a, "scene")?]);
            if let Some(f) = str_arg(a, "frames")? { v.push(f); }
            v.extend(["--out".into(), need(a, "out")?]);
            if let Some(n) = i64_arg(a, "frame")? { v.extend(["--frame".into(), n.to_string()]); }
            if bool_arg(a, "quantize", false)? { v.push("--quantize".into()); }
            if bool_arg(a, "validate", false)? { v.push("--validate".into()); }
        }
        "bake" => {
            v.extend(["bake".into(), need(a, "scene")?, "--object".into(), need(a, "object")?, "--out".into(), need(a, "out")?]);
            if let Some(p) = str_arg(a, "pass")? { v.extend(["--pass".into(), p]); }
            if let Some(n) = int_arg(a, "size")? { v.extend(["--size".into(), n.to_string()]); }
        }
        "bake_sim" => {
            v.extend(["bake-sim".into(), need(a, "scene")?, need(a, "frames")?, "--out".into(), need(a, "out")?]);
        }
        "edit" => {
            v.extend(["edit".into(), need(a, "spec")?, "--out".into(), need(a, "out")?]);
        }
        "edit_scene" => {
            v.extend(["edit-scene".into(), need(a, "scene")?, "--patch".into(), need(a, "patch")?]);
            if let Some(o) = str_arg(a, "out")? { v.extend(["--out".into(), o]); }
        }
        "voxel_init" => {
            v.extend(["voxel".into(), "init".into(), need(a, "model")?]);
            if let Some(n) = str_arg(a, "name")? { v.extend(["--name".into(), n]); }
        }
        "voxel_info" => {
            v.extend(["voxel".into(), "info".into(), need(a, "model")?]);
        }
        "voxel_equip" => {
            v.extend(["voxel".into(), "equip".into(), need(a, "model")?, "--slot".into(), need(a, "slot")?, "--item".into(), need(a, "item")?]);
        }
        "voxel_add_cube" => {
            v.extend(["voxel".into(), "add-cube".into(), need(a, "model")?, "--spec".into(), need(a, "spec")?]);
        }
        "voxel_add_accessory" => {
            v.extend(["voxel".into(), "add-accessory".into(), need(a, "model")?, "--spec".into(), need(a, "spec")?]);
            if bool_arg(a, "equip", false)? { v.push("--equip".into()); }
        }
        "voxel_paint" => {
            v.extend(["voxel".into(), "paint".into(), need(a, "model")?, "--ops".into(), need(a, "ops")?]);
        }
        "voxel_export" => {
            v.extend(["voxel".into(), "export".into(), need(a, "model")?, "--out".into(), need(a, "out")?]);
            if bool_arg(a, "studio", false)? { v.push("--studio".into()); }
        }
        "voxel_import_bbmodel" => {
            v.extend(["voxel".into(), "import-bbmodel".into(), need(a, "bbmodel")?, "--out".into(), need(a, "out")?]);
        }
        "draw" => {
            v.extend(["draw".into(), need(a, "scene")?]);
            if let Some(f) = str_arg(a, "frames")? { v.push(f); }
            v.extend(["--out".into(), need(a, "out")?]);
            if let Some(n) = i64_arg(a, "frame")? { v.extend(["--frame".into(), n.to_string()]); }
            if let Some(o) = csv_arg(a, "objects")? { v.extend(["--objects".into(), o]); }
        }
        "trace" => {
            v.extend(["trace".into(), need(a, "image")?, "--out".into(), need(a, "out")?]);
        }
        "condition" => {
            v.extend(["condition".into(), need(a, "scene")?]);
            if let Some(o) = str_arg(a, "out")? { v.extend(["--out".into(), o]); }
            if let Some(l) = str_arg(a, "lods")? { v.extend(["--lods".into(), l]); }
            if let Some(h) = int_arg(a, "hulls")? { v.extend(["--hulls".into(), h.to_string()]); }
            if bool_arg(a, "quantize", false)? { v.push("--quantize".into()); }
        }
        "check_level" => {
            v.extend(["check-level".into(), need(a, "scene")?]);
            if let Some(r) = str_arg(a, "reach")? { v.extend(["--reach".into(), r]); }
            if let Some(s) = str_arg(a, "seed")? { v.extend(["--seed".into(), s]); }
        }
        _ => return Err(format!("ferramenta sem subprocesso: {name}")),
    }
    if let Some(k) = a.keys().find(|k| !tool_keys(name).contains(&k.as_str())) {
        return Err(format!("argumento desconhecido \"{k}\" (válidos: {})", tool_keys(name).join(", ")));
    }
    Ok(v)
}

fn tool_keys(name: &str) -> &'static [&'static str] {
    match name {
        "inspect" => &["scene", "frames", "frame", "object"],
        "check" => &["scene", "frames", "frame", "profile", "max_tris", "objects", "anim", "target"],
        "compare" => &["a", "b", "diff"],
        "measure" => &["scene", "frames", "frame", "action", "objects"],
        "look" => &["scene", "frames", "frame", "frames_list", "out", "views", "objects", "size", "max_side", "quality", "strict", "lens"],
        "stage" => &["scene", "out", "frames_out", "view", "preset", "objects"],
        "render" => &["scene", "frames", "out", "only", "every", "skip_existing", "threads", "video", "profile", "strict"],
        "snapshot" => &["scene", "out", "width", "height", "samples", "quality", "return_image"],
        "export" => &["scene", "frames", "out", "frame", "quantize", "validate"],
        "draw" => &["scene", "frames", "frame", "out", "objects"],
        "trace" => &["image", "out"],
        "condition" => &["scene", "out", "lods", "hulls", "quantize"],
        "check_level" => &["scene", "reach", "seed"],
        "bake" => &["scene", "object", "pass", "size", "out"],
        "bake_sim" => &["scene", "frames", "out"],
        "edit" => &["spec", "out"],
        "edit_scene" => &["scene", "patch", "out", "auto_tx", "expected_sync", "check", "look_out", "export_out", "views", "lens", "strict", "quantize"],
        "voxel_init" => &["model", "name"],
        "voxel_info" => &["model"],
        "voxel_equip" => &["model", "slot", "item"],
        "voxel_add_cube" => &["model", "spec"],
        "voxel_add_accessory" => &["model", "spec", "equip"],
        "voxel_paint" => &["model", "ops"],
        "voxel_export" => &["model", "out", "studio"],
        "voxel_import_bbmodel" => &["bbmodel", "out"],
        _ => &[],
    }
}

/// Roda o próprio executável e devolve (texto combinado, sucesso).
fn run_self_raw(args: &[String]) -> Result<(String, bool), String> {
    let exe = std::env::current_exe().map_err(|e| format!("não achei o executável do lampião: {e}"))?;
    let o = Command::new(exe)
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("falha ao rodar o lampião: {e}"))?;
    let mut t = String::from_utf8_lossy(&o.stderr).into_owned();
    let so = String::from_utf8_lossy(&o.stdout);
    if !so.trim().is_empty() {
        t = if t.trim().is_empty() { so.into_owned() } else { format!("{so}\n{t}") };
    }
    let code = o.status.code().unwrap_or(-1);
    if code != 0 {
        t.push_str(&format!("\n{{\"exit_code\":{code}}}"));
    }
    Ok((t, o.status.success()))
}

fn run_self(args: &[String]) -> Value {
    match run_self_raw(args) {
        Ok((t, ok)) => text(t, !ok),
        Err(e) => text(e, true),
    }
}

fn mime_for_path(p: &str) -> &'static str {
    if p.to_ascii_lowercase().ends_with(".png") { "image/png" } else { "image/jpeg" }
}

// ------------------------------------------------------------------ raízes de escrita e diário

/// Chaves de argumento que gravam arquivo; cada valor presente nelas é conferido contra as raízes de escrita.
const WRITE_ARG_KEYS: &[&str] = &["out", "diff", "video", "frames_out", "look_out", "export_out"];

/// `LAMPIAO_ALLOW_WRITES=any` desliga a restrição; uma lista de caminhos (sintaxe de `PATH`) troca as raízes.
fn write_roots() -> Vec<std::path::PathBuf> {
    match std::env::var_os("LAMPIAO_ALLOW_WRITES") {
        Some(s) if s == "any" => Vec::new(),
        Some(s) if !s.is_empty() => std::env::split_paths(&s).collect(),
        _ => vec![std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."))],
    }
}

/// O caminho é absoluto e cai dentro de uma das raízes. Caminho relativo resolve dentro da raiz corrente.
/// Para um arquivo novo, o ancestral existente mais próximo é que é conferido.
fn write_path_allowed(path: &str, roots: &[std::path::PathBuf]) -> Result<(), String> {
    if roots.is_empty() {
        return Ok(());
    }
    let p = std::path::Path::new(path);
    let abs = if p.is_absolute() { p.to_path_buf() } else { roots[0].join(p) };
    // As raízes também são canonizadas: um caminho passado por env pode atravessar um symlink
    // (/var → /private/var no macOS) e a comparação tem de ser entre formas canônicas.
    let canon: Vec<_> = roots.iter().map(|r| r.canonicalize().unwrap_or_else(|_| r.clone())).collect();
    let mut probe = abs.as_path();
    loop {
        if let Ok(c) = probe.canonicalize() {
            if canon.iter().any(|r| c.starts_with(r)) {
                return Ok(());
            }
            return Err(format!("escrita fora das raízes permitidas: {path} (raízes: {}; use LAMPIAO_ALLOW_WRITES para mudar)",
                roots.iter().map(|r| r.display().to_string()).collect::<Vec<_>>().join(", ")));
        }
        match probe.parent() {
            Some(par) => probe = par,
            None => return Err(format!("caminho de escrita inválido: {path}")),
        }
    }
}

/// Recusa as ferramentas cujo `out`/`diff`/`video` sai das raízes permitidas. Sem raízes (modo liberado), nada é recusado.
fn enforce_write_roots(name: &str, args: &Map<String, Value>, roots: &[std::path::PathBuf]) -> Option<String> {
    if roots.is_empty() {
        return None;
    }
    for key in WRITE_ARG_KEYS {
        if let Some(Value::String(path)) = args.get(*key) {
            if let Err(e) = write_path_allowed(path, roots) {
                return Some(format!("ferramenta \"{name}\": {e}"));
            }
        }
    }
    None
}

/// Envolve uma chamada de tool com os registros do diário (início antes, fim depois).
fn journaled_call(name: &str, args: &Map<String, Value>, read_only: bool, id: &Value) -> Value {
    let roots = write_roots();
    if let Some(msg) = enforce_write_roots(name, args, &roots) {
        let call = crate::journal::start(id, name, args);
        crate::journal::end(&call, name, false, crate::journal::now_secs(), Some(&msg));
        return text(msg, true);
    }
    let t0 = crate::journal::now_secs();
    let call = crate::journal::start(id, name, args);
    let result = call_tool(name, args, read_only);
    let is_err = result.get("isError").and_then(|v| v.as_bool()).unwrap_or(false);
    let err = if is_err { result["content"][0]["text"].as_str() } else { None };
    crate::journal::end(&call, name, !is_err, t0, err);
    result
}

fn call_tool(name: &str, args: &Map<String, Value>, read_only: bool) -> Value {
    if read_only {
        let blocked = !READ_ONLY_TOOLS.contains(&name) || (name == "look" && args.get("out").and_then(|v| v.as_str()).is_some());
        if blocked {
            return text(format!("servidor em modo --read-only: ferramenta \"{name}\" recusada"), true);
        }
    }
    match name {
        "spec" => {
            let topic = str_arg(args, "topic").ok().flatten();
            match crate::agent_ux::get_spec(topic.as_deref()) {
                Ok(s) => text(s, false),
                Err(e) => text(format!("{e:#}"), true),
            }
        }
        "probe" => run_self(&["probe".into()]),
        "doctor" => match crate::agent_ux::run_doctor() {
            Ok(v) => text(serde_json::to_string_pretty(&v).unwrap_or_default(), false),
            Err(e) => text(format!("{e:#}"), true),
        },
        "job" => handle_job(args, read_only),
        "edit_scene" => {
            let fused = args.contains_key("auto_tx")
                || args.contains_key("expected_sync")
                || args.contains_key("check")
                || args.contains_key("look_out")
                || args.contains_key("export_out");
            if fused {
                handle_edit_scene_fused(args, read_only)
            } else {
                match command_args(name, args) {
                    Ok(a) => run_self(&a),
                    Err(e) => text(e, true),
                }
            }
        }
        "look" => {
            let mut cmd = match command_args("look", args) {
                Ok(a) => a,
                Err(e) => return text(e, true),
            };
            let explicit_out = str_arg(args, "out").ok().flatten();
            let (out_path, is_tmp) = match explicit_out {
                Some(p) => (p, false),
                None => {
                    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                    let p = std::env::temp_dir().join(format!("lampiao_look_{}_{seq}.jpg", std::process::id()));
                    let ps = p.to_string_lossy().into_owned();
                    cmd.extend(["--out".into(), ps.clone()]);
                    (ps, true)
                }
            };
            let res = match run_self_raw(&cmd) {
                Ok((t, true)) => match std::fs::read(&out_path) {
                    Ok(bytes) if bytes.len() <= MAX_INLINE_IMAGE_BYTES => text_with_image(t, &bytes, "image/jpeg"),
                    _ => text(t, false),
                },
                Ok((t, false)) => text(t, true),
                Err(e) => text(e, true),
            };
            if is_tmp {
                let _ = std::fs::remove_file(&out_path);
            }
            res
        }
        "snapshot" => {
            let cmd = match command_args("snapshot", args) {
                Ok(a) => a,
                Err(e) => return text(e, true),
            };
            let ret_img = bool_arg(args, "return_image", true).unwrap_or(true);
            let out_path = str_arg(args, "out").ok().flatten().unwrap_or_default();
            match run_self_raw(&cmd) {
                Ok((t, true)) if ret_img && !out_path.is_empty() => match std::fs::read(&out_path) {
                    Ok(bytes) if bytes.len() <= MAX_INLINE_IMAGE_BYTES => {
                        text_with_image(t, &bytes, mime_for_path(&out_path))
                    }
                    _ => text(t, false),
                },
                Ok((t, ok)) => text(t, !ok),
                Err(e) => text(e, true),
            }
        }
        "presets" => text(serde_json::to_string_pretty(&crate::presets::list_presets_json()).unwrap_or_default(), false),
        "tx" => handle_tx(args, read_only),
        "inspect" => {
            if let Some(mode) = args.get("mode").and_then(|v| v.as_str()) {
                return match mode {
                    "presets" => call_tool("presets", args, read_only),
                    "check" => call_tool("check", args, read_only),
                    "measure" => call_tool("measure", args, read_only),
                    "check_level" => call_tool("check_level", args, read_only),
                    _ => {
                        let mut a = args.clone();
                        a.remove("mode");
                        call_tool("inspect", &a, read_only)
                    }
                };
            }
            match (need(args, "scene"), str_arg(args, "frames"), i64_arg(args, "frame"), str_arg(args, "object")) {
                (Ok(sp), Ok(fp), Ok(fr), Ok(obj)) => {
                    match crate::inspect::run_inspect(&sp, fp.as_deref(), fr, obj.as_deref()) {
                        Ok(v) => text(serde_json::to_string_pretty(&v).unwrap_or_default(), false),
                        Err(e) => text(format!("{e:#}"), true),
                    }
                }
                _ => match command_args(name, args) {
                    Ok(a) => run_self(&a),
                    Err(e) => text(e, true),
                },
            }
        }
        "render" => {
            if let Some(mode) = args.get("mode").and_then(|v| v.as_str()) {
                let mut a = args.clone();
                a.remove("mode");
                if mode == "look" {
                    return call_tool("look", &a, read_only);
                }
                return call_tool("render", &a, read_only);
            }
            match command_args(name, args) {
                Ok(a) => run_self(&a),
                Err(e) => text(e, true),
            }
        }
        "export" => {
            if let Some(mode) = args.get("mode").and_then(|v| v.as_str()) {
                let mut a = args.clone();
                a.remove("mode");
                return match mode {
                    "draw" | "condition" | "bake" | "trace" => call_tool(mode, &a, read_only),
                    _ => call_tool("export", &a, read_only),
                };
            }
            match command_args(name, args) {
                Ok(a) => run_self(&a),
                Err(e) => text(e, true),
            }
        }
        "check" | "compare" | "measure" | "stage" | "bake" | "bake_sim" | "edit"
        | "draw" | "trace" | "condition" | "check_level"
        | "voxel_init" | "voxel_info" | "voxel_equip" | "voxel_add_cube" | "voxel_add_accessory"
        | "voxel_paint" | "voxel_export" | "voxel_import_bbmodel" => match command_args(name, args) {
            Ok(a) => run_self(&a),
            Err(e) => text(e, true),
        },
        _ => text(format!("ferramenta desconhecida: \"{name}\""), true),
    }
}

fn reply(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}
fn error(id: Value, code: i64, msg: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": msg.into()}})
}

/// Uma mensagem já decodificada → resposta. Notificações (sem `id`) não têm resposta.
#[allow(dead_code)]
fn handle(req: &Value, read_only: bool) -> Option<Value> {
    handle_opts(req, read_only, false)
}

fn handle_opts(req: &Value, read_only: bool, compact: bool) -> Option<Value> {
    let Some(obj) = req.as_object() else { return Some(error(Value::Null, -32600, "requisição inválida")) };
    let id = obj.get("id").cloned();
    let Some(method) = obj.get("method").and_then(|m| m.as_str()) else {
        return id.map(|id| error(id, -32600, "requisição sem \"method\""));
    };
    let id = id?; // notificação (ex.: notifications/initialized): nunca responder
    let params = obj.get("params").and_then(|p| p.as_object()).cloned().unwrap_or_default();
    Some(match method {
        "initialize" => reply(
            id,
            json!({
                "protocolVersion": PROTOCOL,
                "capabilities": {"tools": {}, "prompts": {}, "resources": {}},
                "serverInfo": {"name": "lampiao", "version": env!("CARGO_PKG_VERSION")},
                "instructions": "Leia `spec` (ou resource lampiao://spec) antes de montar scene.json/frames.jsonl. Use `inspect`, `measure`, `check` e `look` (que devolve contact sheet visual inline) em passos curtos e verificados. `edit_scene` aceita JSON Merge Patch inline e devolve o diff."
            }),
        ),
        "ping" => reply(id, json!({})),
        "tools/list" => reply(id, json!({"tools": if compact { compact_tools() } else { tools() }})),
        "tools/call" => {
            let Some(name) = params.get("name").and_then(|n| n.as_str()) else {
                return Some(error(id, -32602, "tools/call sem \"name\""));
            };
            let args = match params.get("arguments") {
                None | Some(Value::Null) => Map::new(),
                Some(Value::Object(m)) => m.clone(),
                Some(_) => return Some(error(id, -32602, "\"arguments\" precisa ser objeto")),
            };
            reply(id.clone(), journaled_call(name, &args, read_only, &id))
        }
        "prompts/list" => {
            let list: Vec<Value> = PROMPTS
                .iter()
                .map(|(name, desc, (arg, arg_desc), _)| {
                    json!({
                        "name": name,
                        "description": desc,
                        "arguments": [{"name": arg, "description": arg_desc, "required": *name != "review_scene"}]
                    })
                })
                .collect();
            reply(id, json!({"prompts": list}))
        }
        "prompts/get" => {
            let Some(name) = params.get("name").and_then(|n| n.as_str()) else {
                return Some(error(id, -32602, "prompts/get sem \"name\""));
            };
            let Some((_, desc, (arg, _), body)) = PROMPTS.iter().find(|(n, ..)| *n == name) else {
                let valid: Vec<&str> = PROMPTS.iter().map(|(n, ..)| *n).collect();
                return Some(error(id, -32602, format!("prompt desconhecido \"{name}\". Válidos: {}", valid.join(", "))));
            };
            let val = params
                .get("arguments")
                .and_then(|a| a.get(*arg))
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("(não especificado)");
            reply(
                id,
                json!({
                    "description": desc,
                    "messages": [{"role": "user", "content": {"type": "text", "text": body.replace("{arg}", val)}}]
                }),
            )
        }
        "resources/list" => {
            let list: Vec<Value> = RESOURCES
                .iter()
                .map(|(uri, name, desc)| json!({"uri": uri, "name": name, "description": desc, "mimeType": "text/plain"}))
                .collect();
            reply(id, json!({"resources": list}))
        }
        "resources/read" => {
            let Some(uri) = params.get("uri").and_then(|u| u.as_str()) else {
                return Some(error(id, -32602, "resources/read sem \"uri\""));
            };
            match uri {
                "lampiao://spec" => reply(
                    id,
                    json!({"contents": [{"uri": uri, "mimeType": "text/markdown", "text": include_str!("../docs/FORMATO.md")}]}),
                ),
                "lampiao://probe" => match run_self_raw(&["probe".into()]) {
                    Ok((t, _)) => reply(id, json!({"contents": [{"uri": uri, "mimeType": "application/json", "text": t}]})),
                    Err(e) => error(id, -32603, e),
                },
                _ => {
                    let valid: Vec<&str> = RESOURCES.iter().map(|(u, ..)| *u).collect();
                    error(id, -32002, format!("recurso desconhecido \"{uri}\". Válidos: {}", valid.join(", ")))
                }
            }
        }
        _ => error(id, -32601, format!("método não encontrado: {method}")),
    })
}

/// Uma linha do stdin → resposta (ou nada).
#[allow(dead_code)]
fn handle_line(line: &str, read_only: bool) -> Option<Value> {
    handle_line_opts(line, read_only, false)
}

fn handle_line_opts(line: &str, read_only: bool, compact: bool) -> Option<Value> {
    if line.trim().is_empty() {
        return None;
    }
    match serde_json::from_str::<Value>(line) {
        Ok(Value::Array(_)) => Some(error(Value::Null, -32600, "lotes JSON-RPC não são aceitos")),
        Ok(v) => handle_opts(&v, read_only, compact),
        Err(e) => Some(error(Value::Null, -32700, format!("JSON inválido: {e}"))),
    }
}

/// Laço do servidor: lê mensagens do stdin até fechar, responde no stdout.
#[allow(dead_code)]
pub fn run(read_only: bool) -> anyhow::Result<()> {
    run_opts(read_only, false)
}

fn write_response(out: &Mutex<impl Write>, response: &Value) -> std::io::Result<()> {
    let mut out = out.lock().unwrap();
    writeln!(out, "{response}")?;
    out.flush()
}

fn run_stream(input: impl BufRead, output: impl Write + Send, read_only: bool, compact: bool) -> anyhow::Result<()> {
    let out = Mutex::new(output);
    let closed = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let mut pending: Vec<std::thread::ScopedJoinHandle<'_, std::io::Result<()>>> = Vec::new();
        let result = (|| -> anyhow::Result<()> {
            for line in input.lines() {
                let line = line?;
                let mut index = 0;
                while index < pending.len() {
                    if pending[index].is_finished() {
                        pending.swap_remove(index).join().map_err(|_| anyhow::anyhow!("MCP wait thread panicked"))??;
                    } else {
                        index += 1;
                    }
                }
                if !read_only {
                    if let Ok(req) = serde_json::from_str::<Value>(&line) {
                        if req.get("id").is_some() && req["method"] == "tools/call"
                            && req["params"]["name"] == "job"
                            && req["params"]["arguments"]["action"] == "wait"
                        {
                            let args = req["params"]["arguments"].as_object().unwrap();
                            let wait = if pending.len() >= MAX_PENDING_WAITS {
                                Err(format!("job wait: at most {MAX_PENDING_WAITS} concurrent waits per connection"))
                            } else {
                                JobWait::prepare(args, job_store())
                            };
                            match wait {
                                Ok(wait) => {
                                    let out = &out;
                                    let closed = &closed;
                                    pending.push(scope.spawn(move || {
                                        let response = wait.run(job_store(), closed);
                                        write_response(out, &reply(req["id"].clone(), response))
                                    }));
                                }
                                Err(error) => write_response(&out, &reply(req["id"].clone(), text(error, true)))?,
                            }
                            continue;
                        }
                    }
                }
                if let Some(response) = handle_line_opts(&line, read_only, compact) {
                    write_response(&out, &response)?;
                }
            }
            Ok(())
        })();
        {
            let _guard = job_store().jobs.lock().unwrap();
            closed.store(true, Ordering::Release);
            job_store().changed.notify_all();
        }
        for thread in pending {
            thread.join().map_err(|_| anyhow::anyhow!("MCP wait thread panicked"))??;
        }
        result
    })
}

pub fn run_opts(read_only: bool, compact: bool) -> anyhow::Result<()> {
    run_stream(std::io::stdin().lock(), std::io::stdout(), read_only, compact)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn insert_test_job(store: &JobStore) -> String {
        let id = format!("test{}", JOB_SEQ.fetch_add(1, Ordering::Relaxed));
        store.jobs.lock().unwrap().insert(id.clone(), Arc::new(Mutex::new(AsyncJob {
            tool: "export".into(), status: "running".into(), output: None, ok: None,
        })));
        id
    }

    fn wait_args(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    fn job_payload(result: Value) -> Value {
        assert_eq!(result["isError"], false, "{result}");
        serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap()
    }

    #[test]
    fn job_wait_validates_inputs_and_schema() {
        let store = JobStore::default();
        let id = insert_test_job(&store);
        for args in [
            json!({}), json!({"job_id":""}), json!({"job_ids":[]}),
            json!({"job_id":id,"job_ids":[id]}), json!({"job_ids":[id,id]}),
            json!({"job_ids":[null]}), json!({"job_id":"unknown"}),
            json!({"job_id":id,"any":1}), json!({"job_id":id,"timeout_ms":-1}),
            json!({"job_id":id,"timeout_ms":1.5}), json!({"job_id":id,"timeout_ms":60001}),
            json!({"job_id":id,"timeout_ms":null}), json!({"job_id":id,"timeout_ms":"100"}),
            json!({"job_id":id,"timeout_mss":100}),
            json!({"job_ids":vec![id.clone(); MAX_WAIT_JOBS + 1]}),
        ] {
            assert!(JobWait::prepare(&wait_args(args.clone()), &store).is_err(), "{args}");
        }
        let schema = tools();
        let job = schema.as_array().unwrap().iter().find(|tool| tool["name"] == "job").unwrap();
        assert!(job["inputSchema"]["properties"]["action"]["enum"].as_array().unwrap().contains(&json!("wait")));
        assert_eq!(job["inputSchema"]["properties"]["timeout_ms"]["maximum"], MAX_WAIT_MS);
    }

    #[test]
    fn job_wait_any_all_timeout_and_collection_snapshots() {
        let store = JobStore::default();
        let first = insert_test_job(&store);
        let second = insert_test_job(&store);
        let args = wait_args(json!({"job_ids":[second,first],"timeout_ms":0}));
        let wait = JobWait::prepare(&args, &store).unwrap();
        let closed = AtomicBool::new(false);
        let initial = job_payload(wait.run(&store, &closed));
        assert_eq!(initial["timed_out"], true);
        assert_eq!(initial["completed_ids"], json!([]));
        store.complete(&first, Ok(("large output".into(), true)));
        let partial = job_payload(wait.run(&store, &closed));
        assert_eq!(partial["timed_out"], true);
        assert_eq!(partial["all_done"], false);
        assert_eq!(partial["completed_ids"], json!([first]));
        let any = JobWait::prepare(&wait_args(json!({"job_ids":[second,first],"any":true,"timeout_ms":0})), &store).unwrap();
        assert_eq!(job_payload(any.run(&store, &closed))["timed_out"], false);
        store.complete(&second, Err("failed to start".into()));
        store.jobs.lock().unwrap().remove(&first);
        let complete = job_payload(wait.run(&store, &closed));
        assert_eq!(complete["all_done"], true);
        assert_eq!(complete["timed_out"], false);
        assert_eq!(complete["completed_ids"], json!([second,first]));
        assert_eq!(complete["jobs"][0]["status"], "error");
        assert_eq!(complete["jobs"][0]["ok"], false);
        assert_eq!(complete["jobs"][1]["ok"], true);
        assert!(complete["jobs"][1].get("output").is_none());
    }

    #[test]
    fn job_wait_notifies_multiple_waiters_and_respects_deadlines() {
        let store = JobStore::default();
        let id = insert_test_job(&store);
        let closed = AtomicBool::new(false);
        let start = Instant::now();
        let timeout = JobWait::prepare(&wait_args(json!({"job_id":id,"timeout_ms":10})), &store).unwrap();
        assert_eq!(job_payload(timeout.run(&store, &closed))["timed_out"], true);
        assert!(start.elapsed() >= Duration::from_millis(10));
        assert_eq!(store.jobs.lock().unwrap()[&id].lock().unwrap().status, "running");
        let waits: Vec<_> = (0..3).map(|_| JobWait::prepare(&wait_args(json!({"job_id":id,"timeout_ms":2000})), &store).unwrap()).collect();
        std::thread::scope(|scope| {
            let handles: Vec<_> = waits.iter().map(|wait| scope.spawn(|| wait.run(&store, &closed))).collect();
            store.complete(&id, Ok(("done".into(), true)));
            for handle in handles {
                assert_eq!(job_payload(handle.join().unwrap())["timed_out"], false);
            }
        });
    }

    #[test]
    fn job_cancel_preserves_terminal_results_and_wakes_waiters() {
        let store = job_store();
        let id = insert_test_job(store);
        let wait = JobWait::prepare(&wait_args(json!({"job_id":id,"timeout_ms":2000})), store).unwrap();
        std::thread::scope(|scope| {
            let handle = scope.spawn(|| wait.run(store, &AtomicBool::new(false)));
            assert_eq!(handle_job(&wait_args(json!({"action":"cancel","job_id":id})), false)["isError"], false);
            store.complete(&id, Ok(("late result".into(), true)));
            let result = job_payload(handle.join().unwrap());
            assert_eq!(result["jobs"][0]["status"], "canceled");
            assert_eq!(result["jobs"][0]["ok"], false);
            assert_eq!(result["timed_out"], false);
        });
        store.jobs.lock().unwrap().remove(&id);
        for ok in [true, false] {
            let id = insert_test_job(store);
            store.complete(&id, Ok(("result".into(), ok)));
            assert_eq!(handle_job(&wait_args(json!({"action":"cancel","job_id":id})), false)["isError"], true);
            let collected = handle_job(&wait_args(json!({"action":"collect","job_id":id})), false);
            let payload: Value = serde_json::from_str(collected["content"][0]["text"].as_str().unwrap()).unwrap();
            assert_eq!(payload["status"], if ok { "done" } else { "error" });
            assert_eq!(payload["output"], "result");
        }
    }

    #[cfg(unix)]
    #[test]
    fn job_wait_keeps_transport_responsive_and_bounds_concurrency() {
        use std::os::unix::net::UnixStream;
        let id = insert_test_job(job_store());
        let (mut client, server) = UnixStream::pair().unwrap();
        client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let mut reader = std::io::BufReader::new(client.try_clone().unwrap());
        let handle = std::thread::spawn(move || run_stream(std::io::BufReader::new(server.try_clone().unwrap()), server, false, false));
        for request in 0..=MAX_PENDING_WAITS {
            writeln!(client, "{}", json!({"id":request,"method":"tools/call","params":{"name":"job","arguments":{"action":"wait","job_id":id,"timeout_ms":60000}}})).unwrap();
        }
        writeln!(client, "{}", json!({"id":"ping","method":"ping"})).unwrap();
        let mut receive = || {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            serde_json::from_str::<Value>(&line).unwrap()
        };
        let rejected = receive();
        assert_eq!(rejected["id"], MAX_PENDING_WAITS);
        assert_eq!(rejected["result"]["isError"], true);
        assert_eq!(receive()["id"], "ping");
        writeln!(client, "{}", json!({"id":"cancel","method":"tools/call","params":{"name":"job","arguments":{"action":"cancel","job_id":id}}})).unwrap();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..=MAX_PENDING_WAITS {
            let response = receive();
            assert!(seen.insert(response["id"].to_string()));
            if response["id"] != "cancel" {
                let payload = job_payload(response["result"].clone());
                assert_eq!(payload["timed_out"], false);
                assert_eq!(payload["jobs"][0]["status"], "canceled");
            }
        }
        client.shutdown(std::net::Shutdown::Write).unwrap();
        handle.join().unwrap().unwrap();
        job_store().jobs.lock().unwrap().remove(&id);
    }

    #[cfg(unix)]
    #[test]
    fn job_wait_disconnect_releases_waiters() {
        use std::os::unix::net::UnixStream;
        let id = insert_test_job(job_store());
        let (mut client, server) = UnixStream::pair().unwrap();
        client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let result = run_stream(std::io::BufReader::new(server.try_clone().unwrap()), server, false, false);
            done_tx.send(result).unwrap();
        });
        writeln!(client, "{}", json!({"id":1,"method":"tools/call","params":{"name":"job","arguments":{"action":"wait","job_id":id,"timeout_ms":60000}}})).unwrap();
        writeln!(client, "{}", json!({"id":2,"method":"ping"})).unwrap();
        let mut reader = std::io::BufReader::new(client.try_clone().unwrap());
        let mut response = String::new();
        reader.read_line(&mut response).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&response).unwrap()["id"], 2);
        client.shutdown(std::net::Shutdown::Write).unwrap();
        response.clear();
        reader.read_line(&mut response).unwrap();
        let interrupted: Value = serde_json::from_str(&response).unwrap();
        assert_eq!(interrupted["id"], 1);
        assert_eq!(interrupted["result"]["isError"], true);
        done_rx.recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
        handle.join().unwrap();
        assert_eq!(job_store().jobs.lock().unwrap()[&id].lock().unwrap().status, "running");
        job_store().jobs.lock().unwrap().remove(&id);
    }

    #[test]
    fn job_wait_zero_timeout_returns_snapshot_after_input_eof() {
        let id = insert_test_job(job_store());
        let request = json!({"id":1,"method":"tools/call","params":{"name":"job","arguments":{"action":"wait","job_id":id,"timeout_ms":0}}});
        let mut output = Vec::new();
        run_stream(std::io::Cursor::new(request.to_string()), &mut output, false, false).unwrap();
        let result: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(job_payload(result["result"].clone())["timed_out"], true);
        job_store().jobs.lock().unwrap().remove(&id);
    }

    #[test]
    fn job_wait_read_only_and_notifications_preserve_protocol() {
        let request = json!({"id":1,"method":"tools/call","params":{"name":"job","arguments":{"action":"wait","job_id":"unknown","timeout_ms":0}}});
        let mut output = Vec::new();
        run_stream(std::io::Cursor::new(request.to_string()), &mut output, true, false).unwrap();
        let result: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(result["result"]["isError"], true);
        assert!(result["result"]["content"][0]["text"].as_str().unwrap().contains("read-only"));
        let mut notification = request;
        notification.as_object_mut().unwrap().remove("id");
        output.clear();
        run_stream(std::io::Cursor::new(notification.to_string()), &mut output, false, false).unwrap();
        assert!(output.is_empty());
    }

    #[test]
    fn base64_rfc4648() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn notificacao_nao_tem_resposta() {
        assert!(handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#, false).is_none());
        assert!(handle_line("", false).is_none());
    }

    #[test]
    fn compare_e_target_aparecem_no_schema() {
        let r = handle_line(r#"{"jsonrpc":"2.0","id":"a","method":"tools/list"}"#, false).unwrap();
        let tools = r["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert!(names.contains(&"compare"), "compare ausente do tools/list");
        let check = tools.iter().find(|t| t["name"] == "check").unwrap();
        assert!(check["inputSchema"]["properties"].get("target").is_some());
        let cmp = tools.iter().find(|t| t["name"] == "compare").unwrap();
        assert_eq!(cmp["inputSchema"]["required"], json!(["a", "b"]));
    }

    #[test]
    fn chamada_de_compare_despacha_o_subcomando() {
        // duas imagens reais, de tamanhos iguais; o caminho tool → args é conferido, e o subcomando roda
        // direto (em teste, run_self despacharia o binário de testes, que não sabe falar o CLI)
        let tmp = std::env::temp_dir().join(format!("lampiao-cmp-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let pa = tmp.join("a.png");
        let pb = tmp.join("b.png");
        image::RgbaImage::from_raw(2, 1, vec![10, 20, 30, 255, 1, 2, 3, 255]).unwrap().save(&pa).unwrap();
        image::RgbaImage::from_raw(2, 1, vec![10, 20, 30, 255, 1, 2, 4, 255]).unwrap().save(&pb).unwrap();
        let mut args = Map::new();
        args.insert("a".into(), json!(pa.to_str().unwrap()));
        args.insert("b".into(), json!(pb.to_str().unwrap()));
        args.insert("diff".into(), json!(tmp.join("d.png").to_str().unwrap()));
        let argv = command_args("compare", &args).unwrap();
        assert_eq!(argv[0], "compare");
        assert_eq!(&argv[3..], &["--diff".to_string(), tmp.join("d.png").to_string_lossy().to_string()]);
        crate::compare::run_cli(&std::iter::once("lampiao".to_string()).chain(argv).collect::<Vec<_>>()).unwrap();
        assert!(tmp.join("d.png").is_file(), "a imagem de diferença não foi gravada");
        // argumento desconhecido é recusado como os das outras tools
        let r = handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"compare","arguments":{"a":"x.png","b":"y.png","zzz":1}}}"#, false).unwrap();
        assert_eq!(r["result"]["isError"], true);
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn raizes_de_escrita_confinam_o_out() {
        let tmp = std::env::temp_dir().join(format!("lampiao-roots-{}", std::process::id()));
        std::fs::create_dir_all(tmp.join("projeto")).unwrap();
        let roots = vec![tmp.clone()];
        // relativo dentro da raiz: ok (mesmo com o arquivo ainda inexistente)
        assert!(write_path_allowed("out/f.png", &roots).is_ok());
        // absoluto dentro: ok
        assert!(write_path_allowed(tmp.join("projeto/x.png").to_str().unwrap(), &roots).is_ok());
        // fora: recusado
        assert!(write_path_allowed("/etc/lampiao.png", &roots).is_err());
        assert!(write_path_allowed("../fora.png", &roots).is_err());
        // sem raízes (LAMPIAO_ALLOW_WRITES=any): tudo passa
        assert!(write_path_allowed("/etc/lampiao.png", &[]).is_ok());
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn enforcement_recusa_somente_as_chaves_que_gravam() {
        let roots = vec![std::path::PathBuf::from("/raiz-ficticia")];
        let mut args = Map::new();
        args.insert("out".into(), json!("/etc/x.png"));
        assert!(enforce_write_roots("render", &args, &roots).is_some());
        args.clear();
        args.insert("scene".into(), json!("/etc/scene.json")); // entrada, não saída
        assert!(enforce_write_roots("render", &args, &roots).is_none());
    }

    #[test]
    fn erros_do_protocolo() {
        assert_eq!(handle_line("{oops", false).unwrap()["error"]["code"], -32700);
        assert_eq!(handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"x/y"}"#, false).unwrap()["error"]["code"], -32601);
        assert_eq!(handle_line(r#"[1]"#, false).unwrap()["error"]["code"], -32600);
    }

    #[test]
    fn initialize_tools_prompts_resources() {
        let r = handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#, false).unwrap();
        assert_eq!(r["id"], 1);
        assert_eq!(r["result"]["protocolVersion"], PROTOCOL);
        assert!(r["result"]["capabilities"]["prompts"].is_object());
        assert!(r["result"]["capabilities"]["resources"].is_object());

        let r = handle_line(r#"{"jsonrpc":"2.0","id":"a","method":"tools/list"}"#, false).unwrap();
        let names: Vec<&str> = r["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
        for expected in ["spec", "probe", "inspect", "check", "measure", "look", "stage", "render", "edit_scene", "export"] {
            assert!(names.contains(&expected), "falta tool {expected}");
        }

        let p = handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"prompts/list"}"#, false).unwrap();
        assert!(p["result"]["prompts"].as_array().unwrap().len() >= 5);

        let pg = handle_line(
            r#"{"jsonrpc":"2.0","id":3,"method":"prompts/get","params":{"name":"print_ready","arguments":{"scene":"peca.json"}}}"#,
            false,
        )
        .unwrap();
        assert!(pg["result"]["messages"][0]["content"]["text"].as_str().unwrap().contains("peca.json"));

        let rl = handle_line(r#"{"jsonrpc":"2.0","id":4,"method":"resources/list"}"#, false).unwrap();
        assert_eq!(rl["result"]["resources"].as_array().unwrap().len(), 2);

        let rr = handle_line(r#"{"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"lampiao://spec"}}"#, false).unwrap();
        assert!(!rr["result"]["contents"][0]["text"].as_str().unwrap().is_empty());
    }

    #[test]
    fn read_only_blocks_mutations() {
        let r = handle_line(
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"edit_scene","arguments":{"scene":"s.json","patch":"{}"}}}"#,
            true,
        )
        .unwrap();
        assert_eq!(r["result"]["isError"], true);
        assert!(r["result"]["content"][0]["text"].as_str().unwrap().contains("read-only"));

        let r = handle_line(
            r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"look","arguments":{"scene":"s.json","out":"x.jpg"}}}"#,
            true,
        )
        .unwrap();
        assert_eq!(r["result"]["isError"], true);
    }

    #[test]
    fn argumentos_viram_linha_de_comando() {
        let a = |j: &str| serde_json::from_str::<Map<String, Value>>(j).unwrap();
        assert_eq!(
            command_args("inspect", &a(r#"{"scene":"s.json","object":"Cube","frame":5}"#)).unwrap(),
            ["inspect", "s.json", "--frame", "5", "--object", "Cube"]
        );
        assert_eq!(
            command_args("check", &a(r#"{"scene":"s.json","profile":"print","max_tris":5000,"objects":["A","B"]}"#)).unwrap(),
            ["check", "s.json", "--profile", "print", "--max-tris", "5000", "--objects", "A,B"]
        );
        assert_eq!(
            command_args("measure", &a(r#"{"scene":"s.json","action":"distance","objects":["A","B"]}"#)).unwrap(),
            ["measure", "s.json", "--action", "distance", "--objects", "A,B"]
        );
        assert_eq!(
            command_args("look", &a(r#"{"scene":"s.json","views":["iso","front"],"size":256}"#)).unwrap(),
            ["look", "s.json", "--views", "iso,front", "--size", "256"]
        );
        assert_eq!(
            command_args("stage", &a(r#"{"scene":"s.json","preset":"dark","view":"front","frames_out":"f.jsonl"}"#)).unwrap(),
            ["stage", "s.json", "--frames-out", "f.jsonl", "--view", "front", "--preset", "dark"]
        );
        assert_eq!(
            command_args("render", &a(r#"{"scene":"s.json","frames":"f.jsonl","out":"o","only":"1-3","every":2,"skip_existing":true,"threads":8}"#)).unwrap(),
            ["render", "s.json", "f.jsonl", "--out", "o", "--only", "1-3", "--every", "2", "--skip-existing", "--threads", "8"]
        );
        assert_eq!(
            command_args("snapshot", &a(r#"{"scene":"s.json","out":"x.png","width":640}"#)).unwrap(),
            ["snapshot", "s.json", "--out", "x.png", "--width", "640"]
        );
        assert!(command_args("render", &a(r#"{"scene":"s.json"}"#)).unwrap_err().contains("frames"));
        assert!(command_args("render", &a(r#"{"scene":"s","frames":"f","quality":3}"#)).unwrap_err().contains("quality"));
        let r = handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"render","arguments":{}}}"#, false).unwrap();
        assert_eq!(r["result"]["isError"], true);
    }

    fn check_compact_budget(tools: &Value) -> Result<(), String> {
        let bytes = serde_json::to_vec(tools).unwrap().len();
        if bytes > 3200 {
            return Err(format!("compact MCP: {bytes} UTF-8 bytes exceeds 3200"));
        }
        for tool in tools.as_array().unwrap() {
            let bytes = serde_json::to_vec(tool).unwrap().len();
            if bytes > 700 {
                return Err(format!("compact MCP {}: {bytes} UTF-8 bytes exceeds 700", tool["name"]));
            }
        }
        Ok(())
    }

    #[test]
    fn compact_schema_budget() {
        let tools = compact_tools();
        check_compact_budget(&tools).unwrap();
        let mut oversized = tools.clone();
        oversized[0]["description"] = json!("á".repeat(1700));
        assert!(check_compact_budget(&oversized).unwrap_err().contains("3200"));
        let mut oversized_tool = json!([tools[0].clone()]);
        oversized_tool[0]["description"] = json!("x".repeat(701));
        assert!(check_compact_budget(&oversized_tool).unwrap_err().contains("700"));
    }

    #[test]
    fn mcp_compact_tx_e_presets() {
        let comp = handle_line_opts(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#, false, true).unwrap();
        assert_eq!(comp["result"]["tools"].as_array().unwrap().len(), 6);

        let pr = handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"presets","arguments":{}}}"#, true).unwrap();
        assert_eq!(pr["result"]["isError"], false);
        assert!(pr["result"]["content"][0]["text"].as_str().unwrap().contains("brushed_steel"));

        // Transações O(1) save -> edit -> diff -> rollback
        let tmp = std::env::temp_dir().join(format!("lampiao_tx_test_{}.json", std::process::id()));
        let orig = r#"{"width":64,"height":64,"objects":[]}"#;
        std::fs::write(&tmp, orig).unwrap();
        let p = tmp.to_string_lossy().to_string();

        let s1 = handle_line(&json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"tx","arguments":{"action":"save","scene":p,"tag":"v0"}}}).to_string(), false).unwrap();
        assert_eq!(s1["result"]["isError"], false);
        std::fs::write(&tmp, r#"{"width":128,"height":64,"objects":[]}"#).unwrap();

        let df = handle_line(&json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"tx","arguments":{"action":"diff","scene":p,"tag":"v0"}}}).to_string(), false).unwrap();
        assert_eq!(df["result"]["isError"], false);

        let rb = handle_line(&json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"tx","arguments":{"action":"rollback","scene":p,"tag":"v0"}}}).to_string(), false).unwrap();
        assert_eq!(rb["result"]["isError"], false);
        assert_eq!(std::fs::read_to_string(&tmp).unwrap(), orig);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn mcp_spec_topic_job_list_e_stale_sync() {
        let sp = handle_line(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"spec","arguments":{"topic":"core"}}}"#,
            true,
        )
        .unwrap();
        assert_eq!(sp["result"]["isError"], false);
        assert!(sp["result"]["content"][0]["text"].as_str().unwrap().contains("Lampião Core Spec"));

        let jl = handle_line(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"job","arguments":{"action":"list"}}}"#,
            false,
        )
        .unwrap();
        assert_eq!(jl["result"]["isError"], false);

        // Stale sync guard
        let tmp = std::env::temp_dir().join(format!("lampiao_stale_test_{}.json", std::process::id()));
        std::fs::write(&tmp, r#"{"width":64,"height":64,"objects":[]}"#).unwrap();
        let p = tmp.to_string_lossy().to_string();
        let stale = handle_line(
            &json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"edit_scene","arguments":{"scene":p,"patch":"{}","expected_sync":"0000000000000000"}}}).to_string(),
            false,
        )
        .unwrap();
        assert_eq!(stale["result"]["isError"], true);
        assert!(stale["result"]["content"][0]["text"].as_str().unwrap().contains("stale_scene"));
        let _ = std::fs::remove_file(&tmp);
    }
}
