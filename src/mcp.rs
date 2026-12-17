//! Lampião MCP (Model Context Protocol) server: `lampiao mcp [--read-only]` speaks JSON-RPC 2.0 over stdio
//! (one message per line) and exposes tools (with inline image results in `look`), prompts and resources.
//! Heavy commands run this same executable as a subprocess, so the server's stdout stays reserved for the protocol.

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

const READ_ONLY_TOOLS: &[&str] = &["commands", "spec", "probe", "doctor", "presets", "inspect", "check", "measure", "look", "check_level", "voxel_info", "qto", "diff", "clash"];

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
    if let Some(t) = str_arg(args, "confirm").ok().flatten() {
        cmd.extend(["--confirm".into(), t]);
    }
    if let Some(i) = json_or_str_arg(args, "identity") {
        cmd.extend(["--identity".into(), i]);
    }
    if bool_arg(args, "dry_run", false).unwrap_or(false) {
        cmd.push("--dry-run".into());
        return match run_self_raw(&cmd) {
            Ok((t, ok)) => text(t, !ok),
            Err(e) => text(e, true),
        };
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

/// O(1) in-memory transactional snapshots per scene path (`tx` action: save | rollback | diff | list).
fn tx_store() -> &'static Mutex<HashMap<String, Vec<(String, String)>>> {
    static STORE: OnceLock<Mutex<HashMap<String, Vec<(String, String)>>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn handle_tx(args: &Map<String, Value>, read_only: bool) -> Value {
    let action = match str_arg(args, "action") {
        Ok(Some(a)) => a,
        Ok(None) => return text("tx: missing \"action\" (save|rollback|diff|list)", true),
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
                Err(e) => return text(format!("tx save: reading {scene}: {e}"), true),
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
                return text("tx rollback blocked in --read-only", true);
            }
            let Some(list) = store.get_mut(&scene) else {
                return text("tx rollback: no snapshot saved for this scene", true);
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
                return text(format!("tx rollback: snapshot \"{tag}\" not found"), true);
            };
            match std::fs::write(&scene, content.as_bytes()) {
                Ok(()) => text(json!({"ev": "tx_rollback", "scene": scene, "tag": name, "remaining": list.len()}).to_string(), false),
                Err(e) => text(format!("tx rollback: writing {scene}: {e}"), true),
            }
        }
        "diff" => {
            let Some(list) = store.get(&scene) else {
                return text("tx diff: no snapshot saved", true);
            };
            let snap = if tag.is_empty() { list.last() } else { list.iter().rev().find(|(k, _)| k == &tag) };
            let Some((name, before_txt)) = snap else {
                return text(format!("tx diff: snapshot \"{tag}\" not found"), true);
            };
            let after_txt = match std::fs::read_to_string(&scene) {
                Ok(c) => c,
                Err(e) => return text(format!("tx diff: reading {scene}: {e}"), true),
            };
            let before_v: Value = serde_json::from_str(before_txt).unwrap_or(Value::Null);
            let after_v: Value = serde_json::from_str(&after_txt).unwrap_or(Value::Null);
            let diff = crate::inspect::diff_scene_json(&before_v, &after_v);
            text(json!({"ev": "tx_diff", "scene": scene, "tag": name, "diff": diff}).to_string(), false)
        }
        other => text(format!("tx: invalid action \"{other}\" (use save|rollback|diff|list)"), true),
    }
}

/// Compact MCP schema (6 tools, 3200-byte UTF-8 budget; today ~1920, largest tool ~430),
/// enabled by `lampiao mcp --compact`. See `tests::compact_schema_budget`.
fn compact_tools() -> Value {
    json!([
        {
            "name": "inspect",
            "description": "Inspects the scene (summary, mesh/contact check, bounds/overlaps, check_level or PBR presets).",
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
            "description": "Applies a JSON Merge Patch (RFC 7396) to scene.json, validates it and returns the diff.",
            "inputSchema": {
                "type": "object",
                "properties": {"scene": {"type": "string"}, "patch": {"type": "string"}, "out": {"type": "string"}, "dry_run": {"type": "boolean"}, "confirm": {"type": "string"}},
                "required": ["scene", "patch"]
            }
        },
        {
            "name": "tx",
            "description": "O(1) in-memory transactional snapshots of scene.json (save|rollback|diff|list).",
            "inputSchema": {
                "type": "object",
                "properties": {"action": {"type": "string"}, "scene": {"type": "string"}, "tag": {"type": "string"}},
                "required": ["action", "scene"]
            }
        },
        {
            "name": "render",
            "description": "Renders an inline visual contact sheet (mode=look) or frames/video (mode=render), optional --strict.",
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
            "description": "Exports a mesh (.glb/.3mf/.usdz/.obj/.stl), SVG blueprint (draw), UV/ORM bake or condition.",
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
            "description": "Prints the scene.json/frames.jsonl format or the GPU probe.",
            "inputSchema": {"type": "object", "properties": {}}
        }
    ])
}

/// Tool names allowed under `--read-only` (for the command index).
pub(crate) fn read_only_tools() -> &'static [&'static str] {
    READ_ONLY_TOOLS
}

/// The full tool list (for the command index).
pub(crate) fn tool_list() -> Value {
    tools()
}

/// argv for a `{"commandId", "arguments"}` envelope: the subprocess tools translate as in `call_tool`,
/// plus the in-process ones that also exist on the CLI. `job`/`tx` live only in the MCP server.
pub(crate) fn envelope_args(name: &str, a: &Map<String, Value>) -> Result<Vec<String>, String> {
    let only = |keys: &[&str]| match a.keys().find(|k| !keys.contains(&k.as_str())) {
        Some(k) => Err(format!("unknown argument \"{k}\" (valid: {})", keys.join(", "))),
        None => Ok(()),
    };
    match name {
        "spec" => {
            only(&["topic"])?;
            let mut v = vec!["spec".to_string()];
            if let Some(t) = str_arg(a, "topic")? { v.extend(["--topic".into(), t]); }
            Ok(v)
        }
        "probe" | "doctor" | "presets" => {
            only(&[])?;
            Ok(vec![name.to_string()])
        }
        "commands" => {
            only(&["name"])?;
            let mut v = vec!["commands".to_string()];
            if let Some(n) = str_arg(a, "name")? { v.extend(["--name".into(), n]); }
            Ok(v)
        }
        "job" | "tx" => Err(format!("\"{name}\" exists only in the MCP server (lampiao mcp)")),
        _ => command_args(name, a),
    }
}

fn tools() -> Value {
    json!([
        {
            "name": "commands",
            "description": "Generated index of every operation: CLI subcommands and MCP tools with arguments, read-only flag and the {commandId, arguments} envelope. name= returns one entry.",
            "inputSchema": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "one commandId or CLI subcommand"}},
                "additionalProperties": false
            }
        },
        {
            "name": "sfx",
            "description": "Synthesized sound effect as a 48 kHz WAV, no sample files: whoosh, swish, impact, thud, boom, pop, click, ding, riser, rumble, footstep, blip (preset list returns them with their use). The same preset, seed and pitch give the same samples. Audio tracks in scene.json/edit.json take the same {sfx, seed, pitch} directly.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": {"type": "string", "description": "preset name, or list"},
                    "out": {"type": "string", "description": "output .wav (not needed for list)"},
                    "seed": {"type": "integer", "minimum": 0, "description": "another noise pattern (0)"},
                    "pitch": {"type": "number", "description": "0.25..4: scales the frequencies and the length inversely (1)"},
                    "volume": {"type": "number", "description": "gain on the normalized preset (1)"}
                },
                "required": ["preset"],
                "additionalProperties": false
            }
        },
        {
            "name": "beats",
            "description": "Soundtrack hits as markers: onsets (spectral flux peaks: drum hits, notes, words), tempo (BPM) and the beat grid of a WAV, written as {bpm, beats, onsets, markers: {b1.., o1..}} in video seconds (frame 1 = 0 s). A scene merges the markers with \"markers_from\": [\"beats.json\"] and anim keys take \"@b4\" or \"@o12-2\" (2 frames before) as their frame, so cuts and hits land on the music.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "audio": {"type": "string", "description": "WAV file (PCM 8/16/24/32-bit or float)"},
                    "out": {"type": "string", "description": "output beats.json"},
                    "fps": {"type": "number", "description": "also list beat_frames at this fps"},
                    "start": {"type": "number", "description": "video time in s where the audio starts (0)"},
                    "min_gap": {"type": "number", "description": "minimum seconds between onsets (0.1)"},
                    "sensitivity": {"type": "number", "description": "> 1 finds softer onsets (1)"}
                },
                "required": ["audio", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "export_geonodes",
            "description": "Writes an object's Lampião nodes modifier as a Geometry Script program (the Blender 5.2+ extension that turns Python into Geometry Nodes), so the graph opens in Blender as real, editable nodes. Curves Lampião computes (catenary, fillet, Hobby) become poly curve objects read with Object Info; nodes without a Blender counterpart pass their input through. Returns warnings naming each approximation. The other way, a scene mesh {\"prim\": \"geometry_script\", \"path\": \"tree.py\", \"tree\": name, \"params\": {input: value}} runs a Geometry Script program in Blender into a cached GLB.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "scene.json (absolute path)"},
                    "object": {"type": "string", "description": "object with a nodes modifier"},
                    "modifier": {"type": "integer", "minimum": 0, "description": "which nodes modifier of the object (0)"},
                    "tree": {"type": "string", "description": "name of the Blender node tree (\"<object> nodes\")"},
                    "out": {"type": "string", "description": "the .py program to write"}
                },
                "required": ["scene", "object", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "camera_match",
            "description": "The camera that took a photo, from points marked on it whose world positions are known (table corners, a door frame...), so a model renders into the photo: fits position, target and lens (36 mm sensor, image up = world +Z, no roll) by least squares on the reprojection error from many starting views. points is a JSON file {width, height, points: [{name, px: [x, y] from the top-left, world: [x, y, z]}]}; 4+ points spread over the picture, 6+ off one plane to pin the lens too. Returns cam {pos, target, lens} (a frames.jsonl cam), rms_px, per-point error_px and hints (a swapped point, tilted horizon, lens distortion); out writes {f, cam, width, height} as a frames line.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "points": {"type": "string", "description": "points.json (absolute path)"},
                    "image": {"type": "string", "description": "the photo, to read its size instead of width/height"},
                    "lens": {"type": "number", "exclusiveMinimum": 0, "description": "known focal length in mm (36 mm sensor); otherwise fitted"},
                    "out": {"type": "string", "description": "frames.jsonl line to write with the camera"},
                    "frame": {"type": "integer", "description": "frame number of that line (1)"}
                },
                "required": ["points"],
                "additionalProperties": false
            }
        },
        {
            "name": "lipsync",
            "description": "Speech performance as frames.jsonl morph tracks, English or Portuguese: mouth shape keys (jaw_open + visemes aa/ih/ou/ee/oh) from a voice WAV and its transcript, plus optional seeded blinks and a held expression. The audio gives the speech islands (the mouth shuts in pauses and breaths), loudness and hissing consonants; the text gives the syllables (lips close on m/b/p), aligned clause by clause (neighbouring stretches of speech grouped when the counts differ). Text alone is timed at an average speaking rate (previs); audio alone takes its vowel colour from the spectrum. lines = several clips (lines of dialogue, several characters) in one call. names: autorig (auto-rig facial keys, default), vrm or jaw; map renames or drops keys (aa=Mouth_A,jaw=-). perform adds a small seeded head motion (nods on stressed words, slow sway; on the object's rot, or on head_bone), brow_raise on stressed words and, with blink, blinks in the pauses. With scene, the result warns about shape keys the target GLB lacks. Frame first (1) is video time 0, so start matches the audio track's start.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "out": {"type": "string", "description": "output frames.jsonl"},
                    "audio": {"type": "string", "description": "voice WAV (PCM 8/16/24/32-bit or float); omit for text-only timing"},
                    "text": {"type": "string", "description": "transcript (improves shapes and closures)"},
                    "lang": {"type": "string", "enum": ["auto", "pt", "en"], "description": "transcript language (auto; pin it for lines of a few words); with lines, the default of each entry"},
                    "object": {"type": ["string", "integer"], "description": "object index, or its name with scene"},
                    "scene": {"type": "string", "description": "scene.json: resolves object names and gives fps"},
                    "start": {"type": "number", "description": "video time in s where the line starts (0)"},
                    "fps": {"type": "number", "description": "frames per second (scene fps, else 24)"},
                    "first": {"type": "integer", "description": "frame number at video time 0 (1)"},
                    "names": {"type": "string", "enum": ["autorig", "vrm", "jaw"], "description": "morph key set (autorig)"},
                    "map": {"type": "string", "description": "key renames: jaw, aa, ih, ou, ee, oh, blink_l, blink_r, brow = name or - to drop"},
                    "blink": {"type": "boolean", "description": "seeded natural blinks over each object's lines"},
                    "seed": {"type": "integer", "minimum": 0, "description": "blink and head-motion pattern (0)"},
                    "perform": {"type": "boolean", "description": "head nods and sway, brow raises on stressed words, blinks in pauses (with blink)"},
                    "head_bone": {"type": "string", "description": "with perform: rotate this bone instead of the whole object (whose rot must be numeric in scene)"},
                    "expr": {"type": "object", "additionalProperties": {"type": "number"}, "description": "held expression, morph key -> weight, eased in and out"},
                    "words": {"type": "array", "items": {"type": "number"}, "description": "known start of every word in s of the audio (e.g. TTS word boundaries), one per word; replaces the estimate"},
                    "lines": {"type": "array", "description": "several clips instead of audio/text/object/start/lang/expr: each {object, audio?, text?, lang?, start?, expr?, words?}", "items": {"type": "object"}},
                    "into": {"type": "string", "description": "existing frames.jsonl to merge the morph keys (and perform's rot/bones) into; other keys kept, an already animated rot or bone is refused"},
                    "timeline": {"type": "string", "description": "also write the islands and timed syllables as JSON"},
                    "markers": {"type": "string", "description": "also write one marker per spoken word ({\"markers\": {\"w1_hello\": s}}) for scene markers_from, so anim keys can land on a word (\"@w1_hello\")"}
                },
                "required": ["out"],
                "additionalProperties": false
            }
        },
        {
            "name": "shot",
            "description": "Camera moves as a camera track: reads a shot list (static, dolly, orbit, handheld with seeded shake, dolly_zoom where the lens follows the distance so the subject keeps its size; each with frames, lens/lens_to, ease, fstop/focus, shake) and writes one {f, cam} line per frame. into merges the cam into an existing frames.jsonl.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "shots": {"type": "string", "description": "shot list JSON: {\"fps\": 24, \"start\": 1, \"shots\": [{\"kind\": \"dolly\", \"frames\": 48, \"from\": [..], \"to\": [..], \"target\": [..]}, ..]}"},
                    "out": {"type": "string", "description": "frames.jsonl to write"},
                    "into": {"type": "string", "description": "existing frames.jsonl whose frames get the cam (others added, sorted by f)"}
                },
                "required": ["shots", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "tween",
            "description": "In-betweens from key poses: reads a frames.jsonl with only key frames and writes every frame between the keys of each numeric value (loc, rot, bones, cam, materials). Ease monotone (no overshoot, default), catmull, linear or smooth; favor biases timing towards the next key; library adds captured motion detail from example clips.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "frames": {"type": "string", "description": "key frames.jsonl"},
                    "out": {"type": "string", "description": "dense frames.jsonl to write"},
                    "ease": {"type": "string", "description": "monotone|catmull|linear|smooth"},
                    "favor": {"type": "number", "description": "-1..1, timing bias towards the next key"},
                    "step": {"type": "integer", "description": "write every N-th in-between (keys always kept)"},
                    "library": {"type": "string", "description": "comma-separated .bvh/.glb/.usd clips: bone in-betweens take the motion detail of the nearest matching clip window (example-based, keys stay exact)"},
                    "fps": {"type": "number", "description": "frame rate the library is sampled at (24)"},
                    "max_angle": {"type": "number", "description": "degrees: a gap whose best window differs more keeps its spline (30)"},
                    "model": {"type": "string", "description": "nearest (best clip window, default) or mlp (a small neural network trained on the library predicts the detail; generalizes between clips)"},
                    "epochs": {"type": "integer", "description": "mlp training passes over the library windows (30)"}
                },
                "required": ["frames", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "spec",
            "description": "Input format by topic (core|materials|modifiers|anim|physics|render|export|mcp|plan|all). Use topic='core' to save tokens.",
            "inputSchema": {
                "type": "object",
                "properties": {"topic": {"type": "string", "description": "core|materials|modifiers|anim|physics|render|export|mcp|plan|all"}},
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
            "description": "GPU found by wgpu (name, backend, type).",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false}
        },
        {
            "name": "inspect",
            "description": "Compact summary of the evaluated scene (resolution, objects, types, bounds, triangles, materials, lights) or details of one object, without reading a whole scene.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "path of scene.json"},
                    "frames": {"type": "string", "description": "path of frames.jsonl (optional)"},
                    "frame": {"type": "integer", "description": "frame to evaluate (default: the first)"},
                    "object": {"type": "string", "description": "name of the object to detail (optional)"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "check",
            "description": "Pure-Rust geometry audit of the evaluated meshes: non-manifold, flipped normals, watertight (3D printing), degenerate faces, shells, UVs, triangle budget, and coplanar same-facing faces (z-fighting) between objects or duplicated inside one.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "path of scene.json"},
                    "frames": {"type": "string", "description": "path of frames.jsonl (optional)"},
                    "frame": {"type": "integer", "description": "frame to evaluate (default: the first)"},
                    "profile": {"type": "string", "enum": ["general", "game", "print"], "description": "target profile (default: general)"},
                    "max_tris": {"type": "integer", "minimum": 1, "description": "maximum triangle budget per object"},
                    "target": {"type": "string", "enum": ["game", "unity", "mobile", "print"], "description": "per-target budgets (triangles, texture side) on top of the profile"},
                    "objects": {"type": "array", "items": {"type": "string"}, "description": "optional list of object names/prefixes*"},
                    "rules": {"type": "string", "description": "rules file (.json or IDS .ids XML): checks class, material, props, size and headroom per object; returns failures and coverage instead of the geometry audit"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "compare",
            "description": "Compares two images (PNG/JPEG) pixel by pixel: PSNR in dB, maximum per-channel difference and differing pixel count; with diff, writes an image marking the differing pixels in red. Two meshes (.glb/.obj/.ply/.stl/.usd, a GeoFunc .py, or a scene/.ifc/.step) instead give the shape distance after normalizing both to a unit longest side: chamfer, precision/recall/fscore at tau, hausdorff, voxel iou and success (chamfer < 0.02), normal_consistency and each mesh's edge_bend (smoothness); align fits a onto b first and reports the motion; b is the reference. silhouette instead compares outlines against a reference picture (see its fields).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "a": {"type": "string", "description": "first image (.png/.jpg) or mesh/scene (the candidate)"},
                    "b": {"type": "string", "description": "second image (same size as a) or mesh/scene (the reference)"},
                    "diff": {"type": "string", "description": "images only: path of the difference image to write (.png)"},
                    "samples": {"type": "integer", "minimum": 1, "description": "meshes: surface samples per mesh (default 8192)"},
                    "seed": {"type": "integer", "minimum": 0, "description": "meshes: reproducible surface sampling and alignment (default 0)"},
                    "tau": {"type": "number", "exclusiveMinimum": 0, "description": "meshes: F-score distance threshold (default 0.02)"},
                    "res": {"type": "integer", "minimum": 0, "maximum": 512, "description": "meshes: IoU grid resolution (default 64; 0 = no IoU)"},
                    "absolute": {"type": "boolean", "description": "meshes: keep scene units instead of normalizing (export round trips, LOD error in meters)"},
                    "align": {"type": "boolean", "description": "meshes: fit a onto b by rotation and translation, also allowing uniform scale unless absolute is true. Returns the fitted transform in input units."},
                    "silhouette": {"type": "boolean", "description": "outline match instead: a is the reference picture, b a render (or a scene, projected orthographically onto a's pixels with m_per_px/axis_col/ground_row/view): iou, ref_only_pct/model_only_pct, aspect, the outline width in bands top to bottom and plain hints (\"band 2 of 10: the model is 8% of the height too wide\")"},
                    "registered": {"type": "boolean", "description": "silhouette: compare pixel for pixel (same size, nothing aligned), adding edge offsets in px (and m with m_per_px); a scene is always registered"},
                    "bands": {"type": "integer", "minimum": 1, "description": "silhouette: horizontal bands for the width profile (10)"},
                    "mask_a": {"type": "string", "description": "silhouette: mask picture for a (alpha, a 16-bit object AOV, or a plain background)"},
                    "mask_b": {"type": "string", "description": "silhouette: mask picture for b (e.g. the render's fNNNN.object.png)"},
                    "m_per_px": {"type": "number", "exclusiveMinimum": 0, "description": "silhouette: metres per reference pixel (needed for a scene b)"},
                    "axis_col": {"type": "number", "description": "silhouette, scene b: reference column of the vertical world axis (default: the middle)"},
                    "ground_row": {"type": "number", "description": "silhouette, scene b: reference row of z = 0"},
                    "view": {"type": "string", "description": "silhouette, scene b: front (default), back, right, left or an azimuth in degrees"},
                    "objects": {"type": "array", "items": {"type": "string"}, "description": "silhouette: only these objects (of a scene b, or of a 16-bit object AOV mask, through its aov_ids.json)"},
                    "frames": {"type": "string", "description": "silhouette, scene b: frames.jsonl"},
                    "frame": {"type": "integer", "description": "silhouette, scene b: frame to evaluate"}
                },
                "required": ["a", "b"],
                "additionalProperties": false
            }
        },
        {
            "name": "plan",
            "description": "Builds a 3D model from a declarative floor plan (plan.json): walls with doors and windows, rooms with floor/ceiling finishes, slabs and roofs, pools, stairs, typical floors repeated into tall buildings, and ruins (broken walls/slabs with rubble). Finishes like concrete, wood, paint:<color>, tile, glass, water, brick, stone get seamless textures. Writes scene.json + frames.jsonl + plan.svg with BIM props (qto/draw/export .ifc) and game hints (export .glb). Change one element with patch (JSON merge patch on the id-keyed maps) and rebuild. Returns room areas and issues.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "plan": {"type": "string", "description": "path of plan.json (see `lampiao plan --example` / spec topic plan)"},
                    "out": {"type": "string", "description": "output folder (default <plan>_build)"},
                    "patch": {"type": "string", "description": "JSON merge patch applied to plan.json before building (inline JSON or a file), e.g. {\"walls\":{\"w2\":{\"finish\":\"brick\"}}}; null removes an element"},
                    "level": {"type": "string", "description": "level drawn in plan.svg (default: the first)"},
                    "svg": {"type": "boolean", "description": "write plan.svg (default true)"},
                    "strict": {"type": "boolean", "description": "fail when the plan has errors"}
                },
                "required": ["plan"],
                "additionalProperties": false
            }
        },
        {
            "name": "qto",
            "description": "Quantity take-off in metric units: surface area, closed volume, mass (density from props.density, the density table or a guess by material name) and triangle count, grouped by object, material, ifc_class, storey or any prop; optional CSV/XLSX/JSON table. Takes .ifc/.step directly.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "scene.json, .ifc/.ifczip or .step/.stp"},
                    "frames": {"type": "string", "description": "path of frames.jsonl (optional)"},
                    "frame": {"type": "integer", "description": "frame to evaluate (default: the first)"},
                    "by": {"type": "string", "description": "group key: object (default), material, ifc_class, storey or any prop name"},
                    "density": {"type": "string", "description": "densities as material=kg/m3,material=kg/m3"},
                    "out": {"type": "string", "description": "optional table file (.csv, .xlsx or .json)"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "diff",
            "description": "Compares two scene versions by a stable key per object (props.guid, else the name, with rename pairing): added, removed and changed objects with changed fields and area/volume/position deltas. Takes .ifc/.step directly.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "a": {"type": "string", "description": "old version (scene.json, .ifc or .step)"},
                    "b": {"type": "string", "description": "new version (scene.json, .ifc or .step)"},
                    "out": {"type": "string", "description": "optional diff.json to write"},
                    "measure": {"type": "boolean", "description": "measure area/volume deltas (default true)"}
                },
                "required": ["a", "b"],
                "additionalProperties": false
            }
        },
        {
            "name": "note",
            "description": "Pins a review note or visual markup annotation into review.json next to scene.json (supports optional annotated PNG image path, normalized [x0,y0,x1,y1] bbox, and normalized stroke polylines).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "path of scene.json"},
                    "text": {"type": "string", "description": "note or markup comment text"},
                    "frame": {"type": "integer", "description": "optional frame number"},
                    "object": {"type": "string", "description": "optional object name"},
                    "at": {"type": "string", "description": "optional 3D position \"x,y,z\""},
                    "image": {"type": "string", "description": "optional annotated PNG path (e.g. feedback/markup_001.png)"},
                    "bbox": {"type": "string", "description": "optional normalized bounding box \"x0,y0,x1,y1\" in [0,1]"},
                    "strokes": {"type": "string", "description": "optional JSON array of normalized stroke polylines [[[x,y], ...], ...]"},
                    "source": {"type": "string", "description": "optional pin source (\"note\" or \"markup\")"}
                },
                "required": ["scene", "text"],
                "additionalProperties": false
            }
        },
        {
            "name": "clash",
            "description": "Clash detection between two groups of objects: hard clashes (surfaces crossing or one inside the other) and clearance clashes (closer than a distance), grouped by pair of classes; optionally writes review.json pins and a BCF 2.1 file. Parts of one product (same props.guid) never clash.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "scene.json, .ifc or .step"},
                    "frames": {"type": "string", "description": "path of frames.jsonl (optional)"},
                    "frame": {"type": "integer"},
                    "a": {"type": "string", "description": "group A: name pattern(s) with * or prop=value (default: everything)"},
                    "b": {"type": "string", "description": "group B (default: everything)"},
                    "clearance": {"type": "number", "description": "clearance distance in meters (0: hard clashes only)"},
                    "tolerance": {"type": "number", "description": "penetration ignored as touching, in meters"},
                    "group_by": {"type": "string", "description": "group results by ifc_class (default), material or a prop"},
                    "pins": {"type": "boolean", "description": "merge clash pins into review.json next to the scene"},
                    "review": {"type": "string", "description": "path of the review.json to write pins to"},
                    "bcf": {"type": "string", "description": "path of a .bcfzip (BCF 2.1) to write"},
                    "out": {"type": "string", "description": "optional clash.json to write"},
                    "camera": {"type": "boolean", "description": "instead: frames where the camera is inside a closed object (needs frames)"},
                    "every": {"type": "integer", "description": "with camera: check every N frames (default 12)"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "import",
            "description": "Converts a BIM/CAD file (.ifc/.ifczip natively or through IfcConvert; .step/.stp/.iges/.igs/.brep through FreeCAD) into scene.json + frames.jsonl + meshes, one object per product with props (ifc_class, guid, storey, material, type, psets). Every other tool also takes these files directly (cached conversion).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file": {"type": "string", "description": "the .ifc/.ifczip/.step/.stp/.iges/.igs/.brep file"},
                    "out": {"type": "string", "description": "output folder"},
                    "engine": {"type": "string", "enum": ["auto", "native", "ifcconvert"], "description": "IFC geometry engine (default auto: IfcConvert when installed)"},
                    "spaces": {"type": "boolean", "description": "also import IfcSpace volumes"}
                },
                "required": ["file", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "measure",
            "description": "Measures bounding boxes (bounds), distance between origins/AABBs/surfaces (distance, 2 objects) or overlaps between objects (overlaps) in world space.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "path of scene.json"},
                    "frames": {"type": "string", "description": "path of frames.jsonl (optional)"},
                    "frame": {"type": "integer", "description": "frame to evaluate (default: the first)"},
                    "action": {"type": "string", "enum": ["bounds", "distance", "overlaps"], "description": "measurement type (default: bounds)"},
                    "objects": {"type": "array", "items": {"type": "string"}, "description": "list of object names/prefixes* (distance needs 2)"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "look",
            "description": "Multi-angle visual inspection: renders named views (iso, front, right, top, back, left, bottom, iso_back, camera) into a labeled JPEG contact sheet and returns the image directly in the MCP answer.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "path of scene.json"},
                    "frames": {"type": "string", "description": "path of frames.jsonl (optional)"},
                    "frame": {"type": "integer", "description": "frame to inspect (default: the first)"},
                    "frames_list": {"type": "array", "items": {"type": "integer"}, "description": "temporal sheet: these frames from the camera"},
                    "sheet": {"type": "integer", "minimum": 1, "description": "temporal sheet of N frames spread evenly over the whole take (frames.jsonl, else the anim curves): the film at a glance"},
                    "out": {"type": "string", "description": "optional path to save the JPEG (if omitted, returns it inline only)"},
                    "views": {"type": "array", "items": {"type": "string"}, "description": "desired views (default: [\"iso\",\"front\",\"right\",\"top\"])"},
                    "objects": {"type": "array", "items": {"type": "string"}, "description": "objects to frame (default: all except Stage_*)"},
                    "size": {"type": "integer", "minimum": 64, "maximum": 1024, "description": "size of each tile in pixels (default: 384)"},
                    "max_side": {"type": "integer", "minimum": 128, "maximum": 2048, "description": "longest side of the final contact sheet (default: 1280)"},
                    "quality": {"type": "integer", "minimum": 40, "maximum": 100, "description": "JPEG quality (default: 85)"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "stage",
            "description": "Sets up a full studio in 1 call: frames the camera on the subject's bounding box, creates 3-point lighting (Stage_Key/Fill/Rim), a floor (Stage_Ground) and a world scaled to the subject.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "path of scene.json"},
                    "out": {"type": "string", "description": "output path of scene.json (default: overwrites scene)"},
                    "frames_out": {"type": "string", "description": "optional path to write frames.jsonl with the framed camera"},
                    "view": {"type": "string", "description": "camera angle: iso, iso_back, front, back, right, left, top, bottom (default: iso)"},
                    "preset": {"type": "string", "enum": ["studio", "dark", "bright"], "description": "lighting mood (default: studio)"},
                    "objects": {"type": "array", "items": {"type": "string"}, "description": "subject objects to frame"}
                },
                "required": ["scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "render",
            "description": "Renders scene.json + frames.jsonl into <out>/fNNNN.jpg|png. Returns the JSON events (load, frame, warn, done, error). Relative paths are relative to the folder the server runs in; prefer absolute ones.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "path of scene.json"},
                    "frames": {"type": "string", "description": "path of frames.jsonl"},
                    "out": {"type": "string", "description": "output folder (default: out)"},
                    "only": {"type": "string", "description": "frame range A-B"},
                    "every": {"type": "integer", "minimum": 1, "description": "renders 1 of every N frames"},
                    "skip_existing": {"type": "boolean", "description": "skips frames that already exist (resume)"},
                    "threads": {"type": "integer", "minimum": 1, "description": "image writing threads"},
                    "video": {"type": "string", "description": "output video file (.avi MJPEG or .y4m)"}
                },
                "required": ["scene", "frames"],
                "additionalProperties": false
            }
        },
        {
            "name": "export",
            "description": "Exports the scene evaluated at a frame (modifiers applied, positions/curves/physics/poses up to the frame) by the extension of out (.glb/.obj/.ply/.stl/.3mf/.usda/.usdz/.xml/.urdf/.tscn). Returns the JSON events (warn with per-material lossy list, target, done, error).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "path of scene.json"},
                    "frames": {"type": "string", "description": "path of frames.jsonl (optional)"},
                    "out": {"type": "string", "description": "output file (.glb, .obj, .ply, .stl, .3mf, .usda, .usdz, .xml, .urdf, .tscn)"},
                    "frame": {"type": "integer", "description": "frame (default: the first)"},
                    "quantize": {"type": "boolean", "description": "KHR_mesh_quantization in .glb"},
                    "validate": {"type": "boolean", "description": "glTF 2.0 validation of a .glb"},
                    "target": {"type": "string", "description": "blender|godot|unity|unreal|roblox: unit/up axis baked into OBJ/STL/PLY + triangle budget"}
                },
                "required": ["scene", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "bake",
            "description": "Bakes a UV-space pass (albedo, normal, ao, rough, emit, orm, curv, cavity, edges) of an object to PNG.",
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
            "description": "Pre-simulates particle systems into binary cache files (.lptc).",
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
            "description": "Runs the sequencer (edit.json): clips, transitions, SRT subtitles, WAV audio and video. otio also (or only) writes the edit as an OpenTimelineIO timeline for an editor that imports OTIO: layered video tracks with gaps, image-sequence/image/solid-colour media, audio tracks, subtitles as markers, fades and text in metadata.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": {"type": "string"},
                    "out": {"type": "string", "description": "render folder"},
                    "otio": {"type": "string", "description": "OpenTimelineIO .otio file to write (without out: timeline only)"}
                },
                "required": ["spec"],
                "additionalProperties": false
            }
        },
        {
            "name": "edit_scene",
            "description": "Applies a JSON Merge Patch (RFC 7396) — from a file path or inline JSON — to a scene.json, validates the resulting scene and returns the diff of what changed.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string"},
                    "patch": {"type": "string", "description": "inline JSON (starting with '{') or a .json file path"},
                    "out": {"type": "string"},
                    "dry_run": {"type": "boolean", "description": "rehearse only: validate, diff, return a token and the identity of touched objects; writes nothing"},
                    "confirm": {"type": "string", "description": "token from a dry run; the write is refused if the scene, patch or out changed since, and the result is read back"},
                    "identity": {"type": ["string", "object"], "description": "identity guard: JSON {object name: fingerprint|guid}; refuses the whole edit when an object is missing or changed"}
                },
                "required": ["scene", "patch"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_init",
            "description": "Creates a modular voxel/pixel-art character in Blockbench style (.voxel.json) with a base body (Box-UV 64x64) and a library of swappable accessories (hair, outfit, backpack, accessory).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "path of the .voxel.json to create"},
                    "name": {"type": "string", "description": "character name"}
                },
                "required": ["model"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_info",
            "description": "Lists the groups, slots, equipped and available accessories of a .voxel.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "path of the .voxel.json"}
                },
                "required": ["model"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_equip",
            "description": "Equips, swaps or removes ('none') an accessory in a slot (hair, outfit, backpack, accessory, etc.).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "path of the .voxel.json"},
                    "slot": {"type": "string", "description": "slot modular (ex.: hair, outfit, backpack, accessory)"},
                    "item": {"type": "string", "description": "accessory name or 'none' to unequip"}
                },
                "required": ["model", "slot", "item"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_add_cube",
            "description": "Adds or updates a Blockbench-style cuboid (from/to/inflate/origin/rot/uv/color) in the base model.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "path of the .voxel.json"},
                    "spec": {"type": "string", "description": "inline VoxelCube JSON or a JSON file path"}
                },
                "required": ["model", "spec"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_add_accessory",
            "description": "Adds or updates a custom modular accessory (hair, outfit, backpack, weapon, etc.) in any slot.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "path of the .voxel.json"},
                    "spec": {"type": "string", "description": "inline Accessory JSON or a JSON file path"},
                    "equip": {"type": "boolean", "description": "equips automatically after adding"}
                },
                "required": ["model", "spec"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_paint",
            "description": "Applies pixel-art paint operations (pixel, rect, checker, fill_face) to the .voxel.json atlas.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "path of the .voxel.json"},
                    "ops": {"type": "string", "description": "inline JSON (array of PixelOp) or a JSON file path"}
                },
                "required": ["model", "ops"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_export",
            "description": "Exports the modular voxel character to .glb (nodes named per part + nearest texture), .bbmodel (Blockbench 4.x), .png (atlas), or a --studio folder ready for `render` (scene.json + frames.jsonl + glb + texture.png).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "path of the .voxel.json"},
                    "out": {"type": "string", "description": "file (.glb, .bbmodel, .png, .obj) or folder (with studio: true)"},
                    "studio": {"type": "boolean", "description": "writes a complete studio folder (scene.json + frames.jsonl + .glb + texture.png)"}
                },
                "required": ["model", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "voxel_import_bbmodel",
            "description": "Imports a Blockbench .bbmodel file (including the embedded base64 texture) into .voxel.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bbmodel": {"type": "string", "description": "path of the .bbmodel file"},
                    "out": {"type": "string", "description": "path of the output .voxel.json"}
                },
                "required": ["bbmodel", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "presets",
            "description": "Lists the 32 built-in calibrated PBR materials (preset:<name>).",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false}
        },
        {
            "name": "tx",
            "description": "O(1) in-memory transactional snapshots of scene.json (save|rollback|diff|list).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "save | rollback | diff | list"},
                    "scene": {"type": "string", "description": "path of scene.json"},
                    "tag": {"type": "string", "description": "optional snapshot name"}
                },
                "required": ["action", "scene"],
                "additionalProperties": false
            }
        },
        {
            "name": "draw",
            "description": "Builds a dimensioned SVG technical blueprint in 4 orthographic views (TOP, FRONT, RIGHT, ISO); with sheet, an A3 drawing sheet at a standard scale: plan cut at cut_z, sections, elevations, hidden lines dashed, cut solids filled, a quantity table and a title block.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string"},
                    "frames": {"type": "string"},
                    "frame": {"type": "integer"},
                    "out": {"type": "string", "description": "path of the output .svg"},
                    "objects": {"type": "string"},
                    "sheet": {"type": "boolean", "description": "draw an A3 sheet instead of the 4-view blueprint"},
                    "views": {"type": "array", "items": {"type": "string"}, "description": "sheet views: plan, top, front, back, left, right, section:x=V, section:y=V (default plan, section:y, front, right)"},
                    "cut_z": {"type": "number", "description": "plan cut height in meters (default 1.2 m above the lowest point)"},
                    "by": {"type": "string", "description": "quantity table grouping (default ifc_class when present, else material)"},
                    "title": {"type": "string", "description": "title block text"},
                    "hidden": {"type": "boolean", "description": "draw hidden lines dashed (default true)"}
                },
                "required": ["scene", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "trace",
            "description": "Traces a PNG image into 2D Bézier curves (kind: curve) in pure Rust.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "image": {"type": "string", "description": "path of the PNG image"},
                    "out": {"type": "string", "description": "path of the output JSON"}
                },
                "required": ["image", "out"],
                "additionalProperties": false
            }
        },
        {
            "name": "condition",
            "description": "Conditions a mesh (weld, QEM LODs, CoACD convex hulls, exact inertia and stability).",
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
            "description": "Checks leaks (3D flood-fill), voxel navmesh, A* and line of sight (LOS).",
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
        "Guided flow to build, frame, visually review and render a product in a studio.",
        ("scene", "scene.json path or product description"),
        "Build and render a product render for: {arg}.\n1. Use `inspect` to check the current objects and bounds (or read `spec` to create scene.json).\n2. Use `stage` (preset: studio/dark/bright) to generate 3-point lighting, a floor and a camera.\n3. Use `look` to inspect several angles in the inline contact sheet.\n4. Adjust materials/positions with `edit_scene` (inline JSON Merge Patch) and run the final `render`.",
    ),
    (
        "game_asset",
        "Guided flow to validate geometry, UVs and triangle budget and export an asset for an engine (.glb).",
        ("scene", "path of the asset scene.json"),
        "Prepare the game asset at: {arg}.\n1. Run `check` with `profile: \"game\"` to check non-manifold edges, normals, UVs and triangle count.\n2. Use `measure` (`action: \"bounds\"` and `\"overlaps\"`) to check scale and fit.\n3. Use `look` for a 360° visual inspection.\n4. If you need baked textures, use `bake`; finish with `export` to `.glb`.",
    ),
    (
        "print_ready",
        "Guided flow to audit watertightness, dimensions in mm and export .stl for 3D printing.",
        ("scene", "path of the model scene.json"),
        "Validate the model for 3D printing at: {arg}.\n1. Run `check` with `profile: \"print\"` to verify watertightness, normals, shells and size in mm.\n2. Use `measure` (`action: \"bounds\"`) to confirm exact dimensions.\n3. Use `look` to visually check for floating parts.\n4. Export with `export` to `.stl`.",
    ),
    (
        "review_scene",
        "Full audit (structural, spatial, geometric and visual) of an existing scene.",
        ("scene", "path of scene.json"),
        "Do a full review of the scene at: {arg}.\n1. Call `inspect` to list objects, materials, lights and triangles.\n2. Call `measure` (`bounds` and `overlaps`) to detect floating or intersecting objects.\n3. Call `check` (`profile: \"general\"`) to detect mesh problems.\n4. Call `look` to judge composition, proportions and lighting visually.",
    ),
    (
        "voxel_character",
        "Guided flow to create, customize, paint and render a modular voxel character (Blockbench).",
        ("name", "character name or theme"),
        "Create a modular voxel character: {arg}.\n1. Call `voxel_init` and `voxel_info` to see the available slots.\n2. Equip or create accessories with `voxel_equip` / `voxel_add_accessory` and paint details with `voxel_paint`.\n3. Export with `voxel_export` (`studio: true`) and use `look` on the generated scene to review every angle.",
    ),
];

const RESOURCES: &[(&str, &str, &str)] = &[
    ("lampiao://spec", "Lampião format (FORMATO.md)", "Full specification of scene.json, frames.jsonl, material nodes and engines."),
    ("lampiao://probe", "GPU Probe", "Adapters and GPU detected by wgpu on this host."),
];

// ------------------------------------------------------------------ base64 encoding (no deps)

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

/// A string argument, or an object/array argument re-serialized as JSON text.
fn json_or_str_arg(a: &Map<String, Value>, k: &str) -> Option<String> {
    match a.get(k) {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(v) => Some(v.to_string()),
    }
}

fn str_arg(a: &Map<String, Value>, k: &str) -> Result<Option<String>, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("\"{k}\" must be a string")),
    }
}

fn csv_arg(a: &Map<String, Value>, k: &str) -> Result<Option<String>, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Array(arr)) => {
            let mut items: Vec<String> = Vec::with_capacity(arr.len());
            for v in arr {
                // numbers too (frame lists)
                let s = match v {
                    Value::Number(n) => n.to_string(),
                    _ => v.as_str().ok_or_else(|| format!("\"{k}\" must be a list of strings"))?.to_string(),
                };
                if !s.is_empty() {
                    items.push(s);
                }
            }
            Ok(if items.is_empty() { None } else { Some(items.join(",")) })
        }
        Some(_) => Err(format!("\"{k}\" must be a list of strings or a string")),
    }
}

fn int_arg(a: &Map<String, Value>, k: &str) -> Result<Option<u64>, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_u64().filter(|n| *n >= 1).map(Some).ok_or_else(|| format!("\"{k}\" must be an integer ≥ 1")),
    }
}

fn uint_arg(a: &Map<String, Value>, k: &str) -> Result<Option<u64>, String> {
    a.get(k).filter(|v| !v.is_null())
        .map(|v| v.as_u64().ok_or_else(|| format!("\"{k}\" must be a non-negative integer")))
        .transpose()
}

fn i64_arg(a: &Map<String, Value>, k: &str) -> Result<Option<i64>, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_i64().map(Some).ok_or_else(|| format!("\"{k}\" must be an integer")),
    }
}

fn bool_arg(a: &Map<String, Value>, k: &str, default: bool) -> Result<bool, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("\"{k}\" must be true/false")),
    }
}

fn need(a: &Map<String, Value>, k: &str) -> Result<String, String> {
    str_arg(a, k)?.filter(|s| !s.is_empty()).ok_or_else(|| format!("missing \"{k}\""))
}

/// Subprocess command line for each tool (without the executable).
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
            if let Some(r) = str_arg(a, "rules")? { v.extend(["--rules".into(), r]); }
        }
        "compare" => {
            v.extend(["compare".into(), need(a, "a")?, need(a, "b")?]);
            if let Some(d) = str_arg(a, "diff")? { v.extend(["--diff".into(), d]); }
            if let Some(n) = int_arg(a, "samples")? { v.extend(["--samples".into(), n.to_string()]); }
            if let Some(n) = uint_arg(a, "seed")? { v.extend(["--seed".into(), n.to_string()]); }
            if let Some(n) = uint_arg(a, "res")? { v.extend(["--res".into(), n.to_string()]); }
            if let Some(t) = a.get("tau").filter(|x| !x.is_null()) {
                let t = t.as_f64().ok_or_else(|| "tau must be a number".to_string())?;
                v.extend(["--tau".into(), t.to_string()]);
            }
            if bool_arg(a, "absolute", false)? {
                v.push("--absolute".into());
            }
            if bool_arg(a, "align", false)? {
                v.push("--align".into());
            }
            if bool_arg(a, "silhouette", false)? {
                v.push("--silhouette".into());
            }
            if bool_arg(a, "registered", false)? {
                v.push("--registered".into());
            }
            if let Some(n) = int_arg(a, "bands")? {
                v.extend(["--bands".into(), n.to_string()]);
            }
            for k in ["mask_a", "mask_b", "view", "frames"] {
                if let Some(s) = str_arg(a, k)? {
                    v.extend([format!("--{}", k.replace('_', "-")), s]);
                }
            }
            for k in ["m_per_px", "axis_col", "ground_row"] {
                if let Some(x) = a.get(k).filter(|x| !x.is_null()) {
                    let x = x.as_f64().ok_or_else(|| format!("{k} must be a number"))?;
                    v.extend([format!("--{}", k.replace('_', "-")), x.to_string()]);
                }
            }
            if let Some(n) = i64_arg(a, "frame")? {
                v.extend(["--frame".into(), n.to_string()]);
            }
            if let Some(o) = csv_arg(a, "objects")? {
                v.extend(["--objects".into(), o]);
            }
        }
        "plan" => {
            v.extend(["plan".into(), need(a, "plan")?]);
            if let Some(o) = str_arg(a, "out")? { v.extend(["--out".into(), o]); }
            if let Some(p) = str_arg(a, "patch")? { v.extend(["--patch".into(), p]); }
            if let Some(l) = str_arg(a, "level")? { v.extend(["--level".into(), l]); }
            if !bool_arg(a, "svg", true)? { v.push("--no-svg".into()); }
            if bool_arg(a, "strict", false)? { v.push("--strict".into()); }
        }
        "qto" => {
            v.extend(["qto".into(), need(a, "scene")?]);
            if let Some(f) = str_arg(a, "frames")? { v.push(f); }
            if let Some(n) = i64_arg(a, "frame")? { v.extend(["--frame".into(), n.to_string()]); }
            if let Some(b) = str_arg(a, "by")? { v.extend(["--by".into(), b]); }
            if let Some(d) = str_arg(a, "density")? { v.extend(["--density".into(), d]); }
            if let Some(o) = str_arg(a, "out")? { v.extend(["--out".into(), o]); }
        }
        "diff" => {
            v.extend(["diff".into(), need(a, "a")?, need(a, "b")?]);
            if let Some(o) = str_arg(a, "out")? { v.extend(["--out".into(), o]); }
            if !bool_arg(a, "measure", true)? { v.push("--no-measure".into()); }
        }
        "note" => {
            v.extend(["note".into(), need(a, "scene")?, "--text".into(), need(a, "text")?]);
            if let Some(n) = i64_arg(a, "frame")? { v.extend(["--frame".into(), n.to_string()]); }
            for (k, flag) in [
                ("object", "--object"),
                ("at", "--at"),
                ("image", "--image"),
                ("source", "--source"),
            ] {
                if let Some(x) = str_arg(a, k)? {
                    v.extend([flag.into(), x]);
                }
            }
            if let Some(val) = a.get("bbox").filter(|x| !x.is_null()) {
                match val {
                    Value::String(s) => v.extend(["--bbox".into(), s.clone()]),
                    Value::Array(arr) => {
                        let nums: Result<Vec<String>, String> = arr
                            .iter()
                            .map(|n| n.as_f64().map(|f| f.to_string()).ok_or_else(|| "\"bbox\" entries must be numbers".into()))
                            .collect();
                        v.extend(["--bbox".into(), nums?.join(",")]);
                    }
                    _ => return Err("\"bbox\" must be a string or number array".into()),
                }
            }
            if let Some(val) = a.get("strokes").filter(|x| !x.is_null()) {
                match val {
                    Value::String(s) => v.extend(["--strokes".into(), s.clone()]),
                    Value::Array(_) => v.extend(["--strokes".into(), val.to_string()]),
                    _ => return Err("\"strokes\" must be a JSON string or array".into()),
                }
            }
        }
        "clash" => {
            v.extend(["clash".into(), need(a, "scene")?]);
            if let Some(f) = str_arg(a, "frames")? { v.push(f); }
            if let Some(n) = i64_arg(a, "frame")? { v.extend(["--frame".into(), n.to_string()]); }
            for (k, flag) in [("a", "--a"), ("b", "--b"), ("group_by", "--group-by"), ("review", "--review"), ("bcf", "--bcf"), ("out", "--out")] {
                if let Some(x) = str_arg(a, k)? { v.extend([flag.into(), x]); }
            }
            for (k, flag) in [("clearance", "--clearance"), ("tolerance", "--tolerance")] {
                if let Some(x) = a.get(k) {
                    let n = x.as_f64().ok_or_else(|| format!("\"{k}\" must be a number"))?;
                    v.extend([flag.into(), n.to_string()]);
                }
            }
            if bool_arg(a, "pins", false)? { v.push("--pins".into()); }
            if bool_arg(a, "camera", false)? { v.push("--camera".into()); }
            if let Some(n) = i64_arg(a, "every")? { v.extend(["--every".into(), n.to_string()]); }
        }
        "import" => {
            v.extend(["import".into(), need(a, "file")?, "--out".into(), need(a, "out")?]);
            if let Some(e) = str_arg(a, "engine")? { v.extend(["--engine".into(), e]); }
            if bool_arg(a, "spaces", false)? { v.push("--spaces".into()); }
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
            if let Some(n) = int_arg(a, "sheet")? { v.extend(["--sheet".into(), n.to_string()]); }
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
        "export" => {
            v.extend(["export".into(), need(a, "scene")?]);
            if let Some(f) = str_arg(a, "frames")? { v.push(f); }
            v.extend(["--out".into(), need(a, "out")?]);
            if let Some(n) = i64_arg(a, "frame")? { v.extend(["--frame".into(), n.to_string()]); }
            if bool_arg(a, "quantize", false)? { v.push("--quantize".into()); }
            if bool_arg(a, "validate", false)? { v.push("--validate".into()); }
            if let Some(t) = str_arg(a, "target")? { v.extend(["--target".into(), t]); }
        }
        "sfx" => {
            let preset = need(a, "preset")?;
            v.extend(["sfx".into(), preset.clone()]);
            if preset != "list" { v.extend(["--out".into(), need(a, "out")?]); }
            if let Some(n) = uint_arg(a, "seed")? { v.extend(["--seed".into(), n.to_string()]); }
            for k in ["pitch", "volume"] {
                if let Some(x) = a.get(k).and_then(|x| x.as_f64()) { v.extend([format!("--{k}"), x.to_string()]); }
            }
        }
        "export_geonodes" => {
            v.extend([
                "export-geonodes".into(),
                need(a, "scene")?,
                "--object".into(),
                need(a, "object")?,
                "--out".into(),
                need(a, "out")?,
            ]);
            if let Some(n) = uint_arg(a, "modifier")? {
                v.extend(["--modifier".into(), n.to_string()]);
            }
            if let Some(t) = str_arg(a, "tree")? {
                v.extend(["--tree".into(), t]);
            }
        }
        "camera_match" => {
            v.extend(["camera-match".into(), need(a, "points")?]);
            if let Some(s) = str_arg(a, "image")? {
                v.extend(["--image".into(), s]);
            }
            if let Some(o) = str_arg(a, "out")? {
                v.extend(["--out".into(), o]);
            }
            if let Some(x) = a.get("lens").filter(|x| !x.is_null()) {
                let x = x
                    .as_f64()
                    .ok_or_else(|| "lens must be a number".to_string())?;
                v.extend(["--lens".into(), x.to_string()]);
            }
            if let Some(n) = i64_arg(a, "frame")? {
                v.extend(["--frame".into(), n.to_string()]);
            }
        }
        "beats" => {
            v.extend(["beats".into(), need(a, "audio")?, "--out".into(), need(a, "out")?]);
            for k in ["fps", "start", "min_gap", "sensitivity"] {
                if let Some(x) = a.get(k).and_then(|x| x.as_f64()) { v.extend([format!("--{}", k.replace('_', "-")), x.to_string()]); }
            }
        }
        "lipsync" => {
            v.push("lipsync".into());
            if let Some(lines) = a.get("lines") {
                for k in ["audio", "text", "object", "start", "expr", "words"] {
                    if a.contains_key(k) {
                        return Err(format!("lipsync: \"{k}\" goes inside each entry of lines"));
                    }
                }
                let mut spec = serde_json::Map::new();
                spec.insert("lines".into(), lines.clone());
                for k in ["fps", "first", "scene", "names", "map", "blink", "seed", "lang", "perform", "head_bone"] {
                    if let Some(x) = a.get(k) { spec.insert(k.into(), x.clone()); }
                }
                v.extend(["--spec-json".into(), Value::Object(spec).to_string()]);
            } else {
                if let Some(p) = str_arg(a, "audio")? { v.push(p); }
                let obj = match a.get("object") {
                    Some(Value::Number(n)) => n.to_string(),
                    Some(Value::String(s)) => s.clone(),
                    _ => return Err("lipsync: missing object (index or name)".into()),
                };
                v.extend(["--object".into(), obj]);
                if let Some(t) = str_arg(a, "text")? { v.extend(["--text".into(), t]); }
                if let Some(l) = str_arg(a, "lang")? { v.extend(["--lang".into(), l]); }
                if let Some(x) = a.get("start").and_then(|x| x.as_f64()) { v.extend(["--start".into(), x.to_string()]); }
                if let Some(w) = a.get("words") {
                    if !w.is_array() { return Err("lipsync: \"words\" must be an array of start times".into()); }
                    v.extend(["--words".into(), w.to_string()]);
                }
                if let Some(e) = a.get("expr").and_then(|x| x.as_object()) {
                    let kv: Vec<String> = e.iter().filter_map(|(k, w)| w.as_f64().map(|w| format!("{k}={w}"))).collect();
                    v.extend(["--expr".into(), kv.join(",")]);
                }
                if let Some(p) = str_arg(a, "scene")? { v.extend(["--scene".into(), p]); }
                if let Some(x) = a.get("fps").and_then(|x| x.as_f64()) { v.extend(["--fps".into(), x.to_string()]); }
                if let Some(n) = a.get("first").and_then(|x| x.as_i64()) { v.extend(["--first".into(), n.to_string()]); }
                if let Some(n) = str_arg(a, "names")? { v.extend(["--names".into(), n]); }
                if let Some(m) = str_arg(a, "map")? { v.extend(["--map".into(), m]); }
                if bool_arg(a, "blink", false)? { v.push("--blink".into()); }
                if let Some(n) = uint_arg(a, "seed")? { v.extend(["--seed".into(), n.to_string()]); }
                if bool_arg(a, "perform", false)? { v.push("--perform".into()); }
                if let Some(b) = str_arg(a, "head_bone")? { v.extend(["--head-bone".into(), b]); }
            }
            v.extend(["--out".into(), need(a, "out")?]);
            if let Some(p) = str_arg(a, "into")? { v.extend(["--into".into(), p]); }
            if let Some(p) = str_arg(a, "timeline")? { v.extend(["--timeline".into(), p]); }
            if let Some(p) = str_arg(a, "markers")? { v.extend(["--markers".into(), p]); }
        }
        "shot" => {
            v.extend(["shot".into(), need(a, "shots")?, "--out".into(), need(a, "out")?]);
            if let Some(p) = str_arg(a, "into")? { v.extend(["--into".into(), p]); }
        }
        "tween" => {
            v.extend(["tween".into(), need(a, "frames")?, "--out".into(), need(a, "out")?]);
            if let Some(e) = str_arg(a, "ease")? { v.extend(["--ease".into(), e]); }
            if let Some(x) = a.get("favor").and_then(|x| x.as_f64()) { v.extend(["--favor".into(), x.to_string()]); }
            if let Some(n) = int_arg(a, "step")? { v.extend(["--step".into(), n.to_string()]); }
            if let Some(l) = str_arg(a, "library")? { v.extend(["--library".into(), l]); }
            if let Some(x) = a.get("fps").and_then(|x| x.as_f64()) { v.extend(["--fps".into(), x.to_string()]); }
            if let Some(x) = a.get("max_angle").and_then(|x| x.as_f64()) { v.extend(["--max-angle".into(), x.to_string()]); }
            if let Some(m) = str_arg(a, "model")? { v.extend(["--model".into(), m]); }
            if let Some(n) = int_arg(a, "epochs")? { v.extend(["--epochs".into(), n.to_string()]); }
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
            v.extend(["edit".into(), need(a, "spec")?]);
            if let Some(o) = str_arg(a, "out")? { v.extend(["--out".into(), o]); }
            if let Some(o) = str_arg(a, "otio")? { v.extend(["--otio".into(), o]); }
            if !a.contains_key("out") && !a.contains_key("otio") { return Err("edit: give out (render folder), otio (timeline file) or both".into()); }
        }
        "edit_scene" => {
            v.extend(["edit-scene".into(), need(a, "scene")?, "--patch".into(), need(a, "patch")?]);
            if let Some(o) = str_arg(a, "out")? { v.extend(["--out".into(), o]); }
            if bool_arg(a, "dry_run", false)? { v.push("--dry-run".into()); }
            if let Some(t) = str_arg(a, "confirm")? { v.extend(["--confirm".into(), t]); }
            if let Some(i) = json_or_str_arg(a, "identity") { v.extend(["--identity".into(), i]); }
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
            if bool_arg(a, "sheet", false)? { v.push("--sheet".into()); }
            if let Some(vs) = csv_arg(a, "views")? { v.extend(["--views".into(), vs]); }
            if let Some(x) = a.get("cut_z") {
                let n = x.as_f64().ok_or_else(|| "\"cut_z\" must be a number".to_string())?;
                v.extend(["--cut-z".into(), n.to_string()]);
            }
            if let Some(b) = str_arg(a, "by")? { v.extend(["--by".into(), b]); }
            if let Some(t) = str_arg(a, "title")? { v.extend(["--title".into(), t]); }
            if !bool_arg(a, "hidden", true)? { v.push("--no-hidden".into()); }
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
        _ => return Err(format!("tool without a subprocess: {name}")),
    }
    if let Some(k) = a.keys().find(|k| !tool_keys(name).contains(&k.as_str())) {
        return Err(format!("unknown argument \"{k}\" (valid: {})", tool_keys(name).join(", ")));
    }
    Ok(v)
}

fn tool_keys(name: &str) -> &'static [&'static str] {
    match name {
        "inspect" => &["scene", "frames", "frame", "object"],
        "check" => &[
            "scene", "frames", "frame", "profile", "max_tris", "objects", "anim", "target", "rules",
        ],
        "compare" => &[
            "a",
            "b",
            "diff",
            "samples",
            "seed",
            "tau",
            "res",
            "absolute",
            "align",
            "silhouette",
            "registered",
            "bands",
            "mask_a",
            "mask_b",
            "m_per_px",
            "axis_col",
            "ground_row",
            "view",
            "objects",
            "frames",
            "frame",
        ],
        "measure" => &["scene", "frames", "frame", "action", "objects"],
        "look" => &["scene", "frames", "frame", "frames_list", "sheet", "out", "views", "objects", "size", "max_side", "quality", "strict", "lens"],
        "stage" => &["scene", "out", "frames_out", "view", "preset", "objects"],
        "render" => &["scene", "frames", "out", "only", "every", "skip_existing", "threads", "video", "profile", "strict"],
        "export" => &["scene", "frames", "out", "frame", "quantize", "validate", "target"],
        "draw" => &["scene", "frames", "frame", "out", "objects", "sheet", "views", "cut_z", "by", "title", "hidden"],
        "qto" => &["scene", "frames", "frame", "by", "density", "out"],
        "plan" => &["plan", "out", "patch", "level", "svg", "strict"],
        "diff" => &["a", "b", "out", "measure"],
        "note" => &["scene", "text", "frame", "object", "at", "image", "bbox", "strokes", "source"],
        "clash" => &["scene", "frames", "frame", "a", "b", "clearance", "tolerance", "group_by", "pins", "review", "bcf", "out"],
        "import" => &["file", "out", "engine", "spaces"],
        "trace" => &["image", "out"],
        "condition" => &["scene", "out", "lods", "hulls", "quantize"],
        "check_level" => &["scene", "reach", "seed"],
        "bake" => &["scene", "object", "pass", "size", "out"],
        "shot" => &["shots", "out", "into"],
        "sfx" => &["preset", "out", "seed", "pitch", "volume"],
        "beats" => &["audio", "out", "fps", "start", "min_gap", "sensitivity"],
        "camera_match" => &["points", "image", "lens", "out", "frame"],
        "export_geonodes" => &["scene", "object", "modifier", "tree", "out"],
        "lipsync" => &[
            "out",
            "audio",
            "text",
            "lang",
            "object",
            "scene",
            "start",
            "fps",
            "first",
            "names",
            "map",
            "blink",
            "seed",
            "perform",
            "head_bone",
            "expr",
            "words",
            "lines",
            "into",
            "timeline",
            "markers",
        ],
        "tween" => &[
            "frames",
            "out",
            "ease",
            "favor",
            "step",
            "library",
            "fps",
            "max_angle",
            "model",
            "epochs",
        ],
        "bake_sim" => &["scene", "frames", "out"],
        "edit" => &["spec", "out", "otio"],
        "edit_scene" => &["scene", "patch", "out", "dry_run", "confirm", "identity", "auto_tx", "expected_sync", "check", "look_out", "export_out", "views", "lens", "strict", "quantize"],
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

/// Runs this executable and returns (combined text, success).
fn run_self_raw(args: &[String]) -> Result<(String, bool), String> {
    let exe = std::env::current_exe().map_err(|e| format!("could not find the lampiao executable: {e}"))?;
    let o = Command::new(exe)
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("failed to run lampiao: {e}"))?;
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

// ------------------------------------------------------------------ write roots and journal

/// Argument keys that write a file; each value present in them is checked against the write roots.
const WRITE_ARG_KEYS: &[&str] = &["out", "diff", "video", "frames_out", "look_out", "export_out", "review", "bcf", "timeline", "markers", "otio"];

/// `LAMPIAO_ALLOW_WRITES=any` turns the restriction off; a list of paths (`PATH` syntax) replaces the roots.
fn write_roots() -> Vec<std::path::PathBuf> {
    match std::env::var_os("LAMPIAO_ALLOW_WRITES") {
        Some(s) if s == "any" => Vec::new(),
        Some(s) if !s.is_empty() => std::env::split_paths(&s).collect(),
        _ => vec![std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."))],
    }
}

/// The path is absolute and falls inside one of the roots. A relative path resolves inside the current root.
/// For a new file, the closest existing ancestor is what gets checked.
fn write_path_allowed(path: &str, roots: &[std::path::PathBuf]) -> Result<(), String> {
    if roots.is_empty() {
        return Ok(());
    }
    let p = std::path::Path::new(path);
    let abs = if p.is_absolute() { p.to_path_buf() } else { roots[0].join(p) };
    // The roots are canonicalized too: a path passed through env may cross a symlink
    // (/var → /private/var on macOS) and the comparison must be between canonical forms.
    let canon: Vec<_> = roots.iter().map(|r| r.canonicalize().unwrap_or_else(|_| r.clone())).collect();
    let mut probe = abs.as_path();
    loop {
        if let Ok(c) = probe.canonicalize() {
            if canon.iter().any(|r| c.starts_with(r)) {
                return Ok(());
            }
            return Err(format!("write outside the allowed roots: {path} (roots: {}; use LAMPIAO_ALLOW_WRITES to change them)",
                roots.iter().map(|r| r.display().to_string()).collect::<Vec<_>>().join(", ")));
        }
        match probe.parent() {
            Some(par) => probe = par,
            None => return Err(format!("invalid write path: {path}")),
        }
    }
}

/// Refuses tools whose `out`/`diff`/`video` leaves the allowed roots. Without roots (unrestricted mode), nothing is refused.
fn enforce_write_roots(name: &str, args: &Map<String, Value>, roots: &[std::path::PathBuf]) -> Option<String> {
    if roots.is_empty() {
        return None;
    }
    for key in WRITE_ARG_KEYS {
        if let Some(Value::String(path)) = args.get(*key) {
            if let Err(e) = write_path_allowed(path, roots) {
                return Some(format!("tool \"{name}\": {e}"));
            }
        }
    }
    // `plan` with `patch` rewrites the plan file itself, and without `out` it builds into <plan>_build beside it
    if name == "plan" {
        if let Some(Value::String(plan)) = args.get("plan") {
            if args.get("patch").is_some() {
                if let Err(e) = write_path_allowed(plan, roots) {
                    return Some(format!("tool \"{name}\": patch rewrites {plan}: {e}"));
                }
            }
            if args.get("out").is_none() {
                let p = std::path::Path::new(plan);
                let stem = p.file_stem().and_then(|x| x.to_str()).unwrap_or("plan");
                let dflt = p.with_file_name(format!("{stem}_build"));
                if let Err(e) = write_path_allowed(&dflt.to_string_lossy(), roots) {
                    return Some(format!("tool \"{name}\": without out it writes {}: {e}. Fix: pass out", dflt.display()));
                }
            }
        }
    }
    // `note` writes review.json next to the scene
    if name == "note" {
        if let Some(Value::String(scene)) = args.get("scene") {
            let derived = std::path::Path::new(scene).parent().unwrap_or(std::path::Path::new(".")).join("review.json");
            if let Err(e) = write_path_allowed(&derived.to_string_lossy(), roots) {
                return Some(format!("tool \"{name}\": writes {}: {e}", derived.display()));
            }
        }
    }
    // `clash` with `pins` and no `review` writes review.json next to the scene
    if name == "clash" && args.get("pins").and_then(|v| v.as_bool()) == Some(true) && args.get("review").is_none() {
        if let Some(Value::String(scene)) = args.get("scene") {
            let derived = std::path::Path::new(scene).parent().unwrap_or(std::path::Path::new(".")).join("review.json");
            if let Err(e) = write_path_allowed(&derived.to_string_lossy(), roots) {
                return Some(format!("tool \"{name}\": pins write {}: {e}", derived.display()));
            }
        }
    }
    None
}

/// Wraps a tool call with the journal records (start before, end after).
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
        let writes = ["out", "review", "bcf"].iter().any(|k| args.get(*k).and_then(|v| v.as_str()).is_some())
            || args.get("pins").and_then(|v| v.as_bool()) == Some(true);
        let blocked = !READ_ONLY_TOOLS.contains(&name) || (matches!(name, "look" | "qto" | "diff" | "clash") && writes);
        if blocked {
            return text(format!("server in --read-only mode: tool \"{name}\" refused"), true);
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
        "commands" => match envelope_args("commands", args) {
            Ok(a) => run_self(&a),
            Err(e) => text(e, true),
        },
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
        "check"
        | "compare"
        | "plan"
        | "qto"
        | "diff"
        | "clash"
        | "import"
        | "measure"
        | "stage"
        | "bake"
        | "bake_sim"
        | "edit"
        | "tween"
        | "shot"
        | "sfx"
        | "lipsync"
        | "beats"
        | "camera_match"
        | "export_geonodes"
        | "draw"
        | "trace"
        | "condition"
        | "check_level"
        | "voxel_init"
        | "voxel_info"
        | "voxel_equip"
        | "voxel_add_cube"
        | "voxel_add_accessory"
        | "voxel_paint"
        | "voxel_export"
        | "voxel_import_bbmodel" => match command_args(name, args) {
            Ok(a) => run_self(&a),
            Err(e) => text(e, true),
        },
        _ => text(format!("unknown tool: \"{name}\""), true),
    }
}

fn reply(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}
fn error(id: Value, code: i64, msg: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": msg.into()}})
}

/// An already decoded message → response. Notifications (no `id`) get no response.
#[allow(dead_code)]
fn handle(req: &Value, read_only: bool) -> Option<Value> {
    handle_opts(req, read_only, false)
}

fn handle_opts(req: &Value, read_only: bool, compact: bool) -> Option<Value> {
    let Some(obj) = req.as_object() else { return Some(error(Value::Null, -32600, "invalid request")) };
    let id = obj.get("id").cloned();
    let Some(method) = obj.get("method").and_then(|m| m.as_str()) else {
        return id.map(|id| error(id, -32600, "request without \"method\""));
    };
    let id = id?; // notification (e.g. notifications/initialized): never respond
    let params = obj.get("params").and_then(|p| p.as_object()).cloned().unwrap_or_default();
    Some(match method {
        "initialize" => reply(
            id,
            json!({
                "protocolVersion": PROTOCOL,
                "capabilities": {"tools": {}, "prompts": {}, "resources": {}},
                "serverInfo": {"name": "lampiao", "version": env!("CARGO_PKG_VERSION")},
                "instructions": "Read `spec` (or the lampiao://spec resource) before building scene.json/frames.jsonl. Use `inspect`, `measure`, `check` and `look` (which returns an inline visual contact sheet) in short, verified steps. `edit_scene` takes an inline JSON Merge Patch and returns the diff."
            }),
        ),
        "ping" => reply(id, json!({})),
        "tools/list" => {
            let list = if compact { compact_tools() } else { tools() };
            // --read-only advertises only what it will run (look/qto/diff/clash stay: they refuse only their write options)
            let list = if read_only {
                Value::Array(list.as_array().into_iter().flatten().filter(|t| t["name"].as_str().is_some_and(|n| READ_ONLY_TOOLS.contains(&n))).cloned().collect())
            } else {
                list
            };
            reply(id, json!({"tools": list}))
        }
        "tools/call" => {
            let Some(name) = params.get("name").and_then(|n| n.as_str()) else {
                return Some(error(id, -32602, "tools/call without \"name\""));
            };
            let args = match params.get("arguments") {
                None | Some(Value::Null) => Map::new(),
                Some(Value::Object(m)) => m.clone(),
                Some(_) => return Some(error(id, -32602, "\"arguments\" must be an object")),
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
                return Some(error(id, -32602, "prompts/get without \"name\""));
            };
            let Some((_, desc, (arg, _), body)) = PROMPTS.iter().find(|(n, ..)| *n == name) else {
                let valid: Vec<&str> = PROMPTS.iter().map(|(n, ..)| *n).collect();
                return Some(error(id, -32602, format!("unknown prompt \"{name}\". Valid: {}", valid.join(", "))));
            };
            let val = params
                .get("arguments")
                .and_then(|a| a.get(*arg))
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("(not specified)");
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
                return Some(error(id, -32602, "resources/read without \"uri\""));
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
                    error(id, -32002, format!("unknown resource \"{uri}\". Valid: {}", valid.join(", ")))
                }
            }
        }
        _ => error(id, -32601, format!("method not found: {method}")),
    })
}

/// One stdin line → response (or nothing).
#[allow(dead_code)]
fn handle_line(line: &str, read_only: bool) -> Option<Value> {
    handle_line_opts(line, read_only, false)
}

fn handle_line_opts(line: &str, read_only: bool, compact: bool) -> Option<Value> {
    if line.trim().is_empty() {
        return None;
    }
    match serde_json::from_str::<Value>(line) {
        Ok(Value::Array(_)) => Some(error(Value::Null, -32600, "JSON-RPC batches are not accepted")),
        Ok(v) => handle_opts(&v, read_only, compact),
        Err(e) => Some(error(Value::Null, -32700, format!("invalid JSON: {e}"))),
    }
}

/// Server loop: reads messages from stdin until it closes, answers on stdout.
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
    if read_only {
        // scenes the read-only tools load may not run programs (a `geometry_script` prim runs Python in Blender);
        // the subprocesses inherit this
        std::env::set_var("LAMPIAO_READ_ONLY", "1");
    }
    run_stream(
        std::io::stdin().lock(),
        std::io::stdout(),
        read_only,
        compact,
    )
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
    fn notification_has_no_response() {
        assert!(handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#, false).is_none());
        assert!(handle_line("", false).is_none());
    }

    #[test]
    fn compare_and_target_appear_in_the_schema() {
        let r = handle_line(r#"{"jsonrpc":"2.0","id":"a","method":"tools/list"}"#, false).unwrap();
        let tools = r["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert!(names.contains(&"compare"), "compare missing from tools/list");
        let check = tools.iter().find(|t| t["name"] == "check").unwrap();
        assert!(check["inputSchema"]["properties"].get("target").is_some());
        let cmp = tools.iter().find(|t| t["name"] == "compare").unwrap();
        assert_eq!(cmp["inputSchema"]["required"], json!(["a", "b"]));
    }

    #[test]
    fn read_only_lists_only_the_tools_it_runs() {
        let r = handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#, true).unwrap();
        let names: Vec<&str> = r["result"]["tools"].as_array().unwrap().iter().filter_map(|t| t["name"].as_str()).collect();
        assert!(names.contains(&"inspect") && names.contains(&"spec"));
        assert!(!names.contains(&"render") && !names.contains(&"edit_scene") && !names.contains(&"job"), "{names:?}");
        assert!(names.iter().all(|n| READ_ONLY_TOOLS.contains(n)));
    }

    #[test]
    fn compare_passes_mesh_options() {
        let args = serde_json::json!({"a": "x.glb", "b": "y.glb", "samples": 100, "tau": 0.01, "res": 0, "absolute": true, "align": true, "seed": 0});
        let argv = command_args("compare", args.as_object().unwrap()).unwrap();
        assert_eq!(argv, ["compare", "x.glb", "y.glb", "--samples", "100", "--seed", "0", "--res", "0", "--tau", "0.01", "--absolute", "--align"]);
    }

    #[test]
    fn compare_call_dispatches_the_subcommand() {
        // two real images of equal size; the tool → args path is checked, and the subcommand runs
        // directly (in a test, run_self would dispatch the test binary, which does not speak the CLI)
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
        assert!(tmp.join("d.png").is_file(), "the difference image was not written");
        // an unknown argument is refused like those of the other tools
        let r = handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"compare","arguments":{"a":"x.png","b":"y.png","zzz":1}}}"#, false).unwrap();
        assert_eq!(r["result"]["isError"], true);
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn write_roots_confine_out() {
        let tmp = std::env::temp_dir().join(format!("lampiao-roots-{}", std::process::id()));
        std::fs::create_dir_all(tmp.join("project")).unwrap();
        let roots = vec![tmp.clone()];
        // relative inside the root: ok (even with the file not existing yet)
        assert!(write_path_allowed("out/f.png", &roots).is_ok());
        // absolute inside: ok
        assert!(write_path_allowed(tmp.join("project/x.png").to_str().unwrap(), &roots).is_ok());
        // outside: refused
        assert!(write_path_allowed("/etc/lampiao.png", &roots).is_err());
        assert!(write_path_allowed("../outside.png", &roots).is_err());
        // no roots (LAMPIAO_ALLOW_WRITES=any): everything passes
        assert!(write_path_allowed("/etc/lampiao.png", &[]).is_ok());
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn enforcement_refuses_only_the_writing_keys() {
        let roots = vec![std::path::PathBuf::from("/fake-root")];
        let mut args = Map::new();
        args.insert("out".into(), json!("/etc/x.png"));
        assert!(enforce_write_roots("render", &args, &roots).is_some());
        args.clear();
        args.insert("scene".into(), json!("/etc/scene.json")); // input, not output
        assert!(enforce_write_roots("render", &args, &roots).is_none());
    }

    #[test]
    fn protocol_errors() {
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
            assert!(names.contains(&expected), "missing tool {expected}");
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
    fn arguments_become_a_command_line() {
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
        oversized[0]["description"] = json!("á".repeat(1700)); // pt-ok: non-ASCII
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

        // O(1) transactions save -> edit -> diff -> rollback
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

    #[test]
    fn mcp_note_tool_passes_markup_arguments() {
        let args = json!({
            "scene": "shot/scene.json",
            "text": "highlight rim",
            "frame": 12,
            "object": "hero",
            "image": "feedback/markup_001.png",
            "bbox": [0.1, 0.2, 0.6, 0.8],
            "strokes": [[[0.1, 0.2], [0.6, 0.8]]],
            "source": "markup"
        });
        let argv = command_args("note", args.as_object().unwrap()).unwrap();
        assert_eq!(argv[0], "note");
        assert_eq!(argv[1], "shot/scene.json");
        assert!(argv.windows(2).any(|w| w == ["--image", "feedback/markup_001.png"]));
        assert!(argv.windows(2).any(|w| w == ["--bbox", "0.1,0.2,0.6,0.8"]));
        assert!(argv.windows(2).any(|w| w == ["--source", "markup"]));
        assert!(argv.iter().any(|a| a == "--strokes"));
    }
}
