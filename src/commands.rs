//! Generated command index: one machine-readable list of every operation an agent can call.
//!
//! `lampiao commands [--name X] [--text]` prints it. It is built from the two sources the binary already
//! dispatches on, so it cannot drift from them:
//! - CLI subcommands: the `  lampiao <name> ...` lines of `USAGE` (a test checks that every subcommand
//!   dispatched in `main` has one, and that every documented one is dispatched);
//! - MCP tools: `mcp::tools()` (name, description, input schema, read-only flag).
//!
//! The index also states the single call envelope `{"commandId": "<tool>", "arguments": {..}}`, which the
//! `worker` accepts (and translates exactly as the MCP server does) besides its older `{"args": [..]}` form.

use serde_json::{json, Map, Value};

/// One CLI subcommand as documented in `USAGE`: its synopsis line and the indented description under it.
pub struct CliCmd {
    pub name: String,
    pub synopsis: String,
    pub summary: String,
}

/// Parses the `  lampiao <name> ...` entries of a usage text.
pub fn parse_usage(usage: &str) -> Vec<CliCmd> {
    let mut out: Vec<CliCmd> = Vec::new();
    for line in usage.lines() {
        if let Some(rest) = line.strip_prefix("  lampiao ") {
            let name = rest.split_whitespace().next().unwrap_or("").to_string();
            if name.is_empty() || out.iter().any(|c| c.name == name) {
                continue;
            }
            // `lampiao spec        prints ...`: synopsis and summary share the line when separated by 2+ spaces.
            let (syn, sum) = match rest.find("  ") {
                Some(i) => (rest[..i].trim_end().to_string(), rest[i..].trim().to_string()),
                None => (rest.trim_end().to_string(), String::new()),
            };
            out.push(CliCmd { name, synopsis: format!("lampiao {syn}"), summary: sum });
        } else if let Some(last) = out.last_mut() {
            let t = line.trim();
            let indented = line.starts_with("      ");
            if indented && !t.is_empty() && !t.starts_with("lampiao ") {
                if !last.summary.is_empty() {
                    last.summary.push(' ');
                }
                last.summary.push_str(t);
            }
        }
    }
    out
}

/// The CLI subcommand an MCP tool runs, or `None` for MCP-only tools (`job`, `tx`, `commands` is both).
pub fn cli_of_tool(tool: &str) -> Option<String> {
    match tool {
        "job" | "tx" => None,
        t if t.starts_with("voxel_") => Some(format!("voxel {}", t["voxel_".len()..].replace('_', "-"))),
        t => Some(t.replace('_', "-")),
    }
}

/// Builds the index as JSON.
pub fn index(usage: &str, worker: &[&str]) -> Value {
    let read_only = crate::mcp::read_only_tools();
    let tools = crate::mcp::tool_list();
    let cli: Vec<Value> = parse_usage(usage)
        .into_iter()
        .map(|c| {
            let mcp: Vec<String> = tools
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|t| t["name"].as_str())
                .filter(|t| cli_of_tool(t).as_deref().map(|s| s.split(' ').next() == Some(c.name.as_str())).unwrap_or(false))
                .map(String::from)
                .collect();
            json!({"name": c.name, "synopsis": c.synopsis, "summary": c.summary, "mcp": mcp, "worker": worker.contains(&c.name.as_str())})
        })
        .collect();
    let mcp: Vec<Value> = tools
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| {
            let name = t["name"].as_str().unwrap_or("");
            let schema = &t["inputSchema"];
            let mut args = Map::new();
            if let Some(p) = schema["properties"].as_object() {
                for (k, v) in p {
                    args.insert(k.clone(), json!({"type": v["type"], "description": v.get("description").cloned().unwrap_or(Value::Null)}));
                }
            }
            json!({
                "commandId": name,
                "description": t["description"],
                "arguments": args,
                "required": schema.get("required").cloned().unwrap_or(json!([])),
                "read_only": read_only.contains(&name),
                "cli": cli_of_tool(name),
            })
        })
        .collect();
    json!({
        "envelope": {"commandId": "<mcp tool name>", "arguments": {}},
        "envelope_note": "send the envelope as one JSON line to `lampiao worker` or as an MCP tools/call (name = commandId); both translate it the same way",
        "cli": cli,
        "mcp": mcp,
    })
}

/// `lampiao commands [--name X] [--text]`.
pub fn run_cli(args: &[String], usage: &str, worker: &[&str]) -> anyhow::Result<()> {
    let idx = index(usage, worker);
    let name = args.iter().position(|x| x == "--name").and_then(|i| args.get(i + 1));
    if let Some(n) = name {
        let hit = idx["mcp"].as_array().into_iter().flatten().find(|t| t["commandId"] == n.as_str())
            .or_else(|| idx["cli"].as_array().into_iter().flatten().find(|t| t["name"] == n.as_str()));
        let hit = hit.ok_or_else(|| anyhow::anyhow!("commands: unknown command \"{n}\". Fix: run `lampiao commands` to list them"))?;
        println!("{}", serde_json::to_string_pretty(hit)?);
        return Ok(());
    }
    if args.iter().any(|x| x == "--text") {
        for c in idx["cli"].as_array().into_iter().flatten() {
            println!("{:<14} {}", c["name"].as_str().unwrap_or(""), c["summary"].as_str().unwrap_or(""));
        }
        return Ok(());
    }
    println!("{}", serde_json::to_string(&idx)?);
    Ok(())
}

/// Translates a worker envelope `{"commandId", "arguments"}` into argv, exactly as an MCP call would be.
pub fn envelope_argv(req: &Value) -> Option<Result<Vec<String>, String>> {
    let id = req.get("commandId")?.as_str()?;
    let empty = Map::new();
    let a = req.get("arguments").and_then(|v| v.as_object()).unwrap_or(&empty);
    Some(crate::mcp::envelope_args(id, a))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The subcommands `main` dispatches, read from its own source.
    fn dispatched(src: &str, marker: &str) -> Vec<String> {
        let body = &src[src.find(marker).expect("marker")..];
        let end = body.find("};").unwrap_or(body.len());
        body[..end]
            .lines()
            .filter_map(|l| {
                let t = l.trim_start();
                let t = t.strip_prefix("Some(\"")?;
                Some(t[..t.find('"')?].to_string())
            })
            .collect()
    }

    #[test]
    fn usage_documents_every_dispatched_command() {
        let src = include_str!("main.rs");
        let names: Vec<String> = parse_usage(crate::USAGE).into_iter().map(|c| c.name).collect();
        let disp = dispatched(src, "let r = match a.get(1)");
        let missing: Vec<&String> = disp.iter().filter(|d| !d.starts_with("--") && !names.contains(d)).collect();
        assert!(missing.is_empty(), "dispatched but not in USAGE: {missing:?}");
        let stale: Vec<&String> = names.iter().filter(|n| !disp.contains(n)).collect();
        assert!(stale.is_empty(), "in USAGE but not dispatched: {stale:?}");
    }

    #[test]
    fn worker_list_matches_worker_dispatch() {
        let src = include_str!("main.rs");
        let mut disp = dispatched(src, "let res = match argv.get(1)");
        disp.sort();
        let mut list: Vec<String> = crate::WORKER_COMMANDS.iter().map(|s| s.to_string()).collect();
        list.sort();
        assert_eq!(disp, list);
    }

    #[test]
    fn every_mcp_tool_maps_to_a_documented_cli_command() {
        let names: Vec<String> = parse_usage(crate::USAGE).into_iter().map(|c| c.name).collect();
        for t in crate::mcp::tool_list().as_array().unwrap() {
            let n = t["name"].as_str().unwrap();
            if let Some(c) = cli_of_tool(n) {
                let head = c.split(' ').next().unwrap().to_string();
                assert!(names.contains(&head), "MCP tool {n} runs `{c}`, which USAGE does not document");
            }
        }
    }

    #[test]
    fn index_has_both_sides_and_summaries() {
        let idx = index(crate::USAGE, crate::WORKER_COMMANDS);
        let cli = idx["cli"].as_array().unwrap();
        assert!(cli.iter().all(|c| !c["summary"].as_str().unwrap().is_empty()), "a CLI command without a summary");
        let export = cli.iter().find(|c| c["name"] == "export").unwrap();
        assert_eq!(export["mcp"], json!(["export"]));
        let tx = idx["mcp"].as_array().unwrap().iter().find(|t| t["commandId"] == "tx").unwrap();
        assert_eq!(tx["cli"], Value::Null);
        let check = idx["mcp"].as_array().unwrap().iter().find(|t| t["commandId"] == "check").unwrap();
        assert_eq!(check["read_only"], true);
    }

    #[test]
    fn envelope_translates_like_mcp() {
        let req = json!({"commandId": "inspect", "arguments": {"scene": "s.json", "object": "cube"}});
        let argv = envelope_argv(&req).unwrap().unwrap();
        assert_eq!(argv, vec!["inspect", "s.json", "--object", "cube"]);
        let bad = json!({"commandId": "inspect", "arguments": {"scene": "s.json", "nope": 1}});
        assert!(envelope_argv(&bad).unwrap().is_err());
        assert!(envelope_argv(&json!({"args": ["inspect"]})).is_none());
    }
}
