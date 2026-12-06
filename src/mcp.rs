//! Servidor MCP (Model Context Protocol) do lampião: `lampiao mcp` fala JSON-RPC 2.0 por stdio (uma mensagem por linha)
//! e expõe `spec`, `probe`, `render` e `snapshot`. O render e o snapshot rodam este mesmo executável como subprocesso,
//! então o stdout do servidor fica só para o protocolo.

use serde_json::{json, Map, Value};
use std::io::{BufRead, Write};
use std::process::Command;

const PROTOCOL: &str = "2024-11-05";

fn tools() -> Value {
    json!([
        {
            "name": "spec",
            "description": "Formato completo de entrada (scene.json + frames.jsonl, nós de material, motores). Leia antes de montar uma cena.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false}
        },
        {
            "name": "probe",
            "description": "GPU encontrada pelo wgpu (nome, backend, tipo).",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false}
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
            "description": "Renderiza um RemoteSceneSnapshot (JSON) numa imagem .jpg ou .png.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "description": "caminho do snapshot JSON"},
                    "out": {"type": "string", "description": "imagem de saída (.jpg ou .png)"},
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                    "samples": {"type": "integer", "minimum": 1},
                    "quality": {"type": "integer", "minimum": 1, "maximum": 100}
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
            "description": "Aplica JSON Merge Patch (RFC 7396) em um scene.json e valida a cena resultante.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string"},
                    "patch": {"type": "string"},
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
        }
    ])
}

fn text(t: impl Into<String>, is_error: bool) -> Value {
    json!({"content": [{"type": "text", "text": t.into()}], "isError": is_error})
}

fn str_arg(a: &Map<String, Value>, k: &str) -> Result<Option<String>, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("\"{k}\" precisa ser texto")),
    }
}
fn int_arg(a: &Map<String, Value>, k: &str) -> Result<Option<u64>, String> {
    match a.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_u64().filter(|n| *n >= 1).map(Some).ok_or_else(|| format!("\"{k}\" precisa ser inteiro ≥ 1")),
    }
}
fn need(a: &Map<String, Value>, k: &str) -> Result<String, String> {
    str_arg(a, k)?.filter(|s| !s.is_empty()).ok_or_else(|| format!("falta \"{k}\""))
}

/// Linha de comando do subprocesso para `render`/`snapshot` (sem o executável).
fn command_args(name: &str, a: &Map<String, Value>) -> Result<Vec<String>, String> {
    let mut v = Vec::new();
    match name {
        "render" => {
            v.extend(["render".into(), need(a, "scene")?, need(a, "frames")?, "--out".into(), str_arg(a, "out")?.unwrap_or_else(|| "out".into())]);
            if let Some(o) = str_arg(a, "only")? {
                v.extend(["--only".into(), o]);
            }
            if let Some(n) = int_arg(a, "every")? {
                v.extend(["--every".into(), n.to_string()]);
            }
            match a.get("skip_existing") {
                None | Some(Value::Null) | Some(Value::Bool(false)) => {}
                Some(Value::Bool(true)) => v.push("--skip-existing".into()),
                Some(_) => return Err("\"skip_existing\" precisa ser true/false".into()),
            }
            if let Some(n) = int_arg(a, "threads")? {
                v.extend(["--threads".into(), n.to_string()]);
            }
            if let Some(vp) = str_arg(a, "video")? {
                v.extend(["--video".into(), vp]);
            }
        }
        "snapshot" => {
            v.extend(["snapshot".into(), need(a, "scene")?, "--out".into(), need(a, "out")?]);
            for k in ["width", "height", "samples", "quality"] {
                if let Some(n) = int_arg(a, k)? {
                    v.extend([format!("--{k}"), n.to_string()]);
                }
            }
        }
        "export" => {
            v.extend(["export".into(), need(a, "scene")?]);
            if let Some(f) = str_arg(a, "frames")? {
                v.push(f);
            }
            v.extend(["--out".into(), need(a, "out")?]);
            if let Some(n) = a.get("frame").filter(|x| !x.is_null()) {
                let n = n.as_i64().ok_or("\"frame\" precisa ser inteiro")?;
                v.extend(["--frame".into(), n.to_string()]);
            }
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
            match a.get("equip") {
                None | Some(Value::Null) | Some(Value::Bool(false)) => {}
                Some(Value::Bool(true)) => v.push("--equip".into()),
                Some(_) => return Err("\"equip\" precisa ser true/false".into()),
            }
        }
        "voxel_paint" => {
            v.extend(["voxel".into(), "paint".into(), need(a, "model")?, "--ops".into(), need(a, "ops")?]);
        }
        "voxel_export" => {
            v.extend(["voxel".into(), "export".into(), need(a, "model")?, "--out".into(), need(a, "out")?]);
            match a.get("studio") {
                None | Some(Value::Null) | Some(Value::Bool(false)) => {}
                Some(Value::Bool(true)) => v.push("--studio".into()),
                Some(_) => return Err("\"studio\" precisa ser true/false".into()),
            }
        }
        "voxel_import_bbmodel" => {
            v.extend(["voxel".into(), "import-bbmodel".into(), need(a, "bbmodel")?, "--out".into(), need(a, "out")?]);
        }
        _ => return Err(format!("ferramenta sem subprocesso: {name}")),
    }
    if let Some(k) = a.keys().find(|k| !tool_keys(name).contains(&k.as_str())) {
        return Err(format!("argumento desconhecido \"{k}\""));
    }
    Ok(v)
}

fn tool_keys(name: &str) -> &'static [&'static str] {
    match name {
        "render" => &["scene", "frames", "out", "only", "every", "skip_existing", "threads", "video"],
        "snapshot" => &["scene", "out", "width", "height", "samples", "quality"],
        "export" => &["scene", "frames", "out", "frame"],
        "bake" => &["scene", "object", "pass", "size", "out"],
        "bake_sim" => &["scene", "frames", "out"],
        "edit" => &["spec", "out"],
        "edit_scene" => &["scene", "patch", "out"],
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

/// Roda o próprio executável (não um `lampiao` qualquer do PATH) e devolve stdout + eventos do stderr.
fn run_self(args: &[String]) -> Value {
    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => return text(format!("não achei o executável do lampião: {e}"), true),
    };
    match Command::new(exe).args(args).stdin(std::process::Stdio::null()).output() {
        Ok(o) => {
            let mut t = String::from_utf8_lossy(&o.stderr).into_owned();
            let so = String::from_utf8_lossy(&o.stdout);
            if !so.trim().is_empty() {
                t = format!("{so}\n{t}");
            }
            let code = o.status.code().unwrap_or(-1);
            if code != 0 {
                t.push_str(&format!("\n{{\"exit_code\":{code}}}"));
            }
            text(t, !o.status.success())
        }
        Err(e) => text(format!("falha ao rodar o lampião: {e}"), true),
    }
}

fn call_tool(name: &str, args: &Map<String, Value>) -> Value {
    match name {
        "spec" => text(include_str!("../docs/FORMATO.md"), false),
        "probe" => run_self(&["probe".into()]),
        "render" | "snapshot" | "export" | "bake" | "bake_sim" | "edit" | "edit_scene"
        | "voxel_init" | "voxel_info" | "voxel_equip" | "voxel_add_cube" | "voxel_add_accessory"
        | "voxel_paint" | "voxel_export" | "voxel_import_bbmodel" => match command_args(name, args) {
            Ok(a) => run_self(&a),
            Err(e) => text(e, true),
        },
        _ => text(format!("ferramenta desconhecida: {name}"), true),
    }
}

fn reply(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}
fn error(id: Value, code: i64, msg: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": msg.into()}})
}

/// Uma mensagem já decodificada → resposta. Notificações (sem `id`) não têm resposta.
fn handle(req: &Value) -> Option<Value> {
    let Some(obj) = req.as_object() else { return Some(error(Value::Null, -32600, "requisição inválida")) };
    let id = obj.get("id").cloned();
    let Some(method) = obj.get("method").and_then(|m| m.as_str()) else {
        // resposta de um pedido nosso (não fazemos nenhum) ou lixo: só responde se houver id
        return id.map(|id| error(id, -32600, "requisição sem \"method\""));
    };
    let id = id?; // notificação (ex.: notifications/initialized): nunca responder
    let params = obj.get("params").and_then(|p| p.as_object()).cloned().unwrap_or_default();
    Some(match method {
        "initialize" => reply(
            id,
            json!({
                "protocolVersion": PROTOCOL,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "lampiao", "version": env!("CARGO_PKG_VERSION")},
                "instructions": "Leia a ferramenta spec antes de montar scene.json/frames.jsonl. render devolve os eventos JSON; confira as imagens geradas."
            }),
        ),
        "ping" => reply(id, json!({})),
        "tools/list" => reply(id, json!({"tools": tools()})),
        "tools/call" => {
            let Some(name) = params.get("name").and_then(|n| n.as_str()) else { return Some(error(id, -32602, "tools/call sem \"name\"")) };
            let args = match params.get("arguments") {
                None | Some(Value::Null) => Map::new(),
                Some(Value::Object(m)) => m.clone(),
                Some(_) => return Some(error(id, -32602, "\"arguments\" precisa ser objeto")),
            };
            reply(id, call_tool(name, &args))
        }
        _ => error(id, -32601, format!("método não encontrado: {method}")),
    })
}

/// Uma linha do stdin → resposta (ou nada).
fn handle_line(line: &str) -> Option<Value> {
    if line.trim().is_empty() {
        return None;
    }
    match serde_json::from_str::<Value>(line) {
        Ok(Value::Array(_)) => Some(error(Value::Null, -32600, "lotes JSON-RPC não são aceitos")),
        Ok(v) => handle(&v),
        Err(e) => Some(error(Value::Null, -32700, format!("JSON inválido: {e}"))),
    }
}

/// Laço do servidor: lê mensagens do stdin até fechar, responde no stdout.
pub fn run() -> anyhow::Result<()> {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        if let Some(r) = handle_line(&line?) {
            writeln!(out, "{r}")?;
            out.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notificacao_nao_tem_resposta() {
        assert!(handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());
        assert!(handle_line("").is_none());
    }

    #[test]
    fn erros_do_protocolo() {
        assert_eq!(handle_line("{oops").unwrap()["error"]["code"], -32700);
        assert_eq!(handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"x/y"}"#).unwrap()["error"]["code"], -32601);
        assert_eq!(handle_line(r#"[1]"#).unwrap()["error"]["code"], -32600);
    }

    #[test]
    fn initialize_e_lista() {
        let r = handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#).unwrap();
        assert_eq!(r["id"], 1);
        assert_eq!(r["result"]["protocolVersion"], PROTOCOL);
        let r = handle_line(r#"{"jsonrpc":"2.0","id":"a","method":"tools/list"}"#).unwrap();
        let names: Vec<&str> = r["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(
            names,
            [
                "spec", "probe", "render", "snapshot", "export", "bake", "bake_sim", "edit", "edit_scene",
                "voxel_init", "voxel_info", "voxel_equip", "voxel_add_cube", "voxel_add_accessory",
                "voxel_paint", "voxel_export", "voxel_import_bbmodel",
            ]
        );
    }

    #[test]
    fn argumentos_viram_linha_de_comando() {
        let a = |j: &str| serde_json::from_str::<Map<String, Value>>(j).unwrap();
        assert_eq!(
            command_args("render", &a(r#"{"scene":"s.json","frames":"f.jsonl","out":"o","only":"1-3","every":2,"skip_existing":true,"threads":8}"#)).unwrap(),
            ["render", "s.json", "f.jsonl", "--out", "o", "--only", "1-3", "--every", "2", "--skip-existing", "--threads", "8"]
        );
        assert_eq!(
            command_args("snapshot", &a(r#"{"scene":"s.json","out":"x.png","width":640}"#)).unwrap(),
            ["snapshot", "s.json", "--out", "x.png", "--width", "640"]
        );
        assert!(command_args("render", &a(r#"{"scene":"s.json"}"#)).unwrap_err().contains("frames"));
        assert_eq!(
            command_args("export", &a(r#"{"scene":"s.json","frames":"f.jsonl","out":"x.glb","frame":12}"#)).unwrap(),
            ["export", "s.json", "f.jsonl", "--out", "x.glb", "--frame", "12"]
        );
        assert_eq!(command_args("export", &a(r#"{"scene":"s.json","out":"x.stl"}"#)).unwrap(), ["export", "s.json", "--out", "x.stl"]);
        assert_eq!(
            command_args("bake", &a(r#"{"scene":"s.json","object":"box","pass":"ao","size":256,"out":"ao.png"}"#)).unwrap(),
            ["bake", "s.json", "--object", "box", "--out", "ao.png", "--pass", "ao", "--size", "256"]
        );
        assert_eq!(
            command_args("edit_scene", &a(r#"{"scene":"s.json","patch":"p.json","out":"o.json"}"#)).unwrap(),
            ["edit-scene", "s.json", "--patch", "p.json", "--out", "o.json"]
        );
        assert_eq!(
            command_args("voxel_equip", &a(r#"{"model":"h.voxel.json","slot":"hair","item":"spiky_hair"}"#)).unwrap(),
            ["voxel", "equip", "h.voxel.json", "--slot", "hair", "--item", "spiky_hair"]
        );
        assert_eq!(
            command_args("voxel_export", &a(r#"{"model":"h.voxel.json","out":"studio","studio":true}"#)).unwrap(),
            ["voxel", "export", "h.voxel.json", "--out", "studio", "--studio"]
        );
        assert!(command_args("export", &a(r#"{"scene":"s.json"}"#)).unwrap_err().contains("out"));
        assert!(command_args("render", &a(r#"{"scene":"s","frames":"f","every":0}"#)).is_err());
        assert!(command_args("render", &a(r#"{"scene":"s","frames":"f","quality":3}"#)).unwrap_err().contains("quality"));
        // erro de argumento vem como resultado da ferramenta (isError), não como erro do protocolo
        let r = handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"render","arguments":{}}}"#).unwrap();
        assert_eq!(r["result"]["isError"], true);
    }
}
