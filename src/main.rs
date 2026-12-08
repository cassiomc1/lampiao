//! lampião — renderizador 3D headless para agentes (sem interface gráfica).
//! Entrada: scene.json + frames.jsonl. Saída: JPEGs + eventos JSON (uma linha por evento) no stderr.
mod agent_ux;
mod anim;
mod bevel;
mod compositor;
mod condition;
mod constraints;
mod curves;
mod draw;
mod drivers;
mod level;
mod oracle;
mod pathcurve;
mod physics;
mod place;
mod presets;
mod profiling;
mod budgets;
mod compare;
mod journal;
mod splat;
mod nodes;
mod parity;
mod pt;
mod geom;
mod geonodes;
mod mesh;
mod mesh_ops;
mod modifiers;
mod particles;
mod sequencer;
mod sha256;
mod sim;
mod subdiv;
mod heighteval;
mod import;
mod inspect;
mod look;
mod export;
mod mcp;
mod gpu;
mod scene;
mod snapshot;
mod tex;
mod uv_bake;
mod video;
mod voxel;
mod world;
#[cfg(feature = "gui")]
mod ui;

use anyhow::Context;
use std::io::Write;
use std::sync::{mpsc, Arc, Mutex};

type JpegJob = (String, u32, u32, OutImg);

/// Formatos aceitos em `"format"` do scene.json.
pub const FORMATS: [&str; 5] = ["jpg", "png", "png16", "exr", "exr32"];

/// Uma imagem pronta para gravar: os pixels finais e, no EXR, os passes que entram como camadas no mesmo arquivo.
struct OutImg {
    pix: gpu::Pix,
    aov: Vec<pt::AovImg>,
    /// EXR em float 32 (senão meia precisão, o padrão do Blender)
    full_float: bool,
}

impl From<Vec<u8>> for OutImg {
    fn from(v: Vec<u8>) -> Self {
        OutImg { pix: gpu::Pix::U8(v), aov: Vec::new(), full_float: false }
    }
}
type JpegWorker = std::thread::JoinHandle<anyhow::Result<usize>>;

const USO: &str = "lampiao — render 3D headless (wgpu: Metal/Vulkan) para agentes

uso:
  lampiao render <scene.json> <frames.jsonl> --out <pasta> [--only A-B] [--every N] [--skip-existing] [--threads N] [--video out.avi|out.y4m] [--strict] [--hash] [--out-force] [--timings report.json]
                      grava fNNNN.jpg, ou .png/.exr conforme \"format\" no scene.json (jpg, png, png16, exr, exr32)
  lampiao edit <edit.json> --out <pasta>
                      monta clipes, transições, legendas SRT, áudio WAV e vídeo sem ffmpeg
  lampiao edit-scene <scene.json> --patch <patch.json|JSON> [--out <out.json>]
                      aplica RFC 7396 JSON Merge Patch (arquivo ou JSON inline), valida e mostra o diff
  lampiao look <scene.json> [frames.jsonl] --out <sheet.jpg> [--views iso,front,right,top] [--frames 1,8,16] [--objects a,b] [--size 384] [--max-side 1280] [--frame N] [--strict]
                      renderiza múltiplas vistas ou quadros temporais com rótulos em um contact sheet JPEG (sem ffmpeg)
  lampiao draw <scene.json> [frames.jsonl] --out <blueprint.svg> [--objects a,b] [--frame N]
                      gera blueprint técnico SVG cotado em 4 vistas ortográficas (TOP/FRONT/RIGHT/ISO)
  lampiao trace <img.png> --out <curve.json> [--threshold 0.5] [--simplify 1.2] [--scale 1.0]
                      traça imagem PNG para curvas 2D (kind: curve) em Rust puro
  lampiao condition <scene.json> [--out <x.glb|x.3mf|x.usdz|x.obj>] [--weld 0.001] [--lods 0.5,0.25] [--hulls 8] [--quantize]
                      condiciona malha (weld, inércia exata, estabilidade, LODs QEM e cascos convexos CoACD)
  lampiao check-level <scene.json> [--voxel 0.25] [--player-height 1.8] [--seed x,y,z] [--reach a:b]
                      verifica vazamentos (leak flood-fill), navmesh voxel, A* e linha de visão (LOS)
  lampiao presets     lista os 32 materiais PBR calibrados (preset:<nome>)
  lampiao worker      worker persistente JSON-lines via stdin/stdout (reusa processo entre chamadas)
  lampiao check <scene.json> [frames.jsonl] [--profile general|game|print] [--target game|unity|mobile|print] [--max-tris N] [--objects a,b] [--frame N]
                      auditoria geométrica (non-manifold, normais, watertight, UVs, orçamento de triângulos);
                      --target soma orçamentos por alvo (triângulos por objeto e lado máximo de textura)
  lampiao compare <a.png|jpg> <b.png|jpg> [--diff out.png]
                      compara duas imagens pixel a pixel: PSNR, diferença máxima e pixels diferentes (--diff grava
                      uma imagem marcando os diferentes em vermelho)
  lampiao measure <scene.json> [frames.jsonl] --action bounds|distance|overlaps [--objects a,b] [--frame N]
                      mede bounding boxes, distâncias entre superfícies e sobreposições em world-space
  lampiao inspect <scene.json> [frames.jsonl] [--object <nome>] [--frame N]
                      resumo compacto da cena ou detalhes de um objeto sem despejar o JSON inteiro
  lampiao stage <scene.json> [--out <out.json>] [--frames-out <frames.jsonl>] [--view iso|front|...] [--preset studio|dark|bright] [--objects a,b]
                      configura câmera, iluminação 3-pontos, chão e mundo proporcionais ao assunto
  lampiao voxel <init|info|equip|add-cube|add-accessory|paint|export|import-bbmodel> ...
                      modelador modular voxel/pixel-art estilo Blockbench (acessórios trocáveis, .bbmodel, .glb, --studio)
  lampiao snapshot <snapshot.json|-> --out <img.jpg|img.png> [--width N] [--height N] [--samples N] [--quality N]
                      renderiza um RemoteSceneSnapshot do DuMalEngine (substitui o backend blender_cycles)
  lampiao export <scene.json> [frames.jsonl] --out <x.glb|x.obj|x.ply|x.stl|x.3mf|x.usda|x.usdz> [--frame N] [--quantize]
                      exporta a cena avaliada no quadro N (padrão: o primeiro) com modificadores aplicados
  lampiao bake <scene.json> --object <nome|idx> --pass <albedo|normal|ao|rough|emit|orm> [--size N] --out <img.png>
                      assa passe em espaço UV do objeto para textura PNG
  lampiao bake-sim <scene.json> <frames.jsonl> --out <pasta>
                      pré-simula partículas para arquivos de cache binário (.lptc)
  lampiao montar <plano.json> <saida.mp4> [--threads N]
      montagem final sem ffmpeg (só macOS): clipes → escala Lanczos + CAS, camada de legendas,
      voz + SFX + room-tone + música com sidechain, -14 LUFS, H.264 (VideoToolbox) + AAC (AudioToolbox)
  lampiao version     versão, commit e contrato da ponte (JSON)
  lampiao spec        imprime o formato de entrada (para o agente ler)
  lampiao probe       mostra a GPU encontrada (JSON)
  lampiao mcp [--read-only] [--compact]
                      servidor MCP por stdio (tools, prompts, resources, snapshots tx e retorno de imagem inline)
  lampiao ui [scene.json]
                      abre a interface gráfica minimalista tema escuro (compilar com --features gui)

render regrava os quadros selecionados por padrão. --skip-existing é retomada explícita:
use somente após validar que cena, quadros e parâmetros do render não mudaram.
Saída .jpg = JPEG; .png = PNG com alfa (post.transparent, como o Film > Transparent do Cycles);
format png16 = PNG de 16 bits; exr/exr32 = EXR linear de cena com os passes (post.aov) como camadas.

eventos no stderr (JSON por linha): load, frame (a cada 25), warn, done, error";

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = match a.get(1).map(|s| s.as_str()) {
        Some("render") => render(&a),
        Some("snapshot") => render_snapshot(&a),
        Some("export") => export(&a),
        Some("bake") => bake_cli(&a),
        Some("bake-sim") => bake_sim_cli(&a),
        Some("edit") => edit_cli(&a),
        Some("edit-scene") => edit_scene_cli(&a),
        Some("montar") => montar_cli(&a),
        Some("version") | Some("--version") => {
            // PONTE: versão do contrato ponte ↔ binário (segmentos, recibo --hash, partículas da ponte)
            println!("{}", serde_json::json!({"versao": env!("CARGO_PKG_VERSION"), "git": env!("LAMPIAO_GIT"), "ponte": 3}));
            Ok(())
        }
        Some("look") => look_cli(&a),
        Some("check") => check_cli(&a),
        Some("compare") => compare::run_cli(&a),
        Some("measure") => measure_cli(&a),
        Some("inspect") => inspect_cli(&a),
        Some("stage") => stage_cli(&a),
        Some("draw") => draw_cli(&a),
        Some("trace") => draw::run_trace_cli(&a),
        Some("condition") => condition::run_condition_cli(&a),
        Some("batch") => condition::run_batch_cli(&a),
        Some("check-level") => level::run_check_level_cli(&a),
        Some("presets") => {
            println!("{}", serde_json::to_string_pretty(&presets::list_presets_json()).unwrap());
            Ok(())
        }
        Some("doctor") => agent_ux::run_doctor().map(|rep| {
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }),
        Some("skills") => agent_ux::run_skills_cli(&a),
        Some("init") => agent_ux::run_init_cli(&a),
        Some("watch") => agent_ux::run_watch_cli(&a),
        Some("export-shader") => agent_ux::run_export_shader_cli(&a),
        Some("worker") => worker_cli(),
        Some("voxel") => voxel::cli(&a),
        Some("spec") => {
            let topic = arg(&a, "--topic");
            agent_ux::get_spec(topic.as_deref()).map(|s| println!("{s}"))
        }
        Some("probe") => gpu::Gpu::new(256, &nodes::empty()).map(|g| {
            let adapters = gpu::list_adapters();
            println!("{}", serde_json::json!({"gpu": g.info, "adapters": adapters}));
        }),
        Some("mcp") => mcp::run_opts(a.iter().any(|x| x == "--read-only"), a.iter().any(|x| x == "--compact")),
        Some("ui") => {
            #[cfg(feature = "gui")]
            {
                let p = a.get(2).map(std::path::PathBuf::from);
                ui::run(p)
            }
            #[cfg(not(feature = "gui"))]
            {
                Err(anyhow::anyhow!(
                    "este binário foi compilado sem GUI. Compile com: cargo run --release --features gui -- ui [scene.json]"
                ))
            }
        }
        _ => {
            eprintln!("{USO}");
            std::process::exit(2)
        }
    };
    if let Err(e) = r {
        eprintln!("{}", serde_json::json!({"ev": "error", "msg": format!("{e:#}")}));
        std::process::exit(1);
    }
}

#[cfg(target_os = "macos")]
fn montar_cli(a: &[String]) -> anyhow::Result<()> {
    let threads = arg(a, "--threads").map(|t| t.parse()).transpose()?.unwrap_or(2usize);
    let pos: Vec<&String> = a.iter().skip(2).enumerate()
        .filter(|(i, x)| !x.starts_with("--") && (*i == 0 || a[i + 1] != "--threads"))
        .map(|(_, x)| x).collect();
    anyhow::ensure!(pos.len() == 2, "uso: lampiao montar <plano.json> <saida.mp4> [--threads N]");
    let plano: lampiao_montador::Plano = serde_json::from_str(&std::fs::read_to_string(pos[0])?)
        .map_err(|e| anyhow::anyhow!("{}: {e}", pos[0]))?;
    let rel = lampiao_montador::montar(&plano, pos[1], threads)?;
    eprintln!("{}", serde_json::json!({"ev": "done", "out": pos[1], "relatorio": rel}));
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn montar_cli(_: &[String]) -> anyhow::Result<()> {
    anyhow::bail!("lampiao montar só existe no macOS (VideoToolbox/AudioToolbox)")
}

fn bake_cli(args: &[String]) -> anyhow::Result<()> {
    anyhow::ensure!(args.len() >= 3, "uso: lampiao bake <scene.json> --object <nome|idx> --pass <albedo|normal|ao|rough|emit> [--size N] --out <img.png>");
    let scene_path = &args[2];
    let mut obj = String::new();
    let mut pass = "albedo".to_string();
    let mut size = 512u32;
    let mut out = String::new();
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--object" if i + 1 < args.len() => { obj = args[i + 1].clone(); i += 2; }
            "--pass" if i + 1 < args.len() => { pass = args[i + 1].clone(); i += 2; }
            "--size" if i + 1 < args.len() => { size = args[i + 1].parse().context("--size")?; i += 2; }
            "--out" if i + 1 < args.len() => { out = args[i + 1].clone(); i += 2; }
            other => anyhow::bail!("bake: argumento desconhecido {other}"),
        }
    }
    anyhow::ensure!(!obj.is_empty(), "bake: falta --object");
    anyhow::ensure!(!out.is_empty(), "bake: falta --out");
    uv_bake::run_bake(scene_path, &obj, &pass, size, &out)
}

fn bake_sim_cli(args: &[String]) -> anyhow::Result<()> {
    anyhow::ensure!(args.len() >= 4, "uso: lampiao bake-sim <scene.json> <frames.jsonl> --out <pasta>");
    let (sc, fr) = (&args[2], &args[3]);
    let mut out = String::new();
    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => { out = args[i + 1].clone(); i += 2; }
            other => anyhow::bail!("bake-sim: argumento desconhecido {other}"),
        }
    }
    anyhow::ensure!(!out.is_empty(), "bake-sim: falta --out");
    particles::run_bake_sim(sc, fr, &out)
}

fn edit_cli(args: &[String]) -> anyhow::Result<()> {
    anyhow::ensure!(args.len() >= 3, "uso: lampiao edit <edit.json> --out <pasta>");
    let spec = &args[2];
    let out = arg(args, "--out").unwrap_or_else(|| "edit_out".into());
    sequencer::run_edit(spec, &out)
}

fn json_merge_patch(target: &mut serde_json::Value, patch: &serde_json::Value) {
    if let serde_json::Value::Object(pm) = patch {
        if !target.is_object() {
            *target = serde_json::Value::Object(serde_json::Map::new());
        }
        let tm = target.as_object_mut().unwrap();
        for (k, v) in pm {
            if v.is_null() {
                tm.remove(k);
            } else if let Some(existing) = tm.get_mut(k) {
                json_merge_patch(existing, v);
            } else {
                let mut empty = serde_json::Value::Null;
                json_merge_patch(&mut empty, v);
                tm.insert(k.clone(), empty);
            }
        }
    } else {
        *target = patch.clone();
    }
}

fn edit_scene_cli(args: &[String]) -> anyhow::Result<()> {
    anyhow::ensure!(args.len() >= 3, "uso: lampiao edit-scene <scene.json> --patch <patch.json|JSON> [--out <out.json>]");
    let sp = &args[2];
    let patch_arg = arg(args, "--patch").ok_or_else(|| anyhow::anyhow!("edit-scene: falta --patch <patch.json|JSON>"))?;
    let out_p = arg(args, "--out").unwrap_or_else(|| sp.clone());
    let before: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(sp)?)?;
    let mut base = before.clone();
    let patch_str = if patch_arg.trim_start().starts_with('{') {
        patch_arg
    } else {
        std::fs::read_to_string(&patch_arg).with_context(|| format!("lendo patch {patch_arg}"))?
    };
    let patch: serde_json::Value = serde_json::from_str(&patch_str).context("edit-scene: JSON de patch inválido")?;
    json_merge_patch(&mut base, &patch);
    // valida o JSON resultante contra Scene antes de gravar
    let _: scene::Scene = serde_json::from_value(base.clone())
        .map_err(|e| anyhow::anyhow!("edit-scene: invalid resulting scene: {}", agent_ux::format_scene_error(&e.to_string())))?;
    let diff = inspect::diff_scene_json(&before, &base);
    let txt = serde_json::to_string_pretty(&base)?;
    atomic_write(&out_p, "edit-scene", |w| Ok(w.write_all(txt.as_bytes())?))?;
    eprintln!("{}", serde_json::json!({"ev": "edited_scene", "out": out_p, "diff": diff}));
    Ok(())
}

fn parse_csv_arg(a: &[String], flag: &str) -> Vec<String> {
    arg(a, flag)
        .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
        .unwrap_or_default()
}

fn check_cli(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("check: falta scene.json"))?;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    let frame = arg(a, "--frame").map(|s| s.parse::<i64>().context("--frame")).transpose()?;
    let profile = arg(a, "--profile").unwrap_or_else(|| "general".into());
    let max_tris = arg(a, "--max-tris").map(|s| s.parse::<usize>().context("--max-tris")).transpose()?;
    let objects = parse_csv_arg(a, "--objects");
    let target = arg(a, "--target");
    if a.iter().any(|x| x == "--anim") {
        let sc: scene::Scene = serde_json::from_str(&std::fs::read_to_string(sp)?)
            .map_err(|e| anyhow::anyhow!("{sp}: {}", agent_ux::format_scene_error(&e.to_string())))?;
        let mut frames = match fp {
            Some(f) => scene::load_frames(f)?,
            None => vec![serde_json::from_str::<scene::Frame>(r#"{"f": 1}"#)?],
        };
        curves::apply(&sc, &mut frames)?;
        let res = anim::lint_animation(&sc, &frames);
        println!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }
    let res = inspect::run_check(sp, fp, frame, &profile, max_tris, &objects, target.as_deref())?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}

fn measure_cli(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("measure: falta scene.json"))?;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    let frame = arg(a, "--frame").map(|s| s.parse::<i64>().context("--frame")).transpose()?;
    let action = arg(a, "--action").unwrap_or_else(|| "bounds".into());
    let objects = parse_csv_arg(a, "--objects");
    let res = inspect::run_measure(sp, fp, frame, &action, &objects)?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}

fn inspect_cli(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("inspect: falta scene.json"))?;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    let frame = arg(a, "--frame").map(|s| s.parse::<i64>().context("--frame")).transpose()?;
    let object = arg(a, "--object");
    let res = inspect::run_inspect(sp, fp, frame, object.as_deref())?;
    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}

fn stage_cli(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("stage: falta scene.json"))?;
    let out = arg(a, "--out");
    let frames_out = arg(a, "--frames-out");
    let view = arg(a, "--view").unwrap_or_else(|| "iso".into());
    let preset = arg(a, "--preset").unwrap_or_else(|| "studio".into());
    let objects = parse_csv_arg(a, "--objects");
    let res = inspect::run_stage(sp, out.as_deref(), frames_out.as_deref(), &view, &preset, &objects)?;
    eprintln!("{}", res);
    Ok(())
}

fn look_cli(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("look: falta scene.json"))?;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    let out = arg(a, "--out").ok_or_else(|| anyhow::anyhow!("look: falta --out <sheet.jpg>"))?;
    let frame = arg(a, "--frame").map(|s| s.parse::<i64>().context("--frame")).transpose()?;
    let frames: Vec<i64> = parse_csv_arg(a, "--frames")
        .into_iter()
        .filter_map(|s| s.parse::<i64>().ok())
        .collect();
    let views = parse_csv_arg(a, "--views");
    let objects = parse_csv_arg(a, "--objects");
    let tile_size = arg(a, "--size").and_then(|s| s.parse().ok()).unwrap_or(384u32);
    let max_side = arg(a, "--max-side").and_then(|s| s.parse().ok()).unwrap_or(1280u32);
    let quality = arg(a, "--quality").and_then(|s| s.parse().ok()).unwrap_or(85u8);
    let strict = a.iter().any(|x| x == "--strict");
    let lens = arg(a, "--lens");
    let res = look::run_look(look::LookOpts {
        scene_path: sp,
        frames_path: fp,
        frame,
        frames,
        out_path: &out,
        views,
        objects,
        tile_size,
        max_side,
        quality,
        strict,
        lens,
    })?;
    eprintln!("{}", res);
    Ok(())
}

fn draw_cli(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--")).ok_or_else(|| anyhow::anyhow!("draw: falta scene.json"))?;
    let fp = a.get(3).filter(|x| !x.starts_with("--")).map(|s| s.as_str());
    let out = arg(a, "--out").ok_or_else(|| anyhow::anyhow!("draw: falta --out <blueprint.svg>"))?;
    let frame = arg(a, "--frame").map(|s| s.parse::<i64>().context("--frame")).transpose()?;
    let objects = parse_csv_arg(a, "--objects");
    let res = draw::run_draw(sp, fp, frame, &out, &objects)?;
    eprintln!("{}", res);
    Ok(())
}

/// Persistent JSON-lines worker via stdin/stdout: keeps the process and GPU context warm across calls.
fn worker_cli() -> anyhow::Result<()> {
    use std::io::BufRead;
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    // Pre-warm the GPU device (if available) to eliminate cold-start latency on subsequent calls
    let warm_gpu = gpu::Gpu::new(64, &nodes::empty()).ok();
    let gpu_name = warm_gpu.as_ref().map(|g| g.info.clone());
    writeln!(stdout, "{}", serde_json::json!({"ev": "worker_ready", "warm_gpu": gpu_name.is_some(), "gpu": gpu_name}))?;
    stdout.flush()?;
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: serde_json::Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                writeln!(stdout, "{}", serde_json::json!({"ok": false, "error": format!("JSON inválido: {e}")}))?;
                stdout.flush()?;
                continue;
            }
        };
        if req.get("op").and_then(|v| v.as_str()) == Some("ping") {
            writeln!(stdout, "{}", serde_json::json!({"ok": true, "warm_gpu": gpu_name.is_some()}))?;
            stdout.flush()?;
            continue;
        }
        let mut argv = vec!["lampiao".to_string()];
        if let Some(arr) = req.get("args").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    argv.push(s.to_string());
                }
            }
        }
        let t0 = std::time::Instant::now();
        let res = match argv.get(1).map(|s| s.as_str()) {
            Some("render") => render(&argv),
            Some("look") => look_cli(&argv),
            Some("export") => export(&argv),
            Some("check") => check_cli(&argv),
            Some("measure") => measure_cli(&argv),
            Some("inspect") => inspect_cli(&argv),
            Some("stage") => stage_cli(&argv),
            Some("draw") => draw_cli(&argv),
            Some("trace") => draw::run_trace_cli(&argv),
            Some("condition") => condition::run_condition_cli(&argv),
            Some("check-level") => level::run_check_level_cli(&argv),
            Some("edit-scene") => edit_scene_cli(&argv),
            Some("doctor") => agent_ux::run_doctor().map(|r| println!("{}", serde_json::to_string(&r).unwrap())),
            Some(other) => Err(anyhow::anyhow!("worker: comando não suportado '{other}'")),
            None => Err(anyhow::anyhow!("worker: falta args")),
        };
        let ms = t0.elapsed().as_millis() as u64;
        match res {
            Ok(()) => writeln!(stdout, "{}", serde_json::json!({"ok": true, "ms": ms}))?,
            Err(e) => writeln!(stdout, "{}", serde_json::json!({"ok": false, "ms": ms, "error": format!("{e:#}")}))?,
        }
        stdout.flush()?;
    }
    drop(warm_gpu);
    Ok(())
}

fn write_jpeg(path: &str, w: u32, h: u32, rgba: &[u8], quality: u8) -> anyhow::Result<()> {
    // Workers que recebem o mesmo destino não podem compartilhar o temporário.
    static NEXT_TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = format!("{path}.{}.{id}.tmp", std::process::id());
    let mut created = false;
    let result = (|| -> anyhow::Result<()> {
        anyhow::ensure!(
            (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(4)) == Some(rgba.len()),
            "tamanho RGBA inválido para {w}x{h}"
        );
        let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        if let Some(d) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(d).context("criar pasta de saída")?;
        }
        let f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)
            .context("criar JPEG temporário")?;
        created = true;
        let mut bw = std::io::BufWriter::new(f);
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bw, quality)
            .encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
            .context("codificar JPEG")?;
        bw.flush().context("gravar JPEG temporário")?;
        drop(bw);
        std::fs::rename(&tmp, path).context("renomear JPEG temporário")?;
        Ok(())
    })();
    if created && result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result.with_context(|| format!("JPEG {path}"))
}

/// PNG com alfa (o film transparente do Cycles só aparece nele, não no JPEG).
fn write_png(path: &str, w: u32, h: u32, rgba: &[u8]) -> anyhow::Result<()> {
    static NEXT_TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = format!("{path}.{}.{id}.tmp", std::process::id());
    let mut created = false;
    let result = (|| -> anyhow::Result<()> {
        anyhow::ensure!(
            (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(4)) == Some(rgba.len()),
            "tamanho RGBA inválido para {w}x{h}"
        );
        if let Some(d) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(d).context("criar pasta de saída")?;
        }
        let f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)
            .context("criar PNG temporário")?;
        created = true;
        let mut bw = std::io::BufWriter::new(f);
        image::write_buffer_with_format(&mut bw, rgba, w, h, image::ExtendedColorType::Rgba8, image::ImageFormat::Png)
            .context("codificar PNG")?;
        bw.flush().context("gravar PNG temporário")?;
        drop(bw);
        std::fs::rename(&tmp, path).context("renomear PNG temporário")?;
        Ok(())
    })();
    if created && result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result.with_context(|| format!("PNG {path}"))
}

/// `pasta/f0001.jpg` + `depth` → `pasta/f0001.depth.png`
fn aov_path(frame: &str, name: &str) -> String {
    let p = std::path::Path::new(frame);
    let stem = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "quadro".into());
    p.with_file_name(format!("{stem}.{name}.png")).to_string_lossy().to_string()
}

/// Passe (AOV) em PNG: 16 bits cinza (profundidade em cm, ids) ou 8 bits RGB (normal, albedo).
fn write_aov(path: &str, a: &pt::AovImg) -> anyhow::Result<()> {
    if let Some(d) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = format!("{path}.{}.tmp.png", std::process::id());
    if let Some(v) = &a.l16 {
        image::ImageBuffer::<image::Luma<u16>, _>::from_raw(a.w, a.h, v.clone()).ok_or_else(|| anyhow::anyhow!("passe {}", a.name))?.save(&tmp)?;
    } else if let Some(v) = &a.rgb8 {
        image::ImageBuffer::<image::Rgb<u8>, _>::from_raw(a.w, a.h, v.clone()).ok_or_else(|| anyhow::anyhow!("passe {}", a.name))?.save(&tmp)?;
    }
    std::fs::rename(&tmp, path).with_context(|| format!("passe {path}"))
}

/// Grava trocando no fim (temporário + rename), para nunca deixar um arquivo pela metade no destino.
fn atomic_write(path: &str, what: &str, body: impl FnOnce(&mut std::io::BufWriter<std::fs::File>) -> anyhow::Result<()>) -> anyhow::Result<()> {
    static NEXT_TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = format!("{path}.{}.{id}.tmp", std::process::id());
    let mut created = false;
    let result = (|| -> anyhow::Result<()> {
        if let Some(d) = std::path::Path::new(path).parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(d).context("criar pasta de saída")?;
        }
        let f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp).with_context(|| format!("criar {what} temporário"))?;
        created = true;
        let mut bw = std::io::BufWriter::new(f);
        body(&mut bw)?;
        bw.flush().with_context(|| format!("gravar {what} temporário"))?;
        drop(bw);
        std::fs::rename(&tmp, path).with_context(|| format!("renomear {what} temporário"))?;
        Ok(())
    })();
    if created && result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result.with_context(|| format!("{what} {path}"))
}

/// PNG RGBA 16 bits (valores de exibição, como o PNG 16 do Blender).
fn write_png16(path: &str, w: u32, h: u32, rgba: &[u16]) -> anyhow::Result<()> {
    anyhow::ensure!((w as usize) * (h as usize) * 4 == rgba.len(), "tamanho RGBA16 inválido para {w}x{h}");
    atomic_write(path, "PNG16", |bw| {
        let bytes: &[u8] = bytemuck::cast_slice(rgba);
        image::write_buffer_with_format(bw, bytes, w, h, image::ExtendedColorType::Rgba16, image::ImageFormat::Png).context("codificar PNG16")
    })
}

/// EXR linear de cena: RGBA + um canal por componente de cada passe (`Depth.Z`, `Normal.X`, …), numa parte só
/// (o "multilayer" que Blender, Nuke e afins leem). Compressão ZIP; meia precisão salvo `full`.
fn write_exr(path: &str, w: u32, h: u32, rgba: &[f32], aov: &[pt::AovImg], full: bool) -> anyhow::Result<()> {
    use exr::prelude::*;
    let n = (w as usize) * (h as usize);
    anyhow::ensure!(n * 4 == rgba.len(), "tamanho RGBA float inválido para {w}x{h}");
    let samples = |v: Vec<f32>, full: bool| if full { FlatSamples::F32(v) } else { FlatSamples::F16(v.into_iter().map(f16::from_f32).collect()) };
    let mut chans: Vec<AnyChannel<FlatSamples>> = Vec::new();
    for (c, name) in ["R", "G", "B", "A"].iter().enumerate() {
        chans.push(AnyChannel::new(*name, samples((0..n).map(|k| rgba[k * 4 + c]).collect(), full)));
    }
    for a in aov {
        anyhow::ensure!(a.w == w && a.h == h && a.f.len() == n * a.ch.len(), "passe {} com tamanho errado", a.name);
        for (c, name) in a.ch.iter().enumerate() {
            // passes de dado sempre em float 32, como o Blender; só os passes de cor seguem `full`
            let exact = full || !matches!(a.name, "albedo" | "emission" | "environment");
            let v: Vec<f32> = (0..n).map(|k| a.f[k * a.ch.len() + c]).collect();
            chans.push(AnyChannel::new(*name, samples(v, exact)));
        }
    }
    let layer = Layer::new((w as usize, h as usize), LayerAttributes::default(), Encoding::SMALL_LOSSLESS, AnyChannels::sort(SmallVec::from_vec(chans)));
    atomic_write(path, "EXR", |bw| Image::from_layer(layer).write().to_buffered(bw).map_err(|e| anyhow::anyhow!("codificar EXR: {e}")))
}

/// Grava no formato dos pixels; a extensão do caminho tem de bater (.exr para float, .png para 16 bits).
fn write_out(path: &str, w: u32, h: u32, img: &OutImg, quality: u8) -> anyhow::Result<()> {
    let ext = std::path::Path::new(path).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    match &img.pix {
        gpu::Pix::F32(v) => {
            anyhow::ensure!(ext == "exr", "{path}: format exr grava .exr");
            write_exr(path, w, h, v, &img.aov, img.full_float)
        }
        gpu::Pix::U16(v) => {
            anyhow::ensure!(ext == "png", "{path}: format png16 grava .png");
            write_png16(path, w, h, v)
        }
        gpu::Pix::U8(v) => {
            anyhow::ensure!(ext != "exr", "{path}: para .exr use \"format\": \"exr\" no scene.json");
            write_image(path, w, h, v, quality)
        }
    }
}

fn write_image(path: &str, w: u32, h: u32, rgba: &[u8], quality: u8) -> anyhow::Result<()> {
    if path.to_ascii_lowercase().ends_with(".png") {
        write_png(path, w, h, rgba)
    } else {
        write_jpeg(path, w, h, rgba, quality)
    }
}

#[cfg(test)]
fn jpeg_workers(threads: usize, quality: u8, hash: bool) -> (mpsc::SyncSender<JpegJob>, Vec<JpegWorker>) {
    jpeg_workers_profile(threads, quality, hash, None)
}

fn jpeg_workers_profile(threads: usize, quality: u8, hash: bool, report: Option<Arc<Mutex<profiling::Report>>>) -> (mpsc::SyncSender<JpegJob>, Vec<JpegWorker>) {
    let (tx, rx) = mpsc::sync_channel::<JpegJob>(threads * 2);
    let rx = Arc::new(Mutex::new(rx));
    let mut workers = Vec::with_capacity(threads);
    for _ in 0..threads {
        let rx = rx.clone();
        let report = report.clone();
        workers.push(std::thread::spawn(move || {
            let mut completed = 0;
            loop {
                let job = rx.lock().unwrap().recv();
                let Ok((path, w, h, img)) = job else { break };
                let started = profiling::start(report.is_some());
                write_out(&path, w, h, &img, quality)?;
                if let Some(report) = &report { report.lock().unwrap().record("encode_write", profiling::elapsed(started)); }
                if hash {
                    // recibo do arquivo real (o chamador não precisa reler os quadros para refazer hashes)
                    let sha = sha256::file_hex(&path)?;
                    eprintln!("{}", serde_json::json!({"ev": "frame_out", "path": path, "sha256": sha}));
                }
                completed += 1;
            }
            Ok(completed)
        }));
    }
    // Não reter um receiver fora dos workers: send deve falhar se todos morrerem.
    (tx, workers)
}

fn join_jpeg_workers(workers: Vec<JpegWorker>) -> anyhow::Result<usize> {
    let mut completed = 0;
    let mut error = None;
    for worker in workers {
        let result = match worker.join() {
            Ok(result) => result,
            Err(payload) => {
                let msg = payload.downcast_ref::<String>().map(String::as_str)
                    .or_else(|| payload.downcast_ref::<&str>().copied()).unwrap_or("sem mensagem");
                Err(anyhow::anyhow!("worker JPEG entrou em panic: {msg}"))
            }
        };
        match result {
            Ok(count) => completed += count,
            Err(e) => { if error.is_none() { error = Some(e); } }
        }
    }
    // Mesmo em erro, aguardar todos os workers antes de encerrar o processo.
    match error {
        Some(e) => Err(e),
        None => Ok(completed),
    }
}

/// `lampiao export scene.json [frames.jsonl] --out x.glb [--frame N]`: aplica os quadros até N (posições, curvas,
/// física, poses) e grava a cena nesse estado.
fn export(a: &[String]) -> anyhow::Result<()> {
    let sp = a.get(2).filter(|x| !x.starts_with("--") || x.as_str() == "-").ok_or_else(|| anyhow::anyhow!("missing scene.json (or - for stdin)"))?;
    let fp = a.get(3).filter(|x| !x.starts_with("--"));
    let out = arg(a, "--out").ok_or_else(|| anyhow::anyhow!("missing --out <file.glb|.obj|.ply|.stl|.3mf|.usda|.usdz|.xml|.urdf|.tscn|->"))?;
    let out_fmt = arg(a, "--out-fmt").unwrap_or_else(|| "glb".into());
    let want = arg(a, "--frame").map(|s| s.parse::<i64>().map_err(|_| anyhow::anyhow!("--frame {s}: invalid integer"))).transpose()?;
    let scene_txt = if sp == "-" {
        let mut s = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut s)?;
        s
    } else {
        std::fs::read_to_string(sp)?
    };
    let sc: scene::Scene = serde_json::from_str(&scene_txt)
        .map_err(|e| anyhow::anyhow!("{sp}: {}", agent_ux::format_scene_error(&e.to_string())))?;
    let unit_s = sc.unit_scale();
    let mut frames = match fp {
        Some(fp) => scene::load_frames(fp)?,
        None => vec![serde_json::from_str::<scene::Frame>(r#"{"f": 1}"#)?],
    };
    anyhow::ensure!(!frames.is_empty(), "frames.jsonl sem quadros");
    curves::apply(&sc, &mut frames)?;
    let fps = sc.fps;
    let n = match want {
        Some(w) => frames.iter().position(|f| f.f == w).ok_or_else(|| anyhow::anyhow!("--frame {w}: quadro não existe em frames.jsonl"))?,
        None => 0,
    };
    let base = if sp == "-" {
        std::path::PathBuf::from(".")
    } else {
        std::path::Path::new(sp).parent().unwrap_or(std::path::Path::new(".")).to_path_buf()
    };
    let t0 = std::time::Instant::now();
    let mut w = world::World::load_opts(sc, &frames[..=n], &base, true)?;
    for f in &frames[..=n] {
        w.frame(f, false);
    }
    let f = &frames[n];
    let (mut es, warns) = w.export(f.t.unwrap_or(f.f as f32 / fps))?;
    if (unit_s - 1.0).abs() > 1e-6 {
        let sm = glam::Mat4::from_scale(glam::Vec3::splat(unit_s));
        for o in &mut es.objs {
            for x in &mut o.xf {
                *x = sm * *x;
            }
        }
    }
    for m in warns {
        eprintln!("{}", serde_json::json!({"ev": "warn", "msg": m}));
    }
    let quantize = a.iter().any(|x| x == "--quantize");
    let validate = a.iter().any(|x| x == "--validate");
    let target_name = if out == "-" { format!("stdout.{out_fmt}") } else { out.clone() };
    let (files, st) = export::write_opts(&target_name, &es, quantize)?;
    if validate && target_name.to_ascii_lowercase().ends_with(".glb") {
        let rep = export::validate_glb(&files[0].1)?;
        eprintln!("{}", serde_json::json!({"ev": "gltf_validate", "report": rep}));
        anyhow::ensure!(rep["ok"] == true, "export --validate failed: {}", rep["errors"]);
    }
    let mut bytes = 0;
    if out == "-" {
        let mut stdout = std::io::stdout().lock();
        stdout.write_all(&files[0].1)?;
        stdout.flush()?;
        bytes = files[0].1.len();
    } else {
        for (p, b) in &files {
            bytes += b.len();
            atomic_write(p, "export", |w| Ok(w.write_all(b)?))?;
        }
    }
    eprintln!(
        "{}",
        serde_json::json!({"ev": "done", "frame": f.f, "files": files.iter().map(|x| &x.0).collect::<Vec<_>>(), "objects": st.objects,
            "triangles": st.triangles, "vertices": st.vertices, "bytes": bytes, "ms": t0.elapsed().as_millis() as u64})
    );
    Ok(())
}

fn render(a: &[String]) -> anyhow::Result<()> {
    let timing_out = arg(a, "--timings");
    anyhow::ensure!(!a.iter().any(|x| x == "--timings") || timing_out.as_ref().is_some_and(|p| !p.starts_with("--")), "--timings requires a JSON output path");
    let timing = timing_out.is_some();
    profiling::enable(timing);
    let cpu_report = timing.then(|| Arc::new(Mutex::new(profiling::Report::default())));
    let mut gpu_report = profiling::Report::default();
    let mut shadow_layers = (0u64, 0u64);
    let load_started = profiling::start(timing);
    let sp_raw = a.get(2).ok_or_else(|| anyhow::anyhow!("missing scene.json (or .blend)"))?;
    let (sp_resolved, blend_fp) = agent_ux::resolve_blend_if_needed(sp_raw)?;
    let sp = sp_resolved.as_str();
    let fp_owned = a.get(3).filter(|x| !x.starts_with("--")).cloned().or(blend_fp)
        .ok_or_else(|| anyhow::anyhow!("missing frames.jsonl"))?;
    let fp = fp_owned.as_str();
    let out = arg(a, "--out").unwrap_or_else(|| "out".into());
    std::fs::create_dir_all(&out)?;
    let only = arg(a, "--only").map(|s| {
        let mut it = s.split('-').map(|x| x.parse::<i64>().unwrap_or(0));
        let lo = it.next().unwrap_or(0);
        (lo, it.next().unwrap_or(lo))
    });
    let every = arg(a, "--every").and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).max(1);
    let skip = a.iter().any(|x| x == "--skip-existing");
    let threads = arg(a, "--threads").and_then(|s| s.parse().ok()).unwrap_or(4usize).max(1);
    let video_out = arg(a, "--video");
    let profile = arg(a, "--profile");
    let hash = a.iter().any(|x| x == "--hash");
    // --out-force: o "out" de cada quadro vira só o nome do arquivo dentro de --out (render de teste não
    // sobrescreve os quadros de produção apontados por caminhos absolutos no frames.jsonl)
    let out_force = a.iter().any(|x| x == "--out-force");

    let mut sc: scene::Scene = serde_json::from_str(&std::fs::read_to_string(sp)?)
        .map_err(|e| anyhow::anyhow!("{sp}: {}", agent_ux::format_scene_error(&e.to_string())))?;
    if let Some(ref prof) = profile {
        agent_ux::apply_profile(&mut sc, prof)?;
    }
    let fps_sc = sc.fps;
    let audio_tracks = sc.audio.clone();
    let mut frames = scene::load_frames(fp)?;
    curves::apply(&sc, &mut frames)?;
    let base = std::path::Path::new(sp).parent().unwrap_or(std::path::Path::new(".")).to_path_buf();
    let quality = sc.quality;
    let ext = match sc.format.as_str() {
        "exr" | "exr32" => "exr",
        "png" | "png16" => "png",
        _ => "jpg",
    };
    let full_float = sc.format == "exr32";
    // `out` de um quadro com extensão que não bate com o formato: erro já no carregamento, não no meio do render
    for f in &frames {
        if let Some(o) = &f.out {
            let e = std::path::Path::new(o).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            let ok = match ext { "jpg" => e != "exr", x => e == x };
            anyhow::ensure!(ok, "quadro {}: out \"{o}\" não combina com \"format\": \"{}\" (use .{ext})", f.f, sc.format);
        }
    }
    let aov_ids = sc.post.aov.iter().any(|a| a == "object" || a == "material");
    let obj_names: Vec<String> = sc.objects.iter().map(|o| o.name.clone()).collect();
    let engine = sc.post.engine.clone();
    let mut w = world::World::load(sc, &frames, &base)?;
    if let Some(report) = &cpu_report { report.lock().unwrap().record("load", profiling::elapsed(load_started)); }
    if aov_ids {
        // tabela dos ids dos passes object/material (valor no PNG = índice + 1; 0 = fundo)
        let ids = serde_json::json!({"objects": obj_names, "materials": w.mat_names});
        std::fs::write(format!("{out}/aov_ids.json"), serde_json::to_string_pretty(&ids)?)?;
    }

    // codificação JPEG em paralelo (a GPU segue renderizando), com fila limitada
    let (tx, workers) = jpeg_workers_profile(threads, quality, hash, cpu_report.clone());
    let mut vw: Option<video::VideoWriter> = None;
    let t0 = std::time::Instant::now();
    let strict = a.iter().any(|x| x == "--strict");
    let rendering = (|| -> anyhow::Result<()> {
        let mut queued = 0usize;
        let mut avisou_vazio = false;
        for (k, f) in frames.iter().enumerate() {
            let path = match (&f.out, out_force) {
                (Some(o), true) => {
                    let nome = std::path::Path::new(o).file_name().map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| format!("f{:04}.{ext}", f.f));
                    format!("{out}/{nome}")
                }
                (Some(o), false) => o.clone(),
                (None, _) => format!("{out}/f{:04}.{ext}", f.f),
            };
            let want = !f.skip && only.map_or(true, |(lo, hi)| f.f >= lo && f.f <= hi) && k % every == 0 && !(skip && std::path::Path::new(&path).exists());
            let frame_started = profiling::start(timing);
            let image = w.frame(f, want);
            if let Some(report) = &cpu_report { report.lock().unwrap().record(if want { "frame_evaluate_render_readback" } else { "frame_evaluate_only" }, profiling::elapsed(frame_started)); }
            if let Some(timer) = &w.gpu.timer {
                for (label, ms) in timer.take_frame() { gpu_report.record(&label, Some(ms)); }
            }
            if timing { shadow_layers = (shadow_layers.0 + w.gpu.last_shadow_reused as u64, shadow_layers.1 + w.gpu.last_shadow_rendered as u64); }
            if let Some((fw, fh, img)) = image {
                if w.visible_count() == 0 && !avisou_vazio {
                    avisou_vazio = true;
                    eprintln!("{}", serde_json::json!({"ev": "aviso", "f": f.f, "msg": "quadro sem nenhum objeto visível: os quadros do frames.jsonl são cumulativos (cada linha só traz o que mudou); para isolar um quadro use o arquivo inteiro com --only N-N"}));
                }
                if strict {
                    let mut rep = match &img {
                        gpu::Pix::U8(raw) => oracle::eval_u8(fw, fh, raw, 4),
                        gpu::Pix::U16(raw) => {
                            let u8s: Vec<u8> = raw.iter().map(|&v| (v >> 8) as u8).collect();
                            oracle::eval_u8(fw, fh, &u8s, 4)
                        }
                        gpu::Pix::F32(raw) => oracle::eval_f32(fw, fh, raw),
                    };
                    let depth_aov = w.aov_out.iter().find(|a| a.name == "depth").and_then(|a| a.l16.as_deref());
                    let obj_aov = w.aov_out.iter().find(|a| a.name == "object").and_then(|a| a.l16.as_deref());
                    if depth_aov.is_some() || obj_aov.is_some() {
                        oracle::eval_spatial(&mut rep, depth_aov, obj_aov, &obj_names, None);
                    }
                    eprintln!("{}", serde_json::json!({"ev": "oracle", "f": f.f, "report": rep.to_json()}));
                    anyhow::ensure!(rep.ok(), "render --strict falhou no quadro {}: {:?}", f.f, rep.violations);
                }
                if let Some(vp) = &video_out {
                    if let gpu::Pix::U8(raw) = &img {
                        let writer = match &mut vw {
                            Some(w) => w,
                            None => {
                                vw = Some(video::VideoWriter::create(vp, fw, fh, fps_sc, quality)?);
                                vw.as_mut().unwrap()
                            }
                        };
                        writer.push_rgba(raw)?;
                    }
                }
                let mut aov = std::mem::take(&mut w.aov_out);
                if !matches!(img, gpu::Pix::F32(_)) {
                    // fora do EXR, cada passe vira um PNG ao lado do quadro
                    for a in aov.drain(..) {
                        write_aov(&aov_path(&path, a.name), &a)?;
                    }
                }
                let queue_started = profiling::start(timing);
                tx.send((path, fw, fh, OutImg { pix: img, aov, full_float })).map_err(|_| anyhow::anyhow!("workers JPEG encerraram antes de concluir o envio"))?;
                if let Some(report) = &cpu_report { report.lock().unwrap().record("output_queue_wait", profiling::elapsed(queue_started)); }
                queued += 1;
                if queued % 25 == 0 {
                    let el = t0.elapsed().as_secs_f64();
                    eprintln!("{{\"ev\":\"frame\",\"f\":{},\"queued\":{queued},\"ms_per_frame\":{:.1}}}", f.f, el * 1000.0 / queued as f64);
                }
            }
        }
        Ok(())
    })();
    if let Some(writer) = vw {
        writer.finish()?;
    }
    if !audio_tracks.is_empty() {
        let dur = frames.last().map(|f| f.t.unwrap_or(f.f as f32 / fps_sc)).unwrap_or(1.0) + 1.0 / fps_sc;
        video::mix_audio(&audio_tracks, dur, &base, &std::path::Path::new(&out).join("audio.wav"))?;
    }
    drop(tx);
    let done = join_jpeg_workers(workers)?;
    rendering?;
    if let (Some(path), Some(report)) = (&timing_out, &cpu_report) {
        let data = serde_json::json!({
            "version": 1, "device": w.gpu.info, "engine": engine, "frames": done,
            "wall_ms": t0.elapsed().as_secs_f64() * 1000.0,
            "cpu": report.lock().unwrap().json(),
            "gpu": {"available": w.gpu.timer.is_some(), "reason": if w.gpu.timer.is_some() { None } else { Some("adapter does not support TIMESTAMP_QUERY") },
                "semantics": "pass spans, summed per label per output frame; overlapping spans must not be summed across labels", "passes": gpu_report.json(),
                "dropped_passes": w.gpu.timer.as_ref().map(|t| t.dropped.get()).unwrap_or(0),
                "dropped_by_label": w.gpu.timer.as_ref().map(|t| t.dropped_labels()).unwrap_or_else(|| serde_json::json!({}))},
            "shadow_layers": {"reused": shadow_layers.0, "rendered": shadow_layers.1},
            "notes": "Includes cold frames; CPU frame includes evaluation, GPU waits and readback. Encoding overlaps rendering. Profiling synchronizes timestamp readback and can affect throughput. A stage is dropped (never averaged as zero) when the query pool is full or the driver reports a non-monotonic pair."
        });
        atomic_write(path, "timings", |out| Ok(serde_json::to_writer_pretty(out, &data)?))?;
        eprintln!("{}", serde_json::json!({"ev":"timings", "path":path}));
    }
    let el = t0.elapsed().as_secs_f64();
    eprintln!("{{\"ev\":\"done\",\"frames\":{done},\"s\":{el:.2},\"ms_per_frame\":{:.1}}}", if done > 0 { el * 1000.0 / done as f64 } else { 0.0 });
    Ok(())
}

/// Um quadro do DuMalEngine (`RemoteSceneSnapshot` em JSON, arquivo ou `-` = stdin) → imagem (JPEG ou PNG).
/// O céu vira um HDRI temporário; tudo o que o backend do Blender fazia numa chamada de processo de segundos
/// sai aqui em milissegundos, sem Python.
fn render_snapshot(a: &[String]) -> anyhow::Result<()> {
    let src = a.get(2).ok_or_else(|| anyhow::anyhow!("falta o snapshot.json (ou - para stdin)"))?;
    let out = arg(a, "--out").ok_or_else(|| anyhow::anyhow!("falta --out"))?;
    let num = |k: &str, d: u32| arg(a, k).and_then(|s| s.parse::<u32>().ok()).unwrap_or(d);
    let def = snapshot::Opts::default();
    let opts = snapshot::Opts {
        width: num("--width", def.width).clamp(64, 3840),
        height: num("--height", def.height).clamp(64, 2160),
        samples: num("--samples", def.samples).clamp(1, 256),
        quality: num("--quality", def.quality as u32).clamp(20, 100) as u8,
    };
    let txt = if src == "-" {
        let mut s = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut s)?;
        s
    } else {
        std::fs::read_to_string(src).with_context(|| format!("ler {src}"))?
    };
    let snap: snapshot::Snapshot = serde_json::from_str(&txt).context("snapshot inválido")?;

    let hdr = std::env::temp_dir().join(format!("lampiao-ceu-{}.hdr", std::process::id()));
    let hdr_s = hdr.to_string_lossy().to_string();
    snapshot::escrever_ceu(&hdr_s, &snap).context("gravar o céu")?;
    let result = (|| -> anyhow::Result<()> {
        let (sc, frame) = snapshot::convert(&snap, &opts, &hdr_s)?;
        let t0 = std::time::Instant::now();
        let mut w = world::World::load(sc, std::slice::from_ref(&frame), std::path::Path::new("."))?;
        let (fw, fh, pix) = w.frame(&frame, true).ok_or_else(|| anyhow::anyhow!("o quadro não foi renderizado"))?;
        let gpu::Pix::U8(rgba) = pix else { anyhow::bail!("snapshot grava só JPEG/PNG de 8 bits") };
        if out.to_ascii_lowercase().ends_with(".png") {
            if let Some(d) = std::path::Path::new(&out).parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(d).context("criar pasta de saída")?;
            }
            image::save_buffer(&out, &rgba, fw, fh, image::ExtendedColorType::Rgba8).with_context(|| format!("PNG {out}"))?;
        } else {
            write_jpeg(&out, fw, fh, &rgba, opts.quality)?;
        }
        eprintln!("{{\"ev\":\"done\",\"frames\":1,\"out\":{out:?},\"width\":{fw},\"height\":{fh},\"ms\":{}}}", t0.elapsed().as_millis());
        Ok(())
    })();
    let _ = std::fs::remove_file(&hdr);
    result
}

#[cfg(test)]
mod jpeg_tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "lampiao-jpeg-test-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn file(&self, name: &str) -> String {
            self.0.join(name).to_str().unwrap().to_owned()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn assert_no_temps(dir: &Path) {
        for entry in std::fs::read_dir(dir).unwrap() {
            assert_ne!(entry.unwrap().path().extension().and_then(|s| s.to_str()), Some("tmp"));
        }
    }

    #[test]
    fn exr_tem_rgba_e_passes_como_canais() {
        use exr::prelude::*;
        let dir = TempDir::new();
        let (w, h) = (3u32, 2u32);
        let rgba: Vec<f32> = (0..24).map(|i| i as f32 * 0.37).collect();
        let depth = pt::AovImg { name: "depth", w, h, l16: None, rgb8: None, f: vec![1.25, 1e10, 3.0, 4.5, 123.456, 0.01], ch: &["Depth.Z"] };
        let nrm = pt::AovImg { name: "normal", w, h, l16: None, rgb8: None, f: (0..18).map(|i| i as f32 / 9.0 - 1.0).collect(), ch: &["Normal.X", "Normal.Y", "Normal.Z"] };
        for full in [false, true] {
            let path = dir.file(&format!("a{full}.exr"));
            write_exr(&path, w, h, &rgba, &[depth.clone(), nrm.clone()], full).unwrap();
            let img = read_all_flat_layers_from_file(&path).unwrap();
            let l = &img.layer_data[0];
            assert_eq!((l.size.0, l.size.1), (3, 2));
            let names: Vec<String> = l.channel_data.list.iter().map(|c| c.name.to_string()).collect();
            assert_eq!(names, ["A", "B", "Depth.Z", "G", "Normal.X", "Normal.Y", "Normal.Z", "R"]);
            let get = |n: &str| -> (Vec<f32>, bool) {
                let c = l.channel_data.list.iter().find(|c| c.name.to_string() == n).unwrap();
                (c.sample_data.values_as_f32().collect(), matches!(c.sample_data, FlatSamples::F32(_)))
            };
            let (r, r32) = get("R");
            assert_eq!(r32, full);
            for k in 0..6 {
                let want = rgba[k * 4];
                assert!((r[k] - want).abs() <= want.abs() * 1e-3, "{} {want}", r[k]);
            }
            let (z, z32) = get("Depth.Z");
            assert!(z32, "profundidade sempre float 32");
            assert_eq!(z, depth.f);
            assert_eq!(get("Normal.Y").0[1], nrm.f[4]);
        }
    }

    #[test]
    fn png16_guarda_16_bits() {
        let dir = TempDir::new();
        let path = dir.file("x.png");
        let v: Vec<u16> = vec![0, 1, 65535, 32768, 12345, 54321, 7, 65534];
        write_png16(&path, 2, 1, &v).unwrap();
        let im = image::open(&path).unwrap().to_rgba16();
        assert_eq!(im.as_raw(), &v);
        assert!(write_out(&dir.file("y.jpg"), 2, 1, &OutImg { pix: gpu::Pix::U16(v), aov: vec![], full_float: false }, 93).is_err());
    }

    #[test]
    fn writes_valid_jpeg_and_replaces_existing() {
        let dir = TempDir::new();
        let path = dir.file("nested/frame.jpg");
        write_jpeg(&path, 1, 1, &[0, 0, 0, 255], 93).unwrap();
        write_jpeg(&path, 2, 2, &[255; 16], 93).unwrap();
        let image = image::open(&path).unwrap().to_rgb8();
        assert_eq!(image.dimensions(), (2, 2));
        assert!(image.get_pixel(0, 0).0.iter().all(|v| *v > 240));
        assert_no_temps(Path::new(&path).parent().unwrap());
    }

    #[test]
    fn drains_workers_and_counts_completed_files() {
        let dir = TempDir::new();
        let (tx, workers) = jpeg_workers(3, 93, false);
        for n in 0..17 {
            tx.send((dir.file(&format!("{n}.jpg")), 2, 2, vec![128; 16].into())).unwrap();
        }
        drop(tx);
        assert_eq!(join_jpeg_workers(workers).unwrap(), 17);
        for n in 0..17 {
            assert_eq!(image::open(dir.file(&format!("{n}.jpg"))).unwrap().width(), 2);
        }
        assert_no_temps(&dir.0);
    }

    #[test]
    fn writes_valid_png_with_alpha_and_replaces_existing() {
        let dir = TempDir::new();
        let path = dir.file("nested/frame.png");
        write_image(&path, 2, 2, &[255; 16], 93).unwrap();
        let image = image::open(&path).unwrap().to_rgba8();
        assert_eq!(image.dimensions(), (2, 2));
        assert_eq!(image.get_pixel(0, 0).0, [255; 4]);
        write_image(&path, 1, 1, &[0, 0, 0, 0], 93).unwrap();
        let image = image::open(&path).unwrap().to_rgba8();
        assert_eq!(image.get_pixel(0, 0).0, [0, 0, 0, 0]);
        assert_no_temps(Path::new(&path).parent().unwrap());
    }

    #[test]
    fn empty_queue_completes_zero_frames() {
        let (tx, workers) = jpeg_workers(2, 93, false);
        drop(tx);
        assert_eq!(join_jpeg_workers(workers).unwrap(), 0);
    }

    #[test]
    fn rename_failure_reaches_join_and_keeps_destination() {
        let dir = TempDir::new();
        let path = dir.file("directory.jpg");
        std::fs::create_dir(&path).unwrap();
        let sentinel = Path::new(&path).join("keep");
        std::fs::write(&sentinel, b"existing").unwrap();
        let (tx, workers) = jpeg_workers(1, 93, false);
        tx.send((path.clone(), 1, 1, vec![255; 4].into())).unwrap();
        drop(tx);
        let error = format!("{:#}", join_jpeg_workers(workers).unwrap_err());
        assert!(error.contains(&path), "{error}");
        assert!(error.contains("renomear JPEG"), "{error}");
        assert_eq!(std::fs::read(sentinel).unwrap(), b"existing");
        assert_no_temps(&dir.0);
    }

    #[test]
    fn encoding_failure_reaches_join_and_preserves_existing_jpeg() {
        let dir = TempDir::new();
        let path = dir.file("frame.jpg");
        write_jpeg(&path, 1, 1, &[128; 4], 93).unwrap();
        let original = std::fs::read(&path).unwrap();
        let (tx, workers) = jpeg_workers(1, 93, false);
        // JPEG só aceita dimensões até u16::MAX; RGBA é válido, o encoder falha.
        let width = u16::MAX as u32 + 1;
        tx.send((path.clone(), width, 1, vec![0; width as usize * 4].into())).unwrap();
        drop(tx);
        let error = format!("{:#}", join_jpeg_workers(workers).unwrap_err());
        assert!(error.contains("codificar JPEG"), "{error}");
        assert!(error.contains(&path), "{error}");
        assert_eq!(std::fs::read(&path).unwrap(), original);
        assert_no_temps(&dir.0);
    }

    #[test]
    fn failed_workers_disconnect_sender() {
        let dir = TempDir::new();
        let path = dir.file("directory.jpg");
        std::fs::create_dir(&path).unwrap();
        let (tx, workers) = jpeg_workers(2, 93, false);
        for _ in 0..2 {
            tx.send((path.clone(), 1, 1, vec![255; 4].into())).unwrap();
        }
        // Ambos falham, mesmo com tx vivo; nenhum receiver órfão pode reter a fila.
        assert!(join_jpeg_workers(workers).is_err());
        assert!(matches!(tx.try_send((path, 1, 1, vec![255; 4].into())), Err(mpsc::TrySendError::Disconnected(_))));
        assert_no_temps(&dir.0);
    }

    #[test]
    fn worker_panic_reaches_join() {
        let worker = std::thread::spawn(|| -> anyhow::Result<usize> {
            panic!("falha de teste no worker");
        });
        let error = join_jpeg_workers(vec![worker]).unwrap_err().to_string();
        assert!(error.contains("worker JPEG entrou em panic"), "{error}");
        assert!(error.contains("falha de teste no worker"), "{error}");
    }

    #[test]
    fn parallel_writes_to_same_path_use_separate_temps() {
        let dir = TempDir::new();
        let path = dir.file("shared.jpg");
        let (tx, workers) = jpeg_workers(4, 93, false);
        for _ in 0..12 {
            tx.send((path.clone(), 32, 32, vec![128; 32 * 32 * 4].into())).unwrap();
        }
        drop(tx);
        assert_eq!(join_jpeg_workers(workers).unwrap(), 12);
        assert_eq!(image::open(path).unwrap().to_rgb8().dimensions(), (32, 32));
        assert_no_temps(&dir.0);
    }
}
