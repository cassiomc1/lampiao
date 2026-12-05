//! lampião — renderizador 3D headless para agentes (sem interface gráfica).
//! Entrada: scene.json + frames.jsonl. Saída: JPEGs + eventos JSON (uma linha por evento) no stderr.
mod anim;
mod curves;
mod physics;
mod nodes;
mod parity;
mod pt;
mod geom;
mod mesh;
mod mcp;
mod gpu;
mod scene;
mod snapshot;
mod tex;
mod world;

use anyhow::Context;
use std::io::Write;
use std::sync::{mpsc, Arc, Mutex};

type JpegJob = (String, u32, u32, Vec<u8>);
type JpegWorker = std::thread::JoinHandle<anyhow::Result<usize>>;

const USO: &str = "lampiao — render 3D headless (wgpu: Metal/Vulkan) para agentes

uso:
  lampiao render <scene.json> <frames.jsonl> --out <pasta> [--only A-B] [--every N] [--skip-existing] [--threads N]
  lampiao snapshot <snapshot.json|-> --out <img.jpg|img.png> [--width N] [--height N] [--samples N] [--quality N]
                      renderiza um RemoteSceneSnapshot do DuMalEngine (substitui o backend blender_cycles)
  lampiao spec        imprime o formato de entrada (para o agente ler)
  lampiao probe       mostra a GPU encontrada (JSON)
  lampiao mcp         servidor MCP por stdio (ferramentas spec, probe, render, snapshot)

render regrava os quadros selecionados por padrão. --skip-existing é retomada explícita:
use somente após validar que cena, quadros e parâmetros do render não mudaram.
Saída .jpg = JPEG; .png = PNG com alfa (post.transparent, como o Film > Transparent do Cycles).

eventos no stderr (JSON por linha): load, frame (a cada 25), done, error";

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = match a.get(1).map(|s| s.as_str()) {
        Some("render") => render(&a),
        Some("snapshot") => render_snapshot(&a),
        Some("spec") => {
            println!("{}", include_str!("../docs/FORMATO.md"));
            Ok(())
        }
        Some("probe") => gpu::Gpu::new(256, &nodes::empty()).map(|g| println!("{{\"gpu\":{:?}}}", g.info)),
        Some("mcp") => mcp::run(),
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

fn write_image(path: &str, w: u32, h: u32, rgba: &[u8], quality: u8) -> anyhow::Result<()> {
    if path.to_ascii_lowercase().ends_with(".png") {
        write_png(path, w, h, rgba)
    } else {
        write_jpeg(path, w, h, rgba, quality)
    }
}

fn jpeg_workers(threads: usize, quality: u8) -> (mpsc::SyncSender<JpegJob>, Vec<JpegWorker>) {
    let (tx, rx) = mpsc::sync_channel::<JpegJob>(threads * 2);
    let rx = Arc::new(Mutex::new(rx));
    let mut workers = Vec::with_capacity(threads);
    for _ in 0..threads {
        let rx = rx.clone();
        workers.push(std::thread::spawn(move || {
            let mut completed = 0;
            loop {
                let job = rx.lock().unwrap().recv();
                let Ok((path, w, h, rgba)) = job else { break };
                write_image(&path, w, h, &rgba, quality)?;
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

fn render(a: &[String]) -> anyhow::Result<()> {
    let (sp, fp) = (a.get(2).ok_or_else(|| anyhow::anyhow!("falta scene.json"))?, a.get(3).ok_or_else(|| anyhow::anyhow!("falta frames.jsonl"))?);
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

    let sc: scene::Scene = serde_json::from_str(&std::fs::read_to_string(sp)?).map_err(|e| anyhow::anyhow!("{sp}: {e}"))?;
    let mut frames = scene::load_frames(fp)?;
    curves::apply(&sc, &mut frames)?;
    let base = std::path::Path::new(sp).parent().unwrap_or(std::path::Path::new(".")).to_path_buf();
    let quality = sc.quality;
    let aov_ids = sc.post.aov.iter().any(|a| a == "object" || a == "material");
    let obj_names: Vec<String> = sc.objects.iter().map(|o| o.name.clone()).collect();
    let mut w = world::World::load(sc, &frames, &base)?;
    if aov_ids {
        // tabela dos ids dos passes object/material (valor no PNG = índice + 1; 0 = fundo)
        let ids = serde_json::json!({"objects": obj_names, "materials": w.mat_names});
        std::fs::write(format!("{out}/aov_ids.json"), serde_json::to_string_pretty(&ids)?)?;
    }

    // codificação JPEG em paralelo (a GPU segue renderizando), com fila limitada
    let (tx, workers) = jpeg_workers(threads, quality);
    let t0 = std::time::Instant::now();
    let rendering = (|| -> anyhow::Result<()> {
        let mut queued = 0usize;
        for (k, f) in frames.iter().enumerate() {
            let path = f.out.clone().unwrap_or_else(|| format!("{out}/f{:04}.jpg", f.f));
            let want = !f.skip && only.map_or(true, |(lo, hi)| f.f >= lo && f.f <= hi) && k % every == 0 && !(skip && std::path::Path::new(&path).exists());
            if let Some((fw, fh, img)) = w.frame(f, want) {
                for a in std::mem::take(&mut w.aov_out) {
                    write_aov(&aov_path(&path, a.name), &a)?;
                }
                tx.send((path, fw, fh, img)).map_err(|_| anyhow::anyhow!("workers JPEG encerraram antes de concluir o envio"))?;
                queued += 1;
                if queued % 25 == 0 {
                    let el = t0.elapsed().as_secs_f64();
                    eprintln!("{{\"ev\":\"frame\",\"f\":{},\"queued\":{queued},\"ms_per_frame\":{:.1}}}", f.f, el * 1000.0 / queued as f64);
                }
            }
        }
        Ok(())
    })();
    drop(tx);
    let done = join_jpeg_workers(workers)?;
    rendering?;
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
        let (fw, fh, rgba) = w.frame(&frame, true).ok_or_else(|| anyhow::anyhow!("o quadro não foi renderizado"))?;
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
        let (tx, workers) = jpeg_workers(3, 93);
        for n in 0..17 {
            tx.send((dir.file(&format!("{n}.jpg")), 2, 2, vec![128; 16])).unwrap();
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
        let (tx, workers) = jpeg_workers(2, 93);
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
        let (tx, workers) = jpeg_workers(1, 93);
        tx.send((path.clone(), 1, 1, vec![255; 4])).unwrap();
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
        let (tx, workers) = jpeg_workers(1, 93);
        // JPEG só aceita dimensões até u16::MAX; RGBA é válido, o encoder falha.
        let width = u16::MAX as u32 + 1;
        tx.send((path.clone(), width, 1, vec![0; width as usize * 4])).unwrap();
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
        let (tx, workers) = jpeg_workers(2, 93);
        for _ in 0..2 {
            tx.send((path.clone(), 1, 1, vec![255; 4])).unwrap();
        }
        // Ambos falham, mesmo com tx vivo; nenhum receiver órfão pode reter a fila.
        assert!(join_jpeg_workers(workers).is_err());
        assert!(matches!(tx.try_send((path, 1, 1, vec![255; 4])), Err(mpsc::TrySendError::Disconnected(_))));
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
        let (tx, workers) = jpeg_workers(4, 93);
        for _ in 0..12 {
            tx.send((path.clone(), 32, 32, vec![128; 32 * 32 * 4])).unwrap();
        }
        drop(tx);
        assert_eq!(join_jpeg_workers(workers).unwrap(), 12);
        assert_eq!(image::open(path).unwrap().to_rgb8().dimensions(), (32, 32));
        assert_no_temps(&dir.0);
    }
}
