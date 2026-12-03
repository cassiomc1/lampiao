//! lampião — renderizador 3D headless para agentes (sem interface gráfica).
//! Entrada: scene.json + frames.jsonl. Saída: JPEGs + eventos JSON (uma linha por evento) no stderr.
mod anim;
mod physics;
mod geom;
mod gpu;
mod scene;
mod tex;
mod world;

use std::io::Write;
use std::sync::{mpsc, Arc, Mutex};

const USO: &str = "lampiao — render 3D headless (wgpu: Metal/Vulkan) para agentes

uso:
  lampiao render <scene.json> <frames.jsonl> --out <pasta> [--only A-B] [--every N] [--skip-existing] [--threads N]
  lampiao spec        imprime o formato de entrada (para o agente ler)
  lampiao probe       mostra a GPU encontrada (JSON)

eventos no stderr (JSON por linha): load, frame (a cada 25), done, error";

fn arg(a: &[String], k: &str) -> Option<String> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = match a.get(1).map(|s| s.as_str()) {
        Some("render") => render(&a),
        Some("spec") => {
            println!("{}", include_str!("../docs/FORMATO.md"));
            Ok(())
        }
        Some("probe") => gpu::Gpu::new(256).map(|g| println!("{{\"gpu\":{:?}}}", g.info)),
        _ => {
            eprintln!("{USO}");
            std::process::exit(2)
        }
    };
    if let Err(e) = r {
        eprintln!("{{\"ev\":\"error\",\"msg\":{:?}}}", format!("{e:#}"));
        std::process::exit(1);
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
    let frames = scene::load_frames(fp)?;
    let base = std::path::Path::new(sp).parent().unwrap_or(std::path::Path::new(".")).to_path_buf();
    let quality = sc.quality;
    let mut w = world::World::load(sc, &frames, &base)?;

    // codificação JPEG em paralelo (a GPU segue renderizando)
    let (tx, rx) = mpsc::sync_channel::<(String, u32, u32, Vec<u8>)>(threads * 2);
    let rx = Arc::new(Mutex::new(rx));
    let mut hs = Vec::new();
    for _ in 0..threads {
        let rx = rx.clone();
        hs.push(std::thread::spawn(move || loop {
            let job = rx.lock().unwrap().recv();
            let Ok((path, w, h, rgba)) = job else { break };
            let rgb: Vec<u8> = rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
            if let Some(d) = std::path::Path::new(&path).parent() {
                let _ = std::fs::create_dir_all(d);
            }
            let tmp = format!("{path}.tmp");
            let ok = std::fs::File::create(&tmp).map_err(anyhow::Error::from).and_then(|f| {
                let mut bw = std::io::BufWriter::new(f);
                image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bw, quality)
                    .encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
                    .map_err(anyhow::Error::from)?;
                bw.flush()?;
                Ok(())
            });
            match ok {
                Ok(()) => {
                    let _ = std::fs::rename(&tmp, &path);
                }
                Err(e) => eprintln!("{{\"ev\":\"error\",\"file\":{path:?},\"msg\":{:?}}}", e.to_string()),
            }
        }));
    }
    let t0 = std::time::Instant::now();
    let mut done = 0usize;
    for (k, f) in frames.iter().enumerate() {
        let path = f.out.clone().unwrap_or_else(|| format!("{out}/f{:04}.jpg", f.f));
        let want = !f.skip && only.map_or(true, |(lo, hi)| f.f >= lo && f.f <= hi) && k % every == 0 && !(skip && std::path::Path::new(&path).exists());
        if let Some((fw, fh, img)) = w.frame(f, want) {
            tx.send((path, fw, fh, img))?;
            done += 1;
            if done % 25 == 0 {
                let el = t0.elapsed().as_secs_f64();
                eprintln!("{{\"ev\":\"frame\",\"f\":{},\"done\":{done},\"ms_per_frame\":{:.1}}}", f.f, el * 1000.0 / done as f64);
            }
        }
    }
    drop(tx);
    for h in hs {
        let _ = h.join();
    }
    let el = t0.elapsed().as_secs_f64();
    eprintln!("{{\"ev\":\"done\",\"frames\":{done},\"s\":{el:.2},\"ms_per_frame\":{:.1}}}", if done > 0 { el * 1000.0 / done as f64 } else { 0.0 });
    Ok(())
}
