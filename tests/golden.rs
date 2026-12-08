//! Reference image (golden) suite: each folder in `tests/golden/<scene>/` has `scene.json`, `frames.jsonl` and
//! `ref/` with the expected images. The test runs the executable on each scene and compares everything it writes.
//!
//! Needs a GPU, hence `#[ignore]`:
//!   cargo test --release --test golden -- --ignored
//! Variables:
//!   LAMPIAO_GOLDEN_UPDATE=1   rewrites the references (only after checking the images)
//!   LAMPIAO_GOLDEN_PSNR=40    accepts a difference down to this PSNR (dB) — for another GPU/driver; without it, bytes must match
//!   LAMPIAO_GOLDEN_ONLY=name  runs only the scenes whose name contains the text
//! The references were recorded on an Apple M2 (Metal). Run outputs: target/golden/<scene>/.

use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn files(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .map(|r| r.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect())
        .unwrap_or_default();
    v.retain(|n| n.ends_with(".jpg") || n.ends_with(".png") || n.ends_with(".exr") || n.ends_with(".json"));
    v.sort();
    v
}

/// PSNR (dB) between two decoded images, in RGBA8; None if the sizes differ.
fn psnr(a: &Path, b: &Path) -> Option<f64> {
    let a = image::open(a).ok()?.to_rgba8();
    let b = image::open(b).ok()?.to_rgba8();
    if a.dimensions() != b.dimensions() {
        return None;
    }
    let mse: f64 = a.as_raw().iter().zip(b.as_raw()).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.as_raw().len() as f64;
    Some(if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0f64 * 255.0 / mse).log10() })
}

/// Runs a scene and returns the list of problems (empty = passed).
fn check(name: &str, update: bool, min_psnr: Option<f64>) -> Vec<String> {
    let src = root().join("tests/golden").join(name);
    let out = root().join("target/golden").join(name);
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).unwrap();
    // cwd = output folder: a relative `out` in a frame lands inside it
    let r = Command::new(env!("CARGO_BIN_EXE_lampiao"))
        .current_dir(&out)
        .args(["render", src.join("scene.json").to_str().unwrap(), src.join("frames.jsonl").to_str().unwrap(), "--out", "."])
        .output()
        .expect("run lampiao");
    let err = String::from_utf8_lossy(&r.stderr);
    if !r.status.success() {
        return vec![format!("{name}: render failed ({}):\n{err}", r.status)];
    }
    let refd = src.join("ref");
    if update {
        let _ = std::fs::remove_dir_all(&refd);
        std::fs::create_dir_all(&refd).unwrap();
        for f in files(&out) {
            std::fs::copy(out.join(&f), refd.join(&f)).unwrap();
        }
        eprintln!("{name}: references rewritten ({} files)", files(&refd).len());
        return vec![];
    }
    let mut probs = Vec::new();
    let (got, want) = (files(&out), files(&refd));
    if got != want {
        probs.push(format!("{name}: different files: produced {got:?}, expected {want:?}"));
    }
    for f in want.iter().filter(|f| got.contains(f)) {
        let (a, b) = (out.join(f), refd.join(f));
        if std::fs::read(&a).unwrap() == std::fs::read(&b).unwrap() {
            continue;
        }
        if f.ends_with(".json") || f.ends_with(".exr") {
            probs.push(format!("{name}/{f}: different content"));
            continue;
        }
        let p = psnr(&a, &b);
        match (p, min_psnr) {
            (Some(p), Some(m)) if p >= m => eprintln!("{name}/{f}: {p:.1} dB (accepted, minimum {m})"),
            _ => probs.push(format!(
                "{name}/{f}: differs from the reference ({}); written to {}",
                p.map(|p| format!("{p:.1} dB")).unwrap_or_else(|| "different size".into()),
                a.display()
            )),
        }
    }
    probs
}

#[test]
#[ignore = "needs a GPU: cargo test --release --test golden -- --ignored"]
fn golden() {
    let update = std::env::var("LAMPIAO_GOLDEN_UPDATE").is_ok_and(|v| v == "1");
    let min_psnr = std::env::var("LAMPIAO_GOLDEN_PSNR").ok().and_then(|v| v.parse::<f64>().ok());
    let only = std::env::var("LAMPIAO_GOLDEN_ONLY").unwrap_or_default();
    let mut names: Vec<String> = std::fs::read_dir(root().join("tests/golden"))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().join("scene.json").exists())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(&only))
        .collect();
    names.sort();
    assert!(!names.is_empty(), "no scene in tests/golden");
    let mut probs = Vec::new();
    for n in &names {
        let t = std::time::Instant::now();
        let p = check(n, update, min_psnr);
        eprintln!("{n}: {} ({:.1} s)", if p.is_empty() { "ok" } else { "FAILED" }, t.elapsed().as_secs_f32());
        probs.extend(p);
    }
    assert!(probs.is_empty(), "{} problema(s):\n{}", probs.len(), probs.join("\n"));
}
