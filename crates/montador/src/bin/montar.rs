//! Binário de desenvolvimento: `montar plano.json saida.mp4 [--threads N]`.
//! Em produção, o mesmo fluxo é `lampiao montar`.

fn main() {
    let a: Vec<String> = std::env::args().collect();
    std::process::exit(match lampiao_montador_cli(&a[1..]) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{}", serde_json::json!({"ev": "error", "msg": format!("{e:#}")}));
            1
        }
    });
}

#[cfg(target_os = "macos")]
fn lampiao_montador_cli(a: &[String]) -> anyhow::Result<()> {
    let mut threads = 2usize;
    let mut pos = Vec::new();
    let mut i = 0;
    while i < a.len() {
        if a[i] == "--threads" && i + 1 < a.len() {
            threads = a[i + 1].parse()?;
            i += 2;
        } else {
            pos.push(a[i].clone());
            i += 1;
        }
    }
    anyhow::ensure!(pos.len() == 2, "uso: montar plano.json saida.mp4 [--threads N]");
    let plano: lampiao_montador::Plano = serde_json::from_str(&std::fs::read_to_string(&pos[0])?)?;
    let rel = lampiao_montador::montar(&plano, &pos[1], threads)?;
    eprintln!("{}", serde_json::json!({"ev": "done", "out": pos[1], "relatorio": rel}));
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn lampiao_montador_cli(_: &[String]) -> anyhow::Result<()> {
    anyhow::bail!("montar só existe no macOS (VideoToolbox/AudioToolbox)")
}
