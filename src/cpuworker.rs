//! The server's own Manga LaMa worker, on its processor: the PCs' worker loop (`worker/headless`, `capikoma-cpu-worker`)
//! started here with a token of its own, so a work never stays stuck «esperando limpieza» because no PC with a GPU is
//! connected. It takes only Manga LaMa (an upscale on a processor takes too long) and only while no other worker is
//! connected (`gpu_next`): a PC's GPU always goes first. Off with `CAPIKOMA_CPU_WORKER=0`, or without the binary.

use crate::App;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Its name among the workers (the token's): `gpu_next` knows it by it.
pub const NAME: &str = "Servidor (CPU)";
const BIN: &str = "/usr/local/bin/capikoma-cpu-worker";
const CAPISHOT: &str = "/data/tools/capishot-cli";
const LAMA_FILE: &str = "manga-lama-f16.safetensors";
const LAMA_HERE: &str = "/data/ai-models/manga-lama-f16.safetensors";

/// Whether the worker asking is this one.
pub fn is_it(worker: &str) -> bool {
    worker.strip_prefix("gpu:") == Some(NAME)
}

/// Started beside the server (and again when it stops), when its binary and Capishot are here.
pub fn start(app: Arc<App>) {
    if std::env::var("CAPIKOMA_CPU_WORKER").is_ok_and(|v| v == "0") || !Path::new(BIN).exists() || !Path::new(CAPISHOT).exists() {
        return;
    }
    let dir = app.cfg.state_dir().join("cpu-worker");
    tokio::spawn(async move {
        loop {
            match prepare(&app, &dir) {
                Ok(()) => {
                    let started = tokio::process::Command::new("nice")
                        .args(["-n", "15", BIN])
                        .env("CAPIKOMA_DATA", &dir)
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .kill_on_drop(true)
                        .spawn();
                    match started {
                        Ok(mut child) => {
                            tracing::info!("cpu worker: started");
                            let end = child.wait().await;
                            tracing::warn!("cpu worker: stopped ({end:?}), again in a minute");
                        }
                        Err(e) => tracing::warn!("cpu worker: can't start: {e}"),
                    }
                }
                Err(e) => tracing::warn!("cpu worker: {e:#}"),
            }
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
        }
    });
}

/// Its token (made once, kept where only this server reads it) and its settings, written before each start.
fn prepare(app: &App, dir: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir)?;
    let kept = dir.join("token");
    let token = match std::fs::read_to_string(&kept).ok().map(|t| t.trim().to_string()).filter(|t| app.gpu.check_token(t).as_deref() == Some(NAME)) {
        Some(t) => t,
        None => {
            let (t, plain) = app.gpu.new_token(NAME, "Capikoma", None)?;
            anyhow::ensure!(t.name == NAME, "a worker named «{NAME}» exists already");
            crate::store::write_atomic(&kept, plain.as_bytes())?;
            plain
        }
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&kept, std::fs::Permissions::from_mode(0o600))?;
    }
    let port = app.cfg.bind.rsplit(':').next().unwrap_or("7878");
    let settings = serde_json::json!({
        "server": format!("http://127.0.0.1:{port}{}", app.cfg.base_path),
        "token": token,
        "scope": "all",
        "device": "cpu",
        "parallel": 1,
        "onlyIdle": false,
        "capishot": CAPISHOT,
    });
    // (Manga LaMa's weights the server has, linked into its own models folder: the worker tidies that folder, never
    // the library's /data/ai-models)
    let models = dir.join("models");
    std::fs::create_dir_all(&models)?;
    let lama = models.join(LAMA_FILE);
    let ours = Path::new(LAMA_HERE);
    if !lama.exists() && ours.exists() && std::fs::hard_link(ours, &lama).is_err() {
        std::fs::copy(ours, &lama)?;
    }
    let file: PathBuf = dir.join("capikoma.json");
    crate::store::write_atomic(&file, serde_json::to_string_pretty(&settings)?.as_bytes())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn it_knows_itself_among_the_workers() {
        assert!(super::is_it("gpu:Servidor (CPU)"));
        assert!(!super::is_it("gpu:Servidor (CPU) 2") && !super::is_it("web:3:abcd") && !super::is_it("gpu:PC de Ana"));
    }
}
