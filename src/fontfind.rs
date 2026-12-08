//! Buscar fuente's one Capishot session (pipeline/psd/fontfind.py): started with the server so that nobody waits for the
//! library's index, and started again if it dies. It holds the index, about 1.2 GB; a request waits while it's built.

use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;

use crate::config::Config;
use crate::library::Page;

/// What a search may take, the index being built included.
const WAIT: Duration = Duration::from_secs(60);

pub struct FontFind {
    cfg: Arc<Config>,
    child: Mutex<Option<tokio::process::Child>>,
}

/// The base's file a search reads: the raw or the upscale, never a view with the page's work in it.
pub fn base_layer(view: &str) -> Option<&'static str> {
    match view {
        "raw" => Some("raw"),
        "up" => Some("up"),
        _ => None,
    }
}

/// A zone as its share of the base, whole and inside it: [x, y, w, h].
pub fn zone_ok(frac: &Value) -> bool {
    let Some(a) = frac.as_array().filter(|a| a.len() == 4) else { return false };
    let v: Vec<f64> = a.iter().filter_map(Value::as_f64).collect();
    v.len() == 4 && v.iter().all(|x| x.is_finite()) && v[2] > 0.0 && v[3] > 0.0 && v[0] + v[2] > 0.0 && v[1] + v[3] > 0.0 && v[0] < 1.0 && v[1] < 1.0
}

/// What the session is asked: the keys the app may set, with the base's file the server chose.
pub fn request(path: &str, b: &Value) -> Value {
    let mut out = json!({"path": path, "draw": true});
    for k in ["frac", "k", "skip", "words", "prefer", "families", "plain"] {
        if let Some(v) = b.get(k) {
            out[k] = v.clone();
        }
    }
    out
}

impl FontFind {
    /// Started on the first search; [`Self::start`] has the index ready before it.
    pub fn new(cfg: Arc<Config>) -> Arc<Self> {
        Arc::new(Self { cfg, child: Mutex::new(None) })
    }

    pub fn start(self: &Arc<Self>) {
        let f = self.clone();
        tokio::spawn(async move { f.alive().await });
    }

    fn info(&self) -> std::path::PathBuf {
        self.cfg.root.join(".capikoma").join("fontfind.json")
    }

    /// The session's process, started when it has none or it died.
    async fn alive(&self) {
        let mut child = self.child.lock().await;
        if child.as_mut().is_some_and(|c| c.try_wait().ok().flatten().is_none()) {
            return;
        }
        let _ = std::fs::remove_file(self.info());
        let t = &self.cfg.tools;
        let cmd = tokio::process::Command::new(&t.python)
            .arg("psd/fontfind.py")
            .arg("serve")
            .arg(&self.cfg.root)
            .env("CAPIKOMA_ROOT", &self.cfg.root)
            .current_dir(&t.cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn();
        match cmd {
            Ok(c) => *child = Some(c),
            Err(e) => tracing::warn!("fontfind: {e}"),
        }
    }

    async fn ask(&self, req: &Value) -> Result<Value> {
        // (its file comes first thing after it starts)
        let mut waited = 0;
        let at: Value = loop {
            match std::fs::read(self.info()).ok().and_then(|b| serde_json::from_slice(&b).ok()) {
                Some(v) => break v,
                None if waited < 100 => {
                    waited += 1;
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                None => return Err(anyhow!("el buscador de fuentes no arrancó")),
            }
        };
        let port = at["port"].as_u64().context("port")? as u16;
        let mut line = req.clone();
        line["token"] = at["token"].clone();
        let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port)).await?;
        s.write_all(format!("{line}\n").as_bytes()).await?;
        let mut out = String::new();
        BufReader::new(s).read_line(&mut out).await?;
        serde_json::from_str(&out).context("su respuesta")
    }

    /// A search on `page`'s base, as the app asks it. Its error is said to the person.
    pub async fn find(&self, page: &Page, body: &Value) -> Result<Value> {
        let view = body["view"].as_str().unwrap_or("raw");
        let layer = base_layer(view).ok_or_else(|| anyhow!("solo se busca en la raw o el upscale"))?;
        if !zone_ok(&body["frac"]) {
            return Err(anyhow!("esa zona está fuera de la página"));
        }
        let path = page.layer(layer).ok_or_else(|| anyhow!("esta página no tiene {layer}"))?;
        let req = request(&path.to_string_lossy(), body);
        self.alive().await;
        let got = tokio::time::timeout(WAIT, self.ask(&req)).await.map_err(|_| anyhow!("el buscador de fuentes tardó demasiado"))??;
        match got["error"].as_str() {
            Some(e) => Err(anyhow!("{e}")),
            None => Ok(got),
        }
    }

    /// A font came or went: the session builds a new index aside and keeps answering meanwhile.
    pub async fn reload(&self) {
        self.alive().await;
        if let Err(e) = tokio::time::timeout(Duration::from_secs(5), self.ask(&json!({"reload": true}))).await.unwrap_or_else(|_| Err(anyhow!("timeout"))) {
            tracing::warn!("fontfind reload: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_search_only_reads_the_base() {
        assert_eq!(base_layer("raw"), Some("raw"));
        assert_eq!(base_layer("up"), Some("up"));
        for other in ["clean", "es", "en", "live", "", "../raw"] {
            assert_eq!(base_layer(other), None, "{other}");
        }
    }

    #[test]
    fn a_zone_is_inside_the_base() {
        assert!(zone_ok(&json!([0.1, 0.1, 0.2, 0.2])));
        assert!(zone_ok(&json!([-0.05, 0.9, 0.2, 0.2])), "a click near the edge: Capishot keeps what's on the page");
        for bad in [json!([1.2, 0.1, 0.2, 0.2]), json!([0.1, 0.1, 0.0, 0.2]), json!([-0.5, 0.1, 0.2, 0.2]), json!([0.1, 0.1, 0.2]), json!("x"), Value::Null] {
            assert!(!zone_ok(&bad), "{bad}");
        }
    }

    #[test]
    fn the_app_chooses_the_zone_and_not_the_file() {
        let r = request("/data/w/raw/t01/p001.png", &json!({"path": "/etc/passwd", "frac": [0, 0, 1, 1], "k": 5, "words": "¿Sí?", "other": 1}));
        assert_eq!(r["path"], "/data/w/raw/t01/p001.png");
        assert_eq!(r["words"], "¿Sí?");
        assert_eq!(r["draw"], true);
        assert!(r.get("other").is_none());
    }
}
