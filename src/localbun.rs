//! Capikoma on a person's PC (`CAPIKOMA_LOCAL=1`): no Bun server, no accounts. This answers the few `/internal/*` routes
//! the server reads its state from (server-ts/src/internal.ts) on 127.0.0.1, from JSON files in the library's
//! `.capikoma/local/`: no people (the PC's person is the open server's «human»), the Groups, tokens, links and state
//! kept as they are put, an empty ledger (the paid AI is charged on the official server: aiproxy.rs).

use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, response::IntoResponse};
use serde_json::{Value, json};

#[derive(Clone)]
struct Here {
    dir: Arc<PathBuf>,
}

impl Here {
    fn file(&self, name: &str) -> PathBuf {
        let safe: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
        self.dir.join(format!("{safe}.json"))
    }
    fn read(&self, name: &str, default: Value) -> Value {
        std::fs::read(self.file(name)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(default)
    }
    fn write(&self, name: &str, v: &Value) -> anyhow::Result<()> {
        std::fs::create_dir_all(&*self.dir)?;
        crate::store::write_atomic(&self.file(name), serde_json::to_string(v)?.as_bytes())
    }
}

fn defaults(name: &str) -> Value {
    match name {
        "groups" => json!({"groups": [], "here": {}, "own": []}),
        "credits" | "tokens" => json!([]),
        _ => json!({}),
    }
}

async fn read(State(h): State<Here>, Path(name): Path<String>) -> Json<Value> {
    Json(h.read(&name, defaults(&name)))
}

async fn put(State(h): State<Here>, Path(name): Path<String>, Json(v): Json<Value>) -> impl IntoResponse {
    match h.write(&name, &v) {
        Ok(()) => (StatusCode::OK, Json(json!({"ok": true, "left_out": []}))),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))),
    }
}

async fn grant(State(h): State<Here>, Json(g): Json<Value>) -> Json<Value> {
    let mut all = h.read("credits", json!([]));
    let made = !g["key"].as_str().is_some_and(|k| !k.is_empty() && all.as_array().is_some_and(|a| a.iter().any(|x| x["key"] == k)));
    if made {
        if let Some(a) = all.as_array_mut() {
            a.push(g.clone());
        }
        let _ = h.write("credits", &all);
    }
    Json(json!({"made": made, "ok": true}))
}

async fn no_accounts() -> impl IntoResponse {
    (StatusCode::BAD_REQUEST, Json(json!({"error": "Capikoma en tu PC no tiene cuentas"})))
}

/// Starts the stand-in on a free port of 127.0.0.1. -> its base URL (what CAPIKOMA_ACCOUNTS_URL would be).
pub async fn start(root: &std::path::Path) -> anyhow::Result<String> {
    let h = Here { dir: Arc::new(root.join(".capikoma").join("local")) };
    let app = Router::new()
        .route("/internal/accounts", get(|| async { Json(json!({"users": [], "sessions": []})) }))
        .route("/internal/accounts/{*rest}", post(no_accounts))
        .route("/internal/credits", get(|State(h): State<Here>| async move { Json(h.read("credits", json!([]))) }))
        .route("/internal/credits/grant", post(grant))
        .route("/internal/credits/grant-once", post(grant))
        .route("/internal/state/{name}", get(read).put(put))
        .route("/internal/{name}", get(read).put(put))
        .with_state(h);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", l.local_addr()?);
    tokio::spawn(async move {
        let _ = axum::serve(l, app).await;
    });
    Ok(base)
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn the_pc_answers_the_state_routes_and_keeps_what_is_put() {
        let root = std::env::temp_dir().join(format!("localbun-{}", crate::store::now_ms()));
        let base = super::start(&root).await.unwrap();
        let http = reqwest::Client::new();
        let all: serde_json::Value = http.get(format!("{base}/internal/accounts")).send().await.unwrap().json().await.unwrap();
        assert_eq!(all["users"], serde_json::json!([]));
        let g: serde_json::Value = http.get(format!("{base}/internal/groups")).send().await.unwrap().json().await.unwrap();
        assert!(g["groups"].is_array());
        http.put(format!("{base}/internal/tokens")).json(&serde_json::json!([{"id": 1}])).send().await.unwrap();
        let t: serde_json::Value = http.get(format!("{base}/internal/tokens")).send().await.unwrap().json().await.unwrap();
        assert_eq!(t, serde_json::json!([{"id": 1}]));
        http.put(format!("{base}/internal/state/gpu-tokens")).json(&serde_json::json!({"a": 1})).send().await.unwrap();
        let s: serde_json::Value = http.get(format!("{base}/internal/state/gpu-tokens")).send().await.unwrap().json().await.unwrap();
        assert_eq!(s["a"], 1);
        let _ = std::fs::remove_dir_all(root);
    }
}


/// `GET /api/local/check` (a PC's server only): whether its tools run here: the pipeline's Python with its packages,
/// and Capishot. The app moves the person's work to the PC only when this says yes.
pub async fn check(axum::extract::State(app): axum::extract::State<Arc<crate::App>>) -> Json<Value> {
    let py = app.cfg.tools.python.clone();
    let cwd = app.cfg.tools.cwd.clone();
    let cli = std::env::var("CAPISHOT_CLI").unwrap_or_else(|_| "capishot-cli".into());
    let got = tokio::task::spawn_blocking(move || {
        let mut why = vec![];
        let py_ok = std::process::Command::new(&py)
            .current_dir(&cwd)
            .args(["-c", "import numpy, cv2, PIL, yaml, fontTools, anthropic, onnxruntime; print('ok')"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !py_ok {
            why.push("python");
        }
        let cli_ok = std::process::Command::new(&cli).arg("--version").output().map(|o| o.status.success()).unwrap_or(false);
        if !cli_ok {
            why.push("capishot");
        }
        why
    })
    .await
    .unwrap_or_else(|_| vec!["check"]);
    Json(json!({"ok": got.is_empty(), "failed": got}))
}
