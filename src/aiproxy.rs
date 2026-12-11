//! The paid AI for Capikoma running on a person's PC: `POST /ai/v1/{provider}/{*path}`. The PC's tools call the model
//! APIs as usual with this server as their base URL and the person's Capikoma session as their key; this server asks
//! the model with its own key, charges what it cost to the scan's Capikoma balance (× the margin, credits.rs) and hands
//! the answer back. Nothing of the work stays here: only the spend line (who, model, tokens, cost).
//!
//! Providers: `anthropic` (api.anthropic.com, Messages), `deepseek` (its Anthropic-compatible API), `openrouter` (chat
//! completions and images, its own `usage.cost`). A streamed request is refused: the tools don't stream.

use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::App;
use crate::api::{ApiError, err};

type S = State<std::sync::Arc<App>>;

/// Where the spend lines of the PCs' calls go (a work of its own in the scans' billing: «En su PC»).
pub const WORK: &str = ".pc";

pub fn spend_file(root: &std::path::Path) -> std::path::PathBuf {
    root.join(".capikoma").join("pc-ai-spend.jsonl")
}

fn upstream(provider: &str) -> Option<&'static str> {
    match provider {
        "anthropic" => Some("https://api.anthropic.com"),
        "deepseek" => Some("https://api.deepseek.com/anthropic"),
        "openrouter" => Some("https://openrouter.ai/api"),
        _ => None,
    }
}

fn key_for(app: &App, provider: &str) -> Option<String> {
    let root = &app.cfg.root;
    match provider {
        "anthropic" => crate::config::read_secret("ANTHROPIC_API_KEY", &app.cfg.ai.key_file),
        "deepseek" => crate::config::read_secret("DEEPSEEK_API_KEY", &app.cfg.translate.deepseek_key_file),
        "openrouter" => crate::config::read_secret("OPENROUTER_API_KEY", &root.join(".openrouter_key")).or_else(|| crate::genfill::key_of(root)),
        _ => None,
    }
}

/// The Capikoma session the PC sends as its key (`x-api-key` or `Authorization: Bearer`).
fn session_of(h: &HeaderMap) -> Option<String> {
    h.get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .or_else(|| h.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")).map(str::to_string))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// What one answer cost us, from its usage: OpenRouter says it; the others by the model's price per million tokens.
pub fn cost_of(app: &App, provider: &str, model: &str, v: &Value) -> (f64, Value) {
    let u = &v["usage"];
    if provider == "openrouter" {
        let usd = u["cost"].as_f64().unwrap_or(0.0).max(0.0);
        return (usd, json!({"usd": usd}));
    }
    let line = json!({
        "model": model,
        "input": u["input_tokens"].as_f64().unwrap_or(0.0),
        "output": u["output_tokens"].as_f64().unwrap_or(0.0),
        "cache_read": u["cache_read_input_tokens"].as_f64().unwrap_or(0.0),
        "cache_write": u["cache_creation_input_tokens"].as_f64().unwrap_or(0.0),
    });
    (crate::api::line_usd(app, &line), line)
}

pub async fn proxy(State(app): S, Path((provider, path)): Path<(String, String)>, h: HeaderMap, body: Bytes) -> Result<Response, ApiError> {
    crate::api::paid_ai_ok(&app)?;
    let Some(base) = upstream(&provider) else { return Err(err(StatusCode::NOT_FOUND, "proveedor desconocido")) };
    let token = session_of(&h).ok_or_else(|| err(StatusCode::UNAUTHORIZED, "Inicia sesión en Capikoma para usar la IA de pago desde tu PC."))?;
    let user = app.accounts.by_token(&token).ok_or_else(|| err(StatusCode::UNAUTHORIZED, "Tu sesión de Capikoma terminó: vuelve a entrar para usar la IA de pago."))?;
    let crate::capibara::Standing::Known(k) = app.capibara.standing(user.id).await else {
        return Err(err(StatusCode::SERVICE_UNAVAILABLE, crate::capibara::CANT_CHECK));
    };
    let access = app.capibara.access_of(user.id, &k);
    let scan = access.scan.ok_or_else(|| err(StatusCode::FORBIDDEN, "No tienes un scan con saldo de Capikoma."))?;
    let s = k.scans.iter().find(|s| s.id == scan);
    let name = s.map(|s| s.nombre.clone()).filter(|n| !n.is_empty()).unwrap_or_else(|| format!("Scan {scan}"));
    let wallet = crate::credits::scan_wallet(scan);
    crate::api::pay::rule(&name, Some(s.is_some_and(|s| s.puede_gastar)), crate::api::credits_left(&app, &wallet))?;
    let mut req: Value = serde_json::from_slice(&body).map_err(|_| err(StatusCode::BAD_REQUEST, "el cuerpo no es JSON"))?;
    if req["stream"] == true {
        return Err(err(StatusCode::BAD_REQUEST, "sin streaming: pide la respuesta entera"));
    }
    if provider == "openrouter" {
        // (its own cost in the answer, what is charged)
        req["usage"] = json!({"include": true});
    }
    let key = key_for(&app, &provider).ok_or_else(|| err(StatusCode::SERVICE_UNAVAILABLE, "este servidor no tiene esa IA configurada"))?;
    let model = req["model"].as_str().unwrap_or("").to_string();
    let url = format!("{base}/{}", path.trim_start_matches('/'));
    let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(900)).build().map_err(anyhow::Error::from)?;
    let mut r = http.post(&url).header(header::CONTENT_TYPE, "application/json");
    r = if provider == "openrouter" { r.bearer_auth(&key) } else { r.header("x-api-key", &key) };
    for name in ["anthropic-version", "anthropic-beta"] {
        if let Some(v) = h.get(name).and_then(|v| v.to_str().ok()) {
            r = r.header(name, v);
        }
    }
    if provider == "anthropic" {
        if let Some(ws) = crate::config::read_secret("ANTHROPIC_WORKSPACE_ID", &app.cfg.ai.workspace_file) {
            r = r.header("anthropic-workspace-id", ws);
        }
    }
    let res = r.body(serde_json::to_vec(&req).map_err(anyhow::Error::from)?).send().await.map_err(|e| err(StatusCode::BAD_GATEWAY, format!("el modelo no respondió: {e}")))?;
    let status = res.status().as_u16();
    let bytes = res.bytes().await.map_err(|e| err(StatusCode::BAD_GATEWAY, e.to_string()))?;
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let (usd, mut line) = cost_of(&app, &provider, &model, &v);
    if usd > 0.0 {
        let now = crate::store::now_ms();
        line["at"] = json!(now);
        line["day"] = json!(crate::api::chrono_day());
        line["usd"] = json!(usd);
        line["model"] = json!(model);
        line["wallet"] = json!(wallet);
        line["who"] = json!(user.handle());
        line["what"] = json!(format!("pc:{provider}"));
        let f = spend_file(&app.cfg.root);
        let _ = std::fs::create_dir_all(f.parent().unwrap());
        use std::io::Write;
        if let Ok(mut out) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
            let _ = writeln!(out, "{line}");
        }
    }
    let ct = if v.is_null() { "application/octet-stream" } else { "application/json" };
    Ok((StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY), [(header::CONTENT_TYPE, ct)], bytes).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_comes_as_either_key_header() {
        let mut h = HeaderMap::new();
        assert_eq!(session_of(&h), None);
        h.insert("x-api-key", " abc ".parse().unwrap());
        assert_eq!(session_of(&h).as_deref(), Some("abc"));
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, "Bearer xyz".parse().unwrap());
        assert_eq!(session_of(&h).as_deref(), Some("xyz"));
        assert!(upstream("anthropic").is_some() && upstream("evil").is_none());
    }
}


/// On a PC (`CAPIKOMA_LOCAL=1`), what belongs to the person's account and not to their works: asked of the official server
/// with their session (`CAPIKOMA_AI_VIA`, the session in `ANTHROPIC_API_KEY`, as localserver.rs gives them), as it is.
const ACCOUNT_PATHS: [&str; 7] = ["/api/scan", "/api/scans", "/api/groups", "/api/me", "/api/billing", "/api/avatar/", "/api/gpu/tokens"];

fn account_path(path: &str) -> bool {
    path != "/api/me/photo"
        && ACCOUNT_PATHS.iter().any(|p| if p.ends_with('/') { path.starts_with(p) } else { path == *p || path.starts_with(&format!("{p}/")) })
}

pub async fn account_proxy(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let path = req.uri().path().to_string();
    if !std::env::var("CAPIKOMA_LOCAL").is_ok_and(|v| v == "1") || !account_path(&path) {
        return next.run(req).await;
    }
    let via = std::env::var("CAPIKOMA_AI_VIA").ok().filter(|v| !v.trim().is_empty());
    let session = std::env::var("ANTHROPIC_API_KEY").ok().filter(|v| v.starts_with("vs_session="));
    let (Some(via), Some(session)) = (via, session) else {
        return (StatusCode::UNAUTHORIZED, axum::Json(json!({"error": "Entra con tu cuenta para esto: tu foto, Entrar con tu cuenta"}))).into_response();
    };
    let method = req.method().clone();
    let query = req.uri().query().map(|q| format!("?{q}")).unwrap_or_default();
    let ct = req.headers().get(header::CONTENT_TYPE).cloned();
    let ver = req.headers().get("x-capikoma-app").cloned();
    let Ok(body) = axum::body::to_bytes(req.into_body(), 16 << 20).await else {
        return (StatusCode::PAYLOAD_TOO_LARGE, axum::Json(json!({"error": "demasiado grande"}))).into_response();
    };
    let Ok(http) = reqwest::Client::builder().timeout(std::time::Duration::from_secs(60)).build() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let mut r = http.request(method.clone(), format!("{}{path}{query}", via.trim_end_matches('/'))).header(header::COOKIE, session).body(body.to_vec());
    if let Some(v) = ct {
        r = r.header(header::CONTENT_TYPE, v);
    }
    if let Some(v) = ver {
        r = r.header("x-capikoma-app", v);
    }
    let res = match r.send().await {
        Ok(res) => res,
        Err(e) => return (StatusCode::BAD_GATEWAY, axum::Json(json!({"error": format!("No hay conexión con Capikoma: {e}")}))).into_response(),
    };
    if method != axum::http::Method::GET {
        crate::api::forget_official_me();
    }
    let status = StatusCode::from_u16(res.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let ct = res.headers().get(header::CONTENT_TYPE).cloned();
    let bytes = res.bytes().await.unwrap_or_default();
    let mut out = (status, bytes.to_vec()).into_response();
    if let Some(v) = ct {
        out.headers_mut().insert(header::CONTENT_TYPE, v);
    }
    out
}

#[cfg(test)]
mod account_tests {
    #[test]
    fn the_accounts_paths_and_only_them() {
        for p in ["/api/scan", "/api/scans", "/api/groups", "/api/groups/3/invites", "/api/me", "/api/billing", "/api/avatar/5", "/api/gpu/tokens"] {
            assert!(super::account_path(p), "{p}");
        }
        for p in ["/api/scanner", "/api/me/photo", "/api/projects", "/api/page", "/api/mee"] {
            assert!(!super::account_path(p), "{p}");
        }
    }
}
