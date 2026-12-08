//! Whether Claude answers with the server's key: asked of Anthropic every few minutes with a call that costs nothing
//! (the models' list), the key and its workspace as the pipeline reads them (`<root>/.anthropic_key`,
//! `<root>/.anthropic_workspace`, or ANTHROPIC_API_KEY / ANTHROPIC_WORKSPACE_ID). Refused (a key revoked, or one a change
//! of Anthropic's rules no longer takes, 2026-11-16): what needs Claude is refused at once, said plainly, and nothing else
//! changes (the manual tools, DeepSeek, Manga LaMa, Relleno generativo). A network failure leaves the last answer as it is.

use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::time::Duration;

/// Why Claude can't be used now; None: it answers (or nothing has said otherwise yet).
static DOWN: RwLock<Option<String>> = RwLock::new(None);
const EVERY: Duration = Duration::from_secs(300);

/// What a person reads when a Claude step is refused.
pub const SAID: &str = "La IA que lee y escribe las páginas no está disponible ahora mismo (falla la clave del proveedor). Todo lo manual sigue funcionando, y también traducir con DeepSeek. Avísale a Capikoma.";

/// Why it's down, if it is.
pub fn down() -> Option<String> {
    DOWN.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// A step that needs Claude: refused while it's down.
pub fn claude_ok() -> Result<(), crate::api::ApiError> {
    match down() {
        Some(_) => Err(crate::api::err(axum::http::StatusCode::SERVICE_UNAVAILABLE, SAID)),
        None => Ok(()),
    }
}

fn setting(root: &Path, env: &str, file: &str) -> Option<String> {
    std::env::var(env).ok().filter(|v| !v.trim().is_empty()).or_else(|| std::fs::read_to_string(root.join(file)).ok()).map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

/// One look: Some(why) refused, None answered; Err: no answer at all (the network), nothing to conclude.
async fn look(http: &reqwest::Client, root: &Path) -> Result<Option<String>, ()> {
    let Some(key) = setting(root, "ANTHROPIC_API_KEY", ".anthropic_key") else { return Ok(Some("no hay clave".into())) };
    let mut req = http.get("https://api.anthropic.com/v1/models?limit=1").header("x-api-key", key).header("anthropic-version", "2023-06-01");
    if let Some(ws) = setting(root, "ANTHROPIC_WORKSPACE_ID", ".anthropic_workspace") {
        req = req.header("anthropic-workspace-id", ws);
    }
    let r = req.send().await.map_err(|_| ())?;
    let status = r.status();
    if status.is_success() {
        return Ok(None);
    }
    if status.is_server_error() || status.as_u16() == 429 {
        return Err(());
    }
    let v: serde_json::Value = r.json().await.unwrap_or_default();
    Ok(Some(format!("{status}: {}", v["error"]["message"].as_str().unwrap_or("").chars().take(160).collect::<String>())))
}

/// Looked at now and every few minutes after, in the background.
pub fn start(root: PathBuf) {
    tokio::spawn(async move {
        let Ok(http) = reqwest::Client::builder().timeout(Duration::from_secs(20)).build() else { return };
        loop {
            if let Ok(now) = look(&http, &root).await {
                let mut d = DOWN.write().unwrap_or_else(|e| e.into_inner());
                if *d != now {
                    match &now {
                        Some(why) => tracing::error!("Claude refused the server's key: {why}"),
                        None => tracing::info!("Claude answers with the server's key"),
                    }
                    *d = now;
                }
            }
            tokio::time::sleep(EVERY).await;
        }
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_refused_key_turns_off_only_what_needs_claude_said() {
        assert!(super::claude_ok().is_ok());
        *super::DOWN.write().unwrap() = Some("400: not scoped to a workspace".into());
        let e = super::claude_ok().unwrap_err();
        assert_eq!((e.0.as_u16(), e.1.contains("Todo lo manual sigue funcionando")), (503, true));
        *super::DOWN.write().unwrap() = None;
    }
}
