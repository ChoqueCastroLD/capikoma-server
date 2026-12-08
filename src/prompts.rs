//! A scan's (or Group's) own AI settings: the automatic flow's mode (Rápido: Opus reads and translates at once;
//! Económico: Sonnet reads, Gemini translates, Opus reviews, ~12 s slower, half the AI's price) and the prompts it
//! changed (pipeline/psd/prompts.py reads them in every job: the work's scan is in its `scan.json`).
//! Kept in `<root>/.capikoma/prompts/<scan>.json`; a prompt tried on Capikoma's sample page or the person's own picture
//! before it is saved, its calls charged to the scan's balance.
//!   GET  /api/prompts?scan=     the settings, Capikoma's defaults and the kinds
//!   PUT  /api/prompts?scan=     {mode?, prompts?: {kind: text | null}}
//!   POST /api/prompts/test?scan= {kind, prompt?, mode?, image?: base64}
use crate::api::{err, pay, ApiError, Access, Admin, Who, R, S};
use axum::{extract::Query, http::StatusCode, Json};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub const KINDS: [(&str, &str, &str); 1] = [("traduccion", "Traducción", "Cómo se traduce: Traducir con IA, el flujo automático, Capibot y los agentes de fuera")];
pub const MODES: [(&str, &str, &str); 2] = [
    ("economico", "Económico", "Sonnet lee, DeepSeek traduce y Opus revisa solo lo dudoso: unos US$0,02 por página"),
    ("rapido", "Rápido", "Opus lee y traduce la página en una sola llamada: unos 12 s menos por página, unas 4 veces el costo"),
];
/// Characters a prompt may have (prompts.py MOST).
pub const MOST: usize = 20_000;

pub fn path(root: &Path, scan: i64) -> PathBuf {
    root.join(".capikoma").join("prompts").join(format!("{scan}.json"))
}

pub fn load(root: &Path, scan: i64) -> Value {
    std::fs::read(path(root, scan)).ok().and_then(|b| serde_json::from_slice(&b).ok()).filter(Value::is_object).unwrap_or_else(|| json!({}))
}

/// The settings with a change put in: `mode` one of MODES, each prompt a known kind, text (trimmed, at most MOST) or
/// null for Capikoma's own. -> the new settings, or why not.
pub fn changed(now: &Value, body: &Value) -> Result<Value, String> {
    let mut out = now.clone();
    if let Some(m) = body.get("mode").filter(|m| !m.is_null()) {
        let m = m.as_str().unwrap_or_default();
        if !MODES.iter().any(|(id, _, _)| *id == m) {
            return Err("Ese modo no existe en Capikoma.".to_string());
        }
        out["mode"] = json!(m);
    }
    if let Some(p) = body.get("prompts").and_then(Value::as_object) {
        for (k, v) in p {
            if !KINDS.iter().any(|(id, _, _)| id == k) {
                return Err("Ese prompt no existe en Capikoma.".to_string());
            }
            match v.as_str().map(str::trim) {
                Some(t) if !t.is_empty() => {
                    if t.chars().count() > MOST {
                        return Err(format!("el prompt pasa de {MOST} caracteres"));
                    }
                    out["prompts"][k] = json!(t);
                }
                _ => {
                    if let Some(o) = out.get_mut("prompts").and_then(Value::as_object_mut) {
                        o.remove(k);
                    }
                }
            }
        }
    }
    Ok(out)
}

#[derive(Deserialize)]
pub struct ScanQ {
    #[serde(default)]
    scan: Option<i64>,
}

/// Who may: anyone of the scan to read its prompts, who may spend its balance to change or try them (a try costs), the
/// operators always. -> the scan and its name.
fn may(app: &crate::App, who: &Who, access: &Access, admin: &Admin, scan: Option<i64>, spend: bool) -> Result<(i64, String), ApiError> {
    let scan = scan.or(access.scan).ok_or_else(|| err(StatusCode::BAD_REQUEST, "¿De qué scan?"))?;
    let mut name = app.capibara.scan_name(scan).unwrap_or_else(|| format!("Scan {scan}"));
    if let Some(u) = access.user {
        let crate::capibara::Standing::Known(k) = app.capibara.access_standing(u) else { return Err(err(StatusCode::SERVICE_UNAVAILABLE, crate::capibara::CANT_CHECK)) };
        let s = k.scans.iter().find(|s| s.id == scan);
        if !admin.0 && !s.is_some_and(|s| if spend { s.puede_gastar } else { s.puede_usar || s.puede_gastar }) {
            return Err(err(StatusCode::FORBIDDEN, if spend { "Solo quien puede gastar el saldo del scan cambia o prueba sus prompts." } else { "No eres de ese scan." }));
        }
        if let Some(s) = s.filter(|s| !s.nombre.is_empty()) {
            name = s.nombre.clone();
        }
    } else if !who.1 {
        return Err(err(StatusCode::FORBIDDEN, "No eres de ese scan."));
    }
    Ok((scan, name))
}

/// Capikoma's own text of each kind (prompts.py defaults), read once.
async fn defaults(app: &crate::App) -> Value {
    static D: tokio::sync::OnceCell<Value> = tokio::sync::OnceCell::const_new();
    D.get_or_init(|| async { python(app, "defaults", None, 60).await.unwrap_or_else(|_| json!({})) }).await.clone()
}

async fn python(app: &crate::App, cmd: &str, input: Option<Value>, secs: u64) -> Result<Value, ApiError> {
    let t = &app.cfg.tools;
    let script = app.cfg.tool(&t.page).with_file_name("prompts.py");
    let mut child = tokio::process::Command::new(&t.python)
        .arg(script)
        .arg(cmd)
        .env("CAPIKOMA_ROOT", &app.cfg.root)
        .current_dir(&t.cwd)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(anyhow::Error::from)?;
    {
        use tokio::io::AsyncWriteExt;
        let mut stdin = child.stdin.take().expect("stdin");
        if let Some(v) = input {
            stdin.write_all(v.to_string().as_bytes()).await.map_err(anyhow::Error::from)?;
        }
    }
    let out = tokio::time::timeout(std::time::Duration::from_secs(secs), child.wait_with_output())
        .await
        .map_err(|_| err(StatusCode::GATEWAY_TIMEOUT, "la prueba tardó demasiado"))?
        .map_err(anyhow::Error::from)?;
    if !out.status.success() {
        let e = String::from_utf8_lossy(&out.stderr);
        return Err(err(StatusCode::UNPROCESSABLE_ENTITY, e.lines().last().unwrap_or("falló").to_string()));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let last = text.lines().rev().find(|l| l.trim_start().starts_with('{')).unwrap_or("{}");
    serde_json::from_str(last).map_err(|e| err(StatusCode::BAD_GATEWAY, format!("{e}")))
}

fn shape(scan: i64, name: &str, now: &Value, defaults: Value) -> Value {
    json!({
        "scan": scan, "nombre": name,
        "mode": now["mode"].as_str().unwrap_or("economico"),
        "prompts": KINDS.iter().map(|(k, _, _)| (k.to_string(), now["prompts"][k].clone())).collect::<serde_json::Map<_, _>>(),
        "defaults": defaults,
        "kinds": KINDS.iter().map(|(id, n, u)| json!({"id": id, "nombre": n, "usa": u})).collect::<Vec<_>>(),
        "modes": MODES.iter().map(|(id, n, u)| json!({"id": id, "nombre": n, "que": u})).collect::<Vec<_>>(),
        "most": MOST,
    })
}

pub async fn get(axum::extract::State(app): S, who: Who, access: Access, admin: Admin, Query(q): Query<ScanQ>) -> R {
    let (scan, name) = may(&app, &who, &access, &admin, q.scan, false)?;
    let now = load(&app.cfg.root, scan);
    Ok(Json(shape(scan, &name, &now, defaults(&app).await)))
}

pub async fn put(axum::extract::State(app): S, who: Who, access: Access, admin: Admin, Query(q): Query<ScanQ>, Json(b): Json<Value>) -> R {
    let (scan, name) = may(&app, &who, &access, &admin, q.scan, true)?;
    let now = load(&app.cfg.root, scan);
    let new = changed(&now, &b).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    let p = path(&app.cfg.root, scan);
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(anyhow::Error::from)?;
    }
    crate::store::write_atomic(&p, new.to_string().as_bytes())?;
    Ok(Json(shape(scan, &name, &new, defaults(&app).await)))
}

#[derive(Deserialize)]
pub struct TestBody {
    #[serde(default)]
    kind: String,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    /// The person's own page (PNG or JPEG, base64); none: Capikoma's sample page.
    #[serde(default)]
    image: Option<String>,
}

/// A prompt tried before it is saved: the page read and translated with it, nothing kept; what it cost charged to the
/// scan (a line «Prueba de prompt» in its Facturación).
pub async fn test(axum::extract::State(app): S, who: Who, access: Access, admin: Admin, Query(q): Query<ScanQ>, Json(b): Json<TestBody>) -> R {
    let (scan, name) = may(&app, &who, &access, &admin, q.scan, true)?;
    crate::api::paid_ai_ok(&app)?;
    let wallet = crate::credits::scan_wallet(scan);
    pay::rule(&name, None, crate::api::credits_left(&app, &wallet))?;
    let kind = if b.kind.is_empty() { "traduccion".to_string() } else { b.kind.clone() };
    if !KINDS.iter().any(|(id, _, _)| *id == kind) {
        return Err(err(StatusCode::BAD_REQUEST, "Ese prompt no existe en Capikoma."));
    }
    if b.prompt.as_deref().is_some_and(|p| p.chars().count() > MOST) {
        return Err(err(StatusCode::BAD_REQUEST, format!("el prompt pasa de {MOST} caracteres")));
    }
    let mode = b.mode.clone().unwrap_or_else(|| load(&app.cfg.root, scan)["mode"].as_str().unwrap_or("economico").to_string());
    if !MODES.iter().any(|(id, _, _)| *id == mode) {
        return Err(err(StatusCode::BAD_REQUEST, "Ese modo no existe en Capikoma."));
    }
    // (the person's picture, kept only while the test runs)
    let tmp = match &b.image {
        Some(data) => {
            use base64::Engine;
            let raw = data.split_once(',').map_or(data.as_str(), |(_, d)| d);
            let bytes = base64::engine::general_purpose::STANDARD.decode(raw.trim()).map_err(|_| err(StatusCode::BAD_REQUEST, "la imagen no se pudo leer"))?;
            if bytes.len() > 25 << 20 {
                return Err(err(StatusCode::PAYLOAD_TOO_LARGE, "la imagen pasa de 25 MB"));
            }
            image::load_from_memory(&bytes).map_err(|_| err(StatusCode::BAD_REQUEST, "eso no es una imagen PNG, JPEG o WebP"))?;
            let dir = app.cfg.state_dir().join("tmp");
            std::fs::create_dir_all(&dir).map_err(anyhow::Error::from)?;
            let p = dir.join(format!("prompt-test-{}-{}.img", scan, std::process::id() as u128 * 1_000_000 + crate::store::now_ms() as u128 % 1_000_000));
            std::fs::write(&p, &bytes).map_err(anyhow::Error::from)?;
            Some(p)
        }
        None => None,
    };
    let input = json!({"kind": kind, "prompt": b.prompt, "mode": mode, "image": tmp.as_ref().map(|p| p.to_string_lossy().to_string())});
    let got = python(&app, "test", Some(input), 240).await;
    if let Some(p) = &tmp {
        let _ = std::fs::remove_file(p);
    }
    let mut got = got?;
    let cost: f64 = got["usage"].as_array().into_iter().flatten().map(|u| crate::api::line_usd(&app, u)).sum();
    let charged = crate::credits::price(cost);
    if charged > 0.0 {
        let what = KINDS.iter().find(|(id, _, _)| *id == kind).map_or("", |k| k.1);
        app.credits.grant(&wallet, -charged, &format!("Prueba de prompt ({what})"), &who.0)?;
    }
    if let Some(o) = got.as_object_mut() {
        o.remove("usage");
        o.insert("cobrado".into(), json!((charged * 10_000.0).round() / 10_000.0));
    }
    Ok(Json(got))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_keeps_what_it_doesnt_name_and_null_brings_the_default_back() {
        let now = json!({"mode": "economico", "prompts": {"traduccion": "Usa vosotros."}});
        assert_eq!(changed(&now, &json!({"mode": "rapido"})).unwrap(), json!({"mode": "rapido", "prompts": {"traduccion": "Usa vosotros."}}));
        assert_eq!(changed(&now, &json!({"prompts": {"traduccion": null}})).unwrap()["prompts"], json!({}));
        assert_eq!(changed(&now, &json!({"prompts": {"traduccion": "  Tutea.  "}})).unwrap()["prompts"]["traduccion"], "Tutea.");
        assert!(changed(&now, &json!({"mode": "lento"})).is_err());
        assert!(changed(&now, &json!({"prompts": {"lectura": "x"}})).is_err());
        assert!(changed(&now, &json!({"prompts": {"traduccion": "x".repeat(MOST + 1)}})).is_err());
    }
}
