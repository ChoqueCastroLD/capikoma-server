//! Whether Capikoma is healthy, at a glance, for its operators: the disk (a warning under 40 GB free; under 15 GB new
//! uploads and paid work are refused, so a full disk never cuts a save in half), the queue (jobs that don't move or keep
//! failing), the PCs with a GPU connected, when the top-ups were last read from Capibara and whether that failed, the
//! model keys (present or not: no test call is ever made to a model, what's known of them answering is the last paid
//! call that returned), and the version this server was built from.
//!
//! `GET /api/health` for an operator (Configuración, Estado del servidor, and scripts/health-check.sh); `GET /healthz`
//! with no session, which only says the server is up, for a monitor outside.

use crate::api::{err, Admin, ApiError};
use crate::store::now_ms;
use crate::App;
use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

const GB: u64 = 1 << 30;
/// Under this much free the operators are warned.
pub const DISK_WARN: u64 = 40 * GB;
/// Under this much free nothing new that fills the disk starts: uploads and paid work.
pub const DISK_STOP: u64 = 15 * GB;
/// A job running for longer than this is stuck (a page's longest step is a few minutes).
const STUCK_MS: u64 = 30 * 60_000;
/// A job waiting this long while nothing runs: the queue doesn't move.
const WAITING_MS: u64 = 10 * 60_000;
/// This many failures in an hour is worth a look.
const FAILING: u64 = 5;
/// The top-ups are read every 30 s: this long without a good reading is a failure.
const RECARGAS_LATE_MS: u64 = 5 * 60_000;

/// What a refusal for lack of room says, to whoever uploads or starts something paid.
pub const DISK_FULL: &str = "El servidor de Capikoma está casi sin espacio en disco. No se pueden subir archivos ni empezar trabajos de pago hasta que se libere espacio. Lo ya guardado está a salvo. Avisa a Capikoma.";

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Disk {
    Ok,
    Warn,
    Stop,
}

pub fn disk_level(free: u64) -> Disk {
    if free < DISK_STOP {
        Disk::Stop
    } else if free < DISK_WARN {
        Disk::Warn
    } else {
        Disk::Ok
    }
}

#[cfg(test)]
thread_local! {
    /// A test's disk: what `disk_free` answers on its thread.
    pub(crate) static FREE_FOR_TEST: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Bytes free and in all where `path` lives (what this server's user may fill).
pub fn disk_free(path: &Path) -> Option<(u64, u64)> {
    #[cfg(test)]
    if let Some(f) = FREE_FOR_TEST.with(|f| f.get()) {
        return Some((f, 1000 * GB));
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
        // SAFETY: statvfs fills the struct it is given for a path that is a C string.
        unsafe {
            let mut s: libc::statvfs = std::mem::zeroed();
            if libc::statvfs(c.as_ptr(), &mut s) != 0 {
                return None;
            }
            Some((s.f_bavail as u64 * s.f_frsize as u64, s.f_blocks as u64 * s.f_frsize as u64))
        }
    }
    // (on a person's PC the disk is theirs: not measured, nothing refused for it)
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// Before an upload or paid work: refused while the disk is nearly full (507), with what to do. A disk that can't be
/// measured refuses nothing.
pub fn room(app: &App) -> Result<(), ApiError> {
    match disk_free(&app.cfg.root) {
        Some((free, _)) if disk_level(free) == Disk::Stop => Err(err(StatusCode::INSUFFICIENT_STORAGE, DISK_FULL)),
        _ => Ok(()),
    }
}

/// What is known of the queue's jobs: (id, state, created, started, ended) of each. -> its part of the report and what's wrong.
fn queue_part(jobs: &[crate::jobs::Job], now: u64) -> (Value, Vec<String>) {
    use crate::jobs::State;
    let running: Vec<&crate::jobs::Job> = jobs.iter().filter(|j| j.state == State::Running).collect();
    let queued: Vec<&crate::jobs::Job> = jobs.iter().filter(|j| j.state == State::Queued).collect();
    let failed = jobs.iter().filter(|j| j.state == State::Failed && now.saturating_sub(j.ended) < 3_600_000).count() as u64;
    let stuck: Vec<Value> = running
        .iter()
        .filter(|j| now.saturating_sub(j.started) > STUCK_MS)
        .map(|j| json!({"id": j.id, "page": format!("{}/{}/{}", j.project, j.chapter, j.page), "minutes": now.saturating_sub(j.started) / 60_000}))
        .collect();
    let oldest = queued.iter().map(|j| now.saturating_sub(j.created)).max().unwrap_or(0);
    let mut wrong = vec![];
    if !stuck.is_empty() {
        wrong.push(if stuck.len() == 1 { "Hay 1 trabajo corriendo hace más de 30 minutos.".to_string() } else { format!("Hay {} trabajos corriendo hace más de 30 minutos.", stuck.len()) });
    }
    if running.is_empty() && oldest > WAITING_MS {
        wrong.push(format!("La cola no avanza: hay trabajos esperando hace {} minutos y ninguno corre.", oldest / 60_000));
    }
    if failed >= FAILING {
        wrong.push(format!("Fallaron {failed} trabajos en la última hora."));
    }
    (json!({"queued": queued.len(), "running": running.len(), "failed_recent": failed, "stuck": stuck, "oldest_queued_minutes": oldest / 60_000}), wrong)
}

/// The top-ups' part: `configured`, and the reader's last try and last good reading (ms, 0: never), its last failure.
fn recargas_part(configured: bool, r: &crate::capibara::RecargasRead, up_ms: u64, now: u64) -> (Value, Vec<String>) {
    let mut wrong = vec![];
    if configured {
        let late = if r.ok_at > 0 { now.saturating_sub(r.ok_at) > RECARGAS_LATE_MS } else { up_ms > RECARGAS_LATE_MS };
        if late {
            let since = if r.ok_at > 0 { format!("hace {} minutos", now.saturating_sub(r.ok_at) / 60_000) } else { "desde que arrancó el servidor".into() };
            let why = if r.error.is_empty() { String::new() } else { format!(" ({})", r.error) };
            wrong.push(format!("Las recargas de Capibara Traductor no se leen {since}{why}: el saldo de los scans no se actualiza."));
        }
    }
    (json!({"configured": configured, "tried_at": r.tried_at, "ok_at": r.ok_at, "error": r.error}), wrong)
}

/// The newest paid call that returned, of every work: (when, what it was for, as the billing calls it).
fn last_paid_call(root: &Path) -> Option<(u64, String)> {
    let mut best: Option<(u64, String)> = None;
    for (_, dir) in crate::capibara::work_dirs(root) {
        let Ok(text) = std::fs::read_to_string(dir.join(".capikoma").join("ai-spend.jsonl")) else { continue };
        let Some(v) = text.lines().rev().find_map(|l| serde_json::from_str::<Value>(l).ok()) else { continue };
        // (page.py writes `at` in seconds, the server in ms)
        let at = v["at"].as_f64().map_or(0, |a| if a < 1e11 { (a * 1000.0) as u64 } else { a as u64 });
        if best.as_ref().is_none_or(|b| at > b.0) {
            let what = crate::credits::tool_name(v["what"].as_str().unwrap_or("")).to_string();
            best = Some((at, what));
        }
    }
    best
}

/// The model keys this server's paid AI calls with: (what it's for, whether it's there). Never the key.
fn keys(app: &App) -> Vec<(&'static str, bool)> {
    let c = &app.cfg;
    let has = |env: &str, file: &Path| crate::config::read_secret(env, file).is_some();
    vec![
        ("DeepSeek (traducción y Capibot)", has("DEEPSEEK_API_KEY", &c.translate.deepseek_key_file)),
        ("Anthropic (Sonnet y revisiones)", has("ANTHROPIC_API_KEY", &c.ai.key_file)),
        ("OpenRouter (Relleno generativo)", has("CAPIKOMA_OPENROUTER_FILL_KEY", &c.root.join(".openrouter_fill_key"))),
    ]
}

/// The version of the app this server was built with (native/app/VERSION: what a deploy ships).
pub fn version() -> &'static str {
    include_str!("../native/app/VERSION").trim()
}

fn started() -> u64 {
    static T: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *T.get_or_init(now_ms)
}

/// Called once as the server starts: its uptime counts from here.
pub fn mark_start() {
    started();
}

/// The whole report: `ok` false with `problems` (each a plain sentence) when something needs the operator; `warnings`
/// are worth a look and don't stop anything.
pub fn report(app: &App) -> Value {
    let now = now_ms();
    let (mut problems, mut warnings) = (vec![], vec![]);
    // ---- disk
    let disk = match disk_free(&app.cfg.root) {
        Some((free, total)) => {
            let gb = free / GB;
            let level = disk_level(free);
            match level {
                Disk::Stop => problems.push(format!("Quedan {gb} GB libres en el disco: las subidas y los trabajos de pago están detenidos hasta liberar espacio (mínimo 15 GB).")),
                Disk::Warn => warnings.push(format!("Quedan {gb} GB libres en el disco (aviso bajo 40 GB; bajo 15 GB se detienen las subidas y los trabajos de pago).")),
                Disk::Ok => {}
            }
            json!({"free_gb": gb, "total_gb": total / GB, "level": match level { Disk::Ok => "ok", Disk::Warn => "warn", Disk::Stop => "stop" }})
        }
        None => {
            warnings.push("No se pudo medir el espacio libre del disco.".into());
            json!({"level": "unknown"})
        }
    };
    // ---- the queue
    let (queue, wrong) = queue_part(&app.queue.list(), now);
    problems.extend(wrong.iter().filter(|w| !w.starts_with("Fallaron")).cloned());
    warnings.extend(wrong.into_iter().filter(|w| w.starts_with("Fallaron")));
    // ---- the PCs with a GPU, and what waits for one
    let (pcs, browsers, busy) = app.gpu.connected(None);
    let waiting = crate::gpu::waiting_cached(&app.cfg.root);
    let upscales = app.gpu.waiting_upscales(None).len();
    if pcs + browsers == 0 && (!waiting.is_empty() || upscales > 0) {
        warnings.push(format!("No hay ninguna PC con GPU conectada y hay trabajo esperando una ({} páginas por limpiar con Manga LaMa, {upscales} por escalar).", waiting.len()));
    }
    let gpu = json!({"pcs": pcs, "browsers": browsers, "busy": busy, "pages_waiting": waiting.len(), "upscales_waiting": upscales});
    // ---- the top-ups from Capibara
    let (recargas, wrong) = recargas_part(app.capibara.configured(), &app.capibara.recargas_read(), now.saturating_sub(started()), now);
    problems.extend(wrong);
    // ---- the model keys
    let keys = keys(app);
    if app.cfg.paid_ai {
        for (name, there) in &keys {
            if !there {
                problems.push(format!("Falta la clave de {name}: lo que la usa falla al empezar."));
            }
        }
    }
    let last = last_paid_call(&app.cfg.root);
    let models = json!({
        "paid_ai": app.cfg.paid_ai,
        "keys": keys.iter().map(|(n, t)| json!({"name": n, "present": t})).collect::<Vec<_>>(),
        "last_call_at": last.as_ref().map(|l| l.0),
        "last_call": last.as_ref().map(|l| l.1.clone()),
    });
    json!({
        "ok": problems.is_empty(),
        "problems": problems,
        "warnings": warnings,
        "at": now,
        "version": version(),
        "commit": std::env::var("SOURCE_COMMIT").ok().filter(|c| !c.is_empty()).map(|c| c.chars().take(8).collect::<String>()),
        "started": started(),
        "disk": disk,
        // (the works' bucket, bucket.rs: what it holds and what of it is off the disk; null with none configured)
        "bucket": app.bucket.as_ref().map(|b| b.status()),
        "queue": queue,
        "gpu": gpu,
        "recargas": recargas,
        "models": models,
    })
}

/// `GET /api/health`: the report, for the operators.
pub(crate) async fn health(State(app): State<Arc<App>>, admin: Admin) -> Result<Json<Value>, ApiError> {
    if !admin.0 {
        return Err(err(StatusCode::FORBIDDEN, "Solo los operadores de Capikoma ven el estado del servidor."));
    }
    let app2 = app.clone();
    let v = tokio::task::spawn_blocking(move || report(&app2)).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(v))
}

/// `GET /healthz`: up. Nothing else, for anyone.
pub(crate) async fn healthz() -> Json<Value> {
    Json(json!({"ok": true}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::{Job, State as JobState};

    fn job(id: u64, state: JobState, created: u64, started: u64, ended: u64) -> Job {
        Job { id, project: "w".into(), chapter: "c1".into(), page: "p1".into(), steps: vec![], current: 0, state, log: String::new(), warnings: vec![], error: None, said: false, by: "ana".into(), wallet: None, payer: String::new(), created, started, ended, gpu: None }
    }

    #[test]
    fn the_disk_warns_under_40_and_stops_under_15() {
        assert_eq!(disk_level(100 * GB), Disk::Ok);
        assert_eq!(disk_level(40 * GB), Disk::Ok);
        assert_eq!(disk_level(40 * GB - 1), Disk::Warn);
        assert_eq!(disk_level(15 * GB), Disk::Warn);
        assert_eq!(disk_level(15 * GB - 1), Disk::Stop);
        let (free, total) = disk_free(Path::new("/")).unwrap();
        assert!(free > 0 && total >= free, "the real disk is measured: {free} of {total}");
    }

    #[test]
    fn the_queue_says_what_is_stuck_waiting_or_failing() {
        let now = 300 * 60_000;
        let (v, wrong) = queue_part(&[job(1, JobState::Running, 0, now - 60_000, 0), job(2, JobState::Queued, now - 20 * 60_000, 0, 0), job(3, JobState::Done, 0, 0, now)], now);
        assert_eq!((v["queued"].as_u64(), v["running"].as_u64()), (Some(1), Some(1)));
        assert!(wrong.is_empty(), "a job runs: the one waiting has its turn: {wrong:?}");
        let (v, wrong) = queue_part(&[job(1, JobState::Running, 0, now - 31 * 60_000, 0)], now);
        assert_eq!(v["stuck"][0]["minutes"], 31);
        assert_eq!(wrong, vec!["Hay 1 trabajo corriendo hace más de 30 minutos.".to_string()]);
        let (_, wrong) = queue_part(&[job(2, JobState::Queued, now - 12 * 60_000, 0, 0)], now);
        assert_eq!(wrong, vec!["La cola no avanza: hay trabajos esperando hace 12 minutos y ninguno corre.".to_string()]);
        let failed: Vec<Job> = (0..5).map(|i| job(i, JobState::Failed, 0, 0, now - 60_000)).chain([job(9, JobState::Failed, 0, 0, now - 2 * 3_600_000)]).collect();
        let (v, wrong) = queue_part(&failed, now);
        assert_eq!(v["failed_recent"], 5);
        assert_eq!(wrong, vec!["Fallaron 5 trabajos en la última hora.".to_string()]);
    }

    #[test]
    fn the_top_ups_late_or_never_read_are_said() {
        use crate::capibara::RecargasRead;
        let now = 60 * 60_000;
        let read = |ok_at: u64, error: &str| RecargasRead { tried_at: now, ok_at, error: error.into() };
        assert!(recargas_part(false, &read(0, ""), now, now).1.is_empty(), "no Capibara here: nothing to read");
        assert!(recargas_part(true, &read(now - 40_000, ""), now, now).1.is_empty());
        assert!(recargas_part(true, &read(0, ""), 60_000, now).1.is_empty(), "the server just started");
        let late = recargas_part(true, &read(now - 7 * 60_000, "Capibara Traductor no responde"), now, now).1;
        assert_eq!(late, vec!["Las recargas de Capibara Traductor no se leen hace 7 minutos (Capibara Traductor no responde): el saldo de los scans no se actualiza.".to_string()]);
        let never = recargas_part(true, &read(0, ""), 6 * 60_000, now).1;
        assert!(never[0].contains("desde que arrancó el servidor"), "{never:?}");
    }

    #[test]
    fn the_version_is_the_apps() {
        let v = version();
        assert_eq!(v.split('.').count(), 3, "{v}");
        assert!(v.split('.').all(|n| n.parse::<u32>().is_ok()), "{v}");
    }
}
