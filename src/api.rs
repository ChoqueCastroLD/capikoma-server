//! HTTP API and the embedded web UI. Pages are addressed with `?p=<project>&ch=<chapter>&pg=<page>`.

use crate::jobs::{downstream, Step};
use crate::library::{self, Page};
use crate::store::{Note, NoteStatus, Review};
use crate::{App, Event};
use axum::body::Body;
use axum::extract::{Path, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch, post, put};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

pub(crate) type S = State<Arc<App>>;
pub(crate) type R<T = Json<Value>> = Result<T, ApiError>;

pub struct ApiError(pub StatusCode, pub String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "error": self.1 }))).into_response()
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        ApiError(StatusCode::BAD_REQUEST, format!("{e:#}"))
    }
}

pub(crate) fn err(code: StatusCode, msg: impl Into<String>) -> ApiError {
    ApiError(code, msg.into())
}

/// The landing's own files (its icon and its typeface): the web app in web/ is off, nothing of it is served.
#[derive(rust_embed::RustEmbed)]
#[folder = "site/"]
struct Assets;

/// Session token = SHA-256(secret key, password). The key is random, kept in `<state>/session.key`, so a session
/// outlives restarts; changing the password or deleting the key file logs every browser out.
pub fn session_token(state: &std::path::Path, password: &str) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};
    let file = state.join("session.key");
    let key = match std::fs::read_to_string(&file) {
        Ok(k) if k.trim().len() >= 32 => k.trim().to_string(),
        _ => {
            let mut b = [0u8; 32];
            getrandom::getrandom(&mut b).map_err(|e| anyhow::anyhow!("OS random generator: {e}"))?;
            let k = hex(&b);
            std::fs::write(&file, &k)?;
            k
        }
    };
    let mut h = Sha256::new();
    h.update(key.as_bytes());
    h.update([0]);
    h.update(password.as_bytes());
    Ok(hex(&h.finalize()))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub fn router(app: Arc<App>) -> Router {
    let api = Router::new()
        .route("/api/config", get(config))
        .route("/api/projects", get(projects).post(create_project))
        .route("/api/avatar/{id}", get(avatar))
        .route("/api/chapter/import", post(import_chapter))
        .route("/api/koma", get(koma_export))
        .route("/api/koma/stamp", get(koma_stamp))
        .route("/api/local/check", get(crate::localbun::check))
        .route("/api/koma/moved", post(koma_moved))
        .route("/api/koma/scan", post(koma_scan))
        .route("/api/koma/import", post(koma_import).layer(axum::extract::DefaultBodyLimit::disable()))
        .route("/api/chapter/page", put(import_page).layer(axum::extract::DefaultBodyLimit::max(KIT_MAX)))
        .route("/api/chapter/raw_as_is", post(chapter_raw_as_is))
        .route("/api/chapter/delete", post(delete_chapter))
        .route("/api/chapter/rename", post(rename_chapter))
        .route("/api/chapter/order", put(chapter_order))
        .route("/api/page/delete", post(delete_page))
        .route("/api/page/clear", post(page_clear))
        .route("/api/project", get(project))
        .route("/api/project/rules", get(get_rules).put(put_rules))
        .route("/api/chapter/translate", get(crate::agentapi::translate::app_get).post(crate::agentapi::translate::app_post))
        .route("/api/chapter/translate/price", get(crate::agentapi::translate::app_price))
        .route("/api/chapter/translate/stop", post(crate::agentapi::translate::app_stop))
        .route("/api/translate/suggestions", get(crate::agentapi::translate::suggestions_get).post(crate::agentapi::translate::suggestions_post))
        .route("/api/scans", get(crate::capibara::scans))
        .route("/api/project/fonts", get(get_project_fonts).put(put_project_fonts))
        .route("/api/project/work-fonts", get(get_work_fonts))
        .route("/api/chapter", get(chapter))
        .route("/api/page", get(page))
        .route("/api/edit", post(edit))
        .route("/api/page/ops", get(ops_get).post(ops_post).layer(axum::extract::DefaultBodyLimit::max(crate::liveops::POST_MAX)))
        .route("/api/run", post(run))
        .route("/api/run-chapter", post(run_chapter))
        .route("/api/jobs", get(jobs))
        .route("/api/jobs/clear", post(jobs_clear))
        .route("/api/jobs/{id}", get(job_get))
        .route("/api/jobs/{id}/cancel", post(job_cancel))
        .route("/api/jobs/{id}/retry", post(job_retry))
        .route("/api/events", get(events))
        .route("/api/notes", get(notes).post(add_note))
        .route("/api/notes/{id}", patch(edit_note).delete(delete_note))
        .route("/api/review", post(review))
        .route("/api/history", get(history))
        .route("/api/history/item", get(history_item))
        .route("/api/history/restore", post(history_restore))
        .route("/api/ai/status", get(ai_status))
        .route("/api/credits", post(credits_grant))
        .route("/api/prompts", get(crate::prompts::get).put(crate::prompts::put))
        .route("/api/prompts/test", post(crate::prompts::test))
        .route("/api/billing", get(billing))
        .route("/api/credits/all", get(credits_all))
        .route("/api/page/raw", get(page_raw).put(page_raw_put).layer(axum::extract::DefaultBodyLimit::max(KIT_MAX)))
        .route("/api/page/export", get(page_export))
        .route("/api/chapter/optimize", get(chapter_optimized).post(chapter_optimize))
        .route("/api/page/mask", get(page_mask_get).put(page_mask_put))
        // a page's upscale is 10 to 30 MB as PNG
        .route("/api/agent-tokens", get(agent_tokens).post(agent_token_new))
        .route("/api/agent-tokens/{id}", axum::routing::delete(agent_token_revoke).patch(agent_token_edit))
        .route("/api/agent-live", get(crate::agentapi::live_get).post(crate::agentapi::live_control))
        .route("/api/agent-shot", get(crate::agentapi::shot_get))
        .route("/api/agent-ask", post(crate::agentapi::ask::app_answer))
        .route("/api/capibot", get(crate::capibot::status).post(crate::capibot::start))
        .route("/api/capibot/stop", post(crate::capibot::stop))
        .route("/api/capibot/chat", get(crate::capibot::chat_get).post(crate::capibot::chat_post))
        .route("/api/capibot/memory", get(crate::capibot::memory_get).post(crate::capibot::memory_post).delete(crate::capibot::memory_delete))
        .route("/api/agent/turn", post(agent_turn).layer(axum::extract::DefaultBodyLimit::max(KIT_MAX)))
        .route("/api/agent/tool", post(agent_tool))
        .route("/api/page/clean", post(page_clean).layer(axum::extract::DefaultBodyLimit::max(KIT_MAX)))
        .route("/api/page/genfill", get(crate::genfill::info).post(crate::genfill::generate).layer(axum::extract::DefaultBodyLimit::max(KIT_MAX)))
        .route("/api/page/regen", get(crate::regen::info).post(crate::regen::generate).layer(axum::extract::DefaultBodyLimit::max(KIT_MAX)))
        .route("/api/page/regen/run", get(crate::regen::run))
        .route("/api/page/base", post(page_base).layer(axum::extract::DefaultBodyLimit::max(KIT_MAX)))
        .route("/api/page/redrawn", post(page_redrawn).layer(axum::extract::DefaultBodyLimit::max(KIT_MAX)))
        .route("/api/ai/start", post(ai_start))
        .route("/api/gpu/next", get(gpu_next))
        .route("/api/page/real-size", get(page_real_size))
        .route("/api/page/font-find", post(page_font_find))
        .route("/api/gpu/upscale/{id}", post(gpu_upscale).layer(axum::extract::DefaultBodyLimit::max(KIT_MAX)))
        .route("/api/gpu/release", post(gpu_release))
        .route("/api/gpu/beat", post(gpu_beat))
        .route("/api/gpu/bye", post(gpu_bye))
        .route("/api/gpu/claim", post(gpu_claim))
        .route("/api/gpu/crop", get(gpu_crop))
        .route("/api/gpu/status", get(gpu_status))
        .route("/api/gpu/bench", post(gpu_bench).get(gpu_bench_list))
        .route("/api/gpu/tokens", get(gpu_tokens).post(gpu_token_new))
        .route("/api/gpu/tokens/{id}", axum::routing::delete(gpu_token_revoke))
        .route("/api/fonts", get(fonts))
        .route("/api/health", get(crate::health::health))
        .route("/fonts/{*path}", get(font_file))
        .route("/api/kit", get(kit_get).post(kit_put).layer(axum::extract::DefaultBodyLimit::max(KIT_MAX)))
        .route("/img", get(img))
        // a work's settings, its chapters' scripts, the font library, the agents at work (projectcfg.rs)
        .merge(crate::projectcfg::router())
        // organizing a work's folders, chapters and the work itself (organize.rs)
        .merge(crate::organize::router())
        .merge(crate::publish::router())
        // who is where and what waits (presence.rs)
        .merge(crate::presence::router())
        // usage data: the owners' summary (telemetry.rs)
        .merge(crate::telemetry::router())
        .layer(middleware::from_fn_with_state(app.clone(), auth));
    let base = app.cfg.base_path.clone();
    let moved = app.clone();
    let inner = Router::new()
        .route("/api/login", post(login))
        .route("/healthz", get(crate::health::healthz))
        // (the Bun server in front, after it changed something this server keeps a copy of)
        .route("/internal/changed", post(changed))
        .route("/internal/view", get(internal_view))
        .route("/api/me/photo", get(photo_get).post(photo_set).delete(photo_delete).layer(axum::extract::DefaultBodyLimit::max(PHOTO_MAX + 1024)))
        // the way in: the code by mail, through Capibara (capibara.rs), and the session's check; an app too old for this
        // server is told to update there, and so is 3.50.0 on the routes it signs in by (appver.rs)
        .merge(
            Router::new()
                .route("/api/auth/me", get(auth_me))
                .layer(middleware::from_fn(crate::appver::gate)),
        )
        .route("/api/auth/email", post(crate::appver::old_sign_in))
        .route("/api/auth/email/verify", post(crate::appver::old_sign_in))
        // the agent API: its own token, never a session (agentapi.rs)
        .merge(crate::agentapi::router(app.clone()))
        // the paid AI for Capikoma on a person's PC: their session as the model's key (aiproxy.rs)
        .route("/ai/v1/{provider}/{*path}", post(crate::aiproxy::proxy).layer(axum::extract::DefaultBodyLimit::max(64 << 20)))
        // usage data: sent by any session or a worker's token (telemetry.rs)
        .merge(crate::telemetry::open_router())
        .merge(api)
        .fallback(get(asset))
        // a chapter that left the disk brought back before anything reads it (bucket.rs)
        .layer(middleware::from_fn_with_state(app.clone(), crate::bucket::layer))
        .layer(middleware::from_fn(isolate))
        // (Capikoma on a PC: the person's account, scans, groups and balance are the official server's)
        .layer(middleware::from_fn(crate::aiproxy::account_proxy))
        .with_state(app);
    // Strip the prefix by hand: `nest` would not match `/prefix/` itself.
    Router::new().fallback(move |mut req: Request| {
        let inner = inner.clone();
        let base = base.clone();
        let moved = moved.clone();
        async move {
            use tower::ServiceExt;
            if let Some(to) = old_base_redirect(&moved, &req) {
                return to;
            }
            let uri = req.uri();
            let Some(rest) = uri.path().strip_prefix(base.as_str()).filter(|r| r.is_empty() || r.starts_with('/')) else {
                return StatusCode::NOT_FOUND.into_response();
            };
            let pq = format!("{}{}", if rest.is_empty() { "/" } else { rest }, uri.query().map(|q| format!("?{q}")).unwrap_or_default());
            let mut parts = uri.clone().into_parts();
            parts.path_and_query = pq.parse().ok();
            *req.uri_mut() = axum::http::Uri::from_parts(parts).unwrap_or_default();
            inner.oneshot(req).await.into_response()
        }
    })
}

/// Where the app was served before it was renamed: its links (people's bookmarks, agents' page links, PCs' worker
/// settings) answer 308 to the same path below the base path.
const OLD_BASE: &str = "/visoria";

fn old_base_redirect(app: &App, req: &Request) -> Option<Response> {
    let base = app.cfg.base_path.as_str();
    let uri = req.uri();
    let rest = uri.path().strip_prefix(OLD_BASE).filter(|r| base != OLD_BASE && (r.is_empty() || r.starts_with('/')))?;
    let to = format!("{base}{}{}", if rest.is_empty() { "/" } else { rest }, uri.query().map(|q| format!("?{q}")).unwrap_or_default());
    let mut res = axum::response::Redirect::permanent(&to).into_response();
    // one-time: remove after 2026-11-11. The sign-in cookies were set on the old path (the password's under the old
    // name too): a valid one is set again on the base path and the old one cleared.
    let h = req.headers();
    let attrs = cookie_attrs(app, h);
    let old = attrs.replacen(&format!("Path={base}/"), &format!("Path={OLD_BASE}/"), 1);
    let mut set = vec![];
    if !app.token.is_empty() && cookie(h, "visoria").is_some_and(|v| ct_eq(v.as_bytes(), app.token.as_bytes())) {
        set.push(format!("capikoma={}; {attrs}; Max-Age=2592000", app.token));
        set.push(format!("visoria=; {old}; Max-Age=0"));
    }
    if let Some(t) = cookie(h, "vs_session").filter(|t| app.accounts.by_token(t).is_some()) {
        set.push(format!("vs_session={t}; {attrs}; Max-Age={}", crate::accounts::SESSION_DAYS * 86_400));
        set.push(format!("vs_session=; {old}; Max-Age=0"));
    }
    if !set.is_empty() {
        tracing::info!("one-time: carried the sign-in cookies of {OLD_BASE}/ over to {base}/");
    }
    for c in set {
        res.headers_mut().append(header::SET_COOKIE, c.parse().unwrap());
    }
    Some(res)
}

// ---- auth ----

/// Who is asking: the name that signs their jobs and history, and whether it's the shared password (the administrator).
#[derive(Clone)]
pub struct Who(pub String, pub bool);

impl<St: Send + Sync> axum::extract::FromRequestParts<St> for Who {
    type Rejection = std::convert::Infallible;
    async fn from_request_parts(parts: &mut axum::http::request::Parts, _: &St) -> Result<Self, Self::Rejection> {
        Ok(parts.extensions.get::<Who>().cloned().unwrap_or(Who("human".into(), true)))
    }
}

/// One of Capikoma's operators (the administrator's password, or a Capibara id in CAPIKOMA_OPERATORS): the only ones who
/// load credits, which studios buy, and see Telemetría.
#[derive(Clone, Copy, Default)]
pub struct Admin(pub bool);

impl<St: Send + Sync> axum::extract::FromRequestParts<St> for Admin {
    type Rejection = std::convert::Infallible;
    async fn from_request_parts(parts: &mut axum::http::request::Parts, _: &St) -> Result<Self, Self::Rejection> {
        Ok(parts.extensions.get::<Admin>().copied().unwrap_or_default())
    }
}

/// What the caller may reach, from Capibara (capibara.rs): everything for the password; a person, the works of the scans
/// where they can work, of which `here` are those of the scan they're on (what the lists show).
#[derive(Clone, Default)]
pub struct Access {
    /// The account asking, for what it makes (a new work goes in `scan`, the scan it's on).
    pub user: Option<u64>,
    pub only: Option<Arc<std::collections::HashSet<String>>>,
    pub here: Option<Arc<std::collections::HashSet<String>>>,
    pub scan: Option<i64>,
}

impl Access {
    /// A person who may open nothing (no answer about them to work from).
    pub fn nothing(user: u64) -> Access {
        Access { user: Some(user), only: Some(Arc::new(Default::default())), here: Some(Arc::new(Default::default())), scan: None }
    }
    pub fn ok(&self, project: &str) -> bool {
        self.only.as_ref().is_none_or(|s| s.contains(project))
    }
    /// A work to list: of the scan they're on.
    pub fn shown(&self, project: &str) -> bool {
        self.here.as_ref().is_none_or(|s| s.contains(project))
    }
    pub fn check(&self, project: &str) -> Result<(), ApiError> {
        if project.is_empty() || self.ok(project) {
            return Ok(());
        }
        Err(err(StatusCode::FORBIDDEN, "no tienes acceso a esa obra"))
    }
    /// A page key (`project/chapter/page`) of a work it may open.
    pub fn ok_key(&self, key: &str) -> bool {
        self.ok(key.split('/').next().unwrap_or(""))
    }
}

impl<St: Send + Sync> axum::extract::FromRequestParts<St> for Access {
    type Rejection = std::convert::Infallible;
    async fn from_request_parts(parts: &mut axum::http::request::Parts, _: &St) -> Result<Self, Self::Rejection> {
        Ok(parts.extensions.get::<Access>().cloned().unwrap_or_default())
    }
}

/// The work a request names in its query (`p`, or `project` for the job lists).
fn query_project(uri: &axum::http::Uri) -> Vec<String> {
    let Some(q) = uri.query() else { return vec![] };
    let Ok(u) = reqwest::Url::parse(&format!("http://q/?{q}")) else { return vec![] };
    u.query_pairs().filter(|(k, v)| (k == "p" || k == "project") && !v.is_empty()).map(|(_, v)| v.into_owned()).collect()
}

pub(crate) fn session_user(app: &App, h: &HeaderMap) -> Option<crate::accounts::User> {
    cookie(h, "vs_session").and_then(|t| app.accounts.by_token(t))
}

/// A work it may not open, named in the query: refused here for every route (the ones that name a work in their body or
/// list several check it themselves).
fn query_refused(access: &Access, who: &str, uri: &axum::http::Uri) -> Option<Response> {
    let bad = query_project(uri).into_iter().find(|p| !access.ok(p))?;
    tracing::info!("{who} asked for {bad} without access");
    Some(err(StatusCode::FORBIDDEN, "no tienes acceso a esa obra").into_response())
}

/// Why a GPU token made before the accounts is refused.
pub(crate) const OLD_TOKEN: &str = "Este token de GPU es de antes de las cuentas y no es de ningún scan. Entra en Capikoma con tu cuenta en esa PC: hace uno nuevo solo.";

/// The work of the page a request of `worker` names in its query when that worker holds a task on that very page now
/// (an upscale's result is let in by `gpu_upscale`).
fn held_work(app: &App, worker: &str, uri: &axum::http::Uri) -> Option<String> {
    let u = reqwest::Url::parse(&format!("http://q/?{}", uri.query()?)).ok()?;
    let get = |name: &str| u.query_pairs().find(|(k, _)| k == name).map(|(_, v)| v.into_owned());
    let k = (get("p")?, get("ch")?, get("pg")?);
    app.gpu.holds(worker, &k).then_some(k.0)
}

/// The person a worker's token belongs to: a work is what they may open. `human` (the password's): every work.
async fn worker_access(app: &App, name: &str) -> Access {
    let Some(by) = app.gpu.token_owner(name) else { return Access::nothing(0) };
    if by.0 == "human" && by.1.is_none() {
        return Access::default();
    }
    let u = match by.1 {
        Some(id) => app.accounts.list().into_iter().find(|u| u.id == id),
        None => app.accounts.list().into_iter().find(|u| u.handle() == by.0),
    };
    let Some(u) = u else { return Access::nothing(0) };
    match app.capibara.standing(u.id).await {
        crate::capibara::Standing::Known(k) => app.capibara.access_of(u.id, &k),
        _ => Access::nothing(u.id),
    }
}

async fn auth(State(app): S, mut req: Request, next: Next) -> Response {
    let open = app.token.is_empty() && !app.capibara.configured();
    if open || (!app.token.is_empty() && cookie(req.headers(), "capikoma").is_some_and(|v| ct_eq(v.as_bytes(), app.token.as_bytes()))) {
        req.extensions_mut().insert(Who("human".into(), true));
        req.extensions_mut().insert(Admin(true));
        return next.run(req).await;
    }
    // a GPU worker (worker/): its token opens only what its work needs, of the works its person may open
    if let Some(t) = req.headers().get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")) {
        let Some(name) = app.gpu.check_token(t.trim()) else {
            return err(StatusCode::UNAUTHORIZED, "token de GPU inválido o revocado").into_response();
        };
        if !worker_path(req.uri().path()) {
            return err(StatusCode::FORBIDDEN, "un token de GPU solo sirve para el trabajo de GPU").into_response();
        }
        // (a token from before the accounts, made with the operators' password: it was bound to nobody's scans)
        if app.capibara.configured() && app.gpu.token_owner(&name).is_some_and(|(by, user)| by == "human" && user.is_none()) {
            return err(StatusCode::FORBIDDEN, OLD_TOKEN).into_response();
        }
        let mut access = worker_access(&app, &name).await;
        // a PC of the community reaches the page it works on, and only that one
        if let Some(p) = held_work(&app, &format!("gpu:{name}"), req.uri()) {
            access = Access { only: Some(Arc::new([p].into_iter().collect())), here: None, ..access };
        }
        if let Some(r) = query_refused(&access, &name, req.uri()) {
            return r;
        }
        req.extensions_mut().insert(Who(format!("gpu:{name}"), false));
        req.extensions_mut().insert(access);
        return next.run(req).await;
    }
    if let Some(u) = session_user(&app, req.headers()) {
        use crate::capibara::Standing;
        let access = match app.capibara.standing(u.id).await {
            // (Capibara ended the session, or there's none behind this one: back to sign-in)
            Standing::Gone => {
                app.accounts.sign_out_all(u.id).await;
                return err(StatusCode::UNAUTHORIZED, "login required").into_response();
            }
            Standing::Unknown => return err(StatusCode::SERVICE_UNAVAILABLE, crate::capibara::CANT_CHECK).into_response(),
            Standing::Known(k) => app.capibara.access_of(u.id, &k),
        };
        if let Some(r) = query_refused(&access, &u.handle(), req.uri()) {
            return r;
        }
        let operator = app.capibara.is_operator(u.capibara_id);
        req.extensions_mut().insert(Who(u.handle(), false));
        req.extensions_mut().insert(access);
        req.extensions_mut().insert(Admin(operator));
        return next.run(req).await;
    }
    err(StatusCode::UNAUTHORIZED, "login required").into_response()
}

/// The security headers of every response, and cross-origin isolation (COOP + COEP): the page may then use SharedArrayBuffer, so Capishot
/// runs its threads build instead of the single-threaded fallback. Everything Capikoma loads is same-origin (R2
/// uploads are CORS requests, which isolation allows).
/// The requests being answered, by number: (method and path, since when). A request a guard drops is out.
static IN_FLIGHT: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<u64, (String, std::time::Instant)>>> =
    std::sync::LazyLock::new(Default::default);
/// A request this long still unanswered is said in the log, every SLOW_SAID_S while it lasts.
const SLOW_SAID_S: u64 = 30;

struct InFlight(u64);

impl Drop for InFlight {
    fn drop(&mut self) {
        if let Ok(mut m) = IN_FLIGHT.lock() {
            m.remove(&self.0);
        }
    }
}

/// Each request kept in IN_FLIGHT while it is answered, and a thread of its own (no tokio worker: they are what hangs)
/// saying the slow ones: 2026-11-30 09:36 the server answered nothing for 90 s, start.sh restarted it, and nothing said
/// which request held what (an agent's GET page waited past 120 s).
fn in_flight(what: String) -> InFlight {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    static WATCH: std::sync::Once = std::sync::Once::new();
    WATCH.call_once(|| {
        std::thread::spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(10));
            let slow: Vec<(String, u64)> = match IN_FLIGHT.lock() {
                Ok(m) => m.values().map(|(w, t)| (w.clone(), t.elapsed().as_secs())).filter(|(_, s)| *s >= SLOW_SAID_S).collect(),
                Err(_) => continue,
            };
            // (once each SLOW_SAID_S of its wait: the 10 s ticks in between say nothing new)
            for (w, s) in slow.iter().filter(|(_, s)| s % SLOW_SAID_S < 10) {
                eprintln!("slow request: {w} unanswered for {s} s ({} in flight)", slow.len());
            }
        });
    });
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Ok(mut m) = IN_FLIGHT.lock() {
        m.insert(id, (what, std::time::Instant::now()));
    }
    InFlight(id)
}

async fn isolate(req: Request, next: Next) -> Response {
    // (an event stream and the waits stay open by design: never slow)
    let p = req.uri().path();
    let waits = ["/events", "/gpu/next", "/chapter/wait", "/preguntar"].iter().any(|w| p.ends_with(w));
    let _flight = (!waits).then(|| in_flight(format!("{} {}", req.method(), p)));
    let https = req.headers().get("x-forwarded-proto").and_then(|v| v.to_str().ok()).is_some_and(|v| v.eq_ignore_ascii_case("https"));
    let mut res = next.run(req).await;
    let h = res.headers_mut();
    // (nothing of Capikoma is framed by another site, no answer is read as another type than it says, an address with
    // a work's name in it isn't told to other sites, and a browser that came by https stays on it)
    h.insert("x-content-type-options", axum::http::HeaderValue::from_static("nosniff"));
    h.insert("x-frame-options", axum::http::HeaderValue::from_static("DENY"));
    h.insert("referrer-policy", axum::http::HeaderValue::from_static("strict-origin-when-cross-origin"));
    if https {
        h.insert("strict-transport-security", axum::http::HeaderValue::from_static("max-age=31536000"));
    }
    h.insert("cross-origin-opener-policy", axum::http::HeaderValue::from_static("same-origin"));
    h.insert("cross-origin-embedder-policy", axum::http::HeaderValue::from_static("require-corp"));
    h.insert("cross-origin-resource-policy", axum::http::HeaderValue::from_static("same-origin"));
    res
}

/// What a GPU worker's token may reach: its tray, the pictures it works on and the way back.
fn worker_path(path: &str) -> bool {
    ["/api/gpu/next", "/api/gpu/release", "/api/gpu/beat", "/api/gpu/crop", "/api/gpu/bench", "/api/page/raw", "/api/page/redrawn", "/img"].contains(&path) || path.starts_with("/api/gpu/upscale/")
}

pub(crate) fn cookie<'a>(h: &'a HeaderMap, name: &str) -> Option<&'a str> {
    h.get_all(header::COOKIE).iter().filter_map(|v| v.to_str().ok()).flat_map(|v| v.split(';')).find_map(|kv| {
        let (k, v) = kv.trim().split_once('=')?;
        (k == name).then_some(v)
    })
}

pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[derive(Deserialize)]
struct Login {
    password: String,
}

/// Login attempts go one at a time and a wrong one costs a second, so guessing is hopelessly slow.
static LOGIN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn cookie_attrs(app: &App, h: &HeaderMap) -> String {
    let https = h.get("x-forwarded-proto").and_then(|v| v.to_str().ok()).is_some_and(|v| v.eq_ignore_ascii_case("https"));
    format!("Path={}/; HttpOnly; SameSite=Strict{}", app.cfg.base_path, if https { "; Secure" } else { "" })
}

async fn login(State(app): S, h: HeaderMap, Json(l): Json<Login>) -> Response {
    if app.token.is_empty() {
        return Json(json!({"ok": true})).into_response();
    }
    let _turn = LOGIN.lock().await;
    if !ct_eq(l.password.as_bytes(), app.cfg.password.as_bytes()) {
        tokio::time::sleep(std::time::Duration::from_millis(1000)).await;
        tracing::warn!("wrong password from {}", h.get("x-forwarded-for").and_then(|v| v.to_str().ok()).unwrap_or("?"));
        return err(StatusCode::UNAUTHORIZED, "wrong password").into_response();
    }
    let c = format!("capikoma={}; {}; Max-Age=2592000", app.token, cookie_attrs(&app, &h));
    ([(header::SET_COOKIE, c)], Json(json!({"ok": true}))).into_response()
}

/// `GET /internal/view?user=` (the Bun server's routes, with the key): where the person stands, asking Capibara when it's
/// time, and their view (scans, the one they're on, balances) as `api/scans` tells it. A person Capibara let go is
/// signed out everywhere (`gone`).
async fn internal_view(State(app): S, h: HeaderMap, Query(q): Query<std::collections::HashMap<String, String>>) -> Response {
    let key = std::env::var("CAPIKOMA_INTERNAL_KEY").unwrap_or_default();
    if key.is_empty() || !h.get("x-capikoma-internal").is_some_and(|v| ct_eq(v.as_bytes(), key.as_bytes())) {
        return err(StatusCode::FORBIDDEN, "solo para el servidor").into_response();
    }
    let user: u64 = q.get("user").and_then(|u| u.parse().ok()).unwrap_or(0);
    use crate::capibara::Standing;
    match app.capibara.standing(user).await {
        Standing::Gone => {
            app.accounts.sign_out_all(user).await;
            Json(json!({"standing": "gone"})).into_response()
        }
        Standing::Unknown => Json(json!({"standing": "unknown"})).into_response(),
        Standing::Known(_) => Json(json!({"standing": "known", "view": app.capibara.view(user, &wallet_left(&app))})).into_response(),
    }
}

/// `POST /internal/changed` `{"what": "accounts"}` (or `"signed-in"` with `user` and `email`): the Bun server changed what
/// this server keeps a copy of (a route it answers itself): read again. Only with the key both were started with.
async fn changed(State(app): S, h: HeaderMap, Json(b): Json<Value>) -> Response {
    let key = std::env::var("CAPIKOMA_INTERNAL_KEY").unwrap_or_default();
    if key.is_empty() || !h.get("x-capikoma-internal").is_some_and(|v| ct_eq(v.as_bytes(), key.as_bytes())) {
        return err(StatusCode::FORBIDDEN, "solo para el servidor").into_response();
    }
    match b["what"].as_str() {
        Some("accounts") => match app.accounts.reload().await {
            Ok(()) => Json(json!({"ok": true})).into_response(),
            Err(e) => err(StatusCode::BAD_GATEWAY, e.to_string()).into_response(),
        },
        // (the Groups or a person's scan changed by the Bun server's routes)
        Some("groups") => match app.capibara.groups.reload().await {
            Ok(()) => Json(json!({"ok": true})).into_response(),
            Err(e) => err(StatusCode::BAD_GATEWAY, e.to_string()).into_response(),
        },
        Some("links") => match app.capibara.links_changed().await {
            Ok(()) => Json(json!({"ok": true})).into_response(),
            Err(e) => err(StatusCode::BAD_GATEWAY, e.to_string()).into_response(),
        },
        // (Salir en todos los equipos, answered by the Bun server: the accounts and the links read again)
        Some("signed-out") => {
            let done = async {
                app.accounts.reload().await?;
                app.capibara.links_changed().await
            };
            match done.await {
                Ok(()) => Json(json!({"ok": true})).into_response(),
                Err(e) => err(StatusCode::BAD_GATEWAY, e.to_string()).into_response(),
            }
        }
        // (a sign-in the Bun server answered: what it changed read again, then what `verify` does after its own)
        Some("signed-in") => {
            let user = b["user"].as_u64().unwrap_or(0);
            let done = async {
                app.accounts.reload().await?;
                app.capibara.signed_in_elsewhere(user, b["own"] == true).await
            };
            match done.await {
                Ok(()) => Json(json!({"ok": true})).into_response(),
                Err(e) => err(StatusCode::BAD_GATEWAY, e.to_string()).into_response(),
            }
        }
        _ => err(StatusCode::BAD_REQUEST, "what changed?").into_response(),
    }
}

// ---- the account's photo ----

/// What a photo may weigh coming in.
const PHOTO_MAX: usize = 8 << 20;
/// Its side, saved.
const PHOTO_SIDE: u32 = 256;

/// The photo as it is kept: read as what it says it is (PNG, JPEG or WebP, within limits a small body can't get around),
/// its centre square at 256x256, as a PNG. Nothing of the file but its pixels stays. -> the error, said for the person.
fn photo_png(body: &[u8]) -> Result<Vec<u8>, &'static str> {
    use image::{ImageFormat, ImageReader, Limits};
    if body.len() > PHOTO_MAX {
        return Err("la foto pesa más de 8 MB");
    }
    let format = image::guess_format(body).map_err(|_| "la foto debe ser PNG, JPEG o WebP")?;
    if !matches!(format, ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP) {
        return Err("la foto debe ser PNG, JPEG o WebP");
    }
    let mut reader = ImageReader::with_format(std::io::Cursor::new(body), format);
    let mut limits = Limits::default();
    limits.max_image_width = Some(12_000);
    limits.max_image_height = Some(12_000);
    limits.max_alloc = Some(512 << 20);
    reader.limits(limits);
    let img = reader.decode().map_err(|_| "esa imagen no se puede leer")?;
    let side = img.width().min(img.height());
    if side == 0 {
        return Err("esa imagen no se puede leer");
    }
    let square = img.crop_imm((img.width() - side) / 2, (img.height() - side) / 2, side, side);
    let small = square.resize_exact(PHOTO_SIDE, PHOTO_SIDE, image::imageops::FilterType::Lanczos3).to_rgba8();
    let mut out = std::io::Cursor::new(vec![]);
    small.write_to(&mut out, ImageFormat::Png).map_err(|_| "esa imagen no se puede leer")?;
    Ok(out.into_inner())
}

/// Where an account's photo is kept: only its number names the file.
fn photo_file(app: &App, id: u64) -> std::path::PathBuf {
    app.cfg.state_dir().join("avatars").join(format!("{id}.png"))
}

/// Whether the signed-in person has a picture (and that this server can change it: the app asks before offering it).
async fn photo_get(State(app): S, h: HeaderMap) -> R {
    Ok(Json(json!({"photo": session_user(&app, &h).is_some_and(|u| u.avatar().is_some())})))
}

async fn photo_set(State(app): S, h: HeaderMap, body: axum::body::Bytes) -> R {
    let Some(u) = session_user(&app, &h) else { return Err(err(StatusCode::UNAUTHORIZED, "login required")) };
    let too_big = body.len() > PHOTO_MAX;
    let png = tokio::task::spawn_blocking(move || photo_png(&body))
        .await
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| err(if too_big { StatusCode::PAYLOAD_TOO_LARGE } else { StatusCode::BAD_REQUEST }, e))?;
    let file = photo_file(&app, u.id);
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    }
    crate::store::write_atomic(&file, &png).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let u = app.accounts.set_photo(u.id, Some(crate::store::now_ms())).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(u.public()))
}

/// Back to the initials.
async fn photo_delete(State(app): S, h: HeaderMap) -> R {
    let Some(u) = session_user(&app, &h) else { return Err(err(StatusCode::UNAUTHORIZED, "login required")) };
    let _ = std::fs::remove_file(photo_file(&app, u.id));
    let u = app.accounts.set_photo(u.id, None).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(u.public()))
}

// ---- library ----

#[derive(Deserialize)]
struct Q {
    p: String,
    #[serde(default)]
    ch: String,
    #[serde(default)]
    pg: String,
    /// api/page read by code, not by someone opening the page: no side work (rendering missing views).
    #[serde(default)]
    quiet: bool,
    #[serde(default)]
    layer: String,
    #[serde(default)]
    w: u32,
    /// The image's version in the URL (`img`): a versioned image never changes, so browsers keep it for good.
    #[serde(default)]
    v: String,
    #[serde(default)]
    id: String,
    /// A retouch that goes as a layer of its own (Relleno generativo).
    #[serde(default)]
    own: Option<u32>,
}

impl Q {
    fn page(&self, app: &App) -> Result<Page, ApiError> {
        Ok(Page::new(&app.cfg, &self.p, &self.ch, &self.pg)?)
    }
}

/// The web code this server serves: open tabs reload into the new code when it changes (a deploy), never when only
/// the process started again (a crash, a restart: the tabs keep their page and its live ops go on).
fn build_id() -> String {
    format!("{}-{}", env!("CARGO_PKG_VERSION"), assets_version())
}

async fn config(State(app): S) -> R {
    let c = &app.cfg;
    let build = build_id();
    Ok(Json(json!({
        "build": build,
        "langs": c.langs,
        "fonts_dir": c.fonts_dir.to_string_lossy().replace('\\', "/"),
        "ai": {"model": c.ai.model, "effort": c.ai.effort, "budget_usd": c.ai.budget_usd},
        "paid_ai": c.paid_ai,
        // (Claude refusing the server's key: the steps that need it are off, said; the rest goes on)
        "claude_down": crate::aikey::down().map(|_| crate::aikey::SAID),
        "auth": !app.token.is_empty() || app.capibara.configured(),
        "password": !app.token.is_empty(),
    })))
}

#[derive(Deserialize, Default)]
struct ProjectsQ {
    /// Every work the person may open, of all their scans (the app's move to a PC brings them all).
    #[serde(default)]
    all: bool,
}

async fn projects(State(app): S, access: Access, Query(q): Query<ProjectsQ>) -> R {
    // (on a PC: the works of the scan the person is on there, and those of none, made with no account)
    let pc = if on_pc() { Some(pc_scan().await) } else { None };
    let list: Vec<Value> = library::list_projects(&app.cfg)
        .into_iter()
        .filter(|id| match pc {
            Some(Some(cur)) => app.capibara.scan_of(id).is_none_or(|s| s == cur),
            Some(None) => true,
            None if q.all => access.ok(id),
            None => access.shown(id),
        })
        .filter_map(|id| library::project(&app.cfg, &id).ok())
        .map(|p| {
            let published = p.chapters.iter().filter(|ch| publish_of(&app, &p.id, &p.langs, ch).values().any(|v| v["state"] == "subido")).count();
            let open = app.store.notes(&p.id, None).iter().filter(|n| n.status == NoteStatus::Open).count();
            let title = library::rules_obra(&app.cfg.root.join(&p.id)).get("titulo").and_then(|v| v.as_str()).map(str::to_string);
            // (its cover: the first page of its first chapter)
            let dir = app.cfg.root.join(&p.id);
            // (`v`: its raw's version, for the cover's URL)
            let cover = p.chapters.iter().find_map(|ch| {
                library::list_pages(&dir, ch).into_iter().next().map(|pg| {
                    let raw = library::Page { project: p.id.clone(), chapter: ch.clone(), page: pg.clone(), dir: dir.clone() }.raw();
                    json!({"ch": ch, "pg": pg, "v": library::ms(raw.as_deref().and_then(library::mtime))})
                })
            });
            json!({"id": p.id, "title": title, "langs": p.langs, "scale": p.scale, "chapters": p.chapters.len(), "published": published, "open_notes": open, "cover": cover, "scan": app.capibara.scan_of(&p.id)})
        })
        .collect();
    Ok(Json(json!(list)))
}

/// Upload state of a chapter per language, from its upload sheet (`.capikoma/publish/<lang>/<chapter>/ficha.json`):
/// "subido" once upload_chapter.py created the chapter, "ficha" while the sheet waits (with its human review note).
fn publish_of(app: &App, project: &str, langs: &[String], chapter: &str) -> serde_json::Map<String, Value> {
    let mut out = serde_json::Map::new();
    for l in langs {
        let f = app.cfg.root.join(project).join(".capikoma").join("publish").join(l).join(chapter).join("ficha.json");
        let Ok(text) = std::fs::read_to_string(&f) else { continue };
        let Ok(v) = serde_json::from_str::<Value>(&text) else { continue };
        let up = v.get("chapter").is_some_and(|c| !c.is_null()) || v["status"].as_str().is_some_and(|s| s.eq_ignore_ascii_case("subido"));
        // out for readers on Capibara («Publicar» done), not only up as a draft
        let out_there = v["status"].as_str().is_some_and(|s| s.eq_ignore_ascii_case("publicado")) || v["chapter"]["state"] == "published";
        out.insert(l.clone(), json!({
            "state": if up || out_there { "subido" } else { "ficha" },
            "published": out_there,
            "chapter": v.get("chapter").and_then(|c| c.get("id")).cloned().unwrap_or(Value::Null),
            "human": v.get("humanReview").cloned().unwrap_or(Value::Null),
        }));
    }
    out
}

/// How far a chapter is: pages with PSD, pages whose views are all up to date, approvals, open notes, uploads.
/// How many chapters of a work are summed up at once when it opens.
const SUMMARY_THREADS: usize = 8;

fn chapter_summary(app: &App, proj: &library::Project, chapter: &str) -> Value {
    let dir = app.cfg.root.join(&proj.id);
    let st: Vec<_> = library::list_pages(&dir, chapter)
        .into_iter()
        .map(|pg| Page { project: proj.id.clone(), chapter: chapter.to_string(), page: pg, dir: dir.clone() }.status(&proj.langs))
        .collect();
    let reviews = app.store.reviews(&proj.id, chapter);
    let psd = st.iter().filter(|s| s.mask).count();
    let ok = st.iter().filter(|s| s.mask && s.langs.iter().all(|l| l.render == library::Stage::Ok)).count();
    let stale = st.iter().filter(|s| s.langs.iter().any(|l| l.render == library::Stage::Stale)).count();
    let approved: serde_json::Map<String, Value> = proj
        .langs
        .iter()
        .map(|l| (l.clone(), json!(st.iter().filter(|s| reviews.get(&s.page).and_then(|r| r.get(l)).is_some_and(|r| matches!(r, Review::Approved))).count())))
        .collect();
    let notes = app.store.notes(&proj.id, Some(chapter)).iter().filter(|n| n.status == NoteStatus::Open).count();
    let translate = st.iter().filter(|s| s.mask).filter(|s| {
        Page { project: proj.id.clone(), chapter: chapter.to_string(), page: s.page.clone(), dir: dir.clone() }.layers_cache().exists()
            && crate::jobs::missing_langs(&Page { project: proj.id.clone(), chapter: chapter.to_string(), page: s.page.clone(), dir: dir.clone() }, &proj.langs)
    }).count();
    json!({"pages": st.len(), "psd": psd, "ok": ok, "stale": stale, "approved": approved, "open_notes": notes,
           "first": st.first().map(|s| s.page.clone()), "last": st.last().map(|s| s.page.clone()),
           "changed": st.iter().map(|s| s.stamp).max().unwrap_or(0),
           "upscaled": library::chapter_upscaled(&dir, chapter), "translate": translate,
           "publish": publish_of(app, &proj.id, &proj.langs, chapter)})
}

async fn project(State(app): S, Query(q): Query<Q>) -> R {
    let p = library::project(&app.cfg, &q.p)?;
    let rules = std::fs::read_to_string(app.cfg.root.join(&q.p).join("rules.yaml")).unwrap_or_default();
    let mut v = serde_json::to_value(&p).map_err(anyhow::Error::from)?;
    v["rules"] = json!(rules);
    v["rules_title"] = json!(library::rules_obra(&app.cfg.root.join(&q.p)).get("titulo").and_then(|t| t.as_str()));
    let a = app.clone();
    // (its chapters several at a time: each page's state is a handful of looks at the disk, and one after another a work of
    // 83 chapters and 1585 pages took past 30 s on a busy machine: Fire Punch never opened, 2026-12-01)
    let summary = tokio::task::spawn_blocking(move || {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let done = std::sync::Mutex::new(Vec::with_capacity(p.chapters.len()));
        std::thread::scope(|sc| {
            for _ in 0..SUMMARY_THREADS.min(p.chapters.len()) {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(ch) = p.chapters.get(i) else { break };
                    let v = chapter_summary(&a, &p, ch);
                    done.lock().unwrap().push((ch.clone(), v));
                });
            }
        });
        done.into_inner().unwrap().into_iter().collect::<serde_json::Map<String, Value>>()
    })
    .await
    .map_err(|e| anyhow::anyhow!(e))?;
    v["summary"] = Value::Object(summary);
    // (the folders too, the empty ones made to put chapters in)
    let chapters: Vec<String> = v["chapters"].as_array().map(|a| a.iter().filter_map(|c| c.as_str().map(str::to_string)).collect()).unwrap_or_default();
    v["folders"] = json!(library::list_folders(&app.cfg.root.join(&q.p), &chapters));
    Ok(Json(v))
}

/// rules.yaml for Reglas: `text` as written, `rules` its values (null and `error` when the text isn't YAML the form
/// can show), the languages a work is translated into.
async fn get_rules(State(app): S, Query(q): Query<Q>) -> R {
    library::project(&app.cfg, &q.p)?;
    let text = std::fs::read_to_string(app.cfg.root.join(&q.p).join("rules.yaml")).unwrap_or_default();
    let (rules, error) = match crate::rulesform::values(&text) {
        Ok(v) => (v, Value::Null),
        Err(e) => (Value::Null, json!(e)),
    };
    Ok(Json(json!({"text": text, "rules": rules, "error": error, "langs": crate::rulesform::LANGS})))
}

/// What a save of Reglas carries besides an older app's plain text: the form's `changes`, or the whole `text` with the
/// text it was (`was`) when the person started.
#[derive(Deserialize)]
struct RulesSave {
    #[serde(default)]
    changes: Option<Vec<crate::rulesform::Change>>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    was: Option<String>,
}

/// rules.yaml: the work's options, translation rules and glossary. Must be a YAML mapping; saving it never
/// touches a PSD (it is read when new pages are made). Its body: the YAML itself (an older app, an agent: written as
/// sent), or `{changes}` from Reglas' form, or `{text, was}` from its file: those answer `{ok: false, problems |
/// conflicts}` instead of writing over what someone else saved meanwhile, or with a value the pipeline can't read.
async fn put_rules(State(app): S, who: Who, Query(q): Query<Q>, body: String) -> R {
    library::project(&app.cfg, &q.p)?;
    let path = app.cfg.root.join(&q.p).join("rules.yaml");
    let _one = crate::rulesform::WRITE.lock().unwrap_or_else(|e| e.into_inner());
    let asked = serde_json::from_str::<RulesSave>(&body).ok().filter(|b| b.changes.is_some() || (b.text.is_some() && b.was.is_some()));
    let text = match asked {
        Some(RulesSave { changes: Some(changes), .. }) => {
            let now = std::fs::read_to_string(&path).unwrap_or_default();
            match crate::rulesform::form_save(&now, &changes)? {
                Ok((text, _)) => text,
                Err(refused) => return Ok(Json(refused)),
            }
        }
        Some(RulesSave { text: Some(text), was: Some(was), .. }) => {
            let now = std::fs::read_to_string(&path).unwrap_or_default();
            if now != was && now != text {
                return Ok(Json(json!({"ok": false, "conflicts": [{"path": "archivo", "now": now}]})));
            }
            if let Err(e) = rules_text(&text) {
                return Ok(Json(json!({"ok": false, "problems": [{"field": "archivo", "error": e}]})));
            }
            text
        }
        _ => body,
    };
    let text = rules_text(&text).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    let (text, tags) = crate::script::rules_written(&app.cfg.root.join(&q.p), &text)?;
    if tags {
        crate::projectcfg::tell_tags(&app, &q.p, &who.0);
    }
    crate::store::write_atomic(&path, text.as_bytes())?;
    let rules = crate::rulesform::values(&text).unwrap_or(Value::Null);
    Ok(Json(json!({"ok": true, "text": text, "rules": rules})))
}

/// Reglas' form saved for an agent (`PUT /agent/v1/rules`): the same `changes` the app's form sends, the same checks.
pub(crate) async fn rules_for_agent(app: Arc<App>, p: &str, who: &str, changes: Value) -> R {
    let q: Q = serde_json::from_value(json!({"p": p})).map_err(anyhow::Error::from)?;
    put_rules(State(app), Who(who.to_string(), false), Query(q), json!({"changes": changes}).to_string()).await
}

/// A page as the app's Exportar takes it, for an agent (`GET /agent/v1/export`).
pub(crate) async fn export_for_agent(app: Arc<App>, p: &str, ch: &str, pg: &str, layer: &str) -> R<Response> {
    let q: Q = serde_json::from_value(json!({"p": p, "ch": ch, "pg": pg, "layer": layer})).map_err(anyhow::Error::from)?;
    page_export(State(app), Query(q), Query(OptQ { opt: String::new() })).await
}

/// (`fuentes`: an older app's copy, or an agent's: `script::rules_written` takes it to the tags, it is never kept)
const RULES_SECTIONS: &[&str] = &["obra", "traduccion", "estilo", "typeo", "fuentes", "glosario", "voces"];

/// The rules.yaml text a PUT carries: the YAML itself, or `{"rules": "<yaml>"}` (what api.md showed). A body that is
/// valid YAML but not rules (a JSON wrapper, a typo in a section) is refused: saved as is, the work silently loses
/// its languages and glossary.
pub(crate) fn rules_text(body: &str) -> Result<String, String> {
    let text = match serde_json::from_str::<Value>(body) {
        Ok(Value::Object(o)) if o.len() == 1 && o.get("rules").is_some_and(Value::is_string) => o["rules"].as_str().unwrap_or_default().to_string(),
        _ => body.to_string(),
    };
    let v: serde_yaml::Value = serde_yaml::from_str(&text).map_err(|e| format!("YAML inválido: {e}"))?;
    let Some(m) = v.as_mapping() else {
        return Err("rules.yaml debe ser un mapa (obra, traduccion, glosario…)".into());
    };
    let unknown: Vec<String> = m.keys().map(|k| k.as_str().unwrap_or("?").to_string()).filter(|k| !RULES_SECTIONS.contains(&k.as_str())).collect();
    if !unknown.is_empty() {
        return Err(format!("secciones desconocidas en rules.yaml: {} (válidas: {})", unknown.join(", "), RULES_SECTIONS.join(", ")));
    }
    if !m.get("obra").is_some_and(|o| o.is_mapping()) {
        return Err("falta la sección obra (titulo, idiomas, idioma_base…)".into());
    }
    if let Some(g) = v.get("glosario") {
        let ok = g.is_null() || g.as_sequence().is_some_and(|s| s.iter().all(|e| e.get("original").is_some() && e.get("traduccion").is_some()));
        if !ok {
            return Err("cada elemento del glosario necesita original y traduccion".into());
        }
    }
    if let Some(g) = v.get("voces") {
        let ok = g.is_null() || g.as_sequence().is_some_and(|s| s.iter().all(|e| e.get("personaje").is_some() && e.get("como_habla").is_some()));
        if !ok {
            return Err("cada elemento de voces necesita personaje y como_habla".into());
        }
    }
    Ok(text)
}

#[derive(Deserialize, serde::Serialize)]
struct FontRole {
    rol: String,
    fuente: String,
    #[serde(default)]
    uso: String,
}

/// An older app's role fonts: its tags' fonts, as `[{rol, fuente, uso}]`.
async fn get_project_fonts(State(app): S, Query(q): Query<Q>) -> R {
    library::project(&app.cfg, &q.p)?;
    Ok(Json(json!(crate::script::old_role_rows(&app.cfg.root.join(&q.p)))))
}

/// Every font the work uses, for the browser to load them all once on entering it (a page opened later finds them
/// in): the families of the translated texts across its pages (from the layers cache, most used first) and the
/// tags' fonts per role. Read from the cache files only, never a PSD.
async fn get_work_fonts(State(app): S, Query(q): Query<Q>) -> R {
    let p = library::project(&app.cfg, &q.p)?;
    let dir = app.cfg.root.join(&q.p);
    let (families, roles) = tokio::task::spawn_blocking(move || (work_families(&dir, &p.chapters), crate::script::old_role_rows(&dir)))
        .await
        .map_err(|e| anyhow::anyhow!(e))?;
    let families: Vec<Value> = families.into_iter().map(|(f, n)| json!({"family": f, "pages": n})).collect();
    Ok(Json(json!({"families": families, "roles": roles})))
}

/// One page's text families (its `lang_*` groups' `style.font`), kept by the cache file's size and time: a work
/// entered again reads only the pages saved since.
static PAGE_FONTS: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<std::path::PathBuf, (u64, std::time::SystemTime, Vec<String>)>>> =
    std::sync::LazyLock::new(Default::default);

fn page_families(path: &std::path::Path) -> Vec<String> {
    let Ok(md) = std::fs::metadata(path) else { return vec![] };
    let stamp = (md.len(), md.modified().unwrap_or(std::time::UNIX_EPOCH));
    if let Some((n, t, f)) = PAGE_FONTS.lock().unwrap().get(path) {
        if (*n, *t) == stamp {
            return f.clone();
        }
    }
    let v: Value = std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    let mut out: Vec<String> = vec![];
    for (name, g) in v["groups"].as_object().into_iter().flatten() {
        if !name.starts_with("lang_") {
            continue;
        }
        for c in g["children"].as_array().into_iter().flatten() {
            let f = c["style"]["font"].as_str().unwrap_or("").trim();
            if !f.is_empty() && !out.iter().any(|x| x == f) {
                out.push(f.to_string());
            }
        }
    }
    PAGE_FONTS.lock().unwrap().insert(path.to_path_buf(), (stamp.0, stamp.1, out.clone()));
    out
}

/// The text families of a work's pages (`.capikoma/cache/layers/<chapter>/<page>.json`): [(family, pages using it)],
/// most used first, then by name.
fn work_families(project_dir: &std::path::Path, chapters: &[String]) -> Vec<(String, usize)> {
    let mut count: std::collections::HashMap<String, usize> = Default::default();
    let cache = project_dir.join(".capikoma").join("cache").join("layers");
    for ch in chapters {
        let Ok(rd) = std::fs::read_dir(cache.join(ch)) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().is_some_and(|x| x == "json") {
                for f in page_families(&p) {
                    *count.entry(f).or_default() += 1;
                }
            }
        }
    }
    let mut out: Vec<(String, usize)> = count.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// An older app's Guardar (Configuración, Fuentes): taken as those roles' tags' fonts.
async fn put_project_fonts(State(app): S, who: Who, Query(q): Query<Q>, Json(list): Json<Vec<FontRole>>) -> R {
    library::project(&app.cfg, &q.p)?;
    let work = app.cfg.root.join(&q.p);
    let had = crate::script::old_role_rows(&work);
    for f in &list {
        if had.iter().any(|w| w["rol"] == f.rol.as_str() && w["fuente"] == f.fuente.as_str()) {
            continue;
        }
        if f.rol.is_empty() || f.rol.len() > 40 || !f.rol.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
            return Err(err(StatusCode::BAD_REQUEST, format!("rol inválido: {}", f.rol)));
        }
        library::safe_rel(&f.fuente).map_err(|_| err(StatusCode::BAD_REQUEST, format!("fuente inválida: {}", f.fuente)))?;
        if !app.cfg.fonts_dir.join(&f.fuente).is_file() {
            return Err(err(StatusCode::BAD_REQUEST, format!("no existe la fuente {}", f.fuente)));
        }
    }
    let rows: Vec<(String, String, String)> = list.into_iter().map(|f| (f.rol, f.fuente, f.uso)).collect();
    if crate::script::take_old_role_rows(&work, &rows)? {
        crate::projectcfg::tell_tags(&app, &q.p, &who.0);
    }
    Ok(Json(json!({"ok": true})))
}

async fn chapter(State(app): S, Query(q): Query<Q>) -> R {
    let proj = library::project(&app.cfg, &q.p)?;
    library::safe_rel(&q.ch)?;
    let dir = app.cfg.root.join(&q.p);
    let (cfg, ch) = (app.cfg.clone(), q.ch.clone());
    let pages = tokio::task::spawn_blocking(move || {
        library::list_pages(&dir, &ch)
            .into_iter()
            .map(|pg| Page { project: proj.id.clone(), chapter: ch.clone(), page: pg, dir: dir.clone() }.status(&proj.langs))
            .collect::<Vec<_>>()
    })
    .await
    .map_err(|e| anyhow::anyhow!(e))?;
    let _ = cfg;
    let notes = app.store.notes(&q.p, Some(&q.ch));
    let open: std::collections::BTreeMap<String, usize> = notes.iter().filter(|n| n.status == NoteStatus::Open).fold(Default::default(), |mut m, n| {
        *m.entry(n.page.clone()).or_default() += 1;
        m
    });
    let summary = {
        let (a, p, ch) = (app.clone(), library::project(&app.cfg, &q.p)?, q.ch.clone());
        tokio::task::spawn_blocking(move || chapter_summary(&a, &p, &ch)).await.map_err(|e| anyhow::anyhow!(e))?
    };
    // each page's layers per group, as last read (never read here: page.py is not for a list of pages)
    let counts = {
        let (dir, ch, list) = (app.cfg.root.join(&q.p), q.ch.clone(), pages.iter().map(|s| s.page.clone()).collect::<Vec<_>>());
        let p = q.p.clone();
        tokio::task::spawn_blocking(move || {
            list.into_iter()
                .filter_map(|pg| {
                    let page = Page { project: p.clone(), chapter: ch.clone(), page: pg.clone(), dir: dir.clone() };
                    let mut c = layer_counts(&std::fs::read(page.layers_cache()).ok()?)?;
                    // (a cleaning inside the base is done all the same)
                    *c.entry("clean".to_string()).or_default() += page.base_inside().1.len();
                    Some((pg, c))
                })
                .collect::<std::collections::BTreeMap<_, _>>()
        })
        .await
        .map_err(|e| anyhow::anyhow!(e))?
    };
    let waiting = {
        let (dir, ch, list) = (app.cfg.root.join(&q.p), q.ch.clone(), pages.iter().map(|s| s.page.clone()).collect::<Vec<_>>());
        tokio::task::spawn_blocking(move || list.into_iter().map(|pg| { let n = waiting_items(&dir, &ch, &pg); (pg, n) }).filter(|x| x.1 > 0).collect::<std::collections::BTreeMap<_, _>>())
            .await
            .map_err(|e| anyhow::anyhow!(e))?
    };
    Ok(Json(json!({"pages": pages, "reviews": app.store.reviews(&q.p, &q.ch), "open_notes": open, "summary": summary, "counts": counts, "waiting": waiting})))
}

/// How many items of a page wait for Manga LaMa (`.capikoma/pending/<ch>/<pg>.json`, one entry per fragment): an upscale of
/// the clean waits for them.
fn waiting_items(dir: &std::path::Path, ch: &str, pg: &str) -> usize {
    let Ok(b) = std::fs::read(dir.join(".capikoma").join("pending").join(ch).join(format!("{pg}.json"))) else { return 0 };
    let list: Vec<Value> = serde_json::from_slice(&b).unwrap_or_default();
    let items: std::collections::BTreeSet<String> = list.iter().map(|x| x.get("n").map_or_else(|| x["name"].to_string(), Value::to_string)).collect();
    items.len()
}

/// How many layers each group has, from a page's layer cache (`layers`).
fn layer_counts(cache: &[u8]) -> Option<std::collections::BTreeMap<String, usize>> {
    let v: Value = serde_json::from_slice(cache).ok()?;
    Some(v["groups"].as_object()?.iter().map(|(g, x)| (g.clone(), x["children"].as_array().map_or(0, Vec::len))).collect())
}

async fn page(State(app): S, Query(q): Query<Q>) -> R {
    let page = q.page(&app)?;
    let proj = library::project(&app.cfg, &q.p)?;
    let up_size = page.psd_size().or_else(|| image::image_dimensions(page.up()).ok());
    let inside = page.base_inside();
    let layers = layers(&app, &page).await.unwrap_or(Value::Null);
    let views = {
        let p = page.clone();
        tokio::task::spawn_blocking(move || view_sigs(&p)).await.unwrap_or(Value::Null)
    };
    app.warm.focus(&page, &proj.langs);
    // a PSD that came without its views (copied in, uploaded): they are made now, the page shows them when ready
    let st = page.status(&proj.langs);
    if !q.quiet && !st.mask {
        app.queue.init_missing(&page);
    } else if !q.quiet && (st.up != library::Stage::Ok || st.clean != library::Stage::Ok) {
        app.queue.render_missing(&page, library::ms(std::fs::metadata(page.psd()).and_then(|m| m.modified()).ok()));
    }
    Ok(Json(json!({
        "status": st,
        "raw_size": page.raw_size(),
        "up_size": up_size,
        "scale": proj.scale,
        "base_source": page.base_source(),
        "in_base": {"at": inside.0, "names": inside.1},
        "upscale": upscale_plan(&app, &page),
        "escalado": escalado_of(&app, &q.p),
        "redraw": pending_redraw(&page),
        "mask": read_mask(&page),
        "layers": layers,
        "views": views,
        "notes": app.store.notes(&q.p, Some(&q.ch)).into_iter().filter(|n| n.page == q.pg).collect::<Vec<_>>(),
        "reviews": app.store.reviews(&q.p, &q.ch).get(&q.pg).cloned().unwrap_or_default(),
        "history": named_history(&app, &page),
        "masks": crate::textmasks::load(&page),
    })))
}

/// The signature of the pixels of each picture the browser's editor puts under or beside the texts (images.rs
/// view_sig): it downloads and swaps one only when its signature changes.
fn view_sigs(page: &Page) -> Value {
    let sig = |l: &str| page.layer(l).and_then(|p| crate::images::view_sig(&p));
    json!({"raw": sig("raw"), "up": sig("up"), "clean": sig("clean")})
}

/// This page's raw and what it really measures, read once for each raw (`rawsize`): asked by who shows or uses it, never
/// on the way to anything else.
async fn page_real_size(State(app): S, access: Access, Query(q): Query<Q>) -> R {
    access.check(&q.p)?;
    let page = q.page(&app)?;
    let found = crate::rawsize::cached_or_detect(&page).await.map_err(|e| err(StatusCode::NOT_FOUND, format!("{e:#}")))?;
    Ok(Json(json!({"raw": page.raw_size(), "found": found})))
}

/// Buscar fuente on a zone of the page's base: Capishot's five, each drawn (fontfind.rs).
async fn page_font_find(State(app): S, access: Access, Query(q): Query<Q>, Json(b): Json<Value>) -> R {
    access.check(&q.p)?;
    let page = q.page(&app)?;
    let got = app.fontfind.find(&page, &b).await.map_err(|e| err(StatusCode::UNPROCESSABLE_ENTITY, format!("{e:#}")))?;
    Ok(Json(got))
}

/// What Escalar con IA offers first on this page: the work's scale and options. None: the chapter came upscaled.
fn upscale_plan(app: &App, page: &Page) -> Value {
    if library::chapter_upscaled(&page.dir, &page.chapter) {
        return Value::Null;
    }
    let saved = crate::projectcfg::upscale_defaults(&app.cfg.root, &page.project);
    json!({"scale": saved.as_ref().map_or(2, |d| d.scale_or_2()), "saved": saved})
}

/// The work's escalado as a page reads it: `of` (`no`, `raw`, `clean`) and `scale`.
fn escalado_of(app: &App, project: &str) -> Value {
    let d = crate::projectcfg::upscale_defaults(&app.cfg.root, project).unwrap_or_default();
    json!({"of": d.escalado, "scale": d.scale_or_2()})
}

/// A page that just arrived, in a work whose escalado is the raw's: its owner decided it, so it is queued for a PC.
/// Everywhere else a page stays at the raw's size.
fn upscale_on_arrival(app: &App, page: &Page, who: &str) {
    let saved = crate::projectcfg::upscale_defaults(&app.cfg.root, &page.project).unwrap_or_default();
    if saved.escalado != crate::projectcfg::Escalado::Raw || library::chapter_upscaled(&page.dir, &page.chapter) {
        return;
    }
    let scale = saved.scale_or_2();
    let or_auto = |v: &str| if v.is_empty() { "auto".to_string() } else { v.to_string() };
    if let Err(e) = ask_upscale(app, page, scale, "studio", &or_auto(&saved.model), &or_auto(&saved.content), who, "", "", &saved.opts) {
        eprintln!("upscale on arrival {}: {e:#}", page.key());
    }
}

fn base_cache(page: &Page) -> std::path::PathBuf {
    page.dir.join(".capikoma").join("base").join(&page.chapter).join(format!("{}.png", page.page))
}

fn pending_path(page: &Page) -> std::path::PathBuf {
    page.dir.join(".capikoma").join("pending").join(&page.chapter).join(format!("{}.json", page.page))
}

/// Fragments whose clean waits for Manga LaMa in the browser: `[{name, n, k, polys (PSD px), box}]`.
/// The page's mask file (page.py), or null.
fn read_mask(page: &Page) -> Value {
    std::fs::read(page.mask_file()).ok().and_then(|b| serde_json::from_slice(&b).ok()).filter(|v: &Value| v["fragments"].is_array()).unwrap_or(Value::Null)
}

#[derive(Deserialize)]
struct MaskFragment {
    n: u32,
    #[serde(default)]
    method: String,
    shapes: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct MaskBody {
    fragments: Vec<MaskFragment>,
}

async fn page_mask_get(State(app): S, Query(q): Query<Q>) -> R {
    let page = q.page(&app)?;
    Ok(Json(read_mask(&page)))
}

/// The mask as the person left it in the editor: the fragments' shapes and methods replace the file's (the texts
/// and kinds the AI gave, its review and what was cleaned are kept).
async fn page_mask_put(State(app): S, Query(q): Query<Q>, Json(b): Json<MaskBody>) -> R {
    let page = q.page(&app)?;
    if !page.psd().exists() {
        return Err(err(StatusCode::CONFLICT, "the page has no PSD yet"));
    }
    if b.fragments.len() > 500 {
        return Err(err(StatusCode::BAD_REQUEST, "too many fragments"));
    }
    for f in &b.fragments {
        let shape_ok = |v: &Vec<f64>| matches!(v.len(), 3 | 4 | 5) || (v.len() >= 6 && v.len() % 2 == 0 && v.len() <= 2000);
        if f.n == 0 || f.n > 999 || !["", "auto", "ai", "fill"].contains(&f.method.as_str()) || f.shapes.len() > 400 || !f.shapes.iter().all(|v| shape_ok(v) && v.iter().all(|x| x.is_finite())) {
            return Err(err(StatusCode::BAD_REQUEST, format!("bad fragment {}", f.n)));
        }
    }
    let mut cur = read_mask(&page);
    if cur.is_null() {
        cur = json!({"source": "hand", "fragments": [], "review": {"kept": []}, "cleaned": {}});
    }
    let old: Vec<Value> = cur["fragments"].as_array().cloned().unwrap_or_default();
    let mut fragments: Vec<Value> = b
        .fragments
        .iter()
        .map(|f| {
            let prev = old.iter().find(|o| o["n"].as_u64() == Some(f.n as u64));
            json!({
                "n": f.n,
                "kind": prev.map(|p| p["kind"].clone()).unwrap_or(json!("")),
                "role": prev.map(|p| p["role"].clone()).unwrap_or(json!("")),
                "text": prev.map(|p| p["text"].clone()).unwrap_or(json!("")),
                "method": if f.method.is_empty() { prev.and_then(|p| p["method"].as_str()).unwrap_or("auto").to_string() } else { f.method.clone() },
                "shapes": f.shapes,
            })
        })
        .collect();
    fragments.sort_by_key(|f| f["n"].as_u64().unwrap_or(0));
    cur["fragments"] = Value::Array(fragments);
    cur["source"] = json!("hand");
    cur["at"] = json!(crate::store::now_ms());
    crate::store::write_atomic(&page.mask_file(), &serde_json::to_vec(&cur).map_err(anyhow::Error::from)?)?;
    let _ = app.events.send(Event::Page { key: page.key() });
    Ok(Json(cur))
}

/// The landing of a page's redraws that came in: one raster op per fragment still waiting whose PNG is here (its place
/// and device beside it).
pub(crate) fn landing_ops(page: &Page) -> Vec<Value> {
    let dir = page.dir.join(".capikoma").join("work").join("redraw").join(&page.chapter).join(&page.page);
    pending_redraw(page)
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|w| w["name"].as_str())
        .filter(|n| dir.join(format!("{n}.png")).exists())
        .map(|n| {
            let mut op = json!({"op": "raster", "group": "clean", "name": n, "path": dir.join(format!("{n}.png")).to_string_lossy()});
            if let Some(at) = std::fs::read(dir.join(format!("{n}.at.json"))).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) {
                for k in ["x", "y", "sw", "device", "nothing"] {
                    if !at[k].is_null() {
                        op[k] = at[k].clone();
                    }
                }
            }
            op
        })
        .collect()
}

/// Redraws that came in and were never laid in (their landing job lost to a restart): every page whose fragments all
/// arrived over `quiet_ms` ago with no job on it gets its landing queued. SBR c5 p026's red text waited for Manga LaMa
/// for hours with its picture on the server. -> how many pages.
pub(crate) fn land_forgotten(app: &App, quiet_ms: u64) -> usize {
    let busy = app.queue.active_pages();
    let now = std::time::SystemTime::now();
    let mut n = 0;
    for k in crate::gpu::pending_pages(&app.cfg.root) {
        if busy.contains(&k) || !crate::gpu::missing_redraws(&app.cfg.root, &k).is_empty() {
            continue;
        }
        let Ok(page) = Page::new(&app.cfg, &k.0, &k.1, &k.2) else { continue };
        let pending = pending_path(&page);
        let old = std::fs::metadata(&pending).and_then(|m| m.modified()).ok().and_then(|t| now.duration_since(t).ok()).is_some_and(|d| d.as_millis() as u64 >= quiet_ms);
        let ops = landing_ops(&page);
        if !old || ops.is_empty() {
            continue;
        }
        app.queue.push(&page, vec![Step::Edit(Value::Array(ops))], "ai");
        n += 1;
    }
    n
}

fn pending_redraw(page: &Page) -> Value {
    std::fs::read(pending_path(page)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(json!([]))
}

#[derive(Deserialize, Default)]
struct RawQ {
    /// `clean`: the page's clean view (base and cleaning, no texts) at the page's real pixels; what the upscale of the clean
    /// takes as its input.
    #[serde(default)]
    from: String,
}

/// Where the clean layers a clean upscale's input held are kept until its result lands.
fn in_picture_path(page: &Page) -> std::path::PathBuf {
    page.dir.join(".capikoma").join("work").join("upclean").join(&page.chapter).join(format!("{}.json", page.page))
}

/// The raw as it was uploaded (the browser upscales it itself), or the clean view (`from=clean`): waited for as an export
/// is, and the layers it holds noted, since those are what its upscale flattens: a retouch made while the PC works stays
/// a layer of its own.
async fn page_raw(State(app): S, Query(q): Query<Q>, Query(r): Query<RawQ>) -> R<Response> {
    let page = q.page(&app)?;
    let raw = if r.from == "clean" {
        let path = wait_export(&app, &page, "clean").await?;
        let tree: Value = std::fs::read(page.layers_cache()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
        let names: Vec<&str> = tree["groups"]["clean"]["children"].as_array().into_iter().flatten().filter(|c| c["visible"] != false).filter_map(|c| c["name"].as_str()).collect();
        let note = in_picture_path(&page);
        if let Some(d) = note.parent() {
            std::fs::create_dir_all(d).map_err(anyhow::Error::from)?;
        }
        crate::store::write_atomic(&note, json!(names).to_string().as_bytes())?;
        path
    } else {
        page.raw().ok_or_else(|| err(StatusCode::NOT_FOUND, "no raw"))?
    };
    let bytes = tokio::fs::read(&raw).await.map_err(anyhow::Error::from)?;
    let mime = match raw.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref() {
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        _ => "image/jpeg",
    };
    Ok(([(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "no-store")], bytes).into_response())
}

/// How long an export waits for a page's work and its picture (a job on it, a view being rendered).
const EXPORT_WAIT: std::time::Duration = std::time::Duration::from_secs(120);

/// What an export of `layer` takes from a page: its picture or its PSD, and whether it can be sent as it is now
/// (Err: not yet, a view older than its PSD or not rendered; None: this page doesn't have it).
fn export_file(page: &Page, layer: &str) -> Option<Result<std::path::PathBuf, ()>> {
    match layer {
        "psd" => page.psd().exists().then(|| Ok(page.psd())),
        "raw" => page.raw().map(Ok),
        "clean" => {
            page.psd().exists().then_some(())?;
            Some(if page.status(&[]).clean == library::Stage::Ok { Ok(page.clean()) } else { Err(()) })
        }
        // (the base as the page has it: the upscaled one, or the raw at its size when it wasn't upscaled)
        "up" => {
            page.psd().exists().then_some(())?;
            Some(if page.status(&[]).up == library::Stage::Ok { Ok(page.up()) } else { Err(()) })
        }
        lang => {
            page.psd().exists().then_some(())?;
            let st = page.status(&[lang.to_string()]);
            Some(if st.langs.first().is_some_and(|l| l.render == library::Stage::Ok) { Ok(page.type_png(lang)) } else { Err(()) })
        }
    }
}

/// A page's picture as it is now, once what its session holds is in it and no job is on the page.
async fn wait_export(app: &App, page: &Page, layer: &str) -> Result<std::path::PathBuf, ApiError> {
    let until = tokio::time::Instant::now() + EXPORT_WAIT;
    loop {
        if !app.queue.page_busy(page) {
            if layer != "raw" && page.psd().exists() {
                app.queue.flush_page(page).await;
            }
            match export_file(page, layer) {
                None => return Err(err(StatusCode::CONFLICT, "the page has no PSD yet")),
                Some(Ok(p)) => return Ok(p),
                Some(Err(())) => {
                    let psd_ms = library::ms(library::mtime(&page.psd()));
                    app.queue.render_missing(page, psd_ms);
                }
            }
        }
        if tokio::time::Instant::now() >= until {
            return Err(err(StatusCode::SERVICE_UNAVAILABLE, "the page's picture is not ready"));
        }
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    }
}

/// A page as it is now, at its full size: a language's picture (`layer`: exactly what its view shows, a text over what
/// waits for Manga LaMa too), the raw as it was uploaded, or `psd`, the page's PSD. What the page's session holds goes into
/// them first, and a job on the page is waited for. Sent as a stream: a PSD or a long strip is never whole in memory.
async fn page_export(State(app): S, Query(q): Query<Q>, Query(o): Query<OptQ>) -> R<Response> {
    let page = q.page(&app)?;
    if q.layer != "psd" && q.layer != "raw" {
        library::safe_lang(&q.layer)?;
    }
    if !o.opt.is_empty() && (q.layer == "psd" || !OPT_FORMATS.contains(&o.opt.as_str())) {
        return Err(err(StatusCode::BAD_REQUEST, "opt: webp, png or jpg, of a picture"));
    }
    if page.raw().is_none() && !page.psd().exists() {
        return Err(err(StatusCode::NOT_FOUND, "the page is not in the chapter"));
    }
    let mut path = wait_export(&app, &page, &q.layer).await?;
    let mut before = None;
    if !o.opt.is_empty() {
        let rec = optimize_one(&app, &page, &q.layer, &path, &o.opt).await?;
        before = rec["before"].as_u64();
        path = page.optimized(&opt_view(&q.layer), &o.opt);
    }
    let file = tokio::fs::File::open(&path).await.map_err(anyhow::Error::from)?;
    let len = file.metadata().await.map_err(anyhow::Error::from)?.len();
    let mime = match path.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref() {
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        Some("psd") => "image/vnd.adobe.photoshop",
        _ => "image/jpeg",
    };
    let (tx, rx) = tokio::sync::mpsc::channel::<std::io::Result<axum::body::Bytes>>(4);
    tokio::spawn(async move {
        use tokio::io::AsyncReadExt;
        let mut file = file;
        loop {
            let mut buf = vec![0u8; 256 * 1024];
            match file.read(&mut buf).await {
                Ok(0) => break,
                Ok(n) => {
                    buf.truncate(n);
                    if tx.send(Ok(buf.into())).await.is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(e)).await;
                    break;
                }
            }
        }
    });
    let body = axum::body::Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
    let mut res = ([(header::CONTENT_TYPE, mime.to_string()), (header::CONTENT_LENGTH, len.to_string()), (header::CACHE_CONTROL, "no-store".to_string())], body).into_response();
    if let Some(b) = before {
        res.headers_mut().insert("x-capikoma-before", b.into());
    }
    Ok(res)
}

/// The formats Optimizar makes (pipeline/upload/optimize.py).
const OPT_FORMATS: [&str; 3] = ["webp", "png", "jpg"];

#[derive(Deserialize, Default)]
struct OptQ {
    /// Optimizar: the picture as small as it can be without visible loss, in this format (`webp`, `png`, `jpg`); its size
    /// before (the picture's file) in `x-capikoma-before`.
    #[serde(default)]
    opt: String,
}

/// Where an export's layer keeps its optimized copies (Page::optimized): the render it is (`up` is the render `raw`),
/// the raw as it was uploaded apart.
fn opt_view(layer: &str) -> String {
    match layer {
        "up" => "raw".into(),
        "raw" => "raw-upload".into(),
        l => l.into(),
    }
}

/// `src` (a picture of the page's `layer`) optimized in `fmt`, kept with the chapter's upload plan and made again only
/// when `src` changed (optimize.py's record); the record.
async fn optimize_one(app: &App, page: &Page, layer: &str, src: &std::path::Path, fmt: &str) -> Result<Value, ApiError> {
    let out = page.optimized(&opt_view(layer), fmt);
    let t = &app.cfg.tools;
    let run = tokio::process::Command::new(&t.python)
        .arg(app.cfg.optimizer())
        .arg("file")
        .arg(src)
        .arg(&out)
        .arg(fmt)
        .current_dir(&t.cwd)
        .env("PYTHONIOENCODING", "utf-8")
        .kill_on_drop(true)
        .output();
    let res = tokio::time::timeout(std::time::Duration::from_secs(600), run)
        .await
        .map_err(|_| err(StatusCode::GATEWAY_TIMEOUT, "Optimizar la página tardó demasiado. Intenta de nuevo en un momento."))?
        .map_err(anyhow::Error::from)?;
    if !res.status.success() {
        let e = String::from_utf8_lossy(&res.stderr);
        return Err(err(StatusCode::UNPROCESSABLE_ENTITY, e.lines().last().unwrap_or("optimize failed").to_string()));
    }
    serde_json::from_slice(&res.stdout).map_err(|e| err(StatusCode::BAD_GATEWAY, format!("{e}")))
}

/// What Optimizar has of a chapter's view (`layer`: a language, `clean` or `raw`, the base) for the upload: per page in
/// reading order its record (before, after, how, psnr, ssim) when the WebP is still its render's, `stale` when not, and
/// the totals of those that are; `running`, the chapter's Optimizar jobs not ended.
async fn chapter_optimized(State(app): S, Query(q): Query<Q>) -> R {
    library::project(&app.cfg, &q.p)?;
    library::safe_rel(&q.ch)?;
    let view = opt_layer(&q.layer)?;
    let running = optimize_jobs(&app, &q.p, &q.ch, &view).len();
    let (cfg, p, ch) = (app.cfg.clone(), q.p.clone(), q.ch.clone());
    let pages = tokio::task::spawn_blocking(move || -> Result<Vec<Value>, ApiError> {
        let mut out = vec![];
        for pg in library::list_pages(&cfg.root.join(&p), &ch) {
            let page = Page::new(&cfg, &p, &ch, &pg)?;
            out.push(match page.optimized_record(&view, "webp") {
                Some(r) => json!({"page": pg, "before": r["before"], "after": r["after"], "how": r["how"], "psnr": r["psnr"], "ssim": r["ssim"], "size": r["size"]}),
                None => json!({"page": pg, "stale": true}),
            });
        }
        Ok(out)
    })
    .await
    .map_err(anyhow::Error::from)??;
    let sum = |k: &str| pages.iter().filter_map(|x| x[k].as_u64()).sum::<u64>();
    Ok(Json(json!({"pages": pages, "before": sum("before"), "after": sum("after"), "running": running})))
}

/// Optimizar el capítulo: a job in Trabajos per page whose WebP isn't its render's any more (a render first when the render
/// is older than the page or the session holds unsaved changes), never two of one page at once; the jobs' ids.
async fn chapter_optimize(State(app): S, who: Who, Query(q): Query<Q>) -> R {
    library::project(&app.cfg, &q.p)?;
    library::safe_rel(&q.ch)?;
    let view = opt_layer(&q.layer)?;
    let busy = optimize_jobs(&app, &q.p, &q.ch, &view);
    let mut queued = vec![];
    for pg in library::list_pages(&app.cfg.root.join(&q.p), &q.ch) {
        let page = Page::new(&app.cfg, &q.p, &q.ch, &pg)?;
        if !page.psd().exists() || busy.contains(&pg) {
            continue;
        }
        let layer = if view == "raw" { "up" } else { view.as_str() };
        let unsaved = app.queue.unsaved_where(|k| k == page.key()) > 0;
        let rendered = matches!(export_file(&page, layer), Some(Ok(_)));
        if rendered && !unsaved && page.optimized_record(&view, "webp").is_some() {
            continue;
        }
        let mut steps = if rendered && !unsaved { vec![] } else { vec![Step::Render] };
        steps.push(Step::Optimize(view.clone()));
        queued.push(app.queue.push(&page, steps, &who.0).id);
    }
    Ok(Json(json!({"ok": true, "jobs": queued})))
}

/// The view Optimizar takes for the upload: a language's, `clean`, or `raw` (the base).
fn opt_layer(layer: &str) -> Result<String, ApiError> {
    if layer != "raw" && layer != "clean" {
        library::safe_lang(layer)?;
    }
    Ok(layer.to_string())
}

/// The pages of a chapter with an Optimizar job of `view` not ended.
fn optimize_jobs(app: &App, p: &str, ch: &str, view: &str) -> std::collections::HashSet<String> {
    app.queue
        .list()
        .into_iter()
        .filter(|j| j.project == p && j.chapter == ch && !j.finished() && j.steps.iter().any(|s| matches!(s, Step::Optimize(v) if v == view)))
        .map(|j| j.page)
        .collect()
}

/// The upscale made in the browser: kept where page.py looks for the page's upscale, so the job that follows
/// uses it instead of upscaling on the server.
async fn page_base(State(app): S, Query(q): Query<Q>, body: axum::body::Bytes) -> R {
    let page = q.page(&app)?;
    // (an image bigger than the raw is an upscale made elsewhere: only where the work upscales the raw)
    let size = image::ImageReader::new(std::io::Cursor::new(&body)).with_guessed_format().ok().and_then(|r| r.into_dimensions().ok());
    // (one Capishot couldn't open: the page would be lost to everyone; the size that opens said)
    if let Some((w, h)) = size {
        if u64::from(w) * u64::from(h) > CAPISHOT_MAX_PIXELS {
            let fit = page.raw_size().map(|(rw, rh)| fitting_scale(u64::from(rw), u64::from(rh), 4)).unwrap_or(1);
            let hint = if fit >= 2 { format!(": súbela a {fit}x de la raw") } else { String::new() };
            return Err(err(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!("La imagen mide {w} por {h} ({} millones de píxeles) y Capikoma abre páginas de hasta {} millones, nadie podría abrirla{hint}.", u64::from(w) * u64::from(h) / 1_000_000, CAPISHOT_MAX_PIXELS / 1_000_000),
            ));
        }
    }
    if let (Some((w, _)), Some((rw, _))) = (size, page.raw_size()) {
        if w as f64 > rw as f64 * 1.01 {
            if let Some(why) = crate::projectcfg::upscale_refused(&app.cfg.root, &q.p, false, 0) {
                return Err(err(StatusCode::FORBIDDEN, why));
            }
        }
    }
    let size = save_base(&page, &body, false)?;
    Ok(Json(json!({"ok": true, "size": size})))
}

// ---- links of the agent API (agentapi.rs): made by someone signed in, paid from each work's scan as they may

async fn agent_tokens(State(app): S, who: Who, access: Access) -> R {
    let me = crate::agentapi::Maker { name: &who.0, user: access.user };
    // (Capibot's tokens are the server's own, for one run: nobody's to edit or revoke)
    let list: Vec<_> = app.agent_tokens.list(if who.1 { None } else { Some(me) }).into_iter().filter(|t| t.capibot == 0).collect();
    let mut v = crate::agentperms::catalog(app.cfg.paid_ai);
    v["tokens"] = json!(list.iter().map(|t| t.listed(crate::agentapi::made_works(&app, t))).collect::<Vec<_>>());
    Ok(Json(v))
}

#[derive(Deserialize)]
struct NewAgentToken {
    name: String,
    /// `*`: every work the person may open, now or later.
    projects: Vec<String>,
    #[serde(default)]
    new_works: bool,
    /// None: what Letrista has.
    #[serde(default)]
    perms: Option<Vec<crate::agentperms::Perm>>,
    /// Days it lasts: 0 (forever), 7 or 30.
    #[serde(default)]
    days: u64,
}

/// A token's works, checked: what the person may open. `*`: it opens what its person may.
fn token_works(app: &App, access: &Access, l: &[String], new_works: bool) -> Result<(), ApiError> {
    if l.is_empty() && !new_works {
        return Err(err(StatusCode::BAD_REQUEST, "Elige al menos una obra, todas o las obras nuevas."));
    }
    for p in l.iter().filter(|p| *p != "*") {
        library::project(&app.cfg, p)?;
        access.check(p)?;
    }
    Ok(())
}

async fn agent_token_new(State(app): S, who: Who, access: Access, Json(b): Json<NewAgentToken>) -> R {
    if b.name.trim().is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "ponle un nombre"));
    }
    // (Capibot is Capikoma's own agent: its name on the screens is only its)
    if b.name.trim().eq_ignore_ascii_case(crate::capibot::NAME) {
        return Err(err(StatusCode::BAD_REQUEST, "Capibot es el agente propio de Capikoma: ponle otro nombre a este."));
    }
    if ![0, 7, 30].contains(&b.days) {
        return Err(err(StatusCode::BAD_REQUEST, "caduca: nunca, 7 o 30 días"));
    }
    token_works(&app, &access, &b.projects, b.new_works)?;
    let scope = crate::agentapi::Scope { projects: b.projects, new_works: b.new_works, perms: b.perms.unwrap_or_else(|| crate::agentperms::LETRISTA.to_vec()), days: b.days, ..Default::default() };
    let (t, plain) = app.agent_tokens.create(&b.name, scope, crate::agentapi::Maker { name: &who.0, user: access.user })?;
    let mut v = t.listed(vec![]);
    v["token"] = json!(plain);
    Ok(Json(v))
}

#[derive(Deserialize)]
struct EditAgentToken {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    projects: Option<Vec<String>>,
    #[serde(default)]
    new_works: Option<bool>,
    #[serde(default)]
    perms: Option<Vec<crate::agentperms::Perm>>,
}

/// A token's name, works and permissions changed: the same secret, its next call has them.
async fn agent_token_edit(State(app): S, who: Who, access: Access, Path(id): Path<String>, Json(b): Json<EditAgentToken>) -> R {
    if b.name.as_ref().is_some_and(|n| n.trim().eq_ignore_ascii_case(crate::capibot::NAME)) {
        return Err(err(StatusCode::BAD_REQUEST, "Capibot es el agente propio de Capikoma: ponle otro nombre a este."));
    }
    if b.name.as_ref().is_some_and(|n| n.trim().is_empty()) {
        return Err(err(StatusCode::BAD_REQUEST, "un nombre"));
    }
    let me = crate::agentapi::Maker { name: &who.0, user: access.user };
    let by = if who.1 { None } else { Some(me) };
    if let Some(l) = &b.projects {
        let was = app.agent_tokens.list(by).into_iter().find(|t| t.id == id).map(|t| t.new_works).unwrap_or(false);
        token_works(&app, &access, l, b.new_works.unwrap_or(was))?;
    }
    let got = app.agent_tokens.change(&id, by, |t| {
        if let Some(n) = &b.name {
            t.name = n.trim().chars().take(40).collect();
        }
        if let Some(l) = &b.projects {
            t.projects = l.clone();
        }
        if let Some(n) = b.new_works {
            t.new_works = n;
        }
        if let Some(l) = &b.perms {
            t.perms = l.clone();
        }
    })?;
    let t = got.ok_or_else(|| err(StatusCode::NOT_FOUND, "ese token no existe"))?;
    Ok(Json(t.listed(crate::agentapi::made_works(&app, &t))))
}

async fn agent_token_revoke(State(app): S, who: Who, access: Access, Path(id): Path<String>) -> R {
    let me = crate::agentapi::Maker { name: &who.0, user: access.user };
    let Some(t) = app.agent_tokens.revoke(&id, if who.1 { None } else { Some(me) })? else { return Ok(Json(json!({"ok": false}))) };
    Ok(Json(json!({"ok": true, "canceled_jobs": crate::agentapi::revoked(&app, &t)})))
}

// ---- the page's agent: a chat in the browser that controls the page and its Capishot (web/agent-chat.js) ----

/// The agent's model and its effort (a turn of the chat); the browser runs the tools.
const AGENT_MODEL: &str = "claude-opus-5-5";

#[derive(Deserialize)]
struct AgentTurn {
    system: String,
    tools: Value,
    messages: Vec<Value>,
}

/// One turn of the page's agent: the conversation so far (with the browser's tool results) to Claude, its answer
/// back (text and tool calls). Paid from the work's scan's balance, logged in the work's ai-spend.jsonl as `agent-chat`.
async fn agent_turn(State(app): S, who: Who, access: Access, Query(q): Query<Q>, Json(b): Json<AgentTurn>) -> R {
    crate::aikey::claude_ok()?;
    let page = q.page(&app)?;
    let payer = pay::start(&app, access.user, &who.0, &q.p)?;
    crate::projectcfg::paid_ok(&app, &q.p)?;
    crate::projectcfg::agents_ok(&app, &q.p)?;
    if b.messages.is_empty() || b.messages.len() > 600 || b.system.len() > 60_000 || !b.tools.is_array() {
        return Err(err(StatusCode::BAD_REQUEST, "bad conversation"));
    }
    let c = &app.cfg.ai;
    let key = crate::config::read_secret("ANTHROPIC_API_KEY", &c.key_file).ok_or_else(|| err(StatusCode::SERVICE_UNAVAILABLE, "no AI key"))?;
    let ws = crate::config::read_secret("ANTHROPIC_WORKSPACE_ID", &c.workspace_file);
    let body = json!({
        "model": AGENT_MODEL, "max_tokens": 16000,
        // the instructions and the tools never change within a chat: cached once; the conversation too, turn by turn
        "system": [{"type": "text", "text": b.system, "cache_control": {"type": "ephemeral"}}],
        "tools": b.tools, "messages": b.messages,
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"},
        "cache_control": {"type": "ephemeral"},
    });
    let mut req = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()
        .map_err(anyhow::Error::from)?
        .post(format!("{}/v1/messages", std::env::var("ANTHROPIC_BASE_URL").ok().filter(|u| !u.is_empty()).unwrap_or_else(|| "https://api.anthropic.com".into()).trim_end_matches('/')))
        .header("x-api-key", key)
        .header("anthropic-version", "2023-06-01")
        .json(&body);
    if let Some(ws) = ws {
        req = req.header("anthropic-workspace-id", ws);
    }
    let res = req.send().await.map_err(|e| err(StatusCode::BAD_GATEWAY, format!("the AI did not answer: {e}")))?;
    let status = res.status();
    let v: Value = res.json().await.map_err(|e| err(StatusCode::BAD_GATEWAY, format!("the AI's answer: {e}")))?;
    if !status.is_success() {
        let msg = v["error"]["message"].as_str().unwrap_or("error").to_string();
        return Err(err(StatusCode::BAD_GATEWAY, format!("the AI: {msg}")));
    }
    let u = &v["usage"];
    let line = json!({
        "at": crate::store::now_ms(), "day": chrono_day(), "page": format!("{}/{}", page.chapter, page.page), "what": "agent-chat",
        "model": AGENT_MODEL, "wallet": payer.wallet, "by": payer.who, "input": u["input_tokens"], "output": u["output_tokens"],
        "cache_read": u["cache_read_input_tokens"].as_u64().unwrap_or(0), "cache_write": u["cache_creation_input_tokens"].as_u64().unwrap_or(0),
    });
    let sf = page.dir.join(".capikoma").join("ai-spend.jsonl");
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&sf).map_err(anyhow::Error::from)?;
        writeln!(f, "{line}").map_err(anyhow::Error::from)?;
    }
    let pr = app.cfg.price(AGENT_MODEL);
    let usd = (u["input_tokens"].as_f64().unwrap_or(0.0) * pr[0] + u["output_tokens"].as_f64().unwrap_or(0.0) * pr[1]
        + line["cache_read"].as_f64().unwrap_or(0.0) * pr[2] + line["cache_write"].as_f64().unwrap_or(0.0) * pr[3]) / 1e6;
    Ok(Json(json!({"content": v["content"], "stop_reason": v["stop_reason"], "charged": usd * crate::credits::MARGIN})))
}

/// Today as YYYY-MM-DD (UTC), as page.py writes it in ai-spend.jsonl.
pub(crate) fn chrono_day() -> String {
    day_of(crate::store::now_ms() as i64)
}

/// The day (`2026-11-10`) of a moment, ms since 1970 (UTC; plus an offset for someone's own day).
pub(crate) fn day_of(ms: i64) -> String {
    let days = ms.div_euclid(86_400_000);
    // civil from days (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

#[derive(Deserialize)]
struct AgentToolBody {
    name: String,
    #[serde(default)]
    args: Value,
}

/// A measuring tool of the agent that needs the server (page.py agent-tool: find_balloon, match_font, find_fonts):
/// read-only, free.
async fn agent_tool(State(app): S, Query(q): Query<Q>, Json(b): Json<AgentToolBody>) -> R {
    let page = q.page(&app)?;
    if !["find_balloon", "match_font", "find_fonts", "erase_preview", "letter_plan", "find_panel", "line_angle", "font_samples", "review"].contains(&b.name.as_str()) {
        return Err(err(StatusCode::BAD_REQUEST, "unknown tool"));
    }
    // (the page's review, as the agents measure it: read only, at the raw's size; its dismissals stay the agents')
    let args = if b.name == "review" { json!({"scale": 1, "raw": true}) } else { b.args };
    let t = &app.cfg.tools;
    let mut child = tokio::process::Command::new(&t.python)
        .arg(app.cfg.tool(&t.page))
        .args(["agent-tool", &page.project, &page.chapter, &page.page])
        .env("CAPIKOMA_ROOT", &app.cfg.root)
        .current_dir(&t.cwd)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(anyhow::Error::from)?;
    {
        use tokio::io::AsyncWriteExt;
        let mut stdin = child.stdin.take().expect("stdin");
        stdin.write_all(json!({"name": b.name, "args": args}).to_string().as_bytes()).await.map_err(anyhow::Error::from)?;
    }
    let out = tokio::time::timeout(std::time::Duration::from_secs(120), child.wait_with_output())
        .await
        .map_err(|_| err(StatusCode::GATEWAY_TIMEOUT, "the tool took too long"))?
        .map_err(anyhow::Error::from)?;
    if !out.status.success() {
        let e = String::from_utf8_lossy(&out.stderr);
        return Err(err(StatusCode::UNPROCESSABLE_ENTITY, e.lines().last().unwrap_or("failed").to_string()));
    }
    let v: Value = serde_json::from_slice(&out.stdout).map_err(|e| err(StatusCode::BAD_GATEWAY, format!("{e}")))?;
    Ok(Json(v))
}

/// A clean page the person made elsewhere (PNG): kept where page.py takes it from (clean_upload_path) and laid in the
/// page's clean group by an edit (only what differs from the page goes in, as the layer `mi_limpieza`).
async fn page_clean(State(app): S, who: Who, Query(q): Query<Q>, h: HeaderMap, body: axum::body::Bytes) -> R {
    let page = q.page(&app)?;
    if !page.psd().exists() {
        return Err(err(StatusCode::CONFLICT, "the page has no PSD yet"));
    }
    // `retouch`: two PNGs (`x-parts` `[n1, n2]`), the clean view as the editor showed it before the person's
    // retouches and after them; else one, a clean made elsewhere
    let sizes: Vec<usize> = h.get("x-parts").and_then(|v| v.to_str().ok()).and_then(|v| serde_json::from_str(v).ok()).unwrap_or_else(|| vec![body.len()]);
    let want = if q.id == "retouch" { 2 } else { 1 };
    if sizes.len() != want || sizes.iter().sum::<usize>() != body.len() {
        return Err(err(StatusCode::BAD_REQUEST, "x-parts doesn't add up to the body"));
    }
    let (rw, rh) = page.raw_size().ok_or_else(|| err(StatusCode::NOT_FOUND, "no raw"))?;
    let mut parts = Vec::new();
    let mut at = 0;
    for n in sizes {
        let b = &body[at..at + n];
        at += n;
        if b.len() < 8 || &b[..8] != b"\x89PNG\r\n\x1a\n" {
            return Err(err(StatusCode::BAD_REQUEST, "not a PNG"));
        }
        let (w, h) = image::ImageReader::new(std::io::Cursor::new(b)).with_guessed_format().map_err(anyhow::Error::from)?.into_dimensions().map_err(anyhow::Error::from)?;
        // the raw's shape at any size (page.py fits it to the PSD)
        let ratio = |a: u32, b: u32| a as f64 / b as f64;
        if (ratio(w, h) - ratio(rw, rh)).abs() > 0.02 * ratio(rw, rh) || w < rw / 2 || w > rw * 8 {
            return Err(err(StatusCode::BAD_REQUEST, format!("{w}x{h} no tiene la forma de la página ({rw}x{rh})")));
        }
        parts.push(b);
    }
    let dir = page.dir.join(".capikoma").join("work").join("upload").join(&page.chapter);
    std::fs::create_dir_all(&dir).map_err(anyhow::Error::from)?;
    // (each its own files: a person's retouches go every few seconds, the next can come before this one's job has run)
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = format!("{}-{}", library::ms(Some(std::time::SystemTime::now())), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let path = dir.join(format!("{}-{id}-clean.png", page.page));
    crate::store::write_atomic(&path, parts[parts.len() - 1])?;
    // what changed between the two joins the clean group as a layer of its own (earlier retouches stay); a clean made
    // elsewhere replaces mi_limpieza
    let ops = if q.id == "retouch" {
        let before = dir.join(format!("{}-{id}-before.png", page.page));
        crate::store::write_atomic(&before, parts[0])?;
        json!([{"op": "clean_image", "path": path.to_string_lossy(), "before": before.to_string_lossy(), "add": true, "own": q.own.is_some()}])
    } else {
        json!([{"op": "clean_image", "path": path.to_string_lossy()}])
    };
    Ok(Json(json!({"ok": true, "job": app.queue.push_for(&page, vec![Step::Edit(ops)], &who.0, None)})))
}

/// An upscale made elsewhere (the browser, a GPU worker) kept as the page's base cache, after checking it is one.
fn save_base(page: &Page, body: &[u8], any_size: bool) -> Result<[u32; 2], ApiError> {
    if body.len() < 8 || &body[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err(err(StatusCode::BAD_REQUEST, "not a PNG"));
    }
    let (w, h) = image::ImageReader::new(std::io::Cursor::new(&body[..])).with_guessed_format().map_err(anyhow::Error::from)?.into_dimensions().map_err(anyhow::Error::from)?;
    let (rw, rh) = page.raw_size().ok_or_else(|| err(StatusCode::NOT_FOUND, "no raw"))?;
    // the browser's upscale, or one made elsewhere and uploaded by hand: page.py fits it to the PSD's size
    // (a worker's: what the person chose, reduced before the model too)
    if (!any_size && (w < rw || h < rh)) || w > rw * 8 || h > rh * 8 {
        return Err(err(StatusCode::BAD_REQUEST, format!("{w}x{h} is not an upscale of the {rw}x{rh} raw")));
    }
    crate::store::write_atomic(&base_cache(page), body)?;
    Ok([w, h])
}

#[derive(Deserialize)]
struct RedrawnQ {
    p: String,
    ch: String,
    pg: String,
    name: String,
    /// The last of a batch: one edit puts every fragment received for the page in its PSD.
    #[serde(default)]
    apply: bool,
    /// Where a crop goes on the page (PSD px). Without them the PNG is the whole page, transparent but for the
    /// redrawn pixels (as the browser sent it before: 10 to 50 times more to send).
    x: Option<u32>,
    y: Option<u32>,
    /// The page's width the task was made at.
    sw: Option<u32>,
    /// Where a GPU worker ran Manga LaMa on it (`directml`, `wgpu`, `cpu`): kept with the fragment in the page's
    /// Manga LaMa log.
    device: Option<String>,
    /// The worker's Remove changed no pixel: no picture comes, nor is it asked again.
    #[serde(default)]
    nothing: bool,
}

/// The `.at.json` beside a redrawn fragment: its place on the page (a crop's) and the device it was redrawn on, when
/// said. None when neither is.
fn redrawn_meta(x: Option<u32>, y: Option<u32>, sw: Option<u32>, device: Option<&str>, nothing: bool) -> Option<Value> {
    let mut m = serde_json::Map::new();
    if nothing {
        m.insert("nothing".into(), json!(true));
    }
    if let (Some(x), Some(y)) = (x, y) {
        m.insert("x".into(), json!(x));
        m.insert("y".into(), json!(y));
        if let Some(w) = sw {
            m.insert("sw".into(), json!(w));
        }
    }
    if let Some(d) = device.filter(|d| ["directml", "wgpu", "cpu"].contains(d)) {
        m.insert("device".into(), json!(d));
    }
    (!m.is_empty()).then_some(Value::Object(m))
}

/// A fragment redrawn by Manga LaMa in the browser or on a GPU worker: the redrawn crop and where it goes (`x`, `y`),
/// or a page-size PNG transparent but for it. The last one (`apply`) queues the edit that puts them in the clean
/// group under their names.
async fn page_redrawn(State(app): S, Query(q): Query<RedrawnQ>, body: axum::body::Bytes) -> R {
    let page = Page::new(&app.cfg, &q.p, &q.ch, &q.pg)?;
    let ok_name = q.name.strip_prefix("fragment_").and_then(|r| r.split_once('_')).is_some_and(|(a, b)| a.parse::<u32>().is_ok() && b.parse::<u32>().is_ok());
    if !ok_name {
        return Err(err(StatusCode::BAD_REQUEST, "bad layer name"));
    }
    if !q.nothing && (body.len() < 8 || &body[..8] != b"\x89PNG\r\n\x1a\n") {
        return Err(err(StatusCode::BAD_REQUEST, "not a PNG"));
    }
    // (nothing changed: an empty file holds its place among the fragments that arrived; its op says so and never reads it)
    let body = if q.nothing { axum::body::Bytes::new() } else { body };
    // one folder per page (page.py's redraw_dir), one file per fragment: a newer redraw replaces the older one
    let dir = page.dir.join(".capikoma").join("work").join("redraw").join(&page.chapter).join(&page.page);
    std::fs::create_dir_all(&dir).map_err(anyhow::Error::from)?;
    std::fs::write(dir.join(format!("{}.png", q.name)), &body).map_err(anyhow::Error::from)?;
    // a crop's place on the page and its device, beside it (a page-size PNG has no place)
    let at = dir.join(format!("{}.at.json", q.name));
    match redrawn_meta(q.x, q.y, q.sw, q.device.as_deref(), q.nothing) {
        Some(m) => std::fs::write(&at, m.to_string()).map_err(anyhow::Error::from)?,
        None => {
            let _ = std::fs::remove_file(&at);
        }
    }
    // the last fragment of the page that arrives (from whichever PC) puts them all in the PSD; `apply` forces it
    let complete = crate::gpu::missing_redraws(&app.cfg.root, &(page.project.clone(), page.chapter.clone(), page.page.clone())).is_empty();
    if !q.apply && !complete {
        return Ok(Json(json!({"ok": true, "job": null})));
    }
    // every fragment still waiting that has its redraw here, in one edit; page.py removes the files it took
    let ops = landing_ops(&page);
    if ops.is_empty() {
        return Err(err(StatusCode::CONFLICT, "those fragments no longer wait for a redraw"));
    }
    Ok(Json(json!({"ok": true, "job": app.queue.push(&page, vec![Step::Edit(Value::Array(ops))], "ai")})))
}

/// The PSD's layer tree from page.py's cache, rebuilt (`page.py layers`) when the PSD is newer.
pub(crate) async fn layers(app: &App, page: &Page) -> anyhow::Result<Value> {
    if !page.psd().exists() {
        return Ok(Value::Null);
    }
    let cache = page.layers_cache();
    // the cache names the PSD it was made from (its mtime): only that exact PSD (a newer cache file can be of an
    // older PSD when a job wrote the PSD while the tree was being read)
    let psd_secs = library::mtime(&page.psd()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs_f64());
    let cached: Option<Value> = std::fs::read(&cache).ok().and_then(|b| serde_json::from_slice(&b).ok());
    if let (Some(v), Some(p)) = (&cached, psd_secs) {
        if v["psd_mtime"].as_f64().is_some_and(|m| (m - p).abs() < 0.0005) {
            return Ok(cached.unwrap());
        }
    }
    // (a tree read from the PSD file: with what the page's session holds unsaved in it first)
    app.queue.flush_page(page).await;
    {
        let t = &app.cfg.tools;
        let out = tokio::process::Command::new(&t.python)
            .arg(app.cfg.tool(&t.page))
            .args(["layers", &page.project, &page.chapter, &page.page])
            .env("CAPIKOMA_ROOT", &app.cfg.root)
            .current_dir(&t.cwd)
            .stdin(std::process::Stdio::null())
            .output()
            .await?;
        if !out.status.success() {
            anyhow::bail!("{}", String::from_utf8_lossy(&out.stderr));
        }
    }
    Ok(serde_json::from_slice(&std::fs::read(&cache)?)?)
}

async fn img(State(app): S, Query(q): Query<Q>, h: HeaderMap) -> R<Response> {
    let page = q.page(&app)?;
    let layer = if q.layer.is_empty() { "raw".to_string() } else { q.layer.clone() };
    let cache = app.cfg.state_dir().join("cache");
    let w = q.w.min(8000);
    // a versioned URL is the same picture for ever; the ETag (the source's mtime) still answers a stale one cheaply
    let keep = if q.v.is_empty() { "private, max-age=86400" } else { "private, max-age=31536000, immutable" };
    let etag = crate::images::preview_tag(&page, &layer, w).map(|t| format!("\"{t}\""));
    if let Some(tag) = &etag {
        if h.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()).is_some_and(|v| v.split(',').any(|t| t.trim() == tag)) {
            return Ok((StatusCode::NOT_MODIFIED, [(header::CACHE_CONTROL, keep.to_string()), (header::ETAG, tag.clone())]).into_response());
        }
    }
    let (bytes, mime) = tokio::task::spawn_blocking(move || crate::images::preview(&cache, &page, &layer, w))
        .await
        .map_err(|e| anyhow::anyhow!(e))?
        // (a view that is there but could not be drawn is no 404: the app said "Eso ya no existe en el servidor" of
        // p065-066's 13800 x 9900 base the image crate refused to decode)
        .map_err(|e| {
            let m = format!("{e:#}");
            let missing = e.downcast_ref::<std::io::Error>().is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound) || m.contains(" does not exist for ");
            err(if missing { StatusCode::NOT_FOUND } else { StatusCode::INTERNAL_SERVER_ERROR }, m)
        })?;
    let mut res = ([(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, keep)], bytes).into_response();
    if let Some(tag) = etag.and_then(|t| header::HeaderValue::from_str(&t).ok()) {
        res.headers_mut().insert(header::ETAG, tag);
    }
    Ok(res)
}

fn langs_of(app: &App, project: &str) -> Vec<String> {
    library::project(&app.cfg, project).map(|p| p.langs).unwrap_or_default()
}

#[derive(Deserialize)]
struct EditBody {
    ops: Vec<Value>,
}

/// Edits of the page PSD (page.py edit ops), queued like any other step.
async fn edit(State(app): S, who: Who, access: Access, Query(q): Query<Q>, Json(mut b): Json<EditBody>) -> R {
    let page = q.page(&app)?;
    if !page.psd().exists() {
        return Err(err(StatusCode::CONFLICT, "the page has no PSD yet"));
    }
    if b.ops.is_empty() {
        return Ok(Json(json!({"ok": true, "job": null})));
    }
    // redrawn layers come only from the browser's uploads (page_redrawn builds those ops itself)
    if b.ops.iter().any(|o| o["op"] == "raster" || o["op"] == "merge_kit" || o["op"] == "clean_image") {
        return Err(err(StatusCode::BAD_REQUEST, "that change is not allowed here"));
    }
    // the image AI (upscale, Manga LaMa) never runs on the server: in the browser or on the person's PC
    if b.ops.iter().any(|o| o["op"] == "redraw" || (o["op"] == "rebase" && o["source"] == "ai")) {
        return Err(err(StatusCode::BAD_REQUEST, "el upscale y Manga LaMa corren en el navegador o en tu PC, no en el servidor"));
    }
    for o in b.ops.iter_mut() {
        if o["op"] == "clean" || o["op"] == "reclean" {
            o["local"] = json!(true);
        }
    }
    // the AI calls (language models, outside image models) are paid from the work's scan's balance: typesetting again
    // (it may need a reading), solving comments, checks, reviews, an image model's clean
    let step = Step::Edit(Value::Array(b.ops));
    let payer = if step.paid() {
        crate::aikey::claude_ok()?;
        let p = pay::start(&app, access.user, &who.0, &q.p)?;
        crate::projectcfg::paid_ok(&app, &q.p)?;
        Some(p)
    } else {
        None
    };
    Ok(Json(json!({"ok": true, "job": app.queue.push_for(&page, vec![step], &who.0, payer)})))
}

#[derive(Deserialize)]
struct PageClearBody {
    /// `text` (its language's texts, `lang`), `clean` or `upscale` (back to the raw's size).
    what: String,
    #[serde(default)]
    lang: String,
}

/// The ops that take a step off a page (the page's menu: Quitar el texto, Quitar la limpieza, Quitar el escalado).
fn clear_ops(b: &PageClearBody) -> Result<Vec<Value>, ApiError> {
    Ok(match b.what.as_str() {
        "text" => {
            library::safe_lang(&b.lang)?;
            vec![json!({"op": "clear", "group": format!("lang_{}", b.lang)})]
        }
        "clean" => vec![json!({"op": "clear", "group": "clean"})],
        "upscale" => vec![json!({"op": "rebase", "source": "raw"})],
        _ => return Err(err(StatusCode::BAD_REQUEST, "what: text, clean o upscale")),
    })
}

/// `POST /api/page/clear?p&ch&pg` {what, lang}: one step taken off the page as a job; the PSD before it is kept in
/// Versiones (every edit's save), so it comes back from there.
async fn page_clear(State(app): S, who: Who, Query(q): Query<Q>, Json(b): Json<PageClearBody>) -> R {
    let page = q.page(&app)?;
    if !page.psd().exists() {
        return Err(err(StatusCode::CONFLICT, "the page has no PSD yet"));
    }
    let ops = clear_ops(&b)?;
    crate::organize::not_busy_page(&app, &q.p, &q.ch, &q.pg)?;
    Ok(Json(json!({"ok": true, "job": app.queue.push(&page, vec![Step::Edit(Value::Array(ops))], &who.0)})))
}

#[derive(Deserialize)]
pub struct OpsBody {
    /// The page's key, when given: the query's page (`p`, `ch`, `pg`) or refused.
    #[serde(default)]
    page: String,
    ops: Vec<Value>,
}

impl OpsBody {
    /// These ops, on the query's page.
    pub fn of(ops: Vec<Value>) -> OpsBody {
        OpsBody { page: String::new(), ops }
    }
}

/// Live ops on a page (docs/realtime.md, phase 3; liveops.rs): every tab on it sees them at once, the page's session
/// takes them a moment after, the PSD is written once the page is quiet. No lock: ops on different layers merge, on
/// the same layer the later one wins and the author it overwrote is told. -> {seq, ops (with their ver), notices}.
pub fn take_ops(app: &App, page: &Page, b: OpsBody, by: &str) -> R {
    if !b.page.is_empty() && b.page != page.key() {
        return Err(err(StatusCode::BAD_REQUEST, "the ops are of another page"));
    }
    if b.ops.len() > 500 {
        return Err(err(StatusCode::PAYLOAD_TOO_LARGE, "at most 500 ops a post"));
    }
    // (the guion's ops: kept and told by projectcfg.rs, a PSD or not)
    let (guion, ops): (Vec<Value>, Vec<Value>) = b.ops.into_iter().partition(|o| o["kind"] == "script");
    let scripts = guion.iter().map(|o| crate::projectcfg::script_op(app, page, o, by)).collect::<Result<Vec<_>, _>>()?;
    if ops.is_empty() && !scripts.is_empty() {
        let seq = app.queue.live.versions(&page.key()).0;
        return Ok(Json(json!({"ok": true, "seq": seq, "epoch": app.queue.live.epoch, "ops": [], "notices": [], "scripts": scripts})));
    }
    if !page.psd().exists() {
        return Err(err(StatusCode::CONFLICT, "the page has no PSD yet"));
    }
    // (the page's text masks: their list kept beside the PSD now, for the page's next read; the op goes on to the tabs and the session)
    for o in ops.iter().filter(|o| o["kind"] == crate::textmasks::KIND) {
        let list = crate::textmasks::check(&o["data"]["list"]).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
        crate::textmasks::save(page, &list).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
    }
    let t = app.queue.post_ops(page, &ops, by).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    // (someone's own words in a layer that followed its guion entry: it stops following, the entry shows both)
    crate::projectcfg::ops_seen(app, page, &t.ops, by);
    // an agent shows where it works by its ops (a person's tab says it itself: api/presence/page)
    if let (Some(name), Some(layer)) = (by.strip_prefix("agente:"), ops.last().and_then(|o| o["layer"].as_str())) {
        crate::presence::on_page(app, &page.key(), by, "", name, None, true, layer, "ops", false);
    }
    Ok(Json(json!({"ok": true, "seq": t.seq, "epoch": app.queue.live.epoch, "ops": t.ops, "notices": t.notices, "scripts": scripts})))
}

#[derive(Deserialize)]
pub struct Since {
    #[serde(default)]
    pub since: u64,
}

/// The page's ops after version `since` (`full`: some left the ring, or the server started again since: pull the
/// page instead), and its layers' versions.
pub fn ops_after(app: &App, page: &Page, n: u64) -> R {
    let key = page.key();
    let (seq, ops) = app.queue.ops_since(&key, n);
    let (_, versions) = app.queue.live.versions(&key);
    Ok(Json(json!({"seq": seq, "epoch": app.queue.live.epoch, "full": ops.is_none(), "ops": ops.unwrap_or_default(), "versions": versions})))
}

async fn ops_post(State(app): S, who: Who, Query(q): Query<Q>, Json(b): Json<OpsBody>) -> R {
    let page = q.page(&app)?;
    take_ops(&app, &page, b, &who.0)
}

async fn ops_get(State(app): S, Query(q): Query<Q>, Query(s): Query<Since>) -> R {
    let page = q.page(&app)?;
    ops_after(&app, &page, s.since)
}

#[derive(Deserialize)]
struct RunBody {
    #[serde(default)]
    from: String,
    #[serde(default)]
    steps: Vec<String>,
    #[serde(default)]
    force: bool,
}

async fn run(State(app): S, who: Who, access: Access, Query(q): Query<Q>, Json(b): Json<RunBody>) -> R {
    let page = q.page(&app)?;
    let steps: Vec<Step> = if b.steps.is_empty() {
        downstream(&page, &b.from, &langs_of(&app, &q.p))
    } else {
        b.steps.iter().map(|s| Step::parse(s).ok_or_else(|| err(StatusCode::BAD_REQUEST, format!("unknown step {s}")))).collect::<Result<_, _>>()?
    };
    if steps.is_empty() {
        return Ok(Json(json!({"ok": true, "job": null, "message": "nothing to do"})));
    }
    let _ = b.force;
    let paid = steps.iter().any(|s| matches!(s, Step::Auto | Step::AutoTo(_) | Step::Translate | Step::TranslateTo(_)));
    let payer = if paid {
        crate::aikey::claude_ok()?;
        let p = pay::start(&app, access.user, &who.0, &q.p)?;
        crate::projectcfg::paid_ok(&app, &q.p)?;
        Some(p)
    } else {
        None
    };
    let by = if paid { "ai".to_string() } else { who.0.clone() };
    let steps = to_free_pc(&app, &q.p, steps);
    let steps = without_check(&app, &q.p, steps);
    Ok(Json(json!({"ok": true, "job": app.queue.push_for(&page, steps, &by, payer)})))
}

/// The automatic flow's AI clean sent to a PC's GPU when one serving the work is connected and free (`local`: its
/// fragments wait for the PC's worker, under a second each there, where the server's CPU took 15-40 s a page); with
/// none free, the server cleans.
fn to_free_pc(app: &App, project: &str, steps: Vec<Step>) -> Vec<Step> {
    // (measured 2026-11-17 on the bench: the server's clean runs beside the lettering and the page was done in 22-28 s;
    // sent to the owner's PC, each fragment's round trip and the PC's other work added 9-45 s. Off until a PC can take a
    // page's fragments at once and give them back as fast: CAPIKOMA_AUTO_ON_PC=1 turns it on)
    if std::env::var("CAPIKOMA_AUTO_ON_PC").as_deref() != Ok("1") {
        return steps;
    }
    let (pcs, _, busy) = app.gpu.connected(Some(project));
    if pcs == 0 || busy >= pcs {
        return steps;
    }
    steps.into_iter().map(with_local).collect()
}

/// The automatic flow with no final check when the work has it off (its Ajustes): every way of starting it, not only
/// ai_start's.
fn without_check(app: &App, project: &str, steps: Vec<Step>) -> Vec<Step> {
    let set = crate::projectcfg::settings(&app.cfg.root, project);
    // (and the sound effects' AI look when the work has it on)
    let add = |u: String, flag: &str, on: bool| if on && !u.split(',').any(|x| x == flag) { format!("{u},{flag}") } else { u };
    steps
        .into_iter()
        .map(|s| match s {
            Step::Auto if set.final_check && !set.sfx_ai => Step::Auto,
            Step::Auto => Step::AutoTo(add(add("all".into(), "nocheck", !set.final_check), "sfxai", set.sfx_ai)),
            Step::AutoTo(u) if matches!(u.split(',').next(), Some("all")) => Step::AutoTo(add(add(u, "nocheck", !set.final_check), "sfxai", set.sfx_ai)),
            s => s,
        })
        .collect()
}

/// An automatic step that cleans, with `local` (its AI clean on a worker).
fn with_local(s: Step) -> Step {
    match s {
        Step::Auto => Step::AutoTo("all,local".into()),
        Step::AutoTo(u) if matches!(u.split(',').next(), Some("all" | "clean")) && !u.split(',').any(|x| x == "local" || x == "noclean") => Step::AutoTo(format!("{u},local")),
        s => s,
    }
}

async fn run_chapter(State(app): S, who: Who, access: Access, Query(q): Query<Q>, Json(b): Json<RunBody>) -> R {
    let proj = library::project(&app.cfg, &q.p)?;
    library::safe_rel(&q.ch)?;
    let from = if b.from.is_empty() { "stale".to_string() } else { b.from.clone() };
    let paid = from == "translate" || from == "auto";
    let payer = if paid {
        crate::aikey::claude_ok()?;
        let p = pay::start(&app, access.user, &who.0, &q.p)?;
        crate::projectcfg::paid_ok(&app, &q.p)?;
        Some(p)
    } else {
        None
    };
    let by = if paid { "ai" } else { who.0.as_str() };
    let mut queued = vec![];
    for pg in library::list_pages(&app.cfg.root.join(&q.p), &q.ch) {
        let page = Page::new(&app.cfg, &q.p, &q.ch, &pg)?;
        let steps = downstream(&page, &from, &proj.langs);
        if !steps.is_empty() {
            let steps = without_check(&app, &q.p, to_free_pc(&app, &q.p, steps));
            queued.push(app.queue.push_for(&page, steps, by, payer.clone()).id);
        }
    }
    Ok(Json(json!({"ok": true, "jobs": queued})))
}

#[derive(Deserialize)]
struct JobsQ {
    /// With a limit: one page (newest first, without logs) and the cursor for the next; without: the whole list.
    limit: Option<usize>,
    before: Option<u64>,
    #[serde(default)]
    project: String,
    #[serde(default)]
    chapter: String,
    #[serde(default)]
    state: String,
}

async fn jobs(State(app): S, access: Access, Query(q): Query<JobsQ>) -> R {
    let Some(limit) = q.limit else { return Ok(Json(json!(app.queue.list().into_iter().filter(|j| access.shown(&j.project)).collect::<Vec<_>>()))) };
    let f = crate::jobs::Filter { project: q.project, chapter: q.chapter, state: q.state };
    if access.only.is_some() {
        // (only its works: the newest ones, without the studio's counts; the same page as anyone's, by the same filter:
        // the state asked for was left out here, and a person's Activos listed the jobs that had ended, logs and all)
        let mut mine: Vec<_> = app.queue.list().into_iter().filter(|j| access.shown(&j.project)).collect();
        mine.sort_by(|a, b| b.id.cmp(&a.id));
        let (mut list, next) = crate::jobs::page_of(mine.iter(), q.before, limit.clamp(1, 100), &f);
        if q.before.is_none() && (f.state.is_empty() || f.state == "active" || f.state == "queued" || f.state == "running") {
            let waiting = app.gpu.waiting_upscales(None).into_iter().filter(|u| access.shown(&u.project) && (f.project.is_empty() || u.project == f.project) && (f.chapter.is_empty() || u.chapter == f.chapter));
            list.splice(0..0, waiting.map(|u| upscale_live(&app, &u)));
        }
        return Ok(Json(json!({"jobs": list, "next": next, "counts": {}})));
    }
    let (mut jobs, next) = app.queue.page(q.before, limit.clamp(1, 100), &f);
    // (the upscales waiting for a PC, on the first page of the list)
    if q.before.is_none() && (f.state.is_empty() || f.state == "active" || f.state == "queued" || f.state == "running") {
        let waiting = app.gpu.waiting_upscales(None).into_iter().filter(|u| access.shown(&u.project) && (f.project.is_empty() || u.project == f.project) && (f.chapter.is_empty() || u.chapter == f.chapter));
        jobs.splice(0..0, waiting.map(|u| upscale_live(&app, &u)));
    }
    Ok(Json(json!({"jobs": jobs, "next": next, "counts": app.queue.counts()})))
}

/// The ids from here up are upscales waiting for a PC's worker, listed among the jobs (they aren't the queue's).
const UPSCALE_JOBS: u64 = 1 << 40;

/// An upscale asked for, replacing the page's own if there was one (that one's watchers told, and the PC on it hears at
/// its next beat). -> its id.
#[allow(clippy::too_many_arguments)]
/// Capishot opens a page of at most this many pixels (its `layer.addImage`): an upscale past it left Fire Punch's
/// p065-066 spread, 4x to 13800 by 9900, a page nobody could open.
pub(crate) const CAPISHOT_MAX_PIXELS: u64 = 100_000_000;

/// The biggest of the scales (4, 2) up to `want` that keeps a raw of `w` by `h` within CAPISHOT_MAX_PIXELS; 1 when none.
pub(crate) fn fitting_scale(w: u64, h: u64, want: u64) -> u64 {
    [4u64, 2].into_iter().find(|s| *s <= want && w * h * s * s <= CAPISHOT_MAX_PIXELS).unwrap_or(1)
}

pub(crate) fn ask_upscale(app: &App, page: &Page, scale: u64, wallet: &str, model: &str, content: &str, by: &str, from: &str, only: &str, opts: &crate::gpu::UpOpts) -> anyhow::Result<u64> {
    let scale = match page.raw_size() {
        Some((w, h)) => {
            let fit = fitting_scale(u64::from(w), u64::from(h), scale);
            if fit < 2 && scale >= 2 {
                anyhow::bail!("La página mide {w} por {h} píxeles: escalada no se podría abrir (Capishot abre hasta {} millones de píxeles).", CAPISHOT_MAX_PIXELS / 1_000_000);
            }
            fit
        }
        None => scale,
    };
    let (id, old) = app.gpu.add_upscale_with(&page.project, &page.chapter, &page.page, scale, "rebase", wallet, model, content, by, from, only, opts)?;
    if let Some(o) = old {
        let _ = app.events.send(crate::Event::Job(Box::new(upscale_job(&o, crate::jobs::State::Canceled))));
    }
    tell_upscale(app, id);
    Ok(id)
}

/// Whoever watches hears how an upscale stands now.
pub(crate) fn tell_upscale(app: &App, id: u64) {
    if let Some(u) = app.gpu.upscale(id) {
        let _ = app.events.send(crate::Event::Job(Box::new(upscale_live(app, &u))));
    }
}

/// A person's name by their handle (the admin's password: "Administrador", as in presence).
pub(crate) fn person_name(app: &App, user: &str) -> String {
    if user == "human" {
        return "Administrador".to_string();
    }
    app.accounts.list().iter().find(|u| u.handle() == user).map_or_else(|| user.to_string(), |u| u.username.clone())
}

/// Whose each worker of a list is, by the person's name (the admin's password: "Administrador", as in presence; a PC
/// of the community: nobody's).
pub(crate) fn name_workers(app: &App, workers: &mut Value) {
    for w in workers.as_array_mut().into_iter().flatten() {
        let user = w["user"].as_str().unwrap_or_default().to_string();
        w["person"] = json!(if user.is_empty() { String::new() } else { person_name(app, &user) });
    }
}

/// An upscale as it stands: running while a worker holds it, with who and how far; else waiting, for whom and after what.
pub(crate) fn upscale_live(app: &App, u: &crate::gpu::Upscale) -> crate::jobs::Job {
    let mut now = app.gpu.upscale_now(u);
    for pc in [&mut now.holder, &mut now.only, &mut now.failed].into_iter().flatten() {
        pc.person = person_name(app, &pc.person);
    }
    let running = now.holder.is_some();
    let mut j = upscale_job(u, if running { crate::jobs::State::Running } else { crate::jobs::State::Queued });
    j.started = now.holder.as_ref().map_or(0, |h| h.since);
    j.gpu = Some(now);
    j
}

/// An upscale taken off the tray (Cancelar in Trabajos, an agent's do=cancel_upscale): whoever watches sees it end.
pub(crate) fn cancel_upscale(app: &App, u: &crate::gpu::Upscale) -> Result<crate::jobs::Job, ApiError> {
    app.gpu.remove_upscale(u.id)?;
    let j = upscale_job(u, crate::jobs::State::Canceled);
    let _ = app.events.send(crate::Event::Job(Box::new(j.clone())));
    Ok(j)
}

/// An upscale as a job: Trabajos shows it, Cancelar takes it off the tray.
fn upscale_job(u: &crate::gpu::Upscale, state: crate::jobs::State) -> crate::jobs::Job {
    crate::jobs::Job {
        id: UPSCALE_JOBS + u.id,
        project: u.project.clone(),
        chapter: u.chapter.clone(),
        page: u.page.clone(),
        steps: vec![Step::Edit(json!([{"op": "rebase", "source": "worker", "scale": u.scale, "from": u.from, "reduce": u.opts.reduce}]))],
        current: 0,
        state,
        log: String::new(),
        warnings: vec![],
        error: None,
        said: false,
        by: u.by.clone(),
        wallet: None,
        payer: String::new(),
        created: u.created,
        started: 0,
        ended: if matches!(state, crate::jobs::State::Queued | crate::jobs::State::Running) { 0 } else { library::ms(Some(std::time::SystemTime::now())) },
        gpu: None,
    }
}

/// A job of a work the caller may open.
fn job_of(app: &App, access: &Access, id: u64) -> Result<crate::jobs::Job, ApiError> {
    app.queue.get(id).filter(|j| access.ok(&j.project)).ok_or_else(|| err(StatusCode::NOT_FOUND, "no such job"))
}

async fn job_get(State(app): S, access: Access, Path(id): Path<u64>) -> R {
    // (an upscale on the tray: its log says how it stands, the rest is its row)
    if id > UPSCALE_JOBS {
        let u = app.gpu.upscale(id - UPSCALE_JOBS).filter(|u| access.ok(&u.project)).ok_or_else(|| err(StatusCode::NOT_FOUND, "no such job"))?;
        let mut j = upscale_live(&app, &u);
        let now = j.gpu.clone().unwrap_or_default();
        let mut log = match &now.holder {
            Some(h) => format!("{} lo tiene desde hace {} s.", h.label, crate::store::now_ms().saturating_sub(h.since) / 1000),
            None => "Esperando a que una PC con Capikoma lo tome.".to_string(),
        };
        if let (Some(f), Some(why)) = (&now.failed, app.gpu.upscale_failure(u.id)) {
            log.push_str(&format!("\nFalló en {}: {why}", f.label));
        }
        j.log = log;
        return Ok(Json(json!(j)));
    }
    job_of(&app, &access, id).map(|j| Json(json!(j)))
}

#[derive(Deserialize)]
struct ClearBody {
    #[serde(default)]
    project: String,
    #[serde(default)]
    chapter: String,
    /// `done`, `failed` (with canceled) or empty for every finished job.
    #[serde(default)]
    state: String,
    /// Only jobs that ended before this time (ms).
    older_than: Option<u64>,
}

/// Forgets finished jobs (a long list is noise; the files they made stay).
async fn jobs_clear(State(app): S, access: Access, Json(b): Json<ClearBody>) -> R {
    if access.only.is_some() && (b.project.is_empty() || !access.ok(&b.project)) {
        return Err(err(StatusCode::FORBIDDEN, "elige una de tus obras"));
    }
    let f = crate::jobs::Filter { project: b.project, chapter: b.chapter, state: b.state };
    Ok(Json(json!({"removed": app.queue.clear(&f, b.older_than)})))
}

async fn job_cancel(State(app): S, access: Access, Path(id): Path<u64>) -> R {
    if id > UPSCALE_JOBS {
        let u = app.gpu.upscale(id - UPSCALE_JOBS).filter(|u| access.ok(&u.project)).ok_or_else(|| err(StatusCode::NOT_FOUND, "no such job"))?;
        return Ok(Json(json!(cancel_upscale(&app, &u)?)));
    }
    job_of(&app, &access, id)?;
    app.queue.cancel(id).map(|j| Json(json!(j))).ok_or_else(|| err(StatusCode::NOT_FOUND, "no such job"))
}

async fn job_retry(State(app): S, who: Who, access: Access, Path(id): Path<u64>) -> R {
    job_of(&app, &access, id)?;
    // (a paid job retried is paid again by its work's scan, as the one retrying it may)
    let mut payer = None;
    if let Some(j) = app.queue.get(id).filter(|j| j.wallet.is_some()) {
        payer = Some(pay::start(&app, access.user, &who.0, &j.project)?);
        crate::projectcfg::paid_ok(&app, &j.project)?;
    }
    app.queue.retry(id, payer).map(|j| Json(json!(j))).ok_or_else(|| err(StatusCode::NOT_FOUND, "no such job"))
}

async fn events(State(app): S, access: Access) -> impl IntoResponse {
    let rx = app.events.subscribe();
    let stream = tokio_stream::wrappers::BroadcastStream::new(rx).filter_map(move |e| {
        let (access, app) = (access.clone(), app.clone());
        async move {
        let e = e.ok()?;
        // only what happens in the works of the scan the person is on, as it stands now, however long this connection lasts
        let here = |project: &str| access.user.is_none_or(|u| app.capibara.shows(u, project));
        let seen = match &e {
            crate::Event::Job(j) => here(&j.project),
            crate::Event::Page { key }
            | crate::Event::Agent { key, .. }
            | crate::Event::Ops { key, .. }
            | crate::Event::Here { key, .. } => here(key.split('/').next().unwrap_or("")),
            crate::Event::Library { project, .. } | crate::Event::Tags { project, .. } | crate::Event::Capibot { project, .. } | crate::Event::Fetch { project, .. } => here(project),
            // (the list itself is asked for: gpu_status hides the pages of works it can't open)
            crate::Event::Compute => true,
            crate::Event::Presence { project } => project.is_empty() || here(project),
        };
        if !seen {
            return None;
        }
        let data = serde_json::to_string(&e).ok()?;
        Some(Ok::<_, std::convert::Infallible>(axum::response::sse::Event::default().data(data)))
        }
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

// ---- notes, review, history ----

async fn notes(State(app): S, Query(q): Query<Q>) -> R {
    library::project(&app.cfg, &q.p)?;
    Ok(Json(json!(app.store.notes(&q.p, if q.ch.is_empty() { None } else { Some(&q.ch) }))))
}

#[derive(Deserialize)]
struct NewNote {
    chapter: String,
    page: String,
    layer: String,
    #[serde(default)]
    step: String,
    rect: [f64; 4],
    text: String,
}

async fn add_note(State(app): S, who: Who, Query(q): Query<Q>, Json(n): Json<NewNote>) -> R {
    let page = Page::new(&app.cfg, &q.p, &n.chapter, &n.page)?;
    if n.text.trim().is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "empty note"));
    }
    let note = app.store.add_note(
        &q.p,
        Note {
            id: String::new(),
            chapter: n.chapter,
            page: n.page,
            layer: n.layer,
            step: n.step,
            rect: n.rect.map(|v| v.clamp(0.0, 1.0)),
            text: n.text.trim().to_string(),
            status: NoteStatus::Open,
            reply: String::new(),
            author: who.0.clone(),
            created: 0,
            updated: 0,
        },
    )?;
    let _ = app.events.send(Event::Page { key: page.key() });
    Ok(Json(json!(note)))
}

#[derive(Deserialize)]
struct EditNote {
    status: Option<NoteStatus>,
    reply: Option<String>,
    text: Option<String>,
}

async fn edit_note(State(app): S, Path(id): Path<String>, Query(q): Query<Q>, Json(e): Json<EditNote>) -> R {
    library::project(&app.cfg, &q.p)?;
    let n = app.store.update_note(&q.p, &id, e.status, e.reply, e.text)?;
    let _ = app.events.send(Event::Page { key: format!("{}/{}/{}", q.p, n.chapter, n.page) });
    Ok(Json(json!(n)))
}

async fn delete_note(State(app): S, Path(id): Path<String>, Query(q): Query<Q>) -> R {
    library::project(&app.cfg, &q.p)?;
    app.store.delete_note(&q.p, &id)?;
    Ok(Json(json!({"ok": true})))
}

#[derive(Deserialize)]
struct ReviewBody {
    lang: String,
    state: Option<Review>,
}

async fn review(State(app): S, Query(q): Query<Q>, Json(b): Json<ReviewBody>) -> R {
    let page = q.page(&app)?;
    if !["clean", "up", "mask"].contains(&b.lang.as_str()) {
        library::safe_lang(&b.lang)?;
    }
    app.store.set_review(&q.p, &q.ch, &q.pg, &b.lang, b.state)?;
    let _ = app.events.send(Event::Page { key: page.key() });
    Ok(Json(json!({"ok": true})))
}

async fn history(State(app): S, Query(q): Query<Q>) -> R {
    let page = q.page(&app)?;
    Ok(Json(json!(named_history(&app, &page))))
}

/// The page's versions with who made each in words (`name`): an account's name (its handle signs the file), an
/// agent's (`agente:Claude`: Claude); none for the pipeline's own (`ai`, `restore`) and `human` (the operators'
/// password, and the versions from before names were kept whole, whose name was lost: the app says «una persona»).
fn named_history(app: &App, page: &Page) -> Vec<crate::store::HistoryEntry> {
    let users = app.accounts.list();
    let mut list = app.store.history(page);
    for e in &mut list {
        e.name = version_name(&e.by, &users);
    }
    list
}

fn version_name(by: &str, users: &[crate::accounts::User]) -> String {
    if let Some(a) = by.strip_prefix("agente:") {
        return a.to_string();
    }
    match by {
        "" | "human" | "ai" | "restore" | "agent" | "check" => String::new(),
        b => match users.iter().find(|u| u.handle() == b) {
            Some(u) => u.username.clone(),
            // (a version from before names were kept whole: `agente:bench` was saved as `agentebench`)
            None => b.strip_prefix("agente").filter(|a| !a.is_empty()).unwrap_or(b).to_string(),
        },
    }
}

async fn history_item() -> R {
    Err(err(StatusCode::BAD_REQUEST, "PSD versions can only be restored"))
}

async fn history_restore(State(app): S, who: Who, Query(q): Query<Q>) -> R {
    let page = q.page(&app)?;
    if q.id.contains(['/', '\\']) || q.id.contains("..") {
        return Err(err(StatusCode::BAD_REQUEST, "unknown history entry"));
    }
    // (a guion an agent replaced whole: written back as its author's write, the pins with it)
    if let Some(lang) = q.id.strip_prefix("script.").and_then(|r| r.split('@').next()) {
        let old: crate::script::Stored = app.store.history_read(&page, &q.id).ok().and_then(|b| serde_json::from_slice(&b).ok()).ok_or_else(|| err(StatusCode::NOT_FOUND, "unknown history entry"))?;
        let body = crate::projectcfg::ScriptBody { text: Some(old.text), pins: Some(old.entries.iter().map(|e| e.item).collect()), ..Default::default() };
        let v = crate::projectcfg::script_write(&app, &page, lang, body, &who.0)?;
        return Ok(Json(json!({"ok": true, "kind": "script", "version": v.0["version"]})));
    }
    if !q.id.starts_with("psd@") {
        return Err(err(StatusCode::BAD_REQUEST, "unknown history entry"));
    }
    let job = app.queue.push(&page, vec![Step::Restore(q.id.clone())], &who.0);
    Ok(Json(json!({"ok": true, "kind": "psd", "job": job})))
}

// ---- AI: one call per page (page.py auto), only for pages with no work yet ----

/// One line of ai-spend.jsonl's cost to us: image work on the server carries it, AI calls are priced by their tokens.
pub(crate) fn line_usd(app: &App, v: &Value) -> f64 {
    v["usd"].as_f64().unwrap_or_else(|| {
        let pr = app.cfg.price(v["model"].as_str().unwrap_or(""));
        // prompt-cache reads and writes are priced apart (the work's rules, cached per work); fast mode
        // (Opus, `speed: fast`) costs twice the standard rate
        let fast = if v["speed"].as_str() == Some("fast") { 2.0 } else { 1.0 };
        fast * (v["input"].as_f64().unwrap_or(0.0) * pr[0]
            + v["output"].as_f64().unwrap_or(0.0) * pr[1]
            + v["cache_read"].as_f64().unwrap_or(0.0) * pr[2]
            + v["cache_write"].as_f64().unwrap_or(0.0) * pr[3])
            / 1e6
    })
}

/// What the AI has cost: `.capikoma/ai-spend.jsonl` of every project ({at, page, model, input, output}).
fn ai_spent(app: &App) -> Value {
    let mut total = 0.0;
    let mut by_day: std::collections::BTreeMap<String, f64> = Default::default();
    let mut by_project: std::collections::BTreeMap<String, f64> = Default::default();
    // per chapter ("project/chapter") and per page ("project/chapter/page"): the page field is "chapter/page"
    let mut by_chapter: std::collections::BTreeMap<String, f64> = Default::default();
    let mut by_page: std::collections::BTreeMap<String, f64> = Default::default();
    for p in library::list_projects(&app.cfg) {
        let Ok(text) = std::fs::read_to_string(app.cfg.root.join(&p).join(".capikoma").join("ai-spend.jsonl")) else { continue };
        for l in text.lines() {
            let Ok(v) = serde_json::from_str::<Value>(l) else { continue };
            let usd = line_usd(app, &v);
            total += usd;
            *by_project.entry(p.clone()).or_default() += usd;
            if let Some(pg) = v["page"].as_str().filter(|s| s.contains('/')) {
                *by_page.entry(format!("{p}/{pg}")).or_default() += usd;
                if let Some((ch, _)) = pg.rsplit_once('/') {
                    *by_chapter.entry(format!("{p}/{ch}")).or_default() += usd;
                }
            }
            let day = v["day"].as_str().unwrap_or("").to_string();
            *by_day.entry(day).or_default() += usd;
        }
    }
    json!({"total": total, "by_day": by_day, "by_project": by_project, "by_chapter": by_chapter, "by_page": by_page})
}

/// Every spend line of every work, archived ones too (a work archived still paid what it spent): (work, line, its cost to us).
fn spend_lines(app: &App) -> Vec<(String, Value, f64)> {
    let mut out = vec![];
    // (and what the people's PCs asked of the paid AI: aiproxy.rs)
    let pc = (crate::aiproxy::WORK.to_string(), crate::aiproxy::spend_file(&app.cfg.root));
    let works = crate::capibara::work_dirs(&app.cfg.root).into_iter().map(|(p, d)| (p, d.join(".capikoma").join("ai-spend.jsonl")));
    for (p, file) in works.chain(std::iter::once(pc)) {
        let Ok(text) = std::fs::read_to_string(&file) else { continue };
        for l in text.lines() {
            let Ok(v) = serde_json::from_str::<Value>(l) else { continue };
            let usd = line_usd(app, &v);
            out.push((p.clone(), v, usd));
        }
    }
    out
}

/// What each wallet's spend lines cost us.
pub(crate) fn spent_by_wallet(app: &App) -> std::collections::BTreeMap<String, f64> {
    let mut m = std::collections::BTreeMap::new();
    for (_, v, usd) in spend_lines(app) {
        *m.entry(v["wallet"].as_str().unwrap_or("studio").to_string()).or_default() += usd;
    }
    m
}

/// Each wallet's balance now (added − its cost × margin), read once: what the scans' views and the start rule read.
pub(crate) fn wallet_left(app: &App) -> impl Fn(&str) -> f64 {
    let (added, spent) = (app.credits.added(), spent_by_wallet(app));
    move |w: &str| added.get(w).copied().unwrap_or(0.0) - crate::credits::price(spent.get(w).copied().unwrap_or(0.0))
}

/// What a wallet has left, in USD (the job runner's check before each paid job).
pub fn credits_left(app: &App, wallet: &str) -> f64 {
    if wallet == PC_WALLET {
        return f64::MAX;
    }
    wallet_left(app)(wallet)
}

/// A paid job refused at its start: its scan's balance ran out after it was queued.
pub(crate) const NO_BALANCE_JOB: &str = "El scan se quedó sin saldo de Capikoma antes de este trabajo: recarga desde las ganancias del scan en Capibara Traductor.";

/// Paying for anything paid on a work, in one place (credits.rs). It starts only when the server's paid AI is on, the
/// work has a scan, the person has `puedeGastar` on it (the administrator's password always may) and the scan's
/// Capikoma balance is above zero; what runs then is charged in full by its spend lines as each call returns, even if
/// that leaves the balance a little below zero, and nothing new starts until a top-up.
pub(crate) mod pay {
    use super::*;

    /// No balance left: the app shows Recargar beside it.
    pub(crate) const NO_BALANCE: StatusCode = StatusCode::PAYMENT_REQUIRED;

    /// The start rule, given what's known: the scan's name and `puedeGastar` (None: the administrator's password) and
    /// the balance. -> refused, why in Spanish.
    pub(crate) fn rule(scan_name: &str, may: Option<bool>, left: f64) -> Result<(), ApiError> {
        if may == Some(false) {
            return Err(err(StatusCode::FORBIDDEN, format!("No tienes permiso para gastar el saldo de Capikoma de {scan_name}. Pídeselo al dueño del scan.")));
        }
        if left.is_nan() || left <= 0.0 {
            return Err(err(NO_BALANCE, format!("{scan_name} no tiene saldo de Capikoma. Recarga desde las ganancias del scan en Capibara Traductor.")));
        }
        Ok(())
    }

    /// Something paid on `project` asked by `user` (None: the password), `who` their name. -> who pays, or why not.
    pub(crate) fn start(app: &App, user: Option<u64>, who: &str, project: &str) -> Result<crate::credits::Payer, ApiError> {
        paid_ai_ok(app)?;
        crate::health::room(app)?;
        if let Some(p) = pc_payer(who) {
            return Ok(p);
        }
        // (a server of its own, no Capibara behind it: its keys are its own, nothing to charge: capikoma-server)
        if !app.capibara.configured() && app.token.is_empty() || std::env::var("CAPIKOMA_OWN_KEYS").is_ok_and(|v| v == "1") {
            return Ok(crate::credits::Payer { wallet: PC_WALLET.into(), scan: 0, scan_name: "este servidor".into(), who: who.to_string() });
        }
        let scan = app.capibara.scan_of(project).ok_or_else(|| err(StatusCode::FORBIDDEN, "Esta obra no pertenece a ningún scan: no tiene saldo de Capikoma que gastar."))?;
        let (name, may) = match user {
            None => (app.capibara.scan_name(scan).unwrap_or_else(|| format!("Scan {scan}")), None),
            Some(u) => {
                let crate::capibara::Standing::Known(k) = app.capibara.access_standing(u) else { return Err(err(StatusCode::SERVICE_UNAVAILABLE, crate::capibara::CANT_CHECK)) };
                let s = k.scans.iter().find(|s| s.id == scan);
                (s.map(|s| s.nombre.clone()).filter(|n| !n.is_empty()).unwrap_or_else(|| format!("Scan {scan}")), Some(s.is_some_and(|s| s.puede_gastar)))
            }
        };
        let wallet = crate::credits::scan_wallet(scan);
        rule(&name, may, credits_left(app, &wallet))?;
        Ok(crate::credits::Payer { wallet, scan, scan_name: name, who: who.to_string() })
    }

    /// A run's calls that returned so far, by their spend lines in `project` (`run` their run's id): (what they cost us, what
    /// was charged).
    pub(crate) fn run_paid(app: &App, project: &str, run: u64) -> (f64, f64) {
        let run = run.to_string();
        let text = std::fs::read_to_string(app.cfg.root.join(project).join(".capikoma").join("ai-spend.jsonl")).unwrap_or_default();
        let cost: f64 = text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["run"].as_str() == Some(run.as_str())).map(|v| line_usd(app, &v)).sum();
        (cost, crate::credits::price(cost))
    }
}

/// Capikoma on a person's PC (`CAPIKOMA_AI_VIA` set): its paid AI asks the official server, which checks the
/// balance and charges it (aiproxy.rs); nothing is checked or charged here. -> its payer, or None on a server.
pub(crate) fn pc_payer(who: &str) -> Option<crate::credits::Payer> {
    std::env::var("CAPIKOMA_AI_VIA").ok().filter(|v| !v.trim().is_empty())?;
    Some(crate::credits::Payer { wallet: PC_WALLET.into(), scan: 0, scan_name: "tu scan".into(), who: who.to_string() })
}

/// The wallet of a PC's paid jobs: charged on the official server, never short here.
pub(crate) const PC_WALLET: &str = "pc";

/// Capikoma's own paid AI, refused while the server has it off (`paid_ai`, `CAPIKOMA_PAID_AI=1` turns it on).
pub(crate) fn paid_ai_ok(app: &App) -> Result<(), ApiError> {
    if app.cfg.paid_ai {
        return Ok(());
    }
    Err(err(StatusCode::FORBIDDEN, "la IA de pago de Capikoma no está disponible en este servidor: usa las herramientas manuales o tu propio agente"))
}

#[derive(Deserialize)]
struct BillingQ {
    #[serde(default)]
    scan: Option<i64>,
    /// The person's offset from UTC, in minutes (UTC-5: -300): the days are theirs. None: UTC (an app before 3.61).
    #[serde(default)]
    tz: Option<i64>,
}

/// `GET /api/billing?scan=`: Facturación del scan (none: the one the person is on), for who has `puedeGastar` on it and
/// the operators. The top-ups are read first, so one just made shows. -> credits.rs `billing`, with the scan's name.
async fn billing(State(app): S, who: Who, access: Access, admin: Admin, Query(q): Query<BillingQ>) -> R {
    let scan = q.scan.or(access.scan).ok_or_else(|| err(StatusCode::BAD_REQUEST, "¿De qué scan?"))?;
    let mut name = app.capibara.scan_name(scan);
    if let Some(u) = access.user {
        let crate::capibara::Standing::Known(k) = app.capibara.access_standing(u) else { return Err(err(StatusCode::SERVICE_UNAVAILABLE, crate::capibara::CANT_CHECK)) };
        let s = k.scans.iter().find(|s| s.id == scan);
        if !admin.0 && !s.is_some_and(|s| s.puede_gastar) {
            return Err(err(StatusCode::FORBIDDEN, "Solo quien puede gastar el saldo del scan ve su facturación."));
        }
        name = s.map(|s| s.nombre.clone()).or(name);
    } else if !who.1 {
        return Err(err(StatusCode::FORBIDDEN, "Solo quien puede gastar el saldo del scan ve su facturación."));
    }
    app.capibara.recargas_now(&app.credits).await;
    let wallet = crate::credits::scan_wallet(scan);
    let mut titles: std::collections::HashMap<String, String> = Default::default();
    let spends: Vec<crate::credits::Spend> = spend_lines(&app)
        .into_iter()
        .filter(|(_, v, _)| v["wallet"].as_str() == Some(wallet.as_str()))
        .map(|(p, v, cost)| {
            let work = titles.entry(p.clone()).or_insert_with(|| library::rules_obra(&app.cfg.root.join(&p)).get("titulo").and_then(|v| v.as_str()).map(str::to_string).unwrap_or_else(|| p.clone())).clone();
            crate::credits::Spend {
                at: v["at"].as_u64().unwrap_or(0),
                // (the person's own day when the app says where it is: a call at 23:30 in Lima is that day's)
                day: match (q.tz.filter(|m| m.abs() <= 14 * 60), v["at"].as_i64()) {
                    (Some(m), Some(at)) => day_of(at + m * 60_000),
                    _ => v["day"].as_str().unwrap_or("").to_string(),
                },
                who: v["by"].as_str().unwrap_or("").to_string(),
                work,
                page: v["page"].as_str().unwrap_or("").to_string(),
                model: v["model"].as_str().unwrap_or("").to_string(),
                what: v["what"].as_str().unwrap_or("").to_string(),
                cost,
            }
        })
        .collect();
    let mut v = crate::credits::billing(&app.credits.grants(), &spends, &wallet);
    v["scan"] = json!(scan);
    v["nombre"] = json!(name.unwrap_or_else(|| format!("Scan {scan}")));
    Ok(Json(v))
}

#[derive(Deserialize)]
struct GrantBody {
    scan: i64,
    usd: f64,
    #[serde(default)]
    note: String,
}

/// An operator adds or, negative, takes credits on a scan's balance, with a note: a refund is one of these.
async fn credits_grant(State(app): S, who: Who, admin: Admin, Json(b): Json<GrantBody>) -> R {
    if !admin.0 {
        return Err(err(StatusCode::FORBIDDEN, "Solo los operadores de Capikoma ajustan un saldo a mano."));
    }
    // (a Group's id is negative: groups.rs)
    if b.scan == 0 || !b.usd.is_finite() || b.usd == 0.0 || b.usd.abs() > 100_000.0 {
        return Err(err(StatusCode::BAD_REQUEST, "Scan o monto inválido."));
    }
    if b.note.trim().is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "Escribe por qué: queda en la facturación del scan."));
    }
    let wallet = crate::credits::scan_wallet(b.scan);
    app.credits.grant(&wallet, b.usd, b.note.trim(), &who.0)?;
    let left = credits_left(&app, &wallet);
    Ok(Json(json!({"scan": b.scan, "left": left})))
}

/// Every scan's balance (operators): added, charged, left, its name when someone's `equipos` said it.
async fn credits_all(State(app): S, admin: Admin) -> R {
    if !admin.0 {
        return Err(err(StatusCode::FORBIDDEN, "Solo los operadores de Capikoma ven el saldo de todos los scans."));
    }
    let spent = spent_by_wallet(&app);
    let added = app.credits.added();
    let keys: std::collections::BTreeSet<&String> = added.keys().chain(spent.keys()).filter(|k| crate::credits::scan_of_wallet(k).is_some()).collect();
    let out: Vec<Value> = keys
        .into_iter()
        .map(|k| {
            let mut v = crate::credits::summary(added.get(k).copied().unwrap_or(0.0), spent.get(k).copied().unwrap_or(0.0));
            let scan = crate::credits::scan_of_wallet(k).unwrap_or(0);
            v["scan"] = json!(scan);
            v["name"] = json!(app.capibara.scan_name(scan).unwrap_or_else(|| format!("Scan {scan}")));
            v
        })
        .collect();
    Ok(Json(json!(out)))
}

async fn ai_status(State(app): S) -> R {
    let c = &app.cfg;
    let key = crate::config::read_secret("ANTHROPIC_API_KEY", &c.ai.key_file).is_some();
    Ok(Json(json!({"configured": key, "paid_ai": c.paid_ai, "model": c.ai.model, "effort": c.ai.effort, "spent": ai_spent(&app), "margin": crate::credits::MARGIN})))
}

/// One-time at start (remove after 2026-12-01): what `studio` has left goes to Capibara Originals' scan (credits.rs).
pub(crate) fn studio_to_scan_once(app: &App) {
    let mark = app.cfg.state_dir().join("studio_to_scan");
    if mark.exists() {
        return;
    }
    crate::credits::studio_to_scan(&app.credits, &spent_by_wallet(app));
    if let Err(e) = std::fs::write(&mark, b"1") {
        tracing::error!("one-time: {}: {e}", mark.display());
    }
}

#[derive(Deserialize)]
struct AiStart {
    project: String,
    chapter: String,
    /// Pages to do; empty = every page of the chapter still missing a step up to `until`.
    #[serde(default)]
    pages: Vec<String>,
    /// How far: `upscale` · `clean` · `all` (default).
    #[serde(default)]
    until: String,
    /// Where the image AI (upscale, Manga LaMa) runs: `server` (default, paid) or `local` (the browser, free).
    #[serde(default)]
    image: String,
    /// The step done again from scratch (its layers go first; the version before stays revertible).
    #[serde(default)]
    redo: bool,
    /// The upscale's model (Capishot's id, `auto` by the page), what the page is (`auto` | `grayscale` | `color`) and
    /// its scale (2 or 4; 0 = the work's, or 2); `from`: `clean` upscales the page's clean view, not its raw.
    #[serde(default)]
    model: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    scale: u64,
    #[serde(default)]
    from: String,
    /// The upscale only for this worker (a PC's token name: "on this PC").
    #[serde(default)]
    only: String,
    /// The upscale's other options, each page's sizes from them at hand-out.
    #[serde(flatten)]
    opts: crate::gpu::UpOpts,
    /// The person cleans the page (by hand or uploading their clean): the AI goes on to the texts over it.
    #[serde(default)]
    noclean: bool,
    /// No final check of the finished page.
    #[serde(default)]
    nocheck: bool,
    /// A thorough final review that leaves its comments (agent.py review_page).
    #[serde(default)]
    review: bool,
    /// The agent applies every open comment of the page (agent.py fix_notes).
    #[serde(default)]
    fix: bool,
    /// A page too big to open (past CAPISHOT_MAX_PIXELS) upscaled again from its raw at the biggest scale that
    /// opens, whatever the work's rule: Fire Punch's p065-066 spread, 4x to 13800 by 9900.
    #[serde(default)]
    refit: bool,
}

async fn ai_start(State(app): S, who: Who, access: Access, Json(b): Json<AiStart>) -> R {
    access.check(&b.project)?;
    let proj = library::project(&app.cfg, &b.project)?;
    let until = if b.until.is_empty() { "all" } else { b.until.as_str() };
    // (an upscale alone runs on a PC's upscaler, no Claude: it goes on while Claude's key is refused)
    if until != "upscale" {
        crate::aikey::claude_ok()?;
    }
    // `worker`: the image AI on a PC running worker/ (its GPU): like the browser's, but nobody needs to keep a tab open
    let worker = b.image == "worker";
    // (never on the server: the browser's, unless a PC's worker takes it)
    let local = true;
    // a work with Claude's final look turned off (Proyecto, Ajustes) never gets it
    let set_ = crate::projectcfg::settings(&app.cfg.root, &b.project);
    let nocheck = b.nocheck || !set_.final_check;
    let flags: String = [(local, ",local"), (b.redo, ",redo"), (b.noclean, ",noclean"), (nocheck, ",nocheck"), (b.review, ",review"), (b.fix, ",fix"), (set_.sfx_ai, ",sfxai")]
        .iter()
        .filter(|(on, _)| *on)
        .map(|(_, f)| *f)
        .collect();
    let step = Step::parse(&format!("auto:{until}{flags}")).ok_or_else(|| err(StatusCode::BAD_REQUEST, "until: upscale, clean o all"))?;
    // an upscale alone is free (no AI calls)
    let payer = if until != "upscale" {
        let p = pay::start(&app, access.user, &who.0, &b.project)?;
        crate::projectcfg::paid_ok(&app, &b.project)?;
        Some(p)
    } else {
        None
    };
    // what a page with its PSD still lacks (from the layer tree cache; unknown = let page.py look)
    let lacks = |page: &Page| -> bool {
        if until == "upscale" {
            return false;
        }
        if until == "mask" {
            return !page.mask_file().exists();
        }
        let Some(v) = std::fs::read(page.layers_cache()).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else { return true };
        let n = |g: &str| v["groups"][g]["children"].as_array().map_or(0, |a| a.len());
        (n("clean") == 0 && !b.noclean) || (until == "all" && proj.langs.iter().any(|l| n(&format!("lang_{l}")) == 0))
    };
    library::safe_rel(&b.chapter)?;
    let all = library::list_pages(&app.cfg.root.join(&b.project), &b.chapter);
    let mut jobs = vec![];
    let mut upscales = vec![];
    let mut skipped = 0;
    // (an upscale only of what the work upscales, at its scale: its owner decided)
    if until == "upscale" && !b.refit {
        if let Some(why) = crate::projectcfg::upscale_refused(&app.cfg.root, &b.project, b.from == "clean", b.scale) {
            return Err(err(StatusCode::FORBIDDEN, why));
        }
    }
    for pg in all {
        if !b.pages.is_empty() && !b.pages.contains(&pg) {
            continue;
        }
        let page = Page::new(&app.cfg, &b.project, &b.chapter, &pg)?;
        if b.pages.is_empty() && page.psd().exists() && !lacks(&page) && !(b.review || b.fix) {
            continue;
        }
        // the person asked: a new base made on a PC (the page takes its size, the layers follow); a page whose PSD is
        // on its way gets it after
        if until == "upscale" {
            if !worker {
                return Err(err(StatusCode::BAD_REQUEST, "El escalado corre en una PC con Capikoma, no en el servidor."));
            }
            let mut scale = if b.scale > 1 { b.scale } else { upscale_plan(&app, &page)["scale"].as_u64().unwrap_or(2) };
            b.opts.check().map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
            let mut clean = b.from == "clean";
            if b.refit {
                // (only a page past the limit, and only when no cleaning went into its base: from the raw it would go)
                let (Some((pw, ph)), Some((rw, rh))) = (page.psd_size(), page.raw_size()) else {
                    return Err(err(StatusCode::CONFLICT, "La página todavía no tiene tamaño para revisar."));
                };
                if u64::from(pw) * u64::from(ph) <= CAPISHOT_MAX_PIXELS {
                    return Err(err(StatusCode::CONFLICT, "Esta página ya se puede abrir: no hace falta escalarla de nuevo."));
                }
                if !page.base_inside().1.is_empty() {
                    return Err(err(StatusCode::CONFLICT, "La limpieza de esta página está dentro de la base escalada: usa Revertir en Base y escálala de nuevo."));
                }
                scale = fitting_scale(u64::from(rw), u64::from(rh), 4);
                clean = false;
            }
            if let Some(why) = page.clean_upscale_blocked(scale as f64).filter(|_| clean && !b.refit) {
                // (one page says why; a chapter goes on with those that can)
                if b.pages.len() == 1 {
                    return Err(err(StatusCode::CONFLICT, why));
                }
                skipped += 1;
                continue;
            }
            let only = if b.only.is_empty() {
                String::new()
            } else {
                app.gpu.worker_of_token(&b.only).ok_or_else(|| err(StatusCode::BAD_REQUEST, "Esta PC no está conectada al servidor como PC con GPU. Vuelve a entrar en Capikoma y prueba de nuevo."))?
            };
            app.queue.init_missing(&page);
            upscales.push(ask_upscale(&app, &page, scale, &crate::credits::work_wallet(&app.cfg.root, &b.project).unwrap_or_default(), &b.model, &b.content, &who.0, if clean { "clean" } else { "" }, &only, &b.opts)?);
            continue;
        }
        // (a page whose PSD is not made yet: its init first, the run after it on the page's queue)
        app.queue.init_missing(&page);
        // (the payer only for paid steps: the job runner refuses a paid job when its scan's balance is spent)
        jobs.push(app.queue.push_for(&page, vec![step.clone()], "ai", payer.clone().filter(|_| step.paid())).id);
    }
    let (pcs, browsers, _) = app.gpu.connected(Some(&b.project));
    Ok(Json(json!({"ok": true, "jobs": jobs, "gpu_upscales": upscales, "gpu_workers": pcs + browsers, "skipped": skipped})))
}

/// A query value, percent-encoded.
fn enc(v: &str) -> String {
    v.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

// ---- the GPU tray (gpu.rs): image AI done by worker/ on someone's PC ----

#[derive(Deserialize)]
struct GpuNextQ {
    #[serde(default)]
    kinds: String,
    /// Seconds to hold the request open while there is nothing (at most 30): the PC starts as soon as work appears
    /// instead of at its next ask.
    #[serde(default)]
    wait: u64,
    /// A person's browser serving as a worker: its own id (kept in the browser) and what it is called.
    #[serde(default)]
    bid: String,
    #[serde(default)]
    label: String,
    /// The tab of that browser asking (one per page load).
    #[serde(default)]
    tab: String,
    /// The work open in it (its tasks first) and whether it serves only that one.
    #[serde(default)]
    prefer: String,
    #[serde(default)]
    only: String,
    /// The Capikoma Desktop's version (a PC).
    #[serde(default)]
    v: String,
    /// «Toma trabajo de» of a PC ([`Takes`]): `all`, `capibara`, `scan` (the default) or `mine`.
    #[serde(default)]
    scope: String,
    /// The tasks it still holds while it sends their results (`u642,u643`): never handed to it again meanwhile, so it
    /// upscales the next page while the last one goes up.
    #[serde(default)]
    sending: String,
    /// What it can do beyond the plain upscale (`crate::gpu::CAP_OPTS`), by commas.
    #[serde(default)]
    caps: String,
}

/// Whose GPU work a PC takes (Configuración, PCs con GPU, Esta PC, «Toma trabajo de»; Apagado asks for none).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Takes {
    /// Todo Capikoma: any work's pages; whoever's they are sees it as a PC of the community.
    All,
    /// Scans de Capibara: the works of any scan.
    Capibara,
    /// Mi scan o grupo: the works of its person's scans (an app from before the modes says `studio` or nothing).
    Scan,
    /// Solo yo: what its person started or has open.
    Mine,
}

impl Takes {
    fn of(scope: &str) -> Takes {
        match scope {
            "all" => Takes::All,
            "capibara" => Takes::Capibara,
            "mine" => Takes::Mine,
            _ => Takes::Scan,
        }
    }
}

/// The worker a request comes from: a PC (its GPU token; the works its person opens) or a person's browser (`bid`, one per
/// browser; only the works that person opens).
fn worker_of(app: &App, who: &Who, access: &Access, bid: &str, label: &str, tab: &str) -> Result<(String, crate::gpu::Hello), ApiError> {
    if let Some(name) = who.0.strip_prefix("gpu:") {
        let works = access.only.as_ref().map(|s| (**s).clone());
        return Ok((who.0.clone(), crate::gpu::Hello { kind: "pc".into(), user: app.gpu.token_by(name), label: name.into(), own: works.clone(), works, tab: String::new(), ..Default::default() }));
    }
    let bid: String = bid.chars().filter(char::is_ascii_alphanumeric).take(16).collect();
    if bid.len() < 4 {
        return Err(err(StatusCode::BAD_REQUEST, "bid: el id de este navegador"));
    }
    let label: String = label.chars().filter(|c| !c.is_control()).take(60).collect();
    let works = access.only.as_ref().map(|s| (**s).clone());
    let tab: String = tab.chars().filter(char::is_ascii_alphanumeric).take(16).collect();
    Ok((format!("web:{}:{bid}", who.0), crate::gpu::Hello { kind: "browser".into(), user: who.0.clone(), label: if label.trim().is_empty() { "Navegador".into() } else { label }, own: works.clone(), works, tab, ..Default::default() }))
}

/// The next task for the calling worker, or 204 when there is none. An upscale carries the raw's address and the
/// scale; a redraw the fragments (polygons in PSD px), the PSD's size and the clean view's address.
async fn gpu_next(State(app): S, who: Who, access: Access, Query(q): Query<GpuNextQ>) -> R<Response> {
    let (worker, mut hello) = worker_of(&app, &who, &access, &q.bid, &q.label, &q.tab)?;
    hello.prefer = q.prefer.chars().take(120).collect();
    hello.only = matches!(q.only.as_str(), "1" | "true");
    hello.version = q.v.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '.' || *c == '-').take(20).collect();
    hello.caps = q.caps.split(',').filter(|c| !c.is_empty()).map(str::to_string).collect();
    hello.sending = q.sending.split(',').filter(|c| !c.is_empty()).take(8).map(str::to_string).collect();
    let takes = Takes::of(&q.scope);
    let mine = takes == Takes::Mine;
    // (a PC takes by its mode, never by its person's access: an operator's PC too stays in its scans unless it chose more)
    if who.0.starts_with("gpu:") {
        hello.works = match takes {
            Takes::All => None,
            Takes::Capibara => Some(app.capibara.works_with_scan()),
            Takes::Scan | Takes::Mine => hello.own.clone(),
        };
    }
    let kinds: Vec<&str> = if q.kinds.is_empty() { vec!["upscale", "redraw"] } else { q.kinds.split(',').collect() };
    // (the server's own worker, on its processor: Manga LaMa only, and only while no other worker is connected)
    let ours = crate::cpuworker::is_it(&worker);
    let kinds: Vec<&str> = if ours { kinds.into_iter().filter(|k| *k == "redraw").collect() } else { kinds };
    let until = std::time::Instant::now() + std::time::Duration::from_secs(q.wait.min(30));
    let task = loop {
        let redraws = crate::gpu::waiting(&app.cfg.root);
        let busy = app.queue.active_pages();
        if mine {
            // looked at again each round: a page opened while it waits counts
            let pages = app.queue.list().into_iter().filter(|j| j.by == hello.user).map(|j| (j.project, j.chapter, j.page)).collect();
            hello.mine = Some(crate::gpu::Mine { user: hello.user.clone(), works: crate::presence::works_of(&hello.user), pages });
        }
        let theirs: Vec<&str> = redraws.iter().map(|(k, _)| k.0.as_str()).collect();
        if ours && app.gpu.others_for(&worker, &theirs) > 0 {
            // (seen, so the page says the server is there, but a PC's GPU takes the work)
            app.gpu.beat(&worker, &hello);
        } else if let Some(t) = app.gpu.next(&worker, &hello, &kinds, &redraws, &busy) {
            // (an upscale of the clean view whose page is at that scale already: its result came in before; a restart
            // during a deploy put Fire Punch p010's back in the queue at x4 of 4, x16 of its raw)
            if let crate::gpu::Task::Upscale(u) = &t {
                if Page::new(&app.cfg, &u.project, &u.chapter, &u.page).is_ok_and(|pg| already_scaled(&pg, u)) {
                    app.gpu.release(&worker, &format!("u{}", u.id), true, None, "");
                    let _ = app.gpu.remove_upscale(u.id);
                    let _ = app.events.send(crate::Event::Job(Box::new(upscale_job(u, crate::jobs::State::Canceled))));
                    continue;
                }
            }
            break t;
        }
        if std::time::Instant::now() >= until {
            // (a worker that can't do what waits: whoever watches hears why it still waits)
            if !hello.caps.iter().any(|c| c == crate::gpu::CAP_OPTS) {
                for u in app.gpu.waiting_upscales(None).iter().filter(|u| u.opts.needs_caps(&u.model)) {
                    tell_upscale(&app, u.id);
                }
            }
            return Ok((worker_latest_headers(app.landing.release().await.as_ref()), StatusCode::NO_CONTENT).into_response());
        }
        tokio::time::sleep(std::time::Duration::from_millis(700)).await;
    };
    // (whoever watches sees it leave the queue at once)
    if let crate::gpu::Task::Upscale(u) = &task {
        tell_upscale(&app, u.id);
    }
    let pq = |p: &str, ch: &str, pg: &str| format!("p={}&ch={}&pg={}", enc(p), enc(ch), enc(pg));
    // (what the options come to on this page: its real size read here, once for each raw, off the async threads)
    let sized = match &task {
        crate::gpu::Task::Upscale(u) if u.opts != crate::gpu::UpOpts::default() => Some(crate::rawsize::Sized::of_page(&Page::new(&app.cfg, &u.project, &u.chapter, &u.page)?, u.from == "clean", u.scale, &u.opts).await),
        _ => None,
    };
    let body = match &task {
        crate::gpu::Task::Upscale(u) => json!({
            "id": task.id(), "kind": "upscale", "p": u.project, "ch": u.chapter, "pg": u.page, "scale": u.scale,
            "reduce_to": sized.as_ref().and_then(|s| s.reduce_to), "fit_to": sized.as_ref().and_then(|s| s.fit_to), "device": u.opts.device, "tile": u.opts.tile,
            "model": if u.model.is_empty() { "auto" } else { u.model.as_str() }, "content": if u.content.is_empty() { "auto" } else { u.content.as_str() },
            // (`clean`: the same address gives the clean view, so any worker's model choice reads the picture it's given)
            "raw": format!("api/page/raw?{}{}", pq(&u.project, &u.chapter, &u.page), if u.from == "clean" { "&from=clean" } else { "" }),
            "upload": format!("api/gpu/upscale/{}", u.id),
            // (the result may go up in parts, each its own request: a 31 MB page at the owner's 300 KB/s took past
            // Cloudflare's 100 s and was cut every time)
            "upload_parts": UPLOAD_PART_MAX,
        }),
        crate::gpu::Task::Redraw((p, ch, pg), names) => {
            let page = Page::new(&app.cfg, p, ch, pg)?;
            let size = page.psd_size().unwrap_or((u32::MAX, u32::MAX));
            // each fragment with the crop of the clean view around it (Manga LaMa's context) and its outline in it
            let items: Vec<Value> = pending_redraw(&page)
                .as_array()
                .into_iter()
                .flatten()
                .filter(|it| it["name"].as_str().is_some_and(|n| names.iter().any(|x| x == n)))
                .filter_map(|it| crate::gpu::redraw_item(it, size, &pq(p, ch, pg)))
                .collect();
            json!({
                "id": task.id(), "kind": "redraw", "p": p, "ch": ch, "pg": pg, "items": items,
                // (`sw`: the page's width these places are at, for a result that lands after a change of size)
            "upload": format!("api/page/redrawn?{}&sw={}", pq(p, ch, pg), size.0),
            })
        }
    };
    Ok((worker_latest_headers(app.landing.release().await.as_ref()), Json(body)).into_response())
}

/// Every answer to `api/gpu/next` says which version is the current one: Capikoma GPU 1.x shows its update banner with
/// the download's link, the native app's installer from the landing's release manifest (it replaced Capikoma Desktop
/// 2.0.x and the standalone worker; the native app's worker updates with the app). Nothing when it was never read.
fn worker_latest_headers(latest: Option<&crate::landing::Release>) -> HeaderMap {
    let mut h = HeaderMap::new();
    if let Some((Ok(v), Ok(url))) = latest.map(|r| (r.version.parse(), r.url.parse())) {
        h.insert("x-capikoma-gpu-latest", v);
        h.insert("x-capikoma-gpu-download", url);
    }
    h
}


#[derive(Deserialize)]
struct CropQ {
    p: String,
    ch: String,
    pg: String,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    /// `jpg`: high-quality JPEG, 3 to 5 times lighter (Manga LaMa only reads it as context; what goes back is the redrawn
    /// pixels). Default PNG.
    #[serde(default)]
    fmt: String,
    /// A see-through ground's white to take off the crop (`images::veil_off`), numbers by commas.
    #[serde(default)]
    veil: String,
}

/// A region of a page's clean view (what a GPU worker redraws a fragment in).
async fn gpu_crop(State(app): S, Query(q): Query<CropQ>) -> R<Response> {
    let page = Page::new(&app.cfg, &q.p, &q.ch, &q.pg)?;
    if q.w == 0 || q.h == 0 || q.w > 8192 || q.h > 8192 {
        return Err(err(StatusCode::BAD_REQUEST, "bad crop"));
    }
    let jpg = q.fmt == "jpg";
    let veil: Vec<f64> = q.veil.split(',').filter_map(|n| n.parse().ok()).collect();
    let bytes = tokio::task::spawn_blocking(move || crate::images::crop(&page, "clean", q.x, q.y, q.w, q.h, jpg, (!veil.is_empty()).then_some(veil.as_slice())))
        .await
        .map_err(|e| anyhow::anyhow!(e))?
        .map_err(|e| err(StatusCode::NOT_FOUND, format!("{e:#}")))?;
    let mime = if jpg { "image/jpeg" } else { "image/png" };
    Ok(([(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "no-store")], bytes).into_response())
}

#[derive(Deserialize, Default)]
struct BidQ {
    #[serde(default)]
    bid: String,
    /// An upscale's result sent in parts: this one (from 0) of `parts`. Without them, the body is the whole picture.
    #[serde(default)]
    part: Option<u32>,
    #[serde(default)]
    parts: Option<u32>,
}

/// The largest part of an upscale's result a worker sends in one request (its task's `upload_parts`).
pub const UPLOAD_PART_MAX: usize = 4 << 20;
/// At most this many parts (a result past 95 MB isn't taken anyway).
const UPLOAD_PARTS_MAX: u32 = 64;

/// A part of upscale `id`'s result kept (`part` of `parts`); -> the whole picture once the last one is here, the parts
/// gone. A part sent again (its answer lost) replaces itself.
fn upload_part(dir: &std::path::Path, id: u64, part: u32, parts: u32, body: &[u8]) -> Result<Option<Vec<u8>>, ApiError> {
    if parts == 0 || parts > UPLOAD_PARTS_MAX || part >= parts || body.len() > UPLOAD_PART_MAX * 2 {
        return Err(err(StatusCode::BAD_REQUEST, "parte inválida"));
    }
    let dir = dir.join("gpu-parts").join(format!("u{id}"));
    std::fs::create_dir_all(&dir).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let f = |i: u32| dir.join(format!("{i}.part"));
    std::fs::write(f(part), body).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    if part + 1 < parts {
        return Ok(None);
    }
    let mut all = Vec::new();
    for i in 0..parts {
        let b = std::fs::read(f(i)).map_err(|_| err(StatusCode::CONFLICT, format!("falta la parte {i} de {parts}: envíala otra vez")))?;
        all.extend_from_slice(&b);
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(Some(all))
}

/// Whether an upscale of the clean view would scale its page twice: the page is `scale` times its raw already (its
/// result came in before). An upscale from the raw makes the base again and is never this.
pub(crate) fn already_scaled(page: &Page, u: &crate::gpu::Upscale) -> bool {
    if u.from != "clean" || u.scale < 2 {
        return false;
    }
    page.is_times(u.scale as u32)
}

/// The upscale a worker made: kept where page.py looks for it (as the browser's), and the page's job queued.
async fn gpu_upscale(State(app): S, who: Who, access: Access, Query(bq): Query<BidQ>, Path(id): Path<u64>, body: axum::body::Bytes) -> R {
    let u = app.gpu.upscale(id).ok_or_else(|| err(StatusCode::GONE, "esa tarea ya no está (cancelada o hecha)"))?;
    // (a PC of the community sends what it holds)
    if app.gpu.holds_upscale(&who.0, id).is_none() {
        access.check(&u.project)?;
    }
    let body = match (bq.part, bq.parts) {
        (Some(part), Some(parts)) => match upload_part(&app.cfg.state_dir(), id, part, parts, &body)? {
            None => return Ok(Json(json!({"ok": true, "part": part}))),
            Some(all) => axum::body::Bytes::from(all),
        },
        _ => body,
    };
    let (worker, _) = worker_of(&app, &who, &access, &bq.bid, "", "")?;
    let page = Page::new(&app.cfg, &u.project, &u.chapter, &u.page)?;
    if already_scaled(&page, &u) {
        // (its page took this scale already: laid in again it would be scaled twice)
        app.gpu.release(&worker, &format!("u{id}"), true, None, "");
        app.gpu.remove_upscale(id)?;
        return Ok(Json(json!({"ok": true, "skipped": "la página ya está a esa escala"})));
    }
    save_base(&page, &body, true)?;
    // (the page takes the result's size exactly, everything above follows: page.py rebase)
    // (from the clean view: the layers that picture held go into the new base)
    let mut op = json!({"op": "rebase", "source": "cache", "take_size": true});
    if u.from == "clean" {
        let note = in_picture_path(&page);
        let names: Value = std::fs::read(&note).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(json!([]));
        let _ = std::fs::remove_file(note);
        op["flatten"] = names;
    }
    let job = app.queue.push_for(&page, vec![Step::Edit(json!([op]))], "ai", None);
    app.gpu.landed(&u, job.id);
    app.gpu.release(&worker, &format!("u{id}"), true, None, "");
    if let Some(u) = app.gpu.upscale(id) {
        let _ = app.events.send(crate::Event::Job(Box::new(upscale_job(&u, crate::jobs::State::Done))));
    }
    app.gpu.remove_upscale(id)?;
    Ok(Json(json!({"ok": true, "job": job.id})))
}

#[derive(Deserialize)]
struct GpuRelease {
    id: String,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    error: String,
    /// What the worker ran on (its GPU's name, or CPU), shown in Capikoma.
    #[serde(default)]
    device: String,
    #[serde(default)]
    bid: String,
}

/// A worker gives a task back: done (a redraw's last fragment went with apply) or failed (free for another try).
async fn gpu_release(State(app): S, who: Who, access: Access, Json(b): Json<GpuRelease>) -> R {
    let (worker, _) = worker_of(&app, &who, &access, &b.bid, "", "")?;
    if !b.error.is_empty() {
        tracing::warn!("{worker} gave back {}: {}", b.id, b.error);
    }
    app.gpu.release(&worker, &b.id, b.done, (!b.device.is_empty()).then_some(b.device.as_str()), &b.error);
    // (one that failed goes back to waiting, and says so)
    if let Some(n) = b.id.strip_prefix('u').and_then(|n| n.parse().ok()) {
        tell_upscale(&app, n);
    }
    Ok(Json(json!({"ok": true})))
}

#[derive(Deserialize)]
struct GpuBeat {
    #[serde(default)]
    bid: String,
    #[serde(default)]
    label: String,
    #[serde(default)]
    tab: String,
    /// A PC: the task it is on, and how far (gpu::Progress).
    #[serde(default)]
    id: String,
    #[serde(default)]
    stage: String,
    #[serde(default)]
    done: u64,
    #[serde(default)]
    total: u64,
    #[serde(default)]
    device: String,
}

/// A worker says it is still there while it works on a task: what it holds stays its own. A PC also says on what and how
/// far (whoever watches hears it), and hears `gone` when that task isn't its any more: it stops.
async fn gpu_beat(State(app): S, who: Who, access: Access, Json(b): Json<GpuBeat>) -> R {
    let (worker, hello) = worker_of(&app, &who, &access, &b.bid, &b.label, &b.tab)?;
    if b.id.is_empty() {
        app.gpu.beat(&worker, &hello);
        return Ok(Json(json!({"ok": true})));
    }
    let p = crate::gpu::Progress { stage: b.stage.chars().take(16).collect(), done: b.done, total: b.total, device: b.device.chars().take(80).collect() };
    let beat = app.gpu.beat_task(&worker, &hello, &b.id, p);
    if let (true, Some(n)) = (beat.changed, b.id.strip_prefix('u').and_then(|n| n.parse().ok())) {
        tell_upscale(&app, n);
    }
    Ok(Json(json!({"ok": true, "gone": beat.gone})))
}

/// A browser tab stops serving (its switch off, the tab closing): what that tab held free for another, and the
/// browser off the list when none of its tabs holds anything.
async fn gpu_bye(State(app): S, who: Who, access: Access, Json(b): Json<GpuBeat>) -> R {
    let (worker, hello) = worker_of(&app, &who, &access, &b.bid, "", &b.tab)?;
    app.gpu.bye(&worker, &hello.tab);
    Ok(Json(json!({"ok": true})))
}

#[derive(Deserialize)]
struct GpuClaim {
    bid: String,
    #[serde(default)]
    label: String,
    #[serde(default)]
    tab: String,
    p: String,
    ch: String,
    pg: String,
    names: Vec<String>,
}

/// The browser of someone with the page open redraws its fragments: of those it names, the ones still waiting and
/// held by no other worker, leased to it (the rest is being done on a PC or another browser).
async fn gpu_claim(State(app): S, who: Who, access: Access, Json(b): Json<GpuClaim>) -> R {
    access.check(&b.p)?;
    let page = Page::new(&app.cfg, &b.p, &b.ch, &b.pg)?;
    let (worker, hello) = worker_of(&app, &who, &access, &b.bid, &b.label, &b.tab)?;
    let k = (page.project.clone(), page.chapter.clone(), page.page.clone());
    let missing = crate::gpu::missing_redraws(&app.cfg.root, &k);
    let names: Vec<String> = b.names.into_iter().filter(|n| missing.contains(n)).collect();
    let mine = app.gpu.claim(&worker, &hello, &k, &names);
    Ok(Json(json!({"names": mine, "id": (!mine.is_empty()).then(|| crate::gpu::Task::Redraw(k, mine.clone()).id())})))
}

/// A worker's measurements (`capikoma --bench-upscale`): kept, one JSON line per run, in
/// `<library>/.capikoma/gpu-bench.jsonl`, to choose the settings that run fastest on people's GPUs.
async fn gpu_bench(State(app): S, who: Who, Json(b): Json<Value>) -> R {
    use std::io::Write;
    let line = json!({"at": crate::store::now_ms(), "by": who.0, "bench": b});
    let p = app.cfg.state_dir().join("gpu-bench.jsonl");
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&p).map_err(anyhow::Error::from)?;
    writeln!(f, "{line}").map_err(anyhow::Error::from)?;
    Ok(Json(json!({"ok": true})))
}

/// The measurements sent so far, of every scan's PCs: for the operators.
async fn gpu_bench_list(State(app): S, admin: Admin) -> R {
    if !admin.0 {
        return Err(err(StatusCode::FORBIDDEN, "Solo los operadores de Capikoma ven las mediciones de las PCs."));
    }
    let t = std::fs::read_to_string(app.cfg.state_dir().join("gpu-bench.jsonl")).unwrap_or_default();
    let v: Vec<Value> = t.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    Ok(Json(json!(v)))
}

/// Who is connected and what waits: for the "en mi PC" choice and the worker's screen in Capikoma. Only what is in the
/// works the caller opens: a worker elsewhere is busy, not where, and what waits is counted in their works.
async fn gpu_status(State(app): S, access: Access) -> R {
    let mut v = app.gpu.status_for(&|p| access.ok(p), access.only.as_deref());
    name_workers(&app, &mut v["workers"]);
    let w: Vec<crate::gpu::Waiting> = crate::gpu::waiting_cached(&app.cfg.root).into_iter().filter(|(k, _)| access.ok(&k.0)).collect();
    v["redraws"] = json!(w.len());
    v["fragments"] = json!(w.iter().map(|(_, n)| n.len()).sum::<usize>());
    Ok(Json(v))
}

/// The GPU tokens: the administrator's password sees all, anyone else their own (each person brings their PCs).
async fn gpu_tokens(State(app): S, who: Who) -> R {
    let list: Vec<Value> = app.gpu.tokens().iter().filter(|t| who.1 || t.by == who.0).map(|t| json!({"id": t.id, "name": t.name, "created": t.created, "by": t.by})).collect();
    Ok(Json(json!(list)))
}

#[derive(Deserialize)]
struct NewGpuToken {
    name: String,
}

/// A token for a new worker; shown once.
async fn gpu_token_new(State(app): S, who: Who, access: Access, Json(b): Json<NewGpuToken>) -> R {
    if who.0.starts_with("gpu:") {
        return Err(err(StatusCode::FORBIDDEN, "un programa no crea tokens"));
    }
    if b.name.trim().is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "ponle un nombre (por ejemplo, el de tu PC)"));
    }
    let (t, plain) = app.gpu.new_token(&b.name, &who.0, access.user)?;
    Ok(Json(json!({"id": t.id, "name": t.name, "token": plain})))
}

async fn gpu_token_revoke(State(app): S, who: Who, Path(id): Path<String>) -> R {
    let ok = app.gpu.revoke(&id, if who.1 { None } else { Some(who.0.as_str()) })?;
    if !ok {
        return Err(err(StatusCode::NOT_FOUND, "ese token no existe o no es tuyo"));
    }
    Ok(Json(json!({"ok": true})))
}

// ---- fonts and static files ----

async fn fonts(State(app): S) -> R {
    let base = app.cfg.fonts_dir.clone();
    let list = tokio::task::spawn_blocking(move || {
        let mut out = vec![];
        fn walk(base: &std::path::Path, dir: &std::path::Path, out: &mut Vec<String>, depth: u32) {
            let Ok(rd) = std::fs::read_dir(dir) else { return };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() && depth < 4 {
                    walk(base, &p, out, depth + 1);
                } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                    if ["ttf", "otf"].contains(&ext.to_ascii_lowercase().as_str()) {
                        if let Ok(rel) = p.strip_prefix(base) {
                            out.push(rel.to_string_lossy().replace('\\', "/"));
                        }
                    }
                }
            }
        }
        walk(&base, &base, &mut out, 0);
        out.sort();
        out
    })
    .await
    .map_err(|e| anyhow::anyhow!(e))?;
    Ok(Json(json!(list)))
}

/// A font of the library (`fonts/<path under fuentes>`), or of a scan's own (`fonts/.scan/<scan>/<file>`: only for the
/// people on that scan). The manifest is the common one with the asker's scan's fonts after it.
async fn font_file(State(app): S, access: Access, admin: Admin, Path(path): Path<String>, h: HeaderMap) -> R<Response> {
    library::safe_rel(&path)?;
    let full = match path.strip_prefix(".scan/").and_then(|r| r.split_once('/')) {
        Some((id, rest)) => {
            let scan: i64 = id.parse().map_err(|_| err(StatusCode::NOT_FOUND, "no such font"))?;
            if !admin.0 && access.scan != Some(scan) {
                return Err(err(StatusCode::NOT_FOUND, "no such font"));
            }
            crate::projectcfg::scan_fonts_dir(&app.cfg.root, scan).join(rest)
        }
        None => app.cfg.fonts_dir.join(&path),
    };
    // the manifest (about 400 KB, asked for on every page's way in): by its version, and packed
    if path.ends_with(".txt") {
        let own = access.scan.map(|s| crate::projectcfg::scan_fonts_dir(&app.cfg.root, s).join("manifest.txt")).filter(|p| path == "manifest.txt" && p.is_file());
        let own_tag = own.as_ref().map(|p| format!("-{}-{}", access.scan.unwrap_or(0), library::ms(library::mtime(p)))).unwrap_or_default();
        let tag = format!("\"m-{}{own_tag}\"", library::ms(library::mtime(&full)));
        if h.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()).is_some_and(|v| v.split(',').any(|t| t.trim() == tag)) {
            return Ok((StatusCode::NOT_MODIFIED, [(header::ETAG, tag)]).into_response());
        }
        let mut bytes = tokio::fs::read(&full).await.map_err(|_| err(StatusCode::NOT_FOUND, "no such font"))?;
        if let Some(own) = own.and_then(|p| std::fs::read_to_string(p).ok()) {
            for l in own.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
                bytes.extend_from_slice(l.as_bytes());
                bytes.push(b'\n');
            }
        }
        let gzip = h.get(header::ACCEPT_ENCODING).and_then(|v| v.to_str().ok()).is_some_and(|v| v.contains("gzip"));
        let mut res = if gzip { gzipped(&bytes)?.into_response() } else { bytes.into_response() };
        let head = res.headers_mut();
        head.insert(header::CONTENT_TYPE, header::HeaderValue::from_static("text/plain; charset=utf-8"));
        head.insert(header::CACHE_CONTROL, header::HeaderValue::from_static("no-cache"));
        if let Ok(v) = header::HeaderValue::from_str(&tag) {
            head.insert(header::ETAG, v);
        }
        if gzip {
            head.insert(header::CONTENT_ENCODING, header::HeaderValue::from_static("gzip"));
        }
        return Ok(res);
    }
    let bytes = tokio::fs::read(&full).await.map_err(|_| err(StatusCode::NOT_FOUND, "no such font"))?;
    let ct = if path.to_ascii_lowercase().ends_with(".otf") { "font/otf" } else { "font/ttf" };
    Ok(([(header::CONTENT_TYPE, ct), (header::CACHE_CONTROL, "private, max-age=604800")], bytes).into_response())
}

// ---- browser editor: a light PSD of the page goes to Capishot in the browser and comes back edited ----

/// The edited kit holds only text layers and retouches (about 1 MB); 100 MB is Cloudflare's limit anyway.
const KIT_MAX: usize = 100 * 1024 * 1024;

async fn kit_get(State(app): S, Query(q): Query<Q>, h: HeaderMap) -> R<Response> {
    let page = q.page(&app)?;
    if !page.psd().exists() {
        return Err(err(StatusCode::CONFLICT, "the page has no PSD yet"));
    }
    // the kit is made from the PSD file: what the page's session holds unsaved goes into it first
    app.queue.flush_page(&page).await;
    // (the same PSD is the same kit: a copy kept on the PC is answered with no process and no bytes)
    let tag = |m: Option<std::time::SystemTime>| format!("\"kit-{}\"", library::ms(m));
    let now = tag(library::mtime(&page.psd()));
    if h.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()).is_some_and(|v| v.split(',').any(|t| t.trim() == now)) {
        return Ok((StatusCode::NOT_MODIFIED, [(header::ETAG, now), (header::CACHE_CONTROL, "no-store".to_string())]).into_response());
    }
    let t = &app.cfg.tools;
    let out = tokio::process::Command::new(&t.python)
        .arg(app.cfg.tool(&t.page))
        .args(["kit", &page.project, &page.chapter, &page.page])
        .env("CAPIKOMA_ROOT", &app.cfg.root)
        .current_dir(&t.cwd)
        .stdin(std::process::Stdio::null())
        .output()
        .await
        .map_err(anyhow::Error::from)?;
    if !out.status.success() {
        return Err(err(StatusCode::INTERNAL_SERVER_ERROR, String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("kit failed").to_string()));
    }
    let path = String::from_utf8_lossy(&out.stdout).trim().lines().last().unwrap_or_default().to_string();
    let bytes = tokio::fs::read(&path).await.map_err(anyhow::Error::from)?;
    // (the kit carries its PSD's time; a kit is about 1 MB of type data that shrinks 15 times)
    let kept = tag(library::mtime(std::path::Path::new(&path)));
    let gzip = h.get(header::ACCEPT_ENCODING).and_then(|v| v.to_str().ok()).is_some_and(|v| v.contains("gzip"));
    let (bytes, coding) = if gzip {
        let packed = tokio::task::spawn_blocking(move || gzipped(&bytes)).await.map_err(|e| anyhow::anyhow!(e))??;
        (packed, Some("gzip"))
    } else {
        (bytes, None)
    };
    let mut res = ([(header::CONTENT_TYPE, "application/octet-stream".to_string()), (header::CACHE_CONTROL, "no-store".to_string()), (header::ETAG, kept)], bytes).into_response();
    if let Some(c) = coding {
        res.headers_mut().insert(header::CONTENT_ENCODING, header::HeaderValue::from_static(c));
    }
    Ok(res)
}

fn gzipped(bytes: &[u8]) -> anyhow::Result<Vec<u8>> {
    use std::io::Write as _;
    let mut gz = flate2::write::GzEncoder::new(Vec::with_capacity(bytes.len() / 8), flate2::Compression::fast());
    gz.write_all(bytes)?;
    Ok(gz.finish()?)
}

/// The kits as Capishot saved them in the browser (one per pane that changed: Clean, ES, EN, PT), queued as one edit
/// that merges their changed layers (`x-kit-layers`) into the page. Several kits travel back to back in the body,
/// their sizes in `x-kit-parts` (`[n1, n2, …]`); without it the body is one kit.
async fn kit_put(State(app): S, who: Who, Query(q): Query<Q>, h: HeaderMap, body: axum::body::Bytes) -> R {
    let page = q.page(&app)?;
    if !page.psd().exists() {
        return Err(err(StatusCode::CONFLICT, "the page has no PSD yet"));
    }
    let sizes: Vec<usize> = h
        .get("x-kit-parts")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| serde_json::from_str(v).ok())
        .unwrap_or_else(|| vec![body.len()]);
    if sizes.is_empty() || sizes.iter().sum::<usize>() != body.len() {
        return Err(err(StatusCode::BAD_REQUEST, "x-kit-parts doesn't add up to the body"));
    }
    // where each group sat in the browser (`{"lang_es": [x, y], …}`), taken back out by the merge
    let offsets = h
        .get("x-kit-offsets")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| serde_json::from_str::<serde_json::Map<String, Value>>(v).ok())
        .unwrap_or_default();
    // per layer (realtime phase 4): `{"lang_es": {"changed": [names], "gone": [names]}, …}`, the only layers the
    // merge takes from the kits; the rest of each group stays as the page has it
    let Some(layers) = h
        .get("x-kit-layers")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| serde_json::from_str::<serde_json::Map<String, Value>>(v).ok())
    else {
        return Err(err(StatusCode::BAD_REQUEST, "x-kit-layers: {group: {changed, gone}}"));
    };
    let dir = page.dir.join(".capikoma").join("work");
    std::fs::create_dir_all(&dir).map_err(anyhow::Error::from)?;
    let now = crate::store::now_ms();
    let mut ops = Vec::new();
    let mut at = 0;
    for (i, n) in sizes.iter().enumerate() {
        let part = &body[at..at + n];
        at += n;
        if part.len() < 26 || &part[..4] != b"8BPS" {
            return Err(err(StatusCode::BAD_REQUEST, "not a PSD"));
        }
        let file = dir.join(format!("kit-{}-{}-{}.psd", page.page, now, i));
        std::fs::write(&file, part).map_err(anyhow::Error::from)?;
        ops.push(json!({"op": "merge_kit", "path": file.to_string_lossy(), "offsets": offsets, "layers": layers}));
    }
    Ok(Json(json!({"ok": true, "job": app.queue.push(&page, vec![Step::Edit(Value::Array(ops))], &who.0)})))
}

// ---- projects and chapters ----

#[derive(Deserialize)]
struct NewProject {
    name: String,
    #[serde(default)]
    langs: Vec<String>,
    #[serde(default)]
    source_lang: String,
    #[serde(default)]
    base_lang: String,
    #[serde(default)]
    color: Option<bool>,
    /// A work whose tags this one starts with.
    #[serde(default)]
    tags_from: Option<String>,
    /// What its pages upscale (`no`, `raw`, `clean`) and at what scale (2, 4): its maker decides it with the work. An
    /// older app sends neither: no se escala.
    #[serde(default)]
    escalado: crate::projectcfg::Escalado,
    #[serde(default)]
    scale: u64,
}

/// A new work's rules.yaml: its options (with the house lettering style: soft bold and a white outline), and the
/// sections to fill in.
fn new_rules(name: &str, source: &str, langs: &[String], base: &str, color: Option<bool>) -> String {
    let q = |s: &str| serde_json::to_string(s).unwrap_or_default();
    format!(
        "# Reglas de la obra. Es lo único del proyecto que vive fuera de los PSD (una página = un PSD en pages/).\n\
         # Nada de aquí sobrescribe ni regenera un PSD: se lee al hacer páginas nuevas (lectura de IA, limpieza, typeo)\n\
         # y sirve de referencia al corregir. Las fuentes de la obra están en sus etiquetas.\n\n\
         obra:\n  titulo: {}\n  idioma_original: {}\n  idiomas: [{}]\n  idioma_base: {}      # los otros idiomas se traducen desde este\n  negrita: auto        # negrita suave: true en todos los textos, auto donde la raw es más gruesa que la fuente\n  contorno: 4          # contorno blanco (px de la raw) para leer sobre globos translúcidos y el dibujo; 0 = sin\n{}\n\
         traduccion:\n  - Traducir el sentido en contexto, no palabra por palabra.\n\n\
         estilo: {{}}\n\n\
         glosario: []               # - {{original: ..., traduccion: ..., contexto: ...}}\n\n\
         voces: []                  # - {{personaje: ..., como_habla: ..., trato: tú}}\n",
        q(name),
        source,
        langs.join(", "),
        base,
        match color { Some(true) => "  color: true\n", Some(false) => "  color: false\n", None => "" },
    )
}

/// A new work: `<root>/<id>/raw/` and a rules.yaml to fill in (the work's options, rules, fonts and glossary).
async fn create_project(State(app): S, who: Who, access: Access, Json(b): Json<NewProject>) -> R {
    // (a person's work goes in the scan they're on; only the administrator's password makes one with none)
    if access.user.is_some() && access.scan.is_none() {
        return Err(err(StatusCode::FORBIDDEN, "No tienes un scan donde crear obras."));
    }
    let id: String = b
        .name
        .trim()
        .to_lowercase()
        .chars()
        .map(|c| match c { 'á' | 'à' | 'ä' => 'a', 'é' | 'è' | 'ë' => 'e', 'í' | 'ì' | 'ï' => 'i', 'ó' | 'ò' | 'ö' => 'o', 'ú' | 'ù' | 'ü' => 'u', 'ñ' => 'n', c => c })
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("-");
    if id.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "El nombre de la obra necesita al menos una letra o un número."));
    }
    if id.len() > 60 {
        return Err(err(StatusCode::BAD_REQUEST, "El nombre de la obra es demasiado largo: caben 60 letras."));
    }
    let dir = app.cfg.root.join(&id);
    if dir.exists() {
        return Err(err(StatusCode::CONFLICT, format!("ya existe un proyecto «{id}»")));
    }
    let mut langs: Vec<String> = b.langs.into_iter().filter(|l| library::safe_lang(l).is_ok()).collect();
    if langs.is_empty() {
        langs = app.cfg.langs.clone();
    }
    let base = if b.base_lang.is_empty() { langs[0].clone() } else { b.base_lang };
    let source = if b.source_lang.is_empty() { "en".to_string() } else { b.source_lang };
    for l in [&base, &source] {
        library::safe_lang(l).map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    }
    if b.escalado != crate::projectcfg::Escalado::No && ![2, 4].contains(&b.scale) {
        return Err(err(StatusCode::BAD_REQUEST, "scale: 2 o 4"));
    }
    let rules = new_rules(b.name.trim(), &source, &langs, &base, b.color);
    std::fs::create_dir_all(dir.join("raw")).map_err(anyhow::Error::from)?;
    crate::store::write_atomic(&dir.join("rules.yaml"), rules.as_bytes())?;
    if let Some(scan) = access.scan {
        app.capibara.set_work_scan(&app.cfg.root, &id, scan)?;
    } else if on_pc() {
        if let Some(scan) = pc_scan().await {
            app.capibara.set_work_scan(&app.cfg.root, &id, scan)?;
        }
    }
    if b.escalado != crate::projectcfg::Escalado::No {
        crate::projectcfg::write_upscale_defaults(&app.cfg.root, &id, &crate::projectcfg::UpscaleDefaults { scale: b.scale, escalado: b.escalado, ..Default::default() })?;
    }
    if let Some(from) = b.tags_from.as_deref().filter(|f| access.ok(f) && library::project(&app.cfg, f).is_ok()) {
        crate::script::save_tags(&dir, &crate::script::tags(&app.cfg.root.join(from)))?;
    }
    // (who made it: "las obras nuevas que cree" of their agents' tokens, agentapi.rs opens_as_new)
    crate::agentapi::note_creator(&app, &id, crate::agentapi::Maker { name: &who.0, user: access.user });
    crate::organize::announce(&app, &id, json!({"kind": "new_work"}));
    Ok(Json(json!({"ok": true, "id": id})))
}

pub(crate) fn chapter_name_ok(ch: &str) -> Result<(), ApiError> {
    library::safe_rel(ch).map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    if ch.split('/').count() > 4 || ch.split('/').any(|s| s.starts_with(['.', '_'])) {
        return Err(err(StatusCode::BAD_REQUEST, "nombre de capítulo inválido"));
    }
    Ok(())
}

/// Moves a chapter's folders (raw, pages, everything below .capikoma) to `<project>/.capikoma/trash/<ms>/`.
pub(crate) fn trash_chapter(app: &App, project: &str, ch: &str) -> anyhow::Result<usize> {
    let dir = app.cfg.root.join(project);
    let bin = dir.join(".capikoma").join("trash").join(crate::store::now_ms().to_string());
    let mut n = 0;
    for d in library::chapter_dirs(&dir, ch) {
        let to = bin.join(d.strip_prefix(&dir)?);
        std::fs::create_dir_all(to.parent().unwrap())?;
        std::fs::rename(&d, &to)?;
        n += 1;
    }
    Ok(n)
}

#[derive(Deserialize)]
struct ImportChapter {
    /// `new` (must not exist), `add` (keeps what is there), `replace` (the old chapter goes to the trash).
    mode: String,
    #[serde(default)]
    upscaled: bool,
}

/// Before the pages of a chapter are uploaded: makes (or empties) its raw folder and marks it upscaled or not.
async fn import_chapter(State(app): S, Query(q): Query<Q>, Json(b): Json<ImportChapter>) -> R {
    library::project(&app.cfg, &q.p)?;
    crate::health::room(&app)?;
    chapter_name_ok(&q.ch)?;
    let raw = app.cfg.root.join(&q.p).join("raw").join(&q.ch);
    let exists = !library::list_pages(&app.cfg.root.join(&q.p), &q.ch).is_empty();
    match b.mode.as_str() {
        "new" if exists => return Err(err(StatusCode::CONFLICT, format!("el capítulo {} ya existe", q.ch))),
        "replace" if exists => {
            let inside = format!("{}/", q.ch);
            crate::organize::not_unsaved(&app, &q.p, |c, _| c == q.ch || c.starts_with(&inside))?;
            trash_chapter(&app, &q.p, &q.ch)?;
        }
        "new" | "add" | "replace" => {}
        _ => return Err(err(StatusCode::BAD_REQUEST, "mode: new, add o replace")),
    }
    std::fs::create_dir_all(&raw).map_err(anyhow::Error::from)?;
    let mark = raw.join(".upscaled");
    if b.upscaled {
        std::fs::write(&mark, b"").map_err(anyhow::Error::from)?;
    } else if mark.exists() && b.mode != "add" {
        std::fs::remove_file(&mark).map_err(anyhow::Error::from)?;
    }
    // (every open view shows the chapter at once, before its pages arrive)
    crate::organize::announce(&app, &q.p, json!({"kind": "imported", "chapter": q.ch, "mode": b.mode}));
    // (the credits page too: what the chapter has, for "the pages it lacks")
    Ok(Json(json!({"ok": true, "pages": library::raw_stems(&app.cfg.root.join(&q.p), &q.ch)})))
}

/// One page of a chapter being uploaded: `raw/<chapter>/<its name>.<ext>`, its name as `library::clean_page_name` leaves
/// `pg`, with " (2)" when the chapter has it: an upload never replaces a page. `retry`: the same upload again after an
/// answer that didn't come, so the same bytes under that name are this page. -> the name it got.
async fn import_page(State(app): S, who: Who, Query(q): Query<Q>, Query(i): Query<ImportPageQ>, body: axum::body::Bytes) -> R {
    library::project(&app.cfg, &q.p)?;
    crate::health::room(&app)?;
    chapter_name_ok(&q.ch)?;
    let ext = match body.get(..12) {
        Some(b) if b.starts_with(&[0xFF, 0xD8, 0xFF]) => "jpg",
        Some(b) if b.starts_with(b"\x89PNG") => "png",
        Some(b) if &b[..4] == b"RIFF" && &b[8..12] == b"WEBP" => "webp",
        _ => return Err(err(StatusCode::BAD_REQUEST, "no es una imagen JPG, PNG o WebP")),
    };
    // (whole and of a page's size, before anything of it is kept: a damaged raw would fail every step after)
    crate::images::upload_ok(&body).map_err(|e| err(StatusCode::UNPROCESSABLE_ENTITY, e))?;
    let raw = app.cfg.root.join(&q.p).join("raw").join(&q.ch);
    std::fs::create_dir_all(&raw).map_err(anyhow::Error::from)?;
    let name = library::clean_page_name(&q.pg);
    let same = i.retry && std::fs::read(raw.join(format!("{name}.{ext}"))).is_ok_and(|b| b == body);
    let name = {
        // (the name and its file at once: an upload sends several pages together, two people may drop the same one)
        static NAMING: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _hold = NAMING.lock().unwrap_or_else(|e| e.into_inner());
        let dir = app.cfg.root.join(&q.p);
        let name = if same { name } else { library::free_page_name(&name, &library::raw_stems(&dir, &q.ch)) };
        if !same {
            crate::store::write_atomic(&raw.join(format!("{name}.{ext}")), &body)?;
        }
        name
    };
    let page = library::Page { project: q.p.clone(), chapter: q.ch.clone(), page: name.clone(), dir: app.cfg.root.join(&q.p) };
    app.warm.thumbs(&page);
    // its PSD at once (raw as the base, empty clean and language groups): every step of the page can start
    if !same {
        app.queue.init_missing(&page);
        app.warm.items(&page);
        upscale_on_arrival(&app, &page, &who.0);
    }
    // (an upload sends one per page: the browsers read the chapter again once the burst stops)
    crate::organize::announce(&app, &q.p, json!({"kind": "pages", "chapter": q.ch}));
    Ok(Json(json!({"ok": true, "page": name})))
}

/// `PUT /api/page/raw?p&ch&pg`: an image as the page's raw (the page's menu: Agregar raw, Reemplazar la raw). The raw it
/// had goes to the work's trash; a page with its PSD takes the new one as its base, the page before it kept in Versiones
/// (the edit's save), one without gets its PSD made.
async fn page_raw_put(State(app): S, who: Who, Query(q): Query<Q>, body: axum::body::Bytes) -> R {
    library::project(&app.cfg, &q.p)?;
    crate::health::room(&app)?;
    chapter_name_ok(&q.ch)?;
    library::safe_rel(&q.pg)?;
    let ext = match body.get(..12) {
        Some(b) if b.starts_with(&[0xFF, 0xD8, 0xFF]) => "jpg",
        Some(b) if b.starts_with(b"\x89PNG") => "png",
        Some(b) if &b[..4] == b"RIFF" && &b[8..12] == b"WEBP" => "webp",
        _ => return Err(err(StatusCode::BAD_REQUEST, "no es una imagen JPG, PNG o WebP")),
    };
    crate::images::upload_ok(&body).map_err(|e| err(StatusCode::UNPROCESSABLE_ENTITY, e))?;
    crate::organize::not_busy_page(&app, &q.p, &q.ch, &q.pg)?;
    let dir = app.cfg.root.join(&q.p);
    let page = library::Page { project: q.p.clone(), chapter: q.ch.clone(), page: q.pg.clone(), dir: dir.clone() };
    if !page.psd().exists() && page.raw().is_none() && !library::list_pages(&dir, &q.ch).contains(&q.pg) {
        return Err(err(StatusCode::NOT_FOUND, "no existe esa página"));
    }
    if let Some(old) = page.raw() {
        let to = dir.join(".capikoma").join("trash").join(crate::store::now_ms().to_string()).join(old.strip_prefix(&dir).map_err(anyhow::Error::from)?);
        std::fs::create_dir_all(to.parent().unwrap()).map_err(anyhow::Error::from)?;
        std::fs::rename(&old, &to).map_err(anyhow::Error::from)?;
    }
    let raw = dir.join("raw").join(&q.ch);
    std::fs::create_dir_all(&raw).map_err(anyhow::Error::from)?;
    crate::store::write_atomic(&raw.join(format!("{}.{ext}", q.pg)), &body)?;
    app.warm.thumbs(&page);
    let job = if page.psd().exists() {
        Some(app.queue.push(&page, vec![Step::Edit(json!([{"op": "rebase", "source": "raw"}]))], &who.0))
    } else {
        app.queue.init_missing(&page);
        None
    };
    crate::organize::announce(&app, &q.p, json!({"kind": "pages", "chapter": q.ch}));
    Ok(Json(json!({"ok": true, "job": job})))
}

#[derive(Deserialize, Default)]
struct ImportPageQ {
    #[serde(default)]
    retry: bool,
}

/// Usar la raw tal cual on every page of a chapter that isn't so already: one job per page, each in Trabajos with its
/// Cancelar. -> their ids.
async fn chapter_raw_as_is(State(app): S, who: Who, Query(q): Query<Q>) -> R {
    library::project(&app.cfg, &q.p)?;
    library::safe_rel(&q.ch)?;
    let mut jobs = vec![];
    for pg in library::list_pages(&app.cfg.root.join(&q.p), &q.ch) {
        let page = Page::new(&app.cfg, &q.p, &q.ch, &pg)?;
        let as_is = page.psd_size().is_some_and(|s| Some(s) == page.raw_size()) && page.base_source().is_none_or(|s| s == "raw");
        if !page.psd().exists() || as_is {
            continue;
        }
        jobs.push(app.queue.push_for(&page, vec![Step::Edit(json!([{"op": "rebase", "source": "raw"}]))], &who.0, None).id);
    }
    Ok(Json(json!({"ok": true, "jobs": jobs})))
}

async fn delete_chapter(State(app): S, who: Who, Query(q): Query<Q>) -> R {
    library::project(&app.cfg, &q.p)?;
    chapter_name_ok(&q.ch)?;
    crate::organize::not_busy(&app, &q.p, &q.ch)?;
    let n = trash_chapter(&app, &q.p, &q.ch)?;
    crate::organize::announce(&app, &q.p, json!({"kind": "deleted", "chapter": q.ch, "by": who.0}));
    Ok(Json(json!({"ok": true, "moved": n})))
}

#[derive(Deserialize)]
struct Rename {
    to: String,
}

/// A chapter renamed: every folder of it moves, its notes and approvals follow.
async fn rename_chapter(State(app): S, who: Who, Query(q): Query<Q>, Json(b): Json<Rename>) -> R {
    library::project(&app.cfg, &q.p)?;
    chapter_name_ok(&q.ch)?;
    chapter_name_ok(&b.to)?;
    if b.to == q.ch {
        return Ok(Json(json!({"ok": true})));
    }
    crate::organize::not_busy(&app, &q.p, &q.ch)?;
    move_chapter(&app, &q.p, &q.ch, &b.to)?;
    crate::organize::announce(&app, &q.p, json!({"kind": "moved", "from": q.ch, "to": b.to, "by": who.0}));
    Ok(Json(json!({"ok": true})))
}

/// Every folder of chapter `from` moved to `to` (raw, pages, everything below .capikoma); its notes and approvals
/// follow.
pub(crate) fn move_chapter(app: &App, project: &str, from: &str, to: &str) -> Result<(), ApiError> {
    let dir = app.cfg.root.join(project);
    if dir.join("raw").join(to).exists() {
        return Err(err(StatusCode::CONFLICT, format!("ya existe {to}")));
    }
    for d in library::chapter_dirs(&dir, from) {
        let rel = d.strip_prefix(&dir).map_err(anyhow::Error::from)?.to_string_lossy().replace('\\', "/");
        let base = rel.strip_suffix(from).unwrap_or(&rel).to_string();
        let dest = dir.join(format!("{base}{to}"));
        if dest.exists() {
            continue;
        }
        std::fs::create_dir_all(dest.parent().unwrap()).map_err(anyhow::Error::from)?;
        std::fs::rename(&d, &dest).map_err(anyhow::Error::from)?;
    }
    app.store.rename_chapter(project, from, to)?;
    Ok(())
}

#[derive(Deserialize)]
struct Order {
    pages: Vec<String>,
}

/// The pages' order, set by hand (dragged in the chapter's view): `raw/<chapter>/.order`.
async fn chapter_order(State(app): S, Query(q): Query<Q>, Json(b): Json<Order>) -> R {
    library::project(&app.cfg, &q.p)?;
    chapter_name_ok(&q.ch)?;
    let dir = app.cfg.root.join(&q.p);
    let have = library::list_pages(&dir, &q.ch);
    if b.pages.iter().any(|p| !have.contains(p)) {
        return Err(err(StatusCode::BAD_REQUEST, "página desconocida en el orden"));
    }
    crate::store::write_atomic(&dir.join("raw").join(&q.ch).join(".order"), &serde_json::to_vec(&b.pages).map_err(anyhow::Error::from)?)?;
    crate::organize::announce(&app, &q.p, json!({"kind": "pages", "chapter": q.ch}));
    Ok(Json(json!({"ok": true, "pages": library::list_pages(&dir, &q.ch)})))
}

/// A page and everything made from it go to the work's trash.
async fn delete_page(State(app): S, who: Who, Query(q): Query<Q>) -> R {
    let n = trash_page(&app, &q.p, &q.ch, &q.pg)?;
    crate::organize::announce(&app, &q.p, json!({"kind": "page_deleted", "chapter": q.ch, "page": q.pg, "by": who.0}));
    Ok(Json(json!({"ok": true, "moved": n})))
}

/// Every file of a page moved to the work's trash (`.capikoma/trash/<ms>/`, whole, to bring back by hand). -> how many.
pub(crate) fn trash_page(app: &App, p: &str, ch: &str, pg: &str) -> Result<usize, ApiError> {
    library::project(&app.cfg, p)?;
    chapter_name_ok(ch)?;
    library::safe_rel(pg)?;
    crate::organize::not_busy_page(app, p, ch, pg)?;
    let dir = app.cfg.root.join(p);
    let bin = dir.join(".capikoma").join("trash").join(crate::store::now_ms().to_string());
    let mut n = 0;
    for f in library::page_files(&dir, ch, pg) {
        let to = bin.join(f.strip_prefix(&dir).map_err(anyhow::Error::from)?);
        std::fs::create_dir_all(to.parent().unwrap()).map_err(anyhow::Error::from)?;
        std::fs::rename(&f, &to).map_err(anyhow::Error::from)?;
        n += 1;
    }
    if n == 0 {
        return Err(err(StatusCode::NOT_FOUND, "no existe esa página"));
    }
    Ok(n)
}

// ---- accounts: signed in on Capibara (capibara.rs), then a session of our own ----

#[cfg(test)]
/// Our own session, as its cookie.
pub(crate) fn session_cookie(app: &App, h: &HeaderMap, session: &str) -> String {
    format!("vs_session={session}; {}; Max-Age={}", cookie_attrs(app, h), crate::accounts::SESSION_DAYS * 86_400)
}

/// Capikoma on a person's PC signed in on the official server (the app gave it the session, for the paid AI): who they
/// are there, asked of it (a minute kept), so the app shows their account and not the sign-in. None: no session, or no answer.
static OFFICIAL_ME: std::sync::Mutex<Option<(std::time::Instant, Value)>> = std::sync::Mutex::new(None);

/// What `official_me` kept is old (the person changed their scan, group or name there).
pub(crate) fn forget_official_me() {
    *OFFICIAL_ME.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

async fn official_me() -> Option<Value> {
    use std::sync::Mutex;
    static KEPT: &Mutex<Option<(std::time::Instant, Value)>> = &OFFICIAL_ME;
    let via = std::env::var("CAPIKOMA_AI_VIA").ok().filter(|v| !v.trim().is_empty())?;
    let session = std::env::var("ANTHROPIC_API_KEY").ok().filter(|v| v.starts_with("vs_session="))?;
    if let Some((at, v)) = KEPT.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        if at.elapsed() < std::time::Duration::from_secs(60) {
            return Some(v);
        }
    }
    let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(10)).build().ok()?;
    let r = http.get(format!("{}/api/auth/me", via.trim_end_matches('/'))).header(header::COOKIE, session).send().await.ok()?;
    let v: Value = r.json().await.ok()?;
    v["user"].is_object().then_some(())?;
    *KEPT.lock().unwrap_or_else(|e| e.into_inner()) = Some((std::time::Instant::now(), v.clone()));
    Some(v)
}

/// Capikoma on a PC (`CAPIKOMA_LOCAL=1`).
pub(crate) fn on_pc() -> bool {
    std::env::var("CAPIKOMA_LOCAL").is_ok_and(|v| v == "1")
}

/// On a PC signed in: the scan the person is on, on the official server (the works shown are that scan's).
async fn pc_scan() -> Option<i64> {
    official_me().await.and_then(|m| m["scan"].as_i64())
}

async fn auth_me(State(app): S, h: HeaderMap) -> R {
    use crate::capibara::Standing;
    // (on a PC: everything here is the person's; their account, if they gave one, is the official server's)
    if std::env::var("CAPIKOMA_LOCAL").is_ok_and(|v| v == "1") {
        let me = official_me().await;
        return Ok(Json(json!({
            "user": me.as_ref().map(|m| m["user"].clone()),
            "admin": true,
            "operator": true,
            "password": false,
            "scans": me.as_ref().map_or(json!([]), |m| m["scans"].clone()),
            "scan": me.as_ref().map_or(Value::Null, |m| m["scan"].clone()),
            "gate": "in",
        })));
    }
    let password = !app.token.is_empty() && cookie(&h, "capikoma").is_some_and(|v| ct_eq(v.as_bytes(), app.token.as_bytes()));
    let open = app.token.is_empty() && !app.capibara.configured();
    let mut user = session_user(&app, &h);
    let mut view = json!({"scans": [], "scan": null, "gate": "in"});
    if let Some(u) = user.clone() {
        match app.capibara.standing(u.id).await {
            // (Capibara ended it, or there's none behind this session: signed out)
            Standing::Gone => {
                app.accounts.sign_out_all(u.id).await;
                user = None;
            }
            _ => view = app.capibara.view(u.id, &wallet_left(&app)),
        }
    }
    let operator = user.as_ref().is_some_and(|u| app.capibara.is_operator(u.capibara_id));
    Ok(Json(json!({
        "user": user.as_ref().map(|u| u.public()),
        "admin": password || open,
        "operator": password || open || operator,
        "password": !app.token.is_empty(),
        "scans": view["scans"],
        "scan": view["scan"],
        "gate": view["gate"],
    })))
}

/// An account's picture (accounts made with CapibaraTraductor), fetched by the server (only http(s), only images, at most 2 MB).
async fn avatar(State(app): S, Path(id): Path<u64>) -> Response {
    // the one the person uploaded (its URL has its version: a new one is a new URL)
    if let Ok(png) = tokio::fs::read(photo_file(&app, id)).await {
        return ([(header::CONTENT_TYPE, "image/png".to_string()), (header::CACHE_CONTROL, "private, max-age=86400".to_string())], png).into_response();
    }
    // only https, and no redirects: the server never follows the provider somewhere else
    let Some(url) = app.accounts.image_of(id).filter(|u| u.starts_with("https://")) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let client = reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).timeout(std::time::Duration::from_secs(10)).build();
    let Ok(client) = client else { return StatusCode::BAD_GATEWAY.into_response() };
    let Ok(r) = client.get(&url).send().await else { return StatusCode::BAD_GATEWAY.into_response() };
    let ct = r.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    if !r.status().is_success() || !ct.starts_with("image/") || r.content_length().unwrap_or(0) > 2 << 20 {
        return StatusCode::NOT_FOUND.into_response();
    }
    let Ok(b) = r.bytes().await else { return StatusCode::BAD_GATEWAY.into_response() };
    if b.len() > 2 << 20 {
        return StatusCode::NOT_FOUND.into_response();
    }
    ([(header::CONTENT_TYPE, ct), (header::CACHE_CONTROL, "private, max-age=86400".to_string())], b).into_response()
}

/// What isn't a route: the landing's files, else the landing itself (landing.rs). The web app is off: its old
/// addresses (`web/`, `#/obra/…` deep links, any page that isn't one) all go to the landing, keeping their query; a file
/// that isn't the landing's is not there.
async fn asset(State(app): S, uri: axum::http::Uri, axum::extract::OriginalUri(orig): axum::extract::OriginalUri) -> Response {
    let path = uri.path().trim_start_matches('/');
    let query = uri.query().map(|q| format!("?{q}")).unwrap_or_default();
    // below a prefix the page must be loaded as `/prefix/` so its relative URLs resolve under the prefix
    if path.is_empty() && !app.cfg.base_path.is_empty() && orig.path() == app.cfg.base_path {
        return axum::response::Redirect::permanent(&format!("{}/{query}", app.cfg.base_path)).into_response();
    }
    if path.is_empty() {
        let html = crate::landing::render(app.landing.release().await.as_ref(), assets_version());
        return ([(header::CONTENT_TYPE, "text/html; charset=utf-8"), (header::CACHE_CONTROL, "no-cache")], html).into_response();
    }
    let Some(f) = Assets::get(path) else {
        if path.rsplit('/').next().is_some_and(|name| name.contains('.')) {
            return StatusCode::NOT_FOUND.into_response();
        }
        return axum::response::Redirect::to(&format!("{}/{query}", app.cfg.base_path)).into_response();
    };
    let mime = mime_guess::from_path(path).first_or_octet_stream();
    // Cloudflare keeps files for hours whatever we say, so the page asks for them as `?v=<hash of every asset>`: a new
    // build is a new URL, and a versioned URL never changes.
    let versioned = query == format!("?v={}", assets_version());
    let cache = if versioned { "public, max-age=31536000, immutable" } else { "no-cache" };
    ([(header::CONTENT_TYPE, mime.as_ref().to_string()), (header::CACHE_CONTROL, cache.to_string())], Body::from(f.data.into_owned())).into_response()
}

/// Short hash of every embedded asset.
fn assets_version() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        let mut names: Vec<_> = Assets::iter().collect();
        names.sort();
        for n in names {
            h.update(n.as_bytes());
            if let Some(f) = Assets::get(&n) {
                h.update(f.metadata.sha256_hash());
            }
        }
        hex(&h.finalize()[..6])
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_upscale_keeps_the_page_within_what_capishot_opens() {
        assert_eq!(super::fitting_scale(3450, 2475, 4), 2, "a spread 4x would be 13800 by 9900");
        assert_eq!(super::fitting_scale(1725, 2475, 4), 4);
        assert_eq!(super::fitting_scale(8000, 8000, 4), 1);
        assert_eq!(super::fitting_scale(1725, 2475, 2), 2);
    }

    #[test]
    fn an_automatic_clean_goes_to_a_free_pc_as_local() {
        use crate::jobs::Step;
        assert_eq!(super::with_local(Step::Auto), Step::AutoTo("all,local".into()));
        assert_eq!(super::with_local(Step::AutoTo("all,redo".into())), Step::AutoTo("all,redo,local".into()));
        assert_eq!(super::with_local(Step::AutoTo("all,local".into())), Step::AutoTo("all,local".into()));
        assert_eq!(super::with_local(Step::AutoTo("all,noclean".into())), Step::AutoTo("all,noclean".into()));
        assert_eq!(super::with_local(Step::AutoTo("upscale".into())), Step::AutoTo("upscale".into()));
        assert_eq!(super::with_local(Step::Render), Step::Render);
    }


    #[test]
    fn the_start_rule_with_zero_negative_and_positive() {
        use super::pay::rule;
        use axum::http::StatusCode;
        assert!(rule("Mi Scan", Some(true), 0.01).is_ok(), "above zero, with puedeGastar");
        assert!(rule("Mi Scan", None, 3.0).is_ok(), "the administrator's password");
        for left in [0.0, -0.42, f64::NAN] {
            let e = rule("Mi Scan", Some(true), left).err().unwrap();
            assert_eq!(e.0, StatusCode::PAYMENT_REQUIRED, "{left}");
            assert!(e.1.starts_with("Mi Scan no tiene saldo de Capikoma.") && e.1.contains("Recarga"), "{}", e.1);
        }
        let e = rule("Mi Scan", Some(false), 9.0).err().unwrap();
        assert_eq!(e.0, StatusCode::FORBIDDEN, "no puedeGastar, whatever the balance");
    }

    /// A chapter's summary says, per language, whether it is up on Capibara and whether it is out for readers there
    /// (the chapter rows' marks): a sheet alone is "ficha", a draft "subido", Publicar done "subido" and published.
    #[tokio::test]
    async fn a_chapters_summary_says_what_is_out_on_capibara() {
        let root = std::env::temp_dir().join(format!("capikoma-pub-{}-{}", std::process::id(), crate::store::now_ms()));
        let app = crate::capibara::testing::app_in(&root, Default::default());
        let put = |lang: &str, f: serde_json::Value| {
            let d = root.join("w1/.capikoma/publish").join(lang).join("c01");
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("ficha.json"), f.to_string()).unwrap();
        };
        put("es", serde_json::json!({"status": "PUBLICADO", "chapter": {"id": 7, "state": "published"}}));
        put("pt", serde_json::json!({"status": "BORRADOR", "chapter": {"id": 8, "state": "draft"}}));
        put("en", serde_json::json!({"status": "ficha creada", "chapter": null}));
        let langs: Vec<String> = ["es", "pt", "en", "fr"].map(String::from).to_vec();
        let m = super::publish_of(&app, "w1", &langs, "c01");
        assert_eq!((m["es"]["state"].as_str(), m["es"]["published"].as_bool()), (Some("subido"), Some(true)));
        assert_eq!((m["pt"]["state"].as_str(), m["pt"]["published"].as_bool()), (Some("subido"), Some(false)));
        assert_eq!((m["en"]["state"].as_str(), m["en"]["published"].as_bool()), (Some("ficha"), Some(false)));
        assert!(!m.contains_key("fr"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The page's menu: Quitar el texto, la limpieza, el escalado, each one job of one edit (its save keeps the page
    /// before it in Versiones); nothing else is taken off, and a page with no PSD yet has nothing to take.
    #[tokio::test]
    async fn a_step_taken_off_a_page_is_one_edit() {
        let root = std::env::temp_dir().join(format!("capikoma-clear-{}-{}", std::process::id(), crate::store::now_ms()));
        std::fs::create_dir_all(root.join("w1/raw/c01")).unwrap();
        std::fs::write(root.join("w1/raw/c01/p001.png"), b"\x89PNG").unwrap();
        let app = crate::capibara::testing::app_in(&root, Default::default());
        let q = |pg: &str| axum::extract::Query(serde_json::from_value::<super::Q>(serde_json::json!({"p": "w1", "ch": "c01", "pg": pg})).unwrap());
        let body = |what: &str, lang: &str| axum::Json(super::PageClearBody { what: what.into(), lang: lang.into() });
        let who = || super::Who("ana".into(), false);
        let e = super::page_clear(axum::extract::State(app.clone()), who(), q("p001"), body("clean", "")).await.err().unwrap();
        assert_eq!(e.0, axum::http::StatusCode::CONFLICT, "no PSD yet");
        std::fs::create_dir_all(root.join("w1/pages/c01")).unwrap();
        for (pg, what, lang, op) in [
            ("p001", "text", "es", serde_json::json!([{"op": "clear", "group": "lang_es"}])),
            ("p002", "clean", "", serde_json::json!([{"op": "clear", "group": "clean"}])),
            ("p003", "upscale", "", serde_json::json!([{"op": "rebase", "source": "raw"}])),
        ] {
            std::fs::write(root.join(format!("w1/raw/c01/{pg}.png")), b"\x89PNG").unwrap();
            std::fs::write(root.join(format!("w1/pages/c01/{pg}.psd")), b"8BPS").unwrap();
            let axum::Json(v) = super::page_clear(axum::extract::State(app.clone()), who(), q(pg), body(what, lang)).await.ok().unwrap();
            let id = v["job"]["id"].as_u64().unwrap();
            let j = app.queue.list().into_iter().find(|j| j.id == id).unwrap();
            assert!(matches!(&j.steps[..], [crate::jobs::Step::Edit(o)] if *o == op), "{what}: {:?}", j.steps);
            assert_eq!(j.by, "ana");
        }
        let e = super::page_clear(axum::extract::State(app.clone()), who(), q("p001"), body("clean", "")).await.err().unwrap();
        assert_eq!(e.0, axum::http::StatusCode::CONFLICT, "one at a time: its job still queued");
        std::fs::write(root.join("w1/raw/c01/p004.png"), b"\x89PNG").unwrap();
        std::fs::write(root.join("w1/pages/c01/p004.psd"), b"8BPS").unwrap();
        for (what, lang) in [("base", ""), ("text", ""), ("text", "../x")] {
            let e = super::page_clear(axum::extract::State(app.clone()), who(), q("p004"), body(what, lang)).await.err().unwrap();
            assert_eq!(e.0, axum::http::StatusCode::BAD_REQUEST, "{what} {lang}");
        }
        let _ = std::fs::remove_dir_all(root);
    }

    /// Reemplazar la raw: the old raw to the work's trash, the new one in its place and the page's base made of it by
    /// one edit (Versiones keeps the page before); a page with no PSD gets it made; nothing that isn't an image.
    #[tokio::test]
    async fn a_page_takes_a_new_raw() {
        let root = std::env::temp_dir().join(format!("capikoma-newraw-{}-{}", std::process::id(), crate::store::now_ms()));
        std::fs::create_dir_all(root.join("w1/raw/c01")).unwrap();
        std::fs::create_dir_all(root.join("w1/pages/c01")).unwrap();
        let png = |w: u32| {
            let mut b = vec![];
            image::RgbImage::new(w, 20).write_to(&mut std::io::Cursor::new(&mut b), image::ImageFormat::Png).unwrap();
            b
        };
        std::fs::write(root.join("w1/raw/c01/p001.jpg"), b"old").unwrap();
        std::fs::write(root.join("w1/pages/c01/p001.psd"), b"8BPS").unwrap();
        let app = crate::capibara::testing::app_in(&root, Default::default());
        let q = |pg: &str| axum::extract::Query(serde_json::from_value::<super::Q>(serde_json::json!({"p": "w1", "ch": "c01", "pg": pg})).unwrap());
        let put = |pg: &'static str, b: Vec<u8>| super::page_raw_put(axum::extract::State(app.clone()), super::Who("ana".into(), false), q(pg), b.into());
        assert_eq!(put("p001", b"nope".to_vec()).await.err().unwrap().0, axum::http::StatusCode::BAD_REQUEST);
        let axum::Json(v) = put("p001", png(10)).await.ok().unwrap();
        assert!(!root.join("w1/raw/c01/p001.jpg").exists(), "the old raw left");
        assert_eq!(image::image_dimensions(root.join("w1/raw/c01/p001.png")).unwrap(), (10, 20));
        let trash: Vec<_> = walkdir(&root.join("w1/.capikoma/trash"));
        assert!(trash.iter().any(|p| p.ends_with("raw/c01/p001.jpg")), "kept in the trash: {trash:?}");
        let id = v["job"]["id"].as_u64().unwrap();
        let j = app.queue.list().into_iter().find(|j| j.id == id).unwrap();
        assert!(matches!(&j.steps[..], [crate::jobs::Step::Edit(o)] if *o == serde_json::json!([{"op": "rebase", "source": "raw"}])));
        assert_eq!(put("p404", png(10)).await.err().unwrap().0, axum::http::StatusCode::NOT_FOUND, "no such page");
        let _ = std::fs::remove_dir_all(root);
    }

    fn walkdir(d: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = vec![];
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            if e.path().is_dir() {
                out.extend(walkdir(&e.path()));
            } else {
                out.push(e.path());
            }
        }
        out
    }

    #[tokio::test]
    async fn a_paid_job_charges_its_works_scan_and_billing_reads_it_back() {
        let root = std::env::temp_dir().join(format!("capikoma-pay-{}-{}", std::process::id(), crate::store::now_ms()));
        std::fs::create_dir_all(root.join("w1/raw/c01")).unwrap();
        let app = crate::capibara::testing::app_in(&root, Default::default());
        crate::capibara::testing::put_work_in(&app, "w1", 12);
        let ana = crate::capibara::testing::person(&app, 5, "ana", vec![crate::capibara::testing::scan(12)]);
        assert_eq!(super::pay::start(&app, Some(ana.user.id), "ana", "w1").err().unwrap().0, axum::http::StatusCode::PAYMENT_REQUIRED);
        crate::credits::apply_recargas(&app.credits, &[crate::credits::Recarga { id: 3, organization_id: 12, usd: 2.0, usuario: Some(serde_json::json!({"username": "Ana"})), creada: String::new() }], 0);
        let p = super::pay::start(&app, Some(ana.user.id), "ana", "w1").ok().unwrap();
        assert_eq!((p.wallet.as_str(), p.who.as_str()), ("scan:12", "ana"));
        // (two calls returned, on two days, then a third in an archived work: each line is its charge)
        std::fs::create_dir_all(root.join("w1/.capikoma")).unwrap();
        std::fs::write(root.join("w1/.capikoma/ai-spend.jsonl"), "{\"at\":1,\"day\":\"2026-11-09\",\"what\":\"genfill\",\"usd\":0.1,\"wallet\":\"scan:12\",\"by\":\"ana\",\"page\":\"c01/p001\"}\n{\"at\":2,\"day\":\"2026-11-10\",\"what\":\"chapter_translate\",\"usd\":0.2,\"wallet\":\"scan:12\",\"by\":\"ana\"}\n{\"at\":3,\"day\":\"2026-11-10\",\"usd\":5,\"wallet\":\"capibara\"}\n").unwrap();
        std::fs::create_dir_all(root.join("_archived/w0/raw")).unwrap();
        std::fs::create_dir_all(root.join("_archived/w0/.capikoma")).unwrap();
        std::fs::write(root.join("_archived/w0/.capikoma/ai-spend.jsonl"), "{\"at\":4,\"day\":\"2026-11-10\",\"usd\":0.05,\"wallet\":\"scan:12\"}\n").unwrap();
        assert!((super::credits_left(&app, "scan:12") - (2.0 - 0.7)).abs() < 1e-9, "an archived work's spending still counts; Capibara's never");
        let who = super::Who("ana".into(), false);
        let access = super::Access { user: Some(ana.user.id), scan: Some(12), ..Default::default() };
        let axum::Json(b) = super::billing(axum::extract::State(app.clone()), who, access, super::Admin(false), axum::extract::Query(super::BillingQ { scan: None, tz: None })).await.ok().unwrap();
        assert_eq!(b["nombre"], "Scan 12");
        assert_eq!(b["topups"][0]["by"], "Ana");
        assert!((b["left"].as_f64().unwrap() - 1.3).abs() < 1e-9);
        assert_eq!(b["days"].as_array().unwrap().len(), 2);
        // (without puedeGastar: refused)
        let beto = crate::capibara::testing::person(&app, 6, "beto", vec![crate::capibara::Scan { puede_gastar: false, ..crate::capibara::testing::scan(12) }]);
        let access = super::Access { user: Some(beto.user.id), scan: Some(12), ..Default::default() };
        assert!(super::billing(axum::extract::State(app.clone()), super::Who("beto".into(), false), access, super::Admin(false), axum::extract::Query(super::BillingQ { scan: None, tz: None })).await.is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn an_upscale_waiting_shows_as_a_job() {
        let u = crate::gpu::Upscale { id: 7, project: "w".into(), chapter: "c".into(), page: "p".into(), scale: 4, then: "rebase".into(), from: String::new(), wallet: "s".into(), created: 5, model: "auto".into(), content: "auto".into(), by: "ana".into(), only: String::new(), opts: Default::default() };
        let j = serde_json::to_value(super::upscale_job(&u, crate::jobs::State::Queued)).unwrap();
        assert_eq!(j["id"], (1u64 << 40) + 7);
        assert_eq!(j["state"], "queued");
        assert_eq!(j["steps"][0]["arg"][0]["source"], "worker");
        assert_eq!(j["ended"], 0);
    }

    #[test]
    fn a_pages_counts_come_from_its_layer_cache() {
        let c = br#"{"psd_mtime": 1.5, "groups": {"clean": {"children": [{"name": "fragment_1_1"}, {"name": "retoque_1"}]}, "lang_es": {"children": []}, "base": {}}}"#;
        let got = super::layer_counts(c).unwrap();
        assert_eq!((got["clean"], got["lang_es"], got["base"]), (2, 0, 0));
        // a damaged file or none of the shape: nothing is claimed
        assert_eq!(super::layer_counts(b"{no"), None);
        assert_eq!(super::layer_counts(br#"{"groups": 3}"#), None);
    }

    #[test]
    fn the_build_is_the_web_code_not_the_process_start() {
        // a restart serves the same code: open tabs must not reload (only a deploy of new web code changes it)
        let a = build_id();
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert_eq!(a, build_id());
        assert!(a.ends_with(assets_version()), "{a}");
    }

    #[test]
    fn a_redrawn_fragment_keeps_its_place_and_device() {
        assert_eq!(redrawn_meta(Some(4), Some(9), None, Some("cpu"), false), Some(json!({"x": 4, "y": 9, "device": "cpu"})));
        assert_eq!(redrawn_meta(Some(4), Some(9), None, None, false), Some(json!({"x": 4, "y": 9})));
        // a page-size PNG has no place; a device nobody knows isn't kept
        assert_eq!(redrawn_meta(Some(4), Some(9), Some(1725), None, false), Some(json!({"x": 4, "y": 9, "sw": 1725})), "the page's width it was made at");
        assert_eq!(redrawn_meta(None, None, None, Some("directml"), false), Some(json!({"device": "directml"})));
        assert_eq!(redrawn_meta(Some(4), None, None, Some("<b>gpu</b>"), false), None);
        // the worker changed no pixel: said, its op reads no picture
        assert_eq!(redrawn_meta(Some(4), Some(9), None, None, true), Some(json!({"nothing": true, "x": 4, "y": 9})));
    }

    #[test]
    fn the_work_a_query_names_and_who_may_open_it() {
        let uri: axum::http::Uri = "/api/page?p=obra%20uno&ch=c1&pg=p1".parse().unwrap();
        assert_eq!(query_project(&uri), vec!["obra uno".to_string()]);
        let uri: axum::http::Uri = "/api/jobs?limit=5&project=b&p=a".parse().unwrap();
        assert_eq!(query_project(&uri), vec!["b".to_string(), "a".to_string()]);
        assert!(query_project(&"/api/projects".parse().unwrap()).is_empty());
        let some = Access { user: Some(1), only: Some(Arc::new(["a".to_string()].into_iter().collect())), ..Default::default() };
        assert!(some.ok("a") && !some.ok("b") && some.ok_key("a/c1/p1") && !some.ok_key("b/c1/p1"));
        assert!(some.check("b").is_err() && some.check("").is_ok());
        assert!(Access::default().ok("anything"));
    }

    use super::*;

    const RULES: &str = "obra:\n  titulo: X\n  idiomas: [es]\nglosario:\n  - {original: a, traduccion: b}\n";

    #[test]
    fn a_new_work_starts_with_valid_rules_and_the_house_lettering() {
        let r = new_rules("Your Eyes Only", "en", &["es".to_string()], "es", None);
        assert!(rules_text(&r).is_ok(), "the template passes its own check: {r}");
        let v: serde_yaml::Value = serde_yaml::from_str(&r).unwrap();
        assert_eq!(v["obra"]["negrita"].as_str(), Some("auto"));
        assert_eq!(v["obra"]["contorno"].as_u64(), Some(4));
        assert_eq!(v["obra"]["idioma_original"].as_str(), Some("en"));
    }

    #[test]
    fn rules_come_as_yaml_or_wrapped_in_json() {
        assert_eq!(rules_text(RULES).unwrap(), RULES);
        let wrapped = serde_json::to_string(&json!({ "rules": RULES })).unwrap();
        assert_eq!(rules_text(&wrapped).unwrap(), RULES, "the JSON wrapper is unwrapped, not saved as the YAML");
    }

    /// Every route of the router, as its source declares it: (method, path). Every file of src/ is read, so a route
    /// mounted from a new file is walked too (the agent API's come from its own table, agentapi.rs `routes`, walked there).
    fn every_route() -> Vec<(axum::http::Method, String)> {
        fn files(dir: &std::path::Path, out: &mut Vec<String>) {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                if e.path().is_dir() {
                    files(&e.path(), out);
                } else if e.path().extension().is_some_and(|x| x == "rs") {
                    out.push(std::fs::read_to_string(e.path()).unwrap());
                }
            }
        }
        let mut src = vec![];
        files(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut src);
        assert!(src.len() > 30, "the sources were found: {}", src.len());
        let mut out = vec![];
        for s in &src {
            for part in s.split(".route(\"").skip(1) {
                let Some((path, rest)) = part.split_once('"') else { continue };
                // (the methods: up to the next route, or the end of the router)
                let rest = rest.split(";\n").next().unwrap_or(rest);
                for (m, name) in [(axum::http::Method::GET, "get("), (axum::http::Method::POST, "post("), (axum::http::Method::PUT, "put("), (axum::http::Method::PATCH, "patch("), (axum::http::Method::DELETE, "delete(")] {
                    if rest.match_indices(name).any(|(i, _)| i == 0 || matches!(rest.as_bytes()[i - 1], b'.' | b'(' | b' ' | b':')) {
                        out.push((m, path.to_string()));
                    }
                }
            }
        }
        out.sort_by(|a, b| (a.1.as_str(), a.0.as_str()).cmp(&(b.1.as_str(), b.0.as_str())));
        out.dedup();
        out
    }

    #[test]
    fn items_waiting_for_manga_lama_are_counted_once_each() {
        let dir = std::env::temp_dir().join(format!("capikoma-wait-{}", crate::accounts::random_token()));
        let at = dir.join(".capikoma").join("pending").join("c1");
        std::fs::create_dir_all(&at).unwrap();
        std::fs::write(at.join("p1.json"), r#"[{"name":"fragment_7_1","n":7},{"name":"fragment_7_2","n":7},{"name":"fragment_9_1","n":9}]"#).unwrap();
        std::fs::write(at.join("p2.json"), "[]").unwrap();
        std::fs::write(at.join("p3.json"), "{broken").unwrap();
        assert_eq!(super::waiting_items(&dir, "c1", "p1"), 2);
        assert_eq!(super::waiting_items(&dir, "c1", "p2"), 0);
        assert_eq!(super::waiting_items(&dir, "c1", "p3"), 0);
        assert_eq!(super::waiting_items(&dir, "c1", "p4"), 0, "nothing waits: no file");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_optimized_copy_counts_only_while_it_is_its_renders() {
        let dir = std::env::temp_dir().join(format!("capikoma-opt-{}", crate::accounts::random_token()));
        let page = crate::library::Page { project: "o".into(), chapter: "c1".into(), page: "p1".into(), dir: dir.clone() };
        let out = page.optimized("es", "webp");
        assert!(out.ends_with(".capikoma/publish/es/c1/webp/p1.webp"), "{out:?}");
        assert_eq!(super::opt_view("up"), "raw");
        assert_eq!(super::opt_view("raw"), "raw-upload");
        assert!(page.optimized_record("es", "webp").is_none(), "nothing yet");
        let render = page.type_png("es");
        std::fs::create_dir_all(render.parent().unwrap()).unwrap();
        std::fs::write(&render, b"0123456789").unwrap();
        std::fs::create_dir_all(out.parent().unwrap()).unwrap();
        std::fs::write(&out, b"0123").unwrap();
        // (the record as optimize.py writes it beside its file)
        let ns = std::fs::metadata(&render).unwrap().modified().unwrap().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64;
        let rec = json!({"how": "calidad 88", "psnr": 45.2, "ssim": 0.994, "size": [10, 10], "before": 10, "after": 4, "src_mtime_ns": ns, "format": "webp"});
        std::fs::write(dir.join(".capikoma/publish/es/c1/webp/p1.webp.json"), rec.to_string()).unwrap();
        assert_eq!(page.optimized_record("es", "webp").unwrap()["after"], 4);
        assert!(page.optimized_record("es", "png").is_none(), "another format");
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(10);
        std::fs::File::options().write(true).open(&render).unwrap().set_modified(later).unwrap();
        assert!(page.optimized_record("es", "webp").is_none(), "the render changed");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_export_takes_a_picture_only_as_new_as_its_psd() {
        let dir = std::env::temp_dir().join(format!("capikoma-exp-{}", crate::accounts::random_token()));
        let page = crate::library::Page { project: "o".into(), chapter: "c1".into(), page: "p1".into(), dir: dir.clone() };
        let write = |p: std::path::PathBuf| {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"x").unwrap();
            p
        };
        assert_eq!(super::export_file(&page, "psd"), None);
        assert_eq!(super::export_file(&page, "es"), None, "no PSD: no language picture");
        assert_eq!(super::export_file(&page, "raw"), None);
        let raw = write(dir.join("raw").join("c1").join("p1.png"));
        assert_eq!(super::export_file(&page, "raw"), Some(Ok(raw)));
        let psd = write(page.psd());
        assert_eq!(super::export_file(&page, "psd"), Some(Ok(psd.clone())));
        assert_eq!(super::export_file(&page, "es"), Some(Err(())), "not rendered yet");
        let view = write(page.type_png("es"));
        assert_eq!(super::export_file(&page, "es"), Some(Ok(view.clone())));
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(10);
        std::fs::File::options().write(true).open(&psd).unwrap().set_modified(later).unwrap();
        assert_eq!(super::export_file(&page, "es"), Some(Err(())), "older than its PSD");
        std::fs::File::options().write(true).open(&view).unwrap().set_modified(later).unwrap();
        assert_eq!(super::export_file(&page, "es"), Some(Ok(view)));
        // (the base and the clean page, as new as the PSD, the same way)
        assert_eq!(super::export_file(&page, "up"), Some(Err(())), "the base not rendered yet");
        let up = write(page.up());
        std::fs::File::options().write(true).open(&up).unwrap().set_modified(later).unwrap();
        assert_eq!(super::export_file(&page, "up"), Some(Ok(up)));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn a_person_reaches_only_the_works_of_their_scans_by_any_route() {
        use crate::capibara::testing::{close_server, person, put_work_in, scan, set_scans};
        use tower::ServiceExt;
        let (app, dir) = landing_app("scans", "http://127.0.0.1:9/latest.json");
        close_server(&dir);
        for (w, s) in [("a", 12), ("b", 13)] {
            std::fs::create_dir_all(dir.join(w).join("raw").join("c1")).unwrap();
            std::fs::write(dir.join(w).join("rules.yaml"), "obra:\n  idiomas: [es]\n  idioma_base: es\n").unwrap();
            put_work_in(&app, w, s);
        }
        let ana = person(&app, 1, "ana", vec![scan(12)]);
        let both = person(&app, 2, "bo", vec![scan(12), scan(13)]);
        let r = router(app.clone());
        let ask = |m: axum::http::Method, uri: String, session: String, body: String| {
            let b = Request::builder().method(m).uri(format!("/capikoma{uri}")).header(header::COOKIE, format!("vs_session={session}")).header(header::CONTENT_TYPE, "application/json");
            r.clone().oneshot(b.body(Body::from(body)).unwrap())
        };
        // ---- every route naming a work it can't open, whatever else it asks: refused before anything of it runs
        let open_paths = OPEN_PATHS;
        let routes = every_route();
        assert!(routes.len() > 100, "the routes were found: {}", routes.len());
        let mut refused = 0;
        for (m, path) in routes.iter().filter(|(_, p)| !p.starts_with("/agent/") && !p.starts_with("/internal/") && !open_paths.contains(&p.as_str())) {
            let uri: String = path.split('/').map(|seg| if seg.starts_with("{*") { "x/y" } else if seg.starts_with('{') { "1" } else { seg }).collect::<Vec<_>>().join("/");
            let res = ask(m.clone(), format!("{uri}?p=b&project=b"), ana.session.clone(), "{}".into()).await.unwrap();
            assert_eq!(res.status(), StatusCode::FORBIDDEN, "{m} {uri}");
            let body = axum::body::to_bytes(res.into_body(), 1 << 16).await.unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(), json!({"error": "no tienes acceso a esa obra"}), "{m} {uri}");
            refused += 1;
        }
        assert!(refused > 90, "{refused}");
        // (and the ones that name it in their body)
        for (path, body) in [("/api/ai/start", json!({"project": "b", "chapter": "c1", "page": "p1", "kind": "x"})), ("/api/gpu/claim", json!({"p": "b", "ch": "c1", "pg": "p1", "bid": "abcdef", "names": []})), ("/api/jobs/clear", json!({"project": "b"}))] {
            let res = ask(axum::http::Method::POST, path.into(), ana.session.clone(), body.to_string()).await.unwrap();
            assert_eq!(res.status(), StatusCode::FORBIDDEN, "{path}");
        }
        // ---- the lists: only the scan they're on, and the rest still opens
        let list = |s: String| {
            let ask = ask.clone();
            async move {
                let res = ask(axum::http::Method::GET, "/api/projects".into(), s, String::new()).await.unwrap();
                let v: Value = serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 1 << 20).await.unwrap()).unwrap();
                v.as_array().unwrap().iter().map(|w| w["id"].as_str().unwrap().to_string()).collect::<Vec<_>>()
            }
        };
        assert_eq!(list(both.session.clone()).await, vec!["a".to_string()]);
        let res = ask(axum::http::Method::GET, "/api/project?p=b".into(), both.session.clone(), String::new()).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK, "a work of a scan of theirs opens by name");
        // (another scan chosen: the Bun server's route; this server reads it from the link)
        app.capibara.choose_for_test(both.user.id, 13);
        assert_eq!(list(both.session.clone()).await, vec!["b".to_string()], "the scan changed, the library with it");
        // ---- a new work goes in the scan they're on
        let res = ask(axum::http::Method::POST, "/api/projects".into(), both.session.clone(), json!({"name": "nueva"}).to_string()).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(app.capibara.scan_of("nueva"), Some(13));
        assert_eq!(serde_json::from_str::<Value>(&std::fs::read_to_string(dir.join("nueva/.capikoma/scan.json")).unwrap()).unwrap(), json!({"scan": 13}));
        // ---- the permission removed: at the next good answer, by the same session; none of theirs: no new work
        set_scans(&app, both.user.id, vec![scan(12)]);
        assert_eq!(ask(axum::http::Method::GET, "/api/project?p=b".into(), both.session.clone(), String::new()).await.unwrap().status(), StatusCode::FORBIDDEN);
        assert_eq!(list(both.session.clone()).await, vec!["a".to_string()]);
        set_scans(&app, both.user.id, vec![]);
        let res = ask(axum::http::Method::POST, "/api/projects".into(), both.session.clone(), json!({"name": "otra"}).to_string()).await.unwrap();
        assert_eq!(res.status(), StatusCode::FORBIDDEN);
        // ---- a GPU worker's token: the works of its person, by its account or, for old tokens, its name
        let (_, by_id) = app.gpu.new_token("PC de Ana", "cualquier nombre", Some(ana.user.id)).unwrap();
        let (_, by_name) = app.gpu.new_token("PC vieja", "ana", None).unwrap();
        let (_, nobody) = app.gpu.new_token("PC sola", "alguien que ya no está", None).unwrap();
        let (_, admin) = app.gpu.new_token("PC admin", "human", None).unwrap();
        let raw = |t: String, w: &'static str| {
            let r = r.clone();
            async move { r.oneshot(Request::builder().uri(format!("/capikoma/api/page/raw?p={w}&ch=c1&pg=p1")).header(header::AUTHORIZATION, format!("Bearer {t}")).body(Body::empty()).unwrap()).await.unwrap().status() }
        };
        assert_eq!(raw(by_id.clone(), "b").await, StatusCode::FORBIDDEN);
        assert_ne!(raw(by_id, "a").await, StatusCode::FORBIDDEN);
        assert_eq!(raw(by_name, "b").await, StatusCode::FORBIDDEN);
        assert_eq!(raw(nobody, "a").await, StatusCode::FORBIDDEN, "no account behind it");
        assert_eq!(raw(admin, "b").await, StatusCode::FORBIDDEN, "made with the administrator's password: nobody's scans, refused");
        // ---- what the app reads of who it is: no session anywhere
        let res = ask(axum::http::Method::GET, "/api/auth/me".into(), ana.session.clone(), String::new()).await.unwrap();
        let text = String::from_utf8(axum::body::to_bytes(res.into_body(), 1 << 16).await.unwrap().to_vec()).unwrap();
        assert!(text.contains("\"gate\":\"in\"") && text.contains("\"nombre\":\"Scan 12\"") && !text.contains("sesion-de-prueba"), "{text}");
        // ---- no answer to work from: a plain refusal; no session behind it: back to sign-in
        app.capibara.age_team_for_test(ana.user.id);
        let res = ask(axum::http::Method::GET, "/api/projects".into(), ana.session.clone(), String::new()).await.unwrap();
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
        app.capibara.drop_person(ana.user.id);
        assert_eq!(ask(axum::http::Method::GET, "/api/projects".into(), ana.session.clone(), String::new()).await.unwrap().status(), StatusCode::UNAUTHORIZED);
        assert!(app.accounts.by_token(&ana.session).is_none(), "its session is over");
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn the_old_ways_in_are_gone() {
        use tower::ServiceExt;
        let (app, dir) = landing_app("gone", "http://127.0.0.1:9/latest.json");
        crate::capibara::testing::close_server(&dir);
        let r = router(app);
        // (3.50.0's sign-in, the last app on Estable with Capikoma's own accounts: told to update, in words it shows)
        for path in ["/api/auth/email", "/api/auth/email/verify"] {
            let res = r.clone().oneshot(Request::builder().method("POST").uri(format!("/capikoma{path}")).header(header::CONTENT_TYPE, "application/json").body(Body::from(r#"{"email":"ana@capichan.com","invite":""}"#)).unwrap()).await.unwrap();
            assert_eq!(res.status(), StatusCode::UPGRADE_REQUIRED, "{path}");
            let v: Value = serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 4096).await.unwrap()).unwrap();
            assert_eq!(v["error"], "ya existe una versión nueva de Capikoma: descárgala en capichan.com/capikoma y vuelve a entrar");
        }
        // (an app older than the server asks for: the same at its sign-in and its session's check)
        // (its sign-in is the Bun server's: server-ts/test/login.test.ts)
        for (method, path) in [("GET", "/api/auth/me")] {
            let res = r.clone().oneshot(Request::builder().method(method).uri(format!("/capikoma{path}")).header("x-capikoma-app", "3.55.0").header(header::CONTENT_TYPE, "application/json").body(Body::from("{}")).unwrap()).await.unwrap();
            assert_eq!(res.status(), StatusCode::UPGRADE_REQUIRED, "{path}");
        }
        let res = r.clone().oneshot(Request::builder().uri("/capikoma/api/auth/me").header("x-capikoma-app", "3.72.0").body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK, "the app of now comes in");
        let res = r.clone().oneshot(Request::builder().uri("/capikoma/api/auth/me").body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK, "and one that doesn't say its version yet (3.56.0 to 3.71.0)");
        for path in ["/api/invites/redeem", "/api/capibara/code", "/api/capibara/verify", "/api/capibara/unlink"] {
            let res = r.clone().oneshot(Request::builder().method("POST").uri(format!("/capikoma{path}")).header(header::CONTENT_TYPE, "application/json").body(Body::from("{}")).unwrap()).await.unwrap();
            // (nothing answers there: the landing's fallback, which takes no POST)
            assert_eq!(res.status(), StatusCode::METHOD_NOT_ALLOWED, "{path}");
        }
        let res = r.oneshot(Request::builder().uri("/capikoma/api/accounts").body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(res.status(), StatusCode::SEE_OTHER, "only the landing's fallback answers: no account list route");
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn health_is_the_operators_and_healthz_only_says_up() {
        use crate::capibara::testing::{close_server, person, scan};
        use tower::ServiceExt;
        let (app, dir) = landing_app("health", "http://127.0.0.1:9/latest.json");
        close_server(&dir);
        std::fs::OpenOptions::new().append(true).open(dir.join(".capibara_service")).and_then(|mut f| std::io::Write::write_all(&mut f, b"CAPIKOMA_OPERATORS=7\n")).unwrap();
        let ana = person(&app, 1, "ana", vec![scan(12)]);
        let op = person(&app, 7, "olga", vec![scan(12)]);
        let r = router(app.clone());
        let get = |uri: &'static str, session: Option<String>| {
            let mut b = Request::builder().uri(format!("/capikoma{uri}"));
            if let Some(s) = session {
                b = b.header(header::COOKIE, format!("vs_session={s}"));
            }
            r.clone().oneshot(b.body(Body::empty()).unwrap())
        };
        // ---- up, for anyone, and nothing else in it
        let res = get("/healthz", None).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(serde_json::from_slice::<Value>(&axum::body::to_bytes(res.into_body(), 4096).await.unwrap()).unwrap(), json!({"ok": true}));
        // ---- the report: no session, a person of a scan, an operator
        assert_eq!(get("/api/health", None).await.unwrap().status(), StatusCode::UNAUTHORIZED);
        let res = get("/api/health", Some(ana.session.clone())).await.unwrap();
        assert_eq!(res.status(), StatusCode::FORBIDDEN);
        let res = get("/api/health", Some(op.session.clone())).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let v: Value = serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 1 << 16).await.unwrap()).unwrap();
        for k in ["ok", "problems", "warnings", "version", "started", "disk", "queue", "gpu", "recargas", "models"] {
            assert!(!v[k].is_null(), "{k}: {v}");
        }
        assert!(v["disk"]["free_gb"].as_u64().is_some() && v["recargas"]["configured"] == true, "{v}");
        let text = v.to_string();
        assert!(!text.contains("test-token") && !text.contains("sesion-de-prueba"), "no secret in it");
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn a_work_goes_out_as_a_koma_and_comes_back_in_whole() {
        use tower::ServiceExt;
        let (app, dir) = landing_app("koma", "http://127.0.0.1:9/latest.json");
        for (f, b) in [("w/rules.yaml", "obra:\n  idiomas: [es]\n  idioma_base: es\n  titulo: W\n"), ("w/raw/c1/p001.jpg", "raw"), ("w/pages/c1/p001.psd", "psd"), ("w/.capikoma/render/es/c1/p001.png", "made again")] {
            std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
            std::fs::write(dir.join(f), b).unwrap();
        }
        let r = router(app.clone());
        let res = r.clone().oneshot(Request::builder().uri("/capikoma/api/koma?p=w").body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert!(res.headers()[header::CONTENT_DISPOSITION].to_str().unwrap().contains("w.koma"));
        let koma = axum::body::to_bytes(res.into_body(), 1 << 24).await.unwrap();
        // ---- gone from here, it comes back from its file as the same work
        std::fs::remove_dir_all(dir.join("w")).unwrap();
        let res = r.clone().oneshot(Request::builder().method("POST").uri("/capikoma/api/koma/import").body(Body::from(koma.clone())).unwrap()).await.unwrap();
        let st = res.status();
        let v: Value = serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 1 << 16).await.unwrap()).unwrap();
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!((v["id"].as_str(), v["new"].as_bool()), (Some("w"), Some(true)), "{v}");
        assert_eq!(std::fs::read_to_string(dir.join("w/pages/c1/p001.psd")).unwrap(), "psd");
        assert!(!dir.join("w/.capikoma/render").exists(), "renders are made again, not carried");
        // ---- the same file again: the same work, nothing new
        let res = r.clone().oneshot(Request::builder().method("POST").uri("/capikoma/api/koma/import").body(Body::from(koma)).unwrap()).await.unwrap();
        let v: Value = serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 1 << 16).await.unwrap()).unwrap();
        assert_eq!((v["id"].as_str(), v["new"].as_bool(), v["added"].as_u64()), (Some("w"), Some(false), Some(0)), "{v}");
        // ---- not a koma: said
        let res = r.clone().oneshot(Request::builder().method("POST").uri("/capikoma/api/koma/import").body(Body::from("hola")).unwrap()).await.unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn a_nearly_full_disk_refuses_uploads_and_paid_work_and_keeps_saves() {
        use tower::ServiceExt;
        let (app, dir) = landing_app("full", "http://127.0.0.1:9/latest.json");
        std::fs::create_dir_all(dir.join("w").join("raw").join("c1")).unwrap();
        std::fs::write(dir.join("w").join("rules.yaml"), "obra:\n  idiomas: [es]\n  idioma_base: es\n").unwrap();
        let r = router(app.clone());
        let png = {
            let mut out = std::io::Cursor::new(vec![]);
            image::RgbImage::from_pixel(8, 8, image::Rgb([255, 255, 255])).write_to(&mut out, image::ImageFormat::Png).unwrap();
            out.into_inner()
        };
        let put = |pg: &'static str, body: Vec<u8>| r.clone().oneshot(Request::builder().method("PUT").uri(format!("/capikoma/api/chapter/page?p=w&ch=c1&pg={pg}")).body(Body::from(body)).unwrap());
        // ---- 14 GB free: no upload, no paid work; the answer says what and what to do
        crate::health::FREE_FOR_TEST.with(|f| f.set(Some(14 << 30)));
        let res = put("p001", png.clone()).await.unwrap();
        assert_eq!(res.status(), StatusCode::INSUFFICIENT_STORAGE);
        let v: Value = serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(v["error"], crate::health::DISK_FULL);
        assert!(crate::library::raw_stems(&dir.join("w"), "c1").is_empty(), "nothing written");
        let res = r.clone().oneshot(Request::builder().method("POST").uri("/capikoma/api/chapter/import?p=w&ch=c2").header(header::CONTENT_TYPE, "application/json").body(Body::from(r#"{"mode":"new"}"#)).unwrap()).await.unwrap();
        assert_eq!(res.status(), StatusCode::INSUFFICIENT_STORAGE);
        assert!(!dir.join("w/raw/c2").exists());
        let mut paid = (*app.cfg).clone();
        paid.paid_ai = true;
        let app2 = Arc::new(App { cfg: Arc::new(paid), store: app.store.clone(), queue: app.queue.clone(), warm: app.warm.clone(), fontfind: app.fontfind.clone(), events: app.events.clone(), token: String::new(), accounts: app.accounts.clone(), credits: app.credits.clone(), gpu: app.gpu.clone(), agent_tokens: app.agent_tokens.clone(), landing: app.landing.clone(), telemetry: app.telemetry.clone(), capibara: app.capibara.clone(), bucket: None, publish: Default::default() });
        crate::capibara::testing::put_work_in(&app2, "w", 12);
        app2.credits.grant("scan:12", 5.0, "prueba", "prueba").unwrap();
        assert_eq!(super::pay::start(&app2, None, "admin", "w").err().unwrap().0, StatusCode::INSUFFICIENT_STORAGE, "paid work doesn't start");
        // ---- what is already there still saves: a note, the work's rules
        let res = r.clone().oneshot(Request::builder().method("PUT").uri("/capikoma/api/project/rules?p=w").body(Body::from("obra:\n  idiomas: [es]\n  idioma_base: es\n  titulo: W\n")).unwrap()).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK, "a save goes on");
        // ---- 16 GB: both again (the warning is the operators')
        crate::health::FREE_FOR_TEST.with(|f| f.set(Some(16 << 30)));
        assert!(super::pay::start(&app2, None, "admin", "w").is_ok());
        let res = put("p001", png).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(crate::library::raw_stems(&dir.join("w"), "c1"), vec!["p001".to_string()]);
        let v = crate::health::report(&app);
        assert_eq!(v["disk"]["level"], "warn");
        assert!(v["ok"] == true && v["warnings"][0].as_str().unwrap().starts_with("Quedan 16 GB libres"), "{v}");
        crate::health::FREE_FOR_TEST.with(|f| f.set(Some(14 << 30)));
        let v = crate::health::report(&app);
        assert!(v["ok"] == false && v["problems"][0].as_str().unwrap().starts_with("Quedan 14 GB libres"), "{v}");
        crate::health::FREE_FOR_TEST.with(|f| f.set(None));
        std::fs::remove_dir_all(dir).ok();
    }

    /// The routes outside the session's door: the ways in and out, the account's own, usage data, and up-or-not.
    /// (the way in, Salir and the name are the Bun server's: server-ts/src/routes.ts)
    /// (and the paid AI for a PC, whose key is the person's session itself: aiproxy.rs checks it)
    const OPEN_PATHS: [&str; 10] = ["/api/login", "/api/auth/email", "/api/auth/email/verify", "/api/me/photo", "/api/auth/me", "/api/telemetry", "/healthz", "/internal/changed", "/internal/view", "/ai/v1/{provider}/{*path}"];

    fn uri_of(path: &str) -> String {
        path.split('/').map(|seg| if seg.starts_with("{*") { "x/y" } else if seg.starts_with('{') { "1" } else { seg }).collect::<Vec<_>>().join("/")
    }

    #[tokio::test]
    async fn nothing_but_the_ways_in_answers_without_a_session() {
        use tower::ServiceExt;
        let (app, dir) = landing_app("nosession", "http://127.0.0.1:9/latest.json");
        crate::capibara::testing::close_server(&dir);
        let r = router(app.clone());
        let mut walked = 0;
        for (m, path) in every_route().iter().filter(|(_, p)| !p.starts_with("/agent/") && !p.starts_with("/internal/") && !OPEN_PATHS.contains(&p.as_str())) {
            for cookie in ["", "vs_session=no-such-session", "capikoma=guess"] {
                let res = r.clone().oneshot(Request::builder().method(m.clone()).uri(format!("/capikoma{}", uri_of(path))).header(header::COOKIE, cookie).header(header::CONTENT_TYPE, "application/json").body(Body::from("{}")).unwrap()).await.unwrap();
                assert_eq!(res.status(), StatusCode::UNAUTHORIZED, "{m} {path} with «{cookie}»");
            }
            walked += 1;
        }
        assert!(walked > 100, "{walked}");
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn a_gpu_token_reaches_only_the_gpu_routes_and_its_persons_works() {
        use crate::capibara::testing::{close_server, person, put_work_in, scan};
        use tower::ServiceExt;
        let (app, dir) = landing_app("gputoken", "http://127.0.0.1:9/latest.json");
        close_server(&dir);
        for (w, s) in [("a", 12), ("b", 13)] {
            std::fs::create_dir_all(dir.join(w).join("raw").join("c1")).unwrap();
            put_work_in(&app, w, s);
        }
        let ana = person(&app, 1, "ana", vec![scan(12)]);
        let (_, token) = app.gpu.new_token("PC de Ana", "ana", Some(ana.user.id)).unwrap();
        let r = router(app.clone());
        let (mut worker, mut rest) = (0, 0);
        for (m, path) in every_route().iter().filter(|(_, p)| !p.starts_with("/agent/") && !p.starts_with("/internal/") && !OPEN_PATHS.contains(&p.as_str())) {
            let uri = uri_of(path);
            let ask = |q: &'static str| r.clone().oneshot(Request::builder().method(m.clone()).uri(format!("/capikoma{uri}{q}")).header(header::AUTHORIZATION, format!("Bearer {token}")).header(header::CONTENT_TYPE, "application/json").body(Body::from("{}")).unwrap());
            let said = |res: Response| async move { serde_json::from_slice::<Value>(&axum::body::to_bytes(res.into_body(), 1 << 16).await.unwrap()).unwrap_or(Value::Null)["error"].as_str().unwrap_or_default().to_string() };
            if worker_path(&uri) {
                // (its own routes: never on a work of another scan)
                let res = ask("?p=b&project=b").await.unwrap();
                assert_eq!(res.status(), StatusCode::FORBIDDEN, "{m} {uri}");
                assert_eq!(said(res).await, "no tienes acceso a esa obra", "{m} {uri}");
                worker += 1;
            } else {
                // (anything else: not with a GPU token, even on a work of its person)
                let res = ask("?p=a&project=a").await.unwrap();
                assert_eq!(res.status(), StatusCode::FORBIDDEN, "{m} {uri}");
                assert_eq!(said(res).await, "un token de GPU solo sirve para el trabajo de GPU", "{m} {uri}");
                rest += 1;
            }
        }
        assert!(worker >= 8 && rest > 90, "{worker} {rest}");
        // (a token nobody made)
        let res = r.clone().oneshot(Request::builder().uri("/capikoma/api/gpu/next").header(header::AUTHORIZATION, "Bearer vw_0000").body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn a_pc_takes_by_its_mode_and_another_scan_never_sees_whose_it_is() {
        use crate::capibara::testing::{close_server, person, put_work_in, scan};
        use tower::ServiceExt;
        let (app, dir) = landing_app("gpumodes", "http://127.0.0.1:9/latest.json");
        close_server(&dir);
        for (w, s) in [("a", 12), ("b", 13)] {
            std::fs::create_dir_all(dir.join(w).join("raw").join("c1")).unwrap();
            put_work_in(&app, w, s);
        }
        // (a work of no scan: only «Todo Capikoma» takes it)
        std::fs::create_dir_all(dir.join("suelta").join("raw").join("c1")).unwrap();
        let ana = person(&app, 41, "ana4a", vec![scan(12)]);
        let cris = person(&app, 42, "cris4a", vec![scan(12)]);
        let bo = person(&app, 43, "bo4a", vec![scan(13)]);
        let dan = person(&app, 44, "dan4a", vec![scan(14)]);
        let (_, token) = app.gpu.new_token("PC de Ana", "ana4a", Some(ana.user.id)).unwrap();
        app.gpu.add_upscale("b", "c1", "p1", 2, "rebase", "scan:13", "", "", "bo4a", "", "").unwrap();
        let r = router(app.clone());
        let pc = |uri: String| r.clone().oneshot(Request::builder().uri(format!("/capikoma{uri}")).header(header::AUTHORIZATION, format!("Bearer {token}")).body(Body::empty()).unwrap());
        let json_of = |res: Response| async move { serde_json::from_slice::<Value>(&axum::body::to_bytes(res.into_body(), 1 << 20).await.unwrap()).unwrap_or(Value::Null) };
        let as_ = |session: &str, uri: &str| r.clone().oneshot(Request::builder().uri(format!("/capikoma{uri}")).header(header::COOKIE, format!("vs_session={session}")).body(Body::empty()).unwrap());
        // ---- Mi scan o grupo (the default, and what an app from before the modes says): another scan's page waits
        for scope in ["", "&scope=studio", "&scope=scan", "&scope=mine"] {
            assert_eq!(pc(format!("/api/gpu/next?wait=0&kinds=upscale{scope}")).await.unwrap().status(), StatusCode::NO_CONTENT, "{scope}");
        }
        // a page it holds no task on, of another scan: refused as ever
        assert_eq!(pc("/api/page/raw?p=b&ch=c1&pg=p1".into()).await.unwrap().status(), StatusCode::FORBIDDEN);
        // ---- Scans de Capibara: any scan's work, so b's
        let got = json_of(pc("/api/gpu/next?wait=0&kinds=upscale&scope=capibara".into()).await.unwrap()).await;
        assert_eq!((got["p"].as_str(), got["pg"].as_str()), (Some("b"), Some("p1")));
        // now it reaches that page, and only that one
        assert_ne!(pc("/api/page/raw?p=b&ch=c1&pg=p1".into()).await.unwrap().status(), StatusCode::FORBIDDEN);
        assert_eq!(pc("/api/page/raw?p=b&ch=c1&pg=p2".into()).await.unwrap().status(), StatusCode::FORBIDDEN);
        // ---- who sees it: her scan by name; the scan it works for as a PC of the community, nobody's; anyone else not at all
        let workers = |v: Value| v["workers"].as_array().cloned().unwrap_or_default();
        let seen_by_cris = workers(json_of(as_(&cris.session, "/api/gpu/status").await.unwrap()).await);
        assert_eq!(seen_by_cris.len(), 1);
        assert_eq!((seen_by_cris[0]["label"].as_str(), seen_by_cris[0]["person"].as_str(), seen_by_cris[0]["doing"].as_str()), (Some("PC de Ana"), Some("ana4a"), Some("busy")), "her scan: whose, not on what");
        let seen_by_bo = workers(json_of(as_(&bo.session, "/api/gpu/status").await.unwrap()).await);
        assert_eq!(seen_by_bo.len(), 1);
        let c = &seen_by_bo[0];
        assert_eq!((c["label"].as_str(), c["person"].as_str(), c["user"].as_str(), c["page"].as_str()), (Some(crate::gpu::COMMUNITY), Some(""), Some(""), Some("b/c1/p1")));
        assert!(c["pc"].is_null() && c["name"] == "", "no token id, no name: {c}");
        let up = app.gpu.upscale(app.gpu.waiting_upscales(Some("b"))[0].id).unwrap();
        let job = upscale_live(&app, &up);
        let holder = job.gpu.and_then(|g| g.holder).expect("held");
        assert_eq!((holder.label.as_str(), holder.person.as_str(), holder.pc.as_str()), (crate::gpu::COMMUNITY, "", ""), "whoever asked hears no name");
        assert!(workers(json_of(as_(&dan.session, "/api/gpu/status").await.unwrap()).await).is_empty(), "another scan sees nothing");
        // ---- Todo Capikoma: a work of no scan too
        app.gpu.cancel_upscales("b", None).unwrap();
        app.gpu.add_upscale("suelta", "c1", "p1", 2, "rebase", "studio", "", "", "", "", "").unwrap();
        assert_eq!(pc("/api/gpu/next?wait=0&kinds=upscale&scope=capibara".into()).await.unwrap().status(), StatusCode::NO_CONTENT);
        let got = json_of(pc("/api/gpu/next?wait=0&kinds=upscale&scope=all".into()).await.unwrap()).await;
        assert_eq!(got["p"], "suelta");
        // ---- people on the works list: only who shares a scan
        let say = |session: &str, tab: &str| r.clone().oneshot(Request::builder().method("POST").uri("/capikoma/api/presence").header(header::COOKIE, format!("vs_session={session}")).header(header::CONTENT_TYPE, "application/json").body(Body::from(json!({"tab": tab}).to_string())).unwrap());
        for (p, tab) in [(&ana, "t4a1"), (&bo, "t4a2"), (&dan, "t4a3")] {
            assert!(say(&p.session, tab).await.unwrap().status().is_success());
        }
        let names = |v: Value| v["people"].as_array().unwrap().iter().filter_map(|t| t["name"].as_str().map(str::to_string)).filter(|n| n.ends_with("4a")).collect::<Vec<_>>();
        assert_eq!(names(json_of(as_(&cris.session, "/api/activity").await.unwrap()).await), vec!["ana4a".to_string()]);
        let mut by_dan = names(json_of(as_(&dan.session, "/api/activity").await.unwrap()).await);
        by_dan.sort();
        assert_eq!(by_dan, vec!["dan4a".to_string()], "only themselves");
        for k in ["ana4a|t4a1", "bo4a|t4a2", "dan4a|t4a3"] {
            crate::presence::forget(k);
        }
        // ---- a token from before the accounts, made with the operators' password: refused, saying why
        let (_, old) = app.gpu.new_token("PC vieja", "human", None).unwrap();
        let res = r.clone().oneshot(Request::builder().uri("/capikoma/api/gpu/next?wait=0").header(header::AUTHORIZATION, format!("Bearer {old}")).body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(res.status(), StatusCode::FORBIDDEN);
        assert_eq!(json_of(res).await["error"], OLD_TOKEN);
        std::fs::remove_dir_all(dir).ok();
    }

    /// A server with paid AI on, a work `a` of scan 12 with a page, and US$5 on the scan's balance.
    fn paid_app(name: &str) -> (Arc<App>, std::path::PathBuf) {
        let (app, dir) = landing_app(name, "http://127.0.0.1:9/latest.json");
        let mut cfg = (*app.cfg).clone();
        cfg.paid_ai = true;
        let app = Arc::new(App { cfg: Arc::new(cfg), store: app.store.clone(), queue: app.queue.clone(), warm: app.warm.clone(), fontfind: app.fontfind.clone(), events: app.events.clone(), token: String::new(), accounts: app.accounts.clone(), credits: app.credits.clone(), gpu: app.gpu.clone(), agent_tokens: app.agent_tokens.clone(), landing: app.landing.clone(), telemetry: app.telemetry.clone(), capibara: app.capibara.clone(), bucket: None, publish: Default::default() });
        crate::capibara::testing::close_server(&dir);
        std::fs::create_dir_all(dir.join("a").join("raw").join("c1")).unwrap();
        std::fs::write(dir.join("a").join("rules.yaml"), "obra:\n  idiomas: [es]\n  idioma_base: es\n").unwrap();
        let mut png = std::io::Cursor::new(vec![]);
        image::RgbImage::from_pixel(8, 8, image::Rgb([255, 255, 255])).write_to(&mut png, image::ImageFormat::Png).unwrap();
        std::fs::write(dir.join("a/raw/c1/p1.png"), png.into_inner()).unwrap();
        // (a file where its PSD goes: the routes that ask for one find it, nothing here opens it)
        let psd = crate::library::Page { project: "a".into(), chapter: "c1".into(), page: "p1".into(), dir: dir.join("a") }.psd();
        std::fs::create_dir_all(psd.parent().unwrap()).unwrap();
        std::fs::write(psd, b"8BPS").unwrap();
        crate::capibara::testing::put_work_in(&app, "a", 12);
        app.credits.grant("scan:12", 5.0, "prueba", "prueba").unwrap();
        (app, dir)
    }

    #[tokio::test]
    async fn a_member_who_cant_spend_works_free_and_starts_nothing_paid() {
        use crate::capibara::testing::{person, scan};
        use tower::ServiceExt;
        let (app, dir) = paid_app("nospend");
        let mut only_use = scan(12);
        only_use.puede_gastar = false;
        let ana = person(&app, 1, "ana", vec![only_use]);
        let r = router(app.clone());
        let ask = |m: &'static str, uri: &'static str, body: Value| {
            let b = Request::builder().method(m).uri(format!("/capikoma{uri}")).header(header::COOKIE, format!("vs_session={}", ana.session)).header(header::CONTENT_TYPE, "application/json");
            let r = r.clone();
            async move {
                let res = r.oneshot(b.body(Body::from(body.to_string())).unwrap()).await.unwrap();
                let st = res.status();
                let v: Value = serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 1 << 20).await.unwrap()).unwrap_or(Value::Null);
                (st, v)
            }
        };
        // (Relleno generativo set up, with a key that is never used: the refusal comes before any call)
        std::fs::write(dir.join(".openrouter_fill_key"), "sk-never-used\n").unwrap();
        let square = {
            use base64::Engine;
            let mut out = std::io::Cursor::new(vec![]);
            image::RgbImage::from_pixel(256, 256, image::Rgb([255, 255, 255])).write_to(&mut out, image::ImageFormat::Png).unwrap();
            base64::engine::general_purpose::STANDARD.encode(out.into_inner())
        };
        // ---- everything that costs, by each way the app starts it: refused, saying whose permission it is, nothing queued
        let paid: Vec<(&str, &str, Value)> = vec![
            ("POST", "/api/ai/start", json!({"project": "a", "chapter": "c1", "pages": ["p1"]})),
            ("POST", "/api/run?p=a&ch=c1&pg=p1", json!({"steps": ["auto"]})),
            ("POST", "/api/run?p=a&ch=c1&pg=p1", json!({"steps": ["translate"]})),
            ("POST", "/api/run-chapter?p=a&ch=c1", json!({"from": "translate"})),
            ("POST", "/api/run-chapter?p=a&ch=c1", json!({"from": "auto"})),
            ("POST", "/api/edit?p=a&ch=c1&pg=p1", json!({"ops": [{"op": "check"}]})),
            ("POST", "/api/edit?p=a&ch=c1&pg=p1", json!({"ops": [{"op": "ai_review"}]})),
            ("POST", "/api/edit?p=a&ch=c1&pg=p1", json!({"ops": [{"op": "ai_fix"}]})),
            ("POST", "/api/edit?p=a&ch=c1&pg=p1", json!({"ops": [{"op": "retype"}]})),
            ("POST", "/api/edit?p=a&ch=c1&pg=p1", json!({"ops": [{"op": "highlights"}]})),
            ("POST", "/api/edit?p=a&ch=c1&pg=p1", json!({"ops": [{"op": "address_notes"}]})),
            ("POST", "/api/edit?p=a&ch=c1&pg=p1", json!({"ops": [{"op": "genclean", "model": "nano-banana"}]})),
            ("POST", "/api/agent/turn?p=a&ch=c1&pg=p1", json!({"system": "s", "tools": [], "messages": []})),
            ("POST", "/api/page/genfill?p=a&ch=c1&pg=p1", json!({"png": square, "prompt": ""})),
            ("POST", "/api/page/regen?p=a&ch=c1&pg=p1", json!({"png": square, "model": crate::genfill::MODEL, "prompt": "quita los textos"})),
            ("POST", "/api/capibot", json!({"p": "a", "ch": "c1", "pages": "all", "parte": "todo", "modo": "rapido", "cap": 1})),
            ("POST", "/api/chapter/translate?p=a&ch=c1", json!({"pages": "all", "langs": ["es"]})),
        ];
        for (m, uri, body) in &paid {
            let (st, v) = ask(m, uri, body.clone()).await;
            assert_eq!(st, StatusCode::FORBIDDEN, "{m} {uri} {body}: {v}");
            assert_eq!(v["error"], "No tienes permiso para gastar el saldo de Capikoma de Scan 12. Pídeselo al dueño del scan.", "{m} {uri} {body}");
        }
        assert!(app.queue.list().is_empty(), "nothing was queued: {:?}", app.queue.list().iter().map(|j| j.steps.clone()).collect::<Vec<_>>());
        assert!(!dir.join("a/.capikoma/ai-spend.jsonl").exists(), "nothing was charged");
        // ---- the scan's money isn't theirs to see
        let (st, _) = ask("GET", "/api/billing", Value::Null).await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        let (st, v) = ask("GET", "/api/scans", Value::Null).await;
        assert_eq!(st, StatusCode::OK);
        assert!(v["scans"][0].get("saldoUsd").is_none() && v["scans"][0].get("recargaUrl").is_none(), "no balance told: {v}");
        // ---- the free work goes on: the work opens, a chapter and a page come in, a comment, the rules
        let (st, _) = ask("GET", "/api/project?p=a", Value::Null).await;
        assert_eq!(st, StatusCode::OK);
        let (st, v) = ask("POST", "/api/chapter/import?p=a&ch=c2", json!({"mode": "new"})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let (st, v) = ask("POST", "/api/notes?p=a", json!({"chapter": "c1", "page": "p1", "layer": "es", "rect": [0.1, 0.1, 0.2, 0.2], "text": "mira esto"})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let (st, v) = ask("POST", "/api/edit?p=a&ch=c1&pg=p1", json!({"ops": [{"op": "visible", "layer": "lang_es", "on": true}]})).await;
        assert_eq!(st, StatusCode::OK, "a free edit: {v}");
        // ---- with the permission and no balance: 402 and how to top up; with both, the door opens
        crate::capibara::testing::set_scans(&app, ana.user.id, vec![scan(12)]);
        app.credits.grant("scan:12", -5.0, "prueba", "prueba").unwrap();
        let (st, v) = ask("POST", "/api/run?p=a&ch=c1&pg=p1", json!({"steps": ["translate"]})).await;
        assert_eq!(st, StatusCode::PAYMENT_REQUIRED, "{v}");
        assert_eq!(v["error"], "Scan 12 no tiene saldo de Capikoma. Recarga desde las ganancias del scan en Capibara Traductor.");
        app.credits.grant("scan:12", 1.0, "prueba", "prueba").unwrap();
        assert!(super::pay::start(&app, Some(ana.user.id), "ana", "a").is_ok());
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn the_operators_views_are_only_theirs() {
        use crate::capibara::testing::{person, scan};
        use tower::ServiceExt;
        let (app, dir) = paid_app("operators");
        std::fs::OpenOptions::new().append(true).open(dir.join(".capibara_service")).and_then(|mut f| std::io::Write::write_all(&mut f, b"CAPIKOMA_OPERATORS=7\n")).unwrap();
        let ana = person(&app, 1, "ana", vec![scan(12)]);
        let olga = person(&app, 7, "olga", vec![scan(12)]);
        let r = router(app.clone());
        let ask = |m: &'static str, uri: &'static str, session: String| {
            let r = r.clone();
            async move { r.oneshot(Request::builder().method(m).uri(format!("/capikoma{uri}")).header(header::COOKIE, format!("vs_session={session}")).header(header::CONTENT_TYPE, "application/json").body(Body::from(r#"{"scan":12,"usd":1,"note":"x"}"#)).unwrap()).await.unwrap().status() }
        };
        let views = [("GET", "/api/health"), ("GET", "/api/telemetry/summary"), ("GET", "/api/credits/all"), ("POST", "/api/credits"), ("GET", "/api/gpu/bench"), ("POST", "/api/fonts/upload?name=x.ttf"), ("DELETE", "/api/fonts/library?file=x.ttf"), ("GET", "/api/billing?scan=13")];
        for (m, uri) in views {
            assert_eq!(ask(m, uri, ana.session.clone()).await, StatusCode::FORBIDDEN, "{m} {uri}: a person of a scan");
            assert_ne!(ask(m, uri, olga.session.clone()).await, StatusCode::FORBIDDEN, "{m} {uri}: an operator");
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn the_session_cookie_and_every_answer_carry_their_guards() {
        use tower::ServiceExt;
        let (app, dir) = landing_app("guards", "http://127.0.0.1:9/latest.json");
        let mut https = HeaderMap::new();
        https.insert("x-forwarded-proto", "https".parse().unwrap());
        for c in [session_cookie(&app, &https, "s"), format!("capikoma=t; {}", cookie_attrs(&app, &https))] {
            for flag in ["HttpOnly", "SameSite=Strict", "Secure", "Path=/capikoma/"] {
                assert!(c.split("; ").any(|p| p == flag), "{flag} in {c}");
            }
        }
        assert!(!session_cookie(&app, &HeaderMap::new(), "s").contains("Secure"), "plain http on a PC: the cookie still comes back");
        let r = router(app.clone());
        for (uri, proto) in [("/capikoma/healthz", "https"), ("/capikoma/api/projects", "https"), ("/capikoma/", "https"), ("/capikoma/healthz", "http")] {
            let res = r.clone().oneshot(Request::builder().uri(uri).header("x-forwarded-proto", proto).body(Body::empty()).unwrap()).await.unwrap();
            let h = res.headers();
            assert_eq!(h.get("x-content-type-options").unwrap(), "nosniff", "{uri}");
            assert_eq!(h.get("x-frame-options").unwrap(), "DENY", "{uri}");
            assert_eq!(h.get("referrer-policy").unwrap(), "strict-origin-when-cross-origin", "{uri}");
            assert_eq!(h.get("cross-origin-resource-policy").unwrap(), "same-origin", "{uri}");
            assert_eq!(h.get("strict-transport-security").is_some(), proto == "https", "{uri} by {proto}");
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn an_upload_stays_in_its_chapter_whatever_its_name_says() {
        use tower::ServiceExt;
        let (app, dir) = landing_app("smuggle", "http://127.0.0.1:9/latest.json");
        std::fs::create_dir_all(dir.join("w").join("raw").join("c1")).unwrap();
        std::fs::write(dir.join("w").join("rules.yaml"), "obra:\n  idiomas: [es]\n  idioma_base: es\n").unwrap();
        std::fs::create_dir_all(dir.join("otra").join("raw").join("c1")).unwrap();
        let r = router(app.clone());
        let png = {
            let mut out = std::io::Cursor::new(vec![]);
            image::RgbImage::from_pixel(8, 8, image::Rgb([255, 255, 255])).write_to(&mut out, image::ImageFormat::Png).unwrap();
            out.into_inner()
        };
        let enc = |s: &str| s.bytes().map(|b| if b.is_ascii_alphanumeric() { (b as char).to_string() } else { format!("%{b:02X}") }).collect::<String>();
        let put = |p: &str, ch: &str, pg: &str, body: Vec<u8>| r.clone().oneshot(Request::builder().method("PUT").uri(format!("/capikoma/api/chapter/page?p={}&ch={}&pg={}", enc(p), enc(ch), enc(pg))).body(Body::from(body)).unwrap());
        let all_files = |root: &std::path::Path| {
            fn walk(d: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
                for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
                    if e.path().is_dir() { walk(&e.path(), out) } else { out.push(e.path()) }
                }
            }
            let mut out = vec![];
            walk(root, &mut out);
            out
        };
        let before = all_files(&dir).len();
        // ---- a work or a chapter that climbs out, or isn't one: refused, nothing written
        for (p, ch) in [("..", "c1"), ("w/..", "c1"), ("/etc", "c1"), ("w", ".."), ("w", "../../otra/raw/c1"), ("w", "/tmp"), ("w", ".capikoma"), ("w", "c1/../../x"), ("w/raw", "c1"), ("", "c1"), ("w", "")] {
            let res = put(p, ch, "p001", png.clone()).await.unwrap();
            assert!(res.status().is_client_error(), "p={p} ch={ch}: {}", res.status());
        }
        assert_eq!(all_files(&dir).len(), before, "nothing was written anywhere");
        // ---- a page's name is only a name: what climbs or hides in it is taken out, the file lands in the chapter
        let raw = dir.join("w/raw/c1");
        for pg in ["../../../evil", "..\\..\\evil", "/etc/passwd", ".oculta", "a/b/c", "con\u{0}nulo", "CON:", "  ", &"x".repeat(600)] {
            let res = put("w", "c1", pg, png.clone()).await.unwrap();
            assert_eq!(res.status(), StatusCode::OK, "{pg}");
            let v: Value = serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 4096).await.unwrap()).unwrap();
            let name = v["page"].as_str().unwrap().to_string();
            assert!(!name.contains(['/', '\\', '\0']) && !name.starts_with('.') && !name.is_empty() && name.len() <= 200, "{pg} became {name}");
            assert!(raw.join(format!("{name}.png")).is_file(), "{pg} became {name}, in its chapter");
        }
        let now = all_files(&dir);
        assert!(now.iter().all(|f| !f.starts_with(&raw) || f.parent() == Some(raw.as_path())), "no folder made inside the chapter");
        assert!(!dir.join("evil.png").exists() && !dir.join("w/evil.png").exists() && !dir.parent().unwrap().join("evil.png").exists());
        // ---- what isn't a picture, an empty file, and one past the limit: refused before anything is kept
        for (body, why) in [(vec![], "empty"), (b"hola, no soy una imagen".to_vec(), "text"), (b"%PDF-1.7 ...........".to_vec(), "a PDF"), (b"8BPS\0\x01\0\0\0\0\0\0".to_vec(), "a PSD")] {
            let res = put("w", "c1", "nueva", body).await.unwrap();
            assert_eq!(res.status(), StatusCode::BAD_REQUEST, "{why}");
            let v: Value = serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 4096).await.unwrap()).unwrap();
            assert_eq!(v["error"], "no es una imagen JPG, PNG o WebP", "{why}");
        }
        // ---- an image cut short: its first bytes say PNG, the rest isn't there
        let res = put("w", "c1", "cortada", png[..png.len() / 2].to_vec()).await.unwrap();
        assert_eq!(res.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let v: Value = serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 4096).await.unwrap()).unwrap();
        assert!(v["error"].as_str().unwrap().starts_with("La imagen está"), "{v}");
        assert!(!raw.join("cortada.png").exists());
        let mut big = png.clone();
        big.resize(KIT_MAX + 1, 0);
        let res = put("w", "c1", "enorme", big).await.unwrap();
        assert_eq!(res.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert!(!raw.join("nueva.png").exists() && !raw.join("enorme.png").exists());
        std::fs::remove_dir_all(dir).ok();
    }

    /// A test server's App on a fresh lib.
    fn landing_app(name: &str, manifest: &str) -> (Arc<App>, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("capikoma-{name}-{}", crate::accounts::random_token()));
        let cfg = Arc::new(crate::config::Config { root: dir.clone(), release_manifest: manifest.into(), ..Default::default() });
        std::fs::create_dir_all(cfg.state_dir()).unwrap();
        let (events, _) = tokio::sync::broadcast::channel(16);
        let queue = crate::jobs::Queue::new(cfg.clone(), events.clone());
        let warm = crate::warm::Warmer::new(cfg.clone(), queue.clone());
        let app = Arc::new(App {
            cfg: cfg.clone(), store: Arc::new(crate::store::Store::new(dir.clone())), queue, warm, fontfind: crate::fontfind::FontFind::new(cfg.clone()), events, token: String::new(),
            accounts: Arc::new(crate::accounts::Accounts::here()), credits: Arc::new(crate::credits::Credits::here()),
            gpu: Arc::new(crate::gpu::Gpu::new(&cfg.state_dir())), agent_tokens: Arc::new(crate::agentapi::Tokens::here(Default::default())),
            landing: Arc::new(crate::landing::Landing::new(&cfg.release_manifest)),
            telemetry: Arc::new(crate::telemetry::Telemetry::new(&cfg.state_dir())),
            capibara: Arc::new(crate::capibara::Capibara::new(&cfg.root, &cfg.state_dir(), crate::groups::Groups::here_only(), crate::capibara::Links::here_only())),
            bucket: None,
            publish: Default::default(),
        });
        (app, dir)
    }

    #[tokio::test]
    async fn the_landing_is_the_only_page() {
        use tower::ServiceExt;
        // the release manifest and its installer, served here (a manifest without the size: the installer's HEAD says it)
        let good = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}", listener.local_addr().unwrap());
        let (g, a) = (good.clone(), at.clone());
        // (the stub's routes through variables: every_route reads this file's `.route("…` and must not find them)
        let (manifest_at, exe_at) = ("/latest.json", "/Capikoma_9.8.7_x64-setup.exe");
        let stub = Router::new()
            .route(manifest_at, get(move || async move {
                if g.load(std::sync::atomic::Ordering::SeqCst) {
                    json!({"version": "9.8.7", "notes": "- Algo **nuevo**.", "pub_date": "2026-11-04T18:00:00Z",
                        "platforms": {"windows-x86_64": {"signature": "s", "url": format!("{a}/Capikoma_9.8.7_x64-setup.exe")}}}).to_string()
                } else {
                    "<html>502</html>".to_string()
                }
            }))
            .route(exe_at, get(|| async { vec![0u8; 2_500_000] }));
        tokio::spawn(async move { axum::serve(listener, stub).await.unwrap() });

        let (app, dir) = landing_app("landing", &format!("{at}/latest.json"));
        let r = router(app.clone());
        let get = |path: &str| r.clone().oneshot(Request::builder().uri(path).body(Body::empty()).unwrap());
        let text = |res: Response| async move { String::from_utf8(axum::body::to_bytes(res.into_body(), 1 << 22).await.unwrap().to_vec()).unwrap() };
        let to = |res: &Response| res.headers().get(header::LOCATION).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();

        let res = get("/capikoma/").await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let landing = text(res).await;
        assert!(landing.contains(&format!("href=\"{at}/Capikoma_9.8.7_x64-setup.exe\"")), "{landing}");
        assert!(landing.contains("Versión 9.8.7<i class=\"dv\"></i>2,5 MB<i class=\"dv\"></i>4 de noviembre de 2026"), "{landing}");
        assert!(landing.contains("Novedades de la versión 9.8.7") && landing.contains("<li>Algo nuevo</li>"));
        assert!(landing.contains("href=\"agent/v1/\""));
        assert!(!landing.contains("wl-form") && !landing.contains("invite") && !landing.contains("Lista de espera"), "only what it is and the download");
        assert_eq!(to(&get("/capikoma").await.unwrap()), "/capikoma/");
        // the web app is off: its page, its files and old deep links land here (keeping an invitation)
        for old in ["/capikoma/web/", "/capikoma/web", "/capikoma/x/y", "/capikoma/obra/c1"] {
            assert_eq!(to(&get(old).await.unwrap()), "/capikoma/", "{old}");
        }
        assert_eq!(to(&get("/capikoma/web/?invite=ab12").await.unwrap()), "/capikoma/?invite=ab12");
        for gone in ["/capikoma/app.js", "/capikoma/index.html", "/capikoma/styles.css", "/capikoma/web/app.js", "/capikoma/capishot/x/y.js"] {
            assert_eq!(get(gone).await.unwrap().status(), StatusCode::NOT_FOUND, "{gone}");
        }
        let icon = get("/capikoma/favicon.svg").await.unwrap();
        assert_eq!((icon.status(), icon.headers()[header::CONTENT_TYPE].to_str().unwrap()), (StatusCode::OK, "image/svg+xml"));
        assert_eq!(get("/capikoma/bricolage-grotesque.woff2").await.unwrap().status(), StatusCode::OK);
        let shot = get("/capikoma/editor.webp").await.unwrap();
        assert_eq!((shot.status(), shot.headers()[header::CONTENT_TYPE].to_str().unwrap()), (StatusCode::OK, "image/webp"));
        // what the native app and the agents use, where it was
        let me = get("/capikoma/api/auth/me").await.unwrap();
        assert_eq!(me.status(), StatusCode::OK);
        assert!(serde_json::from_str::<Value>(&text(me).await).unwrap().get("user").is_some());
        assert_eq!(get("/capikoma/api/projects").await.unwrap().status(), StatusCode::OK);
        let res = get("/capikoma/agent/v1/").await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert!(text(res).await.contains("/capikoma/agent/v1"));
        assert_eq!(get("/capikoma/agent/v1/skill.md").await.unwrap().status(), StatusCode::OK);
        assert_eq!(get("/capikoma/agent/v1/projects").await.unwrap().status(), StatusCode::UNAUTHORIZED);
        assert_eq!(get("/otra/").await.unwrap().status(), StatusCode::NOT_FOUND);

        // a manifest that breaks: the last good one stays
        good.store(false, std::sync::atomic::Ordering::SeqCst);
        app.landing.expire().await;
        assert!(text(get("/capikoma/").await.unwrap()).await.contains("Versión 9.8.7"));
        // never read: the page says so, no button to nowhere
        let none = crate::landing::Landing::new(&format!("{at}/latest.json"));
        assert_eq!(none.release().await, None);
        std::fs::remove_dir_all(dir).ok();
    }

    fn test_png(w: u32, h: u32) -> Vec<u8> {
        // (left half red, right half blue: where the crop fell can be read back)
        let img = image::RgbImage::from_fn(w, h, |x, _| if x < w / 2 { image::Rgb([200, 0, 0]) } else { image::Rgb([0, 0, 200]) });
        let mut out = std::io::Cursor::new(vec![]);
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    #[test]
    fn a_photo_is_its_centre_square_at_256() {
        let png = photo_png(&test_png(800, 200)).unwrap();
        let img = image::load_from_memory(&png).unwrap().to_rgb8();
        assert_eq!(img.dimensions(), (PHOTO_SIDE, PHOTO_SIDE));
        // (the middle of a wide picture: both halves in it, the seam in the middle)
        assert!(img.get_pixel(5, 128)[0] > 150 && img.get_pixel(250, 128)[2] > 150, "centred");
        // JPEG and WebP go too
        for f in [image::ImageFormat::Jpeg, image::ImageFormat::WebP] {
            let mut b = std::io::Cursor::new(vec![]);
            image::RgbImage::new(64, 90).write_to(&mut b, f).unwrap();
            assert!(photo_png(&b.into_inner()).is_ok(), "{f:?}");
        }
    }

    #[test]
    fn what_isnt_a_photo_is_said_plainly() {
        assert_eq!(photo_png(b"hola"), Err("la foto debe ser PNG, JPEG o WebP"));
        assert_eq!(photo_png(b"GIF89a\x01\x00\x01\x00"), Err("la foto debe ser PNG, JPEG o WebP"));
        // (a PNG's start and nothing after)
        assert_eq!(photo_png(&test_png(40, 40)[..30]), Err("esa imagen no se puede leer"));
        assert_eq!(photo_png(&vec![0u8; PHOTO_MAX + 1]), Err("la foto pesa más de 8 MB"));
    }

    #[tokio::test]
    async fn the_account_changes_its_photo() {
        use tower::ServiceExt;
        let (app, dir) = landing_app("photo", "http://127.0.0.1:9/latest.json");
        crate::capibara::testing::close_server(&dir);
        let signed = crate::capibara::testing::person(&app, 1, "ana", vec![crate::capibara::testing::scan(12)]);
        let session = signed.session.clone();
        let r = router(app.clone());
        let ask = |method: &str, path: &str, body: Vec<u8>, session: &str| {
            let b = Request::builder().method(method).uri(format!("/capikoma/{path}")).header(header::COOKIE, format!("vs_session={session}"));
            r.clone().oneshot(b.body(Body::from(body)).unwrap())
        };
        let json_of = |res: Response| async move { serde_json::from_slice::<Value>(&axum::body::to_bytes(res.into_body(), 1 << 20).await.unwrap()).unwrap() };
        assert_eq!(json_of(ask("GET", "api/me/photo", vec![], &session).await.unwrap()).await, json!({"photo": false}));
        // nobody signed in: nothing
        assert_eq!(ask("POST", "api/me/photo", test_png(10, 10), "nadie").await.unwrap().status(), StatusCode::UNAUTHORIZED);
        // not an image: said plainly, nothing kept
        let res = ask("POST", "api/me/photo", b"hola".to_vec(), &session).await.unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
        assert_eq!(json_of(res).await["error"], "la foto debe ser PNG, JPEG o WebP");
        // too heavy, at the door or just over the mark
        let res = ask("POST", "api/me/photo", vec![0u8; PHOTO_MAX + 1], &session).await.unwrap();
        assert_eq!(res.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(ask("POST", "api/me/photo", vec![0u8; PHOTO_MAX + 4096], &session).await.unwrap().status(), StatusCode::PAYLOAD_TOO_LARGE);
        // a photo: its URL with its version, served first, as a 256 PNG
        let res = ask("POST", "api/me/photo", test_png(300, 500), &session).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let me = json_of(res).await;
        let url = me["imageUrl"].as_str().unwrap().to_string();
        let id = me["id"].as_u64().unwrap();
        assert!(url.starts_with(&format!("api/avatar/{id}?v=")), "{url}");
        let got = ask("GET", &url, vec![], &session).await.unwrap();
        assert_eq!(got.headers()[header::CONTENT_TYPE], "image/png");
        let png = axum::body::to_bytes(got.into_body(), 1 << 22).await.unwrap();
        assert_eq!(image::load_from_memory(&png).unwrap().width(), PHOTO_SIDE);
        assert_eq!(json_of(ask("GET", "api/me/photo", vec![], &session).await.unwrap()).await, json!({"photo": true}));
        // a second one replaces it: one file, a new version
        std::thread::sleep(std::time::Duration::from_millis(3));
        let again = json_of(ask("POST", "api/me/photo", test_png(64, 64), &session).await.unwrap()).await;
        assert_ne!(again["imageUrl"].as_str().unwrap(), url);
        assert_eq!(std::fs::read_dir(app.cfg.state_dir().join("avatars")).unwrap().count(), 1);
        // Quitar: back to the initials, the file gone
        let gone = json_of(ask("DELETE", "api/me/photo", vec![], &session).await.unwrap()).await;
        assert!(gone["imageUrl"].is_null());
        assert_eq!(std::fs::read_dir(app.cfg.state_dir().join("avatars")).unwrap().count(), 0);
        assert_eq!(ask("GET", &format!("api/avatar/{id}"), vec![], &session).await.unwrap().status(), StatusCode::NOT_FOUND);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_upscale_result_comes_together_from_its_parts() {
        let dir = std::env::temp_dir().join(format!("capikoma-parts-{}", std::process::id()));
        assert!(upload_part(&dir, 7, 0, 3, b"ab").ok().unwrap().is_none());
        assert!(upload_part(&dir, 7, 1, 3, b"XX").ok().unwrap().is_none());
        // (a part sent again replaces itself)
        assert!(upload_part(&dir, 7, 1, 3, b"cd").ok().unwrap().is_none());
        assert_eq!(upload_part(&dir, 7, 2, 3, b"e").ok().unwrap().unwrap(), b"abcde");
        assert!(!dir.join("gpu-parts/u7").exists(), "the parts go once joined");
        // the last one with one missing: said, nothing joined
        assert!(upload_part(&dir, 8, 0, 3, b"a").ok().unwrap().is_none());
        assert_eq!(upload_part(&dir, 8, 2, 3, b"c").err().unwrap().0, StatusCode::CONFLICT);
        assert_eq!(upload_part(&dir, 9, 3, 3, b"c").err().unwrap().0, StatusCode::BAD_REQUEST);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_gpu_token_reaches_only_its_work() {
        for ok in ["/api/gpu/next", "/api/gpu/release", "/api/gpu/beat", "/api/gpu/crop", "/api/gpu/upscale/7", "/api/page/raw", "/api/page/redrawn", "/img"] {
            assert!(worker_path(ok), "{ok}");
        }
        for no in ["/api/edit", "/api/credits", "/api/gpu/tokens", "/api/project/rules", "/api/gpu/status", "/api/notes"] {
            assert!(!worker_path(no), "{no}");
        }
        assert_eq!(enc("vol1/c004 á"), "vol1%2Fc004%20%C3%A1");
    }

    #[test]
    fn the_gpu_worker_hears_the_native_release() {
        assert!(worker_latest_headers(None).is_empty());
        let url = "https://r2.example/capikoma/native/3.13.0/Capikoma_3.13.0_x64-setup.exe";
        let r = crate::landing::Release { version: "3.13.0".into(), url: url.into(), size: None, date: None, notes: String::new() };
        let h = worker_latest_headers(Some(&r));
        assert_eq!(h["x-capikoma-gpu-latest"], "3.13.0");
        assert_eq!(h["x-capikoma-gpu-download"], url);
    }

    #[test]
    fn a_version_says_who_by_name() {
        let ana = crate::accounts::User { id: 3, capibara_id: 9, username: "Ana Pérez".into(), slug: Some("ana-perez".into()), image_url: None, photo: None, email: None, created: 1, last_seen: 1 };
        let users = [ana];
        assert_eq!(version_name("ana-perez", &users), "Ana Pérez");
        assert_eq!(version_name("agente:Claude", &users), "Claude");
        assert_eq!(version_name("luis", &users), "luis");
        assert_eq!(version_name("agentebench", &users), "bench", "an agent's version from before");
        for machine in ["human", "ai", "restore", ""] {
            assert_eq!(version_name(machine, &users), "");
        }
    }

    #[test]
    fn a_works_fonts_come_from_its_pages_layers_and_its_rules() {
        let dir = std::env::temp_dir().join(format!("capikoma-work-fonts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let layers = dir.join(".capikoma").join("cache").join("layers");
        let page = |ch: &str, pg: &str, v: Value| {
            std::fs::create_dir_all(layers.join(ch)).unwrap();
            std::fs::write(layers.join(ch).join(format!("{pg}.json")), v.to_string()).unwrap();
        };
        let t = |f: &str| json!({"style": {"font": f}});
        page("c1", "p1", json!({"groups": {"lang_es": {"children": [t("Wild"), t("Wild"), t("Sean")]}, "clean": {"children": [t("NotText")]}}}));
        page("c1", "p2", json!({"groups": {"lang_en": {"children": [t("Wild"), {"style": {}}, t(" ")]}}}));
        page("vol1/c2", "p1", json!({"groups": {"lang_es": {"children": [t("Komika")]}}}));
        std::fs::write(layers.join("c1").join("broken.json"), "{").unwrap();
        page("c9", "p1", json!({"groups": {"lang_es": {"children": [t("Gone")]}}}));
        let chapters = ["c1".to_string(), "vol1/c2".to_string(), "c3".to_string()];
        assert_eq!(
            work_families(&dir, &chapters),
            vec![("Wild".to_string(), 2), ("Komika".to_string(), 1), ("Sean".to_string(), 1)],
            "most used first, a page counted once, only translated texts, a chapter no longer in the work left out"
        );
        // a page saved again is read again (its cache file changed), the others come from memory
        page("c1", "p2", json!({"groups": {"lang_en": {"children": [t("Sean"), t("Other")]}}}));
        assert_eq!(work_families(&dir, &chapters)[0], ("Sean".to_string(), 2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rules_that_are_not_rules_are_refused() {
        assert!(rules_text("{\"rules\": 3}").is_err(), "a wrapper without text");
        assert!(rules_text("- a\n- b\n").is_err(), "not a mapping");
        assert!(rules_text("traduccion: []\n").is_err(), "no obra");
        assert!(rules_text("obra: {titulo: X}\nglossary: []\n").unwrap_err().contains("glossary"), "a typo in a section");
        assert!(rules_text("obra: {titulo: X}\nglosario:\n  - {original: a}\n").is_err());
        assert!(rules_text("obra: {titulo: X}\nglosario:\n").is_ok(), "an empty glossary");
    }
}


// ---- .koma: a work, a chapter or pages in one file (koma.rs)

#[derive(Deserialize)]
struct KomaQ {
    p: String,
    #[serde(default)]
    ch: String,
    /// Some pages of `ch`, comma-separated.
    #[serde(default)]
    pages: String,
}

async fn koma_export(State(app): S, who: Who, Query(q): Query<KomaQ>) -> R<Response> {
    let p = library::project(&app.cfg, &q.p)?;
    let scope = if q.ch.is_empty() {
        crate::koma::Scope::Work
    } else {
        chapter_name_ok(&q.ch)?;
        if !p.chapters.contains(&q.ch) {
            return Err(err(StatusCode::NOT_FOUND, "ese capítulo no está en la obra"));
        }
        let pages: Vec<String> = q.pages.split(',').map(str::trim).filter(|x| !x.is_empty()).map(String::from).collect();
        if pages.is_empty() { crate::koma::Scope::Chapter(q.ch.clone()) } else { crate::koma::Scope::Pages(q.ch.clone(), pages) }
    };
    let dir = app.cfg.root.join(&p.id);
    let title = library::rules_obra(&dir).get("titulo").and_then(|v| v.as_str()).unwrap_or(&p.id).to_string();
    let file = format!("{}{}.koma", p.id, if q.ch.is_empty() { String::new() } else { format!("-{}", q.ch.replace('/', "-")) });
    let (tx, rx) = tokio::sync::mpsc::channel::<std::io::Result<axum::body::Bytes>>(8);
    struct Chan(tokio::sync::mpsc::Sender<std::io::Result<axum::body::Bytes>>);
    impl std::io::Write for Chan {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.blocking_send(Ok(b.to_vec().into())).map_err(|_| std::io::Error::new(std::io::ErrorKind::BrokenPipe, "closed"))?;
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let (slug, by) = (p.id.clone(), who.0.clone());
    tokio::task::spawn_blocking(move || {
        let w = std::io::BufWriter::with_capacity(512 * 1024, Chan(tx.clone()));
        if let Err(e) = crate::koma::export(&dir, &slug, &title, &scope, &by, env!("CARGO_PKG_VERSION"), w) {
            let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
        }
    });
    let body = axum::body::Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
    Ok((
        [
            (header::CONTENT_TYPE, "application/x-capikoma-koma".to_string()),
            (header::CONTENT_DISPOSITION, format!("attachment; filename=\"{file}\"")),
            (header::CACHE_CONTROL, "no-store".to_string()),
        ],
        body,
    )
        .into_response())
}

#[derive(Deserialize)]
struct KomaStampQ {
    p: String,
    #[serde(default)]
    stamp: u64,
}

/// `GET /api/koma/stamp?p=`: the newest change of the work's own files (ms), what a copy on a PC compares with.
async fn koma_stamp(State(app): S, Query(q): Query<KomaStampQ>) -> R {
    library::project(&app.cfg, &q.p)?;
    let dir = app.cfg.root.join(&q.p);
    let st = tokio::task::spawn_blocking(move || crate::koma::stamp(&dir)).await.map_err(|e| anyhow::anyhow!(e))?;
    Ok(Json(json!({"stamp": st})))
}

/// `POST /api/koma/moved?p=&stamp=`: a PC has the work whole (its copy at `stamp`): it stays here MOVED_KEEP_MS more, then
/// goes unless it changed here meanwhile (koma.rs may_go, the daily sweep in lib.rs).
async fn koma_moved(State(app): S, who: Who, Query(q): Query<KomaStampQ>) -> R {
    library::project(&app.cfg, &q.p)?;
    crate::koma::mark_moved(&app.cfg.root.join(&q.p), &who.0, q.stamp)?;
    Ok(Json(json!({"ok": true})))
}

#[derive(Deserialize, Default)]
struct KomaIn {
    /// The work to merge into; empty: the same work by its koma id among this person's, else a new one.
    #[serde(default)]
    p: String,
    /// On a PC: the scan the work is of on the official server (its move to the PC says it).
    #[serde(default)]
    scan: Option<i64>,
}

#[derive(Deserialize)]
struct KomaScanQ {
    p: String,
    scan: i64,
}

/// On a PC: a work moved before it knew its scan is told it (migrate.rs, for those of 3.77 and 3.78.0).
async fn koma_scan(State(app): S, Query(q): Query<KomaScanQ>) -> R {
    if !on_pc() {
        return Err(err(StatusCode::NOT_FOUND, "solo en Capikoma en tu PC"));
    }
    library::project(&app.cfg, &q.p)?;
    app.capibara.set_work_scan(&app.cfg.root, &q.p, q.scan)?;
    Ok(Json(json!({"ok": true})))
}

async fn koma_import(State(app): S, who: Who, access: Access, Query(q): Query<KomaIn>, body: axum::body::Body) -> R {
    use futures_util::StreamExt;
    use tokio::io::AsyncWriteExt;
    crate::health::room(&app)?;
    let tmp = crate::koma::incoming(&app.cfg.root);
    tokio::fs::create_dir_all(tmp.parent().unwrap()).await.map_err(anyhow::Error::from)?;
    {
        let mut out = tokio::fs::File::create(&tmp).await.map_err(anyhow::Error::from)?;
        let mut s = body.into_data_stream();
        while let Some(c) = s.next().await {
            let c = c.map_err(|e| err(StatusCode::BAD_REQUEST, format!("no llegó entero: {e}")))?;
            out.write_all(&c).await.map_err(anyhow::Error::from)?;
        }
        out.flush().await.map_err(anyhow::Error::from)?;
    }
    let pc_scan = if on_pc() { match q.scan { Some(s) => Some(s), None => pc_scan().await } } else { None };
    let done = koma_into(&app, &who, &access, &q.p, &tmp, pc_scan);
    let _ = std::fs::remove_file(&tmp);
    done
}

fn koma_into(app: &App, who: &Who, access: &Access, target: &str, file: &std::path::Path, pc_scan: Option<i64>) -> R {
    let (slug, name, id) = crate::koma::work_of(file).map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    let into = if !target.is_empty() {
        access.check(target)?;
        library::project(&app.cfg, target)?;
        Some(target.to_string())
    } else {
        library::list_projects(&app.cfg)
            .into_iter()
            .filter(|w| access.ok(w))
            .find(|w| !id.is_empty() && crate::koma::id_of(&app.cfg.root.join(w)).as_deref() == Some(id.as_str()))
    };
    let (work, new) = match into {
        Some(w) => (w, false),
        None => {
            if access.user.is_some() && access.scan.is_none() {
                return Err(err(StatusCode::FORBIDDEN, "No tienes un scan donde crear obras."));
            }
            let base: String = slug.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c.to_ascii_lowercase() } else { '-' }).collect();
            let base = if base.trim_matches('-').is_empty() { "obra".to_string() } else { base.trim_matches('-').to_string() };
            let mut w = base.clone();
            let mut k = 2;
            while app.cfg.root.join(&w).exists() {
                w = format!("{base}-{k}");
                k += 1;
            }
            (w, true)
        }
    };
    let dir = app.cfg.root.join(&work);
    let got = crate::koma::import(file, &dir).map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    std::fs::create_dir_all(dir.join("raw")).map_err(anyhow::Error::from)?;
    if let Some(scan) = pc_scan {
        app.capibara.set_work_scan(&app.cfg.root, &work, scan)?;
    }
    if new {
        if let Some(scan) = access.scan {
            app.capibara.set_work_scan(&app.cfg.root, &work, scan)?;
        }
        crate::agentapi::note_creator(app, &work, crate::agentapi::Maker { name: &who.0, user: access.user });
        crate::organize::announce(app, &work, json!({"kind": "new_work"}));
    } else {
        crate::organize::announce(app, &work, json!({"kind": "work_changed"}));
    }
    Ok(Json(json!({
        "ok": true, "id": work, "new": new, "name": name,
        "added": got.added, "replaced": got.replaced, "same": got.same, "kept_here": got.kept_here, "conflicts": got.conflicts,
    })))
}
