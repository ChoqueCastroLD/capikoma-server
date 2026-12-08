//! «Subir a Capibara»: a finished chapter goes up to Capibara Traductor from Capikoma, for every scan (once a manual
//! runbook for one, docs/runbooks/publicar-capitulo.md, whose `ficha.json` this keeps: the chapter's row reads it).
//!
//! It goes through Capibara's public API v1 on the person's behalf (Capibara's docs/capikoma-api.md, section 6): every
//! call carries the service token, the person's Capibara session and the scan, and Capibara checks each time that the
//! person may upload chapters there (`puedePublicar`, its own «subir capítulos» in the scan's panel). No keys here.
//!
//! The plan of a chapter in a language is its `ficha.json` (`.capikoma/publish/<lang>/<chapter>/`): the work there, the
//! number, volume and title, the pages in reading order with those left out and why, and the person's reviewed tick.
//! The upload signs, PUTs and records each page's key and sha256 in the ficha as it goes, so a cut upload goes on from
//! where it stopped; then it makes the chapter as a draft (`externalRef` capikoma:…, nobody sees it), and «Publicar»
//! publishes it when the person says so. Writes carry an `Idempotency-Key`: a retry never makes two. Never two uploads
//! of one chapter at once, never without the tick.
//!
//! Capibara's API is behind `Capi`, with `tests::Double` answering as the documented API does. Nothing in the tests
//! calls capibaratraductor.com.

use crate::api::{err, Access, ApiError};
use crate::library;
use crate::App;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::future::BoxFuture;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

type S = State<Arc<App>>;
type R = Result<Json<Value>, ApiError>;

const NO_PERMISSION: &str = "No puedes subir capítulos de este scan en Capibara Traductor: el dueño del scan te da ese permiso en su panel (Usuarios, permisos de capítulos).";
const NO_SESSION: &str = "Tu sesión de Capibara Traductor venció. Vuelve a entrar.";
const NO_SCAN: &str = "Esta obra no es de un scan de Capibara Traductor.";
/// Pages optimized at once, then signed and put: the count moves every few pages (optimized all first, 37 pages
/// showed «0 de 37» for minutes, the owner thought it hung).
const SIGN_AT_ONCE: usize = 4;

/// Who calls, on whose behalf, for which scan (never in an answer, a log line or an error).
#[derive(Clone)]
pub(crate) struct Auth {
    pub url: String,
    pub token: String,
    pub sesion: String,
    pub scan: i64,
}

/// Capibara's API v1: a JSON call on a person's behalf (with an `Idempotency-Key` on a write that has one), and a PUT of
/// a page to its signed URL.
pub trait Capi: Send + Sync {
    /// `(status, body)`; an error only when Capibara can't be reached.
    fn call<'a>(&'a self, auth: &'a Auth, method: &'a str, path: &'a str, body: Option<Value>, idem: Option<String>) -> BoxFuture<'a, anyhow::Result<(u16, Value)>>;
    /// The page's bytes to a signed upload URL (no key): its status.
    fn put<'a>(&'a self, url: &'a str, content_type: &'a str, data: Vec<u8>) -> BoxFuture<'a, anyhow::Result<u16>>;
}

/// The real API.
struct Http(reqwest::Client);

impl Capi for Http {
    fn call<'a>(&'a self, auth: &'a Auth, method: &'a str, path: &'a str, body: Option<Value>, idem: Option<String>) -> BoxFuture<'a, anyhow::Result<(u16, Value)>> {
        Box::pin(async move {
            let m = reqwest::Method::from_bytes(method.as_bytes())?;
            let mut req = self
                .0
                .request(m, format!("{}{path}", auth.url))
                .bearer_auth(&auth.token)
                .header("X-Capikoma-Sesion", &auth.sesion)
                .header("X-Capikoma-Scan", auth.scan.to_string())
                .header("Accept-Language", "es")
                .header("User-Agent", "capikoma-uploader");
            if let Some(k) = idem {
                req = req.header("Idempotency-Key", k);
            }
            if let Some(b) = body {
                req = req.json(&b);
            }
            let r = req.send().await?;
            let st = r.status().as_u16();
            Ok((st, r.json::<Value>().await.unwrap_or(Value::Null)))
        })
    }
    fn put<'a>(&'a self, url: &'a str, content_type: &'a str, data: Vec<u8>) -> BoxFuture<'a, anyhow::Result<u16>> {
        Box::pin(async move { Ok(self.0.put(url).header("Content-Type", content_type).body(data).send().await?.status().as_u16()) })
    }
}

/// The client, and the chapters uploading now.
pub struct Publish {
    client: RwLock<Arc<dyn Capi>>,
    running: Mutex<HashSet<String>>,
    /// Uploads asked to stop (Detener): they stop before their next pages.
    stop: Mutex<HashSet<String>>,
}

impl Default for Publish {
    fn default() -> Self {
        let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(300)).build().unwrap_or_default();
        Publish { client: RwLock::new(Arc::new(Http(http))), running: Mutex::default(), stop: Mutex::default() }
    }
}

impl Publish {
    fn client(&self) -> Arc<dyn Capi> {
        self.client.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
    #[cfg(test)]
    pub(crate) fn set_client(&self, c: Arc<dyn Capi>) {
        *self.client.write().unwrap_or_else(|e| e.into_inner()) = c;
    }
}

pub fn router() -> Router<Arc<App>> {
    Router::new()
        .route("/api/publish/works", get(works))
        .route("/api/publish/plan", get(plan_get).put(plan_put))
        .route("/api/publish/upload", post(upload))
        .route("/api/publish/status", get(status))
        .route("/api/publish/replace", post(replace))
        .route("/api/publish/publish", post(publish_now))
        .route("/api/publish/stop", post(stop))
        .route("/api/publish/queue", get(queue_get).post(queue_post))
}

// ---- who may publish

/// «Subir a Capibara»: Capibara's own `puedePublicar` on the scan (its owner, or whom the panel lets upload chapters).
pub(crate) fn may_publish(app: &App, access: &Access, scan: i64) -> bool {
    let Some(user) = access.user else { return false };
    match app.capibara.access_standing(user) {
        crate::capibara::Standing::Known(k) => k.scans.iter().any(|s| s.id == scan && s.puede_publicar),
        _ => false,
    }
}

fn unreachable() -> ApiError {
    err(StatusCode::SERVICE_UNAVAILABLE, "No se pudo hablar con Capibara Traductor. Intenta de nuevo en unos minutos.")
}

/// Capibara's own message on a refusal (`{"status":false,"errorCode","message"}`), else its status; the session and the
/// permission said in Capikoma's words.
fn refused(st: u16, v: &Value) -> ApiError {
    match v["errorCode"].as_str().unwrap_or("") {
        "api.capikoma_session" => return err(StatusCode::UNAUTHORIZED, NO_SESSION),
        "api.capikoma_scan" | "api.capikoma_no_permission" => return err(StatusCode::FORBIDDEN, NO_PERMISSION),
        _ => {}
    }
    let msg = v["message"].as_str().map(str::to_string).unwrap_or_else(|| format!("Capibara Traductor respondió {st}"));
    let code = match st {
        401 | 403 => StatusCode::FORBIDDEN,
        404 => StatusCode::NOT_FOUND,
        409 => StatusCode::CONFLICT,
        429 => StatusCode::TOO_MANY_REQUESTS,
        _ => StatusCode::BAD_GATEWAY,
    };
    err(code, format!("Capibara Traductor: {msg}"))
}

fn ok_of(r: (u16, Value)) -> Result<Value, ApiError> {
    let (st, v) = r;
    if (200..300).contains(&st) && v["status"] != json!(false) {
        Ok(v["data"].clone())
    } else {
        Err(refused(st, &v))
    }
}

// ---- a work's chapter, its plan

#[derive(Deserialize)]
struct ChQ {
    p: String,
    #[serde(default)]
    ch: String,
    #[serde(default)]
    lang: String,
    #[serde(default)]
    q: String,
    #[serde(default)]
    pg: String,
}

/// The work's scan and how to call Capibara for it, for someone who may publish there.
fn gate(app: &App, access: &Access, p: &str) -> Result<(i64, Auth), ApiError> {
    access.check(p)?;
    library::project(&app.cfg, p)?;
    let scan = app.capibara.scan_of(p).filter(|s| *s > 0).ok_or_else(|| err(StatusCode::BAD_REQUEST, NO_SCAN))?;
    if !may_publish(app, access, scan) {
        return Err(err(StatusCode::FORBIDDEN, NO_PERMISSION));
    }
    let (url, token, sesion) = access.user.and_then(|u| app.capibara.v1_auth(u)).ok_or_else(|| err(StatusCode::UNAUTHORIZED, NO_SESSION))?;
    Ok((scan, Auth { url, token, sesion, scan }))
}

fn ficha_path(app: &App, p: &str, lang: &str, ch: &str) -> PathBuf {
    app.cfg.root.join(p).join(".capikoma").join("publish").join(lang).join(ch).join("ficha.json")
}

fn read_ficha(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

fn write_ficha(path: &Path, v: &Value) -> anyhow::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(v)?)?;
    std::fs::rename(tmp, path)?;
    Ok(())
}

/// The Capibara work remembered per Capikoma work and language (`.capikoma/publish/works.json`).
fn remembered(app: &App, p: &str) -> Value {
    read_ficha(&app.cfg.root.join(p).join(".capikoma").join("publish").join("works.json")).unwrap_or_else(|| json!({}))
}

fn lang_ok(lang: &str) -> Result<(), ApiError> {
    library::safe_lang(lang).map_err(|_| err(StatusCode::BAD_REQUEST, "Ese idioma no es válido."))
}

fn chapter_ok(app: &App, p: &str, ch: &str) -> Result<(), ApiError> {
    library::safe_rel(ch).map_err(|_| err(StatusCode::BAD_REQUEST, "Ese capítulo no es válido."))?;
    if !library::project(&app.cfg, p)?.chapters.iter().any(|c| c == ch) {
        return Err(err(StatusCode::NOT_FOUND, format!("No existe el capítulo {ch}.")));
    }
    Ok(())
}

/// One work there as the window shows it.
fn work_row(w: &Value) -> Value {
    json!({"id": w["id"], "title": w["title"].as_str().or(w["titulo"].as_str()).unwrap_or(""), "language": w["language"].as_str().or(w["idioma"].as_str()).unwrap_or("")})
}

fn list_of(data: &Value) -> Vec<Value> {
    data.as_array().or_else(|| data["works"].as_array()).or_else(|| data["items"].as_array()).or_else(|| data["chapters"].as_array()).cloned().unwrap_or_default()
}

/// `GET /api/publish/works?p=&lang=&q=`: the scan's works on Capibara (a search, by language), and the one remembered.
async fn works(State(app): S, access: Access, Query(q): Query<ChQ>) -> R {
    let (_, auth) = gate(&app, &access, &q.p)?;
    let mut path = "/works?limit=50".to_string();
    if !q.lang.is_empty() {
        lang_ok(&q.lang)?;
        path += &format!("&language={}", q.lang);
    }
    if !q.q.trim().is_empty() {
        path += &format!("&q={}", urlencode(q.q.trim()));
    }
    let data = ok_of(app.publish.client().call(&auth, "GET", &path, None, None).await.map_err(|_| unreachable())?)?;
    let rows: Vec<Value> = list_of(&data).iter().map(work_row).collect();
    Ok(Json(json!({"works": rows, "remembered": remembered(&app, &q.p)})))
}

fn urlencode(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// The chapter's pages as the plan lists them: each with its render of `lang`, whether it's approved there, stale or
/// missing, and whether it's left out (and why).
fn pages_of(app: &App, p: &str, ch: &str, lang: &str, ficha: Option<&Value>) -> Vec<Value> {
    let dir = app.cfg.root.join(p);
    let reviews = app.store.reviews(p, ch);
    let excluded: Vec<(String, String)> = ficha
        .and_then(|f| f["excluded"].as_array())
        .map(|a| a.iter().map(|e| (e["page"].as_str().unwrap_or("").to_string(), e["reason"].as_str().unwrap_or("").to_string())).collect())
        .unwrap_or_default();
    library::list_pages(&dir, ch)
        .into_iter()
        .map(|pg| {
            let page = library::Page { project: p.to_string(), chapter: ch.to_string(), page: pg.clone(), dir: dir.clone() };
            let st = page.status(&[lang.to_string()]);
            let render = st.langs.first().map(|l| l.render).unwrap_or(library::Stage::Missing);
            let approved = reviews.get(&pg).and_then(|r| r.get(lang)).is_some_and(|r| matches!(r, crate::store::Review::Approved));
            let out = excluded.iter().find(|(e, _)| e == &pg);
            json!({"page": pg, "render": render, "approved": approved, "excluded": out.is_some(), "reason": out.map(|o| o.1.clone()).unwrap_or_default()})
        })
        .collect()
}

/// The last chapter's number there, plus one.
async fn next_number(app: &App, auth: &Auth, work: i64) -> Option<f64> {
    let data = ok_of(app.publish.client().call(auth, "GET", &format!("/works/{work}/chapters?order=desc&limit=1"), None, None).await.ok()?).ok()?;
    let last = list_of(&data).first().and_then(|c| c["number"].as_f64()).unwrap_or(0.0);
    Some(last.floor() + 1.0)
}

/// `GET /api/publish/plan?p=&ch=&lang=`: the plan as kept (or a new one: the remembered work, the next number), the
/// pages, and how the upload goes.
async fn plan_get(State(app): S, access: Access, Query(q): Query<ChQ>) -> R {
    let (_, auth) = gate(&app, &access, &q.p)?;
    lang_ok(&q.lang)?;
    chapter_ok(&app, &q.p, &q.ch)?;
    let ficha = read_ficha(&ficha_path(&app, &q.p, &q.lang, &q.ch));
    let work = ficha.as_ref().and_then(|f| f["workId"].as_i64()).or_else(|| remembered(&app, &q.p)[&q.lang]["id"].as_i64());
    let suggested = match work {
        Some(w) if ficha.as_ref().is_none_or(|f| f["chapter"].is_null()) => next_number(&app, &auth, w).await,
        _ => None,
    };
    let pages = pages_of(&app, &q.p, &q.ch, &q.lang, ficha.as_ref());
    Ok(Json(json!({"ficha": ficha, "work": work, "workTitle": remembered(&app, &q.p)[&q.lang]["title"], "suggested": suggested,
        "title": suggest_title(&app, &q.p, &q.ch, &q.lang), "pages": pages, "running": running(&app, &q.p, &q.ch, &q.lang)})))
}

/// A title from the chapter's first page: its text tagged as a title in the guion of `lang`, if any.
fn suggest_title(app: &App, p: &str, ch: &str, lang: &str) -> Option<String> {
    let dir = app.cfg.root.join(p);
    let first = library::list_pages(&dir, ch).into_iter().next()?;
    let page = library::Page { project: p.to_string(), chapter: ch.to_string(), page: first, dir };
    let tree: Value = serde_json::from_str(&std::fs::read_to_string(page.layers_cache()).ok()?).ok()?;
    let mut found = None;
    walk(&tree, &mut |n| {
        if found.is_none() && n["lang"].as_str().is_none_or(|l| l == lang) && n["tag"].as_str().is_some_and(|t| t.to_lowercase().starts_with("t\u{ed}tulo") || t.eq_ignore_ascii_case("titulo")) {
            found = n["text"].as_str().map(|s| s.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|s| !s.is_empty());
        }
    });
    found
}

fn walk(v: &Value, f: &mut dyn FnMut(&Value)) {
    match v {
        Value::Object(m) => {
            f(v);
            m.values().for_each(|c| walk(c, f));
        }
        Value::Array(a) => a.iter().for_each(|c| walk(c, f)),
        _ => {}
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PlanBody {
    work_id: i64,
    #[serde(default)]
    work_title: String,
    number: f64,
    #[serde(default)]
    volume_number: Option<f64>,
    #[serde(default)]
    title: String,
    /// `[{page, reason}]`
    #[serde(default)]
    excluded: Vec<Value>,
    #[serde(default)]
    reviewed: bool,
}

/// `PUT /api/publish/plan?p=&ch=&lang=`: the plan kept as the chapter's ficha (the work remembered for the language).
/// A chapter already up keeps its pages and keys.
async fn plan_put(State(app): S, access: Access, Query(q): Query<ChQ>, Json(b): Json<PlanBody>) -> R {
    gate(&app, &access, &q.p)?;
    lang_ok(&q.lang)?;
    chapter_ok(&app, &q.p, &q.ch)?;
    if running(&app, &q.p, &q.ch, &q.lang) {
        return Err(err(StatusCode::CONFLICT, "El capítulo se está subiendo: espera a que termine."));
    }
    if !(b.number.is_finite() && b.number >= 0.0) {
        return Err(err(StatusCode::BAD_REQUEST, "Ese número de capítulo no es válido."));
    }
    let path = ficha_path(&app, &q.p, &q.lang, &q.ch);
    let old = read_ficha(&path);
    if old.as_ref().is_some_and(|f| !f["chapter"].is_null()) {
        return Err(err(StatusCode::CONFLICT, "Este capítulo ya está en Capibara Traductor: corrige una página con «Reemplazar en Capibara»."));
    }
    let f = plan_of(&app, &q, &b, old.as_ref(), &access);
    write_ficha(&path, &f)?;
    let rp = app.cfg.root.join(&q.p).join(".capikoma").join("publish").join("works.json");
    let mut rem = remembered(&app, &q.p);
    rem[&q.lang] = json!({"id": b.work_id, "title": b.work_title});
    write_ficha(&rp, &rem)?;
    Ok(Json(json!({"ficha": f, "pages": pages_of(&app, &q.p, &q.ch, &q.lang, Some(&f))})))
}

/// The ficha of a plan: the pages kept in reading order (`n` from 1), their keys kept from an earlier cut upload of the
/// same pages to the same work.
fn plan_of(app: &App, q: &ChQ, b: &PlanBody, old: Option<&Value>, access: &Access) -> Value {
    let out: HashSet<String> = b.excluded.iter().filter_map(|e| e["page"].as_str().map(str::to_string)).collect();
    let same_work = old.is_some_and(|o| o["workId"].as_i64() == Some(b.work_id));
    let old_key = |src: &str| -> Option<Value> {
        let o = old.filter(|_| same_work)?;
        o["pages"].as_array()?.iter().find(|p| p["src"] == src && p["key"].is_string()).map(|p| p["key"].clone())
    };
    let pages: Vec<Value> = library::list_pages(&app.cfg.root.join(&q.p), &q.ch)
        .into_iter()
        .filter(|pg| !out.contains(pg))
        .enumerate()
        .map(|(i, pg)| {
            let src = format!(".capikoma/render/{}/{}/{pg}.png", q.lang, q.ch);
            let mut p = json!({"n": i + 1, "page": pg, "src": src});
            if let Some(k) = old_key(&src) {
                p["key"] = k;
            }
            p
        })
        .collect();
    let excluded: Vec<Value> = b.excluded.iter().map(|e| json!({"page": e["page"], "reason": e["reason"].as_str().unwrap_or("")})).collect();
    let who = access.user.map(|u| u.to_string()).unwrap_or_else(|| "admin".into());
    json!({
        "workId": b.work_id, "work": b.work_title, "number": b.number, "volumeNumber": b.volume_number, "displayNumber": Value::Null,
        "title": b.title.trim(), "excluded": excluded, "pages": pages,
        "status": "ficha creada",
        "humanReview": if b.reviewed { json!({"by": who, "at": crate::store::now_ms()}) } else { json!("PENDIENTE") },
    })
}

fn reviewed(f: &Value) -> bool {
    f["humanReview"].is_object()
}

fn run_key(p: &str, ch: &str, lang: &str) -> String {
    format!("{p}/{ch}/{lang}")
}

/// Another chapter of work `p` going up now (not `rk`): «Ya estás subiendo c002 (50 %)...», or None.
fn other_upload(app: &App, p: &str, rk: &str) -> Option<String> {
    let busy: Vec<String> = app.publish.running.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|k| k.as_str() != rk).cloned().collect();
    let other = busy.into_iter().find(|k| k.starts_with(&format!("{p}/")))?;
    let rest = &other[p.len() + 1..];
    let (ch, lang) = rest.rsplit_once('/')?;
    let f = read_ficha(&ficha_path(app, p, lang, ch));
    let pages = f.as_ref().and_then(|f| f["pages"].as_array().cloned()).unwrap_or_default();
    let done = pages.iter().filter(|x| x["key"].is_string()).count();
    let pct = if pages.is_empty() { 0 } else { done * 100 / pages.len() };
    Some(format!("Ya estás subiendo {ch} ({pct} %). Espera a que termine antes de subir otro capítulo."))
}

fn running(app: &App, p: &str, ch: &str, lang: &str) -> bool {
    app.publish.running.lock().unwrap_or_else(|e| e.into_inner()).contains(&run_key(p, ch, lang))
}

/// `GET /api/publish/status?p=&ch=&lang=`: how far the upload is (pages with their key), running or not, its state.
async fn status(State(app): S, access: Access, Query(q): Query<ChQ>) -> R {
    access.check(&q.p)?;
    lang_ok(&q.lang)?;
    let f = read_ficha(&ficha_path(&app, &q.p, &q.lang, &q.ch));
    let pages = f.as_ref().and_then(|f| f["pages"].as_array().cloned()).unwrap_or_default();
    Ok(Json(json!({
        "running": running(&app, &q.p, &q.ch, &q.lang),
        "done": pages.iter().filter(|p| p["key"].is_string()).count(), "total": pages.len(),
        "status": f.as_ref().map(|f| f["status"].clone()), "chapter": f.as_ref().map(|f| f["chapter"].clone()),
        "error": f.as_ref().map(|f| f["error"].clone()),
        "doing": f.as_ref().map(|f| f["doing"].clone()),
    })))
}

/// One page made ready to go up.
pub(crate) struct Ready {
    pub path: PathBuf,
    pub content_type: &'static str,
}

/// The pages of `lang` made as small as they can be without visible loss: Optimizar's WebP (pipeline/upload/optimize.py,
/// kept beside the plan and made again only when the render changed), or the render as it is when the optimizer can't.
pub(crate) async fn optimize_chapter(app: &App, p: &str, ch: &str, lang: &str, pages: &[String]) -> Vec<Ready> {
    // (each page its own process, all at once: the server has the cores)
    futures_util::future::join_all(pages.iter().map(|pg| optimize_page(app, p, ch, lang, pg))).await
}

async fn optimize_page(app: &App, p: &str, ch: &str, lang: &str, pg: &str) -> Ready {
    let page = library::Page { project: p.to_string(), chapter: ch.to_string(), page: pg.to_string(), dir: app.cfg.root.join(p) };
    if page.optimized_record(lang, "webp").is_none() && app.cfg.optimizer().exists() {
        let to = page.optimized(lang, "webp");
        if let Some(d) = to.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        // (killed with its future: Detener during the optimizing ends it; and never more than 5 minutes a page, the PNG
        // goes up instead)
        let run = tokio::process::Command::new(&app.cfg.tools.python)
            .arg(app.cfg.optimizer())
            .args(["file".as_ref(), page.render(lang).as_os_str(), to.as_os_str(), "webp".as_ref()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true)
            .status();
        if tokio::time::timeout(std::time::Duration::from_secs(300), run).await.is_err() {
            tracing::warn!("publish: {p}/{ch}/{pg} took over 5 minutes to optimize; its PNG goes up");
        }
    }
    match page.optimized_record(lang, "webp") {
        Some(_) => Ready { path: page.optimized(lang, "webp"), content_type: "image/webp" },
        None => Ready { path: page.render(lang), content_type: "image/png" },
    }
}

fn sha256_hex(data: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

/// The chapter's reference there: the same chapter of Capikoma is always the same one in Capibara.
fn external_ref(scan: i64, p: &str, ch: &str, lang: &str) -> String {
    let r = format!("capikoma:{scan}/{p}/{ch}/{lang}");
    if r.len() <= 200 { r } else { format!("capikoma:{scan}/{}", &sha256_hex(r.as_bytes())[..32]) }
}

/// An `Idempotency-Key` (8 to 100 characters) for a write that must happen once.
fn idem(parts: &str) -> Option<String> {
    Some(format!("ck-{}", &sha256_hex(parts.as_bytes())[..48]))
}

/// `POST /api/publish/upload?p=&ch=&lang=`: the upload starts (or goes on from where it was cut) in the background;
/// `status` follows it. Never without the reviewed tick, never twice at once.
#[derive(Deserialize, Default)]
struct UploadQ {
    /// What to do once it's up: `avisar` publish and notify, `publicar` publish quietly, else leave it as a draft.
    #[serde(default)]
    then: String,
}

async fn upload(State(app): S, access: Access, Query(q): Query<ChQ>, Query(uq): Query<UploadQ>) -> R {
    let (_, auth) = gate(&app, &access, &q.p)?;
    lang_ok(&q.lang)?;
    chapter_ok(&app, &q.p, &q.ch)?;
    let path = ficha_path(&app, &q.p, &q.lang, &q.ch);
    let f = read_ficha(&path).ok_or_else(|| err(StatusCode::BAD_REQUEST, "Falta el plan del capítulo."))?;
    if !reviewed(&f) {
        return Err(err(StatusCode::BAD_REQUEST, "Marca que revisaste el capítulo antes de subirlo."));
    }
    if !f["chapter"].is_null() {
        return Err(err(StatusCode::CONFLICT, "Este capítulo ya está en Capibara Traductor."));
    }
    let base = app.cfg.root.join(&q.p);
    if let Some(miss) = f["pages"].as_array().into_iter().flatten().find(|p| !base.join(p["src"].as_str().unwrap_or("")).exists()) {
        return Err(err(StatusCode::BAD_REQUEST, format!("Falta la imagen de {}.", miss["page"].as_str().unwrap_or("una página"))));
    }
    let rk = run_key(&q.p, &q.ch, &q.lang);
    // (who started it, and what then: a restart picks it up again on their behalf, resume_uploads; Publicar y avisar al
    // terminar, the owner's ask)
    if let Some(mut f) = read_ficha(&path) {
        if let Some(u) = access.user {
            f["by"] = json!(u);
        }
        f["then"] = json!(match uq.then.as_str() { "avisar" | "publicar" => uq.then.as_str(), _ => "" });
        f["error"] = Value::Null;
        let _ = write_ficha(&path, &f);
    }
    if running(&app, &q.p, &q.ch, &q.lang) {
        return Err(err(StatusCode::CONFLICT, "Este capítulo ya se está subiendo."));
    }
    // (one chapter of a work at a time: another going up, this one waits in the work's queue, the owner's ask «una cola
    // que pueda administrar yo»)
    if other_upload(&app, &q.p, &rk).is_some() || !queue_of(&app, &q.p).is_empty() {
        let n = queue_add(&app, &q.p, &q.ch, &q.lang);
        return Ok(Json(json!({"ok": true, "queued": n})));
    }
    start_upload(app.clone(), auth, q.p.clone(), q.ch.clone(), q.lang.clone());
    Ok(Json(json!({"ok": true})))
}

/// The upload of one chapter, in the background; when it ends, the work's next one in the queue starts.
fn start_upload(app: Arc<App>, auth: Auth, p: String, ch: String, lang: String) -> bool {
    let rk = run_key(&p, &ch, &lang);
    if !app.publish.running.lock().unwrap_or_else(|e| e.into_inner()).insert(rk.clone()) {
        return false;
    }
    let path = ficha_path(&app, &p, &lang, &ch);
    tokio::spawn(async move {
        let q2 = ChQ { p: p.clone(), ch: ch.clone(), lang: lang.clone(), q: String::new(), pg: String::new() };
        let r = run_upload(&app, &auth, &q2, &path).await;
        let r = match r {
            Ok(()) => publish_after(&app, &auth, &path).await,
            e => e,
        };
        if let Err(e) = r {
            if let Some(mut f) = read_ficha(&path) {
                f["error"] = json!(e);
                let _ = write_ficha(&path, &f);
            }
        }
        app.publish.running.lock().unwrap_or_else(|e| e.into_inner()).remove(&rk);
        queue_next(&app, &p);
    });
    true
}

/// Publicar (y avisar) al terminar: what the person chose before it went up.
async fn publish_after(app: &App, auth: &Auth, path: &Path) -> Result<(), String> {
    let Some(mut f) = read_ficha(path) else { return Ok(()) };
    let then = f["then"].as_str().unwrap_or("").to_string();
    if then.is_empty() || f["status"] != json!("BORRADOR") {
        return Ok(());
    }
    let Some(chap) = f["chapter"]["id"].as_i64() else { return Ok(()) };
    let r = app.publish.client().call(auth, "POST", &format!("/chapters/{chap}/publish"), Some(json!({"notify": then == "avisar"})), idem(&format!("publish:{chap}"))).await.map_err(|_| CUT.to_string())?;
    if !(r.0 == 409 && r.1["errorCode"] == "api.chapter_not_scheduled") {
        let out = ok_of(r).map_err(|e| e.1)?;
        if out.is_object() {
            f["chapter"] = out;
        }
    }
    f["status"] = json!("PUBLICADO");
    write_ficha(path, &f).map_err(|e| e.to_string())
}

// ---- the work's queue of uploads (`.capikoma/publish/queue.json`: [{ch, lang, at}] in order)

fn queue_path(app: &App, p: &str) -> PathBuf {
    app.cfg.root.join(p).join(".capikoma").join("publish").join("queue.json")
}

fn queue_of(app: &App, p: &str) -> Vec<Value> {
    std::fs::read_to_string(queue_path(app, p)).ok().and_then(|t| serde_json::from_str::<Vec<Value>>(&t).ok()).unwrap_or_default()
}

fn queue_put(app: &App, p: &str, q: &[Value]) {
    let path = queue_path(app, p);
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, serde_json::to_string_pretty(q).unwrap_or_default()).is_ok() {
        let _ = std::fs::rename(tmp, path);
    }
}

/// Added at the end (once): -> its place, 1 the next to go.
fn queue_add(app: &App, p: &str, ch: &str, lang: &str) -> usize {
    let mut q = queue_of(app, p);
    if let Some(i) = q.iter().position(|x| x["ch"] == ch && x["lang"] == lang) {
        return i + 1;
    }
    q.push(json!({"ch": ch, "lang": lang, "at": crate::store::now_ms()}));
    queue_put(app, p, &q);
    q.len()
}

/// The work's next chapter in the queue started, on behalf of whoever asked for it (its ficha's `by`); one that can't
/// go (no plan, no person, gone) is dropped and the next tried.
fn queue_next(app: &Arc<App>, p: &str) {
    if app.publish.running.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|k| k.starts_with(&format!("{p}/"))) {
        return;
    }
    let mut q = queue_of(app, p);
    while !q.is_empty() {
        let it = q.remove(0);
        queue_put(app, p, &q);
        let (ch, lang) = (it["ch"].as_str().unwrap_or("").to_string(), it["lang"].as_str().unwrap_or("").to_string());
        let path = ficha_path(app, p, &lang, &ch);
        let Some(f) = read_ficha(&path) else { continue };
        if !f["chapter"].is_null() || !reviewed(&f) {
            continue;
        }
        let (Some(user), Some(scan)) = (f["by"].as_u64(), app.capibara.scan_of(p).filter(|s| *s > 0)) else { continue };
        let Some((url, token, sesion)) = app.capibara.v1_auth(user) else { continue };
        if start_upload(app.clone(), Auth { url, token, sesion, scan }, p.to_string(), ch.clone(), lang.clone()) {
            tracing::info!("publish: {p}/{ch}/{lang} started from the queue");
            return;
        }
    }
}

#[derive(Deserialize)]
struct QueueQ {
    p: String,
    #[serde(default)]
    ch: String,
    #[serde(default)]
    lang: String,
    /// `remove`, `up` (one place sooner), `first`.
    #[serde(default)]
    op: String,
}

/// `GET /api/publish/queue?p=`: the work's upload going now and its queue, each with how far it is.
async fn queue_get(State(app): S, access: Access, Query(q): Query<QueueQ>) -> R {
    access.check(&q.p)?;
    let now: Vec<Value> = app.publish.running.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(|k| {
        let rest = k.strip_prefix(&format!("{}/", q.p))?;
        let (ch, lang) = rest.rsplit_once('/')?;
        Some(json!({"ch": ch, "lang": lang}))
    }).collect();
    let items: Vec<Value> = now.into_iter().map(|mut x| { x["running"] = json!(true); x }).chain(queue_of(&app, &q.p)).map(|mut x| {
        let f = read_ficha(&ficha_path(&app, &q.p, x["lang"].as_str().unwrap_or(""), x["ch"].as_str().unwrap_or("")));
        let pages = f.as_ref().and_then(|f| f["pages"].as_array().cloned()).unwrap_or_default();
        x["done"] = json!(pages.iter().filter(|p| p["key"].is_string()).count());
        x["total"] = json!(pages.len());
        x["then"] = f.as_ref().map(|f| f["then"].clone()).unwrap_or(Value::Null);
        x
    }).collect();
    Ok(Json(json!({"items": items})))
}

/// `POST /api/publish/queue?p=&ch=&lang=&op=`: the person orders the queue: take one out, move it sooner.
async fn queue_post(State(app): S, access: Access, Query(q): Query<QueueQ>) -> R {
    gate(&app, &access, &q.p)?;
    let mut list = queue_of(&app, &q.p);
    let Some(i) = list.iter().position(|x| x["ch"] == q.ch.as_str() && x["lang"] == q.lang.as_str()) else {
        return Err(err(StatusCode::NOT_FOUND, "Ese capítulo no está en la cola."));
    };
    match q.op.as_str() {
        "remove" => {
            list.remove(i);
        }
        "up" if i > 0 => list.swap(i - 1, i),
        "first" => {
            let x = list.remove(i);
            list.insert(0, x);
        }
        _ => {}
    }
    queue_put(&app, &q.p, &list);
    Ok(Json(json!({"ok": true})))
}

/// The uploads a restart of the server cut (a ficha going up, no error, someone who started it): started again on
/// that person's behalf from where they were. Before, one stayed cut for good until the person pressed Seguir subiendo
/// (the owner's c001 stopped at 8 of 65 on a deploy). -> how many.
pub(crate) fn resume_uploads(app: &std::sync::Arc<App>) -> usize {
    let mut n = 0;
    let Ok(works) = std::fs::read_dir(&app.cfg.root) else { return 0 };
    for w in works.flatten() {
        let p = w.file_name().to_string_lossy().to_string();
        let base = w.path().join(".capikoma").join("publish");
        let Ok(langs) = std::fs::read_dir(&base) else { continue };
        for l in langs.flatten() {
            let lang = l.file_name().to_string_lossy().to_string();
            for f in walk_fichas(&l.path()) {
                let Some(ch) = f.parent().and_then(|d| d.strip_prefix(l.path()).ok()).map(|c| c.to_string_lossy().replace('\\', "/")) else { continue };
                let Some(v) = read_ficha(&f) else { continue };
                if v["status"] != json!("SUBIENDO") || !v["chapter"].is_null() || !v["error"].is_null() || !reviewed(&v) {
                    continue;
                }
                let Some(user) = v["by"].as_u64() else { continue };
                let Some(scan) = app.capibara.scan_of(&p).filter(|s| *s > 0) else { continue };
                let Some((url, token, sesion)) = app.capibara.v1_auth(user) else { continue };
                if !start_upload(app.clone(), Auth { url, token, sesion, scan }, p.clone(), ch.clone(), lang.clone()) {
                    continue;
                }
                tracing::info!("publish: {p}/{ch}/{lang} picked up again after a restart");
                n += 1;
            }
        }
    }
    // (and each work's queue where nothing of it goes up now)
    if let Ok(works) = std::fs::read_dir(&app.cfg.root) {
        for w in works.flatten() {
            let p = w.file_name().to_string_lossy().to_string();
            if !queue_of(app, &p).is_empty() {
                queue_next(app, &p);
            }
        }
    }
    n
}

/// Every ficha.json under a language's folder (chapters may sit in folders).
fn walk_fichas(dir: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk_fichas(&p));
        } else if p.file_name().is_some_and(|n| n == "ficha.json") {
            out.push(p);
        }
    }
    out
}

const CUT: &str = "No se pudo hablar con Capibara Traductor.";

/// The upload, as upload_chapter.py did it: the number free there, each page optimized, signed, PUT and its key and
/// sha256 kept in the ficha as it goes, then the chapter made as a draft with its `externalRef`. Errors in Spanish.
async fn run_upload(app: &App, auth: &Auth, q: &ChQ, path: &Path) -> Result<(), String> {
    let c = app.publish.client();
    let mut f = read_ficha(path).ok_or("Falta el plan del capítulo.")?;
    f["error"] = Value::Null;
    let work = f["workId"].as_i64().ok_or("Falta la obra en Capibara Traductor.")?;
    let say = |e: ApiError| e.1;
    let xref = external_ref(auth.scan, &q.p, &q.ch, &q.lang);
    let chapters = ok_of(c.call(auth, "GET", &format!("/works/{work}/chapters?limit=100"), None, None).await.map_err(|_| CUT.to_string())?).map_err(say)?;
    if list_of(&chapters).iter().any(|ch| ch["number"].as_f64() == f["number"].as_f64() && ch["externalRef"].as_str() != Some(xref.as_str())) {
        return Err(format!("Ya existe el capítulo {} en esa obra de Capibara Traductor.", f["number"]));
    }
    f["status"] = json!("SUBIENDO");
    write_ficha(path, &f).map_err(|e| e.to_string())?;
    let pages = f["pages"].as_array().cloned().unwrap_or_default();
    let pending: Vec<usize> = (0..pages.len()).filter(|&i| !pages[i]["key"].is_string()).collect();
    let total = pages.len();
    let rk = run_key(&q.p, &q.ch, &q.lang);
    let stopped = |f: &mut Value| -> Result<(), String> {
        f["doing"] = Value::Null;
        write_ficha(path, f).map_err(|e| e.to_string())?;
        Err("Detuviste la subida. Al seguir, empieza donde quedó.".into())
    };
    let asked = || app.publish.stop.lock().unwrap_or_else(|e| e.into_inner()).remove(&rk);
    for chunk in pending.chunks(SIGN_AT_ONCE) {
        if asked() {
            return stopped(&mut f);
        }
        let (a, b) = (chunk[0] + 1, chunk[chunk.len() - 1] + 1);
        f["doing"] = json!(if a == b { format!("Optimizando la página {a} de {total}") } else { format!("Optimizando las páginas {a} a {b} de {total}") });
        write_ficha(path, &f).map_err(|e| e.to_string())?;
        let names: Vec<String> = chunk.iter().map(|&i| pages[i]["page"].as_str().unwrap_or("").to_string()).collect();
        // (Detener heard while the pages are optimized too, not only between them: the optimizing is dropped, its
        // processes with it)
        let ready = {
            let work = optimize_chapter(app, &q.p, &q.ch, &q.lang, &names);
            tokio::pin!(work);
            loop {
                tokio::select! {
                    r = &mut work => break r,
                    () = tokio::time::sleep(std::time::Duration::from_millis(if cfg!(test) { 5 } else { 500 })) => {
                        if app.publish.stop.lock().unwrap_or_else(|e| e.into_inner()).contains(&rk) {
                            app.publish.stop.lock().unwrap_or_else(|e| e.into_inner()).remove(&rk);
                            return stopped(&mut f);
                        }
                    }
                }
            }
        };
        let mut datas = Vec::new();
        for r in &ready {
            datas.push(std::fs::read(&r.path).map_err(|_| format!("No se pudo leer la imagen de {}.", r.path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default()))?);
        }
        let files: Vec<Value> = ready
            .iter()
            .zip(&datas)
            .zip(&names)
            .map(|((r, d), n)| json!({"filename": format!("{n}.{}", if r.content_type == "image/webp" { "webp" } else { "png" }), "contentType": r.content_type, "size": d.len()}))
            .collect();
        let signed = ok_of(c.call(auth, "POST", "/uploads", Some(json!({"files": files})), None).await.map_err(|_| CUT.to_string())?).map_err(say)?;
        let ups = signed["uploads"].as_array().cloned().unwrap_or_default();
        if ups.len() != chunk.len() {
            return Err("Capibara Traductor no firmó todas las páginas.".into());
        }
        for ((&i, u), data) in chunk.iter().zip(&ups).zip(datas) {
            if asked() {
                return stopped(&mut f);
            }
            let url = u["uploadUrl"].as_str().unwrap_or("");
            let ct = u["contentType"].as_str().unwrap_or("image/png");
            let sha = sha256_hex(&data);
            let mut ok = false;
            for _ in 0..3 {
                if c.put(url, ct, data.clone()).await.is_ok_and(|s| (200..300).contains(&s)) {
                    ok = true;
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(if cfg!(test) { 1 } else { 3000 })).await;
            }
            if !ok {
                return Err(format!("Falló la subida de la página {}.", pages[i]["n"]));
            }
            f["pages"][i]["key"] = u["key"].clone();
            f["pages"][i]["sha256"] = json!(sha);
            f["doing"] = json!(format!("Subida la página {} de {total}", i + 1));
            write_ficha(path, &f).map_err(|e| e.to_string())?;
        }
    }
    f["doing"] = json!("Creando el capítulo en Capibara Traductor");
    write_ficha(path, &f).map_err(|e| e.to_string())?;
    let list: Vec<Value> = f["pages"].as_array().into_iter().flatten().map(|p| json!({"key": p["key"], "sha256": p["sha256"]})).collect();
    let mut body = json!({"number": f["number"], "title": f["title"], "draft": true, "externalRef": xref, "pages": list});
    if !f["volumeNumber"].is_null() {
        body["volumeNumber"] = f["volumeNumber"].clone();
    }
    let made = ok_of(c.call(auth, "POST", &format!("/works/{work}/chapters"), Some(body), idem(&format!("create:{xref}"))).await.map_err(|_| CUT.to_string())?).map_err(say)?;
    f["chapter"] = made;
    f["doing"] = Value::Null;
    f["status"] = json!("BORRADOR");
    write_ficha(path, &f).map_err(|e| e.to_string())?;
    Ok(())
}

/// `POST /api/publish/stop?p=&ch=&lang=`: Detener: the upload stops before its next pages (what's up stays up; it goes
/// on from there when started again).
async fn stop(State(app): S, access: Access, Query(q): Query<ChQ>) -> R {
    gate(&app, &access, &q.p)?;
    lang_ok(&q.lang)?;
    let rk = run_key(&q.p, &q.ch, &q.lang);
    if running(&app, &q.p, &q.ch, &q.lang) {
        app.publish.stop.lock().unwrap_or_else(|e| e.into_inner()).insert(rk);
    }
    Ok(Json(json!({"ok": true})))
}

#[derive(Deserialize)]
struct PublishQ {
    #[serde(default)]
    notify: bool,
}

/// `POST /api/publish/publish?p=&ch=&lang=&notify=`: the draft goes out on Capibara (with `notify`, its followers,
/// Discord and webhooks are told, as an upload from its panel).
async fn publish_now(State(app): S, access: Access, Query(q): Query<ChQ>, Query(n): Query<PublishQ>) -> R {
    let (_, auth) = gate(&app, &access, &q.p)?;
    lang_ok(&q.lang)?;
    let path = ficha_path(&app, &q.p, &q.lang, &q.ch);
    let mut f = read_ficha(&path).ok_or_else(|| err(StatusCode::NOT_FOUND, "Este capítulo no está en Capibara Traductor."))?;
    let chap = f["chapter"]["id"].as_i64().ok_or_else(|| err(StatusCode::CONFLICT, "Este capítulo aún no está en Capibara Traductor."))?;
    let r = app.publish.client().call(&auth, "POST", &format!("/chapters/{chap}/publish"), Some(json!({"notify": n.notify})), idem(&format!("publish:{chap}"))).await.map_err(|_| unreachable())?;
    // (already out: what the person wanted)
    if !(r.0 == 409 && r.1["errorCode"] == "api.chapter_not_scheduled") {
        let out = ok_of(r)?;
        if out.is_object() {
            f["chapter"] = out;
        }
    }
    f["status"] = json!("PUBLICADO");
    write_ficha(&path, &f)?;
    Ok(Json(json!({"ok": true, "chapter": f["chapter"]})))
}

/// `POST /api/publish/replace?p=&ch=&lang=&pg=`: «Reemplazar en Capibara»: one page of a chapter already up, in its
/// place, with no notice to anyone (`PATCH /chapters/:id/pages/:pageId`).
async fn replace(State(app): S, access: Access, Query(q): Query<ChQ>) -> R {
    let (_, auth) = gate(&app, &access, &q.p)?;
    lang_ok(&q.lang)?;
    let path = ficha_path(&app, &q.p, &q.lang, &q.ch);
    let mut f = read_ficha(&path).ok_or_else(|| err(StatusCode::NOT_FOUND, "Este capítulo no está en Capibara Traductor."))?;
    let chap = f["chapter"]["id"].as_i64().ok_or_else(|| err(StatusCode::CONFLICT, "Este capítulo aún no está en Capibara Traductor."))?;
    let i = f["pages"].as_array().and_then(|a| a.iter().position(|p| p["page"] == q.pg.as_str())).ok_or_else(|| err(StatusCode::NOT_FOUND, "Esa página no está en el capítulo subido."))?;
    let n = f["pages"][i]["n"].as_i64().unwrap_or(0);
    let ready = optimize_chapter(&app, &q.p, &q.ch, &q.lang, &[q.pg.clone()]).await.pop().ok_or_else(|| err(StatusCode::INTERNAL_SERVER_ERROR, "No hay imagen de esa página."))?;
    let data = std::fs::read(&ready.path).map_err(|_| err(StatusCode::BAD_REQUEST, "Falta la imagen de la página."))?;
    let sha = sha256_hex(&data);
    let c = app.publish.client();
    let there = ok_of(c.call(&auth, "GET", &format!("/chapters/{chap}/pages"), None, None).await.map_err(|_| unreachable())?)?;
    let page = list_of(&there).into_iter().chain(there["pages"].as_array().cloned().unwrap_or_default()).find(|p| p["number"].as_i64() == Some(n)).ok_or_else(|| err(StatusCode::NOT_FOUND, "Capibara Traductor no tiene esa página."))?;
    let ext = if ready.content_type == "image/webp" { "webp" } else { "png" };
    let signed = ok_of(c.call(&auth, "POST", "/uploads", Some(json!({"files": [{"filename": format!("{}.{ext}", q.pg), "contentType": ready.content_type, "size": data.len()}]})), None).await.map_err(|_| unreachable())?)?;
    let u = signed["uploads"][0].clone();
    let st = c.put(u["uploadUrl"].as_str().unwrap_or(""), u["contentType"].as_str().unwrap_or(ready.content_type), data).await.map_err(|_| unreachable())?;
    if !(200..300).contains(&st) {
        return Err(err(StatusCode::BAD_GATEWAY, "Capibara Traductor no recibió la página."));
    }
    let key = format!("replace:{chap}:{n}:{sha}");
    ok_of(c.call(&auth, "PATCH", &format!("/chapters/{chap}/pages/{}", page["id"]), Some(json!({"key": u["key"], "sha256": sha})), idem(&key)).await.map_err(|_| unreachable())?)?;
    let old = f["pages"][i]["key"].clone();
    f["pages"][i]["key"] = u["key"].clone();
    f["pages"][i]["sha256"] = json!(sha);
    let rep = f["pages"][i]["replaced"].as_array().cloned().unwrap_or_default();
    f["pages"][i]["replaced"] = json!(rep.into_iter().chain([json!({"oldKey": old, "pageId": page["id"], "at": crate::store::now_ms()})]).collect::<Vec<_>>());
    write_ficha(&path, &f)?;
    Ok(Json(json!({"ok": true, "page": q.pg})))
}

/// The agents' part (agentapi.rs): the works there and the plan, never an upload.
pub(crate) async fn agent_works(app: &Arc<App>, access: Access, p: String, lang: String, q: String) -> R {
    works(State(app.clone()), access, Query(ChQ { p, ch: String::new(), lang, q, pg: String::new() })).await
}

pub(crate) async fn agent_plan(app: &Arc<App>, access: Access, p: String, ch: String, lang: String) -> R {
    plan_get(State(app.clone()), access, Query(ChQ { p, ch, lang, q: String::new(), pg: String::new() })).await
}

/// The agents' upload (agentapi.rs, «Subir a Capibara» permission): the plan written, the upload started, how it goes,
/// Detener and publish, the same calls as the app's and behind the same gate (the person behind the token must be one
/// who may upload chapters of the scan). The Fire Punch letterer was asked to put c005 up in PT and EN and couldn't.
pub(crate) async fn agent_plan_put(app: &Arc<App>, access: Access, p: String, ch: String, lang: String, body: Value) -> R {
    let b: PlanBody = serde_json::from_value(body).map_err(|e| err(StatusCode::BAD_REQUEST, format!("plan: {e}; {{\"workId\":123,\"number\":5,\"title\"?,\"volumeNumber\"?,\"excluded\"?:[{{\"page\",\"reason\"}}],\"reviewed\":true}}")))?;
    plan_put(State(app.clone()), access, Query(ChQ { p, ch, lang, q: String::new(), pg: String::new() }), Json(b)).await
}

pub(crate) async fn agent_upload(app: &Arc<App>, access: Access, p: String, ch: String, lang: String, then: String) -> R {
    upload(State(app.clone()), access, Query(ChQ { p, ch, lang, q: String::new(), pg: String::new() }), Query(UploadQ { then })).await
}

pub(crate) async fn agent_status(app: &Arc<App>, access: Access, p: String, ch: String, lang: String) -> R {
    status(State(app.clone()), access, Query(ChQ { p, ch, lang, q: String::new(), pg: String::new() })).await
}

pub(crate) async fn agent_stop(app: &Arc<App>, access: Access, p: String, ch: String, lang: String) -> R {
    stop(State(app.clone()), access, Query(ChQ { p, ch, lang, q: String::new(), pg: String::new() })).await
}

pub(crate) async fn agent_publish(app: &Arc<App>, access: Access, p: String, ch: String, lang: String, notify: bool) -> R {
    publish_now(State(app.clone()), access, Query(ChQ { p, ch, lang, q: String::new(), pg: String::new() }), Query(PublishQ { notify })).await
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Capibara's API v1 as its docs/capikoma-api.md (section 6) documents it, in memory: every call needs the service
    /// token, the person's session and scan 201; works of that scan, chapters per work (a number taken is a 409),
    /// drafts that `publish` puts out, signed uploads checked for their exact size, pages replaced by PATCH, and a write
    /// repeated with the same `Idempotency-Key` answered from memory. `cut_after`: PUTs that work before the next fail.
    #[derive(Default)]
    pub(crate) struct Double {
        pub works: Vec<Value>,
        pub state: Mutex<DoubleState>,
    }

    #[derive(Default)]
    pub(crate) struct DoubleState {
        pub chapters: BTreeMap<i64, Vec<Value>>,
        pub signed: BTreeMap<String, usize>,
        pub stored: BTreeMap<String, usize>,
        pub puts: usize,
        pub cut_after: Option<usize>,
        pub calls: Vec<String>,
        pub replayed: BTreeMap<String, (u16, Value)>,
        /// The session Capibara takes (another one: `api.capikoma_session`).
        pub sesion: String,
        next: i64,
    }

    impl Double {
        pub(crate) fn new() -> Double {
            let d = Double {
                works: vec![json!({"id": 2734, "title": "Steel Ball Run", "language": "es"}), json!({"id": 2733, "title": "Steel Ball Run", "language": "en"})],
                ..Default::default()
            };
            d.state.lock().unwrap().sesion = "sesion-de-prueba".into();
            d
        }
        fn answer(&self, auth: &Auth, method: &str, path: &str, body: Option<Value>, idem: Option<String>) -> (u16, Value) {
            let mut s = self.state.lock().unwrap();
            if auth.token != "test-token" {
                return (401, json!({"status": false, "errorCode": "api.unauthorized", "message": "no"}));
            }
            if auth.sesion != s.sesion {
                return (401, json!({"status": false, "errorCode": "api.capikoma_session", "message": "Sesión vencida"}));
            }
            if auth.scan != 201 {
                return (403, json!({"status": false, "errorCode": "api.capikoma_scan", "message": "no es del scan"}));
            }
            if let Some(k) = &idem {
                assert!((8..=100).contains(&k.len()), "{k}");
                if let Some(r) = s.replayed.get(&format!("{method} {path} {k}")) {
                    return r.clone();
                }
            }
            s.calls.push(format!("{method} {path}"));
            let r = Self::route(&mut s, &self.works, method, path, body);
            if let Some(k) = idem {
                s.replayed.insert(format!("{method} {path} {k}"), r.clone());
            }
            r
        }
        fn route(s: &mut DoubleState, works: &[Value], method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
            let (route, query) = path.split_once('?').unwrap_or((path, ""));
            let parts: Vec<&str> = route.trim_matches('/').split('/').collect();
            let ok = |data: Value| (200, json!({"status": true, "data": data}));
            match (method, parts.as_slice()) {
                ("GET", ["works"]) => {
                    let lang = query.split('&').find_map(|kv| kv.strip_prefix("language=")).unwrap_or("");
                    ok(json!(works.iter().filter(|w| lang.is_empty() || w["language"] == lang).cloned().collect::<Vec<_>>()))
                }
                ("GET", ["works", id, "chapters"]) => {
                    let mut chs = s.chapters.get(&id.parse::<i64>().unwrap_or(0)).cloned().unwrap_or_default();
                    if query.contains("order=desc") {
                        chs.reverse();
                    }
                    ok(json!(chs))
                }
                ("POST", ["uploads"]) => {
                    let files = body.unwrap()["files"].as_array().cloned().unwrap_or_default();
                    if files.len() > 100 || files.iter().any(|f| !f["filename"].is_string()) {
                        return (400, json!({"status": false, "errorCode": "api.invalid_request", "message": "archivos"}));
                    }
                    let ups: Vec<Value> = files
                        .iter()
                        .map(|f| {
                            s.next += 1;
                            let k = format!("tenants/scan/chapters/{}.img", s.next);
                            s.signed.insert(k.clone(), f["size"].as_u64().unwrap_or(0) as usize);
                            json!({"key": k, "uploadUrl": format!("https://put.test/{k}"), "contentType": f["contentType"]})
                        })
                        .collect();
                    ok(json!({"uploads": ups}))
                }
                ("POST", ["works", id, "chapters"]) => {
                    let b = body.unwrap();
                    let work = id.parse::<i64>().unwrap_or(0);
                    if s.chapters.get(&work).is_some_and(|c| c.iter().any(|c| c["number"] == b["number"])) {
                        return (409, json!({"status": false, "errorCode": "api.chapter_exists", "message": "Ese número ya existe"}));
                    }
                    for p in b["pages"].as_array().unwrap() {
                        if !s.stored.contains_key(p["key"].as_str().unwrap_or("")) {
                            return (400, json!({"status": false, "errorCode": "api.invalid_request", "message": "página sin subir"}));
                        }
                        if p["sha256"].as_str().is_none_or(|h| h.len() != 64) {
                            return (400, json!({"status": false, "errorCode": "api.invalid_request", "message": "sha256"}));
                        }
                    }
                    s.next += 1;
                    let pages: Vec<Value> = b["pages"].as_array().unwrap().iter().enumerate().map(|(i, p)| json!({"id": 9000 + i, "number": i + 1, "key": p["key"], "sha256": p["sha256"]})).collect();
                    let state = if b["draft"] == true { "draft" } else { "published" };
                    let ch = json!({"id": 74000 + s.next, "number": b["number"], "title": b["title"], "state": state, "externalRef": b["externalRef"], "pages": pages});
                    s.chapters.entry(work).or_default().push(ch.clone());
                    (201, json!({"status": true, "data": {"id": ch["id"], "state": state, "externalRef": ch["externalRef"]}}))
                }
                ("POST", ["chapters", id, "publish"]) => {
                    for c in s.chapters.values_mut().flatten() {
                        if c["id"].to_string() == *id {
                            if c["state"] == "published" {
                                return (409, json!({"status": false, "errorCode": "api.chapter_not_scheduled", "message": "ya publicado"}));
                            }
                            c["state"] = json!("published");
                            return ok(json!({"id": c["id"], "state": "published"}));
                        }
                    }
                    (404, json!({"status": false, "errorCode": "api.not_found", "message": "no existe"}))
                }
                ("GET", ["chapters", id, "pages"]) => {
                    let ch = s.chapters.values().flatten().find(|c| c["id"].to_string() == *id).cloned();
                    match ch {
                        Some(c) => ok(json!({"pages": c["pages"]})),
                        None => (404, json!({"status": false, "errorCode": "api.not_found", "message": "no existe"})),
                    }
                }
                ("PATCH", ["chapters", id, "pages", pid]) => {
                    let b = body.unwrap();
                    let stored = s.stored.contains_key(b["key"].as_str().unwrap_or(""));
                    for c in s.chapters.values_mut().flatten() {
                        if c["id"].to_string() == *id {
                            for p in c["pages"].as_array_mut().unwrap() {
                                if p["id"].to_string() == *pid && stored {
                                    p["key"] = b["key"].clone();
                                    p["sha256"] = b["sha256"].clone();
                                    p["id"] = json!(p["id"].as_i64().unwrap() + 100);
                                    return ok(p.clone());
                                }
                            }
                        }
                    }
                    (404, json!({"status": false, "errorCode": "api.not_found", "message": "no existe"}))
                }
                _ => (404, json!({"status": false, "errorCode": "api.not_found", "message": "ruta desconocida"})),
            }
        }
    }

    impl Capi for Double {
        fn call<'a>(&'a self, auth: &'a Auth, method: &'a str, path: &'a str, body: Option<Value>, idem: Option<String>) -> BoxFuture<'a, anyhow::Result<(u16, Value)>> {
            Box::pin(async move { Ok(self.answer(auth, method, path, body, idem)) })
        }
        fn put<'a>(&'a self, url: &'a str, _ct: &'a str, data: Vec<u8>) -> BoxFuture<'a, anyhow::Result<u16>> {
            Box::pin(async move {
                let mut s = self.state.lock().unwrap();
                if s.cut_after.is_some_and(|n| s.puts >= n) {
                    anyhow::bail!("cut");
                }
                s.puts += 1;
                let k = url.strip_prefix("https://put.test/").unwrap_or("");
                match s.signed.get(k) {
                    Some(&n) if n == data.len() => {
                        s.stored.insert(k.to_string(), n);
                        Ok(200)
                    }
                    _ => Ok(403),
                }
            })
        }
    }

    use crate::capibara::testing as cap;

    /// A fresh root, removed after.
    struct Tmp(PathBuf);
    impl Tmp {
        fn new() -> Tmp {
            let d = std::env::temp_dir().join(format!("capikoma-publish-{}", crate::accounts::random_token()));
            std::fs::create_dir_all(&d).unwrap();
            Tmp(d)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A work of scan 201 with chapter c1 of three rendered pages in es.
    fn setup(dir: &Path) -> (Arc<App>, Arc<Double>) {
        let app = cap::app_in(dir, Default::default());
        for pg in ["p001", "p002", "p003"] {
            let raw = dir.join("w/raw/c1");
            std::fs::create_dir_all(&raw).unwrap();
            image::RgbImage::new(4, 4).save(raw.join(format!("{pg}.png"))).unwrap();
            let pd = dir.join("w/pages/c1");
            std::fs::create_dir_all(&pd).unwrap();
            std::fs::write(pd.join(format!("{pg}.psd")), b"x").unwrap();
            let r = dir.join("w/.capikoma/render/es/c1");
            std::fs::create_dir_all(&r).unwrap();
            image::RgbImage::new(4, 4).save(r.join(format!("{pg}.png"))).unwrap();
        }
        std::fs::write(dir.join("w/rules.yaml"), "obra:\n  idiomas: [es]\n").unwrap();
        cap::put_work_in(&app, "w", 201);
        let d = Arc::new(Double::new());
        app.publish.set_client(d.clone());
        (app, d)
    }

    /// Someone of scan 201, with Capibara's `puedePublicar` or not.
    fn person(app: &App, id: i64, publica: bool) -> Access {
        let p = cap::person(app, id, "ana", vec![crate::capibara::Scan { puede_publicar: publica, ..cap::scan(201) }]);
        app.capibara.access_now(p.user.id)
    }

    fn q(lang: &str) -> Query<ChQ> {
        Query(ChQ { p: "w".into(), ch: "c1".into(), lang: lang.into(), q: String::new(), pg: String::new() })
    }

    fn body(reviewed: bool) -> Json<PlanBody> {
        Json(PlanBody { work_id: 2734, work_title: "Steel Ball Run".into(), number: 5.0, volume_number: Some(1.0), title: "Uno".into(), excluded: vec![json!({"page": "p002", "reason": "créditos de otro equipo"})], reviewed })
    }

    async fn wait_done(app: &App) {
        for _ in 0..200 {
            if !running(app, "w", "c1", "es") {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("the upload never ended");
    }

    #[tokio::test]
    async fn capibaras_permission_and_the_session() {
        let t = Tmp::new();
        let (app, d) = setup(t.path());
        // without Capibara's «subir capítulos» on the scan: refused, saying where it's given
        let e = works(State(app.clone()), person(&app, 2, false), q("es")).await.err().unwrap();
        assert_eq!(e.0, StatusCode::FORBIDDEN);
        assert!(e.1.contains("permisos de capítulos"), "{}", e.1);
        // with it: the scan's works there
        let who = person(&app, 1, true);
        let v = works(State(app.clone()), who.clone(), q("es")).await.map_err(|e| e.1).unwrap().0;
        assert_eq!(v["works"].as_array().unwrap().len(), 1, "{v}");
        assert_eq!(v["works"][0]["id"], 2734);
        // a session Capibara closed: said as such, to sign in again
        d.state.lock().unwrap().sesion = "otra".into();
        let e = works(State(app.clone()), who, q("es")).await.err().unwrap();
        assert_eq!(e.0, StatusCode::UNAUTHORIZED);
        assert!(e.1.contains("Vuelve a entrar"), "{}", e.1);
        // the person's view says it as Capibara does
        let u = app.capibara.view(app.capibara.access_now(cap::person(&app, 3, "luz", vec![crate::capibara::Scan { puede_publicar: true, ..cap::scan(201) }]).user.id).user.unwrap(), &|_| 0.0);
        assert_eq!(u["scans"][0]["puedePublicar"], true, "{u}");
    }

    #[tokio::test]
    async fn published_and_told_once_up_when_asked_before() {
        let t = Tmp::new();
        let (app, d) = setup(t.path());
        let own = person(&app, 1, true);
        d.state.lock().unwrap().chapters.insert(2734, vec![json!({"id": 1, "number": 4})]);
        let _ = plan_put(State(app.clone()), own.clone(), q("es"), body(true)).await.map_err(|e| e.1).unwrap();
        let _ = upload(State(app.clone()), own.clone(), q("es"), Query(UploadQ { then: "avisar".into() })).await.map_err(|e| e.1).unwrap();
        wait_done(&app).await;
        let s = status(State(app.clone()), own.clone(), q("es")).await.map_err(|e| e.1).unwrap().0;
        assert_eq!(s["status"], "PUBLICADO", "{s}");
        assert_eq!(d.state.lock().unwrap().chapters[&2734][1]["state"], "published");
        // (and the queue of the work is empty: nothing waits)
        let v = queue_get(State(app.clone()), own.clone(), Query(QueueQ { p: "w".into(), ch: String::new(), lang: String::new(), op: String::new() })).await.map_err(|e| e.1).unwrap().0;
        assert_eq!(v["items"].as_array().unwrap().len(), 0, "{v}");
    }

    #[tokio::test]
    async fn plan_upload_resume_publish_and_replace() {
        let t = Tmp::new();
        let (app, d) = setup(t.path());
        let own = person(&app, 1, true);
        d.state.lock().unwrap().chapters.insert(2734, vec![json!({"id": 1, "number": 4})]);
        // the plan: every page listed, no number until a work is chosen
        let v = plan_get(State(app.clone()), own.clone(), q("es")).await.map_err(|e| e.1).unwrap().0;
        assert_eq!(v["suggested"], Value::Null, "no work remembered yet");
        assert_eq!(v["pages"].as_array().unwrap().len(), 3);
        // without the tick: kept, but no upload
        let _ = plan_put(State(app.clone()), own.clone(), q("es"), body(false)).await.map_err(|e| e.1).unwrap();
        assert_eq!(upload(State(app.clone()), own.clone(), q("es"), Query(UploadQ::default())).await.err().unwrap().0, StatusCode::BAD_REQUEST);
        let v = plan_get(State(app.clone()), own.clone(), q("es")).await.map_err(|e| e.1).unwrap().0;
        assert_eq!(v["suggested"], 5.0, "the work remembered: the last there plus one");
        assert_eq!(v["pages"][1]["excluded"], true);
        // ticked; the upload cut after one page
        let _ = plan_put(State(app.clone()), own.clone(), q("es"), body(true)).await.map_err(|e| e.1).unwrap();
        d.state.lock().unwrap().cut_after = Some(1);
        let _ = upload(State(app.clone()), own.clone(), q("es"), Query(UploadQ::default())).await.map_err(|e| e.1).unwrap();
        wait_done(&app).await;
        let s = status(State(app.clone()), own.clone(), q("es")).await.map_err(|e| e.1).unwrap().0;
        assert_eq!((s["done"].as_u64(), s["total"].as_u64()), (Some(1), Some(2)), "{s}");
        assert!(s["error"].as_str().unwrap().contains("página 2"), "{s}");
        // again: it goes on from the second page only, and makes the chapter as a draft with its reference
        d.state.lock().unwrap().cut_after = None;
        let puts = d.state.lock().unwrap().puts;
        let _ = upload(State(app.clone()), own.clone(), q("es"), Query(UploadQ::default())).await.map_err(|e| e.1).unwrap();
        wait_done(&app).await;
        assert_eq!(d.state.lock().unwrap().puts - puts, 1, "only the page not up yet");
        let s = status(State(app.clone()), own.clone(), q("es")).await.map_err(|e| e.1).unwrap().0;
        assert_eq!(s["status"], "BORRADOR", "{s}");
        assert_eq!(s["chapter"]["state"], "draft");
        let made = d.state.lock().unwrap().chapters[&2734][1].clone();
        assert_eq!(made["pages"].as_array().unwrap().len(), 2, "p002 left out");
        assert_eq!(made["externalRef"], "capikoma:201/w/c1/es");
        assert_eq!(made["pages"][0]["sha256"].as_str().unwrap().len(), 64);
        // «Publicar»: out, and a second press (or a retry) changes nothing
        let mut pq = q("es");
        let _ = publish_now(State(app.clone()), own.clone(), Query(ChQ { pg: String::new(), ..pq.0 }), Query(PublishQ { notify: true })).await.map_err(|e| e.1).unwrap();
        assert_eq!(d.state.lock().unwrap().chapters[&2734][1]["state"], "published");
        let n = d.state.lock().unwrap().calls.len();
        pq = q("es");
        let _ = publish_now(State(app.clone()), own.clone(), pq, Query(PublishQ { notify: true })).await.map_err(|e| e.1).unwrap();
        assert_eq!(d.state.lock().unwrap().calls.len(), n, "the same Idempotency-Key: answered from memory");
        // up: no new plan, no second upload; a page replaced in its place
        assert_eq!(plan_put(State(app.clone()), own.clone(), q("es"), body(true)).await.err().unwrap().0, StatusCode::CONFLICT);
        assert_eq!(upload(State(app.clone()), own.clone(), q("es"), Query(UploadQ::default())).await.err().unwrap().0, StatusCode::CONFLICT);
        let mut rq = q("es");
        rq.0.pg = "p003".into();
        let _ = replace(State(app.clone()), own.clone(), rq).await.map_err(|e| e.1).unwrap();
        let after = d.state.lock().unwrap().chapters[&2734][1]["pages"][1].clone();
        assert_ne!(after["key"], made["pages"][1]["key"]);
        assert_eq!(after["number"], 2);
        assert_eq!(after["sha256"].as_str().unwrap().len(), 64);
    }

    #[tokio::test]
    async fn detener_stops_before_the_next_pages_and_says_so() {
        let t = Tmp::new();
        let (app, d) = setup(t.path());
        let own = person(&app, 1, true);
        let _ = plan_put(State(app.clone()), own.clone(), q("es"), body(true)).await.map_err(|e| e.1).unwrap();
        app.publish.stop.lock().unwrap().insert(run_key("w", "c1", "es"));
        let _ = upload(State(app.clone()), own.clone(), q("es"), Query(UploadQ::default())).await.map_err(|e| e.1).unwrap();
        wait_done(&app).await;
        let s = status(State(app.clone()), own, q("es")).await.map_err(|e| e.1).unwrap().0;
        assert!(s["error"].as_str().unwrap().contains("Detuviste"), "{s}");
        assert_eq!(d.state.lock().unwrap().puts, 0);
        assert!(app.publish.stop.lock().unwrap().is_empty(), "the ask is used once");
    }

    #[tokio::test]
    async fn a_number_taken_there_stops_the_upload() {
        let t = Tmp::new();
        let (app, d) = setup(t.path());
        let own = person(&app, 1, true);
        let _ = plan_put(State(app.clone()), own.clone(), q("es"), body(true)).await.map_err(|e| e.1).unwrap();
        d.state.lock().unwrap().chapters.insert(2734, vec![json!({"id": 1, "number": 5})]);
        let _ = upload(State(app.clone()), own.clone(), q("es"), Query(UploadQ::default())).await.map_err(|e| e.1).unwrap();
        wait_done(&app).await;
        let s = status(State(app.clone()), own, q("es")).await.map_err(|e| e.1).unwrap().0;
        assert!(s["error"].as_str().unwrap().contains("Ya existe"), "{s}");
        assert_eq!(d.state.lock().unwrap().puts, 0);
    }
}
