//! Usage data from the native app (native/app/src/telemetry): `POST api/telemetry` takes a batch from a signed-in session
//! (the waitlist's too) or a GPU worker's token, keeps only the fields it knows, and one writer thread appends them to one
//! JSONL file per day in `<state>/telemetry/` (deleted after [`KEEP_DAYS`]); a request never waits for the disk. Neither the
//! bodies nor the addresses they came from are logged or kept. `GET api/telemetry/summary?days=` (owners) gathers those
//! files off the async runtime, with a short cache, into the tables Configuración › Telemetría draws.

use crate::api::{cookie, ct_eq, err, session_user, Admin, ApiError};
use crate::store::now_ms;
use crate::App;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Mutex};

type S = State<Arc<App>>;
type R<T = Json<Value>> = Result<T, ApiError>;

/// A batch as it arrives (compressed) and as it opens.
pub const MAX_BODY: usize = 256 * 1024;
pub const MAX_JSON: usize = 2 * 1024 * 1024;
/// Events in a batch.
pub const MAX_EVENTS: usize = 1000;
/// Batches one install or account may send a minute (a PC back online sends its spool, 2 MB in about 40 batches).
pub const MAX_PER_MINUTE: u32 = 120;
/// A day's file stops growing here: a broken client can't fill the disk.
const MAX_DAY_FILE: u64 = 256 * 1024 * 1024;
pub const KEEP_DAYS: u64 = 90;
/// How long a summary is served as it was computed.
const CACHE_MS: u64 = 30_000;
const DAY_MS: u64 = 86_400_000;

const KINDS: &[&str] = &[
    "hitch", "text_tool", "session_open", "flow", "session_beat", "session_close", "updated", "start", "pc", "link", "tool", "ai", "job", "full", "counts", "page_open", "step", "pane", "save", "worker", "task",
    "panic", "view_failed", "error", "offline", "net", "update", "model", "frames", "dropped", "export", "guion_relink", "replica",
    // (a PC's works moving to it: migrate.rs in the app)
    "migrate",
];

#[derive(Clone, Copy)]
enum Field {
    Num,
    Bool,
    /// A name of the app's: letters, digits and a few marks, nothing else.
    Id,
    /// Words about the PC (a CPU's or a GPU's name): never with a path's or an address's marks.
    Text,
    /// A panic's message or backtrace: what looks like a path or an address goes.
    Scrub,
    /// A histogram's buckets: `[[bucket, count], …]`.
    Hist,
}

/// The only fields kept.
const FIELDS: &[(&str, Field)] = &[
    ("secs", Field::Num), ("ms", Field::Num), ("mb", Field::Num), ("focus", Field::Num), ("active", Field::Num), ("w", Field::Num), ("h", Field::Num), ("rss_mb", Field::Num), ("cores", Field::Num),
    ("ram_mb", Field::Num), ("vram_mb", Field::Num), ("disk_mb", Field::Num), ("n", Field::Num), ("download", Field::Num), ("fonts", Field::Num), ("decode", Field::Num),
    ("build", Field::Num), ("first", Field::Num), ("final", Field::Num), ("picture", Field::Num), ("live", Field::Num), ("kit", Field::Num), ("hits", Field::Num), ("parts", Field::Num), ("font_files", Field::Num), ("texts", Field::Num), ("ops_in", Field::Num), ("failed", Field::Num), ("dropped", Field::Num),
    // (a frame over 100 ms in the app and where it went: telemetry::Stage)
    ("t_tick", Field::Num), ("t_show", Field::Num), ("t_canvas", Field::Num), ("t_panes", Field::Num), ("t_others", Field::Num), ("t_panel", Field::Num), ("t_draw", Field::Num), ("views", Field::Num), ("t_view", Field::Num), ("events", Field::Num),
    ("bytes", Field::Num), ("tiles", Field::Num), ("mbps", Field::Num), ("win_w", Field::Num), ("win_h", Field::Num), ("frames", Field::Num), ("scale", Field::Num), ("perms", Field::Num), ("days", Field::Num),
    ("first_run", Field::Bool), ("directml", Field::Bool), ("battery", Field::Bool), ("on", Field::Bool), ("paused", Field::Bool), ("fell_back", Field::Bool), ("all_works", Field::Bool), ("new_works", Field::Bool),
    ("how", Field::Id), ("tool", Field::Id), ("device", Field::Id), ("result", Field::Id), ("cat", Field::Id), ("what", Field::Id), ("screen", Field::Id), ("step", Field::Id),
    ("pane", Field::Id), ("scope", Field::Id), ("stage", Field::Id), ("kind", Field::Id), ("to", Field::Id), ("lang", Field::Id), ("arch", Field::Id), ("backend", Field::Id),
    ("gpu_type", Field::Id), ("path", Field::Id), ("work", Field::Id), ("where", Field::Id), ("cmd", Field::Id), ("preset", Field::Id), ("model", Field::Id),
    ("os", Field::Text), ("cpu", Field::Text), ("gpu", Field::Text), ("driver", Field::Text), ("monitors", Field::Text),
    ("msg", Field::Scrub), ("bt", Field::Scrub),
    ("hist", Field::Hist),
];

pub fn open_router() -> Router<Arc<App>> {
    Router::new().route("/api/telemetry", post(take).layer(axum::extract::DefaultBodyLimit::max(MAX_BODY)))
}

pub fn router() -> Router<Arc<App>> {
    Router::new().route("/api/telemetry/summary", get(summary))
}

enum Msg {
    Lines(Vec<String>),
    #[cfg(test)]
    Flush(SyncSender<()>),
}

pub struct Telemetry {
    dir: PathBuf,
    tx: SyncSender<Msg>,
    /// Batches this minute, by who sends.
    sent: Mutex<HashMap<String, (u64, u32)>>,
    cache: Mutex<HashMap<u64, (u64, Arc<Value>)>>,
}

impl Telemetry {
    /// The writer started on its own thread, the files past their time deleted.
    pub fn new(state_dir: &Path) -> Telemetry {
        let dir = state_dir.join("telemetry");
        let (tx, rx) = sync_channel::<Msg>(256);
        let d = dir.clone();
        let started = std::thread::Builder::new().name("telemetry-writer".into()).spawn(move || {
            let _ = std::fs::create_dir_all(&d);
            let mut day = 0;
            while let Ok(m) = rx.recv() {
                let now = now_ms();
                if now / DAY_MS != day {
                    day = now / DAY_MS;
                    purge(&d, now);
                }
                match m {
                    Msg::Lines(lines) => {
                        if let Err(e) = append(&d, now, &lines) {
                            tracing::warn!("telemetry: writing failed: {e}");
                        }
                    }
                    #[cfg(test)]
                    Msg::Flush(done) => {
                        let _ = done.send(());
                    }
                }
            }
        });
        if let Err(e) = started {
            tracing::warn!("telemetry: the writer did not start: {e}");
        }
        Telemetry { dir, tx, sent: Mutex::default(), cache: Mutex::default() }
    }

    /// Whether `who` may send another batch this minute.
    fn allow(&self, who: &str, now: u64) -> bool {
        let mut m = self.sent.lock().unwrap_or_else(|e| e.into_inner());
        if m.len() > 10_000 {
            m.retain(|_, (at, _)| now / 60_000 == *at);
        }
        let e = m.entry(who.to_string()).or_insert((now / 60_000, 0));
        if e.0 != now / 60_000 {
            *e = (now / 60_000, 0);
        }
        e.1 += 1;
        e.1 <= MAX_PER_MINUTE
    }

    #[cfg(test)]
    fn flush(&self) {
        let (tx, rx) = sync_channel(1);
        self.tx.send(Msg::Flush(tx)).unwrap();
        rx.recv().unwrap();
    }
}

fn day_file(dir: &Path, ms: u64) -> PathBuf {
    dir.join(format!("{}.jsonl", day_name(ms)))
}

fn append(dir: &Path, now: u64, lines: &[String]) -> std::io::Result<()> {
    let path = day_file(dir, now);
    if std::fs::metadata(&path).is_ok_and(|m| m.len() > MAX_DAY_FILE) {
        return Ok(());
    }
    let mut out = String::with_capacity(lines.iter().map(|l| l.len() + 1).sum());
    for l in lines {
        out.push_str(l);
        out.push('\n');
    }
    std::fs::OpenOptions::new().create(true).append(true).open(path)?.write_all(out.as_bytes())
}

/// The days' files older than [`KEEP_DAYS`] deleted.
fn purge(dir: &Path, now: u64) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let oldest = day_name(now.saturating_sub(KEEP_DAYS * DAY_MS));
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if name.strip_suffix(".jsonl").is_some_and(|d| d.len() == 10 && d < oldest.as_str()) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// `2026-11-05` of a time, in UTC.
fn day_name(ms: u64) -> String {
    let z = (ms / DAY_MS) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    format!("{:04}-{m:02}-{d:02}", yoe + era * 400 + i64::from(m <= 2))
}

// ---- taking a batch

/// Who sends: the account of a session, a GPU worker's token or the password (no account).
fn caller(app: &App, h: &HeaderMap) -> Result<Caller, ApiError> {
    let open = app.token.is_empty() && !app.capibara.configured();
    if open || (!app.token.is_empty() && cookie(h, "capikoma").is_some_and(|v| ct_eq(v.as_bytes(), app.token.as_bytes()))) {
        return Ok(Caller::NoAccount);
    }
    if let Some(u) = session_user(app, h) {
        return Ok(Caller::Account(u.id));
    }
    if let Some(t) = h.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")) {
        if app.gpu.check_token(t.trim()).is_some() {
            return Ok(Caller::NoAccount);
        }
        return Err(err(StatusCode::UNAUTHORIZED, "token de GPU inválido o revocado"));
    }
    Err(err(StatusCode::UNAUTHORIZED, "login required"))
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Caller {
    Account(u64),
    /// The event's own `a`, if it says one.
    NoAccount,
}

async fn take(State(app): S, h: HeaderMap, body: Bytes) -> R {
    let from = caller(&app, &h)?;
    let gz = h.get(header::CONTENT_ENCODING).and_then(|v| v.to_str().ok()).is_some_and(|v| v.eq_ignore_ascii_case("gzip"));
    let now = now_ms();
    let lines = tokio::task::spawn_blocking(move || read_batch(&body, gz, from, now))
        .await
        .map_err(|_| err(StatusCode::INTERNAL_SERVER_ERROR, "no se pudo leer"))?
        .map_err(|(c, m)| err(c, m))?;
    let who = match from {
        Caller::Account(id) => format!("a{id}"),
        Caller::NoAccount => format!("i{}", lines.install),
    };
    if !app.telemetry.allow(&who, now) {
        return Err(err(StatusCode::TOO_MANY_REQUESTS, "demasiados envíos"));
    }
    let kept = lines.lines.len();
    if kept > 0 && app.telemetry.tx.try_send(Msg::Lines(lines.lines)).is_err() {
        return Err(err(StatusCode::SERVICE_UNAVAILABLE, "ocupado"));
    }
    Ok(Json(json!({"ok": true, "kept": kept})))
}

struct Batch {
    install: String,
    lines: Vec<String>,
}

fn read_batch(body: &[u8], gz: bool, from: Caller, now: u64) -> Result<Batch, (StatusCode, &'static str)> {
    let mut opened = vec![];
    let text: &[u8] = if gz {
        flate2::read::GzDecoder::new(body).take(MAX_JSON as u64 + 1).read_to_end(&mut opened).map_err(|_| (StatusCode::BAD_REQUEST, "gzip inválido"))?;
        &opened
    } else {
        body
    };
    if text.len() > MAX_JSON {
        return Err((StatusCode::PAYLOAD_TOO_LARGE, "demasiado grande"));
    }
    let v: Value = serde_json::from_slice(text).map_err(|_| (StatusCode::BAD_REQUEST, "no es JSON"))?;
    let lines = batch_lines(&v, from, now)?;
    Ok(Batch { install: v["install"].as_str().unwrap_or_default().to_string(), lines })
}

fn hex_id(s: &str) -> bool {
    (8..=40).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// A batch's events as the lines kept: its install, session and version on each, the fields known, the account as the
/// caller is (an event stamped with another account than the session's is not this caller's to tell).
fn batch_lines(v: &Value, from: Caller, now: u64) -> Result<Vec<String>, (StatusCode, &'static str)> {
    let bad = |m| (StatusCode::BAD_REQUEST, m);
    let install = v["install"].as_str().filter(|s| hex_id(s)).ok_or_else(|| bad("install"))?;
    let session = v["session"].as_str().filter(|s| hex_id(s)).ok_or_else(|| bad("session"))?;
    let app = v["app"].as_str().filter(|s| id_ok(s) && s.len() <= 32).ok_or_else(|| bad("app"))?;
    // (only this word: a version without channels, or anything else, is Estable)
    let experimental = v["channel"].as_str() == Some("experimental");
    let events = v["events"].as_array().ok_or_else(|| bad("events"))?;
    if events.len() > MAX_EVENTS {
        return Err((StatusCode::PAYLOAD_TOO_LARGE, "demasiados eventos"));
    }
    let mut lines = Vec::with_capacity(events.len());
    for e in events {
        let Some(k) = e["k"].as_str().filter(|k| KINDS.contains(k)) else { continue };
        let Some(t) = e["t"].as_u64() else { continue };
        let said = e["a"].as_u64();
        let account = match (from, said) {
            (Caller::Account(me), Some(a)) if a != me => continue,
            (Caller::Account(me), _) => Some(me),
            (Caller::NoAccount, a) => a,
        };
        let mut line = Map::new();
        // (a clock ahead doesn't put an event in the future)
        line.insert("t".into(), json!(t.min(now)));
        line.insert("rcv".into(), json!(now));
        line.insert("install".into(), json!(install));
        line.insert("session".into(), json!(session));
        line.insert("app".into(), json!(app));
        if experimental {
            line.insert("channel".into(), json!("experimental"));
        }
        if let Some(a) = account {
            line.insert("a".into(), json!(a));
        }
        line.insert("k".into(), json!(k));
        for (name, kind) in FIELDS {
            if let Some(val) = e.get(*name).and_then(|x| clean_field(x, *kind)) {
                line.insert((*name).into(), val);
            }
        }
        lines.push(Value::Object(line).to_string());
    }
    Ok(lines)
}

fn id_ok(s: &str) -> bool {
    !s.is_empty() && s.len() <= 80 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b".:_+-".contains(&b))
}

fn clean_field(v: &Value, kind: Field) -> Option<Value> {
    match kind {
        Field::Num => v.as_f64().filter(|n| n.is_finite()).map(|_| v.clone()),
        Field::Bool => v.as_bool().map(Value::Bool),
        Field::Id => v.as_str().filter(|s| id_ok(s)).map(|s| json!(s)),
        Field::Text => v.as_str().filter(|s| s.len() <= 200 && !s.contains(['/', '\\', '@'])).map(|s| json!(s)),
        Field::Scrub => v.as_str().map(|s| json!(scrub(s))),
        Field::Hist => {
            let a = v.as_array().filter(|a| a.len() <= 128)?;
            a.iter().all(|p| p.as_array().is_some_and(|x| x.len() == 2 && x.iter().all(Value::is_u64))).then(|| v.clone())
        }
    }
}

/// A panic's words without what could be a person's: paths and addresses go, whatever the app sent.
fn scrub(s: &str) -> String {
    let mut out = String::new();
    for (i, line) in s.lines().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let words: Vec<&str> = line.split(' ').map(|w| if w.contains(['/', '\\', '@']) { "(oculto)" } else { w }).collect();
        out.push_str(&words.join(" "));
        if out.len() > 4000 {
            break;
        }
    }
    out.chars().take(4000).collect()
}

// ---- the summary

#[derive(Deserialize)]
struct Days {
    days: Option<u64>,
}

async fn summary(State(app): S, admin: Admin, Query(q): Query<Days>) -> R {
    if !admin.0 {
        return Err(err(StatusCode::FORBIDDEN, "Solo los operadores de Capikoma ven la telemetría."));
    }
    let days = q.days.unwrap_or(30).clamp(1, KEEP_DAYS);
    let now = now_ms();
    if let Some((at, v)) = app.telemetry.cache.lock().unwrap_or_else(|e| e.into_inner()).get(&days) {
        if now.saturating_sub(*at) < CACHE_MS {
            return Ok(Json(v.as_ref().clone()));
        }
    }
    let names: HashMap<u64, String> = app.accounts.list().into_iter().map(|u| (u.id, u.handle())).collect();
    let dir = app.telemetry.dir.clone();
    let v = tokio::task::spawn_blocking(move || Arc::new(summarize(read_days(&dir, now, days.max(30)), now, days, &names)))
        .await
        .map_err(|_| err(StatusCode::INTERNAL_SERVER_ERROR, "no se pudo leer"))?;
    app.telemetry.cache.lock().unwrap_or_else(|e| e.into_inner()).insert(days, (now, v.clone()));
    Ok(Json(v.as_ref().clone()))
}

/// Every event of the last `days` days, read file by file.
fn read_days(dir: &Path, now: u64, days: u64) -> impl Iterator<Item = Value> {
    let files: Vec<PathBuf> = (0..=days).rev().map(|d| day_file(dir, now.saturating_sub(d * DAY_MS))).collect();
    files.into_iter().flat_map(|f| {
        let lines = std::fs::File::open(f).ok().map(|f| std::io::BufReader::new(f).lines());
        lines.into_iter().flatten().map_while(Result::ok).filter_map(|l| serde_json::from_str::<Value>(&l).ok())
    })
}

/// The share at `q` of what is sorted, by nearest rank.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (q * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v
}

/// A frame histogram's bucket in ms (its middle): the app's buckets are 4 per power of two from 64 µs.
fn bucket_ms(i: u64) -> f64 {
    let (octave, sub) = (6 + i / 4, (i % 4) as f64);
    2f64.powi(octave as i32) * (1.0 + (sub + 0.5) / 4.0) / 1000.0
}

fn hist_add(into: &mut BTreeMap<u64, u64>, h: &Value) {
    for p in h.as_array().into_iter().flatten() {
        if let (Some(b), Some(n)) = (p[0].as_u64(), p[1].as_u64()) {
            *into.entry(b).or_default() += n;
        }
    }
}

fn hist_q(h: &BTreeMap<u64, u64>, q: f64) -> f64 {
    let total: u64 = h.values().sum();
    let rank = (q * total as f64).ceil() as u64;
    let mut seen = 0;
    for (b, n) in h {
        seen += n;
        if seen >= rank {
            return round2(bucket_ms(*b));
        }
    }
    0.0
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// A tool's times and how it ended, per (tool, device).
#[derive(Default)]
struct Runs {
    secs: Vec<f64>,
    n: u64,
    failed: u64,
    cancelled: u64,
}

impl Runs {
    fn add(&mut self, e: &Value) {
        self.n += 1;
        match e["result"].as_str() {
            Some("failed") => self.failed += 1,
            Some("cancelled") => self.cancelled += 1,
            _ => {}
        }
        if let Some(s) = e["secs"].as_f64() {
            self.secs.push(s);
        }
    }

    fn row(self, mut base: Map<String, Value>) -> Value {
        let s = sorted(self.secs);
        base.insert("count".into(), json!(self.n));
        base.insert("p50".into(), json!(round2(percentile(&s, 0.5))));
        base.insert("p95".into(), json!(round2(percentile(&s, 0.95))));
        base.insert("failed".into(), json!(self.failed));
        base.insert("cancelled".into(), json!(self.cancelled));
        base.insert("fail_share".into(), json!(round2(self.failed as f64 / self.n.max(1) as f64)));
        Value::Object(base)
    }
}

#[derive(Default)]
struct Session {
    install: String,
    account: Option<u64>,
    app: String,
    opened: u64,
    last: u64,
    secs: f64,
    focus: f64,
    active: f64,
    how: String,
    closed: bool,
    updated: bool,
}

fn s<'a>(e: &'a Value, k: &str) -> &'a str {
    e[k].as_str().unwrap_or_default()
}

/// "Windows 11 26100, Intel i7, RTX 3060, 32 GB": a PC in a few words.
fn equipo(pc: &Value) -> String {
    let mut parts = vec![];
    for k in ["os", "cpu", "gpu"] {
        if !s(pc, k).is_empty() {
            parts.push(s(pc, k).to_string());
        }
    }
    if let Some(m) = pc["ram_mb"].as_f64() {
        parts.push(format!("{} GB", (m / 1024.0).round()));
    }
    parts.join(", ")
}

/// The tables of Configuración › Telemetría from the events (oldest first). The last `days` days, the people active
/// from everything given.
fn summarize(events: impl Iterator<Item = Value>, now: u64, days: u64, names: &HashMap<u64, String>) -> Value {
    let since = now.saturating_sub(days * DAY_MS);
    let (mut per_day, mut active7, mut active30): (BTreeMap<String, (HashSet<String>, HashSet<String>)>, HashSet<String>, HashSet<String>) = Default::default();
    let mut active1 = HashSet::new();
    let mut sessions: HashMap<String, Session> = HashMap::new();
    let mut versions: BTreeMap<(String, bool), (HashSet<String>, HashSet<String>)> = BTreeMap::new();
    let mut pcs: HashMap<String, Value> = HashMap::new();
    let mut windows: HashMap<String, (u64, u64)> = HashMap::new();
    let mut account_of: HashMap<String, u64> = HashMap::new();
    let (mut tools, mut worker): (BTreeMap<(String, String), Runs>, BTreeMap<(String, String), Runs>) = Default::default();
    let mut picked: BTreeMap<String, (u64, f64)> = BTreeMap::new();
    let mut pages: BTreeMap<String, BTreeMap<&'static str, Vec<f64>>> = BTreeMap::new();
    let mut pages_failed: BTreeMap<String, u64> = BTreeMap::new();
    let mut steps: BTreeMap<String, (u64, f64)> = BTreeMap::new();
    let mut panes: BTreeMap<(String, bool), u64> = BTreeMap::new();
    let mut saves: BTreeMap<String, Runs> = BTreeMap::new();
    let mut frames: BTreeMap<(String, String), BTreeMap<u64, u64>> = BTreeMap::new();
    let mut memory: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut errors: BTreeMap<(String, String), (u64, u64)> = BTreeMap::new();
    let mut panics: BTreeMap<String, (u64, u64, String, String, u64)> = BTreeMap::new();
    let (mut off_n, mut off_secs) = (0u64, 0f64);
    let (mut server, mut server_n, mut server_failed): (BTreeMap<u64, u64>, u64, u64) = Default::default();
    let mut updates: BTreeMap<String, u64> = BTreeMap::new();
    let mut update_failed: BTreeMap<String, u64> = BTreeMap::new();
    let mut update_secs = vec![];
    let (mut model_n, mut model_failed, mut model_mbps) = (0u64, 0u64, vec![]);
    let (mut texts, mut ops_in, mut dropped) = (0f64, 0f64, 0f64);
    let (mut full_n, mut full_secs) = (0u64, 0f64);
    let mut startup: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut commands: BTreeMap<String, u64> = BTreeMap::new();
    let mut worker_state: HashMap<String, (String, bool, u64)> = HashMap::new();

    for e in events {
        let t = e["t"].as_u64().unwrap_or(0);
        let install = s(&e, "install").to_string();
        if let Some(a) = e["a"].as_u64() {
            account_of.insert(install.clone(), a);
        }
        // (signed out, the account last seen on that install; none yet: the install)
        let person = account_of.get(&install).map_or_else(|| format!("i{install}"), |a| format!("a{a}"));
        if t + 30 * DAY_MS >= now {
            active30.insert(person.clone());
        }
        if t + 7 * DAY_MS >= now {
            active7.insert(person.clone());
        }
        if t + DAY_MS >= now {
            active1.insert(person.clone());
        }
        if t < since {
            continue;
        }
        let (app, session, k) = (s(&e, "app").to_string(), s(&e, "session").to_string(), s(&e, "k").to_string());
        let day = per_day.entry(day_name(t)).or_default();
        day.0.insert(person);
        day.1.insert(session.clone());
        let experimental = s(&e, "channel") == "experimental";
        let v = versions.entry((app.clone(), experimental)).or_default();
        v.0.insert(install.clone());
        v.1.insert(session.clone());
        let se = sessions.entry(session).or_insert_with(|| Session { install: install.clone(), app: app.clone(), opened: t, ..Default::default() });
        se.account = e["a"].as_u64().or(se.account);
        se.last = se.last.max(t);
        let device = || s(&e, "device").to_string();
        match k.as_str() {
            "session_open" => {
                se.opened = t;
                se.how = s(&e, "how").to_string();
            }
            "updated" => se.updated = true,
            "session_beat" | "session_close" => {
                se.secs = se.secs.max(e["secs"].as_f64().unwrap_or(0.0));
                se.focus = se.focus.max(e["focus"].as_f64().unwrap_or(0.0));
                se.active = se.active.max(e["active"].as_f64().unwrap_or(0.0));
                se.closed |= k == "session_close";
                if let (Some(w), Some(h)) = (e["win_w"].as_u64().filter(|w| *w > 0), e["win_h"].as_u64()) {
                    windows.insert(install.clone(), (w, h));
                }
                if let Some(m) = e["rss_mb"].as_f64() {
                    memory.entry(app.clone()).or_default().push(m);
                }
                dropped += e["dropped"].as_f64().unwrap_or(0.0);
            }
            "start" => startup.entry(app.clone()).or_default().push(e["ms"].as_f64().unwrap_or(0.0)),
            "pc" => {
                pcs.insert(install.clone(), e.clone());
            }
            "tool" => {
                let p = picked.entry(s(&e, "tool").to_string()).or_default();
                p.0 += 1;
                p.1 += e["secs"].as_f64().unwrap_or(0.0);
            }
            "ai" => tools.entry((s(&e, "tool").to_string(), device())).or_default().add(&e),
            "task" => worker.entry((s(&e, "kind").to_string(), device())).or_default().add(&e),
            "job" => *commands.entry(s(&e, "cmd").to_string()).or_default() += 1,
            "full" => {
                full_n += 1;
                full_secs += e["secs"].as_f64().unwrap_or(0.0);
            }
            "counts" => {
                texts += e["texts"].as_f64().unwrap_or(0.0);
                ops_in += e["ops_in"].as_f64().unwrap_or(0.0);
            }
            "page_open" => {
                if s(&e, "result") == "failed" {
                    *pages_failed.entry(app.clone()).or_default() += 1;
                    *errors.entry(("page".into(), s(&e, "cat").to_string())).or_default() = {
                        let o = errors.get(&("page".to_string(), s(&e, "cat").to_string())).copied().unwrap_or_default();
                        (o.0 + 1, t)
                    };
                } else {
                    let p = pages.entry(app.clone()).or_default();
                    for f in ["picture", "live", "kit", "hits", "parts", "download", "fonts", "font_files", "decode", "build", "first", "final"] {
                        if let Some(x) = e[f].as_f64() {
                            p.entry(f).or_default().push(x);
                        }
                    }
                }
            }
            "step" => {
                let st = steps.entry(s(&e, "step").to_string()).or_default();
                st.0 += 1;
                st.1 += e["secs"].as_f64().unwrap_or(0.0);
            }
            "pane" => *panes.entry((s(&e, "pane").to_string(), e["on"].as_bool().unwrap_or(false))).or_default() += 1,
            "save" => saves.entry(s(&e, "what").to_string()).or_default().add(&e),
            "frames" => hist_add(frames.entry((s(&e, "screen").to_string(), app.clone())).or_default(), &e["hist"]),
            "error" | "view_failed" => {
                let c = errors.entry((if k == "error" { "shown" } else { "capishot" }.to_string(), s(&e, "cat").to_string())).or_default();
                c.0 += 1;
                c.1 = t;
            }
            "panic" => {
                let c = errors.entry(("panic".into(), s(&e, "where").to_string())).or_default();
                c.0 += 1;
                c.1 = t;
                let p = panics.entry(s(&e, "where").to_string()).or_default();
                p.0 += 1;
                p.1 = t;
                p.2 = s(&e, "msg").to_string();
                p.3 = app.clone();
                p.4 += u64::from(experimental);
            }
            "offline" => {
                off_n += 1;
                off_secs += e["secs"].as_f64().unwrap_or(0.0);
            }
            "net" => {
                hist_add(&mut server, &e["hist"]);
                server_n += e["n"].as_u64().unwrap_or(0);
                server_failed += e["failed"].as_u64().unwrap_or(0);
            }
            "update" => {
                *updates.entry(s(&e, "stage").to_string()).or_default() += 1;
                if s(&e, "stage") == "failed" {
                    *update_failed.entry(s(&e, "cat").to_string()).or_default() += 1;
                }
                if s(&e, "stage") == "downloaded" {
                    update_secs.extend(e["secs"].as_f64());
                }
            }
            "model" => {
                model_n += 1;
                model_failed += e["failed"].as_u64().unwrap_or(0);
                model_mbps.extend(e["mbps"].as_f64().filter(|m| *m > 0.0));
            }
            "worker" => {
                worker_state.insert(install.clone(), (s(&e, "scope").to_string(), e["paused"].as_bool().unwrap_or(false), t));
            }
            _ => {}
        }
    }

    let who = |a: Option<u64>| a.map_or_else(|| "Sin cuenta".to_string(), |id| names.get(&id).cloned().unwrap_or_else(|| format!("Cuenta {id}")));
    let mut recent: Vec<Session> = sessions.into_values().collect();
    let total_sessions = recent.len();
    recent.sort_by_key(|x| std::cmp::Reverse(x.opened));
    recent.truncate(100);
    let session_rows: Vec<Value> = recent
        .iter()
        .map(|x| {
            json!({"who": who(x.account), "install": x.install.chars().take(8).collect::<String>(), "opened": x.opened, "secs": x.secs.round(), "focus": x.focus.round(), "active": x.active.round(),
                   "version": x.app, "how": x.how, "closed": x.closed, "updated": x.updated, "equipo": pcs.get(&x.install).map(equipo).unwrap_or_default()})
        })
        .collect();
    let mut pc_rows: Vec<Value> = pcs
        .iter()
        .map(|(install, p)| {
            let mut r = p.as_object().cloned().unwrap_or_default();
            for gone in ["rcv", "session", "k", "a"] {
                r.remove(gone);
            }
            r.insert("who".into(), json!(who(account_of.get(install).copied())));
            r.insert("install".into(), json!(install.chars().take(8).collect::<String>()));
            r.insert("last".into(), p["t"].clone());
            if let Some((w, h)) = windows.get(install) {
                r.insert("window".into(), json!(format!("{w}x{h}")));
            }
            Value::Object(r)
        })
        .collect();
    pc_rows.sort_by_key(|r| std::cmp::Reverse(r["last"].as_u64().unwrap_or(0)));
    let runs = |m: BTreeMap<(String, String), Runs>, name: &str| {
        let mut rows: Vec<Value> = m
            .into_iter()
            .map(|((a, d), r)| {
                let mut b = Map::new();
                b.insert(name.to_string(), json!(a));
                b.insert("device".into(), json!(d));
                r.row(b)
            })
            .collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r["count"].as_u64().unwrap_or(0)));
        rows
    };
    let page_rows: Vec<Value> = pages
        .into_iter()
        .rev()
        .map(|(v, p)| {
            let mut r = Map::new();
            r.insert("version".into(), json!(v));
            r.insert("failed".into(), json!(pages_failed.get(&v).copied().unwrap_or(0)));
            r.insert("count".into(), json!(p.get("final").or(p.get("build")).map_or(0, Vec::len)));
            for (f, xs) in p {
                let xs = sorted(xs);
                r.insert(format!("{f}_p50"), json!(round2(percentile(&xs, 0.5))));
                r.insert(format!("{f}_p95"), json!(round2(percentile(&xs, 0.95))));
            }
            Value::Object(r)
        })
        .collect();
    let mut frame_rows: Vec<Value> = frames
        .into_iter()
        .map(|((screen, version), h)| json!({"screen": screen, "version": version, "frames": h.values().sum::<u64>(), "p50": hist_q(&h, 0.5), "p95": hist_q(&h, 0.95), "p99": hist_q(&h, 0.99)}))
        .collect();
    frame_rows.sort_by_key(|r| std::cmp::Reverse(r["frames"].as_u64().unwrap_or(0)));
    let mut error_rows: Vec<Value> = errors.into_iter().map(|((kind, cat), (n, last))| json!({"kind": kind, "category": cat, "count": n, "last": last})).collect();
    error_rows.sort_by_key(|r| std::cmp::Reverse(r["count"].as_u64().unwrap_or(0)));
    let top = |m: BTreeMap<String, (u64, f64)>, name: &str| {
        let mut rows: Vec<Value> = m.into_iter().map(|(a, (n, secs))| json!({name: a, "count": n, "secs": secs.round()})).collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r["secs"].as_u64().unwrap_or(0)));
        rows
    };
    let mut version_rows: Vec<Value> = versions
        .into_iter()
        .map(|((v, experimental), (i, s))| json!({"version": v, "channel": if experimental { "experimental" } else { "stable" }, "installs": i.len(), "sessions": s.len()}))
        .collect();
    version_rows.reverse();
    let update_sorted = sorted(update_secs);
    let mbps = sorted(model_mbps);
    let (mut w_on, mut w_paused, mut w_off) = (0, 0, 0);
    for (scope, paused, _) in worker_state.values() {
        match (scope.as_str(), paused) {
            ("off", _) => w_off += 1,
            (_, true) => w_paused += 1,
            _ => w_on += 1,
        }
    }
    json!({
        "days": days,
        "generated": now,
        "people": {
            "day": active1.len(), "week": active7.len(), "month": active30.len(),
            // (every day of the range, the empty ones too: a trend without gaps)
            "per_day": (0..days).rev().map(|ago| {
                let d = day_name(now.saturating_sub(ago * DAY_MS));
                let (p, s) = per_day.get(&d).map_or((0, 0), |(p, s)| (p.len(), s.len()));
                json!({"day": d, "people": p, "sessions": s})
            }).collect::<Vec<_>>(),
        },
        "session_count": total_sessions,
        "sessions": session_rows,
        "versions": version_rows,
        "pcs": pc_rows,
        "tools": runs(tools, "tool"),
        "picked": top(picked, "tool"),
        "commands": commands.into_iter().map(|(c, n)| json!({"cmd": c, "count": n})).collect::<Vec<_>>(),
        "capishot": {"opened": full_n, "secs": full_secs.round()},
        "activity": {"texts": texts, "ops_in": ops_in},
        "pages": page_rows,
        "steps": top(steps, "step"),
        "panes": panes.into_iter().map(|((p, on), n)| json!({"pane": p, "on": on, "count": n})).collect::<Vec<_>>(),
        "saves": saves.into_iter().map(|(w, r)| { let mut b = Map::new(); b.insert("what".into(), json!(w)); r.row(b) }).collect::<Vec<_>>(),
        "frames": frame_rows,
        "memory": memory.into_iter().map(|(v, m)| { let m = sorted(m); json!({"version": v, "p50": percentile(&m, 0.5), "max": m.last().copied().unwrap_or(0.0)}) }).collect::<Vec<_>>(),
        "startup": startup.into_iter().map(|(v, m)| { let m = sorted(m); json!({"version": v, "count": m.len(), "p50": round2(percentile(&m, 0.5)), "p95": round2(percentile(&m, 0.95))}) }).collect::<Vec<_>>(),
        "errors": error_rows,
        "panics": panics.into_iter().map(|(w, (n, last, msg, version, experimental))| json!({"where": w, "count": n, "last": last, "msg": msg, "version": version, "experimental": experimental})).collect::<Vec<_>>(),
        "offline": {"count": off_n, "secs": off_secs.round()},
        "server": {"count": server_n, "failed": server_failed, "p50": hist_q(&server, 0.5), "p95": hist_q(&server, 0.95)},
        "updates": {
            "checks": updates.get("check").copied().unwrap_or(0), "found": updates.get("found").copied().unwrap_or(0), "downloads": updates.get("download").copied().unwrap_or(0),
            "downloaded": updates.get("downloaded").copied().unwrap_or(0), "installs": updates.get("install").copied().unwrap_or(0), "failed": updates.get("failed").copied().unwrap_or(0),
            "failed_by": update_failed, "download_p50": round2(percentile(&update_sorted, 0.5)),
        },
        "models": {"downloads": model_n, "failed": model_failed, "mbps_p50": round2(percentile(&mbps, 0.5))},
        "worker": {"tasks": runs(worker, "kind"), "on": w_on, "paused": w_paused, "off": w_off},
        "dropped": dropped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tower::ServiceExt;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("capikoma-telemetry-{tag}-{}", crate::accounts::random_token()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn batch(events: Value) -> Value {
        json!({"install": "ab12cd34ab12cd34", "session": "00ff00ff00ff00ff", "app": "3.12.0", "events": events})
    }

    const NOW: u64 = 1_790_000_000_000;

    fn lines(v: &Value, from: Caller) -> Vec<Value> {
        batch_lines(v, from, NOW).unwrap().iter().map(|l| serde_json::from_str(l).unwrap()).collect()
    }

    #[test]
    fn an_export_is_one_line_of_numbers_and_the_apps_own_words() {
        let got = lines(&batch(json!([{"t": 1000, "k": "export", "kind": "png", "where": "zip", "result": "failed", "cat": "red", "n": 30.0, "ms": 1234.0, "path": "C:/Users/x/obra", "title": "Mi obra"}])), Caller::NoAccount);
        assert_eq!(got.len(), 1);
        for (k, v) in [("k", json!("export")), ("kind", json!("png")), ("where", json!("zip")), ("result", json!("failed")), ("cat", json!("red")), ("n", json!(30.0)), ("ms", json!(1234.0))] {
            assert_eq!(got[0][k], v, "{k}");
        }
        assert!(got[0].get("path").is_none() && got[0].get("title").is_none());
    }

    #[test]
    fn only_known_kinds_and_fields_are_kept_with_the_senders_account() {
        let got = lines(
            &batch(json!([
                {"t": 1000, "k": "tool", "tool": "brush", "secs": 3.5, "unknown": "nada", "email": "x@y.com", "a": 7},
                {"t": 1000, "k": "invented"},
                {"k": "tool"},
                {"t": NOW + 999_999, "k": "tool", "tool": "C:\\Users\\rei\\a.psd", "secs": "no"},
            ])),
            Caller::Account(7),
        );
        assert_eq!(got.len(), 2);
        assert_eq!(got[0]["a"], 7);
        assert_eq!(got[0]["tool"], "brush");
        assert_eq!(got[0]["install"], "ab12cd34ab12cd34");
        assert!(got[0].get("unknown").is_none() && got[0].get("email").is_none());
        // a clock ahead, a path where a name goes, a number that isn't
        assert_eq!(got[1]["t"], NOW);
        assert!(got[1].get("tool").is_none() && got[1].get("secs").is_none());
    }

    #[test]
    fn an_event_of_another_account_is_not_the_sessions_to_tell() {
        let v = batch(json!([{"t": 1, "k": "tool", "a": 9}, {"t": 2, "k": "tool"}]));
        let got = lines(&v, Caller::Account(7));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0]["a"], 7);
        // a worker's token has no account of its own: the event's stands
        assert_eq!(lines(&v, Caller::NoAccount)[0]["a"], 9);
    }

    #[test]
    fn the_shape_is_checked() {
        for v in [json!({}), json!({"install": "x", "session": "00ff00ff", "app": "1", "events": []}), json!({"install": "ab12cd34", "session": "00ff00ff", "app": "a/b", "events": []}), json!({"install": "ab12cd34", "session": "00ff00ff", "app": "1"})] {
            assert_eq!(batch_lines(&v, Caller::NoAccount, NOW).unwrap_err().0, StatusCode::BAD_REQUEST, "{v}");
        }
        let many: Vec<Value> = (0..=MAX_EVENTS).map(|_| json!({"t": 1, "k": "tool"})).collect();
        assert_eq!(batch_lines(&batch(json!(many)), Caller::NoAccount, NOW).unwrap_err().0, StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[test]
    fn the_channel_comes_with_the_version_and_only_that_word() {
        let with = |c: Value| {
            let mut v = batch(json!([{"t": 1, "k": "tool"}]));
            v["channel"] = c;
            lines(&v, Caller::NoAccount).remove(0)
        };
        assert_eq!(with(json!("experimental"))["channel"], "experimental");
        // (Estable, what an older app sends, anything else: nothing kept, Estable when counted)
        for c in [json!("stable"), json!("otro"), json!(7), Value::Null] {
            assert!(with(c).get("channel").is_none());
        }
    }

    #[test]
    fn versions_and_panics_tell_the_channels_apart() {
        let open = |install: &str, session: &str, channel: Option<&str>| {
            let mut e = ev(10, "session_open", install, session, None, json!({"how": "x"}));
            if let Some(c) = channel {
                e["channel"] = json!(c);
            }
            e
        };
        let panic = |channel: Option<&str>| {
            let mut e = ev(20, "panic", "ab12cd34ab12cd34", "00ff00ff00ff00ff", None, json!({"where": "editor.rs:12", "msg": "no"}));
            if let Some(c) = channel {
                e["channel"] = json!(c);
            }
            e
        };
        let v = summarize(vec![open("ab12cd34ab12cd34", "00ff00ff00ff00ff", Some("experimental")), open("cd34ab12cd34ab12", "11ff00ff00ff00ff", None), panic(Some("experimental")), panic(Some("experimental")), panic(None)].into_iter(), 1000, 7, &HashMap::new());
        let rows = v["versions"].as_array().unwrap();
        let of = |c: &str| rows.iter().find(|r| r["channel"] == c).unwrap_or_else(|| panic!("{c}: {rows:?}")).clone();
        assert_eq!(of("experimental")["installs"], 1);
        assert_eq!(of("stable")["installs"], 2, "a line with no channel is Estable");
        assert_eq!((v["panics"][0]["count"].as_u64(), v["panics"][0]["experimental"].as_u64()), (Some(3), Some(2)));
    }

    #[test]
    fn a_big_gzip_is_refused_after_the_limit() {
        use std::io::Write;
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        gz.write_all(&vec![b' '; MAX_JSON + 10]).unwrap();
        let body = gz.finish().unwrap();
        assert!(body.len() < MAX_BODY, "it fits the body's limit");
        assert_eq!(read_batch(&body, true, Caller::NoAccount, NOW).err().unwrap().0, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(read_batch(b"not gzip", true, Caller::NoAccount, NOW).err().unwrap().0, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn panics_lose_what_could_be_a_persons() {
        let m = scrub("no se pudo abrir C:\\Users\\rei\\raw.psd ni /home/rei/x ni rei@x.com\nsegunda linea");
        assert_eq!(m, "no se pudo abrir (oculto) ni (oculto) ni (oculto)\nsegunda linea");
        assert!(clean_field(&json!("Intel i7 C:\\x"), Field::Text).is_none());
        assert_eq!(scrub(&"x".repeat(9000)).len(), 4000);
    }

    #[test]
    fn the_limit_is_per_sender_and_minute() {
        let t = Telemetry::new(&tmp("limit"));
        for _ in 0..MAX_PER_MINUTE {
            assert!(t.allow("a1", NOW));
        }
        assert!(!t.allow("a1", NOW));
        assert!(t.allow("a2", NOW), "someone else still may");
        assert!(t.allow("a1", NOW + 60_000), "a minute later it may again");
    }

    #[test]
    fn the_days_files_past_their_time_go() {
        let dir = tmp("purge");
        let old = day_file(&dir, NOW - (KEEP_DAYS + 1) * DAY_MS);
        let kept = day_file(&dir, NOW - KEEP_DAYS * DAY_MS);
        let other = dir.join("otra-cosa.txt");
        for f in [&old, &kept, &other] {
            std::fs::write(f, "x").unwrap();
        }
        purge(&dir, NOW);
        assert!(!old.exists() && kept.exists() && other.exists());
    }

    #[test]
    fn day_names_are_the_calendars() {
        assert_eq!(day_name(0), "1970-01-01");
        assert_eq!(day_name(951_782_400_000), "2000-02-29");
        assert_eq!(day_name(1_793_836_800_000), "2026-11-05");
    }

    #[test]
    fn the_writer_appends_one_file_per_day() {
        let dir = tmp("writer");
        let t = Telemetry::new(&dir);
        t.tx.send(Msg::Lines(vec!["{\"k\":\"a\"}".into(), "{\"k\":\"b\"}".into()])).unwrap();
        t.tx.send(Msg::Lines(vec!["{\"k\":\"c\"}".into()])).unwrap();
        t.flush();
        let text = std::fs::read_to_string(day_file(&dir.join("telemetry"), now_ms())).unwrap();
        assert_eq!(text.lines().count(), 3);
    }

    fn ev(t: u64, k: &str, install: &str, session: &str, a: Option<u64>, more: Value) -> Value {
        let mut e = json!({"t": t, "k": k, "install": install, "session": session, "app": "3.12.0"});
        if let Some(a) = a {
            e["a"] = json!(a);
        }
        for (k, v) in more.as_object().unwrap() {
            e[k] = v.clone();
        }
        e
    }

    #[test]
    fn the_summarys_maths() {
        let now = NOW;
        let ago = |d: u64| now - d * DAY_MS;
        let names = HashMap::from([(1u64, "rei".to_string())]);
        let (i, j, l) = ("aaaaaaaa", "bbbbbbbb", "cccccccc");
        let mut es = vec![
            // outside the 7 days asked: the month's count only
            ev(ago(20), "session_open", j, "s0", Some(2), json!({"how": "normal"})),
            ev(ago(1), "session_open", i, "s1", Some(1), json!({"how": "autostart"})),
            ev(ago(1) + 1, "pc", i, "s1", Some(1), json!({"os": "Windows 11", "cpu": "Intel", "gpu": "RTX 3060", "ram_mb": 32768})),
            ev(ago(1) + 5, "session_beat", i, "s1", Some(1), json!({"secs": 100, "focus": 70, "active": 50, "rss_mb": 900})),
            ev(ago(1) + 9, "session_close", i, "s1", Some(1), json!({"secs": 120, "focus": 80, "active": 60, "rss_mb": 1000})),
            ev(now - 1000, "session_open", i, "s2", None, json!({"how": "normal"})),
            ev(now - 100, "session_open", l, "s3", None, json!({"how": "link"})),
            ev(now - 900, "frames", i, "s2", None, json!({"screen": "page", "hist": [[40, 90], [44, 9], [52, 1]]})),
            ev(now - 800, "panic", i, "s2", None, json!({"where": "editor.rs:12", "msg": "boom"})),
            ev(now - 700, "error", i, "s2", None, json!({"cat": "red"})),
            ev(now - 690, "error", i, "s2", None, json!({"cat": "red"})),
            ev(now - 600, "update", i, "s2", None, json!({"stage": "check"})),
            ev(now - 600, "update", i, "s2", None, json!({"stage": "failed", "cat": "red"})),
            ev(now - 500, "page_open", i, "s2", None, json!({"download": 100, "decode": 10, "build": 20, "first": 30, "final": 40})),
            ev(now - 400, "page_open", i, "s2", None, json!({"download": 300, "decode": 30, "build": 40, "first": 50, "final": 60})),
            ev(now - 300, "page_open", i, "s2", None, json!({"result": "failed", "cat": "imagen"})),
        ];
        // 20 removals on DirectML: 1..=20 s, 2 failed; 1 on the CPU
        for n in 1..=20 {
            es.push(ev(now - 200, "ai", i, "s2", None, json!({"tool": "removeAi", "device": "directml", "secs": n, "result": if n <= 2 { "failed" } else { "ok" }})));
        }
        es.push(ev(now - 200, "ai", i, "s2", None, json!({"tool": "removeAi", "device": "cpu", "secs": 40, "result": "cancelled"})));
        let v = summarize(es.into_iter(), now, 7, &names);
        assert_eq!(v["people"]["week"], 2, "the account (signed out too), and the install that never had one");
        assert_eq!(v["people"]["month"], 3);
        assert_eq!(v["people"]["day"], 2);
        let per_day = v["people"]["per_day"].as_array().unwrap();
        assert_eq!(per_day.len(), 7, "every day of the range");
        assert_eq!(per_day.iter().filter(|d| d["people"].as_u64() > Some(0)).count(), 2);
        assert_eq!(v["session_count"], 3);
        let s0 = &v["sessions"][0];
        assert_eq!(s0["how"], "link");
        let s1 = &v["sessions"][2];
        assert_eq!(s1["who"], "rei");
        assert_eq!((s1["secs"].as_f64(), s1["focus"].as_f64(), s1["closed"].as_bool()), (Some(120.0), Some(80.0), Some(true)));
        assert_eq!(s1["equipo"], "Windows 11, Intel, RTX 3060, 32 GB");
        assert_eq!(v["pcs"][0]["who"], "rei");
        let t = &v["tools"][0];
        assert_eq!((t["tool"].as_str(), t["device"].as_str(), t["count"].as_u64(), t["failed"].as_u64()), (Some("removeAi"), Some("directml"), Some(20), Some(2)));
        assert_eq!((t["p50"].as_f64(), t["p95"].as_f64(), t["fail_share"].as_f64()), (Some(10.0), Some(19.0), Some(0.1)));
        assert_eq!(v["tools"][1]["cancelled"], 1);
        let p = &v["pages"][0];
        assert_eq!((p["count"].as_u64(), p["failed"].as_u64(), p["final_p50"].as_f64(), p["final_p95"].as_f64()), (Some(2), Some(1), Some(40.0), Some(60.0)));
        let f = &v["frames"][0];
        assert_eq!(f["frames"], 100);
        assert_eq!(f["p50"].as_f64(), Some(round2(bucket_ms(40))));
        assert_eq!(f["p95"].as_f64(), Some(round2(bucket_ms(44))));
        assert_eq!(f["p99"].as_f64(), Some(round2(bucket_ms(44))));
        assert_eq!(v["updates"]["checks"], 1);
        assert_eq!(v["updates"]["failed_by"]["red"], 1);
        assert_eq!(v["panics"][0]["where"], "editor.rs:12");
        assert_eq!(v["errors"].as_array().unwrap().iter().find(|e| e["category"] == "red").unwrap()["count"], 2);
        assert_eq!(v["memory"][0]["max"].as_f64(), Some(1000.0));
    }

    #[test]
    fn an_empty_summary_has_every_table() {
        let v = summarize(std::iter::empty(), NOW, 30, &HashMap::new());
        assert_eq!(v["people"]["week"], 0);
        for k in ["sessions", "pcs", "tools", "pages", "frames", "errors"] {
            assert_eq!(v[k].as_array().map(Vec::len), Some(0), "{k}");
        }
    }

    fn test_app(dir: &Path) -> Arc<App> {
        let cfg = Arc::new(crate::config::Config { root: dir.to_path_buf(), base_path: String::new(), release_manifest: "http://127.0.0.1:9/latest.json".into(), ..Default::default() });
        std::fs::create_dir_all(cfg.state_dir()).unwrap();
        let (events, _) = tokio::sync::broadcast::channel(16);
        let queue = crate::jobs::Queue::new(cfg.clone(), events.clone());
        let warm = crate::warm::Warmer::new(cfg.clone(), queue.clone());
        Arc::new(App {
            cfg: cfg.clone(),
            store: Arc::new(crate::store::Store::new(dir.to_path_buf())),
            queue,
            warm,
            fontfind: crate::fontfind::FontFind::new(cfg.clone()),
            events,
            token: String::new(),
            accounts: Arc::new(crate::accounts::Accounts::here()),
            credits: Arc::new(crate::credits::Credits::here()),
            gpu: Arc::new(crate::gpu::Gpu::new(&cfg.state_dir())),
            agent_tokens: Arc::new(crate::agentapi::Tokens::here(Default::default())),
            landing: Arc::new(crate::landing::Landing::new(&cfg.release_manifest)),
            telemetry: Arc::new(Telemetry::new(&cfg.state_dir())),
            capibara: Arc::new(crate::capibara::Capibara::new(&cfg.root, &cfg.state_dir(), crate::groups::Groups::here_only(), crate::capibara::Links::here_only())),
            bucket: None,
            publish: Default::default(),
        })
    }

    #[tokio::test]
    async fn the_routes_say_who_may() {
        use axum::body::Body;
        use axum::http::{Method, Request};
        let dir = tmp("routes");
        let app = test_app(&dir);
        use crate::capibara::testing::{close_server, person, scan};
        close_server(&dir);
        std::fs::write(dir.join(".capibara_service"), format!("{}CAPIKOMA_OPERATORS=1\n", std::fs::read_to_string(dir.join(".capibara_service")).unwrap())).unwrap();
        let operator = person(&app, 1, "op", vec![scan(1)]);
        let member = person(&app, 2, "m", vec![scan(1)]);
        let waiting = person(&app, 3, "w", vec![]);
        let (_, gpu_token) = app.gpu.new_token("PC", "m", None).unwrap();
        let r = crate::api::router(app.clone());
        let call = |m: Method, path: &str, auth: (&'static str, String), body: Vec<u8>, gz: bool| {
            let mut b = Request::builder().method(m).uri(path).header(auth.0, auth.1).header(header::CONTENT_TYPE, "application/json");
            if gz {
                b = b.header(header::CONTENT_ENCODING, "gzip");
            }
            r.clone().oneshot(b.body(Body::from(body)).unwrap())
        };
        let cookie = |s: &crate::capibara::testing::Person| ("cookie", format!("vs_session={}", s.session));
        let body = batch(json!([{"t": now_ms() - 5, "k": "session_open", "how": "normal"}])).to_string().into_bytes();
        // a session of any standing, a worker's token; no one else
        for who in [cookie(&operator), cookie(&member), cookie(&waiting), ("authorization", format!("Bearer {gpu_token}"))] {
            let res = call(Method::POST, "/api/telemetry", who.clone(), body.clone(), false).await.unwrap();
            assert_eq!(res.status(), StatusCode::OK, "{}", who.0);
        }
        assert_eq!(call(Method::POST, "/api/telemetry", ("x-none", "1".into()), body.clone(), false).await.unwrap().status(), StatusCode::UNAUTHORIZED);
        assert_eq!(call(Method::POST, "/api/telemetry", ("authorization", "Bearer no".into()), body.clone(), false).await.unwrap().status(), StatusCode::UNAUTHORIZED);
        assert_eq!(call(Method::POST, "/api/telemetry", cookie(&operator), vec![b' '; MAX_BODY + 1], false).await.unwrap().status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(call(Method::POST, "/api/telemetry", cookie(&operator), b"[]".to_vec(), false).await.unwrap().status(), StatusCode::BAD_REQUEST);
        // gzip goes
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        gz.write_all(&body).unwrap();
        assert_eq!(call(Method::POST, "/api/telemetry", cookie(&member), gz.finish().unwrap(), true).await.unwrap().status(), StatusCode::OK);
        app.telemetry.flush();
        // the summary: operators only
        for who in [cookie(&member), cookie(&waiting), ("authorization", format!("Bearer {gpu_token}"))] {
            assert_eq!(call(Method::GET, "/api/telemetry/summary", who.clone(), vec![], false).await.unwrap().status(), StatusCode::FORBIDDEN, "{}", who.0);
        }
        assert_eq!(call(Method::GET, "/api/telemetry/summary", ("x-none", "1".into()), vec![], false).await.unwrap().status(), StatusCode::UNAUTHORIZED);
        let res = call(Method::GET, "/api/telemetry/summary?days=7", cookie(&operator), vec![], false).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let v: Value = serde_json::from_slice(&axum::body::to_bytes(res.into_body(), 1 << 20).await.unwrap()).unwrap();
        assert_eq!(v["days"], 7);
        assert!(v["session_count"].as_u64().unwrap() >= 1);
        assert!(v["people"]["week"].as_u64().unwrap() >= 3, "the owner, the member and the waitlist: {}", v["people"]);
        // what is kept never has an address's or a cookie's trace
        let kept = std::fs::read_to_string(day_file(&app.cfg.state_dir().join("telemetry"), now_ms())).unwrap();
        assert!(!kept.contains("vs_session") && !kept.contains("@x.com") && !kept.contains("127.0.0.1"));
    }

    #[test]
    fn a_full_writer_says_so_at_once() {
        let dir = tmp("full");
        let t = Telemetry::new(&dir);
        let start = std::time::Instant::now();
        for _ in 0..1000 {
            let _ = t.tx.try_send(Msg::Lines(vec!["{}".into()]));
        }
        assert!(start.elapsed() < std::time::Duration::from_secs(1));
    }
}
