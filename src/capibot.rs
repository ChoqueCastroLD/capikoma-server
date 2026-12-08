//! Capibot: Capikoma's own agent, run on this server for whoever has no agent of their own, paid from the work's scan's
//! Capikoma balance. To the rest of the system it is an outside agent like any other: a token of the agent API minted
//! for one run (its work and chapter only, revoked when the run ends), the same routes, so it shows wherever outside
//! agents show (presence, the page's agent activity, Trabajos, comments) under its own name. Its brain is a harness
//! (pipeline/psd/capibot.py): one DeepSeek loop whose only tools are the agent API's operations, plus a few web
//! searches for the translation; no shell, no files, no other process.
//!
//! One Capibot per scan at a time: whoever asks while it works sees what it is on, who asked and since when, and may
//! stop that to use it on something else. At most `MAX_RUNNING` on the server at once (memory); a run beyond waits in
//! line and says so. A run stops by itself when it's done, at its spending cap, at a zero balance, or when stopped,
//! and says which. Runs live in memory and are kept on disk as they change: a restart ends the ones it cut, plainly
//! (`sweep`: stopped by a restart, what each finished and the pages left, for «Seguir con las que faltan»).
//!
//! A run is a conversation too (chat.rs): what Capibot says as it works, its questions, and what the people of the scan
//! type, which reaches the harness between its turns (a line on its stdin) as the person's words. Everything a run
//! changes goes to the screens over the events stream (Event::Capibot): its spending on every charged call, its page,
//! its end, each message. Before it starts, the pages' own state says what it would do on them (`chat::plan`); a run
//! with nothing to do there is refused unless it's the cheap review the person chose.

pub mod chat;
pub mod memory;

use crate::api::{err, pay, Access, ApiError, Who};
use crate::store::now_ms;
use crate::App;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::Json;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex, OnceLock};

type S = State<Arc<App>>;
type R = Result<Json<Value>, ApiError>;

pub const NAME: &str = "Capibot";
/// Runs at once on the server: each holds a harness and the pages' jobs it starts (memory).
pub const MAX_RUNNING: usize = 6;
/// What a run costs us (US$), for the estimate: a start, and each page in Rápido and in Máxima calidad (bench runs,
/// DeepSeek V4.1 Flash, las notas del equipo: Rápido about US$0.022 a page, Máxima calidad about US$0.05 a page cleaning
/// art, US$0.012 a page only typing).
pub const RUN_USD: f64 = 0.01;
pub const PAGE_USD: (f64, f64) = (0.02, 0.04);
/// A page only reviewed (Revisar el capítulo): the review's call and a line about it.
pub const REVIEW_USD: f64 = 0.004;
/// How often a running run's spending is read against its cap and its scan's balance.
const CHECK_MS: u64 = 3_000;
/// What the chat says from the moment a run is let in until its harness says its first words.
pub const BUSY_START: &str = "Preparando";
/// A run takes at most this long.
const RUN_MAX_SECS: u64 = 3 * 3600;

/// Who pays what Capibot spends, as the scan's billing says it: Capibot, asked by its person.
pub fn payer_name(who: &str) -> String {
    format!("{NAME} ({who})")
}

/// The charge to the scan's balance a run of `pages` pages is expected to take.
pub fn estimate(pages: usize, calidad: bool) -> f64 {
    let per = if calidad { PAGE_USD.1 } else { PAGE_USD.0 };
    crate::credits::price(RUN_USD + per * pages as f64)
}

/// The same for a run of `parte`: Revisar el capítulo costs a review a page.
pub fn estimate_of(pages: usize, calidad: bool, parte: &str) -> f64 {
    if parte == "revision" {
        crate::credits::price(RUN_USD + REVIEW_USD * pages as f64)
    } else {
        estimate(pages, calidad)
    }
}

/// The part a run does, as asked: todo | tipeo | limpieza | revision.
fn parte_of(s: &str) -> String {
    if ["tipeo", "limpieza", "revision"].contains(&s) { s.to_string() } else { "todo".into() }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct Run {
    pub id: u64,
    pub scan: i64,
    pub scan_name: String,
    pub project: String,
    pub title: String,
    pub chapter: String,
    /// The pages asked for, as the chapter guide takes them (`all`, `p003..p007`, `p001,p004`), and how many.
    pub pages: String,
    pub count: usize,
    /// todo | tipeo | limpieza | revision; rapido | calidad (the person may change it in the conversation).
    pub parte: String,
    pub modo: String,
    /// Who asked for it (their handle) and their account.
    pub by: String,
    #[serde(skip)]
    pub user: Option<u64>,
    pub at: u64,
    /// When it started working (0: waiting in line).
    pub started: u64,
    /// queued | running | ended
    pub state: String,
    /// The most it may charge (US$ of the balance), and what it charged so far.
    pub cap: f64,
    pub charged: f64,
    /// Why it ended: done | cap | balance | stopped | failed | restart; in words.
    pub end: String,
    pub said: String,
    pub ended: u64,
    /// Its token's id (its agent's id on the screens).
    pub token: String,
    /// A run a restart cut: the pages it didn't get to (`p003,p007`), what «Seguir con las que faltan» asks for.
    pub left: String,
    /// The page it's on now, as its harness says (the screens show its face there).
    pub page: String,
    /// What it's doing this moment, in the chat's words («Preparando», «Capibot está pensando», «Leyendo p003»): the
    /// line under its last message while it works, never a silent wait. Empty: it isn't working.
    #[serde(default)]
    pub busy: String,
    /// Where the person was when they started it: the page they looked at and its step (its first words start there).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub at_page: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub at_step: String,
}

impl Run {
    fn live(&self) -> bool {
        self.state != "ended"
    }
}

fn runs() -> &'static Mutex<Vec<Run>> {
    static R: OnceLock<Mutex<Vec<Run>>> = OnceLock::new();
    R.get_or_init(Default::default)
}

/// Where the runs are kept, so a restart can say which ones it cut.
fn kept_path(root: &Path) -> PathBuf {
    root.join(".capikoma").join("capibot-runs.json")
}

/// The runs as they are now, on disk (with their person's account, which the screens never see).
fn keep(app: &App) {
    let l = runs().lock().unwrap_or_else(|e| e.into_inner()).clone();
    let v: Vec<Value> = l.iter().map(|r| json!({"run": r, "user": r.user})).collect();
    if let Err(e) = crate::store::write_atomic(&kept_path(&app.cfg.root), json!(v).to_string().as_bytes()) {
        tracing::warn!("capibot: keeping the runs: {e}");
    }
}

fn kept(root: &Path) -> Vec<Run> {
    let v: Vec<Value> = std::fs::read(kept_path(root)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    v.into_iter()
        .filter_map(|x| {
            let mut r: Run = serde_json::from_value(x["run"].clone()).ok()?;
            r.user = x["user"].as_u64();
            Some(r)
        })
        .collect()
}

/// A run a restart cut, ended plainly: stopped by the restart, what it finished (its pages whose PSD changed since it
/// started, `done`) and the ones left. -> it.
pub fn cut_by_restart(mut r: Run, pages: &[String], done: impl Fn(&str) -> bool, now: u64) -> Run {
    let (made, left): (Vec<&String>, Vec<&String>) = pages.iter().partition(|p| r.started > 0 && done(p));
    let list = |l: &[&String]| l.iter().map(|p| p.as_str()).collect::<Vec<_>>().join(", ");
    let finished = if made.is_empty() { "No llegó a terminar ninguna página.".to_string() } else { format!("Hizo {}.", list(&made)) };
    let rest = if left.is_empty() { String::new() } else { format!(" Faltan {}.", list(&left)) };
    r.state = "ended".into();
    r.end = "restart".into();
    r.busy.clear();
    r.said = format!("Se detuvo porque el servidor se reinició. {finished}{rest}");
    r.left = left.iter().map(|p| p.as_str()).collect::<Vec<_>>().join(",");
    r.ended = now;
    r
}

fn stops() -> &'static Mutex<std::collections::HashMap<u64, Arc<tokio::sync::Notify>>> {
    static S: OnceLock<Mutex<std::collections::HashMap<u64, Arc<tokio::sync::Notify>>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

// ---- the lock (pure, for the tests)

/// A new run in the list: refused with the scan's run when one is live and it's not a takeover; a takeover ends that one
/// (stopped by whoever asked now). It works at once while fewer than `MAX_RUNNING` do, else it waits in line. -> the run
/// it stopped, if any.
pub fn claim(l: &mut Vec<Run>, mut run: Run, takeover: bool, now: u64) -> Result<Option<Run>, Box<Run>> {
    let mut stopped = None;
    if let Some(i) = l.iter().position(|r| r.scan == run.scan && r.live()) {
        if !takeover {
            return Err(Box::new(l[i].clone()));
        }
        let by = run.by.clone();
        let id = l[i].id;
        stopped = ended(l, id, "stopped", &format!("Lo detuvo {by} para usarlo en otra cosa."), now);
    }
    run.state = if l.iter().filter(|r| r.state == "running").count() < MAX_RUNNING { "running".into() } else { "queued".into() };
    if run.state == "running" {
        run.started = now;
    }
    l.push(run);
    kept_while(l, now);
    Ok(stopped)
}

/// The runs kept: the live ones, the ones that ended in the last hour (for «terminó» on the screens), and each scan's
/// last one however old, whose conversation the panel shows until the next run.
pub fn kept_while(l: &mut Vec<Run>, now: u64) {
    let last: std::collections::HashMap<i64, u64> = l.iter().fold(Default::default(), |mut m, r| {
        let e = m.entry(r.scan).or_insert(r.id);
        *e = (*e).max(r.id);
        m
    });
    l.retain(|r| r.live() || now.saturating_sub(r.ended) < 3_600_000 || last.get(&r.scan) == Some(&r.id));
}

/// A run ended, and why. -> it, as it ended (None: no such live run).
pub fn ended(l: &mut [Run], id: u64, why: &str, said: &str, now: u64) -> Option<Run> {
    let r = l.iter_mut().find(|r| r.id == id && r.live())?;
    r.state = "ended".into();
    r.busy.clear();
    r.end = why.into();
    r.said = said.into();
    r.ended = now;
    Some(r.clone())
}

/// The runs waiting in line that may work now, in the order they came. -> their ids.
pub fn promote(l: &mut [Run], now: u64) -> Vec<u64> {
    let mut free = MAX_RUNNING.saturating_sub(l.iter().filter(|r| r.state == "running").count());
    let mut out = vec![];
    for r in l.iter_mut().filter(|r| r.state == "queued") {
        if free == 0 {
            break;
        }
        r.state = "running".into();
        r.started = now;
        free -= 1;
        out.push(r.id);
    }
    out
}

/// A run's place in line (1: next), 0 when it works.
pub fn place(l: &[Run], id: u64) -> usize {
    l.iter().filter(|r| r.state == "queued").position(|r| r.id == id).map_or(0, |i| i + 1)
}

/// Whether a run must stop now, by what it charged and what's left: its cap, then its scan's balance. -> (why, words).
pub fn must_stop(charged: f64, cap: f64, left: f64, scan_name: &str) -> Option<(&'static str, String)> {
    if charged >= cap {
        return Some(("cap", format!("Llegó al tope de gasto: US${charged:.2} de US${cap:.2}.")));
    }
    if left <= 0.0 {
        return Some(("balance", format!("El saldo de Capikoma de {scan_name} llegó a cero.")));
    }
    None
}

// ---- the app's routes

fn said(app: &App, r: &Run) -> Value {
    let mut v = json!(r);
    // (who asked, as the screens name people)
    v["by"] = json!(who_name(app, &r.by));
    let l = runs().lock().unwrap_or_else(|e| e.into_inner());
    v["place"] = json!(place(&l, r.id));
    if r.live() {
        if let Some((what, key)) = crate::agentapi::doing(&r.token) {
            v["doing"] = json!(what);
            v["on"] = json!(key);
        }
    }
    v
}

/// A run as it is now (None: not kept).
fn get(id: u64) -> Option<Run> {
    runs().lock().unwrap_or_else(|e| e.into_inner()).iter().find(|r| r.id == id).cloned()
}

/// The screens of the run's work told what changed in it, and the message that came with it.
fn tell(app: &App, r: &Run, msg: Option<&chat::Said>) {
    let mut data = json!({"run": said(app, r)});
    if let Some(m) = msg {
        data["said"] = json!(m);
    }
    let _ = app.events.send(crate::Event::Capibot { project: r.project.clone(), data });
}

/// A message in a run's conversation, kept and told. -> it.
pub fn say(app: &App, run: u64, m: chat::Said) -> chat::Said {
    let m = chat::add(&app.cfg.root, run, m, now_ms());
    if let Some(r) = get(run) {
        tell(app, &r, Some(&m));
    }
    m
}

/// A note of the run's own in its conversation (it started, it ended, how).
fn note(app: &App, run: u64, text: &str) {
    say(app, run, chat::Said { kind: "note".into(), who: NAME.into(), text: text.into(), ..Default::default() });
}

/// Capibot's own words in its conversation.
fn capibot_says(app: &App, run: u64, text: &str, page: &str) {
    let text = text.trim();
    if !text.is_empty() {
        say(app, run, chat::Said { kind: "capibot".into(), who: NAME.into(), text: text.into(), page: page.into(), ..Default::default() });
    }
}

/// A question an agent asked (agentapi/ask.rs): when it's a Capibot run's, a message with its options in its conversation.
pub fn asked(app: &App, token: &crate::agentapi::Token, a: &crate::agentapi::ask::Ask) {
    if token.capibot == 0 {
        return;
    }
    let page = a.key.rsplit('/').next().filter(|_| a.key.matches('/').count() >= 2).unwrap_or("").to_string();
    let ask = json!({"id": a.id, "options": a.options, "cautious": a.cautious, "until": a.at + crate::agentapi::ask::WAIT_MS});
    say(app, token.capibot, chat::Said { kind: "ask".into(), who: NAME.into(), text: a.question.clone(), page, ask: Some(ask), ..Default::default() });
}

/// A question of an agent's answered in the app: when it's a Capibot run's, its message says the choice and who.
pub fn answered(app: &App, a: &crate::agentapi::ask::Ask, by: &str) {
    let Some(r) = runs().lock().unwrap_or_else(|e| e.into_inner()).iter().find(|r| !r.token.is_empty() && r.token == a.agent).cloned() else { return };
    let Some((choice, _, _)) = &a.answer else { return };
    if let Some(m) = chat::answered(&app.cfg.root, r.id, a.id, *choice, by) {
        tell(app, &r, Some(&m));
    }
}

/// Where each working Capibot is (presence.rs shows its face there): its token, work, chapter and page, what it does.
pub fn places() -> Vec<(String, String, String, String, String)> {
    let l: Vec<Run> = runs().lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|r| r.state == "running" && !r.token.is_empty()).cloned().collect();
    l.into_iter()
        .map(|r| {
            let (what, key) = crate::agentapi::doing(&r.token).unwrap_or_default();
            // (the page its harness says; else the last one a call of its named, in its chapter)
            let named = key.strip_prefix(&format!("{}/{}/", r.project, r.chapter)).unwrap_or("").to_string();
            let page = if r.page.is_empty() { named } else { r.page.clone() };
            (r.token, r.project, r.chapter, page, what)
        })
        .collect()
}

#[derive(Deserialize)]
pub struct WorkQ {
    #[serde(default)]
    p: String,
    #[serde(default)]
    ch: String,
    #[serde(default)]
    pages: String,
    #[serde(default)]
    modo: String,
    #[serde(default)]
    parte: String,
}

/// The live run of `scan` on a work `may` opens.
pub fn scan_live(l: &[Run], scan: Option<i64>, may: impl Fn(&str) -> bool) -> Option<Run> {
    l.iter().find(|r| Some(r.scan) == scan && r.live() && may(&r.project)).cloned()
}

/// `GET /api/capibot` with no `p`: the live run of the scan the person is on (on a work they may open), or none.
/// `GET /api/capibot?p=&ch=&pages=&modo=`: the work's scan's Capibot (live, or ended in the last hour) and, for those
/// pages, the estimate and the default cap (twice the estimate).
pub async fn status(State(app): S, access: Access, Query(q): Query<WorkQ>) -> R {
    // (no work: the scan the person is on, its live run on a work they may open; the top bar's face from sign-in)
    if q.p.is_empty() {
        // (the administrator's password, on no scan and opening everything: the newest live run)
        let all = access.scan.is_none() && access.only.is_none();
        let l = runs().lock().unwrap_or_else(|e| e.into_inner());
        let run = if all { l.iter().rev().find(|r| r.live()).cloned() } else { scan_live(&l, access.scan, |p| access.ok(p)) };
        drop(l);
        return Ok(Json(json!({"run": run.as_ref().map(|r| said(&app, r)), "max": MAX_RUNNING})));
    }
    access.check(&q.p)?;
    let scan = app.capibara.scan_of(&q.p);
    let run = {
        let l = runs().lock().unwrap_or_else(|e| e.into_inner());
        let mine: Vec<&Run> = l.iter().filter(|r| Some(r.scan) == scan).collect();
        mine.iter().find(|r| r.live()).or(mine.last()).map(|r| (*r).clone())
    };
    let mut v = json!({"run": run.as_ref().map(|r| said(&app, r)), "max": MAX_RUNNING});
    if !q.ch.is_empty() {
        let all = crate::library::list_pages(&app.cfg.root.join(&q.p), &q.ch);
        let (pages, _) = crate::agentapi::chosen_pages(&all, &q.pages);
        let parte = parte_of(&q.parte);
        let plan = chat::plan(&crate::agentapi::pages_state(&app, &q.p, &q.ch, &pages), &parte);
        // (priced by the pages it would work on; the review, by every page)
        let n = if parte == "revision" { pages.len() } else { plan["todo"].as_u64().unwrap_or(0) as usize };
        let e = estimate_of(n, q.modo == "calidad", &parte);
        let review = estimate_of(pages.len(), false, "revision");
        v["estimate"] = json!({"pages": n, "charge": e, "cap": cap_default(e), "review": review});
        v["plan"] = plan;
    }
    Ok(Json(v))
}

/// The cap a run starts with: twice its estimate, in cents.
pub fn cap_default(estimate: f64) -> f64 {
    ((estimate * 2.0) * 100.0).ceil() / 100.0
}

#[derive(Deserialize)]
pub struct StartBody {
    p: String,
    ch: String,
    #[serde(default)]
    pages: String,
    #[serde(default)]
    parte: String,
    #[serde(default)]
    modo: String,
    /// US$ of the balance; none: twice the estimate.
    #[serde(default)]
    cap: Option<f64>,
    /// Stop the scan's run that's working and start this one.
    #[serde(default)]
    takeover: bool,
    /// What the person wrote for it (in the conversation, between runs): its first message.
    #[serde(default)]
    note: String,
    /// The page the person looks at (`p003`, one of the chapter's) and its step (`Textos`), when they start it from a page.
    #[serde(default)]
    at: String,
    #[serde(default)]
    step: String,
}

/// `POST /api/capibot`: Capibot on those pages. Needs `puedeGastar` on the work's scan and a balance above zero; busy
/// (409, with the run it's on) unless `takeover`.
pub async fn start(State(app): S, who: Who, access: Access, Json(b): Json<StartBody>) -> R {
    access.check(&b.p)?;
    crate::library::project(&app.cfg, &b.p)?;
    let title = crate::library::rules_obra(&app.cfg.root.join(&b.p)).get("titulo").and_then(|v| v.as_str()).map(str::to_string).unwrap_or_else(|| b.p.clone());
    crate::library::safe_rel(&b.ch)?;
    crate::projectcfg::agents_ok(&app, &b.p)?;
    crate::projectcfg::paid_ok(&app, &b.p)?;
    let all = crate::library::list_pages(&app.cfg.root.join(&b.p), &b.ch);
    let (pages, unknown) = crate::agentapi::chosen_pages(&all, &b.pages);
    if pages.is_empty() || !unknown.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, if unknown.is_empty() { "Ese capítulo no tiene páginas.".to_string() } else { format!("No existen: {}.", unknown.join(", ")) }));
    }
    let parte = parte_of(&b.parte);
    let modo = if b.modo == "calidad" { "calidad" } else { "rapido" }.to_string();
    let payer = pay::start(&app, access.user, &payer_name(&who.0), &b.p)?;
    // (never a run that only spends reading pages with nothing left to do, unless the person chose the review)
    let plan = chat::plan(&crate::agentapi::pages_state(&app, &b.p, &b.ch, &pages), &parte);
    let todo = plan["todo"].as_u64().unwrap_or(0) as usize;
    if parte != "revision" && todo == 0 {
        return Err(err(StatusCode::CONFLICT, format!("No hay nada que hacer en esas páginas. {} Revisar el capítulo las revisa sin cambiar nada.", plan["said"].as_str().unwrap_or(""))));
    }
    let e = estimate_of(if parte == "revision" { pages.len() } else { todo }, modo == "calidad", &parte);
    let cap = b.cap.filter(|c| c.is_finite() && *c > 0.0).unwrap_or_else(|| cap_default(e)).min(1000.0);
    let now = now_ms();
    let run = Run {
        id: next_id(now),
        scan: payer.scan,
        scan_name: payer.scan_name.clone(),
        project: b.p.clone(),
        title,
        chapter: b.ch.clone(),
        pages: if b.pages.trim().is_empty() { "all".into() } else { b.pages.trim().to_string() },
        count: pages.len(),
        parte,
        modo,
        by: who.0.clone(),
        user: access.user,
        at: now,
        started: 0,
        state: String::new(),
        cap,
        charged: 0.0,
        end: String::new(),
        said: String::new(),
        ended: 0,
        token: String::new(),
        left: String::new(),
        page: String::new(),
        busy: String::new(),
        // (only a page of the chapter, and a step's name in a few words)
        at_page: if all.iter().any(|x| *x == b.at) { b.at.clone() } else { String::new() },
        at_step: b.step.chars().filter(|c| c.is_alphanumeric() || *c == ' ').take(24).collect(),
    };
    let id = run.id;
    let claimed = claim(&mut runs().lock().unwrap_or_else(|e| e.into_inner()), run, b.takeover, now);
    let stopped = match claimed {
        Ok(s) => s,
        // (not an error: the app shows what it's on and offers to stop it)
        Err(busy) => return Ok(Json(json!({"busy": said(&app, &busy), "said": format!("{NAME} está trabajando en {}, {} (lo pidió {}).", busy.title, busy.chapter, busy.by)}))),
    };
    if let Some(s) = stopped {
        stop_now(&app, &s);
    }
    let go = runs().lock().unwrap_or_else(|e| e.into_inner()).iter().any(|r| r.id == id && r.state == "running");
    if go {
        launch(app.clone(), id);
    }
    let r = runs().lock().unwrap_or_else(|e| e.into_inner()).iter().find(|r| r.id == id).cloned().expect("just put");
    keep(&app);
    let what = match r.parte.as_str() {
        "tipeo" => "el tipeo",
        "limpieza" => "la limpieza",
        "revision" => "la revisión",
        _ => "la limpieza y el tipeo",
    };
    let modo = if r.modo == "calidad" { "Máxima calidad" } else { "Rápido" };
    note(&app, id, &format!("{} pidió {what} de {}, {}, en {modo}, con un tope de US${:.2}. {}", who_name(&app, &who.0), r.chapter, r.pages_es(), r.cap, plan["said"].as_str().unwrap_or("")));
    // (what the person wrote for it: its first message, read before its first turn)
    let words: String = b.note.trim().chars().take(chat::TEXT_MAX).collect();
    if !words.is_empty() {
        let image = app.accounts.list().into_iter().find(|u| u.handle() == who.0).and_then(|u| u.avatar());
        let m = say(&app, id, chat::Said { kind: "person".into(), who: who_name(&app, &who.0), image, text: words, ..Default::default() });
        if let Some(tx) = inboxes().lock().unwrap_or_else(|e| e.into_inner()).get(&id) {
            let _ = tx.send(inbox_line(&m, &r));
        }
    }
    Ok(Json(json!({"run": said(&app, &r)})))
}

#[derive(Deserialize)]
pub struct MemQ {
    p: String,
    #[serde(default)]
    id: u64,
}

/// The work's scan, for its memory: its id and name (a work with no scan has none).
fn scan_for(app: &App, p: &str) -> Result<(i64, String), ApiError> {
    let scan = app.capibara.scan_of(p).ok_or_else(|| err(StatusCode::CONFLICT, "Esta obra no pertenece a ningún scan: Capibot recuerda por scan."))?;
    let name = app.capibara.scan_name(scan).unwrap_or_else(|| format!("Scan {scan}"));
    Ok((scan, name))
}

/// `GET /api/capibot/memory?p=`: Capibot's memory of the work's scan, for its people.
pub async fn memory_get(State(app): S, access: Access, Query(q): Query<MemQ>) -> R {
    access.check(&q.p)?;
    let (scan, name) = scan_for(&app, &q.p)?;
    Ok(Json(json!({"scan": scan, "scan_name": name, "notes": memory::list(&app.cfg.root, scan)})))
}

#[derive(Deserialize)]
pub struct MemBody {
    p: String,
    #[serde(default)]
    id: u64,
    text: String,
    /// Only this work's (new notes).
    #[serde(default)]
    work: bool,
}

/// `POST /api/capibot/memory` `{p, text, work?}`: a note; with `id`, that note's words changed.
pub async fn memory_post(State(app): S, who: Who, access: Access, Json(b): Json<MemBody>) -> R {
    access.check(&b.p)?;
    let (scan, _) = scan_for(&app, &b.p)?;
    let by = who_name(&app, &who.0);
    let n = if b.id > 0 {
        memory::edit(&app.cfg.root, scan, b.id, &b.text, &by, now_ms())
    } else {
        let title = crate::library::rules_obra(&app.cfg.root.join(&b.p)).get("titulo").and_then(|v| v.as_str()).map(str::to_string).unwrap_or_else(|| b.p.clone());
        let (work, title) = if b.work { (b.p.clone(), title) } else { (String::new(), String::new()) };
        memory::add(&app.cfg.root, scan, &b.text, &work, &title, &by, now_ms())
    }
    .map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    Ok(Json(json!({"note": n})))
}

/// `DELETE /api/capibot/memory?p=&id=`: a note forgotten.
pub async fn memory_delete(State(app): S, access: Access, Query(q): Query<MemQ>) -> R {
    access.check(&q.p)?;
    let (scan, _) = scan_for(&app, &q.p)?;
    let gone = memory::delete(&app.cfg.root, scan, q.id).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    if !gone {
        return Err(err(StatusCode::NOT_FOUND, "Esa nota ya no está."));
    }
    Ok(Json(json!({"ok": true})))
}

/// A person's name as the screens say it.
fn who_name(app: &App, who: &str) -> String {
    crate::api::person_name(app, who)
}

impl Run {
    /// The pages in words: `todo el capítulo`, `p003 a p007`.
    pub fn pages_es(&self) -> String {
        match self.pages.as_str() {
            "" | "all" => "todo el capítulo".into(),
            p => p.replace("..", " a ").replace(',', ", "),
        }
    }
}

fn next_id(now: u64) -> u64 {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    now * 100 + N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 100
}

#[derive(Deserialize)]
pub struct StopBody {
    run: u64,
}

/// `POST /api/capibot/stop` `{run}`: anyone who may open its work stops it; the pages already done stay done.
pub async fn stop(State(app): S, who: Who, access: Access, Json(b): Json<StopBody>) -> R {
    let r = {
        let mut l = runs().lock().unwrap_or_else(|e| e.into_inner());
        let Some(r) = l.iter().find(|r| r.id == b.run && r.live()).cloned() else { return Err(err(StatusCode::NOT_FOUND, "Capibot ya terminó eso.")) };
        access.check(&r.project)?;
        ended(&mut l, r.id, "stopped", &format!("Lo detuvo {}.", who_name(&app, &who.0)), now_ms()).expect("live")
    };
    stop_now(&app, &r);
    next(&app);
    keep(&app);
    Ok(Json(json!({"run": said(&app, &r)})))
}

fn inboxes() -> &'static Mutex<std::collections::HashMap<u64, tokio::sync::mpsc::UnboundedSender<String>>> {
    static I: OnceLock<Mutex<std::collections::HashMap<u64, tokio::sync::mpsc::UnboundedSender<String>>>> = OnceLock::new();
    I.get_or_init(Default::default)
}

/// What the harness reads of a person's message (a line on its stdin): who, the words, and the run's spending now.
fn inbox_line(m: &chat::Said, r: &Run) -> String {
    json!({"say": {"who": m.who, "text": m.text, "at": m.at, "charged": r.charged, "cap": r.cap}}).to_string()
}

#[derive(Deserialize)]
pub struct ChatQ {
    #[serde(default)]
    p: String,
    #[serde(default)]
    run: u64,
}

/// `GET /api/capibot/chat?p=&run=`: a run's conversation, whole; with no run, the work's scan's last one (live, or the
/// last that ended), for the panel between runs.
pub async fn chat_get(State(app): S, access: Access, Query(q): Query<ChatQ>) -> R {
    access.check(&q.p)?;
    let r = if q.run > 0 {
        get(q.run)
    } else {
        let scan = app.capibara.scan_of(&q.p);
        let l = runs().lock().unwrap_or_else(|e| e.into_inner());
        let mine: Vec<&Run> = l.iter().filter(|r| Some(r.scan) == scan).collect();
        mine.iter().find(|r| r.live()).or(mine.iter().max_by_key(|r| r.id)).map(|r| (*r).clone())
    };
    let Some(r) = r else { return Ok(Json(json!({"run": null, "said": []}))) };
    access.check(&r.project)?;
    Ok(Json(json!({"run": said(&app, &r), "said": chat::all(&app.cfg.root, r.id)})))
}

#[derive(Deserialize)]
pub struct SayBody {
    run: u64,
    text: String,
}

/// `POST /api/capibot/chat` `{run, text}`: a person's message to a working run, anyone who may open its work. It reaches
/// the harness between its turns; at most `chat::BURST` a person in `chat::BURST_MS` (429, said why). A run that ended
/// takes none (409: the app offers a new run from what was typed).
pub async fn chat_post(State(app): S, who: Who, access: Access, Json(b): Json<SayBody>) -> R {
    let text = b.text.trim();
    if text.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "Escribe algo para Capibot."));
    }
    if text.chars().count() > chat::TEXT_MAX {
        return Err(err(StatusCode::BAD_REQUEST, format!("Hasta {} letras por mensaje.", chat::TEXT_MAX)));
    }
    let Some(r) = get(b.run) else { return Err(err(StatusCode::NOT_FOUND, "Esa corrida de Capibot ya no está.")) };
    access.check(&r.project)?;
    if !r.live() {
        return Err(err(StatusCode::CONFLICT, "Capibot ya terminó esa corrida: lo que escribas empieza otra."));
    }
    let now = now_ms();
    chat::burst_ok(chat::bursts().lock().unwrap_or_else(|e| e.into_inner()).entry((who.0.clone(), r.id)).or_default(), now).map_err(|e| err(StatusCode::TOO_MANY_REQUESTS, e))?;
    let image = app.accounts.list().into_iter().find(|u| u.handle() == who.0).and_then(|u| u.avatar());
    let m = say(&app, r.id, chat::Said { kind: "person".into(), who: who_name(&app, &who.0), image, text: text.to_string(), ..Default::default() });
    // (what it spent this very moment, for «¿cuánto llevas?»)
    let r = Run { charged: if r.started > 0 { charged(&app, &r) } else { 0.0 }, ..r };
    // (a run waiting in line reads them all when it starts)
    if let Some(tx) = inboxes().lock().unwrap_or_else(|e| e.into_inner()).get(&r.id) {
        let _ = tx.send(inbox_line(&m, &r));
    }
    Ok(Json(json!({"said": m})))
}

// ---- a run

/// What a run's harness is told: where the agent API is, its token, the job and how to work.
fn order(app: &App, r: &Run, token: &str) -> Value {
    let port = app.cfg.bind.rsplit(':').next().unwrap_or("7878");
    let base = format!("http://127.0.0.1:{port}{}/agent/v1", app.cfg.base_path);
    json!({"base": base, "token": token, "p": r.project, "ch": r.chapter, "pages": r.pages, "parte": r.parte, "modo": r.modo,
        "run": r.id, "title": r.title, "by": who_name(app, &r.by), "cap": r.cap, "instructions": crate::agentapi::capibot_instructions(app, &base),
        "scan_name": r.scan_name, "at": r.at_page, "step": r.at_step, "memory": memory::for_run(&memory::list(&app.cfg.root, r.scan), &r.project, &r.scan_name)})
}

/// Its token, and the harness on its way.
fn launch(app: Arc<App>, id: u64) {
    let Some(r) = runs().lock().unwrap_or_else(|e| e.into_inner()).iter().find(|r| r.id == id).cloned() else { return };
    let mut perms = vec![crate::agentperms::Perm::Read, crate::agentperms::Perm::Texts, crate::agentperms::Perm::Clean, crate::agentperms::Perm::Comment, crate::agentperms::Perm::Spend];
    // (never an upscale of its own: only where the work's own escalado already does them)
    if crate::projectcfg::upscale_defaults(&app.cfg.root, &r.project).unwrap_or_default().escalado != crate::projectcfg::Escalado::No {
        perms.push(crate::agentperms::Perm::Upscale);
    }
    let scope = crate::agentapi::Scope { projects: vec![r.project.clone()], perms, days: 1, capibot: r.id, chapter: r.chapter.clone(), ..Default::default() };
    let made = app.agent_tokens.create(NAME, scope, crate::agentapi::Maker { name: &r.by, user: r.user });
    let (t, plain) = match made {
        Ok(x) => x,
        Err(e) => {
            finish(&app, id, "failed", &format!("No pudo empezar: {e}."));
            return;
        }
    };
    with(id, |x| {
        x.token = t.id.clone();
        x.busy = BUSY_START.into();
    });
    keep(&app);
    if let Some(x) = get(id) {
        tell(&app, &x, None);
    }
    let stop = Arc::new(tokio::sync::Notify::new());
    stops().lock().unwrap_or_else(|e| e.into_inner()).insert(id, stop.clone());
    let r = Run { token: t.id.clone(), ..r };
    tokio::spawn(async move {
        let (why, words) = harness(&app, &r, &plain, stop).await;
        finish(&app, id, &why, &words);
    });
}

fn with(id: u64, f: impl FnOnce(&mut Run)) {
    if let Some(r) = runs().lock().unwrap_or_else(|e| e.into_inner()).iter_mut().find(|r| r.id == id) {
        f(r);
    }
}

/// What a run charged so far: Capibot's own model calls and searches and the paid tools it used (Traducir con IA,
/// Relleno generativo), every spend line of the work its payer wrote since it started.
fn charged(app: &App, r: &Run) -> f64 {
    let payer = r.user.and_then(|u| app.accounts.list().into_iter().find(|x| x.id == u)).map_or_else(|| r.by.clone(), |u| u.handle());
    let text = std::fs::read_to_string(app.cfg.root.join(&r.project).join(".capikoma").join("ai-spend.jsonl")).unwrap_or_default();
    crate::credits::price(cost_of(&text, &payer_name(&payer), r.started, |v| crate::api::line_usd(app, v)))
}

/// What a work's spend lines (`text`) by `who` since `since` cost us.
/// (a fold from 0.0: an empty f64 sum is -0.0, said «US$-0.00»)
pub fn cost_of(text: &str, who: &str, since: u64, usd: impl Fn(&Value) -> f64) -> f64 {
    text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["by"].as_str() == Some(who) && v["at"].as_u64().unwrap_or(0) >= since).map(|v| usd(&v)).fold(0.0, |a, b| a + b)
}

/// The harness, until it ends, is stopped, or its spending or its scan's balance says stop. -> (why, words).
async fn harness(app: &Arc<App>, r: &Run, token: &str, stop: Arc<tokio::sync::Notify>) -> (String, String) {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
    let tools = &app.cfg.tools;
    let script = app.cfg.tool(&tools.page).with_file_name("capibot.py");
    let payer = payer_name(&r.user.and_then(|u| app.accounts.list().into_iter().find(|x| x.id == u)).map_or_else(|| r.by.clone(), |u| u.handle()));
    let child = tokio::process::Command::new(&tools.python)
        .arg(&script)
        .env("CAPIKOMA_ROOT", &app.cfg.root)
        .env("CAPIKOMA_WALLET", crate::credits::scan_wallet(r.scan))
        .env("CAPIKOMA_PAYER", &payer)
        .current_dir(&tools.cwd)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => return ("failed".into(), format!("No pudo empezar: {e}.")),
    };
    crate::jobs::killed_first(child.id());
    // (its order, then the people's messages as they come, a line each; what was typed before it started first)
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let _ = tx.send(order(app, r, token).to_string());
    inboxes().lock().unwrap_or_else(|e| e.into_inner()).insert(r.id, tx.clone());
    for m in chat::all(&app.cfg.root, r.id).iter().filter(|m| m.kind == "person") {
        let _ = tx.send(inbox_line(m, r));
    }
    if let Some(mut si) = child.stdin.take() {
        tokio::spawn(async move {
            while let Some(l) = rx.recv().await {
                if si.write_all(format!("{l}\n").as_bytes()).await.is_err() || si.flush().await.is_err() {
                    break;
                }
            }
        });
    }
    let mut lines = tokio::io::BufReader::new(child.stdout.take().expect("stdout")).lines();
    let mut end: Option<Value> = None;
    let t0 = std::time::Instant::now();
    let mut tick = tokio::time::interval(std::time::Duration::from_millis(CHECK_MS));
    let wallet = crate::credits::scan_wallet(r.scan);
    let why = loop {
        tokio::select! {
            l = lines.next_line() => match l {
                Ok(Some(l)) => {
                    if let Ok(v) = serde_json::from_str::<Value>(&l) {
                        if v.get("end").is_some() {
                            end = Some(v["end"].clone());
                        }
                        heard(app, r.id, &v);
                    }
                }
                _ => break None,
            },
            _ = tick.tick() => {
                let c = charged(app, r);
                let was = get(r.id).map_or(0.0, |x| x.charged);
                with(r.id, |x| x.charged = c);
                // (its spending on the screens as each charged call lands)
                if (c - was).abs() >= 0.0005 {
                    if let Some(x) = get(r.id) {
                        tell(app, &x, None);
                    }
                }
                if let Some(s) = must_stop(c, r.cap, crate::api::credits_left(app, &wallet), &r.scan_name) {
                    break Some(s);
                }
                if t0.elapsed().as_secs() > RUN_MAX_SECS {
                    break Some(("failed", "Pasaron 3 horas: se detuvo.".to_string()));
                }
            }
            _ = stop.notified() => break Some(("stopped", String::new())),
        }
    };
    inboxes().lock().unwrap_or_else(|e| e.into_inner()).remove(&r.id);
    if why.is_some() {
        let _ = child.start_kill();
    }
    let out = child.wait_with_output().await;
    with(r.id, |x| x.charged = charged(app, r));
    if let Some((w, s)) = why {
        return (w.into(), s);
    }
    match end {
        // (a person asked it to stop in the conversation, and it did)
        Some(e) if e["error"].is_null() && e["stopped"] == true => ("stopped".into(), e["said"].as_str().unwrap_or("Me detuve como me pediste.").to_string()),
        Some(e) if e["error"].is_null() => ("done".into(), e["said"].as_str().unwrap_or("Terminó.").to_string()),
        Some(e) => ("failed".into(), format!("Se cortó: {}.", e["error"].as_str().unwrap_or("").trim_end_matches('.'))),
        None => {
            let last = out.ok().map(|o| String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or("").to_string()).unwrap_or_default();
            tracing::warn!("capibot {}: the harness ended with no end line: {last}", r.id);
            ("failed".into(), "Se cortó sin terminar.".into())
        }
    }
}

/// A line of the harness's: its words in the conversation (`say`, with the page it's about), the page it's on now (`at`:
/// its face moves there), the mode the person asked for (`modo`).
fn heard(app: &App, id: u64, v: &Value) {
    if let Some(t) = v["say"].as_str() {
        capibot_says(app, id, t, v["page"].as_str().unwrap_or(""));
    }
    let mut changed = false;
    // (what it's doing now, the chat's line: told as it changes)
    if let Some(b) = v["busy"].as_str() {
        let b: String = b.chars().take(80).collect();
        if get(id).is_some_and(|r| r.busy != b) {
            with(id, |x| x.busy = b);
            changed = true;
        }
    }
    if let Some(pg) = v["at"].as_str().filter(|p| !p.is_empty() && p.len() < 120) {
        let moved = get(id).is_some_and(|r| r.page != pg);
        if moved {
            with(id, |x| x.page = pg.to_string());
            if let Some(r) = get(id) {
                let _ = app.events.send(crate::Event::Presence { project: r.project.clone() });
            }
            changed = true;
        }
    }
    // (what a person taught it, kept for the scan; what they asked it to forget, gone; said in one line)
    if let Some(t) = v["remember"]["text"].as_str() {
        if let Some(r) = get(id) {
            let (work, title) = if v["remember"]["work"] == true { (r.project.clone(), r.title.clone()) } else { (String::new(), String::new()) };
            let by = v["remember"]["who"].as_str().filter(|w| !w.is_empty()).map_or_else(|| who_name(app, &r.by), str::to_string);
            match memory::add(&app.cfg.root, r.scan, t, &work, &title, &by, now_ms()) {
                // (its note's id with it: the chat offers Ver, its memory, and Deshacer, the note gone)
                Ok(n) => {
                    let text = format!("Lo recordaré para {}{}: {}", r.scan_name, if n.work.is_empty() { String::new() } else { format!(", en {}", r.title) }, n.text);
                    say(app, id, chat::Said { kind: "capibot".into(), who: NAME.into(), text, memory: Some(n.id), ..Default::default() });
                }
                Err(e) => capibot_says(app, id, &e, ""),
            }
        }
    }
    if let Some(t) = v["forget"].as_str() {
        if let Some(r) = get(id) {
            match memory::forget(&app.cfg.root, r.scan, t) {
                Ok(gone) if !gone.is_empty() => capibot_says(app, id, &format!("Listo, lo olvidé: {}", gone.iter().map(|n| n.text.as_str()).collect::<Vec<_>>().join("; ")), ""),
                Ok(_) => capibot_says(app, id, "No tenía nada de eso en la memoria de este scan.", ""),
                Err(e) => tracing::warn!("capibot {id}: forgetting: {e}"),
            }
        }
    }
    if let Some(m) = v["modo"].as_str().filter(|m| ["rapido", "calidad"].contains(m)) {
        with(id, |x| x.modo = m.to_string());
        changed = true;
    }
    if changed {
        if let Some(r) = get(id) {
            tell(app, &r, None);
        }
    }
}

/// A run's end on the server: its token revoked (its unfinished jobs stopped when it was stopped), its questions gone,
/// the people told, and the next in line started.
fn finish(app: &Arc<App>, id: u64, why: &str, words: &str) {
    let r = {
        let mut l = runs().lock().unwrap_or_else(|e| e.into_inner());
        match ended(&mut l, id, why, words, now_ms()) {
            Some(r) => r,
            // (stopped from outside: `stop_now` did it all)
            None => return,
        }
    };
    close(app, &r);
    next(app);
    keep(app);
}

/// How a run ended, as its conversation's last note says it.
fn end_note(r: &Run) -> String {
    let spent = format!("Gastó US${:.2} de US${:.2}.", r.charged, r.cap);
    match r.end.as_str() {
        "cap" => format!("Me detuve: llegué al tope de gasto. {spent}"),
        "balance" => format!("Me detuve: el saldo de Capikoma de {} llegó a cero. {spent}", r.scan_name),
        "stopped" => format!("{} {spent}", r.said.trim()),
        "failed" => format!("No terminé. {} {spent}", r.said.trim()),
        "restart" => r.said.clone(),
        _ => format!("Terminé. {spent}"),
    }
}

/// A run that someone stopped (or that a takeover ended): its harness killed, then closed as any end.
fn stop_now(app: &Arc<App>, r: &Run) {
    if let Some(s) = stops().lock().unwrap_or_else(|e| e.into_inner()).remove(&r.id) {
        s.notify_one();
    }
    close(app, r);
}

fn close(app: &Arc<App>, r: &Run) {
    stops().lock().unwrap_or_else(|e| e.into_inner()).remove(&r.id);
    inboxes().lock().unwrap_or_else(|e| e.into_inner()).remove(&r.id);
    let r = &get(r.id).unwrap_or_else(|| r.clone());
    note(app, r.id, &end_note(r));
    tell(app, r, None);
    let _ = app.events.send(crate::Event::Presence { project: r.project.clone() });
    if r.token.is_empty() {
        return;
    }
    let words = if r.said.is_empty() { "Terminó.".to_string() } else { r.said.clone() };
    // (however it ended: the next run a person asks on these pages has its rounds of fixes anew)
    let all = crate::library::list_pages(&app.cfg.root.join(&r.project), &r.chapter);
    let (pages, _) = crate::agentapi::chosen_pages(&all, &r.pages);
    crate::agentapi::rounds_anew(&app.cfg.root, &r.project, &r.chapter, &pages, &format!("agente:{NAME}"));
    if let Ok(Some(t)) = app.agent_tokens.revoke(&r.token, None) {
        crate::agentapi::capibot_ended(app, &t, &words, r.end != "done");
    }
    crate::agentapi::ask::drop_of(&r.token);
}

/// The runs waiting in line that fit now, started.
fn next(app: &Arc<App>) {
    let ids = promote(&mut runs().lock().unwrap_or_else(|e| e.into_inner()), now_ms());
    for id in ids {
        launch(app.clone(), id);
    }
}

/// At the server's start: the runs a restart cut, ended and said so (their tokens revoked); the ones that ended before
/// kept for the screens.
pub fn sweep(app: &App) {
    for t in app.agent_tokens.list(None).into_iter().filter(|t| t.capibot > 0) {
        let _ = app.agent_tokens.revoke(&t.id, None);
    }
    let now = now_ms();
    let mut l = runs().lock().unwrap_or_else(|e| e.into_inner());
    for r in kept(&app.cfg.root) {
        if !r.live() {
            l.push(r);
            continue;
        }
        let all = crate::library::list_pages(&app.cfg.root.join(&r.project), &r.chapter);
        let (pages, _) = crate::agentapi::chosen_pages(&all, &r.pages);
        let since = r.started;
        let (p, ch) = (r.project.clone(), r.chapter.clone());
        let done = |pg: &str| {
            crate::library::Page::new(&app.cfg, &p, &ch, pg)
                .ok()
                .and_then(|page| std::fs::metadata(page.psd()).ok()?.modified().ok())
                .and_then(|m| m.duration_since(std::time::UNIX_EPOCH).ok())
                .is_some_and(|m| m.as_millis() as u64 >= since)
        };
        tracing::info!("capibot {}: cut by the restart", r.id);
        let cut = cut_by_restart(r, &pages, done, now);
        chat::add(&app.cfg.root, cut.id, chat::Said { kind: "note".into(), who: NAME.into(), text: cut.said.clone(), ..Default::default() }, now);
        l.push(cut);
    }
    kept_while(&mut l, now);
    drop(l);
    keep(app);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_a_restart_cut_says_so_with_what_it_finished_and_what_is_left() {
        let mut r = run(1, 5, "ana");
        r.state = "running".into();
        r.started = 100;
        let pages: Vec<String> = ["p001", "p002", "p003"].iter().map(|p| p.to_string()).collect();
        let cut = cut_by_restart(r.clone(), &pages, |p| p == "p001", 900);
        assert_eq!((cut.state.as_str(), cut.end.as_str(), cut.ended), ("ended", "restart", 900));
        assert_eq!(cut.said, "Se detuvo porque el servidor se reinició. Hizo p001. Faltan p002, p003.");
        assert_eq!(cut.left, "p002,p003", "what Seguir con las que faltan asks for");
        let none = cut_by_restart(r.clone(), &pages, |_| false, 900);
        assert!(none.said.contains("No llegó a terminar ninguna página") && none.left == "p001,p002,p003");
        let all = cut_by_restart(r, &pages, |_| true, 900);
        assert!(all.left.is_empty() && !all.said.contains("Faltan"));
        // (kept and read back with its person's account, which the screens never see)
        let dir = std::env::temp_dir().join(format!("capibot-kept-{}", std::process::id()));
        std::fs::create_dir_all(dir.join(".capikoma")).unwrap();
        let mut x = run(7, 5, "ana");
        x.user = Some(42);
        std::fs::write(kept_path(&dir), json!([{"run": x, "user": x.user}]).to_string()).unwrap();
        assert!(json!(x).get("user").is_none());
        assert_eq!(kept(&dir), vec![x]);
        let _ = std::fs::remove_dir_all(dir);
    }

    fn run(id: u64, scan: i64, by: &str) -> Run {
        Run { id, scan, scan_name: format!("Scan {scan}"), project: "w".into(), title: "Steel Ball Run".into(), chapter: "c012".into(), pages: "all".into(), count: 3, parte: "todo".into(), modo: "rapido".into(), by: by.into(), user: None, at: 0, started: 0, state: String::new(), cap: 1.0, charged: 0.0, end: String::new(), said: String::new(), ended: 0, token: String::new(), left: String::new(), page: String::new(), ..Default::default() }
    }

    #[test]
    fn the_scans_live_run_from_sign_in() {
        let mut a = run(1, 7, "ana");
        a.state = "ended".into();
        let mut b = run(2, 7, "beto");
        b.state = "running".into();
        b.project = "otra".into();
        let mut c = run(3, 8, "caro");
        c.state = "running".into();
        let l = vec![a, b, c];
        assert_eq!(scan_live(&l, Some(7), |_| true).map(|r| r.id), Some(2), "its live one, not the ended");
        assert_eq!(scan_live(&l, Some(7), |p| p != "otra"), None, "never on a work they can't open");
        assert_eq!(scan_live(&l, Some(9), |_| true), None);
        assert_eq!(scan_live(&l, None, |_| true), None, "no scan, none");
    }

    #[test]
    fn one_capibot_per_scan_a_takeover_and_the_line() {
        let mut l = vec![];
        assert_eq!(claim(&mut l, run(1, 7, "ana"), false, 10), Ok(None));
        assert_eq!(l[0].state, "running");
        // the same scan, someone else: busy, said with what it's on
        let busy = claim(&mut l, run(2, 7, "beto"), false, 20).unwrap_err();
        assert_eq!((busy.id, busy.by.as_str(), busy.chapter.as_str()), (1, "ana", "c012"));
        assert_eq!(l.len(), 1, "nothing started");
        // another scan: its own
        assert_eq!(claim(&mut l, run(3, 8, "caro"), false, 30), Ok(None));
        // the takeover: ana's ends, stopped by beto, and beto's works
        let stopped = claim(&mut l, run(2, 7, "beto"), true, 40).unwrap().unwrap();
        assert_eq!((stopped.id, stopped.end.as_str(), stopped.state.as_str()), (1, "stopped", "ended"));
        assert!(stopped.said.contains("beto"));
        assert_eq!(l.iter().filter(|r| r.scan == 7 && r.live()).map(|r| r.id).collect::<Vec<_>>(), vec![2]);
        // the server's line: six at once, the seventh waits and starts when one ends
        let mut l = vec![];
        for i in 0..MAX_RUNNING as u64 {
            claim(&mut l, run(100 + i, 100 + i as i64, "x"), false, 1).unwrap();
        }
        claim(&mut l, run(200, 200, "y"), false, 2).unwrap();
        claim(&mut l, run(201, 201, "z"), false, 3).unwrap();
        assert_eq!((l[6].state.as_str(), place(&l, 200), place(&l, 201), place(&l, 100)), ("queued", 1, 2, 0));
        assert!(promote(&mut l, 4).is_empty(), "no room yet");
        ended(&mut l, 103, "done", "Terminó.", 5).unwrap();
        assert_eq!(promote(&mut l, 6), vec![200], "the first in line, only");
        assert_eq!((place(&l, 201), l.iter().find(|r| r.id == 200).unwrap().started), (1, 6));
        assert!(ended(&mut l, 103, "done", "", 7).is_none(), "ends once");
    }

    #[test]
    fn a_run_stops_at_its_cap_and_at_a_zero_balance_and_says_which() {
        assert_eq!(must_stop(0.10, 0.50, 3.0, "Mi Scan"), None);
        let (why, said) = must_stop(0.50, 0.50, 3.0, "Mi Scan").unwrap();
        assert!(why == "cap" && said.contains("tope") && said.contains("0.50"), "{said}");
        let (why, said) = must_stop(0.10, 0.50, 0.0, "Mi Scan").unwrap();
        assert!(why == "balance" && said.contains("Mi Scan"), "{said}");
        assert_eq!(must_stop(0.10, 0.50, -0.02, "x").unwrap().0, "balance");
        // the estimate and its default cap
        let e = estimate(10, false);
        assert!((e - crate::credits::price(RUN_USD + 10.0 * PAGE_USD.0)).abs() < 1e-9 && estimate(10, true) > e);
        assert!(cap_default(e) >= 2.0 * e && cap_default(e) < 2.0 * e + 0.011);
        assert_eq!(payer_name("ana"), "Capibot (ana)");
    }

    #[test]
    fn what_a_run_charged_is_its_payers_lines_since_it_started_shown_as_capibot() {
        let lines = [
            json!({"at": 5, "by": "Capibot (ana)", "what": "capibot", "usd": 1.0}),
            json!({"at": 20, "by": "Capibot (ana)", "what": "capibot", "usd": 0.02}),
            json!({"at": 21, "by": "Capibot (ana)", "what": "chapter_translate", "usd": 0.05}),
            json!({"at": 22, "by": "ana", "what": "genfill", "usd": 0.5}),
            json!({"at": 23, "by": "Capibot (beto)", "what": "capibot", "usd": 0.7}),
        ];
        let text: String = lines.iter().map(|l| format!("{l}\n")).collect::<String>() + "not json\n";
        let c = cost_of(&text, "Capibot (ana)", 10, |v| v["usd"].as_f64().unwrap_or(0.0));
        assert!((c - 0.07).abs() < 1e-9, "its own and the paid tools it used, since it started: {c}");
        assert!(cost_of("", "Capibot (ana)", 0, |_| 1.0).is_sign_positive(), "nothing yet is 0, never «-0.00»");
        assert_eq!(crate::credits::tool_name("capibot"), "Capibot");
        // (the billing's days, in the person's own time: 03:30 UTC is the day before in Lima)
        assert_eq!((crate::api::day_of(1_794_281_400_000), crate::api::day_of(1_794_281_400_000 - 300 * 60_000)), ("2026-11-10".to_string(), "2026-11-09".to_string()));
    }
}
