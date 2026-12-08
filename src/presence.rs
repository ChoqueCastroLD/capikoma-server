//! Who is where, and what waits: several people and agents work on the same works at once, sharing the PCs and
//! browsers that run Manga LaMa and the upscale. Each open tab says where it is (the works, a work, a chapter, a page)
//! every little while (`POST /api/presence`); `GET /api/activity` gathers that with the outside agents at work
//! (agentapi.rs), the GPU workers (gpu.rs), the AI jobs and the Manga LaMa work waiting, per work and chapter, only
//! for the works the caller may open. A tab that moves tells every browser on that work (Event::Presence), so the
//! screens show it at once; a tab that goes quiet is forgotten after a minute and a bit.

use crate::api::{err, session_user, Access, ApiError, Who};
use crate::store::now_ms;
use crate::App;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

type S = State<Arc<App>>;
type R<T = Json<Value>> = Result<T, ApiError>;

/// A tab not heard from in this long has gone.
const GONE_MS: u64 = 75_000;
/// At most this many tabs are kept (the oldest go first).
const MAX_TABS: usize = 2000;

pub fn router() -> Router<Arc<App>> {
    Router::new().route("/api/presence", post(presence_set)).route("/api/presence/page", post(on_page_set)).route("/api/activity", get(activity))
}

// ---- on a page: who has which layer, with which tool (realtime phase 4, no locks: presence only says it)

/// One holder's (a tab's, an agent's) place on a page told at most this often; the same place again only as a beat.
pub const ON_PAGE_MS: u64 = 1000;
/// The same place is told again this often (the screens forget a place not heard of in 3 times this).
pub const ON_PAGE_BEAT_MS: u64 = 10_000;

/// When each holder on a page was last told, and what: `who|tab|page` -> (ms, layer, tool).
#[derive(Default)]
struct Told(Mutex<HashMap<String, (u64, String, String)>>);

impl Told {
    /// Whether `layer`/`tool` of `id` go out now: never twice within ON_PAGE_MS, the same place only as a beat.
    fn pass(&self, id: &str, layer: &str, tool: &str, leave: bool, now: u64) -> bool {
        let mut m = self.0.lock().unwrap();
        m.retain(|_, t| now.saturating_sub(t.0) < 3 * ON_PAGE_BEAT_MS);
        if leave {
            return m.remove(id).is_some();
        }
        if let Some((at, l, t)) = m.get(id) {
            let gap = now.saturating_sub(*at);
            if gap < ON_PAGE_MS || (l == layer && t == tool && gap < ON_PAGE_BEAT_MS) {
                return false;
            }
        }
        m.insert(id.to_string(), (now, layer.to_string(), tool.to_string()));
        true
    }
}

static TOLD: OnceLock<Told> = OnceLock::new();

/// Someone's place on page `key` told to its screens (Event::Here), unless it was told less than a second ago or is
/// the same as before. `who`: a person's id (their account's handle, `human`) or `agente:<name>`; `layer` the
/// selected one (`group/name`, empty: none), `tool` what they use (`text`, `clean:brush`, an agent's call).
#[allow(clippy::too_many_arguments)]
pub fn on_page(app: &App, key: &str, who: &str, tab: &str, name: &str, image: Option<String>, agent: bool, layer: &str, tool: &str, leave: bool) {
    let now = now_ms();
    let (layer, tool) = (short(layer, 160), short(tool, 40));
    if !TOLD.get_or_init(Told::default).pass(&format!("{who}|{tab}|{key}"), &layer, &tool, leave, now) {
        return;
    }
    let data = json!({"who": who, "tab": tab, "name": name, "imageUrl": image, "agent": agent, "layer": layer, "tool": tool, "leave": leave, "at": now});
    let _ = app.events.send(crate::Event::Here { key: key.to_string(), data });
}

#[derive(Deserialize)]
struct OnPage {
    tab: String,
    #[serde(default)]
    layer: String,
    #[serde(default)]
    tool: String,
    /// The tab leaves the page.
    #[serde(default)]
    leave: bool,
}

#[derive(Deserialize)]
struct PageQ {
    p: String,
    #[serde(default)]
    ch: String,
    #[serde(default)]
    pg: String,
}

/// A tab says which layer it has selected on the page, and its tool (at most once a second: faster ones are let go).
async fn on_page_set(State(app): S, who: Who, access: Access, h: HeaderMap, Query(q): Query<PageQ>, Json(b): Json<OnPage>) -> R {
    if who.0.starts_with("gpu:") {
        return Err(err(StatusCode::FORBIDDEN, "solo para personas"));
    }
    if !tab_ok(&b.tab) {
        return Err(err(StatusCode::BAD_REQUEST, "tab: un id corto de letras y números"));
    }
    access.check(&q.p)?;
    if q.ch.is_empty() || q.pg.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "p, ch, pg: la página"));
    }
    let u = session_user(&app, &h);
    let name = u.as_ref().map_or_else(|| if who.0 == "human" { "Administrador".to_string() } else { who.0.clone() }, |u| u.username.clone());
    let image = u.as_ref().and_then(|u| u.avatar());
    on_page(&app, &format!("{}/{}/{}", q.p, q.ch, q.pg), &who.0, &b.tab, &name, image, false, &b.layer, &b.tool, b.leave);
    Ok(Json(json!({"ok": true})))
}

/// One open tab: whose, and where.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Here {
    pub tab: String,
    /// The account (none: the administrator's password).
    pub user: Option<u64>,
    pub name: String,
    #[serde(rename = "imageUrl")]
    pub image: Option<String>,
    pub slug: Option<String>,
    pub project: String,
    pub chapter: String,
    pub page: String,
    pub step: String,
    /// When it came to where it is, and when it was last heard from.
    pub since: u64,
    pub last: u64,
}

impl Here {
    fn place(&self) -> (&str, &str, &str) {
        (&self.project, &self.chapter, &self.page)
    }
}

#[derive(Default)]
struct Tabs(Mutex<HashMap<String, Here>>);

static TABS: OnceLock<Tabs> = OnceLock::new();
fn tabs() -> &'static Tabs {
    TABS.get_or_init(Tabs::default)
}

impl Tabs {
    /// Keeps `h` under `key`; -> the works whose screens should hear of it (where it was and where it is now, when it
    /// moved; none when it stayed).
    fn set(&self, key: String, mut h: Here, now: u64) -> Vec<String> {
        let mut m = self.0.lock().unwrap();
        m.retain(|_, t| now.saturating_sub(t.last) < GONE_MS);
        let before = m.get(&key).cloned();
        let moved = before.as_ref().is_none_or(|b| b.place() != h.place());
        h.since = if moved { now } else { before.as_ref().map_or(now, |b| b.since) };
        h.last = now;
        if m.len() >= MAX_TABS && before.is_none() {
            if let Some(old) = m.iter().min_by_key(|(_, t)| t.last).map(|(k, _)| k.clone()) {
                m.remove(&old);
            }
        }
        m.insert(key, h.clone());
        if !moved {
            return vec![];
        }
        let mut out = vec![h.project];
        if let Some(b) = before {
            if !out.contains(&b.project) {
                out.push(b.project);
            }
        }
        out
    }

    /// The tab closed: -> the work it was on.
    fn leave(&self, key: &str) -> Option<String> {
        self.0.lock().unwrap().remove(key).map(|t| t.project)
    }

    fn all(&self, now: u64) -> Vec<Here> {
        let mut l: Vec<Here> = self.0.lock().unwrap().values().filter(|t| now.saturating_sub(t.last) < GONE_MS).cloned().collect();
        l.sort_by(|a, b| b.since.cmp(&a.since));
        l
    }
}

/// A tab gone (a test's own, left behind).
#[cfg(test)]
pub(crate) fn forget(key: &str) {
    tabs().leave(key);
}

/// Whether someone has this chapter open now (a tab on it or on one of its pages).
pub fn someone_in(project: &str, chapter: &str) -> bool {
    let now = now_ms();
    tabs().0.lock().unwrap().values().any(|t| t.project == project && t.chapter == chapter && now.saturating_sub(t.last) < GONE_MS)
}

/// The works a person has open now, in any of their tabs (a PC in "Solo yo" serves them).
pub fn works_of(who: &str) -> std::collections::HashSet<String> {
    let prefix = format!("{who}|");
    let now = now_ms();
    tabs().0.lock().unwrap().iter().filter(|(k, t)| k.starts_with(&prefix) && !t.project.is_empty() && now.saturating_sub(t.last) < GONE_MS).map(|(_, t)| t.project.clone()).collect()
}

#[derive(Deserialize)]
struct Set {
    /// The tab's own id (random, kept by the tab).
    tab: String,
    #[serde(default)]
    project: String,
    #[serde(default)]
    chapter: String,
    #[serde(default)]
    page: String,
    #[serde(default)]
    step: String,
    /// The tab is closing.
    #[serde(default)]
    leave: bool,
}

/// A short field as it is kept: at most `n` characters.
fn short(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn tab_ok(t: &str) -> bool {
    !t.is_empty() && t.len() <= 40 && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// A tab says where it is (or that it closes).
async fn presence_set(State(app): S, who: Who, access: Access, h: HeaderMap, Json(b): Json<Set>) -> R {
    if who.0.starts_with("gpu:") {
        return Err(err(StatusCode::FORBIDDEN, "solo para personas"));
    }
    if !tab_ok(&b.tab) {
        return Err(err(StatusCode::BAD_REQUEST, "tab: un id corto de letras y números"));
    }
    // (a tab is its person's: someone else's id names another entry)
    let key = format!("{}|{}", who.0, b.tab);
    let notify = if b.leave {
        tabs().leave(&key).into_iter().collect()
    } else {
        access.check(&b.project)?;
        let u = session_user(&app, &h);
        let here = Here {
            tab: b.tab.clone(),
            user: u.as_ref().map(|u| u.id),
            name: u.as_ref().map_or_else(|| "Administrador".to_string(), |u| u.username.clone()),
            image: u.as_ref().and_then(|u| u.avatar()),
            slug: u.as_ref().and_then(|u| u.slug.clone()),
            project: short(&b.project, 200),
            chapter: if b.project.is_empty() { String::new() } else { short(&b.chapter, 300) },
            page: if b.chapter.is_empty() { String::new() } else { short(&b.page, 120) },
            step: short(&b.step, 40),
            since: 0,
            last: 0,
        };
        tabs().set(key, here, now_ms())
    };
    for p in notify {
        let _ = app.events.send(crate::Event::Presence { project: p });
    }
    Ok(Json(json!({"ok": true})))
}

#[derive(Deserialize)]
struct ActQ {
    /// Only this work (empty: every one the caller may open).
    #[serde(default)]
    p: String,
}

/// Counts per work and chapter: `{"<work>": {"<chapter>": n}}`.
fn bump(m: &mut Map<String, Value>, p: &str, ch: &str, field: Option<&str>) {
    let w = m.entry(p.to_string()).or_insert_with(|| json!({}));
    let c = w.as_object_mut().map(|o| o.entry(ch.to_string()).or_insert_with(|| if field.is_some() { json!({}) } else { json!(0) }));
    let Some(c) = c else { return };
    match field {
        None => *c = json!(c.as_u64().unwrap_or(0) + 1),
        Some(f) => {
            if let Some(o) = c.as_object_mut() {
                let n = o.get(f).and_then(Value::as_u64).unwrap_or(0) + 1;
                o.insert(f.to_string(), json!(n));
            }
        }
    }
}

/// Everything at work in the works the caller may open: the people (each tab), the outside agents, the GPU workers,
/// the AI jobs and the pages waiting for Manga LaMa, by work and chapter.
async fn activity(State(app): S, who: Who, access: Access, Query(q): Query<ActQ>) -> R {
    if who.0.starts_with("gpu:") {
        return Err(err(StatusCode::FORBIDDEN, "solo para personas"));
    }
    access.check(&q.p)?;
    let now = now_ms();
    let mine = |p: &str| (q.p.is_empty() || p == q.p) && access.shown(p);
    // people: those on the works it opens; those on the works list (no work) too, by name only, when they share a scan
    // (the administrator's password is nobody's scan: only who sees everything sees it there)
    let sees = access.only.as_deref();
    let shares = |t: &Here| match t.user {
        Some(u) => crate::gpu::shares(sees, app.capibara.access_now(u).only.as_deref()),
        None => sees.is_none(),
    };
    let people: Vec<Value> = tabs()
        .all(now)
        .into_iter()
        .filter(|t| if t.project.is_empty() { q.p.is_empty() && (same_person(&who, t) || shares(t)) } else { mine(&t.project) })
        .map(|t| {
            let mut v = json!(t);
            v["me"] = json!(same_person(&who, &t));
            v
        })
        .collect();
    // outside agents (their controls only for owners: agents_live); a working Capibot once, where its run says it is
    let capibots = crate::capibot::places();
    let mut agents: Vec<Value> = crate::agentapi::live_all()
        .into_iter()
        .filter(|s| {
            let p = s.where_().split('/').next().unwrap_or("");
            !p.is_empty() && mine(p) && !capibots.iter().any(|c| c.0 == s.id)
        })
        .map(|s| {
            let (p, ch, pg) = split_key(s.where_());
            json!({"name": s.name, "id": s.id, "what": s.what, "project": p, "chapter": ch, "page": pg, "paused": s.paused, "stopped": s.stopped,
                   "last": s.last, "token": if who.1 { json!(s.token) } else { Value::Null }})
        })
        .collect();
    for (id, p, ch, pg, what) in capibots.into_iter().filter(|c| mine(&c.1)) {
        agents.insert(0, json!({"name": crate::capibot::NAME, "id": id, "what": what, "project": p, "chapter": ch, "page": pg, "paused": false, "stopped": false,
                                "last": now, "capibot": true, "token": Value::Null}));
    }
    // GPU workers: where they work (the page, the task) only when it is a work the caller opens
    let gpu = app.gpu.status_for(&|p| access.ok(p), access.only.as_deref());
    let mut workers = gpu["workers"].clone();
    crate::api::name_workers(&app, &mut workers);
    let mut waiting = Map::new();
    for ((p, ch, _), _) in crate::gpu::waiting_cached(&app.cfg.root) {
        if mine(&p) {
            bump(&mut waiting, &p, &ch, None);
        }
    }
    let mut jobs = Map::new();
    for (p, ch, _, running) in app.queue.active_brief() {
        if mine(&p) {
            bump(&mut jobs, &p, &ch, Some(if running { "running" } else { "queued" }));
        }
    }
    let upscales = app.gpu.waiting_upscales(if q.p.is_empty() { None } else { Some(&q.p) }).into_iter().filter(|u| access.shown(&u.project)).count();
    // (the agents' questions still waiting: an app that missed the event when it was asked, off or reconnecting, shows
    // them all the same)
    let asks: Vec<Value> = crate::agentapi::ask::open(now).into_iter().filter(|a| mine(a.key.split('/').next().unwrap_or(""))).map(|a| a.shown(now)).collect();
    Ok(Json(json!({"now": now, "people": people, "agents": agents, "workers": workers, "leased": gpu["leased"],
                   "waiting": waiting, "jobs": jobs, "upscales": upscales, "asks": asks})))
}

/// A page key `work/chapter/page` (the chapter may have folders: the page is the last part).
fn split_key(k: &str) -> (&str, &str, &str) {
    let (p, rest) = k.split_once('/').unwrap_or((k, ""));
    let (ch, pg) = rest.rsplit_once('/').unwrap_or((rest, ""));
    (p, ch, pg)
}

/// Whether tab `t` is the caller's own (the same account, or the administrator's password).
fn same_person(who: &Who, t: &Here) -> bool {
    match (&t.slug, t.user) {
        (_, None) => who.0 == "human",
        (Some(s), _) if !s.is_empty() => &who.0 == s,
        _ => who.0 == t.name,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn here(tab: &str, p: &str, ch: &str, pg: &str) -> Here {
        Here { tab: tab.into(), user: Some(1), name: "Ana".into(), image: None, slug: Some("ana".into()), project: p.into(), chapter: ch.into(), page: pg.into(), step: String::new(), since: 0, last: 0 }
    }

    #[test]
    fn someone_in_a_chapter_is_a_tab_there_not_gone() {
        assert!(!someone_in("nadie-w", "c1"));
        tabs().set("1|t".into(), here("t", "nadie-w", "c1", "p001"), now_ms());
        assert!(someone_in("nadie-w", "c1") && !someone_in("nadie-w", "c2") && !someone_in("otra-w", "c1"));
        tabs().0.lock().unwrap().get_mut("1|t").unwrap().last = now_ms() - GONE_MS - 1;
        assert!(!someone_in("nadie-w", "c1"), "a tab gone quiet");
        tabs().leave("1|t");
    }

    #[test]
    fn a_tab_that_moves_tells_both_works_and_one_that_stays_tells_none() {
        let t = Tabs::default();
        assert_eq!(t.set("ana|a".into(), here("a", "sbr", "c1", "p001"), 1000), vec!["sbr".to_string()]);
        // a heartbeat in the same place: nothing to tell, and it keeps when it came
        assert!(t.set("ana|a".into(), here("a", "sbr", "c1", "p001"), 5000).is_empty());
        assert_eq!(t.all(6000)[0].since, 1000);
        assert_eq!(t.all(6000)[0].last, 5000);
        assert_eq!(t.set("ana|a".into(), here("a", "fumando", "c2", "p003"), 7000), vec!["fumando".to_string(), "sbr".to_string()]);
        assert_eq!(t.all(8000)[0].since, 7000);
        assert_eq!(t.leave("ana|a"), Some("fumando".to_string()));
        assert!(t.all(8000).is_empty());
    }

    #[test]
    fn quiet_tabs_are_forgotten() {
        let t = Tabs::default();
        t.set("ana|a".into(), here("a", "sbr", "", ""), 1000);
        t.set("ana|b".into(), here("b", "sbr", "", ""), 50_000);
        let l = t.all(1000 + GONE_MS + 1);
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].tab, "b");
    }

    #[test]
    fn a_place_on_a_page_is_told_at_most_once_a_second_and_again_only_when_it_moves() {
        let t = Told::default();
        assert!(t.pass("ana|a|w/c/p", "lang_es/f1", "text", false, 1000));
        assert!(!t.pass("ana|a|w/c/p", "lang_es/f2", "text", false, 1500), "within the second");
        assert!(t.pass("ana|a|w/c/p", "lang_es/f2", "text", false, 2100));
        assert!(!t.pass("ana|a|w/c/p", "lang_es/f2", "text", false, 5000), "the same place: only as a beat");
        assert!(t.pass("ana|a|w/c/p", "lang_es/f2", "text", false, 2100 + ON_PAGE_BEAT_MS));
        // someone else is their own
        assert!(t.pass("bea|b|w/c/p", "clean/x", "clean:brush", false, 2200));
        assert!(t.pass("ana|a|w/c/p", "", "", true, 13_000), "a leave goes at once");
        assert!(!t.pass("ana|a|w/c/p", "", "", true, 13_100), "once");
    }

    #[test]
    fn tab_ids_are_short_and_plain() {
        assert!(tab_ok("k3j2-a_9"));
        assert!(!tab_ok(""));
        assert!(!tab_ok("a|b"));
        assert!(!tab_ok(&"x".repeat(41)));
    }

    #[test]
    fn page_keys_with_folders() {
        assert_eq!(split_key("sbr/vol1/c001/p003"), ("sbr", "vol1/c001", "p003"));
        assert_eq!(split_key("sbr/c001/p003"), ("sbr", "c001", "p003"));
        assert_eq!(split_key("sbr"), ("sbr", "", ""));
    }

    #[test]
    fn counts_by_work_and_chapter() {
        let mut m = Map::new();
        bump(&mut m, "sbr", "vol1/c001", None);
        bump(&mut m, "sbr", "vol1/c001", None);
        bump(&mut m, "sbr", "c002", Some("running"));
        bump(&mut m, "sbr", "c002", Some("queued"));
        bump(&mut m, "sbr", "c002", Some("queued"));
        assert_eq!(m["sbr"]["vol1/c001"], 2);
        assert_eq!(m["sbr"]["c002"], json!({"running": 1, "queued": 2}));
    }
}
