//! The agent API: a small HTTP API for AI agents (Claude Code on someone's PC, any agent that can make HTTP calls) to
//! work on the pages of the works a token opens. `<base>/agent/v1/` answers the guide, with no token: every endpoint,
//! what it does and when to call it. Reading is direct (the page, its layers, any view as a picture, the catalogs); every
//! change is a job of the page's queue (page.py edit: Capikoma's agent tools, Capishot's own commands, edit ops), saved
//! in the PSD's history, and everyone with the page open sees it come in by difference (the page's events) with the
//! agent's trace on the page, as with any other job.
//!
//! Tokens (`va_…`) are made by a person in Capikoma (Configuración, API para agentes), who gives them to their agent when
//! it asks: a name, the works they open, whether the person's new works count, the permissions (agentperms.rs), when
//! they end. What their paid jobs cost is charged to each work's scan's Capikoma balance, as their person may spend it. They go in the `Authorization: Bearer` header,
//! never in an address: addresses end up in logs. `watch`, around every route, is the one place that lets a call in.

use crate::agentperms::{self as perms, Need, Perm};
use crate::api::{err, layers, ApiError};
use crate::jobs::Step;
use crate::library::{self, Page};
use crate::store::{now_ms, write_atomic, Note, NoteStatus};
use crate::{App, Event};
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, MethodRouter};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) mod ask;
mod chapter;
pub(crate) mod translate;

type S = State<Arc<App>>;
type R<T = Json<Value>> = Result<T, ApiError>;

// ---- tokens

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Token {
    pub id: String,
    pub name: String,
    /// SHA-256 of the token, hex (the token itself is shown once).
    pub hash: String,
    /// Works it opens (`*`: every one its person may open, now or later: a work given to them later counts at once).
    pub projects: Vec<String>,
    /// The works its person makes after the token too (`opens_as_new`).
    #[serde(default)]
    pub new_works: bool,
    /// What it may do. (A token from before permissions had no such field: it stays able to do what it did.)
    #[serde(default = "every_perm")]
    pub perms: Vec<Perm>,
    /// The maker's old wallet, written only so a 3.59.0 server beside this one during a deploy reads the file (one-time,
    /// remove after 2026-12-01). Nothing pays by it: a paid job charges its work's scan.
    #[serde(default)]
    pub wallet: String,
    pub by: String,
    /// Its person's account (none: the administrator's password, or a token older than this field).
    #[serde(default)]
    pub user: Option<u64>,
    pub created: u64,
    #[serde(default)]
    pub used: u64,
    #[serde(default)]
    pub calls: u64,
    /// When it stops working (ms; 0: never).
    #[serde(default)]
    pub expires: u64,
    /// When its person revoked it (ms; 0: alive). Kept a while so that its agent is told so, not "unknown".
    #[serde(default)]
    pub revoked: u64,
    /// Capibot's (capibot.rs): the run it was minted for, revoked when that run ends; in no person's list. 0: a person's.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub capibot: u64,
    /// The one chapter it opens (Capibot's run); empty: any of its works'.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub chapter: String,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

fn every_perm() -> Vec<Perm> {
    perms::ALL.to_vec()
}

/// What a person chooses for a token.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    pub projects: Vec<String>,
    pub new_works: bool,
    pub perms: Vec<Perm>,
    /// Days it lasts (0: forever).
    pub days: u64,
    /// Capibot's run and its chapter (capibot.rs); 0 and empty for a person's token.
    pub capibot: u64,
    pub chapter: String,
}

/// Someone managing tokens: theirs, or every one (an owner: `who` None).
#[derive(Clone, Copy)]
pub struct Maker<'a> {
    pub name: &'a str,
    pub user: Option<u64>,
}

/// A token refused, and why: said to the agent in words it can repeat.
#[derive(Debug, Clone)]
pub enum Refused {
    Missing,
    Unknown,
    Revoked(Box<Token>),
    Expired(Box<Token>),
}

const ASK_WHERE: &str = "they make it in the Capikoma app: Configuración, API para agentes, Nuevo token, choosing its works and its permissions (Letrista is enough to clean and letter)";
const HOW_TO_SEND: &str = "Send it on every call as the header `Authorization: Bearer <token>`, never in an address; keep it out of files in a repository and out of what you print";

impl Refused {
    pub fn said(&self) -> String {
        match self {
            Refused::Missing => format!("this call has no API token. Ask the person for one, in plain words: {ASK_WHERE}. {HOW_TO_SEND}"),
            Refused::Unknown => format!("Capikoma doesn't know this token. Ask the person for a new one: {ASK_WHERE}. {HOW_TO_SEND}"),
            Refused::Revoked(t) => format!("the token «{}» was revoked by the person: stop working now and tell them so. If they want you to go on, they give you a new one: {ASK_WHERE}", t.name),
            Refused::Expired(t) => format!("the token «{}» has expired: stop working now and tell them so. If they want you to go on, they give you a new one: {ASK_WHERE}", t.name),
        }
    }
}

/// An address with the old `?k=`: refused whatever it carries.
const OLD_LINK: &str = "this address carries a key (`k=`), and links like this no longer work: addresses end up in logs. Don't use that key. Tell the person the message they gave you is old and ask them for an API token: they copy a new message and make the token in the Capikoma app (update it if they don't see it): Configuración, API para agentes, Nuevo token. Then send it on every call as the header `Authorization: Bearer <token>`";

/// A revoked token is forgotten after this long (its agent is told "unknown" from then on).
const REVOKED_KEPT_MS: u64 = 30 * 24 * 3_600_000;
/// `used` and `calls` are kept at most this often.
const SAVE_USE_MS: u64 = 60_000;

/// Where the tokens are kept: the Bun server (server-ts/src/tokens.ts), each read and write waited for; in tests, a list
/// in this process that several `Tokens` may share (two servers side by side).
enum Store {
    Bun(crate::bunstate::Bun),
    #[cfg(test)]
    Here(std::sync::Arc<Mutex<Vec<Token>>>),
}

/// How old the list may be before a check reads it again: a token revoked by the other server of a deploy is refused here
/// within this long.
const FRESH_MS: u64 = 1_000;

pub struct Tokens {
    store: Store,
    list: Mutex<Vec<Token>>,
    /// When the list was last read.
    read_at: Mutex<u64>,
    /// When `used` and `calls` were last written.
    saved_use: Mutex<u64>,
}

impl Tokens {
    /// The tokens from the Bun server.
    pub async fn connect(bun: crate::bunstate::Bun) -> anyhow::Result<Tokens> {
        let list: Vec<Token> = bun.load("tokens").await?;
        tracing::info!("agents' tokens from the Bun server: {}", list.len());
        Ok(Tokens { store: Store::Bun(bun), list: Mutex::new(list), read_at: Mutex::new(now_ms()), saved_use: Mutex::new(0) })
    }

    /// Tokens kept in `shared`, in this process: for the tests.
    #[cfg(test)]
    pub fn here(shared: std::sync::Arc<Mutex<Vec<Token>>>) -> Tokens {
        let list = shared.lock().unwrap().clone();
        Tokens { store: Store::Here(shared), list: Mutex::new(list), read_at: Mutex::new(now_ms()), saved_use: Mutex::new(0) }
    }

    fn save(&self, l: &[Token]) -> anyhow::Result<()> {
        match &self.store {
            Store::Bun(b) => b.put_now("tokens", &l)?,
            #[cfg(test)]
            Store::Here(h) => *h.lock().unwrap() = l.to_vec(),
        }
        *self.read_at.lock().unwrap() = now_ms();
        Ok(())
    }

    /// The list as the Bun server has it: during a deploy two servers run side by side for a moment, and a token one of
    /// them made (or revoked) must hold in the other too; a stale list saved over it lost tokens.
    fn reload(&self, l: &mut Vec<Token>) {
        let kept = match &self.store {
            Store::Bun(b) => b.get_now::<Vec<Token>>("tokens").map_err(|e| tracing::warn!("agents' tokens from the Bun server: {e:#}")).ok(),
            #[cfg(test)]
            Store::Here(h) => Some(h.lock().unwrap().clone()),
        };
        *self.read_at.lock().unwrap() = now_ms();
        if let Some(kept) = kept {
            // (what this server knows that the store doesn't yet, its `used` times and `calls`, kept)
            let known: HashMap<String, (u64, u64)> = l.iter().map(|t| (t.id.clone(), (t.used, t.calls))).collect();
            *l = kept;
            for t in l.iter_mut() {
                if let Some((u, c)) = known.get(&t.id) {
                    t.used = t.used.max(*u);
                    t.calls = t.calls.max(*c);
                }
            }
        }
    }

    /// Read again when it's older than [`FRESH_MS`] (always in tests: no network there).
    fn stale(&self) -> bool {
        match self.store {
            Store::Bun(_) => now_ms().saturating_sub(*self.read_at.lock().unwrap()) >= FRESH_MS,
            #[cfg(test)]
            Store::Here(_) => true,
        }
    }

    /// A new token; the plain token is returned once and never kept.
    pub fn create(&self, name: &str, scope: Scope, maker: Maker) -> anyhow::Result<(Token, String)> {
        let mut b = [0u8; 24];
        getrandom::getrandom(&mut b).map_err(|e| anyhow::anyhow!("OS random generator: {e}"))?;
        let plain = format!("va_{}", b.iter().map(|x| format!("{x:02x}")).collect::<String>());
        let hash = crate::gpu::hash(&plain);
        let created = now_ms();
        let t = Token {
            // (of the hash: the id shows in lists and events, and says nothing of the token)
            id: hash[..8].to_string(),
            name: name.trim().chars().take(40).collect(),
            hash,
            projects: scope.projects,
            new_works: scope.new_works,
            perms: with_read(scope.perms),
            wallet: maker.user.map_or_else(|| "studio".to_string(), |u| format!("u:{u}")),
            by: maker.name.into(),
            user: maker.user,
            created,
            used: 0,
            calls: 0,
            expires: if scope.days == 0 { 0 } else { created + scope.days * 24 * 3_600_000 },
            revoked: 0,
            capibot: scope.capibot,
            chapter: scope.chapter,
        };
        let mut l = self.list.lock().unwrap();
        self.reload(&mut l);
        l.retain(|t| t.revoked == 0 || created.saturating_sub(t.revoked) < REVOKED_KEPT_MS);
        l.push(t.clone());
        self.save(&l)?;
        Ok((t, plain))
    }

    /// The token of a plain secret, alive. Only looks: a call that counts says so (`used_now`).
    pub fn check(&self, plain: &str) -> Result<Token, Refused> {
        if plain.is_empty() {
            return Err(Refused::Missing);
        }
        let h = crate::gpu::hash(plain);
        let mut l = self.list.lock().unwrap();
        // (read a while ago, or the token is not known here: made or revoked by the other server of a deploy, read again)
        if self.stale() || !l.iter().any(|t| crate::api::ct_eq(t.hash.as_bytes(), h.as_bytes())) {
            self.reload(&mut l);
        }
        let t = l.iter().find(|t| crate::api::ct_eq(t.hash.as_bytes(), h.as_bytes())).ok_or(Refused::Unknown)?;
        t.alive().map(|_| t.clone())
    }

    /// A token by its id, alive: a signed picture's (`signed_ok` checks its signature).
    fn by_id(&self, id: &str) -> Result<Token, Refused> {
        let mut l = self.list.lock().unwrap();
        if self.stale() {
            self.reload(&mut l);
        }
        let t = l.iter().find(|t| t.id == id).ok_or(Refused::Unknown)?;
        t.alive().map(|_| t.clone())
    }

    /// A call of this token: when, and how many, for its list; kept at most once a minute.
    fn used_now(&self, id: &str) {
        let now = now_ms();
        let mut l = self.list.lock().unwrap();
        let Some(t) = l.iter_mut().find(|t| t.id == id) else { return };
        t.used = now;
        t.calls += 1;
        let mut saved = self.saved_use.lock().unwrap();
        if now.saturating_sub(*saved) >= SAVE_USE_MS {
            *saved = now;
            drop(saved);
            let mut l2 = l.clone();
            self.reload(&mut l2);
            *l = l2;
            let _ = self.save(&l);
        }
    }

    /// The tokens someone made (`by` None: every token, for an owner). Revoked ones are gone from every list.
    pub fn list(&self, by: Option<Maker>) -> Vec<Token> {
        self.list.lock().unwrap().iter().filter(|t| t.revoked == 0 && by.is_none_or(|m| t.made_by(m))).cloned().collect()
    }

    /// A new name for a token (`by` None: an owner renames any): its agent shows with it everywhere at once.
    pub fn rename(&self, id: &str, name: &str, by: Option<Maker>) -> anyhow::Result<bool> {
        let name: String = name.trim().chars().take(40).collect();
        Ok(self.change(id, by, |t| t.name = name.clone())?.is_some())
    }

    /// A token changed in place, the same secret: its next call has the new scope. -> the token, or None if it isn't theirs.
    pub fn change(&self, id: &str, by: Option<Maker>, f: impl Fn(&mut Token)) -> anyhow::Result<Option<Token>> {
        let mut l = self.list.lock().unwrap();
        self.reload(&mut l);
        let Some(t) = l.iter_mut().find(|t| t.id == id && t.revoked == 0 && by.is_none_or(|m| t.made_by(m))) else { return Ok(None) };
        f(t);
        t.perms = with_read(std::mem::take(&mut t.perms));
        let t = t.clone();
        self.save(&l)?;
        for s in live().sessions.lock().unwrap().values_mut().filter(|s| s.id == id) {
            s.name = t.name.clone();
            s.scope = t.scope_es();
        }
        Ok(Some(t))
    }

    /// Revoked: every call of it refused from now on, saying so. -> the token, or None if it isn't theirs.
    pub fn revoke(&self, id: &str, by: Option<Maker>) -> anyhow::Result<Option<Token>> {
        let mut l = self.list.lock().unwrap();
        self.reload(&mut l);
        let Some(t) = l.iter_mut().find(|t| t.id == id && t.revoked == 0 && by.is_none_or(|m| t.made_by(m))) else { return Ok(None) };
        t.revoked = now_ms();
        let t = t.clone();
        self.save(&l)?;
        Ok(Some(t))
    }
}

/// Leer is always on.
fn with_read(mut l: Vec<Perm>) -> Vec<Perm> {
    l.push(Perm::Read);
    l.sort();
    l.dedup();
    l
}

impl Token {
    fn alive(&self) -> Result<(), Refused> {
        if self.revoked > 0 {
            return Err(Refused::Revoked(Box::new(self.clone())));
        }
        if self.expires > 0 && now_ms() >= self.expires {
            return Err(Refused::Expired(Box::new(self.clone())));
        }
        Ok(())
    }

    fn made_by(&self, m: Maker) -> bool {
        // (by the account when known: a person who changed their name keeps their tokens)
        match (self.user, m.user) {
            (Some(a), Some(b)) => a == b,
            _ => self.by == m.name,
        }
    }

    /// The work is in its list. (What its person may open now is `work_refused`'s.)
    fn lists(&self, project: &str) -> bool {
        self.projects.iter().any(|p| p == "*" || p == project)
    }

    fn may(&self, p: Perm) -> bool {
        self.perms.contains(&p)
    }

    /// Who it is on the person's screen: what it may do, on how much.
    pub fn scope_es(&self) -> String {
        let works = if self.projects.iter().any(|p| p == "*") {
            "todas las obras".to_string()
        } else {
            match self.projects.len() {
                1 => "1 obra".to_string(),
                n => format!("{n} obras"),
            }
        };
        format!("{}, {works}{}", perms::words(&self.perms), if self.new_works { " y las nuevas" } else { "" })
    }

    /// The token as a list shows it: never its hash.
    pub fn listed(&self, made: Vec<String>) -> Value {
        json!({"id": self.id, "name": self.name, "projects": self.projects, "new_works": self.new_works, "perms": self.perms, "by": self.by,
            "created": self.created, "used": self.used, "calls": self.calls, "expires": self.expires, "scope": self.scope_es(), "made": made})
    }
}

// ---- which works it opens

/// Who made a work (`<work>/.capikoma/creator.json`, written when it's created; works from before say nothing).
pub fn note_creator(app: &App, project: &str, maker: Maker) {
    let dir = app.cfg.root.join(project).join(".capikoma");
    let _ = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(dir.join("creator.json"), json!({"by": maker.name, "user": maker.user, "at": now_ms()}).to_string()));
}

/// "También las obras nuevas que cree": the works its person creates (Nueva obra) after the token was made. Decided at each
/// call, from who made the work. A token with Todas opens every work its person may; a token with a list needs the work
/// ticked, or this.
fn opens_as_new(app: &App, t: &Token, project: &str) -> bool {
    if !t.new_works {
        return false;
    }
    let Some(v) = std::fs::read(app.cfg.root.join(project).join(".capikoma").join("creator.json")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else { return false };
    let at = v["at"].as_u64().unwrap_or(0);
    let same = match (t.user, v["user"].as_u64()) {
        (Some(a), Some(b)) => a == b,
        _ => v["by"].as_str() == Some(t.by.as_str()),
    };
    same && at >= t.created
}

/// The person behind a token as they are now: never more than they have. An account gone, one with no Capibara session
/// behind it, or one Capibara can't confirm closes every token of theirs. None: the administrator's password, which opens
/// everything.
fn person(app: &App, t: &Token) -> Result<Option<crate::accounts::User>, String> {
    use crate::capibara::Standing;
    let id = t.user.or_else(|| t.wallet.strip_prefix("u:").and_then(|x| x.parse().ok()));
    let list = app.accounts.list();
    let u = match id {
        Some(id) => list.into_iter().find(|u| u.id == id),
        None if t.by == "human" => return Ok(None),
        None => list.into_iter().find(|u| u.handle() == t.by),
    };
    let u = u.ok_or_else(|| "the account of the person who made this token is gone: stop working and tell them so".to_string())?;
    match app.capibara.access_standing(u.id) {
        Standing::Known(_) => Ok(Some(u)),
        Standing::Gone => Err("the account of the person who made this token can't work now: stop working and tell them to sign in again".to_string()),
        Standing::Unknown => Err("what the person who made this token may do can't be checked now: wait a few minutes and call again".to_string()),
    }
}

/// Why this token can't open the work now, in words for the agent; None: it can.
fn work_refused(app: &App, t: &Token, project: &str) -> Option<String> {
    let u = match person(app, t) {
        Ok(u) => u,
        Err(e) => return Some(e),
    };
    if project.is_empty() {
        return None;
    }
    if !(t.lists(project) || opens_as_new(app, t, project)) {
        return Some(format!(
            "the token «{}» does not open the work «{project}». Don't look for a way around it: ask the person, in plain words, to add that work to this token (Capikoma: Configuración, API para agentes, Editar: the same token, no new one), then call again",
            t.name
        ));
    }
    if u.is_some_and(|u| !app.capibara.access_now(u.id).ok(project)) {
        return Some(format!("the person who made this token can no longer open the work «{project}»: stop working on it and tell them so"));
    }
    None
}

/// Why this token can't open that chapter: Capibot's opens only its run's. None: it can.
pub(crate) fn chapter_refused(t: &Token, chapter: &str) -> Option<String> {
    (!t.chapter.is_empty() && !chapter.is_empty() && chapter != t.chapter).then(|| format!("this token opens only the chapter {} (the one you were asked to work on): stay on its pages", t.chapter))
}

/// The works it opens now.
fn works_open(app: &App, t: &Token) -> Vec<String> {
    library::list_projects(&app.cfg).into_iter().filter(|p| work_refused(app, t, p).is_none()).collect()
}

/// The works it opens only because its person made them after it (shown in its row).
pub fn made_works(app: &App, t: &Token) -> Vec<String> {
    if !t.new_works {
        return vec![];
    }
    library::list_projects(&app.cfg).into_iter().filter(|p| !t.lists(p) && opens_as_new(app, t, p)).collect()
}

/// The line a denied call answers: which permission is missing, and how to ask for it.
fn perm_refused(t: &Token, missing: &[Perm]) -> String {
    let names: Vec<String> = missing.iter().map(|p| format!("«{}» ({})", p.name(), p.says())).collect();
    format!(
        "the token «{}» doesn't have the permission {}. Don't look for a way around it: ask the person, in plain words, to turn it on for this token (Capikoma: Configuración, API para agentes, Editar: the same token, no new one), then call again",
        t.name,
        names.join(" and ")
    )
}

// ---- pictures by address: what an agent's tool can fetch with no header, for that one picture and a short while

/// How long a signed address lasts (the pictures measures answer are kept this long too).
const SIGNED_MS: u64 = 7 * 24 * 3_600_000;
/// The only endpoints a signed address opens.
const SIGNED_PATHS: [&str; 3] = ["/picture", "/view", "/compare"];

fn hmac(key: &[u8], msg: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let pad = |x: u8| k.iter().map(|b| b ^ x).collect::<Vec<u8>>();
    let inner = Sha256::new().chain_update(pad(0x36)).chain_update(msg).finalize();
    Sha256::new().chain_update(pad(0x5c)).chain_update(inner).finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// An address for one picture: `path` one of SIGNED_PATHS, `query` exactly what it shows. Signed with the token's hash,
/// so it dies with the token; it doesn't carry the token.
fn signed(base: &str, path: &str, query: &str, t: &Token, now: u64) -> String {
    // (a view is made again when it's opened, a person follows it from an agent's note days later; a measure's picture lives in memory)
    let q = format!("{query}&t={}&exp={}", t.id, now + if path == "/picture" { PICTURE_TTL_MS } else { SIGNED_MS });
    let sig = hmac(t.hash.as_bytes(), format!("{path}?{q}").as_bytes());
    format!("{base}{path}?{q}&sig={sig}")
}

/// A signed address checked: its token and that it is what was signed, still in time. Err: what to answer.
fn signed_ok(app: &App, path: &str, query: &str, now: u64) -> Result<Token, (StatusCode, String)> {
    let bad = |m: &str| (StatusCode::FORBIDDEN, m.to_string());
    if !SIGNED_PATHS.contains(&path) {
        return Err(bad("a signed address only opens a picture: send your token as the header `Authorization: Bearer <token>`"));
    }
    let (q, sig) = query.rsplit_once("&sig=").ok_or_else(|| bad("this picture's address is broken: ask for it again"))?;
    let pair = |k: &str| q.split('&').find_map(|p| p.strip_prefix(k).and_then(|x| x.strip_prefix('=')));
    let t = app.agent_tokens.by_id(pair("t").unwrap_or("")).map_err(|e| (StatusCode::UNAUTHORIZED, e.said()))?;
    let want = hmac(t.hash.as_bytes(), format!("{path}?{q}").as_bytes());
    if !crate::api::ct_eq(want.as_bytes(), sig.as_bytes()) {
        return Err(bad("this picture's address is broken: ask for it again"));
    }
    if pair("exp").and_then(|e| e.parse::<u64>().ok()).is_none_or(|e| now >= e) {
        return Err(bad("this picture's address has expired (a view lasts 7 days, a measure's sheet 6 hours): ask for the picture again, with your token"));
    }
    Ok(t)
}

// ---- requests

#[derive(Deserialize, Default, Clone)]
pub(crate) struct Q {
    /// compare: the page dimmed behind the text.
    #[serde(default)]
    dim: String,
    #[serde(default)]
    p: String,
    #[serde(default)]
    ch: String,
    #[serde(default)]
    pg: String,
    #[serde(default)]
    view: String,
    #[serde(default, rename = "box")]
    bx: String,
    #[serde(default)]
    w: u32,
    #[serde(default)]
    filter: String,
    /// A picture a measure answered (GET picture)
    #[serde(default)]
    id: String,
}

/// The token a call came with, let in by `watch`.
#[derive(Clone)]
pub struct Agent(pub Token);

impl<St: Send + Sync> axum::extract::FromRequestParts<St> for Agent {
    type Rejection = ApiError;
    async fn from_request_parts(parts: &mut axum::http::request::Parts, _: &St) -> Result<Self, Self::Rejection> {
        parts.extensions.get::<Agent>().cloned().ok_or_else(|| err(StatusCode::UNAUTHORIZED, Refused::Missing.said()))
    }
}

/// The secret of a call's `Authorization: Bearer`.
fn bearer(h: &HeaderMap) -> &str {
    h.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")).map_or("", str::trim)
}

/// A page's whole name for a short one (`p003`, `#4`), as page_of finds it; as said when there's none.
fn full_pg(app: &App, p: &str, ch: &str, pg: &str) -> String {
    let dir = app.cfg.root.join(p);
    if library::safe_rel(p).is_ok() && library::safe_rel(ch).is_ok() && dir.join("raw").join(ch).is_dir() && !library::list_pages(&dir, ch).iter().any(|x| x == pg) {
        if let Ok(full) = library::resolve_page(&dir, ch, pg) {
            return full;
        }
    }
    pg.to_string()
}

fn page_of(app: &App, q: &Q) -> Result<Page, ApiError> {
    if q.p.is_empty() || q.ch.is_empty() || q.pg.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "p (project), ch (chapter) and pg (page) are needed"));
    }
    let mut pg = q.pg.clone();
    // (a short name, `p003` or `#4`, said for a long one: the page it names)
    let dir = app.cfg.root.join(&q.p);
    if library::safe_rel(&q.p).is_ok() && library::safe_rel(&q.ch).is_ok() && dir.join("raw").join(&q.ch).is_dir() && !library::list_pages(&dir, &q.ch).contains(&pg) {
        match library::resolve_page(&dir, &q.ch, &q.pg) {
            Ok(full) => pg = full,
            Err(e) if e.contains("could be") => return Err(err(StatusCode::NOT_FOUND, e)),
            // (none: as it was said, the call says what it lacks)
            Err(_) => {}
        }
    }
    Ok(Page::new(&app.cfg, &q.p, &q.ch, &pg)?)
}

type M = MethodRouter<Arc<App>>;

/// THE table: every route of the agent API, with what each of its methods needs (`agentperms::actions`, for the ones
/// that depend on what they're asked). The router is made from it, so a route can't exist without it; `watch` refuses a
/// method that isn't here, and a test tries every method of every route.
fn routes() -> Vec<(&'static str, &'static [(&'static str, Need)], M)> {
    use Need::{Do, Guide, Has, Open};
    const READ: Need = Has(Perm::Read);
    vec![
        ("/agent/v1", &[("GET", Guide)], get(index)),
        ("/agent/v1/", &[("GET", Guide)], get(index)),
        ("/agent/v1/do", &[("GET", Do), ("POST", Do)], get(act).post(act)),
        ("/agent/v1/skill", &[("GET", Open)], get(skill)),
        ("/agent/v1/v.sh", &[("GET", Open)], get(v_sh)),
        ("/agent/v1/skill.md", &[("GET", Open)], get(skill_cc)),
        ("/agent/v1/routes", &[("GET", Open)], get(routes_list)),
        ("/agent/v1/me", &[("GET", READ)], get(me)),
        ("/agent/v1/projects", &[("GET", READ)], get(projects)),
        ("/agent/v1/chapters", &[("GET", READ)], get(chapters)),
        ("/agent/v1/capibara/works", &[("GET", READ)], get(capibara_works)),
        ("/agent/v1/capibara/plan", &[("GET", READ), ("PUT", Has(Perm::Publish))], get(capibara_plan).put(capibara_plan_put)),
        ("/agent/v1/capibara/upload", &[("GET", READ), ("POST", Has(Perm::Publish))], get(capibara_status).post(capibara_upload)),
        ("/agent/v1/capibara/stop", &[("POST", Has(Perm::Publish))], post(capibara_stop)),
        ("/agent/v1/capibara/publish", &[("POST", Has(Perm::Publish))], post(capibara_publish)),
        ("/agent/v1/pages", &[("GET", READ)], get(pages)),
        ("/agent/v1/page", &[("GET", READ)], get(page)),
        ("/agent/v1/status", &[("GET", READ)], get(status)),
        ("/agent/v1/view", &[("GET", READ)], get(view)),
        ("/agent/v1/compare", &[("GET", READ)], get(compare)),
        ("/agent/v1/picture", &[("GET", READ)], get(picture)),
        ("/agent/v1/tools", &[("GET", READ), ("POST", Need::Tools)], get(tools_catalog).post(tools_run)),
        ("/agent/v1/fix_page", &[("POST", Need::Tools)], post(fix_page)),
        ("/agent/v1/tools/doc", &[("GET", READ)], get(tool_doc)),
        ("/agent/v1/measure", &[("POST", Need::Measure)], post(measure)),
        ("/agent/v1/commands", &[("GET", READ)], get(commands)),
        ("/agent/v1/capishot", &[("POST", Need::Capishot)], post(capishot)),
        ("/agent/v1/edit", &[("POST", Need::Edit)], post(edit)),
        ("/agent/v1/ops", &[("GET", READ), ("POST", Need::Ops)], get(ops_get).post(ops_post).layer(axum::extract::DefaultBodyLimit::max(crate::liveops::POST_MAX))),
        ("/agent/v1/tags", &[("GET", READ), ("PUT", Has(Perm::Texts))], get(tags_get).put(tags_put)),
        ("/agent/v1/script", &[("GET", READ), ("PUT", Has(Perm::Texts))], get(script_get).put(script_put).layer(axum::extract::DefaultBodyLimit::max(3 << 20))),
        ("/agent/v1/script/place", &[("POST", Has(Perm::Texts))], post(script_place)),
        ("/agent/v1/text-masks", &[("GET", READ), ("POST", Has(Perm::Texts))], get(text_masks_get).post(text_mask_new)),
        ("/agent/v1/text-masks/{id}", &[("PUT", Has(Perm::Texts)), ("DELETE", Has(Perm::Texts))], axum::routing::put(text_mask_edit).delete(text_mask_delete)),
        ("/agent/v1/script/entries", &[("POST", Has(Perm::Texts))], post(script_entries)),
        ("/agent/v1/notes", &[("GET", READ), ("POST", Has(Perm::Comment))], get(notes).post(note_add)),
        ("/agent/v1/notes/{id}", &[("POST", Has(Perm::Comment))], post(note_edit)),
        ("/agent/v1/jobs/{id}", &[("GET", READ)], get(job)),
        ("/agent/v1/glossary", &[("GET", READ), ("POST", Has(Perm::Texts))], get(glossary_get).post(glossary_post)),
        ("/agent/v1/compute", &[("GET", READ)], get(compute)),
        ("/agent/v1/lama", &[("GET", READ)], get(lama)),
        ("/agent/v1/chapter/script", &[("PUT", Has(Perm::Texts))], axum::routing::put(chapter::scripts_put).layer(axum::extract::DefaultBodyLimit::max(8 << 20))),
        ("/agent/v1/chapter/translate", &[("GET", READ), ("POST", Has(Perm::Texts))], get(translate::get_run).post(translate::post)),
        ("/agent/v1/translate/suggestions", &[("GET", READ)], get(translate::suggestions_get)),
        ("/agent/v1/chapter/tools", &[("POST", Need::ChapterTools)], post(chapter::tools_post)),
        ("/agent/v1/chapter/fixes", &[("POST", Need::ChapterFixes)], post(chapter::fixes_post)),
        ("/agent/v1/chapter/wait", &[("GET", READ)], get(chapter::wait)),
        ("/agent/v1/chapter/lama", &[("GET", READ)], get(chapter::lama_all)),
        ("/agent/v1/chapter/sheet", &[("GET", READ)], get(chapter::sheet)),
        ("/agent/v1/chapter/masks", &[("GET", READ), ("POST", Has(Perm::Clean))], get(chapter::masks).post(chapter::masks_post)),
        ("/agent/v1/done", &[("POST", READ)], post(done)),
        ("/agent/v1/preguntar", &[("GET", READ), ("POST", READ)], get(ask::wait).post(ask::post)),
        ("/agent/v1/genfill", &[("POST", Has(Perm::Spend))], post(genfill)),
        ("/agent/v1/approve", &[("POST", READ)], post(approve)),
        ("/agent/v1/rules", &[("GET", READ), ("PUT", Has(Perm::Texts))], get(rules).put(rules_put)),
        ("/agent/v1/export", &[("GET", READ)], get(export)),
        ("/agent/v1/replicate", &[("POST", Has(Perm::Texts))], post(replicate)),
        ("/agent/v1/page/move", &[("POST", Has(Perm::Texts))], post(page_move)),
        ("/agent/v1/page/delete", &[("POST", Has(Perm::Delete))], post(page_delete)),
        ("/agent/v1/page/skip", &[("POST", Has(Perm::Texts))], post(page_skip)),
        ("/agent/v1/chapter/split", &[("GET", READ), ("POST", Has(Perm::Texts))], get(chapter_split_suggest).post(chapter_split)),
        // anything else under the API: a JSON answer that says what exists (not the app's login page)
        ("/agent/v1/{*rest}", &[("GET", Open), ("POST", Open)], get(unknown).post(unknown)),
    ]
}

pub fn router(app: Arc<App>) -> Router<Arc<App>> {
    let mut r = Router::new();
    for (path, _, methods) in routes() {
        r = r.route(path, methods);
    }
    r.route_layer(axum::middleware::from_fn_with_state(app, watch))
}

/// What the table says of a route's method (HEAD as GET). None: not in the table, refused.
fn route_need(path: &str, method: &str) -> Option<Need> {
    let method = if method == "HEAD" { "GET" } else { method };
    routes().iter().find(|r| r.0 == path)?.1.iter().find(|m| m.0 == method).map(|m| m.1)
}

// ---- live: what the outside agents do, shown to the people on the page as it happens, and the person's hand on it
// (pause: the agent's next call waits; cancel: its calls are refused and its jobs stopped; continue: both lifted)

#[derive(Clone, Serialize, Default)]
pub struct Session {
    /// The session's id: the link's token id and the page (`<token>|<project/chapter/page>`), so several agents given
    /// the same link each show on their own page and are paused or stopped on their own; the token id alone for
    /// calls that name no page.
    pub token: String,
    pub name: String,
    /// The page it works on (`project/chapter/page`), the last one it named.
    pub key: String,
    pub paused: bool,
    pub stopped: bool,
    pub last: u64,
    /// The link's id (the agent: the same on every page), who made the link, and the model or harness the agent says
    /// it is (its `X-Capikoma-Agent` header, else its user agent).
    pub id: String,
    pub by: String,
    pub harness: String,
    /// Its calls on this page, the first one's time, and what the last one did (in words).
    pub calls: u64,
    pub since: u64,
    pub what: String,
    /// Its last review's verdict (bueno, no, ...).
    pub verdict: String,
    /// What its token may do, in words (`Token::scope_es`).
    pub scope: String,
    /// A session of calls that name no page: the work and chapter its last one named (`project/chapter/`).
    pub chapter: String,
}

impl Session {
    /// Where it is for the screens' faces: its page, else the chapter its calls named.
    pub fn where_(&self) -> &str {
        if self.key.is_empty() { &self.chapter } else { &self.key }
    }
}

struct Live {
    sessions: Mutex<HashMap<String, Session>>,
    /// The calls' event ids, from the start time: an id is not given again after a restart (the browser keeps the
    /// pictures of an id a while).
    seq: Mutex<u64>,
    /// What the calls saw and changed, for the watchers (api/agent-shot).
    shots: crate::agentshots::Shots,
}

static LIVE: OnceLock<Live> = OnceLock::new();
fn live() -> &'static Live {
    LIVE.get_or_init(|| Live { sessions: Default::default(), seq: Mutex::new(now_ms()), shots: Default::default() })
}

fn emit(app: &App, key: &str, data: Value) {
    let _ = app.events.send(Event::Agent { key: key.to_string(), data });
}

/// A call in words, for the person watching (Spanish: Capikoma's language), and the box of the page it is about.
fn describe(method: &str, path: &str, q: &HashMap<String, String>, body: &Value) -> (String, Option<Value>) {
    let bx = |s: &str| -> Option<Value> {
        let v: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        (v.len() == 4).then(|| json!(v))
    };
    let first_box = |v: &Value| -> Option<Value> {
        for k in ["box", "measure_box"] {
            if let Some(b) = v[k].as_array().filter(|b| b.len() == 4) {
                return Some(json!(b));
            }
        }
        if let Some(sh) = v["shapes"].as_array().and_then(|a| a.first()).and_then(Value::as_array) {
            let xs: Vec<f64> = sh.iter().step_by(2).filter_map(Value::as_f64).collect();
            let ys: Vec<f64> = sh.iter().skip(1).step_by(2).filter_map(Value::as_f64).collect();
            if !xs.is_empty() && !ys.is_empty() {
                let f = |v: &[f64], m: bool| v.iter().cloned().fold(if m { f64::MAX } else { f64::MIN }, |a, b| if m { a.min(b) } else { a.max(b) });
                return Some(json!([f(&xs, true), f(&ys, true), f(&xs, false), f(&ys, false)]));
            }
        }
        None
    };
    let view = q.get("view").map(String::as_str).unwrap_or("clean").to_uppercase();
    let b = q.get("box").and_then(|s| bx(s));
    let what = |s: &str| s.to_string();
    let path = if q.get("do").is_some_and(|d| !d.is_empty()) && matches!(path, "" | "/") { "/do" } else { path };
    match (method, path) {
        (_, "" | "/") if q.get("pg").is_some_and(|p| !p.is_empty()) => (what("Abre la página y lee cómo trabajarla"), None),
        (_, "" | "/") => (what("Lee la guía de la API"), None),
        (_, "/skill") => (what("Lee la guía de arreglos finales"), None),
        (_, "/status") => (what("Mira cómo está la página"), None),
        (_, "/chapters") => (what("Mira los capítulos"), None),
        (_, "/tools/doc") => (what("Lee la ficha de una herramienta"), None),
        (_, "/me") => (what("Mira qué puede hacer su token"), None),
        (_, "/projects") => (what("Mira las obras que puede abrir"), None),
        (_, "/pages") => (what("Mira las páginas del capítulo"), None),
        (_, "/page") => (what("Mira las capas y los textos de la página"), None),
        (_, "/view") => (format!("Mira la vista {view}"), b),
        (_, "/compare") => (format!("Compara la raw con {view}"), b),
        (_, "/picture") => (what("Mira la imagen de una medida"), None),
        ("GET", "/glossary") => (what("Lee el glosario de la obra"), None),
        ("POST", "/glossary") => (what("Añade al glosario de la obra"), None),
        ("GET", "/tools") => (what("Lee el catálogo de herramientas"), None),
        ("GET", "/commands") => (what("Lee los comandos de Capishot"), None),
        (_, "/do") => (
            match q.get("do").map(String::as_str).unwrap_or("") {
                "find" => what("Busca los textos de la página"),
                "clean" if q.contains_key("n") => format!("Limpia el texto {}", q["n"]),
                "clean" => what("Limpia la página con IA"),
                "texts" => what("Escribe los textos con IA"),
                "translate" => what("Traduce la página con IA"),
                "check" => what("Revisa la página con IA"),
                "fix" => what("Arregla los comentarios con IA"),
                o => format!("Pide «{o}»"),
            },
            None,
        ),
        ("POST", "/tools") => {
            let calls = body["calls"].as_array().cloned().unwrap_or_default();
            let names: Vec<&str> = calls.iter().filter_map(|c| c["name"].as_str()).collect();
            let bx = calls.iter().find_map(|c| first_box(&c["input"]));
            if names == ["page_auto"] {
                return (what("Hace la página entera: limpia, letrea, revisa y arregla"), None);
            }
            if names == ["type_auto"] {
                return (what("Tipea la página, sin limpiarla: letrea, revisa y arregla"), None);
            }
            (format!("Usa {}", if names.is_empty() { "herramientas".into() } else { names.join(", ") }), bx)
        }
        (_, "/measure") if body["name"] == "detect" && rejects(&body["args"]["reject"]) => (format!("Descarta de la detección: {}", list_ns(&body["args"]["reject"])), None),
        (_, "/measure") if body["name"] == "detect" && rejects(&body["args"]["unreject"]) => (format!("Devuelve a la detección: {}", list_ns(&body["args"]["unreject"])), None),
        (_, "/measure") if body["name"] == "ai_mask" => (
            match body["args"]["mask"].as_str() {
                Some(m) => format!("Revisa la máscara de IA {m}"),
                None => what("Hace una máscara de IA"),
            },
            first_box(&body["args"]),
        ),
        (_, "/measure") if body["name"] == "review" => (what("Revisa la página contra la raw"), None),
        (_, "/measure") => (format!("Mide: {}", body["name"].as_str().unwrap_or("")), first_box(&body["args"])),
        (_, "/capishot") => {
            let c: Vec<&str> = body["commands"].as_array().into_iter().flatten().filter_map(|c| c["command"].as_str()).collect();
            (format!("Comandos de Capishot: {}", c.join(", ")), None)
        }
        (_, "/edit") => {
            let o: Vec<&str> = body["ops"].as_array().into_iter().flatten().filter_map(|c| c["op"].as_str()).collect();
            (format!("Edita: {}", o.join(", ")), body["ops"].as_array().into_iter().flatten().find_map(first_box))
        }
        ("GET", "/notes") => (what("Lee los comentarios"), None),
        ("POST", p) if p.starts_with("/notes") => (
            what("Escribe un comentario"),
            // (numbers or numeric strings, as note_add takes them)
            body["rect"].as_array().map(|b| b.iter().filter_map(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))).collect::<Vec<f64>>()).filter(|b| b.len() == 4).map(|b| json!(b)),
        ),
        (_, p) if p.starts_with("/jobs/") => (what("Mira cómo va su trabajo"), None),
        (_, "/lama") => (what("Espera a Manga LaMa"), None),
        (_, "/chapter/script") => (what("Escribe el guion del capítulo"), None),
        (_, "/script/entries") => (what("Cambia entradas del guion"), None),
        (_, "/chapter/translate") => (what("Traduce el capítulo"), None),
        (_, "/translate/suggestions") => (what("Mira lo que sugieren las correcciones de la traducción"), None),
        (_, "/chapter/tools") => (format!("Usa {} en el capítulo", body["tool"].as_str().unwrap_or("herramientas")), None),
        (_, "/chapter/fixes") => (what("Arregla páginas del capítulo"), None),
        (_, "/chapter/wait") => (what("Mira cómo van las páginas del capítulo"), None),
        (_, "/chapter/lama") => (what("Espera a Manga LaMa en el capítulo"), None),
        (_, "/chapter/masks") => (what("Revisa las máscaras de Manga LaMa del capítulo"), None),
        (_, "/done") => (what("Avisa que terminó"), None),
        ("POST", "/preguntar") => (format!("Pregunta: {}", body["question"].as_str().unwrap_or("").chars().take(120).collect::<String>()), None),
        (_, "/preguntar") => (what("Espera tu respuesta"), None),
        (_, "/genfill") => (what("Limpia con Relleno generativo"), first_box(body)),
        (_, "/approve") => (what("Aprueba la página"), None),
        ("PUT", "/rules") => (what("Cambia las Reglas de la obra"), None),
        (_, "/export") => (what("Exporta la página"), None),
        (_, "/replicate") => (what("Replica el tipeo en otro idioma"), None),
        (m, p) => (format!("{m} {p}"), None),
    }
}

/// The first words of what a call writes (the guion, a comment, a text), for the person watching: an optional field
/// of its events, at most `SAYS` letters. Comments of the guion aren't words of it.
fn words_of(method: &str, path: &str, body: &Value) -> Option<String> {
    let text: String = match (method, path) {
        ("POST", "/script/entries") => body["ops"].as_array()?.iter().filter_map(|o| o["text"].as_str()).collect::<Vec<_>>().join("  "),
        ("PUT" | "POST", "/script") => body["text"].as_str()?.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("//")).collect::<Vec<_>>().join("  "),
        ("POST", p) if p.starts_with("/notes") => body["text"].as_str()?.to_string(),
        ("POST", "/tools") => {
            let calls = body["calls"].as_array()?;
            let of = |c: &Value| -> Vec<String> {
                let i = &c["input"];
                let items = i["items"].as_array().into_iter().flatten().filter_map(|x| x["text"].as_str());
                i["text"].as_str().into_iter().chain(items).map(str::to_string).collect()
            };
            calls.iter().flat_map(of).collect::<Vec<_>>().join("  ")
        }
        _ => return None,
    };
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!text.is_empty()).then(|| text.chars().take(SAYS).collect())
}

/// How many letters of what a call writes go in its events.
const SAYS: usize = 160;

/// Item numbers in words ("3, 7").
fn list_ns(v: &Value) -> String {
    v.as_array().into_iter().flatten().map(|n| n.to_string()).collect::<Vec<_>>().join(", ")
}

/// Around every call of the agent API, the one door: the token, its works and permissions on every call; the person's
/// pause and cancel; and the call shown live on the page, a denied one as such.
async fn watch(State(app): S, mut req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let q: HashMap<String, String> = Query::<HashMap<String, String>>::try_from_uri(req.uri()).map(|q| q.0).unwrap_or_default();
    if q.contains_key("k") {
        return err(StatusCode::UNAUTHORIZED, OLD_LINK).into_response();
    }
    let matched = req.extensions().get::<axum::extract::MatchedPath>().map(|m| m.as_str().to_string()).unwrap_or_default();
    let method = req.method().as_str().to_string();
    // (a method without a line in the table isn't run, mounted or not; a test checks they agree)
    let Some(need) = route_need(&matched, &method) else {
        return err(StatusCode::METHOD_NOT_ALLOWED, format!("{method} {matched} doesn't exist in this API: the guide lists what does")).into_response();
    };
    let path = req.uri().path().split("/agent/v1").nth(1).unwrap_or("").to_string();
    let plain = bearer(req.headers()).to_string();
    let open = need == Need::Open || (need == Need::Guide && !q.get("do").is_some_and(|d| !d.is_empty()));
    // ---- who: its token, or the address signed for one picture
    let checked = if plain.is_empty() && q.contains_key("sig") {
        match signed_ok(&app, &path, req.uri().query().unwrap_or(""), now_ms()) {
            Ok(t) => Ok(t),
            Err((st, m)) => return err(st, m).into_response(),
        }
    } else {
        app.agent_tokens.check(&plain)
    };
    let t = match checked {
        Ok(t) => t,
        // (what needs no token answers by itself; the guide says what's wrong with the one it came with)
        Err(_) if open => return next.run(req).await,
        Err(e) => {
            // (its people see it knocking with a dead token)
            if let Refused::Revoked(t) | Refused::Expired(t) = &e {
                if let Some(key) = [q.get("p"), q.get("ch"), q.get("pg")].iter().all(|v| v.is_some_and(|s| !s.is_empty())).then(|| format!("{}/{}/{}", q["p"], q["ch"], q["pg"])) {
                    let what = if matches!(e, Refused::Revoked(_)) { "Llamó con su token revocado" } else { "Llamó con su token caducado" };
                    emit(&app, &key, json!({"token": format!("{}|{key}", t.id), "name": t.name, "kind": "call", "id": now_ms(), "state": "denied", "what": what, "at": now_ms()}));
                }
            }
            return err(StatusCode::UNAUTHORIZED, e.said()).into_response();
        }
    };
    app.agent_tokens.used_now(&t.id);
    // (Capibara asked here, when it's time: what follows reads the last answer)
    if let Some(id) = t.user.or_else(|| t.wallet.strip_prefix("u:").and_then(|x| x.parse().ok())) {
        app.capibara.standing(id).await;
    }
    req.extensions_mut().insert(Agent(t.clone()));
    // the body, read to say what the call does and what it needs (agents send small JSON; ops may bring pictures), then handed on
    let (parts, body) = req.into_parts();
    let harness = parts.headers.get("x-capikoma-agent").or_else(|| parts.headers.get(header::USER_AGENT)).and_then(|v| v.to_str().ok()).map(|v| v.chars().take(60).collect::<String>()).unwrap_or_default();
    let bytes = axum::body::to_bytes(body, if need == Need::Ops { crate::liveops::POST_MAX } else { 8 << 20 }).await.unwrap_or_default();
    let jb: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let req = axum::extract::Request::from_parts(parts, axum::body::Body::from(bytes));
    // ---- may it? (the work, then the permissions; none of it answered before the person's hand below)
    let denied: Option<(String, Vec<Perm>)> = if open {
        None
    } else {
        match perms::actions(need, &q, &jb) {
            Err(e) => return err(StatusCode::BAD_REQUEST, e).into_response(),
            Ok(wants) => {
                let mut missing: Vec<Perm> = wants.into_iter().filter(|p| !t.may(*p)).collect();
                let either = perms::any_of(need, &q);
                if !either.is_empty() && !either.iter().any(|p| t.may(*p)) {
                    missing.extend_from_slice(either);
                }
                let project = q.get("p").map_or("", String::as_str);
                if let Some(why) = work_refused(&app, &t, project).or_else(|| chapter_refused(&t, q.get("ch").map_or("", String::as_str))) {
                    Some((why, vec![]))
                } else if !missing.is_empty() {
                    Some((perm_refused(&t, &missing), missing))
                } else {
                    None
                }
            }
        }
    };
    if !open && denied.is_none() {
        if let Err(e) = crate::projectcfg::agents_ok(&app, q.get("p").map_or("", String::as_str)) {
            return e.into_response();
        }
    }
    let named = [q.get("p"), q.get("ch"), q.get("pg")].iter().all(|v| v.is_some_and(|s| !s.is_empty()));
    // (the page by its whole name: `p167` and the file's own name are one page, the Fire Punch letterer's done of p167 said
    // «you are on p167, not this page»)
    let page_key = if named { format!("{}/{}/{}", q["p"], q["ch"], full_pg(&app, &q["p"], &q["ch"], &q["pg"])) } else { String::new() };
    // (a deploy on its way: no new work starts, it would be cut by the restart; Fire Punch's p168 and p178 lost theirs
    // when the build, minutes after an idle push, swapped the server)
    if denied.is_none() && method != "GET" && !matches!(matched.as_str(), "/agent/v1/done" | "/agent/v1/notes" | "/agent/v1/ask") {
        if let Some(left) = draining(&app.cfg.root) {
            return err(StatusCode::SERVICE_UNAVAILABLE, format!("Capikoma is updating: nothing new starts until it restarts, about {left} s. Call again then (the same call); your page is as it was")).into_response();
        }
    }
    // (one page at a time, the owner's rule: a chapter's work in bulk came out badly every time)
    if denied.is_none() {
        if let Some(why) = one_page::refused(&t.id, &matched, &method, &q, &jb, &page_key, now_ms()) {
            return err(StatusCode::CONFLICT, why).into_response();
        }
    }
    let sid = if named { format!("{}|{}", t.id, page_key) } else { t.id.clone() };
    let key = {
        let mut ss = live().sessions.lock().unwrap();
        // (the person's hand is on the agent, not on a page: its next page waits too)
        let (paused, stopped) = ss.values().filter(|s| s.id == t.id).fold((false, false), |h, s| (h.0 || s.paused, h.1 || s.stopped));
        // (a call naming no page: the agent connected, or came back after a long while; the person is told)
        let away = ss.get(&sid).is_none_or(|s| now_ms().saturating_sub(s.last) > 15 * 60_000);
        if !named && away {
            let work = q.get("p").filter(|p| !p.is_empty()).cloned().or_else(|| t.projects.first().filter(|p| *p != "*").cloned()).unwrap_or_default();
            emit(&app, &work, json!({"token": sid, "name": t.name, "kind": "connected", "at": now_ms()}));
        }
        let fresh = !ss.contains_key(&sid);
        let s = ss.entry(sid.clone()).or_insert_with(|| Session { token: sid.clone(), key: page_key.clone(), id: t.id.clone(), since: now_ms(), paused, stopped, ..Default::default() });
        (s.name, s.by, s.last, s.scope) = (t.name.clone(), t.by.clone(), now_ms(), t.scope_es());
        // (a call that names a work and a chapter but no page, a whole chapter's: the agent shows in that chapter)
        if !named {
            if let Some(p) = q.get("p").filter(|p| !p.is_empty() && t.lists(p)) {
                s.chapter = format!("{p}/{}/", q.get("ch").map_or("", String::as_str));
            }
        }
        // (an agent somewhere new: the screens of that work ask who is where again, so its face moves at once)
        if fresh {
            if let Some(p) = s.where_().split('/').next().filter(|p| !p.is_empty()) {
                let _ = app.events.send(Event::Presence { project: p.to_string() });
            }
        }
        if !harness.is_empty() {
            s.harness = harness.clone();
        }
        s.key.clone()
    };
    // paused: the call waits (the agent just sees a slow answer); cancelled: refused
    let mut told = false;
    let t0 = std::time::Instant::now();
    loop {
        let (paused, stopped) = live().sessions.lock().unwrap().get(&sid).map_or((false, false), |s| (s.paused, s.stopped));
        if stopped {
            return err(StatusCode::CONFLICT, "the person stopped you in Capikoma: stop working now and tell them you stopped. They can let you go on (Continuar), then call again").into_response();
        }
        if !paused {
            break;
        }
        if !told && !key.is_empty() {
            emit(&app, &key, json!({"token": sid, "name": t.name, "kind": "paused", "at": now_ms()}));
            told = true;
        }
        if t0.elapsed().as_secs() > 1800 {
            return err(StatusCode::SERVICE_UNAVAILABLE, "paused by the person for 30 minutes: ask them before going on").into_response();
        }
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    }
    let (what, bx) = describe(&method, &path, &q, &jb);
    let says = words_of(&method, &path, &jb);
    let id = {
        let mut n = live().seq.lock().unwrap();
        *n += 1;
        *n
    };
    // ---- denied: answered, and shown in its list as such
    if let Some((why, missing)) = denied {
        if !key.is_empty() {
            if let Some(s) = live().sessions.lock().unwrap().get_mut(&sid) {
                s.calls += 1;
                s.what = what.clone();
            }
            let names: Vec<&str> = missing.iter().map(|p| p.name()).collect();
            let lacks = if names.is_empty() { "su token no abre esta obra".to_string() } else { format!("le falta {}", names.join(" y ")) };
            emit(&app, &key, json!({"token": sid, "name": t.name, "kind": "call", "id": id, "state": "denied", "status": 403, "what": what, "lacks": lacks, "denied": missing, "box": bx, "at": now_ms()}));
        }
        return err(StatusCode::FORBIDDEN, why).into_response();
    }
    // (the guide, the skills and an unknown address aren't work: shown as calls only when they name a page, as before)
    if !key.is_empty() {
        if let Some(s) = live().sessions.lock().unwrap().get_mut(&sid) {
            s.calls += 1;
            s.what = what.clone();
        }
        let mut start = json!({"token": sid, "name": t.name, "kind": "call", "id": id, "state": "run", "what": what, "box": bx, "at": now_ms()});
        if let Some(w) = &says {
            start["says"] = json!(w);
        }
        emit(&app, &key, start);
        // (its place on the page for the presence of the screens there: the call, no layer; its ops say the layer)
        if method != "GET" && !path.ends_with("/ops") {
            crate::presence::on_page(&app, &key, &format!("agente:{}", t.name), "", &t.name, None, true, "", &what, false);
        }
    }
    // what the person sees of it: the picture the agent gets, or the area it changes before and after
    if key.is_empty() {
        return next.run(req).await;
    }
    let call = Told { app: app.clone(), key: key.clone(), sid, id, name: t.name.clone(), what, says, bx, jb, wants_page: named && key == page_key, q, method, path };
    // (apart from the connection: an agent whose curl gave up doesn't take the call's end with it; its job goes on)
    tokio::spawn(run_and_tell(call, next, req)).await.unwrap_or_else(|_| err(StatusCode::INTERNAL_SERVER_ERROR, "this call broke on the server").into_response())
}

/// A call on its way, for telling how it ended.
struct Told {
    app: Arc<App>,
    key: String,
    sid: String,
    id: u64,
    name: String,
    what: String,
    says: Option<String>,
    bx: Option<Value>,
    jb: Value,
    wants_page: bool,
    q: HashMap<String, String>,
    method: String,
    path: String,
}

/// A change's before, kept to compare with its after.
struct Before {
    page: Page,
    view: String,
    area: [f64; 4],
    before: Vec<u8>,
}

impl Before {
    /// Its after told in the call's end, when the pixels differ (the same pixels: a refused or quiet call, nothing to show).
    async fn tell(self, cache: std::path::PathBuf, id: u64, key: &str, end: &mut Value) {
        use crate::agentshots as shots;
        let Before { page, view, area, before } = self;
        let after = tokio::task::spawn_blocking(move || shots::crop(&cache, &page, &view, area).ok()).await.ok().flatten();
        if let Some(a) = after.filter(|a| *a != before) {
            let now = now_ms();
            live().shots.put(id, "before", key, before, now);
            live().shots.put(id, "after", key, a, now);
            end["shot"] = json!("change");
        }
    }
}

tokio::task_local! {
    /// The job the call being answered waits on, for an answer that comes before the job ends.
    static CALL_JOB: std::cell::Cell<Option<u64>>;
}

/// The call being answered waits on this job (its end is told when the job ends, should the answer come first).
fn waits_on(job: u64) {
    let _ = CALL_JOB.try_with(|c| c.set(Some(job)));
}

/// How long a call waits for its job before answering 202 (`CAPIKOMA_AGENT_JOB_WAIT`, seconds).
fn job_wait() -> std::time::Duration {
    #[cfg(test)]
    if let s @ 1.. = TEST_JOB_WAIT_MS.load(std::sync::atomic::Ordering::Relaxed) {
        return std::time::Duration::from_millis(s);
    }
    std::time::Duration::from_secs(std::env::var("CAPIKOMA_AGENT_JOB_WAIT").ok().and_then(|s| s.parse().ok()).unwrap_or(CALL_WAIT))
}

/// The longest a call holds its answer: the proxy in front of the server drops a request at 100 s (its 524, which an agent
/// can't tell from a failure, and the job goes on). Past this it says 202 and the job's id.
const CALL_WAIT: u64 = 85;

#[cfg(test)]
static TEST_JOB_WAIT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The call answered, and its end told: at once, when what it makes for the watcher is made (the agent never waits for
/// that), or when its job ends if it answered 202.
async fn run_and_tell(c: Told, next: axum::middleware::Next, req: axum::extract::Request) -> Response {
    use crate::agentshots::{self as shots, Plan};
    let Told { app, key, sid, id, name, what, says, bx, jb, wants_page, q, method, path } = c;
    let page = if wants_page { Page::new(&app.cfg, &q["p"], &q["ch"], &q["pg"]).ok() } else { None };
    let plan = match &page {
        Some(p) => shots::plan(&method, &path, &jb, || crate::library::project(&app.cfg, &p.project).map(|x| x.base_lang).unwrap_or_default()),
        None => Plan::None,
    };
    let area: Option<[f64; 4]> = bx.as_ref().and_then(|b| serde_json::from_value(b.clone()).ok());
    let cache = app.cfg.state_dir().join("cache");
    // (a change with no box of its own, page_auto for one: the whole page; a view it hasn't made yet starts from the raw)
    let change = match (&plan, &page) {
        (Plan::Change(v), Some(p)) => {
            let (c, p, v) = (cache.clone(), p.clone(), v.clone());
            tokio::task::spawn_blocking(move || {
                let area = area.or_else(|| p.raw_size().map(|(w, h)| [0.0, 0.0, w as f64, h as f64]))?;
                let before = shots::crop(&c, &p, &v, area).or_else(|_| shots::crop(&c, &p, "raw", area)).ok()?;
                Some(Before { page: p, view: v, area, before })
            })
            .await
            .ok()
            .flatten()
        }
        _ => None,
    };
    let t1 = std::time::Instant::now();
    // (a panic in the call is an end too)
    let handler = CALL_JOB.scope(std::cell::Cell::new(None), async move {
        let res = next.run(req).await;
        (res, CALL_JOB.with(std::cell::Cell::get))
    });
    let (mut res, job) = tokio::spawn(handler).await.unwrap_or_else(|_| (err(StatusCode::INTERNAL_SERVER_ERROR, "this call broke on the server").into_response(), None));
    let st = res.status();
    // (a review's verdict, for the person: the agent's last line on the page says how it ended)
    let mut verdict = None;
    if st == StatusCode::OK && reviews(&jb) {
        let (parts, body) = res.into_parts();
        let bytes = axum::body::to_bytes(body, 64 << 20).await.unwrap_or_default();
        verdict = verdict_of(&bytes);
        res = Response::from_parts(parts, axum::body::Body::from(bytes));
        if let (Some(v), Some(s)) = (&verdict, live().sessions.lock().unwrap().get_mut(&sid)) {
            s.verdict = v.clone();
        }
    }
    let running = st == StatusCode::ACCEPTED && job.is_some();
    let mut end = json!({"token": sid, "name": name, "kind": "call", "id": id, "state": if running { "run" } else if st.is_success() { "ok" } else { "bad" }, "status": st.as_u16(), "ms": t1.elapsed().as_millis() as u64, "what": what, "box": bx, "at": now_ms()});
    // (a job that says why it failed in words for the person: its row says that)
    if let Some(w) = job.and_then(|id| said_of(&app, id)).or(says) {
        end["says"] = json!(w);
    }
    if let Some(v) = verdict {
        end["verdict"] = json!(v);
    }
    // ---- it answered before its job ended: said so now, and its end when the job's
    if let (true, Some(job)) = (running, job) {
        emit(&app, &key, end.clone());
        let looks_at_verdict = reviews(&jb);
        tokio::spawn(job_end(app, key, sid, job, t1, end, change, cache, looks_at_verdict));
        return res;
    }
    // (made after the answer, so the agent never waits for them: the call's end is told when they are kept)
    let done = st == StatusCode::OK;
    match (plan, change) {
        (Plan::Seen, _) if done => {
            let json = res.headers().get(header::CONTENT_TYPE).is_some_and(|v| v.as_bytes().starts_with(b"application/json"));
            let (parts, body) = res.into_parts();
            let bytes = axum::body::to_bytes(body, 64 << 20).await.unwrap_or_default();
            let b2 = bytes.clone();
            tokio::spawn(async move {
                let mut end = end;
                if let Ok(Ok(img)) = tokio::task::spawn_blocking(move || shots::of_answer(&b2, json)).await {
                    live().shots.put(id, "img", &key, img, now_ms());
                    end["shot"] = json!("seen");
                }
                emit(&app, &key, end);
            });
            Response::from_parts(parts, axum::body::Body::from(bytes))
        }
        (Plan::Change(_), Some(c)) if done => {
            tokio::spawn(async move {
                let mut end = end;
                c.tell(cache, id, &key, &mut end).await;
                emit(&app, &key, end);
            });
            res
        }
        _ => {
            emit(&app, &key, end);
            res
        }
    }
}

/// The end of a call that answered 202: when its job ends, however it ends, with its true time, result, verdict and
/// pictures. A job the queue no longer has (nothing can say how it went) tells nothing: the app stops showing it as
/// running by itself.
#[allow(clippy::too_many_arguments)]
async fn job_end(app: Arc<App>, key: String, sid: String, job: u64, t1: std::time::Instant, mut end: Value, change: Option<Before>, cache: std::path::PathBuf, looks_at_verdict: bool) {
    use crate::jobs::State;
    let Some(j) = app.queue.wait(job).await else { return };
    end["state"] = json!(if j.state == State::Done { "ok" } else { "bad" });
    if j.state == State::Canceled {
        end["canceled"] = json!(true);
    }
    end["status"] = json!(if j.state == State::Done { 200 } else { 500 });
    end["ms"] = json!(t1.elapsed().as_millis() as u64);
    end["at"] = json!(now_ms());
    if let (true, Some(w)) = (j.said, j.error.clone()) {
        end["says"] = json!(w);
    }
    if looks_at_verdict {
        // (its results wait for the agent's next GET jobs/<id>: only read here)
        let file = match late().lock().unwrap().get(&job) {
            Some(Late::File(p)) => Some(p.clone()),
            _ => None,
        };
        let results: Option<Value> = file.and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice(&b).ok());
        if let Some(v) = results.and_then(|r| verdict_of(json!({"results": shape_results(&r)}).to_string().as_bytes())) {
            if let Some(s) = live().sessions.lock().unwrap().get_mut(&sid) {
                s.verdict = v.clone();
            }
            end["verdict"] = json!(v);
        }
    }
    if let (State::Done, Some(c)) = (j.state, change) {
        let id = end["id"].as_u64().unwrap_or(0);
        c.tell(cache, id, &key, &mut end).await;
    }
    emit(&app, &key, end);
}

/// What the job said for the person, when it failed saying it (jobs.rs Said).
fn said_of(app: &App, id: u64) -> Option<String> {
    app.queue.get(id).filter(|j| j.said).and_then(|j| j.error)
}

/// Whether a call reviews the page (a review, or page_auto, which ends with one): its answer has a verdict.
fn reviews(body: &Value) -> bool {
    body["name"] == "review" || body["calls"].as_array().into_iter().flatten().any(|c| c["name"] == "review" || c["name"] == "page_auto" || c["name"] == "type_auto")
}

/// The verdict of a review's answer: its own, or the last of its results'; with how many measured problems the agent
/// dismissed anyway, for the person ("bueno, 1 descartado por el agente").
fn verdict_of(bytes: &[u8]) -> Option<String> {
    let v: Value = serde_json::from_slice(bytes).ok()?;
    let of = |r: &Value| -> Option<String> {
        let r = if let Some(s) = r.as_str() { serde_json::from_str(s).unwrap_or(Value::Null) } else { r.clone() };
        let said: String = r["verdict"].as_str()?.chars().take(20).collect();
        Some(match r["descartado"].as_array().map(Vec::len).unwrap_or(0) {
            0 => said,
            1 => format!("{said}, 1 descartado por el agente"),
            n => format!("{said}, {n} descartados por el agente"),
        })
    };
    of(&v).or_else(|| of(&v["result"])).or_else(|| v["results"].as_array().into_iter().flatten().rev().find_map(|r| of(&r["result"])))
}

#[derive(Deserialize)]
pub struct ShotQ {
    id: u64,
    /// img (what the agent saw), before or after (the area it changed)
    #[serde(default)]
    k: String,
}

/// A picture of an outside agent's call, for the people who may open its page.
pub async fn shot_get(access: crate::api::Access, Query(q): Query<ShotQ>) -> Response {
    let which = if q.k.is_empty() { "img" } else { q.k.as_str() };
    match live().shots.get(q.id, which, now_ms()).filter(|(key, _)| access.ok_key(key)) {
        Some((_, img)) => ([(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "private, max-age=1800")], img.as_ref().clone()).into_response(),
        None => err(StatusCode::NOT_FOUND, "esa imagen ya no está").into_response(),
    }
}

#[derive(Deserialize)]
pub struct LiveQ {
    #[serde(default)]
    key: String,
}

/// Every outside agent seen in the last hour, on any page; a Capibot's only while its run lives (its token revoked at
/// the end: the screens that open later don't show a run that's over as an agent at work).
pub fn live_all() -> Vec<Session> {
    let now = now_ms();
    let ended: std::collections::HashSet<String> = ended_capibots();
    let mut l: Vec<Session> = live().sessions.lock().unwrap().values().filter(|s| now.saturating_sub(s.last) < 3_600_000 && !ended.contains(&s.id)).cloned().collect();
    l.sort_by(|a, b| b.last.cmp(&a.last));
    l
}

/// The tokens of Capibot runs that ended (capibot.rs keeps them a while).
fn ended_capibots() -> std::collections::HashSet<String> {
    ENDED_CAPIBOTS.lock().unwrap().iter().cloned().collect()
}

static ENDED_CAPIBOTS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The outside agents on a page (`key` = project/chapter/page): who, and whether paused or stopped.
pub async fn live_get(State(app): S, access: crate::api::Access, Query(q): Query<LiveQ>) -> Json<Value> {
    let now = now_ms();
    // (a deleted agent's link is gone: its sessions too)
    let ids: std::collections::HashSet<String> = app.agent_tokens.list(None).into_iter().map(|t| t.id).collect();
    let l: Vec<Session> = live()
        .sessions
        .lock()
        .unwrap()
        .iter()
        .filter(|(sid, s)| s.key == q.key && access.ok_key(&s.key) && now.saturating_sub(s.last) < 3_600_000 && ids.contains(sid.split('|').next().unwrap_or("")))
        .map(|(_, s)| s.clone())
        .collect();
    let asks: Vec<Value> = ask::on(&q.key, now).iter().filter(|a| access.ok_key(&a.key)).map(|a| a.shown(now)).collect();
    Json(json!({"agents": l, "asks": asks}))
}

#[derive(Deserialize)]
pub struct LiveControl {
    token: String,
    /// pause | resume | cancel
    action: String,
}

/// A token revoked: its jobs stopped like a cancel's, and the app's cards told it's over. -> the jobs stopped.
pub fn revoked(app: &App, t: &Token) -> usize {
    let by = format!("agente:{}", t.name);
    let mut canceled = 0;
    for j in app.queue.list().into_iter().filter(|j| j.by == by && !j.finished()) {
        if app.queue.cancel(j.id).is_some() {
            canceled += 1;
        }
    }
    for s in live().sessions.lock().unwrap().values().filter(|s| s.id == t.id) {
        emit(app, &s.key, json!({"token": s.token, "name": t.name, "kind": "revoked", "at": now_ms()}));
    }
    canceled
}

#[derive(Deserialize)]
struct FillBody {
    #[serde(rename = "box", default)]
    bx: Vec<f64>,
    #[serde(default)]
    prompt: String,
    /// The `preguntar` this page's person answered yes to: one square per yes.
    #[serde(default)]
    ask: Option<u64>,
}

/// `POST genfill` `{box, prompt?, ask}`: Relleno generativo, the app's tool, on the square around `box` (raw px); paid, so
/// it needs Gastar créditos and Limpiar, and is charged to the work's scan as the app's is. The last resort: only with
/// `ask`, a question of this agent about this page its person answered yes to, used once (a person in the app is never
/// asked: they chose the tool).
async fn genfill(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(b): Json<FillBody>) -> R {
    if !t.may(Perm::Clean) {
        return Err(err(StatusCode::FORBIDDEN, perm_refused(&t, &[Perm::Clean])));
    }
    let page = page_of(&app, &q)?;
    paid_ai_ok(&app)?;
    crate::projectcfg::paid_ok(&app, &page.project)?;
    let key = format!("{}/{}/{}", page.project, page.chapter, page.page);
    let price = crate::credits::price(crate::genfill::RESOLUTIONS[0].2);
    let Some(ask) = b.ask else {
        return Err(err(
            StatusCode::PRECONDITION_REQUIRED,
            format!("Relleno generativo is the last resort and needs your person's yes first: ask with preguntar on this page with `squares` (every square you'd fill, [x0,y0,x1,y1] raw px, in one question; the server gives the options: all, each, none) saying what each would fill, why the mask tools, Pincel IA and Manga LaMa fall short, and its price (about US${price:.2} a square of up to 768 px); then call genfill once per square the answer allows, with its box and \"ask\": <its id>. No answer means no; never over screentone or patterned areas"),
        ));
    };
    let pay = payer(&app, &t, &page.project)?;
    // (the yes taken once the square is known to be fillable: one over a pattern is refused before it's spent)
    let yes = || ask::take_yes(ask, &t.id, &key, Some(&b.bx)).map_err(|e| err(StatusCode::PRECONDITION_REQUIRED, e));
    let got = crate::genfill::for_agent(&app, &page, &b.bx, &b.prompt, &pay, &format!("agente:{}", t.name), yes).await?;
    if let Some(id) = got["job"]["id"].as_u64() {
        waits_on(id);
    }
    Ok(Json(got))
}

#[derive(Deserialize)]
struct ApproveBody {
    /// `clean` or a language; none: the work's base language.
    #[serde(default)]
    step: String,
    #[serde(default)]
    ask: Option<u64>,
}

/// `POST approve` `{step?, ask}`: a step of the page approved, the app's Aprobar (`api/review`). Never on the agent's
/// own: `ask`, a question of this agent about this page its person answered yes to, used once.
async fn approve(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(b): Json<ApproveBody>) -> R {
    let page = page_of(&app, &q)?;
    let step = if b.step.trim().is_empty() { library::project(&app.cfg, &page.project)?.base_lang } else { b.step.trim().to_string() };
    let need = if step == "clean" { Perm::Clean } else { Perm::Texts };
    if step != "clean" {
        library::safe_lang(&step)?;
    }
    if !t.may(need) {
        return Err(err(StatusCode::FORBIDDEN, perm_refused(&t, &[need])));
    }
    let ask = b.ask.ok_or_else(|| err(StatusCode::PRECONDITION_REQUIRED, "approving a page always needs your person's yes: ask with preguntar on this page, then approve with \"ask\": <its id>"))?;
    ask::take_yes(ask, &t.id, &page.key(), None).map_err(|e| err(StatusCode::PRECONDITION_REQUIRED, e))?;
    app.store.set_review(&page.project, &page.chapter, &page.page, &step, Some(crate::store::Review::Approved))?;
    let _ = app.events.send(Event::Page { key: page.key() });
    Ok(Json(json!({"ok": true, "approved": step, "said": format!("{} of {} approved, as your person said", step, page.page)})))
}

#[derive(Deserialize)]
struct RulesBody {
    /// Reglas' form changes: `[{"path":"traduccion.tono","value":…}]`, as `GET rules` names them.
    #[serde(default)]
    changes: Value,
    #[serde(default)]
    ask: Option<u64>,
}

/// `PUT rules?p=` `{changes, ask}`: the work's Reglas changed through the app's own form (its checks, its conflicts).
/// Always after asking: `ask`, a question of this agent about this work (`preguntar?p=` with no page) answered yes.
async fn rules_put(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(b): Json<RulesBody>) -> R {
    library::project(&app.cfg, &q.p)?;
    let ask = b.ask.ok_or_else(|| err(StatusCode::PRECONDITION_REQUIRED, "changing the work's Reglas always needs your person's yes: ask with preguntar?p=<work> (no page), then PUT rules with \"ask\": <its id>"))?;
    // (a malformed body is refused before the yes is taken: a `text` body used to spend it)
    let text = std::fs::read_to_string(app.cfg.root.join(&q.p).join("rules.yaml")).unwrap_or_default();
    let changes = agent_rule_changes(&b.changes, &crate::rulesform::values(&text).unwrap_or(Value::Null)).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    ask::take_yes(ask, &t.id, &q.p, None).map_err(|e| err(StatusCode::PRECONDITION_REQUIRED, e))?;
    let got = crate::api::rules_for_agent(app, &q.p, &format!("agente:{}", t.name), changes).await;
    // (refused, by its checks or a conflict: the yes is still there for the corrected call)
    if !matches!(&got, Ok(j) if j.0.get("ok") != Some(&json!(false))) {
        ask::give_back(ask);
    }
    got
}

#[cfg(test)]
#[test]
fn agent_rule_changes_take_value() {
    let cur = json!({"obra": {"idiomas": ["en", "pt"], "idioma_base": "en"}});
    let got = agent_rule_changes(&json!([{"path": "obra.idioma_base", "value": "es"}, {"path": "obra.idiomas", "was": ["en", "pt"], "now": ["es", "en", "pt"]}]), &cur).unwrap();
    assert_eq!(got[0], json!({"path": "obra.idioma_base", "was": "en", "now": "es"}));
    assert_eq!(got[1]["now"], json!(["es", "en", "pt"]));
    assert!(agent_rule_changes(&Value::Null, &cur).unwrap_err().contains("value"), "a `text` body is told the format");
    assert!(agent_rule_changes(&json!([{"path": "obra.idiomas"}]), &cur).is_err());
}

/// An agent's `changes` as the form takes them: each `{path, value}` (or the form's own `{path, was, now}`), `value`
/// meaning "set it", over the rules as they are (`cur`). -> why not, for the agent.
fn agent_rule_changes(changes: &Value, cur: &Value) -> Result<Value, String> {
    const SAY: &str = "`changes` is a list of {\"path\": \"obra.idioma_base\", \"value\": \"es\"} (paths as GET rules names them: obra.idiomas, traduccion, glosario…)";
    let Some(list) = changes.as_array().filter(|l| !l.is_empty()) else {
        return Err(format!("no changes: {SAY}"));
    };
    list.iter()
        .map(|c| {
            let path = c["path"].as_str().filter(|p| !p.is_empty()).ok_or_else(|| format!("a change without `path`: {SAY}"))?;
            if let Some(v) = c.get("value") {
                let was = path.split('.').fold(cur, |v, k| &v[k]).clone();
                return Ok(json!({"path": path, "was": was, "now": v}));
            }
            if c.get("now").is_none() {
                return Err(format!("change of {path} without `value`: {SAY}"));
            }
            Ok(c.clone())
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Value::Array)
}

#[derive(Deserialize)]
struct ExportQ {
    /// A language, `raw` or `psd`; none: the base language.
    #[serde(default)]
    layer: String,
}

/// `GET export?p=&ch=&pg=&layer=`: the page as the app's Exportar takes it (the language's picture, the raw or the PSD).
async fn export(State(app): S, Query(q): Query<Q>, Query(e): Query<ExportQ>) -> Result<Response, ApiError> {
    let page = page_of(&app, &q)?;
    let layer = if e.layer.is_empty() { library::project(&app.cfg, &page.project)?.base_lang } else { e.layer };
    crate::api::export_for_agent(app, &page.project, &page.chapter, &page.page, &layer).await
}

#[derive(Deserialize)]
struct ReplicateBody {
    /// A language, or several: `"en"` or `["pt","en"]`.
    to: Value,
    /// After lettering: polish every language given, then fix_all each, in the same job (the Fire Punch testers'
    /// separate passes per language were most of a page's 4 minutes).
    #[serde(default)]
    finish: bool,
}

/// `POST replicate` `{to}`: Replicar tipeo for the whole page: each entry of the `to` language's guion lettered like
/// the base language's text of its item (its font, size, colours and place, `translate_text`), in one job.
#[derive(Deserialize)]
struct PageMoveBody {
    to: String,
    /// More pages of the same chapter at once (else `pg`).
    #[serde(default)]
    pages: Vec<String>,
}

/// POST page/move?p=&ch=&pg= {"to":"c002"} (or {"pages":[…],"to":…}): the page(s) to another chapter, made when new.
async fn page_move(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(b): Json<PageMoveBody>) -> R {
    let pages = if b.pages.is_empty() { vec![q.pg.clone()] } else { b.pages.clone() };
    if pages.iter().all(|x| x.trim().is_empty()) {
        return Err(err(StatusCode::BAD_REQUEST, "pg (or \"pages\") says which page moves; \"to\" the chapter it goes to"));
    }
    let to = b.to.trim().trim_matches('/').to_string();
    let moved = crate::organize::move_pages(&app, &q.p, &q.ch, &pages, &to).await?;
    crate::organize::announce(&app, &q.p, json!({"kind": "pages_moved", "chapter": q.ch, "to": to, "pages": moved, "by": t.name}));
    Ok(Json(json!({"ok": true, "moved": moved, "to": to, "next": format!("GET pages?p={}&ch={to}", q.p)})))
}

#[derive(Deserialize, Default)]
struct SkipBody {
    #[serde(default = "yes")]
    skip: bool,
}

fn yes() -> bool {
    true
}

/// POST page/skip?p=&ch=&pg= {"skip":true|false}: a page nobody translates (a cover, an index, credits) left out of the
/// chapter's flows, or put back. It stays in the chapter, untouched.
async fn page_skip(State(app): S, Agent(t): Agent, Query(q): Query<Q>, body: Option<Json<SkipBody>>) -> R {
    let page = page_of(&app, &q)?;
    let skip = body.map_or(true, |b| b.0.skip);
    let now = library::skip_page(&page.dir, &page.chapter, &page.page, skip)?;
    crate::organize::announce(&app, &q.p, json!({"kind": "pages", "chapter": page.chapter, "by": t.name}));
    Ok(Json(json!({"ok": true, "page": page.page, "skipped": skip, "chapter_skips": now, "said": if skip { "left out of chapter mode, the chapter's translator and its tools; the page itself is untouched" } else { "back in the chapter's flows" }})))
}

/// POST page/delete?p=&ch=&pg=: the page and all made from it to the work's trash (whole: brought back by hand).
async fn page_delete(State(app): S, Agent(t): Agent, Query(q): Query<Q>) -> R {
    let page = page_of(&app, &q)?;
    let n = crate::api::trash_page(&app, &page.project, &page.chapter, &page.page)?;
    crate::organize::announce(&app, &q.p, json!({"kind": "page_deleted", "chapter": page.chapter, "page": page.page, "by": t.name}));
    Ok(Json(json!({"ok": true, "page": page.page, "files": n})))
}

/// The chapter number a page's words open, if they do: «CHAPTER 3», «Capítulo 3», «Ch. 3», «第3話».
fn chapter_title_in(text: &str) -> Option<u32> {
    let low = text.to_lowercase();
    for word in ["chapter", "capítulo", "capitulo", "chap.", "ch.", "episode", "episodio", "第"] {
        let mut from = 0;
        while let Some(at) = low[from..].find(word) {
            let rest = low[from + at + word.len()..].trim_start_matches([' ', '.', ':', '#', '\n']);
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            if let Ok(n) = digits.parse::<u32>() {
                if (1..2000).contains(&n) {
                    return Some(n);
                }
            }
            from += at + word.len();
        }
    }
    None
}

/// GET chapter/split?p=&ch=: where a volume's chapters seem to start, from the pages already read (a page whose words
/// say «CHAPTER N»): the body to POST as it is, or to correct. Pages nobody read yet say nothing: `unread`.
async fn chapter_split_suggest(State(app): S, Query(q): Query<Q>) -> R {
    library::safe_rel(&q.ch)?;
    library::project(&app.cfg, &q.p)?;
    let dir = app.cfg.root.join(&q.p);
    let (chapters, before, unread) = split_starts(&dir, &q.ch);
    Ok(Json(json!({
        "pages": library::list_pages(&dir, &q.ch).len(), "unread": unread, "chapters": chapters, "before_the_first": before,
        "said": if chapters.len() < 2 { "no chapter starts found in the pages read: one chapter, or its title pages aren't read yet (`unread`)".to_string() }
                else { format!("{} chapters seem to start here: look at each `from` page, correct, and POST chapter/split with `chapters` (`before_the_first`, a cover or an index: ask your person whether they go to `trash`)", chapters.len()) },
    })))
}

/// Where a chapter's pages say a chapter starts (a title page of few texts, one saying «CHAPTER N», each number above
/// the one before): the parts as chapter/split takes them, the pages before the first, how many nobody read yet.
fn split_starts(dir: &std::path::Path, ch: &str) -> (Vec<Value>, Vec<String>, usize) {
    let pages = library::list_pages(dir, ch);
    let mut starts: Vec<(usize, u32)> = vec![];
    let mut unread = 0;
    for (i, pg) in pages.iter().enumerate() {
        let f = dir.join(".capikoma").join("detect").join(ch).join(format!("{pg}.json"));
        let Some(v) = std::fs::read(&f).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else {
            unread += 1;
            continue;
        };
        let items = v["items"].as_array().cloned().unwrap_or_default();
        // (a table of contents names several chapters: not a start)
        let found: Vec<u32> = items.iter().filter_map(|it| it["text"].as_str()).filter_map(chapter_title_in).collect();
        if let [n] = found.as_slice() {
            if items.len() <= 6 && starts.last().is_none_or(|(_, last)| n > last) {
                starts.push((i, *n));
            }
        }
    }
    let chapters = starts
        .iter()
        .enumerate()
        .map(|(k, (i, n))| {
            let end = starts.get(k + 1).map_or(pages.len(), |(j, _)| *j) - 1;
            json!({"name": format!("c{n:03}"), "from": pages[*i], "to": pages[end], "pages": end + 1 - i})
        })
        .collect();
    let before = starts.first().map_or(vec![], |(i, _)| pages[..*i].to_vec());
    (chapters, before, unread)
}

/// POST chapter/split?p=&ch= {"chapters":[{"name":"c001","from":"p004","to":"p069"},…],"trash":["p000"]}: a volume
/// into its chapters. Every part is checked before anything moves; what no part takes stays in `ch`.
async fn chapter_split(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(b): Json<crate::organize::SplitBody>) -> R {
    if !b.trash.is_empty() && !t.may(Perm::Delete) {
        return Err(err(StatusCode::FORBIDDEN, "\"trash\" needs the Borrar permission: split without it, or ask the person to add it"));
    }
    let v = crate::organize::split_chapter(&app, &q.p, &q.ch, &b).await?;
    crate::organize::announce(&app, &q.p, json!({"kind": "split", "chapter": q.ch, "by": t.name}));
    Ok(Json(v))
}

async fn replicate(State(app): S, Agent(t): Agent, h: HeaderMap, Query(q): Query<Q>, Json(b): Json<ReplicateBody>) -> Change {
    let page = page_of(&app, &q)?;
    let langs: Vec<String> = match &b.to {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        _ => vec![],
    };
    if langs.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, r#"replicate {"to":"en"} or {"to":["pt","en"],"finish":true}"#));
    }
    let base = library::project(&app.cfg, &page.project)?.base_lang;
    for to in &langs {
        library::safe_lang(to)?;
        if *to == base {
            return Err(err(StatusCode::BAD_REQUEST, format!("{to} is the base language: replicate goes to another one")));
        }
    }
    // (the tool's own way: each entry translated, the base's texts with no entry copied, the marks set, polish and fix_all)
    let calls = vec![json!({"name": "replicate", "input": {"to": langs, "finish": b.finish}})];
    run_tools(&app, &h, &t, &page, calls).await
}

/// The agent says it ended: the person's app tells them what it did, with Revisar.
/// What `done` won't end a page with, unless the agent says why (`anyway` with `said`): the owner's corrections of
/// Fire Punch c003 again and again, text off its place, small, across its balloon, set left, lines run together.
/// (calibrated on the owner's approved Fire Punch c002: these never showed there; `size` only when clearly small, below
/// half the raw's dialogue letters (15 to 40 px); off_centre and other sizes showed 23 times on approved pages: said, not held)
/// `art_lost`: art a clean took (Fire Punch c005's head, face, balloons' edges, black blocks); none on approved c002.
const DONE_BLOCKERS: [&str; 6] = ["outline_cross", "align", "leading", "marks", "lines", "art_lost"];
const DONE_LOOK: [&str; 2] = ["off_centre", "size"];

/// A review's `size` that is clearly too small: its measure says letters under half the raw's, the raw's a dialogue's.
fn clearly_small(p: &Value) -> bool {
    let m = p["measure"].as_str().unwrap_or("");
    let nums: Vec<f64> = m.split(|c: char| !(c.is_ascii_digit() || c == '.')).filter_map(|x| x.parse().ok()).collect();
    // ("letters 18 raw px tall against the raw's 30 (of_raw 0.58)")
    match nums.as_slice() {
        [ours, raw, ..] => *raw >= 15.0 && *raw <= 40.0 && *ours < 0.5 * *raw,
        _ => false,
    }
}

/// Why a page may not be called done yet: its last review older than its last change, or what it left of
/// DONE_BLOCKERS. -> words, or None.
fn not_done_yet(page: &Page) -> Option<String> {
    let last = last_review(page);
    if last.is_null() || last["version"] != json!(version(page)) {
        return Some("review this page first: its last review is older than its last change (polish, then fix_all for each language, then review)".into());
    }
    let left: Vec<String> = last["left"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|e| {
            let at = if e["n"].is_null() { "the page".to_string() } else { format!("item {}", e["n"]) };
            e["problems"].as_array().cloned().unwrap_or_default().into_iter().filter(|p| DONE_BLOCKERS.contains(&p["kind"].as_str().unwrap_or("")) || (p["kind"] == "size" && clearly_small(p))).map(move |p| {
                let said = if p["kind"] == "art_lost" { format!("{} ({})", p["measure"].as_str().unwrap_or(""), p["fix"].as_str().unwrap_or("")) } else { p["fix"].as_str().unwrap_or("").to_string() };
                format!("{at} {}: {}", p["kind"].as_str().unwrap_or(""), said.chars().take(220).collect::<String>())
            })
        })
        .collect();
    (!left.is_empty()).then(|| {
        format!(
            "not done: the page's review still finds what the person corrects every time ({}). fix_all applies these; anything you judge right as it is: done again with {{\"anyway\":true,\"said\":\"why\"}}, which the person reads",
            left.join("; ")
        )
    })
}

async fn done(State(app): S, Agent(t): Agent, h: HeaderMap, Query(mut q): Query<Q>, body: Option<Json<Value>>) -> R {
    let body = body.map(|Json(b)| b);
    // (a page ends only once its review is current and clean of what the person keeps correcting)
    let anyway = body.as_ref().is_some_and(|b| b["anyway"] == true && b["said"].as_str().is_some_and(|s| s.trim().len() >= 10));
    // (done on a page while another is the token's: nothing ends there, said as a refusal, not ok: the Fire Punch
    // letterer's p094 to p099 «done» answered ok while p093 still held it)
    // (a short name, `p167`, is its page: its review and its place in one_page are under the whole name)
    if !q.pg.is_empty() {
        q.pg = full_pg(&app, &q.p, &q.ch, &q.pg);
    }
    if !q.pg.is_empty() {
        let here = format!("{}/{}/{}", q.p, q.ch, q.pg);
        if let Some(on) = one_page::on(&t.id, now_ms()).filter(|k| *k != here) {
            let pg = on.rsplit('/').next().unwrap_or(&on).to_string();
            return Err(err(StatusCode::CONFLICT, format!("you are on {pg}, not this page: end it first (done?p=…&ch=…&pg={}), then this one", enc(&pg))));
        }
    }
    if !q.pg.is_empty() && !anyway {
        if let Ok(page) = Page::new(&app.cfg, &q.p, &q.ch, &q.pg) {
            // (Manga LaMa lands while the agent letters: done waits for it here, then reviews what landed; the owner's
            // ask, the Fire Punch testers' agents spent two minutes a page waiting for it before lettering)
            let t0 = std::time::Instant::now();
            let had_lama = !lama_waiting(&app, &page).is_empty();
            while !lama_waiting(&app, &page).is_empty() && t0.elapsed().as_secs() < DONE_LAMA_WAIT_S {
                let (pcs, browsers, _) = app.gpu.connected(Some(&page.project));
                if pcs + browsers == 0 {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_secs(4)).await;
            }
            let left = lama_waiting(&app, &page);
            if !left.is_empty() {
                return Err(err(StatusCode::CONFLICT, format!(
                    "not done: Manga LaMa still has {} on this page ({}); {}. Call done again in a minute",
                    left.len(),
                    left.iter().take(6).cloned().collect::<Vec<_>>().join(", "),
                    if app.gpu.connected(Some(&page.project)).0 + app.gpu.connected(Some(&page.project)).1 == 0 { "no GPU worker is connected now: tell your person (Configuración, PCs con GPU)" } else { "a GPU worker is on it" }
                )));
            }
            // (a review older than the last change: run here, not a refusal to come back with; the Fire Punch testers'
            // scripts swallowed «review this page first» and went on to the next page)
            // (and after Manga LaMa landed, always: its clean may leave the page's version as it was, and done said ok on the
            // review before it, Fire Punch c007 p187)
            let last = last_review(&page);
            if had_lama || last.is_null() || last["version"] != json!(version(&page)) {
                let _ = run_tools(&app, &h, &t, &page, vec![json!({"name": "review", "input": {}})]).await;
            }
            if let Some(why) = not_done_yet(&page) {
                return Err(err(StatusCode::CONFLICT, why));
            }
        }
    }
    let body = body.map(Json);
    // (its page ended: the token may go to the next one)
    let ended = if q.pg.is_empty() { format!("{}/{}", q.p, q.ch) } else { format!("{}/{}/{}", q.p, q.ch, q.pg) };
    one_page::ended(&t.id, if q.p.is_empty() { "" } else { &ended });
    // (a chapter's end: told on its last page, what still waits said of all of it)
    let whole = if q.pg.is_empty() && !q.ch.is_empty() { library::list_pages(&app.cfg.root.join(&q.p), &q.ch) } else { vec![] };
    if let Some(last) = whole.last() {
        q.pg.clone_from(last);
    }
    let key = if q.p.is_empty() || q.ch.is_empty() || q.pg.is_empty() { q.p.clone() } else { format!("{}/{}/{}", q.p, q.ch, q.pg) };
    let sid = if key.contains('/') { format!("{}|{}", t.id, key) } else { t.id.clone() };
    let said: String = body.and_then(|b| b["said"].as_str().map(str::to_string)).unwrap_or_default().chars().take(400).collect();
    // (Máxima calidad: the masks nobody decided are queued as they are, so the person's page never waits for a look that won't come)
    // (a held draft an item has a newer mask for is thrown away, not queued: said by page)
    let pages_now: Vec<String> = if whole.is_empty() { vec![q.pg.clone()] } else { whole.clone() };
    let (mut released, mut stale) = (0usize, serde_json::Map::new());
    for pg in &pages_now {
        if let Ok(p) = Page::new(&app.cfg, &q.p, &q.ch, pg) {
            let (n, old) = chapter::release_held(&app, &p, &format!("agente:{}", t.name));
            released += n;
            if !old.is_empty() {
                stale.insert(pg.clone(), json!(old));
            }
        }
    }
    // (what still waits for Manga LaMa in the work: not finished, the person is told, the agent too)
    let waits: usize = crate::gpu::waiting(&app.cfg.root).iter().filter(|(k, _)| k.0 == q.p).map(|(_, n)| n.len()).sum();
    // (what the agent looked at, for its person: pictures that lasted only on the agent's disk)
    let links = page_of(&app, &q).ok().map(|page| {
        let base_lang = library::project(&app.cfg, &q.p).map(|p| p.base_lang).unwrap_or_else(|_| "es".into());
        let l = looks(&base_of(&app, &h), &t, &page, &base_lang);
        let whole = l[base_lang.as_str()].as_str().unwrap_or_default().to_string();
        json!({"page": whole, "dimmed": format!("{whole}&dim=1"), "expire_in": "7 days"})
    });
    // (this page's own wait, by name: `done` doesn't make a page that still waits finished)
    let of_page = |pg: &str| -> Vec<Value> { Page::new(&app.cfg, &q.p, &q.ch, pg).map(|page| fragment_states(&app, &page)).unwrap_or_default().into_iter().filter(|f| matches!(f["state"].as_str(), Some("queued" | "on a PC" | "arrived"))).map(|f| if whole.is_empty() { f } else { json!({"page": pg, "fragment": f}) }).collect() };
    let here: Vec<Value> = if whole.is_empty() { of_page(&q.pg) } else { whole.iter().flat_map(|pg| of_page(pg)).collect() };
    // (its job ends here: its rounds on these pages start anew for the next one its person asks)
    if !q.ch.is_empty() && !q.pg.is_empty() {
        let pages = if whole.is_empty() { vec![q.pg.clone()] } else { whole.clone() };
        rounds_anew(&app.cfg.root, &q.p, &q.ch, &pages, &format!("agente:{}", t.name));
    }
    emit(&app, &key, json!({"token": sid, "name": t.name, "kind": "done", "said": said, "waiting": waits, "at": now_ms(), "links": links}));
    let (pcs, browsers, _) = app.gpu.connected(Some(&q.p));
    let note = match waits {
        0 => "the person was told: your turn ends here".to_string(),
        n if pcs + browsers == 0 => format!("the person was told their pages are not finished: {n} fragments wait for Manga LaMa. {NO_WORKER}"),
        n => format!("the person was told their pages are not finished: {n} fragments still wait for Manga LaMa on a PC's worker. Say so in your reply; `vget lama 'wait=80'` waits for them"),
    };
    let note = if released > 0 { format!("{released} masks nobody decided were queued for Manga LaMa as they were; {note}") } else { note };
    let dropped: usize = stale.values().filter_map(Value::as_array).map(Vec::len).sum();
    let note = if dropped > 0 { format!("{dropped} held draft mask(s) of an earlier try were thrown away, not queued: their item has a newer mask (`stale_masks`); {note}") } else { note };
    // (the verdict done ended on, said: «ok» alone hid whether the last review was bueno)
    let verdict = if q.pg.is_empty() || !whole.is_empty() { Value::Null } else { Page::new(&app.cfg, &q.p, &q.ch, &q.pg).map(|p| last_review(&p)["verdict"].clone()).unwrap_or(Value::Null) };
    let mut v = json!({"ok": true, "verdict": verdict, "waiting": waits, "not_finished": !here.is_empty() || released > 0, "page_waits": here, "released_masks": released, "note": note, "links": links});
    if dropped > 0 {
        v["stale_masks"] = Value::Object(stale);
    }
    // (what review still says of the place and size, not holding the page: looked at before the next one)
    if !q.pg.is_empty() && whole.is_empty() {
        if let Ok(page) = Page::new(&app.cfg, &q.p, &q.ch, &q.pg) {
            let look: Vec<String> = last_review(&page)["left"]
                .as_array()
                .into_iter()
                .flatten()
                .flat_map(|e| {
                    let n = e["n"].clone();
                    e["problems"].as_array().cloned().unwrap_or_default().into_iter().filter(|p| DONE_LOOK.contains(&p["kind"].as_str().unwrap_or(""))).map(move |p| {
                        format!("item {n} {}: {}", p["kind"].as_str().unwrap_or(""), p["measure"].as_str().unwrap_or("").chars().take(120).collect::<String>())
                    })
                })
                .collect();
            if !look.is_empty() {
                v["look_at"] = json!(look);
                v["note"] = json!(format!("{}. Review still says these of place or size (they don't hold the page; on approved pages most are right as they are): look at them on langs_sheet", v["note"].as_str().unwrap_or("")));
            }
        }
    }
    Ok(Json(v))
}

/// The person's hand on an outside agent, on every page of its link: pause (its next call waits), resume, cancel (its
/// calls are refused and its running jobs stopped, until resumed).
pub async fn live_control(State(app): S, access: crate::api::Access, Json(b): Json<LiveControl>) -> R {
    let tokens = app.agent_tokens.list(None);
    let (name, key) = {
        let mut ss = live().sessions.lock().unwrap();
        // (one on no page yet is the person's by its link's works, as Configuración lists it)
        let theirs = |s: &Session| {
            let link = tokens.iter().find(|t| t.id == s.id);
            crate::projectcfg::live_shown(&s.key, link.map_or(&[][..], |t| &t.projects), link.is_some_and(|t| t.user.is_some() && t.user == access.user), "", |w| access.ok(w))
        };
        let s = ss.get(&b.token).filter(|s| theirs(s)).ok_or_else(|| err(StatusCode::NOT_FOUND, "ese agente no está conectado"))?;
        let (name, key, id) = (s.name.clone(), s.key.clone(), s.id.clone());
        if !matches!(b.action.as_str(), "pause" | "resume" | "cancel") {
            return Err(err(StatusCode::BAD_REQUEST, "action: pause, resume o cancel"));
        }
        for s in ss.values_mut().filter(|s| s.id == id) {
            (s.paused, s.stopped) = match b.action.as_str() {
                "pause" => (true, s.stopped),
                "resume" => (false, false),
                _ => (false, true),
            };
        }
        (name, key)
    };
    let mut canceled = 0;
    if b.action == "cancel" {
        let by = format!("agente:{name}");
        for j in app.queue.list().into_iter().filter(|j| j.by == by && !j.finished() && access.ok(&j.project)) {
            if app.queue.cancel(j.id).is_some() {
                canceled += 1;
            }
        }
    }
    emit(&app, &key, json!({"token": b.token, "name": name, "kind": b.action, "at": now_ms()}));
    Ok(Json(json!({"ok": true, "canceled_jobs": canceled})))
}

// ---- doing the page in one call: what an agent asked "limpia esta página" needs, with nothing read first

#[derive(Deserialize, Default)]
struct FullQ {
    #[serde(default)]
    full: String,
    /// The page link's way of working: `rapido` (the one-minute recipe), `calidad` (several passes); none: both.
    #[serde(default)]
    modo: String,
    /// The page link's part of the work: `tipeo`, `limpieza` or `todo` (none).
    #[serde(default)]
    parte: String,
    /// `&guide=1`: the page's whole guide even if this token read it a moment ago.
    #[serde(default)]
    guide: String,
    /// `&breve=1`: for an agent that knows the way of working: who is who, the page now, its tags, the work's rules
    /// and its items, without the recipe (the owner's ask, the Fire Punch testers' 2-minute pages).
    #[serde(default)]
    breve: String,
    /// `&chapter=1`: the chapter's guide (chapter.rs), for more than one page.
    #[serde(default)]
    chapter: String,
    /// With `chapter`: some of its pages, `p003,p007` or `p003..p007`.
    #[serde(default)]
    pages: String,
}

#[derive(Deserialize, Default)]
struct DoQ {
    #[serde(rename = "do", default)]
    act: String,
    /// do=upscale: 2 or 4.
    #[serde(default)]
    scale: u64,
    /// do=upscale: `clean` upscales the page's clean view; its cleaning goes into the new base.
    #[serde(default)]
    from: String,
    /// do=upscale: `manga`, `fast` or a model's id (auto: by the page), `grayscale` or `color`, and `reduce`, `device`,
    /// `tile`, `fit` (`gpu::UpOpts`). (Not flattened: a query string's numbers wouldn't parse.)
    #[serde(default)]
    model: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    reduce: String,
    #[serde(default)]
    device: String,
    #[serde(default)]
    tile: u32,
    #[serde(default)]
    fit: String,
    #[serde(default)]
    redo: String,
    /// do=upscale: queue it even when the page would end up smaller than its raw.
    #[serde(default)]
    anyway: String,
    /// do=cancel_upscale: which one (none: every one of the page).
    #[serde(default)]
    id: Option<u64>,
    /// The text (fragment number) of a small step: do=clean&n=3.
    #[serde(default)]
    n: Option<u32>,
}

/// The page's texts from its mask (the clean's own, made by the reading): number, kind, what it says, its box (raw
/// px) and whether it is cleaned already.
fn texts_of(app: &App, page: &Page) -> Option<Vec<Value>> {
    let m: Value = serde_json::from_slice(&std::fs::read(page.mask_file()).ok()?).ok()?;
    let cleaned: std::collections::HashSet<u64> = std::fs::read(page.layers_cache())
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v| v["groups"]["clean"]["children"].as_array().cloned())
        .unwrap_or_default()
        .iter()
        .filter_map(|c| c["name"].as_str()?.strip_prefix("fragment_")?.split('_').next()?.parse().ok())
        .collect();
    let _ = app;
    Some(
        m["fragments"]
            .as_array()?
            .iter()
            .filter(|f| f["shapes"].as_array().is_some_and(|a| !a.is_empty()))
            .map(|f| {
                let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
                for sh in f["shapes"].as_array().into_iter().flatten() {
                    for (i, v) in sh.as_array().into_iter().flatten().filter_map(Value::as_f64).enumerate() {
                        if i % 2 == 0 { x0 = x0.min(v); x1 = x1.max(v) } else { y0 = y0.min(v); y1 = y1.max(v) }
                    }
                }
                let n = f["n"].as_u64().unwrap_or(0);
                json!({"n": n, "kind": f["kind"], "text": f["text"], "translation": f["translation"], "box": [x0.round(), y0.round(), x1.round(), y1.round()], "cleaned": cleaned.contains(&n)})
            })
            .collect(),
    )
}

async fn act(State(app): S, Agent(t): Agent, h: HeaderMap, Query(q): Query<Q>, Query(d): Query<DoQ>) -> R {
    let page = page_of(&app, &q)?;
    let redo = matches!(d.redo.as_str(), "1" | "true" | "yes");
    let has_psd = page.psd().exists();
    // the page's groups (from the layer tree cache): what it has already
    let n = |g: &str| -> usize {
        std::fs::read(page.layers_cache()).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).and_then(|v| v["groups"][g]["children"].as_array().map(Vec::len)).unwrap_or(0)
    };
    // the page's PSD at the raw's own size, no AI and no cost
    if d.act == "init" {
        if has_psd {
            return Ok(Json(json!({"ok": true, "job": null, "doing": "nothing: the page has its PSD already"})));
        }
        let step = Step::Init;
        // (free: no wallet, so a studio with no credits left makes it too)
        let job = app.queue.push_for(&page, vec![step], &format!("agente:{}", t.name), None);
        waits_on(job.id);
        return match tokio::time::timeout(std::time::Duration::from_secs(CALL_WAIT), app.queue.wait(job.id)).await {
            Ok(Some(j)) => Ok(Json(json!({"ok": j.state == crate::jobs::State::Done, "job": job_json(&j)}))),
            _ => Err(err(StatusCode::ACCEPTED, format!("still making the PSD: call again in a few seconds (job {})", job.id))),
        };
    }
    // the small steps: the texts of the page, and one text cleaned (the person watches the page clean text by text)
    if d.act == "find" {
        if texts_of(&app, &page).is_none() {
            paid_ai_ok(&app)?;
            let pay = payer(&app, &t, &page.project)?;
            crate::projectcfg::paid_ok(&app, &page.project)?;
            let step = Step::parse("auto:mask").ok_or_else(|| err(StatusCode::INTERNAL_SERVER_ERROR, "bad step"))?;
            let job = app.queue.push_for(&page, vec![step], &format!("agente:{}", t.name), Some(pay));
            waits_on(job.id);
            match tokio::time::timeout(std::time::Duration::from_secs(CALL_WAIT), app.queue.wait(job.id)).await {
                Ok(Some(j)) if j.state == crate::jobs::State::Done => {}
                Ok(Some(j)) => return Err(err(StatusCode::INTERNAL_SERVER_ERROR, format!("reading the page failed: {}", j.error.unwrap_or_default()))),
                _ => return Err(err(StatusCode::ACCEPTED, format!("still reading the page: call do=find again in a few seconds (job {})", job.id))),
            }
        }
        let texts = texts_of(&app, &page).unwrap_or_default();
        return Ok(Json(json!({"ok": true, "texts": texts, "next": "clean them one by one, each its own call: &do=clean&n=<n> (the person watches each one go)"})));
    }
    if d.act == "clean" {
        if let Some(n) = d.n {
            let texts = texts_of(&app, &page).ok_or_else(|| err(StatusCode::CONFLICT, "the page's texts are not found yet: call &do=find first"))?;
            let f = texts.iter().find(|f| f["n"].as_u64() == Some(n as u64)).ok_or_else(|| err(StatusCode::NOT_FOUND, format!("no text {n} on this page: &do=find lists them")))?;
            emit(&app, &page.key(), json!({"token": format!("{}|{}", t.id, page.key()), "name": t.name, "kind": "where", "box": f["box"], "at": now_ms()}));
            let before = lama_waiting(&app, &page);
            let j = run_job(&app, &page, &t, json!([{"op": "clean_fragment", "n": n}])).await?;
            // (a text on the drawing waits for Manga LaMa in the person's browser or on their PC: said so)
            let waits = std::fs::read(page.dir.join(".capikoma").join("pending").join(&page.chapter).join(format!("{}.json", page.page)))
                .ok()
                .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                .is_some_and(|v| v.to_string().contains(&format!("fragment_{n}_")));
            let mut v = json!({"ok": j.state == crate::jobs::State::Done, "n": n, "text": f["text"], "job": job_json(&j),
                "note": if waits { "on drawing: Manga LaMa redraws it on a GPU worker (a person's browser or PC) in a moment" } else { "erased" }});
            tell_no_worker(&app, &page, &before, &mut v);
            return Ok(Json(v));
        }
    }
    // an upscale still waiting taken off the tray (one a PC holds: its result is refused when it arrives)
    if d.act == "cancel_upscale" {
        let ups: Vec<crate::gpu::Upscale> = app.gpu.waiting_upscales(Some(&page.project)).into_iter().filter(|u| u.chapter == page.chapter && u.page == page.page && d.id.is_none_or(|id| u.id == id)).collect();
        if ups.is_empty() {
            return Err(err(StatusCode::NOT_FOUND, format!("no upscale {}waits for this page: `page` lists its `upscales`", d.id.map_or(String::new(), |id| format!("{id} "))))); 
        }
        for u in &ups {
            crate::api::cancel_upscale(&app, u)?;
        }
        return Ok(Json(json!({"ok": true, "canceled": ups.iter().map(|u| u.id).collect::<Vec<_>>(), "doing": "taken off the queue: no PC will make it, the page stays as it is"})));
    }
    // an upscale only when the person asked for it and of what the work upscales: a PC's GPU makes it, the page takes its size
    if d.act == "upscale" {
        let clean = d.from == "clean";
        if d.scale != 0 && d.scale != 2 && d.scale != 4 {
            return Err(err(StatusCode::BAD_REQUEST, "do=upscale takes &scale=2 or &scale=4 (none: the work's), and the person having asked for it"));
        }
        if let Some(why) = crate::projectcfg::upscale_refused(&app.cfg.root, &page.project, clean, d.scale) {
            return Err(err(StatusCode::FORBIDDEN, format!("do=upscale refused: {why} {}", crate::projectcfg::escalado_for_agents(&app.cfg.root, &page.project))));
        }
        // (the scale asked, else the work's: the Fire Punch letterer's &scale=4 came out x2, the work's, unsaid)
        let scale = if d.scale != 0 { d.scale } else { crate::projectcfg::upscale_defaults(&app.cfg.root, &page.project).unwrap_or_default().scale_or_2() };
        if !has_psd {
            app.queue.init_missing(&page);
        }
        let opts = crate::gpu::UpOpts { reduce: d.reduce.clone(), device: d.device.clone(), tile: d.tile, fit: d.fit.clone() };
        opts.check().map_err(|e| err(StatusCode::BAD_REQUEST, format!("do=upscale: {e}")))?;
        // (a PC with an older Capishot can't resample: it would fail it, and the next one too)
        if !opts.fit.is_empty() && !app.gpu.can_fit(&page.project) {
            return Err(err(StatusCode::CONFLICT, "do=upscale not queued: no PC connected now can do &fit= (it needs the Capikoma app's own Capishot, newer than theirs). Leave &fit= out, or tell your person to update the app on their PC"));
        }
        let sized = crate::rawsize::Sized::of_page(&page, clean, scale, &opts).await;
        if let Some(why) = page.clean_upscale_blocked(sized.times(&page, clean)).filter(|_| clean) {
            return Err(err(StatusCode::CONFLICT, format!("do=upscale&from=clean: {why}")));
        }
        // (a page smaller than its raw is asked again with &anyway=1; one not a whole number of times it, said)
        let raw = page.raw_size().map_or([1, 1], |(w, h)| [w, h]);
        // (the page at the end over its raw: a double page reduced first came out x2 where x4 was asked, and the
        // Fire Punch letterer waited 25 min for x4)
        let times = f64::from(sized.out[0]) / f64::from(raw[0].max(1));
        let warning = sized.warning(raw).or_else(|| {
            (!clean && (times - scale as f64).abs() > 0.05).then(|| format!("the page will be x{times:.2} its raw, not the x{scale} asked: it is reduced before the model ({}), so wait for x{times:.2}", sized.reduce_to.map_or("its size".to_string(), |r| format!("to {}x{} px", r[0], r[1]))))
        });
        if sized.out[0] < raw[0] && !matches!(d.anyway.as_str(), "1" | "true" | "yes") {
            return Err(err(StatusCode::CONFLICT, format!("do=upscale not queued: {}. Tell your person; if they still want it, call again with &anyway=1", warning.unwrap_or_default())));
        }
        let or_auto = |v: &str| if v.is_empty() { "auto".to_string() } else { v.to_string() };
        let id = crate::api::ask_upscale(&app, &page, scale, "studio", &or_auto(&d.model), &or_auto(&d.content), &format!("agente:{}", t.name), if clean { "clean" } else { "" }, "", &opts)?;
        let of = if clean { "the page's clean view, whose cleaning goes into the new base (its clean layers go: Revertir on Base brings them back): the page will be its size now" } else { "the raw: the page will be raw" };
        return Ok(Json(json!({"ok": true, "upscale": id, "scale": scale, "times": (times * 100.0).round() / 100.0, "reduced_to": sized.reduce_to, "page_will_be": sized.out, "warning": warning, "doing": format!("queued for a PC of the team, from {of} x {scale}, everything on it following; every size you read changes, raw px stay")})));
    }
    let (step, doing) = match d.act.as_str() {
        "clean" => {
            if has_psd && n("clean") > 0 && !redo {
                return Ok(Json(json!({"ok": true, "job": null, "doing": "nothing: the page is clean already", "hint": "add &redo=1 to clean it again from scratch"})));
            }
            (format!("auto:clean,local{}", if redo { ",redo" } else { "" }), "cleaning the page: the original lettering found, marked and erased (on drawing, redrawn by the person's GPU)")
        }
        // a page already cleaned (by an agent's own tools too) is never cleaned again by it: only lettered
        "texts" => if has_psd && n("clean") > 0 {
            ("auto:all,local,noclean".to_string(), "lettering the page over its clean (kept as it is): every language's texts")
        } else {
            ("auto:all,local".to_string(), "lettering the page: cleaned first (it had no clean), then every language's texts")
        },
        "translate" => ("translate".to_string(), "translating the base language's texts to the work's other languages"),
        "check" => (String::new(), "checking the finished page: a comment for each problem"),
        "fix" => (String::new(), "fixing the page's open comments"),
        "" if !app.cfg.paid_ai => return Err(err(StatusCode::BAD_REQUEST, "do: init (the rest is done with the free tools: measure detect, then POST tools)")),
        "" => return Err(err(StatusCode::BAD_REQUEST, "do: init, find, clean (&n=<text>), texts, translate, check, fix or upscale (&scale=2|4, only when the person asked)")),
        o => return Err(err(StatusCode::BAD_REQUEST, format!("unknown do={o}: init, find, clean (&n=<text>), texts, translate, check, fix or upscale (&scale=2|4, only when the person asked)"))),
    };
    if (d.act == "check" || d.act == "fix" || d.act == "translate") && !has_psd {
        return Err(err(StatusCode::CONFLICT, "the page has no PSD yet: do=clean or do=texts first"));
    }
    paid_ai_ok(&app)?;
    let pay = payer(&app, &t, &page.project)?;
    crate::projectcfg::paid_ok(&app, &page.project)?;
    let step = match d.act.as_str() {
        "check" => Step::Edit(json!([{"op": "check"}])),
        "fix" => Step::Edit(json!([{"op": "ai_fix"}])),
        _ => Step::parse(&step).ok_or_else(|| err(StatusCode::INTERNAL_SERVER_ERROR, "bad step"))?,
    };
    let job = app.queue.push_for(&page, vec![step], &format!("agente:{}", t.name), Some(pay));
    let host = h.get("x-forwarded-host").or_else(|| h.get(header::HOST)).and_then(|v| v.to_str().ok()).unwrap_or("localhost");
    let proto = h.get("x-forwarded-proto").and_then(|v| v.to_str().ok()).unwrap_or(if host.starts_with("localhost") || host.starts_with("127.") { "http" } else { "https" });
    let mut v = json!({
        "ok": true, "job": job.id, "doing": doing,
        "watch": format!("{proto}://{host}{}/agent/v1/jobs/{}", app.cfg.base_path, job.id),
        "note": "started: the person sees it happen live in Capikoma. Tell them it is under way; GET watch for when it ends",
    });
    // (a clean leaves what is on the drawing for Manga LaMa)
    let (pcs, browsers, _) = app.gpu.connected(Some(&page.project));
    if matches!(d.act.as_str(), "clean" | "texts") && pcs + browsers == 0 {
        v["compute"] = json!(NO_WORKER);
    }
    Ok(Json(v))
}

// ---- the index

/// A query value, percent-encoded.
fn enc(v: &str) -> String {
    v.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

const INDEX: &str = include_str!("agentapi.md");

/// When to ask the person and which tool when: written once, in the guide and in both skills (`{ASKING}`).
const ASKING: &str = include_str!("agentask.md");

/// The guide's paid parts (`<!--paid-->…<!--/paid-->`) kept only while the server has Capikoma's paid AI on (and the
/// `<!--free-->` ones only while it's off), with the asking section where `{ASKING}` stands.
fn paid_parts(text: &str, on: bool) -> String {
    tagged(&tagged(&text.replace("{ASKING}", ASKING), "paid", on), "free", !on)
}

/// The DeepSeek block of the outside agents' message (the app copies the same file): Capibot reads it too.
const DEEPSEEK_BLOCK: &str = include_str!("../native/app/src/agent_blocks/deepseek.md");
/// What Capibot is told before the outside agents' own instructions.
const CAPIBOT_PREFACE: &str = include_str!("capibot.md");

/// Capibot's instructions (capibot.rs): its preface, then exactly what an outside agent on DeepSeek reads: the model
/// block, the guide and the skill, from the same files, so they never drift apart.
pub fn capibot_instructions(app: &App, base: &str) -> String {
    let paid = app.cfg.paid_ai;
    format!(
        "{}\n\n{}\n\n# La guía del API (lo que dice de tokens, curl, archivos y v.sh es para otros agentes: tú usas tus herramientas)\n\n{}\n\n# El skill de arreglos finales\n\n{}",
        CAPIBOT_PREFACE.trim(),
        DEEPSEEK_BLOCK.trim().replace("{api}", base),
        paid_parts(INDEX, paid).replace("{BASE}", base),
        paid_parts(SKILL, paid).replace("{BASE}", base)
    )
}

/// What an agent is doing now, by its token: its last call's words and its page. (Capibot's state on the screens.)
pub fn doing(token: &str) -> Option<(String, String)> {
    live().sessions.lock().unwrap().values().filter(|s| s.id == token && !s.what.is_empty()).max_by_key(|s| s.last).map(|s| (s.what.clone(), s.key.clone()))
}

/// `all`, names, or `a..b` of a chapter's pages (the chapter guide's `pages`). -> (those pages in order, the unknown).
pub fn chosen_pages(all: &[String], said: &str) -> (Vec<String>, Vec<String>) {
    chapter::chosen(all, said)
}

/// An agent's job on these pages ended (its `done`, a Capibot run's end): the rounds of fixes it had there start anew
/// for its next job (review.py's memo: `.capikoma/review/<ch>/<pg>.json`, `round` and `over`, only where they are
/// `by`'s). Without it the same agent asked again on a page it took to its last round was refused everything, page_auto
/// too: a second Capibot run there did nothing (bot11, Fire Punch p017). -> the pages whose rounds were reset.
pub fn rounds_anew(root: &std::path::Path, project: &str, ch: &str, pages: &[String], by: &str) -> Vec<String> {
    let mut out = vec![];
    for pg in pages {
        let path = root.join(project).join(".capikoma").join("review").join(ch).join(format!("{pg}.json"));
        let Some(mut m) = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else { continue };
        if m["by"].as_str() != Some(by) || m["round"].as_u64().unwrap_or(0) == 0 {
            continue;
        }
        m["round"] = json!(0);
        m["over"] = json!(0);
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, m.to_string()).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
            out.push(pg.clone());
        }
    }
    out
}

/// A Capibot run ended (capibot.rs): its unfinished jobs stopped when it didn't end by itself, and its card told it ended,
/// with why, as an outside agent's `done`.
pub fn capibot_ended(app: &App, t: &Token, said: &str, stopped: bool) {
    {
        let mut l = ENDED_CAPIBOTS.lock().unwrap();
        l.push(t.id.clone());
        let n = l.len();
        if n > 200 {
            l.drain(..n - 200);
        }
    }
    let by = format!("agente:{}", t.name);
    if stopped {
        for j in app.queue.list().into_iter().filter(|j| j.by == by && !j.finished() && t.projects.contains(&j.project)) {
            app.queue.cancel(j.id);
        }
    }
    for s in live().sessions.lock().unwrap().values().filter(|s| s.id == t.id) {
        emit(app, &s.key, json!({"token": s.token, "name": t.name, "kind": "done", "said": said, "waiting": 0, "at": now_ms()}));
    }
}

/// A text's parts marked `<!--tag-->…<!--/tag-->`: kept (without the marks) when `on`, else left out.
fn tagged(text: &str, tag: &str, on: bool) -> String {
    let (open, close) = (format!("<!--{tag}-->"), format!("<!--/{tag}-->"));
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find(&open) {
        out.push_str(&rest[..i]);
        let after = &rest[i + open.len()..];
        let Some(j) = after.find(&close) else { rest = after; break };
        if on {
            out.push_str(&after[..j]);
        }
        rest = &after[j + close.len()..];
    }
    out.push_str(rest);
    out
}

/// Who pays something paid an agent asks on `project`: the work's scan's balance, as its person may spend it (api.rs `pay`:
/// the same start rule as a person's; the password's token as the password).
fn payer(app: &App, t: &Token, project: &str) -> Result<crate::credits::Payer, ApiError> {
    let u = person(app, t).map_err(|e| err(StatusCode::FORBIDDEN, e))?;
    let who = u.as_ref().map(|u| u.handle()).unwrap_or_else(|| format!("agente:{}", t.name));
    // (what Capibot spends shows in the scan's billing as Capibot's, asked by its person)
    let who = if t.capibot > 0 { crate::capibot::payer_name(&who) } else { who };
    crate::api::pay::start(app, u.map(|u| u.id), &who, project)
}

/// Capikoma's own paid AI steps, refused (in English, for the agent) while the server has them off.
fn paid_ai_ok(app: &App) -> Result<(), ApiError> {
    if app.cfg.paid_ai {
        return Ok(());
    }
    Err(err(StatusCode::FORBIDDEN, "Capikoma's own paid AI is not available on this server: work with the free tools (measure detect, then POST tools; see the page link's guide)"))
}

async fn index(State(app): S, who: Option<axum::Extension<Agent>>, h: HeaderMap, Query(q): Query<Q>, Query(d): Query<DoQ>, Query(full): Query<FullQ>) -> Response {
    // the page's link with &do=…: done at once (the one call an agent told "limpia esta página" makes; `watch` let it in)
    if !d.act.is_empty() {
        return match who {
            Some(axum::Extension(a)) => act(State(app), a, h, Query(q), Query(d)).await.into_response(),
            None => err(StatusCode::UNAUTHORIZED, Refused::Missing.said()).into_response(),
        };
    }
    // the guide is readable without a token (an agent may fetch it first); with a token it also shows the page
    let refused = who.is_none().then(|| app.agent_tokens.check(bearer(&h)).err()).flatten();
    let host = h.get("x-forwarded-host").or_else(|| h.get(header::HOST)).and_then(|v| v.to_str().ok()).unwrap_or("localhost");
    // behind the proxy the scheme comes in x-forwarded-proto; reached directly (a local server), plain http
    let proto = h.get("x-forwarded-proto").and_then(|v| v.to_str().ok()).unwrap_or(if host.starts_with("localhost") || host.starts_with("127.") { "http" } else { "https" });
    let base = format!("{proto}://{host}{}/agent/v1", app.cfg.base_path);
    let body = paid_parts(INDEX, app.cfg.paid_ai).replace("{BASE}", &base);
    let said = refused.as_ref().map(|r| format!("> **{}**\n\n", r.said())).unwrap_or_default();
    // (more than one page, or only the translation: the whole in one guide, its pages side by side)
    if !full.chapter.is_empty() || (full.parte == "guion" && !q.ch.is_empty()) {
        let mut full = full;
        if full.pages.is_empty() {
            full.pages.clone_from(&q.pg);
        }
        let t = who.as_ref().map(|a| &a.0 .0);
        return match chapter::guide(&app, t, &q, &full, &base).await {
            Ok(text) => ([(header::CONTENT_TYPE, "text/markdown; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], format!("{said}{text}")).into_response(),
            Err(e) => e.into_response(),
        };
    }
    // (a link to a work or a chapter asks what's in it, not the reference)
    if let (Some(axum::Extension(Agent(t))), true, true) = (&who, !q.p.is_empty(), q.pg.is_empty() && full.full.is_empty()) {
        if work_refused(&app, t, &q.p).is_none() {
            return if q.ch.is_empty() { chapters(State(app), Query(q)).await.into_response() } else { pages(State(app), Query(q)).await.into_response() };
        }
    }
    if !q.p.is_empty() && !q.ch.is_empty() && !q.pg.is_empty() {
        // a link for one page: the loop (an agent reads it in a moment and acts); &full=1: the reference alone (the
        // agent read the loop already: f6 read it twice, 7.7 kB more)
        if !matches!(h.get("x-capikoma-full").and_then(|v| v.to_str().ok()), Some("1")) && full.full.is_empty() {
            let base_lang = library::project(&app.cfg, &q.p).map(|p| p.base_lang).unwrap_or_else(|_| "es".into());
            // (the raw's own size up front: the one coordinate space; Haiku read a picture's px as the raw's)
            let raw = page_of(&app, &q).ok().and_then(|p| p.raw_size());
            let mut short = page_guide(&base, &q, &base_lang, app.cfg.paid_ai, &full.modo, &full.parte, raw);
            // (with a good token: the page's PSD, detect's items and the rules in short, in this same answer)
            if let Some(axum::Extension(Agent(t))) = &who {
                match work_refused(&app, t, &q.p) {
                    Some(why) => short = format!("> **This token can't open the page**: {why}\n\n{short}"),
                    None => {
                        if let Ok(page) = page_of(&app, &q) {
                            let first = first_contact(&app, t, &page, &base_lang).await;
                            short = if !full.breve.is_empty() {
                                format!("# Capikoma · page {} of {} ({}), short: the recipe as you know it (`&guide=1` gives it whole)\n\n{}\n{first}\n", q.pg, q.ch, q.p, cheat_sheet(&base, &q, &base_lang, &crate::library::project(&app.cfg, &q.p).map(|p| p.langs).unwrap_or_default()))
                            } else if guide_seen(&t.id, &q.p, &full.modo, &full.parte) && full.guide.is_empty() {
                                guide_again(&q, &base, &first, tags_seen(&t.id, &q.p, &crate::script::tags(&page.dir)))
                            } else {
                                with_page_first(&short, &first)
                            };
                            // (who is who, first and every time: an agent new to the work set Neneto as a man in Fire Punch c007
                            // p167; her line was in the rules at the guide's foot)
                            let rules_text = std::fs::read_to_string(app.cfg.root.join(&page.project).join("rules.yaml")).unwrap_or_default();
                            short = format!("{}{short}", who_brief(&rules_text, &base_lang));
                        }
                    }
                }
            }
            return ([(header::CONTENT_TYPE, "text/markdown; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], format!("{said}{short}")).into_response();
        }
    }
    let lines = tools_catalog(State(app.clone())).await.map(|Json(v)| tool_lines(&v)).unwrap_or_default();
    ([(header::CONTENT_TYPE, "text/markdown; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], format!("{said}{body}{}", lines.replace("{BASE}", &base))).into_response()
}

/// Every tool in a line, to find it: `GET tools/doc?name=…` has the rest.
fn tool_lines(catalog: &Value) -> String {
    let mut out = String::from("\n## Every tool in a line (`GET {BASE}/tools/doc?name=reletter`: one's details)\n\n");
    for t in catalog["tools"].as_array().into_iter().flatten() {
        let does = t["description"].as_str().unwrap_or("");
        let first: String = does.split(". ").next().unwrap_or("").chars().take(140).collect();
        out.push_str(&format!("- `{}`: {first}\n", t["name"].as_str().unwrap_or("")));
    }
    out
}

/// What a token is and may do, for the agent to say back to its person in words.
async fn me(State(app): S, Agent(t): Agent) -> R {
    let works = works_open(&app, &t);
    let all = t.projects.iter().any(|p| p == "*");
    let may: Vec<Value> = perms::ALL.iter().filter(|p| t.may(**p)).map(|p| json!({"id": p.id(), "name": p.name(), "says": p.says()})).collect();
    let not: Vec<Value> = perms::ALL.iter().filter(|p| !t.may(**p) && (app.cfg.paid_ai || **p != Perm::Spend)).map(|p| json!({"id": p.id(), "name": p.name(), "says": p.says()})).collect();
    let days_left = (t.expires > 0).then(|| t.expires.saturating_sub(now_ms()).div_ceil(24 * 3_600_000));
    let names = |l: &[Value]| l.iter().filter_map(|p| p["name"].as_str()).collect::<Vec<_>>().join(", ");
    let said = format!(
        "Token «{}»: abre {}{}. Puede: {}. No puede: {}. {}",
        t.name,
        if all { format!("todas las obras de su persona ({} ahora)", works.len()) } else { format!("{} obra(s): {}", works.len(), works.join(", ")) },
        if t.new_works && !all { ", y las obras nuevas que cree su persona" } else { "" },
        names(&may),
        if not.is_empty() { "nada más".to_string() } else { names(&not) },
        days_left.map_or("No caduca.".to_string(), |d| format!("Caduca en {d} día(s).")),
    );
    // (the parts of the work this token can do on its own)
    let parts: Vec<&str> = [("tipeo", t.may(Perm::Texts)), ("limpieza", t.may(Perm::Clean)), ("todo", t.may(Perm::Texts) && t.may(Perm::Clean))].iter().filter(|x| x.1).map(|x| x.0).collect();
    let said = if t.may(Perm::Texts) && !t.may(Perm::Clean) { format!("{said} Puede tipear las páginas sobre la raw, sin limpiarlas (solo tipeo): la limpieza queda para otro.") } else { said };
    // (t6's agent learned there was no PC after its wait: cleaning's masks need one, the type doesn't)
    let (pcs, browsers, _) = app.gpu.connected(None);
    // (each work's escalado, so that nobody is asked what its owner decided)
    let ups: Vec<String> = works.iter().map(|w| format!("{w}: {}", escalado_words(&app.cfg.root, w))).collect();
    let said = if ups.is_empty() { said } else { format!("{said} Escalado: {}.", ups.join("; ")) };
    let said = if pcs + browsers == 0 { format!("{said} Ahora no hay ninguna PC con GPU conectada: el tipeo no la necesita; las máscaras de la limpieza esperan a que se conecte una.") } else { said };
    Ok(Json(json!({"name": t.name, "by": t.by, "gpu_online": pcs + browsers > 0, "works": works, "all_works": all, "new_works": t.new_works, "may": may, "may_not": not, "expires": t.expires, "days_left": days_left, "parts": parts, "jobs": jobs_of(&t), "said": said,
        "next": "say this back to the person in plain words; a call this token can't make answers 403 with the words to ask for it"})))
}

/// A work's escalado in a few words of Spanish (`me`'s `said`, which the agent says back).
fn escalado_words(root: &std::path::Path, p: &str) -> String {
    let d = crate::projectcfg::upscale_defaults(root, p).unwrap_or_default();
    match d.escalado {
        crate::projectcfg::Escalado::No => "no se escala".into(),
        crate::projectcfg::Escalado::Raw => format!("la raw {}x, antes de limpiar", d.scale_or_2()),
        crate::projectcfg::Escalado::Clean => format!("la limpia {}x, después de limpiar", d.scale_or_2()),
    }
}

/// What a token can do, by the jobs a person asks for: each job, whether it can, what it lacks in the words to ask for it.
fn jobs_of(t: &Token) -> Value {
    let jobs: [(&str, &str, &[Perm], &str); 4] = [
        ("solo tipeo", "tipeo", &[Perm::Texts], "`&parte=tipeo`: guion, `type_auto`, fixes, `undo` and `dismiss` of your own text. No clean, no Manga LaMa, no upscale"),
        ("solo limpieza", "limpieza", &[Perm::Clean], "`&parte=limpieza`: `clean_items`, `ai_mask`, `ai_remove`, `undo` of your clean. No guion, no texts"),
        ("todo", "todo", &[Perm::Texts, Perm::Clean], "guion, `page_auto`, fixes of texts and cleans"),
        ("escalar", "escalar", &[Perm::Upscale], "`do=upscale`, only when your person asks and only what the work's escalado upscales (each work says it)"),
    ];
    Value::Array(
        jobs.iter()
            .map(|(job, id, need, what)| {
                let lacks: Vec<&str> = need.iter().filter(|p| !t.may(**p)).map(|p| p.name()).collect();
                let mut v = json!({"job": job, "id": id, "can": lacks.is_empty(), "does": what});
                if !lacks.is_empty() {
                    v["lacks"] = json!(lacks);
                    v["ask"] = json!(format!("ask your person to turn on «{}» for this token", lacks.join("» and «")));
                }
                v
            })
            .collect(),
    )
}

/// The page's state, items and rules right after the guide's first calls, before the recipe (QP4 yeo p001's
/// `head -c 20000` cut the item list when it came at the end).
/// How long a token's reading of a guide counts: a run's next page gets only what's that page's.
const GUIDE_READ: std::time::Duration = std::time::Duration::from_secs(3 * 3600);

/// Whether this token read this guide (this work, mode and part, this version of its text) a moment ago; noted either
/// way. Kept in memory: a server restarted just sends it whole.
fn guide_seen(token: &str, p: &str, modo: &str, parte: &str) -> bool {
    use std::hash::{Hash, Hasher};
    static READ: std::sync::Mutex<Option<std::collections::HashMap<u64, std::time::Instant>>> = std::sync::Mutex::new(None);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (token, p, modo, parte, PAGE_GUIDE, TRANSLATING).hash(&mut h);
    let key = h.finish();
    let now = std::time::Instant::now();
    let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
    let read = read.get_or_insert_with(Default::default);
    read.retain(|_, at| now.duration_since(*at) < GUIDE_READ);
    read.insert(key, now).is_some()
}

/// Whether this token read the work's tags as they are now; noted either way. A later page says them only when they changed.
fn tags_seen(token: &str, p: &str, tags: &[crate::script::Tag]) -> bool {
    use std::hash::{Hash, Hasher};
    static READ: std::sync::Mutex<Option<HashMap<(String, String), u64>>> = std::sync::Mutex::new(None);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    serde_json::to_string(tags).unwrap_or_default().hash(&mut h);
    let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
    read.get_or_insert_with(Default::default).insert((token.to_string(), p.to_string()), h.finish()) == Some(h.finish())
}

/// A later page of a run: what's its own, and how to have the rest; the work's tags only when they changed since it read them.
fn guide_again(q: &Q, base: &str, first: &str, tags_same: bool) -> String {
    // (the work's rules too are as they were)
    let cut = |text: &str, from: &str| match text.find(from) {
        Some(i) => {
            let after = &text[i + from.len()..];
            let end = after.find("\n## ").map_or(text.len(), |j| i + from.len() + j + 1);
            format!("{}{}", &text[..i], &text[end..])
        }
        None => text.to_string(),
    };
    let first = cut(first, "## The work's rules, in short");
    let first = if tags_same { cut(&first, TAGS_HEAD) } else { first };
    format!(
        "# Capikoma · page {pg} of {ch} ({p})\n\nMore pages to do? The next one, one page at a time, done and looked at before the one after it (chapter mode, `GET {base}/?p={pe}&ch={ce}&chapter=1`, only if your person asks for the whole chapter at once). The recipe, the work's rules and its tags are the ones you read for the last page{changed}; `&guide=1` gives them whole. Start commands with `. ~/.config/capikoma/v.sh {pq} && ` (another chapter: `curl -sS '{base}/v.sh?p={pe}&ch={ce}&pg={pq}' -o ~/.config/capikoma/v.sh` first).\n{first}\n",
        pg = q.pg,
        ch = q.ch,
        p = q.p,
        pq = enc(&q.pg),
        pe = enc(&q.p),
        ce = enc(&q.ch),
        changed = if tags_same { "" } else { ", but for its tags, changed since: below" },
    )
}

fn with_page_first(guide: &str, page: &str) -> String {
    match guide.find("\n**Start every command") {
        Some(i) => format!("{}{page}\n\n## How to work\n{}", &guide[..i], &guide[i..]),
        None => format!("{guide}{page}"),
    }
}

/// The studio's rules of translating: one text the guide and the chapter translator (pipeline/psd/translate.py) both read; the
/// translator leaves out what's marked `agente` (the agent's tools).
const TRANSLATING: &str = include_str!("../pipeline/psd/translating.md");

/// The page link's guide: the shell helpers, how to translate, the calls, the two ways of working (fast: one page_auto
/// call, one look, one call of fixes; quality: context, page_auto, every item up close, rounds of fixes until review
/// and the agent agree) and the reply. `&modo=rapido|calidad` keeps one way; `&full=1` answers the reference (every
/// tool's details) instead.
const PAGE_GUIDE: &str = r#"# Capikoma · page {PG} of {CH} ({P})

**One page at a time, always** (your person's rule): a page done well, looked at up close beside the raw and finished, then the next. Chapter mode (`&chapter=1`) only when your person asks in so many words for the whole chapter at once. More than one page asked: this guide, for each page in turn. Only when your person asks for a whole chapter at once: `GET {CHAPTER}`, the server doing the pages side by side (with the same `&modo=`, `&parte=`; some pages: `&pages=p003..p007`).** What follows is for one page, or a fix.

Base language: {LANG}. Only this HTTP API, free; whoever has the page open sees each change land. The page's items, tags and rules come right after the first calls. A tool's details: `vget tools/doc 'name=reletter'`; every tool in a line, the rest of the API: `GET {AT}&full=1`.

<!--todo-->**Your first calls, in this order** (read the rest while they work): (1) the helpers, once: `mkdir -p ~/.config/capikoma; curl -sS '{BASE}/v.sh?{CQ}&pg={PGQ}' -o ~/.config/capikoma/v.sh; . ~/.config/capikoma/v.sh && vget view 'view=raw&w=1400' raw.jpg && echo "$VD"`;
(2) `vput guion.json` with your translation of the items (below; every language of the work at once: `?lang=`); (3) **the clean in one pass**: `vrun find.json find` with `{"calls":[{"name":"find_text","input":{}}]}`: find.jpg boxes every block of text in the colour of the way it will be cleaned (globo, relleno, color, ia); look at it once beside raw.jpg; (4) `vrun go.json go` with `{"calls":[{"name":"clean_selection","input":{"keep":"all"}},{"name":"type_auto","input":{}}]}`, setting the blocks right in its input as you saw them (`"drop":["b7"]` not text, `"methods":{"b3":"ia"}` a sound on the drawing, `"add":[{"box":[x0,y0,x1,y1],"method":"ia","n":6}]` one it missed); (5) the other languages: `{"name":"replicate","input":{"to":["pt","en"],"finish":true}}`. page_auto (below) does the same balloon by balloon, slower: only when find_text can't run. Before these only what the translation needs: raw.jpg (in Maximum quality the scene too); no measures, no other views.
<!--/todo--><!--tipeo-->**Only the type (`&parte=tipeo`): your first calls, in this order**: (1) the helpers, once: `mkdir -p ~/.config/capikoma; curl -sS '{BASE}/v.sh?{CQ}&pg={PGQ}' -o ~/.config/capikoma/v.sh; . ~/.config/capikoma/v.sh && vget view 'view=raw&w=1400' raw.jpg && echo "$VD"`;
(2) `vput guion.json` with your translation of the items (below); (3) `vrun auto.json auto` with `{"calls":[{"name":"type_auto","input":{}}]}` (about 30 s); (4) `vdim auto`, one look at auto.jpg and dim.jpg beside raw.jpg; (5) one call of fixes ending in review; `POST done`; your reply. **The raw's letters stay under your text and that is the result.** Do not clean, ask for Manga LaMa or upscale, whatever state the page is in: the clean is someone else's, before or after you.
<!--/tipeo--><!--limpieza-->**Only the clean (`&parte=limpieza`): your first calls, in this order**: (1) the helpers, once: `mkdir -p ~/.config/capikoma; curl -sS '{BASE}/v.sh?{CQ}&pg={PGQ}' -o ~/.config/capikoma/v.sh; . ~/.config/capikoma/v.sh && vget view 'view=raw&w=1400' raw.jpg && echo "$VD"`;
(2) `vrun find.json find` with `{"calls":[{"name":"find_text","input":{}}]}`, one look at find.jpg beside raw.jpg; (3) `vrun go.json go` with `{"calls":[{"name":"clean_selection","input":{"keep":"all"}}]}`, the blocks set right in its input (`drop`, `methods`, `add`); (4) `vget lama 'wait=80'` until nothing waits. No guion, no texts: a text someone typed stays where it is, with its words, while its letters go.
<!--/limpieza-->
**Start every command with `. ~/.config/capikoma/v.sh && `**: it works from any folder and goes to the page's own (`$VD`, an absolute path for what you write there). Another page of this chapter: `. ~/.config/capikoma/v.sh p002 && `. A body is JSON in a UTF-8 file sent with `--data-binary @body.json`, never accents in a command line. `vput`, `vrun`, `vlama`, `vsum`, `vstat` (`vstat 1,2` for those items), `vget`, `vpost`, `vzoom`, `vraw`<!--tipeo-->, `vdim`<!--/tipeo--> say how they're used with no arguments. `vrun` and `vlama` already print the summary; `vget` with a file says where it saved it. The token is `$CAPIKOMA_AUTH` if set (a file with the header), else `~/.config/capikoma/auth`; none: ask your person for an API token (Capikoma, Configuración, API para agentes, Nuevo token), never in an address. A 403 names what your token lacks: ask for it in those words, they change the same token (`GET me` says it by job). A 401: it ended: stop and say so.

**A page's name is its file's**: URL-encode it in `pg=`, read no order from it; the chapter's list is the order: `vget pages`, with where each page stands.

**Tags carry a look through the work.** They're listed below, with their look: read them before lettering. A fix for a kind of text goes to its tag: `{"name":"tag_from_text","input":{"n":3,"tag":"GRITO"}}` after you set the text as it should look; every text that follows that tag, here and on the work's pages, follows, and later pages are lettered in it with no call. `edit_text` and `text_style` are for an exception. A look of this work's own (a yellow shout) is a new tag, on the first page it appears. On a later page the tags are already right: don't fix look text by text.
<!--ambos-->
**Two ways to work**, your person chooses, for the whole page; only the type or only the clean: `&parte=tipeo`, `&parte=limpieza`: **Fast** (`&modo=rapido`, about a minute: page_auto, one look, one call of fixes) or **Maximum quality** (`&modo=calidad`: the scene, page_auto, every item up close, rounds of fixes until review and you agree). Both are below. Upscaling is never part of either: the work's escalado (with its rules, below) says what is upscaled and when.
<!--/ambos-->
<!--todo-->**The task**, unless your person asked otherwise: clean the page and letter it translated from the raw into {LANG}; the page stays at the raw's size; other languages only when asked (`translate_text`).
<!--/todo--><!--tipeo-->**The task**: letter the page translated from the raw into {LANG}, over the base as it is.
<!--/tipeo--><!--limpieza-->**The task**: take the raw's letters off the page. Nothing else. The page stays at the raw's size.
<!--/limpieza-->
**Coordinates: raw px everywhere.** The raw is {RAWSIZE} px; every `box` you give or read is `x0,y0,x1,y1` in those px. A picture's px are not raw px: `w=` is the picture's LONG side, and a `box` is enlarged to it. Take numbers from the answers (`text_box`, `left`, `fix`), not from pictures.

<!--guion-->## The guion

`vput guion.json` with `{"text":"GRITO: ¡Oye!\n\nNARRACION: Entonces él se alejó...","pins":[1,2]}`: an entry per item in the items' order, split by a blank line, each `TAG: words` (no tag: TEXTO; a line starting `#` or `//` is a comment, never lettered; `\\#` and `\\//` for the literal character); `pins`: each entry's item in order, `null` for the next free one. Exactly the items the list says take an entry. Marks alone are text (`¡!`, `...`). An item with neither letters nor marks (an empty balloon, a tail, a drawing): reject it first (`vpost measure` with `{"name":"detect","args":{"reject":[7]}}`), never an empty `TEXTO:`. `vput` prints what its answer says: `too_long` (far over the room: cut what it says), `checks`, `accents`, and which item each entry went to. `{"text":…,"dry":true}` answers all that and writes nothing. Each item's `room` is a guess at what fits ("2 lines of 29"), `doubtful` when its reading is shaky: don't rewrite for it; lettering's `wider` is the number that decides. Writing it again keeps what is placed: an entry finds its text by its words, then by order (`relinked`, `unplaced`, `without_entry` say what it did). A word changed with `edit_text` goes in the item's entry too, its tag kept and its line breaks as your `text` has them, and the app's guion sees it: don't write it again. Only a guion a person wrote keeps its words; the answer then says so and `vstat` shows where they differ.

<!--/guion--><!--tipeo-->## type_auto

It letters like the raw (font, size, lines, place, angle, colour) over the base, reviews, applies the fixes review accepts, reviews again, and touches nothing of the clean; its own fixes spend none of your rounds. Answer (`results[0].result`; `vsum` prints it): `verdict`, `left` (each item's problem and its exact `fix`), `rounds_left`, `image_url` (each problem large, raw | yours), `page_url` and `dim_url` (the whole page, and with the base dimmed behind your text: `vdim auto` makes dim.jpg). A text already typed stays as it is (`kept_typed`): your text in `"items":[{"n":1,"text":"…"}]` letters it again. `clean: pendiente` is said once and is no fault of yours.
<!--/tipeo--><!--todo-->## page_auto

It cleans every item, queues the Manga LaMa masks, letters like the raw (font, size, lines, place, angle, colour), reviews, applies the fixes review accepts, reviews again (10-15 s); its own fixes spend none of your rounds. Answer (`results[0].result`; `vsum` prints it): ONE `verdict` (bueno; no, with `left`: each item's problem and its exact `fix`; pendiente: only Manga LaMa to land, `waiting_lama`), `rounds_left`, `image_url` (one sheet to read first: each problem large, raw | clean | yours, letters left on the clean painted magenta, what passed small below), `page_url`. `"items":[{"n":1,"text":"…"}]` letters those texts instead of the guion; `"except":[n]` leaves items out. A text already typed stays as it is (`kept_typed`), its clean done under it: `"retype":true` letters it again.
<!--/todo-->
## Fixes

A call of fixes is `vrun fix.json fix` with `{"calls":[…fixes…,{"name":"review"}]}`. **A round is a call that changed the page**: your first call of fixes is ronda 1, at most 10; a review, a dismiss, `tag_from_text`, `undo`, a failed call or one in which nothing was taken costs none. Every answer says `rounds_left`; after the last, fixes are refused. `vstat` reads where the page stands with no call of review, what's left to clean with it. **The `fix` in `left` is the exact call: use it**, unless it says `tried` (made before, no better: another fix or a dismiss); a `minor` note is no reason for a no: leave it unless you're sure. A change refused answers `ok: false` with `NOT TAKEN`, why and the call that works. `detect`, `match_font`<!--limpia-->, `ai_mask`<!--/limpia--> are measures (`vpost measure`), never in `tools`.

**Review's `fix` is the exact call for each problem: use it.** Beyond it: a problem you think false, `{"name":"review","input":{"dismiss":[{"n":5,"kind":"size","why":"…"}]}}` (look at its crop, then `"anyway":true` and say it in your reply); a fix that came out worse, `undo` `{"what":"texts","n":3}`, never a third variant<!--limpia-->; a mask, `vpost measure` `{"name":"ai_mask","args":{"n":3}}` and look at its red before `ai_remove`, or `text_pieces` and `{"pieces":[…]}` for exactly those; `waiting`, wait with `vlama rev`, never queue it again; your own clean to redo, `clean_items` `{"items":[3],"redo":true}`<!--/limpia-->.

<!--tipeo-->**When a step fails** twice the same way: the next rung, never a third try (`letter_items`, then `edit_text`, then `add_text`). A 202: `curl -sS "$V/jobs/<id>?wait=60" -H @"$VT"`.
<!--/tipeo--><!--limpia-->**When a step fails** twice the same way: the next rung, never a third try (cleaning: `clean_items {"items":[n]}` → `clean_zone` fill → `erase` → `ai_mask` + `ai_remove`; lettering: `letter_items` → `edit_text` → `add_text`). A fix that would damage the drawing: don't; say it with its box. A 202: `curl -sS "$V/jobs/<id>?wait=60" -H @"$VT"`.
<!--/limpia-->
**Like the raw** (what a person fixed by hand on Fire Punch c1): a sound keeps the raw's direction (vertical, diagonal, turned), weight (thin and handwritten stays thin), size and place, inside its panel; sounds drawn differently take different fonts. Bold or italic only where the raw has them: `text_style` `{"word":"abuela","bold":true}`; memories and far voices in italic stay italic. A column stays a column, ¡ ! too. A sentence over several balloons reads as one. Dialogue's font only in balloons: narration, monologue and titles in their tag's font. One tag per kind (small pains, big shouts), the same all through the chapter: `tag_from_text`.

**Never** (each cost a person an hour): «listo» while anything waits for Manga LaMa or review says a problem, or without a look up close; a sound effect left drawn in the raw's language; an item with letters rejected; a mask by eye instead of the tool's pieces; a word cut by hand («PERDE-DOR»: let `edit_text` fit it, `center_in_balloon`, or fewer words); two sizes or fonts in one tag; a font `find_fonts` lists in `lacks` (no á é í ó ú ñ ¡ ¿); a cover or an index lettered, or a chapter call, unasked; waiting on a `preguntar` past 2 minutes without saying it in the chat; fixing or deploying Capikoma yourself (one line to your person).

**Up close**: `vget compare 'view={LANG}&box=x0,y0,x1,y1&w=900' c3.jpg` (raw left, yours right). Answers: `{"results":[{"name","ok","said","result"}],"job","look"}`; the job's log only with `GET jobs/<id>?log=1`. A picture's address needs no token: a view lasts 7 days, a measure's sheet 6 hours.{PAID}

{TRANSLATING}<!--tipeo-->
## Only the type: one look, one call of fixes

1. **Look once**: auto.jpg, and dim.jpg beside raw.jpg. Judge a text by what is its own: its size against the raw's letters, its place, its line breaks, its font; inside its balloon, on the raw's lines' tilt. The raw's letters under it are no fault and no measure: never fix them.
2. **Fix only what the picture or `left` shows, in ONE call of fixes**, ending with `{"name":"review"}`. Done: whatever review still says goes in your reply.
3. **Reply** (below): `type`, what you left, and that the page has no clean yet.
<!--/tipeo--><!--rapido-->
## Fast (`&modo=rapido`): about a minute, 8 calls

(Maximum quality, slower and more careful: this same link with `&modo=calidad`; only the type `&parte=tipeo`, only the clean `&parte=limpieza`: only what your person chose.)

1. First calls above.
2. **Manga LaMa lands by itself** (`waiting_lama` not empty): never wait for it, letter and fix on: the `es` view shows your text over the raw's letters in a dotted box marked «Esperando limpieza» until they go, that is no mistake. `done` waits for it at the end (up to 80 s) and reviews what landed; a 409 «Manga LaMa still has…»: done again in a minute. "nobody can redraw it now": tell your person so at once; on a plain ground take it off (`remove_clean` with its name) and clean it yourself (`clean_zone`), else that item stays unfinished and your reply says so.
3. **Look at auto.jpg once** beside raw.jpg: review is a help, your eye is the judge. It already holds each problem up close: no crops of your own unless it leaves a doubt.
4. **Fix only what the picture or `left` shows, in ONE call of fixes.** Every way of working has 10 rounds (`rounds_left`); in Fast you plan on one: a second only for what a reader would trip on and you can fix (a clean missing, a text out of its balloon), what's left goes in your reply.
5. **Reply** (below).
<!--/rapido--><!--calidad-->
## Maximum quality (`&modo=calidad`): several passes, at most 3 rounds

1. **The scene first, before the guion**: raw.jpg; `vget rules` and `vget notes` (a person's open notes are part of the task). An item you are unsure of: `vzoom x0,y0,x1,y1 r3`.
2. First calls above (check the guion's `entries` map each entry to the right `n`).
3. **The masks, before Manga LaMa**: page_auto holds them. `vmasks`: masks.jpg and a line each with its doubts. Right: red on every letter, outline and halo, nothing else (face, hand, balloon line; a border the letters cut is in). One call, `vmasks decide.json`: `{"m3":"ok","m4":{"add":[12]},"m5":{"out":[7]},"m6":"no"}` (or `strokes`, `erase`, `grow`, `from`). Blind: `Without looking:`. Undecided: queued at `done` or after 15 min.
4. **Review every item**, not only the red ones: first page_auto's sheet, then one `vget compare 'view={LANG}&w=1500'` of the whole page; `compare` up close only what those two leave in doubt (no letter left, drawing whole, letter height within 10%, block shape and place, font, angle). Write each problem with its call.
5. **A round**: all the fixes in ONE call ending with `review`.
6. **Look again** at what you touched. Stop at `bueno` with nothing more to your eye; else the next round. After «ronda 10 de 10», stop: what remains goes in your reply.
7. **Manga LaMa first** (`waiting_lama` not empty, `pendiente`): `vlama rev`, again while it says waiting and a GPU worker is connected (`eta` in rev.out says how long); then review's answer is in rev.out; the raw shows there until it lands, so never judge before it.
8. **Final check**, on the landed clean: `vget compare 'view={LANG}&w=1500' final.jpg` and the last review. Close the notes you fixed (`vpost notes/<id>` `{"status":"done","reply":"…"}`, in Spanish).
<!--/calidad-->
**When all your pages are done**, tell the person's app, once: `POST {BASE}/done?p=<work>&ch=<chapter>&pg=<last page>` with your token and `{"said":"what you did, one sentence in Spanish"}`: it carries links to what you saw. A page still waiting isn't finished by it: its answer says `not_finished`, and you say so. Then give your reply.

## Your reply, per page (15 lines at most)

- Review's verdict and yours (bueno, no, pendiente), what you changed or left with why; only what you checked after your last change. Review says no or `left` isn't empty: your verdict is no; what's left goes in your reply with its fix, never in a note on the page; each `descartado` said.
<!--todo-->- What waits for Manga LaMa is not finished: wait for it (<!--rapido-->Fast step 2<!--/rapido--><!--calidad-->step 7<!--/calidad-->) before your last look; "nobody can redraw it now": tell your person (Configuración, PCs con GPU) and name the items. `clean: parcial`: `clean_pending` lists them.
<!--/todo-->"#;

/// The shell helpers an agent saves once (`GET v.sh`): no secret in them, the token read from a file on its side.
const V_SH: &str = r#"V='{BASE}'; VC='{CQ}'; VP="${1:-{PGQ}}"; VP=$(printf %s "$VP" | sed 's/ /%20/g; s/\[/%5B/g; s/\]/%5D/g; s/(/%28/g; s/)/%29/g; s/#/%23/g; s/&/%26/g; s/+/%2B/g'); VM='{MODO}'; VQ="$VC&pg=$VP${VM:+&modo=$VM}"; VA="${CAPIKOMA_AGENT:-agent}"; VT="${CAPIKOMA_AUTH:-$HOME/.config/capikoma/auth}"
VH="/tmp/capikoma/{P}/{CH}"; VD="$VH/$VP"; VO="$PWD"; mkdir -p "$VD"; cd "$VD"; [ -z "$VM" ] || echo "$VM" > "$VH/.modo"
# (a file named here is found in the page's folder, in the one you came from, or by its full path)
vf() { if [ -f "$1" ]; then echo "$1"; elif [ -f "$VO/$1" ]; then echo "$VO/$1"; else echo "$1"; fi; }
# vcurl [-o file] <curl args>: the answer on screen (or in the file); an empty one asked again when it only reads (a write
# isn't repeated: look at the page first); a refusal (409 and the like) says its HTTP status and returns false
vcurl() { vto=""; [ "${1:-}" = "-o" ] && { vto=$2; shift 2; }; vo="${vto:-$(mktemp)}"; vw=0; case " $* " in *" -X "*) vw=1;; esac; for vn in 1 2 3; do vc=$(curl -sS --retry 8 --retry-delay 5 --retry-connrefused -o "$vo" -w '%{http_code}' "$@"); { [ -s "$vo" ] || [ "$vc" = 204 ]; } && break; if [ $vw = 1 ]; then echo "an empty answer (HTTP $vc) to a change: look at the page (vget page) before doing it again" >&2; break; fi; echo "an empty answer (HTTP $vc): asking again" >&2; sleep 5; done; [ -n "$vto" ] || { cat "$vo"; rm -f "$vo"; }; case "$vc" in 2??) return 0;; esac; [ -z "$vto" ] || head -c 800 "$vo"; echo; echo "HTTP $vc: refused, nothing was done (the answer above says why)" >&2; return 1; }
# vpost measure b.json: POST that endpoint with that file
vpost() { [ -f "$(vf "${2:-}")" ] || { echo "vpost <endpoint> <b.json>: no file ${2:-} in $VD or $VO"; return 1; }; vcurl -X POST "$V/$1?$VQ" -H @"$VT" -H "X-Capikoma-Agent: $VA" -H 'Content-Type: application/json; charset=utf-8' --data-binary @"$(vf "$2")"; vr=$?; echo; return $vr; }
# vget page, vget compare 'view=es&w=1500' c.jpg: GET that endpoint, with its query, into a file when said
vget() { [ -n "${1:-}" ] || { echo "vget <endpoint> ['query'] [file.jpg]"; return 1; }; vcurl ${3:+-o "$3"} "$V/$1?$VQ${2:+&$2}" -H @"$VT" -H "X-Capikoma-Agent: $VA" && { [ -z "${3:-}" ] || echo "saved $(cd "$(dirname "$3")" && pwd)/$(basename "$3")"; }; }
# vput guion.json: the page's guion written ({"text":…}; "dry":true writes nothing); guion.out has its whole answer
vput() { [ -f "$(vf "${1:-}")" ] || { echo "vput guion.json: no file ${1:-} in $VD or $VO"; return 1; }; curl -sS --retry 8 --retry-delay 5 --retry-connrefused -X PUT "$V/script?$VQ" -H @"$VT" -H "X-Capikoma-Agent: $VA" -H 'Content-Type: application/json; charset=utf-8' --data-binary @"$(vf "$1")" > guion.out; python3 - <<'PY' || head -c 1500 guion.out
import json
d=json.load(open('guion.out'))
if 'error' in d: print('ERROR',d['error'])
for k in ('dry','too_long','checks','notice','relinked','unplaced','without_entry'):
    # (with no text on the page yet every entry is unplaced, as it should be)
    if d.get(k) and not (k == 'unplaced' and len(d[k]) == len(d.get('entries') or [])): print(k+':',d[k])
for e in d.get('entries') or []:
    print(' ',e.get('n'),e.get('tag'),str(e.get('text')).replace('\n',' / ')[:60],'|',e.get('room') or '',*[str(e[k]) for k in ('why','unknown','accents') if e.get(k)])
print('whole answer: guion.out')
PY
}
# vsum name: what name.out says, in short: each call's words, the verdict, the round, what's left and its fix, what waits, what left its tag
vsum() { set -- "${1:-$(cat .vlast 2>/dev/null)}"; [ -f "${1:-}.out" ] || { echo "vsum name: the name you gave vrun (vsum auto reads auto.out); no ${1:-}.out in $PWD"; return 1; }; if [ -f .vsummed ] && [ "$(cat .vsummed)" = "$1" ]; then rm -f .vsummed; echo "vrun already printed $1's summary; the whole answer is $PWD/$1.out (vsum $1 again prints it)"; return 0; fi; python3 - "$1.out" <<'PY' || head -c 1500 "$1.out"
import json,sys
d=json.load(open(sys.argv[1]))
if 'error' in d: print('ERROR',d['error'])
if (d.get('job') or {}).get('error'): print('job error:',d['job']['error'])
if d.get('review_not_run'): print(d.get('said'),'|',d['review_not_run'],'| waiting',[w.get('name') for w in d.get('waiting') or []])
if 'done' in d and 'results' not in d: print(d.get('said') or ('nothing waits' if d['done'] else 'waiting'),'|','a PC is connected' if d.get('pc_connected') else 'no PC connected')
for w in (d.get('job') or {}).get('warnings') or []: print('warning:',str(w)[:200])
for r in d.get('results') or []:
    x=r.get('result') if isinstance(r.get('result'),dict) else {}
    print(r.get('name'),'ok' if r.get('ok') else 'FAILED:',str(r.get('said') or '')[:600])
    if r.get('took') is False: print('  nothing changed: no round spent')
    for k in ('verdict','rounds_left','waiting_lama','clean_pending','left_tag','followed'):
        if x.get(k) not in (None,[],''): print(' ',k,x[k])
    for it in x.get('items') or []:
        if isinstance(it,dict) and it.get('wider'): print(' ',it.get('n'),'wider:',it['wider'])
    for e in x.get('left') or []:
        for p in e.get('problems') or []: print(' ',e.get('n'),p.get('kind'),str(p.get('measure') or '')[:120],'FIX',str(p.get('fix') or '')[:220])
    for p in x.get('minor') or []: print(' ',p.get('n'),'minor',p.get('kind'),str(p.get('measure') or '')[:100])
    if x.get('off_tag'): print('  off_tag',x['off_tag'].get('said'))
    for k in ('dismissed','not_dismissed'):
        if x.get(k): print(' ',k,[(e.get('n'),e.get('kind')) if isinstance(e,dict) else e for e in x[k]])
    for f in x.get('fragments') or []:
        if f.get('state') not in ('in the PSD',): print('  item'+'s' * (len(f.get('items') or [])>1),','.join(str(n) for n in f.get('items') or [f.get('n')]),f.get('state'))
print('whole answer:',sys.argv[1])
PY
}
# vrun b.json name: POST tools; its answer in name.out, its picture (image_url) in name.jpg, and it prints vsum of it: no vsum after it
# vfollow name: a call past 85 s answers that it goes on (its job): this waits for it, name.out then has its answer
vfollow() { for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do grep -q '"state": *"running"' "$1.out" || return 0; j=$(grep -o '"id": *[0-9]*' "$1.out" | head -1 | grep -o '[0-9]*$'); echo "still working (job $j)"; curl -sS --retry 8 --retry-delay 5 --retry-connrefused "$V/jobs/$j?$VQ&wait=60" -H @"$VT" -H "X-Capikoma-Agent: $VA" > "$1.out"; done; }
vrun() { [ -f "$(vf "${1:-}")" ] && [ -n "${2:-}" ] || { echo "vrun b.json name: POST tools with that file, its answer in name.out; no file ${1:-} in $VD or $VO"; return 1; }; vpost tools "$1" > "$2.out"; vfollow "$2"; u=$(grep -o '"image_url": *"[^"]*"' "$2.out" | head -1 | sed 's/^.*: *"//; s/"$//'); [ -n "$u" ] && curl -sS --retry 8 --retry-delay 5 --retry-connrefused "$u" -o "$2.jpg"; rm -f .vsummed; echo "$2" > .vlast; vsum "$2"; echo "$2" > .vsummed; }
# vlama name: waits for Manga LaMa (80 s at most each time), then review, as vrun with a review would: name.out and vsum of it; again while it says waiting
vlama() { [ -n "${1:-}" ] || { echo "vlama name: waits for Manga LaMa, then review's answer in name.out"; return 1; }; vget lama 'wait=80' > "$1.out"; if grep -q '"done": *true' "$1.out"; then echo '{"calls":[{"name":"review"}]}' > "$1.json"; vrun "$1.json" "$1"; else vsum "$1"; fi; }
# vstat: where the page stands, read only, in short (status.out has it whole); vstat 1,2: those items whole: review's last word, their texts and size_raw, the guion against them, the fragments
vstat() { if [ -n "${1:-}" ]; then vget status "n=$1"; echo; return; fi; vget status > status.out; python3 - <<'PY'
import json
d=json.load(open('status.out'))
if 'error' in d: print('ERROR',d['error']); raise SystemExit
r=d.get('review') or {}
print('verdict',r.get('verdict') or 'no review yet','' if r.get('current',True) else '(the page changed since)','| rounds left',r.get('rounds_left','?'))
for e in r.get('left') or []:
    for p in e.get('problems') or []: print(' ',e.get('n'),p.get('kind'),str(p.get('measure') or '')[:120])
for p in r.get('minor') or []: print(' ',p.get('n'),'minor',p.get('kind'))
g=d.get('guion') or {}
print('texts',len(d.get('texts') or []),'| guion',g.get('entries'),'entries,',len(g.get('differ') or []),'differ from the page,',len(g.get('unplaced') or []),'unplaced')
for x in g.get('differ') or []: print('  item',x.get('n'),'guion:',str(x.get('guion')).replace('\n',' / ')[:50],'| page:',str(x.get('page')).replace('\n',' / ')[:50])
for f in d.get('fragments') or []:
    if f.get('state')!='in the PSD': print('  item'+'s'*(len(f.get('items') or [])>1),','.join(str(n) for n in f.get('items') or [f.get('n')]),f.get('state'))
print('whole answer: status.out; one item: vstat 3')
PY
}
# vdim auto: the whole page with the base dimmed behind your text (dim_url of auto.out) as dim.jpg
vdim() { [ -f "${1:-}.out" ] || { echo "vdim name: no file ${1:-}.out in $PWD"; return 1; }; u=$(grep -o '"dim_url": *"[^"]*"' "$1.out" | head -1 | sed 's/^.*: *"//; s/"$//'); [ -n "$u" ] && curl -sS --retry 8 --retry-delay 5 --retry-connrefused "$u" -H @"$VT" -o dim.jpg; }
# vraw p002: another page's raw of this chapter as raw-p002.jpg (to read the scene)
vraw() { [ -n "${1:-}" ] || { echo "vraw <page>"; return 1; }; curl -sS --retry 8 --retry-delay 5 --retry-connrefused "$V/view?$VC&pg=$1&view=raw&w=1000" -H @"$VT" -o "raw-$1.jpg"; }
# vzoom x0,y0,x1,y1 z7: that box of the raw (an item's text_box) from its full-size pixels, sharp and large, as z7.jpg
vzoom() { [ -n "${2:-}" ] || { echo "vzoom x0,y0,x1,y1 name"; return 1; }; vget view "view=raw&box=$1&w=${3:-900}" "$2.jpg"; }
# ---- a whole chapter. vch ['parte=tipeo&modo=rapido&pages=p003..p007']: the chapter's guide, and where each page stands, in chapter.md; again: only the pages, read side by side
vch() { case "${1:-}" in *modo=*) echo "${1#*modo=}" | cut -d'&' -f1 > "$VH/.modo";; esac; curl -sS --retry 8 --retry-delay 5 --retry-connrefused "$V/?$VC&chapter=1${1:+&$1}" -H @"$VT" -H "X-Capikoma-Agent: $VA" -o "$VH/chapter.md"; cat "$VH/chapter.md"; echo; echo "saved $VH/chapter.md"; }
# vchpics raws|look [pages] [w]: a picture of each page side by side in one folder, their absolute paths printed (look: raw | yours; dim: with the base dimmed behind your text)
vchpics() { python3 - "$V" "$VC" "$VT" "$VH" "$VA" "$@" <<'PY'
import json,os,sys,urllib.parse,urllib.request
from concurrent.futures import ThreadPoolExecutor
V,VC,VT,VH,VA,what=sys.argv[1:7]; want=sys.argv[7] if len(sys.argv)>7 else ''; w=sys.argv[8] if len(sys.argv)>8 else '1400'
h=dict([open(VT).read().strip().split(': ',1)]); h['X-Capikoma-Agent']=VA; h['User-Agent']=VA
def get(u):
    return urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=90).read()
d=json.loads(get(f'{V}/pages?{VC}'))
pages=[p['page'] for p in d['pages']]
if want and want!='all':
    keep=set()
    for x in want.split(','):
        a,_,b=x.partition('..')
        keep|=set(pages[pages.index(a):pages.index(b)+1]) if b and a in pages and b in pages else {x}
    pages=[p for p in pages if p in keep]
folder=os.path.join(VH,'raws' if what=='raws' else what); os.makedirs(folder,0o777,True)
def one(pg):
    q=f"{VC}&pg={urllib.parse.quote(pg)}"
    u=f'{V}/view?{q}&view=raw&w={w}' if what=='raws' else f"{V}/compare?{q}&view={d.get('base_lang','es')}&w=1500"+('&dim=1' if what=='dim' else '')
    p=os.path.join(folder,pg+'.jpg')
    try:
        open(p,'wb').write(get(u)); return p
    except Exception as e:
        return f'{pg}: {e}'
for r in ThreadPoolExecutor(8).map(one,pages): print(r)
PY
}
# vchraws [pages]: every raw of the chapter, side by side, at a width that reads, in one folder: open them all together, in one turn
vchraws() { vchpics raws "${1:-all}"; }
# vchlook: the whole chapter small, in one picture (sheet.jpg, pages in order, left to right); vchlook all|<pages>: every page beside its raw, side by side; vchlook dim [pages]: with the base dimmed behind your text
vchlook() { if [ -z "${1:-}" ]; then curl -sS --retry 8 --retry-delay 5 --retry-connrefused "$V/chapter/sheet?$VC" -H @"$VT" -H "X-Capikoma-Agent: $VA" -o "$VH/sheet.jpg" && echo "$VH/sheet.jpg"; elif [ "$1" = dim ]; then vchpics dim "${2:-all}"; else vchpics look "$1"; fi; }
# vchput guion.json: {"pages":{"p001":"…","p002":"…"},"dry":false}: the whole guion in one call; a page already written takes {"ops":[{"op":"set","entry":3,"text":"…","tag"?:"GRITO"}]} (text only the words, never "TEXTO: …"); it prints only what needs a change, per page; guion.out has its answer
vchput() { [ -f "$(vf "${1:-}")" ] || { echo 'vchput guion.json: {"pages":{"p001":{"text":"TEXTO: …","pins":[1]}}}'; echo "no file ${1:-} in $VD or $VO"; return 1; }; curl -sS --retry 8 --retry-delay 5 --retry-connrefused -X PUT "$V/chapter/script?$VC" -H @"$VT" -H "X-Capikoma-Agent: $VA" -H 'Content-Type: application/json; charset=utf-8' --data-binary @"$(vf "$1")" > "$VH/guion.out"; python3 - "$VH/guion.out" <<'PY' || head -c 1500 "$VH/guion.out"
import json,sys
d=json.load(open(sys.argv[1]))
if 'error' in d: print('ERROR',d['error']); raise SystemExit
print(('nothing written (dry): ' if d.get('dry') else '')+f"{d.get('written')} pages taken, {d.get('fine')} with nothing to change")
for k in ('no_such_page','still_being_read','said'):
    if d.get(k): print(k+':',d[k])
for p,x in (d.get('pages') or {}).items():
    print(p)
    for k,v in x.items(): print(' ',k+':',v)
print('whole answer:',sys.argv[1])
PY
}
# vchsay file: a chapter's answer in short: a line per page, then the problems and their fixes, each problem page's sheet saved as <page>/auto.jpg
vchsay() { python3 - "$1" "$VH" "$VT" "$VA" <<'PY' || head -c 1500 "$1"
import json,os,sys,urllib.request
f,VH,VT,VA=sys.argv[1:5]
d=json.load(open(f))
if 'error' in d: print('ERROR',d['error']); raise SystemExit
if 'pc_connected' in d: print('Manga LaMa:','a PC is connected' if d['pc_connected'] else 'NO PC CONNECTED',f"| {d.get('fragments_left')} fragments left",(d.get('eta') or {}).get('said') or '')
if d.get('run') and d.get('tool'): print(f"run {d['run']} {d['tool']}:",' '.join(f"{v} {k}" for k,v in (d.get('counts') or {}).items() if v))
for l in d.get('pages') or []: print(' ',l)
if d.get('said') and not d.get('run'): print(d['said'])
l=d.get('lama') or {}
if l: print('Manga LaMa:','a PC is connected' if l.get('pc_connected') else 'NO PC CONNECTED',f"| {l.get('fragments_left')} fragments left: vchlama")
if d.get('all_done'):
    print('all done:',d.get('bueno',0),'bueno,',len(d.get('left') or {}),'with something to look at')
    if d.get('unfinished_said'): print('NOT FINISHED:',d['unfinished_said'])
    h=dict([open(VT).read().strip().split(': ',1)]); h['User-Agent']=VA
    for pg,x in (d.get('left') or {}).items():
        print(pg,x.get('verdict') or '',x.get('why') or '','| rounds left',x.get('rounds_left','?'))
        for r in x.get('refused') or []: print('   not taken:',str(r)[:300])
        for e in x.get('left') or []:
            for p in e.get('problems') or []: print('  ',e.get('n'),p.get('kind'),str(p.get('measure') or '')[:120],'FIX',str(p.get('fix') or '')[:400])
        if x.get('image_url'):
            try:
                os.makedirs(os.path.join(VH,pg),0o777,True); p=os.path.join(VH,pg,'auto.jpg')
                open(p,'wb').write(urllib.request.urlopen(urllib.request.Request(x['image_url'],headers=h),timeout=60).read()); print('   sheet:',p)
            except Exception as e: print('   sheet:',x['image_url'],e)
elif d.get('run'): print('still working: vchwait')
print('whole answer:',f)
PY
}
# vchtranslate sonnet|deepseek|haiku|opus [p011|p003..p007] [overwrite]: the chapter's guion by the translator, from its raws (a model call per page, all at once; from a page: that page to the end, the pages before carry on): each page written as its call ends, then a coherence pass; vchtranslate wait: how it goes (85 s at most)
vchtranslate() { [ -n "${1:-}" ] || { echo "vchtranslate sonnet|deepseek|haiku|opus [p011|p003..p007] [overwrite] · vchtranslate wait"; return 1; }; if [ "$1" = wait ]; then curl -sS --retry 8 --retry-delay 5 --retry-connrefused "$V/chapter/translate?$VC&wait=85" -H @"$VT" -H "X-Capikoma-Agent: $VA" > "$VH/translate.out"; else python3 -c 'import json,sys;m,p,o=sys.argv[1:4];b={"model":m};b.update({"pages":p} if ".." in p or "," in p else {"from":p} if p else {});b.update({"overwrite":True} if o else {});print(json.dumps(b))' "$1" "${2:-}" "${3:-}" > "$VH/translate.json"; curl -sS --retry 8 --retry-delay 5 --retry-connrefused -X POST "$V/chapter/translate?$VC" -H @"$VT" -H "X-Capikoma-Agent: $VA" -H 'Content-Type: application/json' --data-binary @"$VH/translate.json" > "$VH/translate.out"; fi; python3 - "$VH/translate.out" <<'PY' || head -c 1500 "$VH/translate.out"
import json,sys
d=json.load(open(sys.argv[1]))
if 'error' in d: print('ERROR',d['error']); raise SystemExit
print(f"translation {d['run']} by {d.get('model')}:",' '.join(f"{v} {k}" for k,v in (d.get('states') or {}).items() if v))
for r in d.get('pages') or []:
    bits=[r.get('state','')]+[f"{k}: {r[k]}" for k in ('error','said','missing','checks','kept') if r.get(k)]
    if (r.get('coherence') or {}).get('changed'): bits.append('coherence: '+'; '.join(f"{c['was']} → {c['now']}" for c in r['coherence']['changed']))
    print(' ',r['page'],' | '.join(str(b) for b in bits))
e=d.get('end')
if e: print('ended:',f"{e.get('secs')} s, US${e.get('usd')}",(f"charged US${e.get('charge')} to {e.get('scan')}"+(' (posting it)' if e.get('charging') else '')) if e.get('charge') else '',e.get('error') or '','· now read it against the raws and fix what you see: one vchput, ops per page')
else: print(d.get('said',''),'· vchtranslate wait')
PY
}
# vchrun type_auto [pages]: page_auto, type_auto, clean_items or review on every page (with a guion, for those that letter), a job per page: it answers at once
vchrun() { [ -n "${1:-}" ] || { echo "vchrun page_auto|type_auto|clean_items|review [p003,p007|p003..p007]"; return 1; }; python3 -c 'import json,sys;print(json.dumps({"tool":sys.argv[1],"pages":sys.argv[2]}))' "$1" "${2:-all}" > "$VH/run.json"; curl -sS --retry 8 --retry-delay 5 --retry-connrefused -X POST "$V/chapter/tools?$VC&modo=$(cat "$VH/.modo" 2>/dev/null)" -H @"$VT" -H "X-Capikoma-Agent: $VA" -H 'Content-Type: application/json' --data-binary @"$VH/run.json" > "$VH/run.out"; python3 - "$VH/run.out" "$VH" "$1" <<'PY' || head -c 800 "$VH/run.out"
import json,sys
d=json.load(open(sys.argv[1]))
if 'error' in d: print('ERROR',d['error']); raise SystemExit
for f in ('.vchrun','.vchrun-'+sys.argv[3]): open(sys.argv[2]+'/'+f,'w').write(str(d['run']))
print(f"run {d['run']} {d['tool']}: {len(d['pages'])} pages queued; `vchwait` waits for them")
for s in d.get('skipped') or []: print(' skipped',s['page'],s['why'])
if d.get('no_such_page'): print(' no such page:',d['no_such_page'])
PY
}
# vchfix fix.json: {"p005":[{"name":"edit_text","input":{"n":7,"size":24}}],"p010":[…]}: each page's calls, a job per page side by side, a review at the end of each: vchwait says how they came out
vchfix() { [ -f "$(vf "${1:-}")" ] || { echo 'vchfix fix.json: {"p005":[{"name":"edit_text","input":{"n":7,"size":24}}],"p010":[…]}'; echo "no file ${1:-} in $VD or $VO"; return 1; }; python3 -c 'import json,sys;print(json.dumps({"pages":json.load(open(sys.argv[1]))}))' "$(vf "$1")" > "$VH/fixes.json"; curl -sS --retry 8 --retry-delay 5 --retry-connrefused -X POST "$V/chapter/fixes?$VC" -H @"$VT" -H "X-Capikoma-Agent: $VA" -H 'Content-Type: application/json; charset=utf-8' --data-binary @"$VH/fixes.json" > "$VH/fixes.out"; python3 - "$VH/fixes.out" "$VH" <<'PY' || head -c 800 "$VH/fixes.out"
import json,sys
d=json.load(open(sys.argv[1]))
if 'error' in d: print('ERROR',d['error']); raise SystemExit
open(sys.argv[2]+'/.vchrun','w').write(str(d['run']))
print(f"run {d['run']} fixes: {len(d['pages'])} pages queued; `vchwait` waits for them")
if d.get('no_such_page'): print(' no such page:',d['no_such_page'])
PY
}
# vchwait [tool]: at most 85 s: a line per page; when all are done, only the problem pages' left with their fix. Several agents on a chapter: vchwait type_auto, your own tool's run
vchwait() { f="$VH/.vchrun${1:+-$1}"; [ -f "$f" ] && r="&run=$(cat "$f")" || r=''; curl -sS --retry 8 --retry-delay 5 --retry-connrefused "$V/chapter/wait?$VC&wait=85$r" -H @"$VT" -H "X-Capikoma-Agent: $VA" > "$VH/wait.out"; vchsay "$VH/wait.out"; }
# vchlama: one wait for the chapter's Manga LaMa (at most 85 s; at once with no PC), then the pages that had masks reviewed side by side, as vchwait
vchlama() { curl -sS --retry 8 --retry-delay 5 --retry-connrefused "$V/chapter/lama?$VC&wait=85&review=1" -H @"$VT" -H "X-Capikoma-Agent: $VA" > "$VH/lama.out"; vchsay "$VH/lama.out"; }
# vchmasks [pages]: Máxima calidad: every Manga LaMa mask page_auto held, a picture per page in masks/ and a line per mask; vchmasks decide.json: {"p005":{"m3":"ok","m4":"no","m5":{"out":[7]}}} decides them all in one call
vchmasks() { if [ -f "$(vf "${1:-}")" ] && [ -n "${1:-}" ]; then python3 -c 'import json,sys;print(json.dumps({"pages":json.load(open(sys.argv[1]))}))' "$(vf "$1")" > "$VH/masks.json"; curl -sS --retry 8 --retry-delay 5 --retry-connrefused -X POST "$V/chapter/masks?$VC" -H @"$VT" -H "X-Capikoma-Agent: $VA" -H 'Content-Type: application/json; charset=utf-8' --data-binary @"$VH/masks.json" > "$VH/masks.out"; else curl -sS --retry 8 --retry-delay 5 --retry-connrefused "$V/chapter/masks?$VC${1:+&pages=$1}" -H @"$VT" -H "X-Capikoma-Agent: $VA" > "$VH/masks.out"; fi; vmasksay "$VH/masks.out" "$VH/masks"; [ -n "${1:-}" ] && [ -f "$(vf "$1")" ] || echo 'then, all in one call: vchmasks decide.json, {"p005":{"m3":"ok","m4":{"out":[7]}},"p010":{"rest":"ok"}}'; }
# vmasksay file folder: masks' answer in short, each page's picture saved in the folder
vmasksay() { python3 - "$1" "$2" "$VT" "$VA" <<'PY' || head -c 1500 "$1"
import json,os,sys,urllib.request
f,D,VT,VA=sys.argv[1:5]
d=json.load(open(f))
if 'error' in d: print('ERROR',d['error']); raise SystemExit
h=dict([open(VT).read().strip().split(': ',1)]); h['User-Agent']=VA
pages=d.get('pages') or ({'masks':d} if 'masks' in d or 'summary' in d else {})
for pg,x in pages.items():
    if x.get('error'): print(pg,'ERROR',str(x['error'])[:300]); continue
    if x.get('summary'): print(pg,x['summary'])
    elif x.get('masks'): print(pg)
    for l in (x.get('text') or '').splitlines(): print('  ',l)
    if x.get('image_url'):
        try:
            os.makedirs(D,0o777,True); p=os.path.join(D,pg+'.jpg')
            open(p,'wb').write(urllib.request.urlopen(urllib.request.Request(x['image_url'],headers=h),timeout=60).read()); print('   picture:',p)
        except Exception as e: print('   picture:',x['image_url'],e)
if d.get('said'): print(d['said'])
if d.get('no_such_page'): print('no such page:',d['no_such_page'])
print('whole answer:',f)
PY
}
# vmasks [decide.json]: the page's held masks (Máxima calidad) as masks.jpg and a line each; with the file, {"m3":"ok","m4":{"out":[7]}} decides them
vmasks() { if [ -n "${1:-}" ] && [ -f "$(vf "$1")" ]; then python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));r=d.pop("rest",None);print(json.dumps({"calls":[{"name":"masks_decide","input":dict({"masks":d},**({"rest":r} if r else {}))}]}))' "$(vf "$1")" > .vmasks.json; vpost tools .vmasks.json | python3 -c 'import json,sys;d=json.load(sys.stdin);r=(d.get("results") or [{}])[0];print(json.dumps(dict(r.get("result") or {"error":r.get("said") or d.get("error")}),ensure_ascii=False))' > masks.out; else echo '{"name":"masks","args":{}}' > .vmasks.json; vpost measure .vmasks.json | python3 -c 'import json,sys;d=json.load(sys.stdin);print(json.dumps(d.get("result") or d,ensure_ascii=False))' > masks.out; echo 'then, all in one call: vmasks decide.json, {"m3":"ok","m4":{"out":[7]},"rest":"ok"}'; fi; vmasksay masks.out "$PWD"; }
# vchdone "what you did": once, at the end, for the chapter
vchdone() { [ -n "${1:-}" ] || { echo 'vchdone "what you did, one sentence in Spanish"'; return 1; }; python3 -c 'import json,sys;print(json.dumps({"said":sys.argv[1]}))' "$1" > "$VH/done.json"; curl -sS --retry 8 --retry-delay 5 --retry-connrefused -X POST "$V/done?$VC" -H @"$VT" -H "X-Capikoma-Agent: $VA" -H 'Content-Type: application/json; charset=utf-8' --data-binary @"$VH/done.json" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d.get("note") or d.get("error"));d.get("not_finished") and print("not finished:",len(d.get("page_waits") or []),"fragments wait")'; }
"#;

/// The agent API's own work in the background, from the server's start: the masks held for a look that nobody decided, queued in time, and the chapter runs from before a restart going on.
pub fn start(app: &Arc<App>) {
    chapter::held_sweep(app.clone());
    chapter::resume_runs(app);
}

/// The helpers for this chapter (`GET v.sh?p=…&ch=…&pg=…`): open, as the guide is; they hold no token.
async fn v_sh(State(app): S, h: HeaderMap, Query(q): Query<Q>, Query(m): Query<chapter::ModoQ>) -> Response {
    let body = V_SH.replace("{MODO}", if chapter::is_calidad(&m.modo) { "calidad" } else { "" }).replace("{CQ}", &format!("p={}&ch={}", enc(&q.p), enc(&q.ch))).replace("{PGQ}", &enc(&q.pg)).replace("{BASE}", &base_of(&app, &h)).replace("{CH}", &q.ch).replace("{P}", &q.p);
    ([(header::CONTENT_TYPE, "text/x-shellscript; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], body).into_response()
}

/// The page link's guide for one page, its URLs filled in; `modo` keeps one way of working (none: both).
fn page_guide(base: &str, q: &Q, base_lang: &str, paid: bool, modo: &str, parte: &str, raw: Option<(u32, u32)>) -> String {
    let cq = format!("p={}&ch={}", enc(&q.p), enc(&q.ch));
    let pq = format!("{cq}&pg={}", enc(&q.pg));
    // (no mode said: Fast alone, Maximum quality one line away; both whole doubled what an agent read first)
    let (fast, quality) = match modo {
        "calidad" | "quality" => (false, true),
        _ => (true, false),
    };
    // (only the translation: what a translator reads of a page, chapter.rs)
    let translator = parte == "guion";
    let (typing, cleaning) = (matches!(parte, "tipeo" | "type") || translator, matches!(parte, "limpieza" | "clean"));
    let whole = !typing && !cleaning;
    // (`<!--auto-->`: the automatic flow's own rules, an agent sees the page and doesn't need them)
    let text = tagged(&tagged(&PAGE_GUIDE.replace("{TRANSLATING}", TRANSLATING), "auto", false), "agente", true);
    let text = tagged(&tagged(&tagged(&text, "ambos", whole && fast && quality), "rapido", whole && fast), "calidad", whole && quality);
    let text = tagged(&tagged(&tagged(&tagged(&tagged(&tagged(&text, "todo", whole), "tipeo", typing), "limpieza", cleaning), "guion", !cleaning), "limpia", !typing), "letra", !translator);
    // (the helpers fetched with the way of working: page_auto holds its masks in Maximum quality whatever input the agent gives it)
    let text = if quality && !fast { text.replace("/v.sh?{CQ}&pg={PGQ}'", "/v.sh?{CQ}&pg={PGQ}&modo=calidad'") } else { text };
    text.replace("{CQ}", &cq)
        .replace("{PGQ}", &enc(&q.pg))
        .replace("{RAW}", &format!("{base}/view?{pq}&view=raw&w=1400"))
        .replace("{RAWSIZE}", &raw.map(|(w, h)| format!("{w} × {h}")).unwrap_or_else(|| "`raw_size` (in `GET page`)".into()))
        .replace("{AT}", &format!("{base}/?{pq}"))
        .replace("{CHAPTER}", &format!("{base}/?{cq}&chapter=1"))
        .replace("{BASE}", base)
        .replace("{LANG}", base_lang)
        .replace("{PAID}", if paid { " Capikoma's own AI steps (`&do=find|texts|translate|check|fix`) cost credits: only when asked." } else { "" })
        .replace("{PG}", &q.pg)
        .replace("{CH}", &q.ch)
        .replace("{P}", &q.p)
}

/// What the page link answers after its guide, so an agent starts at once: the page's PSD made when it has none
/// (free, at the raw's size), the work's rules in short, and detect's items (the PSD and the
/// items at the same time).
async fn first_contact(app: &App, t: &Token, page: &Page, base_lang: &str) -> String {
    let init = async {
        if page.psd().exists() {
            return "the page has its PSD".to_string();
        }
        if !t.may(Perm::Clean) && !t.may(Perm::Texts) {
            return format!("none yet, and making it needs the permission «{}» or «{}»", Perm::Texts.name(), Perm::Clean.name());
        }
        let step = Step::Init;
        let job = app.queue.push_for(page, vec![step], &format!("agente:{}", t.name), None);
        match tokio::time::timeout(std::time::Duration::from_secs(CALL_WAIT), app.queue.wait(job.id)).await {
            Ok(Some(j)) if j.state == crate::jobs::State::Done => "made now (free, at the raw's size)".to_string(),
            Ok(Some(j)) => format!("making it failed: {}", j.error.unwrap_or_default()),
            _ => format!("still being made (job {}): `GET jobs/{}?wait=60` before the first change", job.id, job.id),
        }
    };
    let args = ["agent-tool", page.project.as_str(), page.chapter.as_str(), page.page.as_str()];
    let detect = python(app, &args, Some(json!({"name": "detect", "args": {"scale": 1, "raw": true}})));
    let (psd, det) = tokio::join!(init, detect);
    let rules_text = std::fs::read_to_string(app.cfg.root.join(&page.project).join("rules.yaml")).unwrap_or_default();
    let mut det_items = Value::Null;
    let items = match det.as_deref().map(serde_json::from_slice::<Value>) {
        Ok(Ok(v)) => {
            let brief = items_brief(&v, &crate::script::tags(&app.cfg.root.join(&page.project)));
            det_items = v;
            brief
        }
        Ok(Err(e)) => format!("detect answered something unreadable ({e}): `POST measure` `{{\"name\":\"detect\"}}`\n"),
        Err(e) => format!("detect failed ({}): `POST measure` `{{\"name\":\"detect\"}}` again\n", e.1),
    };
    let tags = tags_said(&crate::script::tags(&page.dir));
    let guion = crate::script::load(page, base_lang);
    let guion = if guion.entries.is_empty() {
        "none yet: write it first (`vput guion.json`)".to_string()
    } else {
        format!("{} entries by {} (`vget script`): letter from it, change it with `vput` only where it is wrong", guion.entries.len(), guion.by)
    };
    let around = page_around(app, page, base_lang);
    let small = small_letters(&det_items, page.raw_size());
    let up = crate::projectcfg::escalado_for_agents(&app.cfg.root, &page.project);
    format!("\n## The page now\n\nPSD: {psd}. People and other agents may edit other layers at the same time: your ops merge with theirs per layer.\n\nThe page's guion in {base_lang}: {guion}.\n\n{around}{TAGS_HEAD}\n\n{tags}\n## The work's rules, in short (all of them: `GET rules`)\n\n{}\n{up}\n\n## The page's items (`measure` `detect` gives the same list)\n\n{items}{small}", rules_brief(&rules_text, base_lang, &crate::script::tags(&page.dir)))
}

const TAGS_HEAD: &str = "## The work's tags";

/// The work's tags as an agent reads them once: each one's look, what's set; the rest comes from the raw until someone saves a look there.
fn tags_said(tags: &[crate::script::Tag]) -> String {
    let mut out = String::from("A guion entry says one; `tag_from_text` saves a text's look in one, new or not. `saved look`: it wins over the raw's. The others say their font and letter the rest like the raw.\n\n");
    for t in tags {
        let font = t.font.rsplit('/').next().unwrap_or("");
        let mut l = vec![if font.is_empty() { "TEXTO's font".to_string() } else { format!("{font}{}", if t.soft_font == Some(true) { " (or closer to the raw)" } else { "" }) }];
        if t.size.is_number() {
            l.push(format!("size {}", t.size));
        }
        if t.look == Some(true) {
            l.push("saved look".into());
            l.push(t.color.clone());
            if t.stroke.width > 0.0 {
                l.push(format!("outline {} {}", t.stroke.width, t.stroke.color));
            }
            for (on, w) in [(t.gradient.is_some(), "gradient"), (t.shadow.is_some(), "shadow"), (t.bold, "bold"), (t.italic, "italic"), (t.case == "MAYÚSCULAS", "capitals")] {
                if on {
                    l.push(w.into());
                }
            }
        }
        out.push_str(&format!("- {} ({}): {}\n", t.name, t.role, l.join(", ")));
    }
    out
}

/// The most of the page before an answer carries: its last words, what the next page continues.
const BEFORE_MOST: usize = 2400;

/// What a translator reads before a page: the chapter's page before (its guion, or a page lettered by hand its texts), its
/// raw and the next one's by name. Each page used to start blind unless its agent went looking.
fn page_around(app: &App, page: &Page, lang: &str) -> String {
    let pages = library::list_pages(&page.dir, &page.chapter);
    let Some(at) = pages.iter().position(|p| *p == page.page) else { return String::new() };
    let before = at.checked_sub(1).and_then(|k| pages.get(k)).and_then(|p| Page::new(&app.cfg, &page.project, &page.chapter, p).ok());
    let next = pages.get(at + 1);
    let words = before.as_ref().map(|b| crate::script::page_words(b, lang, &app.queue.live)).unwrap_or_default();
    around_text(before.as_ref().map(|b| b.page.as_str()), &words, next.map(String::as_str))
}

fn around_text(before: Option<&str>, words: &str, next: Option<&str>) -> String {
    let mut out = String::from("## Before and after this page\n\n");
    match before {
        Some(b) if !words.trim().is_empty() => {
            let n = words.chars().count();
            let kept: String = words.chars().skip(n.saturating_sub(BEFORE_MOST)).collect();
            out.push_str(&format!("The page before ({b}), in the words it was translated with (keep its names, its tone, who says tú to whom; a line may go on from it){}:\n\n```\n{kept}\n```\n\nIts raw: `vraw {b}`.", if n > BEFORE_MOST { ", its end" } else { "" }));
        }
        Some(b) => out.push_str(&format!("The page before ({b}) isn't translated yet: `vraw {b}` shows its scene.")),
        None => out.push_str("This is the chapter's first page."),
    }
    match next {
        Some(n) => out.push_str(&format!(" The next page's raw: `vraw {n}`, when a line here hangs.\n\n")),
        None => out.push_str(" It is the chapter's last page.\n\n"),
    }
    out
}

/// Under this many px at raw.jpg's size a letter is hard to read there.
const SMALL_PX: f64 = 12.0;

/// The items whose letters are small in raw.jpg (1400 px on its long side), for the page link: read those up close.
fn small_letters(det: &Value, raw: Option<(u32, u32)>) -> String {
    let Some((w, h)) = raw else { return String::new() };
    let k = 1400.0 / f64::from(w.max(h).max(1));
    let small: Vec<String> = det["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|it| it["in_art"].is_null() && it["hint"]["letter_height"].as_f64().is_some_and(|lh| lh * k < SMALL_PX))
        .filter_map(|it| it["n"].as_u64().map(|n| n.to_string()))
        .collect();
    if small.is_empty() {
        return String::new();
    }
    format!("\n**Small at raw.jpg's size: items {}.** Read them with `vzoom <text_box> z<n>` before translating (the OCR's `text` is a guess).\n", small.join(", "))
}

/// detect's answer in short for the page link: a line per item (n, kind, the letters' box, what the OCR read, the
/// raw's letter height, what the page has there), the rejected ones by number.
/// The 20 000 most used English words (first20hours/google-10000-english, 20k.txt): what an OCR word outside of
/// them is likely misread, said with the item.
static WORDS_EN: std::sync::LazyLock<std::collections::HashSet<&'static str>> =
    std::sync::LazyLock::new(|| include_str!("words_en.txt").split_whitespace().collect());

/// The words of an OCR reading that are no English word (3 letters or more, contractions taken off): Fire Punch c007
/// p174's «WITH THEM!» read «WEHL HLIM», and the agent wrote «WITH HIM» from it.
fn unsure_words(text: &str) -> Vec<String> {
    let mut out = vec![];
    for w in text.split(|c: char| !(c.is_ascii_alphabetic() || c == '\'' || c == '’')) {
        let w = w.trim_matches(|c| c == '\'' || c == '’').to_lowercase().replace('’', "'");
        if w.chars().filter(char::is_ascii_alphabetic).count() < 3 {
            continue;
        }
        let stem = ["n't", "'s", "'re", "'ll", "'ve", "'d", "'m"].iter().find_map(|e| w.strip_suffix(e)).unwrap_or(&w).to_string();
        if !WORDS_EN.contains(w.as_str()) && !WORDS_EN.contains(stem.as_str()) && !out.contains(&w) {
            out.push(w);
        }
    }
    out
}

fn items_brief(v: &Value, tags: &[crate::script::Tag]) -> String {
    let list = v["items"].as_array().cloned().unwrap_or_default();
    let mut out = format!(
        "{} items in reading order. `tag`: the one it takes in the guion (a sign or a sound too, not TEXTO); `text_box`: the letters (raw px); `box`: the balloon or block; `lh`: the raw's letter height; \
         `sure: false`: a proposal (look first: letters or marks there take an entry, only what has neither is rejected); `lettering: true`: a proposal that is a small balloon with letters: page_auto cleans it, translate it; `sfx`: a sound effect: it takes an entry, translated; `column: true`: the raw's letters one under the other: lettered so (its entry one line); `in_art`: kept as drawn by the work's rules, a printed page in another script or a title on a drawn object (page_auto leaves it unless the item says `\"in_art\":true`), never a sound or a shout; \
         `text`: the OCR's reading (`[?]`: unread, read it on the view; `unsure_words`: words of it that are no English word, likely misread: read them on the raw, «WEHL HLIM» was «WITH THEM»); `box`, `text_box`: x0,y0,x1,y1; `room`: about what fits at the raw's letter size (\"2 lines of 29\", spaces and marks counted), a guess; `doubtful`: no measure; \
         `role`: how it is lettered (dialogue, shout, narration, sound…); `font`: the font letter_items takes (family, face, `hscale`, `bold`; `why` when it is not the role's).\n\n```\n",
        list.len()
    );
    for it in &list {
        let mut row = json!({"n": it["n"], "kind": it["kind"], "text_box": it["text_box"], "box": it["box"], "text": it["text"]});
        // (words of the reading no English word: read them on the raw before writing the guion)
        if it["sfx"] != true {
            let unsure = unsure_words(it["text"].as_str().unwrap_or_default());
            if !unsure.is_empty() {
                row["unsure_words"] = json!(unsure);
            }
        }
        if let Some(lh) = it["hint"]["letter_height"].as_f64() {
            row["lh"] = json!(lh);
        }
        // (the room its translation has at the raw's size: a translation that fits it is set like the raw at once)
        if let Ok(r) = serde_json::from_value::<crate::script::Room>(it["room"].clone()) {
            row["room"] = json!(r.said_for(it["text"].as_str()));
        }
        for key in ["sfx", "partial"] {
            if it[key] == true {
                row[key] = json!(true);
            }
        }
        // (a piece of a sign goes from the clean and takes its words: "reject it" is no choice there)
        if it["sure"] == false && it["sign"] != true {
            row["sure"] = json!(false);
        }
        // (a proposal that is a small closed balloon with letters: page_auto cleans it, the agent translates it)
        if it["lettering"] == true {
            row["lettering"] = json!(true);
        }
        // (lettering drawn in the art that stays: a logo on an object, a printed page)
        if let Some(w) = it["in_art"].as_str() {
            row["in_art"] = json!(w);
        }
        if it["sign"] == true {
            row["sign"] = json!(true);
        }
        // (the role letter_items sets it as: dialogue, shout, narration, sound…, by its tag: yeo p001's agent wrote its signs as TEXTO)
        if let Some(r) = it["font_hint"]["role"].as_str() {
            match tags.iter().find(|t| t.role == r) {
                Some(t) => row["tag"] = json!(t.name),
                None => row["role"] = json!(r),
            }
        } else if let Some(t) = tags.iter().find(|t| t.role == "sound").filter(|_| it["sfx"] == true) {
            // (a sound the reading gave no role: the work's sound tag, never TEXTO by default)
            row["tag"] = json!(t.name);
        }
        if let Some(h) = it["font_hint"].as_object() {
            let mut f = json!({"family": h.get("family").cloned().unwrap_or(Value::Null)});
            for key in ["face", "hscale", "bold"] {
                if let Some(x) = h.get(key).filter(|x| !x.is_null() && x.as_str() != Some("") && x.as_str() != Some("Regular")) {
                    f[key] = x.clone();
                }
            }
            // (why only when it is not the role's own font: the agent sees what changed and the reason)
            if h.get("role_font") == Some(&json!(false)) {
                f["why"] = h.get("why").cloned().unwrap_or(Value::Null);
            }
            row["font"] = f;
        }
        if it["panel"].is_number() {
            row["panel"] = it["panel"].clone();
        }
        if it["cleaned"].as_array().is_some_and(|a| !a.is_empty()) {
            row["cleaned"] = it["cleaned"].clone();
        }
        if it["texts"].as_object().is_some_and(|o| !o.is_empty()) {
            row["texts"] = it["texts"].clone();
        }
        out.push_str(&row.to_string());
        out.push('\n');
    }
    out.push_str("```\n");
    // (exactly which items take a guion entry, in order: an entry written for an in_art item put every later one an item off)
    let takes: Vec<String> = list.iter().filter(|it| it["in_art"].is_null()).filter_map(|it| it["n"].as_u64()).map(|n| n.to_string()).collect();
    let art: Vec<String> = list.iter().filter(|it| !it["in_art"].is_null()).filter_map(|it| it["n"].as_u64()).map(|n| n.to_string()).collect();
    out.push_str(&format!(
        "\n**The guion's entries, in this order, go to items {}** (one entry each, `{}| TAG: …` pins one to its item){}.\n",
        if takes.is_empty() { "none".to_string() } else { takes.join(", ") },
        takes.first().map(String::as_str).unwrap_or("1"),
        if art.is_empty() { String::new() } else { format!("; {} in_art: no entry", art.join(", ")) }
    ));
    let rej: Vec<String> = v["rejected"].as_array().into_iter().flatten().filter_map(|r| r["n"].as_u64()).map(|n| n.to_string()).collect();
    if !rej.is_empty() {
        out.push_str(&format!("\nRejected (not lettering): {}.\n", rej.join(", ")));
    }
    for d in v["dropped"].as_array().into_iter().flatten() {
        out.push_str(&format!("Dropped by detect: a false box at {} ({}).\n", d["text_box"], d["why"].as_str().unwrap_or("")));
    }
    out
}

/// The page's calls, each copyable as it is (`&breve=1`'s first lines): the Fire Punch testers' agents spent most of a
/// 7.5-minute page finding each call's shape.
fn cheat_sheet(base: &str, q: &Q, base_lang: &str, langs: &[String]) -> String {
    let pq = format!("p={}&ch={}&pg={}", enc(&q.p), enc(&q.ch), enc(&q.pg));
    let others: Vec<&str> = langs.iter().map(String::as_str).filter(|l| *l != base_lang).collect();
    let to = serde_json::to_string(&others).unwrap_or_else(|_| "[]".into());
    let h = r#"-H @"$HOME/.config/capikoma/auth" -H 'Content-Type: application/json; charset=utf-8'"#;
    let t = |body: &str| format!("curl -sS -X POST '{base}/tools?{pq}' {h} --data-binary '{body}'");
    format!(
        "## The calls, ready to copy (this page; bodies with accents: write them to a file and `--data-binary @file.json`)\n\n\
0. **The whole page in ONE call** (fill only the guion texts, each language): `curl -sS -X POST '{base}/tools?{pq}' {h} --data-binary @page.json` with `{one}` (`script`: each language's whole guion, replacing the one there; every block found is cleaned, the ia ones land by themselves; then 5.-6. for what the sheet shows, and 7.)\n\
1. Guion, each language (`?lang=`{langs}): `curl -sS -X PUT '{base}/script?{pq}&lang={base_lang}' {h} --data-binary @guion.json` with `{{\"text\":\"1| TEXTO: ANTES DE\\nHABLAR...\\n\\n2| GRITO: ¡*NO*!\\n\\n4| SFX: ¡ZAS!\"}}` (an entry per item in reading order, a blank line between; `n| ` pins it to item n, TAG: next, \\n where the raw breaks the line, *italic* **bold**)\n\
2. Find the text: `{}` (answer: blocks with id, box, method; `image_url`: the page with them boxed)\n\
3. Clean it all: `{}` (`drop`: not text; `methods`: globo, relleno, color or ia; `add`: one it missed; the ia blocks go to Manga LaMa and land by themselves: don't wait, letter on)\n\
4. Letter: `{}`\n\
5. Look: `{}` (raw | every language, a row per item; `crops`: [[x0,y0,x1,y1]] for boxes)\n\
6. Fix a text: `{}` (only the fields given change; its middle stays; `center`: [x,y] raw px; `letter_height` instead of size)\n\
7. End: `curl -sS -X POST '{base}/done?{pq}' {h} --data-binary '{{\"said\":\"what you did\"}}'` (it waits for Manga LaMa, then reviews; a 409 says what's left: fix it, or the same with `\"anyway\":true` and why in `said`)\n",
        t(r#"{"calls":[{"name":"find_text","input":{}}]}"#),
        t(r#"{"calls":[{"name":"clean_selection","input":{"keep":"all","drop":["b7"],"methods":{"b3":"ia"},"add":[{"box":[100,200,180,260],"method":"ia","n":6}]}}]}"#),
        t(&format!(r#"{{"calls":[{{"name":"type_auto","input":{{}}}},{{"name":"replicate","input":{{"to":{to},"finish":true}}}}]}}"#)),
        t(r#"{"calls":[{"name":"langs_sheet","input":{"items":[1,2,3]}}]}"#),
        t(&format!(r#"{{"calls":[{{"name":"edit_text","input":{{"lang":"{base_lang}","n":3,"size":28,"align":"center","angle":-12,"font":"BadaBoom BB"}}}}]}}"#)),
        langs = if langs.is_empty() { String::new() } else { format!(": {}", langs.join(", ")) },
        one = {
            let script: serde_json::Map<String, Value> = std::iter::once(base_lang)
                .chain(others.iter().copied())
                .map(|l| (l.to_string(), json!("1| TEXTO: …\n\n2| GRITO: ¡…!")))
                .collect();
            json!({"script": script, "calls": [
                {"name": "find_text", "input": {}},
                {"name": "clean_selection", "input": {"keep": "all"}},
                {"name": "type_auto", "input": {}},
                {"name": "replicate", "input": {"to": others, "finish": true}},
                {"name": "langs_sheet", "input": {}}]})
        },
    )
}

/// The work's characters and fixed terms, short, for the top of every page's guide: the glossary's entries that say
/// who someone is (their `contexto`: a woman, a boy) and how each one speaks and is spoken to (`voces`). Filled in the
/// app (Configuración de la obra, Reglas: Glosario, Voces) or by an agent (`POST glossary`). "" when there's none.
fn who_brief(text: &str, base: &str) -> String {
    let Ok(y) = serde_yaml::from_str::<serde_yaml::Value>(text) else { return String::new() };
    let v: Value = serde_json::to_value(y).unwrap_or(Value::Null);
    let s = |v: &Value| match v {
        Value::String(x) => x.clone(),
        Value::Null => String::new(),
        o => o.to_string(),
    };
    let terms: Vec<String> = v["glosario"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|g| g["contexto"].as_str().is_some_and(|c| !c.trim().is_empty()))
        .take(30)
        .map(|g| {
            let t = if g["traduccion"].is_string() { &g["traduccion"] } else { &g["traduccion"][base] };
            let as_ = if t.is_null() || s(t) == s(&g["original"]) { String::new() } else { format!(" = {}", s(t)) };
            format!("{}{as_} ({})", s(&g["original"]), s(&g["contexto"]))
        })
        .collect();
    let voices: Vec<String> = v["voces"]
        .as_array()
        .into_iter()
        .flatten()
        .take(20)
        .map(|c| format!("{}: {}{}", s(&c["personaje"]), s(&c["como_habla"]), c["trato"].as_str().map(|t| format!(", trato {t}")).unwrap_or_default()))
        .collect();
    if terms.is_empty() && voices.is_empty() {
        return "> **Who is who**: this work has no characters in its glossary yet. A name whose gender or treatment you can't tell from the page: ask your person, then add it (`POST glossary`).\n\n".into();
    }
    let mut o = String::from("> **Who is who in this work** (its glossary and voices: genders, names and treatment, to keep exactly; add what you learn with `POST glossary`):");
    if !terms.is_empty() {
        o.push_str(&format!(" {}.", terms.join("; ")));
    }
    if !voices.is_empty() {
        o.push_str(&format!(" Voices: {}.", voices.join("; ")));
    }
    o.push_str("\n\n");
    o
}

/// The work's rules.yaml in short for the page link: languages, reading direction, the font of each role (its tags), how the
/// base language is written, the lettering and translation rules, the glossary in the base language.
fn rules_brief(text: &str, base: &str, tags: &[crate::script::Tag]) -> String {
    let Ok(y) = serde_yaml::from_str::<serde_yaml::Value>(text) else { return "No rules.yaml for this work: letter as the raw does.\n".into() };
    let v: Value = serde_json::to_value(y).unwrap_or(Value::Null);
    let s = |v: &Value| match v {
        Value::String(x) => x.clone(),
        Value::Null => String::new(),
        o => o.to_string(),
    };
    let list = |v: &Value, most: usize| -> String {
        let a = v.as_array().cloned().unwrap_or_default();
        let mut o: String = a.iter().take(most).map(|x| format!("- {}\n", s(x))).collect();
        if a.len() > most {
            o.push_str(&format!("- … ({} more: `GET rules`)\n", a.len() - most));
        }
        o
    };
    let obra = &v["obra"];
    let mut out = format!(
        "Base language: {base}; languages: {}; source: {}; reading: {}.\n",
        s(&obra["idiomas"]),
        s(&obra["idioma_original"]),
        if obra["sentido"] == "ltr" { "left to right" } else { "the work's way (manga: right to left)" }
    );
    let roles: Vec<String> = crate::script::role_fonts(tags).iter().map(|(r, f)| format!("{r}: {}", f.rsplit('/').next().unwrap_or(""))).collect();
    out.push_str(&format!("Fonts by role, from the work's tags (letter_items picks them; `role` overrides): {}.\n", roles.join("; ")));
    if v["estilo"][base].is_array() {
        out.push_str(&format!("\nHow {base} is written:\n{}", list(&v["estilo"][base], 16)));
        // (a breath rule is for whole breaths: QP1's sbr p002 turned the breath start "H…" into "HAA…")
        out.push_str("- A breath or sound rule above (HAA for a pant) is for a whole breath (HAH, HUFF, PANT); a word cut at its start (\"H…\", \"M-\") is not a breath: it keeps the raw's letters (\"H…\" stays \"H…\").\n");
    }
    if v["traduccion"].is_array() {
        out.push_str(&format!("\nTranslation:\n{}", list(&v["traduccion"], 12)));
    }
    if v["typeo"].is_array() {
        out.push_str(&format!("\nLettering:\n{}", list(&v["typeo"], 10)));
    }
    let gl: Vec<String> = v["glosario"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|g| {
            // (one word for the base language, or one per language: YEO's and Death Note's terms were never shown)
            let t = if g["traduccion"].is_string() { &g["traduccion"] } else { &g["traduccion"][base] };
            let why = g["contexto"].as_str().map(|c| format!(" ({c})")).unwrap_or_default();
            (!t.is_null()).then(|| format!("{} = {}{why}", s(&g["original"]), s(t)))
        })
        .collect();
    if !gl.is_empty() {
        let n = gl.len();
        out.push_str(&format!("\nGlossary ({base}), to use exactly: {}{}\n", gl.into_iter().take(60).collect::<Vec<_>>().join("; "), if n > 60 { "; … (`GET glossary`)" } else { "" }));
    }
    let voices: Vec<String> = v["voces"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|c| {
            let trato = c["trato"].as_str().map(|t| format!(" Trato: {t}.")).unwrap_or_default();
            format!("- {}: {}{trato}\n", s(&c["personaje"]), s(&c["como_habla"]))
        })
        .collect();
    if !voices.is_empty() {
        out.push_str(&format!("\nHow each one speaks (a person's words on a later page must sound the same):\n{}", voices.concat()));
    }
    out
}

/// `rules.yaml` with new elements at the end of one of its list sections, its text otherwise as it was (a person's comments
/// and layout stay): `elements` already flow-style YAML, one each.
fn yaml_list_add(text: &str, section: &str, elements: &[String]) -> String {
    if elements.is_empty() {
        return text.to_string();
    }
    let lines: Vec<&str> = text.split('\n').collect();
    let head = format!("{section}:");
    let Some(at) = lines.iter().position(|l| *l == head || l.starts_with(&format!("{head} "))) else {
        let mut out = text.trim_end().to_string();
        out.push_str(&format!("\n\n{head}\n"));
        out.extend(elements.iter().map(|e| format!("  - {e}\n")));
        return out;
    };
    // (the section's end: the next top-level key; comments and blanks before it stay after the new elements)
    let mut end = at + 1;
    let mut last = at;
    let mut indent = None;
    while end < lines.len() {
        let l = lines[end];
        let t = l.trim_start();
        let top = !l.is_empty() && !l.starts_with(' ') && !l.starts_with('#') && !l.starts_with('-');
        if top {
            break;
        }
        if !t.is_empty() && !t.starts_with('#') {
            last = end;
            if t.starts_with('-') && indent.is_none() {
                indent = Some(l.len() - t.len());
            }
        }
        end += 1;
    }
    let pad = " ".repeat(indent.unwrap_or(2));
    let mut out: Vec<String> = lines[..=last].iter().map(|l| l.to_string()).collect();
    // (`glosario: []  # …` becomes a block; its comment goes)
    out[at] = head.clone();
    out.extend(elements.iter().map(|e| format!("{pad}- {e}")));
    out.extend(lines[last + 1..].iter().map(|l| l.to_string()));
    out.join("\n")
}

fn strings_of(v: &Value, keys: &[&str]) -> Option<String> {
    let parts: Vec<String> = keys.iter().filter_map(|k| v[*k].as_str().map(str::trim).filter(|x| !x.is_empty()).map(|x| format!("{k}: {}", json!(x)))).collect();
    (!parts.is_empty()).then(|| format!("{{{}}}", parts.join(", ")))
}

fn same_word(a: &str, b: &str) -> bool {
    crate::script::norm_tag(a) == crate::script::norm_tag(b)
}

/// The work's rules with an agent's terms and voices added: (new text, added, kept). What's there stays, a person's word
/// above an agent's: an original or a character already listed is answered as `kept` with what the rules say.
fn glossary_added(text: &str, b: &Value) -> Result<(String, Vec<Value>, Vec<Value>), String> {
    let v: Value = serde_yaml::from_str::<serde_yaml::Value>(text).ok().and_then(|y| serde_json::to_value(y).ok()).unwrap_or(Value::Null);
    let (mut added, mut kept) = (vec![], vec![]);
    let (mut terms, mut voices) = (vec![], vec![]);
    for t in b["terms"].as_array().into_iter().flatten() {
        let (Some(o), Some(tr)) = (t["original"].as_str().filter(|x| !x.trim().is_empty()), t["traduccion"].as_str().filter(|x| !x.trim().is_empty())) else {
            return Err("each term needs original and traduccion (words)".into());
        };
        let there = v["glosario"].as_array().and_then(|g| g.iter().find(|e| same_word(e["original"].as_str().unwrap_or_default(), o))).cloned();
        if let Some(e) = there.or_else(|| added.iter().find(|e: &&Value| same_word(e["original"].as_str().unwrap_or_default(), o)).map(|e| (*e).clone())) {
            kept.push(e);
            continue;
        }
        terms.extend(strings_of(t, &["original", "traduccion", "contexto"]));
        added.push(json!({"original": o, "traduccion": tr, "contexto": t["contexto"]}));
    }
    for c in b["voices"].as_array().into_iter().flatten() {
        let (Some(who), Some(how)) = (c["personaje"].as_str().filter(|x| !x.trim().is_empty()), c["como_habla"].as_str().filter(|x| !x.trim().is_empty())) else {
            return Err("each voice needs personaje and como_habla (words)".into());
        };
        let there = v["voces"].as_array().and_then(|g| g.iter().find(|e| same_word(e["personaje"].as_str().unwrap_or_default(), who))).cloned();
        if let Some(e) = there {
            kept.push(e);
            continue;
        }
        voices.extend(strings_of(c, &["personaje", "como_habla", "trato"]));
        added.push(json!({"personaje": who, "como_habla": how, "trato": c["trato"]}));
    }
    if added.is_empty() && kept.is_empty() {
        return Err("nothing to add: {\"terms\":[{\"original\",\"traduccion\",\"contexto\"?}],\"voices\":[{\"personaje\",\"como_habla\",\"trato\"?}]}".into());
    }
    let out = yaml_list_add(&yaml_list_add(text, "glosario", &terms), "voces", &voices);
    Ok((out, added, kept))
}

/// The work's glossary and voices: `{glosario, voces}`, as the rules have them.
async fn glossary_get(State(app): S, Query(q): Query<Q>) -> R {
    library::project(&app.cfg, &q.p)?;
    let text = std::fs::read_to_string(app.cfg.root.join(&q.p).join("rules.yaml")).unwrap_or_default();
    let v: Value = serde_yaml::from_str::<serde_yaml::Value>(&text).ok().and_then(|y| serde_json::to_value(y).ok()).unwrap_or(Value::Null);
    Ok(Json(json!({"project": q.p, "glosario": v["glosario"], "voces": v["voces"]})))
}

/// Terms and voices an agent found added to the work's rules, for every later page; a person edits them with the rules.
async fn glossary_post(State(app): S, Query(q): Query<Q>, Json(b): Json<Value>) -> R {
    library::project(&app.cfg, &q.p)?;
    let path = app.cfg.root.join(&q.p).join("rules.yaml");
    let _one = crate::rulesform::WRITE.lock().unwrap_or_else(|e| e.into_inner());
    let text = std::fs::read_to_string(&path).map_err(|e| err(StatusCode::NOT_FOUND, format!("the work has no rules.yaml: {e}")))?;
    let (out, added, kept) = glossary_added(&text, &b).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    let out = crate::api::rules_text(&out).map_err(|e| err(StatusCode::BAD_REQUEST, format!("the rules would break: {e}")))?;
    if out != text {
        crate::store::write_atomic(&path, out.as_bytes())?;
    }
    Ok(Json(json!({"added": added, "kept": kept})))
}

const SKILL: &str = include_str!("agentskill.md");

/// The skill for the agents doing a page's final fixes: what to look for, the tools, what to check, edge cases.
async fn skill(State(app): S, h: HeaderMap) -> Response {
    ([(header::CONTENT_TYPE, "text/markdown; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], paid_parts(SKILL, app.cfg.paid_ai).replace("{BASE}", &base_of(&app, &h))).into_response()
}

const SKILL_CC: &str = include_str!("agentskill-cc.md");

/// The skill a person installs in their own agent (Claude Code: `.claude/skills/capikoma-letterer/SKILL.md`): how to
/// do a page fast and well with this API. Served from here so a download is always the current one; plain markdown,
/// no token in it (it says how to ask the person for one).
async fn skill_cc(State(app): S, h: HeaderMap) -> Response {
    ([(header::CONTENT_TYPE, "text/markdown; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], paid_parts(SKILL_CC, app.cfg.paid_ai).replace("{BASE}", &base_of(&app, &h))).into_response()
}

// ---- reading

async fn projects(State(app): S, Agent(t): Agent) -> R {
    let mut out = vec![];
    for id in works_open(&app, &t) {
        let Ok(p) = library::project(&app.cfg, &id) else { continue };
        let chapters: Vec<Value> = p
            .chapters
            .iter()
            .map(|c| json!({"chapter": c, "pages": library::list_pages(&app.cfg.root.join(&id), c).len()}))
            .collect();
        out.push(json!({"project": id, "langs": p.langs, "base_lang": p.base_lang, "source_lang": p.source_lang, "scale": p.scale, "chapters": chapters}));
    }
    Ok(Json(json!({"projects": out})))
}

/// A work's chapters, for an agent given only the work.
async fn chapters(State(app): S, Query(q): Query<Q>) -> R {
    let proj = library::project(&app.cfg, &q.p)?;
    Ok(Json(json!({"project": q.p, "chapters": proj.chapters, "next": "GET pages?p=…&ch=…: its pages and where each stands; a page's link: GET /?p=…&ch=…&pg=…"})))
}

/// A deploy announced (`<root>/.capikoma/deploying`, touched by scripts/publicar-backend.sh before its push) and not
/// yet the server that runs: the seconds it may still take, or None. The new server, started after the file, ignores it.
static STARTED: OnceLock<std::time::SystemTime> = OnceLock::new();

/// When this server started (lib.rs, at its listen): a deploy announced before it is its own.
pub fn mark_started() {
    let _ = STARTED.set(std::time::SystemTime::now());
}

/// How long ago this server started.
pub fn started_ago() -> std::time::Duration {
    STARTED.get_or_init(std::time::SystemTime::now).elapsed().unwrap_or_default()
}

fn draining(root: &std::path::Path) -> Option<u64> {
    let start = *STARTED.get_or_init(std::time::SystemTime::now);
    let at = std::fs::metadata(root.join(".capikoma").join("deploying")).and_then(|m| m.modified()).ok()?;
    if at < start {
        return None;
    }
    let gone = at.elapsed().map_or(0, |d| d.as_secs());
    (gone < DRAIN_MAX_S).then(|| DRAIN_MAX_S - gone)
}

/// How long a deploy holds new work at the most (Coolify's build and the swap: 5 to 8 minutes).
const DRAIN_MAX_S: u64 = 600;

/// The person's access behind a link (the administrator's link: everything).
fn agent_access(app: &App, t: &Token) -> crate::api::Access {
    t.user.map(|u| app.capibara.access_now(u)).unwrap_or_default()
}

/// «Subir a Capibara», the agents' part: the scan's works there (`lang`, `q`). Uploading needs the Subir a Capibara permission.
async fn capibara_works(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Query(x): Query<HashMap<String, String>>) -> R {
    let get = |k: &str| x.get(k).cloned().unwrap_or_default();
    crate::publish::agent_works(&app, agent_access(&app, &t), q.p, get("lang"), get("q")).await
}

/// The chapter's upload plan in `lang`: the work there, the suggested number and title, the pages and those left out.
async fn capibara_plan(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Query(x): Query<HashMap<String, String>>) -> R {
    crate::publish::agent_plan(&app, agent_access(&app, &t), q.p, q.ch, x.get("lang").cloned().unwrap_or_default()).await
}

/// The chapter's upload plan written (`lang`, the body as the app's: workId, number, title?, volumeNumber?,
/// excluded?, reviewed): a «Subir a Capibara» token only.
async fn capibara_plan_put(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Query(x): Query<HashMap<String, String>>, Json(b): Json<Value>) -> R {
    crate::publish::agent_plan_put(&app, agent_access(&app, &t), q.p, q.ch, x.get("lang").cloned().unwrap_or_default(), b).await
}

/// The upload started (`then`: avisar, publicar, else a draft); one already going up of the work: queued.
async fn capibara_upload(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Query(x): Query<HashMap<String, String>>) -> R {
    let get = |k: &str| x.get(k).cloned().unwrap_or_default();
    crate::publish::agent_upload(&app, agent_access(&app, &t), q.p, q.ch, get("lang"), get("then")).await
}

/// How the upload goes: running, done of total, the chapter there, its error.
async fn capibara_status(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Query(x): Query<HashMap<String, String>>) -> R {
    crate::publish::agent_status(&app, agent_access(&app, &t), q.p, q.ch, x.get("lang").cloned().unwrap_or_default()).await
}

async fn capibara_stop(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Query(x): Query<HashMap<String, String>>) -> R {
    crate::publish::agent_stop(&app, agent_access(&app, &t), q.p, q.ch, x.get("lang").cloned().unwrap_or_default()).await
}

/// The draft published (`notify=1`: its followers told).
async fn capibara_publish(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Query(x): Query<HashMap<String, String>>) -> R {
    let notify = matches!(x.get("notify").map(String::as_str), Some("1" | "true" | "yes"));
    crate::publish::agent_publish(&app, agent_access(&app, &t), q.p, q.ch, x.get("lang").cloned().unwrap_or_default(), notify).await
}

/// A chapter's pages, each with where it stands: enough to plan it with one call.
async fn pages(State(app): S, Query(q): Query<Q>) -> R {
    if q.p.is_empty() || q.ch.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "p (the work) and ch (the chapter) are needed: GET projects lists them, GET chapters?p=… a work's chapters"));
    }
    library::safe_rel(&q.ch)?;
    let notes = app.store.notes(&q.p, Some(&q.ch));
    let base_lang = library::project(&app.cfg, &q.p).map(|p| p.base_lang).unwrap_or_else(|_| "es".into());
    let skip = library::skipped_pages(&app.cfg.root.join(&q.p), &q.ch);
    let out: Vec<Value> = library::list_pages(&app.cfg.root.join(&q.p), &q.ch)
        .into_iter()
        .filter_map(|pg| Page::new(&app.cfg, &q.p, &q.ch, &pg).ok())
        .map(|page| {
            let mut v = page_state(&page, &base_lang, &notes);
            if skip.contains(&page.page) {
                v["skipped"] = json!("not translated (a cover, an index): leave it; POST page/skip {\"skip\":false} puts it back");
            }
            v
        })
        .collect();
    // (a volume: where its chapters seem to start, said with the list, before anyone letters it as one chapter)
    let split = (out.len() >= 60).then(|| split_starts(&app.cfg.root.join(&q.p), &q.ch)).filter(|(c, _, _)| c.len() >= 2);
    if let Some((chapters, _, _)) = split {
        let mut v = json!({"project": q.p, "chapter": q.ch, "base_lang": base_lang, "pages": out, "next": "more than one page to do: the chapter's guide, one call, `GET /?p=…&ch=…&chapter=1`"});
        v["volume"] = json!({"chapters": chapters, "said": "this looks like a volume of several chapters: tell your person and ask whether to split it (GET chapter/split, then POST chapter/split) before working on it"});
        return Ok(Json(v));
    }
    Ok(Json(json!({"project": q.p, "chapter": q.ch, "base_lang": base_lang, "pages": out, "next": "more than one page to do: the chapter's guide, one call, `GET /?p=…&ch=…&chapter=1`"})))
}

/// Where a page stands: `pages`' row, and each page's line in the chapter's guide.
fn page_state(page: &Page, base_lang: &str, notes: &[Note]) -> Value {
    let open = notes.iter().filter(|n| n.page == page.page && n.status == NoteStatus::Open).count();
    let guion = crate::script::load(page, base_lang).entries.len();
    let cached = std::fs::read(page.layers_cache()).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok());
    let count = |g: &str| cached.as_ref().and_then(|c| c["groups"][g]["children"].as_array().map(Vec::len)).unwrap_or(0);
    let last = last_review(page);
    json!({"page": page.page, "psd": page.psd().exists(), "raw_size": page.raw_size(), "open_notes": open, "guion": guion, "guion_written": crate::script::written(page, base_lang), "typed": count(&format!("lang_{base_lang}")), "cleaned": count("clean"),
        "waiting_lama": waiting_lama(page, 1.0).len(), "reviewed": last["verdict"].clone()})
}

/// Each page's state as `page_state` says it (Usar Capibot measures what a run would do from it).
pub(crate) fn pages_state(app: &App, project: &str, ch: &str, pages: &[String]) -> Vec<(String, Value)> {
    let lang = library::project(&app.cfg, project).map(|p| p.base_lang).unwrap_or_else(|_| "es".into());
    let notes = app.store.notes(project, Some(ch));
    pages.iter().filter_map(|pg| Page::new(&app.cfg, project, ch, pg).ok().map(|page| (pg.clone(), page_state(&page, &lang, &notes)))).collect()
}

/// Where review's last word on a page is kept, with the page's version when it was said.
fn last_review_path(page: &Page) -> std::path::PathBuf {
    page.dir.join(".capikoma").join("review").join(&page.chapter).join(format!("{}.last.json", page.page))
}

fn last_review(page: &Page) -> Value {
    std::fs::read(last_review_path(page)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null)
}

/// Review's word kept for `status` and `pages`, from any answer that has one.
fn remember_review(page: &Page, r: &Value) {
    if !r["verdict"].is_string() {
        return;
    }
    let mut keep = serde_json::Map::new();
    for k in ["verdict", "type", "clean", "clean_pending", "only_type", "round", "rounds_left", "left", "minor", "waiting_lama", "off_tag"] {
        if !r[k].is_null() {
            keep.insert(k.to_string(), r[k].clone());
        }
    }
    keep.insert("at".into(), json!(now_ms()));
    keep.insert("version".into(), json!(version(page)));
    let p = last_review_path(page);
    if let Some(d) = p.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    if let Ok(b) = serde_json::to_vec(&Value::Object(keep)) {
        let _ = crate::store::write_atomic(&p, &b);
    }
}

/// What every change's results get once its job ended: each fragment's one word, and review's word kept.
fn results_after(app: &App, page: &Page, results: &mut Value) {
    for r in results.as_array_mut().into_iter().flatten() {
        if r["result"]["verdict"].is_string() {
            fragments_in(app, page, &mut r["result"]);
            remember_review(page, &r["result"]);
        }
    }
}

#[derive(Deserialize, Default)]
struct OnlyQ {
    /// `n=1,2`: only those items' rows.
    #[serde(default)]
    n: String,
}

/// `n=1,2` as its numbers; none said (or nothing readable): every item.
fn only_items(said: &str) -> Option<Vec<u64>> {
    let ns: Vec<u64> = said.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    (!ns.is_empty()).then_some(ns)
}

/// `rows`' objects about those items (their `n`, or the number their `layer` or `name` says), and those about no item when nothing narrows.
fn keep_items(rows: &mut Value, ns: &[u64]) {
    if let Some(list) = rows.as_array_mut() {
        list.retain(|r| {
            let by_name = |k: &str| r[k].as_str().and_then(|l| l.rsplit('/').next()).and_then(|l| l.strip_prefix("fragment_")).and_then(|l| l.split('_').next()).and_then(|x| x.parse::<u64>().ok());
            r["n"].as_u64().or_else(|| by_name("layer")).or_else(|| by_name("name")).is_some_and(|n| ns.contains(&n))
        });
    }
}

/// A page where it stands, read only, nothing rendered: review's last word and whether the page changed since, its texts, its guion against them, its fragments.
async fn status(State(app): S, Query(q): Query<Q>, Query(only): Query<OnlyQ>) -> R {
    let page = page_of(&app, &q)?;
    let base_lang = library::project(&app.cfg, &q.p).map(|p| p.base_lang).unwrap_or_else(|_| "es".into());
    let lang = if q.view.is_empty() { base_lang } else { q.view.clone() };
    let scale = page_scale(&page);
    let tree = layers(&app, &page).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
    let guion = crate::projectcfg::script_answer(&app, &page, &lang)?.0;
    let by_layer: HashMap<String, &Value> = guion["entries"].as_array().into_iter().flatten().filter_map(|e| e["layer"].as_str().map(|l| (l.to_string(), e))).collect();
    let mut differ = vec![];
    let texts: Vec<Value> = tree["groups"][format!("lang_{lang}").as_str()]["children"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["kind"] == "Type")
        .map(|c| {
            let name = c["name"].as_str().unwrap_or("");
            let entry = by_layer.get(&format!("lang_{lang}/{name}"));
            let plain = |v: &Value| v.as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
            if let Some(e) = entry.filter(|e| plain(&e["text"]).to_lowercase() != plain(&c["text"]).to_lowercase()) {
                differ.push(json!({"layer": name, "n": e["n"], "guion": e["text"], "page": c["text"]}));
            }
            let b: Vec<f64> = c["bounds"].as_array().map(|b| b.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
            json!({"layer": name, "n": entry.map_or(Value::Null, |e| e["n"].clone()), "tag": entry.map_or(Value::Null, |e| e["tag"].clone()), "text": c["text"],
                "size_raw": c["style"]["size"].as_f64().map(|s| (s / scale * 10.0).round() / 10.0), "font": c["style"]["font"], "face": c["style"]["fontStyle"], "color": c["style"]["color"],
                "box": if b.len() == 4 { json!([(b[0] / scale).round(), (b[1] / scale).round(), ((b[0] + b[2]) / scale).round(), ((b[1] + b[3]) / scale).round()]) } else { Value::Null }})
        })
        .collect();
    let mut last = last_review(&page);
    if last.is_object() {
        last["current"] = json!(last["version"] == json!(version(&page)));
    }
    let fragments = fragment_states(&app, &page);
    let waits = fragments.iter().filter(|f| matches!(f["state"].as_str(), Some("queued" | "on a PC" | "arrived"))).count();
    let (mut texts, mut differ, mut fragments) = (Value::Array(texts), Value::Array(differ), Value::Array(fragments));
    if let Some(ns) = only_items(&only.n) {
        keep_items(&mut texts, &ns);
        keep_items(&mut differ, &ns);
        keep_items(&mut fragments, &ns);
        for k in ["left", "minor"] {
            if let Some(rows) = last.get_mut(k) {
                keep_items(rows, &ns);
            }
        }
    }
    Ok(Json(json!({
        "page": q.pg, "has_psd": page.psd().exists(), "review": last, "texts": texts,
        "guion": {"entries": guion["entries"].as_array().map_or(0, Vec::len), "differ": differ, "unplaced": guion["entries"].as_array().into_iter().flatten().filter(|e| e["layer"].is_null()).map(|e| e["id"].clone()).collect::<Vec<_>>(), "without_entry": guion["without_entry"]},
        "fragments": fragments, "waiting_lama": waits,
        "said": "`review`: its last word, `current` false when the page changed since (a `review` tool call says it again); `box` is x0,y0,x1,y1 in raw px",
    })))
}

/// One tool's description, its input and what it needs, a few lines (`GET tools` is all of them).
async fn tool_doc(State(app): S, Query(d): Query<ToolQ>) -> R {
    let Json(all) = tools_catalog(State(app)).await?;
    let list = all["tools"].as_array().cloned().unwrap_or_default();
    match list.iter().find(|t| t["name"] == d.name.as_str()) {
        Some(t) => Ok(Json(json!({"name": t["name"], "does": t["description"], "input": t["input_schema"]["properties"], "required": t["input_schema"]["required"],
            "needs": perms::tool(&d.name).map(|l| l.iter().map(|p| p.name()).collect::<Vec<_>>())}))),
        None if MEASURE.contains(&d.name.as_str()) => Ok(Json(json!({"name": d.name, "does": "a measure, no change: POST measure {\"name\":…,\"args\":…}; its arguments: GET /?full=1, the measures' paragraph"}))),
        None => Err(err(StatusCode::NOT_FOUND, format!("no tool `{}`: {}", d.name, list.iter().filter_map(|t| t["name"].as_str()).collect::<Vec<_>>().join(", ")))),
    }
}

#[derive(Deserialize, Default)]
struct ToolQ {
    #[serde(default)]
    name: String,
}

#[derive(Deserialize, Default)]
struct LamaQ {
    /// Seconds to wait (at most 120) for what the page has waiting for Manga LaMa to be in its PSD.
    #[serde(default)]
    wait: u64,
    #[serde(default)]
    wait_lama: u64,
    /// `lama` only, `review=1`: once nothing waits, review's answer, as a `tools` call with it gives it.
    #[serde(default)]
    review: String,
}

async fn page(State(app): S, Query(q): Query<Q>, Query(w): Query<LamaQ>) -> R {
    let page = page_of(&app, &q)?;
    if w.wait_lama > 0 {
        lama_wait(&app, &page, w.wait_lama).await;
    }
    let (pcs, browsers, _) = app.gpu.connected(Some(&q.p));
    let proj = library::project(&app.cfg, &q.p)?;
    let tree = layers(&app, &page).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
    let raw = page.raw_size();
    let psd = page.psd_size();
    let scale = match (raw, psd) {
        (Some((rw, _)), Some((pw, _))) if rw > 0 => pw as f64 / rw as f64,
        _ => 1.0,
    };
    let notes: Vec<Note> = app.store.notes(&q.p, Some(&q.ch)).into_iter().filter(|n| n.page == q.pg).collect();
    // every layer's box in raw px too (the tools take raw px; the tree's bounds are the PSD's [x, y, w, h])
    let mut tree = tree;
    if let Some(groups) = tree.get_mut("groups").and_then(Value::as_object_mut) {
        for g in groups.values_mut() {
            for c in g.get_mut("children").and_then(Value::as_array_mut).into_iter().flatten() {
                if let Some(b) = c["bounds"].as_array().filter(|b| b.len() == 4).map(|b| b.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect::<Vec<_>>()) {
                    c["bounds_raw"] = json!([(b[0] / scale).round(), (b[1] / scale).round(), ((b[0] + b[2]) / scale).round(), ((b[1] + b[3]) / scale).round()]);
                }
                // (the tools take sizes in raw px too: style.size is the PSD's)
                if let Some(sz) = c["style"]["size"].as_f64() {
                    c["style"]["size_raw"] = json!((sz / scale * 10.0).round() / 10.0);
                }
            }
        }
    }
    let jobs: Vec<Value> = app
        .queue
        .list()
        .into_iter()
        .filter(|j| j.project == q.p && j.chapter == q.ch && j.page == q.pg && !j.finished())
        .map(|j| json!({"id": j.id, "state": j.state, "by": j.by}))
        .collect();
    Ok(Json(json!({
        "project": q.p, "chapter": q.ch, "page": q.pg, "langs": proj.langs, "base_lang": proj.base_lang,
        "raw_size": raw, "psd_size": psd, "scale": scale, "has_psd": page.psd().exists(),
        "real_size": crate::rawsize::cached_or_detect(&page).await.ok().flatten().map(|r| json!({"size": r.size, "factor": (r.factor * 100.0).round() / 100.0})),
        // (changes with every save: `&v=<version>` on a view's URL makes a new URL for a fetch tool that keeps them)
        "version": version(&page),
        "layers": tree, "notes": notes, "busy": jobs,
        // (an upscale asked for it and not arrived yet: a PC's failure said here, not only in the server's log)
        "upscales": upscales_of(&app, &q.p, Some(&page)),
        // the parts of cleans waiting for Manga LaMa (it runs in the person's browser or on their PC, never on the
        // server): they look unclean until then
        "waiting_lama": waiting_lama(&page, scale),
        // the AI masks made on it (ai_mask): a draft waits for the agent's check and its ai_remove
        "ai_masks": ai_masks(&page, 20),
        // its last results ({name, fragment, when (ms), done, box_raw}): look there after one comes
        "lama_results": lama_results(&app.cfg.root, &page, scale, 10),
        // who does Manga LaMa right now: PCs (Capikoma Desktop) and people's browsers serving the team (the switch in
        // Capikoma's top bar); with none, what waits is done when someone opens the page or turns one on
        "gpu_workers": pcs,
        "browser_workers": browsers,
        "compute_note": (pcs + browsers == 0).then_some(NO_WORKER),
    })))
}

/// PSD px per raw px of a page (1 without a PSD).
fn page_scale(page: &Page) -> f64 {
    match (page.raw_size(), page.psd_size()) {
        (Some((rw, _)), Some((pw, _))) if rw > 0 => pw as f64 / rw as f64,
        _ => 1.0,
    }
}

/// What of a page waits for Manga LaMa, and what came back, after waiting `wait` seconds (at most 120) for the
/// waiting list to empty: no polling loop for the agent. Answered at once when nothing waits, or when no GPU worker
/// can do it (then nothing would come).
async fn lama(State(app): S, Agent(t): Agent, h: HeaderMap, Query(q): Query<Q>, Query(w): Query<LamaQ>) -> Change {
    let page = page_of(&app, &q)?;
    // (one call: what agents did in two after each page_auto's "pendiente"; the wait short, the two together under the proxy's limit)
    let asked = !matches!(w.review.as_str(), "" | "0" | "false");
    let secs = w.wait.max(w.wait_lama);
    let got = lama_wait(&app, &page, if asked { secs.min(10) } else { secs }).await;
    if !asked || got["done"] != true {
        let mut v = got;
        if asked {
            v["review_not_run"] = json!("what waits hasn't landed: review would only say pendiente. Call again");
        }
        return Ok((StatusCode::OK, Json(v)));
    }
    let (st, Json(mut v)) = run_tools(&app, &h, &t, &page, vec![json!({"name": "review", "input": {}})]).await?;
    v["lama"] = json!({"done": true, "waited_s": got["waited_s"], "said": got["said"]});
    Ok((st, Json(v)))
}

async fn lama_wait(app: &App, page: &Page, secs: u64) -> Value {
    let scale = page_scale(page);
    let t0 = std::time::Instant::now();
    let until = t0 + std::time::Duration::from_secs(secs.min(CALL_WAIT));
    loop {
        let waiting = waiting_lama(page, scale);
        let (pcs, browsers, _) = app.gpu.connected(Some(&page.project));
        let nobody = pcs + browsers == 0;
        if waiting.is_empty() || nobody || std::time::Instant::now() >= until {
            let drafts: Vec<Value> = ai_masks(page, 50).into_iter().filter(|m| m["state"] == "draft").collect();
            let waited = t0.elapsed().as_secs();
            let said = if waiting.is_empty() {
                "nothing waits for Manga LaMa: every result is in the PSD (look at them: compare with view clean)".to_string()
            } else if nobody {
                NO_WORKER.to_string()
            } else {
                format!("{} still waiting after {waited} s: call again with &wait=80 (it answers as soon as they are in)", waiting.len())
            };
            let mut v = json!({
                "done": waiting.is_empty(), "waiting": waiting, "waited_s": waited, "said": said, "fragments": fragment_states(app, page), "pc_connected": !nobody,
                "lama_results": lama_results(&app.cfg.root, page, scale, 10), "gpu_workers": pcs, "browser_workers": browsers,
            });
            if !waiting.is_empty() && !nobody {
                v["eta"] = lama_eta(app, page, pcs + browsers);
            }
            if !drafts.is_empty() {
                // (masks made and never queued: they wait for nobody until ai_remove)
                v["draft_masks"] = json!(drafts);
                v["drafts_said"] = json!(format!("{} draft mask(s) made and never queued: they aren't waiting, nothing comes of them until `ai_remove` (or `ai_mask` with `delete`)", drafts.len()));
            }
            return v;
        }
        tokio::time::sleep(std::time::Duration::from_millis(1000)).await;
    }
}

/// How long what the page waits for is likely to take: what's ahead in the work, at the pace the PCs have kept.
fn lama_eta(app: &App, page: &Page, workers: usize) -> Value {
    let ahead: usize = crate::gpu::waiting(&app.cfg.root).iter().filter(|(k, _)| k.0 == page.project).map(|(_, n)| n.len()).sum();
    match app.gpu.pace_secs() {
        Some(each) => {
            let s = (ahead.max(1) as f64 * each / workers.max(1) as f64).ceil() as u64;
            json!({"seconds": s, "said": format!("about {s} s: {ahead} fragment(s) to do in this work, about {each:.0} s each lately, {workers} worker(s)")})
        }
        None => json!({"seconds": Value::Null, "said": format!("{ahead} fragment(s) to do in this work, {workers} worker(s); no recent time to go by")}),
    }
}

/// Each fragment's one word, the one source `lama`, `review` and `status` read: queued, on a PC, arrived (its result here, going into the PSD with the page's
/// next save), in the PSD, nothing back (Manga LaMa returned nothing: nothing changed there).
/// The items a fragment's clean holds: its own, or all a sign's one mask took (`covers`): an agent reads items, never a fragment's number.
fn items_of_fragment(masks: &Value, name: &str, own: Option<u64>) -> Value {
    let covers = masks["masks"].as_object().into_iter().flat_map(|m| m.values()).find(|m| m["name"] == name && m["state"] == "queued" && m["covers"].is_array());
    covers.map_or_else(|| json!(own.into_iter().collect::<Vec<_>>()), |m| m["covers"].clone())
}

fn fragment_states(app: &App, page: &Page) -> Vec<Value> {
    let key = (page.project.clone(), page.chapter.clone(), page.page.clone());
    let n_of = |name: &str| name.strip_prefix("fragment_").and_then(|r| r.split('_').next()).and_then(|x| x.parse::<u64>().ok());
    let base = page.dir.join(".capikoma");
    let log: Vec<Value> = std::fs::read(base.join("lama").join(&page.chapter).join(format!("{}.json", page.page))).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let pending = waiting_lama(page, 1.0);
    let missing: std::collections::HashSet<String> = crate::gpu::missing_redraws(&app.cfg.root, &key).into_iter().collect();
    let masks: Value = std::fs::read(base.join("aimask").join(&page.chapter).join(format!("{}.json", page.page))).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let items_of = |name: &str| items_of_fragment(&masks, name, n_of(name));
    let mut out: Vec<Value> = vec![];
    let names: std::collections::HashSet<String> = pending.iter().filter_map(|w| w["name"].as_str().map(str::to_string)).collect();
    for w in &pending {
        let Some(name) = w["name"].as_str() else { continue };
        let state = if !missing.contains(name) { "arrived" } else if app.gpu.on_a_pc(&key, name) { "on a PC" } else { "queued" };
        out.push(json!({"name": name, "n": n_of(name), "items": items_of(name), "state": state}));
    }
    for x in log.iter().rev() {
        let Some(name) = x["name"].as_str() else { continue };
        // (the newest word of each: one queued again is what it is now)
        if names.contains(name) || out.iter().any(|o| o["name"] == name) {
            continue;
        }
        out.push(json!({"name": name, "n": n_of(name), "items": items_of(name), "state": if x["empty"] == true { "nothing changed" } else { "in the PSD" }}));
    }
    out
}

/// A review's answer with each fragment's word, and nothing said landed that isn't in the PSD yet (`lama` and review said "landed" and "waiting" of one item).
fn fragments_in(app: &App, page: &Page, v: &mut Value) {
    let states = fragment_states(app, page);
    if states.is_empty() {
        return;
    }
    let waits: Vec<u64> = states.iter().filter(|f| matches!(f["state"].as_str(), Some("queued" | "on a PC" | "arrived"))).filter_map(|f| f["n"].as_u64()).collect();
    if let Some(l) = v.get_mut("landed").and_then(Value::as_array_mut) {
        l.retain(|n| !n.as_u64().is_some_and(|n| waits.contains(&n)));
    }
    v["fragments"] = json!(states);
}

/// Said when an agent's work waits for Manga LaMa and nobody can do it.
pub const NO_WORKER: &str = "nobody can redraw it now: no GPU worker is connected. Tell the person plainly: open the Capikoma app on a PC with its GPU worker on (Configuración, PCs con GPU). Then pause the Manga LaMa work and wait until they say to go on; meanwhile you may keep doing the parts that need no GPU (fill cleans, lettering)";

/// The work's compute: the workers that may serve it (PCs, browsers, busy ones) and what waits for them.
fn compute_of(app: &App, project: &str) -> Value {
    let (pcs, browsers, busy) = app.gpu.connected(Some(project));
    // (the server's own worker counted apart: it does Manga LaMa on its processor, never an upscale; Fire Punch c004's
    // upscale waited with «pc_workers 1» and the letterer asked why that PC didn't take it)
    let server_cpu = app.gpu.server_worker_connected();
    let pcs = pcs.saturating_sub(usize::from(server_cpu));
    let waiting: Vec<crate::gpu::Waiting> = crate::gpu::waiting(&app.cfg.root).into_iter().filter(|(k, _)| k.0 == project).collect();
    let fragments: usize = waiting.iter().map(|(_, n)| n.len()).sum();
    let ups = upscales_of(app, project, None);
    let upscales = ups.len();
    let note = if pcs + browsers > 0 {
        Value::Null
    } else if upscales > 0 {
        json!("the upscales wait for a PC with its GPU: none is connected (the server's own worker does Manga LaMa on its processor, never an upscale). Tell the person plainly: open the Capikoma app on a PC with its GPU worker on (Configuración, PCs con GPU); meanwhile go on with what needs no upscale")
    } else if fragments > 0 && server_cpu {
        json!("no PC with a GPU is connected: Manga LaMa runs on the server's own processor, slower (minutes a mask); wait for it, or tell the person a PC's GPU would be faster")
    } else if fragments > 0 {
        json!(NO_WORKER)
    } else {
        json!("no GPU worker is connected: Manga LaMa work you queue (ai_remove) will wait until the person opens the Capikoma app on a PC with its GPU worker on (Configuración, PCs con GPU)")
    };
    json!({
        "project": project, "pc_workers": pcs, "server_cpu_worker": server_cpu, "browser_workers": browsers, "busy": busy,
        "waiting": fragments, "waiting_pages": waiting.len(), "waiting_upscales": upscales, "upscales": ups, "note": note,
    })
}

/// The upscales waiting for a PC (of the work, or of one page): where each is, why it failed last on a PC (that PC
/// won't take it again for a while, another may) and how to take it off the queue.
fn upscales_of(app: &App, project: &str, page: Option<&Page>) -> Vec<Value> {
    app.gpu
        .waiting_upscales(Some(project))
        .into_iter()
        .filter(|u| page.is_none_or(|p| u.chapter == p.chapter && u.page == p.page))
        .map(|u| {
            let now = app.gpu.upscale_now(&u);
            let state = match (&now.holder, now.needs_newer) {
                (Some(h), _) => format!("on {}", h.label),
                (None, true) => "waiting for a PC that can do it as asked: the ones connected have an older Capikoma app".to_string(),
                (None, false) => "queued".to_string(),
            };
            let failed = app.gpu.upscale_failure(u.id).map(|why| json!({"on": now.failed.as_ref().map(|f| f.label.clone()), "why": why}));
            json!({"id": u.id, "chapter": u.chapter, "page": u.page, "scale": u.scale, "opts": u.opts, "state": state, "failed": failed,
                "cancel": format!("POST do?p=…&ch=…&pg=…&do=cancel_upscale&id={}", u.id)})
        })
        .chain(app.gpu.landed_of(project).into_iter().filter(|(_, _, c, p, _)| page.is_none_or(|pg| *c == pg.chapter && *p == pg.page)).map(|(id, job, c, p, scale)| {
            // (its picture came in: how the job laying it in went; a failed one says why)
            let j = app.queue.get(job);
            let (state, why) = match j.as_ref().map(|j| j.state) {
                Some(crate::jobs::State::Done) => ("done".to_string(), None),
                Some(crate::jobs::State::Failed) => ("failed".to_string(), j.as_ref().and_then(|j| j.error.clone())),
                Some(_) => ("laying it in".to_string(), None),
                None => ("landed".to_string(), None),
            };
            json!({"id": id, "chapter": c, "page": p, "scale": scale, "state": state, "job": job,
                   "failed": why.map(|w| json!({"on": "server", "why": w}))})
        }))
        .collect()
}

/// Who can do the image AI for the work now, and what waits (Manga LaMa fragments, upscales).
async fn compute(State(app): S, Query(q): Query<Q>) -> R {
    if q.p.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "p (project) is needed"));
    }
    library::project(&app.cfg, &q.p)?;
    let mut v = compute_of(&app, &q.p);
    // the last Manga LaMa results: of the page given (ch, pg), else of the work's pages
    v["lama_results"] = if !q.ch.is_empty() && !q.pg.is_empty() {
        let page = page_of(&app, &q)?;
        let scale = match (page.raw_size(), page.psd_size()) {
            (Some((rw, _)), Some((pw, _))) if rw > 0 => pw as f64 / rw as f64,
            _ => 1.0,
        };
        json!(lama_results(&app.cfg.root, &page, scale, 10))
    } else {
        json!(work_lama_results(&app, &q.p, 10))
    };
    Ok(Json(v))
}

/// The work's last Manga LaMa results that went into its pages' PSDs, newest first, each with its page.
fn work_lama_results(app: &App, project: &str, most: usize) -> Vec<Value> {
    let base = app.cfg.root.join(project).join(".capikoma").join("lama");
    let mut out = vec![];
    let mut stack = vec![base.clone()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let (Some(stem), Ok(rel)) = (p.file_stem().map(|s| s.to_string_lossy().to_string()), p.parent().unwrap_or(&p).strip_prefix(&base)) else { continue };
            let ch = rel.to_string_lossy().replace('\\', "/");
            let log: Vec<Value> = std::fs::read(&p).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
            out.extend(log.iter().map(|x| json!({"chapter": ch, "page": stem, "name": x["name"], "fragment": x["fragment"], "when": x["at"], "done": true})));
        }
    }
    out.sort_by_key(|x| std::cmp::Reverse(x["when"].as_u64().unwrap_or(0)));
    out.truncate(most);
    out
}

/// The fragments of a page waiting for Manga LaMa now.
fn lama_waiting(app: &App, page: &Page) -> std::collections::HashSet<String> {
    crate::gpu::missing_redraws(&app.cfg.root, &(page.project.clone(), page.chapter.clone(), page.page.clone())).into_iter().collect()
}

/// An answer told, plainly, that what the call left for Manga LaMa has nobody to do it (`before`: what waited before
/// the call).
fn tell_no_worker(app: &App, page: &Page, before: &std::collections::HashSet<String>, v: &mut Value) {
    let (pcs, browsers, _) = app.gpu.connected(Some(&page.project));
    if pcs + browsers == 0 && lama_waiting(app, page).iter().any(|n| !before.contains(n)) {
        v["compute"] = json!(NO_WORKER);
    }
}

/// The work's rules (its rules.yaml: languages, translation decisions, style per language, fonts, glossary), as text
/// and parsed.
async fn rules(State(app): S, Query(q): Query<Q>) -> R {
    library::project(&app.cfg, &q.p)?;
    let text = std::fs::read_to_string(app.cfg.root.join(&q.p).join("rules.yaml")).unwrap_or_default();
    let parsed: Value = serde_yaml::from_str::<serde_yaml::Value>(&text).ok().and_then(|v| serde_json::to_value(v).ok()).unwrap_or(Value::Null);
    let fonts: serde_json::Map<String, Value> = crate::script::role_fonts(&crate::script::tags(&app.cfg.root.join(&q.p))).into_iter().map(|(r, f)| (r.to_string(), json!(f))).collect();
    Ok(Json(json!({"project": q.p, "rules": parsed, "text": text, "fonts": fonts})))
}

async fn unknown(uri: axum::http::Uri) -> Response {
    let path = uri.path().split("/agent/v1/").nth(1).unwrap_or("").trim_matches('/').to_string();
    let what = path.rsplit('/').next().unwrap_or("").to_string();
    let mut near: Vec<(usize, Value)> = route_docs("").into_iter().map(|r| (near_path(r["path"].as_str().unwrap_or(""), &path), r)).filter(|(n, _)| *n > 0).collect();
    near.sort_by_key(|(n, _)| std::cmp::Reverse(*n));
    let near: Vec<Value> = near.into_iter().take(5).map(|(_, r)| r).collect();
    let mut v = json!({"error": format!("no endpoint `{path}` in the agent API"), "near": near, "all": "GET routes (every endpoint: method, permission, call, what it does); GET routes?q=word finds by words", "guide": "GET the API's root (the link you were given) for the guide"});
    if let Some(d) = instead(&what) {
        v["instead"] = json!(d);
    }
    (StatusCode::NOT_FOUND, Json(v)).into_response()
}

/// How many words of `asked` endpoint `have` has (one in the other, or a letter off): 0, not what they meant.
fn near_path(have: &str, asked: &str) -> usize {
    let words = |x: &str| x.split(['/', '_', '-', '.']).filter(|w| w.len() > 2).map(str::to_lowercase).collect::<Vec<_>>();
    let (h, a) = (words(have), words(asked));
    let close = |x: &str, y: &str| x.contains(y) || y.contains(x) || (x.len() == y.len() && x.chars().zip(y.chars()).filter(|(p, q)| p != q).count() <= 1);
    a.iter().filter(|w| h.iter().any(|x| close(x, w))).count()
}

#[derive(Deserialize, Default)]
struct RoutesQ {
    #[serde(default)]
    q: String,
}

/// GET routes[?q=words]: every endpoint of the API from THE table (methods, what each needs), with the guide's row
/// for it (`call`: how it's called, `what`: what it does). `q` keeps those whose path or row has every word.
async fn routes_list(Query(q): Query<RoutesQ>) -> Json<Value> {
    let all = route_docs(&q.q);
    Json(json!({"count": all.len(), "routes": all, "base": "every path below is the link you were given + the path", "pg": "a page's full name, a piece only one page has (p003) or #N, its place"}))
}

/// The guide's table rows (`| `METHOD {BASE}/path…` | what |`): (call, what).
fn guide_rows() -> Vec<(String, String)> {
    paid_parts(INDEX, true)
        .lines()
        .filter(|l| l.starts_with("| `") && l.contains("{BASE}/"))
        .filter_map(|l| {
            let rest = l.strip_prefix("| ")?;
            let cut = rest.find(" | ")?;
            Some((rest[..cut].replace("{BASE}", "").replace('`', ""), rest[cut + 3..].trim_end_matches(" |").trim().to_string()))
        })
        .collect()
}

/// Every route with its methods, needs and guide rows, filtered by `q`'s words.
fn route_docs(q: &str) -> Vec<Value> {
    let rows = guide_rows();
    let words: Vec<String> = q.split_whitespace().map(str::to_lowercase).collect();
    let mut all = routes()
        .into_iter()
        .filter(|(path, _, _)| !path.contains("{*rest}") && *path != "/agent/v1/")
        .filter_map(|(path, table, _)| {
            let short = path.strip_prefix("/agent/v1").unwrap_or(path);
            let short = if short.is_empty() { "/" } else { short };
            // (the rows that call this path: `/pages?` is `pages`, not `pages/move`)
            let key = short.split("/{").next().unwrap_or(short);
            let mine: Vec<&(String, String)> = rows
                .iter()
                .filter(|(call, _)| {
                    call.split_whitespace().any(|w| {
                        let w = w.trim_start_matches(['·', '(']);
                        w == key || w.starts_with(&format!("{key}?")) || w.starts_with(&format!("{key}/{{")) || (key == "/" && w.starts_with("/?"))
                    })
                })
                .collect();
            let methods: Vec<Value> = table.iter().map(|(m, need)| json!({"method": m, "needs": need_said(*need)})).collect();
            let v = json!({"path": short, "methods": methods, "calls": mine.iter().map(|(c, _)| c).collect::<Vec<_>>(), "what": mine.iter().map(|(_, w)| w).collect::<Vec<_>>()});
            let text = v.to_string().to_lowercase();
            words.iter().all(|w| text.contains(w)).then_some(v)
        })
        .collect::<Vec<_>>();
    // (those whose path has the words first)
    all.sort_by_key(|v| {
        let path = v["path"].as_str().unwrap_or("").to_lowercase();
        words.iter().filter(|w| !path.contains(w.as_str())).count()
    });
    all
}

/// What a route's method needs, as a word an agent reads against `GET me`'s `may`.
fn need_said(n: Need) -> String {
    match n {
        Need::Open => "nothing (no token)".into(),
        Need::Guide => "nothing; with a token it also shows the page".into(),
        Need::Has(p) => p.id().into(),
        Need::Do => "what the step asks (GET me: jobs)".into(),
        Need::Tools | Need::ChapterTools | Need::ChapterFixes => "what each tool asks (GET tools)".into(),
        other => format!("{other:?}").to_lowercase(),
    }
}

/// One page at a time for every agent (the owner's rule, 2026-11-17: a chapter done in bulk came out badly, every
/// time): the calls that work on a whole chapter are refused, and a token that changes a page works on that page
/// alone until it says it ended it (`POST done` naming it) or leaves it untouched `IDLE_MS`.
mod one_page {
    use super::*;

    /// A page left this long without a change is no longer the token's page.
    pub const IDLE_MS: u64 = 30 * 60_000;

    /// The chapter-wide routes that do work (reading a chapter stays open).
    const CHAPTER_WORK: [(&str, &str); 5] = [
        ("/agent/v1/chapter/translate", "POST"),
        ("/agent/v1/chapter/tools", "POST"),
        ("/agent/v1/chapter/fixes", "POST"),
        ("/agent/v1/chapter/script", "PUT"),
        ("/agent/v1/chapter/masks", "POST"),
    ];

    /// The routes that change a page's lettering or cleaning (organizing pages, asking, notes and the end aren't).
    fn works_on_page(matched: &str, method: &str, q: &HashMap<String, String>, body: &Value) -> bool {
        let tail = matched.strip_prefix("/agent/v1").unwrap_or(matched);
        // (a call of review alone only reads: a page looked at again, at the end, is no work on it)
        if tail == "/tools" && body["calls"].as_array().is_some_and(|c| !c.is_empty() && c.iter().all(|x| x["name"] == "review" && x["input"]["dismiss"].is_null())) {
            return false;
        }
        if matched == "/agent/v1/" || tail == "/do" {
            return q.get("do").is_some_and(|d| !d.is_empty() && d != "cancel_upscale");
        }
        method != "GET"
            && matches!(tail, "/edit" | "/tools" | "/fix_page" | "/capishot" | "/ops" | "/script" | "/script/entries" | "/script/place" | "/genfill" | "/replicate")
            || (method != "GET" && tail.starts_with("/text-masks"))
    }

    fn current() -> &'static std::sync::Mutex<HashMap<String, (String, u64)>> {
        static C: OnceLock<std::sync::Mutex<HashMap<String, (String, u64)>>> = OnceLock::new();
        C.get_or_init(Default::default)
    }

    /// The page the token is on now, if it worked on one lately and hasn't ended it.
    pub fn on(token: &str, now: u64) -> Option<String> {
        current().lock().unwrap_or_else(|e| e.into_inner()).get(token).filter(|(_, last)| now.saturating_sub(*last) < IDLE_MS).map(|(k, _)| k.clone())
    }

    /// The token ended `page` (its `done`): it may go to another.
    pub fn ended(token: &str, page: &str) {
        let mut c = current().lock().unwrap_or_else(|e| e.into_inner());
        if c.get(token).is_some_and(|(k, _)| page.is_empty() || k == page || k.starts_with(&format!("{page}/"))) {
            c.remove(token);
        }
    }

    /// Why this call is refused, if it is; a page's work taken as the token's page.
    pub fn refused(token: &str, matched: &str, method: &str, q: &HashMap<String, String>, body: &Value, page: &str, now: u64) -> Option<String> {
        if CHAPTER_WORK.iter().any(|(r, m)| *r == matched && *m == method) || (matched == "/agent/v1/" && q.get("chapter").is_some_and(|c| !c.is_empty() && c != "0")) {
            return Some("one page at a time, always (your person's rule: a chapter done in bulk comes out badly): no chapter-wide work. Do each page by its own link, finish it, look at it up close beside the raw, POST done naming it, then the next".to_string());
        }
        if page.is_empty() || !works_on_page(matched, method, q, body) {
            return None;
        }
        let mut c = current().lock().unwrap_or_else(|e| e.into_inner());
        if let Some((k, last)) = c.get(token) {
            if k != page && now.saturating_sub(*last) < IDLE_MS {
                let pg = k.rsplit('/').next().unwrap_or(k);
                return Some(format!("one page at a time, always (your person's rule): you are on {pg}. Finish it, look at it up close beside the raw, then POST done?p=…&ch=…&pg={} (it says what's left) and go to the next. Nothing on another page until then", enc(pg)));
            }
        }
        c.insert(token.to_string(), (page.to_string(), now));
        None
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn one_page_until_its_done_and_no_chapter_work() {
            let q = |pairs: &[(&str, &str)]| pairs.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<HashMap<_, _>>();
            let none = q(&[]);
            assert!(refused("t1", "/agent/v1/chapter/translate", "POST", &none, &Value::Null, "", 1).is_some());
            assert!(refused("t1", "/agent/v1/", "GET", &q(&[("chapter", "1")]), &Value::Null, "", 1).is_some());
            assert!(refused("t1", "/agent/v1/chapter/translate", "GET", &none, &Value::Null, "", 1).is_none(), "reading a run is no work");
            assert!(refused("t1", "/agent/v1/tools", "POST", &none, &Value::Null, "w/c/p1", 10).is_none());
            assert!(refused("t1", "/agent/v1/edit", "POST", &none, &Value::Null, "w/c/p1", 20).is_none(), "the same page");
            assert!(refused("t1", "/agent/v1/view", "GET", &none, &Value::Null, "w/c/p2", 30).is_none(), "looking at another page is fine");
            assert!(refused("t1", "/agent/v1/tools", "POST", &none, &Value::Null, "w/c/p2", 40).unwrap().contains("you are on p1"));
            assert!(refused("t2", "/agent/v1/tools", "POST", &none, &Value::Null, "w/c/p2", 40).is_none(), "another agent");
            let review = serde_json::json!({"calls": [{"name": "review", "input": {}}]});
            assert!(refused("t1", "/agent/v1/tools", "POST", &none, &review, "w/c/p3", 45).is_none(), "review alone only reads");
            ended("t1", "w/c/p1");
            assert!(refused("t1", "/agent/v1/tools", "POST", &none, &Value::Null, "w/c/p2", 50).is_none(), "done: the next page");
            assert!(refused("t1", "/agent/v1/tools", "POST", &none, &Value::Null, "w/c/p3", 50 + IDLE_MS).is_none(), "left idle long enough");
        }
    }
}

/// The call an agent wanted when it guessed an endpoint (QP2: `jobs` for the rounds, `fonts` for the library).
fn instead(what: &str) -> Option<&'static str> {
    Some(match what {
        "fonts" | "font" | "find_fonts" | "match_font" => r#"POST measure {"name":"find_fonts","args":{"query":"Komika"}} (or {"name":"match_font","args":{"n":3}})"#,
        "jobs" | "job" | "round" | "rounds" => r#"every answer says «ronda N de 10, quedan M»; POST measure {"name":"review"} says it too; jobs/{id} only for a 202"#,
        "review" | "dismiss" => r#"POST tools {"calls":[…fixes…,{"name":"review"}]}, or POST measure {"name":"review","args":{"dismiss":[{"n":5,"kind":"leftover","why":"…"}]}}"#,
        "detect" | "ai_mask" | "text_pieces" | "line_angle" => r#"POST measure {"name":"detect","args":{}}"#,
        "fix" | "fixes" => r#"POST fix_page {"calls":[…every fix of the page, up to 60…]}: one call, one round, its review at the end"#,
        "skip" => r#"POST page/skip?p=&ch=&pg= {"skip":true}"#,
        "split" | "move" => r#"GET chapter/split?p=&ch= (where the chapters seem to start), POST chapter/split, POST page/move"#,
        _ => return None,
    })
}

/// The clean layers of a page waiting for Manga LaMa (`.capikoma/pending/<ch>/<pg>.json`): [{name, box_raw}].
fn waiting_lama(page: &Page, scale: f64) -> Vec<Value> {
    let p = page.dir.join(".capikoma").join("pending").join(&page.chapter).join(format!("{}.json", page.page));
    std::fs::read(p)
        .ok()
        .and_then(|b| serde_json::from_slice::<Vec<Value>>(&b).ok())
        .unwrap_or_default()
        .into_iter()
        .map(|w| {
            let b: Vec<f64> = w["box"].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
            // ([x, y, w, h] in PSD px there; [x0, y0, x1, y1] in raw px like the rest of the API)
            let r = if b.len() == 4 { vec![(b[0] / scale).round(), (b[1] / scale).round(), ((b[0] + b[2]) / scale).round(), ((b[1] + b[3]) / scale).round()] } else { vec![] };
            json!({"name": w["name"], "box_raw": r, "mask": w["mask"]})
        })
        .collect()
}

/// One AI mask as the agent reads it. A queued mask whose last pass came in reads done: page.py keeps it `queued` with
/// `again: done` (review finds by that state the mask a clean came from), and Fire Punch p006's two read "queued" for hours.
fn mask_row(m: &Value, landed: &HashMap<String, u64>) -> Value {
    // (done too when Manga LaMa's result for its layer came in after it was queued: Fire Punch c003 p106's m4 and m7 said
    // «queued» with nothing waiting, and the agent waited on them)
    let came = m["name"].as_str().and_then(|n| landed.get(n)).is_some_and(|&at| at >= m["at"].as_u64().unwrap_or(0));
    let state = if m["state"] == "queued" && (m["again"] == "done" || came) { json!("done") } else { m["state"].clone() };
    json!({"id": m["id"], "state": state, "name": m["name"], "n": m["n"], "px": m["px"], "box": m["box"], "by": m["by"], "at": m["at"]})
}

/// The page's AI masks (`.capikoma/aimask/<ch>/<pg>.json`, page.py aimask_path), newest first: {id, state (draft: not
/// queued yet | queued | done: its last pass came in), name (its clean layer), n, px, box (raw px), by, at}.
fn ai_masks(page: &Page, most: usize) -> Vec<Value> {
    let p = page.dir.join(".capikoma").join("aimask").join(&page.chapter).join(format!("{}.json", page.page));
    let d: Value = std::fs::read(p).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    // (Manga LaMa's results that came in, by layer: the last one's time)
    let lp = page.dir.join(".capikoma").join("lama").join(&page.chapter).join(format!("{}.json", page.page));
    let lama: Value = std::fs::read(lp).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    let mut landed: HashMap<String, u64> = HashMap::new();
    for r in lama.as_array().into_iter().flatten().filter(|r| r["done"] == true) {
        if let (Some(n), Some(at)) = (r["name"].as_str(), r["at"].as_u64()) {
            let e = landed.entry(n.to_string()).or_insert(0);
            *e = (*e).max(at);
        }
    }
    let mut out: Vec<Value> = d["masks"]
        .as_object()
        .into_iter()
        .flat_map(|m| m.values())
        .map(|m| mask_row(m, &landed))
        .collect();
    out.sort_by_key(|m| std::cmp::Reverse(m["at"].as_u64().unwrap_or(0)));
    out.truncate(most);
    out
}

/// A `box` query "x0,y0,x1,y1" (raw px) with its corners in either order (CMP3-haiku gave x1 < x0 and got "the box is
/// empty"): [left, top, right, bottom]; anything but 4 numbers: none.
fn view_box(s: &str) -> Vec<f64> {
    let v: Vec<f64> = s.split(',').filter_map(|v| v.trim().parse().ok()).collect();
    if v.len() != 4 {
        return vec![];
    }
    vec![v[0].min(v[2]), v[1].min(v[3]), v[0].max(v[2]), v[1].max(v[3])]
}

/// A view of the page as a JPEG: `view` raw | clean | a language; `box` x0,y0,x1,y1 in raw px to zoom; `w` the
/// longest side (default 1400).
async fn view(State(app): S, Query(q): Query<Q>) -> Result<Response, ApiError> {
    let page = page_of(&app, &q)?;
    // (changes made live, Capishot's commands among them, are drawn when the page is saved: saved now, so the
    // picture is the page as it is; it came a version late, and an agent judged changes it hadn't made yet)
    app.queue.flush_page(&page).await;
    let layer = if q.view.is_empty() { "clean".to_string() } else { q.view.clone() };
    let side = if q.w == 0 { 1400 } else { q.w.clamp(64, 4000) };
    let bx = view_box(&q.bx);
    let cache = app.cfg.state_dir().join("cache");
    let raw = page.raw_size();
    let bytes = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<u8>> {
        let src = page.layer(&layer).ok_or_else(|| anyhow::anyhow!("no {layer} view of this page yet"))?;
        let img = crate::images::open(&src)?;
        let (rw, _) = raw.unwrap_or((img.width(), img.height()));
        let k = img.width() as f64 / rw.max(1) as f64;
        let img = if lang_view(&layer) { image::DynamicImage::ImageRgb8(mark_waiting(img.to_rgb8(), &waiting_spots(&page), k, &text_rects(&page, &layer, k))) } else { img };
        let img = if bx.len() == 4 {
            let (x0, y0) = ((bx[0] * k).max(0.0) as u32, (bx[1] * k).max(0.0) as u32);
            let (x1, y1) = (((bx[2] * k) as u32).min(img.width()), ((bx[3] * k) as u32).min(img.height()));
            anyhow::ensure!(x1 > x0 + 4 && y1 > y0 + 4, "the box is empty or outside the page");
            img.crop_imm(x0, y0, x1 - x0, y1 - y0)
        } else {
            img
        };
        // to `side` either way: a small box is enlarged, to see fine detail
        let img = if img.width().max(img.height()) != side { img.resize(side, side, image::imageops::FilterType::CatmullRom) } else { img };
        let mut out = std::io::Cursor::new(vec![]);
        img.to_rgb8().write_to(&mut out, image::ImageFormat::Jpeg)?;
        let _ = cache;
        Ok(out.into_inner())
    })
    .await
    .map_err(|e| anyhow::anyhow!(e))?
    .map_err(|e| err(StatusCode::NOT_FOUND, format!("{e:#}")))?;
    Ok(([(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "no-store")], bytes).into_response())
}

/// The raw (left) and a view (right) of the same box (raw px), side by side, as one JPEG: how an agent judges.
async fn compare(State(app): S, Agent(t): Agent, Query(q): Query<Q>) -> Result<Response, ApiError> {
    let page = page_of(&app, &q)?;
    app.queue.flush_page(&page).await;
    let layer = if q.view.is_empty() { "clean".to_string() } else { q.view.clone() };
    let side = if q.w == 0 { 1500 } else { q.w.clamp(200, 4000) };
    let bx = view_box(&q.bx);
    if bx.len() == 4 {
        seen_crop(&page, &format!("agente:{}", t.name), &bx);
    }
    let dim = !q.dim.is_empty() && q.dim != "0";
    let bytes = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<u8>> {
        let raw = crate::images::open(&page.layer("raw").ok_or_else(|| anyhow::anyhow!("no raw"))?)?;
        let other = crate::images::open(&page.layer(&layer).ok_or_else(|| anyhow::anyhow!("no {layer} view of this page yet"))?)?;
        let other = if dim { dimmed(&page, &layer).unwrap_or(other) } else { other };
        let (rw, rh) = (raw.width() as f64, raw.height() as f64);
        let other = if lang_view(&layer) {
            let k = other.width() as f64 / rw;
            image::DynamicImage::ImageRgb8(mark_waiting(other.to_rgb8(), &waiting_spots(&page), k, &text_rects(&page, &layer, k)))
        } else {
            other
        };
        let (x0, y0, x1, y1) = if bx.len() == 4 { (bx[0].max(0.0), bx[1].max(0.0), bx[2].min(rw), bx[3].min(rh)) } else { (0.0, 0.0, rw, rh) };
        anyhow::ensure!(x1 > x0 + 4.0 && y1 > y0 + 4.0, "the box is empty or outside the page");
        let crop = |im: &image::DynamicImage| {
            let k = im.width() as f64 / rw;
            let (a, b) = ((x0 * k) as u32, (y0 * k) as u32);
            let (c, d) = (((x1 * k) as u32).min(im.width()), ((y1 * k) as u32).min(im.height()));
            im.crop_imm(a, b, c - a, d - b).resize_exact((x1 - x0) as u32, (y1 - y0) as u32, image::imageops::FilterType::Triangle)
        };
        let (a, b) = (crop(&raw).to_rgb8(), crop(&other).to_rgb8());
        let gap = 10;
        let mut out = image::RgbImage::from_pixel(a.width() * 2 + gap, a.height(), image::Rgb([255, 255, 255]));
        image::imageops::overlay(&mut out, &a, 0, 0);
        image::imageops::overlay(&mut out, &b, (a.width() + gap) as i64, 0);
        let out = image::DynamicImage::ImageRgb8(out);
        let out = if out.width().max(out.height()) != side { out.resize(side, side, image::imageops::FilterType::CatmullRom) } else { out };
        let mut buf = std::io::Cursor::new(vec![]);
        out.to_rgb8().write_to(&mut buf, image::ImageFormat::Jpeg)?;
        Ok(buf.into_inner())
    })
    .await
    .map_err(|e| anyhow::anyhow!(e))?
    .map_err(|e| err(StatusCode::NOT_FOUND, format!("{e:#}")))?;
    Ok(([(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "no-store")], bytes).into_response())
}

/// Whether a view is a language's (its texts over the clean), not the raw's or the clean's.
fn lang_view(view: &str) -> bool {
    !matches!(view, "raw" | "clean" | "up" | "live") && library::safe_lang(view).is_ok()
}

/// The «Esperando limpieza» label the app draws over a spot whose clean waits for Manga LaMa (ui::flow::waiting_mark).
const WAITING_LABEL: &[u8] = include_bytes!("waiting-label.png");

/// Each item's spot waiting for Manga LaMa (raw px x0, y0, x1, y1): the waiting list's boxes joined per item, as the app
/// marks them (editor::waiting_spots).
fn waiting_spots(page: &Page) -> Vec<[f64; 4]> {
    let mut out: Vec<(Option<u64>, [f64; 4])> = vec![];
    for w in waiting_lama(page, page_scale(page)) {
        let b: Vec<f64> = w["box_raw"].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
        if b.len() != 4 || b[2] <= b[0] || b[3] <= b[1] {
            continue;
        }
        let n = w["name"].as_str().and_then(crate::script::fragment_n);
        match out.iter_mut().find(|(m, _)| n.is_some() && *m == n) {
            Some((_, a)) => *a = [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])],
            None => out.push((n, [b[0], b[1], b[2], b[3]])),
        }
    }
    out.into_iter().map(|(_, b)| b).collect()
}

/// The boxes of a language's texts on a view `k` image px per raw px (x0, y0, x1, y1), from the page's layer cache.
fn text_rects(page: &Page, lang: &str, k: f64) -> Vec<[f64; 4]> {
    let cached = std::fs::read(page.layers_cache()).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok());
    let s = k / page_scale(page);
    cached.as_ref().and_then(|c| c["groups"][format!("lang_{lang}")]["children"].as_array().cloned()).unwrap_or_default().iter()
        .filter_map(|c| c["bounds"].as_array().filter(|b| b.len() == 4).map(|b| b.iter().map(|v| v.as_f64().unwrap_or(0.0) * s).collect::<Vec<_>>()))
        .map(|b| [b[0], b[1], b[0] + b[2], b[1] + b[3]])
        .collect()
}

/// A language's view with each spot waiting for Manga LaMa (`spots`, raw px; `k` the image's px per raw px) marked as the
/// app marks it: a quiet dashed box, «Esperando limpieza» beside it where it covers the least of the texts (`texts`, image
/// px; above it first, as the app). Its text shows over the raw's letters until the clean lands: the agent sees that it
/// waits, not a text to redo.
fn mark_waiting(mut img: image::RgbImage, spots: &[[f64; 4]], k: f64, texts: &[[f64; 4]]) -> image::RgbImage {
    if spots.is_empty() {
        return img;
    }
    let (w, h) = (img.width() as i64, img.height() as i64);
    // (sizes for the page: a line 2 px on a 1500 px page, the label about 1.6% of its height)
    let u = ((w.max(h) as f64) / 1500.0).max(1.0);
    let edge = image::Rgb([112u8, 114, 122]);
    let label = image::load_from_memory(WAITING_LABEL).map(|l| l.to_rgba8()).ok();
    let lh = (0.016 * h as f64).max(14.0);
    let label = label.map(|l| image::imageops::resize(&l, ((l.width() as f64 * lh / l.height() as f64).round() as u32).max(1), lh.round() as u32, image::imageops::FilterType::CatmullRom));
    let t = (2.0 * u).round().max(1.0) as i64;
    let (dash, gap) = ((8.0 * u) as i64, (6.0 * u) as i64);
    let put = |img: &mut image::RgbImage, x: i64, y: i64| {
        if (0..w).contains(&x) && (0..h).contains(&y) {
            img.put_pixel(x as u32, y as u32, edge);
        }
    };
    for b in spots {
        let (x0, y0, x1, y1) = ((b[0] * k) as i64, (b[1] * k) as i64, (b[2] * k) as i64, (b[3] * k) as i64);
        for i in 0..t {
            let mut x = x0;
            while x <= x1 {
                for xx in x..(x + dash).min(x1 + 1) {
                    put(&mut img, xx, y0 + i);
                    put(&mut img, xx, y1 - i);
                }
                x += dash + gap;
            }
            let mut y = y0;
            while y <= y1 {
                for yy in y..(y + dash).min(y1 + 1) {
                    put(&mut img, x0 + i, yy);
                    put(&mut img, x1 - i, yy);
                }
                y += dash + gap;
            }
        }
        if let Some(l) = &label {
            let (lw, lh) = (l.width() as i64, l.height() as i64);
            // (above it, at its left then its right; under it; inside its top: the first that covers no text, else the least)
            let tries = [(x0, y0 - lh - 2 * t), (x1 - lw, y0 - lh - 2 * t), (x0, y1 + 2 * t), (x1 - lw, y1 + 2 * t), (x0 + 2 * t, y0 + 2 * t)];
            let covers = |(x, y): (i64, i64)| -> f64 {
                if y < 0 || y + lh > h {
                    return f64::MAX;
                }
                let (a0, b0, a1, b1) = (x as f64, y as f64, (x + lw) as f64, (y + lh) as f64);
                texts.iter().map(|r| (a1.min(r[2]) - a0.max(r[0])).max(0.0) * (b1.min(r[3]) - b0.max(r[1])).max(0.0)).sum()
            };
            let (lx, ly) = tries.iter().copied().min_by(|a, b| covers(*a).total_cmp(&covers(*b))).unwrap_or((x0, y0));
            let ly = ly.clamp(0, (h - lh).max(0));
            let lx = lx.min(w - lw).max(0);
            for (px, py, c) in l.enumerate_pixels() {
                let (x, y) = (lx + px as i64, ly + py as i64);
                if !(0..w).contains(&x) || !(0..h).contains(&y) || c[3] == 0 {
                    continue;
                }
                let a = f32::from(c[3]) / 255.0;
                let o = img.get_pixel_mut(x as u32, y as u32);
                for ch in 0..3 {
                    o[ch] = (f32::from(c[ch]) * a + f32::from(o[ch]) * (1.0 - a)) as u8;
                }
            }
        }
    }
    img
}

/// How much of the page shows behind the text in `compare`'s `&dim=1`.
const DIM_BASE: f32 = 0.3;

/// A language's view with the page dimmed behind its texts, to judge a text over the raw's letters (the pipeline's
/// `ink_<lang>` view, there while a text has no clean under it; never on the page). None without that view.
fn dimmed(page: &Page, lang: &str) -> Option<image::DynamicImage> {
    let ink = crate::images::open(&page.dir.join(".capikoma").join("render").join(format!("ink_{lang}")).join(&page.chapter).join(format!("{}.png", page.page))).ok()?.to_rgba8();
    let mut out = crate::images::open(&page.layer("clean")?).ok()?.to_rgb8();
    if out.dimensions() != ink.dimensions() {
        return None;
    }
    for (o, i) in out.pixels_mut().zip(ink.pixels()) {
        let a = f32::from(i[3]) / 255.0;
        for c in 0..3 {
            let under = 255.0 - (255.0 - f32::from(o[c])) * DIM_BASE;
            o[c] = (f32::from(i[c]) * a + under * (1.0 - a)) as u8;
        }
    }
    Some(image::DynamicImage::ImageRgb8(out))
}

/// A compare crop an agent looked at, kept by the page's review memory (`.capikoma/review/<ch>/<pg>.seen.jsonl`):
/// review's dismiss takes `anyway` on an item whose crop its agent fetched this round (QP4's facil p001 looked, and
/// the gate cost a call).
fn seen_crop(page: &Page, by: &str, bx: &[f64]) {
    use std::io::Write;
    let p = page.dir.join(".capikoma").join("review").join(&page.chapter).join(format!("{}.seen.jsonl", page.page));
    let line = json!({"by": by, "box": bx, "at": now_ms()});
    let _ = std::fs::create_dir_all(p.parent().unwrap_or(&page.dir))
        .and_then(|_| std::fs::OpenOptions::new().create(true).append(true).open(&p))
        .and_then(|mut f| writeln!(f, "{line}"));
}

/// page.py's agent tools (name, what it does, its input), the ones an outside agent runs through POST tools.
async fn tools_catalog(State(app): S) -> R {
    static CAT: OnceLock<Value> = OnceLock::new();
    if CAT.get().is_none() {
        let out = python(&app, &["agent-catalog", "x", "x", "x"], None).await?;
        let all: Value = serde_json::from_slice(&out).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e}")))?;
        // the ones that answer with pictures (the view endpoint does that) or keep state inside one agent's run
        let skip = ["look", "compare", "resolve", "list_cleans", "erase_preview", "find_balloon", "match_font", "find_fonts", "ai_mask", "text_pieces"];
        let list: Vec<Value> = all.as_array().into_iter().flatten().filter(|t| !skip.contains(&t["name"].as_str().unwrap_or(""))).cloned().collect();
        let _ = CAT.set(Value::Array(list));
    }
    Ok(Json(json!({"tools": CAT.get().cloned().unwrap_or_default(), "measure": MEASURE})))
}

pub const MEASURE: [&str; 12] = ["detect", "find_balloon", "find_panel", "match_font", "find_fonts", "erase_preview", "line_angle", "font_samples", "ai_mask", "text_pieces", "masks", "review"];

/// Capishot's own commands (id, label, parameters), `filter` by id.
async fn commands(State(app): S, Query(q): Query<Q>) -> R {
    static CMDS: OnceLock<Vec<Value>> = OnceLock::new();
    if CMDS.get().is_none() {
        let cli = std::env::var("CAPISHOT_CLI").map(std::path::PathBuf::from).unwrap_or_else(|_| app.cfg.root.join("tools").join("capishot-cli"));
        let out = tokio::process::Command::new(&cli).args(["commands", "--json"]).output().await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("capishot: {e}")))?;
        let v: Vec<Value> = serde_json::from_slice(&out.stdout).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("capishot: {e}")))?;
        let _ = CMDS.set(v.into_iter().filter(|c| !blocked(c["id"].as_str().unwrap_or(""))).map(|c| json!({"id": c["id"], "label": c["label"], "params": c["params"]})).collect());
    }
    let f = q.filter.to_lowercase();
    let list: Vec<&Value> = CMDS.get().into_iter().flatten().filter(|c| c["id"].as_str().unwrap_or("").to_lowercase().contains(&f)).collect();
    let n = list.len();
    Ok(Json(json!({"count": n, "commands": list.into_iter().take(80).collect::<Vec<_>>(), "more": n.saturating_sub(80)})))
}

/// Commands an outside agent may not run: they close, open or save documents, or touch the app (agent.py BLOCKED).
fn blocked(id: &str) -> bool {
    ["doc.", "file.", "session.", "app.", "prefs.", "window.", "document.close", "document.open", "document.new"].iter().any(|p| id.starts_with(p)) || image_ai(id)
}

/// Capishot commands that run an image model (Manga LaMa, upscalers, generative fill, subject/sky selection): never on
/// the server (they run in the person's browser or on their PC). An agent that needs one makes an AI mask (`ai_mask`)
/// and queues it (`ai_remove`), which leaves the work waiting for them.
fn image_ai(id: &str) -> bool {
    id.starts_with("ai.") || ["edit.inpaintAi", "edit.removeAi", "edit.generativeFill", "edit.generativeFillVariant", "image.upscaleAi", "select.subject", "select.sky", "select.object", "select.detectText"].contains(&id)
}

/// A command whose params turn an image model on (the Remove tool with `ai`: Manga LaMa), refused like image_ai's.
fn runs_ai(c: &Value) -> bool {
    c["command"] == "paint.remove" && c["params"]["ai"].as_bool().unwrap_or(false)
}

// ---- acting: jobs of the page's queue

/// A job of the page waited for: ended, or still running after the wait (its id).
enum Ran {
    Done(crate::jobs::Job),
    Running(u64),
}

/// A list of page.py edit ops as a job of the page, waited for (up to `CALL_WAIT`). -> the job, or the job's id when
/// it still runs.
async fn run_job(app: &App, page: &Page, t: &Token, ops: Value) -> Result<crate::jobs::Job, ApiError> {
    match start_job(app, page, t, ops).await? {
        Ran::Done(j) => Ok(j),
        Ran::Running(id) => Err(err(StatusCode::ACCEPTED, format!("still running: GET jobs/{id}?wait=60 for its state"))),
    }
}

async fn start_job(app: &App, page: &Page, t: &Token, ops: Value) -> Result<Ran, ApiError> {
    if !page.psd().exists() {
        // (free, at the raw's size: a token that may type or clean makes it on the way; a first call on a page in any state)
        if !t.may(Perm::Clean) && !t.may(Perm::Texts) {
            return Err(err(StatusCode::CONFLICT, "the page has no PSD yet: GET the page link with &do=init first (free, at the raw's size)"));
        }
        let job = app.queue.push_for(page, vec![Step::Init], &format!("agente:{}", t.name), None);
        match tokio::time::timeout(std::time::Duration::from_secs(CALL_WAIT), app.queue.wait(job.id)).await {
            Ok(Some(j)) if j.state == crate::jobs::State::Done => {}
            Ok(Some(j)) => return Err(err(StatusCode::CONFLICT, format!("making the page's PSD failed: {}", j.error.unwrap_or_default()))),
            _ => return Err(err(StatusCode::ACCEPTED, format!("still making the page's PSD: call again in a few seconds (job {})", job.id))),
        }
    }
    // (the tools cost nothing: only the AI ops, checked where they are asked for, need credits)
    // (a payer only for paid ops: the job runner refuses a paid job when its scan's balance is spent)
    let step = Step::Edit(ops);
    let pay = if step.paid() { Some(payer(app, t, &page.project)?) } else { None };
    let job = app.queue.push_for(page, vec![step], &format!("agente:{}", t.name), pay);
    waits_on(job.id);
    match tokio::time::timeout(job_wait(), app.queue.wait(job.id)).await {
        Ok(Some(j)) => Ok(Ran::Done(j)),
        Ok(None) => Err(err(StatusCode::INTERNAL_SERVER_ERROR, "the job went missing")),
        Err(_) => Ok(Ran::Running(job.id)),
    }
}

/// Where a job's results go (inside the work's folder, where page.py may write them).
fn results_path(page: &Page) -> std::path::PathBuf {
    let mut b = [0u8; 6];
    let _ = getrandom::getrandom(&mut b);
    page.dir.join(".capikoma").join("work").join("agent").join(format!("{}-{}.json", now_ms(), b.iter().map(|x| format!("{x:02x}")).collect::<String>()))
}

/// A job as a change answers it: its log only when asked (`GET jobs/{id}?log=1`): agents cut answers with `head -c`, and its lines came before the verdict.
fn job_json(j: &crate::jobs::Job) -> Value {
    json!({"id": j.id, "state": j.state, "error": j.error, "warnings": j.warnings})
}

fn job_log(j: &crate::jobs::Job) -> String {
    let tail: String = j.log.lines().filter(|l| !l.starts_with("@@capikoma")).collect::<Vec<_>>().join("\n");
    tail.chars().rev().take(1500).collect::<String>().chars().rev().collect::<String>()
}

/// What a change answers once its job is over, for a job that ran past the call's wait: the file page.py writes the
/// tools' results to, or the edit's ops (GET jobs/{id} gives them then).
enum Late {
    File(std::path::PathBuf),
    Ops(Vec<String>),
}

fn late() -> &'static Mutex<HashMap<u64, Late>> {
    static L: OnceLock<Mutex<HashMap<u64, Late>>> = OnceLock::new();
    L.get_or_init(Default::default)
}

/// A tool's answer as the agent reads it: the data it returns as a JSON object (clean_items' items, edit_text's
/// style...) and its words, `said`. page.py's tools answer text: a JSON object, "done: {…}" with more words after it,
/// or words only. -> (said, the object, or null for words only).
fn tool_answer(v: &Value) -> (String, Value) {
    match v {
        Value::String(s) => {
            let t = s.trim();
            if let Some(i) = t.find(['{', '[']) {
                let head = t[..i].trim().trim_end_matches(':').trim();
                // (a JSON answer, or a "done: {…}" one: words that only quote JSON keep it in `said`)
                if head.is_empty() || head == "done" {
                    let mut it = serde_json::Deserializer::from_str(&t[i..]).into_iter::<Value>();
                    if let Some(Ok(obj)) = it.next() {
                        if obj.is_object() || obj.is_array() {
                            let tail = t[i + it.byte_offset()..].trim();
                            let mut said = if head.is_empty() { obj["summary"].as_str().unwrap_or("").to_string() } else { head.to_string() };
                            if !tail.is_empty() {
                                said = if said.is_empty() { tail.to_string() } else { format!("{said}. {tail}") };
                            }
                            return (said, if obj.is_array() { json!({"list": obj}) } else { obj });
                        }
                    }
                }
            }
            (t.to_string(), Value::Null)
        }
        Value::Null => (String::new(), Value::Null),
        Value::Object(_) => (v["summary"].as_str().unwrap_or("").to_string(), v.clone()),
        o => (String::new(), json!({"value": o})),
    }
}

/// page.py's per-call results ({name | command, ok, result}) in the one shape every change answers with:
/// [{name, ok, said, result: an object or null}].
fn shape_results(v: &Value) -> Vec<Value> {
    v.as_array()
        .into_iter()
        .flatten()
        .map(|r| {
            let (said, result) = tool_answer(&r["result"]);
            let mut v = json!({"name": r["name"].as_str().or(r["command"].as_str()).unwrap_or(""), "ok": r["ok"].as_bool().unwrap_or(false), "said": said, "result": result});
            // (nothing changed by a call that went well: no round spent)
            if r["took"] == false {
                v["took"] = json!(false);
            }
            if r["guion_words"].is_object() {
                v["guion_words"] = r["guion_words"].clone();
            }
            // (art its clean took away outside the letters: where and how much, for the agent to take back)
            if r["damage"].as_array().is_some_and(|d| !d.is_empty()) {
                v["damage"] = r["damage"].clone();
            }
            v
        })
        .collect()
}

/// An edit's ops as results: each done when the job ended well, else the job's error.
fn op_results(ops: &[String], j: &crate::jobs::Job) -> Vec<Value> {
    let ok = j.state == crate::jobs::State::Done;
    let said = if ok { "done".to_string() } else { j.error.clone().unwrap_or_else(|| format!("{:?}", j.state).to_lowercase()) };
    ops.iter().map(|o| json!({"name": o, "ok": ok, "said": said, "result": Value::Null})).collect()
}

/// The answer of a change whose job still runs after the call's wait: the same shape, no results yet.
fn still_running(id: u64) -> (StatusCode, Json<Value>) {
    (
        StatusCode::ACCEPTED,
        Json(json!({"job": {"id": id, "state": "running"}, "results": [], "said": format!("still running: GET jobs/{id}?wait=60 answers its results when it ends")})),
    )
}

type Change = Result<(StatusCode, Json<Value>), ApiError>;

async fn with_results(app: &App, page: &Page, t: &Token, mut op: Value) -> Change {
    let out = results_path(page);
    op["out"] = json!(out.to_string_lossy());
    match start_job(app, page, t, json!([op])).await? {
        Ran::Done(j) => {
            let results: Value = std::fs::read(&out).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
            let _ = std::fs::remove_file(&out);
            Ok((StatusCode::OK, Json(json!({"results": shape_results(&results), "job": job_json(&j)}))))
        }
        Ran::Running(id) => {
            late().lock().unwrap().insert(id, Late::File(out));
            Ok(still_running(id))
        }
    }
}

/// The URL of the agent API as the agent reached it (behind the proxy: its host and scheme).
fn base_of(app: &App, h: &HeaderMap) -> String {
    let host = h.get("x-forwarded-host").or_else(|| h.get(header::HOST)).and_then(|v| v.to_str().ok()).unwrap_or("localhost");
    let proto = h.get("x-forwarded-proto").and_then(|v| v.to_str().ok()).unwrap_or(if host.starts_with("localhost") || host.starts_with("127.") { "http" } else { "https" });
    format!("{proto}://{host}{}/agent/v1", app.cfg.base_path)
}

/// The page's version for the views' URLs: its PSD's time (ms). A URL with it is new after every change, so an
/// agent's fetch tool that keeps pictures by URL never shows an old one.
fn version(page: &Page) -> u64 {
    std::fs::metadata(page.psd()).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_millis() as u64)
}

/// The pictures to look at after a change, each an address of its own (signed: an agent's fetch tool sends no header),
/// carrying the page's version: the clean and the base language's lettering beside the raw.
fn looks(base: &str, t: &Token, page: &Page, base_lang: &str) -> Value {
    let pq = format!("p={}&ch={}&pg={}&v={}", enc(&page.project), enc(&page.chapter), enc(&page.page), version(page));
    let now = now_ms();
    json!({"clean": signed(base, "/compare", &format!("{pq}&view=clean&w=1500"), t, now), base_lang: signed(base, "/compare", &format!("{pq}&view={}&w=1500", enc(base_lang)), t, now)})
}

/// A change's answer with its `look` addresses.
fn with_looks(app: &App, h: &HeaderMap, t: &Token, page: &Page, (st, Json(mut v)): (StatusCode, Json<Value>)) -> (StatusCode, Json<Value>) {
    if st == StatusCode::OK {
        let base_lang = library::project(&app.cfg, &page.project).map(|p| p.base_lang).unwrap_or_else(|_| "es".into());
        v["look"] = looks(&base_of(app, h), t, page, &base_lang);
        // (page_auto's and review's picture is a mosaic of the items: the whole page beside it, raw | yours; with the raw's
        // letters still under a text, also with the base dimmed behind it)
        let whole = v["look"][base_lang.as_str()].clone();
        for r in v["results"].as_array_mut().into_iter().flatten() {
            if matches!(r["name"].as_str(), Some("page_auto" | "type_auto" | "review")) && r["result"].is_object() && whole.is_string() {
                r["result"]["page_url"] = whole.clone();
                if r["result"]["only_type"] == true || r["result"]["clean"].as_str().is_some_and(|c| c != "hecha") {
                    r["result"]["dim_url"] = json!(format!("{}&dim=1", whole.as_str().unwrap_or_default()));
                }
            }
        }
    }
    (st, Json(v))
}

/// A measure sent to `tools` (alone, `{"name","args"}`, or as one of its calls) -> the answer with the right call
/// (QP4 dn p001's ai_mask in `tools` failed on "missing field `calls`").
fn measure_in_tools(b: &Value) -> Option<String> {
    let said = |c: &Value| {
        let name = c["name"].as_str().filter(|n| *n != "review" && MEASURE.contains(n))?;
        let args = c.get("args").or_else(|| c.get("input")).cloned().unwrap_or(json!({}));
        Some(format!("{name} is a measure, not a tool: `vpost measure` (POST measure) with {}", json!({"name": name, "args": args})))
    };
    match b.get("calls").and_then(Value::as_array) {
        Some(calls) => {
            let got: Vec<String> = calls.iter().filter_map(said).collect();
            (!got.is_empty()).then(|| format!("{}; the other calls were not run: send them again without it", got.join("; ")))
        }
        None => said(b),
    }
}

/// Capikoma's agent tools on the page (raw px), in one job: the PSD is saved once at the end.
/// POST fix_page?p=&ch=&pg= {"calls":[…]}: every fix of the page in one call, one round, its review at the end (added
/// when the calls don't end with one): `tools` under the name agents look for.
async fn fix_page(st: State<Arc<App>>, a: Agent, h: HeaderMap, q: Query<Q>, m: Query<chapter::ModoQ>, x: Query<HashMap<String, String>>, Json(mut b): Json<Value>) -> Change {
    let Some(calls) = b["calls"].as_array_mut().filter(|c| !c.is_empty()) else {
        return Err(err(StatusCode::BAD_REQUEST, r#"fix_page takes {"calls":[{"name":"edit_text","input":{…}},…]}: every fix of the page, up to 60; its review is added at the end"#));
    };
    if calls.last().is_none_or(|c| c["name"] != "review") {
        calls.push(json!({"name": "review", "input": {}}));
    }
    tools_run(st, a, h, q, m, x, Json(b)).await
}

async fn tools_run(State(app): S, Agent(t): Agent, h: HeaderMap, Query(q): Query<Q>, Query(m): Query<chapter::ModoQ>, Query(x): Query<HashMap<String, String>>, Json(b): Json<Value>) -> Change {
    let page = page_of(&app, &q)?;
    if let Some(m) = measure_in_tools(&b) {
        return Err(err(StatusCode::BAD_REQUEST, m));
    }
    let mut calls = b["calls"].as_array().cloned().unwrap_or_default();
    // (`?lang=` on the address: every call that says no language of its own takes it; the Fire Punch letterer's fix for
    // PT, with ?lang=pt and no "lang" inside, went to ES)
    if let Some(lang) = x.get("lang").filter(|l| !l.is_empty()) {
        library::safe_lang(lang)?;
        for c in &mut calls {
            let key = if c.get("input").is_some() || c.get("args").is_none() { "input" } else { "args" };
            if !c[key].is_object() {
                c[key] = json!({});
            }
            if c[key].get("lang").is_none() && c[key].get("langs").is_none() {
                c[key]["lang"] = json!(lang);
            }
        }
    }
    if chapter::is_calidad(&m.modo) {
        held_in_calidad(&mut calls);
    }
    if calls.is_empty() || calls.len() > 60 {
        return Err(err(StatusCode::BAD_REQUEST, r#"1 to 60 calls of {name, input}: {"calls":[{"name":"page_auto","input":{}}]}"#));
    }
    // (`script`: each language's guion written first, as `PUT script?lang=` would, so a page goes in one call: guion,
    // find_text, clean_selection, type_auto, replicate, langs_sheet; the Fire Punch tester's p174 took 5 round trips)
    if let Some(sc) = b.get("script").filter(|v| !v.is_null()) {
        let Some(by_lang) = sc.as_object() else {
            return Err(err(StatusCode::BAD_REQUEST, r#"script: each language's guion, {"es":"1| TEXTO: …","pt":"1| TEXTO: …"}"#));
        };
        for (lang, v) in by_lang {
            library::safe_lang(lang)?;
            // (the agent's whole guion: it replaces the one there, entries pinned to items that no longer are dropped;
            // Fire Punch c007 p180's block 0 was refused for old entries on items 16-20 the dots' merge took away)
            let mut body = if v.is_string() { json!({"text": v}) } else { v.clone() };
            if body.get("replace").is_none() {
                body["replace"] = json!(true);
            }
            let body: crate::projectcfg::ScriptBody = serde_json::from_value(body)
                .map_err(|e| err(StatusCode::BAD_REQUEST, format!("script.{lang}: {e}: {}", crate::projectcfg::SCRIPT_EXAMPLE)))?;
            crate::projectcfg::script_write(&app, &page, lang, body, &format!("agente:{}", t.name))
                .map_err(|e| crate::api::ApiError(e.0, format!("script.{lang}: {}", e.1)))?;
        }
    }
    run_tools(&app, &h, &t, &page, calls).await
}

/// A page's calls in Maximum quality (the link's `modo=calidad`, its helpers carry it): page_auto holds its Manga LaMa masks for a look.
fn held_in_calidad(calls: &mut [Value]) {
    for c in calls.iter_mut().filter(|c| c["name"] == "page_auto") {
        let key = if c.get("input").is_some() || c.get("args").is_none() { "input" } else { "args" };
        if !c[key].is_object() {
            c[key] = json!({});
        }
        if c[key].get("hold").is_none() {
            c[key]["hold"] = json!(true);
        }
    }
}

/// How long `done` waits for Manga LaMa to land on its page before it reviews (under Cloudflare's 100 s: past it the agent gets a 524).
const DONE_LAMA_WAIT_S: u64 = 80;

/// The tool calls that change the page's clean (its reading by the mask model made again after them).
const CLEAN_CALLS: [&str; 7] = ["clean_selection", "clean_items", "page_auto", "bubble_clean", "clean_zone", "erase", "redo_clean"];

async fn run_tools(app: &Arc<App>, h: &HeaderMap, t: &Token, page: &Page, calls: Vec<Value>) -> Change {
    let before = lama_waiting(app, page);
    // (the tools say in their answer when what they leave for Manga LaMa has no worker to do it)
    let (pcs, browsers, _) = app.gpu.connected(Some(&page.project));
    let cleaned = calls.iter().any(|c| CLEAN_CALLS.contains(&c["name"].as_str().unwrap_or("")));
    let (st, Json(mut v)) = with_results(app, page, t, json!({"op": "ai_tools", "calls": calls, "gpu_workers": pcs + browsers, "may_delete": t.may(Perm::Delete)})).await?;
    if cleaned {
        // (the mask model on the new clean, ahead of the review that will ask for it: 43 s of the next type_auto, Fire
        // Punch c007 p187; in the background while the agent writes its guion)
        let (app2, args) = (app.clone(), [page.project.clone(), page.chapter.clone(), page.page.clone()]);
        tokio::spawn(async move {
            let _ = python(&app2, &["clean-pieces", &args[0], &args[1], &args[2]], None).await;
        });
    }
    after_tools(app, h, t, page, &before, &mut v);
    Ok(with_looks(app, h, t, page, (st, Json(v))))
}

/// What a tools job's answer gets once it ended, one page's call or a chapter's.
fn after_tools(app: &Arc<App>, h: &HeaderMap, t: &Token, page: &Page, before: &std::collections::HashSet<String>, v: &mut Value) {
    tell_no_worker(app, page, before, v);
    tags_saved(app, page, t, &mut v["results"]);
    words_saved(app, page, t, &mut v["results"]);
    results_after(app, page, &mut v["results"]);
    results_pictures(app, h, page, t, &mut v["results"]);
}

/// The pictures tools answer (page_auto's review: base64 `image`) as an `image_url` each, like a measure's.
fn results_pictures(app: &App, h: &HeaderMap, page: &Page, t: &Token, results: &mut Value) {
    let base = base_of(app, h);
    for r in results.as_array_mut().into_iter().flatten() {
        picture_url(&mut r["result"], &base, page, t);
    }
}

#[derive(Deserialize)]
struct CapiBody {
    commands: Vec<Value>,
}

/// Capishot's own commands on the page's PSD (document px), in one job.
async fn capishot(State(app): S, Agent(t): Agent, h: HeaderMap, Query(q): Query<Q>, Json(b): Json<CapiBody>) -> Change {
    let page = page_of(&app, &q)?;
    if b.commands.is_empty() || b.commands.len() > 200 {
        return Err(err(StatusCode::BAD_REQUEST, "1 to 200 commands of {command, params}"));
    }
    if let Some(c) = b.commands.iter().find(|c| blocked(c["command"].as_str().unwrap_or("")) || runs_ai(c)) {
        let id = c["command"].as_str().unwrap_or("");
        return Err(err(StatusCode::FORBIDDEN, if image_ai(id) || runs_ai(c) {
            format!("{id} runs an image model, and those never run on the server: make an AI mask (measure ai_mask), check it, and queue it with the ai_remove tool: Manga LaMa runs on it in the person's browser or PC (page: waiting_lama)")
        } else {
            format!("{id} is not allowed through the agent API")
        }));
    }
    let got = with_results(&app, &page, &t, json!({"op": "capishot", "commands": b.commands})).await?;
    Ok(with_looks(&app, &h, &t, &page, got))
}

#[derive(Deserialize)]
struct EditBody {
    ops: Vec<Value>,
}

/// page.py edit ops (raw px), in one job.
async fn edit(State(app): S, Agent(t): Agent, h: HeaderMap, Query(q): Query<Q>, Json(mut b): Json<EditBody>) -> Change {
    let page = page_of(&app, &q)?;
    if let Some(o) = b.ops.iter().find(|o| !perms::EDIT_OPS.iter().any(|(n, _)| *n == o["op"].as_str().unwrap_or(""))) {
        return Err(err(StatusCode::FORBIDDEN, format!("op {} is not allowed here (allowed: {})", o["op"], perms::EDIT_OPS.map(|(n, _)| n).join(", "))));
    }
    // the AI calls among them, refused in a work with its paid AI turned off
    if b.ops.iter().any(|o| ["check", "ai_review", "highlights"].contains(&o["op"].as_str().unwrap_or(""))) {
        paid_ai_ok(&app)?;
        crate::projectcfg::paid_ok(&app, &page.project)?;
        payer(&app, &t, &page.project)?;
    }
    // (Manga LaMa never on the server, and only on a mask the agent checked: what is on the drawing comes back as a
    // proposed AI mask, queued by ai_remove for the person's browser or PC)
    for o in b.ops.iter_mut() {
        if o["op"] == "clean" || o["op"] == "reclean" {
            o["local"] = json!(true);
        }
        if ["clean", "reclean", "erase", "clean_fragment"].contains(&o["op"].as_str().unwrap_or("")) {
            o["propose"] = json!(true);
            if let Some(m) = o.as_object_mut() {
                m.remove("approve");
            }
        }
    }
    let before = lama_waiting(&app, &page);
    let names: Vec<String> = b.ops.iter().map(|o| o["op"].as_str().unwrap_or("").to_string()).collect();
    let j = match start_job(&app, &page, &t, Value::Array(b.ops)).await? {
        Ran::Done(j) => j,
        Ran::Running(id) => {
            late().lock().unwrap().insert(id, Late::Ops(names));
            return Ok(still_running(id));
        }
    };
    let mut v = json!({"job": job_json(&j), "results": op_results(&names, &j)});
    tell_no_worker(&app, &page, &before, &mut v);
    Ok(with_looks(&app, &h, &t, &page, (StatusCode::OK, Json(v))))
}

/// Live ops (PSD px, layers as group/name: docs/realtime.md §1): the tabs on the page see them at once; no job
/// (ops on other layers merge; the later op on a layer wins and the one it overwrote is told).
async fn ops_post(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(b): Json<crate::api::OpsBody>) -> R {
    let page = page_of(&app, &q)?;
    crate::api::take_ops(&app, &page, b, &format!("agente:{}", t.name))
}

// ---- the page's text masks (textmasks.rs): polygons in the page's px its texts show through

/// What a mask call says of one: any of these (a new one needs `points`).
#[derive(Deserialize, Default)]
struct MaskAsk {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    points: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    texts: Option<Vec<String>>,
    #[serde(default)]
    shown: Option<bool>,
}

/// The page's masks, with its size (their px are the page's) and its texts (what `texts` names).
fn masks_answer(app: &App, page: &Page, list: &[crate::textmasks::Mask]) -> Value {
    let size = page.psd_size();
    let _ = app;
    // (the texts it can name: each text layer of a language, with its words)
    let cache: Value = std::fs::read(page.layers_cache()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    let texts: Vec<Value> = cache["groups"]
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(g, _)| g.starts_with("lang_"))
        .flat_map(|(g, v)| {
            v["children"].as_array().cloned().unwrap_or_default().into_iter().filter(|c| c["kind"] == "Type").map(move |c| json!({"layer": format!("{g}/{}", c["name"].as_str().unwrap_or("")), "text": c["text"]}))
        })
        .collect();
    json!({"masks": list, "page_size": size, "texts": texts,
        "note": "points are the page's px (page_size: the PSD as it is now). positive: its texts show only inside; negative: hidden inside. texts empty: every text of the page, also those placed later. Several on a text combine: inside some positive (if any) and outside every negative."})
}

async fn text_masks_get(State(app): S, Query(q): Query<Q>) -> R {
    let page = page_of(&app, &q)?;
    Ok(Json(masks_answer(&app, &page, &crate::textmasks::load(&page))))
}

/// The list as it goes: through the page's live ops, as a person's change (the tabs on the page see it, the PSD takes it).
fn masks_set(app: &App, page: &Page, t: &Token, list: Vec<crate::textmasks::Mask>) -> Result<Value, ApiError> {
    let op = crate::textmasks::op(&list);
    crate::textmasks::check(&op["data"]["list"]).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    let _ = crate::api::take_ops(app, page, crate::api::OpsBody::of(vec![op]), &format!("agente:{}", t.name))?;
    Ok(masks_answer(app, page, &list))
}

fn mask_with(m: &mut crate::textmasks::Mask, a: MaskAsk) {
    if let Some(n) = a.name {
        m.name = n.trim().to_string();
    }
    if let Some(k) = a.kind {
        m.kind = k;
    }
    if let Some(p) = a.points {
        m.points = p;
    }
    if let Some(t) = a.texts {
        m.texts = t;
    }
    if let Some(s) = a.shown {
        m.shown = s;
    }
}

async fn text_mask_new(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(a): Json<MaskAsk>) -> R {
    let page = page_of(&app, &q)?;
    let mut list = crate::textmasks::load(&page);
    if a.points.is_none() {
        return Err(err(StatusCode::BAD_REQUEST, "a new mask needs its points: [[x, y], ...] in the page's px, 3 at least"));
    }
    let mut m = crate::textmasks::Mask {
        id: crate::textmasks::free_id(&list),
        name: crate::textmasks::free_name(&list),
        kind: "positive".into(),
        shown: true,
        points: vec![],
        texts: vec![],
    };
    mask_with(&mut m, a);
    let id = m.id.clone();
    list.push(m);
    let mut v = masks_set(&app, &page, &t, list)?;
    v["id"] = json!(id);
    Ok(Json(v))
}

async fn text_mask_edit(State(app): S, Agent(t): Agent, Path(id): Path<String>, Query(q): Query<Q>, Json(a): Json<MaskAsk>) -> R {
    let page = page_of(&app, &q)?;
    let mut list = crate::textmasks::load(&page);
    let m = list.iter_mut().find(|m| m.id == id).ok_or_else(|| err(StatusCode::NOT_FOUND, format!("no mask {id} on this page (GET text-masks lists them)")))?;
    mask_with(m, a);
    Ok(Json(masks_set(&app, &page, &t, list)?))
}

async fn text_mask_delete(State(app): S, Agent(t): Agent, Path(id): Path<String>, Query(q): Query<Q>) -> R {
    let page = page_of(&app, &q)?;
    let mut list = crate::textmasks::load(&page);
    let n = list.len();
    list.retain(|m| m.id != id);
    if list.len() == n {
        return Err(err(StatusCode::NOT_FOUND, format!("no mask {id} on this page (GET text-masks lists them)")));
    }
    Ok(Json(masks_set(&app, &page, &t, list)?))
}

/// The work's tags (projectcfg.rs): the style each guion entry takes by its `TAG:`.
async fn tags_get(State(app): S, Query(q): Query<Q>) -> R {
    crate::projectcfg::tags_answer(&app, &q.p)
}

async fn tags_put(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(b): Json<crate::projectcfg::TagsBody>) -> R {
    crate::projectcfg::tags_write_followed(app.clone(), &q.p, b, format!("agente:{}", t.name))
}

/// `tag_from_text` read its text's look in the job: here it's saved, and its answer says who followed.
fn tags_saved(app: &Arc<App>, page: &Page, t: &Token, results: &mut Value) {
    for r in results.as_array_mut().into_iter().flatten().filter(|r| r["name"] == "tag_from_text" && r["ok"] == true) {
        let Some(save) = r["result"].as_object_mut().and_then(|o| o.remove("tag_save")) else { continue };
        let got = serde_json::from_value::<crate::script::Tag>(save["tag"].clone()).map_err(|e| e.to_string()).and_then(|tag| {
            crate::projectcfg::tag_saved(app, page, tag, save["change"].clone(), save["lang"].as_str().unwrap_or(""), save["layer"].as_str().unwrap_or(""), &format!("agente:{}", t.name)).map_err(|e| e.1)
        });
        match got {
            Ok(n) => {
                let here = r["result"]["followed_here"].as_array().map_or(0, Vec::len);
                let (texts, pages) = (n["other_texts"].as_u64().unwrap_or(0), n["other_pages"].as_u64().unwrap_or(0));
                let name = r["result"]["tag"].as_str().unwrap_or("").to_string();
                r["said"] = json!(format!("{name} saved. {here} other text(s) of this page take it. {texts} text(s) on {pages} other page(s) say that tag: they take what they don't have of their own, in the background. Later pages are lettered in it with no call."));
                r["result"]["followed"] = json!({"this_page": here, "other_pages_texts": texts, "other_pages": pages});
            }
            Err(why) => {
                r["ok"] = json!(false);
                r["said"] = json!(format!("tag_from_text: {why}"));
            }
        }
    }
}

/// edit_text said its new words: here they go in the item's guion entry, the tag kept, and the app's guion hears of it. In the order of the calls: the last one's stay.
fn words_saved(app: &App, page: &Page, t: &Token, results: &mut Value) {
    for r in results.as_array_mut().into_iter().flatten() {
        let Some(w) = r.as_object_mut().and_then(|o| o.remove("guion_words")) else { continue };
        let (Some(n), Some(text)) = (w["n"].as_u64(), w["text"].as_str()) else { continue };
        match crate::projectcfg::words_from_text(app, page, w["lang"].as_str().unwrap_or(""), n, text, &format!("agente:{}", t.name)) {
            Ok(Some(said)) => r["said"] = json!(format!("{} {said}", r["said"].as_str().unwrap_or("")).trim()),
            Ok(None) => {}
            Err(e) => tracing::warn!("guion {}: edit_text's words: {}", page.key(), e.1),
        }
    }
}

/// The page's guion in a language (`lang`, the base one when not said): the translation in reading order, an
/// entry per item, each with its tag.
/// A guion's answer as an agent reads it: `items`' box as everywhere in this API (x0,y0,x1,y1, raw px; the app's is PSD px, x,y,w,h), their room in words.
fn script_for_agent(page: &Page, Json(mut v): Json<Value>) -> Json<Value> {
    let scale = page_scale(page);
    let all = crate::script::items(page);
    for it in v["items"].as_array_mut().into_iter().flatten() {
        let k = all.iter().find(|x| json!(x.n) == it["n"]);
        if let Some(x) = k {
            it["box"] = json!(x.bx.map(f64::round));
            match x.room {
                Some(r) => it["room"] = json!(r.said_for(x.text.as_deref())),
                None => {
                    if let Some(o) = it.as_object_mut() {
                        o.remove("room");
                    }
                }
            }
        } else if let Some(b) = it["box"].as_array().filter(|b| b.len() == 4).map(|b| b.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect::<Vec<_>>()) {
            it["box"] = json!([(b[0] / scale).round(), (b[1] / scale).round(), ((b[0] + b[2]) / scale).round(), ((b[1] + b[3]) / scale).round()]);
        }
    }
    Json(v)
}

async fn script_get(State(app): S, Query(q): Query<Q>, Query(l): Query<crate::projectcfg::ScriptQ>) -> R {
    let page = page_of(&app, &q)?;
    Ok(script_for_agent(&page, crate::projectcfg::script_answer(&app, &page, &l.lang)?))
}

async fn script_put(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Query(l): Query<crate::projectcfg::ScriptQ>, Json(raw): Json<Value>) -> R {
    // (a body of another shape said with the shape it takes, not serde's words alone)
    let b: crate::projectcfg::ScriptBody = serde_json::from_value(raw).map_err(|e| err(StatusCode::BAD_REQUEST, format!("{e}: {}", crate::projectcfg::SCRIPT_EXAMPLE)))?;
    let page = page_of(&app, &q)?;
    let Json(v) = script_for_agent(&page, crate::projectcfg::script_write(&app, &page, &l.lang, b, &format!("agente:{}", t.name))?);
    let mut views = vec![(page.page.clone(), v)];
    let fits = chapter::fits_of(&app, &page.project, &page.chapter, &views).await;
    let (pg, mut v) = views.remove(0);
    chapter::say_fit(&mut v, &pg, fits.get(&pg).map_or(&[], Vec::as_slice));
    Ok(Json(v))
}

#[derive(Deserialize)]
struct EntriesBody {
    #[serde(default)]
    ops: Vec<crate::script::EntryOp>,
    #[serde(default)]
    dry: bool,
}

/// `POST script/entries` `{"ops":[{"op":"set","entry":3,"text":"…"},…],"dry"?}`: the page's guion changed entry by entry, nothing else moving.
async fn script_entries(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Query(l): Query<crate::projectcfg::ScriptQ>, Json(b): Json<EntriesBody>) -> R {
    let page = page_of(&app, &q)?;
    let Json(v) = script_for_agent(&page, crate::projectcfg::script_entries(&app, &page, &l.lang, &b.ops, b.dry, &format!("agente:{}", t.name))?);
    let mut views = vec![(page.page.clone(), v)];
    let fits = chapter::fits_of(&app, &page.project, &page.chapter, &views).await;
    let (pg, mut v) = views.remove(0);
    chapter::say_fit(&mut v, &pg, fits.get(&pg).map_or(&[], Vec::as_slice));
    Ok(Json(v))
}

async fn script_place(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(b): Json<crate::projectcfg::PlaceBody>) -> R {
    crate::projectcfg::script_place(&app, &page_of(&app, &q)?, b, &format!("agente:{}", t.name))
}

async fn ops_get(State(app): S, Query(q): Query<Q>, Query(s): Query<crate::api::Since>) -> R {
    let page = page_of(&app, &q)?;
    crate::api::ops_after(&app, &page, s.since)
}

#[derive(Deserialize)]
struct MeasureBody {
    name: String,
    #[serde(default)]
    args: Value,
}

/// A measuring tool (raw px), no job: detect, find_balloon, find_panel, match_font, find_fonts, erase_preview, ai_mask
/// (an AI mask of the page made, changed or shown). detect
/// with `reject` / `unreject` changes the page's list of items that are not lettering (kept beside detect's cache,
/// with the agent's name): the page's event tells everyone on it.
async fn measure(State(app): S, Agent(t): Agent, h: HeaderMap, Query(q): Query<Q>, Json(b): Json<MeasureBody>) -> R {
    let page = page_of(&app, &q)?;
    if !MEASURE.contains(&b.name.as_str()) {
        return Err(err(StatusCode::BAD_REQUEST, format!("measure is one of {}", MEASURE.join(", "))));
    }
    let mut args = if b.args.is_object() { b.args } else { json!({}) };
    args["scale"] = json!(1);
    args["raw"] = json!(true);
    let marks = b.name == "detect" && (rejects(&args["reject"]) || rejects(&args["unreject"]));
    // (an AI mask, the page's marks and review's dismissed alarms are kept with their maker's name)
    if b.name == "ai_mask" || marks || (b.name == "review" && args.get("dismiss").is_some()) {
        args["by"] = json!(format!("agente:{}", t.name));
    }
    let out = python(&app, &["agent-tool", &page.project, &page.chapter, &page.page], Some(json!({"name": b.name, "args": args}))).await?;
    let mut v: Value = serde_json::from_slice(&out).map_err(|e| err(StatusCode::BAD_GATEWAY, format!("{e}")))?;
    if marks {
        let _ = app.events.send(Event::Page { key: page.key() });
    }
    if b.name == "review" {
        fragments_in(&app, &page, &mut v);
        remember_review(&page, &v);
    }
    // (a picture is a URL the agent fetches: base64 in the JSON filled its context)
    picture_url(&mut v, &base_of(&app, &h), &page, &t);
    Ok(Json(json!({"result": v})))
}

/// The pictures measures answered, kept a while for their agent to fetch (GET picture): (id, token id, at, JPEG).
fn pictures() -> &'static Mutex<std::collections::VecDeque<(String, String, u64, Arc<Vec<u8>>)>> {
    static P: OnceLock<Mutex<std::collections::VecDeque<(String, String, u64, Arc<Vec<u8>>)>>> = OnceLock::new();
    P.get_or_init(Default::default)
}

const PICTURE_TTL_MS: u64 = 6 * 3_600_000;
const PICTURES_MAX_BYTES: usize = 64 << 20;

/// A measure's answer with its base64 `image` kept as a picture and given as `image_url`: an address of its own, signed
/// for that one picture and PICTURE_TTL_MS, no token in it (`Cache-Control: no-store`).
fn picture_url(v: &mut Value, base: &str, page: &Page, t: &Token) {
    use base64::Engine;
    let Some(b64) = v.get("image").and_then(Value::as_str) else { return };
    let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(b64) else { return };
    let mut b = [0u8; 9];
    let _ = getrandom::getrandom(&mut b);
    let id: String = b.iter().map(|x| format!("{x:02x}")).collect();
    let now = now_ms();
    {
        let mut l = pictures().lock().unwrap();
        l.push_back((id.clone(), t.id.clone(), now, Arc::new(bytes)));
        let mut total: usize = l.iter().map(|x| x.3.len()).sum();
        while l.front().is_some_and(|x| now.saturating_sub(x.2) > PICTURE_TTL_MS || total > PICTURES_MAX_BYTES) {
            total -= l.pop_front().map_or(0, |x| x.3.len());
        }
    }
    if let Some(o) = v.as_object_mut() {
        o.remove("image");
        let pq = format!("p={}&ch={}&pg={}&id={id}", enc(&page.project), enc(&page.chapter), enc(&page.page));
        o.insert("image_url".into(), json!(signed(base, "/picture", &pq, t, now)));
    }
}

/// A picture a measure answered (its `image_url`), for the token that asked for it, for PICTURE_TTL_MS.
async fn picture(Agent(t): Agent, Query(q): Query<Q>) -> Result<Response, ApiError> {
    let got = pictures().lock().unwrap().iter().find(|x| x.0 == q.id && x.1 == t.id && now_ms().saturating_sub(x.2) <= PICTURE_TTL_MS).map(|x| x.3.clone());
    match got {
        Some(img) => Ok(([(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "no-store")], img.as_ref().clone()).into_response()),
        None => Err(err(StatusCode::NOT_FOUND, "that picture is gone (kept 6 hours, fewer when many are made): ask the measure again")),
    }
}

/// Whether a detect `reject` / `unreject` argument names any item.
fn rejects(v: &Value) -> bool {
    v.as_array().is_some_and(|a| !a.is_empty())
}

async fn python(app: &App, args: &[&str], stdin: Option<Value>) -> Result<Vec<u8>, ApiError> {
    use tokio::io::AsyncWriteExt;
    let t = &app.cfg.tools;
    let mut child = tokio::process::Command::new(&t.python)
        .arg(app.cfg.tool(&t.page))
        .args(args)
        .env("CAPIKOMA_ROOT", &app.cfg.root)
        .current_dir(&t.cwd)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e}")))?;
    {
        let mut si = child.stdin.take().expect("stdin");
        if let Some(v) = stdin {
            si.write_all(v.to_string().as_bytes()).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e}")))?;
        }
    }
    let out = tokio::time::timeout(std::time::Duration::from_secs(180), child.wait_with_output())
        .await
        .map_err(|_| err(StatusCode::GATEWAY_TIMEOUT, "the tool took too long"))?
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e}")))?;
    if !out.status.success() {
        let e = String::from_utf8_lossy(&out.stderr);
        return Err(err(StatusCode::UNPROCESSABLE_ENTITY, e.lines().last().unwrap_or("failed").to_string()));
    }
    Ok(out.stdout)
}

// ---- notes and jobs

async fn notes(State(app): S, Query(q): Query<Q>) -> R {
    library::project(&app.cfg, &q.p)?;
    let list: Vec<Note> = app.store.notes(&q.p, if q.ch.is_empty() { None } else { Some(&q.ch) }).into_iter().filter(|n| q.pg.is_empty() || n.page == q.pg).collect();
    // (`rect` is the page's share [x, y, w, h]; `rect_raw` the raw px [x0, y0, x1, y1] notes are written in)
    let raw = if q.pg.is_empty() { None } else { page_of(&app, &q).ok().and_then(|p| p.raw_size()) };
    let list: Vec<Value> = list
        .into_iter()
        .map(|n| {
            let mut v = serde_json::to_value(&n).unwrap_or(Value::Null);
            if let Some((rw, rh)) = raw {
                let r = n.rect;
                v["rect_raw"] = json!([(r[0] * rw as f64).round(), (r[1] * rh as f64).round(), ((r[0] + r[2]) * rw as f64).round(), ((r[1] + r[3]) * rh as f64).round()]);
            }
            v
        })
        .collect();
    Ok(Json(json!({"notes": list})))
}

#[derive(Deserialize)]
struct NewNote {
    text: String,
    /// x0, y0, x1, y1 in raw px: numbers, numeric strings, or one string "x0,y0,x1,y1" (`box` too). None: the whole page.
    #[serde(default, alias = "box")]
    rect: Option<Value>,
    #[serde(default)]
    step: String,
    #[serde(default)]
    layer: String,
}

async fn note_add(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(n): Json<NewNote>) -> R {
    let page = page_of(&app, &q)?;
    if n.text.trim().is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "empty note"));
    }
    // (a rect it could not read, or a page whose raw size is unknown, was silently the whole page [0, 0, 1, 1])
    let given = n.rect.as_ref().filter(|v| !v.is_null());
    let (rw, rh) = match (page.raw_size(), given) {
        (Some(s), _) => s,
        (None, Some(_)) => return Err(err(StatusCode::CONFLICT, "the page has no raw to place a rect on: send the note without rect (the whole page)")),
        (None, None) => (1, 1),
    };
    let raw_rect = match given {
        Some(v) => note_rect(v, rw, rh).map_err(|e| err(StatusCode::BAD_REQUEST, e))?,
        None => [0.0, 0.0, rw as f64, rh as f64],
    };
    let r = raw_rect;
    let rect = [r[0] / rw as f64, r[1] / rh as f64, (r[2] - r[0]) / rw as f64, (r[3] - r[1]) / rh as f64];
    let note = app.store.add_note(
        &q.p,
        Note {
            id: String::new(),
            chapter: q.ch.clone(),
            page: q.pg.clone(),
            layer: if n.layer.is_empty() { "raw".into() } else { n.layer },
            step: if n.step.is_empty() { "review".into() } else { n.step },
            rect,
            text: n.text.trim().to_string(),
            status: NoteStatus::Open,
            reply: String::new(),
            author: format!("agente:{}", t.name),
            created: 0,
            updated: 0,
        },
    )?;
    let _ = app.events.send(Event::Page { key: page.key() });
    let mut v = json!(note);
    v["rect_raw"] = json!(raw_rect.map(f64::round));
    if given.is_none() {
        v["whole_page"] = json!(true);
    }
    Ok(Json(v))
}

/// A note's rect as an agent sends it, raw px [x0, y0, x1, y1] (numbers, numeric strings, or one string of four
/// numbers), checked on a raw of `rw` x `rh`: a part off the page is cut off; reversed, empty, outside the page or
/// not four numbers is an error saying what was wrong. -> raw px.
fn note_rect(v: &Value, rw: u32, rh: u32) -> Result<[f64; 4], String> {
    let want = format!("rect: raw px [x0, y0, x1, y1] (the raw is {rw}x{rh})");
    let num = |x: &Value| match x {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    };
    let vals: Vec<Option<f64>> = match v {
        Value::Array(a) => a.iter().map(num).collect(),
        Value::String(s) => s.trim().trim_start_matches('[').trim_end_matches(']').split(',').map(|x| x.trim().parse::<f64>().ok()).collect(),
        _ => return Err(format!("{want}, not {v}")),
    };
    if vals.len() != 4 || vals.iter().any(|x| !x.is_some_and(f64::is_finite)) {
        return Err(format!("{want}: four numbers, got {v}"));
    }
    let [x0, y0, x1, y1] = [vals[0].unwrap(), vals[1].unwrap(), vals[2].unwrap(), vals[3].unwrap()];
    if x1 <= x0 || y1 <= y0 {
        return Err(format!("{want}: x1 must be more than x0 and y1 more than y0 (got {v}; not [x, y, w, h] with a zero size)"));
    }
    let (w, h) = (rw as f64, rh as f64);
    let r = [x0.clamp(0.0, w), y0.clamp(0.0, h), x1.clamp(0.0, w), y1.clamp(0.0, h)];
    if r[2] - r[0] < 2.0 || r[3] - r[1] < 2.0 {
        let share = [x0, y0, x1, y1].iter().all(|x| (0.0..=1.0).contains(x));
        return Err(format!("{want}: {v} is {} the page", if share { "a share of the page, not raw px: under 2 px of" } else { "outside or under 2 px of" }));
    }
    Ok(r)
}

/// The page's last Manga LaMa results, newest first: what went into its PSD (page.py's `.capikoma/lama/<ch>/<pg>.json`:
/// done) and what a worker sent that goes into it with the page's last fragment (arrived, not done yet).
fn lama_results(root: &std::path::Path, page: &Page, scale: f64, most: usize) -> Vec<Value> {
    let base = page.dir.join(".capikoma");
    let raw_box = |b: &Value| {
        let b: Vec<f64> = b.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
        if b.len() == 4 { json!([(b[0] / scale).round(), (b[1] / scale).round(), ((b[0] + b[2]) / scale).round(), ((b[1] + b[3]) / scale).round()]) } else { Value::Null }
    };
    let frag = |n: &str| n.strip_prefix("fragment_").and_then(|r| r.split('_').next()).and_then(|x| x.parse::<u32>().ok());
    let log: Vec<Value> = std::fs::read(base.join("lama").join(&page.chapter).join(format!("{}.json", page.page))).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let mut out: Vec<Value> = log
        .iter()
        .map(|x| {
            let state = if x["empty"] == true { "nothing changed" } else { "in the PSD" };
            json!({"name": x["name"], "fragment": x["fragment"], "when": x["at"], "done": true, "state": state, "box_raw": raw_box(&x["box"]), "device": x["device"]})
        })
        .collect();
    let pending: Vec<Value> = std::fs::read(base.join("pending").join(&page.chapter).join(format!("{}.json", page.page))).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let missing: std::collections::HashSet<String> = crate::gpu::missing_redraws(root, &(page.project.clone(), page.chapter.clone(), page.page.clone())).into_iter().collect();
    let dir = base.join("work").join("redraw").join(&page.chapter).join(&page.page);
    for w in &pending {
        let Some(n) = w["name"].as_str() else { continue };
        if missing.contains(n) {
            continue;
        }
        let at = std::fs::metadata(dir.join(format!("{n}.png"))).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_millis() as u64);
        let device = std::fs::read(dir.join(format!("{n}.at.json"))).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).map_or(Value::Null, |m| m["device"].clone());
        out.push(json!({"name": n, "fragment": frag(n), "when": at, "done": false, "state": "arrived from a worker: goes into the PSD with the page's last fragment", "box_raw": raw_box(&w["box"]), "device": device}));
    }
    out.sort_by_key(|x| std::cmp::Reverse(x["when"].as_u64().unwrap_or(0)));
    out.truncate(most);
    out
}

#[derive(Deserialize)]
struct EditNote {
    status: Option<NoteStatus>,
    reply: Option<String>,
}

async fn note_edit(State(app): S, Path(id): Path<String>, Query(q): Query<Q>, Json(e): Json<EditNote>) -> R {
    library::project(&app.cfg, &q.p)?;
    let n = app.store.update_note(&q.p, &id, e.status, e.reply, None)?;
    let _ = app.events.send(Event::Page { key: format!("{}/{}/{}", q.p, n.chapter, n.page) });
    Ok(Json(json!(n)))
}

#[derive(Deserialize)]
struct WaitQ {
    /// Seconds to wait for the job to end before answering (at most 120): no polling loop needed.
    #[serde(default)]
    wait: u64,
    /// 1: the job's log too.
    #[serde(default)]
    log: u8,
}

async fn job(State(app): S, Agent(t): Agent, h: HeaderMap, Path(id): Path<u64>, Query(w): Query<WaitQ>) -> R {
    let mut j = app.queue.get(id).ok_or_else(|| err(StatusCode::NOT_FOUND, "no such job"))?;
    if let Some(why) = work_refused(&app, &t, &j.project) {
        return Err(err(StatusCode::FORBIDDEN, why));
    }
    let until = std::time::Instant::now() + std::time::Duration::from_secs(w.wait.min(CALL_WAIT));
    while !j.finished() && std::time::Instant::now() < until {
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        j = app.queue.get(id).ok_or_else(|| err(StatusCode::NOT_FOUND, "no such job"))?;
    }
    // (a change that ran past its call's wait: its results, once, now it ended)
    let results = match j.finished().then(|| late().lock().unwrap().remove(&id)).flatten() {
        Some(Late::File(p)) => {
            let v: Value = std::fs::read(&p).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
            let _ = std::fs::remove_file(&p);
            shape_results(&v)
        }
        Some(Late::Ops(ops)) => op_results(&ops, &j),
        None => vec![],
    };
    let mut results = Value::Array(results);
    if let Ok(page) = Page::new(&app.cfg, &j.project, &j.chapter, &j.page) {
        tags_saved(&app, &page, &t, &mut results);
        words_saved(&app, &page, &t, &mut results);
        results_after(&app, &page, &mut results);
        results_pictures(&app, &h, &page, &t, &mut results);
    }
    let mut out = json!({"results": results, "job": job_json(&j)});
    if w.log == 1 {
        out["job"]["log"] = json!(job_log(&j));
    }
    Ok(Json(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_short_guide_opens_with_every_call_ready_to_copy() {
        let q = Q { p: "fire-punch".into(), ch: "c007".into(), pg: "p177".into(), ..Default::default() };
        let c = cheat_sheet("https://x/agent/v1", &q, "es", &["es".to_string(), "pt".into(), "en".into()]);
        println!("{c}");
        for k in ["find_text", "clean_selection", "PUT 'https://x/agent/v1/script?p=fire-punch&ch=c007&pg=p177&lang=es'", "type_auto", "\"to\":[\"pt\",\"en\"]", "langs_sheet", "edit_text", "/done?p=fire-punch&ch=c007&pg=p177", "anyway"] {
            assert!(c.contains(k), "{k}");
        }
        assert!(!c.contains('{') || !c.contains("{base}"), "placeholders filled");
        assert!(c.lines().count() <= 12);
    }

    #[test]
    fn who_brief_puts_characters_first() {
        let text = "glosario:\n  - {original: Neneto, traduccion: Neneto, contexto: mujer joven que busca trabajo}\n  - {original: RACE, traduccion: CARRERA}\nvoces:\n  - {personaje: Luna, como_habla: cariñosa, trato: tú}\n";
        let w = who_brief(text, "es");
        assert!(w.contains("Neneto (mujer joven que busca trabajo)") && w.contains("Luna: cariñosa, trato tú") && !w.contains("RACE"), "{w}");
        assert!(who_brief("obra: {titulo: X}\n", "es").contains("no characters"));
    }

    #[test]
    fn rules_brief_shows_every_glossary_and_the_voices() {
        let text = "obra: {titulo: X}\nglosario:\n  - {original: Trainer-san, traduccion: Entrenador, contexto: es hombre}\n  - original: RACE\n    traduccion: {es: CARRERA, en: RACE}\n  - original: ONLY\n    traduccion: {en: ONLY}\nvoces:\n  - {personaje: Machan, como_habla: juguetona, trato: tú}\n";
        let b = rules_brief(text, "es", &crate::script::tags(std::path::Path::new("/nonexistent")));
        assert!(b.contains("Trainer-san = Entrenador (es hombre)"), "a plain word for the base language: {b}");
        assert!(b.contains("RACE = CARRERA") && !b.contains("ONLY"));
        assert!(b.contains("- Machan: juguetona Trato: tú."), "{b}");
    }

    #[test]
    fn the_page_around_says_the_page_before_and_its_end_when_long() {
        let a = around_text(Some("p004"), "GRITO: ¡Oye!\n\n# Johnny a Gyro", Some("p006"));
        assert!(a.contains("The page before (p004)") && a.contains("# Johnny a Gyro") && a.contains("`vraw p004`") && a.contains("`vraw p006`"));
        assert!(around_text(Some("p004"), "  ", None).contains("isn't translated yet"));
        assert!(around_text(None, "", Some("p002")).contains("first page"));
        let long = format!("HEAD {}TAIL", "x".repeat(BEFORE_MOST));
        let a = around_text(Some("p1"), &long, None);
        assert!(a.contains("its end") && a.contains("TAIL") && !a.contains("HEAD"), "the end is what the next page continues");
    }

    #[test]
    fn small_letters_are_named_by_the_picture_they_are_read_in() {
        let det = json!({"items": [{"n": 1, "hint": {"letter_height": 40.0}}, {"n": 2, "hint": {"letter_height": 60.0}}, {"n": 3, "in_art": "logo", "hint": {"letter_height": 10.0}}]});
        // (4950 px tall: raw.jpg is 3.5 times smaller, 40 px letters are 11 px there)
        let big = small_letters(&det, Some((3450, 4950)));
        assert!(big.contains("items 1.") && big.contains("vzoom"), "{big}");
        assert_eq!(small_letters(&det, Some((800, 1200))), "");
        assert_eq!(small_letters(&det, None), "");
    }

    #[test]
    fn the_glossary_adds_to_the_rules_text_and_keeps_what_is_there() {
        let text = "# mis reglas\nobra: {titulo: X, idiomas: [es]}\n\n# términos\nglosario:\n- original: Death Note\n  traduccion: Death Note\n  contexto: no se traduce\n# fin de términos\n\nfuentes: []\n";
        let b = json!({"terms": [{"original": "RYUK", "traduccion": "Ryuk: \"él\""}, {"original": "death note", "traduccion": "Cuaderno"}], "voices": [{"personaje": "L", "como_habla": "seco", "trato": "usted"}]});
        let (out, added, kept) = glossary_added(text, &b).unwrap();
        assert_eq!(added.len(), 2);
        assert_eq!(kept[0]["traduccion"], "Death Note", "a word already there stays");
        assert!(out.starts_with("# mis reglas\n") && out.contains("# fin de términos") && out.contains("no se traduce"), "{out}");
        crate::api::rules_text(&out).unwrap();
        let v: Value = serde_json::to_value(serde_yaml::from_str::<serde_yaml::Value>(&out).unwrap()).unwrap();
        assert_eq!(v["glosario"][1]["traduccion"], "Ryuk: \"él\"");
        assert_eq!(v["voces"][0]["trato"], "usted");
        assert_eq!(v["fuentes"], json!([]), "the next section stays itself");
        // the same call again adds nothing
        let (again, added, kept) = glossary_added(&out, &b).unwrap();
        assert!(added.is_empty() && kept.len() == 3 && again == out);
        // a new work's empty section, with its comment, becomes a block
        let empty = "obra: {titulo: X}\nglosario: []               # - {original: ...}\n\nvoces: []  # - {personaje: ...}\n";
        let (out, ..) = glossary_added(empty, &json!({"terms": [{"original": "A", "traduccion": "B"}], "voices": [{"personaje": "C", "como_habla": "D"}]})).unwrap();
        let v: Value = serde_json::to_value(serde_yaml::from_str::<serde_yaml::Value>(&crate::api::rules_text(&out).unwrap()).unwrap()).unwrap();
        assert_eq!(v["glosario"][0]["original"], "A");
        assert_eq!(v["voces"][0]["personaje"], "C");
        assert!(glossary_added(empty, &json!({"terms": [{"original": "A"}]})).is_err());
        assert!(glossary_added(empty, &json!({})).is_err());
    }

    #[test]
    fn the_guide_writes_the_studios_marks() {
        let q = Q { p: "o".into(), ch: "t01".into(), pg: "p001".into(), ..Default::default() };
        let g = page_guide("https://x/agent/v1", &q, "es", false, "rapido", "", None);
        assert!(g.contains("`¡¿QUÉ?!`") && g.contains("vzoom") && g.contains("`vpost glossary g.json`") && g.contains("`checks`"));
        assert!(SKILL_CC.contains("`¡¿QUÉ?!`") && !SKILL_CC.contains("¿¡"), "approved pages: 9 ¡¿, no ¿¡");
    }

    #[test]
    fn a_notes_rect_is_raw_px_numbers_or_numeric_strings() {
        assert_eq!(note_rect(&json!([100, 200, 300, 260]), 760, 1200), Ok([100.0, 200.0, 300.0, 260.0]));
        assert_eq!(note_rect(&json!(["100", " 200", "300.5", "260"]), 760, 1200), Ok([100.0, 200.0, 300.5, 260.0]));
        assert_eq!(note_rect(&json!("[100, 200, 300, 260]"), 760, 1200), Ok([100.0, 200.0, 300.0, 260.0]));
        assert_eq!(note_rect(&json!([700, 1100, 900, 1300]), 760, 1200), Ok([700.0, 1100.0, 760.0, 1200.0]), "the part off the page cut");
    }

    #[test]
    fn a_bad_notes_rect_is_refused_saying_why() {
        for bad in [json!([1, 2, 3]), json!(["a", 2, 3, 4]), json!({"x0": 1}), json!([300, 200, 100, 260]), json!([10, 10, 50, 0]), json!([900, 1300, 950, 1400])] {
            let e = note_rect(&bad, 760, 1200).unwrap_err();
            assert!(e.contains("raw px [x0, y0, x1, y1]") && e.contains("760x1200"), "{bad}: {e}");
        }
        assert!(note_rect(&json!([0.1, 0.2, 0.3, 0.4]), 760, 1200).unwrap_err().contains("share of the page"));
        assert!(note_rect(&json!([10, 10, 50, 0]), 760, 1200).unwrap_err().contains("x1 must be more"));
    }

    #[test]
    fn the_agents_views_mark_what_waits_like_the_app() {
        let root = std::env::temp_dir().join(format!("capikoma-waitmark-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let v = root.join("w").join(".capikoma");
        std::fs::create_dir_all(v.join("pending").join("c1")).unwrap();
        // (item 3 in two parts, item 9 in one: [x, y, w, h], no PSD: raw px)
        std::fs::write(v.join("pending").join("c1").join("p1.json"), json!([
            {"name": "fragment_3_1", "box": [100, 300, 100, 60]}, {"name": "fragment_3_2", "box": [150, 340, 120, 80]},
            {"name": "fragment_9_1", "box": [600, 10, 200, 100]}]).to_string()).unwrap();
        let page = Page { project: "w".into(), chapter: "c1".into(), page: "p1".into(), dir: root.join("w") };
        assert_eq!(waiting_spots(&page), vec![[100.0, 300.0, 270.0, 420.0], [600.0, 10.0, 800.0, 110.0]], "a spot per item, its parts joined");
        let blank = image::RgbImage::from_pixel(1000, 1500, image::Rgb([255, 255, 255]));
        let got = mark_waiting(blank.clone(), &waiting_spots(&page), 1.0, &[]);
        let dark = |x0: u32, y0: u32, x1: u32, y1: u32| (x0..x1).flat_map(|x| (y0..y1).map(move |y| (x, y))).filter(|&(x, y)| got.get_pixel(x, y)[0] < 200).count();
        assert!(dark(100, 300, 270, 302) > 50, "the spot's top edge, dashed");
        assert!(dark(110, 310, 260, 410) == 0, "nothing inside the spot: the text shows as it is");
        assert!(dark(100, 260, 400, 298) > 100, "«Esperando limpieza» above it");
        assert!(dark(600, 112, 800, 160) > 100, "under it at the page's top edge");
        assert_eq!(mark_waiting(blank.clone(), &[], 1.0, &[]), blank, "nothing waits: the view as it is");
        // (a text over the place above: the label goes where it covers none, under the spot)
        let got = mark_waiting(blank.clone(), &[[100.0, 300.0, 270.0, 420.0]], 1.0, &[[0.0, 200.0, 1000.0, 299.0]]);
        let dark = |x0: u32, y0: u32, x1: u32, y1: u32| (x0..x1).flat_map(|x| (y0..y1).map(move |y| (x, y))).filter(|&(x, y)| got.get_pixel(x, y)[0] < 200).count();
        assert!(dark(100, 200, 400, 298) == 0 && dark(100, 424, 400, 470) > 100, "the label under the spot, the text above it clear");
        assert!(lang_view("es") && lang_view("pt") && !lang_view("clean") && !lang_view("raw") && !lang_view("live"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn lama_results_newest_first_done_and_arrived() {
        let root = std::env::temp_dir().join(format!("capikoma-lama-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let v = root.join("w").join(".capikoma");
        std::fs::create_dir_all(v.join("lama").join("c1")).unwrap();
        std::fs::write(v.join("lama").join("c1").join("p1.json"), json!([
            {"name": "fragment_3_1", "fragment": 3, "at": 1000, "box": [20, 40, 100, 60], "done": true},
            {"name": "fragment_5_2", "fragment": 5, "at": 3000, "box": [0, 0, 10, 10], "done": true, "device": "cpu"}]).to_string()).unwrap();
        // one waiting, one whose redraw arrived (newer than the list)
        std::fs::create_dir_all(v.join("pending").join("c1")).unwrap();
        std::fs::write(v.join("pending").join("c1").join("p1.json"), json!([{"name": "fragment_7_1", "box": [2, 2, 8, 8]}, {"name": "fragment_8_1", "box": [4, 4, 8, 8]}]).to_string()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::create_dir_all(v.join("work").join("redraw").join("c1").join("p1")).unwrap();
        std::fs::write(v.join("work").join("redraw").join("c1").join("p1").join("fragment_8_1.png"), b"x").unwrap();
        std::fs::write(v.join("work").join("redraw").join("c1").join("p1").join("fragment_8_1.at.json"), r#"{"x":4,"y":4,"device":"directml"}"#).unwrap();
        let page = Page { project: "w".into(), chapter: "c1".into(), page: "p1".into(), dir: root.join("w") };
        let got = lama_results(&root, &page, 2.0, 10);
        let names: Vec<&str> = got.iter().filter_map(|x| x["name"].as_str()).collect();
        assert_eq!(names, ["fragment_8_1", "fragment_5_2", "fragment_3_1"], "the arrived one (now) first, then the PSD's, newest first; the waiting one not");
        assert_eq!((got[0]["done"].clone(), got[0]["fragment"].clone()), (json!(false), json!(8)));
        assert_eq!((got[2]["done"].clone(), got[2]["box_raw"].clone()), (json!(true), json!([10.0, 20.0, 60.0, 50.0])));
        // where a worker ran Manga LaMa, arrived or in the PSD (none said: null)
        assert_eq!([&got[0]["device"], &got[1]["device"], &got[2]["device"]], [&json!("directml"), &json!("cpu"), &Value::Null]);
        assert_eq!(lama_results(&root, &page, 2.0, 1).len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_jobs_end_starts_its_rounds_anew() {
        let root = std::env::temp_dir().join(format!("capikoma-rounds-{}", std::process::id()));
        let dir = root.join("w/.capikoma/review/c1");
        std::fs::create_dir_all(&dir).unwrap();
        let memo = |pg: &str| serde_json::from_slice::<Value>(&std::fs::read(dir.join(format!("{pg}.json"))).unwrap()).unwrap();
        std::fs::write(dir.join("p001.json"), json!({"round": 3, "over": 2, "by": "agente:Capibot", "dismissed": [{"n": 4}]}).to_string()).unwrap();
        std::fs::write(dir.join("p002.json"), json!({"round": 3, "over": 1, "by": "agente:otro"}).to_string()).unwrap();
        std::fs::write(dir.join("p003.json"), json!({"round": 0, "by": "agente:Capibot"}).to_string()).unwrap();
        let pages: Vec<String> = ["p001", "p002", "p003", "p004"].iter().map(|s| s.to_string()).collect();
        assert_eq!(rounds_anew(&root, "w", "c1", &pages, "agente:Capibot"), vec!["p001".to_string()]);
        // (its own rounds anew, what it set aside kept; another agent's rounds are theirs)
        assert_eq!((memo("p001")["round"].as_u64(), memo("p001")["over"].as_u64(), memo("p001")["dismissed"][0]["n"].as_u64()), (Some(0), Some(0), Some(4)));
        assert_eq!(memo("p002")["round"].as_u64(), Some(3));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn paid_parts_only_when_on() {
        let t = "free<!--paid--> and paid<!--/paid-->.\n<!--paid-->x\n<!--/paid-->end";
        assert_eq!(paid_parts(t, false), "free.\nend");
        assert_eq!(paid_parts(t, true), "free and paid.\nx\nend");
        for g in [INDEX, SKILL] {
            assert_eq!(g.matches("<!--paid-->").count(), g.matches("<!--/paid-->").count());
            assert!(!paid_parts(g, false).contains("do=translate"));
        }
    }

    fn tok(id: &str) -> Token {
        Token { id: id.into(), name: "t".into(), hash: crate::gpu::hash(id), projects: vec!["a".into()], new_works: false, perms: perms::LETRISTA.to_vec(), wallet: "studio".into(), by: "human".into(), user: None, created: 0, used: 0, calls: 0, expires: 0, revoked: 0, capibot: 0, chapter: String::new() }
    }

    fn pg() -> Page {
        Page { project: "a".into(), chapter: "t01".into(), page: "p001".into(), dir: std::env::temp_dir() }
    }

    #[test]
    fn a_measures_picture_is_a_signed_address_with_no_token() {
        use base64::Engine;
        let jpeg = vec![0xffu8, 0xd8, 0xff, 0xe0, 1, 2, 3];
        let mut v = json!({"text": "x", "mask": "m1", "image": base64::engine::general_purpose::STANDARD.encode(&jpeg)});
        picture_url(&mut v, "https://x/agent/v1", &pg(), &tok("tid"));
        assert!(v.get("image").is_none() && v["mask"] == "m1");
        let url = v["image_url"].as_str().unwrap();
        assert!(url.starts_with("https://x/agent/v1/picture?p=a&ch=t01&pg=p001&id=") && url.contains("&t=tid&exp=") && url.contains("&sig="), "{url}");
        assert!(!url.contains("k=") && !url.contains(&crate::gpu::hash("tid")), "neither the token nor what signs it: {url}");
        let id = url.split("id=").nth(1).unwrap().split('&').next().unwrap();
        let l = pictures().lock().unwrap();
        let kept = l.iter().find(|x| x.0 == id).unwrap();
        assert_eq!((kept.1.as_str(), kept.3.as_ref()), ("tid", &jpeg));
        drop(l);
        let mut plain = json!({"verdict": "bueno"});
        picture_url(&mut plain, "https://x/agent/v1", &pg(), &tok("tid"));
        assert_eq!(plain, json!({"verdict": "bueno"}));
    }

    #[test]
    fn the_skill_lets_the_agent_keep_its_own_files() {
        // (it said "no files on disk" and "JSON from a UTF-8 file" at once)
        assert!(!SKILL_CC.contains("no files on disk") && !SKILL.contains("no files on disk"));
    }

    #[test]
    fn each_thing_is_said_in_one_place() {
        // (f6 read the loop in the prompt, the link, the skill and &full=1, and they disagreed: "a note for what you
        // leave" against "never justify a CHECK in a note"). The skill is the craft: no steps, no calls.
        // (the translation rules are the page link's, read in both ways of working: the skill keeps the craft)
        assert!(!SKILL_CC.contains("The clean has no text at all") && !SKILL_CC.contains("P-PERO") && SKILL_CC.contains("**Size**"));
        for loop_word in ["clean_items", "letter_items", "POST ", "wait=", "A note on the page"] {
            assert!(!SKILL_CC.contains(loop_word), "the skill says {loop_word}");
        }
        // the reference is the tools' details: its own loop for a finished page went to the final fixes' skill
        assert!(!INDEX.contains("## Fixing a finished page") && INDEX.contains("{BASE}/skill`"));
        let q = Q { p: "o".into(), ch: "t01".into(), pg: "p001".into(), ..Default::default() };
        let g = page_guide("https://x/agent/v1", &q, "es", false, "", "", None);
        // the loop: what is left goes in the reply, never in a note; one wait for Manga LaMa; the next rung
        assert!(g.contains("never in a note on the page") && g.contains("Fast step 2") && g.contains("the next rung"));
        // (a tag's look read once, its rule said; the skill doesn't repeat the guide)
        assert!(g.contains("tag_from_text") && g.contains("A fix for a kind of text goes to its tag"));
        assert!(SKILL_CC.len() < 5000, "{}", SKILL_CC.len());
        assert!(g.contains("https://x/agent/v1/?p=o&ch=t01&pg=p001&full=1"));
        // (the person's quality bar and the verdict are here, for both ways: the prompt only connects and asks)
        assert!(g.contains("The clean keeps no text at all") && g.contains("P-PERO") && g.contains("never an order"));
        assert!(g.contains("your verdict is no") && g.contains("tú and ustedes"));
    }

    #[test]
    fn the_installed_skill_is_a_claude_code_skill() {
        // (Claude Code reads the frontmatter: its name and when to use it)
        let head = SKILL_CC.strip_prefix("---\n").and_then(|r| r.split_once("\n---\n")).map(|(h, _)| h).unwrap();
        assert!(head.lines().any(|l| l == "name: capikoma-letterer"));
        assert!(head.lines().any(|l| l.starts_with("description: ") && l.len() > 60));
        assert_eq!(SKILL_CC.matches("<!--paid-->").count(), SKILL_CC.matches("<!--/paid-->").count());
        assert!(SKILL_CC.contains("{BASE}") && !SKILL_CC.contains("{K}") && !SKILL_CC.contains("k="));
        // (it asks for the token, says where, and keeps it out of what it writes)
        assert!(SKILL_CC.contains("Nuevo token") && SKILL_CC.contains("files in a repository") && SKILL_CC.contains("/me"));
    }

    fn ana() -> Maker<'static> {
        Maker { name: "ana", user: None }
    }

    fn scope(l: &[&str]) -> Scope {
        Scope { projects: l.iter().map(|x| x.to_string()).collect(), perms: perms::LETRISTA.to_vec(), ..Default::default() }
    }

    #[test]
    fn a_token_made_by_another_server_is_known_and_one_it_revoked_says_so() {
        let dir = std::env::temp_dir().join(format!("capikoma-agent-tokens-two-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shared = std::sync::Arc::default();
        let (a, b) = (Tokens::here(std::sync::Arc::clone(&shared)), Tokens::here(shared));
        let (t1, p1) = a.create("uno", scope(&["x"]), ana()).unwrap();
        assert!(b.check(&p1).is_ok()); // made on a, known on b
        let (_, p2) = b.create("dos", scope(&["x"]), ana()).unwrap();
        assert!(a.check(&p2).is_ok() && a.check(&p1).is_ok()); // b's save kept a's token
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(b.revoke(&t1.id, None).unwrap().is_some());
        assert!(matches!(a.check(&p1), Err(Refused::Revoked(_)))); // revoked on b, refused on a, saying so
        assert_eq!(a.list(None).len(), 1, "gone from the list");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_token_renamed_by_its_maker_shows_with_its_new_name_on_its_pages() {
        let dir = std::env::temp_dir().join(format!("capikoma-agent-tokens-rename-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shared = std::sync::Arc::default();
        let ts = Tokens::here(std::sync::Arc::clone(&shared));
        let (t, _) = ts.create("Agente de yeo", scope(&["yeo"]), ana()).unwrap();
        let sid = format!("{}|yeo/c1/p1", t.id);
        live().sessions.lock().unwrap().insert(sid.clone(), Session { token: sid.clone(), id: t.id.clone(), name: t.name.clone(), ..Default::default() });
        assert!(!ts.rename(&t.id, "otro", Some(Maker { name: "beto", user: None })).unwrap(), "only its maker (or an owner)");
        assert!(ts.rename(&t.id, "  agente local CMP2-opus ", Some(ana())).unwrap());
        assert_eq!(Tokens::here(shared).list(None)[0].name, "agente local CMP2-opus");
        assert_eq!(live().sessions.lock().unwrap()[&sid].name, "agente local CMP2-opus");
        live().sessions.lock().unwrap().remove(&sid);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_reviews_verdict_is_read_from_its_answer() {
        assert!(reviews(&json!({"name": "review"})) && reviews(&json!({"calls": [{"name": "edit_text"}, {"name": "page_auto"}]})));
        assert!(!reviews(&json!({"name": "detect"})) && !reviews(&json!({"calls": [{"name": "edit_text"}]})));
        assert_eq!(verdict_of(br#"{"verdict":"no","left":[]}"#).as_deref(), Some("no"));
        assert_eq!(verdict_of(br#"{"results":[{"name":"edit_text","result":"done"},{"name":"review","result":{"verdict":"bueno"}}]}"#).as_deref(), Some("bueno"));
        assert_eq!(verdict_of(br#"{"results":[{"name":"review","result":"{\"verdict\": \"no\"}"}]}"#).as_deref(), Some("no"));
        // (a measured problem the agent dismissed anyway is said to the person)
        assert_eq!(verdict_of(br#"{"result":{"verdict":"bueno","descartado":["descartado por el agente: item 7 font: x"]}}"#).as_deref(), Some("bueno, 1 descartado por el agente"));
        // (a guessed endpoint answers the call it meant)
        assert!(instead("fonts").unwrap().contains("find_fonts") && instead("jobs").unwrap().contains("quedan") && instead("pages").is_none());
        assert_eq!(verdict_of(b"not json"), None);
    }

    #[test]
    fn tokens_list_their_projects_only_and_hash_at_rest() {
        let dir = std::env::temp_dir().join(format!("capikoma-agent-tokens-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shared = std::sync::Arc::default();
        let ts = Tokens::here(std::sync::Arc::clone(&shared));
        let (t, plain) = ts.create("mi claude", scope(&["yeo"]), ana()).unwrap();
        assert!(plain.starts_with("va_") && t.hash != plain && !plain.contains(&t.id));
        let got = ts.check(&plain).unwrap();
        assert!(got.lists("yeo") && !got.lists("sbr"));
        assert!(matches!(ts.check("va_nope"), Err(Refused::Unknown)) && matches!(ts.check(""), Err(Refused::Missing)));
        assert_eq!(Tokens::here(std::sync::Arc::clone(&shared)).list(Some(ana())).len(), 1); // kept
        assert!(!serde_json::to_string(&*shared.lock().unwrap()).unwrap().contains(&plain), "hashed at rest");
        assert!(ts.revoke(&t.id, Some(Maker { name: "otro", user: None })).unwrap().is_none());
        assert!(ts.revoke(&t.id, Some(ana())).unwrap().is_some());
        assert!(matches!(ts.check(&plain), Err(Refused::Revoked(_))));
        assert!(blocked("doc.save") && blocked("file.open") && !blocked("type.setStyle"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_token_from_before_permissions_can_do_what_it_did_and_nothing_new() {
        let old = r#"[{"id":"067f6ce9","name":"viejo","hash":"abc","projects":["yeo"],"wallet":"studio","by":"human","created":1,"used":0}]"#;
        let l: Vec<Token> = serde_json::from_str(old).unwrap();
        assert_eq!(l[0].perms, perms::ALL.to_vec(), "Todo");
        assert!(!l[0].new_works && l[0].projects == ["yeo"] && l[0].expires == 0 && l[0].revoked == 0, "its works, no new ones, no end");
    }

    #[test]
    fn detect_rejects_are_said_apart_from_measuring() {
        let q = HashMap::new();
        let said = |b: Value| describe("POST", "/measure", &q, &b).0;
        assert_eq!(said(json!({"name": "detect"})), "Mide: detect");
        assert_eq!(said(json!({"name": "detect", "args": {"reject": []}})), "Mide: detect");
        assert_eq!(said(json!({"name": "detect", "args": {"reject": [3, 7]}})), "Descarta de la detección: 3, 7");
        assert_eq!(said(json!({"name": "detect", "args": {"unreject": [1]}})), "Devuelve a la detección: 1");
        assert!(rejects(&json!([2])) && !rejects(&json!([])) && !rejects(&Value::Null));
    }

    #[test]
    fn review_is_a_measure_said_as_the_review_step() {
        assert!(MEASURE.contains(&"review"));
        let body = json!({"name": "review"});
        assert_eq!(describe("POST", "/measure", &HashMap::new(), &body).0, "Revisa la página contra la raw");
        let q = Q { p: "o".into(), ch: "t01".into(), pg: "p001".into(), ..Default::default() };
        let g = page_guide("https://x/agent/v1", &q, "es", false, "rapido", "", None);
        assert!(g.contains("{\"name\":\"review\"}") && g.contains("Fix only what the picture or `left` shows, in ONE call of fixes"));
    }

    #[test]
    fn a_link_for_only_the_type_says_only_the_type() {
        let q = Q { p: "o".into(), ch: "t01".into(), pg: "p001".into(), ..Default::default() };
        let g = page_guide("https://x/agent/v1", &q, "es", false, "", "tipeo", None);
        assert!(g.contains("type_auto") && g.contains("stay under your text") && g.contains("Do not clean") && g.contains("dim_url"));
        assert!(!g.contains(r#""name":"page_auto","input":{}"#) && !g.contains("## Fast") && !g.contains("## Maximum") && !g.contains("waiting_lama"), "{g}");
        assert!(!g.contains("<!--"));
        let all = page_guide("https://x/agent/v1", &q, "es", false, "", "", None);
        assert!(all.contains("## page_auto") && all.contains("## Fast") && all.contains("&parte=tipeo") && !all.contains("## type_auto"));
        assert!(!all.contains("<!--"));
        let cl = page_guide("https://x/agent/v1", &q, "es", false, "", "limpieza", None);
        assert!(cl.contains("clean_items") && !cl.contains("## page_auto") && !cl.contains("## type_auto") && !cl.contains("## The guion"));
    }

    #[test]
    fn a_later_page_gets_only_what_is_its_own() {
        let t = "token-of-this-test";
        assert!(!guide_seen(t, "w", "rapido", "tipeo"), "the first page reads it");
        assert!(guide_seen(t, "w", "rapido", "tipeo"), "the next one has read it");
        assert!(!guide_seen(t, "w", "calidad", "tipeo"), "another way of working is another guide");
        assert!(!guide_seen(t, "w2", "rapido", "tipeo"), "another work, other rules");
        let q = Q { p: "w".into(), ch: "c1".into(), pg: "p 2".into(), ..Default::default() };
        let page = "\n## The page now\n\nx\n\n## The work's tags\n\ntags here\n## The work's rules, in short (all)\n\nrules here\n\n## The page's items\n\nitems here\n";
        let g = guide_again(&q, "https://x/agent/v1", page, true);
        assert!(g.contains("items here") && g.contains("The page now") && !g.contains("rules here") && !g.contains("tags here"), "{g}");
        assert!(guide_again(&q, "https://x/agent/v1", page, false).contains("tags here"), "changed since it read them");
        let tags = crate::script::tags(std::path::Path::new("/nowhere"));
        assert!(!tags_seen(t, "w", &tags) && tags_seen(t, "w", &tags));
        let mut other = tags.clone();
        other[0].color = "#ffdd00".into();
        assert!(!tags_seen(t, "w", &other));
        assert!(g.len() < 900, "{}", g.len());
        assert!(g.contains("v.sh p%202 && ") && g.contains("&guide=1"), "{g}");
    }

    #[test]
    fn the_page_link_says_the_loop_with_its_urls() {
        let q = Q { p: "mi obra".into(), ch: "t01".into(), pg: "p001".into(), ..Default::default() };
        let g = page_guide("https://x/agent/v1", &q, "es", false, "", "", None);
        // the one-minute recipe: the raw once, one page_auto call, its picture, one call of fixes ending in review
        assert!(g.contains("page_auto") && g.contains("ONE call") && g.contains(r#"{"name":"review"}"#) && g.contains("--data-binary @body.json"));
        assert!(g.contains("https://x/agent/v1/v.sh?p=mi%20obra&ch=t01&pg=p001"), "{g}");
        assert!(!g.contains("{TOOLS}") && !g.contains("{LANG}") && !g.contains("{PAID}") && !g.contains("{K}") && !g.contains("{RAW}"));
        // (Fast waits for Manga LaMa too, and looks once on what landed; no zoom per panel)
        let fast = page_guide("https://x/agent/v1", &q, "es", false, "rapido", "", None);
        assert!(fast.contains("vlama rev") && !g.contains("Zoom on every panel"));
        // (review's `fix` names each problem's call: the guide no longer lists them one by one)
        assert!(g.contains("\"except\":[n]") && g.contains("Review's `fix` is the exact call") && g.contains("waiting_lama"));
        // (the shell helpers carry the page's own query; pictures are URLs; sizes say their unit; no "stays" note)
        assert!(V_SH.contains("VP=\"${1:-{PGQ}}\"; VP=$(printf %s \"$VP\" | sed 's/ /%20/g;") && V_SH.contains("VM='{MODO}'; VQ=\"$VC&pg=$VP${VM:+&modo=$VM}\"") && V_SH.contains("-H @\"$VT\"") && !V_SH.contains("k=") && V_SH.contains("vpost() {") && V_SH.contains("vsum()") && V_SH.contains("vstat()"));
        // (saved once as a file: each command an agent runs is a new shell, f8 defined them again in every call)
        assert!(g.contains(". ~/.config/capikoma/v.sh && vget view 'view=raw&w=1400' raw.jpg") && g.contains("vrun find.json find"));
        assert!(g.contains("image_url"));
        assert!(!g.contains("se queda") && !g.contains("{CQ}") && !g.contains("{PGQ}") && !g.contains("<!--"));
        assert!(!g.contains("cost credits"));
        assert!(page_guide("https://x/agent/v1", &q, "es", true, "", "", None).contains("cost credits"));
        // (a chapter: its pages listed, another page's raw for the scene)
        assert!(g.contains("vget pages") && V_SH.contains("vraw() {") && V_SH.contains("vzoom()"));
        // (the first screen says the first calls; what round 1 is, in words: CMP4-haiku took 23 s to its first change,
        // CMP4-sonnet's first fixes were «ronda 2»)
        let first = g.find("**Your first calls").unwrap();
        assert!(first < g.find("**Start every command").unwrap() && first < 1200 && g.contains("your first call of fixes is ronda 1"));
    }

    #[test]
    fn a_tag_is_said_with_what_it_has_set() {
        let mut tags = crate::script::tags(std::path::Path::new("/nowhere"));
        tags[0].look = Some(true);
        tags[0].color = "#ffdd00".into();
        tags[0].shadow = Some(json!({"distance": 3}));
        let said = tags_said(&tags);
        assert!(said.lines().any(|l| l.starts_with(&format!("- {} (", tags[0].name)) && l.contains("saved look") && l.contains("#ffdd00") && l.contains("shadow")), "{said}");
        assert!(said.lines().any(|l| l.starts_with(&format!("- {} (", tags[1].name)) && !l.contains("saved look")), "{said}");
    }

    #[test]
    fn a_job_says_what_a_token_lacks_for_it() {
        let mut t = tok("tid");
        t.perms = vec![Perm::Read, Perm::Texts];
        let j = jobs_of(&t);
        let of = |id: &str| j.as_array().unwrap().iter().find(|x| x["id"] == id).unwrap().clone();
        assert_eq!(of("tipeo")["can"], true);
        assert_eq!(of("todo")["can"], false);
        assert!(of("todo")["ask"].as_str().unwrap().contains("Limpiar"));
    }

    #[test]
    fn the_helpers_parse() {
        use std::io::Write;
        let f = std::env::temp_dir().join(format!("v-sh-{}.sh", std::process::id()));
        std::fs::File::create(&f).unwrap().write_all(V_SH.as_bytes()).unwrap();
        let out = std::process::Command::new("bash").arg("-n").arg(&f).output().unwrap();
        let _ = std::fs::remove_file(&f);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }

    #[test]
    fn a_pages_page_auto_holds_its_masks_in_maxima_calidad() {
        let mut calls = vec![json!({"name": "page_auto"}), json!({"name": "page_auto", "input": {"hold": false}}), json!({"name": "edit_text", "input": {"n": 1}})];
        held_in_calidad(&mut calls);
        assert_eq!(calls[0], json!({"name": "page_auto", "input": {"hold": true}}));
        assert_eq!(calls[1]["input"]["hold"], false, "the agent's own word stays");
        assert!(calls[2]["input"].get("hold").is_none());
        let q = Q { p: "o".into(), ch: "t01".into(), pg: "p001".into(), ..Default::default() };
        assert!(page_guide("https://x/agent/v1", &q, "es", false, "calidad", "", None).contains("v.sh?p=o&ch=t01&pg=p001&modo=calidad'"));
        assert!(page_guide("https://x/agent/v1", &q, "es", false, "rapido", "", None).contains("v.sh?p=o&ch=t01&pg=p001'"));
        assert!(V_SH.contains(r#"VQ="$VC&pg=$VP${VM:+&modo=$VM}""#));
    }

    #[test]
    fn the_helpers_say_how_they_are_used() {
        for f in ["vput", "vsum", "vrun", "vdim", "vraw", "vzoom", "vget", "vpost", "vchput", "vchrun", "vchdone", "vchmasks", "vmasks", "vchtranslate"] {
            let at = V_SH.find(&format!("{f}() {{")).unwrap_or_else(|| panic!("{f}"));
            let line = V_SH[at..].lines().next().unwrap();
            assert!(line.contains("echo"), "{f} with no arguments says nothing: {line}");
        }
        // (nothing of a token in them, and every folder absolute)
        assert!(!V_SH.contains("Bearer") && V_SH.contains("VH=\"/tmp/capikoma/") && V_SH.contains("VD=\"$VH/$VP\""));
    }

    #[test]
    fn the_guide_keeps_its_size_and_its_parts() {
        let q = Q { p: "o".into(), ch: "t01".into(), pg: "p001".into(), ..Default::default() };
        let size = |m: &str, p: &str| page_guide("https://x/agent/v1", &q, "es", false, m, p, Some((1000, 1400))).len();
        // (calidad holds the masks for a look before Manga LaMa: its steps are its own)
        // (20 200 and 20 900: sounds read by what makes them and the marks a breath keeps, 2026-11-11; 20 450 and 21 100: a big
        // sound cleaned whole, a text broken like the raw's, bot8 2026-11-11; 20 650 and 21 300: a blur on a big mask queued again
        // for Manga LaMa's three passes, bot9 2026-11-11)
        // (21 400 and 22 050: the «Never» line, what the Fire Punch and Kaguya agents' people had to say twice, 2026-11-17)
        // (17 600 and 18 000, 2026-11-17: the owner asked for the shortest guide: review's fix replaces the table of fixes,
        // the asking section and the translating rules condensed, one mode unless asked)
        // (18 100 and 18 500, 2026-11-17: «Like the raw», what the owner fixed by hand on Fire Punch c1)
        // (18 900 and 19 300, 2026-11-30: the clean in one pass, find_text and clean_selection, then replicate, the owner's ask)
        assert!(size("rapido", "") < 18_900 && size("calidad", "") < 19_300, "{} {}", size("rapido", ""), size("calidad", ""));
        let tipeo = page_guide("https://x/agent/v1", &q, "es", false, "", "tipeo", Some((1000, 1400)));
        // (17 200: marks alone are text, the owner's rule of 2026-11-08, in the guion's section and the translating rules;
        // 17 800: sounds read by what makes them, the marks a breath keeps, a missed sound lettered, 2026-11-11; 17 900: a text
        // broken like the raw's, never out of its box, bot8)
        // (18 600: the «Never» line, 2026-11-17)
        // (16 800: «Like the raw», 2026-11-17)
        assert!(tipeo.len() < 16_800, "{}", tipeo.len());
        for word in ["upscale&", "ai_mask", "ai_remove", "clean_zone", "`clean_items`"] {
            assert!(!tipeo.contains(word), "only the type says {word}");
        }
        assert!(tipeo.contains("Do not clean") && tipeo.contains("tag_from_text"));
    }

    fn known_words(text: &str) -> Vec<String> {
        // (each word in backticks in the guide's or a skill's text that reads as a tool: `word` or `word {…}`, lower case with an underscore)
        let mut out = vec![];
        for (k, part) in text.split('`').enumerate() {
            if k % 2 == 1 {
                let w = part.split([' ', '{']).next().unwrap_or("");
                if w.contains('_') && w.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
                    out.push(w.to_string());
                }
            }
        }
        out
    }

    #[test]
    fn every_tool_the_guide_names_exists() {
        // (fields and answers' words are named the same way: those that aren't calls)
        let not_tools = ["all_done", "look_now", "fragments_left", "went_nowhere", "of_work", "text_box", "image_url", "page_url", "dim_url", "waiting_lama", "kept_typed", "too_long", "rounds_left", "not_dismissed", "clean_pending", "without_entry", "gpu_workers", "raw_size", "psd_size", "lama_results", "off_tag", "not_finished", "draft_masks", "stale_masks", "browser_workers", "pc_workers", "compute_note", "busy_workers", "real_size", "ai_masks", "bounds_raw", "size_raw", "font_known", "fit_width", "measure_box", "letter_height", "line_angle", "text_left", "lost_art", "off_centre", "sure_false", "raw_letter_height", "new_text", "off_x", "off_y", "off_page", "layer_text", "font_why", "angle_why", "hidden_letters", "in_art", "font_hint", "dim_url", "only_type", "all_works", "new_works", "may_not", "days_left", "next_n", "waiting_pages", "waiting_upscales", "base_version", "page_will_be", "open_notes", "lama_wait", "wait_lama", "before_the_first", "merge_hint", "find_panel", "font_samples", "find_balloon", "match_font", "find_fonts", "erase_preview", "ai_mask", "see_through", "panel_cross", "outline_cross", "box_raw", "lang_en", "lang_es", "lang_pt", "of_raw", "on_art", "pc_connected", "vector_mask", "page_size"];
        let q = Q { p: "o".into(), ch: "t01".into(), pg: "p001".into(), ..Default::default() };
        let mut all = vec![INDEX.to_string(), SKILL.to_string(), SKILL_CC.to_string()];
        for (m, p) in [("", ""), ("", "tipeo"), ("", "limpieza")] {
            all.push(page_guide("https://x/agent/v1", &q, "es", true, m, p, None));
        }
        let mut bad: Vec<String> = all.iter().flat_map(|t| known_words(t)).filter(|w| perms::tool(w).is_none() && !MEASURE.contains(&w.as_str()) && !not_tools.contains(&w.as_str())).collect();
        bad.sort();
        bad.dedup();
        assert!(bad.is_empty(), "the guide names these, no tool has that name: {bad:?}");
    }

    #[test]
    fn the_page_items_come_before_the_recipe() {
        let q = Q { p: "o".into(), ch: "t01".into(), pg: "p001".into(), ..Default::default() };
        let g = with_page_first(&page_guide("https://x/agent/v1", &q, "es", false, "calidad", "", None), "\n## The page now\n\nITEMS");
        let (first, items, coords, start) = (g.find("**Your first calls").unwrap(), g.find("ITEMS").unwrap(), g.find("**Coordinates").unwrap(), g.find("## The guion").unwrap());
        assert!(first < items && items < coords && coords < start && items < 3000, "{items}");
    }

    #[test]
    fn done_holds_a_page_only_for_clearly_small_dialogue() {
        let p = |m: &str| json!({"kind": "size", "measure": m});
        assert!(clearly_small(&p("letters 12 raw px tall against the raw's 30 (of_raw 0.40)")));
        assert!(!clearly_small(&p("letters 18 raw px tall against the raw's 30 (of_raw 0.58)")), "approved c002 had 0.58");
        assert!(!clearly_small(&p("letters 65 raw px tall against the raw's 258 (of_raw 0.25); lettered to stay where the raw's letters were")), "a sound");
    }

    #[test]
    fn a_measure_sent_to_tools_answers_the_right_call() {
        // (QP4 dn p001: ai_mask posted to tools, alone and as a call)
        let alone = measure_in_tools(&json!({"name": "ai_mask", "args": {"n": 2, "from": "letters"}})).unwrap();
        assert!(alone.contains("POST measure") && alone.contains(r#"{"name":"ai_mask","args":{"n":2,"from":"letters"}}"#), "{alone}");
        let inside = measure_in_tools(&json!({"calls": [{"name": "edit_text", "input": {"n": 1}}, {"name": "ai_mask", "input": {"n": 2}}]})).unwrap();
        assert!(inside.contains("ai_mask is a measure") && inside.contains("not run"));
        assert!(measure_in_tools(&json!({"calls": [{"name": "page_auto", "input": {}}, {"name": "review"}]})).is_none());
    }

    #[test]
    fn status_of_some_items_only() {
        assert_eq!(only_items("1, 2,x"), Some(vec![1, 2]));
        assert_eq!(only_items(""), None);
        let mut rows = json!([{"n": 1}, {"n": 3}, {"layer": "fragment_2_1", "n": null}, {"name": "clean/fragment_3_1"}, {"kind": "page"}]);
        keep_items(&mut rows, &[1, 2]);
        assert_eq!(rows, json!([{"n": 1}, {"layer": "fragment_2_1", "n": null}]));
        let mut none = Value::Null;
        keep_items(&mut none, &[1]);
        assert!(none.is_null());
    }

    #[test]
    fn a_fragment_says_its_items() {
        let masks = json!({"masks": {"m1": {"name": "fragment_4_1", "state": "queued", "covers": [4, 5, 7]}, "m2": {"name": "fragment_9_1", "state": "queued"}}});
        assert_eq!(items_of_fragment(&masks, "fragment_4_1", Some(4)), json!([4, 5, 7]));
        assert_eq!(items_of_fragment(&masks, "fragment_9_1", Some(9)), json!([9]));
        assert_eq!(items_of_fragment(&Value::Null, "fragment_2_1", Some(2)), json!([2]));
    }

    #[test]
    fn the_helpers_wait_and_review_in_one_call() {
        assert!(V_SH.contains("vlama()") && V_SH.contains("vfollow()") && V_SH.contains("wait=80") && V_SH.contains("vstat() { if [ -n \"${1:-}\" ]; then vget status \"n=$1\""));
        // one summary per vrun, a name not needed, a file's place said
        assert!(V_SH.contains("echo \"$2\" > .vsummed") && V_SH.contains("vrun already printed") && V_SH.contains(".vlast") && V_SH.contains("echo \"saved "));
            }

    #[test]
    fn the_page_link_carries_both_ways_or_the_one_asked() {
        let q = Q { p: "o".into(), ch: "t01".into(), pg: "p001".into(), ..Default::default() };
        let g = |m: &str| page_guide("https://x/agent/v1", &q, "es", false, m, "", Some((1497, 2141)));
        let (both, fast, quality) = (g(""), g("rapido"), g("calidad"));
        // (no mode said: Fast alone, Maximum quality a line away)
        assert!(both.contains("## Fast") && !both.contains("## Maximum quality") && both.contains("&modo=calidad"));
        assert!(fast.contains("## Fast") && !fast.contains("## Maximum quality"));
        assert!(!quality.contains("## Fast") && quality.contains("## Maximum quality") && !quality.contains("Two ways"));
        assert_eq!(g("rápido"), fast);
        // Manga LaMa: both ways wait for it, then look; nobody can: said (QP4 yeo p001 stopped "pendiente")
        assert!(quality.contains("vlama rev") && quality.contains("**Final check**, on the landed clean") && !quality.contains("never wait"));
        assert!(fast.contains("Fast step 2") && fast.contains("vlama rev") && fast.contains("is not finished") && fast.contains("tell your person so at once"), "{fast}");
        assert_eq!(g("otro"), both);
        // the quality loop: the scene first, every item up close, a stop rule; both: the rules and the reply
        assert!(quality.contains("Review every item") && quality.contains("After «ronda 10 de 10», stop"));
        // one coordinate space, said up front: the raw's own size, `w=` the picture's long side, and what to do per answer
        assert!(quality.contains("The raw is 1497 × 2141 px") && quality.contains("the picture's LONG side") && quality.contains("## Fixes"));
        let unknown = page_guide("https://x/agent/v1", &q, "es", false, "", "", None);
        assert!(!unknown.contains("{RAWSIZE}") && unknown.contains("`raw_size` (in `GET page`)"));
        for x in [&fast, &quality] {
            assert!(x.contains("## Translating") && x.contains("## Your reply, per page") && x.contains("page_auto"));
        }
    }

    #[test]
    fn page_auto_is_said_and_its_picture_is_a_url() {
        let q = HashMap::new();
        let call = |n: &str| json!({"calls": [{"name": n, "input": {"items": [{"n": 1, "text": "HOLA"}]}}]});
        assert!(describe("POST", "/tools", &q, &call("page_auto")).0.starts_with("Hace la página entera"));
        let mut r = json!([{"name": "page_auto", "ok": true, "result": {"verdict": "bueno", "image": "aGVsbG8="}}, {"name": "x", "ok": true, "result": null}]);
        for x in r.as_array_mut().unwrap() {
            picture_url(&mut x["result"], "https://x/agent/v1", &pg(), &tok("tid"));
        }
        assert!(r[0]["result"]["image"].is_null() && r[0]["result"]["image_url"].as_str().unwrap().starts_with("https://x/agent/v1/picture?p=a&ch=t01&pg=p001&id="));
        assert!(r[1]["result"].is_null());
    }

    #[test]
    fn detect_says_the_role_letter_items_takes() {
        let v = json!({"items": [{"n": 1, "kind": "balloon", "text_box": [1, 2, 3, 4], "box": [0, 0, 9, 9], "text": "NO!", "sure": true,
            "font_hint": {"family": "New Wild Words", "role": "shout", "role_font": true}}]});
        assert!(items_brief(&v, &[]).contains(r#""role":"shout""#), "{}", items_brief(&v, &[]));
        let tags = crate::script::tags(std::path::Path::new("/no/such/work"));
        let shout = tags.iter().find(|t| t.role == "shout").unwrap().name.clone();
        assert!(items_brief(&v, &tags).contains(&format!(r#""tag":"{shout}""#)), "{}", items_brief(&v, &tags));
    }

    #[test]
    fn the_rules_in_short() {
        let y = "obra:\n  idiomas: [es, en]\n  idioma_original: en\n  idioma_base: es\nestilo:\n  es:\n    - 'risa: JA JA'\n  en:\n    - 'laugh: HA HA'\n\
                 glosario:\n  - original: RACE\n    traduccion: {es: CARRERA, en: RACE}\n";
        let mut tags = crate::script::tags(std::path::Path::new("/nonexistent"));
        tags[0].font = "1. Diálogos/NewWildWordsRoman.TTF".into();
        let b = rules_brief(y, "es", &tags);
        assert!(b.contains("Base language: es"), "{b}");
        assert!(b.contains("dialogue: NewWildWordsRoman.TTF") && b.contains("from the work's tags"), "{b}");
        assert!(b.contains("risa: JA JA") && !b.contains("HA HA"), "{b}");
        assert!(b.contains("\"H…\" stays \"H…\""), "a breath rule is for whole breaths: {b}");
        assert!(b.contains("RACE = CARRERA"), "{b}");
        assert!(rules_brief("", "es", &tags).contains("es"));
    }

    #[test]
    fn every_change_answers_the_same_shape() {
        // a JSON tool, a "done: {…}" one with words after, words only, a failure, a Capishot command's object
        let raw = json!([
            {"name": "clean_items", "ok": true, "result": "{\"summary\": \"2 ok\", \"items\": [{\"n\": 1}]}"},
            {"name": "edit_text", "ok": true, "result": "done: {\"name\": \"fragment_3_1\", \"size\": 24.0} CHECK fragment_3_1: off-centre"},
            {"name": "erase", "ok": true, "result": "erased: clean/fragment_8_1 (done now)"},
            {"name": "add_text", "ok": false, "result": "lang must be one of ['es']"},
            {"command": "layer.select", "ok": true, "result": {"layer": 7}},
            {"name": "remove_clean", "ok": true, "result": "nothing changed: use {\"n\": 3}"}]);
        let got = shape_results(&raw);
        for r in &got {
            let keys: Vec<&String> = r.as_object().unwrap().keys().collect();
            assert_eq!(keys, ["name", "ok", "said", "result"], "{r}");
            assert!(r["result"].is_object() || r["result"].is_null(), "{r}");
        }
        assert_eq!((got[0]["said"].as_str(), got[0]["result"]["items"][0]["n"].as_u64()), (Some("2 ok"), Some(1)));
        assert_eq!(got[1]["result"]["size"], json!(24.0));
        assert_eq!(got[1]["said"], "done. CHECK fragment_3_1: off-centre");
        assert_eq!((got[2]["said"].as_str(), got[2]["result"].is_null()), (Some("erased: clean/fragment_8_1 (done now)"), true));
        assert_eq!((got[3]["ok"].as_bool(), got[3]["said"].as_str()), (Some(false), Some("lang must be one of ['es']")));
        assert_eq!((got[4]["name"].as_str(), got[4]["result"]["layer"].as_u64()), (Some("layer.select"), Some(7)));
        assert!(got[5]["result"].is_null(), "words quoting JSON stay words");
        assert!(shape_results(&Value::Null).is_empty());
        let (st, Json(v)) = still_running(41);
        assert_eq!((st, v["job"]["id"].as_u64(), v["results"].as_array().map(Vec::len)), (StatusCode::ACCEPTED, Some(41), Some(0)));
    }

    #[test]
    fn the_look_urls_change_with_the_page() {
        let root = std::env::temp_dir().join(format!("capikoma-looks-{}", std::process::id()));
        let page = Page { project: "mi obra".into(), chapter: "t01".into(), page: "p001".into(), dir: root.join("mi obra") };
        let l = looks("https://x/agent/v1", &tok("tid"), &page, "es");
        assert!(l["clean"].as_str().unwrap().starts_with("https://x/agent/v1/compare?p=mi%20obra&ch=t01&pg=p001&v="), "{l}");
        assert!(l["es"].as_str().unwrap().contains("&view=es&w=1500&t=tid&exp=") && !l["es"].as_str().unwrap().contains("k="));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn detect_in_short() {
        let v = json!({"items": [
            {"n": 3, "kind": "balloon", "text_box": [1, 2, 3, 4], "box": [0, 0, 9, 9], "text": "HI", "hint": {"letter_height": 21.0}, "sure": true, "cleaned": [], "texts": {}},
            {"n": 7, "kind": "on_art", "text_box": [5, 5, 8, 8], "box": [5, 5, 8, 8], "text": "[?]", "sure": false, "sfx": true, "cleaned": ["fragment_7_1"]}],
            "rejected": [{"n": 4}]});
        let b = items_brief(&v, &[]);
        assert!(b.starts_with("2 items"));
        let v2 = json!({"items": [
            {"n": 1, "kind": "balloon", "text_box": [1, 2, 3, 4], "box": [0, 0, 9, 9], "text": "DAMN!", "sure": true,
             "font_hint": {"family": "VTC Mod Utopia", "face": "Regular", "hscale": 92, "role_font": false, "why": "condensed"}},
            {"n": 2, "kind": "balloon", "text_box": [1, 2, 3, 4], "box": [0, 0, 9, 9], "text": "HI", "sure": true,
             "font_hint": {"family": "New Wild Words", "face": "", "role_font": true, "why": "the work's font for its role"}}]});
        let b2 = items_brief(&v2, &[]);
        assert!(b2.contains(r#""font":{"family":"VTC Mod Utopia","hscale":92,"why":"condensed"}"#), "{b2}");
        assert!(b2.contains(r#""font":{"family":"New Wild Words"}"#), "{b2}");
        assert!(b.contains(r#"{"n":3,"kind":"balloon","text_box":[1,2,3,4],"box":[0,0,9,9],"text":"HI","lh":21.0}"#), "{b}");
        assert!(b.contains(r#""sfx":true"#) && b.contains(r#""sure":false"#) && b.contains("fragment_7_1"));
        assert!(b.contains("Rejected (not lettering): 4."));
        let u = items_brief(&json!({"items": [{"n": 1, "kind": "balloon", "text_box": [1, 2, 3, 4], "box": [0, 0, 9, 9], "text": "HAVE SEX\nWEHL HLIM! THEY'RE OK, DON'T"}]}), &[]);
        assert!(u.contains(r#""unsure_words":["wehl","hlim"]"#), "{u}");
        let l = items_brief(&json!({"items": [{"n": 11, "kind": "balloon", "text_box": [1, 2, 3, 4], "box": [0, 0, 9, 9], "text": "", "sure": false, "lettering": true}]}), &[]);
        assert!(l.contains(r#""sure":false,"lettering":true"#), "{l}");
        let d = items_brief(&json!({"items": [], "dropped": [{"text_box": [1, 2, 300, 400], "why": "read twice"}]}), &[]);
        assert!(d.contains("Dropped by detect: a false box at [1,2,300,400] (read twice)"), "{d}");
    }

    // ---- the door, through the real router

    use axum::body::Body;
    use axum::http::{Method, Request};
    use tower::ServiceExt;

    struct World {
        app: Arc<App>,
        dir: std::path::PathBuf,
    }

    /// A server with accounts, a work `a` in scan 12 and `b` in 13, made before any token.
    fn world(tag: &str) -> World {
        let dir = std::env::temp_dir().join(format!("capikoma-gate-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = Arc::new(crate::config::Config { root: dir.clone(), base_path: String::new(), release_manifest: "http://127.0.0.1:9/latest.json".into(), ..Default::default() });
        std::fs::create_dir_all(cfg.state_dir()).unwrap();
        let (events, _) = tokio::sync::broadcast::channel(64);
        let queue = crate::jobs::Queue::new(cfg.clone(), events.clone());
        let warm = crate::warm::Warmer::new(cfg.clone(), queue.clone());
        let app = Arc::new(App {
            cfg: cfg.clone(), store: Arc::new(crate::store::Store::new(dir.clone())), queue, warm, fontfind: crate::fontfind::FontFind::new(cfg.clone()), events, token: String::new(),
            accounts: Arc::new(crate::accounts::Accounts::here()), credits: Arc::new(crate::credits::Credits::here()),
            gpu: Arc::new(crate::gpu::Gpu::new(&cfg.state_dir())), agent_tokens: Arc::new(Tokens::here(Default::default())),
            landing: Arc::new(crate::landing::Landing::new(&cfg.release_manifest)),
            telemetry: Arc::new(crate::telemetry::Telemetry::new(&cfg.state_dir())),
            capibara: Arc::new(crate::capibara::Capibara::new(&cfg.root, &cfg.state_dir(), crate::groups::Groups::here_only(), crate::capibara::Links::here_only())),
            bucket: None,
            publish: Default::default(),
        });
        for w in ["a", "b"] {
            std::fs::create_dir_all(dir.join(w).join("raw").join("t01")).unwrap();
            std::fs::write(dir.join(w).join("rules.yaml"), "obra:\n  idiomas: [es]\n  idioma_base: es\n").unwrap();
        }
        crate::capibara::testing::close_server(&dir);
        crate::capibara::testing::put_work_in(&app, "a", SCAN_A);
        crate::capibara::testing::put_work_in(&app, "b", SCAN_B);
        World { app, dir }
    }

    const SCAN_A: i64 = 12;
    const SCAN_B: i64 = 13;

    /// A Capibara id of the address given (different addresses, different ids).
    fn id_of(email: &str) -> i64 {
        email.bytes().fold(7i64, |h, b| (h * 131 + i64::from(b)) % 1_000_003)
    }

    impl World {
        /// Someone with the scans of both works.
        fn session(&self, email: &str) -> crate::capibara::testing::Person {
            use crate::capibara::testing::{person, scan};
            person(&self.app, id_of(email), email, vec![scan(SCAN_A), scan(SCAN_B)])
        }

        /// Someone with the scans of `works` (all of them when none is said).
        fn member(&self, email: &str, works: Option<Vec<String>>) -> crate::capibara::testing::Person {
            use crate::capibara::testing::{person, scan};
            let scans = works.map_or_else(|| vec![scan(SCAN_A), scan(SCAN_B)], |l| l.iter().map(|w| scan(if w == "b" { SCAN_B } else { SCAN_A })).collect());
            person(&self.app, id_of(email), email, scans)
        }

        /// A token as made by an owner's password.
        fn token(&self, works: &[&str], l: &[Perm]) -> (Token, String) {
            let sc = Scope { projects: works.iter().map(|x| x.to_string()).collect(), perms: l.to_vec(), ..Default::default() };
            self.app.agent_tokens.create("Claude", sc, Maker { name: "human", user: None }).unwrap()
        }

        async fn ask(&self, m: Method, uri: &str, bearer: Option<&str>, cookie: Option<&str>, body: Value) -> (StatusCode, Value) {
            let mut b = Request::builder().method(m).uri(uri).header(header::CONTENT_TYPE, "application/json");
            if let Some(t) = bearer {
                b = b.header(header::AUTHORIZATION, format!("Bearer {t}"));
            }
            if let Some(c) = cookie {
                b = b.header(header::COOKIE, format!("vs_session={c}"));
            }
            let res = crate::api::router(self.app.clone()).oneshot(b.body(Body::from(body.to_string())).unwrap()).await.unwrap();
            let st = res.status();
            let bytes = axum::body::to_bytes(res.into_body(), 32 << 20).await.unwrap();
            (st, serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({"text": String::from_utf8_lossy(&bytes)})))
        }

        async fn get(&self, uri: &str, bearer: &str) -> (StatusCode, Value) {
            self.ask(Method::GET, uri, Some(bearer), None, Value::Null).await
        }

        async fn post(&self, uri: &str, bearer: &str, body: Value) -> (StatusCode, Value) {
            self.ask(Method::POST, uri, Some(bearer), None, body).await
        }
    }

    impl Drop for World {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn said(v: &Value) -> String {
        v["error"].as_str().unwrap_or_default().to_string()
    }

    #[tokio::test]
    async fn a_fragment_has_one_word() {
        let w = world("frag");
        let (page, _rx) = on_a_page(&w);
        let cap = page.dir.join(".capikoma");
        let pend = cap.join("pending").join(&page.chapter);
        std::fs::create_dir_all(&pend).unwrap();
        std::fs::write(pend.join(format!("{}.json", page.page)), json!([{"name": "fragment_1_1", "box": [0, 0, 9, 9]}, {"name": "fragment_2_1", "box": [0, 0, 9, 9]}]).to_string()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let got = cap.join("work").join("redraw").join(&page.chapter).join(&page.page);
        std::fs::create_dir_all(&got).unwrap();
        std::fs::write(got.join("fragment_2_1.png"), b"x").unwrap();
        let log = cap.join("lama").join(&page.chapter);
        std::fs::create_dir_all(&log).unwrap();
        std::fs::write(log.join(format!("{}.json", page.page)), json!([{"name": "fragment_3_1", "at": 1}, {"name": "fragment_4_1", "at": 2, "empty": true}, {"name": "fragment_1_1", "at": 3}]).to_string()).unwrap();
        let s = fragment_states(&w.app, &page);
        let of = |n: u64| s.iter().find(|f| f["n"] == n).map(|f| f["state"].as_str().unwrap().to_string());
        assert_eq!(of(1).as_deref(), Some("queued"), "queued again: what it is now");
        assert_eq!(of(2).as_deref(), Some("arrived"));
        assert_eq!(of(3).as_deref(), Some("in the PSD"));
        assert_eq!(of(4).as_deref(), Some("nothing changed"));
        let mut v = json!({"verdict": "pendiente", "landed": [1, 3]});
        fragments_in(&w.app, &page, &mut v);
        assert_eq!(v["landed"], json!([3]), "nothing waiting is said landed");
    }

    #[tokio::test]
    async fn a_capibot_token_opens_only_its_work_and_chapter_and_none_of_the_apps_routes() {
        let w = world("capibot");
        std::fs::create_dir_all(w.dir.join("a").join("raw").join("t02")).unwrap();
        let sc = Scope { projects: vec!["a".into()], perms: perms::LETRISTA.to_vec(), capibot: 7, chapter: "t01".into(), days: 1, ..Default::default() };
        let (t, plain) = w.app.agent_tokens.create(crate::capibot::NAME, sc, Maker { name: "human", user: None }).unwrap();
        assert_eq!(w.get("/agent/v1/pages?p=a&ch=t01", &plain).await.0, StatusCode::OK, "its own chapter");
        let (st, v) = w.get("/agent/v1/pages?p=a&ch=t02", &plain).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("only the chapter t01"), "{st} {v}");
        let (st, v) = w.get("/agent/v1/pages?p=b&ch=t01", &plain).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("does not open the work"), "{st} {v}");
        // (an agent token is never a session of the app)
        for path in ["/api/projects", "/api/capibot?p=a", "/api/agent-tokens", "/api/billing?scan=12"] {
            let st = w.get(path, &plain).await.0;
            assert!(st == StatusCode::UNAUTHORIZED || st == StatusCode::FORBIDDEN, "{path}: {st}");
        }
        // a question asked through the API is shown on its page's live list
        let (st, v) = w.post("/agent/v1/preguntar?p=a&ch=t01&pg=p001", &plain, json!({"question": "¿Uso Relleno generativo?", "options": ["Sí", "No"], "cautious": 1})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert!(ask::on("a/t01/p001", now_ms()).iter().any(|a| a.id == v["id"].as_u64().unwrap() && a.agent == t.id));
        // its run ends: revoked, and its next call is refused saying so
        w.app.agent_tokens.revoke(&t.id, None).unwrap();
        assert_eq!(w.get("/agent/v1/pages?p=a&ch=t01", &plain).await.0, StatusCode::UNAUTHORIZED);
        ask::drop_of(&t.id);
    }

    #[tokio::test]
    async fn relleno_generativo_approving_and_the_rules_wait_for_the_persons_yes_used_once() {
        let w = world("yes");
        let (t, plain) = w.token(&["a"], &[Perm::Read, Perm::Texts, Perm::Clean, Perm::Spend]);
        let page = "?p=a&ch=t01&pg=p001";
        // (no yes: refused before anything runs or is charged, saying how to ask)
        let (st, v) = w.post(&format!("/agent/v1/approve{page}"), &plain, json!({})).await;
        assert!(st == StatusCode::PRECONDITION_REQUIRED && said(&v).contains("preguntar"), "{st} {v}");
        let (st, v) = w.ask(Method::PUT, "/agent/v1/rules?p=a", Some(&plain), None, json!({"changes": []})).await;
        assert!(st == StatusCode::PRECONDITION_REQUIRED && said(&v).contains("preguntar"), "{st} {v}");
        if w.app.cfg.paid_ai {
            let (st, v) = w.post(&format!("/agent/v1/genfill{page}"), &plain, json!({"box": [0, 0, 300, 300]})).await;
            assert!(st == StatusCode::PRECONDITION_REQUIRED && said(&v).contains("last resort"), "{st} {v}");
        }
        // asked, not answered yet: still no
        let (_, q) = w.post(&format!("/agent/v1/preguntar{page}"), &plain, json!({"question": "¿Apruebo los textos de p001?", "options": ["Sí", "No"], "cautious": 1})).await;
        let id = q["id"].as_u64().unwrap();
        let (st, v) = w.post(&format!("/agent/v1/approve{page}"), &plain, json!({"ask": id})).await;
        assert!(st == StatusCode::PRECONDITION_REQUIRED && said(&v).contains("no answer"), "{st} {v}");
        // the person says yes: approved, as the app's Aprobar; the same yes twice is refused
        ask::answer(id, 0, "ana", |_| true, now_ms()).unwrap();
        let (st, v) = w.post(&format!("/agent/v1/approve{page}"), &plain, json!({"ask": id})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["approved"], "es");
        let (st, v) = w.post(&format!("/agent/v1/approve{page}"), &plain, json!({"ask": id})).await;
        assert!(st == StatusCode::PRECONDITION_REQUIRED && said(&v).contains("already used"), "{st} {v}");
        ask::drop_of(&t.id);
    }

    /// A volume of `n` pages in work `a`, chapter `vol`, named like VIZ's; each page with a PSD, a cache file and a note.
    fn volume(w: &World, n: usize) -> Vec<String> {
        let names: Vec<String> = (0..n).map(|i| format!("Fire Punch - (v01) - p{i:03} [dig] [VIZ Media]")).collect();
        for d in ["raw/vol", "pages/vol", ".capikoma/mask/vol"] {
            std::fs::create_dir_all(w.dir.join("a").join(d)).unwrap();
        }
        for x in &names {
            std::fs::write(w.dir.join("a/raw/vol").join(format!("{x}.jpg")), b"jpg").unwrap();
            std::fs::write(w.dir.join("a/pages/vol").join(format!("{x}.psd")), b"psd").unwrap();
            std::fs::write(w.dir.join("a/.capikoma/mask/vol").join(format!("{x}.json")), b"{}").unwrap();
        }
        w.app.store.set_review("a", "vol", &names[n / 2], "es", Some(crate::store::Review::Approved)).unwrap();
        names
    }

    #[tokio::test]
    async fn a_volume_split_into_its_chapters_with_every_file_and_approval() {
        let w = world("split");
        let names = volume(&w, 12);
        let (_, t) = w.token(&["a"], &[Perm::Read, Perm::Texts, Perm::Delete]);
        let body = json!({"chapters": [{"name": "c001", "from": "p002", "to": "p006"}, {"name": "c002", "from": "#8", "to": "p011"}], "trash": ["p000", "p001"]});
        let (st, v) = w.post("/agent/v1/chapter/split?p=a&ch=vol", &t, body).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!((v["trashed"].as_u64(), v["left"].as_u64()), (Some(2), Some(0)), "{v}");
        let a = w.dir.join("a");
        assert_eq!(library::list_pages(&a, "c001"), names[2..=6].to_vec());
        assert_eq!(library::list_pages(&a, "c002"), names[7..=11].to_vec());
        assert!(library::list_pages(&a, "vol").is_empty());
        assert!(a.join("pages/c001").join(format!("{}.psd", names[6])).exists() && a.join(".capikoma/mask/c002").join(format!("{}.json", names[9])).exists());
        assert!(!a.join("raw/vol").join(format!("{}.jpg", names[0])).exists(), "the cover went to the trash");
        assert!(w.app.store.reviews("a", "c001").contains_key(&names[6]), "its approval went with it");
        assert!(w.app.store.reviews("a", "vol").is_empty());
        // (a wrong part: nothing moves)
        let (st, v) = w.post("/agent/v1/chapter/split?p=a&ch=c001", &t, json!({"chapters": [{"name": "x", "from": "p002", "to": "p003"}, {"name": "y", "from": "p099", "to": "p100"}]})).await;
        assert_eq!(st, StatusCode::NOT_FOUND, "{v}");
        assert_eq!(library::list_pages(&a, "c001").len(), 5);
    }

    #[tokio::test]
    async fn a_page_moves_to_another_chapter_and_short_names_find_pages() {
        let w = world("move");
        let names = volume(&w, 4);
        let (_, t) = w.token(&["a"], &[Perm::Read, Perm::Texts]);
        let (st, v) = w.post("/agent/v1/page/move?p=a&ch=vol&pg=p003", &t, json!({"to": "c009"})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(library::list_pages(&w.dir.join("a"), "c009"), vec![names[3].clone()]);
        // (`p001`, `1` and `#2` name the same page; a piece two pages share is said)
        for pg in ["p001", "1", "%232"] {
            let (st, v) = w.get(&format!("/agent/v1/page?p=a&ch=vol&pg={pg}"), &t).await;
            assert!(st != StatusCode::NOT_FOUND, "{pg}: {st} {v}");
        }
        let (st, v) = w.get("/agent/v1/page?p=a&ch=vol&pg=viz", &t).await;
        assert_eq!(st, StatusCode::NOT_FOUND, "{v}");
        assert!(said(&v).contains("could be 3 pages"), "{v}");
        // (no Borrar: no delete)
        let (st, _) = w.post("/agent/v1/page/delete?p=a&ch=vol&pg=p000", &t, json!({})).await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        let (_, del) = w.token(&["a"], &[Perm::Read, Perm::Delete]);
        let (st, v) = w.post("/agent/v1/page/delete?p=a&ch=vol&pg=p000", &del, json!({})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(library::list_pages(&w.dir.join("a"), "vol"), names[1..=2].to_vec());
    }

    #[test]
    fn a_chapters_title_is_read_from_a_pages_words() {
        assert_eq!(chapter_title_in("CHAPTER 3\nThe Fire"), Some(3));
        assert_eq!(chapter_title_in("Capítulo 12: El regreso"), Some(12));
        assert_eq!(chapter_title_in("第7話"), Some(7));
        assert_eq!(chapter_title_in("I read every chapter of it"), None);
    }

    #[tokio::test]
    async fn a_skipped_page_stays_out_of_the_chapters_flows_and_a_split_is_suggested() {
        let w = world("skip");
        let names = volume(&w, 9);
        let (_, t) = w.token(&["a"], &[Perm::Read, Perm::Texts]);
        let (st, v) = w.post("/agent/v1/page/skip?p=a&ch=vol&pg=p000", &t, json!({})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let q = Q { p: "a".into(), ch: "vol".into(), ..Default::default() };
        assert_eq!(chapter::chapter_pages(&w.app, &q).ok(), Some(names[1..].to_vec()));
        let (_, v) = w.get("/agent/v1/pages?p=a&ch=vol", &t).await;
        assert!(v["pages"][0]["skipped"].is_string() && v["pages"][1]["skipped"].is_null(), "{v}");
        let (_, v) = w.post("/agent/v1/page/skip?p=a&ch=vol&pg=p000", &t, json!({"skip": false})).await;
        assert_eq!(v["chapter_skips"], json!([]));
        // (title pages read: chapters 1 and 2 start at p002 and p006)
        let det = w.dir.join("a/.capikoma/detect/vol");
        std::fs::create_dir_all(&det).unwrap();
        for (i, words) in [(2, "CHAPTER 1"), (6, "CHAPTER 2"), (3, "I said so in chapter 9, twice")] {
            let items = if i == 3 { json!([{"text": words}, {"text": "a"}, {"text": "b"}, {"text": "c"}, {"text": "d"}, {"text": "e"}, {"text": "f"}]) } else { json!([{"text": words}]) };
            std::fs::write(det.join(format!("{}.json", names[i])), json!({"items": items}).to_string()).unwrap();
        }
        let (st, v) = w.get("/agent/v1/chapter/split?p=a&ch=vol", &t).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["chapters"], json!([{"name": "c001", "from": names[2], "to": names[5], "pages": 4}, {"name": "c002", "from": names[6], "to": names[8], "pages": 3}]), "{v}");
        assert_eq!(v["before_the_first"], json!([names[0], names[1]]));
    }

    #[tokio::test]
    async fn every_route_is_found_by_discovery_with_how_to_call_it() {
        let missing: Vec<String> = route_docs("").iter().filter(|r| r["calls"].as_array().is_none_or(Vec::is_empty)).map(|r| r["path"].to_string()).collect();
        assert!(missing.is_empty(), "routes with no row in agentapi.md: {missing:?}");
        let w = world("discover");
        let (st, v) = w.ask(Method::GET, "/agent/v1/routes?q=split", None, None, json!({})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["routes"][0]["path"], "/chapter/split", "{v}");
        let (st, v) = w.ask(Method::GET, "/agent/v1/chapter/splitt", None, None, json!({})).await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert!(v["near"].as_array().unwrap().iter().any(|r| r["path"] == "/chapter/split"), "{v}");
    }

    #[tokio::test]
    async fn every_route_of_the_router_has_its_permission_in_the_table() {
        let w = world("routes");
        let (_, plain) = w.token(&["a"], &[Perm::Read]);
        let mut walked = 0;
        for (path, table, methods) in routes() {
            let uri = format!("{}?p=a&ch=t01&pg=p001", path.replace("{id}", "1").replace("{*rest}", "x/y"));
            // (the route alone, with no door: what it really mounts against what the table says; no token, so nothing runs)
            let bare = Router::new().route(path, methods).with_state(w.app.clone());
            for m in [Method::GET, Method::POST, Method::PUT, Method::PATCH, Method::DELETE] {
                let req = Request::builder().method(m.clone()).uri(&uri).header(header::CONTENT_TYPE, "application/json").body(Body::from("{}")).unwrap();
                let mounted = bare.clone().oneshot(req).await.unwrap().status() != StatusCode::METHOD_NOT_ALLOWED;
                let listed = table.iter().any(|(n, _)| *n == m.as_str());
                assert_eq!(mounted, listed, "{m} {path}: mounted and in the table must agree");
                // (and through the real door: a method it doesn't have is refused as one)
                let (st, v) = w.ask(m.clone(), &uri, Some(&plain), None, json!({})).await;
                assert_eq!(st == StatusCode::METHOD_NOT_ALLOWED, !listed, "{m} {path}: {st} {v}");
                walked += 1;
            }
        }
        assert!(walked >= 100, "{walked}");
        // nothing else mounts a route of the API
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for f in std::fs::read_dir(src).unwrap().flatten() {
            let text = std::fs::read_to_string(f.path()).unwrap_or_default();
            if f.file_name() != "agentapi.rs" {
                assert!(!text.contains(".route(\"/agent/"), "{:?} mounts a route of the agent API outside its table", f.file_name());
            }
        }
    }

    #[tokio::test]
    async fn a_token_reaches_only_its_persons_scans_by_any_route() {
        let w = world("scans");
        // (Ana works in scan 12 only; her token opens "every work": every one of hers)
        let ana = w.member("ana@x.test", Some(vec!["a".into()]));
        let sc = Scope { projects: vec!["*".into()], perms: perms::ALL.to_vec(), ..Default::default() };
        let (_, plain) = w.app.agent_tokens.create("Claude de Ana", sc, Maker { name: "ana@x.test", user: Some(ana.user.id) }).unwrap();
        let (mut refused, mut open) = (0, 0);
        for (path, table, _) in routes() {
            for (method, need) in table {
                let uri = format!("{}?p=b&ch=t01&pg=p001&do=check", path.replace("{id}", "1").replace("{*rest}", "x/y"));
                let m: Method = method.parse().unwrap();
                let (st, v) = w.ask(m, &uri, Some(&plain), None, json!({"calls": [], "ops": [], "commands": [], "pages": {}, "tool": "review"})).await;
                if *need == Need::Open {
                    // (the skills and what answers an unknown address: nothing of a work in them)
                    open += 1;
                    continue;
                }
                assert_eq!(st, StatusCode::FORBIDDEN, "{method} {path}: {v}");
                assert!(said(&v).contains("can no longer open the work «b»") || said(&v).contains("does not open the work «b»"), "{method} {path}: {v}");
                refused += 1;
            }
        }
        assert!(refused >= 45 && open >= 4, "{refused} refused, {open} open");
        // (and the work that is hers answers)
        let (st, v) = w.get("/agent/v1/chapters?p=a", &plain).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let (_, v) = w.get("/agent/v1/projects", &plain).await;
        assert!(v.to_string().contains("\"a\"") && !v.to_string().contains("\"b\""), "only her scan's works are listed: {v}");
    }

    #[tokio::test]
    async fn a_token_without_gastar_creditos_starts_nothing_paid() {
        let w = world("nospend");
        let q = "?p=a&ch=t01&pg=p001";
        let (_, letrista) = w.token(&["a"], &perms::LETRISTA);
        let (_, all_but) = w.token(&["a"], &perms::ALL.iter().copied().filter(|p| *p != Perm::Spend).collect::<Vec<_>>());
        for plain in [&letrista, &all_but] {
            // ---- the paid steps of do=, by each of its three doors
            for act in ["find", "clean", "check", "texts", "translate", "fix"] {
                for (m, path) in [(Method::GET, "/agent/v1/do"), (Method::POST, "/agent/v1/do"), (Method::GET, "/agent/v1/")] {
                    let (st, v) = w.ask(m.clone(), &format!("{path}{q}&do={act}"), Some(plain), None, json!({})).await;
                    assert_eq!(st, StatusCode::FORBIDDEN, "{m} {path} do={act}: {v}");
                    assert!(said(&v).contains("Gastar créditos"), "do={act}: {v}");
                }
            }
            // ---- the paid edit ops, alone or among free ones
            for op in ["check", "ai_review", "highlights"] {
                for ops in [json!([{"op": op}]), json!([{"op": "text", "n": 1, "text": "hola"}, {"op": op}])] {
                    let (st, v) = w.post(&format!("/agent/v1/edit{q}"), plain, json!({"ops": ops})).await;
                    assert_eq!(st, StatusCode::FORBIDDEN, "{op}: {v}");
                    assert!(said(&v).contains("Gastar créditos"), "{op}: {v}");
                }
            }
            // (an op edit doesn't take never runs, paid or not)
            for op in ["retype", "ai_fix", "address_notes", "genclean"] {
                let (st, v) = w.post(&format!("/agent/v1/edit{q}"), plain, json!({"ops": [{"op": op}]})).await;
                assert_eq!(st, StatusCode::FORBIDDEN, "{op}: {v}");
            }
            // ---- Relleno generativo, Traducir con IA
            let (st, v) = w.post(&format!("/agent/v1/genfill{q}"), plain, json!({"box": [0, 0, 300, 300], "ask": 1})).await;
            assert!(st == StatusCode::FORBIDDEN && said(&v).contains("Gastar créditos"), "genfill: {st} {v}");
            // (a chapter's translation isn't even reached: one page at a time)
            let (st, v) = w.post("/agent/v1/chapter/translate?p=a&ch=t01", plain, json!({"pages": "all"})).await;
            assert!(st == StatusCode::CONFLICT && said(&v).contains("one page at a time"), "translate: {st} {v}");
        }
        assert!(w.app.queue.list().is_empty(), "nothing was queued");
        assert!(!w.dir.join("a/.capikoma/ai-spend.jsonl").exists(), "nothing was charged");
        // ---- every tool and chapter tool the table knows asks for no paid step: a job they make has no payer, and a job
        // with no payer can't reach a model (jobs.rs sets CAPIKOMA_UNPAID, the pipeline's unpaid.py)
        for name in ["look", "list_texts", "type_auto", "page_auto", "clean_items", "letter_items", "review", "translate_text", "fit", "undo", "resolve"] {
            let ops = json!([{"op": "agent_tools", "calls": [{"name": name, "input": {}}]}]);
            assert!(!Step::Edit(ops).paid(), "{name}");
        }
    }

    #[tokio::test]
    async fn each_permission_is_allowed_and_denied() {
        let w = world("perms");
        let q = "?p=a&ch=t01&pg=p001";
        let cases: Vec<(Perm, &str, Value)> = vec![
            (Perm::Texts, "edit", json!({"ops": [{"op": "text"}]})),
            (Perm::Texts, "tools", json!({"calls": [{"name": "letter_items", "input": {}}]})),
            (Perm::Clean, "tools", json!({"calls": [{"name": "clean_items", "input": {}}]})),
            (Perm::Clean, "edit", json!({"ops": [{"op": "erase"}]})),
            (Perm::Comment, "notes", json!({"text": "x"})),
            (Perm::Delete, "edit", json!({"ops": [{"op": "delete"}]})),
            (Perm::Capishot, "capishot", json!({"commands": [{"command": "type.setStyle"}]})),
            (Perm::Spend, "edit", json!({"ops": [{"op": "check"}]})),
        ];
        for (p, route, body) in cases {
            let (_, no) = w.token(&["a"], &[Perm::Read]);
            let (st, v) = w.post(&format!("/agent/v1/{route}{q}"), &no, body.clone()).await;
            assert_eq!(st, StatusCode::FORBIDDEN, "{route} {body}: {v}");
            assert!(said(&v).contains(p.name()) && said(&v).contains("ask the person"), "says which and to ask: {v}");
            let (_, yes) = w.token(&["a"], &[Perm::Read, p]);
            let (st, v) = w.post(&format!("/agent/v1/{route}{q}"), &yes, body.clone()).await;
            assert!(!said(&v).contains("doesn't have the permission"), "{route} {body}: {st} {v}");
        }
        // (a query string's numbers and the upscale's options, read together)
        let uri: axum::http::Uri = "/x?do=upscale&scale=4&reduce=real&tile=256&fit=h:4000&model=manga&n=3".parse().unwrap();
        let d = axum::extract::Query::<DoQ>::try_from_uri(&uri).unwrap().0;
        assert_eq!((d.scale, d.tile, d.n, d.reduce.as_str(), d.fit.as_str(), d.model.as_str()), (4, 256, Some(3), "real", "h:4000", "manga"));
        // a call asking for two says both; do=upscale; the guide's own &do=
        let (_, no) = w.token(&["a"], &[Perm::Read]);
        let (st, v) = w.post(&format!("/agent/v1/tools{q}"), &no, json!({"calls": [{"name": "page_auto", "input": {}}]})).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("Limpiar") && said(&v).contains("Escribir textos"), "{v}");
        let (st, v) = w.get(&format!("/agent/v1/do{q}&do=upscale&scale=2"), &no).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("Escalar con IA"), "{v}");
        let (st, v) = w.get(&format!("/agent/v1/{q}&do=upscale&scale=2"), &no).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("Escalar con IA"), "{v}");
        // a tool that isn't in the table doesn't run
        let (_, all) = w.token(&["a"], &perms::ALL);
        let (st, v) = w.post(&format!("/agent/v1/tools{q}"), &all, json!({"calls": [{"name": "nuke_page"}]})).await;
        assert!(st == StatusCode::BAD_REQUEST && said(&v).contains("nuke_page"), "{v}");
        // Leer: always on, the token says what it is
        let (st, v) = w.get("/agent/v1/me", &no).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["works"], json!(["a"]));
        assert!(v["said"].as_str().unwrap().contains("Leer") && v["may"][0]["id"] == "read" && v["may_not"].as_array().unwrap().iter().any(|p| p["name"] == "Borrar"), "{v}");
    }

    /// A page of work `a` with a PSD for its calls to go on, and the agent's events as they go out.
    fn on_a_page(w: &World) -> (Page, tokio::sync::broadcast::Receiver<Event>) {
        let page = Page::new(&w.app.cfg, "a", "t01", "p001").unwrap();
        std::fs::create_dir_all(page.psd().parent().unwrap()).unwrap();
        std::fs::write(page.psd(), b"8BPS").unwrap();
        (page, w.app.events.subscribe())
    }

    /// The events of one call's id until `done` says enough (within 10 s).
    async fn events_until(rx: &mut tokio::sync::broadcast::Receiver<Event>, done: impl Fn(&Value) -> bool) -> Vec<Value> {
        let mut got = vec![];
        let t = std::time::Instant::now();
        while t.elapsed().as_secs() < 10 {
            match tokio::time::timeout(std::time::Duration::from_secs(10), rx.recv()).await {
                Ok(Ok(Event::Agent { data, .. })) if data["kind"] == "call" => {
                    let end = done(&data);
                    got.push(data);
                    if end {
                        return got;
                    }
                }
                Ok(Ok(_)) | Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => {}
                _ => break,
            }
        }
        panic!("no such event in 10 s: {got:?}");
    }

    /// A chapter of pages `a/t01/p00N`, items read and each with a PSD, so nothing runs a model.
    fn a_chapter(w: &World, n: usize) -> Vec<Page> {
        (1..=n)
            .map(|i| {
                let pg = format!("p00{i}");
                std::fs::write(w.dir.join("a/raw/t01").join(format!("{pg}.png")), b"x").unwrap();
                let page = Page::new(&w.app.cfg, "a", "t01", &pg).unwrap();
                std::fs::create_dir_all(page.psd().parent().unwrap()).unwrap();
                std::fs::write(page.psd(), b"8BPS").unwrap();
                let order = page.dir.join(".capikoma/detect/t01");
                std::fs::create_dir_all(&order).unwrap();
                std::fs::write(order.join(format!("{pg}.order.json")), json!({"items": [{"n": 1, "box": [0, 0, 100, 100], "kind": "balloon", "room": {"lines": 2, "chars": 4}}]}).to_string()).unwrap();
                page
            })
            .collect()
    }

    #[tokio::test]
    async fn text_masks_made_listed_edited_and_deleted() {
        let w = world("tmasks");
        let (page, _) = on_a_page(&w);
        let q = "?p=a&ch=t01&pg=p001";
        let (_, texts) = w.token(&["a"], &[Perm::Read, Perm::Texts]);
        let (_, read) = w.token(&["a"], &[Perm::Read]);
        // ---- made: its points in the page's px, negative, on one text
        let sq = json!([[10, 10], [50, 10], [50, 50], [10, 50]]);
        let (st, v) = w.post(&format!("/agent/v1/text-masks{q}"), &texts, json!({"kind": "negative", "points": sq, "texts": ["lang_es/fragment_1_1"]})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let id = v["id"].as_str().unwrap().to_string();
        assert_eq!((v["masks"][0]["name"].as_str(), v["masks"][0]["kind"].as_str()), (Some("Máscara 1"), Some("negative")), "{v}");
        // (kept beside the PSD, and a live op on the page: the tabs and the page's session take it)
        assert_eq!(crate::textmasks::load(&page).len(), 1);
        let (_, ops) = w.app.queue.ops_since(&page.key(), 0);
        let op = ops.unwrap().into_iter().find(|o| o["kind"] == "masks").expect("the masks op");
        assert_eq!((op["layer"].as_str(), op["by"].as_str()), (Some("masks/page"), Some("agente:Claude")));
        // ---- listed, with the page's texts it can name
        let (st, v) = w.get(&format!("/agent/v1/text-masks{q}"), &read).await;
        assert!(st == StatusCode::OK && v["masks"][0]["id"] == id.as_str() && v["note"].as_str().unwrap().contains("positive"), "{v}");
        // ---- edited: renamed, positive, every text; hidden
        let (st, v) = w.ask(Method::PUT, &format!("/agent/v1/text-masks/{id}{q}"), Some(&texts), None, json!({"name": "Ventana", "kind": "positive", "texts": []})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!((v["masks"][0]["name"].as_str(), v["masks"][0]["kind"].as_str(), v["masks"][0]["texts"].as_array().map(Vec::len)), (Some("Ventana"), Some("positive"), Some(0)));
        // ---- refused: too few points, another kind, a layer that isn't a text, no Texts, one that isn't there
        for (body, why) in [
            (json!({"points": [[0, 0], [1, 1]]}), "3 to"),
            (json!({"points": sq, "kind": "sideways"}), "kind is"),
            (json!({"points": sq, "texts": ["clean/fragment_1_1"]}), "text layers"),
            (json!({"kind": "positive"}), "needs its points"),
        ] {
            let (st, v) = w.post(&format!("/agent/v1/text-masks{q}"), &texts, body).await;
            assert!(st == StatusCode::BAD_REQUEST && said(&v).contains(why), "{st} {v}");
        }
        let (st, _) = w.post(&format!("/agent/v1/text-masks{q}"), &read, json!({"points": sq})).await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        let (st, v) = w.ask(Method::DELETE, &format!("/agent/v1/text-masks/nada{q}"), Some(&texts), None, Value::Null).await;
        assert!(st == StatusCode::NOT_FOUND && said(&v).contains("GET text-masks"), "{v}");
        // ---- deleted
        let (st, v) = w.ask(Method::DELETE, &format!("/agent/v1/text-masks/{id}{q}"), Some(&texts), None, Value::Null).await;
        assert!(st == StatusCode::OK && v["masks"].as_array().unwrap().is_empty(), "{v}");
        assert!(crate::textmasks::load(&page).is_empty());
    }

    #[tokio::test]
    async fn chapter_tools_ask_what_the_tool_asks_on_a_page() {
        let w = world("chperm");
        a_chapter(&w, 1);
        let q = "?p=a&ch=t01";
        let (_, read) = w.token(&["a"], &[Perm::Read]);
        let (_, texts) = w.token(&["a"], &[Perm::Read, Perm::Texts]);
        let (_, clean) = w.token(&["a"], &[Perm::Read, Perm::Clean]);
        let (st, v) = w.post(&format!("/agent/v1/chapter/tools{q}"), &read, json!({"tool": "type_auto"})).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("Escribir textos"), "{v}");
        let (st, v) = w.post(&format!("/agent/v1/chapter/tools{q}"), &texts, json!({"tool": "page_auto"})).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("Limpiar"), "{v}");
        let (st, v) = w.post(&format!("/agent/v1/chapter/tools{q}"), &clean, json!({"tool": "type_auto"})).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("Escribir textos"), "{v}");
        // (a fix is a page's own call: nothing else runs on a chapter)
        let (st, v) = w.post(&format!("/agent/v1/chapter/tools{q}"), &texts, json!({"tool": "edit_text"})).await;
        assert!(st == StatusCode::BAD_REQUEST && said(&v).contains("a page's own call"), "{v}");
        let (st, v) = w.ask(Method::PUT, &format!("/agent/v1/chapter/script{q}"), Some(&read), None, json!({"pages": {"p001": "x"}})).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("Escribir textos"), "{v}");
        let (_, other) = w.token(&["b"], &perms::ALL);
        let (st, _) = w.get(&format!("/agent/v1/chapter/wait{q}"), &other).await;
        assert_eq!(st, StatusCode::FORBIDDEN, "another work's token");
    }


    /// An agent's write never wipes a guion: one that would remove entries is refused unless it says `replace`, and a
    /// replace keeps the guion before with the page's versions; entries change one by one with `script/entries`.
    #[tokio::test]
    async fn an_agents_write_never_wipes_the_guion() {
        let w = world("chkeep");
        let pages = a_chapter(&w, 1);
        let p = &pages[0];
        let (_, plain) = w.token(&["a"], &[Perm::Read, Perm::Texts]);
        let q = "?p=a&ch=t01";
        let four = "TEXTO: UNO\n\nTEXTO: DOS\n\nGRITO: ¡TRES!\n\nTEXTO: CUATRO";
        // (a person's guion, its first entry pinned)
        let person = crate::projectcfg::ScriptBody { text: Some(four.into()), pins: Some(vec![Some(1), None, None, None]), ..Default::default() };
        assert!(crate::projectcfg::script_write(&w.app, p, "es", person, "u:luis").is_ok());
        let pg = "&pg=p001";
        // (Capibot's hy3 write: one entry for the page, the rest gone; a whole chapter's write is refused, one page at a time)
        let (st, _) = w.ask(Method::PUT, &format!("/agent/v1/chapter/script{q}"), Some(&plain), None, json!({"pages": {"p001": {"text": "TEXTO: DOS, BIEN"}}})).await;
        assert_eq!(st, StatusCode::CONFLICT);
        let (st, v) = w.ask(Method::PUT, &format!("/agent/v1/script{q}{pg}"), Some(&plain), None, json!({"text": "TEXTO: DOS, BIEN"})).await;
        assert_eq!(st, StatusCode::CONFLICT, "{v}");
        let e = said(&v);
        assert!(e.contains("UNO") && e.contains("u:luis") && e.contains("script/entries"), "{v}");
        assert_eq!(crate::script::load(p, "es").text, four, "nothing written");
        let (st, v) = w.ask(Method::PUT, &format!("/agent/v1/script{q}{pg}"), Some(&plain), None, json!({"text": "TEXTO: UNO"})).await;
        assert_eq!(st, StatusCode::CONFLICT, "{v}");
        // (the same words again, in full: nothing goes, it's written)
        let (st, v) = w.ask(Method::PUT, &format!("/agent/v1/script{q}{pg}"), Some(&plain), None, json!({"text": four.replace("DOS", "DOS, YA")})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(crate::script::load(p, "es").entries.len(), 4);
        // (entry by entry: set, add by its item, remove one; the pin of the first stays)
        let ops = json!({"ops": [{"op": "set", "entry": 2, "text": "DOS\nOTRA VEZ"}, {"op": "set", "item": 1, "tag": "GRITO"}, {"op": "add", "after": 4, "text": "CINCO", "item": 9}, {"op": "remove", "entry": 4}]});
        let (st, v) = w.post(&format!("/agent/v1/script/entries{q}{pg}"), &plain, ops).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let s = crate::script::load(p, "es");
        assert_eq!(s.entries.iter().map(|e| (e.tag.as_str(), e.text.as_str(), e.item)).collect::<Vec<_>>(),
            vec![("GRITO", "UNO", Some(1)), ("TEXTO", "DOS\nOTRA VEZ", None), ("GRITO", "¡TRES!", None), ("TEXTO", "CINCO", Some(9))], "{}", s.text);
        let (st, v) = w.post(&format!("/agent/v1/script/entries{q}{pg}"), &plain, json!({"ops": [{"op": "remove", "entry": 7}]})).await;
        assert!(st == StatusCode::BAD_REQUEST && said(&v).contains("no entry 7"), "{v}");
        // (a whole replace said on purpose: written, said, and the guion before kept and restorable)
        let before = crate::script::load(p, "es");
        let (st, v) = w.ask(Method::PUT, &format!("/agent/v1/script{q}{pg}"), Some(&plain), None, json!({"text": "TEXTO: SOLO ESTA", "replace": true})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let r = &v["replaced"];
        assert_eq!(r["removed"].as_array().map(Vec::len), Some(4), "{v}");
        let id = r["version"].as_str().unwrap().to_string();
        assert!(w.app.store.history(p).iter().any(|h| h.id == id && h.kind == "script"), "with the page's versions");
        assert_eq!(crate::script::load(p, "es").entries.len(), 1);
        let undo = r["undo"].as_u64().unwrap();
        let (st, v) = w.ask(Method::PUT, &format!("/agent/v1/script{q}{pg}"), Some(&plain), None, json!({"undo": undo})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(crate::script::load(p, "es").text, before.text, "Deshacer puts it back");
        // (and from the versions, by a person)
        let back: crate::script::Stored = serde_json::from_slice(&w.app.store.history_read(p, &id).unwrap()).unwrap();
        assert_eq!(back.text, before.text);
    }


    #[tokio::test]
    async fn manga_lama_over_a_chapter_says_at_once_with_no_pc() {
        let w = world("chlama");
        a_chapter(&w, 2);
        let (_, plain) = w.token(&["a"], &[Perm::Read]);
        let q = "?p=a&ch=t01";
        let t0 = std::time::Instant::now();
        let (st, v) = w.get(&format!("/agent/v1/chapter/lama{q}&wait=85&review=1"), &plain).await;
        assert!(st == StatusCode::OK && t0.elapsed().as_secs() < 3, "{v}");
        assert_eq!((v["pc_connected"].as_bool(), v["fragments_left"].as_u64(), v["done"].as_bool()), (Some(false), Some(0), Some(true)), "{v}");
        assert!(said(&v).is_empty() || v["said"].as_str().is_some_and(|s| s.contains("no page")), "{v}");
    }

    #[tokio::test]
    async fn the_pages_that_had_masks_are_reviewed_once_however_many_times_its_asked() {
        let w = world("chrev");
        let pages = a_chapter(&w, 3);
        for pg in &pages[..2] {
            let d = pg.dir.join(".capikoma/aimask/t01");
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join(format!("{}.json", pg.page)), json!({"masks": {"m1": {"id": "m1", "state": "queued", "name": "fragment_1_1", "n": 1, "at": 1}}}).to_string()).unwrap();
        }
        let held: Vec<_> = pages[..2].iter().map(|p| w.app.queue.held_for_test(p)).collect();
        let (_, plain) = w.token(&["a"], &[Perm::Read]);
        let uri = "/agent/v1/chapter/lama?p=a&ch=t01&review=1";
        let (st, one) = w.get(uri, &plain).await;
        assert_eq!(st, StatusCode::OK, "{one}");
        assert_eq!((one["pages"].as_array().map(Vec::len), one["all_done"].as_bool(), one["tool"].as_str()), (Some(2), Some(false), Some("review")), "only those with masks: {one}");
        let (_, two) = w.get(uri, &plain).await;
        assert_eq!(two["run"], one["run"], "the same run again: {two}");
        for j in w.app.queue.list().into_iter().filter(|j| !j.finished() && !held.iter().any(|h| h.id == j.id)) {
            w.app.queue.cancel(j.id).unwrap();
        }
        held.iter().for_each(|h| w.app.queue.finish_for_test(h.id));
        let (_, end) = w.get(&format!("/agent/v1/chapter/wait?p=a&ch=t01&run={}&wait=20", one["run"]), &plain).await;
        assert_eq!((end["all_done"].as_bool(), end["pages"].as_array().map(Vec::len)), (Some(true), Some(2)), "{end}");
    }

    #[test]
    fn a_mask_whose_last_pass_came_in_reads_done() {
        let none = HashMap::new();
        assert_eq!(mask_row(&json!({"id": "m1", "state": "queued", "again": "done"}), &none)["state"], "done");
        assert_eq!(mask_row(&json!({"id": "m2", "state": "queued", "again": 2}), &none)["state"], "queued");
        assert_eq!(mask_row(&json!({"id": "m3", "state": "draft"}), &none)["state"], "draft");
        // (its layer's result came in after it was queued: done; one from before: still queued)
        let landed: HashMap<String, u64> = [("fragment_2_1".to_string(), 200)].into_iter().collect();
        assert_eq!(mask_row(&json!({"id": "m4", "state": "queued", "name": "fragment_2_1", "at": 100}), &landed)["state"], "done");
        assert_eq!(mask_row(&json!({"id": "m5", "state": "queued", "name": "fragment_2_1", "at": 300}), &landed)["state"], "queued");
    }

    #[tokio::test]
    async fn an_agent_does_no_chapter_in_bulk() {
        let w = world("bulk");
        let _pages = a_chapter(&w, 3);
        let (_, t) = w.token(&["a"], &[Perm::Read, Perm::Texts, Perm::Clean, Perm::Spend]);
        let q = "?p=a&ch=t01";
        for (m, path, body) in [
            (Method::GET, format!("/agent/v1/{q}&chapter=1"), json!({})),
            (Method::POST, format!("/agent/v1/chapter/tools{q}"), json!({"tool": "page_auto", "pages": "all"})),
            (Method::POST, format!("/agent/v1/chapter/fixes{q}"), json!({"pages": {}})),
            (Method::PUT, format!("/agent/v1/chapter/script{q}"), json!({"pages": {}})),
        ] {
            let (st, v) = w.ask(m.clone(), &path, Some(&t), None, body).await;
            assert!(st == StatusCode::CONFLICT && said(&v).contains("one page at a time"), "{m} {path}: {st} {v}");
        }
        assert!(w.app.queue.list().is_empty(), "nothing was queued");
    }

    #[tokio::test]
    async fn a_call_that_answers_202_ends_when_its_job_ends() {
        let w = world("late");
        let (page, mut rx) = on_a_page(&w);
        let (_, plain) = w.token(&["a"], &perms::ALL);
        // (a job holding the page: the call's own waits behind it, as on a busy page; nothing runs yet)
        let held = w.app.queue.held_for_test(&page);
        TEST_JOB_WAIT_MS.store(1, std::sync::atomic::Ordering::Relaxed);
        let q = "?p=a&ch=t01&pg=p001";
        let (st, v) = w.post(&format!("/agent/v1/tools{q}"), &plain, json!({"calls": [{"name": "page_auto", "input": {}}]})).await;
        assert_eq!(st, StatusCode::ACCEPTED, "{v}");
        let job = v["job"]["id"].as_u64().unwrap();
        // ---- said running twice (it started, it answered 202) and never ended on its own
        let seen = events_until(&mut rx, |d| d["status"] == 202).await;
        assert!(seen.iter().all(|d| d["state"] == "run"), "{seen:?}");
        let id = seen[0]["id"].as_u64().unwrap();
        assert!(seen[0]["what"].as_str().unwrap().starts_with("Hace la página entera"));
        // ---- cancelled by the person: its end goes out, marked so, with its true time
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        w.app.queue.cancel(job).unwrap();
        let ends = events_until(&mut rx, |d| d["id"] == id && d["state"] != "run").await;
        let end = ends.last().unwrap();
        assert_eq!((end["state"].as_str(), end["canceled"].as_bool(), end["id"].as_u64()), (Some("bad"), Some(true), Some(id)), "{end}");
        assert!(end["ms"].as_u64().unwrap() >= 30, "its true time: {end}");

        // ---- it ended well after the answer, the agent never asking again: ok, with the verdict its results have
        let late_job = w.app.queue.push(&page, vec![], "agente:x");
        let out = results_path(&page);
        std::fs::create_dir_all(out.parent().unwrap()).unwrap();
        std::fs::write(&out, json!([{"name": "page_auto", "ok": true, "result": {"verdict": "bueno"}}]).to_string()).unwrap();
        late().lock().unwrap().insert(late_job.id, Late::File(out.clone()));
        w.app.queue.finish_for_test(held.id);
        let start = json!({"id": 77, "state": "run", "kind": "call", "status": 202});
        job_end(w.app.clone(), "a/t01/p001".into(), "s".into(), late_job.id, std::time::Instant::now(), start.clone(), None, std::path::PathBuf::new(), true).await;
        let ends = events_until(&mut rx, |d| d["id"] == 77).await;
        let end = ends.last().unwrap();
        assert_eq!((end["state"].as_str(), end["status"].as_u64(), end["verdict"].as_str()), (Some("ok"), Some(200), Some("bueno")), "{end}");
        assert!(end.get("canceled").is_none());
        assert!(out.exists(), "the agent's next GET jobs/<id> still gets its results");

        // ---- it failed: bad, and no job left to say anything tells nothing
        let failed = w.app.queue.push(&page, vec![], "agente:x");
        w.app.queue.fail_for_test(failed.id);
        job_end(w.app.clone(), "a/t01/p001".into(), "s".into(), failed.id, std::time::Instant::now(), json!({"id": 78, "kind": "call"}), None, std::path::PathBuf::new(), false).await;
        let ends = events_until(&mut rx, |d| d["id"] == 78).await;
        assert_eq!(ends.last().unwrap()["state"], "bad");
        assert!(ends.last().unwrap().get("canceled").is_none());
        assert!(ends.last().unwrap().get("says").is_none(), "a failure with nothing for the person: no words made up");

        // ---- it failed saying why for the person: the row says it, the words as they are
        let lost = w.app.queue.push(&page, vec![], "agente:x");
        w.app.queue.say_for_test(lost.id, "Se perdió lo que llevaba. Puedes lanzarlo de nuevo.");
        job_end(w.app.clone(), "a/t01/p001".into(), "s".into(), lost.id, std::time::Instant::now(), json!({"id": 79, "kind": "call"}), None, std::path::PathBuf::new(), false).await;
        let ends = events_until(&mut rx, |d| d["id"] == 79).await;
        assert_eq!((ends.last().unwrap()["state"].as_str(), ends.last().unwrap()["says"].as_str()), (Some("bad"), Some("Se perdió lo que llevaba. Puedes lanzarlo de nuevo.")));
        TEST_JOB_WAIT_MS.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    #[tokio::test]
    async fn a_chapter_run_goes_on_after_a_restart_and_says_its_unfinished_pages() {
        let w = world("resume");
        for pg in ["p001", "p002", "p003"] {
            std::fs::write(w.dir.join("a").join("raw").join("t01").join(format!("{pg}.jpg")), b"x").unwrap();
        }
        let (t, plain) = w.token(&["a"], &perms::ALL);
        let page = |pg: &str| Page::new(&w.app.cfg, "a", "t01", pg).unwrap();
        // (before the restart: p001's job was running, cut by it; p002's still queued; p003's done and read)
        let steps = vec![Step::Edit(json!([{"op": "ai_tools", "calls": [{"name": "page_auto"}]}]))];
        let cut = w.app.queue.push(&page("p001"), steps.clone(), "agente:x");
        w.app.queue.say_for_test(cut.id, "Se reinició el servidor y se perdió lo no guardado. Puedes lanzarlo de nuevo.");
        let queued = w.app.queue.push(&page("p002"), steps.clone(), "agente:x");
        let done = w.app.queue.push(&page("p003"), steps.clone(), "agente:x");
        w.app.queue.finish_for_test(done.id);
        let pr = |pg: &str, job: u64, row: Value| json!({"page": pg, "job": job, "started": 1, "row": row, "out": w.dir.join(format!("{pg}.json")).to_string_lossy()});
        let run = json!([{"id": 4242, "token": t.id, "project": "a", "chapter": "t01", "tool": "page_auto", "at": now_ms(), "headers": [["host", "capichan.example"]],
            "pages": [pr("p001", cut.id, Value::Null), pr("p002", queued.id, Value::Null), pr("p003", done.id, json!({"state": "done", "verdict": "bueno"}))]}]);
        std::fs::write(w.app.cfg.state_dir().join("chapter-runs.json"), run.to_string()).unwrap();
        chapter::resume_runs(&w.app);
        // p001 queued again with its steps, p002 waited for, p003 left as it was
        let kept: Value = serde_json::from_slice(&std::fs::read(w.app.cfg.state_dir().join("chapter-runs.json")).unwrap()).unwrap();
        let again = kept[0]["pages"][0]["job"].as_u64().unwrap();
        assert_ne!(again, cut.id, "{kept}");
        let j = w.app.queue.get(again).unwrap();
        assert_eq!((j.page.as_str(), j.state, j.steps.len()), ("p001", crate::jobs::State::Queued, 1));
        assert_eq!(kept[0]["pages"][1]["job"], queued.id);
        let (st, v) = w.get("/agent/v1/chapter/wait?p=a&ch=t01&run=4242", &plain).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["all_done"], false, "{v}");
        assert!(v["pages"][0].as_str().unwrap().starts_with("p001 queued"), "{v}");
        // both end badly: the run says which pages aren't finished, and how to run them again
        w.app.queue.fail_for_test(again);
        w.app.queue.fail_for_test(queued.id);
        let mut v = Value::Null;
        for _ in 0..50 {
            v = w.get("/agent/v1/chapter/wait?p=a&ch=t01&run=4242", &plain).await.1;
            if v["all_done"] == true {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        assert_eq!(v["unfinished"], json!(["p001", "p002"]), "{v}");
        assert!(v["unfinished_said"].as_str().unwrap().contains("vchrun page_auto p001,p002"), "{v}");
    }

    #[tokio::test]
    async fn an_agent_that_hangs_up_doesnt_take_the_calls_end_with_it() {
        let w = world("hangup");
        let (page, mut rx) = on_a_page(&w);
        let (_, plain) = w.token(&["a"], &perms::ALL);
        let held = w.app.queue.held_for_test(&page);
        // (a call that waits a second; its connection dropped at once)
        let uri = format!("/agent/v1/jobs/{}?wait=1&p=a&ch=t01&pg=p001", held.id);
        assert!(tokio::time::timeout(std::time::Duration::from_millis(100), w.get(&uri, &plain)).await.is_err(), "it still waits");
        let ends = events_until(&mut rx, |d| d["state"] != "run").await;
        let end = ends.last().unwrap();
        assert_eq!((end["state"].as_str(), end["what"].as_str()), (Some("ok"), Some("Mira cómo va su trabajo")), "{end}");
        assert!(end["ms"].as_u64().unwrap() >= 900, "{end}");
    }

    #[test]
    fn the_first_words_of_what_a_call_writes() {
        let body = json!({"text": "# la escena\n\nTEXTO: ¡Hola!\n// nota\nDIALOGO: ¿Qué   tal?\n"});
        assert_eq!(words_of("PUT", "/script", &body).as_deref(), Some("TEXTO: ¡Hola! DIALOGO: ¿Qué tal?"));
        assert_eq!(words_of("PUT", "/script", &json!({"text": "# solo notas"})), None);
        assert_eq!(words_of("GET", "/script", &body), None);
        assert_eq!(words_of("POST", "/notes", &json!({"text": "Este globo no cabe"})).as_deref(), Some("Este globo no cabe"));
        let items = json!({"calls": [{"name": "letter_items", "input": {"items": [{"n": 1, "text": "UNO"}, {"n": 2, "text": "DOS"}]}}, {"name": "edit_text", "input": {"n": 3, "text": "TRES"}}]});
        assert_eq!(words_of("POST", "/tools", &items).as_deref(), Some("UNO DOS TRES"));
        assert_eq!(words_of("POST", "/tools", &json!({"calls": [{"name": "page_auto", "input": {}}]})), None);
        let long = "ñ".repeat(500);
        assert_eq!(words_of("POST", "/notes", &json!({"text": long})).unwrap().chars().count(), SAYS);
    }

    #[tokio::test]
    async fn no_token_a_bad_one_and_an_old_link_say_what_to_do() {
        let w = world("none");
        let (t, plain) = w.token(&["a"], &perms::ALL);
        for bearer in [None, Some("va_nope")] {
            let (st, v) = w.ask(Method::GET, "/agent/v1/projects", bearer, None, Value::Null).await;
            assert_eq!(st, StatusCode::UNAUTHORIZED);
            assert!(said(&v).contains("Nuevo token") && said(&v).contains("Authorization: Bearer"), "{v}");
        }
        // the old link: a valid key in the address is refused, on the guide too
        for uri in [format!("/agent/v1/?k={plain}"), format!("/agent/v1/projects?k={plain}"), format!("/agent/v1/?k={plain}&p=a&ch=t01&pg=p001")] {
            let (st, v) = w.ask(Method::GET, &uri, None, None, Value::Null).await;
            assert_eq!(st, StatusCode::UNAUTHORIZED, "{uri}");
            assert!(said(&v).contains("no longer work") && said(&v).contains("Nuevo token"), "{v}");
        }
        assert_eq!(w.app.agent_tokens.list(None)[0].calls, 0, "not a call of the token");
        // the guide and the skills: open, and no secret
        let (st, v) = w.ask(Method::GET, "/agent/v1/", None, None, Value::Null).await;
        assert!(st == StatusCode::OK && v["text"].as_str().unwrap().contains("Nuevo token"), "{v}");
        let (st, _) = w.ask(Method::GET, "/agent/v1/skill.md", None, None, Value::Null).await;
        assert_eq!(st, StatusCode::OK);
        // the guide with a bad token says so
        let (_, v) = w.ask(Method::GET, "/agent/v1/", Some("va_nope"), None, Value::Null).await;
        assert!(v["text"].as_str().unwrap().starts_with("> **Capikoma doesn't know this token"), "{v}");
        // ended: expired and revoked say so
        w.app.agent_tokens.change(&t.id, None, |t| t.expires = 1).unwrap();
        let (st, v) = w.get("/agent/v1/projects", &plain).await;
        assert!(st == StatusCode::UNAUTHORIZED && said(&v).contains("expired") && said(&v).contains("Claude"), "{v}");
        w.app.agent_tokens.change(&t.id, None, |t| t.expires = now_ms() + 60_000).unwrap();
        assert_eq!(w.get("/agent/v1/projects", &plain).await.0, StatusCode::OK);
        let mut ev = w.app.events.subscribe();
        w.app.agent_tokens.revoke(&t.id, None).unwrap();
        let (st, v) = w.get("/agent/v1/view?p=a&ch=t01&pg=p001", &plain).await;
        assert!(st == StatusCode::UNAUTHORIZED && said(&v).contains("revoked") && said(&v).contains("stop working"), "{v}");
        let e = ev.try_recv().map(|e| serde_json::to_value(&e).unwrap()).unwrap();
        assert_eq!(e["data"]["state"], "denied", "its people see it knocking: {e}");
    }

    #[tokio::test]
    async fn an_upscale_is_only_what_the_works_escalado_says() {
        let w = world("escalado");
        let (owner, mem) = (w.session("own@x.com"), w.member("m@x.com", Some(vec!["a".to_string()])));
        image::RgbImage::new(40, 60).save(w.dir.join("a/raw/t01/p001.png")).unwrap();
        let (_, all) = w.token(&["a"], &perms::ALL);
        let q = "?p=a&ch=t01&pg=p001";
        let person = |body: Value| w.ask(Method::POST, "/api/ai/start", None, Some(&owner.session), body);
        let up = |from: &str| json!({"project": "a", "chapter": "t01", "pages": ["p001"], "until": "upscale", "image": "worker", "from": from});
        // a new work: no se escala; nobody upscales it, and the words say who changes it
        let (st, v) = person(up("")).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("no se escala") && said(&v).contains("Configuración de la obra, Ajustes"), "{st} {v}");
        let (st, v) = w.get(&format!("/agent/v1/do{q}&do=upscale"), &all).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("never upscaled"), "{st} {v}");
        let (_, v) = w.get("/agent/v1/me", &all).await;
        assert!(v["said"].as_str().unwrap().contains("Escalado: a: no se escala."), "{v}");
        // anyone who can use the scan decides it
        let (st, _) = w.ask(Method::PUT, "/api/project/escalado?p=a", None, Some(&mem.session), json!({"escalado": "raw", "scale": 2})).await;
        assert_eq!(st, StatusCode::OK);
        let (st, v) = w.ask(Method::PUT, "/api/project/escalado?p=a", None, Some(&owner.session), json!({"escalado": "clean", "scale": 4})).await;
        assert!(st == StatusCode::OK && v["escalado"]["of"] == "clean" && v["escalado"]["scale"] == 4, "{v}");
        let (_, v) = w.ask(Method::GET, "/api/project/settings?p=a", None, Some(&owner.session), Value::Null).await;
        assert!(v["escalado"]["of"] == "clean" && v["escala"] == 1, "an older app reads Al subir páginas off: {v}");
        // the clean's work: the raw is refused, the clean at another scale too
        let (st, v) = person(up("")).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("se escala la limpia"), "{v}");
        let (st, v) = w.get(&format!("/agent/v1/do{q}&do=upscale&scale=2&from=clean"), &all).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("a 4x") && said(&v).contains("clean page x4"), "{v}");
        // (past the escalado, the clean upscale's own rule: nothing cleaned yet)
        let (st, v) = person(up("clean")).await;
        assert!(st != StatusCode::FORBIDDEN, "{st} {v}");
        // an older app's Al subir páginas: the raw at its scale
        let (st, _) = w.ask(Method::PUT, "/api/project/escala?p=a", None, Some(&owner.session), json!({"escala": 2})).await;
        assert_eq!(st, StatusCode::OK);
        let d = crate::projectcfg::upscale_defaults(&w.dir, "a").unwrap();
        assert_eq!((d.escalado, d.scale), (crate::projectcfg::Escalado::Raw, 2));
        let (st, v) = w.get(&format!("/agent/v1/do{q}&do=upscale&from=clean"), &all).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("se escala la raw"), "{v}");
        // a new work made with its escalado
        let (st, v) = w.ask(Method::POST, "/api/projects", None, Some(&owner.session), json!({"name": "Nueva", "escalado": "clean", "scale": 2})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(crate::projectcfg::upscale_defaults(&w.dir, "nueva").unwrap().escalado, crate::projectcfg::Escalado::Clean);
        let (st, _) = w.ask(Method::POST, "/api/projects", None, Some(&owner.session), json!({"name": "Mala", "escalado": "raw", "scale": 3})).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn an_agent_hears_an_upscales_failure_and_can_take_it_off_the_queue() {
        let w = world("upfail");
        let owner = w.session("own@x.com");
        image::RgbImage::new(40, 60).save(w.dir.join("a/raw/t01/p001.png")).unwrap();
        let (st, _) = w.ask(Method::PUT, "/api/project/escalado?p=a", None, Some(&owner.session), json!({"escalado": "raw", "scale": 2})).await;
        assert_eq!(st, StatusCode::OK);
        let (_, all) = w.token(&["a"], &perms::ALL);
        let q = "?p=a&ch=t01&pg=p001";
        // no PC that can resample: fit= isn't queued
        let (st, v) = w.post(&format!("/agent/v1/do{q}&do=upscale&fit=raw:1"), &all, Value::Null).await;
        assert!(st == StatusCode::CONFLICT && said(&v).contains("&fit="), "{st} {v}");
        // reduced 4 times and 2x: half the raw; said before it's queued, queued only when asked again
        let (st, v) = w.post(&format!("/agent/v1/do{q}&do=upscale&reduce=4"), &all, Value::Null).await;
        assert!(st == StatusCode::CONFLICT && said(&v).contains("smaller than its raw") && said(&v).contains("&anyway=1"), "{st} {v}");
        assert!(w.app.gpu.waiting_upscales(Some("a")).is_empty());
        let (st, v) = w.post(&format!("/agent/v1/do{q}&do=upscale&reduce=4&anyway=1"), &all, Value::Null).await;
        assert!(st == StatusCode::OK && v["warning"].as_str().unwrap().contains("x0.50"), "{st} {v}");
        let id = v["upscale"].as_u64().unwrap();
        // a PC takes it and fails it: the agent reads why in compute and on the page
        let hello = crate::gpu::Hello { caps: vec![crate::gpu::CAP_OPTS.to_string()], ..Default::default() };
        let task = w.app.gpu.next("gpu:PC vieja", &hello, &["upscale"], &[], &Default::default()).expect("the PC takes it");
        w.app.gpu.release("gpu:PC vieja", &task.id(), false, None, "image.imageSize: unknown method");
        let (_, v) = w.get("/agent/v1/compute?p=a", &all).await;
        assert_eq!(v["waiting_upscales"], 1, "{v}");
        let u = &v["upscales"][0];
        assert!(u["id"] == id && u["failed"]["why"].as_str().unwrap().contains("unknown method") && u["cancel"].as_str().unwrap().contains("do=cancel_upscale"), "{v}");
        let (_, v) = w.get(&format!("/agent/v1/page{q}"), &all).await;
        assert_eq!(v["upscales"][0]["id"], id, "{v}");
        // taken off the queue
        let (st, v) = w.post(&format!("/agent/v1/do{q}&do=cancel_upscale&id={id}"), &all, Value::Null).await;
        assert!(st == StatusCode::OK && v["canceled"] == json!([id]), "{st} {v}");
        assert!(w.app.gpu.waiting_upscales(Some("a")).is_empty());
        let (st, _) = w.post(&format!("/agent/v1/do{q}&do=cancel_upscale"), &all, Value::Null).await;
        assert_eq!(st, StatusCode::NOT_FOUND);
    }

    /// The letterer's bugs 5 and 9 over HTTP: tags sent back to change one tag's font keep the raw's colours (no look turned
    /// on), the answer says what its follow took and why none; a font file the library lacks is refused; a look sent is said.
    #[tokio::test]
    async fn tags_sent_back_keep_the_raws_colours_and_say_what_followed() {
        let w = world("tagfollow");
        let (_, all) = w.token(&["a"], &perms::ALL);
        let tags = |look: Value| json!([{"name": "TEXTO", "role": "dialogue", "font": "a/Texto.ttf"}, {"name": "RELATO", "role": "narration", "font": "a/Lora-Bold.ttf", "look": look}]);
        let (st, v) = w.ask(Method::PUT, "/agent/v1/tags?p=a", Some(&all), None, json!({"tags": tags(Value::Null), "follow": [{"tag": "RELATO", "style": {"font": "Lora", "fontStyle": "Bold"}}]})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let relato = v["tags"].as_array().unwrap().iter().find(|t| t["name"] == "RELATO").unwrap().clone();
        assert!(relato.get("look").is_none(), "no look unless sent: {relato}");
        assert!(v.get("look_now").is_none(), "{v}");
        assert_eq!(v["followed"][0]["texts"], 0, "{v}");
        assert!(v["followed"][0]["said"].as_str().unwrap().contains("no text follows it"), "{v}");
        let (st, v) = w.ask(Method::PUT, "/agent/v1/tags?p=a", Some(&all), None, json!({"tags": tags(Value::Null), "follow": [{"tag": "RELATO", "style": {"font": "Nada/No.ttf"}}]})).await;
        assert!(st == StatusCode::BAD_REQUEST && said(&v).contains("no font Nada/No.ttf"), "{st} {v}");
        let (st, v) = w.ask(Method::PUT, "/agent/v1/tags?p=a", Some(&all), None, json!({"tags": tags(json!(true))})).await;
        assert!(st == StatusCode::OK && v["look_now"] == json!(["RELATO"]) && v["said"].as_str().unwrap().contains("win over the raw's"), "{st} {v}");
    }

    #[tokio::test]
    async fn a_token_opens_its_list_or_all_and_new_works_mean_the_ones_its_person_makes() {
        let w = world("works");
        let owner = w.session("own@x.com");
        let (mem, other) = (w.member("m@x.com", Some(vec!["a".to_string()])), w.member("n@x.com", Some(vec!["b".to_string()])));
        let make = |c: &str, name: &str, projects: Value, new_works: bool| {
            let (c, name) = (c.to_string(), name.to_string());
            let w = &w;
            async move {
                let (st, v) = w.ask(Method::POST, "/api/agent-tokens", None, Some(&c), json!({"name": name, "projects": projects, "new_works": new_works})).await;
                assert_eq!(st, StatusCode::OK, "{v}");
                assert_eq!(v["perms"], json!(["read", "texts", "clean", "comment"]), "Letrista by default");
                v["token"].as_str().unwrap().to_string()
            }
        };
        let opens = |t: String, work: &'static str| {
            let w = &w;
            async move { w.get(&format!("/agent/v1/rules?p={work}"), &t).await.0 == StatusCode::OK }
        };
        let member_list = make(&mem.session, "lista", json!(["a"]), false).await;
        let member_new = make(&mem.session, "nuevas", json!(["a"]), true).await;
        let member_all = make(&mem.session, "todas", json!(["*"]), false).await;
        let owner_new = make(&owner.session, "dueño", json!(["a"]), true).await;
        // a member's token can't list a work they don't have
        let (st, _) = w.ask(Method::POST, "/api/agent-tokens", None, Some(&mem.session), json!({"name": "x", "projects": ["b"]})).await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        // a list: its works; Todas: what the person may open, never more
        assert!(opens(member_list.clone(), "a").await && !opens(member_list.clone(), "b").await);
        assert!(opens(member_all.clone(), "a").await && !opens(member_all.clone(), "b").await, "Todas is the member's, not the studio's");
        let (st, v) = w.get("/agent/v1/rules?p=b", &member_list).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("does not open the work «b»") && said(&v).contains("ask the person"), "{v}");
        // ---- new works: the member's own
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        let (st, _) = w.ask(Method::POST, "/api/projects", None, Some(&mem.session), json!({"name": "suya"})).await;
        assert_eq!(st, StatusCode::OK);
        assert!(opens(member_new.clone(), "suya").await, "the member's new work counts");
        assert!(opens(member_all.clone(), "suya").await);
        assert!(!opens(member_list.clone(), "suya").await, "not with the box off");
        assert!(!opens(owner_new.clone(), "suya").await, "an owner's token: a member's work isn't one the owner made");
        // another member's new work doesn't count, and neither does the owner's
        let (st, _) = w.ask(Method::POST, "/api/projects", None, Some(&other.session), json!({"name": "ajena"})).await;
        assert_eq!(st, StatusCode::OK);
        assert!(!opens(member_new.clone(), "ajena").await);
        let (st, _) = w.ask(Method::POST, "/api/projects", None, Some(&owner.session), json!({"name": "del dueño"})).await;
        assert_eq!(st, StatusCode::OK);
        assert!(opens(owner_new.clone(), "del-dueno").await, "the owner's new work counts for the owner's token");
        assert!(!opens(member_new.clone(), "del-dueno").await);
        // ---- a scan given to the member later isn't work they made: only Todas takes it
        use crate::capibara::testing::{scan, set_scans};
        set_scans(&w.app, mem.user.id, vec![scan(SCAN_A), scan(SCAN_B)]);
        assert!(!opens(member_new.clone(), "b").await && !opens(member_list.clone(), "b").await);
        assert!(opens(member_all.clone(), "b").await);
        // ---- a work made before the token doesn't count as new
        let late = make(&mem.session, "tarde", json!(["a"]), true).await;
        assert!(!opens(late.clone(), "suya").await, "made before this token");
        // ---- losing the scan, and the session: at the next call
        set_scans(&w.app, mem.user.id, vec![scan(SCAN_B)]);
        let (st, v) = w.get("/agent/v1/rules?p=a", &member_list).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("can no longer open"), "{v}");
        assert!(!opens(member_new.clone(), "suya").await, "suya is in the scan they lost");
        // (the session Capibara ended closes every token of theirs, an account's or an operator's)
        set_scans(&w.app, mem.user.id, vec![]);
        w.app.capibara.drop_person(mem.user.id);
        let (st, v) = w.get("/agent/v1/me", &member_new).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("can't work now"), "{v}");
        w.app.capibara.drop_person(owner.user.id);
        assert!(!opens(owner_new.clone(), "a").await, "the same for anyone");
    }

    #[tokio::test]
    async fn a_token_is_edited_live_by_its_person_and_nobody_else_with_the_same_secret() {
        let w = world("edit");
        let (mem, other) = (w.member("m@x.com", Some(vec!["a".to_string(), "b".to_string()])), w.member("n@x.com", Some(vec!["a".to_string()])));
        let (st, v) = w.ask(Method::POST, "/api/agent-tokens", None, Some(&mem.session), json!({"name": "mío", "projects": ["a"], "perms": ["read"], "days": 7})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let (id, plain) = (v["id"].as_str().unwrap().to_string(), v["token"].as_str().unwrap().to_string());
        assert!(v["expires"].as_u64().unwrap() > now_ms() + 6 * 24 * 3_600_000 && v.get("hash").is_none());
        let (st, _) = w.post("/agent/v1/edit?p=b&ch=t01&pg=p001", &plain, json!({"ops": [{"op": "text"}]})).await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        let uri = format!("/api/agent-tokens/{id}");
        // someone else's: not there. A work the person lacks: refused
        assert_eq!(w.ask(Method::PATCH, &uri, None, Some(&other.session), json!({"perms": ["read", "delete"]})).await.0, StatusCode::NOT_FOUND);
        assert_eq!(w.ask(Method::PATCH, &uri, None, Some(&other.session), json!({"projects": ["b"]})).await.0, StatusCode::FORBIDDEN);
        let (st, v) = w.ask(Method::PATCH, &uri, None, Some(&mem.session), json!({"name": "nuevo nombre", "projects": ["a", "b"], "perms": ["texts"], "new_works": true})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!((&v["name"], &v["perms"], &v["new_works"]), (&json!("nuevo nombre"), &json!(["read", "texts"]), &json!(true)), "Leer stays on");
        // the same secret, its next call
        let (_, v) = w.post("/agent/v1/edit?p=b&ch=t01&pg=p001", &plain, json!({"ops": [{"op": "text"}]})).await;
        assert!(!said(&v).contains("doesn't have") && !said(&v).contains("does not open"), "{v}");
        // the list: theirs for a member, everything for an owner; never a hash; the words for the sheet
        let (_, v) = w.ask(Method::GET, "/api/agent-tokens", None, Some(&other.session), Value::Null).await;
        assert_eq!(v["tokens"].as_array().unwrap().len(), 0);
        let (_, v) = w.ask(Method::GET, "/api/agent-tokens", None, Some(&mem.session), Value::Null).await;
        assert!(v["tokens"][0]["calls"].as_u64().unwrap() >= 2 && v["tokens"][0].get("hash").is_none() && !v.to_string().contains(&plain), "{v}");
        assert_eq!(v["presets"][1]["name"], "Solo lectura");
        // revoking
        let (st, v) = w.ask(Method::DELETE, &uri, None, Some(&other.session), Value::Null).await;
        assert!(st == StatusCode::OK && v["ok"] == false);
        let (_, v) = w.ask(Method::DELETE, &uri, None, Some(&mem.session), Value::Null).await;
        assert_eq!(v["ok"], true);
        assert_eq!(w.get("/agent/v1/me", &plain).await.0, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn a_denied_call_shows_in_its_agents_list_as_such() {
        let w = world("denied");
        let (t, plain) = w.token(&["a"], &[Perm::Read]);
        let mut ev = w.app.events.subscribe();
        let (st, _) = w.post("/agent/v1/edit?p=a&ch=t01&pg=p001", &plain, json!({"ops": [{"op": "delete"}]})).await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        // (its face comes to the work first: who is where is asked again)
        let e = std::iter::from_fn(|| ev.try_recv().ok()).map(|e| serde_json::to_value(&e).unwrap()).find(|e| e["type"] == "agent").unwrap();
        assert_eq!((&e["data"]["state"], &e["data"]["denied"], &e["data"]["name"]), (&json!("denied"), &json!(["delete"]), &json!("Claude")), "{e}");
        assert_eq!(e["data"]["lacks"], "le falta Borrar", "{e}");
        assert!(!e.to_string().contains(&plain) && live().sessions.lock().unwrap().values().any(|s| s.id == t.id && s.scope == "Solo lectura, 1 obra"));
    }

    #[tokio::test]
    async fn a_signed_address_opens_its_one_picture_for_a_while() {
        let w = world("signed");
        let (t, plain) = w.token(&["a"], &[Perm::Read]);
        let (t2, _) = w.token(&["a"], &[Perm::Read]);
        let page = Page::new(&w.app.cfg, "a", "t01", "p001").unwrap();
        use base64::Engine;
        let mut v = json!({"image": base64::engine::general_purpose::STANDARD.encode(b"JPEG!")});
        picture_url(&mut v, "", &page, &t);
        let url = v["image_url"].as_str().unwrap().to_string();
        let at = format!("/agent/v1{url}");
        let (st, got) = w.ask(Method::GET, &at, None, None, Value::Null).await;
        assert_eq!((st, got["text"].as_str().unwrap_or("").contains("JPEG!")), (StatusCode::OK, true), "no header, its picture: {got}");
        // changed in any way: refused
        let (st, _) = w.ask(Method::GET, &at.replace("id=", "id=0"), None, None, Value::Null).await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        let (st, _) = w.ask(Method::GET, &at.replace("/picture", "/projects"), None, None, Value::Null).await;
        assert_eq!(st, StatusCode::FORBIDDEN, "it opens pictures only");
        let (st, _) = w.ask(Method::GET, &at.replace("p=a", "p=b"), None, None, Value::Null).await;
        assert_eq!(st, StatusCode::FORBIDDEN, "not another work's");
        // another token's signature doesn't do
        let forged = signed("", "/picture", url.split('?').nth(1).unwrap().split("&t=").next().unwrap(), &t2, now_ms());
        assert_eq!(w.ask(Method::GET, &format!("/agent/v1{forged}"), None, None, Value::Null).await.0, StatusCode::NOT_FOUND, "another token's picture isn't its own");
        // its life
        let then = now_ms() - SIGNED_MS - 1;
        let old = signed("/agent/v1", "/picture", url.split('?').nth(1).unwrap().split("&t=").next().unwrap(), &t, then);
        let (st, v) = w.ask(Method::GET, &old, None, None, Value::Null).await;
        assert!(st == StatusCode::FORBIDDEN && said(&v).contains("expired"), "{v}");
        assert!(SIGNED_MS <= 7 * 24 * 3_600_000 && PICTURE_TTL_MS <= 6 * 3_600_000);
        // a work the token lost closes its pictures; and it dies with the token
        w.app.agent_tokens.change(&t.id, None, |x| x.projects = vec!["b".into()]).unwrap();
        assert_eq!(w.ask(Method::GET, &at, None, None, Value::Null).await.0, StatusCode::FORBIDDEN);
        w.app.agent_tokens.change(&t.id, None, |x| x.projects = vec!["a".into()]).unwrap();
        w.app.agent_tokens.revoke(&t.id, None).unwrap();
        let (st, v) = w.ask(Method::GET, &at, None, None, Value::Null).await;
        assert!(st == StatusCode::UNAUTHORIZED && said(&v).contains("revoked"), "{v}");
        let _ = plain;
    }
}
