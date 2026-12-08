//! The GPU tray: the image AI (upscale, Manga LaMa) done by a program on someone's PC (`worker/`), which asks the
//! server for work over HTTPS (no ports open on the PC), does it on its GPU and sends the result back.
//!
//! Two kinds of task:
//! - `upscale`: a page without its PSD whose raw must be upscaled first. Kept in `.capikoma/gpu.json` with the job
//!   step that follows (the same `auto-to …,local` the browser's flow queues after its upscale).
//! - `redraw`: fragments waiting for Manga LaMa (`.capikoma/pending/…`, what a `local` job leaves) on a page with no job
//!   running or queued on it, a few at a time: the fragments of one page go to several PCs at once. Found by looking,
//!   not stored. Each comes with the crop of the clean view around it (not the page) and goes back as the crop of
//!   what was redrawn; the page's PSD takes them all in one edit when the last one arrives.
//!
//! A task handed out is leased to that worker for a while: another worker (or a second request) gets the next one.
//! Workers sign in with a token made by an owner (only its SHA-256 is kept, by the Bun server: state `gpu-tokens`).

use crate::store::{now_ms, read_state, write_atomic};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// How long a handed-out task stays the worker's when it says nothing more (an old worker on a long task, a browser):
/// a PC that closed gives it back by running out (another PC may take it then).
pub const LEASE_MS: u64 = 5 * 60_000;
/// How long it stays the worker's after a beat with its task: it beats every 15 s or sooner, however long the page
/// takes, so a worker that died lets its task go in about this time.
pub const BEAT_LEASE_MS: u64 = 60_000;

/// [`LEASE_MS`], `CAPIKOMA_GPU_LEASE_MS` when set (a test's long task on a short lease).
fn lease_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| std::env::var("CAPIKOMA_GPU_LEASE_MS").ok().and_then(|s| s.parse().ok()).unwrap_or(LEASE_MS))
}

fn beat_lease_ms() -> u64 {
    BEAT_LEASE_MS.min(lease_ms())
}
/// A worker that asked for work in this window counts as connected.
pub const SEEN_MS: u64 = 90_000;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Upscale {
    pub id: u64,
    pub project: String,
    pub chapter: String,
    pub page: String,
    pub scale: u64,
    /// The job step queued once the upscale arrives (`auto:<until>,local…`).
    pub then: String,
    pub wallet: String,
    pub created: u64,
    /// The upscale model (Capishot's id; `auto`: by the page) and what the page is (`auto` | `grayscale` | `color`).
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub content: String,
    /// What it upscales: empty, the raw; `clean`, the page's clean view (the cleaning goes into the new base).
    #[serde(default)]
    pub from: String,
    /// Who asked for it (a PC in "Solo yo" takes only its person's).
    #[serde(default)]
    pub by: String,
    /// The worker it's for (the PC of the person who asked "on this PC"); empty: any.
    #[serde(default)]
    pub only: String,
    /// What the person chose in Más opciones.
    #[serde(default)]
    pub opts: UpOpts,
}

/// What a worker says it can do with an upscale beyond the scale, the model and the content (`api/gpu/next?caps=`).
pub const CAP_OPTS: &str = "upopts";
/// And that it can resample the result (`fit`): Capishot's `image.imageSize`, which a PC's older Capishot answers
/// «unknown method».
pub const CAP_FIT: &str = "upfit";

/// An upscale's options beyond its scale, model and content, all as they were asked: what they come to on a page is
/// [`crate::rawsize::Sized::of`], at hand-out.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct UpOpts {
    /// Reduced before the model: empty, no; `real`, to the raw's real size when it has one (`rawsize`), else as it is;
    /// a number, that many times.
    #[serde(default)]
    pub reduce: String,
    /// Where it runs: empty, the worker's own rule; `directml`, `wgpu` or `cpu`.
    #[serde(default)]
    pub device: String,
    /// The model's tile, input px (32 to 1024); 0: the worker's own rule.
    #[serde(default, deserialize_with = "number_or_text")]
    pub tile: u32,
    /// The page's size after the model, a resample: empty, the model's; `h:4932`, that height; `w:3000`, that width;
    /// `raw:2`, that many times the raw.
    #[serde(default)]
    pub fit: String,
}

/// A number that may come as text: flattened fields of a query string or a body arrive as it is.
fn number_or_text<'de, D: serde::Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum N {
        N(u32),
        T(String),
    }
    match N::deserialize(d)? {
        N::N(n) => Ok(n),
        N::T(t) if t.is_empty() => Ok(0),
        N::T(t) => t.parse().map_err(serde::de::Error::custom),
    }
}

impl UpOpts {
    /// Only what says it can takes it: a worker from before them would run the task without them, a page's size wrong.
    pub fn needs_caps(&self, model: &str) -> bool {
        *self != UpOpts::default() || model == "manga"
    }

    /// Whether a worker that says `caps` can do it as asked.
    pub fn can(&self, model: &str, caps: &[String]) -> bool {
        let has = |c: &str| caps.iter().any(|x| x == c);
        (!self.needs_caps(model) || has(CAP_OPTS)) && (self.fit.is_empty() || has(CAP_FIT))
    }

    /// What was asked, checked: the words the person or the agent reads when something can't be.
    pub fn check(&self) -> Result<(), String> {
        if !self.reduce.is_empty() && self.reduce != "real" && !self.reduce.parse::<f64>().is_ok_and(|f| (1.0..=16.0).contains(&f)) {
            return Err("reduce: real, o un número de 1 a 16".into());
        }
        if !["", "directml", "wgpu", "cpu"].contains(&self.device.as_str()) {
            return Err("device: directml, wgpu o cpu".into());
        }
        if self.tile != 0 && !(32..=1024).contains(&self.tile) {
            return Err("tile: de 32 a 1024".into());
        }
        let number = |s: &str| s.parse::<f64>().ok().filter(|v| *v > 0.0);
        let fit = match self.fit.split_once(':') {
            None => self.fit.is_empty(),
            Some(("w" | "h", v)) => number(v).is_some_and(|v| (64.0..=30000.0).contains(&v)),
            Some(("raw", v)) => number(v).is_some_and(|v| v <= 8.0),
            _ => false,
        };
        if !fit {
            return Err("fit: h:<alto>, w:<ancho> o raw:<veces>".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Tray {
    next: u64,
    upscales: Vec<Upscale>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Token {
    pub id: String,
    pub name: String,
    /// SHA-256 of the token, hex.
    pub hash: String,
    pub created: u64,
    pub by: String,
    /// The account that made it (`by` is its name then, and a name can change; tokens from before have only the name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Tokens {
    tokens: Vec<Token>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Seen {
    pub name: String,
    pub last: u64,
    pub doing: Option<String>,
    pub device: Option<String>,
    pub done: u64,
    /// `pc` (Capikoma Desktop, or Capikoma GPU 1.x, on someone's PC) or `browser` (a person's browser serving the team).
    pub kind: String,
    /// Whose it is: the person who made the PC's token, or the one signed in in the browser.
    pub user: String,
    /// What people see it called ("PC de Luis", "Chrome en Windows").
    pub label: String,
    /// The page of what it does (`project/chapter/page`).
    pub page: Option<String>,
    /// The app's version it says (a PC; empty: one from before 0.9.1, which did not say it).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub version: String,
    /// The works it may take work from, by its mode (None: all; a browser serves only the works its person opens).
    #[serde(skip)]
    pub works: Option<HashSet<String>>,
    /// The works of its person's scans (None: a server without scans): who shares a scan with it sees it by name.
    #[serde(skip)]
    pub own: Option<HashSet<String>>,
    /// In "Solo yo": it takes only its person's.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub mine: bool,
    /// What it can do (`CAP_OPTS`), as it said when it last asked for work.
    #[serde(skip)]
    pub caps: Vec<String>,
}

/// How far a worker says it is on the task it holds.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Progress {
    /// `wait` (the person's own AI first), `download`, `models`, `upscale` (0 of 0: its model loading), `save`, `send`.
    pub stage: String,
    /// Of `upscale`, tiles; of `send`, MB; of `models`, percent.
    pub done: u64,
    pub total: u64,
    /// Where it runs, as the worker names it.
    pub device: String,
}

/// An upscale's truth for whoever watches: who holds it and how far, who it waits for, where it failed. Goes in its job
/// (optional: an old app reads the job without it).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct UpscaleNow {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holder: Option<OnPc>,
    /// The PC it was asked for ("Este equipo"); its token gone, `pc` is empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only: Option<OnPc>,
    /// The PC it failed on last, which doesn't get it back until `until` (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed: Option<OnPc>,
    /// It has options only a newer app runs, and no PC connected can: it waits for one to be updated.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub needs_newer: bool,
}

/// A PC as a job names it, and what it says of the task it holds.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct OnPc {
    /// Its token's id (what the app has of its own: "en esta PC"); empty for a browser.
    pub pc: String,
    pub label: String,
    /// Whose it is (the account's handle; api.rs says the person's name).
    pub person: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub stage: String,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub done: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub total: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub device: String,
    /// When it took the task (ms).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub since: u64,
    /// Seconds left, once enough tiles say it ([`left_secs`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<u64>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub until: u64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// Tiles seen before the time left is said, and seconds they took at least (the first tiles carry the model's warm-up).
const LEFT_MIN_TILES: u64 = 8;
const LEFT_MIN_MS: u64 = 5_000;

/// The seconds left of a task at the pace since `first` (when, and how many tiles it had then). None until the tiles
/// say it honestly.
pub fn left_secs(first: (u64, u64), now: u64, done: u64, total: u64) -> Option<u64> {
    let (ran, ms) = (done.checked_sub(first.1)?, now.saturating_sub(first.0));
    (ran >= LEFT_MIN_TILES && ms >= LEFT_MIN_MS && total >= done).then(|| ((total - done) * ms / ran).div_ceil(1000))
}

/// What the server answers a worker's beat.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Beat {
    /// The task isn't its any more (cancelled, replaced, held by another): it stops.
    pub gone: bool,
    /// Something a person sees changed.
    pub changed: bool,
}

/// Who a worker is when it asks for work: its kind, person, name and the works it may serve.
#[derive(Debug, Clone, Default)]
pub struct Hello {
    pub kind: String,
    pub user: String,
    pub label: String,
    /// The works it takes work from, by its mode (`api/gpu/next`'s `scope`).
    pub works: Option<HashSet<String>>,
    /// The works of its person's scans (None: a server without scans).
    pub own: Option<HashSet<String>>,
    /// The browser tab asking (its tabs share the browser's worker id; empty for a PC): what one tab holds is
    /// renewed and given back by that tab only.
    pub tab: String,
    /// The work its person has open (a browser): its tasks first; with `only`, nothing else.
    pub prefer: String,
    pub only: bool,
    /// The Capikoma Desktop's version (a PC).
    pub version: String,
    /// "Solo yo" (a PC whose person chose it): only what that person started or is on.
    pub mine: Option<Mine>,
    /// What it says it can do (`CAP_OPTS`).
    pub caps: Vec<String>,
    /// The tasks it holds while it sends their results: not handed to it again (`api/gpu/next`'s `sending`).
    pub sending: Vec<String>,
}

/// What is a person's own for a PC in "Solo yo": the works they have open now, the pages of their jobs, and the
/// upscales they asked for (`user`).
#[derive(Debug, Clone, Default)]
pub struct Mine {
    pub user: String,
    pub works: HashSet<String>,
    pub pages: HashSet<PageKey>,
}

impl Mine {
    fn has(&self, k: &PageKey) -> bool {
        self.works.contains(&k.0) || self.pages.contains(k)
    }
}

impl Hello {
    fn opens(&self, project: &str) -> bool {
        self.works.as_ref().is_none_or(|w| w.contains(project))
    }

    /// Whether it takes this work's tasks: every work it opens, or only the one open in it (`only`).
    fn serves(&self, project: &str) -> bool {
        !self.only || self.prefer.is_empty() || self.prefer == project
    }

    /// Whether a page's task is its person's, in "Solo yo" (always, otherwise).
    fn own(&self, k: &PageKey, by: Option<&str>) -> bool {
        self.mine.as_ref().is_none_or(|m| m.has(k) || by.is_some_and(|b| !b.is_empty() && b == m.user))
    }
}

/// A page key: (project, chapter, page).
pub type PageKey = (String, String, String);

/// Fragments handed out together (one PC, one round trip each way): few, so a page's fragments spread over PCs.
pub const BATCH: usize = 3;

/// A page with fragments waiting for Manga LaMa: its key and the names of those not redrawn yet.
pub type Waiting = (PageKey, Vec<String>);

/// A task held by a worker until `until`. `claimed`: taken by `claim` for a page open in a browser, not handed out
/// by `next`: the serve loop of that same browser must not get it again (all its tabs share one id).
#[derive(Debug, Clone)]
struct Lease {
    worker: String,
    tab: String,
    until: u64,
    claimed: bool,
    since: u64,
    /// What it said last (a worker that doesn't say: none).
    progress: Option<Progress>,
    /// When the tiles started, and how many it had (the pace of the time left).
    first: Option<(u64, u64)>,
}

impl Lease {
    fn new(worker: &str, tab: &str, now: u64, claimed: bool) -> Lease {
        Lease { worker: worker.to_string(), tab: tab.to_string(), until: now + lease_ms(), claimed, since: now, progress: None, first: None }
    }
}

#[derive(Default)]
struct Live {
    /// task id -> who holds it
    leases: HashMap<String, Lease>,
    workers: HashMap<String, Seen>,
    /// (worker, task id) -> until, and why: a task that failed on a worker is not handed back to it for a while
    failed: HashMap<(String, String), (u64, String)>,
    /// How long the last fragments took on a worker, s each (the time an agent is told to expect).
    took: std::collections::VecDeque<f64>,
    /// Upscales whose picture came in, kept an hour: (project, chapter, page, scale) and the job that lays it in, so
    /// the agent that asked sees that job's end (a rebase that failed left the upscale gone with no word).
    landed: HashMap<u64, (u64, String, String, String, u64, u64)>,
}

/// How many fragments' times `pace_secs` reads.
const TOOK_KEPT: usize = 20;

/// How long a task that failed on a worker waits before that worker gets it again (others may take it).
pub const FAILED_MS: u64 = 10 * 60_000;
/// After a failure of the way (a 502 while the server restarted, a dropped link): that PC tries it again this soon.
pub const FAILED_PASSING_MS: u64 = 20_000;

pub struct Gpu {
    tray_path: PathBuf,
    tokens_path: PathBuf,
    tray: Mutex<Tray>,
    tokens: Mutex<Tokens>,
    /// Where a change of the tokens goes once the Bun server keeps them (`keep_in_bun`; none in tests).
    tokens_out: std::sync::OnceLock<tokio::sync::mpsc::UnboundedSender<Tokens>>,
    live: Mutex<Live>,
}

pub fn hash(token: &str) -> String {
    Sha256::digest(token.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

impl Gpu {
    pub fn new(state_dir: &Path) -> Self {
        let tray_path = state_dir.join("gpu.json");
        let tokens_path = state_dir.join("gpu-tokens.json");
        Gpu { tray: Mutex::new(read_state(&tray_path)), tokens: Mutex::new(read_state(&tokens_path)), tokens_out: std::sync::OnceLock::new(), tray_path, tokens_path, live: Mutex::new(Live::default()) }
    }

    /// The PCs' tokens are the Bun server's (state `gpu-tokens`, brought in once from gpu-tokens.json): read now, and each
    /// change sent there.
    pub async fn keep_in_bun(&self, bun: &crate::bunstate::Bun) -> anyhow::Result<()> {
        let v: serde_json::Value = bun.load("state/gpu-tokens").await?;
        let ts: Tokens = serde_json::from_value(v).unwrap_or_default();
        tracing::info!("PCs' tokens from the Bun server: {}", ts.tokens.len());
        *self.tokens.lock().unwrap() = ts;
        let _ = self.tokens_out.set(bun.writer("state/gpu-tokens"));
        Ok(())
    }

    /// The tokens as they are now: to the Bun server when it keeps them, else (tests) to the file.
    fn keep_tokens(&self, ts: &Tokens) -> anyhow::Result<()> {
        match self.tokens_out.get() {
            Some(out) => out.send(ts.clone()).map_err(|_| anyhow::anyhow!("the task that keeps the PCs' tokens stopped")),
            None => write_atomic(&self.tokens_path, &serde_json::to_vec_pretty(ts)?),
        }
    }

    // ---- tokens

    /// A new token for a worker called `name`; the plain token is returned once and never kept.
    pub fn new_token(&self, name: &str, by: &str, user: Option<u64>) -> anyhow::Result<(Token, String)> {
        let mut b = [0u8; 24];
        getrandom::getrandom(&mut b).map_err(|e| anyhow::anyhow!("OS random generator: {e}"))?;
        let plain = format!("vw_{}", b.iter().map(|x| format!("{x:02x}")).collect::<String>());
        let mut ts = self.tokens.lock().unwrap();
        // the name is the worker's name in the tray: unique, so two PCs never share their tasks
        let base: String = name.trim().chars().take(40).collect();
        let mut name = base.clone();
        let mut n = 2;
        while ts.tokens.iter().any(|t| t.name == name) {
            name = format!("{base} {n}");
            n += 1;
        }
        let t = Token { id: plain[3..11].to_string(), name, hash: hash(&plain), created: now_ms(), by: by.into(), user };
        ts.tokens.push(t.clone());
        self.keep_tokens(&ts)?;
        Ok((t, plain))
    }

    /// Who made the token of the worker called `name` (the person whose PC it is).
    pub fn token_by(&self, name: &str) -> String {
        self.tokens.lock().unwrap().tokens.iter().find(|t| t.name == name).map(|t| t.by.clone()).unwrap_or_default()
    }

    /// The person behind the worker called `name`: the name it was made under and its account (tokens from before say only
    /// the name).
    pub fn token_owner(&self, name: &str) -> Option<(String, Option<u64>)> {
        self.tokens.lock().unwrap().tokens.iter().find(|t| t.name == name).map(|t| (t.by.clone(), t.user))
    }

    /// The worker a token's id stands for, as `next` knows it.
    pub fn worker_of_token(&self, id: &str) -> Option<String> {
        self.tokens.lock().unwrap().tokens.iter().find(|t| t.id == id).map(|t| format!("gpu:{}", t.name))
    }

    /// The worker name a token stands for.
    pub fn check_token(&self, plain: &str) -> Option<String> {
        let h = hash(plain);
        self.tokens.lock().unwrap().tokens.iter().find(|t| crate::api::ct_eq(t.hash.as_bytes(), h.as_bytes())).map(|t| t.name.clone())
    }

    pub fn tokens(&self) -> Vec<Token> {
        self.tokens.lock().unwrap().tokens.clone()
    }

    /// A token gone (`by`: only if it is theirs; None = an owner, any).
    pub fn revoke(&self, id: &str, by: Option<&str>) -> anyhow::Result<bool> {
        let mut ts = self.tokens.lock().unwrap();
        let n = ts.tokens.len();
        ts.tokens.retain(|t| !(t.id == id && by.is_none_or(|b| t.by == b)));
        self.keep_tokens(&ts)?;
        Ok(ts.tokens.len() < n)
    }

    // ---- upscales waiting

    /// `from`: `clean` upscales the page's clean view, not its raw. `only`: the worker that takes it (empty: any). In one
    /// write: a worker asking at that moment sees it whole. -> its id and the upscale of the page it replaces: one per
    /// page, asking again takes its place even while a PC is on it (that PC hears it at its next beat).
    #[allow(clippy::too_many_arguments)]
    pub fn add_upscale(&self, project: &str, chapter: &str, page: &str, scale: u64, then: &str, wallet: &str, model: &str, content: &str, by: &str, from: &str, only: &str) -> anyhow::Result<(u64, Option<Upscale>)> {
        self.add_upscale_with(project, chapter, page, scale, then, wallet, model, content, by, from, only, &UpOpts::default())
    }

    /// [`Gpu::add_upscale`] with the person's other options.
    #[allow(clippy::too_many_arguments)]
    pub fn add_upscale_with(&self, project: &str, chapter: &str, page: &str, scale: u64, then: &str, wallet: &str, model: &str, content: &str, by: &str, from: &str, only: &str, opts: &UpOpts) -> anyhow::Result<(u64, Option<Upscale>)> {
        let mut t = self.tray.lock().unwrap();
        let same = |u: &Upscale| u.project == project && u.chapter == chapter && u.page == page;
        let old = t.upscales.iter().find(|u| same(u)).cloned();
        t.upscales.retain(|u| !same(u));
        t.next += 1;
        let id = t.next;
        t.upscales.push(Upscale { id, project: project.into(), chapter: chapter.into(), page: page.into(), scale, then: then.into(), from: from.into(), wallet: wallet.into(), created: now_ms(), model: model.into(), content: content.into(), by: by.into(), only: only.into(), opts: opts.clone() });
        write_atomic(&self.tray_path, &serde_json::to_vec_pretty(&*t)?)?;
        // (the tray let go first: `next` and `status_for` take the live state, then the tray)
        drop(t);
        if let Some(o) = &old {
            self.live.lock().unwrap().leases.remove(&format!("u{}", o.id));
        }
        Ok((id, old))
    }

    /// An upscale's picture came in and `job` lays it in (see `Live::landed`).
    pub fn landed(&self, u: &Upscale, job: u64) {
        let mut l = self.live.lock().unwrap();
        let now = now_ms();
        l.landed.retain(|_, v| now.saturating_sub(v.5) < 3_600_000);
        l.landed.insert(u.id, (job, u.project.clone(), u.chapter.clone(), u.page.clone(), u.scale, now));
    }

    /// The upscales of a work that came in the last hour: (id, job, chapter, page, scale).
    pub fn landed_of(&self, project: &str) -> Vec<(u64, u64, String, String, u64)> {
        let l = self.live.lock().unwrap();
        let now = now_ms();
        let mut v: Vec<_> = l.landed.iter().filter(|(_, x)| x.1 == project && now.saturating_sub(x.5) < 3_600_000).map(|(id, x)| (*id, x.0, x.2.clone(), x.3.clone(), x.4)).collect();
        v.sort();
        v
    }

    pub fn upscale(&self, id: u64) -> Option<Upscale> {
        self.tray.lock().unwrap().upscales.iter().find(|u| u.id == id).cloned()
    }

    pub fn remove_upscale(&self, id: u64) -> anyhow::Result<()> {
        let mut t = self.tray.lock().unwrap();
        t.upscales.retain(|u| u.id != id);
        write_atomic(&self.tray_path, &serde_json::to_vec_pretty(&*t)?)?;
        // (the tray let go first: `next` and `status_for` take the live state, then the tray)
        drop(t);
        self.live.lock().unwrap().leases.remove(&format!("u{id}"));
        Ok(())
    }

    /// Upscales still waiting for a project/chapter (`None`: all).
    pub fn waiting_upscales(&self, project: Option<&str>) -> Vec<Upscale> {
        self.tray.lock().unwrap().upscales.iter().filter(|u| project.is_none_or(|p| u.project == p)).cloned().collect()
    }

    /// Forget the upscales of a work (or chapter): the person stopped them.
    pub fn cancel_upscales(&self, project: &str, chapter: Option<&str>) -> anyhow::Result<usize> {
        let mut t = self.tray.lock().unwrap();
        let n = t.upscales.len();
        t.upscales.retain(|u| !(u.project == project && chapter.is_none_or(|c| u.chapter == c)));
        write_atomic(&self.tray_path, &serde_json::to_vec_pretty(&*t)?)?;
        Ok(n - t.upscales.len())
    }

    // ---- handing out

    /// The next task for `worker`: an upscale it already holds, else up to BATCH fragments of a page waiting for Manga LaMa, else an upscale (oldest first)
    /// that no job is on, of the works it may serve. `redraws`: the pages with fragments waiting; `busy`: pages with a
    /// job queued or running. Leases are taken under the one lock: two workers (PCs or browsers) asking at once never
    /// get the same fragment.
    pub fn next(&self, worker: &str, hello: &Hello, kinds: &[&str], redraws: &[Waiting], busy: &HashSet<PageKey>) -> Option<Task> {
        let now = now_ms();
        let mut live = self.live.lock().unwrap();
        live.leases.retain(|_, l| l.until > now);
        live.failed.retain(|_, (until, _)| *until > now);
        // (what `next` handed this worker before is its own again; anything else held, a claim of its own included,
        // is not)
        let sending = |id: &str| hello.sending.iter().any(|s| s == id);
        let mine = |id: &str, l: &Live| !sending(id) && l.leases.get(id).is_some_and(|l| l.worker == worker && !l.claimed);
        let taken = |id: &str, l: &Live| sending(id) || (l.leases.contains_key(id) && !mine(id, l)) || l.failed.contains_key(&(worker.to_string(), id.to_string()));
        let mut pick: Option<Task> = None;
        let mut upscale: Option<Upscale> = None;
        if kinds.contains(&"upscale") {
            let tray = self.tray.lock().unwrap();
            // what this worker already holds first (it asked again after a restart), then the oldest free one
            let mut ups: Vec<&Upscale> = tray.upscales.iter().filter(|u| (u.only.is_empty() || u.only == worker) && u.opts.can(&u.model, &hello.caps) && hello.opens(&u.project) && hello.serves(&u.project) && hello.own(&(u.project.clone(), u.chapter.clone(), u.page.clone()), Some(&u.by)) && !taken(&format!("u{}", u.id), &live)).collect();
            ups.sort_by_key(|u| (!mine(&format!("u{}", u.id), &live), u.project != hello.prefer, u.id));
            upscale = ups.first().map(|u| (*u).clone());
        }
        // (one it already holds goes on; then Manga LaMa, seconds a page, before a queue of upscales, minutes each: a person
        // or an agent is waiting on a clean, and a chapter's upscales would hold it for hours)
        if upscale.as_ref().is_some_and(|u| mine(&format!("u{}", u.id), &live)) {
            pick = upscale.take().map(Task::Upscale);
        }
        if pick.is_none() && kinds.contains(&"redraw") {
            // the fragments it already holds first (it asked again after a restart), then the oldest page's free ones
            let mut pages: Vec<&Waiting> = redraws.iter().filter(|(k, _)| hello.opens(&k.0) && hello.serves(&k.0) && hello.own(k, None) && !busy.contains(k)).collect();
            pages.sort_by_key(|(k, names)| (!names.iter().any(|n| mine(&fragment_id(k, n), &live)), k.0 != hello.prefer, k.clone()));
            for (k, names) in pages {
                let free: Vec<String> = names.iter().filter(|n| !taken(&fragment_id(k, n), &live)).take(BATCH).cloned().collect();
                if !free.is_empty() {
                    pick = Some(Task::Redraw(k.clone(), free));
                    break;
                }
            }
        }
        if pick.is_none() {
            pick = upscale.map(Task::Upscale);
        }
        let id = pick.as_ref().map(Task::id);
        if let Some(t) = &pick {
            for l in t.lease_ids() {
                // (its own again after a restart: it keeps what it said)
                let held = live.leases.remove(&l).filter(|x| x.worker == worker);
                let mut lease = Lease::new(worker, &hello.tab, now, false);
                if let Some(h) = held {
                    (lease.since, lease.progress, lease.first) = (h.since, h.progress, h.first);
                }
                live.leases.insert(l, lease);
            }
        }
        let w = seen(&mut live, worker, hello, now);
        // (its mode is said only when it asks for work: a beat or a release leaves it)
        w.works = hello.works.clone();
        w.mine = hello.mine.is_some();
        w.doing = id;
        w.page = pick.as_ref().map(Task::page);
        pick
    }

    /// A worker says it is still there (a browser busy on a task for minutes asks nothing meanwhile): what it holds
    /// stays its own. A browser tab renews only what that tab holds (another tab that closed without a word lets its
    /// leases run out).
    pub fn beat(&self, worker: &str, hello: &Hello) {
        let now = now_ms();
        let mut live = self.live.lock().unwrap();
        for l in live.leases.values_mut() {
            if l.worker == worker && l.tab == hello.tab && l.until > now {
                l.until = now + lease_ms();
            }
        }
        seen(&mut live, worker, hello, now);
    }

    /// A PC at work says it is there, on what and how far (off its GPU's thread, every 15 s or sooner): connected, what
    /// it holds stays its own however long the page takes, and a worker that dies lets it go soon ([`BEAT_LEASE_MS`]).
    /// The answer says when the task is gone. A lease that ran out with nobody on it comes back (a network cut).
    pub fn beat_task(&self, worker: &str, hello: &Hello, id: &str, p: Progress) -> Beat {
        let now = now_ms();
        let mut live = self.live.lock().unwrap();
        let until = now + beat_lease_ms();
        for l in live.leases.values_mut() {
            if l.worker == worker && l.tab == hello.tab && l.until > now {
                l.until = until;
            }
        }
        let mut out = Beat::default();
        let upscale = id.strip_prefix('u').and_then(|n| n.parse::<u64>().ok());
        if let Some(n) = upscale {
            let task = self.tray.lock().unwrap().upscales.iter().find(|u| u.id == n).cloned();
            match (task, live.leases.get(id).filter(|l| l.until > now).map(|l| l.worker == worker)) {
                (None, _) | (_, Some(false)) => out.gone = true,
                (Some(u), None) if !u.only.is_empty() && u.only != worker => out.gone = true,
                // (a beat on its way when it failed and gave it back)
                (Some(_), None) if live.failed.contains_key(&(worker.to_string(), id.to_string())) => out.gone = true,
                (Some(_), None) => {
                    live.leases.insert(id.to_string(), Lease { until, ..Lease::new(worker, &hello.tab, now, false) });
                    out.changed = true;
                }
                (Some(_), Some(true)) => {}
            }
        }
        if !out.gone {
            if let Some(l) = live.leases.get_mut(id).filter(|_| upscale.is_some()) {
                out.changed |= l.progress.as_ref() != Some(&p);
                // (the pace from the first tile it says; a page that starts over, its fallback, from there)
                let was = l.progress.as_ref().map_or(0, |o| o.done);
                if p.stage == "upscale" && p.done > 0 && (l.first.is_none() || p.done < was) {
                    l.first = Some((now, p.done));
                }
                l.progress = Some(p);
            }
        }
        let w = seen(&mut live, worker, hello, now);
        // (a late beat leaves alone the task it is on by now)
        if !out.gone {
            w.doing = Some(id.to_string());
        } else if w.doing.as_deref() == Some(id) {
            (w.doing, w.page) = (None, None);
        }
        out
    }

    /// An upscale's truth now: who holds it and how far, who it is for, where it failed.
    pub fn upscale_now(&self, u: &Upscale) -> UpscaleNow {
        let now = now_ms();
        let id = format!("u{}", u.id);
        let live = self.live.lock().unwrap();
        let tokens = self.tokens.lock().unwrap();
        let pc_of = |worker: &str| -> OnPc {
            let name = worker.strip_prefix("gpu:");
            let t = name.and_then(|n| tokens.tokens.iter().find(|t| t.name == n));
            // (a PC of no scan of this work's: whoever asked doesn't hear whose it is)
            if live.workers.get(worker).and_then(|w| w.own.as_ref()).is_some_and(|o| !o.contains(&u.project)) {
                return OnPc { label: COMMUNITY.into(), ..Default::default() };
            }
            let label = live.workers.get(worker).map_or_else(|| name.unwrap_or(worker).to_string(), |w| w.label.clone());
            let person = t.map(|t| t.by.clone()).or_else(|| live.workers.get(worker).map(|w| w.user.clone())).unwrap_or_default();
            OnPc { pc: t.map(|t| t.id.clone()).unwrap_or_default(), label, person, ..Default::default() }
        };
        let holder = live.leases.get(&id).filter(|l| l.until > now).map(|l| {
            let mut o = OnPc { since: l.since, ..pc_of(&l.worker) };
            if let Some(p) = &l.progress {
                (o.stage, o.done, o.total, o.device) = (p.stage.clone(), p.done, p.total, p.device.clone());
                o.left = l.first.filter(|_| p.stage == "upscale").and_then(|f| left_secs(f, now, p.done, p.total));
            }
            o
        });
        let only = (!u.only.is_empty()).then(|| pc_of(&u.only));
        let failed = live.failed.iter().filter(|((_, t), (until, _))| *t == id && *until > now).max_by_key(|(_, (until, _))| *until).map(|((w, _), (until, _))| OnPc { until: *until, ..pc_of(w) });
        // (the PCs that could take it: the server's own processor worker takes Manga LaMa only, never an upscale)
        let around: Vec<&Seen> = live
            .workers
            .iter()
            .filter(|(n, w)| now.saturating_sub(w.last) < SEEN_MS && (u.only.is_empty() || **n == u.only) && !crate::cpuworker::is_it(n))
            .map(|(_, w)| w)
            .collect();
        let needs_newer = holder.is_none() && !around.is_empty() && !around.iter().any(|w| u.opts.can(&u.model, &w.caps));
        UpscaleNow { holder, only, failed, needs_newer }
    }

    /// Whether a worker connected now for `project` can resample an upscale's result (`fit`).
    pub fn can_fit(&self, project: &str) -> bool {
        let now = now_ms();
        let live = self.live.lock().unwrap();
        live.workers.values().any(|w| now.saturating_sub(w.last) < SEEN_MS && w.works.as_ref().is_none_or(|s| s.contains(project)) && w.caps.iter().any(|c| c == CAP_FIT))
    }

    /// Why it failed last on a PC (Registro).
    pub fn upscale_failure(&self, id: u64) -> Option<String> {
        let id = format!("u{id}");
        self.live.lock().unwrap().failed.iter().filter(|((_, t), _)| *t == id).max_by_key(|(_, (until, _))| *until).map(|(_, (_, why))| why.clone())
    }

    /// The leases past their time let go: -> the upscales that went back to waiting (their worker died or went quiet).
    pub fn sweep(&self) -> Vec<Upscale> {
        let now = now_ms();
        let mut live = self.live.lock().unwrap();
        let past: Vec<String> = live.leases.iter().filter(|(_, l)| l.until <= now).map(|(id, _)| id.clone()).collect();
        if past.is_empty() {
            return vec![];
        }
        live.leases.retain(|_, l| l.until > now);
        for w in live.workers.values_mut() {
            if w.doing.as_ref().is_some_and(|d| lease_ids_of(d).iter().all(|l| past.contains(l))) {
                (w.doing, w.page) = (None, None);
            }
        }
        let tray = self.tray.lock().unwrap();
        tray.upscales.iter().filter(|u| past.contains(&format!("u{}", u.id))).cloned().collect()
    }

    /// A browser tab leaves (its switch turned off, the tab closed): what that tab held free at once, and the browser
    /// gone from the list unless another of its tabs still holds something.
    pub fn bye(&self, worker: &str, tab: &str) {
        let mut live = self.live.lock().unwrap();
        live.leases.retain(|_, l| !(l.worker == worker && l.tab == tab));
        if !live.leases.values().any(|l| l.worker == worker) {
            live.workers.remove(worker);
        }
    }

    /// The fragments of one page a browser redraws because the person has it open (not handed out by `next`): of
    /// `names`, the ones nobody holds, leased to it (and to the tab in `hello`). The others are being done elsewhere
    /// (or in another tab of the same browser, which shares its id).
    pub fn claim(&self, worker: &str, hello: &Hello, k: &PageKey, names: &[String]) -> Vec<String> {
        let now = now_ms();
        let mut live = self.live.lock().unwrap();
        live.leases.retain(|_, l| l.until > now);
        let mine: Vec<String> = names.iter().filter(|n| !live.leases.contains_key(&fragment_id(k, n))).cloned().collect();
        for n in &mine {
            live.leases.insert(fragment_id(k, n), Lease::new(worker, &hello.tab, now, true));
        }
        // (on the list only while it redraws something: a page opened with nothing to take changes nothing)
        if !mine.is_empty() {
            let w = seen(&mut live, worker, hello, now);
            w.doing = Some(Task::Redraw(k.clone(), mine.clone()).id());
            w.page = Some(format!("{}/{}/{}", k.0, k.1, k.2));
        }
        mine
    }

    /// Whether a worker has this fragment of the page in hand now.
    pub fn on_a_pc(&self, k: &PageKey, name: &str) -> bool {
        let now = now_ms();
        self.live.lock().unwrap().leases.get(&fragment_id(k, name)).is_some_and(|l| l.until > now)
    }

    /// How long a fragment takes these days, s (the median of the last ones), when any was done since the server started.
    pub fn pace_secs(&self) -> Option<f64> {
        let live = self.live.lock().unwrap();
        let mut l: Vec<f64> = live.took.iter().copied().collect();
        l.sort_by(f64::total_cmp);
        l.get(l.len() / 2).copied()
    }

    /// A worker gave a task back (done or failed): free for the next one.
    pub fn release(&self, worker: &str, id: &str, done: bool, device: Option<&str>, error: &str) {
        let mut live = self.live.lock().unwrap();
        // only the release that frees the task counts it (the server and the worker may both say it ended)
        let mut held = false;
        let ids = lease_ids_of(id);
        let many = ids.len().max(1) as f64;
        let now = now_ms();
        for l in ids {
            if live.leases.get(&l).is_some_and(|x| x.worker == worker) {
                let since = live.leases.remove(&l).map_or(now, |x| x.since);
                held = true;
                if done && l.starts_with("r:") {
                    live.took.push_back(now.saturating_sub(since) as f64 / 1000.0 / many);
                    while live.took.len() > TOOK_KEPT {
                        live.took.pop_front();
                    }
                }
            }
            if !done {
                // (said in the log too: a PC's failures were only in memory, nobody could tell why an upscale fails)
                tracing::warn!("gpu: {} failed on a PC ({}): {}", l, device.unwrap_or("?"), error.chars().take(300).collect::<String>().replace('\n', " "));
                // (a failure of the way, not of the PC: the server restarting under an upload answers 502, a link drops; that
                // PC may take it again in a moment, not after FAILED_MS: Fire Punch c004 p118 waited ten minutes for one)
                let e = error.to_lowercase();
                let passing = ["502", "503", "504", "bad gateway", "connection", "timed out", "timeout", "reset by peer", "broken pipe"].iter().any(|w| e.contains(w));
                live.failed.insert((worker.to_string(), l), (now_ms() + if passing { FAILED_PASSING_MS } else { FAILED_MS }, error.chars().take(400).collect()));
            }
        }
        // (another tab of the same browser may still be on something of its own: it stays busy with that)
        let left = live.leases.iter().find(|(_, l)| l.worker == worker).map(|(id, _)| id.clone());
        let page = left.as_deref().and_then(|id| match id.strip_prefix("r:") {
            Some(k) => k.rsplit_once('#').map(|(page, _)| page.to_string()),
            None => id.strip_prefix('u').and_then(|n| n.parse::<u64>().ok()).and_then(|n| self.upscale(n)).map(|u| format!("{}/{}/{}", u.project, u.chapter, u.page)),
        });
        if let Some(w) = live.workers.get_mut(worker) {
            w.doing = left;
            w.page = page;
            w.last = now_ms();
            if done && held {
                w.done += 1;
            }
            if let Some(d) = device {
                w.device = Some(d.chars().take(80).collect());
            }
        }
    }

    pub fn status(&self) -> Value {
        self.status_for(&|_| true, None)
    }

    /// The workers' list as someone who opens only the works `ok` says sees it, the works of whose scans are `sees`
    /// (None: all, an operator's password or a server without scans). Only the workers of a person who shares a scan
    /// with them: one on another work is busy, not where nor on what (its page and task hidden, an upscale's too). A
    /// worker of no shared scan on one of their works is there as «Una PC de la comunidad», nobody's; any other is
    /// not listed. The upscales waiting and the tasks handed out are counted in their works only.
    pub fn status_for(&self, ok: &dyn Fn(&str) -> bool, sees: Option<&HashSet<String>>) -> Value {
        let now = now_ms();
        let live = self.live.lock().unwrap();
        let tray = self.tray.lock().unwrap();
        // the work of a task id: `r:<work>/…`, or the upscale's (gone: none)
        let work_of = |id: &str| -> Option<String> {
            match id.strip_prefix("r:") {
                Some(k) => k.split('/').next().map(str::to_string),
                None => id.strip_prefix('u').and_then(|n| n.parse::<u64>().ok()).and_then(|n| tray.upscales.iter().find(|u| u.id == n)).map(|u| u.project.clone()),
            }
        };
        let mut workers: Vec<&Seen> = live.workers.values().filter(|w| now.saturating_sub(w.last) < SEEN_MS).collect();
        workers.sort_by(|a, b| (&a.kind, &a.label).cmp(&(&b.kind, &b.label)));
        let tokens = self.tokens.lock().unwrap();
        let workers: Vec<Value> = workers
            .into_iter()
            .filter_map(|w| {
                let work = w.page.as_deref().and_then(|p| p.split('/').next()).map(str::to_string).or_else(|| w.doing.as_deref().and_then(work_of));
                let ours = w.doing.is_some() && work.as_deref().is_some_and(ok);
                if !shares(sees, w.own.as_ref()) {
                    return ours.then(|| json!({"name": "", "kind": w.kind, "label": COMMUNITY, "user": "", "community": true, "doing": w.doing, "page": w.page, "last": w.last, "done": 0}));
                }
                let mut v = json!(w);
                // (its token's id: the app knows its own PC by it)
                if let Some(t) = w.name.strip_prefix("gpu:").and_then(|n| tokens.tokens.iter().find(|t| t.name == n)) {
                    v["pc"] = json!(t.id);
                }
                if w.doing.is_some() && !ours {
                    v["doing"] = json!("busy");
                    v["page"] = Value::Null;
                }
                Some(v)
            })
            .collect();
        let upscales = tray.upscales.iter().filter(|u| ok(&u.project)).count();
        let leased = live.leases.iter().filter(|(id, l)| l.until > now && work_of(id).is_some_and(|p| ok(&p))).count();
        json!({"workers": workers, "upscales": upscales, "leased": leased})
    }

    /// Whether `worker` holds a task on page `k` now (a PC of the community reads and sends only the page it works on).
    pub fn holds(&self, worker: &str, k: &PageKey) -> bool {
        let now = now_ms();
        let live = self.live.lock().unwrap();
        let tray = self.tray.lock().unwrap();
        live.leases.iter().filter(|(_, l)| l.worker == worker && l.until > now).any(|(id, _)| match id.strip_prefix('u').and_then(|n| n.parse::<u64>().ok()) {
            Some(n) => tray.upscales.iter().any(|u| u.id == n && (&u.project, &u.chapter, &u.page) == (&k.0, &k.1, &k.2)),
            None => id.strip_prefix("r:").and_then(|r| r.rsplit_once('#')).is_some_and(|(page, _)| page == format!("{}/{}/{}", k.0, k.1, k.2)),
        })
    }

    /// The work of upscale `id` when `worker` holds it now.
    pub fn holds_upscale(&self, worker: &str, id: u64) -> Option<String> {
        let now = now_ms();
        let held = self.live.lock().unwrap().leases.get(&format!("u{id}")).is_some_and(|l| l.worker == worker && l.until > now);
        held.then(|| self.upscale(id).map(|u| u.project)).flatten()
    }

    /// How many workers other than `worker` are connected now (the server's own one waits while there is any).
    pub fn others_connected(&self, worker: &str) -> usize {
        let now = now_ms();
        self.live.lock().unwrap().workers.iter().filter(|(k, w)| k.as_str() != worker && now.saturating_sub(w.last) < SEEN_MS).count()
    }

    /// The other workers connected now that may take some of `projects`' work (a PC scoped to its own scans, or a
    /// browser on another work, doesn't: the server's worker stepped aside for it and Fire Punch c003's Manga LaMa waited
    /// with nobody to take it).
    pub fn others_for(&self, worker: &str, projects: &[&str]) -> usize {
        let now = now_ms();
        self.live
            .lock()
            .unwrap()
            .workers
            .iter()
            .filter(|(k, w)| k.as_str() != worker && now.saturating_sub(w.last) < SEEN_MS && !w.mine && projects.iter().any(|p| w.works.as_ref().is_none_or(|s| s.contains(*p))))
            .count()
    }

    /// Whether the server's own processor worker (cpuworker.rs: Manga LaMa only, never an upscale) is connected now.
    pub fn server_worker_connected(&self) -> bool {
        let now = now_ms();
        self.live.lock().unwrap().workers.iter().any(|(k, w)| crate::cpuworker::is_it(k) && now.saturating_sub(w.last) < SEEN_MS)
    }

    /// The workers connected now that may serve `project` (None: any), by kind: (PCs, browsers, busy).
    pub fn connected(&self, project: Option<&str>) -> (usize, usize, usize) {
        let now = now_ms();
        let live = self.live.lock().unwrap();
        let ws: Vec<&Seen> = live.workers.values().filter(|w| now.saturating_sub(w.last) < SEEN_MS && project.is_none_or(|p| w.works.as_ref().is_none_or(|s| s.contains(p)))).collect();
        (ws.iter().filter(|w| w.kind != "browser").count(), ws.iter().filter(|w| w.kind == "browser").count(), ws.iter().filter(|w| w.doing.is_some()).count())
    }

    /// What the workers' list looks like (who is connected, and how many are busy; not on what page: that moves
    /// every few seconds while PCs work): when it changes, the browsers are told (main.rs, at most every EVENT_MS)
    /// and ask for the list again.
    pub fn signature(&self) -> String {
        let now = now_ms();
        let live = self.live.lock().unwrap();
        let on: Vec<(&String, &Seen)> = live.workers.iter().filter(|(_, w)| now.saturating_sub(w.last) < SEEN_MS).collect();
        let mut ids: Vec<&str> = on.iter().map(|(id, _)| id.as_str()).collect();
        ids.sort();
        format!("{}|{}", ids.join(","), on.iter().filter(|(_, w)| w.doing.is_some()).count())
    }
}

/// How often at most the browsers are told the workers' list changed (each one asks api/gpu/status then).
pub const EVENT_MS: u64 = 10_000;

/// When to tell the browsers of a change: at once when the last word was EVENT_MS ago or more, else once that long
/// after it (the changes in between make one event).
#[derive(Default)]
pub struct Debounce {
    last: Option<u64>,
    pending: bool,
}

impl Debounce {
    /// Called every little while with whether something changed since the last call: -> tell now.
    pub fn tick(&mut self, changed: bool, now: u64) -> bool {
        self.pending |= changed;
        if self.pending && self.last.is_none_or(|l| now.saturating_sub(l) >= EVENT_MS) {
            self.pending = false;
            self.last = Some(now);
            return true;
        }
        false
    }
}

/// What a worker of no shared scan is called to whoever its work is for: not its name nor its person.
pub const COMMUNITY: &str = "Una PC de la comunidad";

/// Whether someone who sees the works of their scans `sees` shares a scan with a worker whose person's are `own` (None
/// on either side: everything, an operator's password or a server without scans).
pub fn shares(sees: Option<&HashSet<String>>, own: Option<&HashSet<String>>) -> bool {
    match (sees, own) {
        (Some(a), Some(b)) => !a.is_disjoint(b),
        _ => true,
    }
}

/// A worker's entry, made the first time it is seen, kept current after.
fn seen<'a>(live: &'a mut Live, worker: &str, hello: &Hello, now: u64) -> &'a mut Seen {
    let w = live.workers.entry(worker.to_string()).or_insert_with(|| Seen { name: worker.into(), last: now, doing: None, device: None, done: 0, kind: String::new(), user: String::new(), label: String::new(), page: None, version: String::new(), works: hello.works.clone(), own: None, mine: false, caps: vec![] });
    w.last = now;
    w.kind = if hello.kind.is_empty() { "pc".into() } else { hello.kind.clone() };
    w.user = hello.user.clone();
    w.label = if hello.label.is_empty() { worker.trim_start_matches("gpu:").to_string() } else { hello.label.clone() };
    w.own = hello.own.clone();
    if !hello.version.is_empty() {
        w.version = hello.version.clone();
    }
    // (a beat doesn't say them; what it asked for work with stands)
    if !hello.caps.is_empty() {
        w.caps = hello.caps.clone();
    }
    w
}

#[derive(Debug, Clone, PartialEq)]
pub enum Task {
    Upscale(Upscale),
    /// A page and the fragments of it handed out.
    Redraw(PageKey, Vec<String>),
}

impl Task {
    /// `u<id>`, or `r:<work>/<chapter>/<page>#<fragment>,<fragment>…`
    pub fn id(&self) -> String {
        match self {
            Task::Upscale(u) => format!("u{}", u.id),
            Task::Redraw(k, names) => format!("r:{}/{}/{}#{}", k.0, k.1, k.2, names.join(",")),
        }
    }

    fn lease_ids(&self) -> Vec<String> {
        lease_ids_of(&self.id())
    }

    /// The page it is about (`project/chapter/page`).
    pub fn page(&self) -> String {
        match self {
            Task::Upscale(u) => format!("{}/{}/{}", u.project, u.chapter, u.page),
            Task::Redraw(k, _) => format!("{}/{}/{}", k.0, k.1, k.2),
        }
    }
}

/// One fragment's lease key.
pub fn fragment_id(k: &PageKey, name: &str) -> String {
    format!("r:{}/{}/{}#{name}", k.0, k.1, k.2)
}

/// The leases a task id stands for: itself, or one per fragment of a redraw.
fn lease_ids_of(id: &str) -> Vec<String> {
    // (from the last #: a page's name may hold one, a fragment's never)
    match id.rsplit_once('#') {
        Some((page, names)) if id.starts_with("r:") => names.split(',').map(|n| format!("{page}#{n}")).collect(),
        _ => vec![id.to_string()],
    }
}

/// Every page of the library with fragments waiting for Manga LaMa (`<root>/<work>/.capikoma/pending/<chapter…>/<page>.json`)
/// and the names of those whose redraw has not arrived yet (`.capikoma/work/redraw/<chapter…>/<page>/<name>.png`, newer
/// than the list).
pub fn waiting(root: &Path) -> Vec<Waiting> {
    pending_pages(root)
        .into_iter()
        .filter_map(|k| {
            let names = missing_redraws(root, &k);
            (!names.is_empty()).then_some((k, names))
        })
        .collect()
}

/// How long the lists people see (api/gpu/status, api/activity) reuse one look at the library: many tabs asking at
/// once after an event make one scan. Handing out (`next`) always looks afresh.
pub const WAITING_MS: u64 = 1500;

/// `waiting`, looked at again only once WAITING_MS have passed: for showing, never for handing out.
pub fn waiting_cached(root: &Path) -> Vec<Waiting> {
    waiting_at(root, now_ms())
}

fn waiting_at(root: &Path, now: u64) -> Vec<Waiting> {
    static LAST: Mutex<Option<(PathBuf, u64, Vec<Waiting>)>> = Mutex::new(None);
    // (held while it looks: the others asking at once wait for that look instead of making their own)
    let mut last = LAST.lock().unwrap();
    if let Some((r, at, w)) = last.as_ref() {
        if r == root && now >= *at && now - at < WAITING_MS {
            return w.clone();
        }
    }
    let w = waiting(root);
    *last = Some((root.to_path_buf(), now, w.clone()));
    w
}

/// The fragments of a page still waiting for their redraw.
pub fn missing_redraws(root: &Path, k: &PageKey) -> Vec<String> {
    let base = root.join(&k.0).join(".capikoma");
    let list = base.join("pending").join(&k.1).join(format!("{}.json", k.2));
    let since = std::fs::metadata(&list).and_then(|m| m.modified()).ok();
    let dir = base.join("work").join("redraw").join(&k.1).join(&k.2);
    let items: Vec<Value> = std::fs::read(&list).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    items
        .iter()
        .filter_map(|i| i["name"].as_str())
        .filter(|n| {
            let got = std::fs::metadata(dir.join(format!("{n}.png"))).and_then(|m| m.modified()).ok();
            !matches!((got, since), (Some(g), Some(s)) if g >= s)
        })
        .map(str::to_string)
        .collect()
}

/// Context around a small fragment for Manga LaMa (it uses 64 px by default; a little more keeps the crop's edge out
/// of it).
pub const CROP_MARGIN: u32 = 96;
/// The most context a big fragment gets.
pub const CROP_MARGIN_MAX: u32 = 512;

/// The context a fragment's crop gives Manga LaMa: half the longest side of its outlines' box, at least
/// [`CROP_MARGIN`], at most [`CROP_MARGIN_MAX`]. Capishot's Remove tool takes its own context around a big mask
/// (more than 64 px); a crop cut 96 px past the mask left it only the edge of the drawing to redraw from.
pub fn crop_margin(polys: &Value) -> u32 {
    let Some((x0, y0, x1, y1)) = outline_box(polys) else { return CROP_MARGIN };
    (((x1 - x0).max(y1 - y0) / 2.0).ceil() as u32).clamp(CROP_MARGIN, CROP_MARGIN_MAX)
}

/// The box (x0, y0, x1, y1) around outlines (`[[x, y], …]` lists or flat `[x, y, …]`); None without points.
fn outline_box(polys: &Value) -> Option<(f64, f64, f64, f64)> {
    let mut pts: Vec<(f64, f64)> = vec![];
    for pl in polys.as_array()? {
        let a = pl.as_array()?;
        if a.first().is_some_and(Value::is_array) {
            pts.extend(a.iter().filter_map(|p| Some((p.get(0)?.as_f64()?, p.get(1)?.as_f64()?))));
        } else {
            pts.extend(a.chunks(2).filter_map(|c| Some((c.first()?.as_f64()?, c.get(1)?.as_f64()?))));
        }
    }
    if pts.is_empty() {
        return None;
    }
    let (x0, y0) = pts.iter().fold((f64::MAX, f64::MAX), |(a, b), p| (a.min(p.0), b.min(p.1)));
    let (x1, y1) = pts.iter().fold((f64::MIN, f64::MIN), |(a, b), p| (a.max(p.0), b.max(p.1)));
    Some((x0, y0, x1, y1))
}

/// The box around a fragment's outlines, grown by `margin` and kept on the page: (x, y, w, h), or None when it has no
/// points.
pub fn crop_around(polys: &Value, (pw, ph): (u32, u32), margin: u32) -> Option<(u32, u32, u32, u32)> {
    let (x0, y0, x1, y1) = outline_box(polys)?;
    let x = (x0.floor().max(0.0) as u32).saturating_sub(margin);
    let y = (y0.floor().max(0.0) as u32).saturating_sub(margin);
    let x1 = ((x1.ceil().max(0.0) as u32) + margin).min(pw);
    let y1 = ((y1.ceil().max(0.0) as u32) + margin).min(ph);
    (x1 > x && y1 > y).then_some((x, y, x1 - x, y1 - y))
}

/// An outline moved by (-dx, -dy), in the form it came.
pub fn shift_poly(pl: &Value, dx: u32, dy: u32) -> Value {
    let Some(a) = pl.as_array() else { return pl.clone() };
    if a.first().is_some_and(Value::is_array) {
        json!(a.iter().map(|p| json!([p[0].as_f64().unwrap_or(0.0) - dx as f64, p[1].as_f64().unwrap_or(0.0) - dy as f64])).collect::<Vec<_>>())
    } else {
        json!(a.iter().enumerate().map(|(i, v)| v.as_f64().unwrap_or(0.0) - if i % 2 == 0 { dx as f64 } else { dy as f64 }).collect::<Vec<_>>())
    }
}

/// One fragment of a redraw task (a pending entry, PSD px), as a worker gets it: the crop of the clean view around it
/// (Manga LaMa's context, wider for a bigger mask: [`crop_margin`]; `crop` [x, y, w, h] and its address `src`, `q` the page's query) and its outlines in the
/// crop. `polys` the outer outlines (what every worker selects; an older PC fills them whole), `holes` the inner
/// ones; `tool`: what the browser runs on that mask, Capishot's Remove tool (`paint.remove`, Manga LaMa on exactly
/// the mask); `mask`: the agent's AI mask it came from (none for the automatic flow's); `then`: the masks the tool runs
/// on next in the same crop, each `{polys, holes}` (a big mask's bands over line art, a second pass at full resolution).
pub fn redraw_item(it: &Value, size: (u32, u32), q: &str) -> Option<Value> {
    let (x, y, w, h) = crop_around(&it["polys"], size, crop_margin(&it["polys"]))?;
    let shift = |v: &Value| -> Vec<Value> { v.as_array().into_iter().flatten().map(|pl| shift_poly(pl, x, y)).collect() };
    let then: Vec<Value> = it["then"].as_array().into_iter().flatten().map(|t| json!({"polys": shift(&t["polys"]), "holes": shift(&t["holes"])})).collect();
    // (a see-through ground with its white known: the crop comes with it taken off, page.py's veil_on puts it back on landing)
    let veil = veil_query(&it["veil"]).map_or(String::new(), |v| format!("&veil={v}"));
    Some(json!({
        "name": it["name"], "polys": shift(&it["polys"]), "holes": shift(&it["holes"]), "then": then, "crop": [x, y, w, h],
        "tool": "paint.remove", "mask": it["mask"],
        "src": format!("api/gpu/crop?{q}&x={x}&y={y}&w={w}&h={h}&fmt=jpg{veil}"),
    }))
}

/// A pending entry's `veil` as `api/gpu/crop` takes it: `a,b,x0,y0,x1,y1` (a box's inside), or `a,b,cx,cy,rx,ry,deg` (a balloon's).
fn veil_query(v: &Value) -> Option<String> {
    let nums = |k: &str| -> Option<Vec<f64>> { v[k].as_array()?.iter().map(Value::as_f64).collect() };
    let (a, b) = (v["a"].as_f64()?, v["b"].as_f64()?);
    let mut all = vec![a, b];
    if let Some(bx) = nums("box") {
        all.extend(bx);
    } else {
        let e = nums("ellipse")?;
        let inset = v["in"].as_f64().unwrap_or(0.0);
        all.extend([e[0], e[1], (e[2] - inset).max(1.0), (e[3] - inset).max(1.0), e[4]]);
    }
    Some(all.iter().map(|n| format!("{n:.4}")).collect::<Vec<_>>().join(","))
}

pub fn pending_pages(root: &Path) -> Vec<PageKey> {
    let mut out = vec![];
    let Ok(works) = std::fs::read_dir(root) else { return out };
    for w in works.flatten() {
        let name = w.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let base = w.path().join(".capikoma").join("pending");
        let mut stack = vec![base.clone()];
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "json") {
                    let waiting = std::fs::read(&p).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).and_then(|v| v.as_array().map(|a| !a.is_empty())).unwrap_or(false);
                    let (Ok(rel), Some(stem)) = (p.parent().unwrap_or(&p).strip_prefix(&base), p.file_stem()) else { continue };
                    let ch = rel.to_string_lossy().replace('\\', "/");
                    if waiting && !ch.is_empty() {
                        out.push((name.clone(), ch, stem.to_string_lossy().to_string()));
                    }
                }
            }
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {

    #[test]
    fn the_servers_own_worker_sees_whether_another_is_connected() {
        let d = std::env::temp_dir().join(format!("capikoma-gpu-others-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let g = Gpu::new(&d);
        let ours = "gpu:Servidor (CPU)";
        g.beat(ours, &Hello { kind: "pc".into(), ..Default::default() });
        assert_eq!(g.others_connected(ours), 0, "alone: it works");
        g.beat("gpu:PC de Ana", &Hello { kind: "pc".into(), ..Default::default() });
        assert_eq!(g.others_connected(ours), 1, "a PC's GPU goes first");
        assert_eq!(g.others_connected("gpu:PC de Ana"), 1);
        assert_eq!(g.others_for(ours, &["fp"]), 1, "Ana's PC takes any work: it goes first");
        // (a PC that takes only its scan's works: the server's worker doesn't wait for it on another work)
        let scoped = Hello { kind: "pc".into(), works: Some(["suyo".to_string()].into_iter().collect()), ..Default::default() };
        let _ = g.next("gpu:PC de Ana", &scoped, &["redraw"], &[], &HashSet::new());
        assert_eq!(g.others_for(ours, &["fp"]), 0, "nobody else takes fp's");
        assert_eq!(g.others_for(ours, &["suyo"]), 1);
    }

    use super::*;

    #[test]
    fn a_fragments_pace_comes_from_the_ones_done() {
        let dir = std::env::temp_dir().join(format!("capikoma-pace-{}", std::process::id()));
        let g = Gpu::new(&dir);
        assert!(g.pace_secs().is_none());
        let k: PageKey = ("o".into(), "t01".into(), "p001".into());
        let hello = Hello::default();
        assert_eq!(g.claim("w", &hello, &k, &["fragment_1_1".to_string()]).len(), 1);
        assert!(g.on_a_pc(&k, "fragment_1_1") && !g.on_a_pc(&k, "fragment_2_1"));
        g.release("w", &fragment_id(&k, "fragment_1_1"), true, None, "");
        assert!(!g.on_a_pc(&k, "fragment_1_1"));
        assert!(g.pace_secs().is_some_and(|s| s < 5.0));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_fragment_crop_holds_its_outline_with_room_and_stays_on_the_page() {
        let polys = json!([[[100, 200], [180, 200], [180, 260]], [[150, 300], [160, 310]]]);
        assert_eq!(crop_around(&polys, (1000, 1000), 96), Some((4, 104, 272, 302)));
        assert_eq!(crop_around(&json!([[10, 20, 50, 40]]), (60, 1000), 96), Some((0, 0, 60, 136)), "flat lists, clipped to the page");
        assert_eq!(crop_around(&json!([[]]), (100, 100), 96), None);
        assert_eq!(shift_poly(&json!([[100, 200], [180, 260]]), 4, 104), json!([[96.0, 96.0], [176.0, 156.0]]));
        assert_eq!(shift_poly(&json!([10, 20, 50, 40]), 10, 20), json!([0.0, 0.0, 40.0, 20.0]));
    }

    #[test]
    fn a_bigger_mask_gets_more_context_up_to_a_limit() {
        let rect = |w: u32, h: u32| json!([[[1000, 1000], [1000 + w, 1000], [1000 + w, 1000 + h], [1000, 1000 + h]]]);
        assert_eq!(crop_margin(&rect(40, 30)), CROP_MARGIN, "a small one: the least");
        assert_eq!(crop_margin(&rect(250, 569)), 285, "the narration over a face (pruebas-dn t01 p001): half its height");
        assert_eq!(crop_margin(&rect(3000, 200)), CROP_MARGIN_MAX, "a huge one: capped");
        assert_eq!(crop_margin(&json!([])), CROP_MARGIN);
        // the crop of a tall mask near the page's edge: the margin on every side, clipped to the page
        let it = json!({"name": "fragment_9_1", "polys": [[[50, 900], [300, 900], [300, 1469], [50, 1469]]]});
        assert_eq!(redraw_item(&it, (1725, 2475), "q").unwrap()["crop"], json!([0, 615, 585, 1139]));
    }

    #[test]
    fn a_redraw_item_asks_for_its_crop_with_the_veil_off() {
        let it = json!({"name": "fragment_4_1", "n": 4, "k": 1, "mask": "m3", "polys": [[[100, 100], [200, 100], [200, 200]]], "holes": [],
                        "veil": {"a": 190.0, "b": 0.25, "box": [90, 90, 210, 210]}});
        let got = redraw_item(&it, (800, 800), "p=w").unwrap();
        assert!(got["src"].as_str().unwrap().ends_with("&fmt=jpg&veil=190.0000,0.2500,90.0000,90.0000,210.0000,210.0000"), "{}", got["src"]);
        let round = json!({"a": 190.0, "b": 0.25, "ellipse": [50.0, 60.0, 20.0, 30.0, 1.0], "in": 5.0});
        assert_eq!(veil_query(&round).unwrap(), "190.0000,0.2500,50.0000,60.0000,15.0000,25.0000,1.0000");
    }

    #[test]
    fn a_redraw_item_carries_its_mask_outlines_holes_and_tool_in_its_crop() {
        let it = json!({"name": "fragment_4_2", "n": 4, "k": 2, "mask": "m3", "tool": "paint.remove",
            "polys": [[[200, 300], [400, 300], [400, 500], [200, 500]]], "holes": [[[250, 350], [350, 350], [350, 450], [250, 450]]]});
        let got = redraw_item(&it, (2000, 3000), "p=w&ch=c1&pg=p1").unwrap();
        // a 200 px mask: 100 px of context
        assert_eq!(got["crop"], json!([100, 200, 400, 400]));
        assert_eq!(got["polys"], json!([[[100.0, 100.0], [300.0, 100.0], [300.0, 300.0], [100.0, 300.0]]]));
        assert_eq!(got["holes"], json!([[[150.0, 150.0], [250.0, 150.0], [250.0, 250.0], [150.0, 250.0]]]));
        assert_eq!((got["tool"].as_str(), got["mask"].as_str(), got["name"].as_str()), (Some("paint.remove"), Some("m3"), Some("fragment_4_2")));
        assert_eq!(got["src"], "api/gpu/crop?p=w&ch=c1&pg=p1&x=100&y=200&w=400&h=400&fmt=jpg");
        assert_eq!(got["then"], json!([]));
        // a big mask's follow-up bands: in the same crop
        let big = json!({"name": "fragment_5_1", "polys": [[[200, 300], [400, 300], [400, 500], [200, 500]]],
            "then": [{"polys": [[[200, 400], [400, 400], [400, 500], [200, 500]]], "holes": []}]});
        let got = redraw_item(&big, (2000, 3000), "q").unwrap();
        assert_eq!(got["then"], json!([{"polys": [[[100.0, 200.0], [300.0, 200.0], [300.0, 300.0], [100.0, 300.0]]], "holes": []}]));
        // the automatic flow's (no mask, no holes): the same tool, on its outlines; nothing to redraw without them
        let old = redraw_item(&json!({"name": "fragment_1_1", "polys": [[[10, 10], [20, 10], [20, 20]]]}), (100, 100), "q").unwrap();
        assert_eq!((old["tool"].as_str(), old["mask"].is_null(), old["holes"].as_array().map(Vec::len)), (Some("paint.remove"), true, Some(0)));
        assert!(redraw_item(&json!({"name": "fragment_1_1", "polys": []}), (100, 100), "q").is_none());
    }

    fn tmp() -> PathBuf {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let d = std::env::temp_dir().join(format!("capikoma-gpu-{}-{}-{n}", std::process::id(), now_ms()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn k(p: &str, ch: &str, pg: &str) -> PageKey {
        (p.into(), ch.into(), pg.into())
    }

    #[test]
    fn tokens_are_kept_hashed_and_check_back_to_their_name() {
        let d = tmp();
        let g = Gpu::new(&d);
        let (t, plain) = g.new_token("PC de Luis", "owner", None).unwrap();
        assert!(plain.starts_with("vw_") && plain.len() > 40);
        let saved = std::fs::read_to_string(d.join("gpu-tokens.json")).unwrap();
        assert!(!saved.contains(&plain), "the plain token is never written");
        assert_eq!(Gpu::new(&d).check_token(&plain).as_deref(), Some("PC de Luis"), "survives a restart");
        assert!(g.check_token("vw_wrong").is_none());
        assert!(!g.revoke(&t.id, Some("someone else")).unwrap(), "a member revokes only their own");
        assert!(g.revoke(&t.id, Some("owner")).unwrap());
        assert!(g.check_token(&plain).is_none());
        let (a, _) = g.new_token("PC", "x", None).unwrap();
        let (b, _) = g.new_token("PC", "y", None).unwrap();
        assert_eq!((a.name.as_str(), b.name.as_str()), ("PC", "PC 2"), "two PCs never share a name (nor their tasks)");
    }

    #[test]
    fn two_workers_never_get_the_same_task() {
        let g = Gpu::new(&tmp());
        g.add_upscale("w", "c1", "p001", 2, "auto:all,local", "studio", "", "", "", "", "").unwrap().0;
        let f = |n: usize| (1..=n).map(|i| format!("fragment_{i}_1")).collect::<Vec<_>>();
        let redraws = vec![(k("w", "c1", "p002"), f(1)), (k("w", "c1", "p003"), f(1))];
        let none = HashSet::new();
        let a = g.next("A", &Hello::default(), &["upscale", "redraw"], &redraws, &none).unwrap();
        let b = g.next("B", &Hello::default(), &["upscale", "redraw"], &redraws, &none).unwrap();
        let c = g.next("C", &Hello::default(), &["upscale", "redraw"], &redraws, &none).unwrap();
        // (Manga LaMa before a queue of upscales: seconds against minutes)
        assert_eq!(a, Task::Redraw(k("w", "c1", "p002"), f(1)));
        assert_eq!(b, Task::Redraw(k("w", "c1", "p003"), f(1)));
        assert!(matches!(c, Task::Upscale(_)), "an upscale when no fragment waits");
        // (one already held goes on, even with fragments waiting: it's minutes of work)
        assert_eq!(g.next("C", &Hello::default(), &["upscale", "redraw"], &[(k("w", "c1", "p004"), f(1))], &none).unwrap().id(), c.id());
        assert!(g.next("D", &Hello::default(), &["upscale", "redraw"], &redraws, &none).is_none());
        // A asks again (restarted): it gets its own task back, not a new one
        assert_eq!(g.next("A", &Hello::default(), &["upscale", "redraw"], &redraws, &none).unwrap().id(), a.id());
        g.release("A", &a.id(), true, Some("NVIDIA GeForce RTX 3060"), "");
        g.release("A", &a.id(), true, None, "");
        assert_eq!(g.status()["workers"].as_array().unwrap().iter().find(|w| w["name"] == "A").unwrap()["done"], 1, "counted once");
        g.release("B", &b.id(), false, None, "");
        // (A's fragment is done: only p003 waits now)
        let left = &redraws[1..];
        assert_eq!(g.next("D", &Hello::default(), &["redraw"], left, &none).unwrap(), b, "released: free for another");
        g.release("D", &b.id(), false, None, "");
        assert_ne!(g.next("D", &Hello::default(), &["redraw"], left, &none).map(|t| t.id()), Some(b.id()), "failed on D: not D's again for a while");
        assert_eq!(g.next("B2", &Hello::default(), &["redraw"], left, &none).unwrap(), b, "another worker may try it");
    }

    #[test]
    fn an_old_worker_doesnt_take_what_it_would_ignore() {
        let dir = std::env::temp_dir().join(format!("capikoma-gpu-caps-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let g = Gpu::new(&dir);
        let none = HashSet::new();
        let plain = g.add_upscale("p", "c", "a", 2, "rebase", "studio", "auto", "auto", "ana", "", "").unwrap().0;
        let reduced = g.add_upscale_with("p", "c", "b", 4, "rebase", "studio", "auto", "auto", "ana", "", "", &UpOpts { reduce: "real".into(), ..Default::default() }).unwrap().0;
        let manga = g.add_upscale("p", "c", "d", 2, "rebase", "studio", "manga", "auto", "ana", "", "").unwrap().0;
        let old = Hello::default();
        let new = Hello { caps: vec![CAP_OPTS.to_string()], ..Default::default() };
        // (an old one takes the plain one and then nothing)
        assert!(matches!(g.next("old", &old, &["upscale"], &[], &none), Some(Task::Upscale(u)) if u.id == plain));
        g.remove_upscale(plain).unwrap();
        assert!(g.next("old", &old, &["upscale"], &[], &none).is_none(), "it can't do either");
        assert!(g.upscale_now(&g.upscale(reduced).unwrap()).needs_newer, "and the row says what it waits for");
        // (a new one takes them, what was asked with it)
        let Some(Task::Upscale(u)) = g.next("new", &new, &["upscale"], &[], &none) else { panic!("nothing for a new worker") };
        assert_eq!((u.id, u.opts.reduce.as_str()), (reduced, "real"));
        assert!(!g.upscale_now(&u).needs_newer, "a new one is here");
        g.remove_upscale(reduced).unwrap();
        assert!(matches!(g.next("new", &new, &["upscale"], &[], &none), Some(Task::Upscale(u)) if u.id == manga));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_a_pc_that_can_resample_takes_a_fit() {
        let g = Gpu::new(&tmp());
        let none = HashSet::new();
        let fit = g.add_upscale_with("p", "c", "a", 2, "rebase", "studio", "auto", "auto", "ana", "", "", &UpOpts { reduce: "real".into(), fit: "raw:1".into(), ..Default::default() }).unwrap().0;
        assert!(!g.can_fit("p"), "nobody connected");
        // (the letterer's PC: options yes, its Capishot without image.imageSize)
        let opts = Hello { caps: vec![CAP_OPTS.to_string()], ..Default::default() };
        assert!(g.next("gpu:PC vieja", &opts, &["upscale"], &[], &none).is_none());
        assert!(!g.can_fit("p"));
        assert!(g.upscale_now(&g.upscale(fit).unwrap()).needs_newer, "the row says it waits for a newer PC");
        let both = Hello { caps: vec![CAP_OPTS.to_string(), CAP_FIT.to_string()], ..Default::default() };
        assert!(matches!(g.next("gpu:PC nueva", &both, &["upscale"], &[], &none), Some(Task::Upscale(u)) if u.id == fit));
        assert!(g.can_fit("p"));
    }

    #[test]
    fn a_pc_says_its_version_and_keeps_it_on_its_beats() {
        let g = Gpu::new(&tmp());
        let none = HashSet::new();
        let v = |g: &Gpu| g.status()["workers"].as_array().unwrap().iter().find(|x| x["name"] == "gpu:PC").unwrap()["version"].clone();
        g.next("gpu:PC", &Hello::default(), &["redraw"], &[], &none);
        assert!(v(&g).is_null(), "an old worker says none");
        g.next("gpu:PC", &Hello { version: "0.9.1".into(), ..Default::default() }, &["redraw"], &[], &none);
        g.beat("gpu:PC", &Hello::default());
        assert_eq!(v(&g), "0.9.1");
    }

    #[test]
    fn a_browser_serves_only_the_works_its_person_opens() {
        let g = Gpu::new(&tmp());
        g.add_upscale("secret", "c1", "p001", 2, "auto:all,local", "studio", "", "", "", "", "").unwrap().0;
        let w = vec![(k("secret", "c1", "p002"), vec!["fragment_1_1".to_string()]), (k("open", "c1", "p001"), vec!["fragment_1_1".to_string()])];
        let none = HashSet::new();
        let b = Hello { kind: "browser".into(), user: "ana".into(), label: "Chrome".into(), works: Some(["open".to_string()].into()), ..Default::default() };
        assert_eq!(g.next("web:ana:1", &b, &["upscale", "redraw"], &w, &none), Some(Task::Redraw(k("open", "c1", "p001"), vec!["fragment_1_1".into()])));
        assert!(g.next("web:ana:1", &b, &["upscale", "redraw"], &w, &none).is_some(), "its own task back");
        assert!(g.next("web:ana:2", &b, &["upscale", "redraw"], &w, &none).is_none(), "the rest is of a work it can't open");
        assert!(g.next("gpu:PC", &Hello::default(), &["upscale", "redraw"], &w, &none).is_some(), "a PC serves every work");
        assert_eq!(g.connected(Some("secret")), (1, 0, 1), "the browser does not count for a work it can't serve");
        assert_eq!(g.connected(None), (1, 2, 2), "both browser tabs count");
        let st = g.status();
        let ana = st["workers"].as_array().unwrap().iter().find(|x| x["name"] == "web:ana:1").unwrap().clone();
        assert_eq!((ana["user"].as_str(), ana["page"].as_str()), (Some("ana"), Some("open/c1/p001")));
        g.bye("web:ana:1", "");
        assert_eq!(g.connected(None), (1, 1, 1), "gone at once");
        assert!(g.next("web:ana:2", &b, &["redraw"], &w, &none).is_some(), "what it held is free");
    }

    #[test]
    fn a_page_open_in_a_browser_and_the_queue_never_share_a_fragment() {
        let g = Gpu::new(&tmp());
        let names: Vec<String> = (1..=4).map(|i| format!("fragment_{i}_1")).collect();
        let w = vec![(k("w", "c1", "p001"), names.clone())];
        let none = HashSet::new();
        let pc = g.next("gpu:PC", &Hello::default(), &["redraw"], &w, &none).unwrap();
        let Task::Redraw(_, took) = &pc else { panic!() };
        let here = Hello { kind: "browser".into(), ..Default::default() };
        let mine = g.claim("web:ana:1", &here, &k("w", "c1", "p001"), &names);
        assert_eq!(mine, names[3..].to_vec(), "the open page's browser takes only what the PC does not hold");
        assert!(took.iter().all(|n| !mine.contains(n)));
        assert!(g.next("gpu:PC2", &Hello::default(), &["redraw"], &w, &none).is_none(), "all held");
        assert!(g.claim("web:ana:1", &here, &k("w", "c1", "p001"), &names).is_empty(), "held already (another tab of it): not twice");
        g.beat("web:ana:1", &here);
        assert_eq!(g.connected(None).2, 2);
    }

    #[test]
    fn an_upscale_being_sent_is_not_handed_again_to_its_pc() {
        let g = Gpu::new(&tmp());
        let none = HashSet::new();
        let a = g.add_upscale("w", "c1", "p001", 4, "rebase", "studio", "auto", "auto", "ana", "", "").unwrap().0;
        let b = g.add_upscale("w", "c1", "p002", 4, "rebase", "studio", "auto", "auto", "ana", "", "").unwrap().0;
        let pc = Hello { kind: "pc".into(), ..Default::default() };
        assert!(matches!(g.next("gpu:PC", &pc, &["upscale"], &[], &none), Some(Task::Upscale(u)) if u.id == a));
        // asked again: the one it holds, as after a restart
        assert!(matches!(g.next("gpu:PC", &pc, &["upscale"], &[], &none), Some(Task::Upscale(u)) if u.id == a));
        // while it sends a's result: the next page, and a stays its own
        let sending = Hello { sending: vec![format!("u{a}")], ..pc.clone() };
        assert!(matches!(g.next("gpu:PC", &sending, &["upscale"], &[], &none), Some(Task::Upscale(u)) if u.id == b));
        assert!(g.next("gpu:Otra", &Hello { kind: "pc".into(), ..Default::default() }, &["upscale"], &[], &none).is_none(), "neither to another PC");
    }

    #[test]
    fn what_a_browser_claimed_for_an_open_page_is_not_handed_to_its_own_serve_loop() {
        let g = Gpu::new(&tmp());
        let names: Vec<String> = (1..=4).map(|i| format!("fragment_{i}_1")).collect();
        let more: Vec<String> = vec!["fragment_1_1".into()];
        let w = vec![(k("w", "c1", "p001"), names.clone()), (k("w", "c1", "p002"), more.clone())];
        let none = HashSet::new();
        let br = Hello { kind: "browser".into(), user: "ana".into(), ..Default::default() };
        // the page open in one tab: all 4 claimed; the serve loop of the same browser (same id) goes to the next page
        assert_eq!(g.claim("web:ana:1", &br, &k("w", "c1", "p001"), &names), names);
        assert_eq!(g.next("web:ana:1", &br, &["redraw"], &w, &none), Some(Task::Redraw(k("w", "c1", "p002"), more.clone())));
        assert_eq!(g.next("web:ana:1", &br, &["redraw"], &w, &none), Some(Task::Redraw(k("w", "c1", "p002"), more.clone())), "what next handed it is its own again");
        assert!(g.next("gpu:PC", &Hello::default(), &["redraw"], &w, &none).is_none(), "nor to a PC");
        // given back (the tab closed before they arrived): free for anyone again
        g.release("web:ana:1", &Task::Redraw(k("w", "c1", "p001"), names.clone()).id(), false, None, "");
        assert_eq!(g.next("gpu:PC", &Hello::default(), &["redraw"], &w, &none), Some(Task::Redraw(k("w", "c1", "p001"), names[..BATCH].to_vec())));
    }

    #[test]
    fn one_tab_leaving_never_frees_what_another_tab_of_the_browser_holds() {
        let g = Gpu::new(&tmp());
        let names: Vec<String> = (1..=2).map(|i| format!("fragment_{i}_1")).collect();
        let w = vec![(k("w", "c1", "p001"), names.clone()), (k("w", "c1", "p002"), names.clone())];
        let none = HashSet::new();
        let tab = |t: &str| Hello { kind: "browser".into(), user: "ana".into(), tab: t.into(), ..Default::default() };
        // tab A serves the team, tab B has p002 open and redraws it
        let a = g.next("web:ana:1", &tab("A"), &["redraw"], &w, &none).unwrap();
        assert_eq!(a, Task::Redraw(k("w", "c1", "p001"), names.clone()));
        assert_eq!(g.claim("web:ana:1", &tab("B"), &k("w", "c1", "p002"), &names), names);
        // B's redraw ends: the browser is still busy with A's task
        g.release("web:ana:1", &Task::Redraw(k("w", "c1", "p002"), names.clone()).id(), true, None, "");
        assert_eq!(g.connected(None), (0, 1, 1));
        assert_eq!(g.status()["workers"].as_array().unwrap().iter().find(|x| x["name"] == "web:ana:1").unwrap()["page"], "w/c1/p001");
        assert_eq!(g.claim("web:ana:1", &tab("B"), &k("w", "c1", "p002"), &names), names, "opened again");
        // B closes (or was waiting on the lock): only what B held is free, A's task and A's entry stay
        g.bye("web:ana:1", "B");
        assert_eq!(g.connected(None), (0, 1, 1), "still on the list");
        assert_eq!(g.next("gpu:PC", &Hello::default(), &["redraw"], &w, &none), Some(Task::Redraw(k("w", "c1", "p002"), names.clone())), "B's fragments free, A's not");
        assert!(g.next("gpu:PC2", &Hello::default(), &["redraw"], &w, &none).is_none());
        // A stops: what it held is free and the browser leaves the list
        g.bye("web:ana:1", "A");
        assert_eq!(g.connected(None).1, 0);
        assert_eq!(g.next("gpu:PC2", &Hello::default(), &["redraw"], &w, &none), Some(a));
    }

    #[test]
    fn a_tab_that_takes_over_serving_owns_what_the_closed_one_was_handed() {
        let g = Gpu::new(&tmp());
        let w = vec![(k("w", "c1", "p001"), vec!["fragment_1_1".to_string()])];
        let none = HashSet::new();
        let tab = |t: &str| Hello { kind: "browser".into(), user: "ana".into(), tab: t.into(), ..Default::default() };
        let a = g.next("web:ana:1", &tab("A"), &["redraw"], &w, &none).unwrap();
        // A crashed without a word; B takes the lock and asks: the same task, now B's (B's beat renews it, B's bye frees it)
        assert_eq!(g.next("web:ana:1", &tab("B"), &["redraw"], &w, &none), Some(a.clone()));
        g.bye("web:ana:1", "A");
        assert!(g.next("gpu:PC", &Hello::default(), &["redraw"], &w, &none).is_none(), "A's bye no longer frees it");
        g.bye("web:ana:1", "B");
        assert_eq!(g.next("gpu:PC", &Hello::default(), &["redraw"], &w, &none), Some(a));
    }

    #[test]
    fn a_pc_in_solo_yo_takes_only_its_persons_pages_and_upscales() {
        let g = Gpu::new(&tmp());
        g.add_upscale("w", "c1", "p001", 2, "rebase", "studio", "", "", "beto", "", "").unwrap().0;
        g.add_upscale("w", "c1", "p002", 2, "rebase", "studio", "", "", "ana", "", "").unwrap().0;
        let w = vec![(k("other", "c1", "p001"), vec!["fragment_1_1".to_string()]), (k("job", "c1", "p004"), vec!["fragment_1_1".to_string()]), (k("open", "c1", "p009"), vec!["fragment_1_1".to_string()])];
        let none = HashSet::new();
        let mine = Mine { user: "ana".into(), works: ["open".to_string()].into(), pages: [k("job", "c1", "p004")].into() };
        let ana = Hello { kind: "pc".into(), user: "ana".into(), mine: Some(mine), ..Default::default() };
        let up = g.next("gpu:PC de Ana", &ana, &["upscale"], &w, &none).unwrap();
        assert!(matches!(&up, Task::Upscale(u) if u.page == "p002"), "the upscale she asked for, not beto's older one: {up:?}");
        g.remove_upscale(match &up { Task::Upscale(u) => u.id, _ => 0 }).unwrap();
        assert!(g.next("gpu:PC de Ana", &ana, &["upscale"], &w, &none).is_none(), "beto's is not hers");
        let a = g.next("gpu:PC de Ana", &ana, &["redraw"], &w, &none).unwrap();
        let b = g.next("gpu:PC de Ana 2", &ana, &["redraw"], &w, &none).unwrap();
        let mut got = [a.page(), b.page()];
        got.sort();
        assert_eq!(got, ["job/c1/p004".to_string(), "open/c1/p009".to_string()], "her job's page and the work she has open");
        assert!(g.next("gpu:PC de Ana 3", &ana, &["redraw"], &w, &none).is_none(), "nothing of others' works");
        // the studio scope takes the rest
        assert_eq!(g.next("gpu:PC", &Hello::default(), &["redraw"], &w, &none).unwrap().page(), "other/c1/p001");
    }

    #[test]
    fn someone_who_opens_one_work_sees_workers_elsewhere_busy_but_not_where() {
        let g = Gpu::new(&tmp());
        g.add_upscale("secret", "c1", "p001", 2, "auto:all,local", "studio", "", "", "", "", "").unwrap().0;
        g.add_upscale("open", "c1", "p002", 2, "auto:all,local", "studio", "", "", "", "", "").unwrap().0;
        let w = vec![(k("secret", "c003", "p012"), vec!["fragment_1_1".to_string()]), (k("open", "c1", "p001"), vec!["fragment_1_1".to_string()])];
        let none = HashSet::new();
        let up = g.next("gpu:A", &Hello::default(), &["upscale"], &w, &none).unwrap();
        assert!(matches!(&up, Task::Upscale(u) if u.project == "secret"));
        g.next("gpu:B", &Hello::default(), &["redraw"], &w, &none).unwrap();
        g.next("gpu:C", &Hello::default(), &["redraw"], &w, &none).unwrap();
        g.next("gpu:D", &Hello::default(), &["redraw"], &[], &none);
        let only = |p: &str| p == "open";
        let st = g.status_for(&only, None);
        let by = |n: &str| st["workers"].as_array().unwrap().iter().find(|x| x["name"] == n).unwrap().clone();
        for hidden in ["gpu:A", "gpu:C"] {
            assert_eq!((by(hidden)["doing"].as_str(), by(hidden)["page"].as_str()), (Some("busy"), None), "{hidden}: an upscale or a redraw in a work it can't open");
        }
        assert_eq!(by("gpu:B")["page"], "open/c1/p001", "pages in order: B took the open work's");
        assert_eq!(by("gpu:B")["doing"], "r:open/c1/p001#fragment_1_1");
        assert!(by("gpu:D")["doing"].is_null(), "an idle one stays idle");
        assert_eq!((st["upscales"].as_u64(), st["leased"].as_u64()), (Some(1), Some(1)), "counted in its works only");
        let all = g.status();
        assert_eq!((all["upscales"].as_u64(), all["leased"].as_u64()), (Some(2), Some(3)));
        assert_eq!(all["workers"].as_array().unwrap().iter().find(|x| x["name"] == "gpu:A").unwrap()["page"], "secret/c1/p001");
    }

    #[test]
    fn only_the_pcs_of_a_shared_scan_are_listed_and_one_on_their_work_is_nobodys() {
        let g = Gpu::new(&tmp());
        let w = vec![(k("secret", "c1", "p001"), vec!["fragment_1_1".to_string()]), (k("open", "c1", "p001"), vec!["fragment_1_1".to_string()]), (k("open", "c1", "p002"), vec!["fragment_1_1".to_string()])];
        let none = HashSet::new();
        let pc = |user: &str, own: &[&str], works: Option<&[&str]>| Hello { kind: "pc".into(), user: user.into(), own: Some(own.iter().map(|s| s.to_string()).collect()), works: works.map(|w| w.iter().map(|s| s.to_string()).collect()), ..Default::default() };
        // A: of another scan, in it; B: of the viewer's scan; C: of another scan in «Todo Capikoma», on the viewer's work; D: another scan's, idle
        assert_eq!(g.next("gpu:A", &pc("al", &["secret"], Some(&["secret"])), &["redraw"], &w, &none).unwrap().page(), "secret/c1/p001");
        assert_eq!(g.next("gpu:B", &pc("bea", &["open"], Some(&["open"])), &["redraw"], &w, &none).unwrap().page(), "open/c1/p001");
        assert_eq!(g.next("gpu:C", &pc("cata", &["secret"], None), &["redraw"], &w, &none).unwrap().page(), "open/c1/p002");
        g.next("gpu:D", &pc("dora", &["other"], Some(&["other"])), &["redraw"], &w, &none);
        let sees: HashSet<String> = ["open".to_string(), "mine".to_string()].into();
        let st = g.status_for(&|p| sees.contains(p), Some(&sees));
        let list = st["workers"].as_array().unwrap();
        assert_eq!(list.len(), 2, "B and the community's C: {list:?}");
        assert!(list.iter().any(|x| x["name"] == "gpu:B" && x["user"] == "bea"));
        let c = list.iter().find(|x| x["community"] == true).unwrap();
        assert_eq!((c["label"].as_str(), c["user"].as_str(), c["name"].as_str(), c["page"].as_str()), (Some(COMMUNITY), Some(""), Some(""), Some("open/c1/p002")));
        // a beat says nothing of its mode: C keeps taking what its mode says
        g.beat("gpu:C", &pc("cata", &["secret"], Some(&["secret"])));
        assert_eq!(g.connected(Some("open")).0, 2, "B, and C still in «Todo Capikoma»");
        // operators (no list) see them all, by name
        assert_eq!(g.status()["workers"].as_array().unwrap().len(), 4);
        // C reaches only the page it holds
        assert!(g.holds("gpu:C", &k("open", "c1", "p002")) && !g.holds("gpu:C", &k("open", "c1", "p001")) && !g.holds("gpu:B", &k("open", "c1", "p002")));
    }

    #[test]
    fn whoever_asked_hears_a_pc_of_another_scan_as_the_communitys() {
        let g = Gpu::new(&tmp());
        let (id, _) = g.add_upscale("open", "c1", "p001", 2, "rebase", "studio", "", "", "bea", "", "").unwrap();
        let (_, _) = g.new_token("PC de Cata", "cata", None).unwrap();
        let cata = Hello { kind: "pc".into(), user: "cata".into(), own: Some(["secret".to_string()].into()), ..Default::default() };
        g.next("gpu:PC de Cata", &cata, &["upscale"], &[], &HashSet::new()).unwrap();
        assert_eq!(g.holds_upscale("gpu:PC de Cata", id).as_deref(), Some("open"));
        assert_eq!(g.holds_upscale("gpu:Otra", id), None);
        let h = g.upscale_now(&g.upscale(id).unwrap()).holder.unwrap();
        assert_eq!((h.label.as_str(), h.person.as_str(), h.pc.as_str()), (COMMUNITY, "", ""));
        // the same PC of the work's scan says whose it is
        let mine = Hello { own: Some(["open".to_string()].into()), ..cata };
        g.beat("gpu:PC de Cata", &mine);
        let h = g.upscale_now(&g.upscale(id).unwrap()).holder.unwrap();
        assert_eq!((h.label.as_str(), h.person.as_str()), ("PC de Cata", "cata"));
    }

    #[test]
    fn the_list_is_told_on_comings_goings_and_busy_counts_at_most_every_ten_seconds() {
        let g = Gpu::new(&tmp());
        let names: Vec<String> = (1..=6).map(|i| format!("fragment_{i}_1")).collect();
        let w = vec![(k("w", "c1", "p001"), names.clone())];
        let none = HashSet::new();
        let empty = g.signature();
        let a = g.next("gpu:A", &Hello::default(), &["redraw"], &w, &none).unwrap();
        let one = g.signature();
        assert_ne!(empty, one, "a worker came");
        // A finishes and takes the next fragments of the same page right away: the page moves, the list does not
        g.release("gpu:A", &a.id(), true, None, "");
        let b = g.next("gpu:A", &Hello::default(), &["redraw"], &w, &none).unwrap();
        assert_eq!(g.signature(), one);
        // a page opened with nothing left to take does not put the browser on the list
        let br = Hello { kind: "browser".into(), tab: "t".into(), ..Default::default() };
        assert!(g.claim("web:ana:1", &br, &k("w", "c1", "p001"), &names[..3]).is_empty());
        assert_eq!(g.signature(), one);
        assert_eq!(g.connected(None), (1, 0, 1));
        g.release("gpu:A", &b.id(), true, None, "");
        assert_ne!(g.signature(), one, "one busy less");

        let mut d = Debounce::default();
        assert!(d.tick(true, 1000), "the first change is told at once");
        assert!(!d.tick(true, 3000) && !d.tick(false, 5000) && !d.tick(true, 9000), "the next ones wait");
        assert!(d.tick(false, 11_000), "and are told together once ten seconds passed");
        assert!(!d.tick(false, 13_000) && !d.tick(false, 30_000), "nothing changed: nothing told");
        assert!(d.tick(true, 30_100), "quiet long enough: at once again");
    }

    #[test]
    fn what_waits_is_looked_at_once_for_many_asking_at_once() {
        let d = tmp();
        let pend = d.join("w").join(".capikoma").join("pending").join("c1");
        std::fs::create_dir_all(&pend).unwrap();
        std::fs::write(pend.join("p001.json"), r#"[{"name":"fragment_1_1"}]"#).unwrap();
        assert_eq!(waiting_at(&d, 1000).len(), 1);
        std::fs::write(pend.join("p002.json"), r#"[{"name":"fragment_1_1"}]"#).unwrap();
        assert_eq!(waiting_at(&d, 1000 + WAITING_MS - 1).len(), 1, "the same look");
        assert_eq!(waiting_at(&d, 1000 + WAITING_MS).len(), 2, "looked again");
        assert_eq!(waiting(&d).len(), 2, "handing out always looks afresh");
    }

    #[test]
    fn a_page_with_a_job_on_it_waits() {
        let g = Gpu::new(&tmp());
        let busy: HashSet<PageKey> = [k("w", "c1", "p002")].into();
        assert!(g.next("A", &Hello::default(), &["redraw"], &[(k("w", "c1", "p002"), vec!["fragment_1_1".into()])], &busy).is_none());
    }

    #[test]
    fn a_page_with_many_fragments_spreads_over_pcs() {
        let g = Gpu::new(&tmp());
        let names: Vec<String> = (1..=7).map(|i| format!("fragment_{i}_1")).collect();
        let w = vec![(k("w", "c1", "p010"), names.clone())];
        let none = HashSet::new();
        let got: Vec<Vec<String>> = ["A", "B", "C"].iter().map(|pc| match g.next(pc, &Hello::default(), &["redraw"], &w, &none) {
            Some(Task::Redraw(_, n)) => n,
            other => panic!("{other:?}"),
        }).collect();
        assert_eq!(got.iter().map(Vec::len).collect::<Vec<_>>(), vec![3, 3, 1], "three PCs on one page at once");
        let all: HashSet<&String> = got.iter().flatten().collect();
        assert_eq!(all.len(), 7, "no fragment twice");
        assert!(g.next("D", &Hello::default(), &["redraw"], &w, &none).is_none());
        let id = Task::Redraw(k("w", "c1", "p010"), got[1].clone()).id();
        g.release("B", &id, false, None, "");
        assert_eq!(g.next("D", &Hello::default(), &["redraw"], &w, &none), Some(Task::Redraw(k("w", "c1", "p010"), got[1].clone())), "B failed: D takes them");
    }

    #[test]
    fn redraws_already_arrived_do_not_wait() {
        let d = tmp();
        let pend = d.join("w").join(".capikoma").join("pending").join("c1");
        std::fs::create_dir_all(&pend).unwrap();
        std::fs::write(pend.join("p001.json"), r#"[{"name":"fragment_1_1"},{"name":"fragment_2_1"}]"#).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let rd = d.join("w").join(".capikoma").join("work").join("redraw").join("c1").join("p001");
        std::fs::create_dir_all(&rd).unwrap();
        std::fs::write(rd.join("fragment_1_1.png"), b"x").unwrap();
        assert_eq!(waiting(&d), vec![(k("w", "c1", "p001"), vec!["fragment_2_1".to_string()])]);
    }

    #[test]
    fn an_upscale_that_came_in_is_listed_with_the_job_that_lays_it_in() {
        // (Fire Punch p006: its rebase failed and the upscale was gone from the list with no word)
        let d = tmp();
        let g = Gpu::new(&d);
        let id = g.add_upscale("w", "c1", "p006", 4, "rebase", "studio", "", "", "", "clean", "").unwrap().0;
        let u = g.upscale(id).unwrap();
        g.landed(&u, 77);
        g.remove_upscale(id).unwrap();
        assert_eq!(g.landed_of("w"), vec![(id, 77, "c1".to_string(), "p006".to_string(), 4)]);
        assert!(g.landed_of("other").is_empty());
    }

    #[test]
    fn upscales_persist_one_per_page_and_cancel_by_chapter() {
        let d = tmp();
        let g = Gpu::new(&d);
        g.add_upscale("w", "c1", "p001", 2, "auto:mask,local", "studio", "", "", "", "", "").unwrap().0;
        let id = g.add_upscale("w", "c1", "p001", 4, "auto:all,local", "studio", "", "", "", "", "").unwrap().0;
        g.add_upscale("w", "c2", "p001", 2, "auto:all,local", "studio", "", "", "", "", "").unwrap().0;
        let g2 = Gpu::new(&d);
        assert_eq!(g2.waiting_upscales(Some("w")).len(), 2);
        // (one for a PC: no other takes it)
        let only = g2.add_upscale("only", "c1", "p1", 2, "rebase", "studio", "auto", "auto", "ana", "", "gpu:Capikoma en PC1").unwrap().0;
        assert_eq!(g2.upscale(only).unwrap().only, "gpu:Capikoma en PC1");
        g2.remove_upscale(only).unwrap();
        assert_eq!(g2.upscale(id).unwrap().then, "auto:all,local", "asking again replaced the first");
        assert_eq!(g2.cancel_upscales("w", Some("c1")).unwrap(), 1);
        assert_eq!(g2.waiting_upscales(None).len(), 1);
    }

    #[test]
    fn an_upscale_for_this_pc_goes_to_its_worker_by_the_tokens_id() {
        let d = tmp();
        let g = Gpu::new(&d);
        // (the second token of a PC's name gets a number: the name can't be guessed, the id says which)
        g.new_token("Capikoma en PC1", "ana", None).unwrap();
        let (t, plain) = g.new_token("Capikoma en PC1", "ana", None).unwrap();
        assert_eq!(t.name, "Capikoma en PC1 2");
        assert_eq!(t.id, plain[3..11], "the app takes the id from its token");
        let pc = g.worker_of_token(&t.id).unwrap();
        assert_eq!(pc, format!("gpu:{}", g.check_token(&plain).unwrap()), "the name the worker asks with");
        assert_eq!(g.worker_of_token("nope"), None);
        let id = g.add_upscale("w", "c1", "p1", 2, "rebase", "studio", "auto", "auto", "ana", "", &pc).unwrap().0;
        let hello = Hello { kind: "pc".into(), user: "ana".into(), ..Default::default() };
        let none = HashSet::new();
        assert!(g.next("gpu:Capikoma en PC1", &hello, &["upscale"], &[], &none).is_none(), "another PC doesn't take it");
        assert!(matches!(g.next(&pc, &hello, &["upscale"], &[], &none), Some(Task::Upscale(u)) if u.id == id), "its PC does");
    }

    fn pc_with_token(g: &Gpu, name: &str, by: &str) -> (String, Hello, String) {
        let (t, _) = g.new_token(name, by, None).unwrap();
        (format!("gpu:{name}"), Hello { kind: "pc".into(), user: by.into(), label: name.into(), ..Default::default() }, t.id)
    }

    fn tiles(done: u64, total: u64) -> Progress {
        Progress { stage: "upscale".into(), done, total, device: "DirectML".into() }
    }

    #[test]
    fn who_holds_an_upscale_and_how_far() {
        let g = Gpu::new(&tmp());
        let (a, hello, pc) = pc_with_token(&g, "Capikoma en A", "ana");
        let none = HashSet::new();
        let id = g.add_upscale("w", "c1", "p1", 2, "rebase", "studio", "auto", "auto", "ana", "", "").unwrap().0;
        let u = g.upscale(id).unwrap();
        assert_eq!(g.upscale_now(&u), UpscaleNow::default(), "nobody holds it: it waits");
        assert!(g.next(&a, &hello, &["upscale"], &[], &none).is_some());
        let now = g.upscale_now(&u);
        let h = now.holder.clone().expect("it has it");
        assert_eq!((h.pc.as_str(), h.person.as_str(), h.stage.as_str()), (pc.as_str(), "ana", ""), "taken, nothing said yet");
        let task = format!("u{id}");
        let beat = g.beat_task(&a, &hello, &task, tiles(121, 192));
        assert_eq!(beat, Beat { gone: false, changed: true });
        assert!(!g.beat_task(&a, &hello, &task, tiles(121, 192)).changed, "the same numbers: no event");
        let h = g.upscale_now(&u).holder.unwrap();
        assert_eq!((h.done, h.total, h.device.as_str()), (121, 192, "DirectML"));
    }

    #[test]
    fn the_time_left_waits_for_enough_tiles() {
        assert_eq!(left_secs((0, 1), 60_000, 5, 100), None, "too few tiles");
        assert_eq!(left_secs((0, 1), 4_000, 50, 100), None, "too soon");
        assert_eq!(left_secs((0, 1), 49_000, 50, 100), Some(50), "1 s a tile, 50 to go");
        assert_eq!(left_secs((0, 10), 10_000, 5, 100), None, "it started over");
    }

    #[test]
    fn a_beat_keeps_the_lease_past_its_time_and_keeps_it_connected() {
        let g = Gpu::new(&tmp());
        let (a, hello, _) = pc_with_token(&g, "A", "ana");
        let (b, hello_b, _) = pc_with_token(&g, "B", "ana");
        let none = HashSet::new();
        let id = g.add_upscale("w", "c1", "p1", 2, "rebase", "studio", "auto", "auto", "ana", "", "").unwrap().0;
        g.next(&a, &hello, &["upscale"], &[], &none).unwrap();
        // (long after: seen and lease past their time, as on a page that takes long)
        let past = |g: &Gpu, worker: &str| {
            let mut l = g.live.lock().unwrap();
            l.workers.get_mut(worker).unwrap().last = 1;
            l.leases.values_mut().for_each(|x| x.until = now_ms() + 100);
        };
        past(&g, &a);
        assert!(g.status()["workers"].as_array().unwrap().is_empty(), "silent: not connected");
        let beat = g.beat_task(&a, &hello, &format!("u{id}"), tiles(3, 12));
        assert!(!beat.gone);
        assert_eq!(g.status()["workers"][0]["doing"], format!("u{id}"), "beating: connected, on it");
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert!(g.sweep().is_empty(), "a beat renewed it");
        assert!(g.next(&b, &hello_b, &["upscale"], &[], &none).is_none(), "nobody else takes a page being done");
        assert!(g.live.lock().unwrap().leases[&format!("u{id}")].until > now_ms() + BEAT_LEASE_MS - 5000, "soon gone if it stops beating, not in 5 min");
    }

    #[test]
    fn a_dead_worker_lets_its_task_go() {
        let g = Gpu::new(&tmp());
        let (a, hello, _) = pc_with_token(&g, "A", "ana");
        let (b, hello_b, _) = pc_with_token(&g, "B", "ana");
        let none = HashSet::new();
        let id = g.add_upscale("w", "c1", "p1", 2, "rebase", "studio", "auto", "auto", "ana", "", "").unwrap().0;
        g.next(&a, &hello, &["upscale"], &[], &none).unwrap();
        g.live.lock().unwrap().leases.values_mut().for_each(|x| x.until = now_ms() - 1);
        let freed = g.sweep();
        assert_eq!(freed.iter().map(|u| u.id).collect::<Vec<_>>(), [id], "told once");
        assert!(g.sweep().is_empty());
        let u = g.upscale(id).unwrap();
        assert_eq!(g.upscale_now(&u).holder, None);
        assert_eq!(g.status()["workers"][0]["doing"], Value::Null, "it isn't on it any more");
        assert!(g.next(&b, &hello_b, &["upscale"], &[], &none).is_some(), "another PC takes it");
        assert!(g.beat_task(&a, &hello, &format!("u{id}"), tiles(9, 12)).gone, "the first, back: it's another's now");
    }

    #[test]
    fn a_lease_lost_to_a_network_cut_comes_back() {
        let g = Gpu::new(&tmp());
        let (a, hello, _) = pc_with_token(&g, "A", "ana");
        let none = HashSet::new();
        let id = g.add_upscale("w", "c1", "p1", 2, "rebase", "studio", "auto", "auto", "ana", "", "").unwrap().0;
        g.next(&a, &hello, &["upscale"], &[], &none).unwrap();
        g.live.lock().unwrap().leases.clear();
        assert!(!g.beat_task(&a, &hello, &format!("u{id}"), tiles(9, 12)).gone);
        assert!(g.upscale_now(&g.upscale(id).unwrap()).holder.is_some());
    }

    #[test]
    fn cancelled_or_replaced_the_beat_says_gone() {
        let g = Gpu::new(&tmp());
        let (a, hello, _) = pc_with_token(&g, "A", "ana");
        let none = HashSet::new();
        let id = g.add_upscale("w", "c1", "p1", 2, "rebase", "studio", "auto", "auto", "ana", "", "").unwrap().0;
        g.next(&a, &hello, &["upscale"], &[], &none).unwrap();
        // pressed again, 4x: the second takes its place, and it is free for this same PC at once
        let (second, old) = g.add_upscale("w", "c1", "p1", 4, "rebase", "studio", "auto", "auto", "ana", "", "").unwrap();
        assert_eq!(old.map(|o| o.id), Some(id));
        let beat = g.beat_task(&a, &hello, &format!("u{id}"), tiles(9, 12));
        assert!(beat.gone && !beat.changed);
        assert_eq!(g.status()["workers"][0]["doing"], Value::Null);
        let Some(Task::Upscale(next)) = g.next(&a, &hello, &["upscale"], &[], &none) else { panic!("the second is next") };
        assert_eq!((next.id, next.scale), (second, 4));
        // cancelled
        g.remove_upscale(second).unwrap();
        assert!(g.beat_task(&a, &hello, &format!("u{second}"), tiles(1, 12)).gone);
    }

    #[test]
    fn a_task_for_another_pc_never_comes_back_by_a_beat() {
        let g = Gpu::new(&tmp());
        let (a, hello, _) = pc_with_token(&g, "A", "ana");
        let id = g.add_upscale("w", "c1", "p1", 2, "rebase", "studio", "auto", "auto", "ana", "", "gpu:B").unwrap().0;
        assert!(g.beat_task(&a, &hello, &format!("u{id}"), tiles(1, 12)).gone);
    }

    #[test]
    fn a_failure_says_where_and_until_when() {
        let g = Gpu::new(&tmp());
        let (a, hello, pc) = pc_with_token(&g, "A", "ana");
        let none = HashSet::new();
        let id = g.add_upscale("w", "c1", "p1", 2, "rebase", "studio", "auto", "auto", "ana", "", &a).unwrap().0;
        g.next(&a, &hello, &["upscale"], &[], &none).unwrap();
        g.release(&a, &format!("u{id}"), false, None, "DirectML falló");
        let now = g.upscale_now(&g.upscale(id).unwrap());
        assert_eq!(now.holder, None);
        let f = now.failed.unwrap();
        assert_eq!(f.pc, pc);
        assert!(f.until > now_ms());
        assert_eq!(now.only.unwrap().pc, pc);
        assert_eq!(g.upscale_failure(id).as_deref(), Some("DirectML falló"));
        // (a failure of the way, the server restarting under an upload: that PC tries it again in seconds)
        let id2 = g.add_upscale("w", "c1", "p2", 2, "rebase", "studio", "auto", "auto", "ana", "", &a).unwrap().0;
        g.next(&a, &hello, &["upscale"], &[], &none).unwrap();
        g.release(&a, &format!("u{id2}"), false, None, "HTTP 502: error code: 502");
        let f2 = g.upscale_now(&g.upscale(id2).unwrap()).failed.unwrap();
        assert!(f2.until <= now_ms() + FAILED_PASSING_MS, "a 502 holds it back seconds, not minutes");
    }

    #[test]
    fn a_pc_in_solo_yo_says_so() {
        let g = Gpu::new(&tmp());
        let (a, mut hello, pc) = pc_with_token(&g, "A", "ana");
        hello.mine = Some(Mine { user: "ana".into(), ..Default::default() });
        g.next(&a, &hello, &["upscale"], &[], &HashSet::new());
        let st = g.status();
        assert_eq!((st["workers"][0]["mine"].clone(), st["workers"][0]["pc"].clone()), (json!(true), json!(pc)));
        // (a beat of its says nothing of the scope and doesn't take it off)
        g.beat(&a, &Hello { mine: None, ..hello.clone() });
        assert_eq!(g.status()["workers"][0]["mine"], true);
    }

    #[test]
    fn pending_pages_are_found_in_nested_chapters() {
        let d = tmp();
        let p = d.join("sbr").join(".capikoma").join("pending").join("vol1").join("c004");
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(p.join("p121.json"), r#"[{"name":"fragment_3_1","polys":[]}]"#).unwrap();
        std::fs::write(p.join("p122.json"), "[]").unwrap();
        assert_eq!(pending_pages(&d), vec![k("sbr", "vol1/c004", "p121")]);
    }
}
