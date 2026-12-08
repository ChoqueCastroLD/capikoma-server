//! The pipeline queue. Every step is a `page.py` command on one page PSD (docs/psd-unico.md), run strictly one
//! at a time: they share the CPU (upscale and Manga LaMa use every core) and the house rule is one page at a time.

use crate::config::Config;
use crate::library::Page;
use crate::store::{now_ms, read_state, write_atomic};
use crate::Event;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::sync::{broadcast, Notify};

const LOG_CAP: usize = 48 * 1024;
const KEEP: usize = 300;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "tool", content = "arg", rename_all = "lowercase")]
pub enum Step {
    /// Creates the page PSD as the page arrives: at its final size, the raw enlarged without AI as `base` (an upscale
    /// comes later as a new base of the same size), the empty groups, so every step can start at once.
    Init,
    /// A new page done by the machine: upscale, one AI read (texts and es/en/pt), clean and typeset.
    Auto,
    /// The machine up to a point (`upscale` · `clean` · `all`), going on from what the page already has.
    #[serde(rename = "auto-to")]
    AutoTo(String),
    /// The languages still empty, from the base one: one AI call with the page's texts, code typesets them.
    Translate,
    /// Only these languages, from the base one (`redo` in the list: also when they already have texts).
    #[serde(rename = "translate-to")]
    TranslateTo(Vec<String>),
    /// Renders the views of the PSD.
    Render,
    /// Edits of the PSD (page.py edit ops), then a render.
    Edit(serde_json::Value),
    /// Puts back a previous version of the PSD (history id).
    Restore(String),
    /// Optimizar: the view of this language (`raw`, `clean` or a language) made a WebP as small as it can be without
    /// visible loss, kept with the chapter's upload plan (pipeline/upload/optimize.py, Page::optimized). Reads the
    /// render only: the step before it (a render) brings in what the page's session holds.
    Optimize(String),
}

/// The flags of `auto:<until>,…`: `local` the image AI in the browser, `redo` from scratch, `noclean` the person cleans (the AI goes on over their clean), `nocheck` no final check, `sfxai` the AI look at the sound effects (the work's Retoque de SFX con IA), `review` a
/// thorough final review that leaves comments, `fix` the agent applies every open comment.
pub const AUTO_FLAGS: [&str; 7] = ["local", "redo", "noclean", "nocheck", "review", "fix", "sfxai"];

impl Step {
    pub fn label(&self) -> String {
        match self {
            Step::Init => "init".into(),
            Step::Auto => "auto (IA)".into(),
            Step::AutoTo(u) => format!("auto (IA) hasta {}{}", match u.split(',').next().unwrap_or("") { "upscale" => "upscale", "clean" => "limpieza", _ => "textos" }, if u.contains("local") { ", imagen en el navegador" } else { "" }),
            Step::Translate => "traducir (IA)".into(),
            Step::TranslateTo(l) => format!("traducir → {} (IA)", l.iter().filter(|x| *x != "redo").map(|x| x.to_uppercase()).collect::<Vec<_>>().join(", ")),
            Step::Render => "render".into(),
            Step::Edit(ops) => format!("edit ({} cambios)", ops.as_array().map(|a| a.len()).unwrap_or(0)),
            Step::Restore(id) => format!("restore {id}"),
            Step::Optimize(l) => format!("optimizar {}", l.to_uppercase()),
        }
    }

    /// Whether the step calls Capikoma's paid AI (an upscale or a new PSD is free).
    pub fn paid(&self) -> bool {
        const PAID_OPS: [&str; 7] = ["retype", "address_notes", "highlights", "check", "ai_review", "ai_fix", "genclean"];
        match self {
            Step::Auto | Step::Translate | Step::TranslateTo(_) => true,
            Step::AutoTo(u) => !u.starts_with("upscale"),
            Step::Edit(ops) => ops.as_array().is_some_and(|a| a.iter().any(|o| PAID_OPS.contains(&o["op"].as_str().unwrap_or("")))),
            Step::Init | Step::Render | Step::Restore(_) | Step::Optimize(_) => false,
        }
    }

    /// The short steps that run in the page's kept session (capisess.rs): an edit, a render, a translation, a
    /// restore (the version copied over the PSD, then opened in the session: the next edit finds it open). The long
    /// ones (init, auto) start their own Capishot, as before (their commands may outlast the session's 60 s reply
    /// deadline over 127.0.0.1); the session's unsaved changes are written before them.
    pub fn shares_session(&self) -> bool {
        matches!(self, Step::Edit(_) | Step::Render | Step::Translate | Step::TranslateTo(_) | Step::Restore(_))
    }

    /// Whether the step may run on changes its page's session holds unsaved (it reads them, or saves them with its
    /// own); before any other (init, auto, restore) the PSD is written first.
    pub fn takes_unsaved(&self) -> bool {
        matches!(self, Step::Edit(_) | Step::Render | Step::Translate | Step::TranslateTo(_))
    }

    /// The layer groups of the page the step changes (realtime phase 4: two jobs on one page run at once when these
    /// don't meet): `lang_<l>`, `clean`, `lang_*` for every language, `notes`, `views` (a render: only the pictures).
    /// None: the whole page (init, auto, restore write the whole PSD; an edit whose ops can't say what they touch).
    pub fn groups(&self) -> Option<Vec<String>> {
        let langs = |l: &[String]| l.iter().filter(|x| *x != "redo").map(|x| format!("lang_{x}")).collect::<Vec<_>>();
        match self {
            Step::Init | Step::Auto | Step::AutoTo(_) | Step::Restore(_) => None,
            Step::Render | Step::Optimize(_) => Some(vec!["views".into()]),
            Step::Translate => Some(vec!["lang_*".into()]),
            Step::TranslateTo(l) => Some(langs(l)),
            Step::Edit(ops) => {
                let mut out: Vec<String> = vec![];
                for o in ops.as_array()? {
                    let g: Vec<String> = match o["op"].as_str().unwrap_or("") {
                        "live" => o["ops"].as_array()?.iter().map(|x| x["layer"].as_str().unwrap_or("").split('/').next().unwrap_or("").to_string()).collect(),
                        // (a per-layer save names its groups)
                        "merge_kit" => o["layers"].as_object()?.keys().cloned().collect(),
                        "clean_image" | "clean_fragment" | "reclean" | "raster" | "clean" | "redraw" | "match_fragments" => vec!["clean".into()],
                        "retype" => o["langs"].as_array()?.iter().map(|l| format!("lang_{}", l.as_str().unwrap_or(""))).collect(),
                        "ai_review" | "address_notes" | "check" => vec!["notes".into(), "lang_*".into()],
                        _ => return None,
                    };
                    if g.iter().any(|x| x.is_empty()) {
                        return None;
                    }
                    out.extend(g);
                }
                out.sort();
                out.dedup();
                Some(out)
            }
        }
    }

    /// Whether the step lets the page's session go between its own steps (an agent's page_auto or type_auto: auto.py `pause`), so
    /// another job sharing the session runs beside it, its talks to Capishot in between (a translator's edit_text
    /// lands in seconds, not after the whole page_auto).
    pub fn pauses(&self) -> bool {
        matches!(self, Step::Edit(ops) if ops.as_array().is_some_and(|a| a.iter().any(|o| o["op"] == "ai_tools"
            && o["calls"].as_array().is_some_and(|c| c.iter().any(|k| k["name"] == "page_auto" || k["name"] == "type_auto")))))
    }

    /// The page layers this step rewrites (for warming the browser preview cache).
    pub fn output_layers(&self, langs: &[String]) -> Vec<String> {
        if matches!(self, Step::Optimize(_)) {
            return vec![];
        }
        [vec!["up".to_string(), "clean".to_string()], langs.to_vec()].concat()
    }

    pub fn parse(s: &str) -> Option<Step> {
        Some(match s {
            "init" => Step::Init,
            "auto" | "auto:all" => Step::Auto,
            // auto:<until>[,local]: local = the image AI (upscale, redraw) is done by the browser
            s if s.starts_with("auto:") => {
                let parts: Vec<&str> = s[5..].split(',').collect();
                if !["upscale", "mask", "clean", "all"].contains(&parts[0]) || parts[1..].iter().any(|f| !AUTO_FLAGS.contains(f)) {
                    return None;
                }
                Step::AutoTo(parts.join(","))
            }
            "translate" => Step::Translate,
            s if s.starts_with("translate:") => Step::TranslateTo(s[10..].split(',').filter(|x| !x.is_empty()).map(str::to_string).collect()),
            "render" => Step::Render,
            s if s.starts_with("optimize:") => Step::Optimize(s[9..].to_string()),
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Queued,
    Running,
    Done,
    Failed,
    Canceled,
}

/// Of the container's memory limit, what programs may hold before a new job or reading waits: a job grows by about 2.5 GB.
const MEMORY_SHARE: f64 = 0.6;

/// A program this server starts goes before the server itself when the container runs out of memory: the kernel
/// kills the one with the highest score, and it took the server twice in one evening (a job killed is tried again
/// once; a server killed forgets every run). What the program starts inherits it.
pub fn killed_first(pid: Option<u32>) {
    #[cfg(target_os = "linux")]
    if let Some(p) = pid {
        let _ = std::fs::write(format!("/proc/{p}/oom_score_adj"), "500");
    }
    #[cfg(not(target_os = "linux"))]
    let _ = pid;
}

/// Whether programs in this container hold more than `MEMORY_SHARE` of its limit (the page cache doesn't count: it gives way).
/// No limit, or no cgroup to read: never.
pub fn memory_short() -> bool {
    let read = |f: &str| std::fs::read_to_string(format!("/sys/fs/cgroup/{f}")).unwrap_or_default();
    held_over(&read("memory.max"), &read("memory.stat"), MEMORY_SHARE)
}

fn held_over(max: &str, stat: &str, share: f64) -> bool {
    let Ok(max) = max.trim().parse::<u64>() else { return false };
    let anon = stat.lines().find_map(|l| l.strip_prefix("anon ")).and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
    anon as f64 > max as f64 * share
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub id: u64,
    pub project: String,
    pub chapter: String,
    pub page: String,
    pub steps: Vec<Step>,
    /// Index of the step running now (or the one that failed).
    pub current: usize,
    pub state: State,
    pub log: String,
    pub warnings: Vec<String>,
    pub error: Option<String>,
    /// `error` is written for the person who reads the job's row, as it is (a page's work lost, a server's restart).
    #[serde(default)]
    pub said: bool,
    /// `human` or `ai:<run id>`.
    pub by: String,
    /// The wallet that pays what the job costs: its work's scan's (`scan:<id>`, credits.rs). None: a free job.
    #[serde(default)]
    pub wallet: Option<String>,
    /// Who started a paid job (their handle), for the scan's billing.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub payer: String,
    pub created: u64,
    pub started: u64,
    pub ended: u64,
    /// An upscale: who holds it and how far (gpu.rs), for whoever watches; never on a job of the queue.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<crate::gpu::UpscaleNow>,
}

/// Which jobs a list or a clean-up is about (empty: any).
#[derive(Debug, Default, Clone, Deserialize)]
pub struct Filter {
    #[serde(default)]
    pub project: String,
    #[serde(default)]
    pub chapter: String,
    /// `active` (queued or running), `failed` (failed or canceled), `done`; anything else: every state.
    #[serde(default)]
    pub state: String,
}

impl Filter {
    pub fn matches(&self, j: &Job) -> bool {
        (self.project.is_empty() || j.project == self.project)
            && (self.chapter.is_empty() || j.chapter == self.chapter)
            && match self.state.as_str() {
                "active" => matches!(j.state, State::Queued | State::Running),
                "failed" => matches!(j.state, State::Failed | State::Canceled),
                "done" => j.state == State::Done,
                _ => true,
            }
    }
}

/// A page of the list for the UI: the `limit` jobs (newest first) before id `before` that the filter picks, without
/// their logs (`GET /api/jobs/{id}` gives one), and the id to ask the next page from (None at the end).
pub fn page_of<'a>(newest_first: impl Iterator<Item = &'a Job>, before: Option<u64>, limit: usize, f: &Filter) -> (Vec<Job>, Option<u64>) {
    let mut it = newest_first.filter(|j| before.is_none_or(|b| j.id < b) && f.matches(j)).peekable();
    let mut out = Vec::new();
    while out.len() < limit {
        let Some(j) = it.next() else { break };
        out.push(Job { log: String::new(), ..j.clone() });
    }
    let next = if it.peek().is_some() { out.last().map(|j| j.id) } else { None };
    (out, next)
}

impl Job {
    pub fn finished(&self) -> bool {
        matches!(self.state, State::Done | State::Failed | State::Canceled)
    }

    fn push_log(&mut self, line: &str) {
        self.log.push_str(line);
        self.log.push('\n');
        if self.log.len() > LOG_CAP {
            let cut = self.log.len() - LOG_CAP * 3 / 4;
            let cut = (cut..self.log.len()).find(|i| self.log.is_char_boundary(*i)).unwrap_or(0);
            self.log.replace_range(..cut, "…\n");
        }
    }
}

pub struct Queue {
    cfg: Arc<Config>,
    jobs: Mutex<VecDeque<Job>>,
    next: Mutex<u64>,
    wake: Notify,
    changed: Notify,
    /// Running jobs asked to stop (several run at once).
    cancel: Mutex<std::collections::HashSet<u64>>,
    events: broadcast::Sender<Event>,
    /// Pages whose missing views were queued, with the PSD's time then: once per version, even if it fails.
    rendered: Mutex<std::collections::HashSet<(String, String, String, u64)>>,
    /// What a wallet has left (set by the app): a paid job does not start at zero, so a long batch stops there.
    pub left: std::sync::OnceLock<Box<dyn Fn(&str) -> f64 + Send + Sync>>,
    /// The works' bucket (bucket.rs): a job's chapter brought back to disk before it starts.
    pub bucket: std::sync::OnceLock<Arc<crate::bucket::Bucket>>,
    /// The pages' Capishot sessions kept open between their jobs.
    sessions: crate::capisess::Sessions,
    /// The pages' live ops (liveops.rs): versions, the ring the tabs replay from.
    pub live: crate::liveops::LiveOps,
    /// The pages with an applier (key -> its journaled ops not given to it yet): one task and one `page.py live`
    /// process per page while it gets live ops.
    live_wait: Mutex<HashMap<String, LiveWait>>,
    /// The next journal id (livejournal.rs: unique across server starts).
    live_id: std::sync::atomic::AtomicU64,
}

/// A page's live ops waiting for its applier, and the bell that wakes it.
#[derive(Default)]
struct LiveWait {
    ops: Vec<crate::livejournal::Entry>,
    bell: Arc<Notify>,
}

/// An applier with nothing to do for this long closes (its process goes; the page's session stays, capisess.rs).
const LIVE_IDLE: Duration = Duration::from_secs(60);
/// A batch of live ops the page's session didn't take: tried this many times, a moment apart (a session just gone comes
/// back new), before its ops are given up. A person's strokes aren't dropped for one bad moment.
const LIVE_TRIES: u32 = 3;
const LIVE_AGAIN: Duration = Duration::from_millis(700);

/// What a job's process said for the person (its `@@capikoma-said` line, a page's work lost): the job's error as it is.
#[derive(Debug)]
struct Said(String);

impl std::fmt::Display for Said {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Said {}

/// A page's `page.py live` process: a batch a line in, a reply a line out.
struct Applier {
    child: tokio::process::Child,
    stdin: tokio::process::ChildStdin,
    out: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    /// The session it was started for (a new session: a new applier).
    env: Vec<(String, String)>,
}

/// The groups a job's steps change (None: the whole page).
fn job_groups(j: &Job) -> Option<Vec<String>> {
    let mut out = vec![];
    for s in &j.steps {
        out.extend(s.groups()?);
    }
    Some(out)
}

/// A job as the ones after it on its page see it: its groups, whether it lets the session go between its steps
/// (Step::pauses), whether it goes on from the page's session as it is (Step::takes_unsaved: a restore replaces the
/// PSD, it never goes in between).
struct Ahead {
    groups: Option<Vec<String>>,
    pauses: bool,
    shares: bool,
}

fn ahead_of(j: &Job) -> Ahead {
    Ahead { groups: job_groups(j), pauses: j.steps.iter().any(Step::pauses), shares: j.steps.iter().all(Step::takes_unsaved) }
}

/// Whether `j` may run beside `a` (a job ahead of it on its page): their groups don't meet, or both run in the page's
/// session and `a` lets it go between its steps (the session's lock orders their talks to Capishot).
fn beside(a: &Ahead, j: &Ahead) -> bool {
    !groups_meet(&a.groups, &j.groups) || (a.pauses && a.shares && j.shares)
}

/// Whether two jobs' groups meet: either is the whole page, or they share a group (`lang_*` meets every language).
fn groups_meet(a: &Option<Vec<String>>, b: &Option<Vec<String>>) -> bool {
    let (Some(a), Some(b)) = (a, b) else { return true };
    a.iter().any(|x| b.iter().any(|y| x == y || (x == "lang_*" && y.starts_with("lang_")) || (y == "lang_*" && x.starts_with("lang_"))))
}

/// Whether a running job on page `key` lets its session go between its steps.
fn pausing(jobs: &VecDeque<Job>, key: &str) -> bool {
    jobs.iter().any(|j| j.state == State::Running && format!("{}/{}/{}", j.project, j.chapter, j.page) == key && j.steps.iter().any(Step::pauses))
}

/// The next job to run (index in the queue, oldest first). Works take turns: the one whose last job started
/// longest ago goes first, so one work's long batch does not hold every other work's edits for hours. Inside a
/// work, a person's job goes before the AI's; on one page the jobs always keep their order.
fn pick(jobs: &VecDeque<Job>) -> Option<usize> {
    let mut last: HashMap<&str, u64> = HashMap::new();
    for j in jobs.iter().filter(|j| j.started > 0) {
        let e = last.entry(j.project.as_str()).or_insert(0);
        *e = (*e).max(j.started);
    }
    // one job per layer group of a page (realtime phase 4): a job waits for the running and older queued ones on
    // its page whose groups meet its own (a whole-page one, init or auto, meets every other); clean and lang_es run
    // at once
    // (a page_auto that lets the session go between its steps does not hold the session-sharing jobs after it)
    let mut seen_pages: HashMap<(&str, &str, &str), Vec<Ahead>> = HashMap::new();
    for j in jobs.iter().filter(|j| j.state == State::Running) {
        seen_pages.entry((j.project.as_str(), j.chapter.as_str(), j.page.as_str())).or_default().push(ahead_of(j));
    }
    // (and whoever has fewest running goes next: another agent's call doesn't wait behind a chapter's twenty jobs)
    let mut running: HashMap<&str, usize> = HashMap::new();
    for j in jobs.iter().filter(|j| j.state == State::Running) {
        *running.entry(j.by.as_str()).or_default() += 1;
    }
    let mut best: Option<(usize, (u64, bool, usize))> = None;
    for (i, j) in jobs.iter().enumerate() {
        if j.state != State::Queued {
            continue;
        }
        let g = ahead_of(j);
        let ahead = seen_pages.entry((j.project.as_str(), j.chapter.as_str(), j.page.as_str())).or_default();
        let free = ahead.iter().all(|a| beside(a, &g));
        ahead.push(g);
        if !free {
            continue;
        }
        let key = (last.get(j.project.as_str()).copied().unwrap_or(0), j.by != "human", running.get(j.by.as_str()).copied().unwrap_or(0));
        if best.as_ref().is_none_or(|(_, k)| key < *k) {
            best = Some((i, key));
        }
    }
    best.map(|(i, _)| i)
}

/// The log line of a job a restart of the server cut, put back in the queue: it goes on from the step it was on.
const RESUMED: &str = "↻ el servidor se reinició: sigue desde este paso";
/// How long a job put back waits before it runs: a deploy may leave the server before this one alive a moment, still
/// on it.
const RESUME_WAIT: Duration = Duration::from_secs(45);

/// A job that was running when the server stopped (a deploy, a restart): back in the queue, once, to go on from its
/// step by itself; nobody has to launch it again (the owner, 2026-12-01: an update must not cut people's work). An
/// agent's call is not run again: its agent got no answer and sends it again itself. One a restart cut twice failed.
fn resume_or_fail(j: &mut Job) {
    if j.by.starts_with("agente:") || j.log.contains(RESUMED) {
        j.state = State::Failed;
        j.error = Some("Se reinició el servidor y se perdió lo no guardado. Puedes lanzarlo de nuevo.".into());
        j.said = true;
        j.ended = now_ms();
    } else {
        j.state = State::Queued;
        j.push_log(RESUMED);
    }
}

impl Queue {
    pub fn new(cfg: Arc<Config>, events: broadcast::Sender<Event>) -> Arc<Self> {
        let path = cfg.state_dir().join("jobs.json");
        let mut jobs: VecDeque<Job> = read_state(&path);
        for j in jobs.iter_mut() {
            if j.state == State::Running {
                resume_or_fail(j);
            }
        }
        let next = jobs.iter().map(|j| j.id).max().unwrap_or(0) + 1;
        let sessions = crate::capisess::Sessions::new(&cfg.state_dir());
        let q = Arc::new(Self {
            cfg,
            jobs: Mutex::new(jobs),
            next: Mutex::new(next),
            wake: Notify::new(),
            changed: Notify::new(),
            cancel: Mutex::new(Default::default()),
            events,
            rendered: Mutex::new(Default::default()),
            left: Default::default(),
            bucket: Default::default(),
            sessions,
            live: crate::liveops::LiveOps::new(),
            live_wait: Mutex::default(),
            live_id: Default::default(),
        });
        q.live_id.store(crate::livejournal::first_id(q.live.epoch), std::sync::atomic::Ordering::Relaxed);
        q.live_replay();
        let w = q.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(60)).await;
                w.sessions.reap();
            }
        });
        // (short of memory, the pages' idle sessions go first: jobs and readings wait for what they hold)
        let w = q.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(2)).await;
                if memory_short() {
                    w.sessions.shed();
                }
            }
        });
        // the PSDs left unsaved in the pages' sessions, written once each page is quiet (capisess.rs)
        let w = q.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(500)).await;
                for key in w.sessions.due() {
                    // (not under a page_auto that lets the session go: this would write its work half done, as a step
                    // of the page's history; its own save writes it all, the log keeps the rest until then)
                    if w.pausing_on(&key) {
                        continue;
                    }
                    if let Some(page) = w.page_of(&key) {
                        let w = w.clone();
                        tokio::spawn(async move { w.flush_page(&page).await });
                    }
                }
            }
        });
        // several jobs at once, on different pages (a page's jobs keep their order and never overlap): pages are
        // independent and the server has the cores; CAPIKOMA_WORKERS sets how many (1 = the old one-at-a-time queue).
        // 6: 20 pages' type_auto took 326 s with 3, 274 with 6, 228 with 8, 226 with 10 (.bench/ch1); 8 reached the container's 12 GB in a real run (c5) and two jobs were killed
        let n = std::env::var("CAPIKOMA_WORKERS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(6).clamp(1, 16);
        for _ in 0..n {
            let w = q.clone();
            tokio::spawn(async move { w.worker().await });
        }
        q
    }

    /// The page of a key (`project/chapter.../page`: a chapter may be `vol/ch`).
    fn page_of(&self, key: &str) -> Option<Page> {
        let (project, rest) = key.split_once('/')?;
        let (chapter, page) = rest.rsplit_once('/')?;
        Some(Page { project: project.into(), chapter: chapter.into(), page: page.into(), dir: self.cfg.root.join(project) })
    }

    /// Whether pages that `hit` takes (by key) have changes their PSD lacks yet (written in a few seconds).
    pub fn unsaved_where(&self, hit: impl Fn(&str) -> bool) -> usize {
        self.sessions.unsaved_where(hit)
    }

    /// Whether a job that lets the page's session go between its steps (Step::pauses: page_auto) runs on the page.
    fn pausing_on(&self, key: &str) -> bool {
        pausing(&self.jobs.lock().unwrap(), key)
    }

    /// Writes the page PSD with the changes its session holds unsaved (waits for a step running on it): anything
    /// that reads or replaces the PSD file calls it first. Nothing to do without unsaved changes.
    pub async fn flush_page(&self, page: &Page) {
        let key = page.key();
        let lock = self.sessions.lock(&key);
        let _held = lock.lock().await;
        self.flush_locked(page).await;
    }

    async fn flush_locked(&self, page: &Page) {
        let s = &self.sessions;
        let key = page.key();
        if !s.has_unsaved(&key) {
            s.after(&key, s.trusted(&key));
            return;
        }
        let t = &self.cfg.tools;
        let out = tokio::process::Command::new(&t.python)
            .arg(self.cfg.tool(&t.page))
            .args(["flush", &page.project, &page.chapter, &page.page])
            .env("CAPIKOMA_ROOT", &self.cfg.root)
            .env("PYTHONIOENCODING", "utf-8")
            .envs(s.flush_env(&key, &page.psd()))
            .current_dir(&t.cwd)
            .stdin(Stdio::null())
            .kill_on_drop(true)
            .output();
        let ok = match tokio::time::timeout(Duration::from_secs(self.cfg.tools.timeout), out).await {
            Ok(Ok(o)) if o.status.success() => true,
            Ok(Ok(o)) => {
                eprintln!("flush {key}: {}", String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or(""));
                false
            }
            Ok(Err(e)) => {
                eprintln!("flush {key}: {e}");
                false
            }
            Err(_) => {
                eprintln!("flush {key}: timed out");
                false
            }
        };
        s.after(&key, ok && s.trusted(&key));
        if !ok {
            s.failed_flush(&key);
        }
        // (a replay rendered the views again)
        let _ = self.events.send(Event::Page { key });
    }

    /// Ops of `by` on the page (liveops.rs): ordered and versioned, and told at once to every tab on the page
    /// (`Event::Ops`, with the notices of the ops they overwrote).
    pub fn announce(&self, key: &str, ops: &[serde_json::Value], by: &str) -> std::result::Result<crate::liveops::Taken, String> {
        let t = self.live.take(key, ops, by)?;
        if !t.ops.is_empty() || !t.notices.is_empty() {
            let data = serde_json::json!({"seq": t.seq, "epoch": self.live.epoch, "ops": t.ops, "notices": t.notices});
            let _ = self.events.send(Event::Ops { key: key.to_string(), data });
        }
        Ok(t)
    }

    /// A tab's or an agent's live ops (api/page/ops): told to the page's tabs, journaled on disk before the answer
    /// (a crash loses none), then given to the page's applier, which puts them in its session in tens of ms (unsaved:
    /// the PSD follows debounced).
    pub fn post_ops(self: &Arc<Self>, page: &Page, ops: &[serde_json::Value], by: &str) -> std::result::Result<crate::liveops::Taken, String> {
        let key = page.key();
        // (an op says the page's size its numbers are in, so it lands right after a change of size: page.py live_op_at_size,
        // the app's liveops::at_size. One that doesn't say, an agent's, is in the page as it is now.)
        let sized: Vec<serde_json::Value> = ops
            .iter()
            .map(|o| {
                let mut o = o.clone();
                if let (true, Some((w, h)), Some(m)) = (o["size"].is_null(), page.psd_size(), o.as_object_mut()) {
                    m.insert("size".into(), serde_json::json!([w, h]));
                }
                o
            })
            .collect();
        let ops = &sized[..];
        let mut w = self.live_wait.lock().unwrap();
        let t = self.announce(&key, ops, by)?;
        // (a guion op is no layer of the PSD: told to the tabs, kept by script.rs, never given to the applier)
        if t.ops.iter().any(|o| o["kind"] != "script") {
            let entries: Vec<_> = t
                .ops
                .iter()
                .filter(|o| o["kind"] != "script")
                .map(|o| crate::livejournal::Entry { id: self.live_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed), by: by.to_string(), op: o.clone() })
                .collect();
            if let Err(e) = crate::livejournal::append(&self.sessions.journal(&key), &entries) {
                eprintln!("live ops {key}: journal: {e}");
            }
            self.live_give(&mut w, page, entries);
        }
        Ok(t)
    }

    /// A tool's change (its edit is in the session already) told as ops: to every tab, and its absolute part given
    /// to the page's applier as well, so a live op that came while the tool held the session (taken before these,
    /// applied after the tool's edit) is overwritten in the session too: the session ends as the tabs do, the later
    /// op in the page's order wins in both (liveops.rs `reapplied`).
    pub fn post_job_ops(self: &Arc<Self>, page: &Page, ops: &[serde_json::Value], by: &str) -> std::result::Result<crate::liveops::Taken, String> {
        let key = page.key();
        let mut w = self.live_wait.lock().unwrap();
        let t = self.announce(&key, ops, by)?;
        let entries: Vec<_> = t
            .ops
            .iter()
            .filter_map(crate::liveops::reapplied)
            .map(|op| crate::livejournal::Entry { id: self.live_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed), by: by.to_string(), op })
            .collect();
        if !entries.is_empty() {
            if let Err(e) = crate::livejournal::append(&self.sessions.journal(&key), &entries) {
                eprintln!("live ops {key}: journal: {e}");
            }
            self.live_give(&mut w, page, entries);
        }
        Ok(t)
    }

    /// Ops (journaled already) for the page's applier: started when the page has none.
    fn live_give(self: &Arc<Self>, w: &mut HashMap<String, LiveWait>, page: &Page, entries: Vec<crate::livejournal::Entry>) {
        let key = page.key();
        let fresh = !w.contains_key(&key);
        let lw = w.entry(key).or_default();
        lw.ops.extend(entries);
        lw.bell.notify_one();
        if fresh {
            let (q, page) = (self.clone(), page.clone());
            tokio::spawn(async move { q.live_run(page).await });
        }
    }

    /// The ops a stopped server left in the pages' journals and not in their sessions: given to their appliers again
    /// (after the flush that replays the op log, live_batch's check).
    fn live_replay(self: &Arc<Self>) {
        let mut w = self.live_wait.lock().unwrap();
        for (key, path) in self.sessions.journals() {
            let done = crate::livejournal::logged_ids(&self.sessions.oplog(&key));
            let left: Vec<_> = crate::livejournal::read(&path).into_iter().filter(|e| !done.contains(&e.id)).collect();
            let _ = crate::livejournal::drop_done(&path, &done);
            match self.page_of(&key) {
                Some(page) if !left.is_empty() => {
                    eprintln!("live ops {key}: {} from before the restart", left.len());
                    self.live_give(&mut w, &page, left);
                }
                _ => {}
            }
        }
    }

    /// The page's applier: its ops into its session as they come, a batch at a time (what came while one was being
    /// applied goes in the next). Closes after [`LIVE_IDLE`] without ops.
    async fn live_run(&self, page: Page) {
        let key = page.key();
        let mut ap: Option<Applier> = None;
        let mut tries = 0;
        loop {
            let (batch, bell) = {
                let mut w = self.live_wait.lock().unwrap();
                let Some(lw) = w.get_mut(&key) else { return };
                (std::mem::take(&mut lw.ops), lw.bell.clone())
            };
            if batch.is_empty() {
                if tokio::time::timeout(LIVE_IDLE, bell.notified()).await.is_err() {
                    let mut w = self.live_wait.lock().unwrap();
                    if w.get(&key).is_some_and(|lw| lw.ops.is_empty()) {
                        w.remove(&key);
                        return;
                    }
                }
                continue;
            }
            let t0 = std::time::Instant::now();
            match self.live_batch(&page, &mut ap, &batch).await {
                Ok(ms) => {
                    tries = 0;
                    eprintln!("live ops {key}: {} in the session ({ms} ms in page.py, {} ms in all)", batch.len(), t0.elapsed().as_millis());
                }
                Err(e) => {
                    ap = None;
                    tries += 1;
                    if tries >= LIVE_TRIES {
                        tries = 0;
                        self.live_done(&key, &batch);
                        eprintln!("live ops {key}: {} given up: {e:#}", batch.len());
                    } else {
                        eprintln!("live ops {key}: {e:#} (again in a moment)");
                        // (first in the line: the page's order)
                        if let Some(lw) = self.live_wait.lock().unwrap().get_mut(&key) {
                            drop(lw.ops.splice(0..0, batch));
                        }
                        tokio::time::sleep(LIVE_AGAIN).await;
                    }
                }
            }
        }
    }

    /// One batch through the page's applier (started, or started again for a new session or after it died; one try
    /// more when it dies on it). -> ms page.py took.
    async fn live_batch(&self, page: &Page, ap: &mut Option<Applier>, batch: &[crate::livejournal::Entry]) -> Result<u64> {
        let s = &self.sessions;
        let key = page.key();
        let line = format!("{}\n", crate::livejournal::batch(batch));
        let lock = s.lock(&key);
        let _held = lock.lock().await;
        if s.has_unsaved(&key) && !s.trusted(&key) {
            self.flush_locked(page).await;
            if s.has_unsaved(&key) {
                anyhow::bail!("los cambios sin guardar de la página no se pudieron escribir en el PSD");
            }
        }
        let env = s.for_page(&key, &page.dir, &page.psd()).await.ok_or_else(|| anyhow::anyhow!("no Capishot session"))?;
        let mut res = Err(anyhow::anyhow!("no try"));
        for _ in 0..2 {
            if ap.as_mut().is_none_or(|a| a.env != env || a.child.try_wait().ok().flatten().is_some()) {
                *ap = Some(self.applier(page, env.clone())?);
            }
            let a = ap.as_mut().unwrap();
            res = tokio::time::timeout(Duration::from_secs(self.cfg.tools.timeout), Self::applier_send(a, &line))
                .await
                .unwrap_or_else(|_| Err(anyhow::anyhow!("timed out")));
            match &res {
                Err(_) => *ap = None, // (it died or hung: a new one, the same batch)
                Ok(_) => break,
            }
        }
        let res = res.and_then(|r| {
            if r["ok"] == true {
                Ok(r["ms"].as_u64().unwrap_or(0))
            } else {
                Err(anyhow::anyhow!("{}", r["error"].as_str().unwrap_or("failed")))
            }
        });
        // (in the session's op log now: out of the journal before a flush can come; one that failed stays for its next try)
        if res.is_ok() {
            self.live_done(&key, batch);
        }
        s.after(&key, res.is_ok());
        res
    }

    /// The batch out of the page's journal: in its session's op log, or given up.
    fn live_done(&self, key: &str, batch: &[crate::livejournal::Entry]) {
        let _w = self.live_wait.lock().unwrap();
        let done = batch.iter().map(|e| e.id).collect();
        if let Err(e) = crate::livejournal::drop_done(&self.sessions.journal(key), &done) {
            eprintln!("live ops {key}: journal: {e}");
        }
    }

    fn applier(&self, page: &Page, session: Vec<(String, String)>) -> Result<Applier> {
        let t = &self.cfg.tools;
        let mut child = tokio::process::Command::new(&t.python)
            .arg(self.cfg.tool(&t.page))
            .args(["live", &page.project, &page.chapter, &page.page])
            .env("CAPIKOMA_ROOT", &self.cfg.root)
            .env("CAPIKOMA_WALLET", crate::credits::work_wallet(&self.cfg.root, &page.project).unwrap_or_default())
            .env("PYTHONIOENCODING", "utf-8")
            .envs(session.iter().cloned())
            .current_dir(&t.cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()?;
        killed_first(child.id());
        let stdin = child.stdin.take().ok_or_else(|| anyhow::anyhow!("no stdin"))?;
        let out = BufReader::new(child.stdout.take().ok_or_else(|| anyhow::anyhow!("no stdout"))?).lines();
        Ok(Applier { child, stdin, out, env: session })
    }

    /// A batch line to the applier and its reply (lines that are not one, a tool's print, are skipped).
    async fn applier_send(a: &mut Applier, line: &str) -> Result<serde_json::Value> {
        use tokio::io::AsyncWriteExt;
        a.stdin.write_all(line.as_bytes()).await?;
        a.stdin.flush().await?;
        loop {
            let Some(l) = a.out.next_line().await? else { anyhow::bail!("page.py live exited") };
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&l) {
                if v.get("ok").is_some() {
                    return Ok(v);
                }
            }
        }
    }

    /// The page's ops after version `n` (None: some left the ring, the tab pulls the page by difference).
    pub fn ops_since(&self, key: &str, n: u64) -> (u64, Option<Vec<serde_json::Value>>) {
        self.live.since(key, n)
    }

    fn save(&self, jobs: &VecDeque<Job>) {
        let path = self.cfg.state_dir().join("jobs.json");
        if let Ok(b) = serde_json::to_vec(jobs) {
            let _ = write_atomic(&path, &b);
        }
    }

    fn emit(&self, job: &Job) {
        let _ = self.events.send(Event::Job(Box::new(job.clone())));
        self.changed.notify_waiters();
    }

    /// A pipeline tool is running (background work should step aside).
    pub fn busy(&self) -> bool {
        self.jobs.lock().unwrap().iter().any(|j| j.state == State::Running)
    }

    /// The PSD of a page that has its raw and no PSD yet (just imported, or from before PSDs came with the page).
    pub fn init_missing(&self, page: &Page) {
        if page.raw().is_some() && !page.psd().exists() {
            self.push(page, vec![Step::Init], "capikoma");
        }
    }

    /// A work's pictures were dropped (the idle sweep, lib.rs): rendered again when asked, whatever was done before.
    pub fn forget_rendered(&self, project: &str) {
        self.rendered.lock().unwrap().retain(|(p, ..)| p != project);
    }

    /// A job waits or runs on this page.
    pub fn page_busy(&self, page: &Page) -> bool {
        self.jobs.lock().unwrap().iter().any(|j| matches!(j.state, State::Queued | State::Running) && j.project == page.project && j.chapter == page.chapter && j.page == page.page)
    }

    /// Renders the views of a PSD that has none (or older ones), unless a job is on the page; once per PSD version.
    pub fn render_missing(&self, page: &Page, psd_ms: u64) {
        if self.page_busy(page) || !self.rendered.lock().unwrap().insert((page.project.clone(), page.chapter.clone(), page.page.clone(), psd_ms)) {
            return;
        }
        self.push(page, vec![Step::Render], "capikoma");
    }

    pub fn list(&self) -> Vec<Job> {
        self.jobs.lock().unwrap().iter().rev().cloned().collect()
    }

    /// See [`page_of`].
    pub fn page(&self, before: Option<u64>, limit: usize, f: &Filter) -> (Vec<Job>, Option<u64>) {
        page_of(self.jobs.lock().unwrap().iter().rev(), before, limit, f)
    }

    /// What the bar says: queued, running, and failed in the last hour.
    pub fn counts(&self) -> serde_json::Value {
        let jobs = self.jobs.lock().unwrap();
        let hour = now_ms().saturating_sub(3_600_000);
        serde_json::json!({
            "queued": jobs.iter().filter(|j| j.state == State::Queued).count(),
            "running": jobs.iter().filter(|j| j.state == State::Running).count(),
            "failed_recent": jobs.iter().filter(|j| j.state == State::Failed && j.ended >= hour).count(),
            "total": jobs.len(),
        })
    }

    /// Forgets the finished jobs the filter picks (ended before `older_than` ms, when given); how many went.
    pub fn clear(&self, f: &Filter, older_than: Option<u64>) -> usize {
        let mut jobs = self.jobs.lock().unwrap();
        let n = jobs.len();
        jobs.retain(|j| !(j.finished() && f.matches(j) && older_than.is_none_or(|t| j.ended < t)));
        let removed = n - jobs.len();
        if removed > 0 {
            self.save(&jobs);
            drop(jobs);
            self.changed.notify_waiters();
        }
        removed
    }

    pub fn get(&self, id: u64) -> Option<Job> {
        self.jobs.lock().unwrap().iter().find(|j| j.id == id).cloned()
    }

    /// Queues the steps for a page. If the same page already waits with the same steps, that job is reused.
    /// Pages with a job queued or running: (project, chapter, page).
    pub fn active_pages(&self) -> std::collections::HashSet<(String, String, String)> {
        self.jobs.lock().unwrap().iter().filter(|j| matches!(j.state, State::Queued | State::Running)).map(|j| (j.project.clone(), j.chapter.clone(), j.page.clone())).collect()
    }

    /// The jobs still to finish, briefly: (project, chapter, page, running).
    pub fn active_brief(&self) -> Vec<(String, String, String, bool)> {
        self.jobs.lock().unwrap().iter().filter(|j| matches!(j.state, State::Queued | State::Running)).map(|j| (j.project.clone(), j.chapter.clone(), j.page.clone(), j.state == State::Running)).collect()
    }

    pub fn push(&self, page: &Page, steps: Vec<Step>, by: &str) -> Job {
        self.push_for(page, steps, by, None)
    }

    /// A job paid by `pay` (its AI calls and server image work are charged to its work's scan's wallet).
    pub fn push_for(&self, page: &Page, steps: Vec<Step>, by: &str, pay: Option<crate::credits::Payer>) -> Job {
        let mut jobs = self.jobs.lock().unwrap();
        if let Some(j) = jobs.iter().find(|j| {
            matches!(j.state, State::Queued | State::Running) && j.project == page.project && j.chapter == page.chapter && j.page == page.page && j.steps == steps
        }) {
            return j.clone();
        }
        let mut next = self.next.lock().unwrap();
        let job = Job {
            id: *next,
            project: page.project.clone(),
            chapter: page.chapter.clone(),
            page: page.page.clone(),
            steps,
            current: 0,
            state: State::Queued,
            log: String::new(),
            warnings: vec![],
            error: None,
            said: false,
            by: by.into(),
            payer: pay.as_ref().map(|p| p.who.clone()).unwrap_or_default(),
            wallet: pay.map(|p| p.wallet),
            created: now_ms(),
            started: 0,
            ended: 0,
            gpu: None,
        };
        *next += 1;
        jobs.push_back(job.clone());
        while jobs.len() > KEEP {
            match jobs.iter().position(|j| j.finished()) {
                Some(i) => {
                    jobs.remove(i);
                }
                None => break,
            }
        }
        self.save(&jobs);
        drop(jobs);
        self.emit(&job);
        // every idle worker looks (one permit would wake only one of them for a whole batch)
        self.wake.notify_waiters();
        job
    }

    /// A job already running that nothing runs: its page's other jobs wait behind it.
    #[cfg(test)]
    pub fn held_for_test(&self, page: &Page) -> Job {
        let j = self.push(page, vec![], "human");
        self.update(j.id, |j| j.state = State::Running);
        self.get(j.id).unwrap()
    }

    #[cfg(test)]
    pub fn finish_for_test(&self, id: u64) {
        self.update(id, |j| j.state = State::Done);
    }

    #[cfg(test)]
    pub fn fail_for_test(&self, id: u64) {
        self.update(id, |j| j.state = State::Failed);
    }

    #[cfg(test)]
    pub fn say_for_test(&self, id: u64, words: &str) {
        self.update(id, |j| {
            j.state = State::Failed;
            j.error = Some(words.to_string());
            j.said = true;
        });
    }

    pub fn cancel(&self, id: u64) -> Option<Job> {
        let mut jobs = self.jobs.lock().unwrap();
        let j = jobs.iter_mut().find(|j| j.id == id)?;
        match j.state {
            State::Queued => {
                j.state = State::Canceled;
                j.ended = now_ms();
            }
            State::Running => {
                self.cancel.lock().unwrap().insert(id);
            }
            _ => {}
        }
        let j = j.clone();
        self.save(&jobs);
        drop(jobs);
        self.emit(&j);
        Some(j)
    }

    /// The job again from the step that failed; a paid one is paid by `pay` (its scan, whoever retries it).
    pub fn retry(&self, id: u64, pay: Option<crate::credits::Payer>) -> Option<Job> {
        let j = self.get(id)?;
        let page = Page { project: j.project.clone(), chapter: j.chapter.clone(), page: j.page.clone(), dir: self.cfg.root.join(&j.project) };
        let from = if j.state == State::Failed { j.current } else { 0 };
        let steps = j.steps[from.min(j.steps.len().saturating_sub(1))..].to_vec();
        Some(self.push_for(&page, steps, &j.by, j.wallet.as_ref().and(pay)))
    }

    /// Waits until a job has finished and returns it.
    pub async fn wait(&self, id: u64) -> Option<Job> {
        loop {
            let notified = self.changed.notified();
            let j = self.get(id)?;
            if j.finished() {
                return Some(j);
            }
            let _ = tokio::time::timeout(Duration::from_secs(2), notified).await;
        }
    }

    fn update(&self, id: u64, f: impl FnOnce(&mut Job)) -> Option<Job> {
        let mut jobs = self.jobs.lock().unwrap();
        let j = jobs.iter_mut().find(|j| j.id == id)?;
        f(j);
        let j = j.clone();
        if j.finished() || j.state == State::Running && j.log.is_empty() {
            self.save(&jobs);
        }
        Some(j)
    }

    async fn worker(self: Arc<Self>) {
        loop {
            // (a new job waits while the container is short of memory: at its limit the system kills a running one)
            if memory_short() && self.busy() {
                tokio::time::sleep(Duration::from_secs(1)).await;
                continue;
            }
            let next = {
                let mut jobs = self.jobs.lock().unwrap();
                pick(&jobs).map(|i| &mut jobs[i]).map(|j| {
                    j.state = State::Running;
                    j.started = now_ms();
                    j.clone()
                })
            };
            let Some(job) = next else {
                // a push or a finished job wakes it; the second is a safety net (a page freed, a missed wake)
                let _ = tokio::time::timeout(Duration::from_secs(1), self.wake.notified()).await;
                continue;
            };
            self.emit(&job);
            self.run(job).await;
            // its page is free: a worker waiting for it can take the page's next job
            self.wake.notify_waiters();
        }
    }

    async fn run(self: &Arc<Self>, job: Job) {
        if let (Some(w), Some(left)) = (&job.wallet, self.left.get()) {
            if left(w) <= 0.0 {
                if let Some(j) = self.update(job.id, |j| {
                    j.state = State::Failed;
                    j.error = Some(crate::api::NO_BALANCE_JOB.into());
                    j.push_log("✖ sin saldo de Capikoma");
                    j.ended = now_ms();
                }) {
                    self.emit(&j);
                }
                return;
            }
        }
        if let Some(b) = self.bucket.get() {
            if let Err(e) = b.ensure(&job.project, &job.chapter).await {
                tracing::warn!("bucket: bringing {}/{} back: {e:#}", job.project, job.chapter);
                if let Some(j) = self.update(job.id, |j| {
                    j.state = State::Failed;
                    j.error = Some(crate::bucket::NOT_BACK.into());
                    j.said = true;
                    j.ended = now_ms();
                }) {
                    self.emit(&j);
                }
                return;
            }
        }
        let dir = self.cfg.root.join(&job.project);
        let page = Page { project: job.project.clone(), chapter: job.chapter.clone(), page: job.page.clone(), dir };
        // (cut by a restart and put back: from the step it was on, once the server before this one is surely gone)
        let from = if job.log.contains(RESUMED) { job.current.min(job.steps.len().saturating_sub(1)) } else { 0 };
        if from > 0 || job.log.contains(RESUMED) {
            let since = crate::agentapi::started_ago();
            if since < RESUME_WAIT {
                tokio::time::sleep(RESUME_WAIT - since).await;
            }
        }
        for (i, step) in job.steps.iter().enumerate().skip(from) {
            if let Some(j) = self.update(job.id, |j| {
                j.current = i;
                j.push_log(&format!("▶ {} {}", step.label(), page.key()));
            }) {
                self.emit(&j);
            }
            // a tool's edit (an agent's, the AI's): its texts told as ops too, the moment it ends (liveops.rs), from
            // its layers as the session had them right before and after it (page.py `job_trees`, in the same hold)
            let texts = matches!(step, Step::Edit(ops) if ops.as_array().is_some_and(|a| !a.is_empty() && !a.iter().any(|o| ["merge_kit", "clean_image", "live", "rebase"].contains(&o["op"].as_str().unwrap_or("")) || (o["op"] == "revert" && o["group"] == "base"))));
            let trees = texts.then(|| self.cfg.state_dir().join(format!("trees-{}-{}.json", job.id, i)));
            let res = self.run_step(job.id, &page, step, trees.as_deref()).await;
            if let Some(f) = &trees {
                if res.is_ok() {
                    self.post_trees(&page, &job, f);
                }
                let _ = std::fs::remove_file(f);
            }
            // (an agent's job with nobody on the chapter: no one to reload it, and five previews took 5 s of each job; a tab that comes makes them, warm.rs)
            if res.is_ok() && (!job.by.starts_with("agente:") || crate::presence::someone_in(&page.project, &page.chapter)) {
                // Build the browser previews before announcing the change, so the page reloads straight from cache.
                let langs = crate::library::project(&self.cfg, &page.project).map(|p| p.langs).unwrap_or_default();
                for layer in step.output_layers(&langs) {
                    let (cache, p) = (self.cfg.state_dir().join("cache"), page.clone());
                    let _ = tokio::task::spawn_blocking(move || crate::images::preview(&cache, &p, &layer, crate::warm::WIDTH)).await;
                }
            }
            let _ = self.events.send(Event::Page { key: page.key() });
            let canceled = self.cancel.lock().unwrap().remove(&job.id);
            match res {
                Ok(()) if !canceled => {}
                other => {
                    let (err, said) = match other {
                        Err(e) => match e.downcast_ref::<Said>() {
                            Some(s) => (s.0.clone(), true),
                            None => (format!("{}: {e:#}", step.label()), false),
                        },
                        Ok(()) => ("canceled".into(), false),
                    };
                    if let Some(j) = self.update(job.id, |j| {
                        j.state = if canceled { State::Canceled } else { State::Failed };
                        j.error = Some(err.clone());
                        j.said = said;
                        j.push_log(&format!("✖ {err}"));
                        j.ended = now_ms();
                    }) {
                        self.emit(&j);
                    }
                    return;
                }
            }
        }
        if let Some(j) = self.update(job.id, |j| {
            j.state = State::Done;
            j.current = j.steps.len();
            j.ended = now_ms();
            j.push_log("✔ done");
        }) {
            self.emit(&j);
        }
    }

    /// A tool's layers before and after (a part of it, or all of it: page.py `job_trees`), told as its ops.
    fn post_trees(self: &Arc<Self>, page: &Page, job: &Job, f: &std::path::Path) {
        let t = std::fs::read(f).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
        let Some(t) = t else { return };
        let mut ops = crate::liveops::text_ops(&t["before"], &t["after"]);
        // (what the trees don't show, said by the tool: a text's corners, its shape, one word's style)
        ops.extend(t["ops"].as_array().cloned().unwrap_or_default());
        if !ops.is_empty() {
            if let Err(e) = self.post_job_ops(page, &ops, &job.by) {
                eprintln!("ops of job {}: {e}", job.id);
            }
        }
    }

    fn command(&self, page: &Page, step: &Step, by: &str) -> Result<(std::path::PathBuf, Vec<String>, Vec<(String, String)>)> {
        let t = &self.cfg.tools;
        let mut env = vec![
            ("CAPIKOMA_ROOT".to_string(), self.cfg.root.to_string_lossy().to_string()),
            ("CAPIKOMA_BY".to_string(), by.to_string()),
            ("CAPIKOMA_AI_MODEL".to_string(), self.cfg.ai.model.clone()),
            ("CAPIKOMA_AI_EFFORT".to_string(), self.cfg.ai.effort.clone()),
        ];
        // (a work of a scan with fonts of its own: the Capishot a job starts finds them with the common ones)
        if let Some(home) = crate::projectcfg::render_fonts_home(&self.cfg.root, crate::capibara::read_work_scan(&page.dir)) {
            env.push(("XDG_DATA_HOME".to_string(), home.to_string_lossy().to_string()));
        }
        if let Step::Optimize(view) = step {
            if view != "raw" && view != "clean" {
                crate::library::safe_lang(view).map_err(|_| anyhow::anyhow!("invalid language"))?;
            }
            let s = |p: std::path::PathBuf| p.to_string_lossy().to_string();
            let args = vec![s(self.cfg.optimizer()), "file".into(), s(page.render(view)), s(page.optimized(view, "webp")), "webp".into()];
            return Ok((t.python.clone(), args, env));
        }
        let script = self.cfg.tool(&t.page).to_string_lossy().to_string();
        let mut args = vec![script];
        let (cmd, extra) = match step {
            Step::Init => ("init", vec![]),
            Step::Auto => ("auto", vec![]),
            Step::AutoTo(u) => {
                if u.split(',').enumerate().any(|(i, x)| if i == 0 { !["upscale", "mask", "clean", "all"].contains(&x) } else { !AUTO_FLAGS.contains(&x) }) {
                    anyhow::bail!("invalid step");
                }
                ("auto", vec![u.clone()])
            }
            Step::Translate => ("translate", vec![]),
            Step::TranslateTo(l) => {
                if l.iter().any(|x| crate::library::safe_lang(x).is_err()) {
                    anyhow::bail!("invalid language");
                }
                ("translate", vec![l.join(",")])
            }
            Step::Render => ("render", vec![]),
            Step::Restore(id) => {
                if id.contains(['/', '\\']) || id.contains("..") {
                    anyhow::bail!("invalid history id");
                }
                ("restore", vec![id.clone()])
            }
            Step::Optimize(_) => unreachable!("(above)"),
            Step::Edit(ops) => {
                let dir = self.cfg.state_dir().join("tmp");
                std::fs::create_dir_all(&dir)?;
                // (a counter: two edits of one millisecond shared a file, and the first to end took it from the other)
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let f = dir.join(format!("ops-{}-{}-{}.json", std::process::id(), now_ms(), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
                std::fs::write(&f, serde_json::to_vec(ops)?)?;
                ("edit", vec![f.to_string_lossy().to_string()])
            }
        };
        args.extend([cmd.to_string(), page.project.clone(), page.chapter.clone(), page.page.clone()]);
        args.extend(extra);
        Ok((t.python.clone(), args, env))
    }

    /// `trees`: where page.py writes the layers its edit changed, before and after (`CAPIKOMA_JOB_TREES`).
    async fn run_step(self: &Arc<Self>, id: u64, page: &Page, step: &Step, trees: Option<&std::path::Path>) -> Result<()> {
        let job = self.get(id);
        let by = job.as_ref().map(|j| j.by.clone()).unwrap_or_else(|| "human".into());
        // (a free job that still makes a paid call is charged to its work's scan all the same)
        let payer = job.as_ref().map(|j| j.payer.clone()).unwrap_or_default();
        // (a job nobody pays for: the pipeline refuses a paid model before calling it, unpaid.py)
        let unpaid = job.as_ref().is_some_and(|j| j.wallet.is_none());
        let wallet = job.and_then(|j| j.wallet).or_else(|| crate::credits::work_wallet(&self.cfg.root, &page.project)).unwrap_or_default();
        let (exe, args, mut env) = self.command(page, step, &by)?;
        if unpaid {
            env.push(("CAPIKOMA_UNPAID".to_string(), "1".to_string()));
        }
        env.push(("CAPIKOMA_WALLET".to_string(), wallet));
        env.push(("CAPIKOMA_PAYER".to_string(), payer));
        if let Some(t) = trees {
            env.push(("CAPIKOMA_JOB_TREES".to_string(), t.to_string_lossy().to_string()));
        }
        // (Optimizar reads the render only: it holds neither the page nor its session)
        if matches!(step, Step::Optimize(_)) {
            return self.run_child(id, page, step, exe, args, env).await;
        }
        // the PSD written first when the step can't go on from the session's unsaved changes (it writes the PSD
        // itself, or the session lost them: a replay). A step in the page's session lets it go once it has it: its
        // process takes the session only while it talks to Capishot (capi.py Shared, the page's lock file), so a
        // translation waiting for the AI and a clean of the same page run at once (realtime phase 7); a step with
        // its own Capishot (init, auto) holds the page until it ends.
        let s = &self.sessions;
        let lock = s.lock(&page.key());
        let held = lock.lock().await;
        if s.has_unsaved(&page.key()) && !(step.takes_unsaved() && s.trusted(&page.key())) {
            self.flush_locked(page).await;
            if s.has_unsaved(&page.key()) {
                anyhow::bail!("los cambios sin guardar de la página no se pudieron escribir en el PSD");
            }
        }
        let _held = if step.shares_session() {
            if let Some(e) = s.for_page(&page.key(), &page.dir, &page.psd()).await {
                env.extend(e);
            }
            drop(held);
            None
        } else {
            Some(held)
        };
        s.enter(&page.key());
        let res = self.run_child(id, page, step, exe, args, env).await;
        s.leave(&page.key());
        if step.shares_session() {
            // (a job cancelled or killed half way: what the session holds isn't what the log says; a flush first)
            let stopped = self.cancel.lock().unwrap().contains(&id);
            s.after(&page.key(), res.is_ok() && !stopped);
        }
        res
    }

    async fn run_child(self: &Arc<Self>, id: u64, page: &Page, step: &Step, exe: std::path::PathBuf, args: Vec<String>, env: Vec<(String, String)>) -> Result<()> {
        let mut cmd = tokio::process::Command::new(&exe);
        cmd.args(&args)
            .current_dir(&self.cfg.tools.cwd)
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUNBUFFERED", "1")
            .envs(env)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        let mut child = cmd.spawn().map_err(|e| anyhow::anyhow!("cannot start {}: {e}", exe.display()))?;
        killed_first(child.id());
        let (out, err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        fn pump<R: AsyncRead + Unpin + Send + 'static>(r: R, tx: tokio::sync::mpsc::UnboundedSender<String>) {
            tokio::spawn(async move {
                let mut lines = BufReader::new(r).lines();
                while let Ok(Some(l)) = lines.next_line().await {
                    if tx.send(l).is_err() {
                        break;
                    }
                }
            });
        }
        pump(out, tx.clone());
        pump(err, tx);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(self.cfg.tools.timeout);
        let mut last_emit = std::time::Instant::now();
        // log lines held back by the throttle go out on the next tick (a step's first line, then minutes of silence)
        let mut pending = false;
        let mut said = None;
        let status = loop {
            tokio::select! {
                line = rx.recv() => match line {
                    // (a part of a tool's edit done, its session let go to someone waiting: its ops told now)
                    Some(l) if l.starts_with("@@capikoma-trees ") => {
                        let f = std::path::PathBuf::from(l["@@capikoma-trees ".len()..].trim());
                        if let Some(j) = self.get(id) {
                            self.post_trees(page, &j, &f);
                        }
                        let _ = std::fs::remove_file(&f);
                    }
                    Some(l) if l.starts_with("@@capikoma-said ") => {
                        let w = l["@@capikoma-said ".len()..].trim().to_string();
                        self.update(id, |j| j.push_log(&w));
                        said = Some(w);
                    }
                    Some(l) => {
                        let warn = l.contains("warning") || l.contains("does not fit");
                        let j = self.update(id, |j| {
                            j.push_log(&l);
                            if warn { j.warnings.push(l.trim().to_string()); }
                        });
                        if let Some(j) = j {
                            if last_emit.elapsed() > Duration::from_millis(400) {
                                last_emit = std::time::Instant::now();
                                pending = false;
                                self.emit(&j);
                            } else {
                                pending = true;
                            }
                        }
                    }
                    None => break child.wait().await?,
                },
                _ = tokio::time::sleep(Duration::from_millis(300)) => {
                    if pending {
                        if let Some(j) = self.get(id) {
                            last_emit = std::time::Instant::now();
                            pending = false;
                            self.emit(&j);
                        }
                    }
                    let canceled = self.cancel.lock().unwrap().contains(&id);
                    if canceled || tokio::time::Instant::now() > deadline {
                        let _ = child.kill().await;
                        if canceled { return Ok(()); }
                        anyhow::bail!("timed out after {} s", self.cfg.tools.timeout);
                    }
                }
            }
        };
        if let Step::Edit(_) = step {
            if let Some(f) = args.last() {
                let _ = std::fs::remove_file(f);
            }
        }
        if !status.success() {
            let last = self.get(id).and_then(|j| j.log.lines().rev().find(|l| !l.trim().is_empty()).map(str::to_string)).unwrap_or_default();
            if let Some(w) = said {
                return Err(Said(w).into());
            }
            anyhow::bail!("exit code {}: {}", status.code().unwrap_or(-1), last);
        }
        Ok(())
    }
}

/// Whether the page has texts in some language and none in another (from the PSD's layer cache).
pub fn missing_langs(page: &Page, langs: &[String]) -> bool {
    let Ok(b) = std::fs::read(page.layers_cache()) else { return true };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&b) else { return true };
    let n = |l: &str| v["groups"][format!("lang_{l}")]["children"].as_array().map_or(0, |a| a.len());
    langs.iter().any(|l| n(l) > 0) && langs.iter().any(|l| n(l) == 0)
}

/// Steps for a page: `stale` renders views older than the PSD, `init` creates the PSD, `auto` lets the AI do it.
pub fn downstream(page: &Page, from: &str, langs: &[String]) -> Vec<Step> {
    use crate::library::Stage;
    let has_psd = page.psd().exists();
    match from {
        "init" if !has_psd => vec![Step::Init],
        "auto" => vec![Step::Auto],
        "translate" if has_psd && missing_langs(page, langs) => vec![Step::Translate],
        "render" if has_psd => vec![Step::Render],
        "stale" if has_psd => {
            let st = page.status(langs);
            let stale = st.clean != Stage::Ok || st.up != Stage::Ok || st.langs.iter().any(|l| l.render != Stage::Ok);
            if stale { vec![Step::Render] } else { vec![] }
        }
        _ => vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimizar_is_a_free_step_on_the_views_that_writes_no_layer() {
        let s = Step::parse("optimize:es").unwrap();
        assert_eq!(s, Step::Optimize("es".into()));
        assert_eq!(serde_json::to_value(&s).unwrap(), serde_json::json!({"tool": "optimize", "arg": "es"}));
        assert!(!s.paid());
        assert!(!s.shares_session());
        assert_eq!(s.groups(), Some(vec!["views".to_string()]), "never beside a render of the page");
        assert!(s.output_layers(&["es".into()]).is_empty());
        assert_eq!(s.label(), "optimizar ES");
    }

    #[test]
    fn a_restore_or_an_init_writes_the_unsaved_changes_first() {
        assert!(Step::Edit(serde_json::json!([])).takes_unsaved());
        assert!(Step::Render.takes_unsaved());
        assert!(Step::Restore("psd@1@ana.psd".into()).shares_session(), "through the session");
        assert!(!Step::Restore("psd@1@ana.psd".into()).takes_unsaved(), "its history step must hold them");
        assert!(!Step::Init.takes_unsaved() && !Step::Auto.takes_unsaved());
    }

    #[test]
    fn a_job_cut_by_a_restart_goes_on_by_itself_once() {
        let mut j = Job { current: 1, ..job(1, "w", "c", State::Running) };
        resume_or_fail(&mut j);
        assert_eq!((j.state, j.current, j.error.is_none()), (State::Queued, 1, true), "back in the queue, at its step");
        assert!(j.log.contains(RESUMED));
        // cut again: it fails and says so
        j.state = State::Running;
        resume_or_fail(&mut j);
        assert_eq!(j.state, State::Failed);
        assert!(j.error.as_deref().unwrap().contains("Se reinició el servidor"));
        // an agent's call is the agent's to send again
        let mut a = Job { by: "agente:x".into(), ..job(2, "w", "c", State::Running) };
        resume_or_fail(&mut a);
        assert_eq!(a.state, State::Failed);
    }

    fn job(id: u64, project: &str, chapter: &str, state: State) -> Job {
        Job {
            id,
            project: project.into(),
            chapter: chapter.into(),
            page: format!("p{id:03}"),
            steps: vec![Step::Render],
            current: 0,
            state,
            log: "some log".into(),
            warnings: vec![],
            error: None,
            said: false,
            by: "human".into(),
            wallet: None,
            payer: String::new(),
            created: id,
            started: id,
            ended: id,
            gpu: None,
        }
    }

    fn all() -> Vec<Job> {
        // newest first, as the queue lists them
        vec![
            job(7, "a", "c1", State::Running),
            job(6, "a", "c2", State::Failed),
            job(5, "b", "c1", State::Done),
            job(4, "a", "c1", State::Done),
            job(3, "a", "c1", State::Canceled),
            job(2, "b", "c1", State::Queued),
            job(1, "a", "c1", State::Done),
        ]
    }

    fn queued(id: u64, project: &str, page: &str, by: &str) -> Job {
        Job { page: page.into(), by: by.into(), started: 0, ..job(id, project, "c1", State::Queued) }
    }

    #[test]
    fn no_write_of_the_page_under_a_job_that_lets_the_session_go() {
        let tools = |name: &str| vec![Step::Edit(serde_json::json!([{"op": "ai_tools", "calls": [{"name": name}]}]))];
        let mut on: VecDeque<Job> = VecDeque::new();
        on.push_back(Job { steps: tools("page_auto"), ..queued(9, "a", "p001", "agente:r") });
        let key = format!("a/{}/p001", on[0].chapter);
        assert!(!pausing(&on, &key), "queued: nothing of it in the session yet");
        on[0].state = State::Running;
        assert!(pausing(&on, &key), "a running page_auto");
        assert!(!pausing(&on, &format!("a/{}/p002", on[0].chapter)), "another page");
        on[0].steps = tools("edit_text");
        assert!(!pausing(&on, &key), "a tool that doesn't let go");
    }

    #[test]
    fn a_process_that_says_its_error_in_words_keeps_them() {
        let e: anyhow::Error = Said("Se perdió. Puedes lanzarlo de nuevo.".into()).into();
        assert_eq!(e.downcast_ref::<Said>().map(|s| s.0.as_str()), Some("Se perdió. Puedes lanzarlo de nuevo."));
    }

    #[test]
    fn works_take_turns_and_a_page_keeps_its_order() {
        let mut q: VecDeque<Job> = VecDeque::new();
        // work a ran last (a long batch), b never ran
        q.push_back(Job { started: 10, ..job(1, "a", "c1", State::Done) });
        q.push_back(Job { started: 5, ..job(2, "b", "c1", State::Done) });
        q.push_back(queued(3, "a", "p001", "ai"));
        q.push_back(queued(4, "a", "p002", "ai"));
        q.push_back(queued(5, "b", "p001", "human"));
        q.push_back(queued(6, "b", "p001", "human"));
        assert_eq!(q[pick(&q).unwrap()].id, 5, "b's turn: it ran longer ago");
        q[4].state = State::Running;
        q[4].started = 20;
        // b's next job is on the page that is running: only after it; a goes now
        assert_eq!(q[pick(&q).unwrap()].id, 3);
        q[4].state = State::Done;
        assert_eq!(q[pick(&q).unwrap()].id, 3, "a ran longer ago than b now");
    }

    #[test]
    fn an_agents_call_doesnt_wait_behind_anothers_chapter() {
        let mut q: VecDeque<Job> = VecDeque::new();
        for i in 1..=3 {
            q.push_back(Job { state: State::Running, started: 5, ..queued(i, "a", &format!("p00{i}"), "agente:typist") });
        }
        for i in 4..=6 {
            q.push_back(queued(i, "a", &format!("p00{i}"), "agente:typist"));
        }
        q.push_back(queued(7, "a", "p009", "agente:cleaner"));
        assert_eq!(q[pick(&q).unwrap()].id, 7, "fewest running goes next, though it came last");
        q[6].state = State::Running;
        q[6].started = 6;
        assert_eq!(q[pick(&q).unwrap()].id, 4, "then the chapter goes on, in order");
    }

    #[test]
    fn memory_is_short_by_what_programs_hold_not_the_cache() {
        let stat = "anon 8000\nfile 90000\n";
        assert!(held_over("10000\n", stat, 0.6));
        assert!(!held_over("20000\n", stat, 0.6), "under its share");
        assert!(!held_over("max\n", stat, 0.6), "no limit");
        assert!(!held_over("", "", 0.6), "nothing to read");
    }

    #[test]
    fn workers_run_different_pages_never_one_page_twice() {
        let mut q: VecDeque<Job> = VecDeque::new();
        q.push_back(queued(1, "a", "p001", "human"));
        q.push_back(queued(2, "a", "p001", "human"));
        q.push_back(queued(3, "a", "p002", "human"));
        let first = pick(&q).unwrap();
        assert_eq!(q[first].id, 1);
        q[first].state = State::Running;
        q[first].started = 5;
        assert_eq!(q[pick(&q).unwrap()].id, 3, "a second worker takes another page, not p001's next job");
        q[2].state = State::Running;
        assert!(pick(&q).is_none(), "p001's next job waits for the running one");
    }

    #[test]
    fn one_job_per_layer_group_of_a_page() {
        let edit = |ops: serde_json::Value| vec![Step::Edit(ops)];
        let mut q: VecDeque<Job> = VecDeque::new();
        q.push_back(Job { steps: edit(serde_json::json!([{"op": "clean_image", "path": "x.png"}])), ..queued(1, "a", "p001", "human") });
        q.push_back(Job { steps: vec![Step::TranslateTo(vec!["es".into(), "redo".into()])], ..queued(2, "a", "p001", "ai") });
        q.push_back(Job { steps: edit(serde_json::json!([{"op": "merge_kit", "path": "k.psd", "layers": {"lang_es": {}}}])), ..queued(3, "a", "p001", "human") });
        q.push_back(Job { steps: edit(serde_json::json!([{"op": "merge_kit", "path": "k.psd", "layers": {"lang_en": {}}}])), ..queued(4, "a", "p001", "human") });
        q.push_back(Job { steps: vec![Step::AutoTo("all".into())], ..queued(5, "a", "p001", "ai") });
        q.push_back(Job { steps: edit(serde_json::json!([{"op": "live", "ops": [{"layer": "lang_pt/fragment_1_1"}]}])), ..queued(6, "a", "p001", "human") });
        let run = |q: &mut VecDeque<Job>| {
            let i = pick(q)?;
            q[i].state = State::Running;
            q[i].started = 1;
            Some(q[i].id)
        };
        // the clean, en and es at once (a person's first); es's per-layer save waits for es's translation
        assert_eq!(run(&mut q), Some(1));
        assert_eq!(run(&mut q), Some(4));
        assert_eq!(run(&mut q), Some(2));
        // the auto is the whole page: it waits, and so does everything queued after it
        assert_eq!(run(&mut q), None);
        q.iter_mut().filter(|j| j.state == State::Running).for_each(|j| j.state = State::Done);
        assert_eq!(run(&mut q), Some(3));
        assert_eq!(run(&mut q), None, "the auto waits for es's save, pt's live ops for the auto");
        assert_eq!(Step::Edit(serde_json::json!([{"op": "ai_tools", "calls": []}])).groups(), None, "an op that can't say what it touches is the whole page");
    }

    #[test]
    fn an_agents_tool_runs_beside_a_page_auto_that_lets_the_session_go() {
        let tools = |n: &str| vec![Step::Edit(serde_json::json!([{"op": "ai_tools", "calls": [{"name": n, "input": {}}]}]))];
        let mut q: VecDeque<Job> = VecDeque::new();
        q.push_back(Job { steps: tools("page_auto"), ..queued(1, "a", "p001", "agente:r") });
        q.push_back(Job { steps: tools("edit_text"), ..queued(2, "a", "p001", "agente:t") });
        q.push_back(Job { steps: tools("clean_zone"), ..queued(3, "a", "p001", "agente:l") });
        q.push_back(Job { steps: vec![Step::Restore("x".into())], ..queued(4, "a", "p001", "human") });
        let run = |q: &mut VecDeque<Job>| {
            let i = pick(q)?;
            q[i].state = State::Running;
            q[i].started = 1;
            Some(q[i].id)
        };
        assert!(tools("page_auto")[0].pauses() && !tools("edit_text")[0].pauses());
        assert_eq!(run(&mut q), Some(1));
        assert_eq!(run(&mut q), Some(2), "the translator's edit_text while page_auto runs");
        assert_eq!(run(&mut q), None, "the cleaner's tool after the edit_text (whole-page tools keep their order)");
        q[1].state = State::Done;
        assert_eq!(run(&mut q), Some(3));
        q[2].state = State::Done;
        assert_eq!(run(&mut q), None, "a restore writes the PSD: it waits for the page_auto");
    }

    #[test]
    fn every_step_of_a_page_runs_beside_the_others() {
        // (realtime phase 7: the upscale, the clean, a language's texts and a translation of one page at once)
        let g = |ops: serde_json::Value| Step::Edit(ops).groups();
        // (a new base can change the page's size, and everything above follows: it runs alone)
        assert_eq!(g(serde_json::json!([{"op": "rebase", "source": "cache"}])), None);
        assert_eq!(g(serde_json::json!([{"op": "retype", "langs": ["es"]}])), Some(vec!["lang_es".to_string()]));
        assert_eq!(g(serde_json::json!([{"op": "redraw", "items": []}])), Some(vec!["clean".to_string()]));
        let mut q: VecDeque<Job> = VecDeque::new();
        q.push_back(Job { steps: vec![Step::Edit(serde_json::json!([{"op": "clean_fragment"}]))], ..queued(2, "a", "p001", "human") });
        q.push_back(Job { steps: vec![Step::TranslateTo(vec!["en".into()])], ..queued(3, "a", "p001", "ai") });
        q.push_back(Job { steps: vec![Step::Edit(serde_json::json!([{"op": "retype", "langs": ["es"]}]))], ..queued(4, "a", "p001", "ai") });
        for _ in 0..3 {
            let i = pick(&q).expect("none waits for another");
            q[i].state = State::Running;
            q[i].started = 1;
        }
        assert!(Step::Init.groups().is_none() && !Step::Init.paid(), "the new PSD is the whole page, and free");
    }

    #[test]
    fn inside_a_work_a_person_goes_before_the_ai() {
        let mut q: VecDeque<Job> = VecDeque::new();
        q.push_back(queued(1, "a", "p001", "ai"));
        q.push_back(queued(2, "a", "p002", "ai"));
        q.push_back(queued(3, "a", "p003", "human"));
        assert_eq!(q[pick(&q).unwrap()].id, 3);
        q[2].state = State::Done;
        assert_eq!(q[pick(&q).unwrap()].id, 1, "then the AI's, oldest first");
        q.iter_mut().for_each(|j| j.state = State::Done);
        assert!(pick(&q).is_none());
    }

    #[test]
    fn auto_steps_take_their_flags_and_refuse_unknown_ones() {
        for ok in ["auto:all", "auto:mask", "auto:clean,local,redo", "auto:all,noclean,nocheck", "auto:all,review,fix", "auto:all,local,nocheck,sfxai"] {
            assert!(Step::parse(ok).is_some(), "{ok}");
        }
        for bad in ["auto:later", "auto:upscale,bogus", "auto:all,local,", "auto:upscale,asis"] {
            assert!(Step::parse(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn pages_follow_the_cursor_and_drop_the_logs() {
        let jobs = all();
        let f = Filter::default();
        let (p1, next) = page_of(jobs.iter(), None, 3, &f);
        assert_eq!(p1.iter().map(|j| j.id).collect::<Vec<_>>(), vec![7, 6, 5]);
        assert_eq!(next, Some(5));
        assert!(p1.iter().all(|j| j.log.is_empty()));
        let (p2, next) = page_of(jobs.iter(), next, 3, &f);
        assert_eq!(p2.iter().map(|j| j.id).collect::<Vec<_>>(), vec![4, 3, 2]);
        assert_eq!(next, Some(2));
        let (p3, next) = page_of(jobs.iter(), next, 3, &f);
        assert_eq!(p3.iter().map(|j| j.id).collect::<Vec<_>>(), vec![1]);
        assert_eq!(next, None, "the last page says there is no more");
        let (exact, next) = page_of(jobs.iter(), None, 7, &f);
        assert_eq!(exact.len(), 7);
        assert_eq!(next, None, "a page that takes everything is the last one");
    }

    #[test]
    fn the_filter_picks_by_work_chapter_and_state() {
        let jobs = all();
        let ids = |f: Filter| page_of(jobs.iter(), None, 10, &f).0.iter().map(|j| j.id).collect::<Vec<_>>();
        assert_eq!(ids(Filter { project: "a".into(), ..Default::default() }), vec![7, 6, 4, 3, 1]);
        assert_eq!(ids(Filter { project: "a".into(), chapter: "c1".into(), ..Default::default() }), vec![7, 4, 3, 1]);
        assert_eq!(ids(Filter { state: "active".into(), ..Default::default() }), vec![7, 2]);
        assert_eq!(ids(Filter { state: "failed".into(), ..Default::default() }), vec![6, 3], "canceled counts as failed");
        assert_eq!(ids(Filter { state: "done".into(), project: "b".into(), ..Default::default() }), vec![5]);
        assert_eq!(ids(Filter { state: "whatever".into(), ..Default::default() }).len(), 7);
    }

    #[test]
    fn an_upscale_and_a_rebase_are_free_and_queued_without_a_wallet() {
        // (api.rs ai_start and gpu_upscale queue these with the wallet only when paid: a studio with no credits
        // still gets its pages)
        for free in ["auto:upscale,local", "auto:upscale,local,redo", "init"] {
            assert!(!Step::parse(free).unwrap().paid(), "{free}");
        }
        assert!(!Step::Edit(serde_json::json!([{"op": "rebase", "source": "cache"}])).paid());
        for paid in ["auto:all,local", "auto:clean,local", "auto:mask,local"] {
            assert!(Step::parse(paid).unwrap().paid(), "{paid}");
        }
    }
}
