//! Capikoma: an AI-driven manga scanlation studio served to the browser.
//!
//! Every page is one Capishot PSD (docs/psd-unico.md): the upscaled raw, the clean patches and the editable text
//! layers of each language. The machine builds it (AI only where code can't: one read per new page); the human
//! reviews it in the browser and corrects texts and clean zones, which edit the PSD directly.

mod accounts;
mod agentapi;
mod aiproxy;
mod aikey;
mod cpuworker;
mod agentperms;
mod agentshots;
mod api;
mod bunstate;
mod appver;
mod bucket;
mod capibara;
mod publish;
mod capibot;
mod capisess;
pub mod config;
mod fontfind;
mod credits;
mod genfill;
mod glossreview;
mod gpu;
mod groups;
mod guionmerge;
mod health;
mod images;
mod jobs;
mod koma;
mod localbun;
mod landing;
mod organize;
mod library;
mod livejournal;
mod liveops;
mod presence;
mod projectcfg;
mod prompts;
mod rawsize;
mod regen;
mod rulesform;
mod script;
mod store;
mod translator;
mod trash;
mod telemetry;
mod textmasks;
mod warm;

use serde::Serialize;
use std::sync::Arc;

/// Pushed to every open browser over SSE.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum Event {
    Job(Box<jobs::Job>),
    /// Files of a page changed (`project/chapter/page`).
    Page { key: String },
    /// What an outside agent (the agent API) is doing on a page, for the people who have it open (agentapi.rs).
    Agent { key: String, data: serde_json::Value },
    /// A work's files changed shape (a chapter or folder made, moved, removed; its title; archived): the menus and
    /// the screens on it follow (organize.rs). `data`: {kind, from?, to?, chapter?, by}.
    Library { project: String, data: serde_json::Value },
    /// The GPU workers (PCs and browsers) changed: one came or went, or how many are busy (told at most every
    /// gpu::EVENT_MS). The browsers ask `api/gpu/status` again.
    Compute,
    /// Someone opened Capikoma somewhere else in a work, or left it (presence.rs): its screens ask who is where again.
    Presence { project: String },
    /// A work's tags changed (projectcfg.rs): the screens on it read them again. `by`: who.
    Tags { project: String, by: String },
    /// Live ops on a page (liveops.rs): `data` {seq, epoch, ops: [op with its ver], notices: [{kind: overwritten |
    /// dropped, layer, to: the op id told, op, by}]}. Every tab on the page applies them in place (live-ops.js).
    Ops { key: String, data: serde_json::Value },
    /// Someone's place on a page (presence.rs, realtime phase 4): `data` {who, tab, name, imageUrl, agent, layer,
    /// tool, leave, at}. The screens on the page show the name by that layer's row and on the canvas.
    Here { key: String, data: serde_json::Value },
    /// A Capibot run of a work changed (capibot.rs): `data` {run: as the app shows it, said?: a message of its
    /// conversation, new or changed}. Its spending, its page, its end and every message go out this way.
    Capibot { project: String, data: serde_json::Value },
    /// A chapter coming back from the bucket (bucket.rs): `done` false when it starts, true when it's on disk again.
    Fetch { project: String, chapter: String, done: bool },
}

pub(crate) struct App {
    pub cfg: Arc<config::Config>,
    pub store: Arc<store::Store>,
    pub queue: Arc<jobs::Queue>,
    pub warm: Arc<warm::Warmer>,
    /// Buscar fuente's session (fontfind.rs).
    pub fontfind: Arc<fontfind::FontFind>,
    pub events: tokio::sync::broadcast::Sender<Event>,
    /// Session cookie value when a password is set.
    pub token: String,
    /// The accounts, signed in with Capibara Traductor.
    pub accounts: Arc<accounts::Accounts>,
    /// Each scan's Capikoma balance (credits.rs).
    pub credits: Arc<credits::Credits>,
    /// Image AI done by programs on people's PCs (upscale, Manga LaMa).
    pub gpu: Arc<gpu::Gpu>,
    /// Links of the agent API (agentapi.rs).
    pub agent_tokens: Arc<agentapi::Tokens>,
    /// The landing's Windows download (landing.rs).
    pub landing: Arc<landing::Landing>,
    /// Usage data from the native app (telemetry.rs).
    pub telemetry: Arc<telemetry::Telemetry>,
    /// Capibara Traductor: who may do what, and the top-ups of each scan's Capikoma balance (capibara.rs).
    pub capibara: Arc<capibara::Capibara>,
    /// The works' files in a bucket, the disk a cache of it (bucket.rs). None: the disk alone.
    pub bucket: Option<Arc<bucket::Bucket>>,
    /// «Subir a Capibara»: Capibara's API and the chapters uploading now (publish.rs).
    pub publish: Arc<publish::Publish>,
}

/// A work unchanged this long loses its made-again pictures (renders, caches): the disk is for what is worked on.
const IDLE_RENDERS_MS: u64 = 30 * 86_400_000;

/// The server as the `capikoma` binary runs it: the config file from its argument or `CAPIKOMA_CONFIG`, `.env` files,
/// the bind address of the config.
pub async fn main() -> anyhow::Result<()> {
    // (on a PC the app holds this server's stdin: when the app is gone, however it went, so is the server)
    if std::env::var("CAPIKOMA_LOCAL").is_ok_and(|v| v == "1") && std::env::var("CAPIKOMA_WATCH_STDIN").is_ok_and(|v| v == "1") {
        std::thread::spawn(|| {
            let mut sink = Vec::new();
            let _ = std::io::Read::read_to_end(&mut std::io::stdin(), &mut sink);
            std::process::exit(0);
        });
    }
    more_open_files();
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "capikoma=info,tower_http=warn".into()))
        .init();
    load_dotenv(std::path::Path::new(".env"));
    // (one-time: remove after 2026-11-14, with script.rs's move: what it would make of a library, written nowhere)
    if std::env::args().nth(1).as_deref() == Some("--fuentes-dry-run") {
        print!("{}", script::dry_run_fuentes(std::path::Path::new(&std::env::args().nth(2).unwrap_or_else(|| ".".into()))));
        return Ok(());
    }
    // (the same, on a copy of a library that has no server of its own: the typing bench's)
    if std::env::args().nth(1).as_deref() == Some("--fuentes-move") {
        script::move_all_fuentes(std::path::Path::new(&std::env::args().nth(2).unwrap_or_else(|| ".".into())));
        return Ok(());
    }
    // (one-time: remove after 2026-12-01, with script.rs's move of the guion pins: on a copy of a library, then its counts)
    if std::env::args().nth(1).as_deref() == Some("--pins-move") {
        let m = script::move_pins_in(std::path::Path::new(&std::env::args().nth(2).unwrap_or_else(|| ".".into())));
        println!("{} files read, {} changed, {} pins moved, {} unreadable", m.read, m.changed, m.pins, m.bad);
        return Ok(());
    }
    // (an operator's commands on a server's library: `--trash <config>` (trash.rs), `--store-move <config>` (bucket.rs))
    let args: Vec<String> = std::env::args().collect();
    let command = args.get(1).filter(|a| matches!(a.as_str(), "--trash" | "--store-move")).cloned();
    let path = if command.is_some() { args.get(2).cloned() } else { args.get(1).cloned() };
    let path = path.or_else(|| std::env::var("CAPIKOMA_CONFIG").ok()).unwrap_or_else(|| "capikoma.toml".into());
    if let Some(dir) = std::path::Path::new(&path).parent().filter(|d| !d.as_os_str().is_empty()) {
        load_dotenv(&dir.join(".env"));
    }
    if std::path::Path::new(&path).file_name().is_some_and(|n| n == "capikoma.toml") {
        rename_old_config(&std::path::Path::new(&path).with_file_name("visoria.toml"), std::path::Path::new(&path));
    }
    let cfg = Arc::new(config::Config::load(std::path::Path::new(&path))?);
    match command.as_deref() {
        Some("--trash") => return trash::command(&cfg.root, &args[2..]),
        Some("--store-move") => return bucket::move_command(&cfg.root, &cfg.state_dir(), args.iter().any(|a| a == "--dry-run")).await,
        _ => {}
    }
    let listener = tokio::net::TcpListener::bind(&cfg.bind).await?;
    serve(cfg, listener).await
}

/// The server on `listener` with `cfg`, the library already there: the binary's, and the app's screen tests' in their
/// own process (native/app/tests/inproc), one code.
pub async fn serve(cfg: Arc<config::Config>, listener: tokio::net::TcpListener) -> anyhow::Result<()> {
    if !cfg.root.is_dir() {
        anyhow::bail!("library root {} does not exist", cfg.root.display());
    }
    rename_old_state(&cfg.root);
    // (one-time: remove after 2026-11-14. rules.yaml's `fuentes` become each work's tags, script.rs)
    script::move_all_fuentes(&cfg.root);
    // (one-time: remove after 2026-12-01. The guion's `N| ` pins leave its text for its entries, script.rs)
    let pins_moved = script::move_all_pins(&cfg.root);
    if !pins_moved.files.is_empty() {
        // (the old server answers a few seconds beside this one: what its heal took from the moved files comes back after)
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(90)).await;
            let n = tokio::task::spawn_blocking(move || script::kept_after_deploy(&pins_moved)).await.unwrap_or(0);
            tracing::info!("one-time: guion pins: {n} given back after the deploy");
        });
    }
    std::fs::create_dir_all(cfg.state_dir())?;
    let (events, _) = tokio::sync::broadcast::channel(1024);
    let store = Arc::new(store::Store::new(cfg.root.clone()));
    for p in library::list_projects(&cfg) {
        // (one-time: remove after 2026-11-21. Al subir páginas, rules.yaml's `obra.escala`, is the work's escalado now)
        projectcfg::move_old_escala(&cfg.root, &p);
        match store.import_legacy(&p) {
            Ok(n) if n > 0 => tracing::info!("{p}: imported {n} notes from the old viewer"),
            Err(e) => tracing::warn!("{p}: importing old notes failed: {e:#}"),
            _ => {}
        }
    }
    let queue = jobs::Queue::new(cfg.clone(), events.clone());
    let warm = warm::Warmer::new(cfg.clone(), queue.clone());
    let fontfind = fontfind::FontFind::new(cfg.clone());
    fontfind.start();
    drop_flat_cache(&cfg.state_dir().join("cache"));
    let token = if cfg.password.is_empty() { String::new() } else { api::session_token(&cfg.state_dir(), &cfg.password)? };
    // (the accounts and the Groups are the Bun server's, started beside this one: scripts/start.sh)
    // (on a person's PC, CAPIKOMA_LOCAL=1: no Bun server, its routes answered here from files: localbun.rs)
    let bun = if std::env::var("CAPIKOMA_LOCAL").is_ok_and(|v| v == "1") {
        localbun::start(&cfg.root).await?
    } else {
        std::env::var("CAPIKOMA_ACCOUNTS_URL").unwrap_or_else(|_| "http://127.0.0.1:7879".into())
    };
    let bun_key = std::env::var("CAPIKOMA_INTERNAL_KEY").unwrap_or_default();
    let accounts = Arc::new(accounts::Accounts::connect(&bun, &bun_key).await?);
    // (whether Claude answers with the server's key: what needs it is refused, said, while it doesn't)
    if cfg.paid_ai {
        aikey::start(cfg.root.clone());
    }
    let groups = groups::Groups::connect(bunstate::Bun::new(&bun, &bun_key)?).await?;
    let credits = Arc::new(credits::Credits::connect(&bun, &bun_key).await?);
    let gpu = Arc::new(gpu::Gpu::new(&cfg.state_dir()));
    let agent_tokens = Arc::new(agentapi::Tokens::connect(bunstate::Bun::new(&bun, &bun_key)?).await?);
    let landing = Arc::new(landing::Landing::new(&cfg.release_manifest));
    let telemetry = Arc::new(telemetry::Telemetry::new(&cfg.state_dir()));
    let links = capibara::Links::connect(&bunstate::Bun::new(&bun, &bun_key)?).await?;
    let capibara = Arc::new(capibara::Capibara::new(&cfg.root, &cfg.state_dir(), groups, links));
    {
        let b = bunstate::Bun::new(&bun, &bun_key)?;
        gpu.keep_in_bun(&b).await?;
    }
    let bucket = {
        let queue = queue.clone();
        bucket::start(&cfg.root, &cfg.state_dir(), Box::new(move |p, ch| in_use(&queue, p, ch)))?
    };
    if let Some(b) = &bucket {
        let ev = events.clone();
        *b.told.lock().unwrap() = Some(Box::new(move |p, ch, done| {
            let _ = ev.send(Event::Fetch { project: p.into(), chapter: ch.into(), done });
        }));
        let _ = queue.bucket.set(b.clone());
    }
    let app = Arc::new(App { cfg: cfg.clone(), store, queue, warm, fontfind, events, token, accounts, credits, gpu, agent_tokens, landing, telemetry, capibara, bucket, publish: Default::default() });
    // (the agents' questions to their people, kept across restarts)
    agentapi::ask::keep_in(&cfg.state_dir());
    // (Manga LaMa on the server's processor while no PC with a GPU is connected)
    cpuworker::start(app.clone());
    if std::env::var("CAPIKOMA_LOCAL").map_or(true, |v| v != "1") {
        // (works a PC took whole, MOVED_KEEP_MS ago and unchanged here since: gone, the PC's copy is the work: koma.rs)
        let root = cfg.root.clone();
        let queue = app.queue.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(6 * 3600)).await;
                let root = root.clone();
                let queue = queue.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    let now = store::now_ms();
                    for w in std::fs::read_dir(&root).into_iter().flatten().flatten() {
                        let d = w.path();
                        if d.join("raw").is_dir() && koma::may_go(&d, now) {
                            match std::fs::remove_dir_all(&d) {
                                Ok(()) => tracing::info!("moved work {} gone after its days", w.file_name().to_string_lossy()),
                                Err(e) => tracing::warn!("moved work {}: {e}", w.file_name().to_string_lossy()),
                            }
                        } else if d.join("raw").is_dir() && now.saturating_sub(koma::stamp(&d)) > IDLE_RENDERS_MS {
                            // (a work nobody changed in a month: its pictures made again when someone opens it)
                            if d.join(".capikoma").join("render").exists() {
                                for sub in ["render", "cache"] {
                                    let _ = std::fs::remove_dir_all(d.join(".capikoma").join(sub));
                                }
                                queue.forget_rendered(&w.file_name().to_string_lossy());
                            }
                        }
                    }
                })
                .await;
            }
        });
    }
    {
        // (uploads to Capibara a restart cut: picked up again once the Capibara links are read)
        let app = app.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            let n = publish::resume_uploads(&app);
            if n > 0 {
                tracing::info!("publish: {n} upload(s) picked up again");
            }
        });
    }
    {
        // (redraws that came in and were never laid in: looked for every minute)
        let app = app.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(60)).await;
                let a = app.clone();
                if let Ok(n) = tokio::task::spawn_blocking(move || crate::api::land_forgotten(&a, 30_000)).await {
                    if n > 0 {
                        tracing::info!("redraws: {n} page(s) whose landing was lost, laid in now");
                    }
                }
            }
        });
    }
    let weak = Arc::downgrade(&app);
    let _ = app.queue.left.set(Box::new(move |w| weak.upgrade().map_or(f64::MAX, |a| api::credits_left(&a, w))));
    // the workers' list watched: a change (a worker seen or gone silent, how many are busy) told to every browser,
    // at most every gpu::EVENT_MS (each browser asks api/gpu/status then)
    {
        let (gpu, events, app2) = (app.gpu.clone(), app.events.clone(), app.clone());
        tokio::spawn(async move {
            let (mut last, mut tell) = (String::new(), gpu::Debounce::default());
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                // (a worker that died: what it held back in the queue, and said)
                for u in gpu.sweep() {
                    api::tell_upscale(&app2, u.id);
                }
                let now = gpu.signature();
                let changed = now != last;
                last = now;
                if tell.tick(changed, store::now_ms()) {
                    let _ = events.send(Event::Compute);
                }
            }
        });
    }

    health::mark_start();
    agentapi::start(&app);
    // (Capibot's runs a restart cut: their tokens revoked)
    capibot::sweep(&app);
    api::studio_to_scan_once(&app);
    // (the top-ups from Capibara read while we live)
    capibara::start(&app);

    let local = cfg.bind.starts_with("127.") || cfg.bind.starts_with("localhost") || cfg.bind.starts_with("[::1]");
    if !local && cfg.password.is_empty() && !app.capibara.configured() {
        anyhow::bail!("bind = {} is reachable from other machines: set CAPIKOMA_PASSWORD or `password` in the config first", cfg.bind);
    }
    crate::agentapi::mark_started();
    tracing::info!("Capikoma on http://{}{}/ (library {})", listener.local_addr()?, cfg.base_path, cfg.root.display());
    axum::serve(listener, api::router(app)).await?;
    Ok(())
}

/// Whether someone has a chapter open, a job is on it or an outside agent works in it: never evicted then (bucket.rs).
fn in_use(queue: &jobs::Queue, p: &str, ch: &str) -> bool {
    let inside = format!("{p}/{ch}/");
    presence::someone_in(p, ch)
        || queue.active_pages().iter().any(|j| j.0 == p && j.1 == ch)
        || agentapi::live_all().iter().any(|s| s.where_() == format!("{p}/{ch}") || s.where_().starts_with(&inside))
        || capibot::places().iter().any(|c| c.1 == p && c.2 == ch)
}

/// one-time: remove after 2026-11-11. The app was called Visoria: the library's and every work's state folder
/// (`.visoria/`) takes the new name.
fn rename_old_state(root: &std::path::Path) {
    rename_old(&root.join(".visoria"), &root.join(".capikoma"));
    // the queue's past jobs name their files below the old folder and log the old events (`@@visoria`)
    let jobs = root.join(".capikoma").join("jobs.json");
    if let Some(t) = std::fs::read_to_string(&jobs).ok().filter(|t| t.contains("visoria")) {
        match std::fs::write(&jobs, t.replace("/.visoria/", "/.capikoma/").replace("@@visoria ", "@@capikoma ")) {
            Ok(()) => tracing::info!("one-time: renamed the old paths and events in {}", jobs.display()),
            Err(e) => tracing::warn!("one-time: rewriting {} failed: {e}", jobs.display()),
        }
    }
    let Ok(rd) = std::fs::read_dir(root) else { return };
    for e in rd.flatten() {
        if e.path().is_dir() {
            rename_old(&e.path().join(".visoria"), &e.path().join(".capikoma"));
        }
    }
}

/// one-time: remove after 2026-11-11. The config file takes the new name, its pipeline path the image's new one
/// (`/opt/visoria/pipeline` is now `/opt/capikoma/pipeline`), its comments the new name.
fn rename_old_config(from: &std::path::Path, to: &std::path::Path) {
    if !from.exists() || to.exists() {
        return;
    }
    let done = std::fs::read_to_string(from)
        .and_then(|t| std::fs::write(to, t.replace("/opt/visoria/", "/opt/capikoma/").replace("Visoria", "Capikoma")))
        .and_then(|()| std::fs::remove_file(from));
    match done {
        Ok(()) => tracing::info!("one-time: moved {} to {}", from.display(), to.display()),
        Err(e) => tracing::warn!("one-time: moving {} to {} failed: {e}", from.display(), to.display()),
    }
}

/// one-time: remove after 2026-11-11 (with rename_old_state). `from` renamed to `to` when `to` is not there yet.
fn rename_old(from: &std::path::Path, to: &std::path::Path) {
    if !from.exists() || to.exists() {
        return;
    }
    match std::fs::rename(from, to) {
        Ok(()) => tracing::info!("one-time: renamed {} to {}", from.display(), to.display()),
        Err(e) => tracing::warn!("one-time: renaming {} to {} failed: {e}", from.display(), to.display()),
    }
}

/// Previews used to sit flat in the cache folder; they now live in one folder per page.
fn drop_flat_cache(cache: &std::path::Path) {
    let Ok(rd) = std::fs::read_dir(cache) else { return };
    for e in rd.flatten() {
        if e.path().extension().is_some_and(|x| x == "jpg") && e.path().is_file() {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// `KEY=value` lines of a `.env` file into the environment; variables already set win. Missing file = nothing.
fn load_dotenv(path: &std::path::Path) {
    let Ok(text) = std::fs::read_to_string(path) else { return };
    for line in text.trim_start_matches('\u{feff}').lines() {
        let line = line.trim();
        let line = line.strip_prefix("export ").unwrap_or(line);
        let Some((k, v)) = line.split_once('=') else { continue };
        let (k, v) = (k.trim(), v.trim());
        if k.is_empty() || k.starts_with('#') || std::env::var_os(k).is_some() {
            continue;
        }
        let v = v.strip_prefix('"').and_then(|v| v.strip_suffix('"')).or_else(|| v.strip_prefix('\'').and_then(|v| v.strip_suffix('\''))).unwrap_or(v);
        std::env::set_var(k, v); // at startup, before anything else reads the environment
    }
    tracing::info!("loaded {}", path.display());
}

/// The open-files limit raised to what the system allows (containers start at 1024): each app holds a live events
/// stream and its calls, and at 1024 the server stopped taking connections and saving sessions.
fn more_open_files() {
    #[cfg(unix)]
    // SAFETY: getrlimit/setrlimit on this process's own limit, with a struct they fill or read.
    unsafe {
        let mut l = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut l) == 0 && l.rlim_cur < l.rlim_max {
            let was = l.rlim_cur;
            l.rlim_cur = l.rlim_max.min(65_536);
            if libc::setrlimit(libc::RLIMIT_NOFILE, &l) == 0 {
                eprintln!("open files: {was} raised to {}", l.rlim_cur);
            }
        }
    }
}
