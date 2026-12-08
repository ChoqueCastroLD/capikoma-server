//! One headless Capishot session per page, kept open between the page's jobs (docs/realtime.md, phase 1): the page
//! PSD stays open in it as the last job saved it, so the next job does not start Capishot nor read the PSD again.
//! A job reaches it on 127.0.0.1 (pipeline/psd/capi.py `Shared`); a session nobody used for a while goes.
//!
//! Phase 2: the session is the page's truth. An edit of ops that redo the same leaves the PSD unsaved in it and
//! appends them to the page's op log (`<page>.ops.jsonl` here); the queue writes the PSD (`page.py flush`) once the
//! page is quiet for [`QUIET`] (at most [`MOST`] after the first unsaved change), and before anything that reads or
//! writes the PSD file. A log left by a crash (or a session that went) is done again from the PSD by that flush.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A session idle this long is closed (the page's PSD stays in memory while it lives).
const IDLE: Duration = Duration::from_secs(10 * 60);
/// At most this many at once, the ones starting counted (each holds a page's PSD, 300-500 MB measured on a chapter's
/// pages): the ones idle longest go first. Two over the queue's 6 jobs at once: a page's fix right after a chapter's
/// run finds its session. While the container is short of memory, the idle ones go at once ([`Sessions::shed`]).
const MAX: usize = 8;
/// The PSD is written once nobody changed the page for this long,
pub const QUIET: Duration = Duration::from_secs(2);
/// or this long after its first unsaved change, whatever comes first.
pub const MOST: Duration = Duration::from_secs(10);
/// A flush that failed waits this long before the next try.
const RETRY: Duration = Duration::from_secs(60);

struct Sess {
    child: tokio::process::Child,
    port: u16,
    token: PathBuf,
    stamp: PathBuf,
    root: PathBuf,
    used: Instant,
    /// What it holds is what the op log says (false from its start, and after a step on it failed).
    ok: bool,
}

/// A page with changes only its session (and the op log) has.
#[derive(Clone, Copy)]
struct Unsaved {
    first: Instant,
    last: Instant,
    retry: Option<Instant>,
}

pub struct Sessions {
    cli: PathBuf,
    dir: PathBuf,
    /// The library's root (the state folder's parent): where a scan's own fonts are, for its works' sessions.
    lib: PathBuf,
    map: Mutex<HashMap<String, Sess>>,
    /// One step or flush at a time on a page's session.
    locks: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    unsaved: Mutex<HashMap<String, Unsaved>>,
    /// The steps running on each page's session (a long one may not talk to it for minutes): it stays while they run.
    running: Mutex<HashMap<String, usize>>,
    /// Sessions being started, not in `map` yet.
    starting: std::sync::atomic::AtomicUsize,
}

/// What a job's page.py is told to reach its page's session.
pub fn env(port: u16, token: &Path, root: &Path, doc: &Path, stamp: &Path) -> Vec<(String, String)> {
    let s = |p: &Path| p.to_string_lossy().to_string();
    vec![
        ("CAPIKOMA_CAPI_PORT".into(), port.to_string()),
        ("CAPIKOMA_CAPI_TOKEN".into(), s(token)),
        ("CAPIKOMA_CAPI_ROOT".into(), s(root)),
        ("CAPIKOMA_CAPI_DOC".into(), s(doc)),
        ("CAPIKOMA_CAPI_STAMP".into(), s(stamp)),
    ]
}

/// The pages to write now: quiet for [`QUIET`], or unsaved for [`MOST`] (not while a failed try waits).
fn due(unsaved: &HashMap<String, Unsaved>, now: Instant) -> Vec<String> {
    let mut out: Vec<String> = unsaved
        .iter()
        .filter(|(_, u)| u.retry.is_none_or(|r| now >= r) && (now >= u.last + QUIET || now >= u.first + MOST))
        .map(|(k, _)| k.clone())
        .collect();
    out.sort();
    out
}

/// The page key a log is of (its lines' `page`), from its first whole line.
fn logged_page(log: &str) -> Option<String> {
    log.lines().find_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()).and_then(|v| v["page"].as_str().map(str::to_string))
}

/// The sessions to drop to make room for one more, the ones idle longest, when there are `max` already (`len`
/// counts the ones still starting: several jobs asking at once each made room for one before, and they went to 16).
fn evict<'a>(used: impl Iterator<Item = (&'a String, Instant)>, len: usize, max: usize) -> Vec<String> {
    let mut used: Vec<_> = used.collect();
    used.sort_by_key(|(_, t)| *t);
    used.into_iter().take((len + 1).saturating_sub(max)).map(|(k, _)| k.clone()).collect()
}

impl Sessions {
    pub fn new(state_dir: &Path) -> Self {
        let dir = state_dir.join("capi");
        if let Err(e) = std::fs::create_dir_all(&dir) {
            tracing::warn!("capi sessions: {} ({e})", dir.display());
        }
        let cli = std::env::var_os("CAPISHOT_CLI").map(PathBuf::from).unwrap_or_else(|| "capishot-cli".into());
        let lib = state_dir.parent().map(Path::to_path_buf).unwrap_or_default();
        let me = Self { cli, dir, lib, map: Mutex::new(HashMap::new()), locks: Default::default(), unsaved: Default::default(), running: Default::default(), starting: Default::default() };
        // the logs a crash left: written (done again from their PSD) as soon as the queue's flusher runs
        for e in std::fs::read_dir(&me.dir).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.ends_with(".ops.jsonl") {
                if let Some(k) = std::fs::read_to_string(e.path()).ok().as_deref().and_then(logged_page) {
                    let now = Instant::now().checked_sub(MOST).unwrap_or_else(Instant::now);
                    me.unsaved.lock().unwrap().insert(k, Unsaved { first: now, last: now, retry: None });
                }
            }
        }
        me
    }

    fn file_name(key: &str) -> String {
        key.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect()
    }

    /// The page's op log: the changes its session holds that the PSD on disk lacks.
    pub fn oplog(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{}.ops.jsonl", Self::file_name(key)))
    }

    /// The page's live journal (livejournal.rs): live ops taken and not in its session yet.
    pub fn journal(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{}.live.jsonl", Self::file_name(key)))
    }

    /// The live journals a stopped server left, with their pages (key, path).
    pub fn journals(&self) -> Vec<(String, PathBuf)> {
        let mut out = vec![];
        for e in std::fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            if e.file_name().to_string_lossy().ends_with(".live.jsonl") {
                let page = std::fs::read_to_string(e.path()).ok().and_then(|s| {
                    s.lines().find_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()).and_then(|v| v["op"]["page"].as_str().map(str::to_string))
                });
                if let Some(k) = page {
                    out.push((k, e.path()));
                }
            }
        }
        out
    }

    /// Whether the page has changes not in its PSD yet.
    pub fn has_unsaved(&self, key: &str) -> bool {
        std::fs::metadata(self.oplog(key)).is_ok_and(|m| m.len() > 0)
    }

    /// The pages with unsaved changes that `hit` takes (by key).
    pub fn unsaved_where(&self, hit: impl Fn(&str) -> bool) -> usize {
        self.unsaved.lock().unwrap().keys().filter(|k| hit(k)).count()
    }

    /// The page's lock: a step or a flush holds it while it runs.
    pub fn lock(&self, key: &str) -> Arc<tokio::sync::Mutex<()>> {
        self.locks.lock().unwrap().entry(key.to_string()).or_default().clone()
    }

    /// After a step or a flush on the page: whether it went well, and whether changes wait unsaved now.
    pub fn after(&self, key: &str, ok: bool) {
        if let Some(s) = self.map.lock().unwrap().get_mut(key) {
            s.ok = ok;
        }
        let mut u = self.unsaved.lock().unwrap();
        if self.has_unsaved(key) {
            let now = Instant::now();
            let e = u.entry(key.to_string()).or_insert(Unsaved { first: now, last: now, retry: None });
            e.last = now;
        } else {
            u.remove(key);
        }
    }

    /// A flush that failed: tried again in [`RETRY`].
    pub fn failed_flush(&self, key: &str) {
        if let Some(u) = self.unsaved.lock().unwrap().get_mut(key) {
            u.retry = Some(Instant::now() + RETRY);
        }
    }

    /// Whether the page's session holds what its op log says (a step may then go on from it, unsaved).
    pub fn trusted(&self, key: &str) -> bool {
        self.map.lock().unwrap().get_mut(key).is_some_and(|s| s.ok && s.child.try_wait().ok().flatten().is_none())
    }

    /// The pages to write now.
    pub fn due(&self) -> Vec<String> {
        due(&self.unsaved.lock().unwrap(), Instant::now())
    }

    /// The environment of a flush: the page's live session when it has one (never started for it), and its log.
    pub fn flush_env(&self, key: &str, doc: &Path) -> Vec<(String, String)> {
        let mut out = vec![("CAPIKOMA_CAPI_OPLOG".to_string(), self.oplog(key).to_string_lossy().to_string())];
        if let Some(s) = self.map.lock().unwrap().get_mut(key) {
            if s.child.try_wait().ok().flatten().is_none() {
                out.extend(env(s.port, &s.token, &s.root, doc, &s.stamp));
            }
        }
        out
    }

    fn with_log(&self, key: &str, mut e: Vec<(String, String)>) -> Vec<(String, String)> {
        e.push(("CAPIKOMA_CAPI_OPLOG".into(), self.oplog(key).to_string_lossy().to_string()));
        e
    }

    /// The page's session (started when it has none or it died): the environment for its job.
    pub async fn for_page(&self, key: &str, root: &Path, doc: &Path) -> Option<Vec<(String, String)>> {
        {
            let mut map = self.map.lock().unwrap();
            if let Some(s) = map.get_mut(key) {
                if s.child.try_wait().ok().flatten().is_none() && s.root == root {
                    s.used = Instant::now();
                    return Some(self.with_log(key, env(s.port, &s.token, &s.root, doc, &s.stamp)));
                }
                map.remove(key);
            }
            // (one with unsaved changes goes last; if it goes, its log is done again from the PSD)
            let unsaved = self.unsaved.lock().unwrap();
            let running = self.running.lock().unwrap();
            let used: Vec<(String, Instant)> = map
                .iter()
                .filter(|(k, _)| !running.contains_key(*k))
                .map(|(k, s)| (k.clone(), if unsaved.contains_key(k) { Instant::now() } else { s.used }))
                .collect();
            drop(running);
            drop(unsaved);
            let starting = self.starting.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            for k in evict(used.iter().map(|(k, t)| (k, *t)), map.len() + starting, MAX) {
                map.remove(&k);
            }
        }
        let s = self.start(key, root).await;
        self.starting.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        let s = s?;
        let out = self.with_log(key, env(s.port, &s.token, &s.root, doc, &s.stamp));
        self.map.lock().unwrap().insert(key.to_string(), s);
        Some(out)
    }

    async fn start(&self, key: &str, root: &Path) -> Option<Sess> {
        let port = std::net::TcpListener::bind("127.0.0.1:0").ok()?.local_addr().ok()?.port();
        let name = Self::file_name(key);
        let (token, stamp) = (self.dir.join(format!("{name}.token")), self.dir.join(format!("{name}.stamp")));
        let _ = std::fs::remove_file(&token);
        let _ = std::fs::remove_file(&stamp);
        let mut cmd = tokio::process::Command::new(&self.cli);
        cmd.arg("serve").arg("--port").arg(port.to_string()).arg("--control-token-file").arg(&token);
        cmd.arg("--automation-read-root").arg(root).arg("--automation-write-root").arg(root);
        // (a job's connection stays open while it thinks with the AI; the session itself goes after IDLE, here)
        cmd.arg("--idle-timeout").arg("0").arg("--server-idle-timeout").arg("0");
        // (a work of a scan with fonts of its own: Capishot finds them with the common ones)
        if let Some(home) = crate::projectcfg::render_fonts_home(&self.lib, crate::capibara::read_work_scan(root)) {
            cmd.env("XDG_DATA_HOME", home);
        }
        cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        let child = cmd.spawn().ok()?;
        crate::jobs::killed_first(child.id());
        for _ in 0..100 {
            if token.exists() && tokio::net::TcpStream::connect(("127.0.0.1", port)).await.is_ok() {
                return Some(Sess { child, port, token, stamp, root: root.to_path_buf(), used: Instant::now(), ok: false });
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        None
    }

    /// Forgets the page's session (its PSD was written by someone else, or the page went).
    #[allow(dead_code)]
    pub fn drop_page(&self, key: &str) {
        self.map.lock().unwrap().remove(key);
    }

    /// Closes the sessions idle for [`IDLE`] (called every minute).
    /// (not one with unsaved changes: its flush comes first; nor one a step runs on: its work is in it, unsaved)
    pub fn reap(&self) {
        let unsaved = self.unsaved.lock().unwrap();
        let running = self.running.lock().unwrap();
        self.map.lock().unwrap().retain(|k, s| s.used.elapsed() < IDLE || unsaved.contains_key(k) || running.contains_key(k));
    }

    /// Closes every session nobody is on and nothing unsaved holds, while the container is short of memory: they keep
    /// a page's PSD for its next job, and a job waits for memory they hold (a chapter's run left 16, 7 GB).
    pub fn shed(&self) {
        let unsaved = self.unsaved.lock().unwrap();
        let running = self.running.lock().unwrap();
        self.map.lock().unwrap().retain(|k, _| unsaved.contains_key(k) || running.contains_key(k));
    }

    /// A step starts on the page's session: it isn't closed for room or for being idle until [`Self::leave`].
    pub fn enter(&self, key: &str) {
        *self.running.lock().unwrap().entry(key.to_string()).or_insert(0) += 1;
    }

    pub fn leave(&self, key: &str) {
        let mut r = self.running.lock().unwrap();
        if let Some(n) = r.get_mut(key) {
            *n -= 1;
            if *n == 0 {
                r.remove(key);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_one_idle_longest_makes_room() {
        let t0 = Instant::now();
        let (a, b, c) = ("a".to_string(), "b".to_string(), "c".to_string());
        let used = [(&a, t0 + Duration::from_secs(5)), (&b, t0), (&c, t0 + Duration::from_secs(9))];
        assert_eq!(evict(used.into_iter(), 3, 3), vec!["b".to_string()]);
        assert!(evict(used.into_iter(), 2, 3).is_empty(), "room left: nobody goes");
        assert_eq!(evict(used.into_iter(), 4, 3).len(), 2, "over the most (several started at once): back to it");
    }

    #[tokio::test]
    async fn a_session_a_step_runs_on_stays() {
        let dir = std::env::temp_dir().join(format!("capisess-running-{}", std::process::id()));
        let s = Sessions::new(&dir);
        let long_ago = Instant::now().checked_sub(IDLE * 2).unwrap();
        let child = || tokio::process::Command::new("sleep").arg("60").kill_on_drop(true).spawn().unwrap();
        let sess = |c, used| Sess { child: c, port: 1, token: PathBuf::new(), stamp: PathBuf::new(), root: PathBuf::new(), used, ok: true };
        s.map.lock().unwrap().insert("a/t01/p001".into(), sess(child(), long_ago));
        s.map.lock().unwrap().insert("a/t01/p002".into(), sess(child(), long_ago));
        s.enter("a/t01/p001");
        s.reap();
        assert!(s.map.lock().unwrap().contains_key("a/t01/p001"), "a job on it, however long since it asked for it");
        assert!(!s.map.lock().unwrap().contains_key("a/t01/p002"), "idle and nobody on it");
        s.enter("a/t01/p001");
        s.leave("a/t01/p001");
        s.reap();
        assert!(s.map.lock().unwrap().contains_key("a/t01/p001"), "one of its two steps still runs");
        s.leave("a/t01/p001");
        s.reap();
        assert!(s.map.lock().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_page_is_written_once_quiet_or_after_the_most() {
        let t0 = Instant::now();
        let u = |first: u64, last: u64| Unsaved { first: t0 + Duration::from_secs(first), last: t0 + Duration::from_secs(last), retry: None };
        let mut m = HashMap::new();
        m.insert("busy".to_string(), u(0, 9));
        m.insert("quiet".to_string(), u(5, 7));
        m.insert("new".to_string(), u(9, 9));
        assert_eq!(due(&m, t0 + Duration::from_millis(9500)), vec!["quiet".to_string()], "2 s without a change");
        assert_eq!(due(&m, t0 + Duration::from_secs(10)), vec!["busy".to_string(), "quiet".to_string()], "10 s since its first");
        m.get_mut("quiet").unwrap().retry = Some(t0 + Duration::from_secs(60));
        assert_eq!(due(&m, t0 + Duration::from_secs(12)), vec!["busy".to_string(), "new".to_string()], "a failed flush waits");
    }

    #[test]
    fn a_log_says_its_page() {
        let log = "{\"page\":\"obra/v01/c001/p003\",\"ops\":[]}\n{\"page\":\"obra/v01/c001/p003\",\"ops\":[]}\n";
        assert_eq!(logged_page(log).as_deref(), Some("obra/v01/c001/p003"));
        assert_eq!(logged_page("{\"page\":\"o/c/p\", \"op"), None, "a line a crash cut");
    }

    #[test]
    fn the_job_is_told_where_the_session_is() {
        let e = env(4711, Path::new("/s/t"), Path::new("/m/obra"), Path::new("/m/obra/pages/c/p.psd"), Path::new("/s/st"));
        let get = |k: &str| e.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!(get("CAPIKOMA_CAPI_PORT"), Some("4711"));
        assert_eq!(get("CAPIKOMA_CAPI_ROOT"), Some("/m/obra"));
        assert_eq!(get("CAPIKOMA_CAPI_DOC"), Some("/m/obra/pages/c/p.psd"));
    }
}
